#!/usr/bin/env python3
"""Wave J P3.2 + P3.3 GX2 replay optimization & hardware-safety regression suite.

Compiles actual helpers extracted directly from runtime/nvn/gx2/gx2_replay.c
(no GPU or game files required) and verifies:
  - P3.2a: handle_clear_texture() pass-RT cache hit (0 repeat gx2_tex_ensure_*),
           lazy CB/DB->TEX invalidation (0 eager GX2Invalidate(CB/DB|TEX)),
           lazy flush inside resolve_one_texture_miss() -> ensure_tex_gpu_readable(),
           and try_fast_tri_clear_color(rt_idx != 0) preserving last_hw_cb_valid[0].
  - P3.2b: handle_clear_color() & handle_clear_depth_stencil() deferring clears
           using pending_rt_rec BEFORE ensure_pending_rt_bound_cold(), DRS patching
           on bind, fused Color0+Depth clear, and fallback for non-deferrable clears.
  - P3.2c: try_fast_tri_clear_color() (clw, clh, cmask) state caching across
           consecutive clears, selective re-emit on size/cmask change, and reset on
           depth/color-depth clear or clear_pipeline_leave().
  - P3.3a: bind_ubo_block_fast() 2-bit same_src_mask -> stage_and_bind_ring_ubo_miss()
           fast-skip of 78-line re-scan loop on fresh misses while preserving
           cross-submit payload-compare dedup when same_src_mask != 0.
  - P3.3b: Streamlined force_snap=true path in stage_ubo_into_ring_entry(),
           coalesced ubo_batch_begin()/ubo_batch_end() dirty tracking, and mid-batch
           ring-wrap safety flushing pre-wrap old-half writes before flipping.
  - P3.3c: Cached s_st.tex_pool_quiescent / s_st.smp_pool_quiescent in
           resolve_stage_textures() & bind_texture_handle() (0 atomic pool-gen loads).
  - P3.3d: Multi-unit (!sp->tex_slot_unique) texture dedup in execute_draw() clearing
           all-hit slots cleanly and keeping partial-miss slots dirty.
  - Hardware safety: s_force_guest_ubo_snapshot = true, DIRTY_FF_POLY preserved,
           GX2_PROF default 0, no eager CB/DB invalidate in handle_clear_texture.
"""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REPLAY_PATH = ROOT / "runtime/nvn/gx2/gx2_replay.c"
TEX_PATH = ROOT / "runtime/nvn/gx2/gx2_textures.c"
NVN_H_PATH = ROOT / "runtime/nvn/nvn.h"


def extract_fn(source: str, name: str) -> str:
    pat = re.compile(rf"^[ \t]*(?:static\b|void\b|bool\b|uint\w*\b|int\w*\b|GX2\w*\b|const\b)[^\n]*\b{re.escape(name)}\s*\(", re.MULTILINE)
    for m in pat.finditer(source):
        # Skip forward declarations (semicolon before opening brace)
        brace = source.find("{", m.end())
        semi = source.find(";", m.end())
        if brace == -1 or (semi != -1 and semi < brace):
            continue
        depth = 1
        end = brace + 1
        while depth:
            ch = source[end]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            end += 1
        return source[m.start():end]
    raise ValueError(f"Function definition not found: {name}")


def extract_between(source: str, start_marker: str, end_marker: str) -> str:
    a = source.index(start_marker)
    b = source.index(end_marker, a) + len(end_marker)
    return source[a:b]


def check_source_invariants(src: str, tex_src: str) -> None:
    # Hardware safety invariants
    assert "static bool s_force_guest_ubo_snapshot = true;" in src
    assert re.search(r"#ifndef GX2_PROF\s*\n#define GX2_PROF\s+0\s*\n#endif", src)
    ctmp = extract_fn(src, "clear_tri_mark_dirty_post")
    assert "DIRTY_FF_POLY" in ctmp

    # P3.2a: handle_clear_texture uses pass_rt_resolve_*_cached and lazy cb/db_inval_dirty
    hct = extract_fn(src, "handle_clear_texture")
    assert "pass_rt_resolve_color_cached(" in hct
    assert "pass_rt_resolve_depth_cached(" in hct
    assert "cb_be->cb_inval_dirty = true;" in hct
    assert "db_be->db_inval_dirty = true;" in hct
    assert "invalidate_last_tex_for_image(cb->surface.image);" in hct
    assert "invalidate_last_tex_for_image(db->surface.image);" in hct

    # P3.2a: try_fast_tri_clear_color must NOT clobber s_st.last_hw_cb_valid[0] = false
    tfcc = extract_fn(src, "try_fast_tri_clear_color")
    assert "last_hw_cb_valid[0] = false" not in tfcc
    assert "s_st.last_clear_w" in tfcc
    assert "s_st.last_clear_h" in tfcc
    assert "s_st.last_clear_cmask" in tfcc

    # P3.2b: handle_clear_color & handle_clear_depth_stencil check pending_rt_rec before bind
    hcc = extract_fn(src, "handle_clear_color")
    hcd = extract_fn(src, "handle_clear_depth_stencil")
    assert hcc.index("s_st.pending_rt_rec.tex[idx]") < hcc.index("ensure_pending_rt_bound_cold();")
    assert hcd.index("s_st.pending_rt_rec.depth") < hcd.index("ensure_pending_rt_bound_cold();")

    # P3.3a/b: same_src_mask & ubo_batch_begin/end coalescing
    bubf = extract_fn(src, "bind_ubo_block_fast")
    assert "same_src_mask" in bubf
    sbrm = extract_fn(src, "stage_and_bind_ring_ubo_miss")
    assert "same_src_mask == 0u" in sbrm
    bsut = extract_fn(src, "bind_stage_ubos_and_textures")
    assert "ubo_batch_begin();" in bsut and "ubo_batch_end();" in bsut
    bsuf = extract_fn(src, "bind_stage_ubos_full")
    assert "ubo_batch_begin();" in bsuf and "ubo_batch_end();" in bsuf

    # P3.3c: resolve_stage_textures & bind_texture_handle use cached s_st.*_pool_quiescent
    rst = extract_fn(src, "resolve_stage_textures")
    bth = extract_fn(src, "bind_texture_handle")
    assert "s_st.tex_pool_quiescent" in rst and "s_st.smp_pool_quiescent" in rst
    assert "g_nvn_tex_pool_write_gen" not in rst and "g_nvn_smp_pool_write_gen" not in rst
    assert "s_st.tex_pool_quiescent" in bth and "s_st.smp_pool_quiescent" in bth
    assert "g_nvn_tex_pool_write_gen" not in bth and "g_nvn_smp_pool_write_gen" not in bth

    # P3.3d: multi-unit !tex_slot_unique dedup in execute_draw
    ed = extract_fn(src, "execute_draw")
    assert "uint32_t clr0 = hit_sl & ~miss_sl;" in ed
    assert "uint32_t clr1 = hit_sl & ~miss_sl;" in ed

    # Wave Q4 C1-C4 structural invariants
    hsrt = extract_fn(src, "handle_set_render_targets")
    assert "nvn_rt_unpack(p, h->size, &s_st.pending_rt_rec, &n)" in hsrt
    assert "NvnRtRec rt_val" not in hsrt
    mmf = extract_fn(src, "maybe_emit_mid_frame_flush")
    assert "p_delta >= 8u" in mmf
    flip = extract_fn(src, "gx2_replay_flip_ubo_ring")
    assert "memset(s_st.last_ubo" not in flip

    # Wave Q5 C1-C6 + Arch B C2 structural invariants
    # C1: replay_call_ubo_batch probes s_ring_ubo_cache, populates cache + MRU, uses deferred ubo_ring_mark_dirty, skips 0-miss sync
    rcub = extract_fn(src, "replay_call_ubo_batch")
    assert "s_ring_ubo_cache[" in rcub
    assert "ring_ubo_lru_mark_mru(" in rcub
    assert "ubo_ring_mark_dirty(blk" in rcub
    assert "ubo_ring_mark_dirty_now(blk" not in rcub
    assert "s_ring_dirty_sync" in rcub

    # C2 + W.9 Option A: s_rt_recycle budgets (3.5/4/6 MiB), MEM1 Tier-2 2.0 MiB reserve & mem2_ttl >= 2u
    assert "#define RT_RECYCLE_MAX_BYTES  (3584u << 10)" in tex_src
    assert "#define RT_RECYCLE_MED_BYTES  (4u << 20)" in tex_src
    assert "#define RT_RECYCLE_HIGH_BYTES (6u << 20)" in tex_src
    assert "#define MEM1_TIER2_RESERVE_BYTES (2048u << 10)" in tex_src
    assert "(wiiu_mem2_rt_free_bytes() < (6u << 20)) ? 2u : 8u;" in tex_src

    # C3: No stale scissor gating on needs_initial_clear in handle_clear_color / handle_clear_depth_stencil
    assert "clear_scissor_clips" not in hcc
    assert "clear_scissor_clips" not in hcd

    # C4 + Arch B C2: Pre-bind clean-RT elision, identical-RT coalescing, batch clean guard, exclusive GX2_PROF rt/clr timing
    mpc = extract_fn(src, "materialize_pending_clears")
    assert mpc.index("rt_clean_matches_color(") < mpc.index("ensure_pending_rt_bound_cold();")
    assert mpc.index("rt_clean_matches_depth(") < mpc.index("ensure_pending_rt_bound_cold();")
    assert "rt_cmd_matches_pending(" in hsrt
    assert "!s_st.pass_rt_dirty_done && s_clean_rt_cnt != 0u" in rcub
    for fn_src in (hsrt, mpc, hcc, hcd, hct):
        assert "prof_add_excl_rt_clr(" in fn_src

    # C5: Fullscreen opaque overwrite clear elision (3/4/6 verts + format channel mask + discard/kill guard)
    dgf = extract_fn(src, "draw_geom_covers_full_ndc")
    rpcc = extract_fn(src, "resolve_pending_color_clears_before_draw")
    assert "two_tris_cover_ndc_square(" in dgf
    assert "vs_tex_count != 0u" in dgf
    assert "cb_format_required_cmask(" in rpcc
    assert "SHADER_PAK_FLAG_USES_DISCARD" in rpcc
    assert "(1u << 6)" in rpcc
    assert "vs_tex_count == 0u" in rpcc

    # C6: ubo_ring_alloc_fast always_inline, 4-entry VS->FS stack cache, 128-entry inspect_simple_baked_dl cache
    assert "static inline __attribute__((always_inline)) uint8_t *ubo_ring_alloc_fast(" in src
    assert "#define DRAW_UBO_STAGE_CACHE_CAP 4u" in src
    assert "draw_ubo_stage_cache_try_bind(" in bsut and "draw_ubo_stage_cache_try_bind(" in bsuf
    assert "#define SIMPLE_BAKED_DL_CACHE_CAP 128u" in src
    isbd = extract_fn(src, "inspect_simple_baked_dl")
    assert "s_simple_baked_dl_cache[" in isbd

    # Wave Q6 structural invariants
    assert "#define RING_UBO_SETS       1024u" in src
    assert "#define PASS_RT_CACHE_CAP 64u" in src
    assert "#define STATIC_UBO_SETS       256u" in src
    assert "static uint32_t s_ring_ubo_occ_4k[ZC_PAGE_WORDS];" in src
    assert "static uint16_t       s_clean_rt_mip_mask[RT_CLEAN_TRACK_CAP];" in src
    assert "rt_clean_matches_color(" in hct and "rt_clean_matches_depth(" in hct
    assert hct.index("rt_clean_matches_color(") < hct.index("try_fast_tri_clear_color(")
    assert hct.index("rt_clean_matches_depth(") < hct.index("try_fast_tri_clear_depth_stencil(")
    assert "count <= 128u" in rcub
    assert "static_ubo_lookup(" in rcub and "ring_ubo_occ_mark_range(" in rcub
    fsbd = extract_fn(src, "gx2_replay_flush_staged_before_draw")
    assert "g_gx2_is_real_wiiu && s_coalesce_staged_dcstore" in fsbd
    assert "return;" in fsbd
    # Wave T + W.8 + W.9 Option A invariants: low-draw Cemu/Real Wii U pre-draw flush (cOpeningMovie blackout fix),
    # Cemu tex2d-only dirty flush, pass-boundary flush on Cemu, and Wave W.9 Option A tex2d XS pool caps
    # (FS 32 eager / 0 lazy, VS 160 eager + 224 lazy = 384 in TEX2D_TIER_XS_EXT, GMEM 48 eager / 0 lazy).
    fsfd = extract_fn(src, "gx2_replay_flush_staged_for_draw")
    assert "s_tex2d_dirty_pool_mask" in fsfd
    assert "g_gx2.last_frame_draws < 64u" in fsfd
    assert "gx2_replay_flush_staged_for_draw();" in ed
    eap = extract_fn(src, "gx2_replay_end_active_pass")
    assert "!g_gx2_is_real_wiiu" in eap
    # Wave T2 invariants: gx2_replay_end_active_pass() must NOT wipe s_st.pending_rt_bind
    # (preserves RT_Movie across pre-draw CopyBufferToTexture Y/UV uploads when clr == 0),
    # while keeping pending_rt_next_p = NULL; handle_set_render_targets() explicitly clears
    # pending_rt_bind before nvn_rt_unpack().
    eap_no_comments = re.sub(r"//[^\n]*|/\*.*?\*/", "", eap, flags=re.DOTALL)
    assert not re.search(r"pending_rt_bind\s*=\s*false", eap_no_comments)
    assert "s_st.pending_rt_next_p = NULL;" in eap_no_comments
    unpack_idx = hsrt.index("nvn_rt_unpack(p, h->size, &s_st.pending_rt_rec, &n)")
    pre_unpack_window = hsrt[max(0, unpack_idx - 260):unpack_idx]
    assert "s_st.pending_rt_bind   = false;" in pre_unpack_window
    assert "s_st.pending_rt_next_p = NULL;" in pre_unpack_window
    assert "#define FS_POOL_XS_CAP    32u" in src
    assert "#define FS_POOL_XS_EAGER_CAP 32u" in src
    assert "#define FS_POOL_XS_LAZY_CAP  (FS_POOL_XS_CAP - FS_POOL_XS_EAGER_CAP)" in src
    assert "#define VS_POOL_XS_CAP   384u" in src
    assert "#define VS_POOL_XS_EAGER_CAP 160u" in src
    assert "#define VS_POOL_XS_LAZY_CAP  (VS_POOL_XS_CAP - VS_POOL_XS_EAGER_CAP)" in src
    assert "#define GMEM_POOL_XS_CAP  48u" in src
    assert "#define GMEM_POOL_XS_EAGER_CAP 48u" in src
    assert "#define GMEM_POOL_XS_LAZY_CAP  (GMEM_POOL_XS_CAP - GMEM_POOL_XS_EAGER_CAP)" in src
    tpi = extract_fn(src, "tex2d_pools_init")
    assert "FS_POOL_XS_EAGER_CAP" in tpi and "FS_POOL_XS_LAZY_CAP" in tpi
    assert "VS_POOL_XS_EAGER_CAP" in tpi and "VS_POOL_XS_LAZY_CAP" in tpi
    assert "GMEM_POOL_XS_EAGER_CAP" in tpi and "GMEM_POOL_XS_LAZY_CAP" in tpi
    assert "fs_lazy[TEX2D_TIER_COUNT]   = { false, true, false, false, false, false };" in tpi
    assert "vs_lazy[TEX2D_TIER_COUNT]   = { false, true, true, false, false, true };" in tpi
    assert "gmem_lazy[TEX2D_TIER_COUNT] = { false, false, false, true, true, false };" in tpi
    assert "rt_recycle_mem1_bytes(" in tex_src
    assert "rt_recycle_pick_lru_victim_mem1(" in tex_src
    m1_alloc = extract_fn(tex_src, "gx2_tex_rt_alloc_prefer_mem1_ex")
    assert "reap_deferred_ring_now(retired, false);" in m1_alloc
    assert m1_alloc.index("reap_deferred_ring_now(retired, false);") < m1_alloc.index("gx2_tex_evict_idle_mem1_rts_ex_on_owner(")
    print("PASS: Wave J P3.2/P3.3 + Wave Q4 C1-C4 + Wave Q5 C1-C6 + Wave Q6 source & hardware-safety invariants")


def run_p32_clear_harness(src: str) -> None:
    pass_rt_defs = extract_between(
        src,
        "#define PASS_RT_CACHE_CAP",
        "} PassRtDbCacheEntry;",
    )
    funcs = "\n\n".join([
        extract_fn(src, "rt_clean_invalidate_all"),
        extract_fn(src, "rt_clean_invalidate_img"),
        extract_fn(src, "rt_clean_invalidate_be"),
        extract_fn(src, "rt_clean_invalidate_be_mip"),
        extract_fn(src, "rt_clean_get_mip_mask"),
        extract_fn(src, "rt_clean_track_add"),
        extract_fn(src, "rt_clean_matches_color"),
        extract_fn(src, "rt_clean_mark_color"),
        extract_fn(src, "rt_clean_matches_depth"),
        extract_fn(src, "rt_clean_mark_depth"),
        extract_fn(src, "is_image_bound_in_last_tex"),
        extract_fn(src, "clear_pipeline_leave"),
        extract_fn(src, "pass_rt_view_hash"),
        extract_fn(src, "pass_rt_cache_slot"),
        extract_fn(src, "pass_rt_resolve_color_cached"),
        extract_fn(src, "pass_rt_resolve_depth_cached"),
        extract_fn(src, "execute_draw_mark_rt_dirty_cold"),
        extract_fn(src, "clear_pipeline_emit_invariant"),
        extract_fn(src, "clear_tri_mark_dirty_post"),
        extract_fn(src, "try_fast_tri_clear_color"),
        extract_fn(src, "try_fast_tri_clear_color_depth"),
        extract_fn(src, "try_fast_tri_clear_depth_stencil"),
        extract_fn(src, "pending_db_can_merge"),
        extract_fn(src, "pending_db_store_or_merge"),
        extract_fn(src, "materialize_pending_clears"),
        extract_fn(src, "rt_cmd_matches_pending"),
        extract_fn(src, "handle_clear_color"),
        extract_fn(src, "handle_clear_depth_stencil"),
        extract_fn(src, "handle_clear_texture"),
        extract_fn(src, "handle_barrier"),
        extract_fn(src, "resolve_one_texture_miss"),
    ])

    harness = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define GX2_PROF 0
#define GX2_PROF_SUBDRAW 0
#define GX2_AA_MODE1X 0u
#define GX2_ENABLE 1
#define GX2_DISABLE 0
#define GX2_FRONT_FACE_CCW 0
#define GX2_POLYGON_MODE_TRIANGLE 2
#define GX2_COMPARE_FUNC_ALWAYS 7
#define GX2_LOGIC_OP_COPY 0xCC
#define GX2_PRIMITIVE_MODE_TRIANGLES 4
#define GX2_STENCIL_FUNCTION_REPLACE 3
#define GX2_RENDER_TARGET_0 0
#define GX2_SURFACE_USE_COLOR_BUFFER 2u
#define GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8 0x1Au
#define GX2_SURFACE_FORMAT_FLOAT_D32 0x11u
#define GX2_SURFACE_FORMAT_UNORM_D24_S8 0x12u
#define GX2_CLEAR_FLAGS_DEPTH 1u
#define GX2_CLEAR_FLAGS_STENCIL 2u
#define GX2_CLEAR_FLAGS_BOTH 3u
#define GX2_INVALIDATE_MODE_COLOR_BUFFER 0x04u
#define GX2_INVALIDATE_MODE_DEPTH_BUFFER 0x08u
#define GX2_INVALIDATE_MODE_TEXTURE      0x10u
#define GX2_INVALIDATE_MODE_UNIFORM_BLOCK 0x20u
#define GX2_TEX_FF_NOT_READY    (1u << 0)
#define GX2_TEX_FF_DIRTY_UPLOAD (1u << 1)
#define GX2_TEX_FF_NEEDS_CLEAR  (1u << 2)
#define GX2_TEX_FF_CB_INVAL     (1u << 4)
#define GX2_TEX_FF_DB_INVAL     (1u << 5)
#define GX2_TEX_FF_ZC_LINEAR    (1u << 6)
#define NVN_TEX_HOST_WINDOW     (1u << 0)

#define DIRTY_VP_SCISSOR  (1u << 0)
#define DIRTY_FETCH       (1u << 1)
#define DIRTY_SHADER_BIND (1u << 2)
#define DIRTY_FF_CMASK    (1u << 3)
#define DIRTY_FF_BLEND    (1u << 4)
#define DIRTY_FF_ATEST    (1u << 5)
#define DIRTY_FF_DS       (1u << 6)
#define DIRTY_FF_POLY     (1u << 7)
#define DRAW_SLOW_PENDING_CLR   (1u << 4)
#define DRAW_SLOW_TARGETS_DIRTY (1u << 5)
#define DRAW_SLOW_RT_DIRTY_TODO (1u << 7)

typedef uint32_t GX2SurfaceFormat;
typedef uint32_t GX2ClearFlags;
typedef uint32_t GX2InvalidateMode;
typedef uint32_t GX2ChannelMask;

typedef struct {
    uint32_t width, height, aa, use;
    GX2SurfaceFormat format;
    void *image;
    uint32_t imageSize;
    void *mipmaps;
    uint32_t mipmapSize;
} GX2Surface;

typedef struct {
    GX2Surface surface;
    uint32_t viewMip, viewFirstSlice, viewNumSlices;
} GX2ColorBuffer;

typedef struct {
    GX2Surface surface;
    uint32_t viewMip, viewFirstSlice, viewNumSlices;
    void *hiZPtr;
    float depthClear;
    uint8_t stencilClear;
} GX2DepthBuffer;

typedef struct { GX2Surface surface; } GX2Texture;
typedef struct { uint32_t dummy; } GX2Sampler;

typedef struct {
    uint32_t setmask, base_level, num_levels, min_layer, num_layers, format;
} NvnTextureView;

typedef struct {
    uint32_t width, height, format, flags;
    void *backend;
} NvnTexture;

typedef struct {
    GX2Texture tex;
    GX2ColorBuffer cb;
    GX2DepthBuffer db;
    uint32_t surf_gen;
    uint32_t levels, layers;
    uint64_t last_used_frame;
    uint64_t last_used_ts;
    uint32_t last_zc_flush_sub;
    bool has_cb, has_db, is_depth, is_rt, gpu_owned, ready;
    bool needs_initial_clear;
    bool cb_inval_dirty, cb_inval_mip_dirty, db_inval_dirty, db_needs_expand;
    uint8_t fast_flags;
    float drs_x, drs_y;
    uint8_t clean_kind, clean_st_val, clean_st_mask, clean_mip;
    uint16_t clean_slice;
    uint32_t clean_raw[4];
    float clean_drs_x, clean_drs_y;
    uint32_t clean_surf_gen;
    const void *clean_image;
} Gx2TexBackend;

typedef struct {
    uint16_t op; uint8_t hdr_sz; uint8_t n_color; uint32_t size;
    uint16_t view_mask; uint8_t has_depth; uint8_t pad0; uint32_t pad1;
} CmdRtRec;

typedef struct {
    NvnTexture *tex[8];
    uint8_t has_view[8];
    NvnTextureView views[8];
    NvnTexture *depth;
    uint8_t has_dview;
    NvnTextureView dview;
} NvnRtRec;

typedef struct {
    NvnTexture *tex;
    uint8_t has_view;
    NvnTextureView view;
    int32_t region[6];
    uint32_t color_u32[4];
} NvnClearTexRec;

typedef struct {
    uint64_t x[8];
    float    f[4];
    uint8_t  extra[256];
} CmdRec;

typedef struct {
    bool has_pak_meta, is_fallback;
    void *vs, *ps;
    uint32_t cbuf_cnt[2];
    uint8_t  cbuf_bind[2][16];
    uint8_t  cbuf_k[2][16];
    struct { uint8_t fs_rscale_bind; } pak;
} Gx2ShaderProg;

typedef struct {
    uint8_t unit, skip;
    uint64_t handle;
    const GX2Texture *gtex;
    const GX2Sampler *gsmp;
    Gx2TexBackend *tb;
    uint32_t vgen, sgen;
    uint32_t fb_nvn_fmt;
    uint8_t fb_kind, is_fb_miss;
} ResolvedTex;

typedef struct { int count; } NvnDescPool;

#define TEX_ID_CACHE_CAP 16u
#define SMP_RESOLVE_CACHE_CAP 16u
typedef struct {
    uint32_t gen, tex_id, pool_gen, surf_gen, vgen;
    NvnDescPool *pool;
    Gx2TexBackend *tb;
    const GX2Texture *gtex;
    bool is_r32f, is_3d;
} TexIdCacheEntry;
typedef struct {
    uint32_t gen, smp_id, pool_gen, sgen;
    NvnDescPool *pool;
    const GX2Sampler *gs, *gs_point;
    bool is_linear;
} SmpResolveCacheEntry;

static TexIdCacheEntry s_tex_id_cache[TEX_ID_CACHE_CAP];
static SmpResolveCacheEntry s_smp_resolve_cache[SMP_RESOLVE_CACHE_CAP];
static uint32_t s_tex_id_cache_gen = 1u, s_smp_cache_gen = 1u;

// PASS_RT_DEFS
static PassRtCbCacheEntry s_pass_rt_cb_cache[PASS_RT_CACHE_CAP];
static PassRtDbCacheEntry s_pass_rt_db_cache[PASS_RT_CACHE_CAP];
static uint32_t s_pass_rt_cache_gen = 1u;

static bool g_gx2_is_real_wiiu __attribute__((unused)) = true;
static bool s_coalesce_staged_dcstore __attribute__((unused)) = true;
static float s_mock_bind_drs = 1.0f;

static struct {
    uint64_t frame_count, submit_ts_cache;
    uint32_t frame_draws, frame_clears, frame_passes;
    bool initialized, ctx_dirty, in_render_pass, drs_enabled;
    float frame_drs_scale;
    void *cas_vbo;
    GX2DepthBuffer tv_db;
} g_gx2;

#define RT_CLEAN_TRACK_CAP 32u
static Gx2TexBackend *s_clean_rts[RT_CLEAN_TRACK_CAP];
static uint16_t       s_clean_rt_mip_mask[RT_CLEAN_TRACK_CAP];
static uint32_t       s_clean_rt_cnt = 0u;
static uint32_t       s_clean_rt_rr  = 0u;

static struct {
    bool render_enable, pass_throttled, pass_has_draw, pass_counted, pass_drew_any;
    bool pass_drs_applied, pass_need_init_clear, targets_dirty;
    bool pass_cb_marked_dirty, pass_db_marked_dirty, pass_rt_dirty_done;
    bool pending_rt_bind;
    int  pending_rt_count;
    const uint8_t *pending_rt_next_p;
    NvnRtRec pending_rt_rec;
    int  rt_count;
    NvnTexture *rt_color[8];
    NvnTexture *rt_depth;
    uint8_t rt_has_dview;
    NvnTextureView rt_dview;
    GX2ColorBuffer *bound_cb[8];
    GX2DepthBuffer *bound_db;
    GX2DepthBuffer  bound_db_val;
    uint32_t        bound_db_sgen;
    float cur_rt_drs_x, cur_rt_drs_y;
    uint8_t ds_state[8];
    uint8_t pending_clr_cb_mask;
    uint8_t pending_clr_cb_is_win[8];
    uint32_t pending_clr_cb_raw[8][4];
    float   pending_clr_cb_col[8][4];
    float   pending_clr_cb_drs_x[8], pending_clr_cb_drs_y[8];
    bool    pending_clr_db;
    uint8_t pending_clr_db_flags;
    uint8_t pending_clr_db_st_val;
    uint8_t pending_clr_db_st_mask;
    float   pending_clr_db_val;
    uint32_t pending_clr_db_bits;
    float   pending_clr_db_drs_x, pending_clr_db_drs_y;
    uint8_t pass_clr_cb_mask;
    GX2ColorBuffer pass_clr_cb[8];
    uint32_t pass_clr_cb_raw[8][4];
    uint8_t pass_clr_cb_cmask[8], pass_clr_cb_type[8];
    float   pass_clr_cb_drs_x[8], pass_clr_cb_drs_y[8];
    bool    pass_clr_db_valid;
    GX2DepthBuffer pass_clr_db;
    uint8_t pass_clr_db_flags, pass_clr_db_st_val, pass_clr_db_st_mask;
    uint32_t pass_clr_db_depth_bits;
    float   pass_clr_db_drs_x, pass_clr_db_drs_y;

    bool in_clear_pipeline;
    const void *last_clear_bound_ubo;
    uint32_t last_clear_w, last_clear_h, last_clear_cmask;

    GX2ColorBuffer last_hw_cb[8];
    bool           last_hw_cb_valid[8];
    GX2DepthBuffer last_hw_db;
    bool           last_hw_db_valid;
    int            last_gpr_tier;
    bool           vp_cached, scissor_cached;
    bool           last_hw_ds_only_valid, last_hw_poly_valid, last_hw_atest_valid;
    bool           last_hw_color_ctrl_valid, last_hw_cmask_valid;
    void          *last_fs, *last_vs, *last_ps;
    uint32_t       last_missing_attrib_mask;
    struct { const void *ptr; uint64_t guest_addr; } last_vbo[16];
    uint16_t       last_vbo_live_mask, last_vbo_noncoh_mask;
    uint32_t       dirty_vbo_mask;
    struct { const void *ptr; uint32_t size; const uint8_t *guest_src; uint64_t guest_sz; } last_ubo[2][16];
    uint16_t       last_ubo_live_mask[2], last_ubo_noncoh_mask[2];
    const Gx2ShaderProg *last_bound_sp;
    uint32_t       dirty_ubo_mask[2];
    float          last_rscale_x;
    uint32_t       dirty_flags, draw_slow_flags;
    void          *zero_ubo;
    NvnDescPool   *tex_pool, *smp_pool;
    uint32_t       cur_tex_pool_gen, cur_smp_pool_gen;
    const GX2Texture *last_tex[2][16];
    uint32_t       rt_bound_tex_mask[2];
} s_st;

// Telemetry counters for assertions
static unsigned cnt_vp, cnt_scissor, cnt_ds_only, cnt_ds_full, cnt_stencil_mask, cnt_color_ctrl, cnt_cmask;
static unsigned cnt_poly, cnt_draw, cnt_set_cb, cnt_set_db, cnt_clear_color_hw, cnt_clear_ds_hw;
static unsigned cnt_gx2_inval, cnt_ensure_cb, cnt_ensure_db, cnt_ensure_pending_rt;
static unsigned cnt_inval_last_tex, cnt_ensure_gpu_readable, cnt_resolve_cold, cnt_init_clear;
static float    last_vp_w, last_vp_h;
static uint32_t last_cmask0;
static uint32_t last_st_mask, last_st_val;
static GX2ClearFlags last_hw_ds_flags;
static bool     mock_drs_3d = false;
static uint8_t  mock_clear_ubo[256];
static Gx2ShaderProg mock_csp = { .vs = (void *)0x1111, .ps = (void *)0x2222 };

static void reset_counts(void) {
    cnt_vp = cnt_scissor = cnt_ds_only = cnt_ds_full = cnt_stencil_mask = cnt_color_ctrl = cnt_cmask = 0u;
    cnt_poly = cnt_draw = cnt_set_cb = cnt_set_db = cnt_clear_color_hw = cnt_clear_ds_hw = 0u;
    cnt_gx2_inval = cnt_ensure_cb = cnt_ensure_db = cnt_ensure_pending_rt = 0u;
    cnt_inval_last_tex = cnt_ensure_gpu_readable = cnt_resolve_cold = cnt_init_clear = 0u;
}
static void upd_ubo_flush_dirty(void) {}
static void static_ubo_on_barrier(void) {}
static void expand_depth_if_needed(Gx2TexBackend *b) { b->db_needs_expand = false; b->db_inval_dirty = false; }

static bool acnh_render_trace_active(void) { return false; }
static void acnh_render_trace_emit(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t e, const void *p, size_t n) {
    (void)a;(void)b;(void)c;(void)d;(void)e;(void)p;(void)n;
}
static bool nvn_format_is_depth(uint32_t f) { return f == 0x32u || f == 0x33u; }
static bool nvn_format_has_stencil(uint32_t f) { return f == 0x33u; }
static bool clear_cb_format_supported(GX2SurfaceFormat f) { return f == GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8; }
static bool clear_db_format_supported(GX2SurfaceFormat f) { return f == GX2_SURFACE_FORMAT_FLOAT_D32 || f == GX2_SURFACE_FORMAT_UNORM_D24_S8; }
static Gx2ShaderProg *gx2_shader_get_clear_color(void) { return &mock_csp; }
static void *gx2_fetch_shader_get_fs_tri(void) { return (void *)0x3333; }
static uint8_t *clear_color_ubo_get(const uint32_t cbits[4], bool *used_ring) {
    (void)cbits; *used_ring = false; return mock_clear_ubo;
}
static void gx2_restore_context_state(void) { g_gx2.ctx_dirty = false; }
static void gx2_set_default_shader_mode(void) {}
static void ubo_ring_flush_dirty_fast(void) {}
static void apply_current_rt_drs(void) {}
static void reset_pass_clear_tracking(void) { s_st.pass_clr_cb_mask = 0u; s_st.pass_clr_db_valid = false; }
static void gx2_replay_end_active_pass(void) { g_gx2.in_render_pass = false; }
static void gx2_tex_ensure_initial_clear(Gx2TexBackend *b) {
    cnt_init_clear++;
    b->needs_initial_clear = false;
    g_gx2.ctx_dirty = true;
}
static void refresh_pass_need_init_clear(void) { s_st.pass_need_init_clear = false; }
static bool pass_throttle_is_skipping_tex(const NvnTexture *t, bool d, const NvnTextureView *v) { (void)t;(void)d;(void)v; return false; }
static bool rt_is_drs_3d_scene(const NvnRtRec *rt, int n, const uint8_t *next_p) {
    (void)rt; (void)n; (void)next_p; return mock_drs_3d;
}
static void clear_compute_eff_rect(uint32_t w, uint32_t h, uint32_t mip, bool use_drs, float dx, float dy, uint32_t *ow, uint32_t *oh) {
    uint32_t ew = (w >> mip) ? (w >> mip) : 1u;
    uint32_t eh = (h >> mip) ? (h >> mip) : 1u;
    if (use_drs) { ew = (uint32_t)(ew * dx + 0.5f); eh = (uint32_t)(eh * dy + 0.5f); }
    *ow = ew ? ew : 1u;
    *oh = eh ? eh : 1u;
}
static bool gx2_cb_same(const GX2ColorBuffer *a, const GX2ColorBuffer *b) { return memcmp(a, b, sizeof *a) == 0; }
static bool gx2_db_same(const GX2DepthBuffer *a, const GX2DepthBuffer *b) { return memcmp(a, b, sizeof *a) == 0; }
static void gx2_tb_set_drs(Gx2TexBackend *b, float dx, float dy) { b->drs_x = dx; b->drs_y = dy; }
static void gx2_tex_sync_fast_flags(Gx2TexBackend *b) {
    uint8_t ff = 0u;
    if (!b->ready) ff |= GX2_TEX_FF_NOT_READY;
    if (b->needs_initial_clear) ff |= GX2_TEX_FF_NEEDS_CLEAR;
    if (b->cb_inval_dirty) ff |= GX2_TEX_FF_CB_INVAL;
    if (b->db_inval_dirty) ff |= GX2_TEX_FF_DB_INVAL;
    b->fast_flags = ff;
}
static void sync_draw_slow_flags(void) {
    uint32_t f = 0u;
    if (s_st.pending_clr_cb_mask || s_st.pending_clr_db) f |= DRAW_SLOW_PENDING_CLR;
    if (!g_gx2.in_render_pass || s_st.targets_dirty || g_gx2.ctx_dirty) f |= DRAW_SLOW_TARGETS_DIRTY;
    s_st.draw_slow_flags = f;
}
static void gx2_replay_invalidate_state_cache(void) {
    reset_pass_clear_tracking();
    sync_draw_slow_flags();
}
static void invalidate_last_tex_for_image(const void *img) { (void)img; cnt_inval_last_tex++; }
static void ensure_tex_gpu_readable(Gx2TexBackend *tb) {
    cnt_ensure_gpu_readable++;
    tb->cb_inval_dirty = false;
    tb->db_inval_dirty = false;
    gx2_tex_sync_fast_flags(tb);
}
static const GX2Sampler *gx2_sampler_get_3d_linear(void) { return NULL; }
static bool resolve_one_texture_cold(int s, uint32_t u, uint64_t h, uint32_t cs, bool tq, bool sq, ResolvedTex *o) {
    (void)s;(void)u;(void)h;(void)cs;(void)tq;(void)sq;(void)o;
    cnt_resolve_cold++;
    return false;
}

static GX2ColorBuffer *gx2_tex_ensure_color_target(NvnTexture *t, const NvnTextureView *v) {
    cnt_ensure_cb++;
    Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
    if (!b) return NULL;
    b->cb.viewMip = (v && (v->setmask & 1u)) ? v->base_level : 0u;
    b->cb.viewFirstSlice = (v && (v->setmask & 2u)) ? v->min_layer : 0u;
    return &b->cb;
}
static GX2DepthBuffer *gx2_tex_ensure_depth_target(NvnTexture *t, const NvnTextureView *v) {
    cnt_ensure_db++;
    Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
    if (!b) return NULL;
    b->db.viewMip = (v && (v->setmask & 1u)) ? v->base_level : 0u;
    b->db.viewFirstSlice = (v && (v->setmask & 2u)) ? v->min_layer : 0u;
    return &b->db;
}

static void GX2SetPolygonControl(int a,int b,int c,int d,int e,int f,int g,int h,int i) {
    (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i; cnt_poly++;
}
static void GX2SetAlphaTest(int a,int b,float c) { (void)a;(void)b;(void)c; }
static void GX2SetFetchShader(void *p) { (void)p; }
static void GX2SetVertexShader(void *p) { (void)p; }
static void GX2SetPixelShader(void *p) { (void)p; }
static void GX2SetAttribBuffer(uint32_t a,uint32_t b,uint32_t c,void *d) { (void)a;(void)b;(void)c;(void)d; }
static void GX2SetPixelUniformBlock(uint32_t a,uint32_t b,void *c) { (void)a;(void)b;(void)c; }
static void GX2SetColorBuffer(GX2ColorBuffer *cb, int t) { (void)cb;(void)t; cnt_set_cb++; }
static void GX2SetDepthBuffer(GX2DepthBuffer *db) { (void)db; cnt_set_db++; }
static void GX2SetViewport(float x,float y,float w,float h,float zn,float zf) {
    (void)x;(void)y;(void)zn;(void)zf; last_vp_w = w; last_vp_h = h; cnt_vp++;
}
static void GX2SetScissor(uint32_t x,uint32_t y,uint32_t w,uint32_t h) { (void)x;(void)y;(void)w;(void)h; cnt_scissor++; }
static void GX2SetDepthOnlyControl(int a,int b,int c) { (void)a;(void)b;(void)c; cnt_ds_only++; }
static void GX2SetDepthStencilControl(int a,int b,int c,int d,int e,int f,int g,int h,int i,int j,int k,int l,int m) {
    (void)a;(void)b;(void)c;(void)d;(void)e;(void)f;(void)g;(void)h;(void)i;(void)j;(void)k;(void)l;(void)m; cnt_ds_full++;
}
static void GX2SetStencilMask(uint32_t a,uint32_t b,uint32_t c,uint32_t d,uint32_t e,uint32_t f) {
    (void)a;(void)d;(void)e;(void)f; last_st_mask = b; last_st_val = c; cnt_stencil_mask++;
}
static void GX2SetColorControl(int a,uint32_t b,int c,int d) { (void)a;(void)b;(void)c;(void)d; cnt_color_ctrl++; }
static void GX2SetTargetChannelMasks(GX2ChannelMask m0,GX2ChannelMask m1,GX2ChannelMask m2,GX2ChannelMask m3,
                                     GX2ChannelMask m4,GX2ChannelMask m5,GX2ChannelMask m6,GX2ChannelMask m7) {
    (void)m1;(void)m2;(void)m3;(void)m4;(void)m5;(void)m6;(void)m7; last_cmask0 = m0; cnt_cmask++;
}
static void GX2DrawEx(int mode, uint32_t cnt, uint32_t first, uint32_t inst) {
    (void)mode;(void)cnt;(void)first;(void)inst; cnt_draw++;
}
static void GX2ClearColor(GX2ColorBuffer *cb, float r, float g, float b, float a) {
    (void)cb;(void)r;(void)g;(void)b;(void)a; cnt_clear_color_hw++;
}
static void GX2ClearDepthStencilEx(GX2DepthBuffer *db, float d, uint8_t s, GX2ClearFlags f) {
    (void)db;(void)d;(void)s; last_hw_ds_flags = f; cnt_clear_ds_hw++;
}
static void GX2Invalidate(GX2InvalidateMode m, void *p, uint32_t sz) {
    (void)m;(void)p;(void)sz; cnt_gx2_inval++;
}

static void ensure_pending_rt_bound_cold(void) {
    if (!s_st.pending_rt_bind) return;
    cnt_ensure_pending_rt++;
    s_st.pending_rt_bind = false;
    s_st.cur_rt_drs_x = s_mock_bind_drs;
    s_st.cur_rt_drs_y = s_mock_bind_drs;
    for (int i = 0; i < s_st.pending_rt_count && i < 8; i++) {
        if (s_st.pending_clr_cb_mask & (uint8_t)(1u << i)) {
            s_st.pending_clr_cb_drs_x[i] = s_mock_bind_drs;
            s_st.pending_clr_cb_drs_y[i] = s_mock_bind_drs;
        }
        s_st.rt_color[i] = s_st.pending_rt_rec.tex[i];
        s_st.bound_cb[i] = s_st.rt_color[i] ? &((Gx2TexBackend *)s_st.rt_color[i]->backend)->cb : NULL;
    }
    s_st.rt_count = s_st.pending_rt_count;
    s_st.rt_depth = s_st.pending_rt_rec.depth;
    s_st.bound_db = s_st.rt_depth ? &((Gx2TexBackend *)s_st.rt_depth->backend)->db : NULL;
    if (s_st.pending_clr_db) {
        s_st.pending_clr_db_drs_x = s_mock_bind_drs;
        s_st.pending_clr_db_drs_y = s_mock_bind_drs;
    }
    sync_draw_slow_flags();
}

// EXTRACTED_FUNCS

static void init_color_tex(NvnTexture *t, Gx2TexBackend *b, uint32_t w, uint32_t h, void *img) {
    memset(t, 0, sizeof *t);
    memset(b, 0, sizeof *b);
    t->width = w; t->height = h; t->format = 0x25u; t->backend = b;
    b->surf_gen = 7u; b->levels = 1u; b->layers = 1u;
    b->has_cb = true; b->is_depth = false; b->is_rt = true; b->ready = true;
    b->tex.surface.width = w; b->tex.surface.height = h;
    b->tex.surface.use = GX2_SURFACE_USE_COLOR_BUFFER;
    b->tex.surface.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    b->tex.surface.image = img; b->tex.surface.imageSize = w * h * 4u;
    b->cb.surface = b->tex.surface;
    b->cb.viewNumSlices = 1u;
    gx2_tex_sync_fast_flags(b);
}

static void init_depth_tex(NvnTexture *t, Gx2TexBackend *b, uint32_t w, uint32_t h, void *img) {
    memset(t, 0, sizeof *t);
    memset(b, 0, sizeof *b);
    t->width = w; t->height = h; t->format = 0x32u; t->backend = b;
    b->surf_gen = 9u; b->levels = 1u; b->layers = 1u;
    b->has_db = true; b->is_depth = true; b->is_rt = true; b->ready = true;
    b->tex.surface.width = w; b->tex.surface.height = h;
    b->tex.surface.format = GX2_SURFACE_FORMAT_FLOAT_D32;
    b->tex.surface.image = img; b->tex.surface.imageSize = w * h * 4u;
    b->db.surface = b->tex.surface;
    b->db.viewNumSlices = 1u;
    b->db.hiZPtr = NULL;
    gx2_tex_sync_fast_flags(b);
}

int main(void) {
    static uint8_t img_a[64], img_b[64], img_d[64], zero_ubo_mem[256], cas_vbo_mem[64];
    g_gx2.cas_vbo = cas_vbo_mem;
    g_gx2.frame_count = 10u;
    s_st.render_enable = true;
    s_st.zero_ubo = zero_ubo_mem;

    NvnTexture col_a, col_b, dep_d;
    Gx2TexBackend be_a, be_b, be_d;
    init_color_tex(&col_a, &be_a, 1280u, 720u, img_a);
    init_color_tex(&col_b, &be_b,  640u, 360u, img_b);
    init_depth_tex(&dep_d, &be_d, 1280u, 720u, img_d);

    // === TEST P3.2a: handle_clear_texture pass-RT cache + lazy CB/DB inval + last_hw_cb_valid[0] ===
    reset_counts();
    CmdRec rec;
    memset(&rec, 0, sizeof rec);
    NvnClearTexRec *ct = (NvnClearTexRec *)rec.extra;
    ct->tex = &col_a;
    handle_clear_texture(&rec);
    assert(cnt_ensure_cb == 1u);
    assert(cnt_gx2_inval == 0u); // ZERO eager GX2Invalidate(CB|TEX)!
    assert(be_a.cb_inval_dirty == true);
    assert((be_a.fast_flags & GX2_TEX_FF_CB_INVAL) != 0u);
    assert(cnt_inval_last_tex == 1u);
    assert(s_st.last_hw_cb_valid[0] == true); // P3.2a: preserved!
    assert(gx2_cb_same(&s_st.last_hw_cb[0], &be_a.cb));
    assert(s_st.targets_dirty == true);
    assert((s_st.dirty_flags & DIRTY_FF_POLY) != 0u);

    // Second IDENTICAL handle_clear_texture on col_a MUST hit s_pass_rt_cb_cache AND elide GPU clear (Wave Q6)!
    handle_clear_texture(&rec);
    assert(cnt_ensure_cb == 1u);
    assert(cnt_gx2_inval == 0u);
    assert(cnt_draw == 1u); // Wave Q6: identical color clear elided via rt_clean_matches_color()!
    // Changing clear color hits s_pass_rt_cb_cache, executes draw #2, and skips all 5 GX2 state calls (P3.2c)!
    ct->color_u32[0] = 0x3F000000u;
    handle_clear_texture(&rec);
    assert(cnt_ensure_cb == 1u);
    assert(cnt_gx2_inval == 0u);
    assert(cnt_vp == 1u && cnt_scissor == 1u && cnt_ds_only == 1u && cnt_color_ctrl == 1u && cnt_cmask == 1u);
    assert(cnt_draw == 2u);

    // Verify resolve_one_texture_miss() lazily flushes be_a.cb_inval_dirty via ensure_tex_gpu_readable()!
    NvnDescPool tp = { .count = 16 }, sp_pool = { .count = 16 };
    GX2Sampler smp_obj = { 1 };
    s_st.tex_pool = &tp; s_st.smp_pool = &sp_pool;
    s_st.cur_tex_pool_gen = 2u; s_st.cur_smp_pool_gen = 2u;
    s_tex_id_cache[3] = (TexIdCacheEntry){
        .gen = s_tex_id_cache_gen, .tex_id = 3u, .pool_gen = 2u, .surf_gen = be_a.surf_gen,
        .vgen = 4u, .pool = &tp, .tb = &be_a, .gtex = &be_a.tex, .is_r32f = false, .is_3d = false,
    };
    s_smp_resolve_cache[5] = (SmpResolveCacheEntry){
        .gen = s_smp_cache_gen, .smp_id = 5u, .pool_gen = 2u, .sgen = 6u,
        .pool = &sp_pool, .gs = &smp_obj, .gs_point = &smp_obj, .is_linear = false,
    };
    ResolvedTex rt_out;
    uint64_t h = 3ull | (5ull << 20);
    assert(resolve_one_texture_miss(1, 0u, h, 1u, true, true, &rt_out));
    assert(cnt_resolve_cold == 0u);
    assert(cnt_ensure_gpu_readable == 1u);
    assert(be_a.cb_inval_dirty == false);
    assert((be_a.fast_flags & GX2_TEX_FF_CB_INVAL) == 0u);

    // Depth handle_clear_texture: pass-RT cache + lazy db_inval_dirty + Wave Q6 clean elision
    reset_counts();
    memset(&rec, 0, sizeof rec);
    ct = (NvnClearTexRec *)rec.extra;
    ct->tex = &dep_d;
    handle_clear_texture(&rec);
    assert(cnt_ensure_db == 1u);
    assert(cnt_gx2_inval == 0u);
    assert(be_d.db_inval_dirty == true);
    assert((be_d.fast_flags & GX2_TEX_FF_DB_INVAL) != 0u);
    assert(cnt_inval_last_tex == 1u);
    assert(cnt_draw == 1u);
    // Identical depth clear MUST hit s_pass_rt_db_cache AND elide GPU clear (Wave Q6)!
    handle_clear_texture(&rec);
    assert(cnt_ensure_db == 1u);
    assert(cnt_gx2_inval == 0u);
    assert(cnt_draw == 1u);
    // Changing depth clear value re-clears cleanly!
    ct->color_u32[0] = 0x3F800000u; // 1.0f
    handle_clear_texture(&rec);
    assert(cnt_ensure_db == 1u && cnt_draw == 2u);

    // === TEST Wave Q6: 16-bit clean_mip_mask multi-mip chain elision & per-mip dirtying ===
    clear_pipeline_leave();
    rt_clean_invalidate_all();
    static uint8_t img_m[64], img_m_mips[64];
    NvnTexture col_m;
    Gx2TexBackend be_m;
    init_color_tex(&col_m, &be_m, 256u, 256u, img_m);
    be_m.levels = 4u;
    be_m.tex.surface.mipmaps = img_m_mips; be_m.tex.surface.mipmapSize = sizeof img_m_mips;
    be_m.cb.surface.mipmaps  = img_m_mips; be_m.cb.surface.mipmapSize  = sizeof img_m_mips;
    reset_counts();
    for (uint32_t m = 0u; m < 4u; m++) {
        memset(&rec, 0, sizeof rec);
        ct = (NvnClearTexRec *)rec.extra;
        ct->tex = &col_m;
        ct->has_view = 1u;
        ct->view.setmask = 1u;
        ct->view.base_level = m;
        ct->view.num_levels = 1u;
        ct->color_u32[0] = 0x3E800000u; // 0.25f
        handle_clear_texture(&rec);
    }
    assert(cnt_draw == 4u);
    assert(rt_clean_get_mip_mask(&be_m) == 0x0Fu);
    // Re-clear all 4 mips with identical color -> ALL 4 ELIDED (0 draws)!
    for (uint32_t m = 0u; m < 4u; m++) {
        memset(&rec, 0, sizeof rec);
        ct = (NvnClearTexRec *)rec.extra;
        ct->tex = &col_m;
        ct->has_view = 1u;
        ct->view.setmask = 1u;
        ct->view.base_level = m;
        ct->view.num_levels = 1u;
        ct->color_u32[0] = 0x3E800000u;
        handle_clear_texture(&rec);
    }
    assert(cnt_draw == 4u);
    // Draw into mip 0 -> ONLY mip 0 cleared from clean_mip_mask; mips 1..3 remain clean!
    be_m.cb.viewMip = 0u;
    s_st.rt_count = 1;
    s_st.rt_color[0] = &col_m;
    s_st.bound_cb[0] = &be_m.cb;
    s_st.rt_depth = NULL;
    s_st.bound_db = NULL;
    s_st.pass_cb_marked_dirty = false;
    s_st.pass_db_marked_dirty = false;
    s_st.pass_rt_dirty_done   = false;
    execute_draw_mark_rt_dirty_cold();
    assert(be_m.clean_kind == 1u);
    assert(rt_clean_get_mip_mask(&be_m) == 0x0Eu);
    // Re-clear mip 1 -> STILL ELIDED; re-clear mip 0 -> EXECUTES and restores mask 0x0F!
    memset(&rec, 0, sizeof rec);
    ct = (NvnClearTexRec *)rec.extra;
    ct->tex = &col_m; ct->has_view = 1u; ct->view.setmask = 1u; ct->view.base_level = 1u; ct->view.num_levels = 1u;
    ct->color_u32[0] = 0x3E800000u;
    handle_clear_texture(&rec);
    assert(cnt_draw == 4u);
    ct->view.base_level = 0u;
    handle_clear_texture(&rec);
    assert(cnt_draw == 5u && rt_clean_get_mip_mask(&be_m) == 0x0Fu);
    // Clearing mip 2 with a DIFFERENT color wipes old-color mask to ONLY bit 2!
    ct->view.base_level = 2u;
    ct->color_u32[0] = 0x3F400000u; // 0.75f
    handle_clear_texture(&rec);
    assert(cnt_draw == 6u && rt_clean_get_mip_mask(&be_m) == 0x04u);
    s_st.rt_count = 0; s_st.rt_color[0] = NULL; s_st.bound_cb[0] = NULL;
    rt_clean_invalidate_all();

    // === TEST P3.2c: try_fast_tri_clear_color state caching across size/cmask/depth/leave ===
    clear_pipeline_leave();
    reset_counts();
    float col_v[4] = { 0.1f, 0.2f, 0.3f, 1.0f };
    // Clear 1 (1280x720, cmask=0xF): emits all 5
    assert(try_fast_tri_clear_color(&be_a.cb, 0, col_v, 0xFu, false, 1.0f, 1.0f));
    assert(cnt_vp == 1u && cnt_scissor == 1u && cnt_ds_only == 1u && cnt_color_ctrl == 1u && cnt_cmask == 1u && cnt_poly == 1u);
    // Clear 2 (1280x720, cmask=0xF): emits ZERO of the 5 + ZERO poly!
    assert(try_fast_tri_clear_color(&be_a.cb, 0, col_v, 0xFu, false, 1.0f, 1.0f));
    assert(cnt_vp == 1u && cnt_scissor == 1u && cnt_ds_only == 1u && cnt_color_ctrl == 1u && cnt_cmask == 1u && cnt_poly == 1u);
    // Clear 3 (640x360, cmask=0xF): emits ONLY vp+scissor (+1 each), NOT ds/color_ctrl/cmask!
    assert(try_fast_tri_clear_color(&be_b.cb, 0, col_v, 0xFu, false, 1.0f, 1.0f));
    assert(cnt_vp == 2u && cnt_scissor == 2u && cnt_ds_only == 1u && cnt_color_ctrl == 1u && cnt_cmask == 1u);
    // Clear 4 (640x360, cmask=0x7): emits ONLY cmask (+1), NOT vp/scissor/ds/color_ctrl!
    assert(try_fast_tri_clear_color(&be_b.cb, 0, col_v, 0x7u, false, 1.0f, 1.0f));
    assert(cnt_vp == 2u && cnt_scissor == 2u && cnt_ds_only == 1u && cnt_color_ctrl == 1u && cnt_cmask == 2u && last_cmask0 == 0x7u);
    // Depth clear invalidates last_clear_w while keeping in_clear_pipeline == true
    assert(try_fast_tri_clear_depth_stencil(&be_d.db, true, 1.0f, true, 0u, 0u, false, 1.0f, 1.0f, NULL));
    assert(s_st.in_clear_pipeline == true && s_st.last_clear_w == 0u);
    // Clear 5 (640x360, cmask=0x7): re-emits all 5 color-clear states cleanly!
    unsigned vp_b = cnt_vp, sc_b = cnt_scissor, ds_b = cnt_ds_only, cc_b = cnt_color_ctrl, cm_b = cnt_cmask;
    assert(try_fast_tri_clear_color(&be_b.cb, 0, col_v, 0x7u, false, 1.0f, 1.0f));
    assert(cnt_vp == vp_b + 1u && cnt_scissor == sc_b + 1u && cnt_ds_only == ds_b + 1u &&
           cnt_color_ctrl == cc_b + 1u && cnt_cmask == cm_b + 1u);
    // clear_pipeline_leave() resets everything -> Clear 6 re-emits all 5 + invariant poly!
    clear_pipeline_leave();
    assert(!s_st.in_clear_pipeline && s_st.last_clear_w == 0u && s_st.last_clear_h == 0u && s_st.last_clear_cmask == 0u);
    vp_b = cnt_vp; sc_b = cnt_scissor; ds_b = cnt_ds_only; cc_b = cnt_color_ctrl; cm_b = cnt_cmask;
    unsigned poly_b = cnt_poly;
    assert(try_fast_tri_clear_color(&be_b.cb, 0, col_v, 0x7u, false, 1.0f, 1.0f));
    assert(cnt_vp == vp_b + 1u && cnt_scissor == sc_b + 1u && cnt_ds_only == ds_b + 1u &&
           cnt_color_ctrl == cc_b + 1u && cnt_cmask == cm_b + 1u && cnt_poly == poly_b + 1u);

    // === TEST P3.2b: Defer color + depth clears BEFORE ensure_pending_rt_bound_cold() ===
    clear_pipeline_leave();
    reset_counts();
    s_st.pending_rt_bind = true;
    s_st.pending_rt_count = 1;
    memset(&s_st.pending_rt_rec, 0, sizeof s_st.pending_rt_rec);
    s_st.pending_rt_rec.tex[0] = &col_a;
    s_st.pending_rt_rec.depth  = &dep_d;
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    s_st.pending_clr_cb_mask = 0u;
    s_st.pending_clr_db = false;
    s_mock_bind_drs = 0.75f;

    CmdRec cc_rec;
    memset(&cc_rec, 0, sizeof cc_rec);
    cc_rec.x[0] = 0u; cc_rec.x[2] = 0xFu; cc_rec.x[5] = 0u; // slot 0, cmask=0xF, float
    memcpy(cc_rec.extra, col_v, 16u);
    handle_clear_color(&cc_rec);
    assert(cnt_ensure_pending_rt == 0u); // DEFERRED without binding RTs!
    assert(s_st.pending_rt_bind == true);
    assert(s_st.pending_clr_cb_mask == 1u);

    CmdRec cd_rec;
    memset(&cd_rec, 0, sizeof cd_rec);
    cd_rec.x[0] = 1u; cd_rec.x[1] = 0u; cd_rec.x[2] = 0u; cd_rec.f[0] = 1.0f; // depth-only
    handle_clear_depth_stencil(&cd_rec);
    assert(cnt_ensure_pending_rt == 0u); // STILL deferred without binding RTs!
    assert(s_st.pending_rt_bind == true);
    assert(s_st.pending_clr_db == true);
    assert(cnt_draw == 0u);

    // Materialize: binds RTs ONCE, patches DRS to 0.75f, and fuses Color0 + Depth into ONE draw!
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(cnt_ensure_pending_rt == 1u);
    assert(s_st.pending_rt_bind == false);
    assert(cnt_draw == 1u); // Fused Color0+Depth in 1 GX2DrawEx!
    assert(last_vp_w == 960.0f && last_vp_h == 540.0f); // Patched 0.75x DRS!

    // Non-deferrable partial cmask clear MUST call ensure_pending_rt_bound_cold() immediately!
    reset_counts();
    s_st.pending_rt_bind = true;
    s_st.pass_clr_cb_mask = 0u;
    cc_rec.x[2] = 0x7u; // partial RGB cmask -> non-deferrable
    handle_clear_color(&cc_rec);
    assert(cnt_ensure_pending_rt == 1u);
    assert(s_st.pending_rt_bind == false);
    assert(cnt_draw == 1u);

    // === TEST Wave Q4 C1: D24S8 deferral + Color0+D24S8 fusion in ONE draw (ignoring stale scissor!) ===
    clear_pipeline_leave();
    rt_clean_invalidate_all();
    reset_counts();
    dep_d.format = 0x33u; // D24S8
    be_d.db.surface.format = GX2_SURFACE_FORMAT_UNORM_D24_S8;
    be_d.db.hiZPtr = NULL;
    s_st.pending_rt_bind = true;
    s_st.pending_rt_count = 1;
    s_st.pending_rt_rec.tex[0] = &col_a;
    s_st.pending_rt_rec.depth  = &dep_d;
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    s_st.pending_clr_cb_mask = 0u;
    s_st.pending_clr_db = false;
    s_mock_bind_drs = 1.0f;

    cc_rec.x[2] = 0xFu;
    handle_clear_color(&cc_rec);
    assert(cnt_ensure_pending_rt == 0u);
    assert(s_st.pending_clr_cb_mask == 1u);

    cd_rec.x[0] = 1u; cd_rec.x[1] = 0x5Au; cd_rec.x[2] = 0xFFu; cd_rec.f[0] = 1.0f; // D24S8 BOTH
    handle_clear_depth_stencil(&cd_rec);
    assert(cnt_ensure_pending_rt == 0u); // DEFERRED without binding RTs!
    assert(s_st.pending_rt_bind == true);
    assert(s_st.pending_clr_db == true);
    assert(s_st.pending_clr_db_flags == GX2_CLEAR_FLAGS_BOTH);
    assert(s_st.pending_clr_db_st_val == 0x5Au && s_st.pending_clr_db_st_mask == 0xFFu);
    assert(cnt_draw == 0u);

    // Materialize fuses Color0 + D24S8 into ONE GX2DrawEx with GX2SetDepthStencilControl + GX2SetStencilMask!
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(cnt_ensure_pending_rt == 1u);
    assert(cnt_draw == 1u);
    assert(cnt_ds_full == 1u && cnt_stencil_mask == 1u);
    assert(last_st_val == 0x5Au && last_st_mask == 0xFFu);
    assert(be_a.clean_kind == 1u && be_d.clean_kind == 2u);

    // === TEST Wave Q4 C1 + Q5 C4: Pre-bind clean-RT elision (0 RT binds AND 0 draws!) ===
    reset_counts();
    s_st.pending_rt_bind = true;
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    handle_clear_color(&cc_rec);
    handle_clear_depth_stencil(&cd_rec);
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(cnt_ensure_pending_rt == 0u); // Q5 C4: elided RT bind BEFORE ensure_pending_rt_bound_cold()!
    assert(cnt_draw == 0u && cnt_clear_color_hw == 0u && cnt_clear_ds_hw == 0u);

    // Partial clean (color clean, depth dirty): binds once, elides color, clears ONLY depth!
    rt_clean_invalidate_be(&be_d);
    reset_counts();
    s_st.pending_rt_bind = true;
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    handle_clear_color(&cc_rec);
    handle_clear_depth_stencil(&cd_rec);
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(cnt_ensure_pending_rt == 1u);
    assert(cnt_draw == 1u); // Depth-only clear (color0 stayed elided!)
    assert(be_a.clean_kind == 1u && be_d.clean_kind == 2u);

    // DRS mismatch (RT clean at 1.0x, active DRS 0.75x): MUST NOT false-elide!
    g_gx2.drs_enabled = true; g_gx2.frame_drs_scale = 0.75f; mock_drs_3d = true; s_mock_bind_drs = 0.75f;
    reset_counts();
    s_st.pending_rt_bind = true;
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    handle_clear_color(&cc_rec);
    handle_clear_depth_stencil(&cd_rec);
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(cnt_ensure_pending_rt == 1u && cnt_draw == 1u);
    g_gx2.drs_enabled = false; g_gx2.frame_drs_scale = 1.0f; mock_drs_3d = false; s_mock_bind_drs = 1.0f;
    // Restore 1.0x clean state for view-format & draw-dirty tests below
    rt_clean_invalidate_all();
    s_st.pending_rt_bind = true; s_st.pass_has_draw = false; s_st.pass_clr_cb_mask = 0u; s_st.pass_clr_db_valid = false;
    handle_clear_color(&cc_rec); handle_clear_depth_stencil(&cd_rec);
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(be_a.clean_kind == 1u && be_d.clean_kind == 2u);

    // Depth view format reinterpret (setmask & 4, format != depth->format): MUST NOT pre-bind elide!
    reset_counts();
    s_st.pending_rt_bind = true;
    s_st.pending_rt_rec.has_dview = 1u;
    s_st.pending_rt_rec.dview.setmask = 4u;
    s_st.pending_rt_rec.dview.format  = 0x32u; // differs from dep_d.format (0x33u)
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    handle_clear_depth_stencil(&cd_rec);
    materialize_pending_clears(0u, s_st.pending_clr_db);
    assert(cnt_ensure_pending_rt == 1u);
    s_st.pending_rt_rec.has_dview = 0u;
    memset(&s_st.pending_rt_rec.dview, 0, sizeof s_st.pending_rt_rec.dview);

    // Draw marks CB+DB dirty (clean_kind = 0) -> next clear MUST execute!
    s_st.pass_cb_marked_dirty = false;
    s_st.pass_db_marked_dirty = false;
    s_st.pass_rt_dirty_done   = false;
    s_st.ds_state[0] = 1u; s_st.ds_state[1] = 1u; // depth test + write
    execute_draw_mark_rt_dirty_cold();
    assert(be_a.clean_kind == 0u && be_d.clean_kind == 0u);
    reset_counts();
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    handle_clear_color(&cc_rec);
    handle_clear_depth_stencil(&cd_rec);
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(cnt_draw == 1u);
    assert(be_a.clean_kind == 1u && be_d.clean_kind == 2u);

    // Copy-dest image invalidation + surf_gen bump invalidates clean state!
    rt_clean_invalidate_img(img_a);
    assert(be_a.clean_kind == 0u && be_d.clean_kind == 2u);
    be_d.surf_gen++;
    reset_counts();
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    handle_clear_color(&cc_rec);
    handle_clear_depth_stencil(&cd_rec);
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(cnt_draw == 1u); // Neither was clean!

    // === TEST Wave Q4 C1: HiZ deferral & duplicate overwrite coalescing (1 HW clear instead of 2) ===
    static uint8_t hiz_mem[64];
    rt_clean_invalidate_all();
    reset_counts();
    be_d.db.hiZPtr = hiz_mem;
    s_st.pending_rt_bind = true;
    s_st.pending_rt_count = 0;
    s_st.pending_rt_rec.tex[0] = NULL;
    s_st.pending_rt_rec.depth  = &dep_d;
    s_st.pass_has_draw = false;
    s_st.pass_clr_db_valid = false;
    cd_rec.x[0] = 1u; cd_rec.x[1] = 0u; cd_rec.x[2] = 0xFFu; cd_rec.f[0] = 1.0f;
    handle_clear_depth_stencil(&cd_rec); // Clear 1 (pre-clear)
    cd_rec.f[0] = 0.0f; cd_rec.x[1] = 1u;
    handle_clear_depth_stencil(&cd_rec); // Clear 2 overwrites Clear 1 in place!
    assert(cnt_ensure_pending_rt == 0u && cnt_clear_ds_hw == 0u);
    materialize_pending_clears(0u, s_st.pending_clr_db);
    assert(cnt_clear_ds_hw == 1u && last_hw_ds_flags == GX2_CLEAR_FLAGS_BOTH);
    be_d.db.hiZPtr = NULL;

    // === TEST Wave Q4 C1: Swapchain deferral + handle_barrier() non-materialization ===
    rt_clean_invalidate_all();
    reset_counts();
    col_a.flags |= NVN_TEX_HOST_WINDOW;
    s_st.pending_rt_bind = true;
    s_st.pending_rt_count = 1;
    s_st.pending_rt_rec.tex[0] = &col_a;
    s_st.pending_rt_rec.depth  = NULL;
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pending_clr_cb_mask = 0u;
    s_st.rt_bound_tex_mask[0] = 0u;
    s_st.rt_bound_tex_mask[1] = 0u;
    g_gx2.initialized = true;
    handle_clear_color(&cc_rec);
    assert(cnt_ensure_pending_rt == 0u);
    assert(s_st.pending_clr_cb_mask == 1u && s_st.pending_clr_cb_is_win[0] == 1u);
    // Barrier when pending RT is NOT bound as sampled texture MUST NOT materialize!
    handle_barrier();
    assert(s_st.pending_clr_cb_mask == 1u && cnt_draw == 0u);
    // Barrier when pending RT IS bound as sampled texture MUST materialize it!
    s_st.last_tex[1][2] = &be_a.tex;
    s_st.rt_bound_tex_mask[1] = (1u << 2);
    handle_barrier();
    assert(s_st.pending_clr_cb_mask == 0u && cnt_draw == 1u);
    s_st.last_tex[1][2] = NULL;
    s_st.rt_bound_tex_mask[1] = 0u;
    col_a.flags &= ~NVN_TEX_HOST_WINDOW;

    // === TEST Wave Q5 C3: Full-RT needs_initial_clear cleared cleanly (0 GX2ClearColor, 0 ctx_dirty!) ===
    NvnTexture col_eui, dep_eui;
    Gx2TexBackend be_eui, be_deui;
    static uint8_t img_eui[64], img_deui[64];
    init_color_tex(&col_eui, &be_eui, 1026u, 308u, img_eui);
    init_depth_tex(&dep_eui, &be_deui, 1026u, 308u, img_deui);
    be_eui.needs_initial_clear = true;
    gx2_tex_sync_fast_flags(&be_eui);
    reset_counts();
    g_gx2.ctx_dirty = false;
    s_st.pending_rt_bind = true;
    s_st.pending_rt_count = 1;
    memset(&s_st.pending_rt_rec, 0, sizeof s_st.pending_rt_rec);
    s_st.pending_rt_rec.tex[0] = &col_eui;
    s_st.pending_rt_rec.depth  = &dep_eui;
    s_st.pass_has_draw = false;
    s_st.pass_clr_cb_mask = 0u;
    s_st.pass_clr_db_valid = false;
    s_st.pending_clr_cb_mask = 0u;
    s_st.pending_clr_db = false;
    cc_rec.x[2] = 0xFu; cc_rec.x[5] = 0u;
    handle_clear_color(&cc_rec);
    assert(cnt_init_clear == 0u); // Q5 C3: NO gx2_tex_ensure_initial_clear double-clear!
    assert(g_gx2.ctx_dirty == false); // Q5 C3: NO 41 KiB context nuke!
    assert(be_eui.needs_initial_clear == false);
    assert(s_st.pending_clr_cb_mask == 1u); // Deferred cleanly!

    // Fresh depth RT full clear also clears needs_initial_clear without ctx_dirty nuke
    be_deui.needs_initial_clear = true;
    gx2_tex_sync_fast_flags(&be_deui);
    cd_rec.x[0] = 1u; cd_rec.x[1] = 0u; cd_rec.x[2] = 0xFFu; cd_rec.f[0] = 1.0f;
    handle_clear_depth_stencil(&cd_rec);
    assert(cnt_init_clear == 0u && g_gx2.ctx_dirty == false && be_deui.needs_initial_clear == false);
    assert(s_st.pending_clr_db == true);
    materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    assert(cnt_draw == 1u);

    // Partial cmask clear on needs_initial_clear MUST still call gx2_tex_ensure_initial_clear!
    be_eui.needs_initial_clear = true;
    reset_counts();
    g_gx2.ctx_dirty = false;
    s_st.pass_clr_cb_mask = 0u;
    cc_rec.x[2] = 0x7u;
    handle_clear_color(&cc_rec);
    assert(cnt_init_clear == 1u && be_eui.needs_initial_clear == false);
    cc_rec.x[2] = 0xFu;

    // === TEST Wave Q5 C4: rt_cmd_matches_pending() zero-stack RT coalescing ===
    uint8_t rt_buf[256];
    memset(rt_buf, 0, sizeof rt_buf);
    CmdRtRec *rth = (CmdRtRec *)rt_buf;
    rth->n_color = 1u; rth->has_depth = 1u; rth->view_mask = 0u; rth->size = 64u;
    NvnTexture *rt_p0 = &col_a, *rt_pd = &dep_d;
    memcpy(rt_buf + sizeof(CmdRtRec), &rt_p0, sizeof rt_p0);
    memcpy(rt_buf + sizeof(CmdRtRec) + sizeof rt_p0, &rt_pd, sizeof rt_pd);
    s_st.pending_rt_count = 1;
    memset(&s_st.pending_rt_rec, 0, sizeof s_st.pending_rt_rec);
    s_st.pending_rt_rec.tex[0] = &col_a;
    s_st.pending_rt_rec.depth  = &dep_d;
    assert(rt_cmd_matches_pending(rt_buf, 64u, true) == true);
    // Changing color target -> MUST return false!
    NvnTexture *rt_p1 = &col_b;
    memcpy(rt_buf + sizeof(CmdRtRec), &rt_p1, sizeof rt_p1);
    assert(rt_cmd_matches_pending(rt_buf, 64u, true) == false);
    // Empty null-RT unbind matches check_pending=false!
    rth->n_color = 0u; rth->has_depth = 0u;
    assert(rt_cmd_matches_pending(rt_buf, 64u, false) == true);
    assert(rt_cmd_matches_pending(rt_buf, 64u, true) == false);

    puts("PASS: Wave J P3.2a/b/c + Wave Q4 C1 + Wave Q5 C3/C4 clear pipeline tests");
    return 0;
}
'''
    full_c = harness.replace("// PASS_RT_DEFS", pass_rt_defs).replace("// EXTRACTED_FUNCS", funcs)
    with tempfile.TemporaryDirectory(prefix="acnh-wavej-p32-") as tmp:
        c_path = Path(tmp) / "test_p32.c"
        exe = Path(tmp) / "test_p32"
        c_path.write_text(full_c)
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def run_p33_ubo_tex_harness(src: str) -> None:
    ring_defs = extract_between(
        src,
        "#define RING_UBO_SZ_MASK",
        "} RingUboCacheCold;",
    )
    occ_defs = extract_between(
        src,
        "#define RING_UBO_OCC_DIRTY_CAP",
        "    s_ring_ubo_occ_dirty_cnt = 0u;\n}",
    )
    static_ubo_defs = extract_between(
        src,
        "#define STATIC_UBO_SETS",
        "static __attribute__((noinline)) bool coh_zc_try_bind(",
    )
    static_ubo_defs = static_ubo_defs[:static_ubo_defs.rindex("static __attribute__((noinline)) bool coh_zc_try_bind(")]
    # Also extract the exact multi-unit !sp->tex_slot_unique dedup snippet from execute_draw
    ed_src = extract_fn(src, "execute_draw")
    m = re.search(
        r"(uint32_t hit_sl = 0u, miss_sl = 0u;\s*\n\s*uint32_t tcnt1\b.*?s_st\.dirty_tex_mask\[1\] = \(raw_d1 & ~d1\) \| miss1;\s*\})",
        ed_src,
        re.DOTALL,
    )
    assert m, "Could not locate P3.3d multi-unit dedup block in execute_draw"
    multi_unit_block = m.group(1)

    stage_cache_defs = extract_between(
        src,
        "#define DRAW_UBO_STAGE_CACHE_CAP",
        "} DrawUboStageCache;",
    )
    funcs = "\n\n".join([
        extract_fn(src, "ring_ubo_lru_mark_mru"),
        extract_fn(src, "ring_ubo_lru_victim"),
        occ_defs,
        extract_fn(src, "ubo_page_64k_is_known_coh"),
        extract_fn(src, "ubo_page_64k_mark_coh"),
        extract_fn(src, "mut_gen_pages_clean"),
        static_ubo_defs,
        extract_fn(src, "ubo_ring_mark_dirty_now"),
        extract_fn(src, "ubo_ring_mark_dirty"),
        extract_fn(src, "ubo_ring_alloc"),
        "#define UBO_RING_ALLOC_FAST_AVAIL 1",
        extract_fn(src, "ubo_ring_alloc_fast"),
        extract_fn(src, "ubo_batch_begin"),
        extract_fn(src, "ubo_batch_end"),
        extract_fn(src, "ubo_copy_to_ring"),
        extract_fn(src, "set_stage_ubo_dedup"),
        extract_fn(src, "stage_ubo_into_ring_entry"),
        extract_fn(src, "stage_and_bind_ring_ubo_miss"),
        extract_fn(src, "bind_ubo_block_fast"),
        extract_fn(src, "zc_guard_cpu_mutation"),
        stage_cache_defs,
        extract_fn(src, "draw_ubo_stage_cache_try_bind"),
        extract_fn(src, "draw_ubo_stage_cache_record"),
        extract_fn(src, "resolve_stage_textures"),
    ])

    harness = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define GX2_PROF 0
#define GX2_PROF_SUBDRAW 0
#define GX2_UNIFORM_BLOCK_ALIGNMENT 256u
#define GX2_INVALIDATE_MODE_CPU              0x01u
#define GX2_INVALIDATE_MODE_UNIFORM_BLOCK    0x02u
#define GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER 0x04u
#define RING_UBO_SETS 1024u
#define RING_UBO_WAYS 2u
#define COH_PAGE_SHIFT 12u
#define COH_MAX_PAGES 256u
#define ZC_MAX_PAGES  256u
#define ZC_PAGE_WORDS ((ZC_MAX_PAGES + 31u) >> 5)
#define GX2_DIRTY_PAGES 16u
#define UBO_COH_64K_WORDS ((GX2_DIRTY_PAGES + 31u) >> 5)
#define COH_ENT_PACK(st,fr) (((uint32_t)(st)<<29)|((uint32_t)(fr)&0x1FFFFFFFu))
#define COH_ENT_STATE(e) ((e)>>29)
#define COH_ENT_FRAME(e) ((e)&0x1FFFFFFFu)
#define UBO_RING_SLOTS 2u
#define UBO_RING_SIZE  8192u
#define SHADER_PAK_MAX_CBUFS 18u
#define STATIC_TEX2D_CAP 4u
#define RING_TEX2D_CACHE_CAP 4u
#define GMEM_RING_CACHE_CAP 4u
#define COH_SNAP_SETS 64u
#define COH_SNAP_WAYS 4u
#define COH_SNAP_CACHE_CAP (COH_SNAP_SETS * COH_SNAP_WAYS)

typedef uint32_t GX2InvalidateMode;
typedef struct { uint64_t address, size; } NvnBufRange;
typedef struct { uint32_t dummy; } GX2Texture;
typedef struct { uint32_t dummy; } GX2Sampler;
typedef struct { GX2Texture tex; } Tex2dPoolSlot;
typedef struct { uint32_t cache_gen; } Tex2dPool;
typedef struct { bool used; uint32_t p0, p1; } StaticTex2dEntry;
typedef struct { uint32_t gen, p0, p1; Tex2dPoolSlot *slot; } RingTex2dCacheEntry;
typedef struct { uint32_t gen; bool is_tex; uint32_t ssbo_cnt; uint32_t ssbo_p0[4], ssbo_p1[4]; Tex2dPoolSlot *tex_slot; } GmemRingCacheEntry;
typedef struct { uint64_t guest_addr; uint32_t size, snap_gen; } CohSnapEntry;
typedef struct {
    bool has_pak_meta, is_fallback;
    uint32_t used_tex_mask[2];
    uint32_t tex_cnt[2];
    bool     tex_slot_unique[2];
    uint8_t  tex_slot_to_unit[2][32];
    uint8_t  tex_slot[2][16];
    uint8_t  tex_unit[2][16];
} Gx2ShaderProg;
typedef struct {
    uint8_t unit, skip, guest_slot;
    uint64_t handle;
} ResolvedTex;

// RING_DEFS
static RingUboCacheEntry s_ring_ubo_cache[RING_UBO_SETS * RING_UBO_WAYS];
static RingUboCacheCold  s_ring_ubo_cold[RING_UBO_SETS * RING_UBO_WAYS];
static uint32_t          s_ring_ubo_lru[RING_UBO_SETS >> 5];
static uint32_t          s_coh_zc_entry[COH_MAX_PAGES];
static uint32_t          s_zc_ubo_pages[ZC_PAGE_WORDS];
static uint16_t          s_page_mut_gen[ZC_MAX_PAGES];
static uint32_t          g_gx2_page_dirty_gen[GX2_DIRTY_PAGES] = {1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u};
static uint32_t          s_ubo_coh_64k_pages[UBO_COH_64K_WORDS];
static uint32_t          s_ring_cache_gen = 1u, s_coh_sub_gen = 1u, s_last_pool_change_gen = 1u;
static uint32_t          s_last_sub_global_dgen = 0u;
static uint16_t          s_cur_mut_gen = 1u;
static volatile uint32_t g_gx2_pool_change_gen = 1u;
static volatile uint32_t g_nvn_has_no_access_pool = 0u;
static bool              s_force_guest_ubo_snapshot = true;
static bool              g_gx2_is_real_wiiu = true;
static bool              mock_dgen_coh = true;
static uint32_t          s_nc_ubo_cache[4];
static StaticTex2dEntry  s_static_tex2d_cache[STATIC_TEX2D_CAP];
static uint32_t          s_static_tex2d_count = 0u;
static RingTex2dCacheEntry s_stage_tex2d_cache[2][RING_TEX2D_CACHE_CAP];
static Tex2dPool         s_vs_tex2d_pool = {1u}, s_fs_tex2d_pool = {1u}, s_gmem_tex2d_pool = {1u};
static GmemRingCacheEntry s_gmem_ring_cache[GMEM_RING_CACHE_CAP];
static CohSnapEntry      s_coh_snap_cache[COH_SNAP_CACHE_CAP];
static uint32_t          s_coh_snap_set_mask[2];
static uint64_t          s_coh_snap_min_addr = UINT64_MAX, s_coh_snap_max_end = 0ull;
static uint32_t          s_coh_snap_gen = 1u;
static bool              s_coh_snap_has_entries = false;

static _Alignas(256) uint8_t s_guest_mem[262144];
static _Alignas(256) uint8_t s_ring_mem[UBO_RING_SIZE];
static uint8_t *g_guest_arena = s_guest_mem;
static size_t   g_guest_arena_size = sizeof s_guest_mem;

static struct { bool initialized; uint64_t frame_count; uint32_t frame_ubo_wraps; } g_gx2;

static struct {
    uint8_t *ubo_ring;
    uint32_t ubo_ring_half, ubo_ring_half_cap, ubo_ring_pos;
    uint32_t ubo_half_hwm[UBO_RING_SLOTS];
    uint32_t ubo_frame_used_mask;
    uint32_t ubo_ring_dirty_start, ubo_ring_dirty_end, ubo_ring_dirty_modes;
    uint32_t ubo_batch_start;
    bool     ubo_batch_defer_dirty;
    struct {
        const void *ptr; uint32_t size;
        const uint8_t *guest_src; uint64_t guest_sz;
        uint32_t guest_dgen; bool guest_coh;
    } last_ubo[2][16];
    uint16_t last_ubo_live_mask[2], last_ubo_noncoh_mask[2];
    struct {
        const void *ptr; uint32_t size, stride;
        uint64_t guest_addr, guest_size, swap_sig;
    } last_vbo[16];
    uint16_t last_vbo_live_mask, last_vbo_noncoh_mask;
    uint32_t dirty_vbo_mask;
    NvnBufRange vbos[16];
    NvnBufRange ubos[2][SHADER_PAK_MAX_CBUFS];
    uint32_t dirty_ubo_mask[2];
    uint32_t ssbo_bound_mask[2];
    NvnBufRange ssbos[2][8];
    bool     ssbo_dirty;
    uint64_t last_ibo_addr, last_ibo_bytes;

    uint32_t cur_sub_gen;
    uint32_t dirty_tex_mask[2];
    uint64_t tex_handles[2][32];
    const GX2Texture *last_tex[2][16];
    const GX2Sampler *last_smp[2][16];
    struct { uint8_t guest_slot; } last_tex_slot[2][16];
    struct { const uint8_t *src; uint64_t size; } last_tex2d[2][16];
    uint32_t rt_bound_tex_mask[2];
    bool     tex_pool_quiescent, smp_pool_quiescent;
} s_st;

// Telemetry counters
static unsigned cnt_dgen_queries, cnt_gx2_ubo_set, cnt_flush_staged;
static unsigned cnt_gx2_inval, cnt_resolve_miss;
static uint32_t last_flush_start, last_flush_end;
static uint32_t last_miss_units_mask;
static uint32_t mock_dedup_hit_unit_mask;
static const void *last_bound_ubo_ptr;

static inline uint64_t le_ld64(const void *p) { uint64_t v; memcpy(&v, p, sizeof v); return v; }
static const void *g_cptr(uint64_t a) { return (const void *)(uintptr_t)a; }
static uint64_t    g_to_guest(const void *p) { return (uint64_t)(uintptr_t)p; }
static uint32_t gx2_guest_dirty_gen_at(uint64_t ga, uint64_t sz, bool *coh) {
    (void)sz; cnt_dgen_queries++;
    if (coh) *coh = mock_dgen_coh;
    uintptr_t off = (uintptr_t)ga - (uintptr_t)s_guest_mem;
    uint32_t gp = (off < sizeof s_guest_mem) ? (uint32_t)(off >> 16) : 0u;
    return (gp < GX2_DIRTY_PAGES) ? g_gx2_page_dirty_gen[gp] : 1u;
}
static bool coh_page_range(uint64_t ga, uint64_t sz, uint32_t *p0, uint32_t *p1) {
    uintptr_t lo = (uintptr_t)s_guest_mem;
    uintptr_t hi = lo + sizeof s_guest_mem;
    uintptr_t a  = (uintptr_t)ga;
    if (!sz || a < lo || a >= hi) return false;
    uintptr_t e = a + (uintptr_t)sz;
    if (e > hi) e = hi;
    *p0 = (uint32_t)((a - lo) >> COH_PAGE_SHIFT);
    *p1 = (uint32_t)(((e - 1u) - lo) >> COH_PAGE_SHIFT);
    if (*p1 >= COH_MAX_PAGES) *p1 = COH_MAX_PAGES - 1u;
    return true;
}
static uint32_t coh_cur_frame(void) { uint32_t f = (uint32_t)((g_gx2.frame_count + 1ull) & 0x1FFFFFFFu); return f ? f : 1u; }
static void coh_zc_mark_banned_page(uint32_t p) { s_coh_zc_entry[p] = COH_ENT_PACK(3u, 0u); }
static void settled_clean_attr_invalidate(void) {}
static void simple_baked_dl_cache_invalidate(void) {}
static void static_tex2d_evict_all(void) {}
static void static_tex2d_evict_slot(uint32_t i) { s_static_tex2d_cache[i].used = false; }
static void invalidate_last_tex_ptr(const GX2Texture *t) { (void)t; }
static void dirty_all_res_masks(void) {}
static void gx2_drain_completed(void) {}
static void zc_repopulate_live_ubo_pages(void) {}
static void ring_ubo_occ_clear(void);
static void ubo_ring_caches_invalidate(void) { ring_ubo_occ_clear(); s_ring_cache_gen++; }
static void ring_caches_invalidate(void) { ubo_ring_caches_invalidate(); }
static void bind_raw_ubo_block(int s, uint32_t sl, const uint8_t *src, uint64_t sz, uint32_t ms) {
    (void)s;(void)sl;(void)src;(void)sz;(void)ms;
}
static bool try_bind_cpu_no_access_ubo(int s, uint32_t sl, const uint8_t *src, uint32_t es, uint32_t sz) {
    (void)s;(void)sl;(void)src;(void)es;(void)sz; return false;
}
static void GX2SetVertexUniformBlock(uint32_t sl, uint32_t sz, void *p) {
    (void)sl;(void)sz; cnt_gx2_ubo_set++; last_bound_ubo_ptr = p;
}
static void GX2SetPixelUniformBlock(uint32_t sl, uint32_t sz, void *p) {
    (void)sl;(void)sz; cnt_gx2_ubo_set++; last_bound_ubo_ptr = p;
}
static void gx2_replay_flush_staged_cpu_to_gpu(void) {
    cnt_flush_staged++;
    last_flush_start = s_st.ubo_ring_dirty_start;
    last_flush_end   = s_st.ubo_ring_dirty_end;
    s_st.ubo_ring_dirty_start = 0xFFFFFFFFu;
    s_st.ubo_ring_dirty_end   = 0u;
    s_st.ubo_ring_dirty_modes = 0u;
}
static void ubo_ring_record_fence(bool b) { (void)b; }
static void ubo_ring_wait_reuse(uint32_t h) { (void)h; }
static void GX2Invalidate(GX2InvalidateMode m, void *p, uint32_t sz) {
    (void)m;(void)p;(void)sz; cnt_gx2_inval++;
}
static bool tex_handle_dedup_fast(int stage, uint32_t unit, uint64_t h, uint32_t cur_sub) {
    (void)stage;(void)h;(void)cur_sub;
    return ((mock_dedup_hit_unit_mask >> unit) & 1u) != 0u;
}
static bool resolve_one_texture_miss(int stage, uint32_t unit, uint64_t h, uint32_t cur_sub,
                                     bool tq, bool sq, ResolvedTex *out) {
    (void)stage;(void)cur_sub;
    assert(tq == s_st.tex_pool_quiescent && sq == s_st.smp_pool_quiescent);
    cnt_resolve_miss++;
    last_miss_units_mask |= (1u << unit);
    out->unit = (uint8_t)unit; out->skip = 0u; out->handle = h;
    return true;
}

// EXTRACTED_FUNCS

static void run_multi_unit_dedup_ps(const Gx2ShaderProg *sp, uint32_t cur_sub, uint32_t *out_miss1) {
    uint32_t raw_d1 = s_st.dirty_tex_mask[1];
    uint32_t d1 = raw_d1 & sp->used_tex_mask[1];
    uint32_t miss1 = d1;
    // MULTI_UNIT_BLOCK
    *out_miss1 = miss1;
}

static void reset_ring(void) {
    memset(s_ring_ubo_cache, 0, sizeof s_ring_ubo_cache);
    memset(s_ring_ubo_cold,  0, sizeof s_ring_ubo_cold);
    memset(s_ring_ubo_lru,   0, sizeof s_ring_ubo_lru);
    memset(s_ubo_coh_64k_pages, 0, sizeof s_ubo_coh_64k_pages);
    memset(s_page_mut_gen,   0, sizeof s_page_mut_gen);
    memset(s_coh_zc_entry,   0, sizeof s_coh_zc_entry);
    memset(s_zc_ubo_pages,   0, sizeof s_zc_ubo_pages);
    ring_ubo_occ_clear();
    static_ubo_invalidate_all(true);
    memset(&s_st, 0, sizeof s_st);
    s_st.ubo_ring = s_ring_mem;
    s_st.ubo_ring_half = 0u;
    s_st.ubo_ring_half_cap = UBO_RING_SIZE / UBO_RING_SLOTS; // 4096 B per half
    s_st.ubo_ring_pos = 0u;
    s_st.ubo_ring_dirty_start = 0xFFFFFFFFu;
    s_ring_cache_gen = 1u;
    s_coh_sub_gen = 1u;
    s_cur_mut_gen = 1u;
    mock_dgen_coh = true;
    g_gx2.frame_count = 1ull;
    cnt_dgen_queries = cnt_gx2_ubo_set = cnt_flush_staged = cnt_gx2_inval = 0u;
}

int main(void) {
    for (size_t i = 0; i < sizeof s_guest_mem; i++) s_guest_mem[i] = (uint8_t)(i * 13u + 7u);

    // === TEST P3.3a + P3.3b: same_src_mask == 0 fast skip + force_snap + coalesced batching ===
    reset_ring();
    ubo_batch_begin();
    for (uint32_t k = 0u; k < 4u; k++) {
        NvnBufRange br = { (uint64_t)(uintptr_t)(s_guest_mem + k * 512u), 256u };
        bind_ubo_block_fast(0, k, br, 256u);
    }
    // During batch: ZERO dirty marks recorded yet, only 1 dgen query (marks 64K page coherent -> 0 for remaining 3!)
    assert(s_st.ubo_ring_dirty_start == 0xFFFFFFFFu);
    assert(cnt_dgen_queries == 1u);
    assert(ubo_page_64k_is_known_coh(0u));
    assert(cnt_gx2_ubo_set == 4u);
    assert(s_st.ubo_ring_pos == 1024u);

    // At ubo_batch_end(): ONE single coalesced range [0, 1024)!
    ubo_batch_end();
    assert(s_st.ubo_ring_dirty_start == 0u);
    assert(s_st.ubo_ring_dirty_end   == 1024u);
    assert(s_st.ubo_ring_dirty_modes == GX2_INVALIDATE_MODE_UNIFORM_BLOCK);

    // === TEST P3.3a: cross-submit same_src_mask != 0 dedups identical payload & catches mutation ===
    const void *first_slot0_dst = s_st.last_ubo[0][0].ptr;
    s_coh_sub_gen++; // simulate new submit
    // Clear last_ubo so bind_ubo_block_fast probes s_ring_ubo_cache
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    uint32_t pos_before = s_st.ubo_ring_pos;
    NvnBufRange br0 = { (uint64_t)(uintptr_t)(s_guest_mem + 0u), 256u };
    bind_ubo_block_fast(0, 0, br0, 256u);
    assert(s_st.ubo_ring_pos == pos_before); // NO ring copy — reused snapshot!
    assert(last_bound_ubo_ptr == first_slot0_dst);

    // Now mutate byte inside UBO 0 and advance submit -> MUST re-stage fresh copy!
    s_guest_mem[132] ^= 0x5Au;
    s_coh_sub_gen++;
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    bind_ubo_block_fast(0, 0, br0, 256u);
    assert(s_st.ubo_ring_pos == pos_before + 256u);
    assert(last_bound_ubo_ptr != first_slot0_dst);
    assert(((const uint8_t *)last_bound_ubo_ptr)[132] == s_guest_mem[132]);

    // === TEST P3.3b: Mid-batch ring wrap commits old-half deferred writes BEFORE flipping ===
    reset_ring();
    s_st.ubo_ring_pos = 3584u; // 512 bytes left in 4096-byte half 0
    ubo_batch_begin();
    // Miss 1: fits in half 0 at [3584, 3840)
    NvnBufRange w1 = { (uint64_t)(uintptr_t)(s_guest_mem + 1024u), 256u };
    bind_ubo_block_fast(0, 0, w1, 256u);
    assert(s_st.ubo_ring_half == 0u && s_st.ubo_ring_pos == 3840u);
    assert(cnt_flush_staged == 0u);
    // Miss 2: 512 bytes does NOT fit in remaining 256 bytes -> triggers wrap!
    NvnBufRange w2 = { (uint64_t)(uintptr_t)(s_guest_mem + 2048u), 512u };
    bind_ubo_block_fast(0, 1, w2, 512u);
    assert(cnt_flush_staged == 1u);
    assert(last_flush_start == 3584u && last_flush_end == 3840u); // old-half deferred range flushed BEFORE flip!
    assert(s_st.ubo_ring_half == 1u && s_st.ubo_ring_pos == 512u);
    assert(s_st.ubo_batch_start == 0u);
    ubo_batch_end();
    assert(s_st.ubo_ring_dirty_start == 0u && s_st.ubo_ring_dirty_end == 512u); // post-wrap range marked!

    // === TEST Wave Q6 A.2: Persistent Cross-Frame Static-UBO MEM2 Cache ===
    reset_ring();
    mock_dgen_coh = false; // non-coherent guest UBO
    g_gx2_page_dirty_gen[0] = 10u;
    NvnBufRange sbr = { (uint64_t)(uintptr_t)(s_guest_mem + 0x0200u), 256u };
    // Frame 10: miss -> staged in ring, recorded in s_static_ubo_cand
    g_gx2.frame_count = 10ull;
    bind_ubo_block_fast(0, 0, sbr, 256u);
    assert(s_static_ubo_live_cnt == 0u && s_st.ubo_ring_pos == 256u);
    // Frame 11: consecutive unchanged frame -> PROMOTES to static MEM2 with ZERO ring alloc!
    g_gx2.frame_count = 11ull;
    ubo_ring_caches_invalidate();
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    bind_ubo_block_fast(0, 0, sbr, 256u);
    assert(s_static_ubo_live_cnt == 1u);
    assert(s_st.ubo_ring_pos == 256u); // ZERO ring bytes allocated!
    const void *promoted_ptr = s_st.last_ubo[0][0].ptr;
    assert(ptr_in_static_ubo_mem(promoted_ptr));
    assert(memcmp(promoted_ptr, s_guest_mem + 0x0200u, 256u) == 0);
    // Frame 12: simulate gx2_replay_flip_ubo_ring() keeping last_ubo[0][0].ptr/size while clearing guest_src!
    g_gx2.frame_count = 12ull;
    ubo_ring_caches_invalidate();
    s_st.last_ubo[0][0].guest_src = NULL;
    s_st.last_ubo[0][0].guest_sz  = 0u;
    unsigned gx2_calls_before = cnt_gx2_ubo_set;
    bind_ubo_block_fast(0, 0, sbr, 256u);
    assert(s_st.ubo_ring_pos == 256u);                  // ZERO ring bytes!
    assert(s_st.last_ubo[0][0].ptr == promoted_ptr);    // Pointer-equal across frame flip!
    assert(cnt_gx2_ubo_set == gx2_calls_before);        // ZERO redundant GX2SetVertexUniformBlock!
    // Tail-byte content mutation WITHOUT dgen bump -> caught by last_u64 fingerprint on next frame!
    s_guest_mem[0x0200u + 252u] ^= 0xFFu;
    g_gx2.frame_count = 13ull;
    ubo_ring_caches_invalidate();
    s_st.last_ubo[0][0].guest_src = NULL;
    bind_ubo_block_fast(0, 0, sbr, 256u);
    assert(s_static_ubo_live_cnt == 0u);
    assert(s_st.ubo_ring_pos == 512u); // Re-staged fresh bytes into ring!
    assert(((const uint8_t *)s_st.last_ubo[0][0].ptr)[252] == s_guest_mem[0x0200u + 252u]);
    // Re-promote across frames 14..15, then verify dgen bump invalidates cleanly via static_ubo_on_barrier!
    g_gx2.frame_count = 14ull; ubo_ring_caches_invalidate(); memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    bind_ubo_block_fast(0, 0, sbr, 256u);
    assert(s_static_ubo_live_cnt == 1u);
    s_last_sub_global_dgen = g_gx2_page_dirty_gen[0];
    g_gx2_page_dirty_gen[0]++;
    static_ubo_on_barrier();
    assert(s_static_ubo_live_cnt == 0u && s_st.last_ubo[0][0].ptr == NULL);

    // GPU-retirement slot reuse guard: 3 colliding UBOs in the same 2-way static set!
    reset_ring();
    mock_dgen_coh = false;
    uint32_t target_sset = static_ubo_set(s_guest_mem + 0x1000u);
    const uint8_t *col_addrs[3] = { s_guest_mem + 0x1000u, NULL, NULL };
    for (size_t off = 0x1200u; off + 256u <= sizeof s_guest_mem; off += 0x100u) {
        if (static_ubo_set(s_guest_mem + off) == target_sset) {
            if (!col_addrs[1]) col_addrs[1] = s_guest_mem + off;
            else { col_addrs[2] = s_guest_mem + off; break; }
        }
    }
    assert(col_addrs[1] != NULL && col_addrs[2] != NULL);
    // Promote col_addrs[0] and col_addrs[1] across frames 20..21
    for (uint64_t f = 20ull; f <= 21ull; f++) {
        g_gx2.frame_count = f; ubo_ring_caches_invalidate(); memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
        bind_ubo_block_fast(0, 0, (NvnBufRange){(uint64_t)(uintptr_t)col_addrs[0], 256u}, 256u);
        bind_ubo_block_fast(0, 1, (NvnBufRange){(uint64_t)(uintptr_t)col_addrs[1], 256u}, 256u);
    }
    assert(s_static_ubo_live_cnt == 2u);
    // Try promoting col_addrs[2] across frames 21..22 -> MUST NOT overwrite slots used on frame 21 (fstamp gap 1 < 3)!
    bind_ubo_block_fast(0, 2, (NvnBufRange){(uint64_t)(uintptr_t)col_addrs[2], 256u}, 256u);
    g_gx2.frame_count = 22ull; ubo_ring_caches_invalidate(); memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    bind_ubo_block_fast(0, 2, (NvnBufRange){(uint64_t)(uintptr_t)col_addrs[2], 256u}, 256u);
    assert(!ptr_in_static_ubo_mem(s_st.last_ubo[0][2].ptr)); // Safely fell back to ring!
    // Advance to frame 24 (fstamp 25 >= 22 + 3) -> retired slot may now be safely reused!
    g_gx2.frame_count = 24ull; ubo_ring_caches_invalidate(); memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    bind_ubo_block_fast(0, 2, (NvnBufRange){(uint64_t)(uintptr_t)col_addrs[2], 256u}, 256u);
    g_gx2.frame_count = 25ull; ubo_ring_caches_invalidate(); memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    bind_ubo_block_fast(0, 2, (NvnBufRange){(uint64_t)(uintptr_t)col_addrs[2], 256u}, 256u);
    assert(ptr_in_static_ubo_mem(s_st.last_ubo[0][2].ptr));

    // === TEST Wave Q6 A.3: s_ring_ubo_occ_4k skips ++s_cur_mut_gen on unrelated CPU mutations! ===
    reset_ring();
    mock_dgen_coh = true;
    NvnBufRange occ_br = { (uint64_t)(uintptr_t)(s_guest_mem + 0x0000u), 256u }; // 4K page 0
    bind_ubo_block_fast(0, 0, occ_br, 256u);
    assert((s_ring_ubo_occ_4k[0] & 1u) != 0u);
    assert(s_ring_ubo_occ_dirty_cnt == 1u);
    uint16_t mut_before = s_cur_mut_gen;
    uint32_t pos_occ = s_st.ubo_ring_pos;
    // Mutate UNOCCUPIED 4K page 5 -> s_cur_mut_gen MUST NOT BUMP!
    zc_guard_cpu_mutation((uint64_t)(uintptr_t)(s_guest_mem + 0x5000u), 256ull);
    assert(s_cur_mut_gen == mut_before);
    // Re-bind page-0 UBO on slot 1 -> hits ring cache inline with ZERO ring alloc!
    bind_ubo_block_fast(0, 1, occ_br, 256u);
    assert(s_st.ubo_ring_pos == pos_occ);
    // Mutate OCCUPIED 4K page 0 -> s_cur_mut_gen MUST BUMP and invalidate cached page-0 UBO!
    s_guest_mem[16] ^= 0x33u;
    zc_guard_cpu_mutation((uint64_t)(uintptr_t)(s_guest_mem + 0x0000u), 64ull);
    assert(s_cur_mut_gen == (uint16_t)(mut_before + 1u));
    assert(s_page_mut_gen[0] == s_cur_mut_gen);
    assert(s_st.last_ubo[0][0].ptr == NULL);
    bind_ubo_block_fast(0, 0, occ_br, 256u);
    assert(s_st.ubo_ring_pos == pos_occ + 256u);
    assert(((const uint8_t *)s_st.last_ubo[0][0].ptr)[16] == s_guest_mem[16]);
    // O(dirty_words) reset clears bit 0!
    ubo_ring_caches_invalidate();
    assert((s_ring_ubo_occ_4k[0] & 1u) == 0u && s_ring_ubo_occ_dirty_cnt == 0u);

    // === TEST P3.3c & P3.3d: Cached pool quiescence + multi-unit (!tex_slot_unique) dedup ===
    Gx2ShaderProg sp;
    memset(&sp, 0, sizeof sp);
    sp.has_pak_meta = true;
    sp.is_fallback = false;
    sp.tex_slot_unique[1] = false;
    sp.used_tex_mask[1] = (1u << 2) | (1u << 5);
    sp.tex_cnt[1] = 3u;
    // Guest slot 2 maps to TWO HW units (1 and 3); guest slot 5 maps to HW unit 4
    sp.tex_slot[1][0] = 2u; sp.tex_unit[1][0] = 1u;
    sp.tex_slot[1][1] = 2u; sp.tex_unit[1][1] = 3u;
    sp.tex_slot[1][2] = 5u; sp.tex_unit[1][2] = 4u;

    s_st.tex_pool_quiescent = true;
    s_st.smp_pool_quiescent = true;
    s_st.cur_sub_gen = 42u;

    // Case 1: All mapped units (1, 3, 4) hit dedup -> BOTH dirty slots (2, 5) cleared, miss1 == 0!
    s_st.dirty_tex_mask[1] = (1u << 2) | (1u << 5) | (1u << 9); // slot 9 unused -> preserved
    mock_dedup_hit_unit_mask = (1u << 1) | (1u << 3) | (1u << 4);
    uint32_t miss1 = 0xFFFFFFFFu;
    run_multi_unit_dedup_ps(&sp, 42u, &miss1);
    assert(miss1 == 0u);
    assert(s_st.dirty_tex_mask[1] == (1u << 9));

    // Case 2: Slot 2 unit 1 hits, slot 2 unit 3 MISSES, slot 5 unit 4 hits ->
    // slot 5 cleared, slot 2 stays in miss1, resolve_stage_textures resolves ONLY unit 3!
    s_st.dirty_tex_mask[1] = (1u << 2) | (1u << 5);
    mock_dedup_hit_unit_mask = (1u << 1) | (1u << 4);
    run_multi_unit_dedup_ps(&sp, 42u, &miss1);
    assert(miss1 == (1u << 2));
    assert(s_st.dirty_tex_mask[1] == (1u << 2));

    ResolvedTex resolved[2][16];
    uint8_t resolved_cnt[2] = {0, 0};
    cnt_resolve_miss = 0u;
    last_miss_units_mask = 0u;
    resolve_stage_textures(&sp, true, true, 0u, miss1, resolved, resolved_cnt);
    assert(cnt_resolve_miss == 1u);
    assert(last_miss_units_mask == (1u << 3));
    assert(resolved_cnt[1] == 1u && resolved[1][0].unit == 3u);

    // === TEST Wave Q5 C6a + C6b: ubo_ring_alloc_fast() + DrawUboStageCache VS->FS skip ===
    reset_ring();
    uint8_t *fa0 = ubo_ring_alloc_fast(256u, 256u);
    assert(fa0 == s_ring_mem + 0u && s_st.ubo_ring_pos == 256u && s_st.ubo_half_hwm[0] == 256u);
    // Overflow-safe fallback to ubo_ring_alloc() when exceeding half_cap (4096B)
    s_st.ubo_ring_pos = 3840u;
    uint8_t *fa1 = ubo_ring_alloc_fast(512u, 256u);
    assert(fa1 == s_ring_mem + 4096u && s_st.ubo_ring_half == 1u && s_st.ubo_ring_pos == 512u);

    // DrawUboStageCache: record VS UBO (512B), hit on FS (256B <= 512B), miss on size > 512B & wrap!
    reset_ring();
    NvnBufRange shared_br = { (uint64_t)(uintptr_t)(s_guest_mem + 4096u), 1024u };
    bind_ubo_block_fast(0, 2, shared_br, 512u); // VS binds 512B
    DrawUboStageCache sc[DRAW_UBO_STAGE_CACHE_CAP];
    uint32_t sc_cnt = 0u;
    uint32_t sc_gen = s_ring_cache_gen;
    draw_ubo_stage_cache_record(0, 2, shared_br.address, sc, &sc_cnt, &sc_gen);
    assert(sc_cnt == 1u);
    unsigned gx2_before = cnt_gx2_ubo_set;
    uint32_t pos_b = s_st.ubo_ring_pos;
    // FS requests same addr with 256B <= 512B -> HIT without probing s_ring_ubo_cache or allocating ring!
    assert(draw_ubo_stage_cache_try_bind(1, 3, shared_br, 256u, sc, sc_cnt, sc_gen) == true);
    assert(s_st.ubo_ring_pos == pos_b);
    assert(cnt_gx2_ubo_set == gx2_before + 1u);
    assert(s_st.last_ubo[1][3].ptr == s_st.last_ubo[0][2].ptr);
    // VS (stage 0) with another UBO already in last_ubo[0][4] must NOT short-circuit before caller records it!
    NvnBufRange vs_br2 = { (uint64_t)(uintptr_t)(s_guest_mem + 8192u), 256u };
    bind_ubo_block_fast(0, 4, vs_br2, 256u);
    assert(draw_ubo_stage_cache_try_bind(0, 4, vs_br2, 256u, sc, sc_cnt, sc_gen) == false);
    // FS requests 1024B > recorded 512B -> MUST MISS (no under-sized bind!)
    assert(draw_ubo_stage_cache_try_bind(1, 4, shared_br, 1024u, sc, sc_cnt, sc_gen) == false);
    // Ring wrap (s_ring_cache_gen++) -> MUST MISS (stale pointer guard!)
    s_ring_cache_gen++;
    assert(draw_ubo_stage_cache_try_bind(1, 5, shared_br, 256u, sc, sc_cnt, sc_gen) == false);

    puts("PASS: Wave J P3.3a/b/c/d + Wave Q5 C6a/b UBO miss, coalescing, fast-alloc & VS->FS stack cache tests");
    return 0;
}
'''
    full_c = (
        harness
        .replace("// RING_DEFS", ring_defs)
        .replace("// EXTRACTED_FUNCS", funcs)
        .replace("// MULTI_UNIT_BLOCK", multi_unit_block)
    )
    with tempfile.TemporaryDirectory(prefix="acnh-wavej-p33-") as tmp:
        c_path = Path(tmp) / "test_p33.c"
        exe = Path(tmp) / "test_p33"
        c_path.write_text(full_c)
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def run_q4_c2_c3_c4_harness(src: str, nvn_h_src: str) -> None:
    flip_fn = extract_fn(src, "gx2_replay_flip_ubo_ring")
    m_flip = re.search(
        r"(const uintptr_t ring_lo\s*=\s*\(uintptr_t\)s_st\.ubo_ring;.*?)for \(int s = 0; s < 16; s\+\+\)",
        flip_fn,
        re.DOTALL,
    )
    assert m_flip, "Could not locate surgical last_ubo flip loop in gx2_replay_flip_ubo_ring"
    surgical_ubo_flip_block = m_flip.group(1)

    ring_defs = extract_between(
        src,
        "#define RING_UBO_SZ_MASK",
        "} RingUboCacheCold;",
    )
    occ_defs = extract_between(
        src,
        "#define RING_UBO_OCC_DIRTY_CAP",
        "    s_ring_ubo_occ_dirty_cnt = 0u;\n}",
    )
    static_ubo_defs = extract_between(
        src,
        "#define STATIC_UBO_SETS",
        "static inline void static_ubo_bind_and_cache(",
    )
    static_ubo_defs = static_ubo_defs[:static_ubo_defs.rindex("static inline void static_ubo_bind_and_cache(")]
    simple_baked_defs = extract_between(
        src,
        "#define SIMPLE_BAKED_DL_CACHE_CAP",
        "static uint32_t        s_simple_baked_dl_gen = 1u;",
    )
    funcs = "\n\n".join([
        extract_fn(nvn_h_src, "nvn_rt_unpack"),
        extract_fn(src, "zc_page_range"),
        extract_fn(src, "zc_pages_any"),
        extract_fn(src, "zc_pages_set"),
        extract_fn(src, "upd_ubo_flush_dirty_slow"),
        extract_fn(src, "invalidate_last_tex_for_image"),
        extract_fn(src, "maybe_emit_mid_frame_flush"),
        extract_fn(src, "ring_ubo_lru_mark_mru"),
        extract_fn(src, "ring_ubo_lru_victim"),
        occ_defs,
        extract_fn(src, "ubo_page_64k_is_known_coh"),
        extract_fn(src, "ubo_page_64k_mark_coh"),
        static_ubo_defs,
        extract_fn(src, "ubo_ring_mark_dirty_now"),
        extract_fn(src, "ubo_ring_mark_dirty"),
        extract_fn(src, "ubo_copy_to_ring"),
        extract_fn(src, "set_stage_ubo_dedup"),
        extract_fn(src, "simple_baked_dl_cache_invalidate"),
        extract_fn(src, "inspect_simple_baked_dl"),
        extract_fn(src, "replay_call_ubo_batch"),
    ])

    harness = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define GX2_PROF 0
#define GX2_PROF_SUBDRAW 0
#define GX2_INVALIDATE_MODE_CPU              0x01u
#define GX2_INVALIDATE_MODE_UNIFORM_BLOCK    0x02u
#define GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER 0x04u
#define GX2_INDEX_TYPE_U16_LE                0u
#define SHADER_PAK_MAX_CBUFS                 18u
#define SHADER_PAK_BIND_TEX_FLAG             0x80u
#define DRAW_SLOW_UPD_UBO                    (1u << 2)
#define ZC_PAGE_SHIFT                        12u
#define ZC_PAGE_SIZE                         (1u << ZC_PAGE_SHIFT)
#define GUEST_LO                             0x10000000ull
#define GUEST_SIZE                           0x00100000ull
#define GUEST_HI                             (GUEST_LO + GUEST_SIZE)
#define ZC_MAX_PAGES                         ((uint32_t)((GUEST_SIZE + ZC_PAGE_SIZE - 1ull) >> ZC_PAGE_SHIFT))
#define ZC_PAGE_WORDS                        ((ZC_MAX_PAGES + 31u) >> 5)
#define UBO_RING_SLOTS                       3u
#define RING_UBO_SETS                        1024u
#define RING_UBO_WAYS                        2u
#define COH_PAGE_SHIFT                       12u
#define COH_MAX_PAGES                        256u
#define GX2_DIRTY_PAGES                      16u
#define UBO_COH_64K_WORDS                    ((GX2_DIRTY_PAGES + 31u) >> 5)
#define CMD_END                              0u
#define CMD_NOP                              1u
#define CMD_JUMP                             2u
#define CMD_BIND_VERTEX_ATTRIB               10u
#define CMD_BIND_VERTEX_STREAM               11u
#define CMD_BIND_VERTEX_BUFFERS              12u
#define CMD_DRAW_ELEMENTS                    20u
#define CMD_BIND_PROGRAM                     30u

typedef struct { uint16_t op; uint8_t hdr_sz; uint8_t flags; uint32_t size; } CmdHdr;
typedef struct { uint16_t op; uint8_t hdr_sz; uint8_t flags; uint32_t size; uint64_t x[1]; } CmdRec1;

typedef uint32_t GX2InvalidateMode;
typedef uint32_t GX2PrimitiveMode;
typedef uint32_t GX2IndexType;

typedef struct { uint32_t id, format; void *backend; } NvnTexture;
typedef struct { uint32_t setmask, base_level, num_levels, min_layer, num_layers, format; } NvnTextureView;
typedef struct {
    uint16_t op; uint8_t hdr_sz; uint8_t flags; uint32_t size;
    uint8_t n_color; uint8_t has_depth; uint16_t view_mask; uint32_t pad;
} CmdRtRec;
typedef struct {
    NvnTexture    *tex[8];
    NvnTextureView views[8];
    uint8_t        has_view[8];
    NvnTexture    *depth;
    NvnTextureView dview;
    uint8_t        has_dview;
} NvnRtRec;
typedef struct { uint64_t address, size; } NvnBufRange;
typedef struct {
    uint16_t op; uint8_t hdr_sz; uint8_t flags; uint32_t size;
    uint64_t handle; uint32_t ubo_slot; uint32_t ubo_size; uint32_t count; uint32_t pad;
} CmdCallUboBatchRec;
typedef struct {
    uint16_t op; uint8_t hdr_sz; uint8_t flags; uint32_t size;
    uint64_t idx_addr; uint32_t count, base_vtx, base_inst, inst_cnt;
} CmdDrawElemRec;
typedef struct { struct { void *image; } surface; } GX2Texture;
typedef struct { uint8_t clean_kind; } Gx2TexBackend;
typedef struct {
    void *vs;
    bool has_pak_meta, is_fallback;
    uint32_t used_tex_mask[2], used_ubo_mask[2];
    uint8_t  ubo_to_bind[2][SHADER_PAK_MAX_CBUFS];
    uint16_t ubo_max_sz[2][16];
} Gx2ShaderProg;

// RING_DEFS
static RingUboCacheEntry s_ring_ubo_cache[RING_UBO_SETS * RING_UBO_WAYS];
static RingUboCacheCold  s_ring_ubo_cold[RING_UBO_SETS * RING_UBO_WAYS];
static uint32_t          s_ring_ubo_lru[RING_UBO_SETS >> 5];
// SIMPLE_BAKED_DEFS

static _Alignas(256) uint8_t s_guest[GUEST_SIZE];
static _Alignas(256) uint8_t s_ring[3 * 8192];
static uint8_t *g_guest_arena = s_guest;
static size_t   g_guest_arena_size = sizeof s_guest;
static uint32_t s_zc_ubo_pages[ZC_PAGE_WORDS];
static uint32_t g_gx2_page_dirty_gen[GX2_DIRTY_PAGES] = {1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u};
static uint32_t s_ubo_coh_64k_pages[UBO_COH_64K_WORDS];
static volatile uint32_t g_gx2_pool_change_gen = 1u;
static uint32_t s_last_pool_change_gen = 1u;
static uint32_t s_last_sub_global_dgen = 0u;
static bool     mock_batch_coh = true;
static bool     s_force_guest_ubo_snapshot = true;
static uint64_t s_upd_dirty_lo, s_upd_dirty_hi;
static bool     s_upd_dirty_pending;
static uint32_t s_ring_cache_gen = 1u, s_tex2d_pool_gen = 1u, g_nvn_window_origin = 0u;
static uint32_t s_coh_sub_gen = 1u;
static uint16_t s_cur_mut_gen = 1u;
static uint32_t s_clean_rt_cnt = 0u;

static struct {
    bool initialized;
    uint64_t frame_count;
    uint32_t frame_draws, frame_win_draws, frame_depth_draws, frame_passes;
    uint32_t frame_flushes, total_flushes;
    uint64_t t_first_flush_ns;
} g_gx2;

static struct {
    bool render_enable, pass_is_win_rt, pass_rt_dirty_done, ubo_batch_defer_dirty;
    void *program;
    uint32_t bound_stages, draw_slow_flags, dirty_flags, dirty_vbo_mask, eff_used_streams;
    uint16_t bound_attrib_mask;
    Gx2ShaderProg *last_resolved_sp, *last_bound_sp;
    uint32_t last_win_origin, last_bind_ring_gen, last_bind_tex2d_gen;
    uint32_t dirty_tex_mask[2], dirty_ubo_mask[2];
    uint64_t last_ibo_addr, last_ibo_bytes;
    const void *last_ibo_ptr;
    uint32_t last_ibo_sub, cur_sub_gen, last_ibo_ring_gen;
    bool last_ibo_coh;
    int rt_count;
    NvnTexture *rt_color[8];
    NvnTexture *rt_depth;
    uint8_t ds_state[8];
    NvnBufRange ubos[6][SHADER_PAK_MAX_CBUFS];
    NvnBufRange vbos[16];
    struct {
        const void *ptr; uint32_t size;
        const void *guest_src; uint32_t guest_sz, guest_dgen; bool guest_coh;
    } last_ubo[2][16];
    uint16_t last_ubo_live_mask[2], last_ubo_noncoh_mask[2];
    struct { uint64_t guest_addr, guest_size; } last_vbo[16];
    const GX2Texture *last_tex[2][16];
    struct { uint64_t handle; Gx2TexBackend *tb; uint8_t guest_slot; } last_tex_slot[2][16];
    struct { const uint8_t *src; } last_tex2d[2][16];
    uint32_t rt_bound_tex_mask[2];
    uint8_t *ubo_ring;
    uint32_t ubo_ring_half, ubo_ring_half_cap, ubo_ring_pos;
    uint32_t ubo_ring_dirty_start, ubo_ring_dirty_end, ubo_ring_dirty_modes;
    uint32_t ubo_frame_used_mask, ubo_half_hwm[3];
    uint32_t mid_flush_count, mid_flush_last_draws, mid_flush_last_passes;
    uint64_t mid_flush_last_ns;
} s_st;

static unsigned cnt_inval, cnt_flush_before_draw, cnt_draw_idx, cnt_vs_ubo, cnt_fs_ubo, cnt_time, cnt_gx2_flush;
static unsigned cnt_bind_fast, cnt_replay_list, cnt_rt_clean_inval;
static GX2InvalidateMode last_inval_mode;
static uint64_t mock_now_ns = 10000000ull;
static const void *bound_vs_ptrs[64];
static const void *bound_fs_ptrs[64];
static unsigned bound_vs_n, bound_fs_n;

static void *g_ptr(uint64_t a) { return s_guest + (a - GUEST_LO); }
static const void *g_cptr(uint64_t a) { return s_guest + (a - GUEST_LO); }
static uint64_t g_to_guest(const void *p) { return GUEST_LO + (uint64_t)((const uint8_t *)p - s_guest); }
static inline uint64_t le_ld64(const void *p) { uint64_t v; memcpy(&v, p, sizeof v); return v; }
static bool coh_page_range(uint64_t ga, uint64_t sz, uint32_t *p0, uint32_t *p1) {
    if (!sz || ga < GUEST_LO || ga >= GUEST_HI) return false;
    uint64_t e = ga + sz; if (e > GUEST_HI) e = GUEST_HI;
    *p0 = (uint32_t)((ga - GUEST_LO) >> COH_PAGE_SHIFT);
    *p1 = (uint32_t)(((e - 1ull) - GUEST_LO) >> COH_PAGE_SHIFT);
    if (*p1 >= COH_MAX_PAGES) *p1 = COH_MAX_PAGES - 1u;
    return true;
}
static uint32_t gx2_guest_dirty_gen_at(uint64_t ga, uint64_t sz, bool *coh) {
    (void)sz;
    if (coh) *coh = mock_batch_coh;
    uint32_t gp = (ga >= GUEST_LO && ga < GUEST_HI) ? (uint32_t)((ga - GUEST_LO) >> 16) : 0u;
    return (gp < GX2_DIRTY_PAGES) ? g_gx2_page_dirty_gen[gp] : 1u;
}
static bool mut_gen_pages_clean(uint32_t p0, uint32_t p1, uint16_t g) { (void)p0;(void)p1;(void)g; return true; }
static void DCFlushRange(void *p, uint32_t s) { (void)p;(void)s; }
static void GX2Invalidate(GX2InvalidateMode m, void *p, uint32_t s) { (void)p;(void)s; cnt_inval++; last_inval_mode = m; }
static uint64_t wiiu_time_ns(void) { cnt_time++; return mock_now_ns; }
static void gx2_replay_flush_staged_cpu_to_gpu(void) {}
static void GX2Flush(void) { cnt_gx2_flush++; }
static void GX2SetVertexUniformBlock(uint32_t sl, uint32_t sz, void *p) {
    (void)sl;(void)sz; cnt_vs_ubo++; if (bound_vs_n < 64u) bound_vs_ptrs[bound_vs_n++] = p;
}
static void GX2SetPixelUniformBlock(uint32_t sl, uint32_t sz, void *p) {
    (void)sl;(void)sz; cnt_fs_ubo++; if (bound_fs_n < 64u) bound_fs_ptrs[bound_fs_n++] = p;
}
static void gx2_replay_flush_staged_before_draw(void) { cnt_flush_before_draw++; }
static void upd_ubo_flush_dirty(void) {}
static void replay_bind_ubo4(uint32_t s, uint64_t a, uint64_t sz) { (void)s;(void)a;(void)sz; }
static void replay_list(uint64_t h, int d) { (void)h;(void)d; cnt_replay_list++; }
static GX2PrimitiveMode map_primitive(uint32_t p) { return p; }
static bool nvn_format_has_stencil(uint32_t f) { (void)f; return false; }
static void rt_clean_invalidate_be(Gx2TexBackend *b) { cnt_rt_clean_inval++; if (b) b->clean_kind = 0u; }
static void ubo_batch_begin(void) {}
static void ubo_batch_end(void) {}
static void bind_ubo_block_fast(int st, uint32_t sl, NvnBufRange br, uint32_t msz) {
    (void)msz; cnt_bind_fast++;
    s_st.last_ubo[st][sl].ptr = g_cptr(br.address);
    s_st.last_ubo[st][sl].size = 256u;
    s_st.last_ubo[st][sl].guest_src = g_cptr(br.address);
    s_st.last_ubo[st][sl].guest_sz = 256u;
    s_st.last_ubo[st][sl].guest_coh = true;
}
static void emit_gx2_draw_indexed(GX2PrimitiveMode p, uint32_t c, GX2IndexType it,
                                  const void *idx, uint32_t bv, uint32_t ic, uint32_t bi) {
    (void)p;(void)c;(void)it;(void)idx;(void)bv;(void)ic;(void)bi; cnt_draw_idx++;
}
static void ubo_ring_caches_invalidate(void) {
    if (++s_ring_cache_gen == 0u) s_ring_cache_gen = 1u;
}

// EXTRACTED_FUNCS

static void run_surgical_ubo_flip(void) {
    // SURGICAL_UBO_FLIP_BLOCK
}

int main(void) {
    (void)s_stage_tex2d_min_p; (void)s_stage_tex2d_max_p; (void)s_gmem_ring_has_entries;
    // === TEST C3: upd_ubo_flush_dirty_slow() skips GX2Invalidate under snapshot && !attr && !zc ===
    g_gx2.initialized = true;
    memset(&s_st, 0, sizeof s_st);
    memset(s_zc_ubo_pages, 0, sizeof s_zc_ubo_pages);
    s_force_guest_ubo_snapshot = true;
    cnt_inval = 0u;
    s_upd_dirty_lo = GUEST_LO + 0x1000ull; s_upd_dirty_hi = GUEST_LO + 0x1200ull;
    upd_ubo_flush_dirty_slow();
    assert(cnt_inval == 0u); // SKIPPED!

    // Overlaps active VBO -> MUST invalidate with ATTRIBUTE_BUFFER!
    s_st.vbos[2].address = GUEST_LO + 0x1100ull; s_st.vbos[2].size = 256ull;
    s_upd_dirty_lo = GUEST_LO + 0x1000ull; s_upd_dirty_hi = GUEST_LO + 0x1200ull;
    upd_ubo_flush_dirty_slow();
    assert(cnt_inval == 1u && (last_inval_mode & GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER) != 0u);
    s_st.vbos[2].address = 0ull;

    // Overlaps zero-copy UBO page -> MUST invalidate!
    zc_pages_set(s_zc_ubo_pages, GUEST_LO + 0x2000ull, 256ull);
    s_upd_dirty_lo = GUEST_LO + 0x2000ull; s_upd_dirty_hi = GUEST_LO + 0x2100ull;
    upd_ubo_flush_dirty_slow();
    assert(cnt_inval == 2u);
    memset(s_zc_ubo_pages, 0, sizeof s_zc_ubo_pages);

    // Snapshot disabled -> MUST invalidate!
    s_force_guest_ubo_snapshot = false;
    s_upd_dirty_lo = GUEST_LO + 0x1000ull; s_upd_dirty_hi = GUEST_LO + 0x1200ull;
    upd_ubo_flush_dirty_slow();
    assert(cnt_inval == 3u);
    s_force_guest_ubo_snapshot = true;

    // === TEST C4a: nvn_rt_unpack avoids zeroing unused RT slots/views ===
    NvnTexture t0 = { 10, 0, NULL }, td = { 20, 0, NULL };
    uint8_t raw_cmd[256];
    memset(raw_cmd, 0, sizeof raw_cmd);
    CmdRtRec *rh = (CmdRtRec *)raw_cmd;
    rh->n_color = 1u; rh->has_depth = 1u; rh->view_mask = 0u;
    uint8_t *pl = raw_cmd + sizeof(CmdRtRec);
    NvnTexture *pt0 = &t0, *ptd = &td;
    memcpy(pl, &pt0, sizeof pt0);
    memcpy(pl + sizeof pt0, &ptd, sizeof ptd);
    NvnRtRec out_rt;
    memset(&out_rt, 0xA5, sizeof out_rt); // canary in all unused slots/views!
    int out_n = -1;
    assert(nvn_rt_unpack(raw_cmd, sizeof raw_cmd, &out_rt, &out_n));
    assert(out_n == 1 && out_rt.tex[0] == &t0 && out_rt.depth == &td);
    assert(out_rt.has_view[0] == 0u && out_rt.has_dview == 0u);
    // Unused view[0] & tex[7] still hold canary (proving no full memset(out, 0, sizeof *out)!)
    assert(out_rt.views[0].format == 0xA5A5A5A5u);

    // With view_mask set on slot 0 and depth (bit 8)
    rh->view_mask = (1u << 0) | (1u << 8);
    uint32_t voff = ((2u * (uint32_t)sizeof(NvnTexture *)) + 3u) & ~3u;
    NvnTextureView v0 = { 5u, 1u, 2u, 3u, 1u, 0x25u };
    NvnTextureView vd = { 3u, 0u, 1u, 2u, 1u, 0x33u };
    memcpy(pl + voff, &v0, sizeof v0);
    memcpy(pl + voff + sizeof v0, &vd, sizeof vd);
    assert(nvn_rt_unpack(raw_cmd, sizeof raw_cmd, &out_rt, &out_n));
    assert(out_rt.has_view[0] == 1u && out_rt.views[0].format == 0x25u);
    assert(out_rt.has_dview == 1u && out_rt.dview.format == 0x33u);

    // === TEST C4b: invalidate_last_tex_for_image() surgical dirty_tex_mask ===
    static uint8_t img_rt[32];
    GX2Texture gtex_rt = { .surface = { .image = img_rt } };
    memset(&s_st, 0, sizeof s_st);
    s_st.last_tex[1][3] = &gtex_rt;
    s_st.last_tex_slot[1][3].guest_slot = 5u;
    s_st.rt_bound_tex_mask[1] = (1u << 3);
    s_st.dirty_tex_mask[1] = 0u;
    invalidate_last_tex_for_image(img_rt);
    assert(s_st.dirty_tex_mask[1] == (1u << 5)); // ONLY bit 5 dirtied!
    assert(s_st.last_tex[1][3] == NULL && s_st.last_tex_slot[1][3].guest_slot == 0xFFu);

    // Fallback to 0xFFFFFFFFu when guest_slot >= 32
    s_st.last_tex[1][3] = &gtex_rt;
    s_st.last_tex_slot[1][3].guest_slot = 0xFFu;
    s_st.rt_bound_tex_mask[1] = (1u << 3);
    s_st.dirty_tex_mask[1] = 0u;
    invalidate_last_tex_for_image(img_rt);
    assert(s_st.dirty_tex_mask[1] == 0xFFFFFFFFu);

    // === TEST C4c: maybe_emit_mid_frame_flush() clock throttle (p_delta >= 8u) ===
    cnt_time = 0u; cnt_gx2_flush = 0u;
    g_gx2.frame_draws = 20u; g_gx2.frame_passes = 7u;
    s_st.mid_flush_count = 0u; s_st.mid_flush_last_draws = 0u; s_st.mid_flush_last_passes = 0u;
    maybe_emit_mid_frame_flush();
    assert(cnt_time == 0u && cnt_gx2_flush == 0u); // p_delta == 7 < 8 -> NO clock read!
    g_gx2.frame_passes = 8u;
    maybe_emit_mid_frame_flush();
    assert(cnt_time == 1u); // p_delta == 8 -> queries clock!

    // === TEST Wave Q5 C6c: 128-entry inspect_simple_baked_dl() cache + mutation guard ===
    struct { CmdDrawElemRec dr; CmdHdr end; } simple_dl;
    memset(&simple_dl, 0, sizeof simple_dl);
    simple_dl.dr.op = CMD_DRAW_ELEMENTS; simple_dl.dr.hdr_sz = 32u; simple_dl.dr.size = sizeof(CmdDrawElemRec);
    simple_dl.dr.flags = (1u << 4) | 4u; // U16 + TRIANGLES
    simple_dl.dr.idx_addr = GUEST_LO + 0x4000ull; simple_dl.dr.count = 6u;
    simple_dl.end.op = CMD_END; simple_dl.end.size = sizeof(CmdHdr);
    simple_baked_dl_cache_invalidate();
    uint64_t dl_h = (uint64_t)(uintptr_t)&simple_dl;
    assert(inspect_simple_baked_dl(dl_h) == &simple_dl.dr);
    // Second call hits 128-entry cache!
    assert(inspect_simple_baked_dl(dl_h) == &simple_dl.dr);
    // In-place mutation: replace CMD_END with CMD_BIND_PROGRAM -> MUST catch mutation & return NULL!
    simple_dl.end.op = CMD_BIND_PROGRAM; simple_dl.end.size = sizeof(CmdHdr);
    assert(inspect_simple_baked_dl(dl_h) == NULL);
    // Restore CMD_END + invalidate cache -> succeeds cleanly again
    simple_dl.end.op = CMD_END;
    simple_baked_dl_cache_invalidate();
    assert(inspect_simple_baked_dl(dl_h) == &simple_dl.dr);

    // === TEST Wave Q4 C2 + Wave Q5 C1: UBO ring cache probe + intra-batch dedupe + populate + 0-miss flush skip ===
    memset(&s_st, 0, sizeof s_st);
    memset(&g_gx2, 0, sizeof g_gx2);
    memset(s_ring_ubo_cache, 0, sizeof s_ring_ubo_cache);
    memset(s_ring_ubo_cold,  0, sizeof s_ring_ubo_cold);
    memset(s_ring_ubo_lru,   0, sizeof s_ring_ubo_lru);
    g_gx2.initialized = true;
    s_st.render_enable = true;
    s_st.pass_rt_dirty_done = true;
    s_st.program = (void *)0x1;
    s_st.bound_stages = 3u;
    s_st.bound_attrib_mask = 1u;
    s_st.rt_count = 1;
    Gx2TexBackend clean_be = { .clean_kind = 1u };
    NvnTexture clean_rt = { .id = 1u, .format = 0u, .backend = &clean_be };
    s_st.rt_color[0] = &clean_rt;
    s_clean_rt_cnt = 1u;
    s_st.ubo_ring = s_ring;
    s_st.ubo_ring_half = 0u;
    s_st.ubo_ring_half_cap = 8192u;
    s_st.ubo_ring_pos = 0u;
    s_st.ubo_ring_dirty_start = 0xFFFFFFFFu;
    Gx2ShaderProg sp;
    memset(&sp, 0, sizeof sp);
    sp.vs = (void *)0x2; sp.has_pak_meta = true; sp.is_fallback = false;
    sp.used_ubo_mask[0] = (1u << 1); sp.used_ubo_mask[1] = (1u << 2);
    sp.ubo_to_bind[0][1] = 3u; sp.ubo_to_bind[1][2] = 4u;
    sp.ubo_max_sz[0][3] = 256u; sp.ubo_max_sz[1][4] = 512u; // max_clamp = 512!
    s_st.last_resolved_sp = &sp; s_st.last_bound_sp = &sp;
    s_st.last_bind_ring_gen = s_ring_cache_gen; s_st.last_bind_tex2d_gen = s_tex2d_pool_gen;
    static uint16_t dummy_ibo[16];
    s_st.last_ibo_addr = simple_dl.dr.idx_addr; s_st.last_ibo_bytes = 32ull;
    s_st.last_ibo_ptr = dummy_ibo; s_st.last_ibo_sub = 0u; s_st.cur_sub_gen = 0u;

    // Populate guest UBOs A (0x1000) and B (0x2000); pre-cache A as instance 0 would in replay_list!
    memset(g_ptr(GUEST_LO + 0x1000ull), 0x11, 512u);
    memset(g_ptr(GUEST_LO + 0x2000ull), 0x22, 512u);
    static _Alignas(256) uint8_t cached_a_buf[512];
    memset(cached_a_buf, 0x11, 512u);
    {
        const uint8_t *src_a = (const uint8_t *)g_cptr(GUEST_LO + 0x1000ull);
        uint32_t set_a = (uint32_t)((((uintptr_t)src_a >> 8) ^ ((uintptr_t)src_a >> 14)) & (RING_UBO_SETS - 1u));
        RingUboCacheEntry *ea = &s_ring_ubo_cache[set_a * RING_UBO_WAYS];
        ea->src = src_a; ea->dst = cached_a_buf; ea->gen = s_ring_cache_gen;
        ea->sub_gen = s_coh_sub_gen; ea->src_size = 512u;
        ea->sz_blocks = RING_UBO_PACK_SZ(512u, true); ea->mut_gen = s_cur_mut_gen;
    }

    struct { CmdCallUboBatchRec hdr; uint64_t addrs[5]; } batch;
    memset(&batch, 0, sizeof batch);
    batch.hdr.handle   = dl_h;
    batch.hdr.ubo_slot = 0xFFFF0201u; // VS slot 1, FS slot 2
    batch.hdr.ubo_size = 512u;
    batch.hdr.count    = 5u;
    // Sequence: A (inst0), B (miss #0), B (consec dup), A (s_ring_ubo_cache hit!), B (intra-batch dedupe hit!)
    batch.addrs[0] = GUEST_LO + 0x1000ull;
    batch.addrs[1] = GUEST_LO + 0x2000ull;
    batch.addrs[2] = GUEST_LO + 0x2000ull;
    batch.addrs[3] = GUEST_LO + 0x1000ull;
    batch.addrs[4] = GUEST_LO + 0x2000ull;

    cnt_flush_before_draw = cnt_draw_idx = cnt_vs_ubo = cnt_fs_ubo = cnt_replay_list = cnt_rt_clean_inval = 0u;
    bound_vs_n = bound_fs_n = 0u;
    replay_call_ubo_batch(&batch.hdr, 0);
    assert(cnt_replay_list == 1u);          // instance 0
    assert(cnt_draw_idx == 4u);             // instances 1..4
    assert(cnt_rt_clean_inval == 0u);       // Q5 C4: gated on !pass_rt_dirty_done!
    assert(cnt_flush_before_draw == 1u);    // ONE flush/sync for B!
    assert(s_st.ubo_ring_pos == 1u * 512u); // Q5 C1: ONLY B staged ONCE (A hit cache, 2nd B deduped)!
    assert(s_st.ubo_ring_dirty_start == 0u && s_st.ubo_ring_dirty_end == 1u * 512u);
    assert(cnt_vs_ubo == 3u && cnt_fs_ubo == 3u);
    assert(bound_vs_ptrs[0] == bound_fs_ptrs[0]);
    assert(bound_vs_ptrs[1] == cached_a_buf);     // A reused cached_a_buf!
    assert(bound_vs_ptrs[2] == bound_vs_ptrs[0]); // 2nd B reused intra-batch staged B!
    assert(((const uint8_t *)bound_vs_ptrs[0])[0] == 0x22u);
    assert(s_st.ubos[0][1].address == GUEST_LO + 0x2000ull);
    assert(s_st.last_ubo[0][3].guest_src == g_cptr(GUEST_LO + 0x2000ull));
    assert(s_st.last_ubo[1][4].guest_src == g_cptr(GUEST_LO + 0x2000ull));
    assert(g_gx2.frame_draws == 4u);

    // Batch 2 (subsequent pass with [A, B, A]): BOTH A and B hit s_ring_ubo_cache -> 0 ring bytes, 0 flush!
    // Even when ubo_ring_pos is at half_cap, miss_cnt == 0 still takes the zero-copy fast path!
    // Simulate instance 0 (replay_list) binding A (cached_a_buf) before instances 1..2
    s_st.last_ubo[0][3].ptr = cached_a_buf; s_st.last_ubo[0][3].size = 512u;
    s_st.last_ubo[1][4].ptr = cached_a_buf; s_st.last_ubo[1][4].size = 512u;
    uint32_t saved_pos = s_st.ubo_ring_pos;
    s_st.ubo_ring_pos = s_st.ubo_ring_half_cap;
    batch.hdr.count = 3u;
    batch.addrs[0] = GUEST_LO + 0x1000ull;
    batch.addrs[1] = GUEST_LO + 0x2000ull;
    batch.addrs[2] = GUEST_LO + 0x1000ull;
    cnt_flush_before_draw = cnt_draw_idx = cnt_vs_ubo = cnt_fs_ubo = cnt_bind_fast = 0u;
    bound_vs_n = bound_fs_n = 0u;
    replay_call_ubo_batch(&batch.hdr, 0);
    assert(cnt_draw_idx == 2u);
    assert(cnt_bind_fast == 0u);                     // Did NOT fall back despite ring at half_cap!
    assert(s_st.ubo_ring_pos == s_st.ubo_ring_half_cap); // ZERO new ring bytes!
    assert(cnt_flush_before_draw == 0u);             // ZERO flush on 0 misses!
    assert(bound_vs_ptrs[0] == s_ring + 0u && bound_vs_ptrs[1] == cached_a_buf);
    s_st.ubo_ring_pos = saved_pos;
    // Final instance was cache hit A -> s_st.ubos & last_ubo accurately reflect A!
    assert(s_st.ubos[0][1].address == GUEST_LO + 0x1000ull);
    assert(s_st.last_ubo[0][3].guest_src == g_cptr(GUEST_LO + 0x1000ull));
    assert(s_st.last_ubo[1][4].guest_src == g_cptr(GUEST_LO + 0x1000ull));

    // Verify Q5 C4 batch guard fires when !pass_rt_dirty_done
    s_st.pass_rt_dirty_done = false;
    clean_be.clean_kind = 1u;
    cnt_rt_clean_inval = 0u;
    replay_call_ubo_batch(&batch.hdr, 0);
    assert(cnt_rt_clean_inval == 1u && clean_be.clean_kind == 0u);
    s_clean_rt_cnt = 0u;
    s_st.pass_rt_dirty_done = true;

    // Fallback when ring nearly full with 3 fresh misses C, D, E: shared VS/FS single-probe bind!
    batch.hdr.count = 4u;
    batch.addrs[0] = GUEST_LO + 0x1000ull;
    batch.addrs[1] = GUEST_LO + 0x3000ull;
    batch.addrs[2] = GUEST_LO + 0x5000ull;
    batch.addrs[3] = GUEST_LO + 0x6000ull;
    s_st.ubo_ring_pos = 8000u; // cannot fit contiguous 3 * 512
    cnt_bind_fast = cnt_draw_idx = cnt_fs_ubo = 0u;
    replay_call_ubo_batch(&batch.hdr, 0);
    assert(cnt_draw_idx == 3u);
    assert(cnt_bind_fast == 3u); // 1 probe per unique addr (shared across VS+FS!), NOT 6!

    // === TEST Wave Q6 A.6: replay_call_ubo_batch count=100 (>64), static-UBO cache hit, & hoisted VS-only/FS-only loops ===
    ring_ubo_occ_clear();
    static_ubo_invalidate_all(true);
    memset(s_ubo_coh_64k_pages, 0, sizeof s_ubo_coh_64k_pages);
    mock_batch_coh = false;
    g_gx2_page_dirty_gen[0] = 7u;
    // Promote static UBO at GUEST_LO + 0x7000 across 2 consecutive frames
    memset(g_ptr(GUEST_LO + 0x7000ull), 0x77, 256u);
    const uint8_t *stat_src = (const uint8_t *)g_cptr(GUEST_LO + 0x7000ull);
    g_gx2.frame_count = 30ull;
    assert(static_ubo_maybe_promote(stat_src, 256u, 256u) == NULL); // frame 1 cand
    g_gx2.frame_count = 31ull;
    StaticUboEntry *promoted_se = static_ubo_maybe_promote(stat_src, 256u, 256u);
    assert(promoted_se != NULL && ptr_in_static_ubo_mem(promoted_se->dst));
    // Run 100-instance batch where instances 1..99 all reference promoted static UBO (0 ring allocs, 0 fallback!)
    struct { CmdCallUboBatchRec hdr; uint64_t addrs[100]; } big_batch;
    memset(&big_batch, 0, sizeof big_batch);
    big_batch.hdr.handle   = dl_h;
    big_batch.hdr.ubo_slot = 0xFFFF0201u;
    big_batch.hdr.ubo_size = 256u;
    big_batch.hdr.count    = 100u;
    big_batch.addrs[0] = GUEST_LO + 0x1000ull;
    for (uint32_t i = 1u; i < 100u; i++) big_batch.addrs[i] = GUEST_LO + 0x7000ull;
    s_st.ubo_ring_pos = 0u;
    s_ring_cache_gen++;
    s_st.last_bind_ring_gen = s_ring_cache_gen;
    s_st.last_ubo[0][3].ptr = NULL; s_st.last_ubo[1][4].ptr = NULL;
    cnt_bind_fast = cnt_draw_idx = cnt_vs_ubo = cnt_fs_ubo = cnt_flush_before_draw = 0u;
    bound_vs_n = bound_fs_n = 0u;
    replay_call_ubo_batch(&big_batch.hdr, 0);
    assert(cnt_draw_idx == 99u);            // Handled count=100 (>64) on fast path!
    assert(cnt_bind_fast == 0u);            // ZERO fallback!
    assert(s_st.ubo_ring_pos == 0u);        // ZERO ring bytes allocated — static-UBO hit!
    assert(cnt_vs_ubo == 1u && cnt_fs_ubo == 1u); // Bound once, deduped for remaining 98 draws!
    assert(bound_vs_ptrs[0] == promoted_se->dst && bound_fs_ptrs[0] == promoted_se->dst);
    // Test VS-only hoisted loop (used_ubo_mask[1] == 0)
    sp.used_ubo_mask[1] = 0u;
    s_st.last_ubo[0][3].ptr = NULL;
    cnt_draw_idx = cnt_vs_ubo = cnt_fs_ubo = 0u;
    replay_call_ubo_batch(&big_batch.hdr, 0);
    assert(cnt_draw_idx == 99u && cnt_vs_ubo == 1u && cnt_fs_ubo == 0u);
    // Test FS-only hoisted loop (used_ubo_mask[0] == 0, used_ubo_mask[1] = (1<<2))
    sp.used_ubo_mask[0] = 0u; sp.used_ubo_mask[1] = (1u << 2);
    s_st.dirty_ubo_mask[0] = s_st.dirty_ubo_mask[1] = 0u;
    s_st.last_ubo[1][4].ptr = NULL;
    cnt_draw_idx = cnt_vs_ubo = cnt_fs_ubo = 0u;
    replay_call_ubo_batch(&big_batch.hdr, 0);
    assert(cnt_draw_idx == 99u && cnt_vs_ubo == 0u && cnt_fs_ubo == 1u);
    sp.used_ubo_mask[0] = (1u << 1);
    static_ubo_invalidate_range(GUEST_LO + 0x7000ull, 64ull);
    static_ubo_on_barrier();
    mock_batch_coh = true;

    // === TEST C2b + Wave Q6: Surgical last_ubo flip preserves static MEM2 & Static-UBO ptr/size (clearing guest_src) ===
    static uint8_t static_mem2_ubo[256];
    memset(&s_st.last_ubo, 0, sizeof s_st.last_ubo);
    s_st.last_ubo_live_mask[0] = s_st.last_ubo_live_mask[1] = 0u;
    s_st.last_ubo_noncoh_mask[0] = s_st.last_ubo_noncoh_mask[1] = 0u;
    // Slot 0: immutable static MEM2 UBO (guest_src == NULL, ptr outside ubo_ring) -> PRESERVED!
    s_st.last_ubo[0][0].ptr = static_mem2_ubo; s_st.last_ubo[0][0].size = 256u; s_st.last_ubo[0][0].guest_src = NULL;
    // Slot 1: ubo_ring-backed (guest_src == NULL, ptr inside ubo_ring) -> CLEARED!
    s_st.last_ubo[0][1].ptr = s_ring + 512u; s_st.last_ubo[0][1].size = 256u; s_st.last_ubo[0][1].guest_src = NULL;
    // Slot 2: guest-backed outside ring (zero-copy/non-coherent, guest_src != NULL) -> CLEARED!
    s_st.last_ubo[1][2].ptr = s_guest + 256u; s_st.last_ubo[1][2].size = 256u; s_st.last_ubo[1][2].guest_src = s_guest + 256u;
    s_st.last_ubo_live_mask[1] = (1u << 2); s_st.last_ubo_noncoh_mask[1] = (1u << 2);
    // Slot 3: Wave Q6 Persistent Static-UBO slot (ptr inside s_static_ubo_mem, guest_src != NULL) ->
    // ptr/size PRESERVED for cross-frame pointer-equality, guest_src CLEARED so next frame validates!
    s_st.last_ubo[0][3].ptr = s_static_ubo_mem; s_st.last_ubo[0][3].size = 256u;
    s_st.last_ubo[0][3].guest_src = s_guest + 0x7000u; s_st.last_ubo[0][3].guest_sz = 256u;
    s_st.last_ubo_live_mask[0] = (1u << 3); s_st.last_ubo_noncoh_mask[0] = (1u << 3);
    run_surgical_ubo_flip();
    assert(s_st.last_ubo[0][0].ptr == static_mem2_ubo && s_st.last_ubo[0][0].size == 256u);
    assert(s_st.last_ubo[0][1].ptr == NULL && s_st.last_ubo[0][1].size == 0u);
    assert(s_st.last_ubo[1][2].ptr == NULL && s_st.last_ubo[1][2].guest_src == NULL);
    assert(s_st.last_ubo_live_mask[1] == 0u && s_st.last_ubo_noncoh_mask[1] == 0u);
    assert(s_st.last_ubo[0][3].ptr == s_static_ubo_mem && s_st.last_ubo[0][3].size == 256u);
    assert(s_st.last_ubo[0][3].guest_src == NULL && s_st.last_ubo_live_mask[0] == 0u);

    puts("PASS: Wave Q4 C2/C3/C4 + Wave Q6 A.6 UBO batch (count=100, static-UBO, hoisted loops), surgical flip & C3/C4 tests");
    return 0;
}
'''
    full_c = (
        harness
        .replace("// RING_DEFS", ring_defs)
        .replace("// SIMPLE_BAKED_DEFS", simple_baked_defs)
        .replace("// EXTRACTED_FUNCS", funcs)
        .replace("// SURGICAL_UBO_FLIP_BLOCK", surgical_ubo_flip_block)
    )
    with tempfile.TemporaryDirectory(prefix="acnh-q4-c234-") as tmp:
        c_path = Path(tmp) / "test_q4.c"
        exe = Path(tmp) / "test_q4"
        c_path.write_text(full_c)
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def run_q5_c5_and_prof_harness(src: str) -> None:
    funcs = "\n\n".join([
        extract_fn(src, "prof_add_excl_rt_clr"),
        extract_fn(src, "read_guest_le_f32"),
        extract_fn(src, "tri_contains_pt"),
        extract_fn(src, "tri_covers_ndc_square"),
        extract_fn(src, "strip_quad_covers_ndc_square"),
        extract_fn(src, "pt_near"),
        extract_fn(src, "two_tris_cover_ndc_square"),
        extract_fn(src, "cb_format_required_cmask"),
        extract_fn(src, "draw_geom_covers_full_ndc"),
        extract_fn(src, "resolve_pending_color_clears_before_draw"),
    ])

    harness = r'''
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define GUEST_LO 0x10000000ull
#define GUEST_SIZE 0x00010000ull
#define GUEST_HI (GUEST_LO + GUEST_SIZE)
#define SHADER_PAK_FLAG_USES_DISCARD (1u << 2)
#define DRAW_SLOW_PENDING_CLR (1u << 4)
#define GX2_TEX_FF_CB_INVAL  (1u << 4)
#define GX2_TEX_FF_DB_INVAL  (1u << 5)
#define GX2_TEX_FF_DB_EXPAND (1u << 7)

#define GX2_SURFACE_FORMAT_UNORM_R8             0x01u
#define GX2_SURFACE_FORMAT_UNORM_R16            0x02u
#define GX2_SURFACE_FORMAT_FLOAT_R16            0x03u
#define GX2_SURFACE_FORMAT_FLOAT_R32            0x04u
#define GX2_SURFACE_FORMAT_UNORM_R8_G8          0x05u
#define GX2_SURFACE_FORMAT_UNORM_R16_G16        0x06u
#define GX2_SURFACE_FORMAT_FLOAT_R16_G16        0x07u
#define GX2_SURFACE_FORMAT_FLOAT_R32_G32        0x08u
#define GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10    0x09u
#define GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8    0x1Au

typedef uint32_t GX2SurfaceFormat;
typedef struct { uint16_t op; uint8_t hdr_sz; uint8_t flags; uint32_t size; } CmdHdr;
typedef struct { uint16_t op; uint8_t hdr_sz; uint8_t flags; uint32_t size; uint32_t first, count, base_inst, inst_cnt; } CmdDrawArraysRec;
typedef struct { uint16_t op; uint8_t hdr_sz; uint8_t flags; uint32_t size; uint64_t idx_addr; uint32_t count, base_vtx, base_inst, inst_cnt; } CmdDrawElemRec;
typedef struct { uint64_t address, size; } NvnBufRange;
typedef struct { uint32_t width, height, format; } NvnTexture;
typedef struct { uint32_t width, height; GX2SurfaceFormat format; void *image; } GX2Surface;
typedef struct { GX2Surface surface; uint32_t viewMip; } GX2ColorBuffer;
typedef struct { GX2Surface surface; } GX2DepthBuffer;
typedef struct { GX2Surface surface; } GX2Texture;
typedef struct { GX2Texture tex; uint8_t fast_flags; } Gx2TexBackend;
typedef struct { struct { uint32_t db_shader_control, cb_shader_mask; } regs; } GX2PixelShader;
typedef struct {
    GX2PixelShader *ps;
    bool has_pak_meta, is_fallback;
    uint32_t used_ubo_mask[2];
    uint32_t vs_attrib_mask;
    struct { uint8_t vs_ssbo_read, vs_tex_count; uint32_t key_flags, fs_omap_target; } pak;
} Gx2ShaderProg;
typedef struct { Gx2TexBackend *tb; } ResolvedTex;

static uint8_t s_guest[GUEST_SIZE];
static uint32_t g_nvn_window_origin = 0u;
static uint32_t g_nvn_depth_mode = 0u;
static struct { uint64_t rt_ns, clear_ns; } s_prof;
static uint64_t mock_prof_clock = 0ull;
static uint64_t prof_now(void) { return mock_prof_clock; }

static struct {
    uint8_t pending_clr_cb_mask;
    bool    pending_clr_db;
    uint32_t draw_slow_flags;
    int     nattrib, nstream, rt_count;
    uint32_t attribs[16];
    uint32_t streams[16][2];
    NvnBufRange vbos[16];
    bool    prim_restart_en;
    uint32_t prim_restart_idx;
    uint8_t color_state[4], ds_state[4], poly_state[4];
    struct { bool a2c; } ms_state;
    uint32_t channel_mask;
    GX2ColorBuffer *bound_cb[8];
    GX2DepthBuffer *bound_db;
    NvnTexture     *rt_color[8];
    NvnTexture     *rt_depth;
    float cur_rt_drs_x, cur_rt_drs_y;
    bool vp_valid, scissor_valid;
    float vp[4];
    int32_t scissor[4];
} s_st;

static unsigned cnt_materialize;
static uint8_t last_mat_cb;
static const void *mock_sampled_img = NULL;

static const void *g_cptr(uint64_t a) { return s_guest + (a - GUEST_LO); }
static uint16_t g_ld16(uint64_t a) { uint16_t v; memcpy(&v, s_guest + (a - GUEST_LO), 2); return v; }
static uint32_t g_ld32(uint64_t a) { uint32_t v; memcpy(&v, s_guest + (a - GUEST_LO), 4); return v; }
static bool nvn_format_has_stencil(uint32_t f) { return f == 0x33u; }
static bool is_image_bound_in_last_tex(const void *img) { return img != NULL && img == mock_sampled_img; }
static void materialize_pending_clears(uint8_t cb_mask, bool flush_db) {
    (void)flush_db;
    cnt_materialize++;
    last_mat_cb = cb_mask;
    s_st.pending_clr_cb_mask &= (uint8_t)~cb_mask;
}
static void ensure_tex_gpu_readable(Gx2TexBackend *b) { (void)b; }

// EXTRACTED_FUNCS

static void write_f32_le(uint64_t ga, float f) {
    uint32_t u; memcpy(&u, &f, 4);
    s_guest[ga - GUEST_LO + 0] = (uint8_t)(u & 0xFFu);
    s_guest[ga - GUEST_LO + 1] = (uint8_t)((u >> 8) & 0xFFu);
    s_guest[ga - GUEST_LO + 2] = (uint8_t)((u >> 16) & 0xFFu);
    s_guest[ga - GUEST_LO + 3] = (uint8_t)((u >> 24) & 0xFFu);
}

static void write_u16_le(uint64_t ga, uint16_t v) {
    s_guest[ga - GUEST_LO + 0] = (uint8_t)(v & 0xFFu);
    s_guest[ga - GUEST_LO + 1] = (uint8_t)((v >> 8) & 0xFFu);
}

int main(void) {
    // === TEST Arch B C2: prof_add_excl_rt_clr() eliminates rt_ns / clear_ns double-counting ===
    memset(&s_prof, 0, sizeof s_prof);
    mock_prof_clock = 1000ull;
    // Outer handle_clear_color starts at t=1000, calls nested ensure_pending_rt_bound_cold (+300ns to rt_ns), ends at t=1500
    uint64_t t_outer = prof_now(), r0 = s_prof.rt_ns, c0 = s_prof.clear_ns;
    mock_prof_clock = 1100ull;
    s_prof.rt_ns += 300ull;
    mock_prof_clock = 1500ull;
    prof_add_excl_rt_clr(&s_prof.clear_ns, t_outer, r0, c0);
    assert(s_prof.rt_ns == 300ull && s_prof.clear_ns == 200ull); // 300 + 200 = 500ns total, ZERO double-count!

    // === TEST Wave Q5 C5: cb_format_required_cmask() + expanded fullscreen clear elision ===
    assert(cb_format_required_cmask(GX2_SURFACE_FORMAT_UNORM_R8) == 0x1u);
    assert(cb_format_required_cmask(GX2_SURFACE_FORMAT_FLOAT_R16) == 0x1u);
    assert(cb_format_required_cmask(GX2_SURFACE_FORMAT_FLOAT_R32) == 0x1u);
    assert(cb_format_required_cmask(GX2_SURFACE_FORMAT_UNORM_R8_G8) == 0x3u);
    assert(cb_format_required_cmask(GX2_SURFACE_FORMAT_FLOAT_R16_G16) == 0x3u);
    assert(cb_format_required_cmask(GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10) == 0x7u);
    assert(cb_format_required_cmask(GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8) == 0xFu);

    static uint8_t img0[16], img1[16];
    GX2ColorBuffer cb0 = { .surface = { 1280u, 720u, GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8, img0 }, .viewMip = 0u };
    GX2ColorBuffer cb1 = { .surface = { 1280u, 720u, GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10, img1 }, .viewMip = 0u };
    NvnTexture tex0 = { 1280u, 720u, 0x25u }, tex1 = { 1280u, 720u, 0x26u };
    GX2PixelShader ps = { .regs = { .db_shader_control = 0u, .cb_shader_mask = 0x7Fu } }; // slot0=0xF, slot1=0x7
    Gx2ShaderProg sp;
    memset(&sp, 0, sizeof sp);
    sp.ps = &ps; sp.has_pak_meta = true; sp.vs_attrib_mask = 1u;
    sp.pak.fs_omap_target = 0x7Fu; // slot0=0xF, slot1=0x7

    memset(&s_st, 0, sizeof s_st);
    s_st.nattrib = 1; s_st.nstream = 1; s_st.rt_count = 2;
    s_st.attribs[0] = 0x16u; // FLOAT_32_32, stream 0, off 0
    s_st.streams[0][0] = 8u; s_st.streams[0][1] = 0u;
    s_st.vbos[0].address = GUEST_LO; s_st.vbos[0].size = 256ull;
    s_st.color_state[0] = 0u; s_st.color_state[1] = 3u; s_st.color_state[2] = 0u;
    s_st.poly_state[0] = 0u; s_st.poly_state[2] = 2u;
    s_st.channel_mask = 0x7Fu; // slot0=0xF (RGBA8), slot1=0x7 (R11G11B10F)
    s_st.bound_cb[0] = &cb0; s_st.bound_cb[1] = &cb1;
    s_st.rt_color[0] = &tex0; s_st.rt_color[1] = &tex1;
    s_st.cur_rt_drs_x = 1.0f; s_st.cur_rt_drs_y = 1.0f;
    s_st.vp_valid = true; s_st.vp[0] = 0.0f; s_st.vp[1] = 0.0f; s_st.vp[2] = 1280.0f; s_st.vp[3] = 720.0f;
    s_st.scissor_valid = true; s_st.scissor[0] = 0; s_st.scissor[1] = 0; s_st.scissor[2] = 1280; s_st.scissor[3] = 720;

    ResolvedTex resolved[2][16];
    memset(resolved, 0, sizeof resolved);
    uint8_t resolved_cnt[2] = { 0u, 0u };

    // 1) 6-vert 2-triangle indexed fullscreen quad (U16_LE) -> elides BOTH RGBA8 (0xF) and R11G11B10F (0x7)!
    const float qv[4][2] = { {-1.0f, -1.0f}, {1.0f, -1.0f}, {1.0f, 1.0f}, {-1.0f, 1.0f} };
    for (int i = 0; i < 4; i++) {
        write_f32_le(GUEST_LO + (uint64_t)i * 8ull,      qv[i][0]);
        write_f32_le(GUEST_LO + (uint64_t)i * 8ull + 4u, qv[i][1]);
    }
    const uint16_t qi[6] = { 0u, 1u, 2u, 0u, 2u, 3u };
    uint64_t ib_ga = GUEST_LO + 0x1000ull;
    for (int i = 0; i < 6; i++) write_u16_le(ib_ga + (uint64_t)i * 2ull, qi[i]);
    CmdDrawElemRec de = { .flags = (1u << 4) | 4u, .idx_addr = ib_ga, .count = 6u, .inst_cnt = 1u };

    s_st.pending_clr_cb_mask = 0x3u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&de, true, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 0u && s_st.pending_clr_cb_mask == 0u);

    // 2) 4-vert QUADS (prim=7) non-indexed with vec4 (fmt=0x2E, w=2.0f -> x/w, y/w in [-1,1]) -> elides!
    s_st.attribs[0] = 0x2Eu; s_st.streams[0][0] = 16u;
    for (int i = 0; i < 4; i++) {
        write_f32_le(GUEST_LO + (uint64_t)i * 16ull +  0u, qv[i][0] * 2.0f);
        write_f32_le(GUEST_LO + (uint64_t)i * 16ull +  4u, qv[i][1] * 2.0f);
        write_f32_le(GUEST_LO + (uint64_t)i * 16ull +  8u, 0.0f);
        write_f32_le(GUEST_LO + (uint64_t)i * 16ull + 12u, 2.0f);
    }
    CmdDrawArraysRec da_quad = { .flags = 7u, .first = 0u, .count = 4u, .inst_cnt = 1u };
    s_st.pending_clr_cb_mask = 0x3u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 0u && s_st.pending_clr_cb_mask == 0u);

    // 3) Negative: w <= 0.0f -> MUST NOT elide!
    write_f32_le(GUEST_LO + 12u, -1.0f);
    s_st.pending_clr_cb_mask = 0x1u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 1u && last_mat_cb == 0x1u);
    write_f32_le(GUEST_LO + 12u, 2.0f);

    // 3b) Clip-space z check: z/w = 1.25f (> 1.0f) -> MUST NOT elide; z/w = -0.5f accepted under depth_mode=0 ([-1,1]), rejected under depth_mode=1 ([0,1])!
    write_f32_le(GUEST_LO + 8u, 2.5f); // z/w = 1.25 > 1.0
    s_st.pending_clr_cb_mask = 0x1u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 1u);
    write_f32_le(GUEST_LO + 8u, -1.0f); // z/w = -0.5
    g_nvn_depth_mode = 0u;
    s_st.pending_clr_cb_mask = 0x1u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 0u && s_st.pending_clr_cb_mask == 0u);
    g_nvn_depth_mode = 1u; // ZERO_TO_ONE -> -0.5 clipped!
    s_st.pending_clr_cb_mask = 0x1u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 1u);
    g_nvn_depth_mode = 0u;
    write_f32_le(GUEST_LO + 8u, 0.0f);

    // 4) Negative: PS discard flag OR KILL_ENABLE -> MUST NOT elide!
    sp.pak.key_flags = SHADER_PAK_FLAG_USES_DISCARD;
    s_st.pending_clr_cb_mask = 0x1u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 1u);
    sp.pak.key_flags = 0u;

    ps.regs.db_shader_control = (1u << 6); // KILL_ENABLE
    s_st.pending_clr_cb_mask = 0x1u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 1u);
    ps.regs.db_shader_control = 0u;

    // 5) Negative: vs_tex_count > 0 -> MUST NOT elide!
    sp.pak.vs_tex_count = 1u;
    s_st.pending_clr_cb_mask = 0x1u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 1u);
    sp.pak.vs_tex_count = 0u;

    // 6) Negative: partial cmask (0x7) on RGBA8 (requires 0xF) -> MUST NOT elide slot 0, STILL elides R11G11B10F slot 1!
    s_st.channel_mask = 0x77u;
    s_st.pending_clr_cb_mask = 0x3u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 1u && last_mat_cb == 0x1u); // slot 1 elided, slot 0 materialized!
    s_st.channel_mask = 0x7Fu;

    // 7) Negative: degenerate 6-vert duplicate triangle (same 3 vertices twice) -> MUST NOT elide!
    const float bad6_x[6] = { -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f };
    const float bad6_y[6] = { -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f };
    assert(two_tris_cover_ndc_square(bad6_x, bad6_y) == false);

    // 8) Negative: MRT size mismatch (cb1 640x360 != cb0 1280x720) -> elides cb0 ONLY, materializes cb1!
    cb1.surface.width = 640u; cb1.surface.height = 360u;
    s_st.pending_clr_cb_mask = 0x3u; cnt_materialize = 0u;
    resolve_pending_color_clears_before_draw((const CmdHdr *)&da_quad, false, &sp, resolved, resolved_cnt);
    assert(cnt_materialize == 1u && last_mat_cb == 0x2u);

    puts("PASS: Wave Q5 C5 fullscreen opaque overwrite clear elision & Arch B C2 exclusive GX2_PROF timing tests");
    return 0;
}
'''
    full_c = harness.replace("// EXTRACTED_FUNCS", funcs)
    with tempfile.TemporaryDirectory(prefix="acnh-q5-c5-") as tmp:
        c_path = Path(tmp) / "test_q5_c5.c"
        exe = Path(tmp) / "test_q5_c5"
        c_path.write_text(full_c)
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def run_q6_mem1_recycle_harness(tex_src: str) -> None:
    funcs = "\n\n".join([
        extract_fn(tex_src, "rt_recycle_budget_bytes"),
        extract_fn(tex_src, "rt_recycle_entry_bytes"),
        extract_fn(tex_src, "rt_recycle_total_bytes"),
        extract_fn(tex_src, "rt_recycle_entry_mem1_bytes"),
        extract_fn(tex_src, "rt_recycle_mem1_bytes"),
        extract_fn(tex_src, "rt_recycle_pick_lru_victim_mem1"),
        extract_fn(tex_src, "rt_recycle_pick_lru_victim"),
        extract_fn(tex_src, "rt_recycle_park"),
        extract_fn(tex_src, "gx2_tex_rt_alloc_prefer_mem1_ex"),
    ])

    harness = r'''
#include <assert.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

typedef int64_t OSTime;
typedef uint32_t GX2SurfaceFormat;
typedef uint32_t GX2TileMode;
#define RT_RECYCLE_CAP        16u
#define RT_RECYCLE_MAX_BYTES  (3584u << 10)
#define RT_RECYCLE_MED_BYTES  (4u << 20)
#define RT_RECYCLE_HIGH_BYTES (6u << 20)
#define LOG(...) do {} while (0)

typedef struct {
    void *image, *mipmaps;
    uint32_t dim, width, height, depth, mipLevels, imageSize, mipmapSize, use;
    GX2SurfaceFormat format;
    GX2TileMode tileMode;
} GX2Surface;
typedef struct { GX2Surface surface; } GX2Texture;
typedef struct { void *hiZPtr; uint32_t hiZSize; } GX2DepthBuffer;
typedef struct {
    GX2Texture tex;
    GX2DepthBuffer db;
    bool image_mem1, mip_mem1, hiz_mem1, is_depth, gpu_owned;
} Gx2TexBackend;
typedef struct {
    bool used, is_depth, image_mem1, mip_mem1, hiz_mem1;
    uint32_t dim, width, height, depth, mipLevels, imageSize, mipmapSize, hiZSize, use;
    GX2SurfaceFormat gx2_fmt;
    GX2TileMode tileMode;
    void *image, *mipmaps, *hiZPtr;
    OSTime retire_ts;
    uint64_t retire_frame;
} RetiredRtSurface;

static RetiredRtSurface s_recycle_storage[RT_RECYCLE_CAP];
static RetiredRtSurface *s_rt_recycle = s_recycle_storage;
static uint32_t s_deferred_free_count = 0u;

static struct {
    bool initialized;
    uint64_t mem1_rt_allocs, mem2_rt_fallbacks;
} g_gx2;

static size_t mock_m1_free = (16u << 20);
static size_t mock_m1_max  = (12u << 20);
static size_t mock_m2_rt_free = (2u << 20);
static OSTime mock_retired_ts = 100;
static unsigned cnt_defer_free, cnt_free_mem1, cnt_free_mem2, cnt_reap_def, cnt_evict_idle, cnt_mem2_alloc;
static bool mock_reap_frees_deferred = false;
static uint8_t mock_mem1_blk[16], mock_mem2_blk[16];

static size_t wiiu_mem1_free_bytes(void) { return mock_m1_free; }
static size_t wiiu_mem1_max_alloc_bytes(size_t a) { (void)a; return mock_m1_max; }
static size_t wiiu_mem2_rt_free_bytes(void) { return mock_m2_rt_free; }
static OSTime GX2GetRetiredTimeStamp(void) { return mock_retired_ts; }

static void defer_free_ptr(void *ptr, bool in_mem1, OSTime ts) {
    (void)in_mem1; (void)ts;
    if (ptr) { cnt_defer_free++; s_deferred_free_count++; }
}
static void gx2_tex_free_mem(void *ptr, bool in_mem1) {
    if (!ptr) return;
    if (in_mem1) {
        cnt_free_mem1++;
        mock_m1_free += (2u << 20);
        mock_m1_max  += (2u << 20);
    } else {
        cnt_free_mem2++;
    }
}
static void *wiiu_mem1_alloc(size_t sz, size_t a) {
    (void)a;
    if (mock_m1_max >= sz && mock_m1_free >= sz) return mock_mem1_blk;
    return NULL;
}
static void reap_deferred_ring_now(OSTime retired, bool force_min_frame) {
    assert(force_min_frame == false); // MUST be zero-stall (drn=0)!
    (void)retired;
    cnt_reap_def++;
    if (mock_reap_frees_deferred && s_deferred_free_count > 0u) {
        s_deferred_free_count = 0u;
        mock_m1_free += (3u << 20);
        mock_m1_max  += (3u << 20);
    }
}
static uint32_t gx2_tex_evict_idle_mem1_rts_ex_on_owner(OSTime r, uint32_t mi, size_t s1, size_t s2, size_t a) {
    (void)r;(void)mi;(void)s1;(void)s2;(void)a;
    cnt_evict_idle++;
    return 0u;
}
static void *gx2_tex_rt_alloc_mem2_ex(size_t sz, size_t a, bool t1, bool *ad) {
    (void)sz;(void)a;(void)t1;(void)ad;
    cnt_mem2_alloc++;
    return mock_mem2_blk;
}

// EXTRACTED_FUNCS

static void reset_state(void) {
    memset(s_recycle_storage, 0, sizeof s_recycle_storage);
    memset(&g_gx2, 0, sizeof g_gx2);
    g_gx2.initialized = true;
    s_deferred_free_count = 0u;
    cnt_defer_free = cnt_free_mem1 = cnt_free_mem2 = cnt_reap_def = cnt_evict_idle = cnt_mem2_alloc = 0u;
    mock_reap_frees_deferred = false;
}

static Gx2TexBackend make_rt(void *img, uint32_t sz, bool in_mem1) {
    Gx2TexBackend b;
    memset(&b, 0, sizeof b);
    b.tex.surface.image     = img;
    b.tex.surface.imageSize = sz;
    b.tex.surface.width     = 1024u;
    b.tex.surface.height    = 576u;
    b.image_mem1            = in_mem1;
    return b;
}

int main(void) {
    static uint8_t d0, d1, d2, d3;

    // 1. MEM2 EUI capture RTs (2 x 1322 KiB = 2644 KiB <= 3584 KiB) park cleanly even when MEM1 is fragmented!
    reset_state();
    mock_m1_free = (8u << 20);
    mock_m1_max  = (2599u << 10); // Airport Swkbd fragmented MEM1 (< 6 MiB)
    mock_m2_rt_free = (2u << 20); // budget == RT_RECYCLE_MAX_BYTES (3584 KiB)
    Gx2TexBackend m2_a = make_rt(&d0, 1322u << 10, false);
    Gx2TexBackend m2_b = make_rt(&d1, 1322u << 10, false);
    rt_recycle_park(&m2_a, 90, 10);
    rt_recycle_park(&m2_b, 95, 11);
    assert(rt_recycle_total_bytes() == (2644u << 10));
    assert(rt_recycle_mem1_bytes() == 0u);
    assert(cnt_defer_free == 0u);

    // 2. Airport Swkbd guard: m1_max < 6 MiB -> incoming MEM1 RT bypasses s_rt_recycle -> straight to defer_free_ptr!
    Gx2TexBackend m1_small = make_rt(&d2, 512u << 10, true);
    rt_recycle_park(&m1_small, 96, 12);
    assert(rt_recycle_mem1_bytes() == 0u);
    assert(cnt_defer_free == 1u);
    assert(rt_recycle_total_bytes() == (2644u << 10)); // MEM2 EUI RTs completely untouched!

    // 3. incoming_bytes > 1536 KiB when m1_free < 10 MiB -> bypasses s_rt_recycle even if m1_max >= 6 MiB!
    mock_m1_free = (9u << 20);
    mock_m1_max  = (7u << 20);
    Gx2TexBackend m1_big = make_rt(&d3, 2048u << 10, true);
    rt_recycle_park(&m1_big, 97, 13);
    assert(rt_recycle_mem1_bytes() == 0u);
    assert(cnt_defer_free == 2u);

    // 4. m1_free < 12 MiB: evicts oldest MEM1 entry to keep parked MEM1 <= 1536 KiB while preserving MEM2!
    reset_state();
    mock_m1_free    = (11u << 20);
    mock_m1_max     = (8u << 20);
    mock_m2_rt_free = (8u << 20); // total budget 6 MiB, MEM1 sub-cap 1536 KiB!
    rt_recycle_park(&m2_a, 90, 10); // 1322 KiB MEM2
    Gx2TexBackend m1_a = make_rt(&d1, 1024u << 10, true);
    Gx2TexBackend m1_b = make_rt(&d2, 1024u << 10, true);
    rt_recycle_park(&m1_a, 91, 11); // parks (1024 KiB <= 1536 KiB)
    assert(rt_recycle_mem1_bytes() == (1024u << 10));
    rt_recycle_park(&m1_b, 92, 12); // 1024 + 1024 > 1536 -> evicts m1_a, keeps m2_a!
    assert(rt_recycle_mem1_bytes() == (1024u << 10));
    assert(rt_recycle_total_bytes() == (2346u << 10)); // 1322 KiB MEM2 + 1024 KiB MEM1!
    assert(cnt_defer_free == 1u);

    // 5. gx2_tex_rt_alloc_prefer_mem1_ex(): on MEM1 miss, frees GPU-retired MEM1 recycle entries +
    //    reaps retired deferred frees (zero stall!) BEFORE active idle RT eviction or MEM2 fallback!
    reset_state();
    mock_retired_ts = 100;
    mock_m1_free    = (16u << 20);
    mock_m1_max     = (12u << 20);
    mock_m2_rt_free = (8u << 20);
    // Park one RETIRED MEM1 entry (ts=80 <= 100), one IN-FLIGHT MEM1 entry (ts=150 > 100), and one RETIRED MEM2 entry
    Gx2TexBackend m1_ret   = make_rt(&d0, 2048u << 10, true);
    Gx2TexBackend m1_live  = make_rt(&d1, 1024u << 10, true);
    Gx2TexBackend m2_ret   = make_rt(&d2, 1322u << 10, false);
    rt_recycle_park(&m1_ret,  80,  20);
    rt_recycle_park(&m1_live, 150, 21);
    rt_recycle_park(&m2_ret,  70,  19);
    // Simulate Airport Swkbd fragmented MEM1: max = 3 MiB, trying to alloc 4608 KiB RT!
    mock_m1_free = (4u << 20);
    mock_m1_max  = (3u << 20);
    bool in_mem1 = false;
    void *ptr = gx2_tex_rt_alloc_prefer_mem1_ex(4608u << 10, 4096u, true, &in_mem1, NULL);
    assert(ptr == mock_mem1_blk && in_mem1 == true); // SUCCEEDED IN MEM1 (fb=0)!
    assert(cnt_free_mem1 == 1u);   // Freed ONLY the retired MEM1 entry (m1_ret)!
    assert(cnt_free_mem2 == 0u);   // Left MEM2 EUI entry untouched!
    assert(cnt_reap_def == 1u);    // Called reap_deferred_ring_now(retired, false) (zero stall, drn=0!)
    assert(cnt_evict_idle == 0u);  // Never needed idle RT eviction!
    assert(cnt_mem2_alloc == 0u);  // Never fell back to MEM2!
    assert(rt_recycle_mem1_bytes() == (1024u << 10)); // In-flight m1_live NOT freed prematurely!

    // Also verify deferred-ring reap alone (when s_rt_recycle has 0 retired MEM1) recovers MEM1!
    reset_state();
    mock_retired_ts = 100;
    s_deferred_free_count = 2u;
    mock_reap_frees_deferred = true;
    mock_m1_free = (3u << 20);
    mock_m1_max  = (2599u << 10);
    in_mem1 = false;
    ptr = gx2_tex_rt_alloc_prefer_mem1_ex(4608u << 10, 4096u, true, &in_mem1, NULL);
    assert(ptr == mock_mem1_blk && in_mem1 == true);
    assert(cnt_reap_def == 1u && cnt_evict_idle == 0u && cnt_mem2_alloc == 0u);

    puts("PASS: Wave Q6 B.1-B.3 MEM1 recycle budget guards & zero-stall retired MEM1 reclaim tests");
    return 0;
}
'''
    full_c = harness.replace("// EXTRACTED_FUNCS", funcs)
    with tempfile.TemporaryDirectory(prefix="acnh-q6-mem1-") as tmp:
        c_path = Path(tmp) / "test_q6_mem1.c"
        exe = Path(tmp) / "test_q6_mem1"
        c_path.write_text(full_c)
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def run_wave_t_movie_flush_harness(src: str) -> None:
    fsbd = extract_fn(src, "gx2_replay_flush_staged_before_draw")
    fsfd = extract_fn(src, "gx2_replay_flush_staged_for_draw")
    harness = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

static bool     g_gx2_is_real_wiiu        = false;
static bool     s_coalesce_staged_dcstore = true;
static uint32_t s_tex2d_dirty_pool_mask   = 0u;
static unsigned cnt_ubo_flush             = 0u;
static unsigned cnt_tex2d_flush           = 0u;
static unsigned cnt_full_flush            = 0u;

static struct {
    uint32_t frame_draws;
    uint32_t last_frame_draws;
} g_gx2;

static struct {
    uint32_t ubo_ring_dirty_start;
    uint32_t ubo_ring_dirty_end;
    uint32_t cemu_staged_draws;
} s_st;

static void ubo_ring_flush_dirty_fast(void) {
    if (s_st.ubo_ring_dirty_start != 0xFFFFFFFFu) {
        s_st.ubo_ring_dirty_start = 0xFFFFFFFFu;
        s_st.ubo_ring_dirty_end   = 0u;
        cnt_ubo_flush++;
    }
}

static void tex2d_pools_flush_dirty(void) {
    if (s_tex2d_dirty_pool_mask != 0u) {
        s_tex2d_dirty_pool_mask = 0u;
        cnt_tex2d_flush++;
    }
}

static void gx2_replay_flush_staged_cpu_to_gpu(void) {
    s_st.cemu_staged_draws = 0u;
    cnt_full_flush++;
    ubo_ring_flush_dirty_fast();
    tex2d_pools_flush_dirty();
}

// EXTRACTED_FSBD
// EXTRACTED_FSFD

static void reset_case(void) {
    g_gx2_is_real_wiiu        = false;
    s_coalesce_staged_dcstore = true;
    s_tex2d_dirty_pool_mask   = 0u;
    cnt_ubo_flush             = 0u;
    cnt_tex2d_flush           = 0u;
    cnt_full_flush            = 0u;
    g_gx2.frame_draws         = 0u;
    g_gx2.last_frame_draws    = 0u;
    s_st.ubo_ring_dirty_start = 0xFFFFFFFFu;
    s_st.ubo_ring_dirty_end   = 0u;
    s_st.cemu_staged_draws    = 0u;
}

int main(void) {
    // 1. cOpeningMovie on Cemu (d=3, p=3, ~512B UBO per draw): EVERY draw MUST flush BEFORE GX2Draw*!
    reset_case();
    g_gx2.last_frame_draws = 3u;
    for (uint32_t d = 1u; d <= 3u; d++) {
        g_gx2.frame_draws         = d;
        s_st.ubo_ring_dirty_start = (d - 1u) * 512u;
        s_st.ubo_ring_dirty_end   = d * 512u;
        gx2_replay_flush_staged_for_draw();
        assert(cnt_ubo_flush == d);
        assert(s_st.ubo_ring_dirty_start == 0xFFFFFFFFu);
    }

    // 2. First frame entering cOpeningMovie from 3D/Airport (last_frame_draws=900, frame_draws=1..3):
    //    frame_draws <= 16 guarantees immediate flush on transition frame too!
    reset_case();
    g_gx2.last_frame_draws = 900u;
    for (uint32_t d = 1u; d <= 3u; d++) {
        g_gx2.frame_draws         = d;
        s_st.ubo_ring_dirty_start = (d - 1u) * 512u;
        s_st.ubo_ring_dirty_end   = d * 512u;
        gx2_replay_flush_staged_for_draw();
        assert(cnt_ubo_flush == d);
    }

    // 3. tex2d-only dirty upload (ubo_ring_dirty_start == UINT32_MAX, s_tex2d_dirty_pool_mask != 0)
    //    must NOT early-return without flushing on low-draw frames!
    reset_case();
    g_gx2.last_frame_draws  = 11u;
    g_gx2.frame_draws       = 5u;
    s_tex2d_dirty_pool_mask = (1u << 2);
    gx2_replay_flush_staged_for_draw();
    assert(cnt_ubo_flush == 0u && cnt_tex2d_flush == 1u && s_tex2d_dirty_pool_mask == 0u);

    // 4. Steady 900-draw Island frame on Cemu (frame_draws > 16): preserves R1 256 KiB mid-pass
    //    coalescing without per-draw invalidate churn!
    reset_case();
    g_gx2.last_frame_draws    = 900u;
    g_gx2.frame_draws         = 100u;
    s_st.ubo_ring_dirty_start = 0u;
    s_st.ubo_ring_dirty_end   = 65536u;
    gx2_replay_flush_staged_for_draw();
    assert(cnt_ubo_flush == 0u);
    s_st.ubo_ring_dirty_end = 256u << 10;
    gx2_replay_flush_staged_for_draw();
    assert(cnt_ubo_flush == 1u);

    puts("PASS: Wave T cOpeningMovie pre-draw staged UBO/tex2d flush regression tests");
    return 0;
}
'''
    full_c = harness.replace("// EXTRACTED_FSBD", fsbd).replace("// EXTRACTED_FSFD", fsfd)
    with tempfile.TemporaryDirectory(prefix="acnh-wavet-flush-") as tmp:
        c_path = Path(tmp) / "test_wavet_flush.c"
        exe = Path(tmp) / "test_wavet_flush"
        c_path.write_text(full_c)
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def run_wave_t2_movie_pending_rt_harness(src: str, nvn_h_src: str) -> None:
    funcs = "\n\n".join([
        extract_fn(nvn_h_src, "nvn_rt_unpack"),
        extract_fn(src, "sync_draw_slow_flags"),
        extract_fn(src, "gx2_replay_invalidate_state_cache"),
        extract_fn(src, "gx2_replay_after_copy_surface"),
        extract_fn(src, "gx2_replay_end_active_pass"),
        extract_fn(src, "reassert_render_targets_and_viewport"),
        extract_fn(src, "execute_draw_enter_pass_cold"),
        extract_fn(src, "ensure_pending_rt_bound_cold"),
        extract_fn(src, "rt_cmd_matches_pending"),
        extract_fn(src, "handle_set_render_targets"),
    ])
    harness = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#define GX2_PROF 0
#define GX2_PROF_SUBDRAW 0
#define GX2_TV_WIDTH  1280u
#define GX2_TV_HEIGHT 720u
#define GX2_INVALIDATE_MODE_COLOR_BUFFER 0x04u
#define GX2_INVALIDATE_MODE_DEPTH_BUFFER 0x08u
#define GX2_INVALIDATE_MODE_TEXTURE      0x10u
#define NVN_TEX_HOST_WINDOW              (1u << 0)
#define GPU_SAFE_L3_SERIAL_DRAW          3u

#define DIRTY_VP_SCISSOR   (1u << 0)
#define DIRTY_FETCH        (1u << 1)
#define DIRTY_SHADER_BIND  (1u << 2)
#define DIRTY_FF_CMASK     (1u << 3)
#define DIRTY_FF_BLEND     (1u << 4)
#define DIRTY_FF_DS        (1u << 6)
#define DIRTY_FF_ALL       (0xFFu << 3)
#define DIRTY_PRIM_RESTART (1u << 12)

#define DRAW_SLOW_THROTTLED       (1u << 0)
#define DRAW_SLOW_NO_RT           (1u << 1)
#define DRAW_SLOW_UPD_UBO         (1u << 2)
#define DRAW_SLOW_NEED_INIT_CLEAR (1u << 3)
#define DRAW_SLOW_PENDING_CLR     (1u << 4)
#define DRAW_SLOW_TARGETS_DIRTY   (1u << 5)
#define DRAW_SLOW_NEED_FIRST_DRAW (1u << 6)
#define DRAW_SLOW_RT_DIRTY_TODO   (1u << 7)
#define DRAW_SLOW_RENDER_TRACE    (1u << 8)
#define DRAW_SLOW_DIAG_SERIAL     (1u << 9)
#define DRAW_SLOW_PENDING_RT      (1u << 10)

typedef uint32_t GX2InvalidateMode;
typedef int GX2RenderTarget;

typedef struct {
    uint32_t width, height, format, tileMode;
    void *image;
    uint32_t imageSize;
    void *mipmaps;
    uint32_t mipmapSize;
} GX2Surface;

typedef struct {
    GX2Surface surface;
    uint32_t viewMip, viewFirstSlice, viewNumSlices;
} GX2ColorBuffer;

typedef struct {
    GX2Surface surface;
    uint32_t viewMip, viewFirstSlice, viewNumSlices;
} GX2DepthBuffer;

typedef struct { GX2Surface surface; } GX2Texture;
typedef struct { uint32_t dummy; } GX2Sampler;

typedef struct {
    uint32_t setmask, base_level, num_levels, min_layer, num_layers, format;
} NvnTextureView;

typedef struct {
    uint32_t width, height, format, flags;
    void *backend;
} NvnTexture;

typedef struct {
    GX2ColorBuffer cb;
    GX2DepthBuffer db;
    uint32_t surf_gen;
    bool needs_initial_clear;
} Gx2TexBackend;

typedef struct {
    uint16_t op;
    uint8_t  hdr_sz;
    uint8_t  flags;
    uint32_t size;
} CmdHdr;

typedef struct {
    uint16_t op;
    uint8_t  hdr_sz;
    uint8_t  n_color;
    uint32_t size;
    uint16_t view_mask;
    uint8_t  has_depth;
    uint8_t  pad0;
    uint32_t pad1;
} CmdRtRec;

typedef struct {
    NvnTexture *tex[8];
    uint8_t has_view[8];
    NvnTextureView views[8];
    NvnTexture *depth;
    uint8_t has_dview;
    NvnTextureView dview;
} NvnRtRec;

static struct {
    bool     in_render_pass, ctx_dirty;
    float    frame_drs_scale;
    uint32_t frame_passes;
    GX2DepthBuffer tv_db;
} g_gx2;

static bool     g_gx2_is_real_wiiu         = true;
static bool     s_coalesce_staged_dcstore  = true;
static uint32_t s_tex2d_dirty_pool_mask    = 0u;
static uint32_t g_gx2_pending_uploads      = 0u;
static bool     s_upd_dirty_pending        = false;
static uint32_t g_acnh_render_trace_active = 0u;
static bool     s_force_draw_serial        = false;
static uint32_t s_pass_throttle_active_count = 0u;
static struct { bool active, aliased; } s_clut_throttle;

static struct {
    bool           pass_throttled, pass_has_draw, pass_drew_any, pass_counted;
    bool           pass_cb_marked_dirty, pass_db_marked_dirty, pass_rt_dirty_done;
    bool           pass_is_win_rt, pass_drs_applied, pass_need_init_clear;
    bool           targets_dirty, has_any_rt;
    uint32_t       draw_slow_flags;
    uint32_t       dirty_flags, dirty_blend_mask, dirty_vbo_mask;
    NvnRtRec       pending_rt_rec;
    int            pending_rt_count;
    const uint8_t *pending_rt_next_p;
    bool           pending_rt_bind;
    int            rt_count;
    NvnTexture    *rt_color[8];
    uint8_t        rt_has_cview[8];
    NvnTextureView rt_cview[8];
    NvnTexture    *rt_depth;
    uint8_t        rt_has_dview;
    NvnTextureView rt_dview;
    GX2ColorBuffer *bound_cb[8];
    GX2ColorBuffer  bound_cb_val[8];
    uint32_t        bound_cb_sgen[8];
    GX2DepthBuffer *bound_db;
    uint32_t        bound_db_sgen;
    float          cur_rt_drs_x, cur_rt_drs_y;
    uint8_t        pending_clr_cb_mask;
    float          pending_clr_cb_drs_x[8], pending_clr_cb_drs_y[8];
    bool           pending_clr_db;
    float          pending_clr_db_drs_x, pending_clr_db_drs_y;
    uint8_t        pass_clr_cb_mask;
    GX2ColorBuffer pass_clr_cb[8];
    float          pass_clr_cb_drs_x[8], pass_clr_cb_drs_y[8];
    bool           pass_clr_db_valid;
    GX2DepthBuffer pass_clr_db;
    float          pass_clr_db_drs_x, pass_clr_db_drs_y;
    uint8_t        last_active_rt_mask;
    bool           last_has_depth, last_has_stencil;
    uint32_t       last_rt_w, last_rt_h;
    float          last_rt_drs_x, last_rt_drs_y;
    bool           last_hw_cmask_valid, last_hw_color_ctrl_valid, last_hw_bcolor_valid;
    bool           last_hw_atest_valid, last_hw_ds_only_valid, last_hw_poly_valid;
    bool           last_hw_po_valid, last_hw_a2c_valid, last_hw_line_width_valid;
    bool           last_hw_point_size_valid;
    GX2ColorBuffer last_hw_cb[8];
    bool           last_hw_cb_valid[8];
    GX2DepthBuffer last_hw_db;
    bool           last_hw_db_valid;
    void          *last_fs, *last_resolved_fs, *last_vs, *last_ps;
    uint32_t       last_missing_attrib_mask;
    bool           clear_vbo15_bound;
    void          *last_clear_bound_ubo;
    int            last_gpr_tier;
    bool           vp_cached, scissor_cached, prim_restart_cached;
    bool           line_width_cached, point_size_cached;
    uint32_t       last_ubo[2][16];
    uint16_t       last_ubo_live_mask[2], last_ubo_noncoh_mask[2];
    uint32_t       last_vbo[16];
    uint16_t       last_vbo_live_mask, last_vbo_noncoh_mask;
    const void    *last_ibo_ptr;
    uint64_t       last_ibo_addr, last_ibo_bytes;
    uint32_t       last_ibo_sub, last_ibo_ring_gen;
    bool           last_ibo_coh;
    const GX2Texture *last_tex[2][16];
    const GX2Sampler *last_smp[2][16];
    uint32_t       last_tex_slot[2][16];
    uint32_t       rt_bound_tex_mask[2];
    uint32_t       last_tex2d[2][16];
    void          *last_resolved_prog, *last_resolved_sp;
    bool           last_rscale_had_drs, last_vs_rscale_had_drs;
    uint32_t       ubo_ring_dirty_start, ubo_ring_dirty_end;
} s_st;

// Telemetry counters
static unsigned cnt_restore_ctx, cnt_set_cb, cnt_set_db, cnt_flush_uploads, cnt_materialize;
static GX2ColorBuffer *last_set_cb[8];
static GX2DepthBuffer *last_set_db;

static void reset_counters(void) {
    cnt_restore_ctx = cnt_set_cb = cnt_set_db = cnt_flush_uploads = cnt_materialize = 0u;
    memset(last_set_cb, 0, sizeof last_set_cb);
    last_set_db = NULL;
}

static bool gx2_cb_same(const GX2ColorBuffer *a, const GX2ColorBuffer *b) {
    return a->surface.image == b->surface.image &&
           a->surface.width == b->surface.width &&
           a->surface.height == b->surface.height &&
           a->surface.format == b->surface.format &&
           a->viewMip == b->viewMip &&
           a->viewFirstSlice == b->viewFirstSlice &&
           a->viewNumSlices == b->viewNumSlices;
}
static bool gx2_db_same(const GX2DepthBuffer *a, const GX2DepthBuffer *b) {
    return a->surface.image == b->surface.image &&
           a->surface.width == b->surface.width &&
           a->surface.height == b->surface.height &&
           a->viewMip == b->viewMip;
}
static void simple_baked_dl_cache_invalidate(void) {}
static void clear_pipeline_leave(void) {}
static void reset_pass_clear_tracking(void) {
    s_st.pass_clr_cb_mask  = 0u;
    s_st.pass_clr_db_valid = false;
}
static void dirty_all_res_masks(void) {}
static void rt_clean_invalidate_img(const void *img) { (void)img; }
static void rt_clean_invalidate_all(void) {}
static void refresh_tex_mut_gen(void) {}
static void invalidate_last_tex_for_image(const void *img) { (void)img; }
static void gx2_replay_flush_staged_cpu_to_gpu(void) {}
static uint32_t gx2_safe_mode_level(void) { return 0u; }
static void GX2Flush(void) {}
static void GX2Invalidate(GX2InvalidateMode m, void *p, uint32_t sz) { (void)m; (void)p; (void)sz; }
static void gx2_restore_context_state(void) { cnt_restore_ctx++; g_gx2.ctx_dirty = false; }
static void GX2SetColorBuffer(GX2ColorBuffer *cb, GX2RenderTarget rt) {
    cnt_set_cb++;
    if (rt >= 0 && rt < 8) last_set_cb[rt] = cb;
}
static void GX2SetDepthBuffer(GX2DepthBuffer *db) { cnt_set_db++; last_set_db = db; }
static void apply_current_rt_drs(void) {}
static void pass_throttle_note_rt(const NvnTexture *t, bool d) { (void)t; (void)d; }
static bool pass_throttle_evaluate(const NvnRtRec *rt, int n, const uint8_t *np) {
    (void)rt; (void)n; (void)np; return false;
}
static bool rt_is_drs_3d_scene(const NvnRtRec *rt, int n, const uint8_t *np) {
    (void)rt; (void)n; (void)np; return false;
}
static bool nvn_format_has_stencil(uint32_t fmt) { return fmt == 0x33u; }
static GX2ColorBuffer *pass_rt_resolve_color_cached(NvnTexture *t, uint8_t hv, const NvnTextureView *v, Gx2TexBackend **out_b) {
    (void)hv; (void)v;
    Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
    if (out_b) *out_b = b;
    return b ? &b->cb : NULL;
}
static GX2DepthBuffer *pass_rt_resolve_depth_cached(NvnTexture *t, uint8_t hv, const NvnTextureView *v, Gx2TexBackend **out_b) {
    (void)hv; (void)v;
    Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
    if (out_b) *out_b = b;
    return b ? &b->db : NULL;
}
static void maybe_emit_mid_frame_flush_paced(void) {}
static void upd_ubo_flush_dirty(void) {}
static void gx2_tex_flush_pending_uploads(void) { cnt_flush_uploads++; g_gx2_pending_uploads = 0u; }
static inline void sync_draw_slow_flags(void);
static void materialize_pending_clears(uint8_t cb_mask, bool flush_db) {
    cnt_materialize++;
    s_st.pending_clr_cb_mask &= (uint8_t)~cb_mask;
    if (flush_db) s_st.pending_clr_db = false;
    sync_draw_slow_flags();
}

// EXTRACTED_FUNCS

static uint32_t pack_rt_cmd_1cb(uint8_t *buf, NvnTexture *cb0) {
    CmdRtRec rh;
    memset(&rh, 0, sizeof rh);
    rh.op        = 1u;
    rh.hdr_sz    = (uint8_t)sizeof(CmdRtRec);
    rh.n_color   = 1u;
    rh.has_depth = 0u;
    rh.view_mask = 0u;
    uint32_t ptr_bytes = (uint32_t)sizeof(NvnTexture *);
    uint32_t views_off = (ptr_bytes + 3u) & ~3u;
    rh.size = (uint32_t)sizeof(CmdRtRec) + views_off;
    memcpy(buf, &rh, sizeof rh);
    memcpy(buf + sizeof rh, &cb0, sizeof cb0);
    return rh.size;
}

static void init_rt(NvnTexture *t, Gx2TexBackend *b, uint32_t w, uint32_t h, void *img) {
    memset(t, 0, sizeof *t);
    memset(b, 0, sizeof *b);
    t->width = w; t->height = h; t->format = 0x38u; t->backend = b;
    b->surf_gen = 1u;
    b->cb.surface.width = w; b->cb.surface.height = h;
    b->cb.surface.format = 0x41Au;
    b->cb.surface.image = img;
    b->cb.surface.imageSize = w * h * 4u;
    b->cb.viewNumSlices = 1u;
}

static void sim_draw(void) {
    uint32_t slow = s_st.draw_slow_flags;
    if (slow & DRAW_SLOW_PENDING_RT) {
        ensure_pending_rt_bound_cold();
        slow = s_st.draw_slow_flags;
    }
    assert((slow & DRAW_SLOW_NO_RT) == 0u);
    if (slow & DRAW_SLOW_TARGETS_DIRTY) {
        execute_draw_enter_pass_cold();
    }
    s_st.pass_has_draw = true;
    s_st.pass_drew_any = true;
}

int main(void) {
    static uint8_t img_prev[64], img_movie[64], img_y[64], img_uv[64], img_tv_db[64];
    static uint8_t cmd_buf[128];

    memset(&g_gx2, 0, sizeof g_gx2);
    memset(&s_st, 0, sizeof s_st);
    g_gx2.frame_drs_scale = 1.0f;
    g_gx2.tv_db.surface.image  = img_tv_db;
    g_gx2.tv_db.surface.width  = 1280u;
    g_gx2.tv_db.surface.height = 720u;
    s_st.ubo_ring_dirty_start  = 0xFFFFFFFFu;

    NvnTexture rt_prev, rt_movie;
    Gx2TexBackend be_prev, be_movie;
    init_rt(&rt_prev,  &be_prev,  1280u, 720u, img_prev);
    init_rt(&rt_movie, &be_movie, 1280u, 720u, img_movie);

    // === TEST 1: cOpeningMovie (clr==0): SetRenderTargets(RT_Movie) -> CopyB2T(Y) -> CopyB2T(UV) -> Draw ===
    // Pretend an earlier pass was actively rendering into RT_Prev
    s_st.rt_count            = 1;
    s_st.rt_color[0]         = &rt_prev;
    s_st.bound_cb[0]         = &be_prev.cb;
    s_st.has_any_rt          = true;
    s_st.last_hw_cb[0]       = be_prev.cb;
    s_st.last_hw_cb_valid[0] = true;
    g_gx2.in_render_pass     = true;
    s_st.pass_has_draw       = true;
    s_st.pass_drew_any       = true;
    reset_counters();

    // Step 1: SetRenderTargets(RT_Movie = srgb_movie_buffer)
    uint32_t sz = pack_rt_cmd_1cb(cmd_buf, &rt_movie);
    handle_set_render_targets((const CmdHdr *)cmd_buf, cmd_buf);
    assert(g_gx2.in_render_pass == false);
    assert(s_st.pending_rt_bind == true);
    assert(s_st.pending_rt_rec.tex[0] == &rt_movie);
    assert(s_st.pending_rt_next_p == cmd_buf + sz);
    assert((s_st.draw_slow_flags & DRAW_SLOW_PENDING_RT) != 0u);

    // Step 2: CopyBufferToTexture(NV12 Y plane) -> gx2_replay_end_active_pass() + gx2_replay_after_copy_surface()
    gx2_replay_end_active_pass();
    assert(s_st.pending_rt_bind == true);           // MUST NOT BE WIPED!
    assert(s_st.pending_rt_next_p == NULL);         // Never dangles across cmdbuf!
    assert((s_st.draw_slow_flags & DRAW_SLOW_PENDING_RT) != 0u);
    gx2_replay_after_copy_surface(img_y);
    assert(s_st.pending_rt_bind == true);
    assert(g_gx2.ctx_dirty == true);
    assert((s_st.draw_slow_flags & DRAW_SLOW_PENDING_RT) != 0u);

    // Step 3: CopyBufferToTexture(NV12 UV plane)
    gx2_replay_end_active_pass();
    assert(s_st.pending_rt_bind == true);           // MUST STILL BE PRESERVED!
    gx2_replay_after_copy_surface(img_uv);
    assert(s_st.pending_rt_bind == true);

    // Step 4: NV12-to-RGBA fullscreen quad Draw -> MUST bind RT_Movie (NOT stale RT_Prev!)
    sim_draw();
    assert(s_st.pending_rt_bind == false);
    assert(s_st.rt_color[0] == &rt_movie);
    assert(s_st.bound_cb[0] == &be_movie.cb);
    assert(g_gx2.in_render_pass == true);
    assert(g_gx2.ctx_dirty == false);
    assert(cnt_restore_ctx == 1u);
    assert(cnt_set_cb == 1u);
    assert(last_set_cb[0] == &be_movie.cb);

    // === TEST 2: cOpeningMovie Frame 2 reusing SAME RT_Movie pointer after present + CopyB2T ===
    gx2_replay_end_active_pass();
    g_gx2.ctx_dirty = true;
    gx2_replay_invalidate_state_cache();
    reset_counters();

    pack_rt_cmd_1cb(cmd_buf, &rt_movie);
    handle_set_render_targets((const CmdHdr *)cmd_buf, cmd_buf);
    assert(s_st.pending_rt_bind == true);
    gx2_replay_end_active_pass();
    gx2_replay_after_copy_surface(img_y);
    gx2_replay_end_active_pass();
    gx2_replay_after_copy_surface(img_uv);
    assert(s_st.pending_rt_bind == true && g_gx2.ctx_dirty == true);

    sim_draw();
    assert(s_st.pending_rt_bind == false);
    assert(s_st.bound_cb[0] == &be_movie.cb);
    assert(cnt_restore_ctx == 1u);
    assert(cnt_set_cb == 1u && last_set_cb[0] == &be_movie.cb);

    // === TEST 3: Non-ctx_dirty pass break (e.g. zero-copy linear upload) between SetRT(RT_Movie) & Draw ===
    s_st.rt_color[0]         = &rt_prev;
    s_st.bound_cb[0]         = &be_prev.cb;
    s_st.last_hw_cb[0]       = be_prev.cb;
    s_st.last_hw_cb_valid[0] = true;
    g_gx2.ctx_dirty          = false;
    g_gx2.in_render_pass     = true;
    reset_counters();

    pack_rt_cmd_1cb(cmd_buf, &rt_movie);
    handle_set_render_targets((const CmdHdr *)cmd_buf, cmd_buf);
    gx2_replay_end_active_pass(); // no ctx_dirty!
    assert(s_st.pending_rt_bind == true);
    assert(g_gx2.ctx_dirty == false);
    sim_draw();
    assert(s_st.bound_cb[0] == &be_movie.cb);
    assert(cnt_set_cb == 1u && last_set_cb[0] == &be_movie.cb);

    // === TEST 4: handle_set_render_targets clears pending_rt_bind BEFORE nvn_rt_unpack (even on unpack fail!) ===
    pack_rt_cmd_1cb(cmd_buf, &rt_movie);
    handle_set_render_targets((const CmdHdr *)cmd_buf, cmd_buf);
    assert(s_st.pending_rt_bind == true);
    // Force prev_in_pass branch + truncated CmdHdr (size=4 < sizeof(CmdRtRec)) so nvn_rt_unpack returns false!
    s_st.pending_clr_cb_mask = 1u; // takes gx2_replay_end_active_pass() path where pending_rt_bind stays true!
    CmdHdr bad_hdr = { .op = 1u, .hdr_sz = 4u, .flags = 0u, .size = 4u };
    handle_set_render_targets(&bad_hdr, (const uint8_t *)&bad_hdr);
    assert(s_st.pending_rt_bind == false);
    assert(s_st.pending_rt_next_p == NULL);
    assert((s_st.draw_slow_flags & DRAW_SLOW_PENDING_RT) == 0u);

    // === TEST 5: gx2_replay_end_active_pass() preserves s_st.targets_dirty (e.g. after MRT tri-clear) ===
    s_st.targets_dirty   = true;
    g_gx2.in_render_pass = false;
    g_gx2.ctx_dirty      = false;
    gx2_replay_end_active_pass();
    assert(s_st.targets_dirty == true);

    puts("PASS: Wave T2 cOpeningMovie pending_rt_bind preservation across gx2_replay_end_active_pass() tests");
    return 0;
}
'''
    full_c = harness.replace("// EXTRACTED_FUNCS", funcs)
    with tempfile.TemporaryDirectory(prefix="acnh-wavet2-rt-") as tmp:
        c_path = Path(tmp) / "test_wavet2_rt.c"
        exe = Path(tmp) / "test_wavet2_rt"
        c_path.write_text(full_c)
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


def run_wave_w9_tex2d_xs_caps_harness(src: str) -> None:
    pool_decls = extract_between(
        src,
        "static uint32_t s_tex2d_pool_gen = 1u;",
        "    return TEX2D_TIER_XL;\n}",
    )
    funcs = "\n\n".join([
        extract_fn(src, "tex2d_pool_bump_gen"),
        extract_fn(src, "tex2d_pool_init_tier"),
        extract_fn(src, "tex2d_pool_setup"),
        extract_fn(src, "tex2d_pools_init"),
        extract_fn(src, "tex2d_pools_shutdown"),
        extract_fn(src, "tex2d_pool_mark_dirty"),
        extract_fn(src, "tex2d_pool_flush_dirty"),
        extract_fn(src, "tex2d_pools_flush_dirty_slow"),
        extract_fn(src, "tex2d_pools_flush_dirty"),
        extract_fn(src, "tex2d_pool_inval_recycled_half"),
        extract_fn(src, "tex2d_pool_clear_last_tex"),
        extract_fn(src, "tex2d_pool_wait_half"),
        extract_fn(src, "tex2d_pool_wrap"),
        extract_fn(src, "tex2d_pool_alloc"),
        extract_fn(src, "tex2d_pools_end_frame"),
    ])

    harness = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

typedef uint64_t OSTime;

#define GX2_PROF 0
#define GX2_SURFACE_DIM_TEXTURE_2D 1u
#define GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32 0x35u
#define GX2_AA_MODE1X 0u
#define GX2_SURFACE_USE_TEXTURE 1u
#define GX2_TILE_MODE_LINEAR_ALIGNED 1u
#define GX2_INVALIDATE_MODE_TEXTURE     0x02u
#define GX2_INVALIDATE_MODE_CPU         0x40u
#define GX2_INVALIDATE_MODE_CPU_TEXTURE 0x42u
#define GX2_SQ_SEL_R 0u
#define GX2_SQ_SEL_G 1u
#define GX2_SQ_SEL_B 2u
#define GX2_SQ_SEL_A 3u
#define GX2_COMP_MAP(r,g,b,a) (((r)<<24)|((g)<<16)|((b)<<8)|(a))

typedef struct {
    uint32_t dim, width, height, depth, mipLevels, format, aa, use, tileMode;
    uint32_t imageSize, alignment, pitch;
    void    *image;
} GX2Surface;

typedef struct {
    GX2Surface surface;
    uint32_t   viewFirstMip, viewNumMips, viewFirstSlice, viewNumSlices, compMap;
    uint32_t   regs[5];
} GX2Texture;

static struct {
    bool     initialized;
    uint64_t flip_wait_ns;
    uint64_t frame_count;
} g_gx2 = { .initialized = true, .flip_wait_ns = 0, .frame_count = 0 };
static bool g_gx2_is_real_wiiu = false;
#define LOG(...) do { if (0) printf(__VA_ARGS__); } while (0)

static struct {
    const GX2Texture *last_tex[2][16];
    struct { uint64_t handle; void *tb; uint8_t fast_ok; } last_tex_slot[2][16];
    struct { const uint8_t *src; } last_tex2d[2][16];
    bool              ssbo_dirty;
} s_st;

#define RING_TEX2D_SETS 128u
#define RING_TEX2D_WAYS 4u
#define RING_TEX2D_CACHE_CAP (RING_TEX2D_SETS * RING_TEX2D_WAYS)
#define CB0_RING_CACHE_CAP 32u
#define GMEM_RING_CACHE_CAP 64u

static struct { uint32_t dummy; } s_stage_tex2d_cache[2][RING_TEX2D_CACHE_CAP];
static struct { uint32_t tex_gen; void *tex_slot; } s_cb0_ring_cache[CB0_RING_CACHE_CAP];
static struct { bool is_tex; uint32_t gen; void *tex_slot; } s_gmem_ring_cache[GMEM_RING_CACHE_CAP];

static size_t   g_mem2_live_bytes = 0;
static uint32_t g_reg_init_calls  = 0;
static OSTime   g_issued = 10, g_submitted = 0, g_retired = 0;
static uint32_t g_flushes = 0, g_waits = 0, g_invals = 0, g_dc_stores = 0;
static void    *g_last_inval_ptr = NULL;
static uint32_t g_last_inval_sz  = 0;
static void    *g_last_dc_store_ptr = NULL;
static uint32_t g_last_dc_store_sz  = 0;

static uint64_t wiiu_time_ns(void) { static uint64_t t = 1; return t += 10; }
static void dirty_all_res_masks(void) {}

static void GX2CalcSurfaceSizeAndAlignment(GX2Surface *s) {
    s->pitch     = (s->width + 63u) & ~63u;
    s->alignment = 256u;
    s->imageSize = s->pitch * s->height * 16u;
}

static void gx2_init_texture_regs_tex2d(GX2Texture *t) {
    g_reg_init_calls++;
    t->regs[0] = t->surface.width;
    t->regs[1] = t->surface.height;
    t->regs[2] = g_gx2_is_real_wiiu ? 0u : (2u << 12);
}

static struct { void *ptr; size_t sz; } g_mem2_allocs[256];
static size_t g_mem2_alloc_cnt = 0;

static void *wiiu_mem2_alloc(size_t sz, size_t align) {
    if (align < 256u) align = 256u;
    void *p = NULL;
    assert(posix_memalign(&p, align, sz) == 0);
    assert(g_mem2_alloc_cnt < 256u);
    g_mem2_allocs[g_mem2_alloc_cnt].ptr = p;
    g_mem2_allocs[g_mem2_alloc_cnt].sz  = sz;
    g_mem2_alloc_cnt++;
    g_mem2_live_bytes += sz;
    return p;
}

static void wiiu_mem2_free(void *p) {
    if (!p) return;
    for (size_t i = 0; i < g_mem2_alloc_cnt; i++) {
        if (g_mem2_allocs[i].ptr == p) {
            assert(g_mem2_live_bytes >= g_mem2_allocs[i].sz);
            g_mem2_live_bytes -= g_mem2_allocs[i].sz;
            g_mem2_allocs[i] = g_mem2_allocs[--g_mem2_alloc_cnt];
            free(p);
            return;
        }
    }
    assert(!"wiiu_mem2_free unknown pointer");
}

static void GX2Invalidate(uint32_t mode, void *p, uint32_t sz) {
    (void)mode;
    g_last_inval_ptr = p;
    g_last_inval_sz  = sz;
    g_invals++;
}
static void DCStoreRange(void *p, uint32_t sz) {
    g_last_dc_store_ptr = p;
    g_last_dc_store_sz  = sz;
    g_dc_stores++;
}
static void gx2_replay_flush_staged_cpu_to_gpu(void);
static void GX2Flush(void) { g_submitted = g_issued; g_flushes++; }
static OSTime GX2GetLastSubmittedTimeStamp(void) { return g_submitted; }
static OSTime GX2GetRetiredTimeStamp(void) { return g_retired; }
static void GX2WaitTimeStamp(OSTime ts) { g_retired = ts; g_waits++; }

// POOL_DECLS
// EXTRACTED_FUNCS

static void gx2_replay_flush_staged_cpu_to_gpu(void) {
    if (s_tex2d_dirty_pool_mask != 0u) tex2d_pools_flush_dirty_slow();
}

static void test_pool_xs_ext(Tex2dPool *pool, uint32_t pidx,
                             uint32_t eager_cap, uint32_t lazy_cap, uint32_t total_cap,
                             uint32_t w9_peak, bool real_wiiu) {
    const size_t slot_bytes = real_wiiu ? 4096u : 8192u;
    assert(eager_cap + lazy_cap == total_cap);
    assert(w9_peak <= total_cap);
    assert(!pool->tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(pool->tiers[TEX2D_TIER_XS_EXT].lazy);

    size_t   mem_before   = g_mem2_live_bytes;
    uint32_t wraps_before = s_tex2d_wrap_count;
    uint32_t waits_before = g_waits;

    // 1. Eager slots [0..eager_cap-1]: zero lazy alloc, zero wraps
    for (uint32_t i = 0u; i < eager_cap; i++) {
        Tex2dPoolSlot *s = tex2d_pool_alloc(pool, TEX2D_TIER_XS);
        assert(s != NULL && s->tex_bytes == slot_bytes);
    }
    assert(!pool->tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(g_mem2_live_bytes == mem_before);
    assert(s_tex2d_wrap_count == wraps_before);

    // 2. First overflow slot materializes TEX2D_TIER_XS_EXT lazily with exact byte size
    Tex2dPoolSlot *ov0 = tex2d_pool_alloc(pool, TEX2D_TIER_XS);
    assert(ov0 != NULL && ov0->tex_bytes == slot_bytes);
    assert(pool->tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(g_mem2_live_bytes == mem_before + (size_t)2u * lazy_cap * slot_bytes);

    // Dirty mark + flush on overflow slot targets exact TEX2D_TIER_XS_EXT range
    uint32_t invals_before = g_invals, dc_before = g_dc_stores;
    tex2d_pool_mark_dirty(pool, TEX2D_TIER_XS, ov0);
    tex2d_pools_flush_dirty();
    if (real_wiiu) {
        assert(g_dc_stores == dc_before + 1u);
        assert(g_last_dc_store_ptr == ov0->buf && g_last_dc_store_sz == slot_bytes);
    } else {
        assert(g_invals == invals_before + 1u);
        assert(g_last_inval_ptr == ov0->buf && g_last_inval_sz == slot_bytes);
    }

    // 3. Allocate through Wave W.9 peak and full total_cap with ZERO mid-frame wraps
    for (uint32_t i = 1u; i < lazy_cap; i++) {
        Tex2dPoolSlot *si = tex2d_pool_alloc(pool, TEX2D_TIER_XS);
        assert(si != NULL);
        if (eager_cap + i + 1u == w9_peak) {
            assert(pool->tiers[TEX2D_TIER_XS].peak_frame_allocs == w9_peak);
            assert(s_tex2d_wrap_count == wraps_before);
        }
    }
    assert(s_tex2d_wrap_count == wraps_before && g_waits == waits_before);
    assert(pool->tiers[TEX2D_TIER_XS].peak_frame_allocs == total_cap);
    assert(pool->tiers[TEX2D_TIER_XS].peak_hwm == total_cap);
    assert(pool->tiers[TEX2D_TIER_XS].half_hwm[0] == eager_cap);
    assert(pool->tiers[TEX2D_TIER_XS_EXT].half_hwm[0] == lazy_cap);

    // 4. Slot total_cap+1 wraps cleanly to half 1 and attributes to pidx:xs
    g_issued += 100;
    Tex2dPoolSlot *sw = tex2d_pool_alloc(pool, TEX2D_TIER_XS);
    assert(sw != NULL);
    assert(pool->cur_half == 1u);
    assert(s_tex2d_wrap_count == wraps_before + 1u);
    assert(s_tex2d_wrap_by_tier[pidx][TEX2D_TIER_XS] == 1u);
    assert(pool->tiers[TEX2D_TIER_XS].peak_frame_allocs == total_cap + 1u);
    assert(pool->tiers[TEX2D_TIER_XS_EXT].cursor[1] == 0u);
}

static void test_pool_xs_eager_only(Tex2dPool *pool, uint32_t pidx,
                                    uint32_t eager_cap, bool real_wiiu) {
    const size_t slot_bytes = real_wiiu ? 4096u : 8192u;
    assert(pool->tiers[TEX2D_TIER_XS_EXT].cap_per_half == 0u);
    assert(!pool->tiers[TEX2D_TIER_XS_EXT].lazy);
    assert(!pool->tiers[TEX2D_TIER_XS_EXT].allocated);

    size_t   mem_before   = g_mem2_live_bytes;
    uint32_t wraps_before = s_tex2d_wrap_count;
    uint32_t waits_before = g_waits;

    // 1. Eager slots [0..eager_cap-1]: zero lazy alloc, zero wraps
    for (uint32_t i = 0u; i < eager_cap; i++) {
        Tex2dPoolSlot *s = tex2d_pool_alloc(pool, TEX2D_TIER_XS);
        assert(s != NULL && s->tex_bytes == slot_bytes);
    }
    assert(!pool->tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(g_mem2_live_bytes == mem_before);
    assert(s_tex2d_wrap_count == wraps_before && g_waits == waits_before);
    assert(pool->tiers[TEX2D_TIER_XS].peak_frame_allocs == eager_cap);
    assert(pool->tiers[TEX2D_TIER_XS].half_hwm[0] == eager_cap);

    // 2. Slot eager_cap+1 wraps cleanly to half 1 WITHOUT allocating XS_EXT
    g_issued += 100;
    Tex2dPoolSlot *sw = tex2d_pool_alloc(pool, TEX2D_TIER_XS);
    assert(sw != NULL);
    assert(!pool->tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(g_mem2_live_bytes == mem_before);
    assert(pool->cur_half == 1u);
    assert(s_tex2d_wrap_count == wraps_before + 1u);
    assert(s_tex2d_wrap_by_tier[pidx][TEX2D_TIER_XS] == 1u);
    assert(pool->tiers[TEX2D_TIER_XS].peak_frame_allocs == eager_cap + 1u);
}

static void run_mode(bool real_wiiu) {
    g_gx2_is_real_wiiu = real_wiiu;
    g_mem2_live_bytes  = 0;
    g_mem2_alloc_cnt   = 0;
    g_reg_init_calls   = 0;
    g_flushes = g_waits = g_invals = g_dc_stores = 0;
    g_issued = 10; g_submitted = 0; g_retired = 0;

    (void)s_tex2d_nonce;
    assert(tex2d_tier_for_size(4096u) == TEX2D_TIER_XS);
    tex2d_pools_init();
    const size_t expected_eager = real_wiiu ? (2496u << 10) : (4488u << 10);
    assert(g_mem2_live_bytes == expected_eager);
    assert(!s_fs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(!s_gmem_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);

    // W.9 Option A rollback: XS_EXT is VS-only (384 = 160 eager + 224 lazy); FS (32) and GMEM (48) are eager-only
    test_pool_xs_eager_only(&s_fs_tex2d_pool,   1u, FS_POOL_XS_CAP,   real_wiiu);
    test_pool_xs_ext(&s_vs_tex2d_pool,          2u, VS_POOL_XS_EAGER_CAP, VS_POOL_XS_LAZY_CAP, VS_POOL_XS_CAP, 384u, real_wiiu);
    test_pool_xs_eager_only(&s_gmem_tex2d_pool, 3u, GMEM_POOL_XS_CAP, real_wiiu);

    // End-of-frame flip across all 3 pools resets next-half XS + VS XS_EXT cursors and invalidates recycled halves
    tex2d_pools_end_frame(g_issued + 50);
    assert(!s_fs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].cursor[s_vs_tex2d_pool.cur_half] == 0u);
    assert(!s_gmem_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(s_fs_tex2d_pool.tiers[TEX2D_TIER_XS].frame_allocs == 0u);
    assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS].frame_allocs == 0u);
    assert(s_gmem_tex2d_pool.tiers[TEX2D_TIER_XS].frame_allocs == 0u);

    // Reclaim all lazy tiers (exact same loop as gx2_replay_reclaim_on_owner) -> returns to exact boot eager MEM2!
    Tex2dPool *pools[4] = {
        &s_cb0_tex2d_pool, &s_fs_tex2d_pool, &s_vs_tex2d_pool, &s_gmem_tex2d_pool
    };
    for (uint32_t pi = 0u; pi < 4u; pi++) {
        Tex2dPool *p = pools[pi];
        for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
            Tex2dPoolTier *t = &p->tiers[ti];
            if (!t->lazy || !t->allocated) continue;
            for (uint32_t h = 0u; h < 2u; h++) {
                wiiu_mem2_free(t->half_mem[h]);
                t->half_mem[h] = NULL;
                memset(t->half_slots[h], 0, sizeof(Tex2dPoolSlot) * t->cap_per_half);
                t->cursor[h]   = 0u;
                t->half_hwm[h] = 0u;
            }
            t->frame_allocs = 0u;
            t->dirty_start  = 0xFFFFFFFFu;
            t->dirty_end    = 0u;
            t->allocated    = false;
            p->dirty_tier_mask &= ~(1u << ti);
        }
    }
    assert(g_mem2_live_bytes == expected_eager);
    assert(!s_fs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(!s_gmem_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);

    tex2d_pools_shutdown();
    assert(g_mem2_live_bytes == 0u && g_mem2_alloc_cnt == 0u);
}

int main(void) {
    run_mode(false);
    run_mode(true);
    puts("PASS: Wave W.9 Option A tex2d XS caps (FS 32 eager-only, VS 160+224=384 lazy XS_EXT, GMEM 48 eager-only; +0 B boot eager MEM2)");
    return 0;
}
'''
    full_c = harness.replace("// POOL_DECLS", pool_decls).replace("// EXTRACTED_FUNCS", funcs)
    with tempfile.TemporaryDirectory(prefix="acnh-wavew9-t2d-") as tmp:
        c_path = Path(tmp) / "test_wavew9_t2d.c"
        exe = Path(tmp) / "test_wavew9_t2d"
        c_path.write_text(full_c)
        subprocess.run(["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c_path), "-o", str(exe)], check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    source = REPLAY_PATH.read_text()
    tex_source = TEX_PATH.read_text()
    nvn_h_source = NVN_H_PATH.read_text()
    check_source_invariants(source, tex_source)
    run_p32_clear_harness(source)
    run_p33_ubo_tex_harness(source)
    run_q4_c2_c3_c4_harness(source, nvn_h_source)
    run_q5_c5_and_prof_harness(source)
    run_q6_mem1_recycle_harness(tex_source)
    run_wave_t_movie_flush_harness(source)
    run_wave_t2_movie_pending_rt_harness(source, nvn_h_source)
    run_wave_w9_tex2d_xs_caps_harness(source)
    print("ALL WAVE J + WAVE Q4 + WAVE Q5 + WAVE Q6 + WAVE T + WAVE T2 + WAVE W.9 OPTION A GX2 REPLAY TESTS PASSED 100%")
