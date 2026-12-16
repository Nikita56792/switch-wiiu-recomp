#!/usr/bin/env python3
"""Production fixed-slot tex2d pool, sentinel nonce row, and wrap-safety regression tests.

Compiles actual production helpers from runtime/nvn/gx2/gx2_replay.c with lightweight
GX2/MEM2 stubs — no Wii U hardware, Cemu, or game assets required.
"""
from pathlib import Path
import re
import subprocess
import tempfile
from test_replay_buffer_cache import function

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / 'runtime/nvn/gx2/gx2_replay.c').read_text()

# Static structural invariants on production gx2_replay.c
assert '#define CB1_TEX_CACHE_CAP 160u' in SRC
ubo_alloc_src = function(SRC[SRC.index('static __attribute__((noinline)) uint8_t *ubo_ring_alloc('):], 'ubo_ring_alloc')
flip_src = function(SRC[SRC.index('void gx2_replay_flip_ubo_ring(void) {'):], 'gx2_replay_flip_ubo_ring')
full_bind_src = function(SRC[SRC.index('static __attribute__((noinline)) void bind_stage_ubos_full('):], 'bind_stage_ubos_full')
fast_bind_src = function(SRC[SRC.index('static __attribute__((noinline)) void bind_stage_ubos_and_textures('):], 'bind_stage_ubos_and_textures')

assert 'GX2_INVALIDATE_MODE_TEXTURE' not in ubo_alloc_src
assert 'GX2_INVALIDATE_MODE_TEXTURE' not in flip_src
ubo_flush_src = function(SRC[SRC.index('static inline void ubo_ring_flush_dirty(void) {'):], 'ubo_ring_flush_dirty')
assert 'GX2Invalidate(' in ubo_flush_src
assert 'DCStoreRange(' in ubo_flush_src
assert 'GX2_INVALIDATE_MODE_CPU' in ubo_flush_src
# Ensure Cemu uses GX2Invalidate and Real Wii U uses DCStoreRange (never DCFlushRange or eieio)
assert 'DCFlushRange(' not in ubo_flush_src and 'DCFlushRangeNoSync(' not in ubo_flush_src
assert 'eieio' not in ubo_flush_src
assert 'tex2d_pools_end_frame(finished_ts);' in flip_src
assert 's_tex2d_pool_gen' in full_bind_src
assert 's_tex2d_pool_gen' in fast_bind_src
assert 'for (int attempt = 0; attempt < 4; attempt++)' in full_bind_src
# Wave W.4 Fix 1: Real Wii U gx2_replay_flush_staged_before_draw MUST issue PPC `sync` when
# s_ring_dirty_sync is set even under s_coalesce_staged_dcstore so dcbst drains to DDR3 before
# mid-segment gx2.rpl PM4 auto-flush (fixes "Пн" diagonal cut & square WipeCircle on s_vs_tex2d_pool).
fsbd_src = function(SRC[SRC.index('static inline void gx2_replay_flush_staged_before_draw('):], 'gx2_replay_flush_staged_before_draw')
wiiu_coal_branch = fsbd_src[:fsbd_src.index('#endif')]
assert 's_ring_dirty_sync' in wiiu_coal_branch
assert '__asm__ volatile("sync"' in wiiu_coal_branch
assert 's_ring_dirty_sync = false;' in wiiu_coal_branch
# Wave W.4 Fix 2: equal_slack must NOT apply slope bias (factor -= 1.0f) on Real Wii U
eq_idx = SRC.index('if (equal_slack) {')
eq_block = SRC[eq_idx:SRC.index('clamp  = 0.0f;', eq_idx) + 32]
assert 'factor -=' not in eq_block
assert 'units  -= 16.0f;' in eq_block
# Wave W.4 Fix 3: GMEM_POOL_S_CAP raised 2->6 (+128 KiB Real Wii U) for Nook Miles gmem:s=120 -> t2w=0
assert '#define GMEM_POOL_S_CAP    6u' in SRC
# Wave W.9 Option A: FS_POOL_XS_CAP=32 (32 eager + 0 lazy), VS_POOL_XS_CAP=384 (160 eager + 224 lazy),
# GMEM_POOL_XS_CAP=48 (48 eager + 0 lazy) via TEX2D_TIER_XS_EXT (VS movie_slab-backed).
assert '#define VS_POOL_XS_CAP   384u' in SRC
assert '#define VS_POOL_XS_EAGER_CAP 160u' in SRC
assert '#define VS_POOL_XS_LAZY_CAP  (VS_POOL_XS_CAP - VS_POOL_XS_EAGER_CAP)' in SRC
assert '#define FS_POOL_XS_CAP    32u' in SRC
assert '#define FS_POOL_XS_EAGER_CAP 32u' in SRC
assert '#define FS_POOL_M_CAP      2u' in SRC
assert '#define GMEM_POOL_XS_CAP  48u' in SRC
assert '#define GMEM_POOL_XS_EAGER_CAP 48u' in SRC
assert 'TEX2D_TIER_XS_EXT' in SRC
# Wave W.7F-3 Fix 2: gx2_replay_reclaim_on_owner frees & NULLs s_st.rscale_slab (80 KiB)
# when draining or owned by movie_slab, and clears s_st.rscale_cache (zero UAF / zero slab pin).
reclaim_src = function(SRC[SRC.index('static void gx2_replay_reclaim_on_owner('):], 'gx2_replay_reclaim_on_owner')
assert 's_st.rscale_slab' in reclaim_src
assert 'wiiu_mem2_movie_is_draining()' in reclaim_src
assert 'wiiu_mem2_movie_owns(s_st.rscale_slab)' in reclaim_src
assert 'wiiu_mem2_free(s_st.rscale_slab);' in reclaim_src
assert 's_st.rscale_slab = NULL;' in reclaim_src
assert 'memset(s_st.rscale_cache, 0, sizeof s_st.rscale_cache);' in reclaim_src
# W.9 Option A rollback: no periodic/trim idle XS_EXT reclamation hooks
end_frame_src = function(SRC[SRC.index('static void tex2d_pools_end_frame('):], 'tex2d_pools_end_frame')
trim_mem2_src = function(SRC[SRC.index('static void gx2_replay_trim_mem2_on_owner('):], 'gx2_replay_trim_mem2_on_owner')
assert 'tex2d_reclaim_idle_xs_ext_on_owner' not in end_frame_src
assert 'tex2d_reclaim_idle_xs_ext_on_owner' not in trim_mem2_src

# Crash fix #1 contract: mid-draw lazy tier init MUST NEVER fall back to wiiu_mem2_alloc()
# (which triggers wiiu_mem2_alloc_emergency_reclaim() -> gx2_shader_trim_to(0) -> UAF/DSI on active sp).
init_tier_src = function(SRC, 'tex2d_pool_init_tier')
init_tier_code = re.sub(r'//[^\n]*|/\*.*?\*/', '', init_tier_src, flags=re.DOTALL)
assert '#if defined(__WIIU__) || defined(ACNH_TEX2D_LAZY_USE_MOVIE_ALLOC)' in init_tier_code
wiiu_alloc_blk = init_tier_code[
    init_tier_code.index('#if defined(__WIIU__) || defined(ACNH_TEX2D_LAZY_USE_MOVIE_ALLOC)'):
    init_tier_code.index('#else', init_tier_code.index('#if defined(__WIIU__) || defined(ACNH_TEX2D_LAZY_USE_MOVIE_ALLOC)'))
]
lazy_if_blk = wiiu_alloc_blk[wiiu_alloc_blk.index('if (t->lazy)'):wiiu_alloc_blk.index('} else {')]
eager_else_blk = wiiu_alloc_blk[wiiu_alloc_blk.index('} else {'):]
assert 'wiiu_mem2_movie_alloc(half_bytes, align)' in lazy_if_blk
assert 'wiiu_mem2_alloc(' not in lazy_if_blk
assert 'wiiu_mem2_alloc(half_bytes, align)' in eager_else_blk
after_endif_blk = init_tier_code[init_tier_code.index('#endif', init_tier_code.index('#if defined(__WIIU__)')):]
assert 'wiiu_mem2_alloc(' not in after_endif_blk

# Platform contract: wiiu_mem2_movie_alloc() on __WIIU__ MUST remain strictly non-reclaiming
plat_src = (ROOT / 'runtime/core/wiiu_platform.c').read_text()
movie_alloc_src = function(plat_src[plat_src.index('void *wiiu_mem2_movie_alloc('):], 'wiiu_mem2_movie_alloc')
movie_alloc_code = re.sub(r'//[^\n]*|/\*.*?\*/', '', movie_alloc_src, flags=re.DOTALL)
assert 'wiiu_mem2_alloc_emergency_reclaim' not in movie_alloc_code
assert 'wiiu_mem2_alloc(' not in movie_alloc_code

# Extract production pool types/constants + functions
pool_decls_start = SRC.index('static uint32_t s_tex2d_pool_gen = 1u;')
pool_decls_end = SRC.index('typedef struct RingTex2dCacheEntry')
pool_decls = SRC[pool_decls_start:pool_decls_end]

funcs = [
    'tex2d_pool_bump_gen',
    'tex2d_pool_init_tier',
    'tex2d_pool_setup',
    'tex2d_pools_init',
    'tex2d_pools_shutdown',
    'tex2d_pool_mark_dirty',
    'tex2d_pool_flush_dirty',
    'tex2d_pools_flush_dirty_slow',
    'tex2d_pools_flush_dirty',
    'tex2d_pool_inval_recycled_half',
    'tex2d_pool_clear_last_tex',
    'tex2d_pool_wait_half',
    'tex2d_pool_wrap',
    'tex2d_pool_alloc',
    'tex2d_pools_end_frame',
    'fill_tex2d_sentinel_row',
    'fill_tex2d_rows',
]

extracted = '\n'.join(function(SRC, name) for name in funcs)

HARNESS = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

typedef uint64_t OSTime;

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

// Dummy dedup caches referenced by tex2d_pool_bump_gen on 32-bit wrap
#define RING_TEX2D_SETS 128u
#define RING_TEX2D_WAYS 4u
#define RING_TEX2D_CACHE_CAP (RING_TEX2D_SETS * RING_TEX2D_WAYS)
#define CB0_RING_CACHE_CAP 32u
#define GMEM_RING_CACHE_CAP 64u

static struct { uint32_t dummy; } s_stage_tex2d_cache[2][RING_TEX2D_CACHE_CAP];
static struct { uint32_t tex_gen; void *tex_slot; } s_cb0_ring_cache[CB0_RING_CACHE_CAP];
static struct { bool is_tex; uint32_t gen; void *tex_slot; } s_gmem_ring_cache[GMEM_RING_CACHE_CAP];

static size_t   g_mem2_live_bytes = 0;
static size_t   g_mem2_alloc_calls = 0;
static size_t   g_movie_alloc_calls = 0;
static int32_t  g_movie_alloc_fail_after = -1;
static uint32_t g_reg_init_calls = 0;
static uint32_t g_dirty_all_calls = 0;
static OSTime   g_issued = 10, g_submitted = 0, g_retired = 0, g_last_wait_ts = 0;
static uint32_t g_flushes = 0, g_waits = 0, g_invals = 0, g_dc_stores = 0;
static void    *g_last_inval_ptr = NULL;
static uint32_t g_last_inval_sz  = 0;
static void    *g_last_dc_store_ptr = NULL;
static uint32_t g_last_dc_store_sz  = 0;

static uint64_t wiiu_time_ns(void) { static uint64_t t = 1; return t += 10; }
static void dirty_all_res_masks(void) { g_dirty_all_calls++; }

static void GX2CalcSurfaceSizeAndAlignment(GX2Surface *s) {
    s->pitch     = (s->width + 63u) & ~63u;
    s->alignment = 256u;
    s->imageSize = s->pitch * s->height * 16u;
}

static void gx2_init_texture_regs_cpu_be(GX2Texture *t) {
    g_reg_init_calls++;
    t->regs[0] = t->surface.width;
    t->regs[1] = t->surface.height;
    t->regs[2] = (2u << 12);
}

static void gx2_init_texture_regs_tex2d(GX2Texture *t) {
    if (g_gx2_is_real_wiiu) {
        g_reg_init_calls++;
        t->regs[0] = t->surface.width;
        t->regs[1] = t->surface.height;
        t->regs[2] = 0u; // SQ_ENDIAN_NONE (0 = native LE)
    } else {
        gx2_init_texture_regs_cpu_be(t);
    }
}

static struct { void *ptr; size_t sz; } g_mem2_allocs[256];
static size_t g_mem2_alloc_cnt = 0;

static void *mem2_alloc_tracked(size_t sz, size_t align) {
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

static void *wiiu_mem2_alloc(size_t sz, size_t align) {
    g_mem2_alloc_calls++;
    return mem2_alloc_tracked(sz, align);
}

static void *wiiu_mem2_movie_alloc(size_t sz, size_t align) {
    g_movie_alloc_calls++;
    if (g_movie_alloc_fail_after == 0) {
        return NULL;
    }
    if (g_movie_alloc_fail_after > 0) {
        g_movie_alloc_fail_after--;
    }
    return mem2_alloc_tracked(sz, align);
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
    assert(!"wiiu_mem2_free called on unknown/double-freed pointer");
}

static void GX2Invalidate(uint32_t mode, void *p, uint32_t sz) {
    assert(mode == GX2_INVALIDATE_MODE_CPU_TEXTURE || mode == GX2_INVALIDATE_MODE_CPU || mode == GX2_INVALIDATE_MODE_TEXTURE);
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
static void GX2WaitTimeStamp(OSTime ts) { g_last_wait_ts = ts; g_retired = ts; g_waits++; }

static void copy_le32_to_be32(uint8_t *dst, const uint8_t *src, size_t n) {
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        uint32_t v;
        memcpy(&v, src + i, 4u);
        v = __builtin_bswap32(v);
        memcpy(dst + i, &v, 4u);
    }
    if (i < n) memcpy(dst + i, src + i, n - i);
}

// POOL_DECLS
// EXTRACTED
static void gx2_replay_flush_staged_cpu_to_gpu(void) {
    if (s_tex2d_dirty_pool_mask != 0u) tex2d_pools_flush_dirty_slow();
}

int main(void) {
    // 1. Eager MEM2 budget & one-time precomputed GX2Texture regs check (derived from production caps;
    //    0-HWM tiers cb0_xs, fs_s, vs_s, vs_m plus gmem_l/xl and vs_xs_ext [160..383] are lazy!)
    tex2d_pools_init();
    const uint32_t expected_eager_slots = 2u * (
        FS_POOL_XS_EAGER_CAP + FS_POOL_M_CAP +
        VS_POOL_XS_EAGER_CAP +
        GMEM_POOL_XS_EAGER_CAP + GMEM_POOL_S_CAP + GMEM_POOL_M_CAP);
    const size_t expected_eager = (size_t)2u * 4096u * (
        (size_t)(FS_POOL_XS_EAGER_CAP + VS_POOL_XS_EAGER_CAP + GMEM_POOL_XS_EAGER_CAP) * 2u +
        (size_t)(GMEM_POOL_S_CAP) * 5u +
        (size_t)(FS_POOL_M_CAP  + GMEM_POOL_M_CAP) * 17u);
    assert(g_mem2_live_bytes == expected_eager);
    assert(g_mem2_live_bytes <= 10u * 1024u * 1024u);
    assert(g_reg_init_calls == expected_eager_slots);
    assert(!s_cb0_tex2d_pool.tiers[TEX2D_TIER_XS].allocated);
    assert(!s_fs_tex2d_pool.tiers[TEX2D_TIER_S].allocated);
    assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_S].allocated);
    assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_M].allocated);
    assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
    assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].lazy);
    assert(!s_gmem_tex2d_pool.tiers[TEX2D_TIER_L].allocated);
    assert(!s_gmem_tex2d_pool.tiers[TEX2D_TIER_XL].allocated);
    printf("PASS: eager MEM2 allocation is %zu KiB (<= 10 MiB) with %u precomputed GX2Texture slots (VS %u..%u lazy)\n",
           g_mem2_live_bytes >> 10, expected_eager_slots, VS_POOL_XS_EAGER_CAP, VS_POOL_XS_CAP - 1u);

    // 2. Zero per-draw GX2InitTextureRegs & sentinel nonce defeats Cemu _quickStochasticHash()
    uint32_t init_regs_before = g_reg_init_calls;
    static uint8_t ui_cb3[560];
    for (uint32_t i = 0; i < sizeof ui_cb3; i++) ui_cb3[i] = (uint8_t)(i * 13u + 7u);

    Tex2dPoolSlot *s0 = tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS);
    assert(s0 && s0->data_rows == 1u && s0->tex_h == 2u && s0->tex_bytes == 8192u);
    assert(g_reg_init_calls == init_regs_before);

    fill_tex2d_rows(s0->buf, s0->img_sz, s0->dst_row, ui_cb3, sizeof ui_cb3, false, 4096u, s0->data_rows, true, &s0->prev_written_bytes);
    assert(s0->prev_written_bytes == sizeof ui_cb3);
    // Data row [0..560) has exact BE-swapped bytes; [560..4096) is strictly zero!
    for (uint32_t i = 0; i < sizeof ui_cb3; i += 4u) {
        uint32_t src_w, dst_w;
        memcpy(&src_w, ui_cb3 + i, 4u);
        memcpy(&dst_w, s0->buf + i, 4u);
        assert(dst_w == __builtin_bswap32(src_w));
    }
    for (uint32_t i = sizeof ui_cb3; i < 4096u; i++) {
        assert(s0->buf[i] == 0u);
    }
    uint32_t sentinel_prev[1024];
    memcpy(sentinel_prev, s0->buf + 4096u, 4096u);

    // Re-upload IDENTICAL bytes into the same slot: EVERY 16-byte block of sentinel row must change!
    fill_tex2d_rows(s0->buf, s0->img_sz, s0->dst_row, ui_cb3, sizeof ui_cb3, false, 4096u, s0->data_rows, true, &s0->prev_written_bytes);
    for (uint32_t i = 0; i < 1024u; i += 4u) {
        uint32_t cur_w;
        memcpy(&cur_w, s0->buf + 4096u + i * 4u, 4u);
        assert(cur_w != sentinel_prev[i]);
    }
    // Tail of data row STILL strictly zero!
    for (uint32_t i = sizeof ui_cb3; i < 4096u; i++) {
        assert(s0->buf[i] == 0u);
    }
    // Shrink-zeroing via prev_written_bytes: smaller payload (128B) zeroes [128..560) cleanly!
    fill_tex2d_rows(s0->buf, s0->img_sz, s0->dst_row, ui_cb3, 128u, false, 4096u, s0->data_rows, true, &s0->prev_written_bytes);
    assert(s0->prev_written_bytes == 128u);
    for (uint32_t i = 128u; i < 4096u; i++) {
        assert(s0->buf[i] == 0u);
    }
    puts("PASS: sentinel nonce mutates all 256 16-byte blocks per upload & prev_written_bytes preserves zero tail");

    // 2b. Batched GX2Invalidate(CPU_TEXTURE) coalesces consecutive slot writes into a single flush
    uint32_t invals_before = g_invals;
    Tex2dPoolSlot *s1 = tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS);
    Tex2dPoolSlot *s2 = tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS);
    assert(s1 && s2);
    tex2d_pool_mark_dirty(&s_fs_tex2d_pool, TEX2D_TIER_XS, s0);
    tex2d_pool_mark_dirty(&s_fs_tex2d_pool, TEX2D_TIER_XS, s1);
    tex2d_pool_mark_dirty(&s_fs_tex2d_pool, TEX2D_TIER_XS, s2);
    assert(g_invals == invals_before);
    tex2d_pools_flush_dirty();
    assert(g_invals == invals_before + 1u);
    assert(g_dc_stores == 0u);
    assert(g_last_inval_ptr == s0->buf && g_last_inval_sz == 3u * s0->tex_bytes);
    tex2d_pools_flush_dirty();
    assert(g_invals == invals_before + 1u); // clean -> 0 calls
    assert(g_dc_stores == 0u);
    puts("PASS: batched tex2d_pools_flush_dirty coalesces 3 slot writes into 1 exact GX2Invalidate");

    // 3. Mid-frame wrap safety: flush, wait, half flip, pool_gen bump, surgical last_tex clear
    GX2Texture unrelated_game_tex;
    memset(&unrelated_game_tex, 0, sizeof unrelated_game_tex);
    s_st.last_tex[1][0] = &s0->tex;
    s_st.last_tex[1][1] = &unrelated_game_tex;
    uint32_t gen_before = s_tex2d_pool_gen;
    uint32_t fs_cgen_before = s_fs_tex2d_pool.cache_gen;
    uint32_t vs_cgen_before = s_vs_tex2d_pool.cache_gen;

    // Exhaust remaining 21 XS slots of half 0 (s0, s1, s2 already allocated -> total 24)
    for (uint32_t i = 3; i < FS_POOL_XS_CAP; i++) {
        Tex2dPoolSlot *si = tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS);
        assert(si != NULL);
    }
    assert(s_fs_tex2d_pool.cur_half == 0u && s_tex2d_pool_gen == gen_before && s_tex2d_wrap_count == 0u);

    // 25th allocation triggers wrap 0 -> 1
    g_issued = 100;
    Tex2dPoolSlot *s_wrapped = tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS);
    assert(s_wrapped != NULL);
    assert(s_fs_tex2d_pool.cur_half == 1u);
    assert(s_tex2d_wrap_count == 1u);
    assert(s_tex2d_wrap_by_tier[1][TEX2D_TIER_XS] == 1u);
    assert(s_tex2d_wrap_by_tier[0][TEX2D_TIER_XS] == 0u && s_tex2d_wrap_by_tier[2][TEX2D_TIER_XS] == 0u);
    assert(s_fs_tex2d_pool.half_ts[0] == 100 && s_fs_tex2d_pool.half_needs_wait[0]);
    assert(g_flushes == 1u && g_waits == 0u); // half 1 was untouched -> zero wait
    assert(s_tex2d_pool_gen == gen_before + 1u);
    assert(s_fs_tex2d_pool.cache_gen == fs_cgen_before + 1u);
    assert(s_vs_tex2d_pool.cache_gen == vs_cgen_before); // VS pool untouched!
    assert(s_st.last_tex[1][0] == NULL); // FS pool slot cleared
    assert(s_st.last_tex[1][1] == &unrelated_game_tex); // game texture preserved!

    // Exhaust half 1 -> wrap 1 -> 0 MUST wait on half 0's timestamp 100!
    for (uint32_t i = 1; i < FS_POOL_XS_CAP; i++) {
        assert(tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS) != NULL);
    }
    g_issued = 200;
    assert(tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS) != NULL);
    assert(s_fs_tex2d_pool.cur_half == 0u);
    assert(g_waits == 1u && g_last_wait_ts == 100 && g_retired == 100);
    assert(s_ring_reuse_wait_ns > 0ull && s_ring_reuse_waits == 1u);
    assert(s_fs_tex2d_pool.half_ts[1] == 200);
    assert(g_reg_init_calls == init_regs_before + 2u * FS_POOL_XS_LAZY_CAP); // only 1-time lazy XS_EXT materialization, ZERO per-draw GX2InitTextureRegs!
    puts("PASS: mid-frame wrap flushes, waits on other-half fence, bumps gen, and surgically clears last_tex");

    // 4. End-of-frame flip: touched pools ping-pong with lazy retirement wait; untouched stay put
    assert(s_cb0_tex2d_pool.cur_half == 0u && !s_cb0_tex2d_pool.half_touched[0]);
    tex2d_pools_end_frame(300);
    assert(s_cb0_tex2d_pool.cur_half == 0u); // untouched -> did not flip
    assert(s_fs_tex2d_pool.cur_half == 1u);  // touched & wrapped -> flipped + both halves fenced at 300
    assert(s_fs_tex2d_pool.half_ts[0] == 300 && s_fs_tex2d_pool.half_ts[1] == 300);
    assert(g_waits == 1u); // NO eager stall at end of frame!
    // Next frame: simulate GPU already retired 300 before first draw -> ZERO wait!
    g_retired = 300;
    assert(tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS) != NULL);
    assert(g_waits == 1u && !s_fs_tex2d_pool.half_needs_wait[1]);
    puts("PASS: end-of-frame ping-pong defers retirement check lazily with zero stall once GPU retires");

    // 5. Lazy tiers allocate ONLY on demand (cb0_xs, fs_s, vs_s, vs_m, and GMem L/XL)
    size_t bytes_before_lazy = g_mem2_live_bytes;
    Tex2dPoolSlot *gm_l = tex2d_pool_alloc(&s_gmem_tex2d_pool, tex2d_tier_for_size(128u * 1024u));
    assert(gm_l && gm_l->data_rows == 64u && gm_l->tex_h == 65u);
    assert(g_mem2_live_bytes == bytes_before_lazy + 4u * 65u * 4096u);
    assert(!s_gmem_tex2d_pool.tiers[TEX2D_TIER_XL].allocated); // XL still unallocated!
    Tex2dPoolSlot *gm_xl = tex2d_pool_alloc(&s_gmem_tex2d_pool, tex2d_tier_for_size(512u * 1024u));
    assert(gm_xl && gm_xl->data_rows == 256u && gm_xl->tex_h == 257u);
    assert(g_reg_init_calls == expected_eager_slots + 2u * FS_POOL_XS_LAZY_CAP + 8u); // only +FS XS_EXT + 4 L + 4 XL slots ever initialized
    // Also verify 0-HWM lazy tiers (cb0_xs, fs_s, vs_s, vs_m) materialize cleanly on demand!
    Tex2dPoolSlot *lz_cb0 = tex2d_pool_alloc(&s_cb0_tex2d_pool, TEX2D_TIER_XS);
    Tex2dPoolSlot *lz_fss = tex2d_pool_alloc(&s_fs_tex2d_pool,  TEX2D_TIER_S);
    Tex2dPoolSlot *lz_vss = tex2d_pool_alloc(&s_vs_tex2d_pool,  TEX2D_TIER_S);
    Tex2dPoolSlot *lz_vsm = tex2d_pool_alloc(&s_vs_tex2d_pool,  TEX2D_TIER_M);
    assert(lz_cb0 && lz_fss && lz_vss && lz_vsm);
    assert(s_cb0_tex2d_pool.tiers[TEX2D_TIER_XS].allocated);
    assert(s_fs_tex2d_pool.tiers[TEX2D_TIER_S].allocated);
    assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_S].allocated);
    assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_M].allocated);
    puts("PASS: lazy tiers (cb0_xs, fs_s, vs_s, vs_m, GMem L/XL) allocate strictly on demand");

    // 5b. Wave W.7F-3/W.9: VS XS lazy overflow slots 160..383 (Nook Miles t2w=0, peak_frame_allocs=384, dirty flush, wrap at 385, reclaim zero-leak)
    {
        uint32_t wraps_before = s_tex2d_wrap_count;
        uint32_t waits_before = g_waits;
        assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        size_t bytes_before_ext = g_mem2_live_bytes;
        uint32_t regs_before_ext = g_reg_init_calls;

        // Slots 0..159 stay purely eager (zero lazy alloc!)
        for (uint32_t i = 0u; i < VS_POOL_XS_EAGER_CAP; i++) {
            Tex2dPoolSlot *vs_s = tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS);
            assert(vs_s != NULL);
        }
        assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        assert(g_mem2_live_bytes == bytes_before_ext);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS].peak_frame_allocs == VS_POOL_XS_EAGER_CAP);
        assert(s_tex2d_wrap_count == wraps_before);

        // Slots 160..383 materialize TEX2D_TIER_XS_EXT on demand with t2w=0!
        Tex2dPoolSlot *ov0 = tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS);
        assert(ov0 != NULL);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        assert(g_mem2_live_bytes == bytes_before_ext + (size_t)2u * VS_POOL_XS_LAZY_CAP * 8192u);
        assert(g_reg_init_calls == regs_before_ext + 2u * VS_POOL_XS_LAZY_CAP);
        // Dirty marking on overflow slot redirects to TEX2D_TIER_XS_EXT and flushes exact range
        uint32_t invals_ov = g_invals;
        tex2d_pool_mark_dirty(&s_vs_tex2d_pool, TEX2D_TIER_XS, ov0);
        tex2d_pools_flush_dirty();
        assert(g_invals == invals_ov + 1u && g_last_inval_ptr == ov0->buf && g_last_inval_sz == ov0->tex_bytes);
        for (uint32_t i = 1u; i < VS_POOL_XS_LAZY_CAP; i++) {
            Tex2dPoolSlot *ovi = tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS);
            assert(ovi != NULL);
        }
        assert(s_tex2d_wrap_count == wraps_before && g_waits == waits_before); // t2w=0 for full 384 slots!
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS].peak_frame_allocs == VS_POOL_XS_CAP);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS].peak_hwm == VS_POOL_XS_CAP);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS].half_hwm[0] == VS_POOL_XS_EAGER_CAP);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].half_hwm[0] == VS_POOL_XS_LAZY_CAP);

        // Slot 385 wraps cleanly onto half 1 and attributes wrap to vs:xs!
        g_issued = 400;
        Tex2dPoolSlot *ov_wrap = tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS);
        assert(ov_wrap != NULL);
        assert(s_vs_tex2d_pool.cur_half == 1u);
        assert(s_tex2d_wrap_count == wraps_before + 1u);
        assert(s_tex2d_wrap_by_tier[2][TEX2D_TIER_XS] == 1u);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS].peak_frame_allocs == VS_POOL_XS_CAP + 1u);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].cursor[1] == 0u);

        // Reclaim all lazy tiers (same t->lazy loop as gx2_replay_reclaim_on_owner) -> zero leaks!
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
                    t->cursor[h] = 0u;
                    t->half_hwm[h] = 0u;
                }
                t->frame_allocs = 0u;
                t->dirty_start = 0xFFFFFFFFu;
                t->dirty_end = 0u;
                t->allocated = false;
                p->dirty_tier_mask &= ~(1u << ti);
            }
        }
        assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS].allocated);
        assert(g_mem2_live_bytes == expected_eager); // ALL lazy tiers freed cleanly -> exact eager budget!
        printf("PASS: VS XS lazy overflow %u..%u achieves t2w=0, peak_frame_allocs=%u, exact dirty flush, wrap@%u, and zero-leak reclaim\n",
               VS_POOL_XS_EAGER_CAP, VS_POOL_XS_CAP - 1u, VS_POOL_XS_CAP, VS_POOL_XS_CAP + 1u);
    }

    // 5c. Crash fix #1: lazy tier OOM in wiiu_mem2_movie_alloc() MUST NEVER fall back to
    //     wiiu_mem2_alloc() (no mid-draw emergency reclaim -> UAF/DSI on active shader sp),
    //     must free half_mem[0] on h==1 failure, and must cleanly fall back to tex2d_pool_wrap().
    {
        assert(g_mem2_live_bytes == expected_eager);
        assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        assert(!s_gmem_tex2d_pool.tiers[TEX2D_TIER_L].allocated);
        tex2d_pools_end_frame(3500);
        g_retired = 3500;

        // Case A: movie_alloc fails immediately on h == 0
        for (uint32_t i = 0u; i < VS_POOL_XS_EAGER_CAP; i++) {
            assert(tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS) != NULL);
        }
        g_movie_alloc_fail_after = 0;
        size_t   mem2_before0  = g_mem2_alloc_calls;
        size_t   movie_before0 = g_movie_alloc_calls;
        uint32_t wraps_before0 = s_tex2d_wrap_count;
        uint32_t half_before0  = s_vs_tex2d_pool.cur_half;
        g_issued = 3600;
        Tex2dPoolSlot *sw0 = tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS);
        assert(sw0 != NULL);
        assert(g_movie_alloc_calls == movie_before0 + 1u);
        assert(g_mem2_alloc_calls == mem2_before0); // ZERO fallback to wiiu_mem2_alloc()!
        assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].half_mem[0] == NULL);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].half_mem[1] == NULL);
        assert(g_mem2_live_bytes == expected_eager);
        assert(s_tex2d_wrap_count == wraps_before0 + 1u);
        assert(s_vs_tex2d_pool.cur_half == (half_before0 ^ 1u));

        // Case B: movie_alloc succeeds on h == 0, fails on h == 1 -> frees half_mem[0], 0 leaks, wraps cleanly
        for (uint32_t i = 1u; i < VS_POOL_XS_EAGER_CAP; i++) {
            assert(tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS) != NULL);
        }
        g_movie_alloc_fail_after = 1;
        size_t   mem2_before1  = g_mem2_alloc_calls;
        size_t   movie_before1 = g_movie_alloc_calls;
        uint32_t wraps_before1 = s_tex2d_wrap_count;
        uint32_t half_before1  = s_vs_tex2d_pool.cur_half;
        g_issued = 3700;
        Tex2dPoolSlot *sw1 = tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS);
        assert(sw1 != NULL);
        assert(g_movie_alloc_calls == movie_before1 + 2u);
        assert(g_mem2_alloc_calls == mem2_before1); // ZERO fallback to wiiu_mem2_alloc()!
        assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].half_mem[0] == NULL);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].half_mem[1] == NULL);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].half_slots[0][0].buf == NULL);
        assert(g_mem2_live_bytes == expected_eager);
        assert(s_tex2d_wrap_count == wraps_before1 + 1u);
        assert(s_vs_tex2d_pool.cur_half == (half_before1 ^ 1u));

        // Case C: non-XS lazy tier (GMem L) returns NULL on movie_alloc OOM with 0 wiiu_mem2_alloc calls
        g_movie_alloc_fail_after = 0;
        size_t mem2_before2  = g_mem2_alloc_calls;
        size_t movie_before2 = g_movie_alloc_calls;
        assert(tex2d_pool_alloc(&s_gmem_tex2d_pool, TEX2D_TIER_L) == NULL);
        assert(g_movie_alloc_calls == movie_before2 + 1u);
        assert(g_mem2_alloc_calls == mem2_before2);
        assert(!s_gmem_tex2d_pool.tiers[TEX2D_TIER_L].allocated);
        assert(g_mem2_live_bytes == expected_eager);

        g_movie_alloc_fail_after = -1;
        puts("PASS: lazy tier OOM in wiiu_mem2_movie_alloc() never calls wiiu_mem2_alloc(), leaks 0 B, and wraps cleanly");
    }

    tex2d_pools_shutdown();
    assert(g_mem2_live_bytes == 0u && g_mem2_alloc_cnt == 0u);

    // 6. Real Wii U native LE mode (g_gx2_is_real_wiiu = true):
    //    No +4 KiB sentinel row, ENDIAN_SWAP=0, native LE memcpy,
    //    and 4 KiB DCStoreRange flush on Tier-XS (0 per-draw GX2Invalidate)!
    g_gx2_is_real_wiiu = true;
    g_mem2_live_bytes = 0;
    g_reg_init_calls  = 0;
    g_invals          = 0;
    g_dc_stores       = 0;
    g_last_dc_store_ptr = NULL;
    g_last_dc_store_sz  = 0;
    tex2d_pools_init();
    const size_t expected_eager_hw = expected_eager - (size_t)expected_eager_slots * 4096u;
    assert(g_mem2_live_bytes == expected_eager_hw);
    assert(g_reg_init_calls == expected_eager_slots);
    assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
    Tex2dPoolSlot *hw0 = tex2d_pool_alloc(&s_fs_tex2d_pool, TEX2D_TIER_XS);
    assert(hw0 && hw0->data_rows == 1u && hw0->tex_h == 1u && hw0->tex_bytes == 4096u);
    assert(((hw0->tex.regs[2] >> 12) & 3u) == 0u); // SQ_ENDIAN_NONE
    fill_tex2d_rows(hw0->buf, hw0->img_sz, hw0->dst_row, ui_cb3, sizeof ui_cb3, false, 4096u, hw0->data_rows, true, &hw0->prev_written_bytes);
    assert(hw0->prev_written_bytes == sizeof ui_cb3);
    assert(memcmp(hw0->buf, ui_cb3, sizeof ui_cb3) == 0); // Native LE memcpy, ZERO byte-swap!
    for (uint32_t i = sizeof ui_cb3; i < 4096u; i++) assert(hw0->buf[i] == 0u);
    uint32_t hw_invals_before = g_invals;
    uint32_t hw_stores_before = g_dc_stores;
    tex2d_pool_mark_dirty(&s_fs_tex2d_pool, TEX2D_TIER_XS, hw0);
    // Wave 71: tex2d_pools_flush_dirty() writes back dirty Espresso L1/L2 lines via DCStoreRange
    // on real Wii U (0 per-draw GX2Invalidate; GPU TC is invalidated once at half-start).
    tex2d_pools_flush_dirty();
    assert(g_invals == hw_invals_before);
    assert(g_dc_stores == hw_stores_before + 1u && g_last_dc_store_ptr == hw0->buf && g_last_dc_store_sz == 4096u);
    gx2_replay_flush_staged_cpu_to_gpu();
    assert(g_invals == hw_invals_before);
    assert(g_dc_stores == hw_stores_before + 1u);
    // Real Wii U VS XS lazy overflow: +1792 KiB (2 * 224 * 4 KiB) on demand, t2w=0, 4 KiB DCStoreRange!
    {
        size_t hw_before_ext = g_mem2_live_bytes;
        uint32_t hw_wraps_before = s_tex2d_wrap_count;
        for (uint32_t i = 0u; i < VS_POOL_XS_EAGER_CAP; i++) {
            assert(tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS) != NULL);
        }
        assert(!s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        Tex2dPoolSlot *hw_ov0 = tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS);
        assert(hw_ov0 && hw_ov0->tex_h == 1u && hw_ov0->tex_bytes == 4096u);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS_EXT].allocated);
        assert(g_mem2_live_bytes == hw_before_ext + (size_t)2u * VS_POOL_XS_LAZY_CAP * 4096u);
        uint32_t dc_ov = g_dc_stores;
        tex2d_pool_mark_dirty(&s_vs_tex2d_pool, TEX2D_TIER_XS, hw_ov0);
        tex2d_pools_flush_dirty();
        assert(g_dc_stores == dc_ov + 1u && g_last_dc_store_ptr == hw_ov0->buf && g_last_dc_store_sz == 4096u);
        for (uint32_t i = 1u; i < VS_POOL_XS_LAZY_CAP; i++) {
            assert(tex2d_pool_alloc(&s_vs_tex2d_pool, TEX2D_TIER_XS) != NULL);
        }
        assert(s_tex2d_wrap_count == hw_wraps_before);
        assert(s_vs_tex2d_pool.tiers[TEX2D_TIER_XS].peak_frame_allocs == VS_POOL_XS_CAP);
    }
    size_t real_before_lazy = g_mem2_live_bytes;
    Tex2dPoolSlot *hw_l = tex2d_pool_alloc(&s_gmem_tex2d_pool, tex2d_tier_for_size(128u * 1024u));
    assert(hw_l && hw_l->data_rows == 64u && hw_l->tex_h == 64u);
    assert(g_mem2_live_bytes == real_before_lazy + 4u * 64u * 4096u);
    tex2d_pools_shutdown();
    assert(g_mem2_live_bytes == 0u && g_mem2_alloc_cnt == 0u);
    printf("PASS: real Wii U native LE mode saves %zu KiB eager MEM2 (%zu KiB vs %zu KiB), lazy VS XS ext (+%zu KiB on demand, t2w=0), 0 leaks\n",
           (expected_eager - expected_eager_hw) >> 10, expected_eager_hw >> 10, expected_eager >> 10,
           ((size_t)2u * VS_POOL_XS_LAZY_CAP * 4096u) >> 10);
    return 0;
}
'''

code = HARNESS.replace('// POOL_DECLS', pool_decls).replace('// EXTRACTED', extracted)

if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='acnh-tex2d-pool-') as tmp:
        c = Path(tmp) / 'test.c'
        exe = Path(tmp) / 'test'
        c.write_text(code)
        subprocess.run(['cc', '-O2', '-std=c11', '-Wall', '-Wextra', '-Werror',
                        '-DACNH_TEX2D_LAZY_USE_MOVIE_ALLOC=1', str(c), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
