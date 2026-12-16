#!/usr/bin/env python3
"""Host unit tests for the Real Wii U Native Little-Endian GX2 Fast Path.

Compiles actual production helpers from gx2_textures.c, gx2_backend.h, and gx2_replay.c
and verifies both g_gx2_is_real_wiiu = false (Cemu 2.6) and g_gx2_is_real_wiiu = true
(Real Wii U) paths with zero warnings.
"""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function

ROOT = Path(__file__).resolve().parents[1]
REPLAY_SRC = (ROOT / 'runtime/nvn/gx2/gx2_replay.c').read_text()
TEX_SRC = (ROOT / 'runtime/nvn/gx2/gx2_textures.c').read_text()
HDR_SRC = (ROOT / 'runtime/nvn/gx2/gx2_backend.h').read_text()
MAIN_SRC = (ROOT / 'runtime/core/main_wiiu.c').read_text()
PLAT_SRC = (ROOT / 'runtime/core/wiiu_platform.c').read_text()
DEV_SRC = (ROOT / 'runtime/nvn/gx2/gx2_device.c').read_text()

# Structural invariants across production files
assert 'extern bool      g_gx2_is_real_wiiu;' in HDR_SRC
assert 'bool g_gx2_is_real_wiiu = false;' in DEV_SRC
assert 'g_gx2_is_real_wiiu = (s_init_mem2_before > 0u && s_init_mem2_before <= (920u << 20));' in MAIN_SRC
assert 'LOG("[gx2/hw] real_wiiu=%d (init_mem2=%zu MiB)\\n"' in MAIN_SRC
assert 'wiiu_mem2_rt_init(16u * 1024u * 1024u);' in MAIN_SRC
assert 'wiiu_mem2_movie_init(23u * 1024u * 1024u);' in MAIN_SRC
assert 'wiiu_mem2_cmdbuf_init(6u * 1024u * 1024u);' in MAIN_SRC
assert PLAT_SRC.count('MEM_EXP_HEAP_MODE_FIRST_FREE);') >= 5
assert 'MEM_EXP_HEAP_MODE_NEAREST_SIZE' not in PLAT_SRC
assert 'void wiiu_mem2_free_cache_invalidate(void)' in PLAT_SRC
assert 'size_t wiiu_mem2_free_bytes_uncached(void)' in PLAT_SRC
assert 'void gx2_tex_evict_guest_range(uint64_t base, uint64_t size)' in TEX_SRC
assert 'static volatile uint32_t s_font_atlas_write_gen      = 1u;' in TEX_SRC
assert 'GX2CalcDepthBufferHiZInfo(' in TEX_SRC
assert '#define UBO_RING_HALF_SIZE (1024u << 10)' in REPLAY_SRC
assert 'const uint32_t cmd_buf_sz = 1024u * 1024u;' in DEV_SRC
assert 'GX2_INDEX_TYPE_U32_LE' in REPLAY_SRC
assert 'lequal_slack' not in REPLAY_SRC
assert '#define RSCALE_STEP_COUNT  8u' in REPLAY_SRC
assert '#define RSCALE_STEP_FULL   (RSCALE_STEP_COUNT - 1u)' in REPLAY_SRC
assert '#define DRS_STEP_COUNT         8u' in DEV_SRC
assert '#define DRS_MAX_STEP           (DRS_STEP_COUNT - 1u)' in DEV_SRC
assert 'uint64_t _rw0 = s_ring_reuse_wait_ns;' in REPLAY_SRC
assert 'uint64_t rw_dt  = s_ring_reuse_wait_ns - _rw0;' in REPLAY_SRC

attrib_fn = function(TEX_SRC, 'gx2_attrib_format_from_nvn')
init_be_fn = function(HDR_SRC, 'gx2_init_texture_regs_cpu_be')
init_t2d_fn = function(HDR_SRC, 'gx2_init_texture_regs_tex2d')
buf_eq_fn = function(REPLAY_SRC, 'buf_eq_bswap32')
fill_sent_fn = function(REPLAY_SRC, 'fill_tex2d_sentinel_row')
fill_rows_fn = function(REPLAY_SRC, 'fill_tex2d_rows')
ring_lookup_fn = function(REPLAY_SRC, 'ring_tex2d_lookup')
ubo_flush_fn = function(REPLAY_SRC, 'ubo_ring_flush_dirty')
flush_before_draw_fn = function(REPLAY_SRC, 'gx2_replay_flush_staged_before_draw')
tri_pt_fn = function(REPLAY_SRC, 'tri_contains_pt')
tri_cov_fn = function(REPLAY_SRC, 'tri_covers_ndc_square')
quad_cov_fn = function(REPLAY_SRC, 'strip_quad_covers_ndc_square')
coh_snap_decls_start = REPLAY_SRC.index('typedef struct CohSnapEntry {')
coh_snap_decls_end = REPLAY_SRC.index('static __attribute__((noinline)) void materialize_pending_clears')
coh_snap_decls = REPLAY_SRC[coh_snap_decls_start:coh_snap_decls_end]
coh_snap_set_fn = function(REPLAY_SRC, 'coh_snap_set')
coh_snap_get_fn = function(REPLAY_SRC, 'coh_snap_get_or_alloc')
drs_decls_start = DEV_SRC.index('#define DRS_STEP_COUNT')
drs_decls_end = DEV_SRC.index('// Safe PPC32 rA=0')
drs_decls = DEV_SRC[drs_decls_start:drs_decls_end]
drs_update_fn = function(DEV_SRC, 'gx2_drs_update_gpu')

HARNESS = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

typedef uint32_t GX2AttribFormat;
typedef uint32_t GX2EndianSwapMode;
typedef uint32_t GX2SurfaceFormat;
typedef uint32_t GX2InvalidateMode;

enum {
    GX2_ENDIAN_SWAP_NONE    = 0,
    GX2_ENDIAN_SWAP_8_IN_16 = 1,
    GX2_ENDIAN_SWAP_8_IN_32 = 2,
    GX2_ENDIAN_SWAP_DEFAULT = 3,
};

enum {
    GX2_SQ_SEL_X = 0, GX2_SQ_SEL_Y = 1, GX2_SQ_SEL_Z = 2, GX2_SQ_SEL_W = 3,
    GX2_SQ_SEL_0 = 4, GX2_SQ_SEL_1 = 5,
};
#define GX2_SEL_MASK(x,y,z,w) (((x)<<24)|((y)<<16)|((z)<<8)|(w))

enum {
    GX2_ATTRIB_TYPE_8 = 0x00, GX2_ATTRIB_TYPE_16 = 0x02, GX2_ATTRIB_TYPE_16_FLOAT = 0x03,
    GX2_ATTRIB_TYPE_8_8 = 0x04, GX2_ATTRIB_TYPE_32 = 0x05, GX2_ATTRIB_TYPE_32_FLOAT = 0x06,
    GX2_ATTRIB_TYPE_16_16 = 0x07, GX2_ATTRIB_TYPE_16_16_FLOAT = 0x08,
    GX2_ATTRIB_TYPE_10_11_11_FLOAT = 0x09, GX2_ATTRIB_TYPE_8_8_8_8 = 0x0A,
    GX2_ATTRIB_TYPE_10_10_10_2 = 0x0B, GX2_ATTRIB_TYPE_32_32 = 0x0C,
    GX2_ATTRIB_TYPE_32_32_FLOAT = 0x0D, GX2_ATTRIB_TYPE_16_16_16_16 = 0x0E,
    GX2_ATTRIB_TYPE_16_16_16_16_FLOAT = 0x0F, GX2_ATTRIB_TYPE_32_32_32 = 0x10,
    GX2_ATTRIB_TYPE_32_32_32_FLOAT = 0x11, GX2_ATTRIB_TYPE_32_32_32_32 = 0x12,
    GX2_ATTRIB_TYPE_32_32_32_32_FLOAT = 0x13,
    GX2_ATTRIB_FLAG_INTEGER = 0x100, GX2_ATTRIB_FLAG_SIGNED = 0x200, GX2_ATTRIB_FLAG_SCALED = 0x800,
    GX2_ATTRIB_FORMAT_UNORM_8 = 0x00, GX2_ATTRIB_FORMAT_UNORM_8_8 = 0x04,
    GX2_ATTRIB_FORMAT_UNORM_8_8_8_8 = 0x0A,
    GX2_ATTRIB_FORMAT_UINT_8 = 0x100, GX2_ATTRIB_FORMAT_UINT_8_8 = 0x104,
    GX2_ATTRIB_FORMAT_UINT_8_8_8_8 = 0x10A,
    GX2_ATTRIB_FORMAT_SNORM_8_8 = 0x204, GX2_ATTRIB_FORMAT_SNORM_8_8_8_8 = 0x20A,
    GX2_ATTRIB_FORMAT_SINT_8_8_8_8 = 0x30A,
    GX2_ATTRIB_FORMAT_FLOAT_32 = 0x806, GX2_ATTRIB_FORMAT_FLOAT_32_32 = 0x80D,
    GX2_ATTRIB_FORMAT_FLOAT_32_32_32 = 0x811, GX2_ATTRIB_FORMAT_FLOAT_32_32_32_32 = 0x813,
};

enum {
    GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32 = 0x135u,
    GX2_SURFACE_FORMAT_SINT_R32_G32_B32_A32 = 0x335u,
    GX2_SURFACE_FORMAT_UINT_R16_G16_B16_A16 = 0x11Fu,
    GX2_SURFACE_FORMAT_SINT_R16_G16_B16_A16 = 0x31Fu,
    GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER = 1u << 0,
    GX2_INVALIDATE_MODE_CPU = 1u << 6,
    GX2_INVALIDATE_MODE_UNIFORM_BLOCK = 1u << 2,
};

typedef struct { GX2SurfaceFormat format; } GX2Surface;
typedef struct { GX2Surface surface; uint32_t regs[5]; } GX2Texture;

static bool g_gx2_is_real_wiiu = false;
static uint32_t s_tex2d_nonce = 0u;
static uint32_t g_bswap_copies = 0u;
static uint32_t g_gx2_inval_calls = 0u;
static GX2InvalidateMode g_gx2_last_inval_mode = 0u;
static uint32_t g_dc_store_calls = 0u;
static void *g_dc_store_last_ptr = NULL;
static uint32_t g_dc_store_last_sz = 0u;

static void GX2InitTextureRegs(GX2Texture *t) {
    // Match real Wii U gx2.rpl: sets ENDIAN_SWAP=0 in regs[2] bits [13:12], leaves other bits intact
    t->regs[2] = 0xABC00123u;
}

static void GX2Invalidate(GX2InvalidateMode mode, void *p, uint32_t sz) {
    (void)p; (void)sz;
    g_gx2_last_inval_mode = mode;
    g_gx2_inval_calls++;
}

static void DCStoreRange(void *p, uint32_t sz) {
    g_dc_store_last_ptr = p;
    g_dc_store_last_sz  = sz;
    g_dc_store_calls++;
}

static void copy_le32_to_be32(uint8_t *dst, const uint8_t *src, size_t n) {
    g_bswap_copies++;
    size_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        uint32_t v;
        memcpy(&v, src + i, 4u);
        v = __builtin_bswap32(v);
        memcpy(dst + i, &v, 4u);
    }
    if (i < n) memcpy(dst + i, src + i, n - i);
}

// Stubs for ring_tex2d_lookup and ubo_ring_flush_dirty
typedef struct { uint8_t *buf; GX2Texture tex; } Tex2dPoolSlot;
typedef struct { uint32_t cache_gen; } Tex2dPool;
typedef struct {
    uint32_t gen;
    const uint8_t *src;
    uint32_t src_size;
    Tex2dPoolSlot *slot;
    uint32_t sub_gen;
    uint16_t mut_gen;
    uint16_t tex_w;
    uint16_t max_tex_h;
    bool is_host_be;
    bool is_coh;
    bool is_guest;
    uint8_t miss_streak;
    uint32_t p0, p1, dirty_gen;
    uint64_t quick_hash;
} RingTex2dCacheEntry;

#define RING_TEX2D_SETS 128u
#define RING_TEX2D_WAYS 4u
#define RING_TEX2D_CACHE_CAP (RING_TEX2D_SETS * RING_TEX2D_WAYS)
static RingTex2dCacheEntry s_stage_tex2d_cache[2][RING_TEX2D_CACHE_CAP];
static Tex2dPool s_vs_tex2d_pool = { 1u };
static Tex2dPool s_fs_tex2d_pool = { 1u };
static uint32_t s_coh_sub_gen = 2u;
static uint16_t s_cur_mut_gen = 1u;

static bool mut_gen_pages_clean(uint32_t a, uint32_t b, uint16_t g) { (void)a; (void)b; (void)g; return true; }
static void invalidate_last_tex_ptr(const GX2Texture *t) { (void)t; }
static uint64_t g_to_guest(const void *p) { return (uint64_t)(uintptr_t)p; }
static uint32_t gx2_guest_dirty_gen_at(uint64_t ga, uint64_t sz, bool *coh) { (void)ga; (void)sz; *coh = true; return 0u; }
static uint32_t g_ubo_hash_calls = 0u;
static uint64_t ubo_quick_hash(const uint8_t *src, uint64_t sz) { (void)src; (void)sz; g_ubo_hash_calls++; return 1ull; }
static bool s_coalesce_staged_dcstore = true;
static uint32_t s_tex2d_dirty_pool_mask = 0u;
static uint32_t g_tex2d_flush_calls = 0u;
static void tex2d_pools_flush_dirty(void) { g_tex2d_flush_calls++; s_tex2d_dirty_pool_mask = 0u; }
static inline void ubo_ring_flush_dirty(void);

static struct {
    uint8_t *ubo_ring;
    uint32_t ubo_ring_half;
    uint32_t ubo_ring_half_cap;
    uint32_t ubo_ring_dirty_start;
    uint32_t ubo_ring_dirty_end;
    uint32_t ubo_ring_dirty_modes;
    uint32_t cemu_staged_draws;
} s_st;

static void ubo_ring_flush_dirty_fast(void) {
    if (s_st.ubo_ring_dirty_start == 0xFFFFFFFFu) return;
    ubo_ring_flush_dirty();
}

static struct {
    float    last_gpu_busy_ms;
    int8_t   drs_override_step;
    bool     drs_enabled;
    uint32_t drs_low_draw_streak;
    uint8_t  drs_step_idx;
    uint8_t  drs_panic_streak;
    uint8_t  drs_high_streak;
    uint8_t  drs_low_streak;
    float    drs_ema_ms;
    float    drs_scale_x;
    float    drs_scale_y;
    float    frame_drs_scale;
    float    drs_min_scale;
    float    drs_max_scale;
} g_gx2;

static uint8_t  g_snap_ring[256u * 1024u];
static uint32_t g_snap_ring_pos = 0u;
static uint32_t g_snap_alloc_calls = 0u;
static uint8_t *ubo_ring_alloc(uint32_t sz, uint32_t align) {
    if (align < 256u) align = 256u;
    uint32_t pos = (g_snap_ring_pos + (align - 1u)) & ~(align - 1u);
    if (pos + sz > sizeof(g_snap_ring)) return NULL;
    g_snap_ring_pos = pos + sz;
    g_snap_alloc_calls++;
    return g_snap_ring + pos;
}
static void ubo_ring_mark_dirty(const uint8_t *dst, uint32_t sz, GX2InvalidateMode mode) {
    (void)dst; (void)sz; (void)mode;
}

// PRODUCTION_CODE

int main(void) {
    // 1. Boot detection threshold checks
    assert(!((0u > 0u) && (0u <= (920u << 20))));
    assert((850u << 20) <= (920u << 20));   // Retail w/ Aroma
    assert((855u << 20) <= (920u << 20));   // real_wiiu_boot7.log
    assert((920u << 20) <= (920u << 20));   // Threshold inclusive
    assert(!((1014u << 20) <= (920u << 20))); // Cemu 2.6

    // 2. gx2_attrib_format_from_nvn: Cemu vs Real Wii U
    const uint32_t cemu_swapped_fmts[] = {
        0x06, 0x08, 0x09, 0x0A, 0x12, 0x14, 0x15, 0x17, 0x18,
        0x1E, 0x20, 0x21, 0x23, 0x24, 0x2A, 0x2C, 0x2D, 0x2F, 0x30,
        0x69, 0x53, 0x54, 0x59, 0x5A
    };
    g_gx2_is_real_wiiu = false;
    for (size_t i = 0; i < sizeof(cemu_swapped_fmts) / sizeof(cemu_swapped_fmts[0]); i++) {
        GX2EndianSwapMode sw = GX2_ENDIAN_SWAP_NONE;
        uint32_t mask = 0;
        gx2_attrib_format_from_nvn(cemu_swapped_fmts[i], &sw, &mask);
        assert(sw == GX2_ENDIAN_SWAP_8_IN_16 || sw == GX2_ENDIAN_SWAP_8_IN_32);
    }
    g_gx2_is_real_wiiu = true;
    for (uint32_t f = 0; f < 0xA0u; f++) {
        GX2EndianSwapMode sw = GX2_ENDIAN_SWAP_DEFAULT;
        uint32_t mask = 0;
        gx2_attrib_format_from_nvn(f, &sw, &mask);
        assert(sw == GX2_ENDIAN_SWAP_NONE);
    }
    puts("PASS: gx2_attrib_format_from_nvn preserves Cemu swaps (false) and emits GX2_ENDIAN_SWAP_NONE for all formats (true)");

    // 3. gx2_init_texture_regs_tex2d: WORD4 ENDIAN_SWAP bits [13:12] of regs[2]
    GX2Texture t;
    memset(&t, 0, sizeof t);
    t.surface.format = GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32;
    g_gx2_is_real_wiiu = false;
    gx2_init_texture_regs_tex2d(&t);
    assert(((t.regs[2] >> 12) & 3u) == 2u); // SQ_ENDIAN_8IN32 for Cemu
    g_gx2_is_real_wiiu = true;
    gx2_init_texture_regs_tex2d(&t);
    assert(((t.regs[2] >> 12) & 3u) == 0u); // SQ_ENDIAN_NONE for Real Wii U
    assert((t.regs[2] & ~(3u << 12)) == (0xABC00123u & ~(3u << 12)));
    puts("PASS: gx2_init_texture_regs_tex2d sets SQ_ENDIAN_8IN32 on Cemu and SQ_ENDIAN_NONE on Real Wii U");

    // 4. fill_tex2d_rows + ring_tex2d_lookup on both Cemu (BE + sentinel) and Real Wii U (native LE, no sentinel)
    static uint8_t src[512];
    static uint8_t buf_cemu[8192];
    static uint8_t buf_wiiu[4096];
    for (uint32_t i = 0; i < sizeof src; i++) src[i] = (uint8_t)(i * 29u + 3u);

    // 4a. Cemu mode: BE byte-swap + sentinel row + buf_eq_bswap32 cross-submit validation
    g_gx2_is_real_wiiu = false;
    g_bswap_copies = 0u;
    memset(buf_cemu, 0, sizeof buf_cemu);
    uint32_t prev_w = 0u;
    fill_tex2d_rows(buf_cemu, sizeof buf_cemu, 4096u, src, sizeof src, false, 4096u, 1u, true, &prev_w);
    assert(g_bswap_copies == 1u);
    assert(buf_eq_bswap32(src, buf_cemu, sizeof src));
    assert(buf_cemu[4096] != 0u || buf_cemu[4097] != 0u || buf_cemu[4098] != 0u || buf_cemu[4099] != 0u);

    Tex2dPoolSlot slot_cemu = { .buf = buf_cemu };
    uint32_t set = 0u, base = 0u;
    (void)ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, &set, &base);
    s_stage_tex2d_cache[1][base] = (RingTex2dCacheEntry){
        .gen = 1u, .src = src, .src_size = sizeof src, .slot = &slot_cemu,
        .sub_gen = 1u, .mut_gen = 1u, .tex_w = 256u, .max_tex_h = 16u,
        .is_host_be = false, .is_coh = true, .is_guest = true, .quick_hash = 0ull,
    };
    assert(ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, NULL, NULL) == &s_stage_tex2d_cache[1][base]);
    src[200] ^= 0x55u;
    s_coh_sub_gen++;
    assert(ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, NULL, NULL) == NULL);
    src[200] ^= 0x55u;

    // 4b. Real Wii U mode: native LE memcpy (0 bswaps), no sentinel write, memcmp cross-submit validation
    g_gx2_is_real_wiiu = true;
    g_bswap_copies = 0u;
    memset(buf_wiiu, 0, sizeof buf_wiiu);
    prev_w = 0u;
    fill_tex2d_rows(buf_wiiu, sizeof buf_wiiu, 4096u, src, sizeof src, false, 4096u, 1u, true, &prev_w);
    assert(g_bswap_copies == 0u);
    assert(memcmp(src, buf_wiiu, sizeof src) == 0);
    for (uint32_t i = sizeof src; i < 4096u; i++) assert(buf_wiiu[i] == 0u);

    Tex2dPoolSlot slot_wiiu = { .buf = buf_wiiu };
    s_stage_tex2d_cache[1][base] = (RingTex2dCacheEntry){
        .gen = 1u, .src = src, .src_size = sizeof src, .slot = &slot_wiiu,
        .sub_gen = s_coh_sub_gen - 1u, .mut_gen = 1u, .tex_w = 256u, .max_tex_h = 16u,
        .is_host_be = false, .is_coh = true, .is_guest = true, .quick_hash = 0ull,
    };
    assert(ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, NULL, NULL) == &s_stage_tex2d_cache[1][base]);
    src[200] ^= 0xAAu;
    s_coh_sub_gen++;
    assert(ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, NULL, NULL) == NULL);
    puts("PASS: fill_tex2d_rows & ring_tex2d_lookup validate cleanly on both Cemu (BE) and Real Wii U (native LE)");

    // 5. ubo_ring_flush_dirty: Cemu emits GX2Invalidate(CPU | modes), Real Wii U emits DCStoreRange
    //    (0 GX2Invalidate per draw! GPU KCache/VC is invalidated once per half on init/flip/wrap)
    static uint8_t ring_mem[4096];
    s_st.ubo_ring = ring_mem;
    s_st.ubo_ring_half = 0u;
    s_st.ubo_ring_half_cap = 2048u;
    g_gx2_is_real_wiiu = false;
    g_gx2_inval_calls = 0u;
    g_gx2_last_inval_mode = 0u;
    g_dc_store_calls = 0u;
    g_dc_store_last_ptr = NULL;
    g_dc_store_last_sz = 0u;
    s_st.ubo_ring_dirty_start = 0u;
    s_st.ubo_ring_dirty_end   = 512u;
    s_st.ubo_ring_dirty_modes = GX2_INVALIDATE_MODE_UNIFORM_BLOCK;
    ubo_ring_flush_dirty();
    assert(g_gx2_inval_calls == 1u);
    assert(g_gx2_last_inval_mode == (GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK));
    assert(g_dc_store_calls == 0u);

    g_gx2_is_real_wiiu = true;
    g_gx2_last_inval_mode = 0u;
    s_st.ubo_ring_dirty_start = 0u;
    s_st.ubo_ring_dirty_end   = 512u;
    s_st.ubo_ring_dirty_modes = GX2_INVALIDATE_MODE_UNIFORM_BLOCK;
    ubo_ring_flush_dirty();
    assert(g_gx2_inval_calls == 1u); // 0 GX2Invalidate per draw on Real Wii U!
    assert(g_dc_store_calls == 1u);
    assert(g_dc_store_last_ptr == ring_mem && g_dc_store_last_sz == 512u);
    puts("PASS: ubo_ring_flush_dirty emits GX2Invalidate(CPU|modes) on Cemu and DCStoreRange on Real Wii U");

    // 5b. Real Wii U ALWAYS flushes DCStoreRange before draw (immune to Cafe OS gx2.rpl PM4
    //     auto-flush cache coherency hazards); Cemu 2.6 coalesces until >= 256 KiB (with rollback).
    s_coalesce_staged_dcstore = true;
    g_gx2_is_real_wiiu = true;
    g_dc_store_calls = 0u;
    g_tex2d_flush_calls = 0u;
    s_st.cemu_staged_draws = 0u;
    s_st.ubo_ring_dirty_start = 0u;
    s_st.ubo_ring_dirty_end   = 1024u;
    s_st.ubo_ring_dirty_modes = GX2_INVALIDATE_MODE_UNIFORM_BLOCK;
    gx2_replay_flush_staged_before_draw();
    assert(g_dc_store_calls == 1u && g_tex2d_flush_calls == 1u);
    assert(s_st.ubo_ring_dirty_start == 0xFFFFFFFFu);
    // Rollback flag also flushes per-draw on Real Wii U
    s_coalesce_staged_dcstore = false;
    s_st.ubo_ring_dirty_start = 0u;
    s_st.ubo_ring_dirty_end   = 512u;
    s_st.ubo_ring_dirty_modes = GX2_INVALIDATE_MODE_UNIFORM_BLOCK;
    gx2_replay_flush_staged_before_draw();
    assert(g_dc_store_calls == 2u && g_tex2d_flush_calls == 2u);
    assert(s_st.ubo_ring_dirty_start == 0xFFFFFFFFu);
    // Cemu 2.6 R1: coalesces across arbitrarily many draws while dirty_bytes < 256 KiB!
    s_coalesce_staged_dcstore = true;
    g_gx2_is_real_wiiu = false;
    g_gx2_inval_calls = 0u;
    g_tex2d_flush_calls = 0u;
    s_st.cemu_staged_draws = 0u;
    s_st.ubo_ring_dirty_start = 0u;
    s_st.ubo_ring_dirty_end   = 65536u; // 64 KiB < 256 KiB: must NOT flush!
    s_st.ubo_ring_dirty_modes = GX2_INVALIDATE_MODE_UNIFORM_BLOCK;
    for (int d = 0; d < 64; d++) {
        gx2_replay_flush_staged_before_draw();
    }
    assert(g_gx2_inval_calls == 0u && g_tex2d_flush_calls == 0u);
    // Cemu 2.6 R1: dirty_bytes >= 256 KiB triggers coalesced flush immediately!
    s_st.ubo_ring_dirty_start = 0u;
    s_st.ubo_ring_dirty_end   = 262144u;
    s_st.ubo_ring_dirty_modes = GX2_INVALIDATE_MODE_UNIFORM_BLOCK;
    gx2_replay_flush_staged_before_draw();
    assert(g_gx2_inval_calls == 1u && g_tex2d_flush_calls == 1u);
    // Cemu 2.6 rollback (!s_coalesce_staged_dcstore) restores immediate per-draw flush!
    s_coalesce_staged_dcstore = false;
    s_st.ubo_ring_dirty_start = 0u;
    s_st.ubo_ring_dirty_end   = 256u;
    s_st.ubo_ring_dirty_modes = GX2_INVALIDATE_MODE_UNIFORM_BLOCK;
    gx2_replay_flush_staged_before_draw();
    assert(g_gx2_inval_calls == 2u && g_tex2d_flush_calls == 2u);
    s_coalesce_staged_dcstore = true;
    puts("PASS: gx2_replay_flush_staged_before_draw coalesces on Real Wii U & Cemu (256 KiB R1) with rollback");

    // 5c. High-miss ring_tex2d_lookup skips hash on binds 3..17 and re-probes on bind 18
    g_ubo_hash_calls = 0u;
    s_stage_tex2d_cache[1][base] = (RingTex2dCacheEntry){
        .gen = 1u, .src = src, .src_size = sizeof src, .slot = &slot_wiiu,
        .sub_gen = s_coh_sub_gen - 1u, .mut_gen = 1u, .tex_w = 256u, .max_tex_h = 16u,
        .is_host_be = false, .is_coh = true, .is_guest = true, .miss_streak = 0u, .quick_hash = 999ull,
    };
    for (int i = 0; i < 2; i++) {
        s_stage_tex2d_cache[1][base].gen = 1u;
        assert(ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, NULL, NULL) == NULL);
    }
    assert(g_ubo_hash_calls == 2u && s_stage_tex2d_cache[1][base].miss_streak == 2u);
    for (int i = 0; i < 15; i++) {
        s_stage_tex2d_cache[1][base].gen = 1u;
        assert(ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, NULL, NULL) == NULL);
    }
    assert(g_ubo_hash_calls == 2u && s_stage_tex2d_cache[1][base].miss_streak == 17u); // 15 skips!
    s_stage_tex2d_cache[1][base].gen = 1u;
    assert(ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, NULL, NULL) == NULL);
    assert(g_ubo_hash_calls == 3u && s_stage_tex2d_cache[1][base].miss_streak == 2u); // re-probed!
    // Verify hit resets miss_streak to 0
    s_stage_tex2d_cache[1][base].gen = 1u;
    s_stage_tex2d_cache[1][base].miss_streak = 17u;
    s_stage_tex2d_cache[1][base].quick_hash = 1ull; // matches stub ubo_quick_hash() == 1ull
    assert(ring_tex2d_lookup(1, src, sizeof src, false, 256u, 16u, NULL, NULL) == &s_stage_tex2d_cache[1][base]);
    assert(s_stage_tex2d_cache[1][base].miss_streak == 0u);
    puts("PASS: high-miss dynamic UBO/tex2d skips hash after 2 misses, re-probes on 16th, resets on hit");

    // 5d. Conservative fullscreen-NDC coverage check for lazy clear elision
    assert(tri_covers_ndc_square(-1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f));
    assert(tri_covers_ndc_square(-1.0f,  1.0f, 3.0f,  1.0f, -1.0f, -3.0f));
    assert(!tri_covers_ndc_square(-0.5f, -0.5f, 0.5f, -0.5f, 0.0f, 0.5f));
    assert(!tri_covers_ndc_square(-1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f)); // only half screen!
    const float qx_full[4] = { -1.0f,  1.0f, -1.0f,  1.0f };
    const float qy_full[4] = { -1.0f, -1.0f,  1.0f,  1.0f };
    assert(strip_quad_covers_ndc_square(qx_full, qy_full));
    const float qx_part[4] = { -0.8f,  0.8f, -0.8f,  0.8f };
    assert(!strip_quad_covers_ndc_square(qx_part, qy_full));
    const float qx_bow[4]  = { -1.0f,  1.0f,  1.0f, -1.0f };
    const float qy_bow[4]  = { -1.0f, -1.0f,  1.0f,  1.0f };
    assert(!strip_quad_covers_ndc_square(qx_bow, qy_bow)); // bowtie rejected!
    puts("PASS: lazy clear elision NDC coverage check accepts fullscreen tri/strip and rejects partial/bowtie");

    // 6. 4-way set-associative coh_snap_get_or_alloc + (base, end) containment dedup
    coh_snap_cache_invalidate();
    g_snap_ring_pos = 0u;
    g_snap_alloc_calls = 0u;
    static uint8_t big_vbo[4096];
    for (uint32_t i = 0; i < sizeof big_vbo; i++) big_vbo[i] = (uint8_t)(i * 17u + 5u);
    uint8_t *p_big = coh_snap_get_or_alloc(0x100000ull, big_vbo, 4096u, 4160u, 64u);
    assert(p_big != NULL && g_snap_alloc_calls == 1u);
    // Shifted-base slice inside [0x100000, 0x101000) -> 0 extra ring bytes!
    uint8_t *p_sub = coh_snap_get_or_alloc(0x100200ull, big_vbo + 0x200u, 512u, 576u, 64u);
    assert(p_sub == p_big + 0x200u && g_snap_alloc_calls == 1u);
    // Repeat lookup hits aliased O(1) slot with 0 extra ring bytes!
    uint8_t *p_sub2 = coh_snap_get_or_alloc(0x100200ull, big_vbo + 0x200u, 512u, 576u, 64u);
    assert(p_sub2 == p_big + 0x200u && g_snap_alloc_calls == 1u);
    // Cross-submit mutation inside sub-slice rejects stale snapshot and allocates fresh!
    s_coh_sub_gen++;
    big_vbo[0x240u] ^= 0xFFu;
    uint8_t *p_sub_new = coh_snap_get_or_alloc(0x100200ull, big_vbo + 0x200u, 512u, 576u, 64u);
    assert(p_sub_new != p_sub && g_snap_alloc_calls == 2u);
    assert(memcmp(p_sub_new, big_vbo + 0x200u, 512u) == 0);
    // 4-way associativity: 4 distinct bases hashing to the exact same set stay simultaneously resident!
    coh_snap_cache_invalidate();
    g_snap_ring_pos = 0u;
    g_snap_alloc_calls = 0u;
    uint64_t same_set_addrs[4];
    uint32_t found = 0u;
    uint32_t target_set = coh_snap_set(0x200000ull);
    for (uint64_t a = 0x200000ull; found < 4u; a += 0x1000ull) {
        if (coh_snap_set(a) == target_set) same_set_addrs[found++] = a;
    }
    uint8_t *way_ptrs[4];
    for (uint32_t i = 0; i < 4u; i++) {
        way_ptrs[i] = coh_snap_get_or_alloc(same_set_addrs[i], big_vbo, 256u, 320u, 64u);
        assert(way_ptrs[i] != NULL);
    }
    assert(g_snap_alloc_calls == 4u);
    for (uint32_t i = 0; i < 4u; i++) {
        assert(coh_snap_get_or_alloc(same_set_addrs[i], big_vbo, 256u, 320u, 64u) == way_ptrs[i]);
    }
    assert(g_snap_alloc_calls == 4u);
    puts("PASS: 4-way set-associative coh_snap_cache + (base, end) containment dedup verified");

    // 7. 0.5625f (576x324) emergency Island DRS floor strictly gated on >=700 draws & ema > 28.5ms x6
    memset(&g_gx2, 0, sizeof g_gx2);
    g_gx2.drs_override_step = -1;
    g_gx2.drs_enabled       = true;
    g_gx2.drs_step_idx      = DRS_MAX_STEP;
    g_gx2.drs_min_scale     = s_drs_steps[DRS_ISLAND_EMERG_STEP];
    g_gx2.drs_max_scale     = 1.0f;
    g_gx2.frame_drs_scale   = 1.0f;
    g_gx2_is_real_wiiu      = true;
    // Airport (<700 draws) under heavy GPU load MUST stop at index 1 (0.625f), NEVER reach 0.5625f!
    for (int f = 0; f < 40; f++) {
        gx2_drs_update_gpu(32.0f, 500u, 20u, 38.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_PANIC_STEP && g_gx2.frame_drs_scale == 0.625f);
    // Heavy outdoor Island (>=700 draws, ema > 28.5ms) reaches step 0 (0.5625f) after 6 consecutive frames!
    for (int f = 0; f < 5; f++) {
        gx2_drs_update_gpu(29.0f, 850u, 30u, 38.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_PANIC_STEP);
    gx2_drs_update_gpu(29.0f, 850u, 30u, 38.0f);
    assert(g_gx2.drs_step_idx == DRS_ISLAND_EMERG_STEP && g_gx2.frame_drs_scale == 0.5625f);
    // Leaving heavy outdoor into Airport/interior (<700 draws) immediately clamps back up to index 1 (0.625f)!
    gx2_drs_update_gpu(29.0f, 500u, 20u, 38.0f);
    assert(g_gx2.drs_step_idx == DRS_PANIC_STEP && g_gx2.frame_drs_scale == 0.625f);
    puts("PASS: 0.5625f emergency Island DRS floor gated strictly on >=700 draws & ema>28.5ms x6");

    return 0;
}
'''

assert 'eieio' not in ubo_flush_fn
assert 'DCFlushRange(' not in ubo_flush_fn and 'DCFlushRangeNoSync(' not in ubo_flush_fn
assert 'DCStoreRange(' in ubo_flush_fn
assert 'GX2Invalidate(' in ubo_flush_fn
assert 'DRS_EXEMPT_TEXSIZE_VS_HASH' in REPLAY_SRC
assert '0x7012085db565a9bcULL' in REPLAY_SRC
assert '__builtin_prefetch' not in REPLAY_SRC
assert 'dcbt' not in REPLAY_SRC
assert 's_nc_ubo_cand' not in REPLAY_SRC
assert 's_ubo_coh_64k_pages' in REPLAY_SRC
assert 'resolve_ibo_u16_slow(' in REPLAY_SRC
assert 'DRAW_SLOW_THROTTLED' in REPLAY_SRC
assert 'emit_gx2_draw_indexed(' in REPLAY_SRC
assert 'GX2DrawIndexedEx(' in REPLAY_SRC
assert 'acnh_perf_get_worldao_skips_u32(' in REPLAY_SRC
assert 's_sub_perf_st' not in REPLAY_SRC
assert 'dgen_epoch_settled' in REPLAY_SRC
assert 'shared_clean_ubo' in REPLAY_SRC
assert 'ring_lo + (uintptr_t)UBO_RING_SIZE' not in REPLAY_SRC
assert 'rebind_after_ibo_ring_wrap_cold(' in REPLAY_SRC
TEX_SRC = (ROOT / 'runtime/nvn/gx2/gx2_textures.c').read_text()
assert 's_hiz_pinned_enabled                     = false;' in TEX_SRC
assert 's_hiz_pinned_enabled        = false;' in TEX_SRC
assert '#define RT_RECYCLE_MAX_BYTES  (3584u << 10)' in TEX_SRC
KERNEL_SRC = (ROOT / 'runtime/core/kernel.c').read_text()
assert '#define WORKER_PRESENTATION_WIIU_PRIO 13' in KERNEL_SRC
LIBC_HLE_SRC = (ROOT / 'runtime/hle/libc_hle.c').read_text()
assert 'float hot0_fast_tanf(float x)' in LIBC_HLE_SRC
assert 'float acnh_fast_tanf(float x)' in LIBC_HLE_SRC

prod = '\n'.join([
    attrib_fn,
    init_be_fn,
    init_t2d_fn,
    buf_eq_fn,
    fill_sent_fn,
    fill_rows_fn,
    ring_lookup_fn,
    ubo_flush_fn,
    flush_before_draw_fn,
    tri_pt_fn,
    tri_cov_fn,
    quad_cov_fn,
    coh_snap_decls,
    coh_snap_set_fn,
    coh_snap_get_fn,
    drs_decls,
    drs_update_fn,
])
code = HARNESS.replace('// PRODUCTION_CODE', prod)

if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='acnh-gx2-native-le-') as tmp:
        c = Path(tmp) / 'test.c'
        exe = Path(tmp) / 'test'
        c.write_text(code)
        subprocess.run(['cc', '-O2', '-std=c11', '-Wall', '-Wextra', '-Werror', str(c), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
