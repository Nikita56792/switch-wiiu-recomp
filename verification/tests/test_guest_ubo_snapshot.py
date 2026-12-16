#!/usr/bin/env python3
"""Production guest UBO snapshot + Wave I R1-R6 invariants + R3a no-access skip + R3b 2-way 1-bit LRU regression."""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function

ROOT = Path(__file__).resolve().parents[1]
s = (ROOT / 'runtime/nvn/gx2/gx2_replay.c').read_text()
obj_s = (ROOT / 'runtime/nvn/objects.c').read_text()
hdr_s = (ROOT / 'runtime/nvn/gx2/gx2_backend.h').read_text()
shd_s = (ROOT / 'runtime/nvn/gx2/gx2_shaders.c').read_text()

assert 'read_gfx_snapshot_config();' in function(s[s.index('void gx2_replay_init(void) {'):], 'gx2_replay_init')
assert 'static bool s_force_guest_ubo_snapshot = true;' in s
assert 'if (!trigger && p_delta >= 8u && d_delta >= 16u)' in s
# Dead state-7 / s_nc_ubo_cand bloat & removed SMALL_UBO_DEDUP hashing must stay deleted
assert 's_nc_ubo_cand' not in s
assert 'StaticNcUboCand' not in s
assert 'SMALL_UBO_DEDUP_SETS' not in s
# R1 / Wave Q1+Q4: Mid-frame flush pacing (first-flush 64 draws, 12p/20d, 8p/16d+4ms, 256 draws, max 3/f) + Cemu 256 KiB coalescing + Pass-RT cache
assert 's_st.mid_flush_count >= 3u' in s
assert '(p_delta >= 12u && d_delta >= 20u)' in s
assert 'dirty_bytes >= (256u << 10)' in s
assert '#define PASS_RT_CACHE_CAP 64u' in s
# Wave Q6: Persistent Static-UBO MEM2 cache + 4K occupancy bitmap + deferred per-draw sync
assert '#define STATIC_UBO_SETS       256u' in s
assert 'static uint32_t s_ring_ubo_occ_4k[ZC_PAGE_WORDS];' in s
# R2: Fused color+depth clear + in_clear_pipeline + DIRTY_FF_POLY preserved
assert 'try_fast_tri_clear_color_depth' in s
assert 's_st.in_clear_pipeline' in s
assert 's_st.pending_clr_db' in s
# R3a: g_nvn_has_no_access_pool weak default in gx2_replay.c, strong in objects.c
assert '__attribute__((weak)) volatile uint32_t g_nvn_has_no_access_pool = 0u;' in s
assert 'volatile uint32_t g_nvn_has_no_access_pool = 0u;' in obj_s
# R3b / Wave Q6: L1 coarse 64 KiB bitmap + 2-way x 1,024 sets + 1-bit per-set LRU (ZERO 40B MRU moves)
assert 'static uint32_t s_ubo_coh_64k_pages[UBO_COH_64K_WORDS];' in s
assert '#define RING_UBO_SETS       1024u' in s
assert '#define RING_UBO_WAYS       2u' in s
assert 'static uint32_t          s_ring_ubo_lru[RING_UBO_SETS >> 5];' in s
# R3c: Unused dirty-slot leak fixed in execute_draw
assert '((s_st.dirty_ubo_mask[0] & sp->used_ubo_mask[0]) |' in s
# R3d: PPC lfd/stfd loop guarded by g_gx2_is_real_wiiu
assert 'if (__builtin_expect(g_gx2_is_real_wiiu &&' in s
# R4: 1-byte Gx2TexBackend::fast_flags + sync helper
assert 'fast_flags;' in hdr_s
assert 'gx2_tex_sync_fast_flags' in hdr_s
assert 'uint8_t ff = tb->fast_flags;' in s
# R5: Exposed shader LRU clock for inline tag-hit + relaxed attr flush atomics
assert 'g_gx2_shader_lru_clock = 0;' in shd_s
assert 'extern uint32_t  g_gx2_shader_lru_clock;' in hdr_s
assert '++g_gx2_shader_lru_clock;' in s
# D2: s_sub_cpu_gates_worldao strictly narrowed to 386x386 WorldAoMap
assert 'c0->width == 386u && c0->height == 386u' in s

code = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#define GX2_PROF 0
#define GX2_PROF_SUBDRAW 0
#define GX2_UNIFORM_BLOCK_ALIGNMENT 256u
#define GX2_INVALIDATE_MODE_UNIFORM_BLOCK 2u
#define RING_UBO_SETS 1024u
#define RING_UBO_WAYS 2u
#define COH_PAGE_SHIFT 12u
#define COH_FLUSH_SHIFT 16u
#define COH_MAX_PAGES 256u
#define COH_ENT_PACK(st,fr) (((uint32_t)(st)<<29)|((uint32_t)(fr)&0x1FFFFFFFu))
#define COH_ENT_STATE(e) ((e)>>29)
#define COH_ENT_FRAME(e) ((e)&0x1FFFFFFFu)
typedef struct { uint64_t address; uint64_t size; } NvnBufRange;
// 1 MiB guest arena (16 x 64 KiB pages = 256 x 4 KiB pages) + 64 KiB ring backing
static _Alignas(256) uint8_t guest[1048576], ring_buf[65536];
static uint32_t ring_pos = 0u;
static uint8_t *g_guest_arena = guest;
static size_t   g_guest_arena_size = sizeof guest;
static volatile uint32_t g_nvn_has_no_access_pool = 0u;
#define GUEST_LO 0x10000000ull
#define GX2_DIRTY_PAGES 16u
static uint32_t g_gx2_page_dirty_gen[GX2_DIRTY_PAGES]       = {1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u,1u};
static uint32_t g_gx2_noncoh_ubo_clean_gen[GX2_DIRTY_PAGES] = {0u};
static volatile uint32_t g_gx2_pool_change_gen = 1u;
static uint32_t s_last_pool_change_gen = 1u;
static uint32_t s_coh_zc_entry[COH_MAX_PAGES], s_coh_zc_flushed_slab[8], s_zc_ubo_pages[4];
static uint32_t s_coh_sub_gen = 1u, s_ring_cache_gen = 1u, s_local_noncoh_bump_gen = 1u;
static uint32_t s_last_sub_global_dgen = 0u;
static uint16_t s_cur_mut_gen = 1u;
static inline uint64_t le_ld64(const void *p) {
    uint64_t v;
    memcpy(&v, p, sizeof v);
    return v;
}
static inline void ring_ubo_occ_mark_range(uint32_t p0, uint32_t p1) { (void)p0; (void)p1; }
static bool     s_force_guest_ubo_snapshot, coherent;
static int      mock_pool_flags = 0x24; // CPU_CACHED | GPU_CACHED
static bool     bump_dgen_on_flush = false;
static unsigned zc_queries, copies, dirty_gen_queries, ring_miss_calls, gx2_set_calls, cold_no_access_calls, mid_flushes, staged_flushes;
static uint64_t mock_now_ns = 1000000ull;
static const void *bound;
static struct {
    uint64_t frame_count;
    uint32_t frame_draws;
    uint32_t frame_passes;
    uint64_t t_first_flush_ns;
    uint32_t frame_flushes;
    uint64_t total_flushes;
} g_gx2;
static struct {
    void *zero_ubo;
    uint32_t mid_flush_count;
    uint32_t mid_flush_last_draws;
    uint32_t mid_flush_last_passes;
    uint64_t mid_flush_last_ns;
    struct {
        const void *ptr;
        uint32_t    size;
        const uint8_t *guest_src;
        uint64_t    guest_sz;
        uint32_t    guest_dgen;
        bool        guest_coh;
    } last_ubo[2][16];
    uint16_t last_ubo_live_mask[2];
    uint16_t last_ubo_noncoh_mask[2];
} s_st;
static uint64_t wiiu_time_ns(void) { return mock_now_ns; }
static void gx2_replay_flush_staged_cpu_to_gpu(void) { staged_flushes++; }
static void GX2Flush(void) { mid_flushes++; }
static const void *g_cptr(uint64_t a) { return guest + (a - GUEST_LO); }
static uint64_t g_to_guest(const void *p) { return GUEST_LO + (const uint8_t *)p - guest; }
static bool coh_page_range(uint64_t a, uint64_t n, uint32_t *p0, uint32_t *p1) {
    if (!n || a < GUEST_LO || a >= GUEST_LO + sizeof guest) return false;
    uint32_t a0 = (uint32_t)((a - GUEST_LO) >> COH_PAGE_SHIFT);
    uint32_t a1 = (uint32_t)(((a + n - 1ull) - GUEST_LO) >> COH_PAGE_SHIFT);
    if (a1 >= COH_MAX_PAGES) a1 = COH_MAX_PAGES - 1u;
    *p0 = a0; *p1 = a1; return true;
}
static uint32_t coh_cur_frame(void) {
    uint32_t f = (uint32_t)((g_gx2.frame_count + 1ull) & 0x1FFFFFFFu);
    return f ? f : 1u;
}
static bool gx2_guest_range_is_coherent(uint64_t a, uint64_t n) { (void)a; (void)n; zc_queries++; return coherent; }
static uint32_t gx2_guest_dirty_gen_at(uint64_t a, uint64_t n, bool *c) {
    (void)n; dirty_gen_queries++;
    if (c) *c = coherent;
    uint32_t gp = (uint32_t)((a - GUEST_LO) >> 16);
    return (gp < GX2_DIRTY_PAGES) ? g_gx2_page_dirty_gen[gp] : 1u;
}
static int nvn_pool_flags_at(uint64_t a) { (void)a; return mock_pool_flags; }
static bool coh_zc_try_bind(uint64_t a, uint32_t n, bool f) { (void)a; (void)n; (void)f; zc_queries++; return true; }
static void gx2_flush_guest_buffer_noncoh(uint64_t a, uint32_t n) {
    (void)n; zc_queries++;
    uint32_t gp = (uint32_t)((a - GUEST_LO) >> 16);
    if (bump_dgen_on_flush && gp < GX2_DIRTY_PAGES) {
        g_gx2_page_dirty_gen[gp]++;
    } else if (gp < GX2_DIRTY_PAGES) {
        g_gx2_noncoh_ubo_clean_gen[gp] = g_gx2_page_dirty_gen[gp];
    }
}
static void zc_pages_set(uint32_t *p, uint64_t a, uint32_t n) { (void)p; (void)a; (void)n; }
static uint8_t *ubo_ring_alloc(uint32_t n, uint32_t a) {
    if (a < 256u) a = 256u;
    uint32_t pos = (ring_pos + (a - 1u)) & ~(a - 1u);
    if (pos + n > sizeof ring_buf) pos = 0u;
    ring_pos = pos + n;
    copies++;
    return ring_buf + pos;
}
static void ubo_ring_mark_dirty(uint8_t *p, uint32_t n, unsigned m) { (void)p; (void)n; (void)m; }
static void coh_zc_mark_banned_page(uint32_t p) { s_coh_zc_entry[p] = COH_ENT_PACK(3u, 0u); }
static void coh_zc_mark_coh_banned_page(uint32_t p) { s_coh_zc_entry[p] = COH_ENT_PACK(3u, 1u); }
static void GX2SetVertexUniformBlock(uint32_t sl, uint32_t sz, void *p) { (void)sl; (void)sz; bound = p; gx2_set_calls++; }
static void GX2SetPixelUniformBlock(uint32_t sl, uint32_t sz, void *p)  { (void)sl; (void)sz; bound = p; gx2_set_calls++; }
static void set_stage_ubo_dedup(int st, uint32_t sl, uint32_t n, const void *p) {
    bound = p;
    s_st.last_ubo[st][sl].ptr       = p;
    s_st.last_ubo[st][sl].size      = n;
    s_st.last_ubo[st][sl].guest_src = NULL;
    s_st.last_ubo[st][sl].guest_sz  = 0;
    s_st.last_ubo_live_mask[st]    &= (uint16_t)~(1u << sl);
    s_st.last_ubo_noncoh_mask[st]  &= (uint16_t)~(1u << sl);
}
static bool mut_gen_pages_clean(uint32_t a, uint32_t b, uint16_t g) { (void)a; (void)b; (void)g; return true; }
'''

a = s.index('#define RING_UBO_SZ_MASK')
b = s.index('} RingUboCacheCold;', a) + len('} RingUboCacheCold;')
code += s[a:b] + '''
static RingUboCacheEntry s_ring_ubo_cache[RING_UBO_SETS * RING_UBO_WAYS];
static RingUboCacheCold  s_ring_ubo_cold[RING_UBO_SETS * RING_UBO_WAYS];
static uint32_t          s_ring_ubo_lru[RING_UBO_SETS >> 5];
'''
code += function(s, 'ring_ubo_lru_mark_mru') + '\n'
code += function(s, 'ring_ubo_lru_victim') + '\n'
na = s.index('#define NC_UBO_CACHE_SETS')
nb = s.index('static inline void coh_zc_mark_banned_page', na)
code += s[na:nb] + '\n'
sa = s.index('#define STATIC_UBO_SETS')
sb = s.index('static __attribute__((noinline)) bool coh_zc_try_bind(', sa)
code += s[sa:sb] + '\n'
code += function(s, 'ubo_copy_to_ring') + '\n'
for name, marker in [
    ('stage_ubo_into_ring_entry',       'static inline uint8_t *stage_ubo_into_ring_entry('),
    ('ring_ubo_cache_lookup',           'static inline RingUboCacheEntry *ring_ubo_cache_lookup('),
    ('bind_raw_ubo_block',              'static __attribute__((noinline)) void bind_raw_ubo_block('),
    ('stage_and_bind_ring_ubo_miss',    'static __attribute__((noinline)) void stage_and_bind_ring_ubo_miss('),
    ('try_bind_cpu_no_access_ubo_cold', 'static __attribute__((noinline)) bool try_bind_cpu_no_access_ubo_cold('),
    ('try_bind_cpu_no_access_ubo',      'static inline bool try_bind_cpu_no_access_ubo('),
    ('bind_ubo_block_fast',             'static inline void bind_ubo_block_fast('),
    ('maybe_emit_mid_frame_flush',      'static inline void maybe_emit_mid_frame_flush('),
]:
    fn_txt = function(s[s.index(marker):], name)
    if name == 'stage_and_bind_ring_ubo_miss':
        fn_txt = fn_txt.replace('{\n', '{\n    ring_miss_calls++;\n', 1)
    if name == 'try_bind_cpu_no_access_ubo_cold':
        fn_txt = fn_txt.replace('{\n', '{\n    cold_no_access_calls++;\n', 1)
    code += fn_txt + '\n'

code += r'''
static void reset_bind(void) {
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    s_st.last_ubo_live_mask[0]   = 0u;
    s_st.last_ubo_live_mask[1]   = 0u;
    s_st.last_ubo_noncoh_mask[0] = 0u;
    s_st.last_ubo_noncoh_mask[1] = 0u;
    memset(s_coh_zc_entry,      0, sizeof s_coh_zc_entry);
    memset(s_ubo_coh_64k_pages, 0, sizeof s_ubo_coh_64k_pages);
    memset(s_nc_ubo_cache,      0, sizeof s_nc_ubo_cache);
    memset(s_ring_ubo_cache,    0, sizeof s_ring_ubo_cache);
    memset(s_ring_ubo_cold,     0, sizeof s_ring_ubo_cold);
    memset(s_ring_ubo_lru,      0, sizeof s_ring_ubo_lru);
    static_ubo_invalidate_all(true);
    ring_pos = 0u;
    bound = NULL;
}

static bool ptr_in_ring(const void *p) {
    return (const uint8_t *)p >= ring_buf && (const uint8_t *)p < ring_buf + sizeof ring_buf;
}

int main(void) {
    for (unsigned i = 0; i < sizeof guest; i++) guest[i] = (uint8_t)(i * 37u + i / 31u);

    // 1. Existing bind_raw_ubo_block A/B snapshot invariant
    for (unsigned coh = 0; coh < 2; coh++) {
        coherent = (bool)coh; reset_bind(); s_force_guest_ubo_snapshot = false; copies = 0; zc_queries = 0;
        bind_raw_ubo_block(0, 0, guest, 512, 0);
        assert(bound == guest && zc_queries > 0 && copies == 0);
        reset_bind(); s_force_guest_ubo_snapshot = true; zc_queries = 0;
        unsigned before = copies;
        bind_raw_ubo_block(0, 0, guest, 512, 0);
        assert(ptr_in_ring(bound) && bound != guest && copies == before + 1 && zc_queries == 0);
        assert(memcmp(bound, guest, 512) == 0);
        const uint8_t *snap0 = (const uint8_t *)bound;
        guest[128] ^= 1; assert(snap0[128] != guest[128]);
        s_coh_sub_gen++;
        reset_bind(); bind_raw_ubo_block(0, 0, guest, 512, 0);
        assert(ptr_in_ring(bound) && memcmp(bound, guest, 512) == 0 && zc_queries == 0);
        copies = 0;
    }

    // 2. R3a: When g_nvn_has_no_access_pool == 0u, skip try_bind_cpu_no_access_ubo completely!
    // (1st miss on an unknown non-coherent 64K page queries dirty_gen ONCE for static-UBO candidate check)
    reset_bind();
    g_nvn_has_no_access_pool = 0u;
    s_force_guest_ubo_snapshot = true;
    coherent = false;
    mock_pool_flags = 0x21;
    copies = 0; zc_queries = 0; cold_no_access_calls = 0; dirty_gen_queries = 0;
    NvnBufRange br = { .address = GUEST_LO, .size = 512u };
    bind_ubo_block_fast(0, 0, br, 0);
    assert(ptr_in_ring(bound) && copies == 1u && cold_no_access_calls == 0u && dirty_gen_queries == 1u);

    // 3. When g_nvn_has_no_access_pool == 1u, GPU-only CPU_NO_ACCESS (0x21, !is_coh): immediate state-6 zero-copy + ban on dirty-gen bump!
    reset_bind();
    g_nvn_has_no_access_pool = 1u;
    s_force_guest_ubo_snapshot = true;
    coherent = false;
    mock_pool_flags = 0x21; // CPU_NO_ACCESS | GPU_CACHED
    g_gx2_page_dirty_gen[0] = 5u;
    g_gx2_noncoh_ubo_clean_gen[0] = 0u;
    bump_dgen_on_flush = false;
    copies = 0; zc_queries = 0; ring_miss_calls = 0;
    g_gx2.frame_count = 10;
    bind_ubo_block_fast(0, 0, br, 0);
    assert(bound == guest && copies == 0 && COH_ENT_STATE(s_coh_zc_entry[0]) == 6u);
    assert(s_st.last_ubo_live_mask[0] == 1u && s_st.last_ubo_noncoh_mask[0] == 1u);
    assert(!ubo_page_64k_is_known_coh(0u));
    // Repeat on another slot hits s_nc_ubo_cache zero-copy (0 extra flushes, 0 copies)
    unsigned prev_zc = zc_queries;
    bind_ubo_block_fast(1, 2, br, 0);
    assert(bound == guest && copies == 0 && zc_queries == prev_zc);
    // Dirty-gen mutation on promoted state-6 page -> immediate ban to state 3 + ring snapshot!
    g_gx2_page_dirty_gen[0]++;
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    s_st.last_ubo_live_mask[0] = s_st.last_ubo_noncoh_mask[0] = 0u;
    bind_ubo_block_fast(0, 0, br, 0);
    assert(ptr_in_ring(bound) && copies == 1 && COH_ENT_STATE(s_coh_zc_entry[0]) == 3u);

    // 4. Mid-frame dirty-gen bump during CPU_NO_ACCESS promotion flush -> banned immediately, NEVER binds ZC!
    reset_bind();
    g_nvn_has_no_access_pool = 1u;
    s_force_guest_ubo_snapshot = true; coherent = false; mock_pool_flags = 0x21;
    g_gx2_page_dirty_gen[0] = 9u; g_gx2_noncoh_ubo_clean_gen[0] = 0u;
    bump_dgen_on_flush = true; copies = 0;
    bind_ubo_block_fast(0, 0, br, 0);
    assert(ptr_in_ring(bound) && COH_ENT_STATE(s_coh_zc_entry[0]) == 3u && copies == 1);
    bump_dgen_on_flush = false;

    // 5. CPU_CACHED (0x24) NEVER promotes to zero-copy even if coherent==false & g_nvn_has_no_access_pool==1!
    // Wave Q6: After 2 consecutive unchanged frames, promotes into isolated Persistent Static-UBO MEM2 backing
    // (still bound != guest, 100% snapshot-isolated, 0 ring copies on frames 21..24, invalidates on dgen bump!).
    reset_bind();
    g_nvn_has_no_access_pool = 1u;
    s_force_guest_ubo_snapshot = true; coherent = false; mock_pool_flags = 0x24;
    copies = 0;
    const void *static_ptr = NULL;
    for (uint64_t f = 20; f <= 24; f++) {
        g_gx2.frame_count = f;
        s_ring_cache_gen++;
        memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
        s_st.last_ubo_live_mask[0] = s_st.last_ubo_noncoh_mask[0] = 0u;
        bind_ubo_block_fast(0, 0, br, 0);
        assert(bound != guest && COH_ENT_STATE(s_coh_zc_entry[0]) == 3u);
        if (f == 20) {
            assert(ptr_in_ring(bound));
        } else {
            assert(ptr_in_static_ubo_mem(bound));
            if (f == 21) static_ptr = bound;
            else         assert(bound == static_ptr);
        }
    }
    assert(copies == 1u); // Frame 20 staged once in ring; frames 21..24 hit persistent static MEM2!
    // Mutating guest bytes does NOT corrupt promoted static snapshot; dgen++ invalidates on next frame!
    guest[128] ^= 0x5Au;
    assert(((const uint8_t *)static_ptr)[128] != guest[128]);
    g_gx2_page_dirty_gen[0]++;
    g_gx2.frame_count = 25;
    s_ring_cache_gen++;
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    s_st.last_ubo_live_mask[0] = s_st.last_ubo_noncoh_mask[0] = 0u;
    bind_ubo_block_fast(0, 0, br, 0);
    assert(ptr_in_ring(bound) && copies == 2u && memcmp(bound, guest, 512) == 0);
    // Re-promote across frames 26..27, then verify static_ubo_invalidate_range + static_ubo_on_barrier!
    g_gx2.frame_count = 26; s_ring_cache_gen++;
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    s_st.last_ubo_live_mask[0] = s_st.last_ubo_noncoh_mask[0] = 0u;
    bind_ubo_block_fast(0, 0, br, 0);
    assert(ptr_in_static_ubo_mem(bound) && copies == 2u);
    static_ubo_invalidate_range(GUEST_LO + 64u, 32u);
    assert(s_static_ubo_live_cnt == 0u && s_st.last_ubo[0][0].ptr == NULL);
    static_ubo_on_barrier();
    guest[128] ^= 0x5Au;

    // 6. L1 coarse 64 KiB s_ubo_coh_64k_pages fast-reject + zero dgen queries on staging/straddlers!
    reset_bind();
    g_nvn_has_no_access_pool = 1u;
    s_force_guest_ubo_snapshot = true; coherent = true; mock_pool_flags = 0x22;
    copies = 0; dirty_gen_queries = 0; cold_no_access_calls = 0;
    bind_ubo_block_fast(0, 0, br, 0);
    assert(ptr_in_ring(bound) && s_coh_zc_entry[0] == COH_ENT_PACK(3u, 1u));
    assert(ubo_page_64k_is_known_coh(0u));
    assert(cold_no_access_calls == 1u && dirty_gen_queries == 1u);
    NvnBufRange br_p1    = { .address = GUEST_LO + 0x1000ull, .size = 512u };
    NvnBufRange br_strad = { .address = GUEST_LO + 0x2F00ull, .size = 512u }; // spans 4K pages 2..3
    bind_ubo_block_fast(0, 1, br_p1, 0);
    bind_ubo_block_fast(0, 2, br_strad, 0);
    assert(cold_no_access_calls == 1u);
    assert(dirty_gen_queries == 1u);
    assert(s_coh_zc_entry[1] == 0u && s_coh_zc_entry[2] == 0u && s_coh_zc_entry[3] == 0u);
    // Verify straddler p0/p1_delta are recorded accurately in s_ring_ubo_cold for mut_gen invalidation!
    uint32_t strad_set = (uint32_t)((((uintptr_t)g_cptr(br_strad.address) >> 8) ^
                                     ((uintptr_t)g_cptr(br_strad.address) >> 14)) & (RING_UBO_SETS - 1u));
    uint32_t strad_idx = strad_set * RING_UBO_WAYS;
    uint32_t found_w = (s_ring_ubo_cache[strad_idx].src == g_cptr(br_strad.address)) ? 0u : 1u;
    assert(s_ring_ubo_cache[strad_idx + found_w].src == g_cptr(br_strad.address));
    assert(s_ring_ubo_cold[strad_idx + found_w].p0 == 2u);
    assert(s_ring_ubo_cold[strad_idx + found_w].p1_delta == 1u);

    // 7. R3b: 2-way x 1,024 sets + 1-bit per-set LRU (ZERO 40B MRU moves + merged stage_and_bind_ring_ubo_miss!)
    reset_bind();
    g_nvn_has_no_access_pool = 0u;
    s_force_guest_ubo_snapshot = true; coherent = true; mock_pool_flags = 0x24;
    // Find THREE 256B-aligned guest addresses hashing to the EXACT same 1,024-set bucket!
    uint64_t addr_a = GUEST_LO;
    uint32_t set_a  = (uint32_t)((((uintptr_t)g_cptr(addr_a) >> 8) ^
                                  ((uintptr_t)g_cptr(addr_a) >> 14)) & (RING_UBO_SETS - 1u));
    uint64_t addr_b = 0ull, addr_c = 0ull;
    for (uint64_t a = GUEST_LO + 0x400ull; a + 256ull <= GUEST_LO + sizeof guest; a += 0x100ull) {
        uint32_t st = (uint32_t)((((uintptr_t)g_cptr(a) >> 8) ^
                                  ((uintptr_t)g_cptr(a) >> 14)) & (RING_UBO_SETS - 1u));
        if (st == set_a) {
            if (!addr_b) addr_b = a;
            else { addr_c = a; break; }
        }
    }
    assert(addr_b != 0ull && addr_c != 0ull);
    NvnBufRange bra = { .address = addr_a, .size = 256u };
    NvnBufRange brb = { .address = addr_b, .size = 256u };
    NvnBufRange brc = { .address = addr_c, .size = 256u };
    copies = 0; ring_miss_calls = 0;
    bind_ubo_block_fast(0, 0, bra, 0); // populates empty way (way 0 or 1), marks it MRU
    const void *dst_a = bound;
    uint32_t way_a = (s_ring_ubo_cache[set_a * 2u + 0u].src == g_cptr(addr_a)) ? 0u : 1u;
    assert(s_ring_ubo_cache[set_a * 2u + way_a].src == g_cptr(addr_a));
    assert(ring_ubo_lru_victim(set_a) == (way_a ^ 1u));
    bind_ubo_block_fast(0, 1, brb, 0); // populates the other way WITHOUT moving addr_a!
    const void *dst_b = bound;
    uint32_t way_b = way_a ^ 1u;
    assert(dst_a != dst_b && ring_miss_calls == 2u && copies == 2u);
    assert(s_ring_ubo_cache[set_a * 2u + way_a].src == g_cptr(addr_a)); // ZERO struct move!
    assert(s_ring_ubo_cache[set_a * 2u + way_b].src == g_cptr(addr_b));
    assert(ring_ubo_lru_victim(set_a) == way_a);
    // Re-bind addr_a on slot 2 -> MUST hit INLINE (0 miss calls, flips LRU so way_b becomes victim!)
    bind_ubo_block_fast(1, 2, bra, 0);
    assert(bound == dst_a && ring_miss_calls == 2u && copies == 2u);
    assert(ring_ubo_lru_victim(set_a) == way_b);
    // Insert addr_c -> MUST evict LRU victim way_b and KEEP MRU addr_a in way_a!
    bind_ubo_block_fast(1, 3, brc, 0);
    assert(ring_miss_calls == 3u && copies == 3u);
    assert(s_ring_ubo_cache[set_a * 2u + way_a].src == g_cptr(addr_a));
    assert(s_ring_ubo_cache[set_a * 2u + way_b].src == g_cptr(addr_c));
    // Re-bind addr_a -> STILL hits inline!
    bind_ubo_block_fast(0, 4, bra, 0);
    assert(bound == dst_a && ring_miss_calls == 3u && copies == 3u);

    // 8. R1 / Wave Q1+Q4: maybe_emit_mid_frame_flush pacing (first 64d, 12p/20d, 8p/16d+4ms, 256d, max 3/frame!)
    memset(&g_gx2, 0, sizeof g_gx2);
    s_st.mid_flush_count = 0u;
    s_st.mid_flush_last_draws = 0u;
    s_st.mid_flush_last_passes = 0u;
    s_st.mid_flush_last_ns = 0ull;
    mid_flushes = 0u; staged_flushes = 0u;
    mock_now_ns = 1000000ull;
    // Below thresholds: no flush
    g_gx2.frame_draws = 15u; g_gx2.frame_passes = 7u;
    maybe_emit_mid_frame_flush();
    assert(mid_flushes == 0u && s_st.mid_flush_count == 0u);
    // >= 12 passes but < 20 draws: no flush (avoids empty-pass storm!)
    g_gx2.frame_draws = 15u; g_gx2.frame_passes = 14u;
    maybe_emit_mid_frame_flush();
    assert(mid_flushes == 0u && s_st.mid_flush_count == 0u);
    // First-flush early kick at >= 64 draws: triggers flush #1!
    g_gx2.frame_draws = 64u; g_gx2.frame_passes = 4u;
    maybe_emit_mid_frame_flush();
    assert(mid_flushes == 1u && staged_flushes == 1u && s_st.mid_flush_count == 1u);
    // >= 12 passes AND >= 20 draws since flush #1: triggers flush #2!
    g_gx2.frame_draws = 64u + 20u; g_gx2.frame_passes = 4u + 12u;
    maybe_emit_mid_frame_flush();
    assert(mid_flushes == 2u && staged_flushes == 2u && s_st.mid_flush_count == 2u);
    // +256 draws since flush #2: triggers flush #3!
    g_gx2.frame_draws = 84u + 256u; g_gx2.frame_passes = 18u;
    maybe_emit_mid_frame_flush();
    assert(mid_flushes == 3u && staged_flushes == 3u && s_st.mid_flush_count == 3u);
    // Further +500 draws: capped at max 3 mid-frame flushes/frame!
    g_gx2.frame_draws = 1000u; g_gx2.frame_passes = 60u;
    maybe_emit_mid_frame_flush();
    assert(mid_flushes == 3u && s_st.mid_flush_count == 3u);

    puts("PASS: guest UBO snapshot + Wave I R1-R6 + R3a no-access skip + R3b 2-way 1-bit LRU + R1 flush pacing verified");
    return 0;
}
'''

with tempfile.TemporaryDirectory(prefix='acnh-snapshot-ubo-') as tmp:
    c = Path(tmp) / 'test.c'
    exe = Path(tmp) / 'test'
    c.write_text(code)
    subprocess.run(['cc', '-O2', '-std=c11', '-Wall', '-Wextra', '-Werror', str(c), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
