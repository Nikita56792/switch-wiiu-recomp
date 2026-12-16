#!/usr/bin/env python3
"""Compile production VBO/IBO cache code with GPU/allocation stubs; no game needed."""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function

ROOT = Path(__file__).resolve().parents[1]
s = (ROOT / 'runtime/nvn/gx2/gx2_replay.c').read_text()
raw_defs = s[s.index('#define RAW_LE_VBO_CACHE_MAX_BYTES'):s.index('typedef struct SwappedVboEntry')]
structs = s[s.index('typedef struct SwappedVboEntry'):s.index('// Hardware-fenced Zero-Copy Coherent UBO tracker')]
code = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#define GX2_ENDIAN_SWAP_8_IN_32 2
#define GX2_ENDIAN_SWAP_8_IN_16 1
#define GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER 1
#define GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER 1
#define GX2_VERTEX_BUFFER_ALIGNMENT 64
#define GX2_INDEX_BUFFER_ALIGNMENT 32
typedef uint64_t OSTime;
typedef struct { uint64_t address, size; } NvnBufRange;
typedef struct { unsigned off, nbytes; uint8_t swap; } SwapField;
typedef struct { unsigned num_fields, max_end; SwapField fields[16]; } StreamSwapInfo;
static struct {
    uint64_t frame_count;
    bool     initialized;
    uint64_t frame_end_id[8];
    OSTime   frame_end_ts[8];
} g_gx2;
static struct {
    struct { const void *ptr; } last_vbo[16];
    const void *last_ibo_ptr;
    uint64_t    last_ibo_addr;
    unsigned    dirty_vbo_mask, ubo_ring_half_cap;
} s_st;
static bool g_gx2_is_real_wiiu = false;
static OSTime s_mock_retired_ts = 0;
static OSTime GX2GetRetiredTimeStamp(void) { return s_mock_retired_ts; }
#define LOG(...) do { if (0) printf(__VA_ARGS__); } while (0)
#define GUEST_LO 0x10000000ull
#define GUEST_HI (GUEST_LO + 0x20000ull)
#define GX2_DIRTY_PAGES 2u
static uint32_t g_gx2_page_dirty_gen[GX2_DIRTY_PAGES] = { 1u, 1u };
static uint32_t s_coh_sub_gen=1, dirty_gen=1, hashes, allocations, dgen_calls, imm_frees, defer_frees;
static uint32_t fail_alloc_count = 0u;
static bool coherent=true;
static uint8_t guest[0x20000];
static uint32_t gx2_guest_dirty_gen_at(uint64_t a,uint64_t n,bool *c) {
    dgen_calls++; *c=coherent;
    if (n && a >= GUEST_LO && a < GUEST_HI && n <= (GUEST_HI - a)) {
        uint32_t p0 = (uint32_t)((a - GUEST_LO) >> 16);
        uint32_t p1 = (uint32_t)(((a + n - 1ull) - GUEST_LO) >> 16);
        uint32_t mg = 0u;
        for (uint32_t p = p0; p <= p1 && p < GX2_DIRTY_PAGES; p++) {
            if (g_gx2_page_dirty_gen[p] > mg) mg = g_gx2_page_dirty_gen[p];
        }
        return mg;
    }
    return dirty_gen;
}
static const void *g_cptr(uint64_t a) { return guest + ((a >= GUEST_LO) ? (a - GUEST_LO) : a); }
static void *wiiu_mem2_alloc(unsigned n,unsigned a) {
    (void)a;
    if (fail_alloc_count > 0u) { fail_alloc_count--; return NULL; }
    allocations++;
    return malloc(n?n:1);
}
static void wiiu_mem2_free(void *p) { imm_frees++; free(p); }
static void gx2_defer_free_mem2(void *p,OSTime t) {(void)t; defer_frees++; free(p);}
static OSTime GX2GetLastSubmittedTimeStamp(void) {return 0;}
static void GX2Invalidate(int m,void *p,unsigned n) {(void)m;(void)p;(void)n;}
static void *ubo_ring_alloc(unsigned n,unsigned a) {(void)n;(void)a;return NULL;}
static void ubo_ring_mark_dirty(const uint8_t *p,unsigned n,int m) {(void)p;(void)n;(void)m;}
static void gx2_flush_guest_buffer(uint64_t a,uint64_t n,int m) {(void)a;(void)n;(void)m;}
static uint32_t le_ld32(const void *p) {uint32_t x;memcpy(&x,p,4);return x;}
'''
code += raw_defs + structs
code += function(s, 'raw_le_vbo_cap_from_mem2') + '\n'
code += function(s, 'raw_le_vbo_effective_cap_bytes') + '\n'
code += s[s.index('typedef struct ReplayTrimReq {'):s.index('void gx2_replay_trim_mem2(')]
code += function(s, 'ubo_content_hash') + '\n'
code += function(s, 'ubo_quick_hash').replace('return ubo_content_hash', 'hashes++; return ubo_content_hash') + '\n'
names = ['swapped_buffer_submit_stamp', 'vbo_swap_fields', 'vbo_cache_bucket', 'vbo_cache_evict_slot',
         'vbo_cache_find_lru', 'vbo_cache_evict_to_cap', 'vbo_cache_alloc_mem2', 'resolve_swapped_vbo',
         'ibo_cache_evict_slot', 'ibo_cache_find_lru', 'resolve_swapped_u32_ibo',
         'raw_le_dyn_max_bytes', 'raw_le_dyn_is_banned', 'raw_le_dyn_ban',
         'try_hit_raw_le_vbo_l1_hw', 'try_hit_raw_le_vbo_hw', 'alloc_raw_le_vbo_hw']
code += '\n'.join(function(s, n) for n in names)
code += r'''
static void verify_lru_invariants(void) {
    uint32_t fwd = 0u, rev = 0u;
    int16_t prev = -1;
    for (int16_t cur = s_vbo_lru_head; cur >= 0; cur = s_vbo_cache[cur].lru_next) {
        assert(cur < (int16_t)VBO_CACHE_CAP);
        assert(s_vbo_cache[cur].used);
        assert(s_vbo_cache[cur].lru_prev == prev);
        if (prev >= 0) {
            assert(s_vbo_cache[prev].last_used_frame >= s_vbo_cache[cur].last_used_frame);
        }
        prev = cur;
        fwd++;
        assert(fwd <= VBO_CACHE_CAP);
    }
    assert(prev == s_vbo_lru_tail);
    for (int16_t cur = s_vbo_lru_tail; cur >= 0; cur = s_vbo_cache[cur].lru_prev) {
        rev++;
        assert(rev <= VBO_CACHE_CAP);
    }
    assert(fwd == s_vbo_used_count && rev == s_vbo_used_count);
    uint32_t free_cnt = 0u;
    for (int16_t cur = s_vbo_free_head; cur >= 0; cur = s_vbo_cache[cur].next) {
        assert(!s_vbo_cache[cur].used);
        free_cnt++;
        assert(free_cnt <= VBO_CACHE_CAP);
    }
    assert(s_vbo_used_count + free_cnt == s_vbo_hwm);
}

static void reset_vbo_state(void) {
    for (uint32_t i = 0u; i < VBO_CACHE_CAP; i++) {
        if (s_vbo_cache[i].used && s_vbo_cache[i].buf) free(s_vbo_cache[i].buf);
    }
    for (uint32_t i = 0u; i < IBO_CACHE_CAP; i++) {
        if (s_ibo_cache[i].used && s_ibo_cache[i].buf) free(s_ibo_cache[i].buf);
    }
    memset(s_vbo_cache, 0, sizeof s_vbo_cache);
    memset(s_ibo_cache, 0, sizeof s_ibo_cache);
    s_ibo_cache_bytes = 0u;
    s_ibo_lru_clock   = 0u;
    vbo_cache_reset_lists();
    vbo_l1_invalidate();
    raw_le_vbo_l1_invalidate();
    memset(s_raw_le_dyn, 0, sizeof s_raw_le_dyn);
    s_raw_le_dyn_rr = 0u;
    s_vbo_hits = s_vbo_misses = s_vbo_evicts = 0u;
    imm_frees = defer_frees = 0u;
    memset(&s_st, 0, sizeof s_st);
    g_gx2.frame_count = 0ull;
    g_gx2.initialized = false;
}

int main(void) {
    for(unsigned i=0;i<sizeof guest;i++) guest[i]=(uint8_t)(i*37+i/31);
    for(unsigned i=0;i<VBO_CACHE_HT_BUCKETS;i++) s_vbo_ht[i]=-1;
    StreamSwapInfo si={.num_fields=1,.max_end=4,.fields={{0,4,GX2_ENDIAN_SWAP_8_IN_32}}};
    NvnBufRange vb={0,1024}; unsigned size;
    const uint8_t *p=resolve_swapped_vbo(vb,&si,4,1,&size);
    assert(p && hashes==1); unsigned a=allocations;
    for(unsigned i=0;i<12;i++) assert(resolve_swapped_vbo(vb,&si,4,1,&size)==p);
    assert(hashes==1 && allocations==a);
    // Offset128 is outside the old 96-byte head/middle/tail fingerprint.
    uint8_t before=p[131]; guest[128]^=1; s_coh_sub_gen++;
    p=resolve_swapped_vbo(vb,&si,4,1,&size);
    assert(p[131]==(uint8_t)(before^1) && allocations==a+1);
    unsigned h=hashes; a=allocations; s_coh_sub_gen++;
    assert(resolve_swapped_vbo(vb,&si,4,1,&size)==p);
    assert(hashes==h+1 && allocations==a);
    guest[129]^=2; dirty_gen++;
    p=resolve_swapped_vbo(vb,&si,4,1,&size); assert(p[130]==guest[129]);
    puts("PASS: production VBO rejects interior writes on same-frame next submit; repeated draws hash once");
    uint32_t *ip=resolve_swapped_u32_ibo(2048,256); a=allocations; h=hashes;
    for(unsigned i=0;i<12;i++) assert(resolve_swapped_u32_ibo(2048,256)==ip);
    assert(hashes==h && allocations==a);
    uint32_t old=ip[32]; guest[2048+128]^=1; s_coh_sub_gen++;
    ip=resolve_swapped_u32_ibo(2048,256);
    assert(ip[32]==(old^1) && allocations==a+1);
    puts("PASS: production IBO rejects interior writes on same-frame next submit; repeated draws hash once");
    coherent=false; dirty_gen++;
    p=resolve_swapped_vbo(vb,&si,4,1,&size); ip=resolve_swapped_u32_ibo(2048,256);
    h=hashes; s_coh_sub_gen++;
    assert(resolve_swapped_vbo(vb,&si,4,1,&size)==p);
    assert(resolve_swapped_u32_ibo(2048,256)==ip); assert(hashes==h);
    guest[128]^=1; guest[2048+128]^=1; dirty_gen++;
    a=allocations; resolve_swapped_vbo(vb,&si,4,1,&size); resolve_swapped_u32_ibo(2048,256);
    assert(allocations==a+2 && hashes==h);
    puts("PASS: static noncoherent buffers retain dirty-generation fast path without content scans");
    // Verify single-page relaxed g_gx2_page_dirty_gen fast path: 0 gx2_guest_dirty_gen_at calls on hit!
    NvnBufRange gvb={GUEST_LO, 1024};
    coherent=false; g_gx2_page_dirty_gen[0]=10u;
    p=resolve_swapped_vbo(gvb,&si,4,1,&size);
    uint32_t dc=dgen_calls; a=allocations; h=hashes;
    for(unsigned i=0;i<12;i++) assert(resolve_swapped_vbo(gvb,&si,4,1,&size)==p);
    s_coh_sub_gen++;
    assert(resolve_swapped_vbo(gvb,&si,4,1,&size)==p);
    assert(dgen_calls==dc && allocations==a && hashes==h);
    guest[64]^=0x55; g_gx2_page_dirty_gen[0]++;
    p=resolve_swapped_vbo(gvb,&si,4,1,&size);
    assert(dgen_calls==dc+1 && allocations==a+1 && p[67]==guest[64]);
    // Verify multi-page straddling static non-coherent VBO (pages 0..1) hits with 0 external calls and invalidates on page 1 bump!
    NvnBufRange mvb={GUEST_LO + 0xF800u, 0x1000u};
    coherent=false; g_gx2_page_dirty_gen[0]=11u; g_gx2_page_dirty_gen[1]=12u;
    p=resolve_swapped_vbo(mvb,&si,4,1,&size);
    dc=dgen_calls; a=allocations; h=hashes;
    for(unsigned i=0;i<8;i++) assert(resolve_swapped_vbo(mvb,&si,4,1,&size)==p);
    assert(dgen_calls==dc && allocations==a && hashes==h);
    guest[0x10000 + 8]^=0x33; g_gx2_page_dirty_gen[1]=13u;
    p=resolve_swapped_vbo(mvb,&si,4,1,&size);
    assert(dgen_calls==dc+1 && allocations==a+1 && p[0x800 + 11]==guest[0x10000 + 8]);
    verify_lru_invariants();
    puts("PASS: single-page and multi-page relaxed dirty_gen fast paths hit with 0 external calls and invalidate on bump");

    // Wave W.3 + W.4 + W.5 + W.8 Test 1: Dynamic Real Wii U cap tiers, movie drain, and hard raw-free safety clamps
    // Wave W.8 E4 tiers: 5120 KiB @ H>=14.5M, 4608 KiB @ H>=13.5M, 4096 KiB @ H>=12.0M, 3584 KiB @ H>=11.0M.
    // Cold boundary checks (movie_draining=true resets s_prev_vbo_cap=0 before each boundary):
    assert(raw_le_vbo_cap_from_mem2(20u << 20,    0u,       true)  == RAW_LE_VBO_CACHE_MOVIE_BYTES);
    assert(raw_le_vbo_cap_from_mem2(10752u << 10, 4u << 20, false) == (5120u << 10)); // Cold boundary H=14.5M -> 5120 KiB
    assert(raw_le_vbo_cap_from_mem2(20u << 20,    0u,       true)  == RAW_LE_VBO_CACHE_MOVIE_BYTES);
    assert(raw_le_vbo_cap_from_mem2(9728u << 10,  4u << 20, false) == (4608u << 10)); // Cold boundary H=13.5M -> 4608 KiB
    assert(raw_le_vbo_cap_from_mem2(20u << 20,    0u,       true)  == RAW_LE_VBO_CACHE_MOVIE_BYTES);
    assert(raw_le_vbo_cap_from_mem2(9u << 20,     3u << 20, false) == (4096u << 10)); // Cold boundary H=12.0M -> 4096 KiB
    assert(raw_le_vbo_cap_from_mem2(20u << 20,    0u,       true)  == RAW_LE_VBO_CACHE_MOVIE_BYTES);
    assert(raw_le_vbo_cap_from_mem2(9114u << 10,  3u << 20, false) == (3584u << 10)); // Cold boundary H~11.9M (12186 KiB < 12.0M) -> 3584 KiB
    // Continuous stepped ladder + +/- 256 KiB hysteresis + raw-free safety clamps:
    assert(raw_le_vbo_cap_from_mem2(20u << 20,   0u,       true)  == RAW_LE_VBO_CACHE_MOVIE_BYTES);
    assert(raw_le_vbo_cap_from_mem2(14u << 20,   2u << 20, false) == (5u << 20));    // H=16.0M -> 5.0 MiB
    assert(raw_le_vbo_cap_from_mem2(10u << 20,   5u << 20, false) == (5u << 20));    // Invariant H=15.0M -> 5.0 MiB
    assert(raw_le_vbo_cap_from_mem2(10752u << 10, 4u << 20, false) == (5u << 20));   // Boundary H=14.5M -> 5.0 MiB (5120 KiB)
    assert(raw_le_vbo_cap_from_mem2(10u << 20,   4u << 20, false) == (4608u << 10)); // H=14.0M -> 4.5 MiB (4608 KiB)
    assert(raw_le_vbo_cap_from_mem2(9728u << 10, 4u << 20, false) == (4608u << 10)); // Invariant H=13.5M -> 4.5 MiB (4608 KiB)
    assert(raw_le_vbo_cap_from_mem2(9u << 20,    3u << 20, false) == (4u << 20));    // Seg 2 H=12.0M -> 4.0 MiB (4096 KiB)
    assert(raw_le_vbo_cap_from_mem2(9114u << 10, 3u << 20, false) == (4u << 20));    // Hysteresis holds 4.0 MiB at H=11.9M (within 256 KiB band)
    assert(raw_le_vbo_cap_from_mem2(8704u << 10, 2560u << 10, false) == (3584u << 10)); // H=11.0M -> 3.5 MiB
    assert(raw_le_vbo_cap_from_mem2(7680u << 10, 2560u << 10, false) == (3u << 20)); // Invariant H=10.0M -> 3.0 MiB
    assert(raw_le_vbo_cap_from_mem2(7u << 20,    2u << 20, false) == (2560u << 10)); // H=9.0M -> 2.5 MiB
    assert(raw_le_vbo_cap_from_mem2(6656u << 10, 2u << 20, false) == (2560u << 10)); // Invariant H=8.5M -> 2.5 MiB
    assert(raw_le_vbo_cap_from_mem2(7u << 20,    1u << 20, false) == (2u << 20));    // Wave W.7 smooth ladder: H=8.0M -> 2.0 MiB
    assert(raw_le_vbo_cap_from_mem2(6u << 20,    1u << 20, false) == (1536u << 10)); // H=7.0M -> 1.5 MiB
    assert(raw_le_vbo_cap_from_mem2(5u << 20,    1u << 20, false) == (1u << 20));    // H=6.0M -> 1.0 MiB
    assert(raw_le_vbo_cap_from_mem2(4608u << 10, 10u << 20, false) == (1536u << 10)); // Raw < 5120K clamp -> 1.5 MiB
    assert(raw_le_vbo_cap_from_mem2(3584u << 10, 11u << 20, false) == (1u << 20));    // Raw < 4096K clamp -> 1.0 MiB
    puts("PASS: Wave W.8 dynamic MEM2-pressure & movie-drain raw-LE VBO cap tiers + smooth hysteresis");

    // Wave W.3 Test 2: Surgical O(1) vbo_l1_evict_entry preserves unrelated L1 entries + defer-frees L1 resident
    reset_vbo_state();
    g_gx2.initialized = true;
    g_gx2.frame_count = 10ull;
    coherent = false;
    g_gx2_page_dirty_gen[0] = 20u;
    NvnBufRange vbA = {GUEST_LO + 0x100u, 1024u};
    NvnBufRange vbB = {GUEST_LO + 0x2000u, 1024u};
    const void *pA = resolve_swapped_vbo(vbA, &si, 4u, 0x111ull, &size);
    const void *pB = resolve_swapped_vbo(vbB, &si, 4u, 0x222ull, &size);
    assert(pA && pB && s_vbo_l1_active);
    uint16_t gen_before = s_vbo_l1_gen;
    uint32_t setA = vbo_l1_set(0x100u, 1024u, 4u, 0x111ull);
    uint32_t setB = vbo_l1_set(0x2000u, 1024u, 4u, 0x222ull);
    assert(setA != setB);
    // Advance 10 frames: even though idle >= 4, pA is in L1 so eviction MUST defer-free (not immediate-free)
    // and MUST clear only setA without bumping s_vbo_l1_gen or clearing setB!
    g_gx2.frame_count = 20ull;
    int slotA = vbo_cache_find_lru();
    assert(slotA >= 0 && s_vbo_cache[slotA].buf == pA);
    vbo_cache_evict_slot(slotA);
    assert(s_vbo_l1_gen == gen_before);
    assert(defer_frees == 1u && imm_frees == 0u);
    assert(s_vbo_l1[setA * VBO_L1_WAYS].buf == NULL && s_vbo_l1[setA * VBO_L1_WAYS + 1].buf == NULL);
    bool b_still_in_l1 = (s_vbo_l1[setB * VBO_L1_WAYS].buf == pB && s_vbo_l1[setB * VBO_L1_WAYS].gen == gen_before) ||
                         (s_vbo_l1[setB * VBO_L1_WAYS + 1].buf == pB && s_vbo_l1[setB * VBO_L1_WAYS + 1].gen == gen_before);
    assert(b_still_in_l1);
    verify_lru_invariants();
    puts("PASS: Wave W.3 surgical O(1) L1 eviction preserves sibling L1 sets and defer-frees L1-resident slots");

    // Wave W.3 + W.5.5 Test 3: Immediate free for cold GPU-retired non-L1 raw-LE entries vs
    // deferred free for L1-resident / bound / in-flight entries
    reset_vbo_state();
    g_gx2.initialized = true;
    g_gx2.frame_count = 100ull;
    g_gx2_page_dirty_gen[0] = 30u;
    uint32_t out_sz = 0u, out_dgen = 0u;
    bool out_coh = false, out_skip = false, out_hh = false;
    uint64_t out_h = 0ull;
    const void *r_l1 = alloc_raw_le_vbo_hw(GUEST_LO + 0x3000u, guest + 0x3000u, 4096u, 4096u, 30u, true, 0ull, false, &out_sz);
    assert(r_l1 != NULL);
    // r_l1 is cold (idle=5) and NOT bound, BUT still resident in s_raw_le_vbo_l1 -> MUST defer-free (W5.5 0 UAF)!
    g_gx2.frame_count = 105ull;
    int lru = vbo_cache_find_lru();
    assert(s_vbo_cache[lru].buf == r_l1);
    vbo_cache_evict_slot(lru);
    assert(imm_frees == 0u && defer_frees == 1u);
    defer_frees = 0u;

    g_gx2.frame_count = 100ull;
    const void *r0 = alloc_raw_le_vbo_hw(GUEST_LO + 0x0000u, guest, 4096u, 4096u, 30u, true, 0ull, false, &out_sz);
    const void *r1 = alloc_raw_le_vbo_hw(GUEST_LO + 0x1000u, guest + 0x1000u, 4096u, 4096u, 30u, true, 0ull, false, &out_sz);
    // Displace r0 & r1 from L1 (simulating normal >32 working set churn) before r2 arrives.
    raw_le_vbo_l1_invalidate();
    g_gx2.frame_count = 105ull;
    const void *r2 = alloc_raw_le_vbo_hw(GUEST_LO + 0x2000u, guest + 0x2000u, 4096u, 4096u, 30u, true, 0ull, false, &out_sz);
    assert(r0 && r1 && r2);
    // r0 is cold (idle=5), NOT in L1, and NOT bound -> immediate wiiu_mem2_free!
    lru = vbo_cache_find_lru();
    assert(s_vbo_cache[lru].buf == r0);
    vbo_cache_evict_slot(lru);
    assert(imm_frees == 1u && defer_frees == 0u);
    // r1 is cold (idle=5), NOT in L1, BUT currently bound in s_st.last_vbo[3] -> MUST defer-free and clear slot 3!
    s_st.last_vbo[3].ptr = r1;
    lru = vbo_cache_find_lru();
    assert(s_vbo_cache[lru].buf == r1);
    vbo_cache_evict_slot(lru);
    assert(imm_frees == 1u && defer_frees == 1u);
    assert(s_st.last_vbo[3].ptr == NULL && (s_st.dirty_vbo_mask & (1u << 3)) != 0u);
    // r2 is in-flight (idle=0) -> MUST defer-free!
    lru = vbo_cache_find_lru();
    assert(s_vbo_cache[lru].buf == r2);
    vbo_cache_evict_slot(lru);
    assert(imm_frees == 1u && defer_frees == 2u);
    verify_lru_invariants();
    puts("PASS: Wave W.3+W.5.5 immediate free for retired non-L1 slots & deferred free for L1-resident/bound/in-flight slots");

    // Wave W.3 Test 4: 3.5 MiB raw-LE outdoor working set fits with 0 evictions + 85% cold low-water mark trim
    reset_vbo_state();
    g_gx2.initialized = true;
    g_gx2.frame_count = 200ull;
    s_st.ubo_ring_half_cap = 1024u << 10;
    g_gx2_page_dirty_gen[0] = 40u;
    g_gx2_page_dirty_gen[1] = 40u;
    // Populate 900 x 4 KiB = 3,600 KiB (~3.52 MiB, well above old 2 MiB cliff!)
    for (uint32_t i = 0u; i < 900u; i++) {
        uint64_t ga = GUEST_LO + (uint64_t)(i & 15u) * 4096u + (uint64_t)(i >> 4) * 64u;
        uint32_t csz = 3840u + (i & 3u) * 64u;
        const void *rp = alloc_raw_le_vbo_hw(ga, guest + (ga - GUEST_LO), csz, 4096u, 40u, true, 0ull, false, &out_sz);
        assert(rp != NULL);
    }
    assert(s_vbo_cache_bytes == 900u * 4096u);
    assert(s_vbo_evicts == 0u);
    // Steady-state next frame: all 900 hit with 0 misses and 0 evictions!
    g_gx2.frame_count = 201ull;
    s_coh_sub_gen++;
    for (uint32_t i = 0u; i < 900u; i++) {
        uint64_t ga = GUEST_LO + (uint64_t)(i & 15u) * 4096u + (uint64_t)(i >> 4) * 64u;
        uint32_t csz = 3840u + (i & 3u) * 64u;
        const void *rp = try_hit_raw_le_vbo_hw(ga, guest + (ga - GUEST_LO), csz, 4096u,
                                               &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh);
        assert(rp != NULL && out_coh);
    }
    assert(s_vbo_hits == 900u && s_vbo_evicts == 0u);
    verify_lru_invariants();
    // Advance 10 frames so those 900 entries are cold (idle=10), then add 400 hot 4 KiB entries (total > 5 MiB):
    // cap eviction triggers 85% low-water mark batch reclaim of cold entries!
    g_gx2.frame_count = 211ull;
    for (uint32_t i = 0u; i < 400u; i++) {
        uint64_t ga = GUEST_LO + 0x10000ull + (uint64_t)(i & 7u) * 4096u + (uint64_t)(i >> 3) * 64u;
        uint32_t csz = 3072u + (i & 7u) * 64u;
        const void *rp = alloc_raw_le_vbo_hw(ga, guest + (ga - GUEST_LO), csz, 4096u, 40u, false, 0ull, false, &out_sz);
        assert(rp != NULL);
    }
    assert(s_vbo_cache_bytes <= RAW_LE_VBO_CACHE_MAX_BYTES);
    assert(s_vbo_evicts > 0u && imm_frees > 0u);
    // All 400 hot entries (frame 211) must still be resident!
    for (uint32_t i = 0u; i < 400u; i++) {
        uint64_t ga = GUEST_LO + 0x10000ull + (uint64_t)(i & 7u) * 4096u + (uint64_t)(i >> 3) * 64u;
        uint32_t csz = 3072u + (i & 7u) * 64u;
        const void *rp = try_hit_raw_le_vbo_hw(ga, guest + (ga - GUEST_LO), csz, 4096u,
                                               &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh);
        assert(rp != NULL);
    }
    verify_lru_invariants();
    // Dynamic 24 KiB coherent mutation ban check (<= 32 KiB on 1 MiB ring)
    assert(raw_le_dyn_max_bytes() == 32768u);
    const void *dynp = alloc_raw_le_vbo_hw(GUEST_LO + 0x4000u, guest + 0x4000u, 24576u, 24576u, 40u, true, 0ull, false, &out_sz);
    assert(dynp != NULL);
    g_gx2.frame_count = 212ull;
    s_coh_sub_gen++;
    guest[0x4000u + 123u] ^= 0xAAu;
    const void *dynh = try_hit_raw_le_vbo_hw(GUEST_LO + 0x4000u, guest + 0x4000u, 24576u, 24576u,
                                             &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh);
    assert(dynh == NULL && out_skip && raw_le_dyn_is_banned(GUEST_LO + 0x4000u, 24576u));
    assert(alloc_raw_le_vbo_hw(GUEST_LO + 0x4000u, guest + 0x4000u, 24576u, 24576u, 40u, true, 0ull, false, &out_sz) == NULL);
    verify_lru_invariants();
    puts("PASS: Wave W.3 3.5 MiB raw-LE working set (0 evicts), 85% cold LWM trim, & 32 KiB dyn ban");

    // Wave W.3 Test 5: 2048-slot saturation + O(1) free-list recycling
    reset_vbo_state();
    g_gx2.initialized = true;
    g_gx2.frame_count = 300ull;
    g_gx2_page_dirty_gen[0] = 50u;
    for (uint32_t i = 0u; i < VBO_CACHE_CAP + 128u; i++) {
        uint64_t ga = GUEST_LO + (uint64_t)(i & 255u) * 256u + (uint64_t)(i >> 8) * 16u;
        uint32_t csz = 1088u + (i & 31u) * 4u;
        const void *rp = alloc_raw_le_vbo_hw(ga, guest + (ga - GUEST_LO), csz, 1280u, 50u, false, 0ull, false, &out_sz);
        assert(rp != NULL);
    }
    assert(s_vbo_used_count == VBO_CACHE_CAP && s_vbo_hwm == VBO_CACHE_CAP);
    verify_lru_invariants();
    reset_vbo_state();
    puts("PASS: Wave W.3 2048-slot saturation + O(1) freelist reuse invariants");

    // Wave W.3 Test 6: O(K) gx2_replay_trim_mem2_on_owner + OOM retry loop (immediate free of retired slots)
    reset_vbo_state();
    g_gx2.initialized = true;
    g_gx2_is_real_wiiu = true;
    g_gx2.frame_count = 500ull;
    g_gx2_page_dirty_gen[0] = 60u;
    // Insert 40 cold entries at frame 500 (40 * 4 KiB = 160 KiB)
    for (uint32_t i = 0u; i < 40u; i++) {
        uint64_t ga = GUEST_LO + (uint64_t)i * 1024u;
        assert(alloc_raw_le_vbo_hw(ga, guest + (ga - GUEST_LO), 2048u, 4096u, 60u, true, 0ull, false, &out_sz) != NULL);
    }
    // Insert 10 hot entries at frame 570 (10 * 4 KiB = 40 KiB) -> total 200 KiB
    g_gx2.frame_count = 570ull;
    for (uint32_t i = 40u; i < 50u; i++) {
        uint64_t ga = GUEST_LO + (uint64_t)i * 1024u;
        assert(alloc_raw_le_vbo_hw(ga, guest + (ga - GUEST_LO), 2048u, 4096u, 60u, true, 0ull, false, &out_sz) != NULL);
    }
    assert(s_vbo_cache_bytes == 50u * 4096u);
    // Trim down to 80 KiB with min_idle=60: evicts 30 cold (idle=70) entries — L1-displaced cold
    // entries immediately free via wiiu_mem2_free, while L1-resident entries safely defer-free (W5.5)!
    ReplayTrimReq treq = { 80u << 10, 60ull };
    gx2_replay_trim_mem2_on_owner(&treq);
    assert(s_vbo_cache_bytes == 80u << 10);
    assert(s_vbo_used_count == 20u && (imm_frees + defer_frees) == 30u && imm_frees > 0u && defer_frees > 0u);
    verify_lru_invariants();
    // Trim down to 0 with min_idle=60: evicts the remaining 10 cold entries and stops at the 10 hot entries (40 KiB)!
    ReplayTrimReq treq2 = { 0u, 60ull };
    gx2_replay_trim_mem2_on_owner(&treq2);
    assert(s_vbo_cache_bytes == 40u << 10 && s_vbo_used_count == 10u && (imm_frees + defer_frees) == 40u);
    verify_lru_invariants();
    // OOM retry loop: fail first 2 allocs with cold non-L1 entries -> evicts 2 retired entries immediately & succeeds on 3rd!
    raw_le_vbo_l1_invalidate();
    uint32_t imm_pre_oom = imm_frees, def_pre_oom = defer_frees;
    g_gx2.frame_count = 580ull;
    fail_alloc_count = 2u;
    assert(alloc_raw_le_vbo_hw(GUEST_LO + 0xF000u, guest + 0xF000u, 2048u, 4096u, 60u, true, 0ull, false, &out_sz) != NULL);
    assert(imm_frees == imm_pre_oom + 2u && defer_frees == def_pre_oom);
    verify_lru_invariants();
    reset_vbo_state();
    puts("PASS: Wave W.3+W.5.5 O(K) gx2_replay_trim_mem2_on_owner (L1 defer + non-L1 immediate) & OOM retry reclaim");

    // Wave W.4 Eng W4.13 Test 7: Raw-LE VBO 32-entry direct-mapped L1 hit cache
    // Tests: L1 hits (single-page & two-page), min_alloc_sz guard, cross-submit coherent
    // ubo_quick_hash() enforcement (unchanged + mutated), page dirty_gen invalidation,
    // surgical eviction & trim invalidation (0 UAF), O(1) gen invalidation, and LRU update!
    reset_vbo_state();
    g_gx2.initialized = true;
    g_gx2_is_real_wiiu = true;
    g_gx2.frame_count = 700ull;
    s_coh_sub_gen = 10u;
    g_gx2_page_dirty_gen[0] = 70u;
    g_gx2_page_dirty_gen[1] = 71u;

    // 7a. Coherent single-page alloc populates s_raw_le_vbo_l1; same-submit hits directly with 0 hashes!
    uint64_t ga_coh = GUEST_LO + 0x0400u;
    uint32_t sz_coh = 2048u;
    uint32_t h_before = hashes;
    const void *p_coh = alloc_raw_le_vbo_hw(ga_coh, guest + 0x0400u, sz_coh, 2112u, 70u, true, 0ull, false, &out_sz);
    assert(p_coh != NULL && hashes == h_before + 1u);
    uint32_t idx_coh = raw_le_vbo_l1_idx(ga_coh, sz_coh);
    assert(s_raw_le_vbo_l1[idx_coh].valid == 1u && s_raw_le_vbo_l1[idx_coh].buf == p_coh && s_raw_le_vbo_l1[idx_coh].is_coh == 1u);

    uint32_t hits_before = s_vbo_hits;
    h_before = hashes;
    for (uint32_t i = 0u; i < 8u; i++) {
        out_sz = 0u; out_dgen = 0u; out_coh = false;
        const void *lh = try_hit_raw_le_vbo_l1_hw(ga_coh, sz_coh, 2048u, &out_sz, &out_dgen, &out_coh);
        assert(lh == p_coh && out_sz == 2112u && out_dgen == 70u && out_coh);
    }
    assert(s_vbo_hits == hits_before + 8u && hashes == h_before);
    // min_alloc_sz > e->alloc_sz MUST miss L1!
    assert(try_hit_raw_le_vbo_l1_hw(ga_coh, sz_coh, 2176u, &out_sz, &out_dgen, &out_coh) == NULL);

    // 7b. Cross-submit coherent invalidation: bumping s_coh_sub_gen forces L1 miss -> try_hit_raw_le_vbo_hw -> ubo_quick_hash()!
    s_coh_sub_gen++;
    assert(try_hit_raw_le_vbo_l1_hw(ga_coh, sz_coh, 2048u, &out_sz, &out_dgen, &out_coh) == NULL);
    h_before = hashes;
    const void *hh = try_hit_raw_le_vbo_hw(ga_coh, guest + 0x0400u, sz_coh, 2048u,
                                           &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh);
    assert(hh == p_coh && hashes == h_before + 1u);
    // After cross-submit validation succeeds, L1 is repopulated with the new submit stamp and hits again!
    h_before = hashes;
    assert(try_hit_raw_le_vbo_l1_hw(ga_coh, sz_coh, 2048u, &out_sz, &out_dgen, &out_coh) == p_coh);
    assert(hashes == h_before);

    // Mutate coherent guest payload & advance submit: L1 MUST miss, slow path detects mutation & evicts + clears L1!
    guest[0x0400u + 512u] ^= 0x5Au;
    s_coh_sub_gen++;
    assert(try_hit_raw_le_vbo_l1_hw(ga_coh, sz_coh, 2048u, &out_sz, &out_dgen, &out_coh) == NULL);
    assert(try_hit_raw_le_vbo_hw(ga_coh, guest + 0x0400u, sz_coh, 2048u,
                                 &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh) == NULL);
    assert(s_raw_le_vbo_l1[idx_coh].valid == 0u && s_raw_le_vbo_l1[idx_coh].buf == NULL);
    // Even if stamp were unchanged, evicted L1 slot CANNOT return freed pointer (0 UAF)!
    assert(try_hit_raw_le_vbo_l1_hw(ga_coh, sz_coh, 2048u, &out_sz, &out_dgen, &out_coh) == NULL);

    // 7c. Non-coherent single-page L1 entry: survives cross-submit & cross-frame, updates LRU last_used_frame & moves to head!
    uint64_t ga_nc1 = GUEST_LO + 0x2000u;
    uint64_t ga_nc2 = GUEST_LO + 0x4000u;
    uint32_t sz_nc  = 2048u;
    assert(raw_le_vbo_l1_idx(ga_nc1, sz_nc) != raw_le_vbo_l1_idx(ga_nc2, sz_nc));
    g_gx2.frame_count = 701ull;
    const void *p_nc1 = alloc_raw_le_vbo_hw(ga_nc1, guest + 0x2000u, sz_nc, 2112u, 70u, false, 0ull, false, &out_sz);
    assert(p_nc1 != NULL);
    uint16_t slot_nc1 = s_raw_le_vbo_l1[raw_le_vbo_l1_idx(ga_nc1, sz_nc)].slot;
    g_gx2.frame_count = 702ull;
    const void *p_nc2 = alloc_raw_le_vbo_hw(ga_nc2, guest + 0x4000u, sz_nc, 2112u, 70u, false, 0ull, false, &out_sz);
    assert(p_nc2 != NULL);
    // Right now nc2 (frame 702) is MRU head, nc1 (frame 701) is LRU tail!
    assert(s_vbo_lru_tail == (int16_t)slot_nc1);
    assert(s_vbo_cache[slot_nc1].last_used_frame == 701ull);
    uint32_t old_tick = s_vbo_cache[slot_nc1].lru_tick;

    // Advance to frame 710 + next submit: non-coherent nc1 STILL hits in L1, updates last_used_frame=710,
    // bumps lru_tick, and moves slot_nc1 to MRU head!
    g_gx2.frame_count = 710ull;
    s_coh_sub_gen++;
    h_before = hashes;
    out_coh = true;
    const void *nc1_hit = try_hit_raw_le_vbo_l1_hw(ga_nc1, sz_nc, 2048u, &out_sz, &out_dgen, &out_coh);
    assert(nc1_hit == p_nc1 && !out_coh && out_dgen == 70u && hashes == h_before);
    assert(s_vbo_cache[slot_nc1].last_used_frame == 710ull);
    assert(s_vbo_cache[slot_nc1].lru_tick > old_tick);
    assert(s_vbo_lru_head == (int16_t)slot_nc1);
    verify_lru_invariants();

    // 7d. Surgical eviction via vbo_cache_evict_slot() clears ONLY the evicted L1 slot without bumping gen or hurting nc1!
    uint32_t l1_gen_before = s_raw_le_vbo_l1_gen;
    uint32_t idx_nc2 = raw_le_vbo_l1_idx(ga_nc2, sz_nc);
    int slot_nc2 = (int)s_raw_le_vbo_l1[idx_nc2].slot;
    assert(s_vbo_lru_tail == (int16_t)slot_nc2);
    vbo_cache_evict_slot(slot_nc2);
    assert(s_raw_le_vbo_l1_gen == l1_gen_before);
    assert(s_raw_le_vbo_l1[idx_nc2].valid == 0u && s_raw_le_vbo_l1[idx_nc2].buf == NULL);
    assert(try_hit_raw_le_vbo_l1_hw(ga_nc2, sz_nc, 2048u, &out_sz, &out_dgen, &out_coh) == NULL);
    // Sibling nc1 MUST still hit in L1!
    assert(try_hit_raw_le_vbo_l1_hw(ga_nc1, sz_nc, 2048u, &out_sz, &out_dgen, &out_coh) == p_nc1);

    // 7e. Page dirty_gen bump invalidates single-page L1 entry immediately!
    g_gx2_page_dirty_gen[0] = 75u;
    assert(try_hit_raw_le_vbo_l1_hw(ga_nc1, sz_nc, 2048u, &out_sz, &out_dgen, &out_coh) == NULL);
    assert(s_raw_le_vbo_l1[raw_le_vbo_l1_idx(ga_nc1, sz_nc)].valid == 0u);

    // 7f. Two-page straddling raw-LE VBO (pages 0..1) hits in L1 (exact dgen0/dgen1) and invalidates when page 1 bumps!
    g_gx2_page_dirty_gen[0] = 80u;
    g_gx2_page_dirty_gen[1] = 81u;
    uint64_t ga_2p = GUEST_LO + 0xF800u;
    uint32_t sz_2p = 4096u;
    const void *p_2p = alloc_raw_le_vbo_hw(ga_2p, guest + 0xF800u, sz_2p, 4096u, 81u, false, 0ull, false, &out_sz);
    assert(p_2p != NULL);
    uint32_t idx_2p = raw_le_vbo_l1_idx(ga_2p, sz_2p);
    assert(s_raw_le_vbo_l1[idx_2p].valid == 2u &&
           s_raw_le_vbo_l1[idx_2p].dgen0 == 80u &&
           s_raw_le_vbo_l1[idx_2p].dgen1 == 81u);
    assert(try_hit_raw_le_vbo_l1_hw(ga_2p, sz_2p, 4096u, &out_sz, &out_dgen, &out_coh) == p_2p && out_dgen == 161u);
    g_gx2_page_dirty_gen[1] = 82u;
    assert(try_hit_raw_le_vbo_l1_hw(ga_2p, sz_2p, 4096u, &out_sz, &out_dgen, &out_coh) == NULL);
    assert(s_raw_le_vbo_l1[idx_2p].valid == 0u);

    // 7f2. Wave W.5.5 P0 Regression: 2-page Raw-LE VBO where g0 = 50 and g1 = 3 -> 4 (max(50,4)==50)!
    // Both s_raw_le_vbo_l1 AND try_hit_raw_le_vbo_hw MUST MISS (never return stale GPU vertices!).
    reset_vbo_state();
    g_gx2.initialized = true;
    g_gx2_is_real_wiiu = true;
    g_gx2.frame_count = 715ull;
    g_gx2_page_dirty_gen[0] = 50u;
    g_gx2_page_dirty_gen[1] = 3u;
    const void *p_stale = alloc_raw_le_vbo_hw(ga_2p, guest + 0xF800u, sz_2p, 4096u, 50u, false, 0ull, false, &out_sz);
    assert(p_stale != NULL);
    assert(s_raw_le_vbo_l1[idx_2p].valid == 2u &&
           s_raw_le_vbo_l1[idx_2p].dgen0 == 50u &&
           s_raw_le_vbo_l1[idx_2p].dgen1 == 3u);
    assert(try_hit_raw_le_vbo_l1_hw(ga_2p, sz_2p, 4096u, &out_sz, &out_dgen, &out_coh) == p_stale && out_dgen == 53u);
    // Bump page 1 from 3 -> 4 while page 0 stays 50 (max is still 50!):
    guest[0x10000u + 16u] ^= 0xFFu;
    g_gx2_page_dirty_gen[1] = 4u;
    assert(try_hit_raw_le_vbo_l1_hw(ga_2p, sz_2p, 4096u, &out_sz, &out_dgen, &out_coh) == NULL);
    assert(s_raw_le_vbo_l1[idx_2p].valid == 0u && s_raw_le_vbo_l1[idx_2p].buf == NULL);
    assert(try_hit_raw_le_vbo_hw(ga_2p, guest + 0xF800u, sz_2p, 4096u,
                                 &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh) == NULL);
    // Re-insert at (50, 4), invalidate L1 so try_hit_raw_le_vbo_hw is probed directly, hit at (50,4),
    // then bump page 1 (4 -> 5) and verify try_hit_raw_le_vbo_hw misses directly too!
    const void *p_fresh = alloc_raw_le_vbo_hw(ga_2p, guest + 0xF800u, sz_2p, 4096u, 50u, false, 0ull, false, &out_sz);
    assert(p_fresh != NULL);
    raw_le_vbo_l1_invalidate();
    assert(try_hit_raw_le_vbo_hw(ga_2p, guest + 0xF800u, sz_2p, 4096u,
                                 &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh) == p_fresh && out_dgen == 54u);
    // Re-populated L1 must have exact (50, 4); bump page 1 (4 -> 5) -> both L1 & HW table miss!
    assert(s_raw_le_vbo_l1[idx_2p].dgen0 == 50u && s_raw_le_vbo_l1[idx_2p].dgen1 == 4u);
    g_gx2_page_dirty_gen[1] = 5u;
    assert(try_hit_raw_le_vbo_l1_hw(ga_2p, sz_2p, 4096u, &out_sz, &out_dgen, &out_coh) == NULL);
    assert(try_hit_raw_le_vbo_hw(ga_2p, guest + 0xF800u, sz_2p, 4096u,
                                 &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh) == NULL);
    // Symmetric case: g0 = 3 -> 4 while g1 = 50 -> both L1 & HW table miss!
    g_gx2_page_dirty_gen[0] = 3u;
    g_gx2_page_dirty_gen[1] = 50u;
    const void *p_sym = alloc_raw_le_vbo_hw(ga_2p, guest + 0xF800u, sz_2p, 4096u, 50u, false, 0ull, false, &out_sz);
    assert(p_sym != NULL && try_hit_raw_le_vbo_l1_hw(ga_2p, sz_2p, 4096u, &out_sz, &out_dgen, &out_coh) == p_sym && out_dgen == 53u);
    g_gx2_page_dirty_gen[0] = 4u;
    assert(try_hit_raw_le_vbo_l1_hw(ga_2p, sz_2p, 4096u, &out_sz, &out_dgen, &out_coh) == NULL);
    assert(try_hit_raw_le_vbo_hw(ga_2p, guest + 0xF800u, sz_2p, 4096u,
                                 &out_sz, &out_dgen, &out_coh, &out_skip, &out_h, &out_hh) == NULL);
    puts("PASS: Wave W.5.5 P0 2-page stale-VBO dgen regression (g0=50, g1=3->4 misses both L1 & HW table)");

    // 7g. gx2_replay_trim_mem2_on_owner() ALSO clears s_raw_le_vbo_l1 AND defer-frees L1-resident entry (0 UAF!) + O(1) raw_le_vbo_l1_invalidate()!
    g_gx2_page_dirty_gen[0] = 80u;
    g_gx2_page_dirty_gen[1] = 80u;
    g_gx2.frame_count = 720ull;
    uint64_t ga_trim = GUEST_LO + 0x6000u;
    const void *p_trim = alloc_raw_le_vbo_hw(ga_trim, guest + 0x6000u, 2048u, 4096u, 80u, false, 0ull, false, &out_sz);
    assert(p_trim != NULL);
    assert(try_hit_raw_le_vbo_l1_hw(ga_trim, 2048u, 4096u, &out_sz, &out_dgen, &out_coh) == p_trim);
    uint32_t imm_before_trim = imm_frees, def_before_trim = defer_frees;
    g_gx2.frame_count = 800ull;
    ReplayTrimReq treq_l1 = { 0u, 60ull };
    gx2_replay_trim_mem2_on_owner(&treq_l1);
    assert(s_vbo_used_count == 0u);
    assert(imm_frees == imm_before_trim && defer_frees == def_before_trim + 1u);
    assert(try_hit_raw_le_vbo_l1_hw(ga_trim, 2048u, 4096u, &out_sz, &out_dgen, &out_coh) == NULL);

    uint64_t ga_inv = GUEST_LO + 0x7000u;
    const void *p_inv = alloc_raw_le_vbo_hw(ga_inv, guest + 0x7000u, 2048u, 4096u, 80u, false, 0ull, false, &out_sz);
    assert(p_inv != NULL);
    assert(try_hit_raw_le_vbo_l1_hw(ga_inv, 2048u, 4096u, &out_sz, &out_dgen, &out_coh) == p_inv);
    uint32_t g_pre = s_raw_le_vbo_l1_gen;
    raw_le_vbo_l1_invalidate();
    assert(s_raw_le_vbo_l1_gen == g_pre + 1u);
    assert(try_hit_raw_le_vbo_l1_hw(ga_inv, 2048u, 4096u, &out_sz, &out_dgen, &out_coh) == NULL);
    verify_lru_invariants();
    reset_vbo_state();
    puts("PASS: Wave W.4 Eng W4.13 raw-LE VBO 32-entry direct-mapped L1 hit cache (coherency, dgen, eviction, LRU, 0 UAF)");
    return 0;
}
'''
# Wave W.5.5 structural invariant (reverts W4.3b < 64 KiB general-MEM2 drain):
# ALL VBO/IBO cache allocations (including < 64 KiB!) must try coalescing movie_slab TAIL first
# via vbo_cache_alloc_mem2() when !wiiu_mem2_movie_is_draining(), preserving >= 4 MiB general MEM2!
for _fn in ('alloc_raw_le_vbo_hw', 'resolve_raw_le_ibo_hw', 'resolve_swapped_vbo', 'resolve_swapped_u32_ibo'):
    _src = function(s, _fn)
    assert '>= (64u << 10)' not in _src, f'{_fn} must NOT route < 64 KiB VBO/IBO away from movie_slab'
    assert 'vbo_cache_alloc_mem2(' in _src, f'{_fn} must allocate through vbo_cache_alloc_mem2'
_alloc_helper_src = function(s, 'vbo_cache_alloc_mem2')
assert 'wiiu_mem2_movie_is_draining()' in _alloc_helper_src
assert 'wiiu_mem2_movie_alloc_strict(' in _alloc_helper_src
assert '(4u << 20)' in _alloc_helper_src

# Wave W.4 Eng W4.13 + Wave W.5.5 structural invariants: raw-LE VBO L1 cache wired ahead of
# try_hit_raw_le_vbo_hw, tracks exact (dgen0, dgen1), ORs eviction into in_l1 for defer-free,
# and invalidates at every eviction, trim, and clear/reset/shutdown site.
_bind_src = function(s, 'bind_vertex_buffers_slow')
assert _bind_src.index('try_hit_raw_le_vbo_l1_hw(') < _bind_src.index('try_hit_raw_le_vbo_hw(')
assert 'if (raw_le_vbo_l1_evict_entry(e, idx)) in_l1 = true;' in function(s, 'vbo_cache_evict_slot')
assert 'if (raw_le_vbo_l1_evict_entry(e, best)) in_l1 = true;' in function(s, 'gx2_replay_trim_mem2_on_owner')
assert 'raw_le_vbo_l1_invalidate();' in function(s, 'gx2_replay_reclaim_on_owner')
assert 's_raw_le_vbo_l1_gen' in function(s[s.index('void gx2_replay_init(void) {'):], 'gx2_replay_init')
assert 's_raw_le_vbo_l1_gen' in function(s[s.index('void gx2_replay_shutdown(void) {'):], 'gx2_replay_shutdown')

# Wave W.5.5 structural invariant: CMD_COPY_TEXTURE_TO_BUFFER wired to handle_copy_t2b()
_t2b_src = function(s, 'handle_copy_t2b')
for _tok in (
    'upd_ubo_flush_dirty();',
    'gx2_replay_end_active_pass();',
    'gx2_tex_flush_pending_uploads();',
    'gx2_replay_flush_staged_cpu_to_gpu();',
    'reset_pass_clear_tracking();',
    'r->x[3]',
    'zc_guard_cpu_mutation(',
    'gx2_tex_readback_linear_region(',
    'backend_pool_written(',
    'gx2_guest_mark_dirty(',
    'settled_clean_attr_invalidate();',
    'refresh_tex_mut_gen();',
):
    assert _tok in _t2b_src, f'handle_copy_t2b missing {_tok}'
assert 'case CMD_COPY_TEXTURE_TO_BUFFER:\n        handle_copy_t2b((const CmdRec *)p);\n        break;' in s

alloc_wiiu_test = r'''
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static bool   s_draining = false;
static bool   s_movie_ok = true;
static size_t s_total_free = 0, s_movie_free = 0;
static int    s_movie_calls = 0, s_gen_calls = 0;
static char   s_movie_buf[64], s_gen_buf[64];
static bool   wiiu_mem2_movie_is_draining(void) { return s_draining; }
static void  *wiiu_mem2_movie_alloc_strict(size_t sz, size_t al) { (void)sz; (void)al; s_movie_calls++; return s_movie_ok ? (void *)s_movie_buf : NULL; }
static void  *wiiu_mem2_alloc(size_t sz, size_t al) { (void)sz; (void)al; s_gen_calls++; return (void *)s_gen_buf; }
static size_t wiiu_mem2_free_bytes_uncached(void) { return s_total_free; }
static size_t wiiu_mem2_movie_free_bytes(void) { return s_movie_free; }
''' + _alloc_helper_src + r'''
int main(void) {
    // 1. Small (< 64 KiB) VBO hits movie_slab tail FIRST when not draining (0 general MEM2 calls!)
    s_draining = false; s_movie_ok = true; s_movie_calls = 0; s_gen_calls = 0;
    assert(vbo_cache_alloc_mem2(4096u, 64u, false) == (void *)s_movie_buf);
    assert(s_movie_calls == 1 && s_gen_calls == 0);

    // 2. movie_slab full + gen_free = 3 MiB (< 4 MiB + sz): optional cache refuses to drain general MEM2!
    s_movie_ok = false; s_total_free = 12u << 20; s_movie_free = 9u << 20; s_movie_calls = 0; s_gen_calls = 0;
    assert(vbo_cache_alloc_mem2(4096u, 64u, false) == NULL);
    assert(s_movie_calls == 1 && s_gen_calls == 0);
    // Mandatory last-resort temp draw fallback still succeeds!
    assert(vbo_cache_alloc_mem2(4096u, 64u, true) == (void *)s_gen_buf);
    assert(s_gen_calls == 1);

    // 3. movie_slab full + gen_free = 6 MiB (>= 4 MiB + sz): optional cache may spill into general MEM2!
    s_total_free = 10u << 20; s_movie_free = 4u << 20; s_gen_calls = 0;
    assert(vbo_cache_alloc_mem2(4096u, 64u, false) == (void *)s_gen_buf);
    assert(s_gen_calls == 1);

    // 4. Draining (Opening Movie): skips movie_slab completely, uses total_free as gen_free!
    s_draining = true; s_movie_ok = true; s_movie_calls = 0; s_gen_calls = 0;
    s_total_free = 5u << 20; s_movie_free = 15u << 20; // during DRAINING, total_free excludes movie_slab!
    assert(vbo_cache_alloc_mem2(4096u, 64u, false) == (void *)s_gen_buf);
    assert(s_movie_calls == 0 && s_gen_calls == 1);
    s_total_free = 3u << 20; s_gen_calls = 0;
    assert(vbo_cache_alloc_mem2(4096u, 64u, false) == NULL);
    assert(s_movie_calls == 0 && s_gen_calls == 0);
    puts("PASS: Wave W.5.5 vbo_cache_alloc_mem2 movie_slab-first + 4 MiB general-MEM2 guard + movie-drain");
    return 0;
}
'''

t2b_test = r'''
#include <assert.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define GUEST_LO 0x10000000ull
#define GUEST_HI (GUEST_LO + 0x100000ull)
static uint8_t s_guest[0x100000];
static void *g_ptr(uint64_t a) { return s_guest + (a - GUEST_LO); }
typedef struct { uint32_t bw, bh, bpb; } FormatInfo;
typedef struct { const FormatInfo *fmt; } TexLayout;
typedef struct { int dummy; } Gx2TexBackend;
typedef struct {
    uint32_t width, height, format;
    TexLayout layout;
    void *backend;
} NvnTexture;
typedef struct { uint32_t setmask, base_level, min_layer; } NvnTextureView;
typedef struct {
    NvnTexture *tex;
    uint8_t has_view;
    NvnTextureView view;
    int32_t region[6];
} NvnTexRefRec;
typedef struct {
    uint64_t x[6];
    uint8_t extra[sizeof(NvnTexRefRec)];
} CmdRec;
static struct {
    uint64_t copy_row_stride, copy_image_stride;
} s_st;
static bool s_sub_had_attr_mut = false;
static int c_upd, c_end_pass, c_flush_up, c_flush_staged, c_reset_clr, c_ensure_read;
static int c_zc_guard, c_readback, c_pool_wr, c_mark_dirty, c_settled_inv, c_tex_mut;
static uint32_t last_pitch, last_x, last_y, last_w, last_h, last_mip, last_slice;
static uint64_t last_zc_addr, last_zc_sz, last_pw_addr, last_pw_sz;
static uint8_t *last_dst_ptr;
static const FormatInfo s_rgba8 = { 1u, 1u, 4u };
static const FormatInfo *nvn_format_info(uint32_t fmt) { (void)fmt; return &s_rgba8; }
static void upd_ubo_flush_dirty(void) { c_upd++; }
static void gx2_replay_end_active_pass(void) { c_end_pass++; }
static void gx2_tex_flush_pending_uploads(void) { c_flush_up++; }
static void gx2_replay_flush_staged_cpu_to_gpu(void) { c_flush_staged++; }
static void reset_pass_clear_tracking(void) { c_reset_clr++; }
static void ensure_tex_gpu_readable(Gx2TexBackend *b) { (void)b; c_ensure_read++; }
static void zc_guard_cpu_mutation(uint64_t a, uint64_t sz) { c_zc_guard++; last_zc_addr = a; last_zc_sz = sz; }
static void gx2_tex_readback_linear_region(NvnTexture *src_tex, uint8_t *dst_bytes,
                                           uint32_t dst_row_pitch, uint32_t x, uint32_t y,
                                           uint32_t w, uint32_t h, uint32_t mip, uint32_t slice) {
    (void)src_tex;
    c_readback++;
    last_dst_ptr = dst_bytes;
    last_pitch   = dst_row_pitch;
    last_x = x; last_y = y; last_w = w; last_h = h; last_mip = mip; last_slice = slice;
    dst_bytes[0] = (uint8_t)(0xA0u + slice);
}
static void backend_pool_written(uint64_t a, uint64_t sz) { c_pool_wr++; last_pw_addr = a; last_pw_sz = sz; }
static void gx2_guest_mark_dirty(uint64_t a, uint64_t sz) { (void)a; (void)sz; c_mark_dirty++; }
static void settled_clean_attr_invalidate(void) { c_settled_inv++; }
static void refresh_tex_mut_gen(void) { c_tex_mut++; }
''' + _t2b_src + r'''
int main(void) {
    Gx2TexBackend be = { 1 };
    NvnTexture tex = { .width = 64u, .height = 32u, .format = 0u, .layout = { &s_rgba8 }, .backend = &be };
    CmdRec rec;
    memset(&rec, 0, sizeof rec);
    NvnTexRefRec tr;
    memset(&tr, 0, sizeof tr);
    tr.tex = &tex;
    tr.has_view = 1u;
    tr.view.setmask = 3u;
    tr.view.base_level = 1u; // mip 1 -> 32x16
    tr.view.min_layer = 2u;
    tr.region[0] = 4; tr.region[1] = 2; tr.region[2] = 1; // x=4, y=2, z=1 -> layer=3
    tr.region[3] = 16; tr.region[4] = 8; tr.region[5] = 2; // 16x8x2
    memcpy(rec.extra, &tr, sizeof tr);
    rec.x[3] = GUEST_LO + 0x1000ull; // c->x[4] dstBuffer -> r->x[3]
    s_st.copy_row_stride = 128u;
    s_st.copy_image_stride = 2048u;
    handle_copy_t2b(&rec);
    assert(c_upd == 1 && c_end_pass == 1 && c_flush_up == 1 && c_flush_staged == 1 && c_reset_clr == 1);
    assert(c_ensure_read == 1 && c_readback == 2 && c_zc_guard == 2 && c_pool_wr == 2 && c_mark_dirty == 2 && c_settled_inv == 2);
    assert(c_tex_mut == 1 && s_sub_had_attr_mut);
    assert(last_pitch == 128u && last_x == 4u && last_y == 2u && last_w == 16u && last_h == 8u && last_mip == 1u && last_slice == 4u);
    assert(last_zc_addr == GUEST_LO + 0x1000ull + 2048ull && last_zc_sz == 128ull * 8ull);
    assert(last_pw_addr == last_zc_addr && last_pw_sz == last_zc_sz);
    assert(s_guest[0x1000u] == 0xA3u && s_guest[0x1000u + 2048u] == 0xA4u);

    // Out-of-bounds dst_addr must not read back!
    rec.x[3] = GUEST_HI - 64ull;
    handle_copy_t2b(&rec);
    assert(c_readback == 2);
    puts("PASS: Wave W.5.5 handle_copy_t2b compiles cleanly and validates strides, multi-slice, & OOB guard");
    return 0;
}
'''

with tempfile.TemporaryDirectory(prefix='acnh-swapped-cache-') as tmp:
    c=Path(tmp)/'test.c'; exe=Path(tmp)/'test'; c.write_text(code)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(c),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
    c2=Path(tmp)/'test_wiiu_alloc.c'; exe2=Path(tmp)/'test_wiiu_alloc'; c2.write_text(alloc_wiiu_test)
    subprocess.run(['cc','-O2','-std=c11','-D__WIIU__','-Wall','-Wextra','-Werror',str(c2),'-o',str(exe2)],check=True)
    subprocess.run([str(exe2)],check=True)
    c3=Path(tmp)/'test_t2b.c'; exe3=Path(tmp)/'test_t2b'; c3.write_text(t2b_test)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(c3),'-o',str(exe3)],check=True)
    subprocess.run([str(exe3)],check=True)
