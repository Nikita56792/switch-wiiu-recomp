#!/usr/bin/env python3
"""Exercise the real command-graph submit/trim and FIFO publication code on the host.

No game data or GPU needed. Extracts the production functions into a small C harness;
retains their control flow while substituting only platform locks, counters and FIFO I/O.
"""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CMD = (ROOT / 'runtime/nvn/cmdbuf.c').read_text()
DEV = (ROOT / 'runtime/nvn/gx2/gx2_device.c').read_text()
HDR = (ROOT / 'runtime/nvn/nvn.h').read_text()


def between(text, start, end):
    return text[text.index(start):text.index(end, text.index(start))]


PRE = r'''
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#define LOG(...) do { if (0) printf(__VA_ARGS__); } while (0)
#define FATAL(...) do { fprintf(stderr, __VA_ARGS__); abort(); } while (0)
#define OVERFLOW_SLOTS 3
#define OVERFLOW_BUCKETS 1024u
#define OVERFLOW_TRIM_ARR_CAP 8192u
#define OVERFLOW_IDLE_CAP_BYTES (2u * 1024u * 1024u)
#define CMD_NOP 1000u
#define CMD_END 1u
#define CMD_JUMP 2u
#define CMD_CALL 3u
#define CMD_FENCE_SYNC 4u
#define CMD_DRAW_ARRAYS 5u
#define GX2_FIFO_CAP 64u
#define GX2_JOB_BATCH 1u
static uint32_t g_nvn_presents, g_nvn_frame_draws;
static uint64_t done_seq, submit_seq = 9;
static uint64_t backend_batch_submit_seq(void) { return __atomic_load_n(&submit_seq, __ATOMIC_ACQUIRE); }
static uint64_t backend_batch_done_seq(void) { return __atomic_load_n(&done_seq, __ATOMIC_ACQUIRE); }
static uint64_t observed_fences[16], observed_fence_seqs[16];
static int observed_fence_count;
static uint64_t observed_fence, observed_fence_seq;
static void nvn_sync_set_batch_seq(uint64_t guest, uint64_t seq) {
    observed_fence = guest;
    observed_fence_seq = seq;
    if (observed_fence_count < 16) {
        observed_fences[observed_fence_count] = guest;
        observed_fence_seqs[observed_fence_count] = seq;
        observed_fence_count++;
    }
}
static void ppc_atomic_add_u32(volatile uint32_t *p, uint32_t n) {
    __atomic_add_fetch(p, n, __ATOMIC_RELAXED);
}
static void wiiu_thread_yield(void) { sched_yield(); }
static int rpc_mtx_held = 0;
static int ovf_lock_checks = 0;
static bool use_real_ovf_mtx = false;
static pthread_mutex_t real_ovf_mtx = PTHREAD_MUTEX_INITIALIZER;
static bool overflow_lock_ready(void) { return true; }
static void overflow_lock(void) {
    if (use_real_ovf_mtx) {
        pthread_mutex_lock(&real_ovf_mtx);
    } else {
        // Prove g_gx2.rpc_mtx and s_overflow_lock are never held simultaneously!
        assert(rpc_mtx_held == 0);
    }
    __atomic_add_fetch(&ovf_lock_checks, 1, __ATOMIC_RELAXED);
}
static void overflow_unlock(void) {
    if (use_real_ovf_mtx) {
        pthread_mutex_unlock(&real_ovf_mtx);
    }
}
static int cmdbuf_arena_frees = 0;
static uint8_t s_fake_cmdbuf_arena[64 * 1024];
static size_t  s_fake_cmdbuf_pos = 0;
static void *fake_cmdbuf_alloc(size_t sz) {
    size_t aligned = (sz + 15u) & ~15u;
    assert(s_fake_cmdbuf_pos + aligned <= sizeof(s_fake_cmdbuf_arena));
    void *p = s_fake_cmdbuf_arena + s_fake_cmdbuf_pos;
    s_fake_cmdbuf_pos += aligned;
    memset(p, 0, sz);
    return p;
}
static bool wiiu_mem2_cmdbuf_owns(const void *p) {
    const uint8_t *b = (const uint8_t *)p;
    return b >= s_fake_cmdbuf_arena && b < s_fake_cmdbuf_arena + sizeof(s_fake_cmdbuf_arena);
}
static void wiiu_mem2_cmdbuf_free(void *p) {
    assert(wiiu_mem2_cmdbuf_owns(p));
    cmdbuf_arena_frees++;
}
static void wiiu_mem2_free_cache_invalidate(void) {}
typedef struct { uint32_t vused; int overflow_slot; uint8_t *start; bool recording; } FakeBase;
#define CBX_INLINE_CALLS  16u
#define CBX_INLINE_JUMPS   8u
#define CBX_INLINE_FENCES  8u
'''

TYPES = between(HDR, 'typedef struct CmdHdr {', 'static inline const uint8_t *cmd_payload_c')
TYPES += between(CMD, 'typedef struct OvfRef {', '// Private extended command buffer struct')
TYPES += between(CMD, 'typedef struct OvfMeta {', '#define OVERFLOW_BUCKETS')
TYPES += r'''
typedef struct NvnCmdBufEx {
    FakeBase base;
    uint32_t rec_draws;
    uint64_t active_origin;
    uint32_t active_synced_vused;
    uint32_t prev_vused;
    uint64_t start_origin;
    uint32_t start_slot;
    uint64_t pinned_start_origin;
    uint32_t pinned_start_slot;
    void    *tail_jump_rec;
    uint64_t tail_jump_origin;
    uint32_t rec_calls_n,  rec_calls_cap;
    uint32_t rec_jumps_n,  rec_jumps_cap;
    uint32_t rec_fences_n, rec_fences_cap;
    uint8_t  rec_meta_oom;
    uint64_t *rec_calls_ext;
    OvfRef   *rec_jumps_ext;
    uint64_t *rec_fences_ext;
    uint64_t  rec_calls_inline[CBX_INLINE_CALLS];
    OvfRef    rec_jumps_inline[CBX_INLINE_JUMPS];
    uint64_t  rec_fences_inline[CBX_INLINE_FENCES];
    struct NvnCmdBufEx *live_next;
} NvnCmdBufEx;
static Overflow *s_overflow_tab[OVERFLOW_BUCKETS], *s_trim_arr[OVERFLOW_TRIM_ARR_CAP];
static NvnCmdBufEx *s_live_cbs;
static uint32_t s_overflow_total_bytes, s_overflow_gen;
static uint64_t s_overflow_cur_frame, s_submit_stamp_gen;
static volatile uint32_t s_submit_readers = 0u, s_ovf_writer_active = 0u;
'''
FUNC = between(CMD, '// ---- C5: Lock-free submit reader-gate', 'static __attribute__((noinline)) void overflow_seg')
FUNC += between(CMD, 'static __attribute__((noinline)) void finalize_rec_meta_slow', 'static __attribute__((noinline)) void end_rec_slow')

FIFO_STUB = r'''
static struct {
    bool initialized, rpc_shutdown;
    void *owner_thread, *rpc_mtx, *rpc_done_cv;
    uint32_t fifo_tail;
    uint32_t batch_submit_hi_pre, batch_submit_lo, batch_submit_hi_post;
} g_gx2;
typedef struct { int kind; union { struct { uint64_t handles[32]; int count; uint64_t seq; } batch; } u; } Gx2FifoJob;
static Gx2FifoJob s_fifo[GX2_FIFO_CAP];
static uint64_t s_batch_submit_seq = 0ull;
static uint64_t s_batch_pub_seq = 0ull;
static bool s_batch_pub_inited = false;
static void *current_thread=(void *)2;
static void *OSGetCurrentThread(void) { return current_thread; }
static void wiiu_mutex_lock(void *p) { (void)p; rpc_mtx_held++; }
static void wiiu_mutex_unlock(void *p) { (void)p; assert(rpc_mtx_held > 0); rpc_mtx_held--; }
static void wiiu_cond_wait(void *cv, void *m) { (void)cv; (void)m; assert(0 && "unexpected wait in single-threaded test"); }
static void wiiu_cond_broadcast(void *cv) { (void)cv; }
static bool s_gfx_submit_serial;
static void backend_wait_batch_seq(uint64_t s) { (void)s; }
static void fifo_wait_space_locked(void) { assert(rpc_mtx_held == 1); }
static uint64_t seq64_load(const volatile uint32_t *a,const volatile uint32_t *b,const volatile uint32_t *c) {
    (void)a;(void)b;(void)c;return submit_seq;
}
static void seq64_store(volatile uint32_t *a,volatile uint32_t *b,volatile uint32_t *c,uint64_t s) {
    (void)a;(void)b;(void)c;submit_seq=s;
}
static volatile uint32_t g_gx2_replaying = 0u;
static uint32_t desc_ring_write_tail(void) { return 0u; }
static void gx2_drain_desc_ops_to(uint32_t t) { (void)t; }
static Overflow *watched_child;
static int publishes, direct_runs;
static void fifo_publish_tail_with_desc_locked(uint32_t desc_tail) {
    (void)desc_tail;
    assert(rpc_mtx_held == 1);
    assert(watched_child->slot_busy_seq[0] == submit_seq);
    publishes++;g_gx2.fifo_tail++;
}
static void gx2_replay_execute_batch_direct(const uint64_t *h,int n) {
    (void)h;(void)n;
    assert(watched_child->slot_busy_seq[0] >= submit_seq);
    direct_runs++;
}
'''
FIFO = between(DEV, 'void gx2_enqueue_batch(', '\nuint64_t backend_batch_submit_seq(')

TEST = r'''
static Overflow *node(uint64_t origin, size_t size) {
    Overflow *o=calloc(1,sizeof *o);o->origin=origin;o->pool_base=0x10000000ull;o->slot=1;
    o->n[0]=1;o->seg0[0]=calloc(1,size);o->sz0[0]=(uint32_t)size;
    o->ever_submitted=1;o->last_used_frame=1;s_overflow_total_bytes+=(uint32_t)size;
    unsigned bucket=(origin>>4)&(OVERFLOW_BUCKETS-1);o->next=s_overflow_tab[bucket];s_overflow_tab[bucket]=o;
    return o;
}
static CmdRec *record_full(uint8_t *p,uint32_t op,uint32_t extra) {
    CmdRec *r=(CmdRec *)p;memset(r,0,sizeof *r+extra);r->op=(uint16_t)op;r->hdr_sz=(uint8_t)sizeof(CmdRec);r->size=(uint32_t)(sizeof *r+extra);return r;
}
static CmdHdr *record_hdr(uint8_t *p,uint32_t op) {
    CmdHdr *h=(CmdHdr *)p;memset(h,0,sizeof *h);h->op=(uint16_t)op;h->hdr_sz=(uint8_t)sizeof(CmdHdr);h->size=(uint32_t)sizeof(CmdHdr);return h;
}
static CmdRec1 *record_rec1(uint8_t *p,uint32_t op,uint32_t extra) {
    CmdRec1 *r=(CmdRec1 *)p;memset(r,0,sizeof *r+extra);r->op=(uint16_t)op;r->hdr_sz=(uint8_t)sizeof(CmdRec1);r->size=(uint32_t)(sizeof *r+extra);return r;
}
static CmdRec *header(Overflow *o) {
    CmdRec *r=record_full(o->seg0[0],CMD_NOP,0);r->x[0]=o->origin;r->x[1]=0;return r;
}
static void poison_stream_after_header(CmdRec *hdr) {
    // Write a malformed record (size=0) immediately after CMD_NOP so any accidental
    // full-stream command scan would immediately FATAL!
    CmdHdr *bad = (CmdHdr *)((uint8_t *)hdr + sizeof(CmdRec));
    memset(bad, 0, sizeof *bad);
    bad->op = CMD_DRAW_ARRAYS;
    bad->hdr_sz = sizeof(CmdHdr);
    bad->size = 0u;
}
static void init_rec(NvnCmdBufEx *cbx, Overflow *o, CmdRec *hdr, uint32_t draws) {
    memset(cbx, 0, sizeof *cbx);
    cbx->base.start = (uint8_t *)hdr;
    cbx->base.recording = true;
    cbx->rec_draws = draws;
    cbx->start_origin = o->origin;
    cbx->start_slot = 0u;
}
static void cleanup_rec(NvnCmdBufEx *cbx) {
    free(cbx->rec_calls_ext);
    free(cbx->rec_jumps_ext);
    free(cbx->rec_fences_ext);
}
static bool saw_fence(uint64_t guest, uint64_t seq) {
    for (int i = 0; i < observed_fence_count; i++) {
        if (observed_fences[i] == guest && observed_fence_seqs[i] == seq) return true;
    }
    return false;
}
static void test_sidecar_nested_call_jump_o1(void) {
    // Build a deep nested CALL + cross-origin JUMP + multi-FENCE graph using the REAL
    // record-time sidecar helpers (both inline <=4 and external >4 arena modes).
    // Every list has a poison (size=0) CmdRec right after CMD_NOP so any fallback stream
    // walk would immediately abort, proving 100% O(1) sidecar traversal!
    Overflow *root_o = node(0x100000, 1024);
    Overflow *mid_o  = node(0x200000, 1024);
    Overflow *jump_o = node(0x300000, 5 * 1024 * 1024);
    Overflow *leaf_a = node(0x400000, 1024);
    Overflow *leaf_b = node(0x500000, 1024);
    Overflow *leaf_c = node(0x600000, 1024);
    Overflow *leaf_d = node(0x700000, 1024);
    Overflow *root_j = node(0x800000, 1024);

    CmdRec *rh = header(root_o), *mh = header(mid_o);
    CmdRec *la = header(leaf_a), *lb = header(leaf_b), *lc = header(leaf_c), *ld = header(leaf_d);
    poison_stream_after_header(rh);
    poison_stream_after_header(mh);
    poison_stream_after_header(la);
    poison_stream_after_header(lb);
    poison_stream_after_header(lc);
    poison_stream_after_header(ld);

    NvnCmdBufEx cbx;
    // Leaf lists: 0 CALL/JUMP/FENCE (inline fast exit), except leaf_d has 1 fence (inline)
    init_rec(&cbx, leaf_a, la, 10); finalize_rec_header(&cbx); cleanup_rec(&cbx);
    init_rec(&cbx, leaf_b, lb, 20); finalize_rec_header(&cbx); cleanup_rec(&cbx);
    init_rec(&cbx, leaf_c, lc, 30); finalize_rec_header(&cbx); cleanup_rec(&cbx);
    init_rec(&cbx, leaf_d, ld, 40);
    rec_note_fence(&cbx, 0xF00D1ull);
    finalize_rec_header(&cbx); cleanup_rec(&cbx);

    // Mid list (depth 1): inline mode (1 CALL -> leaf_d, 1 cross-origin JUMP -> jump_o, 1 FENCE)
    init_rec(&cbx, mid_o, mh, 50);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)ld);
    rec_note_jump(&cbx, jump_o->origin, 0u);
    rec_note_fence(&cbx, 0xF00D2ull);
    finalize_rec_header(&cbx); cleanup_rec(&cbx);

    // Root list (depth 0): EXTERNAL arena mode (>4 entries: 5 CALLs incl. DAG duplicate + 1 cross-origin JUMP + 1 FENCE)
    init_rec(&cbx, root_o, rh, 150);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)mh);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)la);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)lb);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)lc);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)mh); // repeated DAG call to mid_o
    rec_note_jump(&cbx, root_j->origin, 0u);
    rec_note_fence(&cbx, 0xF00D3ull);
    finalize_rec_header(&cbx); cleanup_rec(&cbx);

    // Verify tag modes
    uint32_t rtag = 0u, mtag = 0u, latag = 0u;
    memcpy(&rtag, &rh->f[1], 4u);
    memcpy(&mtag, &mh->f[1], 4u);
    memcpy(&latag, &la->f[1], 4u);
    assert((rtag & CMD_META_MAGIC_MASK) == CMD_META_EXT_MAGIC);
    assert((mtag & CMD_META_MAGIC_MASK) == CMD_META_INLINE_MAGIC);
    assert(latag == CMD_META_INLINE_MAGIC);

    // Submit via gx2_enqueue_batch on producer thread (asserts rpc_mtx_held == 0 during submit!)
    current_thread = (void *)2;
    g_nvn_presents = 200;
    done_seq = submit_seq;
    observed_fence_count = 0;
    watched_child = jump_o;
    int prev_publishes = publishes;
    int prev_ovf_checks = ovf_lock_checks;
    uint64_t root_h = (uint64_t)(uintptr_t)rh;
    gx2_enqueue_batch(&root_h, 1);
    assert(publishes == prev_publishes + 1);
    assert(ovf_lock_checks > prev_ovf_checks);
    assert(rpc_mtx_held == 0);
    uint64_t expected_seq = submit_seq;
    assert(root_o->slot_busy_seq[0] == expected_seq);
    assert(root_j->slot_busy_seq[0] == expected_seq);
    assert(mid_o->slot_busy_seq[0]  == expected_seq);
    assert(jump_o->slot_busy_seq[0] == expected_seq);
    assert(leaf_a->slot_busy_seq[0] == expected_seq);
    assert(leaf_b->slot_busy_seq[0] == expected_seq);
    assert(leaf_c->slot_busy_seq[0] == expected_seq);
    assert(leaf_d->slot_busy_seq[0] == expected_seq);
    assert(saw_fence(0xF00D1ull, expected_seq));
    assert(saw_fence(0xF00D2ull, expected_seq));
    assert(saw_fence(0xF00D3ull, expected_seq));

    // Trim while in-flight must retain every node in the nested CALL+JUMP chain
    nvn_cmdbuf_trim_overflow(done_seq, 200);
    assert(root_o->seg0[0] && mid_o->seg0[0] && jump_o->seg0[0] && leaf_d->seg0[0]);
    assert(root_o->ext != NULL && leaf_a->ext == NULL && mid_o->ext == NULL);
    printf("PASS: O(1) inline+external sidecar stamps nested CALL+JUMP+FENCE without scanning commands and outside rpc_mtx\n");

    // Mutual CALL cycle on O(1) sidecar path (root_o <-> cyc_o) must terminate in O(1)
    Overflow *cyc_a = node(0x900000, 1024), *cyc_b = node(0xA00000, 1024);
    CmdRec *cah = header(cyc_a), *cbh = header(cyc_b);
    poison_stream_after_header(cah);
    poison_stream_after_header(cbh);
    init_rec(&cbx, cyc_a, cah, 1); rec_note_call(&cbx, (uint64_t)(uintptr_t)cbh); finalize_rec_header(&cbx); cleanup_rec(&cbx);
    init_rec(&cbx, cyc_b, cbh, 1); rec_note_call(&cbx, (uint64_t)(uintptr_t)cah); finalize_rec_header(&cbx); cleanup_rec(&cbx);
    uint64_t cyc_h = (uint64_t)(uintptr_t)cah;
    nvn_cmdbuf_on_submit(&cyc_h, 1, expected_seq + 1ull);
    assert(cyc_a->slot_busy_seq[0] == expected_seq + 1ull && cyc_b->slot_busy_seq[0] == expected_seq + 1ull);
    printf("PASS: O(1) mutual CALL cycle terminates cleanly\n");

    // Depth-cutoff re-visit: shared_o visited at depth 8 first (child_o at depth 9 skipped),
    // then visited at depth 1 in the SAME submit MUST still stamp child_o!
    Overflow *chain[10];
    CmdRec *chdr[10];
    for (int i = 0; i < 10; i++) {
        chain[i] = node(0xB00000ull + (uint64_t)i * 0x10000ull, 1024);
        chdr[i] = header(chain[i]);
        poison_stream_after_header(chdr[i]);
    }
    // chain[9] = deep child (leaf)
    init_rec(&cbx, chain[9], chdr[9], 1); finalize_rec_header(&cbx); cleanup_rec(&cbx);
    // chain[8] -> calls chain[9]; chain[7] -> chain[8]; ...; chain[1] -> chain[2]
    for (int i = 8; i >= 1; i--) {
        init_rec(&cbx, chain[i], chdr[i], 1);
        rec_note_call(&cbx, (uint64_t)(uintptr_t)chdr[i + 1]);
        finalize_rec_header(&cbx); cleanup_rec(&cbx);
    }
    // chain[0] calls chain[1] (reaching chain[8] at depth 8 -> chain[9] cutoff!) AND THEN calls chain[8] directly at depth 1!
    init_rec(&cbx, chain[0], chdr[0], 1);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)chdr[1]);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)chdr[8]);
    finalize_rec_header(&cbx); cleanup_rec(&cbx);
    uint64_t top_h = (uint64_t)(uintptr_t)chdr[0];
    uint64_t dseq = expected_seq + 2ull;
    nvn_cmdbuf_on_submit(&top_h, 1, dseq);
    assert(chain[8]->slot_busy_seq[0] == dseq);
    assert(chain[9]->slot_busy_seq[0] == dseq);
    printf("PASS: depth-cutoff re-visit at shallower depth still stamps deep children\n");

    // Reclaim all nodes + external sidecar arenas once overwritten & retired
    Overflow *all_nodes[] = { root_o, mid_o, jump_o, leaf_a, leaf_b, leaf_c, leaf_d, root_j, cyc_a, cyc_b };
    for (size_t i = 0; i < sizeof(all_nodes) / sizeof(all_nodes[0]); i++) {
        all_nodes[i]->overwritten = 1;
        all_nodes[i]->overwritten_seq = dseq;
    }
    for (int i = 0; i < 10; i++) {
        chain[i]->overwritten = 1;
        chain[i]->overwritten_seq = dseq;
    }
    nvn_cmdbuf_trim_overflow(dseq, 210);
    assert(s_overflow_total_bytes == 0);
    printf("PASS: O(1) sidecar nodes and external arenas reclaim cleanly on trim\n");
}
static void test_dead_ring_overlap_and_static_preserve(void) {
    // 1. Dead-ring wrap-around: old ring node at 0x20001000 (alloc_seq=1) is strictly inside
    //    a newer recording's actually-written range [0x20000000, 0x20001400) (alloc_seq=10)
    //    on the same pool_base. Use a cmdbuf_arena-owned segment to prove overflow_free_seg_ptr routes it!
    Overflow *old_ring = node(0x20001000ull, 1024);
    free(old_ring->seg0[0]);
    old_ring->seg0[0] = (uint8_t *)fake_cmdbuf_alloc(1024);
    old_ring->pool_base  = 0x20000000ull;
    old_ring->alloc_seq  = 1u;
    old_ring->used_bytes = 256u;
    old_ring->chunk_size = 0x10000u;
    old_ring->last_used_frame = 200u;

    Overflow *new_ring = node(0x20000000ull, 1024);
    new_ring->pool_base  = 0x20000000ull;
    new_ring->alloc_seq  = 10u;
    new_ring->used_bytes = 0x1400u;
    new_ring->chunk_size = 0x10000u;
    new_ring->last_used_frame = 220u;

    // 2. Linearly sub-allocated static baked display lists on the same static pool:
    //    s0 at [0x30000000, +0x400), s1 at [0x30000400, +0x400).
    //    CRITICAL REGRESSION GUARD (ACNH +51.79s Airport UAF):
    //    Even when s0 is re-recorded with a large chunk_size=64K (bumping s0->alloc_seq=50 > s1->alloc_seq=3),
    //    s0 only wrote used_bytes=0x400, so s1 at +0x400 MUST NOT be marked overwritten or reaped!
    Overflow *s0 = node(0x30000000ull, 1024);
    s0->pool_base  = 0x30000000ull;
    s0->alloc_seq  = 50u;
    s0->used_bytes = 0x400u;
    s0->chunk_size = 0x10000u;
    s0->last_used_frame = 220u;

    Overflow *s1 = node(0x30000400ull, 1024);
    s1->pool_base  = 0x30000000ull;
    s1->alloc_seq  = 3u;
    s1->used_bytes = 0x400u;
    s1->chunk_size = 0xFC00u;
    s1->last_used_frame = 10u;

    int frees_before = cmdbuf_arena_frees;
    // Frame 224 triggers periodic (cur_frame & 31) == 0 overlap scan!
    nvn_cmdbuf_trim_overflow(done_seq + 100ull, 224u);
    assert(cmdbuf_arena_frees == frees_before + 1);
    // Static lists s0 & s1 MUST BOTH survive even though s0->alloc_seq > s1->alloc_seq && s1->origin < s0->origin + s0->chunk_size!
    assert(s0->overwritten == 0u && s0->seg0[0] != NULL);
    assert(s1->overwritten == 0u && s1->seg0[0] != NULL);
    // Reap new_ring, s0, s1 cleanly at end
    new_ring->overwritten = s0->overwritten = s1->overwritten = 1u;
    nvn_cmdbuf_trim_overflow(done_seq + 100ull, 256u);
    assert(s_overflow_total_bytes == 0u);
    printf("PASS: sound hi_used overlap reaps zombies via cmdbuf_arena while preserving re-recorded sibling static lists\n");
}

static void test_lockfree_leaf_submit(void) {
    Overflow *leaves[4];
    CmdRec   *lhdrs[4];
    uint64_t  lhandles[4];
    NvnCmdBufEx cbx;
    for (int i = 0; i < 4; i++) {
        leaves[i] = node(0x40000000ull + (uint64_t)i * 0x1000ull, 1024);
        leaves[i]->ever_submitted = 0u;
        leaves[i]->last_used_frame = 1u;
        leaves[i]->slot_last_used_frame[0] = 1u;
        leaves[i]->slot_busy_seq[0] = 0ull;
        lhdrs[i] = header(leaves[i]);
        poison_stream_after_header(lhdrs[i]);
        init_rec(&cbx, leaves[i], lhdrs[i], (uint32_t)(5 + i));
        finalize_rec_header(&cbx);
        cleanup_rec(&cbx);
        lhandles[i] = (uint64_t)(uintptr_t)lhdrs[i];
    }

    // First prove gx2_enqueue_batch() submits leaf batches completely lock-free on s_overflow_lock!
    g_nvn_presents = 300u;
    current_thread = (void *)2;
    watched_child = leaves[3];
    uint64_t expected_gx2_seq = submit_seq + 1ull;
    int pub_before = publishes;
    int locks_before = ovf_lock_checks;
    uint32_t draws_before = g_nvn_frame_draws;
    gx2_enqueue_batch(lhandles, 4);
    assert(publishes == pub_before + 1);
    assert(submit_seq == expected_gx2_seq);
    assert(ovf_lock_checks == locks_before);
    assert(s_submit_readers == 0u);
    assert(g_nvn_frame_draws == draws_before + 5u + 6u + 7u + 8u);
    for (int i = 0; i < 4; i++) {
        assert(leaves[i]->ever_submitted == 1u);
        assert(leaves[i]->last_used_frame >= 300ull);
        assert(leaves[i]->slot_last_used_frame[0] >= 300ull);
        assert(leaves[i]->slot_busy_seq[0] == expected_gx2_seq);
    }

    // Direct nvn_cmdbuf_on_submit() leaf batch also takes the 0-lock reader-fast path!
    locks_before = ovf_lock_checks;
    nvn_cmdbuf_on_submit(lhandles, 4, 500ull);
    assert(ovf_lock_checks == locks_before);
    assert(s_submit_readers == 0u);
    for (int i = 0; i < 4; i++) {
        assert(leaves[i]->slot_busy_seq[0] == 500ull);
    }

    // Writer-active fallback: when s_ovf_writer_active != 0, ovf_reader_try_enter() must bail out cleanly.
    s_ovf_writer_active = 1u;
    assert(!ovf_reader_try_enter());
    assert(s_submit_readers == 0u);
    s_ovf_writer_active = 0u;

    for (int i = 0; i < 4; i++) {
        leaves[i]->overwritten = 1u;
        leaves[i]->overwritten_seq = 501ull;
    }
    nvn_cmdbuf_trim_overflow(501ull, 320u);
    assert(s_overflow_total_bytes == 0u);
    printf("PASS: C5 lock-free leaf submit stamps all 4 handles with 0 overflow_lock acquisitions\n");
}

#define MT_NUM_LEAVES   16
#define MT_SUBMIT_ITERS 8000
#define MT_TRIM_ITERS   600

typedef struct MtSubmitCtx {
    int       tid;
    uint64_t  leaf_handles[MT_NUM_LEAVES];
    uint64_t  parent_handle;
    volatile uint32_t *stop_flag;
    uint64_t *seq_counter;
} MtSubmitCtx;

static void *mt_submit_worker(void *arg) {
    MtSubmitCtx *ctx = (MtSubmitCtx *)arg;
    uint32_t rng = 0x9E3779B9u ^ (uint32_t)(ctx->tid * 0x45D9F3Bu);
    for (int it = 0; it < MT_SUBMIT_ITERS; it++) {
        rng = rng * 1664525u + 1013904223u;
        uint64_t seq = __atomic_add_fetch(ctx->seq_counter, 1ull, __ATOMIC_RELAXED);
        if ((rng & 31u) == 0u) {
            // 1/32 batches: non-leaf parent->child CALL (exercises locked fallback concurrently with readers!)
            nvn_cmdbuf_on_submit(&ctx->parent_handle, 1, seq);
        } else {
            // 31/32 batches: 1..4 CMD_META_INLINE_MAGIC leaves (exercises lock-free reader path!)
            int cnt = (int)(rng & 3u) + 1;
            uint64_t batch[4];
            for (int k = 0; k < cnt; k++) {
                batch[k] = ctx->leaf_handles[(rng + (uint32_t)k * 3u) % MT_NUM_LEAVES];
            }
            nvn_cmdbuf_on_submit(batch, cnt, seq);
        }
    }
    return NULL;
}

typedef struct MtTrimCtx {
    volatile uint32_t *stop_flag;
    uint64_t *seq_counter;
} MtTrimCtx;

static Overflow *mt_prepend_transient_locked(uint64_t origin, uint64_t frame, uint64_t seq) {
    Overflow *o = (Overflow *)calloc(1, sizeof *o);
    assert(o != NULL);
    o->origin = origin;
    o->pool_base = 0x60000000ull;
    o->slot = 1u;
    o->n[0] = 1;
    o->seg0[0] = (uint8_t *)calloc(1, 512u);
    o->sz0[0] = 512u;
    o->used_bytes = 256u;
    o->chunk_size = 512u;
    o->ever_submitted = 1u;
    o->last_used_frame = (uint32_t)frame;
    o->slot_last_used_frame[0] = (uint32_t)frame;
    o->slot_busy_seq[0] = seq;
    o->overwritten = 1u;
    o->overwritten_seq = seq;
    s_overflow_total_bytes += 512u;
    Overflow **b = &s_overflow_tab[(origin >> 4) & (OVERFLOW_BUCKETS - 1u)];
    o->next = *b;
    ovf_ptr_store_rel(b, o);
    return o;
}

static void *mt_trim_worker(void *arg) {
    MtTrimCtx *ctx = (MtTrimCtx *)arg;
    uint64_t frame = 400ull;
    for (int it = 0; it < MT_TRIM_ITERS; it++) {
        frame += 6ull;
        __atomic_store_n(&g_nvn_presents, (uint32_t)frame, __ATOMIC_RELAXED);
        uint64_t cur_seq = __atomic_load_n(ctx->seq_counter, __ATOMIC_ACQUIRE);
        __atomic_store_n(&submit_seq, cur_seq, __ATOMIC_RELEASE);
        __atomic_store_n(&done_seq, cur_seq, __ATOMIC_RELEASE);

        // Prepend transient nodes sharing hash buckets with the static leaves!
        uint64_t base = 0x60000000ull + (uint64_t)(it & 31) * 0x100000ull;
        overflow_lock();
        for (int k = 0; k < 4; k++) {
            // Deliberately collide with static leaf buckets (same low 14 bits as 0x50000000 + k*0x1000)
            uint64_t orig = base + (uint64_t)k * 0x1000ull;
            mt_prepend_transient_locked(orig, frame - 5ull, cur_seq > 2ull ? cur_seq - 2ull : 1ull);
        }
        overflow_unlock();

        // Concurrently trim (drains lock-free readers, unlinks & frees transient nodes)
        nvn_cmdbuf_trim_overflow(cur_seq, frame);

        // Also exercise nvn_cmdbuf_free_overflow_range on another transient bucket range!
        uint64_t rbase = 0x70000000ull + (uint64_t)(it & 15) * 0x10000ull;
        overflow_lock();
        mt_prepend_transient_locked(rbase + 0x0000ull, frame, cur_seq);
        mt_prepend_transient_locked(rbase + 0x1000ull, frame, cur_seq);
        overflow_unlock();
        nvn_cmdbuf_free_overflow_range(rbase, 0x4000ull);

        if (__atomic_load_n(ctx->stop_flag, __ATOMIC_ACQUIRE) && it >= 200) break;
    }
    return NULL;
}

static void test_mt_concurrent_submit_trim_stress(void) {
    Overflow *leaves[MT_NUM_LEAVES];
    CmdRec   *lhdrs[MT_NUM_LEAVES];
    uint64_t  lhandles[MT_NUM_LEAVES];
    NvnCmdBufEx cbx;
    for (int i = 0; i < MT_NUM_LEAVES; i++) {
        leaves[i] = node(0x50000000ull + (uint64_t)i * 0x1000ull, 1024);
        leaves[i]->pool_base = 0x50000000ull;
        lhdrs[i] = header(leaves[i]);
        poison_stream_after_header(lhdrs[i]);
        init_rec(&cbx, leaves[i], lhdrs[i], 2u);
        finalize_rec_header(&cbx);
        cleanup_rec(&cbx);
        lhandles[i] = (uint64_t)(uintptr_t)lhdrs[i];
    }
    Overflow *parent = node(0x58000000ull, 1024);
    parent->pool_base = 0x58000000ull;
    CmdRec *ph = header(parent);
    poison_stream_after_header(ph);
    init_rec(&cbx, parent, ph, 1u);
    rec_note_call(&cbx, lhandles[0]);
    rec_note_call(&cbx, lhandles[1]);
    finalize_rec_header(&cbx);
    cleanup_rec(&cbx);

    use_real_ovf_mtx = true;
    volatile uint32_t stop_flag = 0u;
    uint64_t seq_counter = 1000ull;
    __atomic_store_n(&g_nvn_presents, 400u, __ATOMIC_RELAXED);
    __atomic_store_n(&submit_seq, 1000ull, __ATOMIC_RELEASE);
    __atomic_store_n(&done_seq, 1000ull, __ATOMIC_RELEASE);
    int locks_before = __atomic_load_n(&ovf_lock_checks, __ATOMIC_RELAXED);

    MtSubmitCtx sctx[2];
    pthread_t sth[2], tth;
    MtTrimCtx tctx = { .stop_flag = &stop_flag, .seq_counter = &seq_counter };
    assert(pthread_create(&tth, NULL, mt_trim_worker, &tctx) == 0);
    for (int t = 0; t < 2; t++) {
        sctx[t].tid = t + 1;
        memcpy(sctx[t].leaf_handles, lhandles, sizeof(lhandles));
        sctx[t].parent_handle = (uint64_t)(uintptr_t)ph;
        sctx[t].stop_flag = &stop_flag;
        sctx[t].seq_counter = &seq_counter;
        assert(pthread_create(&sth[t], NULL, mt_submit_worker, &sctx[t]) == 0);
    }
    for (int t = 0; t < 2; t++) {
        assert(pthread_join(sth[t], NULL) == 0);
    }
    __atomic_store_n(&stop_flag, 1u, __ATOMIC_RELEASE);
    assert(pthread_join(tth, NULL) == 0);
    use_real_ovf_mtx = false;

    int locks_delta = __atomic_load_n(&ovf_lock_checks, __ATOMIC_RELAXED) - locks_before;
    assert(s_submit_readers == 0u);
    assert(s_ovf_writer_active == 0u);
    uint64_t final_seq = __atomic_load_n(&seq_counter, __ATOMIC_ACQUIRE);
    assert(final_seq == 1000ull + 2ull * MT_SUBMIT_ITERS);
    for (int i = 0; i < MT_NUM_LEAVES; i++) {
        assert(leaves[i]->seg0[0] != NULL);
        assert(leaves[i]->slot_busy_seq[0] > 1000ull);
        assert(leaves[i]->slot_busy_seq[0] <= final_seq);
    }
    assert(parent->slot_busy_seq[0] > 1000ull);
    // Clean up everything via reset
    nvn_cmdbuf_reset_overflow();
    assert(s_overflow_total_bytes == 0u);
    printf("PASS: C5 multi-threaded submit+trim+free_range stress (%llu submits, %d total lock ops, 0 races)\n",
           (unsigned long long)(2ull * MT_SUBMIT_ITERS), locks_delta);
}

static void test_ring_tail_zombie_reap_and_static_preserve(void) {
    nvn_cmdbuf_reset_overflow();
    g_nvn_presents = 100u;
    uint64_t seq   = submit_seq;
    done_seq       = seq;

    const uint64_t static_pool = 0x80000000ull;
    const uint64_t ring_pool   = 0x90000000ull;

    // 1. Baked static display list in static_pool (overwrite_cnt == 0, never called via CMD_CALL):
    //    must survive 500+ idle frames!
    Overflow *st_dl = node(static_pool, 1024u);
    st_dl->pool_base       = static_pool;
    st_dl->alloc_seq       = 1ull;
    st_dl->used_bytes      = 256u;
    st_dl->chunk_size      = 1024u;
    st_dl->last_used_frame = 100ull;

    // 1b. Static baked CMD_CALL sublist in static_pool (overwrite_cnt == 0, called_as_sublist == 1):
    //     must stay 100% immune and survive 900+ idle frames!
    Overflow *st_sub = node(static_pool + 0x2000ull, 1024u);
    st_sub->pool_base       = static_pool;
    st_sub->alloc_seq       = 1ull;
    st_sub->used_bytes      = 256u;
    st_sub->chunk_size      = 1024u;
    st_sub->last_used_frame = 100u;
    st_sub->called_as_sublist = 1u;

    // 2. Stranded ring-tail zombie at high offset of ring_pool (never physically overlapped by hi_used)
    Overflow *zombie_tail = node(ring_pool + 0xF0000ull, 1024u);
    free(zombie_tail->seg0[0]);
    zombie_tail->seg0[0] = (uint8_t *)fake_cmdbuf_alloc(1024u);
    zombie_tail->pool_base       = ring_pool;
    zombie_tail->alloc_seq       = 2ull;
    zombie_tail->used_bytes      = 512u;
    zombie_tail->chunk_size      = 4096u;
    zombie_tail->last_used_frame = 100u;
    zombie_tail->ever_submitted  = 1u;

    // 3. CMD_CALL sublist inside the SAME dynamic wrapping ring_pool: gets called_as_sublist=1
    //    on submit, survives up to 300 idle frames, and reaps cleanly once >300 frames idle!
    Overflow *ring_sub    = node(ring_pool + 0xE0000ull, 1024u);
    ring_sub->pool_base       = ring_pool;
    ring_sub->alloc_seq       = 3ull;
    ring_sub->used_bytes      = 256u;
    ring_sub->chunk_size      = 1024u;
    ring_sub->last_used_frame = 100u;
    CmdRec *sub_hdr = header(ring_sub);
    poison_stream_after_header(sub_hdr);
    NvnCmdBufEx cbx;
    init_rec(&cbx, ring_sub, sub_hdr, 4u);
    finalize_rec_header(&cbx);
    cleanup_rec(&cbx);

    Overflow *ring_caller = node(ring_pool + 0xD0000ull, 1024u);
    ring_caller->pool_base       = ring_pool;
    ring_caller->alloc_seq       = 4ull;
    ring_caller->used_bytes      = 256u;
    ring_caller->chunk_size      = 1024u;
    ring_caller->last_used_frame = 100ull;
    CmdRec *caller_hdr = header(ring_caller);
    poison_stream_after_header(caller_hdr);
    init_rec(&cbx, ring_caller, caller_hdr, 1u);
    rec_note_call(&cbx, (uint64_t)(uintptr_t)sub_hdr);
    finalize_rec_header(&cbx);
    cleanup_rec(&cbx);

    uint64_t caller_h = (uint64_t)(uintptr_t)caller_hdr;
    nvn_cmdbuf_on_submit(&caller_h, 1, seq);
    assert(ring_sub->called_as_sublist == 1u);
    assert(ring_caller->called_as_sublist == 0u);

    // 4. Prove ring_pool is a dynamic wrapping ring via 16 physical hi_used overwrites
    for (uint32_t k = 0u; k < 16u; k++) {
        uint64_t base_k = ring_pool + (uint64_t)k * 0x1000ull;
        Overflow *old_k = node(base_k + 0x100ull, 512u);
        old_k->pool_base       = ring_pool;
        old_k->alloc_seq       = 10ull + (uint64_t)k;
        old_k->used_bytes      = 256u;
        old_k->chunk_size      = 512u;
        old_k->last_used_frame = 100ull;

        Overflow *new_k = node(base_k, 512u);
        new_k->pool_base       = ring_pool;
        new_k->alloc_seq       = 100ull + (uint64_t)k;
        new_k->used_bytes      = 0x400u; // physically overlaps base_k + 0x100!
        new_k->chunk_size      = 0x800u;
        new_k->last_used_frame = 120ull;
    }

    // 5. Post-wrap node (alloc_seq > latest_wrap_seq == 115): must NOT be reaped as pre-wrap zombie
    Overflow *fresh_post = node(ring_pool + 0xC0000ull, 1024u);
    fresh_post->pool_base       = ring_pool;
    fresh_post->alloc_seq       = 200ull;
    fresh_post->used_bytes      = 256u;
    fresh_post->chunk_size      = 1024u;
    fresh_post->last_used_frame = 100ull;

    // Trigger overlap scan at frame 128: records overwrite_cnt=16, latest_wrap_seq=115
    nvn_cmdbuf_trim_overflow(seq, 128u);
    const RingPoolInfo *rp = ring_pool_find_locked(ring_pool);
    assert(rp != NULL && rp->overwrite_cnt >= 16u && rp->latest_wrap_seq == 115ull);
    assert(ring_pool_find_locked(static_pool) == NULL);

    // At frame 200 (idle 100 <= 180, total bytes < 4 MiB): zombie_tail MUST still be alive
    int frees_before = cmdbuf_arena_frees;
    nvn_cmdbuf_trim_overflow(seq, 200u);
    assert(overflow_find_origin_locked(ring_pool + 0xF0000ull) == zombie_tail);
    assert(cmdbuf_arena_frees == frees_before);

    // At frame 285 (idle 185 > 180): zombie_tail IS reaped cleanly via cmdbuf_arena!
    nvn_cmdbuf_trim_overflow(seq, 285u);
    assert(overflow_find_origin_locked(ring_pool + 0xF0000ull) == NULL);
    assert(cmdbuf_arena_frees == frees_before + 1);

    // Tight TTL (60 frames when s_overflow_total_bytes > 4 MiB):
    Overflow *big_holder = node(static_pool + 0x10000ull, 5u * 1024u * 1024u);
    big_holder->pool_base       = static_pool;
    big_holder->alloc_seq       = 5ull;
    big_holder->last_used_frame = 300ull;

    Overflow *zombie_tail2 = node(ring_pool + 0xF4000ull, 1024u);
    zombie_tail2->pool_base       = ring_pool;
    zombie_tail2->alloc_seq       = 50ull; // < latest_wrap_seq (115)
    zombie_tail2->used_bytes      = 512u;
    zombie_tail2->chunk_size      = 4096u;
    zombie_tail2->last_used_frame = 300ull;
    zombie_tail2->ever_submitted  = 1u;

    nvn_cmdbuf_trim_overflow(seq, 355u); // idle 55 <= 60 -> alive
    assert(overflow_find_origin_locked(ring_pool + 0xF4000ull) == zombie_tail2);
    // ring_sub (called_as_sublist==1 inside wrapping ring) still alive at idle 255 <= 300!
    assert(overflow_find_origin_locked(ring_pool + 0xE0000ull) == ring_sub && ring_sub->seg0[0] != NULL);
    nvn_cmdbuf_trim_overflow(seq, 365u); // idle 65 > 60 -> zombie_tail2 reaped, ring_sub (265 <= 300) alive!
    assert(overflow_find_origin_locked(ring_pool + 0xF4000ull) == NULL);
    assert(overflow_find_origin_locked(ring_pool + 0xE0000ull) == ring_sub && ring_sub->seg0[0] != NULL);

    // At frame 405 & 900: CMD_CALL sublist ring_sub inside a shared wrapping NVNmemoryPool
    // MUST SURVIVE indefinitely (baked sublists can share a pool_base with dynamic buffers!).
    nvn_cmdbuf_trim_overflow(seq, 405u);
    assert(overflow_find_origin_locked(ring_pool + 0xE0000ull) == ring_sub && ring_sub->seg0[0] != NULL);

    // Advance 500+ idle frames (to frame 900): static DLs, ALL sublists, and post-wrap node ALL survive!
    nvn_cmdbuf_trim_overflow(seq, 900u);
    assert(overflow_find_origin_locked(ring_pool + 0xE0000ull) == ring_sub && ring_sub->seg0[0] != NULL);
    assert(overflow_find_origin_locked(static_pool) == st_dl && st_dl->seg0[0] != NULL);
    assert(overflow_find_origin_locked(static_pool + 0x2000ull) == st_sub && st_sub->seg0[0] != NULL);
    assert(overflow_find_origin_locked(static_pool + 0x10000ull) == big_holder);
    assert(overflow_find_origin_locked(ring_pool + 0xC0000ull) == fresh_post && fresh_post->seg0[0] != NULL);

    // Freeing ring_pool range clears its s_ring_pools entry so future reuse starts clean
    nvn_cmdbuf_free_overflow_range(ring_pool, 0x100000ull);
    assert(ring_pool_find_locked(ring_pool) == NULL);

    nvn_cmdbuf_reset_overflow();
    assert(s_overflow_total_bytes == 0u);
    printf("PASS: top-level ring-tail zombies reap cleanly (180f/60f) while static DLs & ALL CMD_CALL sublists survive 900+ frames\n");
}
static void test_compact_overflow_ext_and_tail_trim(void) {
    nvn_cmdbuf_reset_overflow();
    // 1. Single-segment inline-meta node has ZERO OvfExt heap allocations
    Overflow *single = node(0xA1000000ull, 512u);
    assert(single->ext == NULL);
    assert(ovf_seg_ptr(single, 0, 0) == single->seg0[0]);
    assert(ovf_seg_size(single, 0, 0) == 512u);

    // 2. Multi-segment slot (seg0 inline + seg1, seg2 in OvfExt) bounds check & tail trim down to 1 seg
    Overflow *multi = node(0xA2000000ull, 512u);
    multi->slot = 0u;
    multi->last_used_frame = 100u;
    multi->slot_last_used_frame[0] = 100u;
    multi->ext = (OvfExt *)calloc(1, sizeof *multi->ext);
    assert(multi->ext != NULL);
    multi->ext->cap[0] = 2u;
    multi->ext->segs[0]  = (uint8_t **)calloc(2, sizeof(uint8_t *));
    multi->ext->sizes[0] = (uint32_t *)calloc(2, sizeof(uint32_t));
    multi->ext->segs[0][0]  = (uint8_t *)calloc(1, 1024u);
    multi->ext->sizes[0][0] = 1024u;
    multi->ext->segs[0][1]  = (uint8_t *)calloc(1, 2048u);
    multi->ext->sizes[0][1] = 2048u;
    multi->n[0] = 3;
    multi->ext->used_segs[0] = 1u; // latest recording only used seg0 -> seg1+seg2 are dead tail!
    s_overflow_total_bytes += 1024u + 2048u;

    // Bounds check must locate seg0, seg1, and seg2 accurately
    assert(overflow_segment_bounds_locked(multi, 0u, multi->seg0[0], sizeof(CmdHdr), NULL, NULL));
    assert(overflow_segment_bounds_locked(multi, 0u, multi->ext->segs[0][0], sizeof(CmdHdr), NULL, NULL));
    assert(overflow_segment_bounds_locked(multi, 0u, multi->ext->segs[0][1], sizeof(CmdHdr), NULL, NULL));

    // Trim reaps dead tail (seg1+seg2 = 3072 B), drops n[0] to 1, and frees now-empty OvfExt!
    nvn_cmdbuf_trim_overflow(done_seq + 10ull, 110u);
    assert(multi->n[0] == 1);
    assert(multi->seg0[0] != NULL && multi->sz0[0] == 512u);
    assert(multi->ext == NULL);
    assert(s_overflow_total_bytes == 512u + 512u);

    nvn_cmdbuf_reset_overflow();
    assert(s_overflow_total_bytes == 0u);
    printf("PASS: compact Overflow seg0/sz0 inline (0 heap) + lazy OvfExt multi-seg bounds & tail-trim reclamation\n");
}
int main(void) {
    // Parent CALLs reusable child; child JUMPs into a different AddCommandMemory origin.
    // Both were last used long ago and are otherwise candidates for immediate slot trim.
    Overflow *parent=node(0x10000,1024),*child=node(0x20000,1024),*tail=node(0x30000,5*1024*1024);
    CmdRec *ph=header(parent),*ch=header(child);
    CmdRec1 *call=record_rec1((uint8_t *)ph+sizeof *ph,CMD_CALL,8);call->x[0]=1;
    uint64_t handle=(uint64_t)(uintptr_t)ch;memcpy((uint8_t *)call+sizeof *call,&handle,8);
    record_hdr((uint8_t *)call+call->size,CMD_END);
    CmdRec1 *jump=record_rec1((uint8_t *)ch+sizeof *ch,CMD_JUMP,0);jump->x[0]=(uint64_t)(uintptr_t)tail->seg0[0];
    CmdRec1 *fence=record_rec1(tail->seg0[0],CMD_FENCE_SYNC,0);fence->x[0]=0xCAFE;
    record_hdr((uint8_t *)fence+fence->size,CMD_END);
    g_nvn_presents=100;done_seq=9;uint64_t root=(uint64_t)(uintptr_t)ph;
    watched_child=child;g_gx2.initialized=true;g_gx2.owner_thread=(void *)1;
    gx2_enqueue_batch(&root,1);
    assert(publishes==1 && submit_seq==10);
    assert(parent->slot_busy_seq[0]==10 && child->slot_busy_seq[0]==10 && tail->slot_busy_seq[0]==10);
    assert(observed_fence==0xCAFE && observed_fence_seq==10);
    nvn_cmdbuf_trim_overflow(backend_batch_done_seq(),100);
    assert(child->seg0[0] && tail->seg0[0]); // would be freed before the fix
    printf("PASS: nested reusable CALL and cross-origin JUMP retained until exact batch retirement\n");
    current_thread=(void *)1;gx2_enqueue_batch(&root,1);assert(direct_runs==1);
    printf("PASS: immediate-owner execution stamps the command graph\n");
    // A recursive CALL graph is bounded; do not recursively walk forever.
    jump->op=CMD_CALL;jump->hdr_sz=sizeof(CmdRec1);jump->size=sizeof(CmdRec1)+8;jump->x[0]=1;memcpy((uint8_t *)jump+sizeof *jump,&handle,8);
    record_hdr((uint8_t *)jump+jump->size,CMD_END);
    nvn_cmdbuf_on_submit(&root,1,11);
    printf("PASS: recursive CALL cycle is bounded\n");
    nvn_cmdbuf_trim_overflow(11,107);
    assert(child->seg0[0] && tail->seg0[0]);
    nvn_cmdbuf_on_submit(&root,1,12); // static handle remains valid after >4 idle frames
    assert(child->slot_busy_seq[0]==12);
    printf("PASS: reusable static lists survive retirement and an idle interval\n");
    // Once guest command memory is actually overwritten, retired storage can be reaped.
    parent->overwritten=child->overwritten=tail->overwritten=1;
    parent->overwritten_seq=child->overwritten_seq=tail->overwritten_seq=12;
    nvn_cmdbuf_trim_overflow(12,113);assert(s_overflow_total_bytes==0);
    printf("PASS: overwritten retired command storage remains reclaimable\n");
    test_sidecar_nested_call_jump_o1();
    test_dead_ring_overlap_and_static_preserve();
    test_ring_tail_zombie_reap_and_static_preserve();
    test_compact_overflow_ext_and_tail_trim();
    test_lockfree_leaf_submit();
    test_mt_concurrent_submit_trim_stress();
    return 0;
}
'''


def main():
    with tempfile.TemporaryDirectory(prefix='acnh-submit-lifetime-') as td:
        td=Path(td)
        src=td/'test.c'
        src.write_text(PRE+TYPES+FUNC+FIFO_STUB+FIFO+TEST)
        passes = [
            ('std', ['-std=c11', '-O1', '-Wall', '-Wextra', '-Werror'], {}),
            ('TSan', ['-std=c11', '-O1', '-g', '-fno-omit-frame-pointer', '-fsanitize=thread', '-Wall', '-Wextra', '-Werror'],
             {'TSAN_OPTIONS': 'halt_on_error=1:second_deadlock_stack=1:detect_deadlocks=1'}),
            ('ASan+UBSan', ['-std=c11', '-O1', '-g', '-fno-omit-frame-pointer', '-fsanitize=address,undefined', '-fno-sanitize-recover=all', '-Wall', '-Wextra', '-Werror'],
             {'ASAN_OPTIONS': 'abort_on_error=1:detect_stack_use_after_return=1', 'UBSAN_OPTIONS': 'print_stacktrace=1:halt_on_error=1'}),
        ]
        import os
        for name, flags, extra_env in passes:
            exe = td / f'test_{name.lower().replace("+", "_")}'
            subprocess.run(['clang', *flags, str(src), '-o', str(exe), '-lpthread'], check=True)
            env = os.environ.copy()
            env.update(extra_env)
            print(f'=== [{name}] test_nvn_submit_lifetime ===')
            subprocess.run([str(exe)], env=env, check=True)


if __name__=='__main__':
    main()
