#!/usr/bin/env python3
"""Host & Sanitizer verification for the cmdbuf.c lock-convoy trim storm fix (Wave W.9 Option A).

Exercises the real production functions extracted from runtime/nvn/cmdbuf.c under:
  - std (-O2 -Wall -Wextra -Werror)
  - ThreadSanitizer (-fsanitize=thread)
  - AddressSanitizer + UndefinedBehaviorSanitizer (-fsanitize=address,undefined)

Verifies:
  1. Dynamic watermarks (cmdbuf_trim_watermarks / nvn_cmdbuf_urgent_trim_bytes) across
     host/small slabs (0, 4M, 6M, 6.75M -> 5,120/5,632 KiB defaults), W.8.2 7.5 MiB
     (5,888/6,400 KiB), W.9 Option A 8.0 MiB default (6,272/6,784 KiB), 9.0 MiB
     (7,168/7,680 KiB), 10.5 MiB (8,448/8,960 KiB), and larger slabs (>= 1,280 KiB headroom).
  2. Pass-0 O(N) reap FIRST when aggressive == false (W.9 Option A, no unconditional Pass-0 early-exit):
     - Skips Pass-1 overlap sort+scan on non-periodic frames when <= soft_cap_bytes and
       slab_free >= 1,024 KiB.
     - Runs Pass-1 overlap sort+scan on periodic frames when <= soft_cap_bytes and Pass-0
       freed < 512 KiB (no unconditional Pass-0 early-exit).
     - Skips Pass-1 overlap sort+scan when Pass-0 frees >= 512 KiB (with healthy slab).
     - Skips Pass-1 overlap sort+scan when Pass-0 brings total <= dynamic soft_cap_bytes.
     - Runs Pass-1 overlap sort+scan when > soft_cap_bytes (and Pass-0 freed < 512 KiB),
       when slab_free < 1,024 KiB, or when aggressive == true.
     - cmdbuf_trim_is_urgent() avoids urgent escalation when <= soft_cap and free >= 1,024 KiB,
       while escalating on > urgent_b or free < 1,024 KiB.
     - nvn_cmdbuf_trim_overflow() uses fixed 150f normal cooldown and wiiu_mem2_cmdbuf_init()
       targets 8,192 KiB (8.0 MiB) slab.
     - Preserves pinned nodes across Pass-0 -> Pass-1 and clears pinned_slots on early exit
       for both <= 64 pinned nodes (fast path) and > 64 pinned nodes (overflow fallback).
  3. Compact OvfTrimKey inline introsort (u32) + heapsort fallback (u64 > 4 GiB) correctness
     across edge lengths, sorted/reverse/all-equal/adversarial/random patterns, > 8192 dyn_keys
     expansion, and end-to-end > 4 GiB overlap detection.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
CMD = (ROOT / "runtime/nvn/cmdbuf.c").read_text(encoding="utf-8")
HDR = (ROOT / "runtime/nvn/nvn.h").read_text(encoding="utf-8")


def between(text: str, start: str, end: str) -> str:
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


PRE = r'''
#include <assert.h>
#include <pthread.h>
#include <sched.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static uint32_t g_nvn_presents = 0u;
static uint64_t g_done_seq = 0ull;
static uint64_t g_submit_seq = 100ull;
extern size_t g_mock_cmdbuf_total_bytes;
extern bool   g_mock_cmdbuf_free_override;
extern size_t g_mock_cmdbuf_free_bytes;

static uint64_t backend_batch_submit_seq(void) { return g_submit_seq; }
static uint64_t backend_batch_done_seq(void)   { return g_done_seq; }
static void wiiu_thread_yield(void) { sched_yield(); }
static bool overflow_lock_ready(void) { return true; }
static void overflow_lock(void) {}
static void overflow_unlock(void) {}
static bool wiiu_mem2_cmdbuf_owns(const void *p) { (void)p; return false; }
static void wiiu_mem2_cmdbuf_free(void *p) { (void)p; }
static void wiiu_mem2_free_cache_invalidate(void) {}

typedef struct { uint32_t vused; int overflow_slot; uint8_t *start; bool recording; } FakeBase;
#define CBX_INLINE_CALLS  16u
#define CBX_INLINE_JUMPS   8u
#define CBX_INLINE_FENCES  8u
'''

TYPES = between(HDR, "typedef struct CmdHdr {", "static inline const uint8_t *cmd_payload_c")
TYPES += between(CMD, "typedef struct OvfRef {", "// Private extended command buffer struct")
TYPES += between(CMD, "typedef struct OvfMeta {", "#define OVERFLOW_BUCKETS")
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

static Overflow *s_overflow_tab[OVERFLOW_BUCKETS];
static Overflow *s_trim_arr[OVERFLOW_TRIM_ARR_CAP];
static NvnCmdBufEx *s_live_cbs = NULL;
static uint32_t s_overflow_total_bytes = 0u, s_overflow_gen = 1u;
static uint64_t s_overflow_cur_frame = 0ull;
static volatile uint32_t s_submit_readers = 0u, s_ovf_writer_active = 0u;
'''

FUNC = between(
    CMD,
    "// ---- C5: Lock-free submit reader-gate",
    "static inline bool overflow_stamp_slot_lockfree",
)

TESTS = r'''
static Overflow *add_node(uint64_t origin, uint64_t pool_base, uint32_t seg_bytes,
                          uint32_t used_bytes, uint32_t chunk_size,
                          uint64_t alloc_seq, uint32_t last_frame) {
    Overflow *o = (Overflow *)calloc(1, sizeof *o);
    assert(o != NULL);
    o->origin                  = origin;
    o->pool_base               = pool_base;
    o->alloc_seq               = alloc_seq;
    o->used_bytes              = used_bytes;
    o->chunk_size              = chunk_size;
    o->last_used_frame         = last_frame;
    o->slot_last_used_frame[0] = last_frame;
    o->n[0]                    = 1;
    o->seg0[0]                 = (uint8_t *)malloc(64u);
    assert(o->seg0[0] != NULL);
    o->sz0[0]                  = seg_bytes;
    s_overflow_total_bytes    += seg_bytes;
    uint32_t b = (uint32_t)((origin >> 4) & (OVERFLOW_BUCKETS - 1u));
    o->next = s_overflow_tab[b];
    s_overflow_tab[b] = o;
    s_overflow_count++;
    return o;
}

static void assert_all_pins_cleared(void) {
    for (uint32_t i = 0; i < OVERFLOW_BUCKETS; i++) {
        for (Overflow *o = s_overflow_tab[i]; o; o = o->next) {
            assert(o->pinned_slots == 0u);
        }
    }
}

static void test_dynamic_watermarks(void) {
    struct {
        size_t   slab_kib;
        uint32_t exp_soft_kib;
        uint32_t exp_urgent_kib;
    } cases[] = {
        { 0u,      5120u, 5632u }, // host / disabled slab -> defaults
        { 2048u,   5120u, 5632u }, // small 2 MiB slab -> defaults
        { 4096u,   5120u, 5632u }, // small 4 MiB slab -> defaults
        { 6144u,   5120u, 5632u }, // 6.0 MiB slab -> defaults
        { 6912u,   5120u, 5632u }, // 6.75 MiB boundary -> defaults
        { 7168u,   5376u, 5888u }, // 7.0 MiB -> 1,280 KiB headroom
        { 7680u,   5888u, 6400u }, // 7.5 MiB (W.8.2) -> 1,280 KiB headroom
        { 8192u,   6272u, 6784u }, // 8.0 MiB (W.9 Option A) -> 1,408 KiB headroom
        { 9216u,   7168u, 7680u }, // 9.0 MiB -> 1,536 KiB headroom
        { 10240u,  8000u, 8512u }, // 10.0 MiB -> 1,728 KiB headroom
        { 10752u,  8448u, 8960u }, // 10.5 MiB -> 1,792 KiB headroom
        { 12288u,  9728u, 10240u}, // 12.0 MiB -> 2,048 KiB headroom
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        g_mock_cmdbuf_total_bytes = cases[i].slab_kib << 10;
        uint32_t soft = 0u, urgent = 0u;
        cmdbuf_trim_watermarks(&soft, &urgent);
        assert((soft >> 10) == cases[i].exp_soft_kib);
        assert((urgent >> 10) == cases[i].exp_urgent_kib);
        assert(nvn_cmdbuf_urgent_trim_bytes() == (size_t)urgent);
        assert(urgent - soft == (512u << 10));
        if (cases[i].slab_kib > 6912u) {
            assert((cases[i].slab_kib << 10) - urgent >= (1280u << 10));
        }
    }
    g_mock_cmdbuf_total_bytes = 0u;
    printf("PASS: dynamic watermarks scale cleanly (0/6M->5120/5632K, 7.5M->5888/6400K, 8.0M->6272/6784K, 9.0M->7168/7680K)\n");
}

static void test_pass0_skips_overlap_scan_non_aggressive(void) {
    // 1. Slab = 7,680 KiB -> soft_cap = 5,888 KiB, urgent = 6,400 KiB.
    //    Pass-0 frees >= 512 KiB (600 KiB already overwritten) while total stays > soft_cap -> MUST skip Pass 1!
    g_mock_cmdbuf_total_bytes = 7680u << 10;
    nvn_cmdbuf_reset_overflow();
    s_last_overlap_scan_frame = 50ull;

    // 6,500 KiB live static holder + 600 KiB already-overwritten node
    add_node(0x10000000ull, 0x10000000ull, 6500u << 10, 4096u, 4096u, 1ull, 100u);
    Overflow *dead_600k = add_node(0x11000000ull, 0x11000000ull, 600u << 10, 4096u, 4096u, 2ull, 100u);
    dead_600k->overwritten     = 1u;
    dead_600k->overwritten_seq = 10ull;

    // Unmarked overlapping pair: if Pass-1 ran, ring_old would be marked overwritten & reaped!
    Overflow *ring_old = add_node(0x20000100ull, 0x20000000ull, 4096u, 256u, 1024u, 3ull, 100u);
    add_node(0x20000000ull, 0x20000000ull, 4096u, 512u, 1024u, 10ull, 120u);

    // Pin ring_old via a live cbx, wait — pin a separate node to verify pin cleanup on early exit
    Overflow *pinned_ovw = add_node(0x12000000ull, 0x12000000ull, 128u << 10, 4096u, 4096u, 4ull, 100u);
    pinned_ovw->overwritten     = 1u;
    pinned_ovw->overwritten_seq = 10ull;
    NvnCmdBufEx cbx;
    memset(&cbx, 0, sizeof cbx);
    cbx.active_origin       = pinned_ovw->origin;
    cbx.base.overflow_slot  = 0;
    s_live_cbs              = &cbx;

    // Frame 128 is periodic ((128 & 31) == 0) AND total remains > 5,888 KiB,
    // yet Pass-0 frees 600 KiB >= 512 KiB -> Pass-1 MUST be skipped!
    uint32_t rec = cmdbuf_trim_overflow_impl(50ull, 128ull, 5888u << 10, false);
    assert(rec == (600u << 10));
    assert(s_last_overlap_scan_frame == 50ull); // Pass-1 did NOT run!
    assert(ring_old->overwritten == 0u);        // overlap scan did NOT run!
    assert(overflow_find_origin_locked(pinned_ovw->origin) == pinned_ovw); // pinned node survived!
    assert_all_pins_cleared();
    s_live_cbs = NULL;

    // 2. Pass-0 frees < 512 KiB (200 KiB) BUT brings s_overflow_total_bytes from > 5,888 KiB to <= 5,888 KiB -> MUST skip Pass 1!
    nvn_cmdbuf_reset_overflow();
    s_last_overlap_scan_frame = 50ull;
    add_node(0x10000000ull, 0x10000000ull, 5760u << 10, 4096u, 4096u, 1ull, 100u);
    Overflow *dead_200k = add_node(0x11000000ull, 0x11000000ull, 200u << 10, 4096u, 4096u, 2ull, 100u);
    dead_200k->overwritten     = 1u;
    dead_200k->overwritten_seq = 10ull;
    Overflow *ring_old2 = add_node(0x20000100ull, 0x20000000ull, 4096u, 256u, 1024u, 3ull, 100u);
    add_node(0x20000000ull, 0x20000000ull, 4096u, 512u, 1024u, 10ull, 120u);
    // bytes_before = 5,968 KiB > 5,888 KiB; after Pass-0 = 5,768 KiB <= 5,888 KiB
    rec = cmdbuf_trim_overflow_impl(50ull, 160ull, 5888u << 10, false);
    assert(rec == (200u << 10));
    assert(s_last_overlap_scan_frame == 50ull); // Pass-1 skipped!
    assert(ring_old2->overwritten == 0u);
    assert_all_pins_cleared();

    // 3. Pass-0 frees < 512 KiB (100 KiB) AND total stays > 5,888 KiB -> MUST run Pass-1 and reap unmarked overlap!
    nvn_cmdbuf_reset_overflow();
    s_last_overlap_scan_frame = 170ull; // NOT periodic at frame 175
    add_node(0x10000000ull, 0x10000000ull, 6100u << 10, 4096u, 4096u, 1ull, 100u);
    Overflow *dead_100k = add_node(0x11000000ull, 0x11000000ull, 100u << 10, 4096u, 4096u, 2ull, 100u);
    dead_100k->overwritten     = 1u;
    dead_100k->overwritten_seq = 10ull;
    add_node(0x20000100ull, 0x20000000ull, 64u << 10, 256u, 1024u, 3ull, 100u);
    add_node(0x20000000ull, 0x20000000ull, 64u << 10, 512u, 1024u, 10ull, 120u);
    rec = cmdbuf_trim_overflow_impl(50ull, 175ull, 5888u << 10, false);
    assert(rec == ((100u + 64u) << 10)); // Pass-0 freed 100K, Pass-1 discovered & freed 64K ring_old!
    assert(s_last_overlap_scan_frame == 175ull);
    assert(overflow_find_origin_locked(0x20000100ull) == NULL);
    assert(overflow_find_origin_locked(0x20000000ull) != NULL);
    assert_all_pins_cleared();

    // 4. Test 9.0 MiB slab (soft_cap = 7,168 KiB): Pass-0 drops 7,256 KiB -> 7,000 KiB <= 7,168 KiB -> skips Pass-1!
    g_mock_cmdbuf_total_bytes = 9216u << 10;
    nvn_cmdbuf_reset_overflow();
    s_last_overlap_scan_frame = 50ull;
    add_node(0x10000000ull, 0x10000000ull, 7000u << 10, 4096u, 4096u, 1ull, 100u);
    Overflow *dead_256k = add_node(0x11000000ull, 0x11000000ull, 256u << 10, 4096u, 4096u, 2ull, 100u);
    dead_256k->overwritten     = 1u;
    dead_256k->overwritten_seq = 10ull;
    rec = cmdbuf_trim_overflow_impl(50ull, 192ull, 7168u << 10, false);
    assert(rec == (256u << 10));
    assert(s_last_overlap_scan_frame == 50ull);

    // 5. > 64 pinned nodes overflow fallback on Pass-0 early exit: all pins must survive AND clear cleanly!
    nvn_cmdbuf_reset_overflow();
    NvnCmdBufEx many_cbs[80];
    memset(many_cbs, 0, sizeof many_cbs);
    for (int k = 0; k < 80; k++) {
        uint64_t orig = 0x30000000ull + (uint64_t)k * 0x1000ull;
        Overflow *po = add_node(orig, 0x30000000ull, 1024u, 256u, 1024u, (uint64_t)(k + 1), 10u);
        po->overwritten     = 1u;
        po->overwritten_seq = 1ull;
        many_cbs[k].active_origin      = orig;
        many_cbs[k].base.overflow_slot = 0;
        many_cbs[k].live_next          = (k + 1 < 80) ? &many_cbs[k + 1] : NULL;
    }
    Overflow *big_dead = add_node(0x31000000ull, 0x31000000ull, 600u << 10, 4096u, 4096u, 100ull, 10u);
    big_dead->overwritten     = 1u;
    big_dead->overwritten_seq = 1ull;
    s_live_cbs = &many_cbs[0];
    s_last_overlap_scan_frame = 10ull;
    rec = cmdbuf_trim_overflow_impl(50ull, 64ull, 5888u << 10, false);
    assert(rec == (600u << 10));
    assert(s_last_overlap_scan_frame == 10ull);
    for (int k = 0; k < 80; k++) {
        Overflow *po = overflow_find_origin_locked(0x30000000ull + (uint64_t)k * 0x1000ull);
        assert(po != NULL && po->pinned_slots == 0u);
    }
    s_live_cbs = NULL;
    nvn_cmdbuf_reset_overflow();
    g_mock_cmdbuf_total_bytes = 0u;
    g_mock_cmdbuf_free_override = false;
    g_mock_cmdbuf_free_bytes = 0u;
    printf("PASS: Pass-0 O(N) reap short-circuits Pass-1 (>=512K freed or <=soft_cap) and preserves/clears >64 pins\n");
}

static void test_w9_8m_slab_pass0_policy_and_safety(void) {
    // Wave W.9 Option A rollback: 8.0 MiB (8,192 KiB) slab -> soft_cap = 6,272 KiB, urgent = 6,784 KiB
    // (1,408 KiB headroom), fixed 150f cooldown, and NO unconditional under-cap Pass-0 early-exit
    // on periodic frames (periodic frames run Pass-1 unless Pass-0 freed >= 512 KiB or crossed <= soft_cap).
    const size_t slab_8m = 8192u << 10;
    g_mock_cmdbuf_total_bytes   = slab_8m;
    g_mock_cmdbuf_free_override = false;
    g_mock_cmdbuf_free_bytes    = 0u;

    uint32_t soft = 0u, urgent = 0u;
    cmdbuf_trim_watermarks(&soft, &urgent);
    assert(soft == (6272u << 10));
    assert(urgent == (6784u << 10));
    assert(nvn_cmdbuf_urgent_trim_bytes() == (size_t)(6784u << 10));
    assert(slab_8m - urgent == (1408u << 10));

    // A1. Non-periodic frame (133, last scan 128 -> < 30f and (133 & 31) != 0) under soft_cap
    //     (5,800 KiB <= 6,272 KiB) with healthy slab_free (2,392 KiB >= 1,024 KiB) and 0 bytes freed:
    //     !need_scan_now -> Pass-1 MUST be skipped while pins survive and clear cleanly!
    nvn_cmdbuf_reset_overflow();
    s_last_overlap_scan_frame = 128ull;
    add_node(0x10000000ull, 0x10000000ull, 5593u << 10, 4096u, 4096u, 1ull, 100u);
    Overflow *ring_old = add_node(0x20000100ull, 0x20000000ull, 64u << 10, 256u, 1024u, 2ull, 100u);
    add_node(0x20000000ull, 0x20000000ull, 64u << 10, 512u, 1024u, 10ull, 120u);
    Overflow *pinned_ovw = add_node(0x12000000ull, 0x12000000ull, 79u << 10, 4096u, 4096u, 3ull, 100u);
    pinned_ovw->overwritten     = 1u;
    pinned_ovw->overwritten_seq = 10ull;
    NvnCmdBufEx cbx;
    memset(&cbx, 0, sizeof cbx);
    cbx.active_origin      = pinned_ovw->origin;
    cbx.base.overflow_slot = 0;
    s_live_cbs             = &cbx;
    assert(nvn_cmdbuf_overflow_bytes() == (5800u << 10));

    uint32_t rec = cmdbuf_trim_overflow_impl(50ull, 133ull, soft, false);
    assert(rec == 0u);
    assert(s_last_overlap_scan_frame == 128ull); // Pass-1 SKIPPED on non-periodic under-cap frame!
    assert(ring_old->overwritten == 0u);
    assert(overflow_find_origin_locked(pinned_ovw->origin) == pinned_ovw);
    assert_all_pins_cleared();

    // A2. Periodic frame (160, (160 & 31) == 0 and >= 128 + 30) at same 5,800 KiB <= soft_cap
    //     with healthy slab_free and 0 bytes freed in Pass-0:
    //     NO unconditional Pass-0 early-exit -> Pass-1 MUST RUN and reap unmarked ring_old!
    rec = cmdbuf_trim_overflow_impl(50ull, 160ull, soft, false);
    assert(rec == (64u << 10));
    assert(s_last_overlap_scan_frame == 160ull); // Pass-1 RAN!
    assert(overflow_find_origin_locked(0x20000100ull) == NULL);
    assert(overflow_find_origin_locked(pinned_ovw->origin) == pinned_ovw);
    assert_all_pins_cleared();

    // B. Memory safety: non-periodic frame under soft_cap with critically low slab_free (1,023 KiB < 1,024 KiB)
    //    MUST run Pass-1 overlap sort/reap!
    add_node(0x20000180ull, 0x20000000ull, 64u << 10, 256u, 1024u, 2ull, 100u);
    g_mock_cmdbuf_free_override = true;
    g_mock_cmdbuf_free_bytes    = 1023u << 10;
    rec = cmdbuf_trim_overflow_impl(50ull, 165ull, soft, false);
    assert(rec == (64u << 10));
    assert(s_last_overlap_scan_frame == 165ull); // Pass-1 RAN!
    assert(overflow_find_origin_locked(0x20000180ull) == NULL);
    assert(overflow_find_origin_locked(pinned_ovw->origin) == pinned_ovw);
    assert_all_pins_cleared();
    s_live_cbs = NULL;
    g_mock_cmdbuf_free_override = false;

    // C. Memory safety: overflow > soft_cap (6,428 KiB > 6,272 KiB) with healthy slab_free (>= 1,024 KiB)
    //    and 0 bytes freed in Pass-0 MUST run Pass-1 and reap unmarked overlapping node!
    nvn_cmdbuf_reset_overflow();
    s_last_overlap_scan_frame = 200ull;
    add_node(0x10000000ull, 0x10000000ull, 6300u << 10, 4096u, 4096u, 1ull, 100u);
    add_node(0x20000100ull, 0x20000000ull, 64u << 10, 256u, 1024u, 2ull, 100u);
    add_node(0x20000000ull, 0x20000000ull, 64u << 10, 512u, 1024u, 10ull, 120u);
    rec = cmdbuf_trim_overflow_impl(50ull, 205ull, soft, false);
    assert(rec == (64u << 10));
    assert(s_last_overlap_scan_frame == 205ull);
    assert(overflow_find_origin_locked(0x20000100ull) == NULL);
    assert_all_pins_cleared();

    // D. Memory safety: aggressive == true (OOM/reclaim) MUST run Pass-1 even when <= soft_cap and slab_free >= 1,024 KiB!
    nvn_cmdbuf_reset_overflow();
    s_last_overlap_scan_frame = 300ull;
    add_node(0x10000000ull, 0x10000000ull, 5500u << 10, 4096u, 4096u, 1ull, 100u);
    add_node(0x20000100ull, 0x20000000ull, 64u << 10, 256u, 1024u, 2ull, 100u);
    add_node(0x20000000ull, 0x20000000ull, 64u << 10, 512u, 1024u, 10ull, 120u);
    rec = cmdbuf_trim_overflow_impl(50ull, 305ull, 64u << 10, true);
    assert(rec == (64u << 10));
    assert(s_last_overlap_scan_frame == 305ull);
    assert(overflow_find_origin_locked(0x20000100ull) == NULL);
    assert_all_pins_cleared();

    // E. Urgent escalation gate (cmdbuf_trim_is_urgent) for 8.0 MiB slab and host (cb_tot == 0):
    assert(!cmdbuf_trim_is_urgent(5800u << 10, soft, urgent, slab_8m, 2392u << 10)); // steady state -> NOT urgent
    assert(!cmdbuf_trim_is_urgent(6272u << 10, soft, urgent, slab_8m, 1024u << 10)); // exact soft_cap & 1 MiB free -> NOT urgent
    assert(!cmdbuf_trim_is_urgent(6500u << 10, soft, urgent, slab_8m, 1500u << 10)); // hysteresis band -> NOT urgent
    assert( cmdbuf_trim_is_urgent(6785u << 10, soft, urgent, slab_8m, 1500u << 10)); // > urgent -> URGENT
    assert( cmdbuf_trim_is_urgent(5800u << 10, soft, urgent, slab_8m, 1023u << 10)); // < 1 MiB free -> URGENT
    assert(!cmdbuf_trim_is_urgent(4096u << 10, 5120u << 10, 5632u << 10, 0u, 0u));   // host/no-slab under cap -> NOT urgent
    assert( cmdbuf_trim_is_urgent(6000u << 10, 5120u << 10, 5632u << 10, 0u, 0u));   // host/no-slab > urgent -> URGENT

    nvn_cmdbuf_reset_overflow();
    g_mock_cmdbuf_total_bytes   = 0u;
    g_mock_cmdbuf_free_override = false;
    g_mock_cmdbuf_free_bytes    = 0u;
    printf("PASS: W.9 Option A 8.0M slab (8192K -> 6272/6784K) periodic Pass-1, non-periodic skip, and urgent/safety gates verified\n");
}

static uint32_t xorshift32(uint32_t *st) {
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static void verify_sort_pattern(uint32_t n, int mode) {
    Overflow   *nodes = (Overflow *)calloc(n ? n : 1u, sizeof(Overflow));
    OvfTrimKey *keys  = (OvfTrimKey *)calloc(n ? n : 1u, sizeof(OvfTrimKey));
    assert(nodes && keys);
    uint32_t rng = 0x12345678u ^ (n * 2654435761u) ^ (uint32_t)(mode * 97);
    uint64_t sum_before = 0ull;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t v = 0u;
        switch (mode) {
        case 0: v = 0x04000000u + i * 64u; break;                                   // sorted
        case 1: v = 0x37000000u - i * 64u; break;                                   // reverse
        case 2: v = 0x10000000u; break;                                             // all equal
        case 3: v = (i & 1u) ? (0x20000000u + i * 16u) : (0x20000000u - i * 16u); break; // organ-pipe
        case 4: v = 0x05000000u + (i % 7u) * 1024u; break;                          // few unique
        case 5: v = (i < n / 2u) ? (0x08000000u + (i * 2u) * 16u)
                                 : (0x08000000u + ((i - n / 2u) * 2u + 1u) * 16u); break; // anti-qsort interleaved
        default: v = xorshift32(&rng); break;                                       // random full 32-bit
        }
        nodes[i].origin   = (uint64_t)v;
        keys[i].origin_lo = v;
        keys[i].o         = &nodes[i];
        sum_before       += (uint64_t)(uintptr_t)&nodes[i];
    }

    ovf_trim_introsort_u32(keys, n);

    uint64_t sum_after = 0ull;
    for (uint32_t i = 0; i < n; i++) {
        assert(keys[i].o >= nodes && keys[i].o < nodes + n);
        assert((uint32_t)keys[i].o->origin == keys[i].origin_lo);
        if (i > 0u) {
            assert(keys[i - 1u].origin_lo <= keys[i].origin_lo);
        }
        sum_after += (uint64_t)(uintptr_t)keys[i].o;
    }
    assert(sum_before == sum_after);
    free(keys);
    free(nodes);
}

static void test_sort_correctness_and_hi64_and_dyn_keys(void) {
    const uint32_t lens[] = { 0u, 1u, 2u, 3u, 15u, 16u, 17u, 18u, 31u, 32u, 33u, 257u, 4096u };
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        for (int mode = 0; mode < 7; mode++) {
            verify_sort_pattern(lens[li], mode);
        }
    }

    // End-to-end > 4 GiB origin fallback (any_hi == true):
    // Same lower 32 bits (0x20000000) in two distinct 64-bit address windows must NOT falsely collide,
    // while genuine overlap in the upper >4 GiB window MUST still be detected and reaped!
    nvn_cmdbuf_reset_overflow();
    Overflow *lo_node  = add_node(0x0000000120000000ull, 0x0000000120000000ull, 4096u, 2048u, 4096u, 10ull, 100u);
    Overflow *hi_old   = add_node(0x0000000220000200ull, 0x0000000220000000ull, 4096u, 512u,  4096u, 5ull,  100u);
    Overflow *hi_new   = add_node(0x0000000220000000ull, 0x0000000220000000ull, 4096u, 1024u, 4096u, 20ull, 120u);
    (void)hi_old;
    uint32_t rec = cmdbuf_trim_overflow_impl(100ull, 128ull, 0u, false);
    assert(rec == 4096u);
    assert(overflow_find_origin_locked(0x0000000120000000ull) == lo_node && lo_node->overwritten == 0u);
    assert(overflow_find_origin_locked(0x0000000220000200ull) == NULL);
    assert(overflow_find_origin_locked(0x0000000220000000ull) == hi_new && hi_new->overwritten == 0u);

    // End-to-end > OVERFLOW_TRIM_ARR_CAP (9,000 nodes -> dyn_keys malloc path):
    // Add 9,000 non-overlapping nodes + 1 overlapped node -> must find & reap the overlapped node cleanly!
    nvn_cmdbuf_reset_overflow();
    for (uint32_t k = 0u; k < 9000u; k++) {
        uint64_t orig = 0x04000000ull + (uint64_t)k * 0x400ull;
        add_node(orig, 0x04000000ull, 256u, 256u, 512u, (uint64_t)(k + 1u), 100u);
    }
    add_node(0x04000080ull, 0x04000000ull, 4096u, 128u, 256u, 1ull, 50u);       // older, overlapped by k=0 ([0x04000000, +0x100))
    Overflow *k0 = overflow_find_origin_locked(0x04000000ull);
    assert(k0 != NULL);
    k0->alloc_seq = 99999ull;
    rec = cmdbuf_trim_overflow_impl(100ull, 128ull, 0u, false);
    assert(rec == 4096u);
    assert(overflow_find_origin_locked(0x04000080ull) == NULL);
    assert(s_overflow_count == 9000u);
    nvn_cmdbuf_reset_overflow();
    printf("PASS: OvfTrimKey introsort (u32), >4GiB heapsort fallback (u64), and >8192 dyn_keys verified\n");
}

static int legacy_cmp_ptr(const void *a, const void *b) {
    const Overflow *oa = *(const Overflow * const *)a;
    const Overflow *ob = *(const Overflow * const *)b;
    if (oa->origin < ob->origin) return -1;
    if (oa->origin > ob->origin) return  1;
    return 0;
}

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void bench_introsort_vs_qsort(void) {
    const uint32_t N = 6000u;
    const uint32_t ITERS = 40u;
    Overflow **ptrs = (Overflow **)malloc(N * sizeof(Overflow *));
    Overflow **work_p = (Overflow **)malloc(N * sizeof(Overflow *));
    OvfTrimKey *keys = (OvfTrimKey *)malloc(N * sizeof(OvfTrimKey));
    OvfTrimKey *work_k = (OvfTrimKey *)malloc(N * sizeof(OvfTrimKey));
    assert(ptrs && work_p && keys && work_k);
    uint32_t rng = 0xCAFEBABEu;
    for (uint32_t i = 0; i < N; i++) {
        // Scatter individual heap allocations to mirror real MEM2 Overflow nodes
        Overflow *o = (Overflow *)calloc(1, sizeof(Overflow));
        assert(o != NULL);
        o->origin = 0x03200000ull + (uint64_t)(xorshift32(&rng) & 0x2FFFFFF0u);
        ptrs[i] = o;
        keys[i].origin_lo = (uint32_t)o->origin;
        keys[i].o = o;
    }

    uint64_t t0 = mono_ns();
    for (uint32_t it = 0; it < ITERS; it++) {
        memcpy(work_p, ptrs, N * sizeof(Overflow *));
        qsort(work_p, N, sizeof(Overflow *), legacy_cmp_ptr);
    }
    uint64_t qsort_ns = mono_ns() - t0;

    uint64_t t1 = mono_ns();
    for (uint32_t it = 0; it < ITERS; it++) {
        memcpy(work_k, keys, N * sizeof(OvfTrimKey));
        ovf_trim_introsort_u32(work_k, N);
    }
    uint64_t intro_ns = mono_ns() - t1;

    // Verify exact order equivalence
    for (uint32_t i = 0; i < N; i++) {
        assert((uint64_t)work_k[i].origin_lo == work_p[i]->origin);
    }
    double q_us = (double)qsort_ns / (double)(ITERS * 1000u);
    double i_us = (double)intro_ns / (double)(ITERS * 1000u);
    printf("BENCH (N=%u, %u iters): qsort_ptr=%.1f us vs introsort_key=%.1f us (%.2fx faster on host)\n",
           N, ITERS, q_us, i_us, i_us > 0.0 ? (q_us / i_us) : 0.0);

    for (uint32_t i = 0; i < N; i++) free(ptrs[i]);
    free(work_k);
    free(keys);
    free(work_p);
    free(ptrs);
}

int main(void) {
    test_dynamic_watermarks();
    test_pass0_skips_overlap_scan_non_aggressive();
    test_w9_8m_slab_pass0_policy_and_safety();
    test_sort_correctness_and_hi64_and_dyn_keys();
    bench_introsort_vs_qsort();
    return 0;
}
'''


def verify_source_contracts() -> None:
    plat = (ROOT / "runtime/core/wiiu_platform.c").read_text(encoding="utf-8")
    cmdbuf_init = between(plat, "bool wiiu_mem2_cmdbuf_init(", "void *wiiu_mem2_cmdbuf_alloc(")
    assert "8192u * 1024u" in cmdbuf_init, "wiiu_mem2_cmdbuf_init must target 8.0 MiB (8192 KiB)"
    assert "9216u * 1024u" not in cmdbuf_init, "wiiu_mem2_cmdbuf_init must not retain 9.0 MiB target"
    assert "10752u * 1024u" not in cmdbuf_init, "wiiu_mem2_cmdbuf_init must not retain 10.5 MiB target"
    trim_ovf = between(CMD, "void nvn_cmdbuf_trim_overflow(", "size_t nvn_cmdbuf_reclaim_mem2(")
    assert "uint32_t norm_cd     = 150u;" in trim_ovf, (
        "nvn_cmdbuf_trim_overflow must use fixed 150f cooldown (W.9 Option A)"
    )
    assert "cmdbuf_trim_norm_cooldown_frames" not in CMD, (
        "cmdbuf.c must not retain variable 450f W.10 cooldown helper"
    )
    pass0_gate = between(CMD, "if (trim_pass == 0) {", "if (skip_pass1) {")
    assert "if (enough_reclaimed || brought_below_soft || !need_scan_now)" in pass0_gate, (
        "Pass-0 must not unconditionally early-exit Pass-1 on periodic frames"
    )
    movie_rt = between(plat, "void *wiiu_mem2_movie_alloc_rt(", "void *wiiu_mem2_movie_alloc_strict(")
    assert "wiiu_mem2_movie_alloc_only_dir(size, align, size >= (1536u << 10))" in movie_rt, (
        "wiiu_mem2_movie_alloc_rt must apply >= 1536 KiB head/tail segregation"
    )
    seqcst_store = between(CMD, "ovf_atomic_store_seqcst_u32(", "static inline void ovf_atomic_store_rel_u32(")
    assert "lwarx  %0, 0, %2" in seqcst_store and "stwcx. %3, 0, %2" in seqcst_store, (
        "ovf_atomic_store_seqcst_u32 must use rA==0 lwarx/stwcx. for Cemu 2.6 Dekker safety"
    )
    assert "noinline" in CMD[CMD.index("ovf_atomic_store_seqcst_u32") - 64 : CMD.index("ovf_atomic_store_seqcst_u32")], (
        "ovf_atomic_store_seqcst_u32 must be noinline on __WIIU__"
    )
    print("PASS: source contracts (W.9 Option A 8.0M cmdbuf slab, fixed 150f cooldown, no Pass-0 early-exit, movie_rt 1536K head/tail, noinline rA=0 Dekker store) verified")


def main() -> int:
    verify_source_contracts()
    with tempfile.TemporaryDirectory(prefix="acnh-trim-storm-") as td:
        td_path = Path(td)
        src = td_path / "test_trim_storm.c"
        mock_slab = td_path / "mock_slab.c"
        src.write_text(PRE + TYPES + FUNC + TESTS, encoding="utf-8")
        mock_slab.write_text(
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            "extern uint32_t nvn_cmdbuf_overflow_bytes(void);\n"
            "size_t g_mock_cmdbuf_total_bytes = 0u;\n"
            "bool   g_mock_cmdbuf_free_override = false;\n"
            "size_t g_mock_cmdbuf_free_bytes = 0u;\n"
            "size_t wiiu_mem2_cmdbuf_total_bytes(void) { return g_mock_cmdbuf_total_bytes; }\n"
            "size_t wiiu_mem2_cmdbuf_free_approx(void) {\n"
            "    if (g_mock_cmdbuf_free_override) return g_mock_cmdbuf_free_bytes;\n"
            "    uint32_t used = nvn_cmdbuf_overflow_bytes();\n"
            "    return (g_mock_cmdbuf_total_bytes > (size_t)used)\n"
            "         ? (g_mock_cmdbuf_total_bytes - (size_t)used) : 0u;\n"
            "}\n",
            encoding="utf-8",
        )
        passes = [
            ("std-O2", ["-std=c11", "-O2", "-Wall", "-Wextra", "-Wno-unused-function", "-Werror"], {}),
            (
                "TSan",
                [
                    "-std=c11",
                    "-O1",
                    "-g",
                    "-fno-omit-frame-pointer",
                    "-fsanitize=thread",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-function",
                    "-Werror",
                ],
                {"TSAN_OPTIONS": "halt_on_error=1:second_deadlock_stack=1:detect_deadlocks=1"},
            ),
            (
                "ASan+UBSan",
                [
                    "-std=c11",
                    "-O1",
                    "-g",
                    "-fno-omit-frame-pointer",
                    "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all",
                    "-Wall",
                    "-Wextra",
                    "-Wno-unused-function",
                    "-Werror",
                ],
                {
                    "ASAN_OPTIONS": "abort_on_error=1:detect_stack_use_after_return=1",
                    "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
                },
            ),
        ]
        for name, flags, extra_env in passes:
            exe = td_path / f"test_{name.lower().replace('+', '_').replace('-', '_')}"
            subprocess.run(
                ["clang", *flags, str(src), str(mock_slab), "-o", str(exe), "-lpthread"],
                check=True,
            )
            env = os.environ.copy()
            env.update(extra_env)
            print(f"=== [{name}] test_cmdbuf_trim_storm ===")
            subprocess.run([str(exe)], env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
