// Stage 3 Shadow HLE Differential Oracle & World-State Probes.
// Compiled into standalone build/acnh_oracle via Makefile.oracle (-DACNH_SHADOW_ORACLE=1).
// Zero overhead / compiled out on Wii U (__WIIU__).
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cpu.h"
#include "rt.h"

#ifdef ACNH_SHADOW_ORACLE
// Per-thread HLE bypass flag (defined in dispatch.c under #ifdef ACNH_SHADOW_ORACLE).
// When non-zero, rt_dispatch / dispatch_slow / dispatch_resolve_static / rt_hook
// skip all HLE overrides, dcache entries, and hooks so pure recompiled Switch code runs.
extern __thread int g_oracle_bypass_hle;

// Query g_override_ht[] directly without going through dcache.
HostFn   dispatch_lookup_override(uint64_t guest_addr);
uint32_t dispatch_override_count(void);

// Temporary synthetic callback mocks used during isolated differential testing
// (e.g. FieldReachableArea::calc obstacle grid predicate).
void oracle_mock_set(uint64_t guest_addr, HostFn fn);
void oracle_mock_clear_all(void);
#endif

typedef struct OracleCaseStats {
    const char *suite;
    const char *name;
    uint64_t    guest_va;
    uint64_t    iters;
    uint64_t    mismatches;
    uint32_t    max_ulp;
    double      elapsed_sec;
    bool        used_ref_fallback;
} OracleCaseStats;

typedef struct OracleFuzzSummary {
    uint32_t total_cases;
    uint64_t total_calls;
    uint64_t total_mismatches;
    double   total_sec;
    double   calls_per_sec;
} OracleFuzzSummary;

// 6 World-State Probe APIs (safe both on live booted world and freshly loaded static image).
// Each writes a valid JSON object into buf (NUL-terminated) and returns bytes written (or -1 on error).
int oracle_probe_fldunit(char *buf, size_t cap);
int oracle_probe_bfs(char *buf, size_t cap);
int oracle_probe_pbc(char *buf, size_t cap);
int oracle_probe_eventflow(char *buf, size_t cap);
int oracle_probe_save(char *buf, size_t cap);
int oracle_probe_audio(char *buf, size_t cap);

// Combined structured JSON summary of all 6 World-State Probes.
int oracle_probe_all_json(char *buf, size_t cap);
