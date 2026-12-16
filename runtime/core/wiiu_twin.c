// Wii U Hardware-Twin runtime module:
//   1. Realistic Cemu-ONLY Wii U I/O & GPU-retire timing simulation, hard-disabled on
//      real Wii U hardware (is_cemu == false) so an SD acnh_mem.cfg can never slow retail.
//   2. Zero-barrier (__ATOMIC_RELAXED, 0 lwsync/hwsync/sync/isync, 0 BAD_LWARX,
//      0 LWARX_ADDI_R0) [ACNH/TWIN] invisible-penalty telemetry emitted every 300 frames.
#if !defined(__WIIU__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "wiiu_twin.h"

#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __WIIU__
#include "wiiu_platform.h"
#include <coreinit/thread.h>
#include <coreinit/time.h>
#else
#include <time.h>
#endif

// ============================================================================
// Constants & Clamp Bounds
// ============================================================================

#define WIIU_TWIN_IO_MBPS_MAX          200u
#define WIIU_TWIN_IO_SEEK_US_MAX       50000u
#define WIIU_TWIN_IO_READ_MIN_US       50u
#define WIIU_TWIN_IO_READ_MAX_US       250000u

#define WIIU_TWIN_GPU_RETIRE_US_MAX    33000u
#define WIIU_TWIN_GPU_BASE_US_DEFAULT  3500u
#define WIIU_TWIN_GPU_BASE_US_MAX      15000u
#define WIIU_TWIN_GPU_MAX_US_DEFAULT   22000u
#define WIIU_TWIN_GPU_MAX_US_MIN       4000u
#define WIIU_TWIN_GPU_MAX_US_MAX       33000u
#define WIIU_TWIN_GPU_MIN_SLEEP_US     50u
#define WIIU_TWIN_GPU_REF_DRAWS        750ull

#define WIIU_TWIN_EMIT_INTERVAL        300u

// ============================================================================
// Espresso PPC32 / Host Strictly-Relaxed Atomic Primitives
//   - Guaranteed ZERO lwsync / hwsync / sync / isync barriers
//   - Guaranteed rA == 0 on all lwarx / stwcx. instructions (0 BAD_LWARX)
//   - Guaranteed "=&b" (r1..r31) + `add` (never `addi`) (0 LWARX_ADDI_R0)
// ============================================================================

static inline uint32_t twin_atomic_load32_relaxed(const volatile uint32_t *ptr) {
#ifdef __WIIU__
    return *ptr;
#else
    return __atomic_load_n(ptr, __ATOMIC_RELAXED);
#endif
}

static inline void twin_atomic_store32_relaxed(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    *ptr = val;
#else
    __atomic_store_n(ptr, val, __ATOMIC_RELAXED);
#endif
}

static inline uint32_t twin_atomic_fetch_add32_relaxed(volatile uint32_t *ptr, uint32_t delta) {
#ifdef __WIIU__
    uint32_t old, tmp;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %3\n\t"
        "   add    %1, %0, %4\n\t"
        "   stwcx. %1, 0, %3\n\t"
        "   bne-   1b"
        : "=&b"(old), "=&b"(tmp), "+m"(*ptr)
        : "b"(ptr), "r"(delta)
        : "cc", "memory"
    );
    return old;
#else
    return __atomic_fetch_add(ptr, delta, __ATOMIC_RELAXED);
#endif
}

static inline uint32_t twin_atomic_exchange32_relaxed(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    uint32_t old;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n\t"
        "   stwcx. %3, 0, %2\n\t"
        "   bne-   1b"
        : "=&b"(old), "+m"(*ptr)
        : "b"(ptr), "r"(val)
        : "cc", "memory"
    );
    return old;
#else
    return __atomic_exchange_n(ptr, val, __ATOMIC_RELAXED);
#endif
}

static inline void twin_atomic_max32_relaxed(volatile uint32_t *ptr, uint32_t val) {
    if (twin_atomic_load32_relaxed(ptr) >= val) {
        return;
    }
#ifdef __WIIU__
    uint32_t cur;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n\t"
        "   cmplw  %0, %3\n\t"
        "   bge-   2f\n\t"
        "   stwcx. %3, 0, %2\n\t"
        "   bne-   1b\n\t"
        "2:"
        : "=&b"(cur), "+m"(*ptr)
        : "b"(ptr), "r"(val)
        : "cc", "memory"
    );
#else
    uint32_t cur = __atomic_load_n(ptr, __ATOMIC_RELAXED);
    while (val > cur) {
        if (__atomic_compare_exchange_n(ptr, &cur, val, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
#endif
}

// ============================================================================
// Globals, Config State & Cache-Line-Isolated Relaxed Window Counters
// ============================================================================

// Read-mostly flags isolated from hot counter cache lines (Espresso L1d = 32 B)
volatile uint32_t g_wiiu_twin_timing_active    __attribute__((aligned(32))) = 0u;
volatile uint32_t g_wiiu_twin_telemetry_active                              = 1u;

typedef struct WiiuTwinInternalCfg {
    uint32_t io_mbps;
    uint32_t io_seek_us;
    uint32_t gpu_retire_us;
    uint32_t gpu_base_us;
    uint32_t gpu_max_us;
    bool     finalized;
    bool     is_cemu;
} WiiuTwinInternalCfg;

static WiiuTwinInternalCfg s_cfg = {
    .io_mbps       = 0u,
    .io_seek_us    = 0u,
    .gpu_retire_us = 0u,
    .gpu_base_us   = WIIU_TWIN_GPU_BASE_US_DEFAULT,
    .gpu_max_us    = WIIU_TWIN_GPU_MAX_US_DEFAULT,
    .finalized     = false,
    .is_cemu       = false,
};

// Cache-line-partitioned (32B Espresso L1d lines) to avoid Core 0 / Core 1 / Core 2 false sharing
typedef struct __attribute__((aligned(32))) WiiuTwinCountersCore0A {
    volatile uint32_t trims;
    volatile uint32_t trim_us;
    volatile uint32_t dcf_count;
    volatile uint32_t dcf_kb;
    volatile uint32_t dcf_rem;
    volatile uint32_t dcs_count;
    volatile uint32_t dcs_kb;
    volatile uint32_t dcs_rem;
} WiiuTwinCountersCore0A;

typedef struct __attribute__((aligned(32))) WiiuTwinCountersCore0B {
    volatile uint32_t vbo_ev;
    volatile uint32_t tex_ev;
    volatile uint32_t sim_gpu_us;
    volatile uint32_t trim_freed_kb;
    volatile uint32_t trim_freed_rem;
    volatile uint32_t last_emit_frame;
    volatile uint32_t window_calls;
    uint32_t          pad0;
} WiiuTwinCountersCore0B;

typedef struct __attribute__((aligned(32))) WiiuTwinCountersCore1 {
    volatile uint32_t fifo_w;
    volatile uint32_t fifo_max_us;
    volatile uint32_t uib_n;
    volatile uint32_t uib_ms;
    uint32_t          pad[4];
} WiiuTwinCountersCore1;

typedef struct __attribute__((aligned(32))) WiiuTwinCountersCore2 {
    volatile uint32_t tbl_ev;
    volatile uint32_t sim_io_us;
    uint32_t          pad[6];
} WiiuTwinCountersCore2;

static WiiuTwinCountersCore0A s_c0a;
static WiiuTwinCountersCore0B s_c0b;
static WiiuTwinCountersCore1  s_c1;
static WiiuTwinCountersCore2  s_c2;

#ifndef __WIIU__
static WiiuTwinTimeFn    s_test_time_cb  = NULL;
static WiiuTwinSleepUsFn s_test_sleep_cb = NULL;
static WiiuTwinLogFn     s_test_log_cb   = NULL;

void wiiu_twin_set_test_hooks(WiiuTwinTimeFn time_fn,
                              WiiuTwinSleepUsFn sleep_fn,
                              WiiuTwinLogFn log_fn) {
    s_test_time_cb  = time_fn;
    s_test_sleep_cb = sleep_fn;
    s_test_log_cb   = log_fn;
}

void wiiu_twin_reset_for_test(void) {
    twin_atomic_store32_relaxed(&g_wiiu_twin_timing_active, 0u);
    twin_atomic_store32_relaxed(&g_wiiu_twin_telemetry_active, 1u);
    s_cfg.io_mbps       = 0u;
    s_cfg.io_seek_us    = 0u;
    s_cfg.gpu_retire_us = 0u;
    s_cfg.gpu_base_us   = WIIU_TWIN_GPU_BASE_US_DEFAULT;
    s_cfg.gpu_max_us    = WIIU_TWIN_GPU_MAX_US_DEFAULT;
    s_cfg.finalized     = false;
    s_cfg.is_cemu       = false;
    memset(&s_c0a, 0, sizeof(s_c0a));
    memset(&s_c0b, 0, sizeof(s_c0b));
    memset(&s_c1,  0, sizeof(s_c1));
    memset(&s_c2,  0, sizeof(s_c2));
    s_test_time_cb  = NULL;
    s_test_sleep_cb = NULL;
    s_test_log_cb   = NULL;
}
#endif

// ============================================================================
// Platform Time, Yielding Sleep & Logging Helpers
// ============================================================================

static uint64_t twin_time_ns(void) {
#ifdef __WIIU__
    return wiiu_time_ns();
#else
    if (s_test_time_cb) {
        return s_test_time_cb();
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

static void twin_sleep_us(uint32_t us) {
    if (us == 0u) return;
#ifdef __WIIU__
    // Properly yields the Espresso core via Cafe OS scheduler (never busy-spins)
    OSTime ticks = (OSTime)OSMicrosecondsToTicks(us);
    if (ticks <= 0) ticks = 1;
    OSSleepTicks(ticks);
#else
    if (s_test_sleep_cb) {
        s_test_sleep_cb(us);
        return;
    }
    struct timespec ts;
    ts.tv_sec  = (time_t)(us / 1000000u);
    ts.tv_nsec = (long)((us % 1000000u) * 1000u);
    nanosleep(&ts, NULL);
#endif
}

static void twin_log_line(const char *line) {
    if (!line) return;
#ifdef __WIIU__
    wiiu_log("%s\n", line);
#else
    if (s_test_log_cb) {
        s_test_log_cb(line);
        return;
    }
    fputs(line, stderr);
    fputc('\n', stderr);
#endif
}

// ============================================================================
// Config Parsing & Real-Wii-U Safety Finalization
// ============================================================================

static bool twin_is_ws(char c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n');
}

static bool twin_key_eq(const char *key, size_t klen, const char *lit) {
    size_t llen = strlen(lit);
    return (klen == llen && memcmp(key, lit, llen) == 0);
}

static bool twin_parse_clamped_u32(const char *val, uint32_t min_v, uint32_t max_v,
                                   uint32_t *out) {
    if (!val || !out) return false;
    while (twin_is_ws(*val)) val++;
    if (*val == '\0') return false;

    char *end = NULL;
    long long parsed = strtoll(val, &end, 10);
    if (end == val) return false;

    if (parsed < (long long)min_v) {
        *out = min_v;
    } else if (parsed > (long long)max_v) {
        *out = max_v;
    } else {
        *out = (uint32_t)parsed;
    }
    return true;
}

bool wiiu_twin_parse_cfg_line(const char *key, const char *val) {
    if (!key || !val) return false;

    while (twin_is_ws(*key)) key++;
    size_t klen = strlen(key);
    while (klen > 0u && twin_is_ws(key[klen - 1u])) klen--;
    if (klen == 0u) return false;

    uint32_t parsed = 0u;

    if (twin_key_eq(key, klen, "wiiu_twin_telemetry")) {
        if (twin_parse_clamped_u32(val, 0u, 1u, &parsed)) {
            twin_atomic_store32_relaxed(&g_wiiu_twin_telemetry_active, parsed ? 1u : 0u);
        }
        return true;
    }

    if (twin_key_eq(key, klen, "wiiu_twin_io_mbps")) {
        // Defense-in-depth: never accept timing injection after real Wii U finalization
        if (s_cfg.finalized && !s_cfg.is_cemu) return true;
        if (twin_parse_clamped_u32(val, 0u, WIIU_TWIN_IO_MBPS_MAX, &parsed)) {
            s_cfg.io_mbps = parsed;
        }
        return true;
    }

    if (twin_key_eq(key, klen, "wiiu_twin_io_seek_us")) {
        if (s_cfg.finalized && !s_cfg.is_cemu) return true;
        if (twin_parse_clamped_u32(val, 0u, WIIU_TWIN_IO_SEEK_US_MAX, &parsed)) {
            s_cfg.io_seek_us = parsed;
        }
        return true;
    }

    if (twin_key_eq(key, klen, "wiiu_twin_gpu_retire_us")) {
        if (s_cfg.finalized && !s_cfg.is_cemu) return true;
        if (twin_parse_clamped_u32(val, 0u, WIIU_TWIN_GPU_RETIRE_US_MAX, &parsed)) {
            s_cfg.gpu_retire_us = parsed;
        }
        return true;
    }

    if (twin_key_eq(key, klen, "wiiu_twin_gpu_base_us")) {
        if (twin_parse_clamped_u32(val, 0u, WIIU_TWIN_GPU_BASE_US_MAX, &parsed)) {
            s_cfg.gpu_base_us = parsed;
        }
        return true;
    }

    if (twin_key_eq(key, klen, "wiiu_twin_gpu_max_us")) {
        if (twin_parse_clamped_u32(val, WIIU_TWIN_GPU_MAX_US_MIN,
                                   WIIU_TWIN_GPU_MAX_US_MAX, &parsed)) {
            s_cfg.gpu_max_us = parsed;
        }
        return true;
    }

    return false;
}

void wiiu_twin_finalize_config(bool is_cemu) {
    s_cfg.finalized = true;
    s_cfg.is_cemu   = is_cemu;

    if (!is_cemu) {
        // CRITICAL SAFETY INVARIANT: Real Wii U hardware NEVER runs timing simulation.
        bool had_timing = (s_cfg.io_mbps != 0u ||
                           s_cfg.io_seek_us != 0u ||
                           s_cfg.gpu_retire_us != 0u);
        s_cfg.io_mbps       = 0u;
        s_cfg.io_seek_us    = 0u;
        s_cfg.gpu_retire_us = 0u;
        twin_atomic_store32_relaxed(&g_wiiu_twin_timing_active, 0u);

        if (had_timing) {
            twin_log_line("[ACNH/TWIN] real Wii U detected \xE2\x80\x94 timing simulation force-disabled");
        }
        return;
    }

    if (s_cfg.gpu_max_us < s_cfg.gpu_base_us) {
        s_cfg.gpu_max_us = s_cfg.gpu_base_us;
    }

    bool active = (s_cfg.io_mbps != 0u ||
                   s_cfg.io_seek_us != 0u ||
                   s_cfg.gpu_retire_us != 0u);
    twin_atomic_store32_relaxed(&g_wiiu_twin_timing_active, active ? 1u : 0u);

    if (active) {
        char banner[192];
        int n = snprintf(banner, sizeof(banner),
                         "[ACNH/TWIN] Cemu timing enabled: io_mbps=%u io_seek_us=%u "
                         "gpu_retire_us=%u gpu_base_us=%u gpu_max_us=%u",
                         (unsigned)s_cfg.io_mbps,
                         (unsigned)s_cfg.io_seek_us,
                         (unsigned)s_cfg.gpu_retire_us,
                         (unsigned)s_cfg.gpu_base_us,
                         (unsigned)s_cfg.gpu_max_us);
        if (n > 0) {
            twin_log_line(banner);
        }
    }
}

void wiiu_twin_get_config(WiiuTwinConfig *out) {
    if (!out) return;
    out->telemetry     = twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active);
    out->io_mbps       = s_cfg.io_mbps;
    out->io_seek_us    = s_cfg.io_seek_us;
    out->gpu_retire_us = s_cfg.gpu_retire_us;
    out->gpu_base_us   = s_cfg.gpu_base_us;
    out->gpu_max_us    = s_cfg.gpu_max_us;
    out->finalized     = s_cfg.finalized;
    out->is_cemu       = s_cfg.is_cemu;
}

// ============================================================================
// Pure Timing Calculation Helpers & Cemu-Only Sleep Injectors
// ============================================================================

uint32_t wiiu_twin_calc_io_read_us(uint32_t bytes, uint32_t io_mbps) {
    if (bytes == 0u || io_mbps == 0u) return 0u;

    uint64_t num = (uint64_t)bytes * 1000000ull;
    uint64_t den = (uint64_t)io_mbps * 1048576ull;
    uint64_t us  = num / den;

    if (us < (uint64_t)WIIU_TWIN_IO_READ_MIN_US) {
        return 0u;
    }
    if (us > (uint64_t)WIIU_TWIN_IO_READ_MAX_US) {
        return WIIU_TWIN_IO_READ_MAX_US;
    }
    return (uint32_t)us;
}

uint32_t wiiu_twin_calc_gpu_retire_us(uint32_t draws, uint32_t target_750_us,
                                      uint32_t base_us, uint32_t max_us) {
    if (target_750_us == 0u) return 0u;
    if (target_750_us <= base_us) return target_750_us;

    uint64_t span = (uint64_t)(target_750_us - base_us);
    uint64_t us   = (uint64_t)base_us + ((uint64_t)draws * span) / WIIU_TWIN_GPU_REF_DRAWS;

    if (us < (uint64_t)base_us) {
        us = (uint64_t)base_us;
    }
    if (us > (uint64_t)max_us) {
        us = (uint64_t)max_us;
    }
    return (uint32_t)us;
}

void wiiu_twin_sim_io_open_slow(void) {
    if (!twin_atomic_load32_relaxed(&g_wiiu_twin_timing_active) || !s_cfg.is_cemu) {
        return;
    }
    uint32_t seek_us = s_cfg.io_seek_us;
    if (seek_us == 0u) return;

    twin_sleep_us(seek_us);
    if (twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) != 0u) {
        twin_atomic_fetch_add32_relaxed(&s_c2.sim_io_us, seek_us);
    }
}

void wiiu_twin_sim_io_read_slow(uint32_t bytes) {
    if (!twin_atomic_load32_relaxed(&g_wiiu_twin_timing_active) || !s_cfg.is_cemu) {
        return;
    }
    uint32_t mbps = s_cfg.io_mbps;
    if (mbps == 0u || bytes == 0u) return;

    uint32_t delay_us = wiiu_twin_calc_io_read_us(bytes, mbps);
    if (delay_us == 0u) return;

    twin_sleep_us(delay_us);
    if (twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) != 0u) {
        twin_atomic_fetch_add32_relaxed(&s_c2.sim_io_us, delay_us);
    }
}

void wiiu_twin_sim_gpu_retire_slow(uint32_t draws, uint64_t submit_ns) {
    if (!twin_atomic_load32_relaxed(&g_wiiu_twin_timing_active) || !s_cfg.is_cemu) {
        return;
    }
    uint32_t target_cfg = s_cfg.gpu_retire_us;
    if (target_cfg == 0u) return;

    uint32_t target_us = wiiu_twin_calc_gpu_retire_us(draws, target_cfg,
                                                       s_cfg.gpu_base_us, s_cfg.gpu_max_us);
    if (target_us == 0u) return;

    uint32_t rem_us = target_us;
    if (submit_ns != 0ull) {
        uint64_t now_ns = twin_time_ns();
        uint64_t elapsed_us = (now_ns > submit_ns) ? ((now_ns - submit_ns) / 1000ull) : 0ull;
        if (elapsed_us >= (uint64_t)target_us) {
            return;
        }
        rem_us = (uint32_t)((uint64_t)target_us - elapsed_us);
    }

    if (rem_us < WIIU_TWIN_GPU_MIN_SLEEP_US) {
        return;
    }

    twin_sleep_us(rem_us);
    if (twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) != 0u) {
        twin_atomic_fetch_add32_relaxed(&s_c0b.sim_gpu_us, rem_us);
    }
}

// ============================================================================
// Zero-Barrier Invisible-Penalty Telemetry Counters
// ============================================================================

static inline void twin_add_bytes_kb_relaxed(volatile uint32_t *kb_ctr,
                                             volatile uint32_t *rem_ctr,
                                             uint32_t bytes) {
    uint32_t kb  = bytes >> 10;
    uint32_t rem = bytes & 1023u;
    if (kb != 0u) {
        twin_atomic_fetch_add32_relaxed(kb_ctr, kb);
    }
    if (rem != 0u) {
        twin_atomic_fetch_add32_relaxed(rem_ctr, rem);
    }
}

void wiiu_twin_note_cmdbuf_trim(uint32_t elapsed_us, uint32_t freed_bytes) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0)) {
        return;
    }
    twin_atomic_fetch_add32_relaxed(&s_c0a.trims, 1u);
    if (elapsed_us != 0u) {
        twin_atomic_fetch_add32_relaxed(&s_c0a.trim_us, elapsed_us);
    }
    if (freed_bytes != 0u) {
        twin_add_bytes_kb_relaxed(&s_c0b.trim_freed_kb, &s_c0b.trim_freed_rem, freed_bytes);
    }
}

void wiiu_twin_note_dcflush(uint32_t bytes) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0)) {
        return;
    }
    twin_atomic_fetch_add32_relaxed(&s_c0a.dcf_count, 1u);
    if (bytes != 0u) {
        twin_add_bytes_kb_relaxed(&s_c0a.dcf_kb, &s_c0a.dcf_rem, bytes);
    }
}

void wiiu_twin_note_dcstore(uint32_t bytes) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0)) {
        return;
    }
    twin_atomic_fetch_add32_relaxed(&s_c0a.dcs_count, 1u);
    if (bytes != 0u) {
        twin_add_bytes_kb_relaxed(&s_c0a.dcs_kb, &s_c0a.dcs_rem, bytes);
    }
}

void wiiu_twin_note_fifo_pending_wait(uint32_t wait_us) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0)) {
        return;
    }
    twin_atomic_fetch_add32_relaxed(&s_c1.fifo_w, 1u);
    if (wait_us != 0u) {
        twin_atomic_max32_relaxed(&s_c1.fifo_max_us, wait_us);
    }
}

void wiiu_twin_note_rom_table_evict(void) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0)) {
        return;
    }
    twin_atomic_fetch_add32_relaxed(&s_c2.tbl_ev, 1u);
}

void wiiu_twin_note_vbo_evict(uint32_t count) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0) ||
        count == 0u) {
        return;
    }
    twin_atomic_fetch_add32_relaxed(&s_c0b.vbo_ev, count);
}

void wiiu_twin_note_tex_evict(uint32_t count) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0) ||
        count == 0u) {
        return;
    }
    twin_atomic_fetch_add32_relaxed(&s_c0b.tex_ev, count);
}

void wiiu_twin_note_ui_boost(uint32_t duration_ms) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0)) {
        return;
    }
    twin_atomic_fetch_add32_relaxed(&s_c1.uib_n, 1u);
    if (duration_ms != 0u) {
        twin_atomic_fetch_add32_relaxed(&s_c1.uib_ms, duration_ms);
    }
}

// ============================================================================
// Periodic 300-Frame [ACNH/TWIN] Window Drain & Formatting
// ============================================================================

int wiiu_twin_format_line(char *buf, size_t cap, uint32_t frame_num, uint32_t win_frames) {
    if (!buf || cap == 0u) return -1;

    // Atomically exchange all window counters to 0 using strictly relaxed ops (0 barriers)
    uint32_t trims       = twin_atomic_exchange32_relaxed(&s_c0a.trims, 0u);
    uint32_t trim_us     = twin_atomic_exchange32_relaxed(&s_c0a.trim_us, 0u);
    (void)twin_atomic_exchange32_relaxed(&s_c0b.trim_freed_kb, 0u);
    (void)twin_atomic_exchange32_relaxed(&s_c0b.trim_freed_rem, 0u);

    uint32_t dcf         = twin_atomic_exchange32_relaxed(&s_c0a.dcf_count, 0u);
    uint32_t dcf_kb      = twin_atomic_exchange32_relaxed(&s_c0a.dcf_kb, 0u)
                         + (twin_atomic_exchange32_relaxed(&s_c0a.dcf_rem, 0u) >> 10);

    uint32_t dcs         = twin_atomic_exchange32_relaxed(&s_c0a.dcs_count, 0u);
    uint32_t dcs_kb      = twin_atomic_exchange32_relaxed(&s_c0a.dcs_kb, 0u)
                         + (twin_atomic_exchange32_relaxed(&s_c0a.dcs_rem, 0u) >> 10);

    uint32_t fifo_w      = twin_atomic_exchange32_relaxed(&s_c1.fifo_w, 0u);
    uint32_t fifo_max_us = twin_atomic_exchange32_relaxed(&s_c1.fifo_max_us, 0u);

    uint32_t tbl_ev      = twin_atomic_exchange32_relaxed(&s_c2.tbl_ev, 0u);
    uint32_t vbo_ev      = twin_atomic_exchange32_relaxed(&s_c0b.vbo_ev, 0u);
    uint32_t tex_ev      = twin_atomic_exchange32_relaxed(&s_c0b.tex_ev, 0u);

    uint32_t uib_n       = twin_atomic_exchange32_relaxed(&s_c1.uib_n, 0u);
    uint32_t uib_ms      = twin_atomic_exchange32_relaxed(&s_c1.uib_ms, 0u);

    uint32_t sim_io_us   = twin_atomic_exchange32_relaxed(&s_c2.sim_io_us, 0u);
    uint32_t sim_gpu_us  = twin_atomic_exchange32_relaxed(&s_c0b.sim_gpu_us, 0u);

    uint32_t timing      = (twin_atomic_load32_relaxed(&g_wiiu_twin_timing_active) != 0u) ? 1u : 0u;

    return snprintf(
        buf, cap,
        "[ACNH/TWIN] f=%u win=%u trims=%u trim_ms=%.1f dcf=%u dcf_kb=%u dcs=%u dcs_kb=%u "
        "fifo_w=%u fifo_max_us=%u tbl_ev=%u vbo_ev=%u tex_ev=%u uib_n=%u uib_ms=%u "
        "sim_io_ms=%.1f sim_gpu_ms=%.1f timing=%u",
        (unsigned)frame_num,
        (unsigned)win_frames,
        (unsigned)trims,
        (double)trim_us / 1000.0,
        (unsigned)dcf,
        (unsigned)dcf_kb,
        (unsigned)dcs,
        (unsigned)dcs_kb,
        (unsigned)fifo_w,
        (unsigned)fifo_max_us,
        (unsigned)tbl_ev,
        (unsigned)vbo_ev,
        (unsigned)tex_ev,
        (unsigned)uib_n,
        (unsigned)uib_ms,
        (double)sim_io_us / 1000.0,
        (double)sim_gpu_us / 1000.0,
        (unsigned)timing);
}

void wiiu_twin_on_frame_end(uint32_t frame_num) {
    if (__builtin_expect(twin_atomic_load32_relaxed(&g_wiiu_twin_telemetry_active) == 0u, 0)) {
        return;
    }

    uint32_t calls = twin_atomic_fetch_add32_relaxed(&s_c0b.window_calls, 1u) + 1u;
    uint32_t last  = twin_atomic_load32_relaxed(&s_c0b.last_emit_frame);

    bool frame_due = (frame_num >= last) && ((frame_num - last) >= WIIU_TWIN_EMIT_INTERVAL);
    bool calls_due = (calls >= WIIU_TWIN_EMIT_INTERVAL);

    if (__builtin_expect(!frame_due && !calls_due, 1)) {
        return;
    }

    uint32_t win_frames = frame_due ? (frame_num - last) : calls;
    if (win_frames == 0u) {
        win_frames = WIIU_TWIN_EMIT_INTERVAL;
    }

    twin_atomic_store32_relaxed(&s_c0b.last_emit_frame, frame_num);
    twin_atomic_store32_relaxed(&s_c0b.window_calls, 0u);

    char line[384];
    int n = wiiu_twin_format_line(line, sizeof(line), frame_num, win_frames);
    if (n > 0) {
        twin_log_line(line);
    }
}
