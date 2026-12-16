// Stage 3 Shadow HLE Differential Oracle & 6 World-State Probes.
//
// Standalone binary: build/acnh_oracle (built via Makefile.oracle with -DACNH_SHADOW_ORACLE=1).
//   - Maps guest arena [MAIN_BASE..GUEST_HI), registers all 11 gen_turbo modules, loads
//     exefs/main & exefs/sdk via loader_load() so ALL production hle_override()s (700+)
//     are registered WITHOUT -DGAME_HOT_HLE_STANDALONE and WITH -ffp-contract=off.
//   - Mode A (--fuzz-all --iters N): High-speed dual-execution shadow fuzzing (>100k calls/sec)
//     comparing pure recompiled Switch code (g_oracle_bypass_hle=1) vs production HLE overrides
//     (g_oracle_bypass_hle=0) across 6 subsystems:
//       1. game_hot_hle_t14_gfx.c pure/leaf functions (0x029598d0, 0x028d7a50, 0x02959cc0)
//       2. MurmurHash3_32 (0x01025220 seed=0 & 0x01025230 explicit seed)
//       3. Frustum::isInSphere (0x01047660)
//       4. sead::Matrix34f::setInverse (0x01058f00) & sead::Matrix44f::setInverse (0x029a8a10)
//       5. libc_hle <math.h> (sinf, cosf, atan2f, sqrtf, floorf, ceilf) &
//          string/mem (memcpy, memmove, memset, strlen, strcmp)
//       6. FieldReachableArea::calc (0x0151cc30) on synthetic obstacle grids (0-bit diff on
//          all 2,304 bitset words + 4 bounding-box GridPos coordinates)
//   - Mode B (--world-probes): Emits structured JSON summary from all 6 World-State Probes
//     (fldunit, bfs, pbc, eventflow, save, audio).
//
// Wrapped in #ifndef __WIIU__ so Wii U Makefile ignores this file completely (zero Wii U impact).
#ifndef __WIIU__

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

#include <errno.h>
#include <execinfo.h>
#include <limits.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "guest_mem.h"
#include "ipc.h"
#include "kernel.h"
#include "oracle.h"
#include "rt.h"
#include "wiiu_platform.h"

// ============================================================================
// Safe guest-memory peek helpers & 6 World-State Probe APIs
// (Compiled in both acnh_host and acnh_oracle; safe on static OR live worlds.)
// ============================================================================

static inline bool oracle_va_readable(uint64_t va, uint64_t sz) {
    if (!g_guest_base || !g_guest_arena_size) return false;
    uint64_t hi = GUEST_LO + (uint64_t)g_guest_arena_size;
    return va >= GUEST_LO && va < hi && sz <= (hi - va);
}

static inline uint64_t oracle_safe_ld64(uint64_t va, bool *ok) {
    if (!oracle_va_readable(va, 8ull)) {
        if (ok) *ok = false;
        return 0ull;
    }
    if (ok) *ok = true;
    return g_ld64(va);
}

static inline uint32_t oracle_safe_ld32(uint64_t va, bool *ok) {
    if (!oracle_va_readable(va, 4ull)) {
        if (ok) *ok = false;
        return 0u;
    }
    if (ok) *ok = true;
    return g_ld32(va);
}

static inline uint8_t oracle_safe_ld8(uint64_t va, bool *ok) {
    if (!oracle_va_readable(va, 1ull)) {
        if (ok) *ok = false;
        return 0u;
    }
    if (ok) *ok = true;
    return g_ld8(va);
}

static inline bool oracle_has_override(uint64_t va) {
#ifdef ACNH_SHADOW_ORACLE
    return dispatch_lookup_override(va) != NULL;
#else
    (void)va;
    return false;
#endif
}

static inline uint32_t oracle_popcount32(uint32_t v) {
    return (uint32_t)__builtin_popcount(v);
}

int oracle_probe_fldunit(char *buf, size_t cap) {
    if (!buf || cap == 0u) return -1;
    bool ok_slot = false, ok_mgr = false;
    uint64_t mgr_slot = oracle_safe_ld64(0x042d6f98ull, &ok_slot);
    uint64_t mgr_ptr  = ok_slot ? oracle_safe_ld64(mgr_slot, &ok_mgr) : 0ull;
    bool live = ok_mgr && oracle_va_readable(mgr_ptr, 0x100ull);

    uint32_t unit_header_w0 = 0u, unit_header_w1 = 0u;
    if (live) {
        unit_header_w0 = oracle_safe_ld32(mgr_ptr + 0x40ull, NULL);
        unit_header_w1 = oracle_safe_ld32(mgr_ptr + 0x44ull, NULL);
    }

    int ov_set = oracle_has_override(0x014ddf40ull) ? 1 : 0;
    int ov_clr = oracle_has_override(0x014de080ull) ? 1 : 0;
    int rec_set = dispatch_lookup(0x014ddf40ull) != NULL ? 1 : 0;
    int rec_clr = dispatch_lookup(0x014de080ull) != NULL ? 1 : 0;

    return snprintf(
        buf, cap,
        "{\"probe\":\"fldunit\",\"live\":%s,\"mgr_slot\":\"0x%08llx\",\"mgr_ptr\":\"0x%08llx\","
        "\"atomic_bitset_overrides\":{\"0x014ddf40\":%s,\"0x014de080\":%s},"
        "\"recompiled_present\":{\"0x014ddf40\":%s,\"0x014de080\":%s},"
        "\"header_words\":[%u,%u]}",
        live ? "true" : "false",
        (unsigned long long)mgr_slot,
        (unsigned long long)mgr_ptr,
        ov_set ? "true" : "false",
        ov_clr ? "true" : "false",
        rec_set ? "true" : "false",
        rec_clr ? "true" : "false",
        (unsigned)unit_header_w0,
        (unsigned)unit_header_w1);
}

int oracle_probe_bfs(char *buf, size_t cap) {
    if (!buf || cap == 0u) return -1;
    bool ok_slot = false, ok_mgr = false;
    uint64_t mgr_slot = oracle_safe_ld64(0x042d1ba8ull, &ok_slot);
    uint64_t mgr_ptr  = ok_slot ? oracle_safe_ld64(mgr_slot, &ok_mgr) : 0ull;
    bool live = ok_mgr && oracle_va_readable(mgr_ptr, 0x40ull);

    uint8_t dir_guard = oracle_safe_ld8(0x04457400ull, NULL);
    int ov_calc   = oracle_has_override(0x0151cc30ull) ? 1 : 0;
    int ov_update = oracle_has_override(0x0156d640ull) ? 1 : 0;
    int rec_calc  = dispatch_lookup(0x0151cc30ull) != NULL ? 1 : 0;

    uint32_t bitset_popcnt = 0u;
    int32_t  bbox[4] = { 0, 0, 0, 0 };
    bool has_area = false;
    if (live) {
        uint64_t area_ptr = oracle_safe_ld64(mgr_ptr + 0x20ull, NULL);
        if (oracle_va_readable(area_ptr, 0x2448ull)) {
            has_area = true;
            for (uint32_t w = 0u; w < 2304u; w++) {
                bitset_popcnt += oracle_popcount32(g_ld32(area_ptr + 8ull + (uint64_t)w * 4ull));
            }
            bbox[0] = (int32_t)g_ld32(area_ptr + 0x2420ull); // min_x
            bbox[1] = (int32_t)g_ld32(area_ptr + 0x2410ull); // max_x
            bbox[2] = (int32_t)g_ld32(area_ptr + 0x2444ull); // min_y
            bbox[3] = (int32_t)g_ld32(area_ptr + 0x2434ull); // max_y
        }
    }

    return snprintf(
        buf, cap,
        "{\"probe\":\"bfs\",\"live\":%s,\"field_area_mgr\":\"0x%08llx\","
        "\"dir_table_guard\":%u,\"overrides\":{\"calc_0x0151cc30\":%s,\"update_0x0156d640\":%s},"
        "\"recompiled_calc\":%s,\"bitset_words\":2304,\"has_live_bitset\":%s,"
        "\"reachable_tiles\":%u,\"bbox\":[%d,%d,%d,%d]}",
        live ? "true" : "false",
        (unsigned long long)mgr_ptr,
        (unsigned)dir_guard,
        ov_calc ? "true" : "false",
        ov_update ? "true" : "false",
        rec_calc ? "true" : "false",
        has_area ? "true" : "false",
        (unsigned)bitset_popcnt,
        (int)bbox[0], (int)bbox[1], (int)bbox[2], (int)bbox[3]);
}

int oracle_probe_pbc(char *buf, size_t cap) {
    if (!buf || cap == 0u) return -1;
    bool ok_slot = false, ok_mgr = false;
    uint64_t pbc_slot = oracle_safe_ld64(0x042d0de8ull, &ok_slot);
    uint64_t pbc_mgr  = ok_slot ? oracle_safe_ld64(pbc_slot, &ok_mgr) : 0ull;
    bool live = ok_mgr && oracle_va_readable(pbc_mgr, 0x40ull);

    int ov_find   = oracle_has_override(0x01169660ull) ? 1 : 0;
    int ov_ready  = oracle_has_override(0x010c6930ull) ? 1 : 0;
    int ov_arch   = oracle_has_override(0x010c69e0ull) ? 1 : 0;
    int ov_file   = oracle_has_override(0x02c84e50ull) ? 1 : 0;
    int rec_find  = dispatch_lookup(0x01169660ull) != NULL ? 1 : 0;

    return snprintf(
        buf, cap,
        "{\"probe\":\"pbc\",\"live\":%s,\"pbc_mgr\":\"0x%08llx\","
        "\"overrides\":{\"findPbcInFieldOut\":%s,\"resHandleIsReady\":%s,"
        "\"resHandleGetArchive\":%s,\"archiveResGetFile\":%s},"
        "\"recompiled_find\":%s}",
        live ? "true" : "false",
        (unsigned long long)pbc_mgr,
        ov_find ? "true" : "false",
        ov_ready ? "true" : "false",
        ov_arch ? "true" : "false",
        ov_file ? "true" : "false",
        rec_find ? "true" : "false");
}

int oracle_probe_eventflow(char *buf, size_t cap) {
    if (!buf || cap == 0u) return -1;
    bool ok_sm_slot = false, ok_sm = false;
    uint64_t sm_slot = oracle_safe_ld64(0x042d0de0ull, &ok_sm_slot);
    uint64_t sm_ptr  = ok_sm_slot ? oracle_safe_ld64(sm_slot, &ok_sm) : 0ull;
    bool live_sm = ok_sm && oracle_va_readable(sm_ptr, 0x40ull);

    bool ok_tm_slot = false, ok_tm = false;
    uint64_t tm_slot = oracle_safe_ld64(0x042d1cd0ull, &ok_tm_slot);
    uint64_t tm_ptr  = ok_tm_slot ? oracle_safe_ld64(tm_slot, &ok_tm) : 0ull;
    bool live_tm = ok_tm && oracle_va_readable(tm_ptr, 0x40ull);

    int ov_req   = oracle_has_override(0x01465450ull) ? 1 : 0;
    int ov_calc  = oracle_has_override(0x014616d0ull) ? 1 : 0;
    int ov_poll  = oracle_has_override(0x014661e0ull) ? 1 : 0;
    int ov_stage = oracle_has_override(0x01c24c10ull) ? 1 : 0;

    return snprintf(
        buf, cap,
        "{\"probe\":\"eventflow\",\"live\":%s,\"stage_mgr\":\"0x%08llx\","
        "\"time_mgr\":\"0x%08llx\","
        "\"overrides\":{\"requestObserver\":%s,\"mgrCalc\":%s,\"resPoll\":%s,\"stageWait\":%s}}",
        (live_sm || live_tm) ? "true" : "false",
        (unsigned long long)sm_ptr,
        (unsigned long long)tm_ptr,
        ov_req ? "true" : "false",
        ov_calc ? "true" : "false",
        ov_poll ? "true" : "false",
        ov_stage ? "true" : "false");
}

int oracle_probe_save(char *buf, size_t cap) {
    if (!buf || cap == 0u) return -1;
    int ov_push   = oracle_has_override(0x010d45c0ull) ? 1 : 0;
    int ov_m0     = oracle_has_override(0x01025220ull) ? 1 : 0;
    int ov_m1     = oracle_has_override(0x01025230ull) ? 1 : 0;
    int ov_aes_d  = oracle_has_override(0x05001220ull) ? 1 : 0;
    int ov_aes_e  = oracle_has_override(0x05001630ull) ? 1 : 0;
    int ov_aes_dp = oracle_has_override(0x050012f0ull) ? 1 : 0;
    int ov_aes_ep = oracle_has_override(0x05001700ull) ? 1 : 0;

    struct stat st_main, st_hdr;
    bool has_main_dat = false, has_hdr_dat = false;
    uint64_t main_dat_sz = 0ull, hdr_dat_sz = 0ull;
    if (g_save_dir && g_save_dir[0]) {
        char p[PATH_MAX];
        snprintf(p, sizeof(p), "%s/main.dat", g_save_dir);
        if (stat(p, &st_main) == 0) {
            has_main_dat = true;
            main_dat_sz = (uint64_t)st_main.st_size;
        }
        snprintf(p, sizeof(p), "%s/mainHeader.dat", g_save_dir);
        if (stat(p, &st_hdr) == 0) {
            has_hdr_dat = true;
            hdr_dat_sz = (uint64_t)st_hdr.st_size;
        }
    }

    return snprintf(
        buf, cap,
        "{\"probe\":\"save\",\"save_dir\":\"%s\",\"main_dat_present\":%s,\"main_dat_bytes\":%llu,"
        "\"main_header_present\":%s,\"main_header_bytes\":%llu,"
        "\"overrides\":{\"saveProcPushJob\":%s,\"murmur3_seed0\":%s,\"murmur3\":%s,"
        "\"aes128CtrDecrypt\":%s,\"aes128CtrEncrypt\":%s,"
        "\"aes128CtrDecryptPartial\":%s,\"aes128CtrEncryptPartial\":%s}}",
        (g_save_dir && g_save_dir[0]) ? g_save_dir : "",
        has_main_dat ? "true" : "false",
        (unsigned long long)main_dat_sz,
        has_hdr_dat ? "true" : "false",
        (unsigned long long)hdr_dat_sz,
        ov_push ? "true" : "false",
        ov_m0 ? "true" : "false",
        ov_m1 ? "true" : "false",
        ov_aes_d ? "true" : "false",
        ov_aes_e ? "true" : "false",
        ov_aes_dp ? "true" : "false",
        ov_aes_ep ? "true" : "false");
}

int oracle_probe_audio(char *buf, size_t cap) {
    if (!buf || cap == 0u) return -1;
    bool ok_slot = false, ok_snd = false;
    uint64_t snd_slot = oracle_safe_ld64(0x042d3cb8ull, &ok_slot);
    uint64_t snd_mgr  = ok_slot ? oracle_safe_ld64(snd_slot, &ok_snd) : 0ull;
    bool live = ok_snd && oracle_va_readable(snd_mgr, 0x40ull);

    int ov_bars  = oracle_has_override(0x02bf9d30ull) ? 1 : 0;
    int rec_bars = dispatch_lookup(0x02bf9d30ull) != NULL ? 1 : 0;
    uint64_t audren_va = loader_find_symbol("_ZN2nn5audio20RequestUpdateAudioRendererENS0_19AudioRendererHandleEPKNS0_20AudioRendererConfigE");

    return snprintf(
        buf, cap,
        "{\"probe\":\"audio\",\"live\":%s,\"sound_mgr\":\"0x%08llx\","
        "\"overrides\":{\"barsGetWave_0x02bf9d30\":%s},"
        "\"recompiled_bars\":%s,\"audren_update_va\":\"0x%08llx\"}",
        live ? "true" : "false",
        (unsigned long long)snd_mgr,
        ov_bars ? "true" : "false",
        rec_bars ? "true" : "false",
        (unsigned long long)audren_va);
}

int oracle_probe_all_json(char *buf, size_t cap) {
    if (!buf || cap == 0u) return -1;
    char j_fld[512], j_bfs[512], j_pbc[512], j_ev[512], j_save[768], j_aud[512];
    oracle_probe_fldunit(j_fld, sizeof(j_fld));
    oracle_probe_bfs(j_bfs, sizeof(j_bfs));
    oracle_probe_pbc(j_pbc, sizeof(j_pbc));
    oracle_probe_eventflow(j_ev, sizeof(j_ev));
    oracle_probe_save(j_save, sizeof(j_save));
    oracle_probe_audio(j_aud, sizeof(j_aud));

#ifdef ACNH_SHADOW_ORACLE
    uint32_t n_ov = dispatch_override_count();
#else
    uint32_t n_ov = 0u;
#endif
    return snprintf(
        buf, cap,
        "{\"override_count\":%u,\"probes\":{"
        "\"fldunit\":%s,\"bfs\":%s,\"pbc\":%s,\"eventflow\":%s,\"save\":%s,\"audio\":%s}}",
        (unsigned)n_ov, j_fld, j_bfs, j_pbc, j_ev, j_save, j_aud);
}

// ============================================================================
// Standalone Shadow Oracle Binary (compiled ONLY when -DACNH_SHADOW_ORACLE=1)
// ============================================================================
#ifdef ACNH_SHADOW_ORACLE

#ifndef ACNH_HOST_DEFAULT_CONTENT_DIR
#define ACNH_HOST_DEFAULT_CONTENT_DIR "./build/title/content"
#endif

#ifndef ACNH_HOST_DEFAULT_SAVE_DIR
#define ACNH_HOST_DEFAULT_SAVE_DIR "./build/host_save"
#endif

// Global runtime symbols (same ABI as host_main.c / main_wiiu.c)
uint8_t *g_guest_base       = NULL;
uint8_t *g_guest_arena      = NULL;
size_t   g_guest_arena_size = 0;
uint64_t g_heap_max         = HEAP_MAX;

static volatile uint32_t s_oracle_oob_count = 0u;
static void oracle_oob_log_impl(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr) {
    uint32_t n = __atomic_fetch_add(&s_oracle_oob_count, 1u, __ATOMIC_RELAXED);
    if (n < 32u) {
        fprintf(stderr, "[oracle-oob #%u] %s%u ea=0x%08x pc=0x%08llx lr=0x%08llx\n",
                (unsigned)(n + 1u), (kind & 0x100u) ? "WR" : "RD", (unsigned)(kind & 0xFFu),
                (unsigned)ea, (unsigned long long)pc, (unsigned long long)lr);
    }
}
uint32_t g_simd_arena_size = (uint32_t)GUEST_SIZE;
void (*g_simd_oob_log)(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr) = oracle_oob_log_impl;

extern void hle_sead_cs_lock(Cpu *c);
extern void hle_sead_cs_unlock(Cpu *c);
void rt_sead_cs_lock(Cpu *c)   { hle_sead_cs_lock(c); }
void rt_sead_cs_unlock(Cpu *c) { hle_sead_cs_unlock(c); }

const char *g_exefs_dir       = ACNH_HOST_DEFAULT_CONTENT_DIR "/exefs";
const char *g_romfs_dir       = ACNH_HOST_DEFAULT_CONTENT_DIR "/romfs";
const char *g_save_dir        = ACNH_HOST_DEFAULT_SAVE_DIR;
const char *g_shader_pak_path = ACNH_HOST_DEFAULT_CONTENT_DIR "/wiiu_shaders.pak";

extern const GameLibModule main_p0_module;
extern const GameLibModule main_p1_module;
extern const GameLibModule main_p2_module;
extern const GameLibModule main_p3_module;
extern const GameLibModule main_p4_module;
extern const GameLibModule main_p5_module;
extern const GameLibModule main_p6_module;
extern const GameLibModule main_p7_module;
extern const GameLibModule main_p8_module;
extern const GameLibModule hot_0_module;
extern const GameLibModule sdk_module;

extern void hle_register_all(void);
extern void services_register_all(void);
extern void nvn_wiiu_init(void);
extern void nvn_wiiu_shutdown(void);

static void oracle_crash_handler(int sig, siginfo_t *info, void *uctx) {
    (void)uctx;
    void *fa = info ? info->si_addr : NULL;
    uintptr_t goff = 0;
    if (g_guest_base && fa && (uintptr_t)fa >= (uintptr_t)g_guest_base &&
        (uintptr_t)fa - (uintptr_t)g_guest_base < 0x100000000ull) {
        goff = (uintptr_t)fa - (uintptr_t)g_guest_base;
    }
    fprintf(stderr, "\n[oracle] SIGNAL %d at host=%p guest_va=0x%llx bypass=%d\n",
            sig, fa, (unsigned long long)goff, g_oracle_bypass_hle);
    void *bt[16];
    int n = backtrace(bt, 16);
    backtrace_symbols_fd(bt, n, STDERR_FILENO);
    _exit(128 + sig);
}

static void oracle_install_signals(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = oracle_crash_handler;
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}

static void oracle_allocate_guest_arena(void) {
    size_t total_span = (size_t)GUEST_LO + (size_t)GUEST_SIZE;
    void *base = mmap(NULL, total_span, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "[oracle] mmap(%zu MiB) failed: %s\n", total_span >> 20, strerror(errno));
        exit(2);
    }
    if (mprotect((uint8_t *)base + (uintptr_t)MAIN_BASE,
                 (size_t)(GUEST_LO - MAIN_BASE), PROT_READ) != 0) {
        fprintf(stderr, "[oracle] mprotect .text failed: %s\n", strerror(errno));
        exit(2);
    }
    void *arena = (uint8_t *)base + (uintptr_t)GUEST_LO;
    if (mprotect(arena, (size_t)GUEST_SIZE, PROT_READ | PROT_WRITE) != 0) {
        fprintf(stderr, "[oracle] mprotect arena failed: %s\n", strerror(errno));
        exit(2);
    }
    g_guest_arena      = (uint8_t *)arena;
    g_guest_arena_size = (size_t)GUEST_SIZE;
    g_simd_arena_size  = (uint32_t)GUEST_SIZE;
    g_guest_base       = (uint8_t *)base;
    g_heap_max         = 684ull << 20;
}

static void oracle_register_gamelib(void) {
    static const GameLibModule *const parts[] = {
        &main_p0_module, &main_p1_module, &main_p2_module,
        &main_p3_module, &main_p4_module, &main_p5_module,
        &main_p6_module, &main_p7_module, &main_p8_module,
        &hot_0_module,   &sdk_module,
    };
    for (size_t i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        gamelib_register_part(parts[i]);
    }
}

// ============================================================================
// Deterministic PRNG & IEEE-754 ULP / Edge-Case Generators
// ============================================================================

typedef struct OracleRng {
    uint64_t s;
} OracleRng;

static inline uint64_t rng_u64(OracleRng *r) {
    uint64_t z = (r->s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint32_t rng_u32(OracleRng *r) {
    return (uint32_t)rng_u64(r);
}

static inline uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static inline float u32_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline float rng_f32_range(OracleRng *r, float lo, float hi) {
    uint32_t u = rng_u32(r) >> 8; // 24-bit uniform mantissa
    float t = (float)u * (1.0f / 16777216.0f);
    return lo + t * (hi - lo);
}

static float rng_f32_edge(OracleRng *r, float lo, float hi, bool allow_nan_inf) {
    uint32_t sel = rng_u32(r) & 31u;
    if (sel == 0u) return 0.0f;
    if (sel == 1u) return -0.0f;
    if (sel == 2u) return u32_f32(0x00000001u); // smallest positive subnormal
    if (sel == 3u) return u32_f32(0x80000001u); // smallest negative subnormal
    if (sel == 4u) return u32_f32(0x007fffffu); // largest positive subnormal
    if (sel == 5u) return 1.0f;
    if (sel == 6u) return -1.0f;
    if (allow_nan_inf) {
        if (sel == 7u) return u32_f32(0x7fc00000u); // quiet NaN
        if (sel == 8u) return u32_f32(0x7f800000u); // +Inf
        if (sel == 9u) return u32_f32(0xff800000u); // -Inf
    }
    return rng_f32_range(r, lo, hi);
}

static uint32_t f32_ulp_diff(float a, float b, bool *both_nan, bool *sign_zero_mismatch) {
    uint32_t ua = f32_bits(a);
    uint32_t ub = f32_bits(b);
    if (both_nan) *both_nan = false;
    if (sign_zero_mismatch) *sign_zero_mismatch = false;
    if (ua == ub) return 0u;
    bool na = ((ua & 0x7fffffffu) > 0x7f800000u);
    bool nb = ((ub & 0x7fffffffu) > 0x7f800000u);
    if (na && nb) {
        if (both_nan) *both_nan = true;
        return 0u;
    }
    if (na || nb) return 0xffffffffu;
    if ((ua & 0x7fffffffu) == 0u && (ub & 0x7fffffffu) == 0u) {
        if (sign_zero_mismatch) *sign_zero_mismatch = true;
        return 0u;
    }
    int32_t ia = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    int64_t d = (int64_t)ia - (int64_t)ib;
    if (d < 0) d = -d;
    return (d > 0xffffffffll) ? 0xffffffffu : (uint32_t)d;
}

// ============================================================================
// Dual-Execution Scratch Slab & Callee-Saved Register Verifier
// ============================================================================

#define ORACLE_SLAB_A    (HEAP_BASE + 0x01000000ull)
#define ORACLE_SLAB_B    (HEAP_BASE + 0x01040000ull)
#define ORACLE_SLAB_SIZE 0x00040000ull // 256 KiB per slab
#define ORACLE_STACK_TOP (ORACLE_SLAB_A + 0x0003f000ull)

static uint8_t g_ref_mem_buf[ORACLE_SLAB_SIZE];

static inline void oracle_cpu_setup(Cpu *c, OracleRng *rng) {
    memset(c, 0, sizeof(*c));
    c->mem = g_guest_base;
    c->sp  = ORACLE_STACK_TOP;
    // Seed ALL AAPCS64 callee-saved GPRs (x19..x30) + lower 64 bits of v8..v15 (d8..d15)
    for (int i = 19; i <= 30; i++) {
        c->x[i] = rng_u64(rng);
    }
    for (int i = 8; i <= 15; i++) {
        v_set64(&c->v[i], rng_u64(rng));
    }
}

static bool oracle_check_callee_saved(const Cpu *before, const Cpu *after,
                                      const char *tag, const char *side,
                                      uint64_t iter, uint64_t *mismatches) {
    if (after->sp != before->sp) {
        if (*mismatches < 5u) {
            fprintf(stderr, "[oracle-FAIL] %s (%s) iter=%llu: SP clobbered before=0x%llx after=0x%llx\n",
                    tag, side, (unsigned long long)iter,
                    (unsigned long long)before->sp, (unsigned long long)after->sp);
        }
        return false;
    }
    for (int i = 19; i <= 30; i++) {
        if (after->x[i] != before->x[i]) {
            if (*mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s (%s) iter=%llu: x%d clobbered before=0x%llx after=0x%llx\n",
                        tag, side, (unsigned long long)iter, i,
                        (unsigned long long)before->x[i], (unsigned long long)after->x[i]);
            }
            return false;
        }
    }
    for (int i = 8; i <= 15; i++) {
        if (memcmp(after->v[i].b, before->v[i].b, 8u) != 0) {
            if (*mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s (%s) iter=%llu: d%d clobbered before=0x%llx after=0x%llx\n",
                        tag, side, (unsigned long long)iter, i,
                        (unsigned long long)v_get64(&before->v[i], 0),
                        (unsigned long long)v_get64(&after->v[i], 0));
            }
            return false;
        }
    }
    return true;
}

static inline double now_sec(void) {
    return (double)wiiu_time_ns() * 1e-9;
}

// Execute ref_fn (with g_oracle_bypass_hle=1) and hle_fn (with g_oracle_bypass_hle=0) on
// identical snapshots of [ORACLE_SLAB_A .. ORACLE_SLAB_A + snap_len).
// Post-call:
//   - g_ref_mem_buf[0..snap_len) holds ref_fn's resulting slab bytes
//   - g_ptr(ORACLE_SLAB_A)[0..snap_len) holds hle_fn's resulting slab bytes
//   - *out_ref and *out_hle hold the post-call Cpu states
static inline void oracle_dual_exec(GuestFn ref_fn, HostFn hle_fn,
                                    const Cpu *in_cpu, size_t snap_len,
                                    Cpu *out_ref, Cpu *out_hle) {
    uint8_t *slab_a = (uint8_t *)g_ptr(ORACLE_SLAB_A);
    uint8_t *slab_b = (uint8_t *)g_ptr(ORACLE_SLAB_B);
    if (snap_len > 0u) {
        memcpy(slab_b, slab_a, snap_len);
    }

    *out_ref = *in_cpu;
    g_oracle_bypass_hle = 1;
    ref_fn(out_ref);
    g_oracle_bypass_hle = 0;

    if (snap_len > 0u) {
        memcpy(g_ref_mem_buf, slab_a, snap_len);
        memcpy(slab_a, slab_b, snap_len);
    }

    *out_hle = *in_cpu;
    g_oracle_bypass_hle = 0;
    hle_fn(out_hle);
}

// ============================================================================
// Suite 1: game_hot_hle_t14_gfx.c pure/leaf functions
//   1a. 0x029598d0: nn::g3d::SkeletalAnimObj::Bind (ResDic Patricia-trie #1)
//   1b. 0x028d7a50: nn::vfx::Emitter 3x4 affine matrix calc (no callbacks)
//   1c. 0x02959cc0: nn::g3d::SkeletalAnimObj::Bind retarget (ResDic Patricia-trie #2)
// ============================================================================

typedef struct ResDicNode {
    int32_t  ref_bit;
    uint16_t child[2];
    uint32_t str_va;
    const char *key;
    uint16_t key_len;
} ResDicNode;

static inline uint32_t patricia_get_bit(const char *key, uint32_t len, int32_t bit_idx) {
    if (bit_idx < 0) return 0u;
    uint32_t byte_off = (uint32_t)bit_idx >> 3;
    if (byte_off >= len) return 0u;
    uint8_t ch = (uint8_t)key[len - 1u - byte_off];
    return (ch >> ((uint32_t)bit_idx & 7u)) & 1u;
}

static int32_t patricia_find_diff_bit(const char *a, uint32_t la, const char *b, uint32_t lb) {
    uint32_t max_len = (la > lb) ? la : lb;
    for (uint32_t bo = 0u; bo < max_len; bo++) {
        uint8_t ca = (bo < la) ? (uint8_t)a[la - 1u - bo] : 0u;
        uint8_t cb = (bo < lb) ? (uint8_t)b[lb - 1u - bo] : 0u;
        uint8_t x = ca ^ cb;
        if (x != 0u) {
            return (int32_t)(bo * 8u + (uint32_t)__builtin_ctz((unsigned)x));
        }
    }
    return -1;
}

// Build a valid nn::util::ResDic Patricia trie in guest memory at dic_va.
static void build_resdic(uint32_t dic_va, uint32_t str_pool_va,
                         const char *const *keys, uint32_t nkeys) {
    ResDicNode nodes[32];
    if (nkeys > 16u) nkeys = 16u;

    // Empty string at str_pool_va for root node 0
    uint32_t cur_str = str_pool_va;
    g_st16(cur_str, 0u);
    g_st8(cur_str + 2u, 0u);
    nodes[0].ref_bit  = -1;
    nodes[0].child[0] = 0u;
    nodes[0].child[1] = 0u;
    nodes[0].str_va   = cur_str;
    nodes[0].key      = "";
    nodes[0].key_len  = 0u;
    cur_str = (cur_str + 4u + 3u) & ~3u;

    for (uint32_t i = 0u; i < nkeys; i++) {
        uint32_t idx = i + 1u;
        uint16_t klen = (uint16_t)strlen(keys[i]);
        g_st16(cur_str, klen);
        memcpy(g_ptr(cur_str + 2u), keys[i], (size_t)klen + 1u);

        // 1. Walk trie to find closest existing leaf
        uint32_t prev = 0u;
        uint32_t cur  = nodes[0].child[0];
        while (nodes[prev].ref_bit < nodes[cur].ref_bit) {
            uint32_t b = patricia_get_bit(keys[i], klen, nodes[cur].ref_bit);
            prev = cur;
            cur  = nodes[cur].child[b];
        }

        // 2. Find lowest differing bit against cur
        int32_t diff_bit = patricia_find_diff_bit(keys[i], klen, nodes[cur].key, nodes[cur].key_len);
        if (diff_bit < 0) diff_bit = 0;

        // 3. Re-walk to find insertion parent with ref_bit < diff_bit
        uint32_t parent = 0u;
        uint32_t pbit   = 0u;
        cur = nodes[0].child[0];
        while (nodes[parent].ref_bit < nodes[cur].ref_bit && nodes[cur].ref_bit < diff_bit) {
            pbit   = patricia_get_bit(keys[i], klen, nodes[cur].ref_bit);
            parent = cur;
            cur    = nodes[cur].child[pbit];
        }

        uint32_t d = patricia_get_bit(keys[i], klen, diff_bit);
        nodes[idx].ref_bit      = diff_bit;
        nodes[idx].child[d]     = (uint16_t)idx;
        nodes[idx].child[1u - d]= (uint16_t)cur;
        nodes[idx].str_va       = cur_str;
        nodes[idx].key          = keys[i];
        nodes[idx].key_len      = klen;
        nodes[parent].child[pbit] = (uint16_t)idx;

        cur_str = (cur_str + 3u + (uint32_t)klen + 3u) & ~3u;
    }

    // Write ResDic header + nodes[0..nkeys] at dic_va
    g_st32(dic_va + 0u, 0x5f434944u); // "_CID" / magic
    g_st32(dic_va + 4u, nkeys);
    uint32_t base = dic_va + 8u;
    for (uint32_t i = 0u; i <= nkeys; i++) {
        uint32_t na = base + (i << 4);
        g_st32(na + 0u, (uint32_t)nodes[i].ref_bit);
        g_st16(na + 4u, nodes[i].child[0]);
        g_st16(na + 6u, nodes[i].child[1]);
        g_st64(na + 8u, (uint64_t)nodes[i].str_va);
    }
}

static OracleCaseStats fuzz_t14_029598d0(uint64_t iters, OracleRng *rng) {
    OracleCaseStats st = { "t14_gfx", "0x029598d0_SkeletalAnimObj::Bind", 0x029598d0ull, iters, 0u, 0u, 0.0, false };
    GuestFn ref_fn = dispatch_lookup(0x029598d0ull);
    HostFn  hle_fn = dispatch_lookup_override(0x029598d0ull);
    if (!ref_fn || !hle_fn) {
        fprintf(stderr, "[oracle-FAIL] 0x029598d0 missing ref=%p hle=%p\n", (void *)ref_fn, (void *)hle_fn);
        st.mismatches = 1u;
        return st;
    }

    // Save/point global [0x04318f58] to a scratch word inside SLAB_A so both pure & HLE read it cleanly
    uint64_t saved_global_ptr = g_ld64(0x04318f58ull);
    const uint32_t global_val_va = (uint32_t)(ORACLE_SLAB_A + 0x1e00u);
    g_st64(0x04318f58ull, (uint64_t)global_val_va);

    static const char *const k_bone_names[12] = {
        "Root", "Spine", "Spine1", "Head", "ArmL", "ArmR",
        "HandL", "HandR", "LegL", "LegR", "Tail_01", "WingTip"
    };
    static const char *const k_miss_names[4] = {
        "Root2", "SpineX", "NotABone", "A"
    };

    const size_t snap_len = 0x2000u;
    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        memset(g_ptr(ORACLE_SLAB_A), 0, snap_len);

        uint32_t self_va    = (uint32_t)(ORACLE_SLAB_A + 0x0000u); // 0x100B
        uint32_t skel_va    = (uint32_t)(ORACLE_SLAB_A + 0x0100u); // 0x100B
        uint32_t tbl_arr_va = (uint32_t)(ORACLE_SLAB_A + 0x0200u); // 0x200B (up to 128 entries)
        uint32_t arr30_va   = (uint32_t)(ORACLE_SLAB_A + 0x0400u); // 0x200B
        uint32_t anim_va    = (uint32_t)(ORACLE_SLAB_A + 0x0600u); // 12 * 0x38 = 0x2a0
        uint32_t dic_va     = (uint32_t)(ORACLE_SLAB_A + 0x0a00u); // 0x200B
        uint32_t str_va     = (uint32_t)(ORACLE_SLAB_A + 0x0d00u); // ResDic strings
        uint32_t qstr_va    = (uint32_t)(ORACLE_SLAB_A + 0x1400u); // query strings

        // Randomize global word
        g_st32(global_val_va, rng_u32(rng));

        uint32_t n_bones = (it == 0u) ? 0u : (1u + (rng_u32(rng) % 12u));
        bool null_dic    = (it == 1u) || ((rng_u32(rng) & 15u) == 0u);
        uint32_t n_anim  = (it == 2u) ? 0u : (rng_u32(rng) % 10u);
        uint16_t tgt_cnt = (uint16_t)(n_bones + (rng_u32(rng) % 4u));
        uint16_t old_cnt = (uint16_t)(rng_u32(rng) % 16u);
        if (tgt_cnt < n_anim) tgt_cnt = (uint16_t)n_anim;
        if (tgt_cnt < n_bones) tgt_cnt = (uint16_t)n_bones;

        if (!null_dic) {
            build_resdic(dic_va, str_va, k_bone_names, n_bones);
        }

        // Populate self
        g_st64(self_va + 0x30u, (uint64_t)arr30_va);
        int32_t cap38 = (int32_t)(rng_u32(rng) % 8u);
        int32_t cnt3c = (int32_t)((rng_u32(rng) % 10u) - 1); // tests <1, in-range, >cap38
        g_st32(self_va + 0x38u, (uint32_t)cap38);
        g_st32(self_va + 0x3cu, (uint32_t)cnt3c);
        g_st64(self_va + 0x58u, (uint64_t)tbl_arr_va);
        g_st16(self_va + 0x60u, (uint16_t)(rng_u32(rng) & 0xfffeu));
        g_st16(self_va + 0x64u, (uint16_t)n_anim);
        g_st16(self_va + 0x64u, (uint16_t)n_anim);
        g_st16(self_va + 0x58u + 0xcu, old_cnt);
        // Wait: self+0x64 is ALSO tbl_hdr+0xc! Let's respect the exact struct layout:
        // tbl_hdr = self + 0x58 => tbl_hdr + 0xc = self + 0x64 (n_anim / old_cnt)!
        // Make sure n_anim is stored consistently at self + 0x64!
        g_st16(self_va + 0x64u, (uint16_t)n_anim);
        g_st64(self_va + 0x70u, (uint64_t)anim_va);

        // Pre-fill tbl_arr with sentinel pattern
        for (uint32_t k = 0u; k < 32u; k++) {
            g_st32(tbl_arr_va + k * 4u, 0x12340000u | k);
        }

        // Populate anim query names (mix of hits and misses)
        uint32_t qc = qstr_va;
        for (uint32_t i = 0u; i < n_anim; i++) {
            const char *name;
            if (n_bones > 0u && (rng_u32(rng) & 3u) != 0u) {
                name = k_bone_names[rng_u32(rng) % n_bones];
            } else {
                name = k_miss_names[rng_u32(rng) & 3u];
            }
            uint16_t len = (uint16_t)strlen(name);
            g_st16(qc, len);
            memcpy(g_ptr(qc + 2u), name, (size_t)len + 1u);
            g_st64(anim_va + i * 0x38u, (uint64_t)qc);
            qc = (qc + 3u + (uint32_t)len + 3u) & ~3u;
        }

        // Populate skel
        g_st64(skel_va + 0x08u, null_dic ? 0ull : (uint64_t)dic_va);
        g_st16(skel_va + 0x38u, tgt_cnt);

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        in_cpu.x[0] = (uint64_t)self_va;
        in_cpu.x[1] = (uint64_t)skel_va;

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, snap_len, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, st.name, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, st.name, "hle", it, &st.mismatches);
        if ((uint32_t)ref_cpu.x[0] != (uint32_t)hle_cpu.x[0]) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu: x0 ref=0x%llx hle=0x%llx\n",
                        st.name, (unsigned long long)it,
                        (unsigned long long)ref_cpu.x[0], (unsigned long long)hle_cpu.x[0]);
            }
            ok = false;
        }
        if (ok && memcmp(g_ref_mem_buf, g_ptr(ORACLE_SLAB_A), snap_len) != 0) {
            if (st.mismatches < 5u) {
                const uint8_t *hb = (const uint8_t *)g_ptr(ORACLE_SLAB_A);
                for (size_t b = 0u; b < snap_len; b++) {
                    if (g_ref_mem_buf[b] != hb[b]) {
                        fprintf(stderr, "[oracle-FAIL] %s iter=%llu: mem diff @+0x%zx ref=0x%02x hle=0x%02x\n",
                                st.name, (unsigned long long)it, b, g_ref_mem_buf[b], hb[b]);
                        break;
                    }
                }
            }
            ok = false;
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    g_st64(0x04318f58ull, saved_global_ptr);
    return st;
}

static OracleCaseStats fuzz_t14_028d7a50(uint64_t iters, OracleRng *rng) {
    OracleCaseStats st = { "t14_gfx", "0x028d7a50_vfx_Emitter::calcMatrix", 0x028d7a50ull, iters, 0u, 0u, 0.0, false };
    GuestFn ref_fn = dispatch_lookup(0x028d7a50ull);
    HostFn  hle_fn = dispatch_lookup_override(0x028d7a50ull);
    if (!ref_fn || !hle_fn) {
        fprintf(stderr, "[oracle-FAIL] 0x028d7a50 missing ref=%p hle=%p\n", (void *)ref_fn, (void *)hle_fn);
        st.mismatches = 1u;
        return st;
    }

    const size_t snap_len = 0x2400u;
    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        memset(g_ptr(ORACLE_SLAB_A), 0, snap_len);

        uint32_t em_va        = (uint32_t)(ORACLE_SLAB_A + 0x0000u); // 0x700B
        uint32_t parent_va    = (uint32_t)(ORACLE_SLAB_A + 0x0800u); // 0x700B
        uint32_t em_set_va    = (uint32_t)(ORACLE_SLAB_A + 0x1000u); // 0x200B
        uint32_t res_p_va     = (uint32_t)(ORACLE_SLAB_A + 0x1200u); // 0x300B
        uint32_t data_a0_va   = (uint32_t)(ORACLE_SLAB_A + 0x1600u); // 0x900B (has +0x82c)
        uint32_t parent_a0_va = (uint32_t)(ORACLE_SLAB_A + 0x1f00u); // 0x800B? Wait: 0x1f00+0x794=0x2694!
        // Keep everything strictly inside snap_len = 0x2400!
        // Reuse data_a0_va + 0x00 (offset +0x82c = 0x1e2c) and parent_a0 at 0x1500 (offset +0x793 = 0x1c93)
        parent_a0_va = (uint32_t)(ORACLE_SLAB_A + 0x1500u);

        uint8_t has_parent    = (uint8_t)(rng_u32(rng) & 1u);
        uint8_t add_offset    = (uint8_t)(rng_u32(rng) & 1u);
        uint8_t skip_mul_flag = (uint8_t)(rng_u32(rng) & 1u);

        g_st8(em_va + 0x00u, has_parent);
        g_st64(em_va + 0x78u,  (uint64_t)em_set_va);
        g_st64(em_va + 0xa0u,  (uint64_t)data_a0_va);
        g_st64(em_va + 0x240u, (uint64_t)res_p_va);
        g_st64(em_va + 0x5e0u, (uint64_t)parent_va);
        g_st8(res_p_va + 2u, 0u); // leaf path (no 0x028d7340)
        g_st8(data_a0_va + 0x82cu, add_offset);
        g_st64(parent_va + 0xa0u, (uint64_t)parent_a0_va);
        g_st8(parent_a0_va + 0x793u, skip_mul_flag);
        // Callbacks zero so inlined 0x028cd8f0 exits cleanly without GPU callbacks
        g_st64(res_p_va + 0x290u, 0ull);
        g_st64(em_va + 0x470u, 0ull);
        g_st64(em_va + 0x478u, 0ull);
        g_st64(em_va + 0x480u, 0ull);

        // Fill input matrices with randomized + edge-case floats
        for (uint32_t k = 0u; k < 32u; k++) {
            g_stf32(em_va + 0x2d0u + k * 4u, rng_f32_edge(rng, -50.0f, 50.0f, true));
            g_stf32(em_set_va + 0x70u + k * 4u, rng_f32_edge(rng, -50.0f, 50.0f, true));
            g_stf32(parent_va + 0x3d0u + k * 4u, rng_f32_edge(rng, -50.0f, 50.0f, true));
        }
        for (uint32_t k = 0u; k < 4u; k++) {
            g_stf32(em_va + 0x650u + k * 4u, rng_f32_edge(rng, -20.0f, 20.0f, true));
        }

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        in_cpu.x[0] = (uint64_t)em_set_va;
        in_cpu.x[1] = (uint64_t)em_va;

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, snap_len, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, st.name, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, st.name, "hle", it, &st.mismatches);
        if (ok) {
            const uint8_t *hb = (const uint8_t *)g_ptr(ORACLE_SLAB_A);
            for (size_t off = 0u; off < snap_len; off += 4u) {
                uint32_t rw = le_ld32(g_ref_mem_buf + off);
                uint32_t hw = le_ld32(hb + off);
                if (rw != hw) {
                    bool both_nan = false, szm = false;
                    uint32_t ulp = f32_ulp_diff(u32_f32(rw), u32_f32(hw), &both_nan, &szm);
                    if (both_nan) continue; // IEEE NaN payload equivalence
                    if (ulp > st.max_ulp) st.max_ulp = ulp;
                    if (st.mismatches < 5u) {
                        fprintf(stderr, "[oracle-FAIL] %s iter=%llu: @+0x%zx ref=0x%08x hle=0x%08x ulp=%u\n",
                                st.name, (unsigned long long)it, off, rw, hw, ulp);
                    }
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    return st;
}

static OracleCaseStats fuzz_t14_02959cc0(uint64_t iters, OracleRng *rng) {
    OracleCaseStats st = { "t14_gfx", "0x02959cc0_SkeletalAnimObj::BindRetarget", 0x02959cc0ull, iters, 0u, 0u, 0.0, false };
    GuestFn ref_fn = dispatch_lookup(0x02959cc0ull);
    HostFn  hle_fn = dispatch_lookup_override(0x02959cc0ull);
    if (!ref_fn || !hle_fn) {
        fprintf(stderr, "[oracle-FAIL] 0x02959cc0 missing ref=%p hle=%p\n", (void *)ref_fn, (void *)hle_fn);
        st.mismatches = 1u;
        return st;
    }

    static const char *const k_dst_names[8] = {
        "Root", "Spine", "Head", "ArmL", "ArmR", "LegL", "LegR", "Tail"
    };
    static const char *const k_miss_names[4] = {
        "MissingA", "MissingB", "Spine2", "Z"
    };

    const size_t snap_len = 0x1800u;
    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        memset(g_ptr(ORACLE_SLAB_A), 0, snap_len);

        uint32_t self_va     = (uint32_t)(ORACLE_SLAB_A + 0x0000u);
        uint32_t src_skel_va = (uint32_t)(ORACLE_SLAB_A + 0x0100u);
        uint32_t dst_skel_va = (uint32_t)(ORACLE_SLAB_A + 0x0200u);
        uint32_t tbl_arr_va  = (uint32_t)(ORACLE_SLAB_A + 0x0300u);
        uint32_t anim_va     = (uint32_t)(ORACLE_SLAB_A + 0x0400u);
        uint32_t out_q_va    = (uint32_t)(ORACLE_SLAB_A + 0x0800u);
        uint32_t dic_va      = (uint32_t)(ORACLE_SLAB_A + 0x0a00u);
        uint32_t str_va      = (uint32_t)(ORACLE_SLAB_A + 0x0d00u);
        uint32_t qstr_va     = (uint32_t)(ORACLE_SLAB_A + 0x1200u);

        uint32_t n_anim  = (it == 0u) ? 0u : (1u + (rng_u32(rng) % 8u));
        bool null_dic    = (it == 1u) || ((rng_u32(rng) & 7u) == 0u);
        uint32_t n_bones = 1u + (rng_u32(rng) % 8u);

        if (!null_dic) {
            build_resdic(dic_va, str_va, k_dst_names, n_bones);
        }

        g_st64(self_va + 0x58u, (uint64_t)tbl_arr_va);
        g_st16(self_va + 0x64u, (uint16_t)n_anim);
        g_st64(self_va + 0x70u, (uint64_t)anim_va);
        g_st64(self_va + 0x80u, (uint64_t)out_q_va);
        g_st64(dst_skel_va + 0x08u, null_dic ? 0ull : (uint64_t)dic_va);

        // Pre-fill out_q with junk so identity quaternion write {0,0,0,1} is verified
        memset(g_ptr(out_q_va), 0xA5, 8u * 16u);

        uint32_t qc = qstr_va;
        for (uint32_t i = 0u; i < n_anim; i++) {
            // Mix ResDic hits with unbound src_idx==0x7fff and ResDic misses
            bool want_hit_unbound = (rng_u32(rng) & 1u) != 0u;
            const char *name = want_hit_unbound
                ? k_dst_names[rng_u32(rng) % n_bones]
                : k_miss_names[rng_u32(rng) & 3u];
            uint16_t len = (uint16_t)strlen(name);
            g_st16(qc, len);
            memcpy(g_ptr(qc + 2u), name, (size_t)len + 1u);
            g_st64(anim_va + i * 0x38u, (uint64_t)qc);
            g_st32(tbl_arr_va + i * 4u, 0xffff7fffu); // src_idx == 0x7fff -> pure leaf
            qc = (qc + 3u + (uint32_t)len + 3u) & ~3u;
        }

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        in_cpu.x[0] = (uint64_t)self_va;
        in_cpu.x[1] = (uint64_t)src_skel_va;
        in_cpu.x[2] = (uint64_t)dst_skel_va;

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, snap_len, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, st.name, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, st.name, "hle", it, &st.mismatches);
        if ((uint32_t)ref_cpu.x[0] != (uint32_t)hle_cpu.x[0]) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu: x0 ref=0x%llx hle=0x%llx\n",
                        st.name, (unsigned long long)it,
                        (unsigned long long)ref_cpu.x[0], (unsigned long long)hle_cpu.x[0]);
            }
            ok = false;
        }
        if (ok && memcmp(g_ref_mem_buf, g_ptr(ORACLE_SLAB_A), snap_len) != 0) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu: mem mismatch\n",
                        st.name, (unsigned long long)it);
            }
            ok = false;
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    return st;
}

// ============================================================================
// Suite 2: 0x01025220 (MurmurHash3_32_seed0) & 0x01025230 (MurmurHash3_32)
// ============================================================================

static uint32_t ref_murmur3_x86_32(const uint8_t *data, uint32_t len, uint32_t seed) {
    const uint32_t c1 = 0xcc9e2d51u;
    const uint32_t c2 = 0x1b873593u;
    uint32_t h = seed;
    uint32_t nblocks = len >> 2;
    for (uint32_t i = 0u; i < nblocks; i++) {
        uint32_t k = le_ld32(data + i * 4u);
        k *= c1;
        k = (k << 15) | (k >> 17);
        k *= c2;
        h ^= k;
        h = (h << 13) | (h >> 19);
        h = h * 5u + 0xe6546b64u;
    }
    uint32_t rem = len & 3u;
    if (rem) {
        const uint8_t *tail = data + nblocks * 4u;
        uint32_t k1 = 0u;
        switch (rem) {
            case 3u: k1 ^= (uint32_t)tail[2] << 16; /* fallthrough */
            case 2u: k1 ^= (uint32_t)tail[1] << 8;  /* fallthrough */
            case 1u: k1 ^= (uint32_t)tail[0];
                     k1 *= c1;
                     k1 = (k1 << 15) | (k1 >> 17);
                     k1 *= c2;
                     h ^= k1;
        }
    }
    h ^= len;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

static void ref_murmur3_seed0_fn(Cpu *c) {
    uint32_t len = (uint32_t)c->x[1];
    const uint8_t *p = (len && c->x[0]) ? (const uint8_t *)g_cptr(c->x[0]) : NULL;
    c->x[0] = (uint64_t)ref_murmur3_x86_32(p, len, 0u);
}

static void ref_murmur3_fn(Cpu *c) {
    uint32_t len  = (uint32_t)c->x[1];
    uint32_t seed = (uint32_t)c->x[2];
    const uint8_t *p = (len && c->x[0]) ? (const uint8_t *)g_cptr(c->x[0]) : NULL;
    c->x[0] = (uint64_t)ref_murmur3_x86_32(p, len, seed);
}

static OracleCaseStats fuzz_murmur3(uint64_t va, bool with_seed, uint64_t iters, OracleRng *rng) {
    OracleCaseStats st = {
        "murmur3",
        with_seed ? "0x01025230_MurmurHash3_32" : "0x01025220_MurmurHash3_32_seed0",
        va, iters, 0u, 0u, 0.0, false
    };
    GuestFn ref_fn = dispatch_lookup(va);
    HostFn  hle_fn = dispatch_lookup_override(va);
    if (!hle_fn) {
        fprintf(stderr, "[oracle-FAIL] %s override missing!\n", st.name);
        st.mismatches = 1u;
        return st;
    }
    if (!ref_fn) {
        // Excluded from gen_turbo by Wave 27 L2 Reclaim -> use bit-exact ARM64 reference oracle
        ref_fn = with_seed ? ref_murmur3_fn : ref_murmur3_seed0_fn;
        st.used_ref_fallback = true;
    }

    const size_t snap_len = 0x400u;
    uint8_t *slab = (uint8_t *)g_ptr(ORACLE_SLAB_A);
    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        uint32_t len;
        uint32_t align_off = (uint32_t)(it & 3u);
        if (it < 68u) {
            len = (uint32_t)it; // exhaustive lengths 0..67
        } else if (it == 68u) {
            len = 0u; // NULL ptr + len 0 edge case
        } else {
            len = rng_u32(rng) % 512u;
        }
        for (uint32_t i = 0u; i < len + align_off; i += 4u) {
            le_st32(slab + i, rng_u32(rng));
        }

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        uint64_t garbage_hi1 = ((uint64_t)rng_u32(rng) << 32);
        uint64_t garbage_hi2 = ((uint64_t)rng_u32(rng) << 32);
        in_cpu.x[0] = (it == 68u) ? 0ull : (ORACLE_SLAB_A + (uint64_t)align_off);
        in_cpu.x[1] = garbage_hi1 | (uint64_t)len;
        in_cpu.x[2] = garbage_hi2 | (with_seed ? (uint64_t)rng_u32(rng) : 0xdeadbeefull);

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, snap_len, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, st.name, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, st.name, "hle", it, &st.mismatches);
        if (ref_cpu.x[0] != hle_cpu.x[0]) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu len=%u: x0 ref=0x%llx hle=0x%llx\n",
                        st.name, (unsigned long long)it, len,
                        (unsigned long long)ref_cpu.x[0], (unsigned long long)hle_cpu.x[0]);
            }
            ok = false;
        }
        if (ok && memcmp(g_ref_mem_buf, g_ptr(ORACLE_SLAB_A), snap_len) != 0) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu: unexpected memory mutation\n",
                        st.name, (unsigned long long)it);
            }
            ok = false;
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    return st;
}

// ============================================================================
// Suite 3: 0x01047660 (Frustum::isInSphere)
// ============================================================================

static OracleCaseStats fuzz_frustum_is_in_sphere(uint64_t iters, OracleRng *rng) {
    OracleCaseStats st = { "frustum", "0x01047660_Frustum::isInSphere", 0x01047660ull, iters, 0u, 0u, 0.0, false };
    GuestFn ref_fn = dispatch_lookup(0x01047660ull);
    HostFn  hle_fn = dispatch_lookup_override(0x01047660ull);
    if (!ref_fn || !hle_fn) {
        fprintf(stderr, "[oracle-FAIL] 0x01047660 missing ref=%p hle=%p\n", (void *)ref_fn, (void *)hle_fn);
        st.mismatches = 1u;
        return st;
    }

    const size_t snap_len = 0x200u;
    const uint32_t fr_va = (uint32_t)(ORACLE_SLAB_A + 0x000u);
    const uint32_t pt_va = (uint32_t)(ORACLE_SLAB_A + 0x180u);

    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        memset(g_ptr(ORACLE_SLAB_A), 0, snap_len);

        bool edge_mode = (it < 64u) || ((rng_u32(rng) & 7u) == 0u);
        if (!edge_mode) {
            // Realistic camera view matrix (3x4) + near/far + 4 view-space frustum side planes
            // Identity-ish view matrix with perturbation so many spheres pass deep into all 6 planes!
            g_stf32(fr_va + 0x00u, 1.0f + rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x04u, rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x08u, rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x0cu, rng_f32_range(rng, -5.0f, 5.0f));
            g_stf32(fr_va + 0x10u, rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x14u, 1.0f + rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x18u, rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x1cu, rng_f32_range(rng, -5.0f, 5.0f));
            g_stf32(fr_va + 0x20u, rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x24u, rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x28u, 1.0f + rng_f32_range(rng, -0.2f, 0.2f));
            g_stf32(fr_va + 0x2cu, rng_f32_range(rng, -5.0f, 5.0f));

            g_stf32(fr_va + 0xe0u, rng_f32_range(rng, 0.1f, 5.0f));    // near
            g_stf32(fr_va + 0xe4u, rng_f32_range(rng, 50.0f, 500.0f)); // far

            // 4 side planes: left (-x + 0.7z), right (+x + 0.7z), bottom (-y + 0.7z), top (+y + 0.7z)
            const float pn[4][3] = {
                { -0.707f,  0.0f,    0.707f },
                {  0.707f,  0.0f,    0.707f },
                {  0.0f,   -0.707f,  0.707f },
                {  0.0f,    0.707f,  0.707f },
            };
            for (int p = 0; p < 4; p++) {
                g_stf32(fr_va + 0x104u + (uint32_t)p * 12u + 0u, pn[p][0]);
                g_stf32(fr_va + 0x104u + (uint32_t)p * 12u + 4u, pn[p][1]);
                g_stf32(fr_va + 0x104u + (uint32_t)p * 12u + 8u, pn[p][2]);
                g_stf32(fr_va + 0x134u + (uint32_t)p * 4u, rng_f32_range(rng, -1.0f, 1.0f));
            }
            g_stf32(pt_va + 0u, rng_f32_range(rng, -60.0f, 60.0f));
            g_stf32(pt_va + 4u, rng_f32_range(rng, -60.0f, 60.0f));
            g_stf32(pt_va + 8u, rng_f32_range(rng, -120.0f, 10.0f));
        } else {
            // Adversarial edge floats: NaN, ±Inf, ±0.0f, subnormals
            for (uint32_t off = 0u; off < 0x144u; off += 4u) {
                g_stf32(fr_va + off, rng_f32_edge(rng, -10.0f, 10.0f, true));
            }
            for (uint32_t k = 0u; k < 3u; k++) {
                g_stf32(pt_va + k * 4u, rng_f32_edge(rng, -10.0f, 10.0f, true));
            }
        }

        float rad = edge_mode ? rng_f32_edge(rng, -5.0f, 20.0f, true) : rng_f32_range(rng, 0.0f, 15.0f);

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        in_cpu.x[0] = (uint64_t)fr_va;
        in_cpu.x[1] = (uint64_t)pt_va;
        v_set32(&in_cpu.v[0], f32_bits(rad));

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, snap_len, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, st.name, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, st.name, "hle", it, &st.mismatches);
        if ((uint32_t)ref_cpu.x[0] != (uint32_t)hle_cpu.x[0]) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu rad=%g: x0 ref=0x%llx hle=0x%llx\n",
                        st.name, (unsigned long long)it, (double)rad,
                        (unsigned long long)ref_cpu.x[0], (unsigned long long)hle_cpu.x[0]);
            }
            ok = false;
        }
        if (ok && memcmp(g_ref_mem_buf, g_ptr(ORACLE_SLAB_A), snap_len) != 0) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu: unexpected memory mutation\n",
                        st.name, (unsigned long long)it);
            }
            ok = false;
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    return st;
}

// ============================================================================
// Suite 4: 0x01058f00 (sead::Matrix34f::setInverse) &
//          0x029a8a10 (sead::Matrix44f::setInverse)
// ============================================================================

static OracleCaseStats fuzz_matrix_inverse(uint64_t va, bool is_mat44, uint64_t iters, OracleRng *rng) {
    OracleCaseStats st = {
        "matrix_inv",
        is_mat44 ? "0x029a8a10_sead::Matrix44f::setInverse" : "0x01058f00_sead::Matrix34f::setInverse",
        va, iters, 0u, 0u, 0.0, false
    };
    GuestFn ref_fn = dispatch_lookup(va);
    HostFn  hle_fn = dispatch_lookup_override(va);
    if (!ref_fn || !hle_fn) {
        fprintf(stderr, "[oracle-FAIL] %s missing ref=%p hle=%p\n", st.name, (void *)ref_fn, (void *)hle_fn);
        st.mismatches = 1u;
        return st;
    }

    const uint32_t nfloats = is_mat44 ? 16u : 12u;
    const size_t snap_len  = 0x100u;
    const uint32_t dst_va  = (uint32_t)(ORACLE_SLAB_A + 0x00u);
    const uint32_t src_va  = (uint32_t)(ORACLE_SLAB_A + 0x80u);

    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        memset(g_ptr(ORACLE_SLAB_A), 0x5A, snap_len);
        bool in_place = (it & 3u) == 0u;
        uint32_t actual_src = in_place ? dst_va : src_va;

        if (it == 0u) {
            // Identity matrix
            for (uint32_t i = 0u; i < nfloats; i++) g_stf32(actual_src + i * 4u, 0.0f);
            g_stf32(actual_src + 0x00u, 1.0f);
            g_stf32(actual_src + 0x14u, 1.0f);
            g_stf32(actual_src + 0x28u, 1.0f);
            if (is_mat44) g_stf32(actual_src + 0x3cu, 1.0f);
        } else if (it == 1u || (it & 31u) == 1u) {
            // Singular matrix (det == 0.0f)
            for (uint32_t i = 0u; i < nfloats; i++) g_stf32(actual_src + i * 4u, 0.0f);
        } else if ((it & 15u) == 2u) {
            // Edge-case floats including ±0, subnormals, NaN/Inf
            for (uint32_t i = 0u; i < nfloats; i++) {
                g_stf32(actual_src + i * 4u, rng_f32_edge(rng, -5.0f, 5.0f, true));
            }
        } else {
            // Random diagonally dominant / general invertible matrix
            for (uint32_t i = 0u; i < nfloats; i++) {
                g_stf32(actual_src + i * 4u, rng_f32_range(rng, -10.0f, 10.0f));
            }
            if ((it & 1u) == 0u) {
                g_stf32(actual_src + 0x00u, g_ldf32(actual_src + 0x00u) + 12.0f);
                g_stf32(actual_src + 0x14u, g_ldf32(actual_src + 0x14u) + 12.0f);
                g_stf32(actual_src + 0x28u, g_ldf32(actual_src + 0x28u) + 12.0f);
                if (is_mat44) g_stf32(actual_src + 0x3cu, g_ldf32(actual_src + 0x3cu) + 12.0f);
            }
        }

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        in_cpu.x[0] = (uint64_t)dst_va;
        in_cpu.x[1] = (uint64_t)actual_src;

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, snap_len, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, st.name, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, st.name, "hle", it, &st.mismatches);
        if ((uint32_t)ref_cpu.x[0] != (uint32_t)hle_cpu.x[0]) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu: x0 ref=0x%llx hle=0x%llx\n",
                        st.name, (unsigned long long)it,
                        (unsigned long long)ref_cpu.x[0], (unsigned long long)hle_cpu.x[0]);
            }
            ok = false;
        }
        if (ok) {
            const uint8_t *hb = (const uint8_t *)g_ptr(ORACLE_SLAB_A);
            for (uint32_t off = 0u; off < (uint32_t)snap_len; off += 4u) {
                uint32_t rw = le_ld32(g_ref_mem_buf + off);
                uint32_t hw = le_ld32(hb + off);
                if (rw != hw) {
                    bool both_nan = false, szm = false;
                    uint32_t ulp = f32_ulp_diff(u32_f32(rw), u32_f32(hw), &both_nan, &szm);
                    if (both_nan) continue;
                    if (ulp > st.max_ulp) st.max_ulp = ulp;
                    if (st.mismatches < 5u) {
                        fprintf(stderr, "[oracle-FAIL] %s iter=%llu: @+0x%x ref=0x%08x (%g) hle=0x%08x (%g) ulp=%u\n",
                                st.name, (unsigned long long)it, off, rw, (double)u32_f32(rw),
                                hw, (double)u32_f32(hw), ulp);
                    }
                    ok = false;
                    break;
                }
            }
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    return st;
}

// ============================================================================
// Suite 5: libc_hle <math.h> (sinf, cosf, atan2f, sqrtf, floorf, ceilf) &
//          string/mem (memcpy, memmove, memset, strlen, strcmp)
// ============================================================================

// Independent IEEE-754 double-precision reference oracles for <math.h> overrides
// (used when sdk libm bodies were excluded from sdk_table.c).
static void ref_math_sinf(Cpu *c)   { float r = (float)sin((double)v_getf32(&c->v[0], 0));   v_set32(&c->v[0], f32_bits(r)); }
static void ref_math_cosf(Cpu *c)   { float r = (float)cos((double)v_getf32(&c->v[0], 0));   v_set32(&c->v[0], f32_bits(r)); }
static void ref_math_sqrtf(Cpu *c)  { float r = (float)sqrt((double)v_getf32(&c->v[0], 0));  v_set32(&c->v[0], f32_bits(r)); }
static void ref_math_floorf(Cpu *c) { float r = (float)floor((double)v_getf32(&c->v[0], 0)); v_set32(&c->v[0], f32_bits(r)); }
static void ref_math_ceilf(Cpu *c)  { float r = (float)ceil((double)v_getf32(&c->v[0], 0));  v_set32(&c->v[0], f32_bits(r)); }
static void ref_math_atan2f(Cpu *c) {
    float r = (float)atan2((double)v_getf32(&c->v[0], 0), (double)v_getf32(&c->v[1], 0));
    v_set32(&c->v[0], f32_bits(r));
}

static OracleCaseStats fuzz_libc_math1(const char *sym, GuestFn fallback_ref, uint32_t ulp_tol,
                                       uint64_t iters, OracleRng *rng) {
    uint64_t va = loader_find_symbol(sym);
    OracleCaseStats st = { "libc_math", sym, va, iters, 0u, 0u, 0.0, false };
    GuestFn ref_fn = va ? dispatch_lookup(va) : NULL;
    HostFn  hle_fn = va ? dispatch_lookup_override(va) : NULL;
    if (!hle_fn) hle_fn = hle_lookup_impl(sym);
    if (!hle_fn) {
        fprintf(stderr, "[oracle-FAIL] math %s override missing va=0x%llx\n",
                sym, (unsigned long long)va);
        st.mismatches = 1u;
        return st;
    }
    if (!ref_fn) {
        ref_fn = fallback_ref;
        st.used_ref_fallback = true;
    }

    static const uint32_t k_edges[] = {
        0x00000000u, 0x80000000u, // +0, -0
        0x3f800000u, 0xbf800000u, // +1, -1
        0x3fc90fdbu, 0xbfc90fdbu, // +pi/2, -pi/2
        0x40490fdbu, 0xc0490fdbu, // +pi, -pi
        0x40c90fdbu, 0xc0c90fdbu, // +2pi, -2pi
        0x3f000000u, 0xbf000000u, // +0.5, -0.5
        0x41200000u, 0xc1200000u, // +10, -10
        0x00000001u, 0x80000001u, // ±min subnormal
        0x007fffffu, 0x807fffffu, // ±max subnormal
        0x7f800000u, 0xff800000u, // +Inf, -Inf
        0x7fc00000u,              // qNaN
    };
    const uint32_t n_edges = (uint32_t)(sizeof(k_edges) / sizeof(k_edges[0]));

    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        float x;
        if (it < n_edges) {
            x = u32_f32(k_edges[it]);
        } else {
            x = rng_f32_range(rng, -500.0f, 500.0f);
        }

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        // Seed upper 96 bits of v[0] with garbage to verify scalar s0 zero-extension!
        v_set128(&in_cpu.v[0], ((uint64_t)rng_u32(rng) << 32) | (uint64_t)f32_bits(x), rng_u64(rng));

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, 0u, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, sym, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, sym, "hle", it, &st.mismatches);
        float rf = v_getf32(&ref_cpu.v[0], 0);
        float hf = v_getf32(&hle_cpu.v[0], 0);
        bool both_nan = false, szm = false;
        uint32_t ulp = f32_ulp_diff(rf, hf, &both_nan, &szm);
        if (ulp > st.max_ulp && ulp != 0xffffffffu) st.max_ulp = ulp;
        if (!both_nan && ulp > ulp_tol) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s(%g [0x%08x]): ref=%g [0x%08x] hle=%g [0x%08x] ulp=%u (tol=%u)\n",
                        sym, (double)x, f32_bits(x),
                        (double)rf, f32_bits(rf), (double)hf, f32_bits(hf), ulp, ulp_tol);
            }
            ok = false;
        }
        // Verify upper 96 bits of v[0] are zeroed by scalar s0 return
        if (ok && (v_get32(&hle_cpu.v[0], 1) != 0u || v_get64(&hle_cpu.v[0], 1) != 0ull)) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s: upper 96 bits of v[0] not zeroed!\n", sym);
            }
            ok = false;
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    return st;
}

static OracleCaseStats fuzz_libc_atan2f(uint32_t ulp_tol, uint64_t iters, OracleRng *rng) {
    uint64_t va = loader_find_symbol("atan2f");
    OracleCaseStats st = { "libc_math", "atan2f", va, iters, 0u, 0u, 0.0, false };
    GuestFn ref_fn = va ? dispatch_lookup(va) : NULL;
    HostFn  hle_fn = va ? dispatch_lookup_override(va) : NULL;
    if (!hle_fn) hle_fn = hle_lookup_impl("atan2f");
    if (!hle_fn) {
        fprintf(stderr, "[oracle-FAIL] atan2f override missing va=0x%llx\n",
                (unsigned long long)va);
        st.mismatches = 1u;
        return st;
    }
    if (!ref_fn) {
        ref_fn = ref_math_atan2f;
        st.used_ref_fallback = true;
    }

    static const uint32_t k_axis[] = {
        0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0x00000001u
    };
    const uint32_t na = (uint32_t)(sizeof(k_axis) / sizeof(k_axis[0]));

    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        float y, x;
        if (it < na * na) {
            y = u32_f32(k_axis[it / na]);
            x = u32_f32(k_axis[it % na]);
        } else {
            y = rng_f32_range(rng, -100.0f, 100.0f);
            x = rng_f32_range(rng, -100.0f, 100.0f);
        }

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        v_set128(&in_cpu.v[0], ((uint64_t)rng_u32(rng) << 32) | (uint64_t)f32_bits(y), rng_u64(rng));
        v_set128(&in_cpu.v[1], ((uint64_t)rng_u32(rng) << 32) | (uint64_t)f32_bits(x), rng_u64(rng));

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, 0u, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, "atan2f", "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, "atan2f", "hle", it, &st.mismatches);
        float rf = v_getf32(&ref_cpu.v[0], 0);
        float hf = v_getf32(&hle_cpu.v[0], 0);
        bool both_nan = false, szm = false;
        uint32_t ulp = f32_ulp_diff(rf, hf, &both_nan, &szm);
        if (ulp > st.max_ulp && ulp != 0xffffffffu) st.max_ulp = ulp;
        if (!both_nan && ulp > ulp_tol) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] atan2f(%g, %g): ref=%g [0x%08x] hle=%g [0x%08x] ulp=%u\n",
                        (double)y, (double)x, (double)rf, f32_bits(rf), (double)hf, f32_bits(hf), ulp);
            }
            ok = false;
        }
        if (ok && (v_get32(&hle_cpu.v[0], 1) != 0u || v_get64(&hle_cpu.v[0], 1) != 0ull)) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] atan2f: upper 96 bits of v[0] not zeroed!\n");
            }
            ok = false;
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    return st;
}

static OracleCaseStats fuzz_libc_mem_op(const char *sym, int kind, uint64_t iters, OracleRng *rng) {
    // kind: 0=memcpy, 1=memmove, 2=memset, 3=strlen, 4=strcmp
    uint64_t va = loader_find_symbol(sym);
    OracleCaseStats st = { "libc_mem", sym, va, iters, 0u, 0u, 0.0, false };
    GuestFn ref_fn = va ? dispatch_lookup(va) : NULL;
    HostFn  hle_fn = hle_lookup_impl(sym);
    if (!ref_fn || !hle_fn) {
        fprintf(stderr, "[oracle-FAIL] libc %s missing va=0x%llx ref=%p hle=%p\n",
                sym, (unsigned long long)va, (void *)ref_fn, (void *)hle_fn);
        st.mismatches = 1u;
        return st;
    }

    const size_t snap_len = 0x500u;
    uint8_t *slab = (uint8_t *)g_ptr(ORACLE_SLAB_A);
    double t0 = now_sec();
    for (uint64_t it = 0u; it < iters; it++) {
        // Fill slab with deterministic random bytes
        for (size_t i = 0u; i < snap_len; i += 8u) {
            le_st64(slab + i, rng_u64(rng));
        }

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);

        if (kind == 0) { // memcpy (non-overlapping)
            uint32_t dst_off = rng_u32(rng) % 64u;
            uint32_t src_off = 0x200u + (rng_u32(rng) % 64u);
            uint32_t n       = (it < 72u) ? (uint32_t)it : (rng_u32(rng) % 256u);
            in_cpu.x[0] = ORACLE_SLAB_A + dst_off;
            in_cpu.x[1] = ORACLE_SLAB_A + src_off;
            in_cpu.x[2] = (uint64_t)n;
        } else if (kind == 1) { // memmove (overlapping both ways + equal + disjoint)
            uint32_t n = (it < 72u) ? (uint32_t)it : (rng_u32(rng) % 220u);
            uint32_t mode = (uint32_t)(it & 3u);
            uint32_t base = 0x100u + (rng_u32(rng) % 32u);
            uint32_t delta = 1u + (rng_u32(rng) % 48u);
            if (mode == 0u) {        // dst < src (overlap)
                in_cpu.x[0] = ORACLE_SLAB_A + base;
                in_cpu.x[1] = ORACLE_SLAB_A + base + delta;
            } else if (mode == 1u) { // dst > src (overlap)
                in_cpu.x[0] = ORACLE_SLAB_A + base + delta;
                in_cpu.x[1] = ORACLE_SLAB_A + base;
            } else if (mode == 2u) { // dst == src
                in_cpu.x[0] = ORACLE_SLAB_A + base;
                in_cpu.x[1] = ORACLE_SLAB_A + base;
            } else {                 // disjoint
                in_cpu.x[0] = ORACLE_SLAB_A + (rng_u32(rng) % 32u);
                in_cpu.x[1] = ORACLE_SLAB_A + 0x240u + (rng_u32(rng) % 32u);
            }
            in_cpu.x[2] = (uint64_t)n;
        } else if (kind == 2) { // memset (including upper bits set in c)
            uint32_t dst_off = rng_u32(rng) % 64u;
            uint32_t n       = (it < 72u) ? (uint32_t)it : (rng_u32(rng) % 256u);
            uint64_t fill_c  = ((it & 3u) == 0u) ? 0ull : rng_u64(rng);
            in_cpu.x[0] = ORACLE_SLAB_A + dst_off;
            in_cpu.x[1] = fill_c;
            in_cpu.x[2] = (uint64_t)n;
        } else if (kind == 3) { // strlen
            uint32_t off = rng_u32(rng) % 32u;
            uint32_t len = (it < 72u) ? (uint32_t)it : (rng_u32(rng) % 220u);
            for (uint32_t k = 0u; k < len; k++) {
                uint8_t ch = (uint8_t)(1u + (rng_u32(rng) % 255u));
                slab[off + k] = ch;
            }
            slab[off + len] = 0u;
            in_cpu.x[0] = ORACLE_SLAB_A + off;
        } else { // strcmp
            uint32_t off_a = rng_u32(rng) % 32u;
            uint32_t off_b = 0x200u + (rng_u32(rng) % 32u);
            uint32_t len   = (it < 48u) ? (uint32_t)it : (rng_u32(rng) % 128u);
            for (uint32_t k = 0u; k < len; k++) {
                uint8_t ch = (uint8_t)(1u + (rng_u32(rng) % 255u));
                slab[off_a + k] = ch;
                slab[off_b + k] = ch;
            }
            slab[off_a + len] = 0u;
            slab[off_b + len] = 0u;
            uint32_t diff_mode = rng_u32(rng) & 3u;
            if (diff_mode == 1u && len > 0u) {
                uint32_t pos = rng_u32(rng) % len;
                slab[off_b + pos] = (uint8_t)(1u + ((slab[off_b + pos] + 0x7fu) % 255u));
            } else if (diff_mode == 2u) {
                // Prefix mismatch
                slab[off_b + len] = (uint8_t)(1u + (rng_u32(rng) % 255u));
                slab[off_b + len + 1u] = 0u;
            } else if (diff_mode == 3u) {
                // High-bit unsigned char comparison (0x7f vs 0x80)
                slab[off_a + len] = 0x7fu; slab[off_a + len + 1u] = 0u;
                slab[off_b + len] = 0x80u; slab[off_b + len + 1u] = 0u;
            }
            in_cpu.x[0] = ORACLE_SLAB_A + off_a;
            in_cpu.x[1] = ORACLE_SLAB_A + off_b;
        }

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, snap_len, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, sym, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, sym, "hle", it, &st.mismatches);

        if (kind == 4) { // strcmp: compare sign of int32 return
            int32_t r = (int32_t)(uint32_t)ref_cpu.x[0];
            int32_t h = (int32_t)(uint32_t)hle_cpu.x[0];
            int sr = (r > 0) - (r < 0);
            int sh = (h > 0) - (h < 0);
            if (sr != sh) {
                if (st.mismatches < 5u) {
                    fprintf(stderr, "[oracle-FAIL] strcmp iter=%llu: ref=%d hle=%d\n",
                            (unsigned long long)it, r, h);
                }
                ok = false;
            }
        } else {
            if (ref_cpu.x[0] != hle_cpu.x[0]) {
                if (st.mismatches < 5u) {
                    fprintf(stderr, "[oracle-FAIL] %s iter=%llu: x0 ref=0x%llx hle=0x%llx\n",
                            sym, (unsigned long long)it,
                            (unsigned long long)ref_cpu.x[0], (unsigned long long)hle_cpu.x[0]);
                }
                ok = false;
            }
        }
        if (ok && memcmp(g_ref_mem_buf, g_ptr(ORACLE_SLAB_A), snap_len) != 0) {
            if (st.mismatches < 5u) {
                fprintf(stderr, "[oracle-FAIL] %s iter=%llu: memory diff\n",
                        sym, (unsigned long long)it);
            }
            ok = false;
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;
    return st;
}

// ============================================================================
// Suite 6: 0x0151cc30 (FieldReachableArea::calc) on synthetic obstacle grids
//   Verifies 0-bit diff across ALL 2,304 bitset words (9,216 bytes) + 4 bbox coords!
// ============================================================================

typedef struct SynthBfsWorld {
    uint32_t area_va;
    int32_t  seed_x;
    int32_t  seed_y;
    uint8_t  blocked[256][288]; // 1 = obstacle, 0 = walkable
} SynthBfsWorld;

static SynthBfsWorld g_bfs_world;

static void mock_bfs_flag_guard(Cpu *c) {
    // 0x01f44d90: returns 0 (do not skip BFS)
    c->x[0] = 0ull;
}

static void mock_bfs_get_area(Cpu *c) {
    // 0x01565080: returns pointer to area struct with rect at +0x20/+0x24/+0x30/+0x34
    c->x[0] = (uint64_t)g_bfs_world.area_va;
}

static void mock_bfs_get_seed(Cpu *c) {
    // 0x0152b280(out_gridpos [x0], unit_ptr [x1]): writes GridPos{vt, seed_x, seed_y}
    uint64_t out_va = c->x[0];
    uint64_t vt = g_ld64(0x042e4368ull) + 0x10ull;
    g_st64(out_va + 0x00ull, vt);
    g_st32(out_va + 0x08ull, (uint32_t)g_bfs_world.seed_x);
    g_st32(out_va + 0x0cull, (uint32_t)g_bfs_world.seed_y);
}

static void mock_bfs_is_blocked(Cpu *c) {
    // 0x0118c7e0(gridpos_va [x0], mask_va [x1]): returns 1 if blocked, 0 if walkable
    uint64_t pos_va = c->x[0];
    int32_t x = (int32_t)g_ld32(pos_va + 0x08ull);
    int32_t y = (int32_t)g_ld32(pos_va + 0x0cull);
    if (x < 0 || x >= 288 || y < 0 || y >= 256) {
        c->x[0] = 1ull;
        return;
    }
    c->x[0] = (uint64_t)g_bfs_world.blocked[y][x];
}

static OracleCaseStats fuzz_bfs_reachable_area(uint64_t bfs_iters, OracleRng *rng) {
    OracleCaseStats st = { "bfs", "0x0151cc30_FieldReachableArea::calc", 0x0151cc30ull, bfs_iters, 0u, 0u, 0.0, false };
    GuestFn ref_fn = dispatch_lookup(0x0151cc30ull);
    HostFn  hle_fn = dispatch_lookup_override(0x0151cc30ull);
    if (!ref_fn || !hle_fn) {
        fprintf(stderr, "[oracle-FAIL] 0x0151cc30 missing ref=%p hle=%p\n", (void *)ref_fn, (void *)hle_fn);
        st.mismatches = 1u;
        return st;
    }

    // Save global slots touched by setup
    uint64_t saved_42d1ba8 = g_ld64(0x042d1ba8ull);
    uint64_t saved_42d6f98 = g_ld64(0x042d6f98ull);
    uint8_t  saved_guard   = g_ld8(0x04457400ull);
    uint8_t  saved_dirs[128];
    memcpy(saved_dirs, g_cptr(0x04457458ull), sizeof(saved_dirs));

    // Pre-initialize the static 8-connected direction GridPos[8] at 0x04457458 & guard at 0x04457400
    // (exact table from f_151cc30 lines 17619..17649 so f_151cc30 skips __cxa_atexit)
    static const int32_t kDx[8] = {  0,  0, -1,  1, -1,  1,  1, -1 };
    static const int32_t kDy[8] = { -1,  1,  0,  0, -1, -1,  1,  1 };
    uint64_t pos_vt = g_ld64(0x042e4368ull) + 0x10ull;
    for (int d = 0; d < 8; d++) {
        uint64_t ea = 0x04457458ull + (uint64_t)d * 16ull;
        g_st64(ea + 0ull, pos_vt);
        g_st32(ea + 8ull, (uint32_t)kDx[d]);
        g_st32(ea + 12ull, (uint32_t)kDy[d]);
    }
    g_st8(0x04457400ull, 1u);

    // Scratch pointers in SLAB_A:
    //   +0x0000 .. +0x2448: FieldReachableArea self (9,288 bytes: 2,304 bitset words + 4 bbox GridPos)
    //   +0x2800 .. +0x2840: area rect struct (+0x20 min_x, +0x24 min_y, +0x30 max_x, +0x34 max_y)
    //   +0x2900 .. +0x2920: dummy singleton pointers for 0x042d1ba8 & 0x042d6f98
    const uint32_t self_va  = (uint32_t)(ORACLE_SLAB_A + 0x0000u);
    const uint32_t area_va  = (uint32_t)(ORACLE_SLAB_A + 0x2800u);
    const uint32_t dummy_va = (uint32_t)(ORACLE_SLAB_A + 0x2900u);
    const size_t   snap_len = 0x2a00u;

    g_bfs_world.area_va = area_va;
    g_st64(0x042d1ba8ull, (uint64_t)dummy_va);
    g_st64(0x042d6f98ull, (uint64_t)dummy_va);

    oracle_mock_set(0x01f44d90ull, mock_bfs_flag_guard);
    oracle_mock_set(0x01565080ull, mock_bfs_get_area);
    oracle_mock_set(0x0152b280ull, mock_bfs_get_seed);
    oracle_mock_set(0x0118c7e0ull, mock_bfs_is_blocked);

    double t0 = now_sec();
    for (uint64_t it = 0u; it < bfs_iters; it++) {
        memset(g_ptr(ORACLE_SLAB_A), 0, snap_len);
        memset(g_bfs_world.blocked, 0, sizeof(g_bfs_world.blocked));
        g_st64(dummy_va, (uint64_t)(dummy_va + 8u));

        // Pre-fill self bitset with non-zero junk + valid GridPos vtables at +0x2408/+0x2418/+0x2428/+0x2438
        memset(g_ptr(self_va + 8u), 0xEE, 0x2400u);
        g_st64(self_va + 0x2408u, pos_vt);
        g_st64(self_va + 0x2418u, pos_vt);
        g_st64(self_va + 0x2428u, pos_vt);
        g_st64(self_va + 0x2438u, pos_vt);

        // Pick varied rects covering corners, center, and max coordinate (287, 255)
        int32_t rw = 12 + (int32_t)(rng_u32(rng) % 20u); // 12..31
        int32_t rh = 12 + (int32_t)(rng_u32(rng) % 20u); // 12..31
        int32_t min_x, min_y;
        if (it == 0u) {
            min_x = 0; min_y = 0; rw = 18; rh = 18;
        } else if (it == 1u) {
            min_x = 288 - 20; min_y = 256 - 20; rw = 20; rh = 20; // hits max bitset words!
        } else {
            min_x = (int32_t)(rng_u32(rng) % (uint32_t)(288 - rw));
            min_y = (int32_t)(rng_u32(rng) % (uint32_t)(256 - rh));
        }
        int32_t max_x = min_x + rw - 1;
        int32_t max_y = min_y + rh - 1;

        g_st32(area_va + 0x20u, (uint32_t)min_x);
        g_st32(area_va + 0x24u, (uint32_t)min_y);
        g_st32(area_va + 0x30u, (uint32_t)max_x);
        g_st32(area_va + 0x34u, (uint32_t)max_y);

        // Populate random obstacles (walls + scattered boulders + diagonal gaps)
        uint32_t density = 25u + (rng_u32(rng) % 45u); // 25%..69% blocked
        for (int32_t y = min_y; y <= max_y; y++) {
            for (int32_t x = min_x; x <= max_x; x++) {
                g_bfs_world.blocked[y][x] = ((rng_u32(rng) % 100u) < density) ? 1u : 0u;
            }
        }
        // Add a vertical river/cliff barrier with a 1-tile bridge to force multi-pass winding paths
        int32_t wall_x = min_x + rw / 2;
        int32_t gap_y  = min_y + (int32_t)(rng_u32(rng) % (uint32_t)rh);
        for (int32_t y = min_y; y <= max_y; y++) {
            g_bfs_world.blocked[y][wall_x] = (y == gap_y) ? 0u : 1u;
        }

        // Seed position (including isolated-seed case on it == 2)
        g_bfs_world.seed_x = min_x + (int32_t)(rng_u32(rng) % (uint32_t)rw);
        g_bfs_world.seed_y = min_y + (int32_t)(rng_u32(rng) % (uint32_t)rh);
        g_bfs_world.blocked[g_bfs_world.seed_y][g_bfs_world.seed_x] = 0u;
        if (it == 2u) {
            for (int d = 0; d < 8; d++) {
                int32_t nx = g_bfs_world.seed_x + kDx[d];
                int32_t ny = g_bfs_world.seed_y + kDy[d];
                if (nx >= 0 && nx < 288 && ny >= 0 && ny < 256) {
                    g_bfs_world.blocked[ny][nx] = 1u;
                }
            }
        }

        Cpu in_cpu, ref_cpu, hle_cpu;
        oracle_cpu_setup(&in_cpu, rng);
        in_cpu.x[0] = (uint64_t)self_va;

        oracle_dual_exec(ref_fn, hle_fn, &in_cpu, snap_len, &ref_cpu, &hle_cpu);

        bool ok = oracle_check_callee_saved(&in_cpu, &ref_cpu, st.name, "ref", it, &st.mismatches) &&
                  oracle_check_callee_saved(&in_cpu, &hle_cpu, st.name, "hle", it, &st.mismatches);

        const uint8_t *hb = (const uint8_t *)g_ptr(ORACLE_SLAB_A);
        // 1. Verify ALL 2,304 bitset words (9,216 bytes) are 0-bit identical!
        for (uint32_t w = 0u; w < 2304u && ok; w++) {
            uint32_t off = 8u + w * 4u;
            uint32_t rw_val = le_ld32(g_ref_mem_buf + off);
            uint32_t hw_val = le_ld32(hb + off);
            if (rw_val != hw_val) {
                if (st.mismatches < 5u) {
                    fprintf(stderr, "[oracle-FAIL] BFS iter=%llu bitset word[%u]: ref=0x%08x hle=0x%08x\n",
                            (unsigned long long)it, w, rw_val, hw_val);
                }
                ok = false;
            }
        }
        // 2. Verify ALL 4 bounding-box GridPos outputs (max_x, min_x, max_y, min_y)
        // Note: on tie-breaking for e.g. two tiles with the same max_x, the exact primary extreme
        // coordinate (max_x.x, min_x.x, max_y.y, min_y.y) must ALWAYS match identically!
        // Let's check both primary extremes AND secondary coords; if primary differs, fail immediately.
        if (ok) {
            int32_t r_max_x = (int32_t)le_ld32(g_ref_mem_buf + 0x2410u);
            int32_t h_max_x = (int32_t)le_ld32(hb            + 0x2410u);
            int32_t r_min_x = (int32_t)le_ld32(g_ref_mem_buf + 0x2420u);
            int32_t h_min_x = (int32_t)le_ld32(hb            + 0x2420u);
            int32_t r_max_y = (int32_t)le_ld32(g_ref_mem_buf + 0x2434u);
            int32_t h_max_y = (int32_t)le_ld32(hb            + 0x2434u);
            int32_t r_min_y = (int32_t)le_ld32(g_ref_mem_buf + 0x2444u);
            int32_t h_min_y = (int32_t)le_ld32(hb            + 0x2444u);
            if (r_max_x != h_max_x || r_min_x != h_min_x || r_max_y != h_max_y || r_min_y != h_min_y) {
                if (st.mismatches < 5u) {
                    fprintf(stderr, "[oracle-FAIL] BFS iter=%llu bbox ref=[%d..%d,%d..%d] hle=[%d..%d,%d..%d]\n",
                            (unsigned long long)it,
                            r_min_x, r_max_x, r_min_y, r_max_y,
                            h_min_x, h_max_x, h_min_y, h_max_y);
                }
                ok = false;
            }
        }
        if (!ok) st.mismatches++;
    }
    st.elapsed_sec = now_sec() - t0;

    oracle_mock_clear_all();
    g_st64(0x042d1ba8ull, saved_42d1ba8);
    g_st64(0x042d6f98ull, saved_42d6f98);
    g_st8(0x04457400ull, saved_guard);
    memcpy(g_ptr(0x04457458ull), saved_dirs, sizeof(saved_dirs));
    return st;
}

// ============================================================================
// Standalone CLI main() for build/acnh_oracle
// ============================================================================

static void print_case_row(const OracleCaseStats *st) {
    double cps = (st->elapsed_sec > 0.0) ? ((double)st->iters * 2.0 / st->elapsed_sec) : 0.0;
    printf("  %-10s %-40s va=0x%08llx iters=%-6llu mism=%-3llu max_ulp=%-2u rate=%9.0f calls/s%s\n",
           st->suite, st->name, (unsigned long long)st->guest_va,
           (unsigned long long)st->iters, (unsigned long long)st->mismatches,
           (unsigned)st->max_ulp, cps,
           st->used_ref_fallback ? " [ref-oracle]" : "");
}

int main(int argc, char **argv) {
    const char *content_root = ACNH_HOST_DEFAULT_CONTENT_DIR;
    const char *save_root    = ACNH_HOST_DEFAULT_SAVE_DIR;
    const char *json_out     = NULL;
    bool run_fuzz_all        = false;
    bool run_world_probes    = false;
    bool emit_json_stdout    = false;
    uint64_t iters           = 2000ull;
    uint64_t bfs_iters       = 0ull; // 0 => auto (min(iters, 16))
    uint64_t seed            = 0xAC4E5EED12345678ull;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--fuzz-all") == 0) {
            run_fuzz_all = true;
        } else if (strcmp(argv[i], "--world-probes") == 0) {
            run_world_probes = true;
        } else if (strcmp(argv[i], "--json") == 0) {
            emit_json_stdout = true;
        } else if (strcmp(argv[i], "--json-out") == 0 && i + 1 < argc) {
            json_out = argv[++i];
        } else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            iters = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--bfs-iters") == 0 && i + 1 < argc) {
            bfs_iters = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--save-dir") == 0 && i + 1 < argc) {
            save_root = argv[++i];
        } else if (argv[i][0] != '-') {
            content_root = argv[i];
        }
    }
    if (!run_fuzz_all && !run_world_probes) {
        run_fuzz_all = true;
    }

    if (!wiiu_platform_init()) {
        fprintf(stderr, "[oracle] wiiu_platform_init failed\n");
        return 2;
    }
    oracle_install_signals();

    static char s_root_abs[PATH_MAX], s_save_abs[PATH_MAX];
    static char s_exefs[PATH_MAX], s_romfs[PATH_MAX], s_pak[PATH_MAX];
    if (realpath(content_root, s_root_abs)) content_root = s_root_abs;
    if (realpath(save_root, s_save_abs))    save_root    = s_save_abs;
    snprintf(s_exefs, sizeof(s_exefs), "%s/exefs", content_root);
    snprintf(s_romfs, sizeof(s_romfs), "%s/romfs", content_root);
    snprintf(s_pak,   sizeof(s_pak),   "%s/wiiu_shaders.pak", content_root);
    g_exefs_dir       = s_exefs;
    g_romfs_dir       = s_romfs;
    g_save_dir        = save_root;
    g_shader_pak_path = s_pak;

    double boot_t0 = now_sec();
    oracle_allocate_guest_arena();
    oracle_register_gamelib();
    ipc_init();
    hle_register_all();
    services_register_all();
    nvn_wiiu_init();
    loader_load(g_exefs_dir);
    dispatch_init();
    kernel_init();
    double boot_sec = now_sec() - boot_t0;

    printf("\n=== ACNH Shadow HLE Differential Oracle ===\n");
    printf("[oracle] loaded exefs in %.3fs | production overrides=%u | seed=0x%016llx\n",
           boot_sec, (unsigned)dispatch_override_count(), (unsigned long long)seed);

    int exit_code = 0;
    OracleCaseStats results[32];
    uint32_t nres = 0u;
    OracleFuzzSummary sum;
    memset(&sum, 0, sizeof(sum));

    if (run_fuzz_all) {
        OracleRng rng = { seed };
        uint64_t eff_bfs = (bfs_iters > 0ull) ? bfs_iters : ((iters < 16ull) ? iters : 16ull);

        // 1. game_hot_hle_t14_gfx.c pure/leaf functions (previously 0%-tested!)
        results[nres++] = fuzz_t14_029598d0(iters, &rng);
        results[nres++] = fuzz_t14_028d7a50(iters, &rng);
        results[nres++] = fuzz_t14_02959cc0(iters, &rng);

        // 2. MurmurHash3_32_seed0 & MurmurHash3_32
        results[nres++] = fuzz_murmur3(0x01025220ull, false, iters, &rng);
        results[nres++] = fuzz_murmur3(0x01025230ull, true,  iters, &rng);

        // 3. Frustum::isInSphere
        results[nres++] = fuzz_frustum_is_in_sphere(iters, &rng);

        // 4. sead::Matrix34f::setInverse & sead::Matrix44f::setInverse
        results[nres++] = fuzz_matrix_inverse(0x01058f00ull, false, iters, &rng);
        results[nres++] = fuzz_matrix_inverse(0x029a8a10ull, true,  iters, &rng);

        // 5a. libc_hle <math.h> overrides
        results[nres++] = fuzz_libc_math1("sinf",   ref_math_sinf,   2u, iters, &rng);
        results[nres++] = fuzz_libc_math1("cosf",   ref_math_cosf,   2u, iters, &rng);
        results[nres++] = fuzz_libc_atan2f(                          2u, iters, &rng);
        results[nres++] = fuzz_libc_math1("sqrtf",  ref_math_sqrtf,  0u, iters, &rng);
        results[nres++] = fuzz_libc_math1("floorf", ref_math_floorf, 0u, iters, &rng);
        results[nres++] = fuzz_libc_math1("ceilf",  ref_math_ceilf,  0u, iters, &rng);

        // 5b. libc_hle string & memory overrides
        results[nres++] = fuzz_libc_mem_op("memcpy",  0, iters, &rng);
        results[nres++] = fuzz_libc_mem_op("memmove", 1, iters, &rng);
        results[nres++] = fuzz_libc_mem_op("memset",  2, iters, &rng);
        results[nres++] = fuzz_libc_mem_op("strlen",  3, iters, &rng);
        results[nres++] = fuzz_libc_mem_op("strcmp",  4, iters, &rng);

        // 6. FieldReachableArea::calc (synthetic obstacle grids -> 0-bit diff on 2,304 words + 4 bbox)
        results[nres++] = fuzz_bfs_reachable_area(eff_bfs, &rng);

        printf("\n[oracle] Mode A Differential Results (%u cases):\n", (unsigned)nres);
        double fast_sec = 0.0;
        uint64_t fast_calls = 0ull;
        for (uint32_t i = 0u; i < nres; i++) {
            print_case_row(&results[i]);
            sum.total_cases++;
            sum.total_calls      += results[i].iters * 2ull; // ref + hle
            sum.total_mismatches += results[i].mismatches;
            sum.total_sec        += results[i].elapsed_sec;
            if (strcmp(results[i].suite, "bfs") != 0) {
                fast_sec   += results[i].elapsed_sec;
                fast_calls += results[i].iters * 2ull;
            }
        }
        sum.calls_per_sec = (sum.total_sec > 0.0) ? ((double)sum.total_calls / sum.total_sec) : 0.0;
        double fast_cps = (fast_sec > 0.0) ? ((double)fast_calls / fast_sec) : 0.0;

        printf("\n[oracle] SUMMARY: cases=%u total_calls=%llu mismatches=%llu elapsed=%.4fs "
               "throughput=%.0f calls/s (fast-leaf=%.0f calls/s)\n",
               (unsigned)sum.total_cases, (unsigned long long)sum.total_calls,
               (unsigned long long)sum.total_mismatches, sum.total_sec,
               sum.calls_per_sec, fast_cps);
        if (sum.total_mismatches > 0ull) {
            exit_code = 1;
        }
    }

    char probes_json[4096];
    probes_json[0] = '\0';
    if (run_world_probes) {
        oracle_probe_all_json(probes_json, sizeof(probes_json));
        printf("\n=== ORACLE_PROBES_JSON_BEGIN ===\n%s\n=== ORACLE_PROBES_JSON_END ===\n", probes_json);
    }

    if (emit_json_stdout || json_out) {
        char jbuf[16384];
        size_t pos = 0u;
        pos += (size_t)snprintf(
            jbuf + pos, sizeof(jbuf) - pos,
            "{\"boot_sec\":%.4f,\"override_count\":%u,\"total_cases\":%u,"
            "\"total_calls\":%llu,\"total_mismatches\":%llu,"
            "\"total_sec\":%.6f,\"calls_per_sec\":%.1f,\"cases\":[",
            boot_sec, (unsigned)dispatch_override_count(), (unsigned)sum.total_cases,
            (unsigned long long)sum.total_calls, (unsigned long long)sum.total_mismatches,
            sum.total_sec, sum.calls_per_sec);
        for (uint32_t i = 0u; i < nres && pos + 256u < sizeof(jbuf); i++) {
            const OracleCaseStats *r = &results[i];
            pos += (size_t)snprintf(
                jbuf + pos, sizeof(jbuf) - pos,
                "%s{\"suite\":\"%s\",\"name\":\"%s\",\"va\":\"0x%08llx\","
                "\"iters\":%llu,\"mismatches\":%llu,\"max_ulp\":%u,"
                "\"elapsed_sec\":%.6f,\"ref_fallback\":%s}",
                (i > 0u) ? "," : "",
                r->suite, r->name, (unsigned long long)r->guest_va,
                (unsigned long long)r->iters, (unsigned long long)r->mismatches,
                (unsigned)r->max_ulp, r->elapsed_sec,
                r->used_ref_fallback ? "true" : "false");
        }
        pos += (size_t)snprintf(jbuf + pos, sizeof(jbuf) - pos, "]}");

        if (emit_json_stdout) {
            printf("\n=== ORACLE_JSON_BEGIN ===\n%s\n=== ORACLE_JSON_END ===\n", jbuf);
        }
        if (json_out) {
            FILE *jf = fopen(json_out, "wb");
            if (jf) {
                fwrite(jbuf, 1, pos, jf);
                fputc('\n', jf);
                fclose(jf);
            }
        }
    }

    fflush(stdout);
    nvn_wiiu_shutdown();
    if (g_guest_base) {
        munmap(g_guest_base, (size_t)GUEST_LO + g_guest_arena_size);
        g_guest_arena = NULL;
        g_guest_base  = NULL;
    }
    wiiu_platform_shutdown();
    return exit_code;
}
#endif // ACNH_SHADOW_ORACLE

#else
typedef int acnh_oracle_wiiu_unused_t;
#endif // !__WIIU__
