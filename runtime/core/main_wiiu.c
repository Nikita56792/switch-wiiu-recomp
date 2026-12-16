// Main Wii U Cafe OS RPX entrypoint (and POSIX host test entrypoint) for acnh-wiiu.
// Initializes platform, allocates compact 32-bit MEM2 guest arena, mounts content/SD/save paths,
// dynamically loads split acnh_main_*.rpl / acnh_sdk_*.rpl modules, registers HLE/IPC/NVN hooks,
// loads & patches ACNH v1.0.0 NSOs, and boots nn::init::Start / nninitStartup.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __WIIU__
#include <coreinit/dynload.h>
#include <coreinit/thread.h>
#endif

#include "acnh_bot.h"
#include "acnh_telemetry.h"
#include "build_info.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "ipc.h"
#include "kernel.h"
#include "rpl_hooks.h"
#include "rt.h"
#include "wiiu_platform.h"
#ifdef __WIIU__
#include "gx2/gx2_backend.h"
#include "wiiu_twin.h"
#endif

// ============================================================================
// Global guest memory arena & path definitions (declared in guest_mem.h / rt.h)
// ============================================================================
uint8_t *g_guest_base       = NULL;
uint8_t *g_guest_arena      = NULL;
size_t   g_guest_arena_size = 0;
uint64_t g_heap_max         = HEAP_MAX;

// Runtime arena size & OOB guard logger shared with simd_ops.o / cpu_atomics.o in acnh.rpx
// (mirrored into acnh_rt.rpl via AcnhRtHooks). Prevents NULL/OOB guest derefs from reading
// PowerPC opcodes out of RPL .text on real Wii U hardware.
static volatile uint32_t s_oob_guard_count = 0u;
static inline uint32_t main_fetch_add32_relaxed(volatile uint32_t *ptr, uint32_t inc) {
#ifdef __WIIU__
    uint32_t old, tmp;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %3\n\t"
        "   add    %1, %0, %4\n\t"
        "   stwcx. %1, 0, %3\n\t"
        "   bne-   1b"
        : "=&r"(old), "=&r"(tmp), "+m"(*ptr)
        : "r"(ptr), "r"(inc)
        : "cc", "memory"
    );
    return old;
#else
    return __atomic_fetch_add(ptr, inc, __ATOMIC_RELAXED);
#endif
}
static void acnh_oob_log_impl(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr) {
    uint32_t n = main_fetch_add32_relaxed(&s_oob_guard_count, 1u);
    if (n < 48u || (n & 4095u) == 0u) {
        LOG("[oob-guard #%u] %s%u ea=0x%08x pc=0x%08llx lr=0x%08llx\n",
            (unsigned)(n + 1u), (kind & 0x100u) ? "WR" : "RD", (unsigned)(kind & 0xFFu),
            (unsigned)ea, (unsigned long long)pc, (unsigned long long)lr);
    }
}
uint32_t g_simd_arena_size = (uint32_t)GUEST_SIZE;
void (*g_simd_oob_log)(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr) = acnh_oob_log_impl;

const char *g_exefs_dir       = "/vol/content/exefs";
const char *g_romfs_dir       = "/vol/content/romfs";
const char *g_save_dir        = "/vol/save/common/acnh";
const char *g_shader_pak_path = "/vol/content/wiiu_shaders.pak";

// Weak subsystem hooks implemented by Agent 3 (HLE/Services), Agent 5 (NVN/GX2),
// and optional static gamelib builds.
extern void hle_register_all(void);
extern void services_register_all(void);
extern void game_hot_hle_t22_render_smp_shutdown(void);
extern int  nvn_wiiu_init_async(void);
extern int  nvn_wiiu_wait_init(void);
extern int  g_boot_prefix_zeroed;
#ifdef __WIIU__
extern bool g_gx2_is_real_wiiu;
extern bool g_gx2_retail_mem_policy;
#endif
static size_t s_init_mem2_before = 0;
__attribute__((weak)) void nvn_wiiu_init(void) {}
__attribute__((weak)) void nvn_wiiu_shutdown(void) {}
__attribute__((weak)) void nvn_wiiu_frame_pump(void) {}
__attribute__((weak)) void acnh_static_gamelib_register(void) {}

// Pump ProcUI during multi-second boot phases (RPL loading, NSO load, GX2 init) so
// pre-Frame-1 Wii U Menu foreground bounces and Power/HOME requests are serviced live.
static bool boot_pump_procui(void) {
    for (;;) {
        WiiuProcState st = wiiu_platform_proc_poll();
        if (st == WIIU_PROC_FOREGROUND) return true;
        if (st == WIIU_PROC_EXITING)    return false;
    }
}

static void boot_early_exit(bool gx2_started, bool kernel_started) {
    LOG("[boot] ProcUI requested exit during boot (gx2=%d kernel=%d)\n",
        gx2_started ? 1 : 0, kernel_started ? 1 : 0);
#ifdef __WIIU__
    OSSetThreadPriority(OSGetCurrentThread(), 10);
    wiiu_platform_disarm_exception_handlers();
    if (kernel_started) kernel_signal_stop_threads();
    if (gx2_started) {
        if (wiiu_platform_in_foreground()) {
            wiiu_platform_set_foreground(false);
            wiiu_rumble_shutdown();
            gx2_device_release_foreground();
        }
        gx2_device_signal_stop();
        gx2_device_shutdown_bounded(400000000ull);
    } else {
        wiiu_platform_set_foreground(false);
    }
    wiiu_rumble_shutdown();
    if (kernel_started) kernel_stop_threads_bounded(200000000ull);
    wiiu_platform_flush_log_for_exit(250000000ull);
    wiiu_platform_exit_wiiu();
#else
    if (kernel_started) kernel_stop_threads();
    if (gx2_started) nvn_wiiu_shutdown();
    wiiu_platform_shutdown();
#endif
}

// ============================================================================
// Split RPL dynamic loader (acnh_rt.rpl + acnh_main_0..15.rpl + acnh_sdk_0..3.rpl)
// ============================================================================
#ifdef __WIIU__
#define MAX_LOADED_RPLS 24
static OSDynLoad_Module g_rt_rpl_handle = NULL;
static AcnhRtSetHooksFn g_rt_set_hooks_fn = NULL;
static AcnhRtHooks      g_rt_hooks;
static OSDynLoad_Module g_rpl_handles[MAX_LOADED_RPLS];
static int              g_rpl_count = 0;

static void load_rt_helper_rpl(void) {
    OSDynLoad_Module mod = NULL;
    OSDynLoad_Error err = OSDynLoad_Acquire("acnh_rt.rpl", &mod);
    if (err != OS_DYNLOAD_OK || !mod) {
        LOG("[rpl] acnh_rt.rpl not found (err=0x%08x); assuming static or standalone bring-up\n",
            (unsigned)err);
        return;
    }
    void *set_hooks_sym = NULL;
    err = OSDynLoad_FindExport(mod, OS_DYNLOAD_EXPORT_FUNC, "acnh_rt_set_hooks", &set_hooks_sym);
    if (err != OS_DYNLOAD_OK || !set_hooks_sym) {
        LOG("[rpl] WARNING: acnh_rt.rpl missing export 'acnh_rt_set_hooks' (err=0x%08x)\n",
            (unsigned)err);
        OSDynLoad_Release(mod);
        return;
    }

    memset(&g_rt_hooks, 0, sizeof(g_rt_hooks));
    g_rt_hooks.version          = ACNH_RT_HOOKS_VERSION;
    g_rt_hooks.rt_dispatch      = rt_dispatch;
    g_rt_hooks.rt_svc           = rt_svc;
    g_rt_hooks.rt_udf           = rt_udf;
    g_rt_hooks.rt_brk           = rt_brk;
    g_rt_hooks.rt_ticks         = rt_ticks;
    g_rt_hooks.rt_hook          = rt_hook;
    g_rt_hooks.rt_setjmp_slot   = rt_setjmp_slot;
    g_rt_hooks.rt_setjmp_save   = rt_setjmp_save;
    g_rt_hooks.hle_memcpy       = hle_memcpy;
    g_rt_hooks.hle_memmove      = hle_memmove;
    g_rt_hooks.hle_memset       = hle_memset;
    g_rt_hooks.hle_memcmp       = hle_memcmp;
    g_rt_hooks.hle_bcmp         = hle_bcmp;
    g_rt_hooks.hle_strlen       = hle_strlen;
    g_rt_hooks.hle_strcmp       = hle_strcmp;
    g_rt_hooks.hle_strncmp      = hle_strncmp;
    g_rt_hooks.hle_memchr       = hle_memchr;
    g_rt_hooks.hle_longjmp      = hle_longjmp;
    g_rt_hooks.hle__longjmp     = hle__longjmp;
    g_rt_hooks.rt_atomic_lock   = wiiu_atomic_lock;
    g_rt_hooks.rt_atomic_unlock = wiiu_atomic_unlock;
    g_rt_hooks.prof_cnts        = g_rt_prof_cnts;
    g_rt_hooks.guest_arena_size = g_simd_arena_size;
    g_rt_hooks.rt_oob_log       = acnh_oob_log_impl;
    g_rt_hooks.rt_dispatch_miss = rt_dispatch_miss;
    g_rt_hooks.resolve_fn       = dispatch_resolve_static;
    g_rt_hooks.sead_cs_lock     = hle_sead_cs_lock;
    g_rt_hooks.sead_cs_unlock   = hle_sead_cs_unlock;
    {
        int64_t tb_delta = wiiu_get_tb_to_systime_delta();
        g_rt_hooks.tb_to_systime_delta = tb_delta;
        g_rt_hooks.tb_delta_valid      = (tb_delta != 0) ? 1 : 0;
    }

    g_rt_set_hooks_fn = (AcnhRtSetHooksFn)set_hooks_sym;
    g_rt_set_hooks_fn(&g_rt_hooks);
    g_rt_rpl_handle = mod;
    LOG("[rpl] loaded acnh_rt.rpl and installed runtime hook table (v%u)\n", g_rt_hooks.version);
}

static void try_load_rpl_series(const char *prefix, int max_parts) {
    char name[64];
    char alt_sym[64];
    for (int i = 0; i < max_parts && g_rpl_count < MAX_LOADED_RPLS; i++) {
        if (!boot_pump_procui()) return;
        snprintf(name, sizeof(name), "%s_%d.rpl", prefix, i);
        OSDynLoad_Module mod = NULL;
        OSDynLoad_Error err = OSDynLoad_Acquire(name, &mod);
        if (err != OS_DYNLOAD_OK || !mod) {
            if (err != OS_DYNLOAD_MODULE_NOT_FOUND) {
                LOG("[rpl] WARNING: %s acquire failed (err=0x%08x, mem2_free=%zu MiB)\n",
                    name, (unsigned)err, wiiu_mem2_free_bytes() >> 20);
            } else if (i == 0) {
                LOG("[rpl] %s not found (err=0x%08x)\n", name, (unsigned)err);
            } else {
                LOG("[rpl] %s not present (end of %s series after %d parts, err=0x%08x)\n",
                    name, prefix, i, (unsigned)err);
            }
            break;
        }

        typedef const GameLibModule *(*GetModFn)(void);
        typedef void (*RplRegFn)(void);
        void *sym = NULL;

        // Primary ABI: acnh_rpl_get_module() -> const GameLibModule *
        err = OSDynLoad_FindExport(mod, OS_DYNLOAD_EXPORT_FUNC, "acnh_rpl_get_module", &sym);
        if (err != OS_DYNLOAD_OK || !sym) {
            // Fallback: <prefix>_<i>_get_module() (rpl_pack.py naming)
            snprintf(alt_sym, sizeof(alt_sym), "%s_%d_get_module", prefix, i);
            err = OSDynLoad_FindExport(mod, OS_DYNLOAD_EXPORT_FUNC, alt_sym, &sym);
        }
        if (err == OS_DYNLOAD_OK && sym) {
            const GameLibModule *gm = ((GetModFn)sym)();
            if (gm) gamelib_register_part(gm);
            g_rpl_handles[g_rpl_count++] = mod;
            LOG("[rpl] loaded %s (%u fns)\n", name, gm ? gm->fn_count : 0u);
            continue;
        }

        // Legacy fallback: acnh_rpl_register()
        err = OSDynLoad_FindExport(mod, OS_DYNLOAD_EXPORT_FUNC, "acnh_rpl_register", &sym);
        if (err == OS_DYNLOAD_OK && sym) {
            ((RplRegFn)sym)();
            g_rpl_handles[g_rpl_count++] = mod;
            LOG("[rpl] loaded %s (via acnh_rpl_register)\n", name);
        } else {
            LOG("[rpl] WARNING: %s missing export 'acnh_rpl_get_module' (err=0x%08x)\n",
                name, (unsigned)err);
            OSDynLoad_Release(mod);
        }
    }
}

static void unload_split_rpls(void) {
    for (int i = g_rpl_count - 1; i >= 0; i--) {
        if (g_rpl_handles[i]) OSDynLoad_Release(g_rpl_handles[i]);
        g_rpl_handles[i] = NULL;
    }
    g_rpl_count = 0;
    if (g_rt_rpl_handle) {
        OSDynLoad_Release(g_rt_rpl_handle);
        g_rt_rpl_handle = NULL;
    }
}
#endif

static void load_gamelib_modules(void) {
#ifdef __WIIU__
    if (!boot_pump_procui()) return;
    load_rt_helper_rpl();
    try_load_rpl_series("acnh_hot",  2);
    try_load_rpl_series("acnh_main", 16);
    try_load_rpl_series("acnh_sdk",  4);
#endif
    uint32_t nparts = 0;
    gamelib_get_parts(&nparts);
    if (nparts == 0) {
        // Static-link fallback (e.g. single-binary bring-up or host test)
        acnh_static_gamelib_register();
        gamelib_get_parts(&nparts);
    }
    LOG("[boot] total gamelib parts registered: %u\n", nparts);
}

// ============================================================================
// Content / SD / Save path discovery
// ============================================================================
#ifdef __WIIU__
static bool file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fclose(f);
    return true;
}
#endif

static void configure_paths(int argc, char **argv) {
    static char s_exefs[512];
    static char s_romfs[512];
    static char s_save[512];
    static char s_pak[512];

#ifndef __WIIU__
    if (argc > 1 && argv && argv[1] && argv[1][0] != '-') {
        const char *root = argv[1];
        snprintf(s_exefs, sizeof(s_exefs), "%s/exefs", root);
        snprintf(s_romfs, sizeof(s_romfs), "%s/romfs", root);
        snprintf(s_save,  sizeof(s_save),  "%s/save",  root);
        snprintf(s_pak,   sizeof(s_pak),   "%s/wiiu_shaders.pak", root);
        g_exefs_dir       = s_exefs;
        g_romfs_dir       = s_romfs;
        g_save_dir        = s_save;
        g_shader_pak_path = s_pak;
    } else {
        g_exefs_dir       = "exefs";
        g_romfs_dir       = "romfs";
        g_save_dir        = "save";
        g_shader_pak_path = "wiiu_shaders.pak";
    }
#else
    (void)argc;
    (void)argv;
    // Prefer installed title /vol/content; fallback to SD:/acnh for homebrew SD bring-up
    if (!file_exists("/vol/content/exefs/main") && file_exists("/vol/external01/acnh/exefs/main")) {
        snprintf(s_exefs, sizeof(s_exefs), "/vol/external01/acnh/exefs");
        snprintf(s_romfs, sizeof(s_romfs), "/vol/external01/acnh/romfs");
        snprintf(s_save,  sizeof(s_save),  "/vol/external01/acnh/save");
        snprintf(s_pak,   sizeof(s_pak),   "/vol/external01/acnh/wiiu_shaders.pak");
        g_exefs_dir       = s_exefs;
        g_romfs_dir       = s_romfs;
        g_save_dir        = s_save;
        g_shader_pak_path = s_pak;
    }
#endif
    LOG("[boot] paths: exefs=%s romfs=%s save=%s shaders=%s\n",
        g_exefs_dir, g_romfs_dir, g_save_dir, g_shader_pak_path);
}

// ============================================================================
// Contiguous 32-bit MEM2 Guest Arena Allocation (with automatic fallback sizing)
// ============================================================================
static void allocate_guest_arena(void) {
    size_t free_mem2_before = wiiu_mem2_free_bytes();
    if (s_init_mem2_before == 0u) {
        s_init_mem2_before = free_mem2_before;
    }
    size_t free_mem1_before = wiiu_mem1_free_bytes();
    LOG("[mem] before guest arena: MEM2 free=%zu MiB (%zu B), MEM1 free=%zu MiB (%zu B)\n",
        free_mem2_before >> 20, free_mem2_before,
        free_mem1_before >> 20, free_mem1_before);

    // Minimum required arena covers GUEST_LO..HEAP_BASE (50 MiB) + at least 128 MiB guest heap.
    const size_t fixed_prefix    = (size_t)(HEAP_BASE - GUEST_LO);
    const size_t min_arena       = fixed_prefix + (128u << 20);
    // Ideal real-Wii-U arena floor: 50 MiB prefix + 2 MiB VPOOL + 708 MiB heap = 760 MiB arena
    // (700.00 MiB usable Top-6 partitions -> cRes=97.50M, cSnd=31.75M, cScene=120.75M, cOthers=332M;
    // fs_wiiu.c streaming save I/O + GPU VPool + 16M mem2_rt leave 84 MiB host MEM2 on 844 MiB Aroma!).
    const size_t ideal_min_arena = fixed_prefix + (size_t)VPOOL_SIZE + (708u << 20);
    size_t target                = (size_t)GUEST_SIZE;  // 838 MiB ideal (Cemu / 2 GiB devkit)

    // Keep >= 84 MiB host MEM2 headroom on 844 MiB Aroma retail Wii U (844 - 760 = 84 MiB),
    // holding ideal_min_arena (760 MiB -> 708 MiB heap_max -> 700 MiB Top-6) down to an 82 MiB
    // floor (842 MiB worst-case pre-arena MEM2 still holds full 760 MiB arena; tighter Wii U
    // Menu boots step arena down by 4 MiB to protect general MEM2 headroom).
    const size_t MEM2_NON_ARENA_RESERVE     = (84u << 20);
    const size_t MEM2_NON_ARENA_RESERVE_MIN = (82u << 20);
    if (free_mem2_before > MEM2_NON_ARENA_RESERVE && target > free_mem2_before - MEM2_NON_ARENA_RESERVE) {
        target = (free_mem2_before - MEM2_NON_ARENA_RESERVE) & ~((size_t)(4u << 20) - 1u);
        if (target < ideal_min_arena && free_mem2_before >= ideal_min_arena + MEM2_NON_ARENA_RESERVE_MIN) {
            target = ideal_min_arena;
        }
    }
    // Optional Cemu retail-simulation override via acnh_mem.cfg ("arena_mb=712")
    {
        FILE *cf = fopen("/vol/external01/acnh_mem.cfg", "r");
        if (!cf) cf = fopen("acnh_mem.cfg", "r");
        if (cf) {
            char line[128];
            while (fgets(line, sizeof(line), cf)) {
                if (strncmp(line, "arena_mb=", 9) == 0) {
                    unsigned long mb = strtoul(line + 9, NULL, 0);
                    if (mb >= 256 && ((size_t)mb << 20) < target) {
                        target = ((size_t)mb << 20) & ~((size_t)(4u << 20) - 1u);
                        LOG("[mem] acnh_mem.cfg override: arena_mb=%lu -> target=%zu MiB\n", mb, target >> 20);
                    }
                }
            }
            fclose(cf);
        }
    }

    uint8_t *arena = NULL;
    size_t got_size = 0;
    for (size_t sz = target; sz >= min_arena; sz -= (4u << 20)) {
        arena = (uint8_t *)wiiu_mem2_alloc(sz, 0x1000);
        if (arena) {
            got_size = sz;
            break;
        }
    }
    if (!arena) {
        FATAL("failed to allocate contiguous MEM2 guest arena (free MEM2=%zu MiB)",
              free_mem2_before >> 20);
    }

    g_guest_arena      = arena;
    g_guest_arena_size = got_size;
    g_simd_arena_size  = (uint32_t)got_size;
    // Use uintptr_t arithmetic so g_guest_base + (uint32_t)ga maps directly without pointer-underflow UB
    g_guest_base       = (uint8_t *)((uintptr_t)g_guest_arena - (uintptr_t)GUEST_LO);
#ifdef __WIIU__
    if (g_rt_set_hooks_fn) {
        g_rt_hooks.guest_arena_size = (uint32_t)got_size;
        g_rt_set_hooks_fn(&g_rt_hooks);
    }
#endif

    // Compute actual usable guest heap ceiling inside allocated arena, ALWAYS reserving
    // at least VPOOL_SIZE (2 MiB) at the top for the dedicated 100%-free ASLR/Shmem window.
    uint64_t arena_hi = GUEST_LO + (uint64_t)got_size;
    if (arena_hi >= HEAP_BASE + HEAP_MAX + VPOOL_SIZE) {
        g_heap_max = HEAP_MAX;
    } else if (arena_hi > HEAP_BASE + VPOOL_SIZE) {
        g_heap_max = (arena_hi - VPOOL_SIZE - HEAP_BASE) & ~0x1FFFFFull;  // 2 MiB aligned
    } else {
        g_heap_max = 0;
    }

    // Zero the static/stack/TLS/HLE prefix immediately via Espresso 32B dcbz (cacheable MEM2 only);
    // guest heap is zeroed on svcSetHeapSize. Mark prefix pre-zeroed so loader.c skips redundant g_zero().
    kernel_espresso_memset_zero(g_guest_arena, fixed_prefix);
    g_boot_prefix_zeroed = 1;

    size_t free_mem2_after = wiiu_mem2_free_bytes();
    LOG("[mem] guest arena: host=%p base=%p size=%zu MiB (heap_max=%llu MiB), MEM2 free after=%zu MiB (reserve=%zu MiB, min=%zu MiB)\n",
        (void *)g_guest_arena, (void *)g_guest_base,
        g_guest_arena_size >> 20, (unsigned long long)(g_heap_max >> 20),
        free_mem2_after >> 20, MEM2_NON_ARENA_RESERVE >> 20, MEM2_NON_ARENA_RESERVE_MIN >> 20);
}

// ============================================================================
// rtld init/fini callbacks & endian-safe nn::init::Start inspection
// ============================================================================
static void run_init_array(Cpu *c, uint64_t arr, uint64_t size) {
    for (uint64_t i = 0; i < size / 8ull; i++) {
        uint64_t fn = g_ld64(arr + i * 8ull);
        if (fn) guest_call(c, fn);
    }
}

static void module_init(Cpu *c, Module *m) {
    if (!m) return;
    LOG("[rtld] init %s (DT_INIT=0x%llx, %llu init_array entries)\n",
        m->name, (unsigned long long)m->init, (unsigned long long)(m->init_array_sz / 8ull));
    if (m->init) guest_call(c, m->init);
    else run_init_array(c, m->init_array, m->init_array_sz);
}

static void rtld_init_sdk(Cpu *c) {
    Module *sdk = loader_module("sdk");
    if (sdk) module_init(c, sdk);
    for (int i = 1; i < g_nmodules; i++) {
        if (&g_modules[i] != sdk) module_init(c, &g_modules[i]);
    }
}

static void rtld_init_main(Cpu *c) {
    if (g_nmodules > 0) module_init(c, &g_modules[0]);
}

static void rtld_init_all(Cpu *c) {
    rtld_init_sdk(c);
    rtld_init_main(c);
}

static void rtld_fini(Cpu *c) {
    for (int i = 0; i < g_nmodules; i++) {
        Module *m = &g_modules[i];
        if (m->fini) {
            guest_call(c, m->fini);
        } else if (m->fini_array_sz) {
            for (uint64_t k = m->fini_array_sz / 8ull; k-- > 0;) {
                uint64_t fn = g_ld64(m->fini_array + k * 8ull);
                if (fn) guest_call(c, fn);
            }
        }
    }
}

// Endian-safe AArch64 instruction scan of nn::init::Start to determine callback ordering (SDK 9 vs 11+)
static bool init_start_order(uint64_t start, int cls[3]) {
    uint64_t startup = loader_find_symbol("nninitStartup");
    uint64_t nnmain  = loader_find_symbol("nnMain");
    if (!startup || !nnmain) return false;

    int reg_cb[32];
    for (int i = 0; i < 32; i++) reg_cb[i] = -1;
    reg_cb[2] = 0;
    reg_cb[3] = 1;
    reg_cb[4] = 2;

    int stage = 1;
    bool saw_main = false;
    cls[0] = cls[1] = cls[2] = 0;

    for (uint64_t pc = start; pc < start + 0x200ull; pc += 4ull) {
        uint32_t w = g_ld32(pc);
        if ((w & 0xFFE0FFE0u) == 0xAA0003E0u) {  // mov xd, xm
            int d = (int)(w & 31u);
            int m = (int)((w >> 16) & 31u);
            reg_cb[d] = reg_cb[m];
        } else if ((w & 0xFFFFFC1Fu) == 0xD63F0000u) {  // blr xn
            int cb = reg_cb[(w >> 5) & 31u];
            if (cb >= 0 && !cls[cb]) cls[cb] = stage;
        } else if ((w & 0xFC000000u) == 0x94000000u) {  // bl to PLT stub
            int64_t disp = (int64_t)((int32_t)(w << 6) >> 6) * 4;
            uint64_t t = (uint64_t)((int64_t)pc + disp);
            uint32_t w0 = g_ld32(t);
            uint32_t w1 = g_ld32(t + 4ull);
            if ((w0 & 0x9F00001Fu) != 0x90000010u || (w1 & 0xFFC003FFu) != 0xF9400211u) continue;
            int64_t imm = ((int64_t)(((w0 >> 5) & 0x7FFFFu) << 2 | ((w0 >> 29) & 3u)) << 44) >> 32;
            uint64_t got = (t & ~0xFFFull) + (uint64_t)imm + (uint64_t)((w1 >> 10) & 0xFFFu) * 8ull;
            uint64_t target = g_ld64(got);
            if (target == startup && stage == 1) stage = 2;
            else if (target == nnmain) { stage = 3; saw_main = true; }
        } else if (w == 0xD65F03C0u || (w & 0xFC000000u) == 0x14000000u) {
            break;
        } else {
            int d = (int)(w & 31u);
            if (((w >> 26) & 7u) == 4u || ((w >> 25) & 7u) == 5u || ((w >> 22) & 0x3FFu) == 0x3E5u) {
                reg_cb[d] = -1;
            }
        }
    }
    return saw_main && cls[0] != 0;
}

static void boot_guest_main(void) {
    uint32_t stack_size = 0x100000u;
    int prio = 44;
    int core = 0;

    char npdm_path[512];
    snprintf(npdm_path, sizeof(npdm_path), "%s/main.npdm", g_exefs_dir);
    FILE *f = fopen(npdm_path, "rb");
    if (f) {
        uint8_t meta[0x80];
        if (fread(meta, 1, sizeof(meta), f) == sizeof(meta) && memcmp(meta, "META", 4) == 0) {
            prio       = meta[0x0E];
            core       = meta[0x0F];
            stack_size = le_ld32(meta + 0x1C);
        }
        fclose(f);
    }
    LOG("[boot] main thread: prio=%d core=%d stack=0x%x\n", prio, core, stack_size);

    uint64_t fini   = hle_register("<rtld_fini>", rtld_fini);
    uint64_t start  = loader_find_symbol("_ZN2nn4init5StartEmmPFvvES2_S2_");
    uint64_t start2 = start ? 0 : loader_find_symbol("_ZN2nn4init5StartEmmPFvvES2_");

    int cls[3] = { 0, 0, 0 };
    if ((start || start2) && init_start_order(start ? start : start2, cls)) {
        bool premain = (cls[0] == 2 || cls[1] == 2 || cls[2] == 2);
        uint64_t cb[3] = { 0, 0, 0 };
        for (int i = 0; i < 3; i++) {
            if (cls[i] == 1) {
                cb[i] = premain ? hle_register("<rtld_init_sdk>", rtld_init_sdk)
                                : hle_register("<rtld_init_all>", rtld_init_all);
            } else if (cls[i] == 2) {
                cb[i] = hle_register("<rtld_init_main>", rtld_init_main);
            } else if (cls[i] == 3) {
                cb[i] = fini;
            }
        }
        LOG("[boot] launching nn::init::Start (%s callbacks) at 0x%llx\n",
            start ? "3" : "2", (unsigned long long)(start ? start : start2));
        KThread *t = kernel_create_main_thread(start ? start : start2, stack_size, prio, core);
        kernel_run_main(t, t->handle, 0, cb[0], cb[1], cb[2]);
    } else if (start) {
        uint64_t init_sdk  = hle_register("<rtld_init_sdk>", rtld_init_sdk);
        uint64_t init_main = hle_register("<rtld_init_main>", rtld_init_main);
        LOG("[boot] launching nn::init::Start (3 callbacks) at 0x%llx\n", (unsigned long long)start);
        KThread *t = kernel_create_main_thread(start, stack_size, prio, core);
        kernel_run_main(t, t->handle, 0, init_sdk, init_main, fini);
    } else if (start2) {
        uint64_t init_all = hle_register("<rtld_init_all>", rtld_init_all);
        LOG("[boot] launching nn::init::Start (2 callbacks) at 0x%llx\n", (unsigned long long)start2);
        KThread *t = kernel_create_main_thread(start2, stack_size, prio, core);
        kernel_run_main(t, t->handle, 0, init_all, fini, 0);
    } else {
        uint64_t startup = loader_find_symbol("nninitStartup");
        uint64_t nnmain  = loader_find_symbol("nnMain");
        uint64_t entry   = startup ? startup : nnmain;
        if (!entry) FATAL("neither nn::init::Start, nninitStartup, nor nnMain found");
        LOG("[boot] launching fallback entry 0x%llx\n", (unsigned long long)entry);
        KThread *t = kernel_create_main_thread(entry, stack_size, prio, core);
        kernel_run_main(t, t->handle, 0, 0, 0, 0);
    }
}

// ============================================================================
// Main Entrypoint
// ============================================================================
int main(int argc, char **argv) {
#ifdef __WIIU__
    extern void OSBlockThreadsOnExit(void);
    OSBlockThreadsOnExit();
#endif
    if (!wiiu_platform_init()) {
        return 1;
    }
    wiiu_platform_register_save_flush_cb(fs_wiiu_flush_saves_bounded);
    acnh_telemetry_init();
    acnh_bot_init();
    LOG("=== Animal Crossing: New Horizons Wii U (acnh-wiiu) ===\n");
    LOG("[build] %s\n", ACNH_BUILD_ID);

    configure_paths(argc, argv);

    // Load split recompiled RPLs BEFORE allocate_guest_arena() so Cafe OS RPL .data + tempSize
    // (~7.94 MiB) are allocated before sizing g_guest_arena on real Wii U MEM2.
    load_gamelib_modules();
    wiiu_log_flush();
    if (!boot_pump_procui()) {
        boot_early_exit(false, false);
        return 0;
    }
    // Capture true hardware MEM2 before any Cemu retail-simulation balloon shrinks it, so
    // g_gx2_is_real_wiiu keeps Cemu's MoltenVK/endianness ABI intact while retail policy activates.
    s_init_mem2_before = wiiu_mem2_free_bytes();
    wiiu_mem2_apply_retail_test_cfg();
    allocate_guest_arena();
    wiiu_mem2_rt_init(16u * 1024u * 1024u);
    wiiu_mem2_movie_init(23u * 1024u * 1024u);
    wiiu_mem2_cmdbuf_init(6u * 1024u * 1024u);
    wiiu_mem2_apply_frag_test_if_enabled();

    // Register HLE functions & IPC services before NSO relocation binds imports
    ipc_init();
    hle_register_all();
    services_register_all();
#ifdef __WIIU__
    g_gx2_is_real_wiiu = (s_init_mem2_before > 0u && s_init_mem2_before <= (920u << 20));
    if (g_gx2_is_real_wiiu) {
        g_gx2_retail_mem_policy = true;
    }
    LOG("[gx2/hw] real_wiiu=%d (init_mem2=%zu MiB)\n",
        g_gx2_is_real_wiiu ? 1 : 0, s_init_mem2_before >> 20);
#ifdef __WIIU__
    wiiu_twin_finalize_config(!g_gx2_is_real_wiiu);
#endif
    // Overlap Core 0 GX2Init + shader-pak load with Core 1 NSO load/relocation (loader_load).
    // Safe: hle_register_all() already ran nvn_register_all(), g_gx2_is_real_wiiu/retail_mem_policy
    // are finalized above, and loader_load() never touches g_gx2 (gx2_guest_mark_dirty is static BSS).
    (void)nvn_wiiu_init_async();
#else
    nvn_wiiu_init();
#endif

    // Pump ProcUI before loading NSOs so foreground bounce/exit during early boot is handled immediately.
    if (!boot_pump_procui()) {
        boot_early_exit(true, false);
        return 0;
    }

    // Load & relocate main + sdk NSOs, patch ACNH v1.0.0 heap budgets
    loader_load(g_exefs_dir);
#ifdef __WIIU__
    (void)nvn_wiiu_wait_init();
#endif
    wiiu_log_flush();
    if (!boot_pump_procui()) {
        boot_early_exit(true, false);
        return 0;
    }
    dispatch_init();
    kernel_init();
    if (!boot_pump_procui()) {
        boot_early_exit(true, true);
        return 0;
    }

    // Launch main guest thread (runs on Wii U Core 1 Main Thread affinity)
    boot_guest_main();
    wiiu_log_flush();

#ifdef __WIIU__
    // Keep RPX main() at Cafe OS prio 12 (strictly above AcnhRndSmp1=13 and AcnhMain=14)
    // so ProcUIProcessMessages(TRUE) responds immediately to Power-button & HOME Menu events
    // without starvation during 99% Core-1 gameplay/saves. Poll at 20 Hz (50 ms sleep)
    // instead of 30/60 Hz to minimize Core-1 AcnhMain preemptions (input_wiiu polls
    // on-demand every >= 4 ms via poll_if_stale()).
    OSSetThreadPriority(OSGetCurrentThread(), 12);
#endif

    // ProcUI lifecycle & Core 1 GX2 owner command pump loop
    WiiuProcState pstate = WIIU_PROC_FOREGROUND;
    bool main_done = false;
    for (;;) {
        pstate = wiiu_platform_proc_poll();
        if (pstate == WIIU_PROC_EXITING) break;
        if (pstate == WIIU_PROC_BACKGROUND) continue;
        main_done = kernel_main_finished();
        if (main_done) break;
#ifdef __WIIU__
        if (wiiu_platform_in_foreground()) {
            wiiu_input_poll();
        }
        gx2_pump_owner_queue(50000000ull);
#else
        nvn_wiiu_frame_pump();
#endif
    }

    LOG("[boot] exiting cleanly (proc_exiting=%d main_done=%d)...\n",
        (pstate == WIIU_PROC_EXITING) ? 1 : 0, main_done ? 1 : 0);
#ifdef __WIIU__
    // 1. Elevate main() priority to 10 so teardown outranks all worker/guest threads.
    OSSetThreadPriority(OSGetCurrentThread(), 10);

    // 2. Disarm custom crash/exception handlers so teardown races never trap in OSFatal().
    wiiu_platform_disarm_exception_handlers();

    // 3. Broadcast ALL stop flags immediately BEFORE any bounded wait so all 3 cores stop in parallel.
    kernel_signal_stop_threads();
    game_hot_hle_t12_sys_signal_stop();
    game_hot_hle_t51_audbg_signal_stop();
    game_hot_hle_t22_render_smp_signal_stop();
    audio_wiiu_signal_stop();
    vi_wiiu_signal_stop();
    if (wiiu_platform_in_foreground()) {
        // Exited while still in foreground (e.g. kernel_main_finished() or HBL HOME):
        // release MEM1 & Foreground Bucket before stopping GX2 owner or exiting.
        wiiu_platform_set_foreground(false);
        wiiu_rumble_shutdown();
        gx2_device_release_foreground();
    }
    gx2_device_signal_stop();

    // 4. Commit pending saves and close FS clients (bounded <= 8.0s; returns in 0 ms when clean).
    fs_wiiu_shutdown_bounded(8000000000ull);

    // 5. On Wii U, skip movie_wiiu_shutdown() (H264DECEnd/H264DECClose) at exit because
    //    suspended Core 0/1 threads could hold H264DEC state; Cafe OS reclaims it on _Exit(0).

    // 6. Stop audio on Core 2 cleanly without calling cross-core AXQuit() (bounded <= 200ms),
    //    and finalize GamePad rumble & NFC (nn_nfp.rpl) if initialized.
    audio_wiiu_shutdown_bounded(200000000ull);
    wiiu_rumble_shutdown();
    nfc_wiiu_shutdown();

    // 7. Shared <= 400ms bounded cooperative drain for remaining worker/guest threads.
    {
        uint64_t t_end = wiiu_time_ns() + 400000000ull;
        uint64_t now;
        now = wiiu_time_ns();
        vi_wiiu_shutdown_bounded(t_end > now ? (t_end - now) : 0ull);
        now = wiiu_time_ns();
        gx2_device_shutdown_bounded(t_end > now ? (t_end - now) : 0ull);
        now = wiiu_time_ns();
        game_hot_hle_t22_render_smp_shutdown_bounded(t_end > now ? (t_end - now) : 0ull);
        now = wiiu_time_ns();
        game_hot_hle_t12_sys_shutdown_bounded(t_end > now ? (t_end - now) : 0ull);
        now = wiiu_time_ns();
        game_hot_hle_t51_audbg_shutdown_bounded(t_end > now ? (t_end - now) : 0ull);
        now = wiiu_time_ns();
        kernel_stop_threads_bounded(t_end > now ? (t_end - now) : 0ull);
    }

    // 8. Flush & close SD log cleanly (bounded <= 250ms).
    wiiu_platform_flush_log_for_exit(250000000ull);

    // 9. Skip unload_split_rpls(), wiiu_mem2_free(g_guest_arena), FSShutdown(), and
    //    wiiu_platform_shutdown() MEM1/ctimer teardown — Cafe OS reclaims process memory
    //    atomically on _Exit(0) after ProcUIShutdown().
    // 10. Final Cafe OS exit: SYSRelaunchTitle (if HBL) -> ProcUIShutdown() -> _Exit(0).
    wiiu_platform_exit_wiiu();
    return 0;
#else
    kernel_stop_threads();
    game_hot_hle_t22_render_smp_shutdown();
    movie_wiiu_shutdown();
    nvn_wiiu_shutdown();
    if (g_guest_arena) {
        wiiu_mem2_free(g_guest_arena);
        g_guest_arena = NULL;
        g_guest_base  = NULL;
    }
    wiiu_platform_shutdown();
    return 0;
#endif
}
