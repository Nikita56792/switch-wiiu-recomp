// Native macOS ARM64 / POSIX headless boot runner for acnh-wiiu (build/acnh_host).
// Executes the exact same statically recompiled ACNH v1.0.0 C code + runtime + loader.c +
// fs_wiiu.c + kernel.c + nvn as Wii U Cafe OS, at native host speed.
// Wrapped in #ifndef __WIIU__ so Wii U Makefile's $(wildcard runtime/core/*.c) ignores it cleanly.
#ifndef __WIIU__

#include <errno.h>
#include <execinfo.h>
#include <limits.h>
#include <sched.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "acnh_bot.h"
#include "guest_mem.h"
#include "ipc.h"
#include "kernel.h"
#include "nvn.h"
#include "rt.h"
#include "wiiu_platform.h"

#ifndef ACNH_HOST_DEFAULT_CONTENT_DIR
#define ACNH_HOST_DEFAULT_CONTENT_DIR "./build/title/content"
#endif

#ifndef ACNH_HOST_DEFAULT_SAVE_DIR
#define ACNH_HOST_DEFAULT_SAVE_DIR "./build/host_save"
#endif

// ============================================================================
// Global guest memory arena & path definitions (same symbols as main_wiiu.c)
// ============================================================================
uint8_t *g_guest_base       = NULL;
uint8_t *g_guest_arena      = NULL;
size_t   g_guest_arena_size = 0;
uint64_t g_heap_max         = HEAP_MAX;

static volatile uint32_t s_host_oob_guard_count = 0u;
static void host_oob_log_impl(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr) {
    uint32_t n = __atomic_fetch_add(&s_host_oob_guard_count, 1u, __ATOMIC_RELAXED);
    if (n < 48u || (n & 4095u) == 0u) {
        LOG("[oob-guard #%u] %s%u ea=0x%08x pc=0x%08llx lr=0x%08llx\n",
            (unsigned)(n + 1u), (kind & 0x100u) ? "WR" : "RD", (unsigned)(kind & 0xFFu),
            (unsigned)ea, (unsigned long long)pc, (unsigned long long)lr);
    }
}
uint32_t g_simd_arena_size = (uint32_t)GUEST_SIZE;
void (*g_simd_oob_log)(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr) = host_oob_log_impl;

// Direct sead::CriticalSection lock/unlock forwarders (defined in rt_rpl_stub.c on Wii U)
extern void hle_sead_cs_lock(Cpu *c);
extern void hle_sead_cs_unlock(Cpu *c);
void rt_sead_cs_lock(Cpu *c) {
    hle_sead_cs_lock(c);
}
void rt_sead_cs_unlock(Cpu *c) {
    hle_sead_cs_unlock(c);
}

const char *g_exefs_dir       = ACNH_HOST_DEFAULT_CONTENT_DIR "/exefs";
const char *g_romfs_dir       = ACNH_HOST_DEFAULT_CONTENT_DIR "/romfs";
const char *g_save_dir        = ACNH_HOST_DEFAULT_SAVE_DIR;
const char *g_shader_pak_path = ACNH_HOST_DEFAULT_CONTENT_DIR "/wiiu_shaders.pak";

static uint64_t g_boot_t0_ns = 0;

static bool host_turbo_enabled(void) {
    const char *env = getenv("ACNH_HOST_TURBO");
    if (!env || env[0] == '\0') return true;
    return strcmp(env, "0") != 0;
}

static double boot_elapsed_s(void) {
    return (double)(wiiu_time_ns() - g_boot_t0_ns) * 1e-9;
}

// ============================================================================
// All 11 statically linked gen_turbo GameLibModule parts (main_p0..p8 + hot_0 + sdk)
// ============================================================================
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
extern void nvn_wiiu_frame_pump(void);
extern void game_hot_hle_t22_render_smp_shutdown(void);
extern void acnh_install_diag_overrides(void);

static void register_all_gamelib_parts(void) {
    static const GameLibModule *const parts[] = {
        &main_p0_module,
        &main_p1_module,
        &main_p2_module,
        &main_p3_module,
        &main_p4_module,
        &main_p5_module,
        &main_p6_module,
        &main_p7_module,
        &main_p8_module,
        &hot_0_module,
        &sdk_module,
    };
    for (size_t i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        gamelib_register_part(parts[i]);
    }
    uint32_t nparts = 0;
    gamelib_get_parts(&nparts);
    LOG("[boot] total gamelib parts registered: %u (+%.3fs)\n", nparts, boot_elapsed_s());
}

// ============================================================================
// Signal handler for SIGSEGV / SIGBUS (dumps guest PC/LR/backtrace)
// ============================================================================
static void host_crash_handler(int sig, siginfo_t *info, void *uctx) {
    (void)uctx;
    void *fault_addr = info ? info->si_addr : NULL;
    uintptr_t guest_off = 0;
    bool in_guest_window = false;
    if (g_guest_base && fault_addr) {
        uintptr_t fa = (uintptr_t)fault_addr;
        uintptr_t gb = (uintptr_t)g_guest_base;
        if (fa >= gb && fa - gb < 0x100000000ull) {
            guest_off = fa - gb;
            in_guest_window = true;
        }
    }
    fprintf(stderr, "\n[host] SIGNAL %d (%s) at host=%p%s (guest_va=0x%llx) +%.3fs\n",
            sig,
            sig == SIGSEGV ? "SIGSEGV" : (sig == SIGBUS ? "SIGBUS" : "CRASH"),
            fault_addr,
            in_guest_window ? " [near guest arena]" : "",
            (unsigned long long)guest_off,
            boot_elapsed_s());
    Cpu *c = kernel_current_cpu();
    if (c) {
        fprintf(stderr, "[host] guest pc=0x%llx sp=0x%llx lr=0x%llx\n",
                (unsigned long long)c->pc,
                (unsigned long long)c->sp,
                (unsigned long long)c->x[30]);
        for (int i = 0; i < 28; i += 4) {
            fprintf(stderr, "  x%-2d %016llx  x%-2d %016llx  x%-2d %016llx  x%-2d %016llx\n",
                    i,     (unsigned long long)c->x[i],
                    i + 1, (unsigned long long)c->x[i + 1],
                    i + 2, (unsigned long long)c->x[i + 2],
                    i + 3, (unsigned long long)c->x[i + 3]);
        }
        fprintf(stderr, "  x28 %016llx  x29 %016llx  x30 %016llx\n",
                (unsigned long long)c->x[28],
                (unsigned long long)c->x[29],
                (unsigned long long)c->x[30]);
    }
    void *bt_frames[16];
    int nbt = backtrace(bt_frames, 16);
    fprintf(stderr, "[host] native backtrace (%d frames):\n", nbt);
    backtrace_symbols_fd(bt_frames, nbt, STDERR_FILENO);
    fflush(stderr);
    _exit(128 + sig);
}

static void install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = host_crash_handler;
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigaction(SIGSEGV, &sa, NULL);
    sigaction(SIGBUS, &sa, NULL);
}

// ============================================================================
// Contiguous Guest Arena via mmap with PROT_NONE guard on [0 .. GUEST_LO)
// so any guest NULL / low-offset dereference faults deterministically instead
// of aliasing into acnh_host's Mach-O segments on macOS ASLR!
// ============================================================================
static void allocate_guest_arena(void) {
    size_t total_span = (size_t)GUEST_LO + (size_t)GUEST_SIZE;
    void *base = mmap(NULL, total_span, PROT_NONE,
                      MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) {
        FATAL("mmap(%zu MiB) for guest span failed: %s",
              total_span >> 20, strerror(errno));
    }
    // NOTE on [MAIN_BASE .. GUEST_LO) (0x01000000..0x03200000, reclaimed main .text):
    // On real Wii U hardware this window is unmapped (reads < GUEST_LO cause a DSI).
    // loader.c and game_hot_hle_t23_world.c no longer read < GUEST_LO, HOWEVER a couple of
    // non-WiiU / HLE fast-paths still peek at main .text on host (game_hot_hle_t22_render_smp.c:1036
    // `#else /* !__WIIU__ */` ret-opcode check and game_hot_hle_t10.c:2735). Keeping default
    // PROT_READ preserves host boot/tests until those callers switch to >= GUEST_LO / static
    // whitelists; set ACNH_STRICT_GUEST_LO=1 to keep [0 .. GUEST_LO) strictly PROT_NONE on host
    // so any stray < GUEST_LO read traps deterministically with SIGSEGV + guest PC/LR dump!
    const char *strict_lo_env = getenv("ACNH_STRICT_GUEST_LO");
    bool strict_guest_lo = (strict_lo_env && strcmp(strict_lo_env, "1") == 0);
    if (!strict_guest_lo) {
        if (mprotect((uint8_t *)base + (uintptr_t)MAIN_BASE,
                     (size_t)(GUEST_LO - MAIN_BASE), PROT_READ) != 0) {
            FATAL("mprotect(%zu MiB) for read-only main .text window failed: %s",
                  (size_t)((GUEST_LO - MAIN_BASE) >> 20), strerror(errno));
        }
    } else {
        LOG("[mem] strict < GUEST_LO guard active (ACNH_STRICT_GUEST_LO=1): [0..0x%llx) PROT_NONE\n",
            (unsigned long long)GUEST_LO);
    }
    void *arena = (uint8_t *)base + (uintptr_t)GUEST_LO;
    if (mprotect(arena, (size_t)GUEST_SIZE, PROT_READ | PROT_WRITE) != 0) {
        FATAL("mprotect(%zu MiB) for guest arena failed: %s",
              (size_t)(GUEST_SIZE >> 20), strerror(errno));
    }
    g_guest_arena      = (uint8_t *)arena;
    g_guest_arena_size = (size_t)GUEST_SIZE;
    g_simd_arena_size  = (uint32_t)GUEST_SIZE;
    g_guest_base       = (uint8_t *)base;
    // Match retail Wii U 736 MiB arena (heap_max = 684 MiB) by default so loader.c runs
    // the exact watermark-backed retail-adaptive memory trims (e.g. -20.95 MiB cGfx cmdbuf).
    // Override via ACNH_HOST_HEAP_MB (e.g. 786) if needed.
    uint64_t heap_max  = 684ull << 20;
    const char *h_env  = getenv("ACNH_HOST_HEAP_MB");
    if (h_env && h_env[0]) {
        unsigned long mb = strtoul(h_env, NULL, 0);
        if (mb >= 256ul && ((uint64_t)mb << 20) <= HEAP_MAX) {
            heap_max = ((uint64_t)mb << 20) & ~0x1FFFFFull;
        }
    }
    g_heap_max         = heap_max;

    LOG("[mem] host guest arena: host=%p base=%p size=%zu MiB (heap_max=%llu MiB, guard=[0..0x%llx))\n",
        (void *)g_guest_arena, (void *)g_guest_base,
        g_guest_arena_size >> 20, (unsigned long long)(g_heap_max >> 20),
        (unsigned long long)GUEST_LO);
}

// ============================================================================
// rtld init/fini & nn::init::Start boot sequence (exact mirror of main_wiiu.c)
// ============================================================================
static void run_init_array(Cpu *c, uint64_t arr, uint64_t size) {
    for (uint64_t i = 0; i < size / 8ull; i++) {
        uint64_t fn = g_ld64(arr + i * 8ull);
        if (fn) guest_call(c, fn);
    }
}

static void module_init(Cpu *c, Module *m) {
    if (!m) return;
    LOG("[rtld] init %s (DT_INIT=0x%llx, %llu init_array entries) +%.3fs\n",
        m->name, (unsigned long long)m->init,
        (unsigned long long)(m->init_array_sz / 8ull), boot_elapsed_s());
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
        if ((w & 0xFFE0FFE0u) == 0xAA0003E0u) {
            int d = (int)(w & 31u);
            int m = (int)((w >> 16) & 31u);
            reg_cb[d] = reg_cb[m];
        } else if ((w & 0xFFFFFC1Fu) == 0xD63F0000u) {
            int cb = reg_cb[(w >> 5) & 31u];
            if (cb >= 0 && !cls[cb]) cls[cb] = stage;
        } else if ((w & 0xFC000000u) == 0x94000000u) {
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

    char npdm_path[PATH_MAX];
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
    LOG("[boot] main thread: prio=%d core=%d stack=0x%x (+%.3fs)\n",
        prio, core, stack_size, boot_elapsed_s());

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
        LOG("[boot] launching nn::init::Start (%s callbacks) at 0x%llx (+%.3fs)\n",
            start ? "3" : "2", (unsigned long long)(start ? start : start2), boot_elapsed_s());
        KThread *t = kernel_create_main_thread(start ? start : start2, stack_size, prio, core);
        kernel_run_main(t, t->handle, 0, cb[0], cb[1], cb[2]);
    } else if (start) {
        uint64_t init_sdk  = hle_register("<rtld_init_sdk>", rtld_init_sdk);
        uint64_t init_main = hle_register("<rtld_init_main>", rtld_init_main);
        LOG("[boot] launching nn::init::Start (3 callbacks) at 0x%llx (+%.3fs)\n",
            (unsigned long long)start, boot_elapsed_s());
        KThread *t = kernel_create_main_thread(start, stack_size, prio, core);
        kernel_run_main(t, t->handle, 0, init_sdk, init_main, fini);
    } else if (start2) {
        uint64_t init_all = hle_register("<rtld_init_all>", rtld_init_all);
        LOG("[boot] launching nn::init::Start (2 callbacks) at 0x%llx (+%.3fs)\n",
            (unsigned long long)start2, boot_elapsed_s());
        KThread *t = kernel_create_main_thread(start2, stack_size, prio, core);
        kernel_run_main(t, t->handle, 0, init_all, fini, 0);
    } else {
        uint64_t startup = loader_find_symbol("nninitStartup");
        uint64_t nnmain  = loader_find_symbol("nnMain");
        uint64_t entry   = startup ? startup : nnmain;
        if (!entry) FATAL("neither nn::init::Start, nninitStartup, nor nnMain found");
        LOG("[boot] launching fallback entry 0x%llx (+%.3fs)\n",
            (unsigned long long)entry, boot_elapsed_s());
        KThread *t = kernel_create_main_thread(entry, stack_size, prio, core);
        kernel_run_main(t, t->handle, 0, 0, 0, 0);
    }
}

static void mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return;
    char tmp[PATH_MAX];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

int main(int argc, char **argv) {
    if (!wiiu_platform_init()) {
        return 1;
    }
    acnh_bot_init();
    g_boot_t0_ns = wiiu_time_ns();
    install_signal_handlers();
    const bool turbo = host_turbo_enabled();

    const char *content_root = ACNH_HOST_DEFAULT_CONTENT_DIR;
    const char *save_root    = ACNH_HOST_DEFAULT_SAVE_DIR;
    uint64_t max_frames      = 0;
    double   timeout_sec     = 0.0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--save-dir") == 0 && i + 1 < argc) {
            save_root = argv[++i];
        } else if (strcmp(argv[i], "--max-frames") == 0 && i + 1 < argc) {
            max_frames = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) {
            timeout_sec = strtod(argv[++i], NULL);
        } else if (argv[i][0] != '-') {
            content_root = argv[i];
        }
    }

    static char s_root_abs[PATH_MAX];
    static char s_save_abs[PATH_MAX];
    static char s_exefs[PATH_MAX];
    static char s_romfs[PATH_MAX];
    static char s_pak[PATH_MAX];

    if (realpath(content_root, s_root_abs)) {
        content_root = s_root_abs;
    }
    mkdir_p(save_root);
    if (realpath(save_root, s_save_abs)) {
        save_root = s_save_abs;
    }

    snprintf(s_exefs, sizeof(s_exefs), "%s/exefs", content_root);
    snprintf(s_romfs, sizeof(s_romfs), "%s/romfs", content_root);
    snprintf(s_pak,   sizeof(s_pak),   "%s/wiiu_shaders.pak", content_root);

    g_exefs_dir       = s_exefs;
    g_romfs_dir       = s_romfs;
    g_save_dir        = save_root;
    g_shader_pak_path = s_pak;

    // fs_wiiu.c looks for "romfs_index.bin" and "romfs_wiiu/" relative to CWD on non-Wii U hosts.
    if (chdir(content_root) != 0) {
        LOG("[host] WARNING: chdir('%s') failed: %s\n", content_root, strerror(errno));
    }

    LOG("=== Animal Crossing: New Horizons Wii U -> Native macOS ARM64 Host Runner ===\n");
    LOG("[boot] paths: content=%s exefs=%s romfs=%s save=%s turbo=%d\n",
        content_root, g_exefs_dir, g_romfs_dir, g_save_dir, turbo ? 1 : 0);

    allocate_guest_arena();
    register_all_gamelib_parts();

    ipc_init();
    hle_register_all();
    services_register_all();
    nvn_wiiu_init();

    loader_load(g_exefs_dir);
    dispatch_init();
    kernel_init();

    boot_guest_main();

    while (wiiu_platform_proc_running() && !kernel_main_finished()) {
        nvn_wiiu_frame_pump();
        if (max_frames > 0 && g_nvn_presents >= max_frames) {
            LOG("[host] reached --max-frames=%llu at +%.3fs\n",
                (unsigned long long)max_frames, boot_elapsed_s());
            break;
        }
        if (timeout_sec > 0.0 && boot_elapsed_s() >= timeout_sec) {
            LOG("[host] reached --timeout=%.2fs (frames=%llu)\n",
                timeout_sec, (unsigned long long)g_nvn_presents);
            kernel_dump_threads("[host-timeout]");
            break;
        }
        if (!turbo) {
            wiiu_sleep_ns(4000000ull);
        } else {
            sched_yield();
        }
    }

    LOG("[boot] host runner exiting cleanly at +%.3fs (frames=%llu, main_done=%d)\n",
        boot_elapsed_s(), (unsigned long long)g_nvn_presents, (int)kernel_main_finished());
    kernel_stop_threads();
    game_hot_hle_t22_render_smp_shutdown();
    nvn_wiiu_shutdown();
    if (g_guest_base) {
        munmap(g_guest_base, (size_t)GUEST_LO + g_guest_arena_size);
        g_guest_arena = NULL;
        g_guest_base  = NULL;
    }
    wiiu_platform_shutdown();
    return 0;
}

#else
typedef int acnh_host_main_wiiu_unused_t;
#endif
