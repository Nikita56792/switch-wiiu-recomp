// Runtime-internal declarations and compact 32-bit Wii U MEM2 guest address map.
#pragma once
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "cpu.h"
#include "wiiu_platform.h"

#define LOG(...)   wiiu_log(__VA_ARGS__)
#define FATAL(...) do { wiiu_log("FATAL: " __VA_ARGS__); wiiu_log("\n"); rt_fatal_trace(); } while (0)

// ---- Compact 32-bit guest VA layout (830 MiB total: 0x03200000 .. 0x37000000)
// Allocated as a single contiguous MEM2 arena at boot (g_guest_base = g_guest_arena - GUEST_LO).
// Skips mapping main .text (0x01000000..0x03211A60, +34 MiB reclaimed) and packs HLE/TLS/HLE_HEAP/ALIAS
// into the dead gap between main end (0x04AB8000) and SDK_BASE (0x05000000) (+6 MiB prefix reclaimed).
// Fits inside real Wii U MEM2 (1024 MiB - 136 MiB RPL codesize = 888 MiB; leaves 58 MiB free).
// All guest 64-bit pointers have upper32 == 0 and map with a single base register (zero software MMU!).
#define GUEST_LO       0x03200000ull
#define GUEST_HI       0x37800000ull
#define GUEST_SIZE     (GUEST_HI - GUEST_LO) // 838 MiB (auto-clamps on real Wii U to free_mem2 - 72 MiB)

#define MAIN_BASE      0x01000000ull   // main v1.0.0 logical VA (.text skipped; .rodata @ 0x03212000 .. ends 0x04AB8000)
#define HLE_BASE       0x04AC0000ull   // 512 KiB fake addresses for host-implemented HLE functions (32,768 slots)
#define HLE_SIZE       0x00080000ull
#define TLS_BASE       0x04B40000ull   // 512 KiB thread TLS/IPC pages (up to 128 threads x 4 KiB)
#define TLS_SIZE       0x00080000ull
#define HLE_HEAP       0x04BC0000ull   // 4.0 MiB guest-visible memory owned by host code (FONT_STANDARD + movie/vi/etc.)
#define HLE_HEAP_SIZE  0x00400000ull
#define ALIAS_BASE     0x04FC0000ull   // 256 KiB alias region (svcMapMemory / transfer memory -> ends 0x05000000)
#define ALIAS_SIZE     0x00040000ull
#define SDK_BASE       0x05000000ull   // sdk  v1.0.0 (~18.6 MiB -> ends 0x06298000); slot 19 MiB
// Note: subsdk0 (nn::movie) is NOT loaded or lifted; replaced by movie_wiiu.c + Wii U hardware h264.rpl!
#define STACK_BASE     0x06300000ull   // 1 MiB main thread stack (matches main.npdm 0x100000; workers use heap stacks)
#define STACK_SIZE     0x00100000ull
#define HEAP_BASE      0x06400000ull   // 786 MiB guest heap + zero-copy NVN memory pools (2 MiB aligned)
#define HEAP_MAX       0x31200000ull
#define VPOOL_BASE     (HEAP_BASE + HEAP_MAX) // 0x37600000 (2 MiB virtual pool region -> ends at 0x37800000)
#define VPOOL_SIZE     0x00200000ull
#define GPU_SPAN       (HEAP_MAX + VPOOL_SIZE)

// ACNH v1.0.0 known patchable addresses (relative to MAIN_BASE)
#define ACNH_V100_HEAP_BUDGET_OFF  0x029D4DE0ull  // 6 x uint64_t: cSys, cGfx, cRes, cSnd, cScene, cOthers
#define ACNH_V100_CLEAR_COLOR_LR   0x019CA3D0ull
#define ACNH_V100_CLEAR_DEPTH_LR   0x019CA620ull

// ---- gamelib (split-RPL function tables)
typedef struct GameLibModule {
    const char      *name;
    uint64_t         base;
    uint64_t         size;
    const uint32_t  *fn_addrs;   // 32-bit compact guest addresses (halves table RAM vs uint64_t!)
    const GuestFn   *fn_ptrs;
    uint32_t         fn_count;
} GameLibModule;

#define MAX_GAMELIB_PARTS 24
void gamelib_register_part(const GameLibModule *part);
const GameLibModule *gamelib_get_parts(uint32_t *out_count);

// ---- loader.c
typedef struct Module {
    const char *name;
    uint64_t base, size;
    uint64_t text_off, text_size, ro_off, ro_size, data_off, data_size;
    uint64_t dynamic, init, fini, init_array, init_array_sz, fini_array, fini_array_sz;
    uint64_t symtab, strtab, nsyms;
} Module;

#define MAX_MODULES 8
extern Module g_modules[MAX_MODULES];
extern int    g_nmodules;
Module     *loader_module(const char *name);
void        loader_load(const char *exefs_dir);
uint64_t    loader_find_symbol(const char *name);
const char *loader_symbol_at(uint64_t addr, uint64_t *offset);

// ---- dispatch.c
typedef void (*HostFn)(Cpu *c);
void     dispatch_init(void);
GuestFn  dispatch_lookup(uint64_t addr);
uint32_t dispatch_enclosing_fn(uint32_t addr);
void     rt_dispatch_miss(Cpu *c);
const char *hle_name_at(uint64_t pc);
void     kernel_prof_on_frame(uint64_t frame_count);
extern volatile uint32_t g_gx2_in_rpc;
extern uint32_t          g_rt_prof_cnts[32];
void     hle_register_impl(const char *name, HostFn fn);
uint64_t hle_register(const char *name, HostFn fn);
HostFn   hle_lookup_impl(const char *name);
void     hle_override(uint64_t guest_addr, HostFn fn, const char *name);
void     hle_unoverride(uint64_t guest_addr);
typedef int (*RtHookFn)(Cpu *c);
void     rt_register_hook(uint64_t site, RtHookFn fn);
void     rt_fatal_trace(void) __attribute__((noreturn));
void     acnh_dump_heap_watermarks(Cpu *c);

// ---- kernel.c
typedef struct KThread KThread;
void     kernel_init(void);
KThread *kernel_create_main_thread(uint64_t entry, uint64_t stack_size, int prio, int core);
void     kernel_run_main(KThread *t, uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4);
uint32_t kernel_current_thread_handle(void);
Cpu     *kernel_current_cpu(void);
void     kernel_block_begin(void);
void     kernel_sched_point(void);
void     kernel_notify_ui_loading(void);
uint64_t rt_game_ns(void);

// ---- fs_wiiu.c
bool     fs_wiiu_evict_rom_tables_for_rt_oom(void);

// ---- ipc.c
int      ipc_handle_request(Cpu *c, uint32_t handle);
uint32_t ipc_connect_named_port(const char *name);

// ---- helpers
#if (defined(__GNUC__) || defined(__clang__)) && !defined(__APPLE__) && !defined(ACNH_NO_HOT_SECTION)
#define ACNH_HOT __attribute__((section(".text.hot")))
#else
#define ACNH_HOT
#endif

// Fast per-Cpu dispatch cache cacheline-hot slot stored in unused Cpu::x[31] on 32-bit PPC32
// (offsets 248..255, sharing the exact 32-byte L1 line with x[30], sp, and pc; zero Cpu/KThread ABI change).
typedef struct __attribute__((may_alias)) CpuDcacheSlot {
    void    *dcache;
    uint32_t dcache_mask;
} CpuDcacheSlot;

#if defined(UINTPTR_MAX) && (UINTPTR_MAX == 0xFFFFFFFFu)
_Static_assert(sizeof(CpuDcacheSlot) == sizeof(((Cpu *)0)->x[31]), "CpuDcacheSlot must fit in unused Cpu::x[31]");
#define CPU_HAS_INLINE_DCACHE 1
ACNH_ALWAYS_INLINE CpuDcacheSlot *cpu_dcache_slot(Cpu *c) {
    return (CpuDcacheSlot *)(void *)&c->x[31];
}
#else
#define CPU_HAS_INLINE_DCACHE 0
#endif

// Compact 32-bit guest VA bounds check (5 PPC32 insns / 1 branch vs 24 insns / 5 branches for 64-bit math).
#define ACNH_RT_HAS_GUEST_VA_OK 1
static inline int guest_va_ok(uint64_t va, uint32_t len) {
    if (__builtin_expect((uint32_t)(va >> 32) != 0u, 0)) return 0;
    uint32_t off = (uint32_t)va - (uint32_t)GUEST_LO;
#if defined(GAME_HOT_HLE_STANDALONE)
    uint32_t lim = (uint32_t)GUEST_SIZE;
#else
    uint32_t lim = (uint32_t)g_guest_arena_size;
#ifndef __WIIU__
    if (__builtin_expect(g_guest_arena_size == 0u || g_guest_arena_size > (size_t)GUEST_SIZE, 0)) {
        lim = (uint32_t)GUEST_SIZE;
    }
#endif
#endif
    return (len <= lim) && (off <= (lim - len));
}

void     guest_call(Cpu *c, uint64_t addr);
uint64_t guest_sym(const char *name);
void    *hle_alloc(uint64_t size);
uint64_t hle_alloc_guest(uint64_t size);
uint64_t hle_try_alloc_guest(uint64_t size, uint64_t min_reserve);
extern const char *g_romfs_dir;
extern const char *g_save_dir;
extern const char *g_exefs_dir;
extern const char *g_shader_pak_path;

// Global monotonic heap-destruction epoch (defined in loader.c; bumped via wiiu_atomic_lock
// on every ExpHeap::destroy, ~ExpHeap, freeAll, and scene heap reset — zero lwarx/stwcx.).
// Pointer-holding HLE caches tag entries with this epoch to eliminate stale-heap UAF/ABA.
#define ACNH_RT_HAS_HEAP_EPOCH 1
#if defined(__WIIU__) || defined(ACNH_HOST_FULL_RUNTIME) || defined(ACNH_PERF_HOOKS_TEST)
extern volatile uint32_t g_heap_destroy_epoch;
#endif
uint32_t rt_bump_heap_destroy_epoch(void);

static inline uint32_t rt_heap_destroy_epoch(void) {
#if !defined(GAME_HOT_HLE_STANDALONE) && \
    (defined(__WIIU__) || defined(ACNH_HOST_FULL_RUNTIME) || defined(ACNH_PERF_HOOKS_TEST))
#ifdef __WIIU__
    // Pure invalidation-signal counter: callers only compare `cached_ep != cur_ep` to clear
    // stale caches and never acquire cross-thread payloads via the epoch itself. On Espresso
    // PPC750CL, __ATOMIC_ACQUIRE emits `cmpw; bne-; isync` (full pipeline flush!) on every HLE
    // cache check; __ATOMIC_RELAXED emits a single 1-cycle MESI-coherent `lwz` (volatile blocks hoisting).
    return __atomic_load_n(&g_heap_destroy_epoch, __ATOMIC_RELAXED);
#else
    return __atomic_load_n(&g_heap_destroy_epoch, __ATOMIC_ACQUIRE);
#endif
#else
    return 1u;
#endif
}

// Wave T A1: Scene-level monotonic heap-destruction epoch (defined in loader.c).
// Unlike g_heap_destroy_epoch (which bumps on every tiny transient actor/UI ExpHeap
// destroy every ~2-3s and is required by pointer-holding UAF caches), g_scene_destroy_epoch
// bumps ONLY on major scene / stage-UI / >=2 MiB heap tears and ares::HeapMgr::finalize.
// Perf-hook caches (msync_cache, mc_pos_cache, actor_age, refl_cut_latched, shadow epoch)
// key on this epoch so they never thrash every 2-3s during outdoor Island gameplay.
#define ACNH_RT_HAS_SCENE_EPOCH 1
#if defined(__WIIU__) || defined(ACNH_HOST_FULL_RUNTIME) || defined(ACNH_PERF_HOOKS_TEST)
extern volatile uint32_t g_scene_destroy_epoch;
#endif
uint32_t rt_bump_scene_destroy_epoch(void);

static inline uint32_t rt_scene_destroy_epoch(void) {
#if !defined(GAME_HOT_HLE_STANDALONE) && \
    (defined(__WIIU__) || defined(ACNH_HOST_FULL_RUNTIME) || defined(ACNH_PERF_HOOKS_TEST))
#ifdef __WIIU__
    // Pure invalidation-signal counter (see rt_heap_destroy_epoch): single 1-cycle `lwz`, zero `isync`.
    return __atomic_load_n(&g_scene_destroy_epoch, __ATOMIC_RELAXED);
#else
    return __atomic_load_n(&g_scene_destroy_epoch, __ATOMIC_ACQUIRE);
#endif
#else
    return 1u;
#endif
}

// Runtime hardware detector & HLE policy override (defined in gx2_device.c):
// - g_gx2_is_real_wiiu: strictly true ONLY on physical <=920 MiB retail Latte hardware
//   (controls Cemu vs Latte endianness/MoltenVK ABI — NEVER flipped by config).
// - g_hle_real_wiiu_policy: opt-in HLE policy flag via /vol/external01/acnh_mem.cfg
//   (`real_wiiu_policy=1`) so Cemu can exercise real-Wii-U HLE policies without altering GX2 ABI.
#if defined(__WIIU__) || defined(ACNH_HOST_FULL_RUNTIME) || defined(ACNH_PERF_HOOKS_TEST)
extern bool g_gx2_is_real_wiiu;
#endif
#ifdef __WIIU__
extern bool g_hle_real_wiiu_policy;
#endif
static inline bool rt_is_real_wiiu(void) {
#if defined(__WIIU__) && !defined(GAME_HOT_HLE_STANDALONE)
    return g_gx2_is_real_wiiu || g_hle_real_wiiu_policy;
#elif !defined(GAME_HOT_HLE_STANDALONE) && \
    (defined(ACNH_HOST_FULL_RUNTIME) || defined(ACNH_PERF_HOOKS_TEST))
    return g_gx2_is_real_wiiu;
#else
    return false;
#endif
}
