// Horizon OS kernel & SVC emulator for Wii U Cafe OS / WUT (and POSIX host testing).
// Implements all 28+ Horizon SVCs, 100% Big-Endian safe atomic guest memory operations,
// compact 256 KiB Wii U host thread stacks, and 3-core Espresso affinity mapping.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

#ifdef __WIIU__
#include <coreinit/thread.h>
#endif

#include "acnh_telemetry.h"
#include "guest_mem.h"
#include "kernel.h"
#include "rt.h"
#include "wiiu_platform.h"
#ifdef __WIIU__
#include "wiiu_twin.h"
#endif

#if defined(__APPLE__) && defined(ACNH_HOT)
#undef ACNH_HOT
#define ACNH_HOT
#endif

// ============================================================================
// Horizon result codes & constants
// ============================================================================
#undef R_OK
#define R_OK              0u
#define R_TIMEOUT         0xEA01u
#define R_CANCELLED       0xEC01u
#define R_INVALID_HANDLE  0xE401u
#define R_INVALID_STATE   0xFA01u
#define R_INVALID_ADDRESS 0xCC01u
#define R_NOT_FOUND       0xF201u
#define R_INVALID_ENUM    0xF001u
#define R_OUT_OF_RESOURCE 0xD001u

#define PSEUDO_THREAD     0xFFFF8000u
#define PSEUDO_PROCESS    0xFFFF8001u
#define WAITERS_BIT       0x40000000u

#define ACNH_TITLE_ID     0x01006F8002326000ull

#ifdef __WIIU__
#define HOST_MAIN_THREAD_STACK_SZ         (128u * 1024u) // 128 KiB host stack for main thread
#define HOST_HEAVY_WORKER_THREAD_STACK_SZ (64u * 1024u)  // 64 KiB stack for audio / pinned critical / Doubutsugo / SeadWorker / Present threads
#define HOST_WORKER_THREAD_STACK_SZ       (48u * 1024u)  // 48 KiB stack for non-audio/non-t22 unpinned workers (>3x over 14 KiB frame ceiling)
#define HOST_BG_WORKER_THREAD_STACK_SZ    (48u * 1024u)  // 48 KiB stack for unpinned background workers (sw_prio >= 47; prevents RomFS/Ares/XLink stack overflow)
#else
#define HOST_MAIN_THREAD_STACK_SZ         (8u * 1024u * 1024u)
#define HOST_HEAVY_WORKER_THREAD_STACK_SZ (8u * 1024u * 1024u)
#define HOST_WORKER_THREAD_STACK_SZ       (8u * 1024u * 1024u)
#define HOST_BG_WORKER_THREAD_STACK_SZ    (8u * 1024u * 1024u)
#endif

// ============================================================================
// Endian-safe lock-free atomic 32-bit guest memory primitives
// Guest memory always stores Little-Endian 32-bit words; on Wii U (__WIIU__),
// aligned 32-bit ops use inline rA=0 lwarx/stwcx. + lwbrx/stwbrx + lwsync/isync
// matching cpu_atomics.c and nn_os_hot_hle.c with ZERO OSFastMutex overhead!
// HARD INVARIANT: rA == 0 on EVERY lwarx/stwcx. (Cemu 2.6 JIT miscompiles rA != 0).
// ============================================================================
#ifdef __WIIU__
static inline bool k_ppc_cas32_le_acq(volatile uint32_t *wptr, uint32_t *expected_le, uint32_t desired_le) {
    uint32_t exp_be = __builtin_bswap32(*expected_le);
    uint32_t des_be = __builtin_bswap32(desired_le);
    uint32_t got_be;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpw   %0, %3\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %4, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   lwsync\n\t"
        "2:"
        : "=&r"(got_be), "+m"(*wptr)
        : "r"(wptr), "r"(exp_be), "r"(des_be)
        : "cc", "memory"
    );
    if (__builtin_expect(got_be == exp_be, 1)) return true;
    *expected_le = __builtin_bswap32(got_be);
    return false;
}

static inline bool k_ppc_cas32_le_rel(volatile uint32_t *wptr, uint32_t *expected_le, uint32_t desired_le) {
    uint32_t exp_be = __builtin_bswap32(*expected_le);
    uint32_t des_be = __builtin_bswap32(desired_le);
    uint32_t got_be;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpw   %0, %3\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %4, 0, %2\n\t"
        "   bne-   1b\n\t"
        "2:"
        : "=&r"(got_be), "+m"(*wptr)
        : "r"(wptr), "r"(exp_be), "r"(des_be)
        : "cc", "memory"
    );
    if (__builtin_expect(got_be == exp_be, 1)) return true;
    *expected_le = __builtin_bswap32(got_be);
    return false;
}

static inline bool k_ppc_cas32_le_acqrel(volatile uint32_t *wptr, uint32_t *expected_le, uint32_t desired_le) {
    uint32_t exp_be = __builtin_bswap32(*expected_le);
    uint32_t des_be = __builtin_bswap32(desired_le);
    uint32_t got_be;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpw   %0, %3\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %4, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   lwsync\n\t"
        "2:"
        : "=&r"(got_be), "+m"(*wptr)
        : "r"(wptr), "r"(exp_be), "r"(des_be)
        : "cc", "memory"
    );
    if (__builtin_expect(got_be == exp_be, 1)) return true;
    *expected_le = __builtin_bswap32(got_be);
    return false;
}

// Raw guest-LE word CAS (0 -> desired_le) with acquire barrier: ZERO bswap, rA == 0 always!
static inline uint32_t k_ppc_cas32_raw_zero_to_acq(volatile uint32_t *wptr, uint32_t desired_le) {
    uint32_t got_le;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpwi  %0, 0\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %3, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   lwsync\n\t"
        "2:"
        : "=&r"(got_le), "+m"(*wptr)
        : "r"(wptr), "r"(desired_le)
        : "cc", "memory"
    );
    return got_le;
}

// Raw guest-LE word CAS (expected_le -> 0) with release barrier: ZERO bswap, rA == 0 always!
static inline uint32_t k_ppc_cas32_raw_to_zero_rel(volatile uint32_t *wptr, uint32_t expected_le) {
    uint32_t got_le;
    uint32_t zero = 0u;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   cmpw   %0, %3\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %4, 0, %2\n\t"
        "   bne-   1b\n\t"
        "2:"
        : "=&r"(got_le), "+m"(*wptr)
        : "r"(wptr), "r"(expected_le), "r"(zero)
        : "cc", "memory"
    );
    return got_le;
}
#endif

__attribute__((noinline))
static uint32_t g_atomic_ld32_unaligned(const uint8_t *rawp, uint32_t ga32) {
    uint32_t b = (ga32 >> 3) & 63u;
    wiiu_atomic_lock(b);
    uint32_t v = le_ld32(rawp);
    wiiu_atomic_unlock(b);
    return v;
}

__attribute__((noinline))
static void g_atomic_st32_unaligned(uint8_t *rawp, uint32_t ga32, uint32_t val_le) {
    uint32_t b = (ga32 >> 3) & 63u;
    wiiu_atomic_lock(b);
    le_st32(rawp, val_le);
    wiiu_atomic_unlock(b);
}

__attribute__((noinline))
static bool g_atomic_cas32_unaligned(uint8_t *rawp, uint32_t ga32, uint32_t *expected_le, uint32_t desired_le) {
    uint32_t b = (ga32 >> 3) & 63u;
    wiiu_atomic_lock(b);
    uint32_t cur = le_ld32(rawp);
    bool ok = (cur == *expected_le);
    if (ok) le_st32(rawp, desired_le);
    else    *expected_le = cur;
    wiiu_atomic_unlock(b);
    return ok;
}

static inline uint32_t g_atomic_ld32_ptr(const uint8_t *rawp, uint64_t ga) {
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        uint32_t v;
        __asm__ __volatile__(
            "lwbrx %0, 0, %1\n\t"
            "lwsync"
            : "=r"(v)
            : "r"(rawp), "m"(*(const volatile uint32_t *)rawp)
            : "memory"
        );
        return v;
    }
#endif
    return g_atomic_ld32_unaligned(rawp, (uint32_t)ga);
}

static inline uint32_t g_atomic_ld32(uint64_t ga) {
    return g_atomic_ld32_ptr((const uint8_t *)g_cptr(ga), ga);
}

static inline void g_atomic_st32(uint64_t ga, uint32_t val_le) {
    uint8_t *rawp = (uint8_t *)g_ptr(ga);
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        __asm__ __volatile__(
            "lwsync\n\t"
            "stwbrx %1, 0, %2"
            : "=m"(*(volatile uint32_t *)rawp)
            : "r"(val_le), "r"(rawp)
            : "memory"
        );
        return;
    }
#endif
    g_atomic_st32_unaligned(rawp, (uint32_t)ga, val_le);
}

static inline bool g_atomic_cas32_acq_ptr(uint8_t *rawp, uint64_t ga, uint32_t *expected_le, uint32_t desired_le) {
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        return k_ppc_cas32_le_acq((volatile uint32_t *)rawp, expected_le, desired_le);
    }
#endif
    return g_atomic_cas32_unaligned(rawp, (uint32_t)ga, expected_le, desired_le);
}

static inline bool g_atomic_cas32_rel_ptr(uint8_t *rawp, uint64_t ga, uint32_t *expected_le, uint32_t desired_le) {
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        return k_ppc_cas32_le_rel((volatile uint32_t *)rawp, expected_le, desired_le);
    }
#endif
    return g_atomic_cas32_unaligned(rawp, (uint32_t)ga, expected_le, desired_le);
}

static inline bool g_atomic_cas32_acqrel_ptr(uint8_t *rawp, uint64_t ga, uint32_t *expected_le, uint32_t desired_le) {
#ifdef __WIIU__
    if (__builtin_expect(((uintptr_t)rawp & 3u) == 0u, 1)) {
        return k_ppc_cas32_le_acqrel((volatile uint32_t *)rawp, expected_le, desired_le);
    }
#endif
    return g_atomic_cas32_unaligned(rawp, (uint32_t)ga, expected_le, desired_le);
}

static inline bool g_atomic_cas32(uint64_t ga, uint32_t *expected_le, uint32_t desired_le) {
    return g_atomic_cas32_acqrel_ptr((uint8_t *)g_ptr(ga), ga, expected_le, desired_le);
}

// ============================================================================
// Thread-local current KThread (OSThreadSpecific on Wii U: zero .tbss TLS issues!)
// ============================================================================
#ifdef __WIIU__
static inline KThread *get_cur_thread(void) {
    return (KThread *)OSGetThreadSpecific(OS_THREAD_SPECIFIC_0);
}
static inline void set_cur_thread(KThread *t) {
    OSSetThreadSpecific(OS_THREAD_SPECIFIC_0, (void *)t);
}
#else
static __thread KThread *t_cur_host = NULL;
static inline KThread *get_cur_thread(void) { return t_cur_host; }
static inline void set_cur_thread(KThread *t) { t_cur_host = t; }
#endif

void kernel_bind_external_thread(void *kt_base) {
    set_cur_thread((KThread *)kt_base);
}

// ============================================================================
// Private KThread extension (allocated by thread_new, KThread at offset 0).
// Caches up to 16 KObject* handles per WaitSynchronization call so kernel_signal()
// wakes ONLY threads waiting on that exact object (eliminates thundering herd).
// ============================================================================
#define KTHREAD_SYNC_CACHE_MAX 16

typedef struct KThreadEx {
    KThread  base;
    KObject *sync_objs[KTHREAD_SYNC_CACHE_MAX];
    int32_t  sync_obj_count;
    bool     sync_overflow;
    KThread **wait_bucket; // current O(1) hash bucket head when queued, else NULL
    uint32_t host_pin_cnt; // pinned under g_klock while calling OS APIs on base.host
    uint32_t exited;       // 1 once guest_thread_entry has unwound and is returning (atomic 32-bit)
    uint64_t thread_type_ga; // Horizon nn::os::ThreadType* passed as CreateThread arg (name ptr at +0x1a0)
    uint32_t pinned_sw_mask; // Non-zero Switch core mask override (0x2=Wii U C0, 0x4=Wii U C2, 0x7=all cores)
    int      pinned_wiiu_prio; // Non-zero Cafe OS priority override (13=Present, 15=frame-crit/AppJob worker)
    uint32_t last_applied_sw_mask;   // Last Switch affinity mask applied to base.host (0 = uncached)
    int      last_applied_wiiu_prio; // Last Cafe OS priority applied to base.host (0 = uncached)
    uint32_t sched_gen;              // Monotonic generation bumped under g_klock on every prio/affinity/mode change
    bool     is_presentation_thread; // sead::DelegateThread("Presentation Thread"): Cafe OS prio 13, Core 2 ONLY (0x4)
    bool     is_ui_load;             // UILoad worker (sw_prio 48): permanently single-core serialized — 0x1 (Core 1) in LOAD, 0x2 (Core 0) in 3D
    bool     aff_retry_pend;         // True if OSSetThreadAffinity() returned false; Core 0 retries on next frame
    char     pinned_host_name[24];   // Human-readable Cafe OS host thread name override
} KThreadEx;

_Static_assert(offsetof(KThreadEx, base) == 0, "KThreadEx.base must be at offset 0");
_Static_assert(sizeof(KThreadEx) - sizeof(KThread) <= 256u, "KThreadEx tail exceeds 256B external ex_pad");

static inline KThreadEx *kthread_ex(KThread *t) {
    return (KThreadEx *)t;
}

static inline const KThreadEx *kthread_cex(const KThread *t) {
    return (const KThreadEx *)t;
}

// Caller holds g_klock. 32-bit release store avoids PPC32 lwarx/stwcx. while allowing
// lock-free acquire checks after unlocked OS priority/affinity syscalls.
static inline uint32_t kthread_bump_sched_gen_locked(KThreadEx *tex) {
    uint32_t next = tex->sched_gen + 1u;
    __atomic_store_n(&tex->sched_gen, next, __ATOMIC_RELEASE);
    return next;
}

// ============================================================================
// Global kernel state (g_gx2_in_rpc isolated on its own 32B cache line away
// from g_klock / g_waitlist to prevent cross-core false sharing)
// ============================================================================
extern volatile uint64_t g_nvn_presents;
extern volatile uint32_t g_nvn_last_frame_draws;

volatile uint32_t __attribute__((aligned(32))) g_gx2_in_rpc = 0u;
uint32_t          __attribute__((aligned(32))) g_rt_prof_cnts[32];
uint32_t         *g_rt_prof_ptr = g_rt_prof_cnts;

#define WAITLIST_BUCKETS 64u
#define WAITLIST_MASK    (WAITLIST_BUCKETS - 1u)

static inline uint32_t waitlist_bucket(uint64_t addr) {
    return ((uint32_t)addr >> 2) & WAITLIST_MASK;
}

WiiuMutex * __attribute__((aligned(32))) g_klock = NULL;
KThread   * __attribute__((aligned(32))) g_waitlist = NULL; // kept for kernel.h ABI compatibility
static KThread *g_waitlist_ht[WAITLIST_BUCKETS] __attribute__((aligned(32)));
volatile int                             g_rt_unwind = 0;

// Dedicated arbiter lock & 64-bucket waitlist for svcWaitForAddress / svcSignalToAddress
// (WaitLightEventImpl / SignalLightEventImpl). Strictly never nested with g_klock
// (100% deadlock-free), eliminating LightEvent contention against mutex/condvar/event SVCs.
static WiiuMutex * __attribute__((aligned(32))) g_arb_lock = NULL;
static KThread   *g_arb_waitlist_ht[WAITLIST_BUCKETS] __attribute__((aligned(32)));
static WiiuCond  *                              g_arb_nothread_cond = NULL;

static WiiuCond  *g_nothread_cond = NULL;
static WiiuMutex *g_region_lock   = NULL;
static WiiuMutex *s_cxa_guard_mtx = NULL;
static WiiuCond  *s_cxa_guard_cv  = NULL;
static KThread   * __attribute__((aligned(32))) g_syncwaiters = NULL;
static KThread   *g_threads = NULL;
static KThread   *g_main_thread = NULL;
static volatile uint32_t g_main_finished = 0u;

static inline bool kernel_is_main_thread(const KThread *t) {
    return t != NULL && (t->is_main || t == g_main_thread || t->id <= 1ull);
}

#define MAX_HANDLES 4096
static KObject *g_handles[MAX_HANDLES];

static void ensure_klock(void) {
    if (!g_klock)             g_klock             = wiiu_mutex_create();
    if (!g_nothread_cond)     g_nothread_cond     = wiiu_cond_create();
    if (!g_arb_lock)          g_arb_lock          = wiiu_mutex_create();
    if (!g_arb_nothread_cond) g_arb_nothread_cond = wiiu_cond_create();
    if (!g_region_lock)       g_region_lock       = wiiu_mutex_create();
    if (!s_cxa_guard_mtx)     s_cxa_guard_mtx     = wiiu_mutex_create();
    if (!s_cxa_guard_cv)      s_cxa_guard_cv      = wiiu_cond_create();
}

static inline uint32_t kernel_current_switch_core(void) {
    // Always return the thread's assigned Switch logical core (0, 1, or 2), NOT physical
    // OSGetCoreId(): workers float across all 3 physical Espresso cores (affinity 0x7u) for
    // throughput, while ACNH's 3-core scene barriers (e.g. thr 80/136/137 pinned to Switch
    // cores 0/1/2) index per-core slots by nn::os::GetCurrentCoreNumber() and deadlock if
    // two barrier threads ever observe the same core ID!
    KThread *cur = get_cur_thread();
    return cur ? (uint32_t)cur->core : 0u;
}

// ============================================================================
// Handle table
// ============================================================================
static uint32_t handle_alloc(KObject *o) {
    for (int i = 1; i < MAX_HANDLES; i++) {
        if (!g_handles[i]) {
            g_handles[i] = o;
            o->refs++;
            return (uint32_t)(0x100 + i);
        }
    }
    FATAL("kernel: out of handles (%d)", MAX_HANDLES);
}

KObject *handle_get(uint32_t h) {
    if (h == PSEUDO_THREAD) {
        KThread *cur = get_cur_thread();
        return cur ? &cur->obj : NULL;
    }
    if (h < 0x101u || h >= 0x100u + MAX_HANDLES) return NULL;
    return g_handles[h - 0x100u];
}

uint32_t kernel_new_handle(KObject *o) {
    ensure_klock();
    wiiu_mutex_lock(g_klock);
    uint32_t h = handle_alloc(o);
    wiiu_mutex_unlock(g_klock);
    return h;
}

uint32_t kernel_dup_handle(uint32_t h) {
    ensure_klock();
    wiiu_mutex_lock(g_klock);
    KObject *o = handle_get(h);
    uint32_t nh = (o && h != PSEUDO_THREAD) ? handle_alloc(o) : h;
    wiiu_mutex_unlock(g_klock);
    return nh;
}

// Strongly overridden by ipc.c; weak fallback guarantees 0 undefined weak relocs in standalone tests.
__attribute__((weak)) void ipc_session_destroy(void *sess) {
    wiiu_mem2_free(sess);
}

#define KEVENT_RETIRE_CAP 32u
static KObject *s_kevent_retire_ring[KEVENT_RETIRE_CAP];
static uint32_t s_kevent_retire_idx = 0u;

static void kernel_destroy_object(KObject *o) {
    if (!o) return;
    switch (o->type) {
    case KOBJ_THREAD:
        // KThreadEx is reaped asynchronously by reap_dead_threads() once exited & unpinned.
        return;
    case KOBJ_SESSION:
        ipc_session_destroy(o);
        return;
    case KOBJ_EVENT:
    case KOBJ_SHMEM:
    case KOBJ_TMEM:
    default:
        wiiu_mem2_free(o);
        return;
    }
}

static void wake_thread(KThread *t) {
    if (t && t->cond) wiiu_cond_signal(t->cond);
}

// Caller holds g_klock. Returns a KObject* to destroy strictly AFTER releasing g_klock (or NULL).
static KObject *handle_close_locked(uint32_t h) {
    KObject *o = handle_get(h);
    if (!o || h == PSEUDO_THREAD) return NULL;
    g_handles[h - 0x100u] = NULL;
    // Wake any WaitSynchronization waiter caching this KObject so it observes R_INVALID_HANDLE
    // instead of hanging or holding a stale pointer in sync_objs[].
    for (KThread *t = g_syncwaiters; t; t = t->snext) {
        KThreadEx *tex = kthread_ex(t);
        bool hit = tex->sync_overflow;
        for (int32_t i = 0; i < tex->sync_obj_count; i++) {
            if (tex->sync_objs[i] == o) {
                tex->sync_objs[i] = NULL;
                hit = true;
            }
        }
        if (hit) {
            wake_thread(t);
        }
    }
    o->refs--;
    if (o->refs > 0 || o->type == KOBJ_THREAD) {
        return NULL;
    }
    if (o->type == KOBJ_EVENT) {
        // Retire through a bounded 32-slot FIFO ring (<=512 B total) so any lockless
        // runtime_bridge.c:hle_event_signal() reader completes before memory is recycled.
        KObject *evict = s_kevent_retire_ring[s_kevent_retire_idx];
        s_kevent_retire_ring[s_kevent_retire_idx] = o;
        s_kevent_retire_idx = (s_kevent_retire_idx + 1u) & (KEVENT_RETIRE_CAP - 1u);
        return evict;
    }
    return o;
}

void kernel_signal(KObject *o) {
    // Caller holds g_klock
    if (!o) return;
    o->signaled = true;
    for (KThread *t = g_syncwaiters; t; t = t->snext) {
        KThreadEx *tex = kthread_ex(t);
        if (tex->sync_overflow) {
            wake_thread(t);
            continue;
        }
        for (int32_t i = 0; i < tex->sync_obj_count; i++) {
            if (tex->sync_objs[i] == o) {
                wake_thread(t);
                break;
            }
        }
    }
}

void kernel_signal_locked(KObject *o) {
    if (!o) return;
    ensure_klock();
    wiiu_mutex_lock(g_klock);
    if (o->refs > 0) {
        kernel_signal(o);
    }
    wiiu_mutex_unlock(g_klock);
}

// ============================================================================
// Time & Switch 19.2 MHz tick counter
// ============================================================================
uint64_t rt_game_ns(void) {
    return wiiu_time_ns();
}

uint64_t rt_ticks(void) {
    return wiiu_switch_ticks();
}

// ============================================================================
// Per-core cooperative/priority scheduling (mirrors Horizon single-core-at-a-time semantics)
// On Wii U Cafe OS (__WIIU__), OSCreateThread with OS_THREAD_ATTRIB_AFFINITY_CPU0/1/2 and
// Cafe OS fixed priorities (2..26) ALREADY implements hardware preemptive single-core priority
// scheduling! Running a user-space CoreSched mutex on top of Cafe OS causes priority-inversion
// starvation when a lower-priority CPU-bound worker (e.g. island BFS) never enters rt_svc().
// ============================================================================
#ifdef __WIIU__

static void init_core_sched(void) {}
static void sched_acquire(KThread *t) { (void)t; }
static void sched_release(KThread *t) { (void)t; }
void kernel_block_begin(void) {}
void kernel_sched_point(void) {}
void kernel_yield_to_urgent(uint64_t max_ns) {
    (void)max_ns;
    wiiu_thread_yield();
}

#else

typedef struct CoreSched {
    WiiuMutex *m;
    KThread   *owner;
    uint64_t   tickets;
    KThread   *waiters[64];
    int        nw;
} CoreSched;

static CoreSched g_cs[4];

static void init_core_sched(void) {
    for (int i = 0; i < 4; i++) {
        if (!g_cs[i].m) g_cs[i].m = wiiu_mutex_create();
        g_cs[i].owner   = NULL;
        g_cs[i].tickets = 0;
        g_cs[i].nw      = 0;
    }
}

static bool sched_pinned(const KThread *t) {
    return t && t->core >= 0 && t->core < 4 && t->affinity != 0 &&
           (t->affinity & (t->affinity - 1)) == 0;
}

static KThread *sched_best(CoreSched *cs) {
    KThread *b = NULL;
    for (int i = 0; i < cs->nw; i++) {
        KThread *w = cs->waiters[i];
        if (!b || w->prio < b->prio || (w->prio == b->prio && w->sched_ticket < b->sched_ticket)) {
            b = w;
        }
    }
    return b;
}

static void sched_acquire(KThread *t) {
    if (!t || t->sched_core >= 0 || !sched_pinned(t)) return;
    CoreSched *cs = &g_cs[t->core];
    wiiu_mutex_lock(cs->m);
    t->sched_ticket = ++cs->tickets;
    if (cs->nw < 64) cs->waiters[cs->nw++] = t;
    t->sched_waiting = true;
    if (cs->owner && cs->owner->prio > t->prio) cs->owner->sched_preempt = true;

    uint64_t t0 = wiiu_time_ns();
    while (!(cs->owner == NULL && sched_best(cs) == t) && !g_rt_unwind) {
        if (wiiu_time_ns() - t0 > 1000000000ull) break;  // 1s deadlock guard
        wiiu_cond_timedwait_ns(t->sched_cond, cs->m, 20000000ull);
    }
    for (int i = 0; i < cs->nw; i++) {
        if (cs->waiters[i] == t) {
            cs->waiters[i] = cs->waiters[--cs->nw];
            break;
        }
    }
    t->sched_waiting = false;
    if (!cs->owner) {
        cs->owner = t;
        t->sched_core = t->core;
    }
    wiiu_mutex_unlock(cs->m);
}

static void sched_release(KThread *t) {
    if (!t || t->sched_core < 0) return;
    CoreSched *cs = &g_cs[t->sched_core];
    wiiu_mutex_lock(cs->m);
    if (cs->owner == t) cs->owner = NULL;
    t->sched_core = -1;
    KThread *next = cs->owner ? NULL : sched_best(cs);
    if (next && next->sched_cond) wiiu_cond_signal(next->sched_cond);
    wiiu_mutex_unlock(cs->m);
}

void kernel_block_begin(void) {
    KThread *t = get_cur_thread();
    if (t && t->sched_core >= 0) {
        sched_release(t);
        t->sched_resched = true;
    }
}

void kernel_sched_point(void) {
    KThread *t = get_cur_thread();
    if (!t) return;
    if (t->sched_preempt) {
        t->sched_preempt = false;
        sched_release(t);
        sched_acquire(t);
    } else if (t->sched_resched || (t->sched_core < 0 && sched_pinned(t))) {
        t->sched_resched = false;
        sched_acquire(t);
    }
}

void kernel_yield_to_urgent(uint64_t max_ns) {
    (void)max_ns;
    KThread *me = get_cur_thread();
    if (!me) return;
    if (me->sched_core >= 0) {
        sched_release(me);
        sched_acquire(me);
    } else {
        wiiu_thread_yield();
    }
}

#endif  // __WIIU__

// Sleep on current thread's condition while holding `mtx` (either g_klock or g_arb_lock).
// Returns false on timeout.
static bool kwait_until_lock(WiiuMutex *mtx, WiiuCond *fallback_cv, int64_t timeout_ns, uint64_t deadline_ns) {
    KThread *t = get_cur_thread();
    WiiuCond *cv = (t && t->cond) ? t->cond : fallback_cv;
    if (t && t->sched_core >= 0) {
        sched_release(t);
        t->sched_resched = true;
    }
    if (timeout_ns < 0) {
        wiiu_cond_wait(cv, mtx);
        return true;
    }
    uint64_t now = wiiu_time_ns();
    if (now >= deadline_ns) return false;
    return wiiu_cond_timedwait_ns(cv, mtx, deadline_ns - now);
}

static bool kwait_until(int64_t timeout_ns, uint64_t deadline_ns) {
    return kwait_until_lock(g_klock, g_nothread_cond, timeout_ns, deadline_ns);
}

// ============================================================================
// Guest memory region map
// ============================================================================
typedef struct Region {
    uint64_t addr, size;
    uint32_t type, perm;
} Region;

static Region   g_regions[1024];
static int      g_nregions = 0;
static uint64_t g_heap_size = 0;
static uint64_t g_tls_next = TLS_BASE;

uint64_t kernel_heap_size(void) { return g_heap_size; }

static void region_add_locked(uint64_t addr, uint64_t size, uint32_t type, uint32_t perm) {
    if (g_nregions >= 1024) {
        wiiu_mutex_unlock(g_region_lock);
        FATAL("kernel: too many memory regions");
    }
    int i = g_nregions++;
    while (i > 0 && g_regions[i - 1].addr > addr) {
        g_regions[i] = g_regions[i - 1];
        i--;
    }
    g_regions[i] = (Region){ addr, size, type, perm };
}

static void region_remove_locked(uint64_t addr) {
    for (int i = 0; i < g_nregions; i++) {
        if (g_regions[i].addr == addr) {
            memmove(&g_regions[i], &g_regions[i + 1],
                    (size_t)(g_nregions - i - 1) * sizeof(Region));
            g_nregions--;
            return;
        }
    }
}

static void region_add(uint64_t addr, uint64_t size, uint32_t type, uint32_t perm) {
    ensure_klock();
    wiiu_mutex_lock(g_region_lock);
    region_add_locked(addr, size, type, perm);
    wiiu_mutex_unlock(g_region_lock);
}

static void region_remove(uint64_t addr) {
    ensure_klock();
    wiiu_mutex_lock(g_region_lock);
    region_remove_locked(addr);
    wiiu_mutex_unlock(g_region_lock);
}

static void region_replace(uint64_t addr, uint64_t size, uint32_t type, uint32_t perm) {
    ensure_klock();
    wiiu_mutex_lock(g_region_lock);
    region_remove_locked(addr);
    if (size) region_add_locked(addr, size, type, perm);
    wiiu_mutex_unlock(g_region_lock);
}

// Endian-safe QueryMemory writer (5 x uint64_t = 0x28 bytes)
static void query_memory(uint64_t addr, uint64_t out_ga) {
    uint64_t prev_end = 0;
    uint64_t info[5] = { 0, 0, 0, 0, 0 };
    ensure_klock();
    wiiu_mutex_lock(g_region_lock);
    for (int i = 0; i < g_nregions; i++) {
        const Region *r = &g_regions[i];
        if (addr >= r->addr && addr < r->addr + r->size) {
            info[0] = r->addr;
            info[1] = r->size;
            info[2] = r->type;
            info[3] = r->perm;
            goto unlock_out;
        }
        if (addr < r->addr) {
            info[0] = prev_end;
            info[1] = r->addr - prev_end;
            goto unlock_out;
        }
        prev_end = r->addr + r->size;
    }
    info[0] = prev_end;
    info[1] = (1ull << 39) - prev_end;

unlock_out:
    wiiu_mutex_unlock(g_region_lock);
    for (int i = 0; i < 5; i++) {
        g_st64(out_ga + (uint64_t)i * 8ull, info[i]);
    }
}

// ============================================================================
// Threads & Espresso 3-core affinity mapping
// ============================================================================
static uint64_t g_next_thread_id = 0x50;
static int      g_default_core = 0;

// Map Switch core (0=Main, 1=Aux, 2=IO/Audio) -> Wii U Espresso core
static int switch_core_to_wiiu(int sw_core) {
    switch (sw_core) {
    case 0:  return WIIU_CORE_MAIN;  // Core 1 (2 MiB L2)
    case 1:  return WIIU_CORE_AUX;   // Core 0 (512 KiB L2)
    case 2:  return WIIU_CORE_IO;    // Core 2 (512 KiB L2)
    default: return -1;              // any core
    }
}

// Dynamic worker affinity masks (passed to wiiu_thread_set_affinity_mask, which maps
// Switch bit 0 -> CPU1 [2 MiB L2], bit 1 -> CPU0 [Aux/GX2 512 KiB L2], bit 2 -> CPU2 [IO/Audio]):
//   - Loading screens (draws < 60):  0x7 = CPU0 | CPU1 | CPU2 (all 3 cores chew through boot/loads)
//   - Active 3D gameplay (draws >= 60): full 3-core SMP for barrier workers!
//       * Frame-critical workers (sw_prio <= 48 or PI-boosted: audio/sys 28..32, sead::Worker 42..44,
//         UIJob 45..46, mc::Worker 48): 0x7 (CPU0 | CPU1 | CPU2) at Cafe OS priorities 17..19
//         (strictly below AcnhGx2Owner=10, ACNHAudrenC2/AudoutC2=11..12, AcnhMain=14, and PI=16,
//         so Core 0 + Core 2 run parallel scene/actor/UI barriers while AcnhMain runs on Core 1,
//         Core 1's 2 MiB L2 joins the instant AcnhMain blocks on ANY barrier, and AcnhGx2Owner
//         preempts Core 0 workers instantaneously!)
//       * Background workers (sw_prio >= 49, not boosted: IO/FS/net/async loaders 50..63):
//         0x6 (CPU0 | CPU2) at Cafe OS 22..26, keeping all background/FS/BGM workers 100% off
//         Core 1's 2 MiB L2 and strictly below frame-critical workers while letting idle Core 0
//         absorb background overflow without starving Core 2.
#define WORKER_SW_MASK_LOADING     0x7u
#define WORKER_SW_MASK_3D_CRIT     0x7u
#define WORKER_SW_MASK_3D_BG       0x6u
#define WORKER_SW_MASK_WIIU_CORE1  0x1u // Switch bit 0 -> OS_THREAD_ATTRIB_AFFINITY_CPU1 (Wii U Core 1, 2 MiB L2)
#define WORKER_SW_MASK_WIIU_CORE0  0x2u // Switch bit 1 -> OS_THREAD_ATTRIB_AFFINITY_CPU0 (Wii U Core 0)
#define WORKER_SW_MASK_WIIU_CORE2  0x4u // Switch bit 2 -> OS_THREAD_ATTRIB_AFFINITY_CPU2 (Wii U Core 2)
#define WORKER_SW_MASK_WIIU_CORE12 (WORKER_SW_MASK_WIIU_CORE1 | WORKER_SW_MASK_WIIU_CORE2) // 0x5u: Core 1 | Core 2
#define WORKER_FRAME_CRITICAL_PRIO    46
#define WORKER_AAL_WIIU_PRIO          12
#define WORKER_PRESENTATION_WIIU_PRIO 13
#define WORKER_SEAD_C2_WIIU_PRIO      14
#define WORKER_UIJOB_WIIU_PRIO        15
#define WORKER_LOAD_BOOST_WIIU_PRIO         15
#define WORKER_PI_CEILING_WIIU_PRIO         15
#define WORKER_UI_LOAD_UILOAD_C0_WIIU_PRIO  15 // UILoad on Core 0 (0x2u) during ui-load boost (never preempts prio-15 frame/render workers)
#define WORKER_UI_LOAD_BOOST_WIIU_PRIO      16 // ldr (sw_prio 47..49) during ui-load boost on 0x6u (strictly below prio-15 frame/render workers)
#define WORKER_UI_LOAD_FS_WIIU_PRIO         16 // fs (sw_prio 50..54) during ui-load boost on 0x6u (off Core 1)
#define WORKER_CRIT_WIIU_PRIO               16
#define WORKER_DOUBUTSUGO_WIIU_PRIO         17
#define WORKER_VIBRATION_WIIU_PRIO          20 // Lp::Sys::VibrationThread pinned to Core 2 (0x4u)
#define WORKER_3D_ENTER_DRAWS         50u
#define WORKER_3D_EXIT_DRAWS          42u
#define WORKER_3D_DWELL_CAP           1000u
#define WORKER_3D_MIN_DWELL_FRAMES    60u
#define WORKER_3D_ENTER_STREAK        2u
#define WORKER_3D_EXIT_HINT_STREAK    2u
#define WORKER_3D_EXIT_SPONT_STREAK   45u
#define WORKER_STAGE_HINT_MAX_FRAMES  90u
#define WORKER_UI_LOAD_MAX_FRAMES     240u
#define WORKER_UI_LOAD_MAX_NS         7500000000ull // 7,500 ms bounded UI-open boost safety cap (early-exits on opaque-2d / 550 ms idle)
#define WORKER_UI_LOAD_MIN_NS         350000000ull  // 350 ms minimum dwell before idle early-exit
#ifdef __WIIU__
#define WORKER_UI_LOAD_IDLE_TB32      (550u * 62156u) // 550 ms quiescence @ 62.15625 MHz Espresso TB (34,185,800 ticks)
#else
#define WORKER_UI_LOAD_IDLE_TB32      (550u * 62500u) // 550 ms quiescence @ 62.5 MHz host wiiu_tb32() (34,375,000 ticks)
#endif
#define UI_BOOST_BIT_LOAD             1u

// Lightweight 32-bit timebase counter (62.15625 MHz on Espresso Wii U, ~62.5 MHz on host;
// shares ACNH_WIIU_TB32_DEFINED guard with acnh_perf_hooks.h).
#ifndef ACNH_WIIU_TB32_DEFINED
#define ACNH_WIIU_TB32_DEFINED 1
static inline uint32_t wiiu_tb32(void) {
#if defined(__WIIU__)
    uint32_t t;
    __asm__ __volatile__("mftb %0" : "=r"(t));
    return t;
#else
    return (uint32_t)(wiiu_time_ns() >> 4);
#endif
}
#endif

#ifdef __WIIU__
extern bool acnh_perf_opaque_2d_overlay_active(void);
#else
__attribute__((weak)) bool acnh_perf_opaque_2d_overlay_active(void) { return false; }
#endif

static volatile int      s_worker_3d_mode = 0;
static uint32_t          s_worker_mode_streak = 0u;
static uint32_t          s_worker_3d_dwell_frames = 0u;
static volatile uint32_t s_stage_load_hint = 0u;
static uint32_t          s_stage_hint_3d_frames = 0u;
static volatile uint32_t s_ui_boost_mask          = 0u; // bitmask: UI_BOOST_BIT_LOAD (mutated under g_klock)
static volatile uint32_t s_ui_load_reconcile_pend = 0u;
static uint32_t          s_ui_load_frames_left    = 0u;   // protected by g_klock
static uint64_t          s_ui_load_start_ns       = 0ull; // protected by g_klock
static uint64_t          s_ui_load_deadline_ns    = 0ull; // protected by g_klock
static uint32_t          s_ui_io_last_tb32        = 0u;   // lock-free 32-bit atomic (zero 64-bit tear on PPC32)
static uint32_t          s_ui_load_detect_idx     = 0u;   // atomic counter for UILoad #0/#1 diagnostic numbering

static int worker_prio_to_wiiu(int sw_prio);
static int thread_base_wiiu_prio(const KThread *t);

// Unpinned background loader workers (sw_prio 47..49, base Cafe OS prio 22) eligible for
// temporary LOAD-mode priority boost (22 -> 15) and bounded in-stage UI-open boost
// (22 -> 16 on UI_BOOST_BIT_LOAD; strictly below Audio=8..12, GX2=10, Present=13,
// SeadWorkerC2/UIJobC2=14, and prio-15 frame/render workers, keeping 0x6 Core 0|2).
// NEVER touches main, Present, aal, or pinned-priority workers.
static inline bool thread_is_load_boostable_worker(const KThread *t) {
    return t != NULL && !t->is_main &&
           !kthread_cex(t)->is_presentation_thread &&
           kthread_cex(t)->pinned_wiiu_prio == 0 &&
           (t->prio >= 47 && t->prio <= 49);
}

// Unpinned async FS workers (sw_prio 50..54, base Cafe OS prio 24..25) eligible for bounded
// in-stage UI-open priority boost (24..25 -> 16: strictly below Audio/GX2/aal/Present/Main
// and pinned prio 14..15 frame workers while beating Doubutsugo=17, unpinned=18, and bg=22..27,
// keeping 0x6 Core 0|2 affinity off Core 1).
static inline bool thread_is_ui_load_fs_worker(const KThread *t) {
    return t != NULL && !t->is_main &&
           !kthread_cex(t)->is_presentation_thread &&
           kthread_cex(t)->pinned_wiiu_prio == 0 &&
           (t->prio >= 50 && t->prio <= 54);
}

static inline int thread_active_wiiu_prio(const KThread *t) {
    if (__atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE) == 0) {
        if ((t && kthread_cex(t)->is_ui_load) || thread_is_load_boostable_worker(t)) {
            return WORKER_LOAD_BOOST_WIIU_PRIO;
        }
    } else {
        if (__builtin_expect((__atomic_load_n(&s_ui_boost_mask, __ATOMIC_ACQUIRE) & UI_BOOST_BIT_LOAD) != 0u, 0)) {
            if (t && kthread_cex(t)->is_ui_load) {
                return WORKER_UI_LOAD_UILOAD_C0_WIIU_PRIO;
            }
            if (thread_is_load_boostable_worker(t)) {
                return WORKER_UI_LOAD_BOOST_WIIU_PRIO;
            }
            if (thread_is_ui_load_fs_worker(t)) {
                return WORKER_UI_LOAD_FS_WIIU_PRIO;
            }
        }
    }
    return thread_base_wiiu_prio(t);
}

static inline int thread_effective_wiiu_prio(const KThread *t) {
    int base_wp = thread_active_wiiu_prio(t);
    if (t && t->boost_prio != t->prio) {
        int pi_wp = (t->boost_prio < 0) ? (-t->boost_prio)
                                        : worker_prio_to_wiiu(t->boost_prio);
        if (pi_wp < WORKER_PI_CEILING_WIIU_PRIO) pi_wp = WORKER_PI_CEILING_WIIU_PRIO;
        return (pi_wp < base_wp) ? pi_wp : base_wp;
    }
    return base_wp;
}

// Detect & cache Wii U core pins / priority boosts for special ACNH threads
// via Horizon nn::os::ThreadType+0x1a0 (set by nn::os::SetThreadNamePointer before StartThread).
// Wave J+ deadlock-free Cafe OS priority ladder:
//   - ACNHAudrenC2=8, ACNHAudoutC2=9 (Core 2), AcnhGx2Owner=10 (Core 0)
//   - Guest aal threads (sw_prio 28..36) -> prio 12, Core 2 ONLY (0x4, NEVER Core 0!)
//   - AcnhRndSmp1 (Core 1), AcnhPresent (Core 2, 0x4), CondTimer/MsC0/MsC2 -> prio 13
//     (strictly below Audio=8..12 & GX2Owner=10, strictly above prio 14..15 workers!)
//   - AcnhMain (Core 1), SeadWorkerC2 (/Worker2 on Core 2), UIJobC2 (Core 2),
//     & AcnhProfSampler (Core 2, opt-in) -> prio 14
//   - AcnhRndSmp0 (Core 0), AcnhRndSmp2 (Core 2), UIJob[1] (Core 0, GX2-gated),
//     ActorCalcSub0 (Core 2), ActorCalcSub1 (Core 0),
//     SeadWorker1 (/Worker1 on Core 0), UILoad during ui-load boost (Core 0, 0x2, serialized),
//     & PI ceiling -> prio 15
//   - AsysParSub2 (Core 2), AsysParSub1 (Core 0), AppJobW (Core 0|2 ONLY, 0x6),
//     ui-load boosted ldr workers (sw_prio 47..49, 0x6),
//     & ui-load boosted FS workers (sw_prio 50..54, 0x6) -> prio 16
//   - "Doubutsugo Blend" (DoubutsugoC2) -> prio 17, Core 0 | Core 2 (0x6; strictly below GX2=10,
//     audio=8..12, and all prio 14..16 barrier/AppJob/ui-load workers; feeds 100+ ms PCM ring into aal=12)
//   - Unpinned sw_prio 37..46 (AppJobMgr, ActorMultiCalc, SoundUpdate) -> prio 18
//   - "Lp::Sys::VibrationThread" (VibC2) -> prio 20, Core 2 ONLY (0x4; off Core 1, never boosted)
//   - Background sw_prio 47..49 -> prio 22; sw_prio 50..63 -> prio 24..27
static inline uint64_t kernel_arena_hi_safe(void) {
    uint64_t hi = (g_guest_arena_size > 0u)
                      ? ((uint64_t)GUEST_LO + (uint64_t)g_guest_arena_size)
                      : (uint64_t)GUEST_HI;
    return (hi < (uint64_t)GUEST_HI) ? hi : (uint64_t)GUEST_HI;
}

static uint32_t kernel_detect_pinned_worker_sw_mask(KThread *t) {
    if (!t || t->is_main) return 0u;
    KThreadEx *tex = kthread_ex(t);
    if (tex->pinned_sw_mask != 0u) return tex->pinned_sw_mask;
    if (g_guest_base == NULL) return 0u;
    uint64_t arena_hi = kernel_arena_hi_safe();
    uint64_t ttype = tex->thread_type_ga ? tex->thread_type_ga : t->nn_ttype_ga;
    if (arena_hi >= GUEST_LO + 0x1A8ull &&
        ttype >= GUEST_LO && ttype <= arena_hi - 0x1A8ull &&
        (ttype & 7ull) == 0ull) {
        uint64_t name_ga = g_ld64(ttype + 0x1A0ull);
        if (name_ga >= GUEST_LO && name_ga < arena_hi) {
            const char *gname = (const char *)g_cptr(name_ga);
            char nbuf[64];
            uint64_t avail = arena_hi - name_ga;
            size_t max_len = (size_t)(avail < 63ull ? avail : 63ull);
            size_t nlen = 0;
            while (nlen < max_len && gname[nlen] != '\0') {
                nbuf[nlen] = gname[nlen];
                nlen++;
            }
            nbuf[nlen] = '\0';

            if (strcmp(nbuf, "Presentation Thread") == 0) {
                tex->is_presentation_thread = true;
                tex->pinned_sw_mask         = WORKER_SW_MASK_WIIU_CORE2;
                tex->pinned_wiiu_prio       = WORKER_PRESENTATION_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "AcnhPresent");
                LOG("[kernel] pinned Presentation Thread h=0x%x (sw_prio=%d -> CafeOS prio=%d, Core 2 ONLY mask=0x%x)\n",
                    t->handle, t->prio, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strcmp(nbuf, "Doubutsugo Blend") == 0 || strstr(nbuf, "Doubutsugo") != NULL) {
                tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE0 | WORKER_SW_MASK_WIIU_CORE2;
                tex->pinned_wiiu_prio = WORKER_DOUBUTSUGO_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "DoubutsugoC2");
                LOG("[kernel] pinned '%s' (thr=%llu h=0x%x sw_prio=%d) -> Wii U Core 0|2 (prio=%d, mask=0x%x)\n",
                    nbuf, (unsigned long long)t->id, t->handle, t->prio,
                    tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strcmp(nbuf, "ActorCalcSub0") == 0) {
                tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE2;
                tex->pinned_wiiu_prio = WORKER_UIJOB_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "ActorCalcSub0");
                LOG("[kernel] pinned ActorCalcSub0 (thr=%llu h=0x%x) -> Wii U Core 2 (prio=%d, mask=0x%x)\n",
                    (unsigned long long)t->id, t->handle, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strcmp(nbuf, "ActorCalcSub1") == 0) {
                tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE0;
                tex->pinned_wiiu_prio = WORKER_UIJOB_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "ActorCalcSub1");
                LOG("[kernel] pinned ActorCalcSub1 (thr=%llu h=0x%x) -> Wii U Core 0 (prio=%d, mask=0x%x)\n",
                    (unsigned long long)t->id, t->handle, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strcmp(nbuf, "ASysParalellExecutorSub2") == 0) {
                tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE2;
                tex->pinned_wiiu_prio = WORKER_CRIT_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "AsysParSub2");
                LOG("[kernel] pinned ASysParalellExecutorSub2 (thr=%llu h=0x%x) -> Wii U Core 2 (prio=%d, mask=0x%x)\n",
                    (unsigned long long)t->id, t->handle, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strcmp(nbuf, "ASysParalellExecutorSub1") == 0) {
                tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE0;
                tex->pinned_wiiu_prio = WORKER_CRIT_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "AsysParSub1");
                LOG("[kernel] pinned ASysParalellExecutorSub1 (thr=%llu h=0x%x) -> Wii U Core 0 (prio=%d, mask=0x%x)\n",
                    (unsigned long long)t->id, t->handle, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strstr(nbuf, "/Worker2(") != NULL) {
                tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE2;
                tex->pinned_wiiu_prio = WORKER_SEAD_C2_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "SeadWorkerC2");
                LOG("[kernel] pinned '%s' (thr=%llu h=0x%x) -> Wii U Core 2 (prio=%d, mask=0x%x)\n",
                    nbuf, (unsigned long long)t->id, t->handle, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strstr(nbuf, "/Worker1(") != NULL) {
                tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE0;
                tex->pinned_wiiu_prio = WORKER_UIJOB_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "SeadWorker1");
                LOG("[kernel] pinned '%s' (thr=%llu h=0x%x) -> Wii U Core 0 (prio=%d, mask=0x%x)\n",
                    nbuf, (unsigned long long)t->id, t->handle, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strcmp(nbuf, "UIJob") == 0) {
                if (t->affinity == 0x4ull) {
                    tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE2;
                    tex->pinned_wiiu_prio = WORKER_SEAD_C2_WIIU_PRIO;
                    snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "UIJobC2");
                    LOG("[kernel] pinned UIJob[2] (thr=%llu h=0x%x) -> Wii U Core 2 (prio=%d, mask=0x%x)\n",
                        (unsigned long long)t->id, t->handle, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                    return tex->pinned_sw_mask;
                }
                if (t->affinity == 0x2ull) {
                    tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE0;
                    tex->pinned_wiiu_prio = WORKER_UIJOB_WIIU_PRIO;
                    snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "UIJob1");
                    LOG("[kernel] pinned UIJob[1] (thr=%llu h=0x%x) -> Wii U Core 0 (prio=%d, mask=0x%x)\n",
                        (unsigned long long)t->id, t->handle, tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                    return tex->pinned_sw_mask;
                }
            }
            if (strcmp(nbuf, "Lp::Sys::VibrationThread") == 0) {
                tex->pinned_sw_mask   = WORKER_SW_MASK_WIIU_CORE2;
                tex->pinned_wiiu_prio = WORKER_VIBRATION_WIIU_PRIO;
                snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "VibC2");
                LOG("[kernel] pinned '%s' (thr=%llu h=0x%x sw_prio=%d) -> Wii U Core 2 (prio=%d, mask=0x%x)\n",
                    nbuf, (unsigned long long)t->id, t->handle, t->prio,
                    tex->pinned_wiiu_prio, (unsigned)tex->pinned_sw_mask);
                return tex->pinned_sw_mask;
            }
            if (strcmp(nbuf, "UILoad") == 0) {
                uint32_t idx  = __atomic_fetch_add(&s_ui_load_detect_idx, 1u, __ATOMIC_RELAXED);
                // Permanently serialize BOTH UILoad #0 and UILoad #1 onto a single core in ALL
                // modes (eliminating cross-core eui::PaneFactory / UIStageHeap races in both LOAD
                // and idle/boosted 3D):
                //   - LOAD mode (s_worker_3d_mode == 0): Core 1 (0x1u, 2 MiB L2) at prio 15
                //   - 3D mode (s_worker_3d_mode != 0):   Core 0 (0x2u) at prio 15 during ui-load
                //     boost (never preempting prio-15 frame/render workers) or base prio (22) idle
                uint32_t mask = WORKER_SW_MASK_WIIU_CORE0;
                int boost_wp  = WORKER_UI_LOAD_UILOAD_C0_WIIU_PRIO;
                tex->is_ui_load     = true;
                tex->pinned_sw_mask = mask;
                // Leave tex->pinned_wiiu_prio == 0 so thread_active_wiiu_prio() &
                // kernel_worker_affinity_for_thread() dynamically select:
                //   - LOAD mode:           prio 15, mask 0x1u (Core 1, 2 MiB L2, serialized)
                //   - ui-load boost in 3D: prio 15, mask 0x2u (Core 0, serialized)
                //   - idle 3D:             base prio (22), mask 0x2u (Core 0, serialized)
                if (tex->pinned_host_name[0] == '\0') {
                    snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "UILoadC0");
                }
                LOG("[kernel] tagged UILoad #%u (thr=%llu h=0x%x sw_prio=%d) -> serialized (3d_mask=0x%x, load_mask=0x%x, boost_prio=%d, base_prio=%d)\n",
                    (unsigned)idx, (unsigned long long)t->id, t->handle, t->prio,
                    (unsigned)mask, (unsigned)WORKER_SW_MASK_WIIU_CORE1,
                    boost_wp, worker_prio_to_wiiu(t->prio));
                return tex->pinned_sw_mask;
            }
        }
    }
    return 0u;
}

static __attribute__((noinline)) uint32_t kernel_worker_affinity_for_thread(const KThread *t) {
    bool is_ui_load = false;
    uint32_t pinned = 0u;
    if (t && !t->is_main) {
        pinned = kernel_detect_pinned_worker_sw_mask((KThread *)t);
        if (pinned != 0u) {
            is_ui_load = kthread_cex(t)->is_ui_load;
            if (!is_ui_load) return pinned;
        } else if (t->prio >= 28 && t->prio <= 36) {
            // Guest aal threads (sw_prio 28..36): strictly pin to Core 2 (0x4), NEVER Core 0!
            return WORKER_SW_MASK_WIIU_CORE2;
        }
    }
    if (!__atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE)) {
        return is_ui_load ? WORKER_SW_MASK_WIIU_CORE1 : WORKER_SW_MASK_LOADING;
    }
    if (is_ui_load) {
        return WORKER_SW_MASK_WIIU_CORE0;
    }
    if (!t) return WORKER_SW_MASK_3D_BG;
    if (t->prio <= WORKER_FRAME_CRITICAL_PRIO || t->boost_prio != t->prio) {
        return WORKER_SW_MASK_3D_CRIT;
    }
    return WORKER_SW_MASK_3D_BG;
}

// Pin/configure an AppJobMgr worker's Cafe OS affinity & priority strictly to Core 0|2
// (sw_mask clamped to 0x6u, wiiu_prio >= 16: never preempts ActorCalcSub0/1 or SeadWorker1=15
// or SeadWorkerC2=14, never migrates onto Core 1 to evict Core 1's 2 MiB L2 since
// t14_drain_light_app_jobs()/waitAll already runs remaining jobs directly on Core 1 when needed,
// and still strictly beats Doubutsugo=17 and unpinned crit=18). Records pinned_sw_mask /
// pinned_wiiu_prio in KThreadEx under g_klock so kernel_update_worker_affinity_for_frame()
// never clobbers it across LOAD <-> 3D transitions.
void kernel_pin_appjob_worker(KThread *t, uint32_t sw_mask, int wiiu_prio) {
    sw_mask &= (WORKER_SW_MASK_WIIU_CORE0 | WORKER_SW_MASK_WIIU_CORE2); // Core 0|2 ONLY (0x6u)
    if (!t || t->is_main || !g_klock || sw_mask == 0u || wiiu_prio <= 0) {
        return;
    }
    if (wiiu_prio < WORKER_CRIT_WIIU_PRIO) {
        wiiu_prio = WORKER_CRIT_WIIU_PRIO;
    }
    if (wiiu_prio > 30) {
        wiiu_prio = 30;
    }

    WiiuThread *host       = NULL;
    uint32_t    snap_gen   = 0u;
    uint64_t    tid        = 0ull;
    uint32_t    handle     = 0u;
    int         sw_prio    = 0;
    int         apply_prio = wiiu_prio;

    wiiu_mutex_lock(g_klock);
    KThreadEx *tex = kthread_ex(t);
    if (!t->finished && t->host != NULL &&
        !tex->is_presentation_thread && t->prio > 36) {
        bool already_other = (tex->pinned_sw_mask != 0u &&
                              (tex->pinned_sw_mask != sw_mask || tex->pinned_wiiu_prio != wiiu_prio));
        if (!already_other) {
            tex->pinned_sw_mask   = sw_mask;
            tex->pinned_wiiu_prio = wiiu_prio;
            apply_prio = thread_effective_wiiu_prio(t);
            bool already_done = (tex->last_applied_sw_mask == sw_mask &&
                                 tex->last_applied_wiiu_prio == apply_prio &&
                                 !tex->aff_retry_pend);
            if (!already_done) {
                tex->last_applied_sw_mask   = 0u;
                tex->last_applied_wiiu_prio = 0;
                if (tex->pinned_host_name[0] == '\0') {
                    snprintf(tex->pinned_host_name, sizeof(tex->pinned_host_name), "%s",
                             (sw_mask == WORKER_SW_MASK_WIIU_CORE0) ? "AppJobC0" :
                             (sw_mask == WORKER_SW_MASK_WIIU_CORE2) ? "AppJobC2" : "AppJobW");
                }
                snap_gen = kthread_bump_sched_gen_locked(tex);
                tex->host_pin_cnt++;
                host    = t->host;
                tid     = t->id;
                handle  = t->handle;
                sw_prio = t->prio;
            }
        }
    }
    wiiu_mutex_unlock(g_klock);

    if (!host) {
        return;
    }

    bool did_apply = !__atomic_load_n(&g_rt_unwind, __ATOMIC_RELAXED);
    bool aff_ok    = false;
    if (did_apply) {
        aff_ok = wiiu_thread_set_affinity_mask(host, sw_mask);
        wiiu_thread_set_priority(host, apply_prio);
    }

    wiiu_mutex_lock(g_klock);
    KThreadEx *tex_post = kthread_ex(t);
    if (did_apply && tex_post->sched_gen == snap_gen) {
        if (aff_ok) {
            tex_post->last_applied_sw_mask = sw_mask;
            tex_post->aff_retry_pend       = false;
        } else {
            tex_post->last_applied_sw_mask = 0u;
            tex_post->aff_retry_pend       = true;
            __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
        }
        tex_post->last_applied_wiiu_prio = apply_prio;
    } else {
        (void)kthread_bump_sched_gen_locked(tex_post);
        tex_post->last_applied_sw_mask   = 0u;
        tex_post->last_applied_wiiu_prio = 0;
        if (did_apply) {
            if (!aff_ok) {
                tex_post->aff_retry_pend = true;
            }
            __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
        }
    }
    tex_post->host_pin_cnt--;
    wiiu_mutex_unlock(g_klock);

    LOG("[kernel] pinned AppJobMgr worker (thr=%llu h=0x%x sw_prio=%d) -> CafeOS prio=%d, mask=0x%x%s\n",
        (unsigned long long)tid, handle, sw_prio, apply_prio, (unsigned)sw_mask,
        (did_apply && !aff_ok) ? " (aff_retry)" : "");
}

// Lock-free hint called by stage-change hooks (loader.c) so kernel_update_worker_affinity_for_frame()
// survives ACNH's ~1.2s 3D fade-out (retained up to 90 frames) and drops 3D -> LOAD in 2 frames once draws <= 42.
void kernel_notify_stage_loading(void) {
    __atomic_store_n(&s_stage_load_hint, 1u, __ATOMIC_RELEASE);
}

bool kernel_has_stage_load_hint(void) {
    return __atomic_load_n(&s_stage_load_hint, __ATOMIC_ACQUIRE) != 0u;
}

// Reconcile Cafe OS priorities & affinities of UILoad (0x1 Core 1 in LOAD, 0x2 Core 0 in 3D),
// ldr workers (sw_prio 47..49), and fs workers (sw_prio 50..54) to match
// current (s_worker_3d_mode, s_ui_boost_mask) state, and retry any deferred OSSetThreadAffinity()
// shrink (aff_retry_pend). Caller must NOT hold g_klock.
static int kernel_reconcile_ui_load_worker_prios(int *out_ldr, int *out_fs, int *out_uiload) {
    if (out_ldr)    *out_ldr    = 0;
    if (out_fs)     *out_fs     = 0;
    if (out_uiload) *out_uiload = 0;
    if (!g_klock) return 0;

    KThread    *pinned[128];
    WiiuThread *hosts[128];
    uint32_t    snap_gen[128];
    uint8_t     next_masks[128];
    uint8_t     next_prios[128];
    bool        mask_ok[128];
    int nhosts  = 0;
    int nldr    = 0;
    int nfs     = 0;
    int nuiload = 0;

    wiiu_mutex_lock(g_klock);
    for (KThread *t = g_threads; t; t = t->anext) {
        if (!t->is_main && t->started && !t->finished && t->host) {
            (void)kernel_detect_pinned_worker_sw_mask(t);
            KThreadEx *tex = kthread_ex(t);
            bool is_ui_load = tex->is_ui_load;
            bool is_ldr     = (!is_ui_load && thread_is_load_boostable_worker(t));
            bool is_fs      = (!is_ui_load && !is_ldr && thread_is_ui_load_fs_worker(t));
            bool need_retry = tex->aff_retry_pend;
            if (!is_ui_load && !is_ldr && !is_fs && !need_retry) continue;

            if (is_ui_load)  nuiload++;
            else if (is_ldr) nldr++;
            else if (is_fs)  nfs++;

            uint32_t target_mask = 0u;
            bool     need_mask   = false;
            if (is_ui_load || need_retry) {
                target_mask = kernel_worker_affinity_for_thread(t);
                need_mask   = (target_mask != 0u &&
                               (tex->last_applied_sw_mask != target_mask || need_retry));
            }
            int  target_prio = 0;
            bool need_prio   = false;
            if (is_ui_load || is_ldr || is_fs) {
                target_prio = thread_effective_wiiu_prio(t);
                need_prio   = (target_prio > 0 && tex->last_applied_wiiu_prio != target_prio);
            }
            if (!need_prio && !need_mask) {
                continue;
            }
            if (nhosts < 128) {
                uint32_t gen = kthread_bump_sched_gen_locked(tex);
                if (need_mask) tex->last_applied_sw_mask   = 0u;
                if (need_prio) tex->last_applied_wiiu_prio = 0;
                tex->host_pin_cnt++;
                pinned[nhosts]     = t;
                hosts[nhosts]      = t->host;
                next_masks[nhosts] = need_mask ? (uint8_t)target_mask : 0u;
                next_prios[nhosts] = need_prio ? (uint8_t)target_prio : 0u;
                mask_ok[nhosts]    = true;
                snap_gen[nhosts]   = gen;
                nhosts++;
            }
        }
    }
    wiiu_mutex_unlock(g_klock);

    bool did_apply = !__atomic_load_n(&g_rt_unwind, __ATOMIC_RELAXED);
    if (did_apply) {
        for (int i = 0; i < nhosts; i++) {
            uint32_t m = (uint32_t)next_masks[i];
            int      p = (int)next_prios[i];
            if ((m == WORKER_SW_MASK_WIIU_CORE0 ||
                 m == WORKER_SW_MASK_WIIU_CORE1 ||
                 m == WORKER_SW_MASK_WIIU_CORE2) &&
                (p == 0 || p <= WORKER_LOAD_BOOST_WIIU_PRIO)) {
                // Pin single-core worker BEFORE elevating priority.
                mask_ok[i] = wiiu_thread_set_affinity_mask(hosts[i], m);
                if (p > 0) wiiu_thread_set_priority(hosts[i], p);
            } else {
                if (p > 0) wiiu_thread_set_priority(hosts[i], p);
                if (m != 0u) mask_ok[i] = wiiu_thread_set_affinity_mask(hosts[i], m);
            }
        }
    }

    if (nhosts > 0) {
        bool retry_needed = false;
        wiiu_mutex_lock(g_klock);
        for (int i = 0; i < nhosts; i++) {
            KThreadEx *tex = kthread_ex(pinned[i]);
            bool aff_failed = (did_apply && next_masks[i] != 0u && !mask_ok[i]);
            if (did_apply && tex->sched_gen == snap_gen[i]) {
                if (next_masks[i] != 0u) {
                    if (mask_ok[i]) {
                        tex->last_applied_sw_mask = (uint32_t)next_masks[i];
                        tex->aff_retry_pend       = false;
                    } else {
                        tex->last_applied_sw_mask = 0u;
                        tex->aff_retry_pend       = true;
                        retry_needed              = true;
                    }
                }
                if (next_prios[i] != 0u) tex->last_applied_wiiu_prio = (int)next_prios[i];
            } else {
                (void)kthread_bump_sched_gen_locked(tex);
                if (next_masks[i] != 0u) tex->last_applied_sw_mask   = 0u;
                if (next_prios[i] != 0u) tex->last_applied_wiiu_prio = 0;
                if (aff_failed) tex->aff_retry_pend = true;
                if (did_apply) retry_needed = true;
            }
            tex->host_pin_cnt--;
        }
        if (retry_needed) {
            __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
        }
        wiiu_mutex_unlock(g_klock);
    }

    if (out_ldr)    *out_ldr    = nldr;
    if (out_fs)     *out_fs     = nfs;
    if (out_uiload) *out_uiload = nuiload;
    return nhosts;
}

// Lock-free UI-open I/O & layout-build activity heartbeat (called from RomFS / loader paths).
// Single relaxed 32-bit check in steady-state 3D (zero mftb/lock/barrier overhead when inactive);
// 32-bit atomic store of Espresso TB when ui-load boost is active (zero 64-bit tear on PPC32).
void kernel_note_ui_io_activity(void) {
    if (__builtin_expect((__atomic_load_n(&s_ui_boost_mask, __ATOMIC_RELAXED) & UI_BOOST_BIT_LOAD) != 0u, 0)) {
        __atomic_store_n(&s_ui_io_last_tb32, wiiu_tb32(), __ATOMIC_RELAXED);
    }
}

// Bounded in-stage UI-open loader priority boost (240 frames OR 7,500 ms wall-clock safety cap,
// with 550 ms I/O+build quiescence early-exit after 350 ms dwell; also auto-ends on opaque 2D
// overlay latch or full LOAD transition). Elevates serialized UILoadC0 (Core 0, 0x2u) to prio 15,
// other sw_prio 47..49 ldr workers to prio 16 on 0x6u, and async FS workers 50..54 to prio 16 on
// 0x6u, keeping Core 1, Audio 8..12, GX2 10, and prio-15 frame/render workers untouched.
void kernel_notify_ui_loading(void) {
    if (!g_klock) return;
    if (__atomic_load_n(&g_rt_unwind, __ATOMIC_RELAXED) != 0) return;
    if (__atomic_load_n(&s_worker_3d_mode, __ATOMIC_RELAXED) == 0) return;
    if (g_nvn_last_frame_draws <= WORKER_3D_EXIT_DRAWS) return;
    if (acnh_perf_opaque_2d_overlay_active()) return;
    if ((__atomic_load_n(&s_ui_boost_mask, __ATOMIC_RELAXED) & UI_BOOST_BIT_LOAD) != 0u) {
        __atomic_store_n(&s_ui_io_last_tb32, wiiu_tb32(), __ATOMIC_RELAXED);
        return;
    }

    uint64_t now_ns = wiiu_time_ns();
    bool activated = false;
    wiiu_mutex_lock(g_klock);
    uint32_t cur_mask = __atomic_load_n(&s_ui_boost_mask, __ATOMIC_RELAXED);
    if (__atomic_load_n(&g_rt_unwind, __ATOMIC_RELAXED) == 0 &&
        __atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE) != 0 &&
        (cur_mask & UI_BOOST_BIT_LOAD) == 0u &&
        !acnh_perf_opaque_2d_overlay_active()) {
        s_ui_load_frames_left = WORKER_UI_LOAD_MAX_FRAMES;
        s_ui_load_start_ns    = now_ns;
        s_ui_load_deadline_ns = now_ns + WORKER_UI_LOAD_MAX_NS;
        __atomic_store_n(&s_ui_io_last_tb32, wiiu_tb32(), __ATOMIC_RELEASE);
        __atomic_store_n(&s_ui_boost_mask, cur_mask | UI_BOOST_BIT_LOAD, __ATOMIC_RELEASE);
        activated = true;
    }
    wiiu_mutex_unlock(g_klock);

    if (activated) {
        int nldr = 0, nfs = 0, nuiload = 0;
        int upd = kernel_reconcile_ui_load_worker_prios(&nldr, &nfs, &nuiload);
        LOG("[kernel] ui-load boost ON (draws=%u, uiload=%d->%d@C0, ldr=%d->%d, fs=%d->%d, upd=%d, max=%uf/%ums)\n",
            (unsigned)g_nvn_last_frame_draws,
            nuiload, WORKER_UI_LOAD_UILOAD_C0_WIIU_PRIO,
            nldr, WORKER_UI_LOAD_BOOST_WIIU_PRIO,
            nfs, WORKER_UI_LOAD_FS_WIIU_PRIO,
            upd,
            (unsigned)WORKER_UI_LOAD_MAX_FRAMES,
            (unsigned)(WORKER_UI_LOAD_MAX_NS / 1000000ull));
    }
}

// Called once per presented frame from vi_notify_vsync() (Core 0 AcnhGx2Owner).
// Schmitt-trigger 3D <-> LOAD hysteresis + dwell + 90-frame RequestChangeStage retention:
//   - LOAD -> 3D (draws >= 50): 2 consecutive frames (captures Airport 54..80 & Interiors promptly).
//   - 3D -> LOAD (draws <= 42; deadband 43..49 holds current mode cleanly):
//       * With s_stage_load_hint != 0 (retained up to 90 3D frames / ~3.0s): 2 consecutive frames.
//       * Without hint (spontaneous dip like cDeparture Oekaki): requires >= 60f 3D dwell AND 45 consecutive frames.
// In LOAD mode, temporarily boosts unpinned sw_prio 47..48 loader workers (Cafe OS 22 -> 15) and
// cleanly restores them to thread_base_wiiu_prio(t) (22) on LOAD -> 3D.
// Skips Cafe OS scheduler syscalls on threads whose affinity mask and priority are unchanged.
// Also provides a zero-steady-state-overhead loading-stall thread dumper: if a scene
// transition stays in draws < 50 for 900+ frames (~30s at 30 FPS) while AcnhMain is
// still pumping loading frames (so the Core-0 zero-FPS watchdog won't fire), dump all
// active threads cleanly once at 30s and 60s.
static uint32_t s_load_stall_frames = 0u;
static uint8_t  s_ever_seen_3d      = 0u;

void kernel_update_worker_affinity_for_frame(void) {
    uint32_t draws = g_nvn_last_frame_draws;
    int cur_3d = __atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE);

    if (cur_3d != 0) {
        if (s_worker_3d_dwell_frames < WORKER_3D_DWELL_CAP) {
            s_worker_3d_dwell_frames++;
        }
    } else {
        s_worker_3d_dwell_frames = 0u;
    }

    int want_3d;
    if (cur_3d == 0) {
        want_3d = (draws >= WORKER_3D_ENTER_DRAWS) ? 1 : 0;
    } else {
        want_3d = (draws <= WORKER_3D_EXIT_DRAWS) ? 0 : 1;
    }

    if (draws >= WORKER_3D_ENTER_DRAWS) {
        s_ever_seen_3d      = 1u;
        s_load_stall_frames = 0u;
    } else if (__builtin_expect(__atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0, 1)) {
        uint32_t f  = ++s_load_stall_frames;
        uint32_t t1 = s_ever_seen_3d ? 900u : 1800u;
        if (__builtin_expect(f == t1 || f == (t1 * 2u), 0)) {
            LOG("[load-stall] draws=%u for %u consecutive frames (ever_3d=%u) -> dumping threads\n",
                (unsigned)draws, (unsigned)f, (unsigned)s_ever_seen_3d);
            kernel_dump_threads("[load-stall]");
        }
    }

    uint32_t load_hint = __atomic_load_n(&s_stage_load_hint, __ATOMIC_ACQUIRE);
    if (want_3d) {
        if (load_hint != 0u) {
            if (++s_stage_hint_3d_frames >= WORKER_STAGE_HINT_MAX_FRAMES) {
                __atomic_store_n(&s_stage_load_hint, 0u, __ATOMIC_RELEASE);
                s_stage_hint_3d_frames = 0u;
                load_hint = 0u;
            }
        } else {
            s_stage_hint_3d_frames = 0u;
        }
    } else {
        s_stage_hint_3d_frames = 0u;
    }

    // Bounded UI-open boost expiry:
    //   - ui-load boost: 240 frames OR 7,500 ms cap, 550 ms quiescence early-exit after 350 ms dwell,
    //                    opaque 2D overlay latch, or LOAD mode.
    // Single acquire load on s_ui_boost_mask in steady-state 3D (zero extra barrier overhead).
    // Runs before early returns so state can never stick!
    if (__builtin_expect((__atomic_load_n(&s_ui_boost_mask, __ATOMIC_ACQUIRE) & UI_BOOST_BIT_LOAD) != 0u, 0)) {
        const char *load_end_reason = NULL;
        uint64_t now_ns = wiiu_time_ns();
#ifdef __WIIU__
        uint64_t boost_start_ns = 0ull;
#endif
        bool opaque_2d = acnh_perf_opaque_2d_overlay_active();
        if (g_klock) {
            wiiu_mutex_lock(g_klock);
            uint32_t mask = __atomic_load_n(&s_ui_boost_mask, __ATOMIC_RELAXED);
            if ((mask & UI_BOOST_BIT_LOAD) != 0u) {
                if (cur_3d == 0) {
                    load_end_reason = "load-mode";
                } else if (opaque_2d) {
                    load_end_reason = "opaque-2d";
                } else if (now_ns > s_ui_load_deadline_ns) {
                    load_end_reason = "timeout";
                } else if (s_ui_load_frames_left <= 1u) {
                    s_ui_load_frames_left = 0u;
                    load_end_reason = "frames";
                } else {
                    if (now_ns >= s_ui_load_start_ns &&
                        (now_ns - s_ui_load_start_ns) >= WORKER_UI_LOAD_MIN_NS) {
                        uint32_t now_tb32     = wiiu_tb32();
                        uint32_t last_io_tb32 = __atomic_load_n(&s_ui_io_last_tb32, __ATOMIC_RELAXED);
                        uint32_t idle_ticks   = (uint32_t)(now_tb32 - last_io_tb32);
                        if (idle_ticks >= WORKER_UI_LOAD_IDLE_TB32 && idle_ticks < 0x80000000u) {
                            load_end_reason = "idle";
                        }
                    }
                    if (!load_end_reason) {
                        s_ui_load_frames_left--;
                    }
                }
                if (load_end_reason) {
#ifdef __WIIU__
                    boost_start_ns = s_ui_load_start_ns;
#endif
                    s_ui_load_frames_left = 0u;
                    s_ui_load_start_ns    = 0ull;
                    s_ui_load_deadline_ns = 0ull;
                    __atomic_store_n(&s_ui_boost_mask, mask & ~UI_BOOST_BIT_LOAD, __ATOMIC_RELEASE);
                }
            }
            wiiu_mutex_unlock(g_klock);
        }
        if (load_end_reason) {
#ifdef __WIIU__
            uint32_t elapsed_ms = (boost_start_ns != 0ull && now_ns > boost_start_ns)
                ? (uint32_t)((now_ns - boost_start_ns) / 1000000ull)
                : 0u;
            wiiu_twin_note_ui_boost(elapsed_ms);
#endif
            int upd = kernel_reconcile_ui_load_worker_prios(NULL, NULL, NULL);
            LOG("[kernel] ui-load boost OFF (%s, draws=%u, upd=%d)\n",
                load_end_reason, (unsigned)draws, upd);
        }
    }
    if (__builtin_expect(__atomic_load_n(&s_ui_load_reconcile_pend, __ATOMIC_ACQUIRE) != 0u, 0)) {
        __atomic_store_n(&s_ui_load_reconcile_pend, 0u, __ATOMIC_RELEASE);
        (void)kernel_reconcile_ui_load_worker_prios(NULL, NULL, NULL);
    }

    if (want_3d == cur_3d) {
        s_worker_mode_streak = 0u;
        if (!want_3d && load_hint != 0u) {
            __atomic_store_n(&s_stage_load_hint, 0u, __ATOMIC_RELEASE);
        }
        return;
    }

    if (!want_3d && load_hint == 0u && s_worker_3d_dwell_frames < WORKER_3D_MIN_DWELL_FRAMES) {
        s_worker_mode_streak = 0u;
        return;
    }

    uint32_t threshold = want_3d
        ? WORKER_3D_ENTER_STREAK
        : ((load_hint != 0u) ? WORKER_3D_EXIT_HINT_STREAK : WORKER_3D_EXIT_SPONT_STREAK);
    if (++s_worker_mode_streak < threshold) return;

    s_worker_mode_streak = 0u;
    if (!want_3d) {
        s_worker_3d_dwell_frames = 0u;
        if (load_hint != 0u) {
            __atomic_store_n(&s_stage_load_hint, 0u, __ATOMIC_RELEASE);
        }
    }

    KThread    *pinned[128];
    WiiuThread *hosts[128];
    uint32_t    masks[128];
    int         boost_prio[128];
    uint32_t    snap_gen[128];
    bool        mask_ok[128];
    int nhosts   = 0;
    int nworkers = 0;
    int ncrit    = 0;
    int nboost   = 0;
#ifdef __WIIU__
    bool     ended_ui_boost       = false;
    uint64_t ended_boost_start_ns = 0ull;
#endif
    if (g_klock) {
        wiiu_mutex_lock(g_klock);
        uint32_t cur_ui_mask = __atomic_load_n(&s_ui_boost_mask, __ATOMIC_RELAXED);
        if (!want_3d && (cur_ui_mask & UI_BOOST_BIT_LOAD) != 0u) {
#ifdef __WIIU__
            ended_ui_boost       = true;
            ended_boost_start_ns = s_ui_load_start_ns;
#endif
            s_ui_load_frames_left = 0u;
            s_ui_load_start_ns    = 0ull;
            s_ui_load_deadline_ns = 0ull;
            __atomic_store_n(&s_ui_boost_mask, 0u, __ATOMIC_RELEASE);
        }
        __atomic_store_n(&s_worker_3d_mode, want_3d, __ATOMIC_RELEASE);
        for (KThread *t = g_threads; t; t = t->anext) {
            if (!t->is_main && t->started && !t->finished && t->host) {
                KThreadEx *tex = kthread_ex(t);
                uint32_t m = kernel_worker_affinity_for_thread(t);
                int next_prio = 0;
                if (tex->pinned_wiiu_prio > 0) {
                    int eff_prio = thread_effective_wiiu_prio(t);
                    if (tex->last_applied_wiiu_prio != eff_prio) {
                        next_prio = eff_prio;
                    }
                } else if (tex->is_ui_load || thread_is_load_boostable_worker(t) || thread_is_ui_load_fs_worker(t)) {
                    next_prio = thread_effective_wiiu_prio(t);
                    if (thread_is_load_boostable_worker(t)) nboost++;
                }
                if (m != WORKER_SW_MASK_3D_BG) ncrit++;
                nworkers++;

                bool need_mask = (tex->last_applied_sw_mask != m || tex->aff_retry_pend);
                bool need_prio = (next_prio > 0 && tex->last_applied_wiiu_prio != next_prio);
                if (!need_mask && !need_prio) {
                    continue;
                }
                if (nhosts < 128) {
                    uint32_t gen = kthread_bump_sched_gen_locked(tex);
                    if (need_mask) tex->last_applied_sw_mask   = 0u;
                    if (need_prio) tex->last_applied_wiiu_prio = 0;
                    tex->host_pin_cnt++;
                    pinned[nhosts]     = t;
                    hosts[nhosts]      = t->host;
                    masks[nhosts]      = need_mask ? m : 0u;
                    boost_prio[nhosts] = need_prio ? next_prio : 0;
                    snap_gen[nhosts]   = gen;
                    nhosts++;
                }
            }
        }
        wiiu_mutex_unlock(g_klock);
    } else {
        __atomic_store_n(&s_worker_3d_mode, want_3d, __ATOMIC_RELEASE);
    }
#ifdef __WIIU__
    if (ended_ui_boost) {
        uint64_t now_end_ns = wiiu_time_ns();
        uint32_t elapsed_ms = (ended_boost_start_ns != 0ull && now_end_ns > ended_boost_start_ns)
            ? (uint32_t)((now_end_ns - ended_boost_start_ns) / 1000000ull)
            : 0u;
        wiiu_twin_note_ui_boost(elapsed_ms);
    }
#endif
    bool did_apply = !__atomic_load_n(&g_rt_unwind, __ATOMIC_RELAXED);
    for (int i = 0; i < nhosts; i++) {
        mask_ok[i] = true;
        if (did_apply) {
            if (want_3d) {
                // LOAD -> 3D: drop priority before moving loaders off Core 1 (bg 0x7 -> 0x6, UILoad 0x1 -> 0x2)
                // so Core 1 AcnhMain immediately preempts them before OSSetThreadAffinity().
                if (boost_prio[i] > 0) {
                    wiiu_thread_set_priority(hosts[i], boost_prio[i]);
                }
                if (masks[i] != 0u) {
                    mask_ok[i] = wiiu_thread_set_affinity_mask(hosts[i], masks[i]);
                }
            } else {
                // 3D -> LOAD: update affinity (0x7 for loaders, 0x1 Core 1 for serialized UILoad)
                // before boosting priority to 15.
                if (masks[i] != 0u) {
                    mask_ok[i] = wiiu_thread_set_affinity_mask(hosts[i], masks[i]);
                }
                if (boost_prio[i] > 0) {
                    wiiu_thread_set_priority(hosts[i], boost_prio[i]);
                }
            }
        }
    }
    if (nhosts > 0 && g_klock) {
        bool retry_needed = false;
        wiiu_mutex_lock(g_klock);
        for (int i = 0; i < nhosts; i++) {
            KThreadEx *tex = kthread_ex(pinned[i]);
            bool aff_failed = (did_apply && masks[i] != 0u && !mask_ok[i]);
            if (did_apply && tex->sched_gen == snap_gen[i]) {
                if (masks[i] != 0u) {
                    if (mask_ok[i]) {
                        tex->last_applied_sw_mask = masks[i];
                        tex->aff_retry_pend       = false;
                    } else {
                        tex->last_applied_sw_mask = 0u;
                        tex->aff_retry_pend       = true;
                        retry_needed              = true;
                    }
                }
                if (boost_prio[i] > 0) tex->last_applied_wiiu_prio = boost_prio[i];
            } else {
                // Another thread raced during unlocked OS syscalls; keep cache invalidated
                // and bump generation so any concurrent updater also reconciles cleanly.
                (void)kthread_bump_sched_gen_locked(tex);
                if (masks[i] != 0u)    tex->last_applied_sw_mask   = 0u;
                if (boost_prio[i] > 0) tex->last_applied_wiiu_prio = 0;
                if (aff_failed) {
                    tex->aff_retry_pend = true;
                    retry_needed        = true;
                }
            }
            tex->host_pin_cnt--;
        }
        if (retry_needed) {
            __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
        }
        wiiu_mutex_unlock(g_klock);
    }
    LOG("[kernel] worker affinity -> %s (draws=%u, workers=%d, upd=%d, crit=%d, bg=%d, ldr_prio=%d:%d%s)\n",
        want_3d ? "3D(crit=0x7,bg=0x6)" : "LOAD(all=0x7)",
        (unsigned)draws, nworkers, nhosts, ncrit, nworkers - ncrit,
        nboost, want_3d ? 22 : WORKER_LOAD_BOOST_WIIU_PRIO,
        (!want_3d && load_hint != 0u) ? ", hint=1" : "");
}

// Map Switch worker priority (0..63, lower = more urgent) -> Wave J Cafe OS priority ladder:
//   - sw_prio <= 36 (guest aal audio threads 28..36): Cafe OS 12 (pinned strictly to Core 2 0x4,
//     strictly below ACNHAudrenC2=8, ACNHAudoutC2=9, AcnhGx2Owner=10; eliminates 21.3 ms WaveBuf
//     starvation and cross-core GX2 PI!)
//   - AcnhRndSmp1 (Core 1) & AcnhPresent (Core 2, 0x4): Cafe OS 13 (strictly below Audio=8..12 &
//     GX2Owner=10, strictly above AcnhMain=14 & Core-2 prio=15 workers so present never starves!)
//   - AcnhMain (Core 1), SeadWorkerC2 (Core 2), UIJobC2 (Core 2),
//     & AcnhProfSampler (Core 2, opt-in): Cafe OS 14
//   - AcnhRndSmp0/2, UIJob[1] (Core 0, GX2-gated), ActorCalcSub0 (Core 2),
//     ActorCalcSub1 (Core 0), SeadWorker1 (Core 0), UILoad during ui-load boost (Core 0, 0x2, serialized),
//     & PI ceiling: Cafe OS 15
//   - AsysParSub2/1, AppJobW (0x6 Core 0|2 ONLY), ui-load boosted ldr workers (sw_prio 47..49, 0x6),
//     & ui-load boosted FS workers (sw_prio 50..54, 0x6): Cafe OS 16
//   - "Doubutsugo Blend" (pinned via name, Core 0 | Core 2 0x6): Cafe OS 17 (strictly below prio 15-16
//     frame workers, strictly above prio 18-27 unpinned workers; feeds 100+ ms PCM ring into aal=12)
//   - Unpinned frame-critical workers (sw_prio 37..46: AppJobMgr, ActorMultiCalc, SoundUpdate):
//     Cafe OS 18 (strictly below DoubutsugoC2=17, pinned workers=16, and AcnhRndSmp0/2/UIJob/ActorCalcSub0=15!)
//   - "Lp::Sys::VibrationThread" (pinned via name, Core 2 ONLY 0x4): Cafe OS 20 (off Core 1, never boosted)
//   - Frame-assisting / background loader workers (sw_prio 47..49: mc::Worker 48): Cafe OS 22
//   - Low-priority background workers (sw_prio >= 50: enl::TaskThread, aal::LowPrioWorkerThread,
//     FS/IO/net/async loaders): Cafe OS 24..27 (strictly above AcnhLogWriter=29)
static int worker_prio_to_wiiu(int sw_prio) {
    if (sw_prio < 0)  sw_prio = 0;
    if (sw_prio > 63) sw_prio = 63;
    if (sw_prio <= 36) {
        return WORKER_AAL_WIIU_PRIO; // 12
    }
    if (sw_prio <= WORKER_FRAME_CRITICAL_PRIO) {
        return 18;
    }
    if (sw_prio <= 49) {
        return 22;
    }
    int p = 24 + ((sw_prio - 50) * 3) / 13;
    if (p < 24) p = 24;
    if (p > 27) p = 27;
    return p;
}

static int thread_base_wiiu_prio(const KThread *t) {
    if (t->is_main) return 14;
    if (kthread_cex(t)->is_presentation_thread) return WORKER_PRESENTATION_WIIU_PRIO;
    if (kthread_cex(t)->pinned_wiiu_prio > 0) return kthread_cex(t)->pinned_wiiu_prio;
    return worker_prio_to_wiiu(t->prio);
}

void rt_unwind_point(void) {
    if (__builtin_expect(__atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0, 0)) {
        KThread *cur = get_cur_thread();
        if (cur && cur->started) longjmp(cur->unwind, 1);
    }
}

#ifdef __WIIU__
extern void gx2_register_cpu_main_thread(void);
#endif

static void guest_thread_entry(void *arg) {
    KThread *t = (KThread *)arg;
    set_cur_thread(t);
#ifdef __WIIU__
    if (t->is_main) {
        gx2_register_cpu_main_thread();
    }
#endif
    t->sched_core = -1;
    sched_acquire(t);

    if (!setjmp(t->unwind)) {
        guest_call(&t->cpu, t->entry);
    }

    setjmp_thread_exit(t->id);
    sched_release(t);
    wiiu_mutex_lock(g_klock);
    t->finished = true;
    if (t->is_main) {
        __atomic_store_n(&g_main_finished, 1u, __ATOMIC_RELEASE);
    }
    kernel_signal(&t->obj);
    wiiu_mutex_unlock(g_klock);
    set_cur_thread(NULL);
    __atomic_store_n(&kthread_ex(t)->exited, 1u, __ATOMIC_RELEASE);
}

// P1 fix: recycle TLS_BASE slots & reap finished worker KThreads so long sessions
// never leak ~84 KiB MEM2/thread or exhaust the 1,024-slot TLS_BASE table.
#define TLS_FREELIST_CAP 1024
static uint64_t g_tls_freelist[TLS_FREELIST_CAP];
static int      g_tls_freelist_cnt = 0;

static void reap_dead_threads(void) {
    KThread *reap_list = NULL;
    KThread *cur = get_cur_thread();
    wiiu_mutex_lock(g_klock);
    KThread **pp = &g_threads;
    while (*pp) {
        KThread *t = *pp;
        if (!t->is_main && t->finished && t->obj.refs <= 0 && t != cur &&
            kthread_ex(t)->host_pin_cnt == 0u) {
            *pp = t->anext;
            t->anext = reap_list;
            reap_list = t;
            if (t->tlr >= TLS_BASE && t->tlr < TLS_BASE + TLS_SIZE &&
                g_tls_freelist_cnt < TLS_FREELIST_CAP) {
                g_tls_freelist[g_tls_freelist_cnt++] = t->tlr;
            }
        } else {
            pp = &t->anext;
        }
    }
    wiiu_mutex_unlock(g_klock);
    while (reap_list) {
        KThread *t = reap_list;
        reap_list = t->anext;
        if (t->host) wiiu_thread_join(t->host);
        if (t->cond) wiiu_cond_destroy(t->cond);
        if (t->sched_cond) wiiu_cond_destroy(t->sched_cond);
        if (t->dcache) wiiu_mem2_free(t->dcache);
        wiiu_mem2_free(t);
    }
}

static KThread *thread_new(uint64_t entry, uint64_t arg, uint64_t stack_top, int prio, int core, bool is_main) {
    ensure_klock();
    if (!is_main) reap_dead_threads();
    KThreadEx *tex = (KThreadEx *)wiiu_mem2_alloc(sizeof(KThreadEx), 16);
    if (!tex) FATAL("kernel: out of memory allocating KThread");
    memset(tex, 0, sizeof(*tex));
    KThread *t = &tex->base;

    uint32_t dcsz = is_main ? DISPATCH_CACHE_SIZE : DISPATCH_CACHE_WORKER_SIZE;
    t->dcache = (DispatchCacheEntry *)wiiu_mem2_alloc(
        dcsz * sizeof(DispatchCacheEntry), 64);
    t->dcache_mask = dcsz - 1u;
    if (t->dcache) {
        memset(t->dcache, 0, dcsz * sizeof(DispatchCacheEntry));
    }

    t->sched_core = -1;
    if (core == -2) {
        if (is_main) {
            core = g_default_core;
            t->affinity = (core >= 0 && core < 4) ? (1ull << core) : 0x5ull;
        } else {
            // Unblock all 3 Espresso cores (0x7 = CPU0 | CPU1 | CPU2 = OS_THREAD_ATTRIB_AFFINITY_ANY)
            // for ACNH workers at Cafe OS prio >= 16: AcnhGx2Owner (prio 10 on Core 0) and
            // AcnhMain (prio 15 on Core 1) always preempt workers immediately when ready,
            // while workers utilize Core 0 whenever GX2 is idle/in VSync!
            core = 2;
            t->affinity = 0x7ull;
        }
    } else {
        if (is_main) {
            t->affinity = (core >= 0 && core < 4) ? (1ull << core) : 0x1ull;
        } else {
            if (core < 0 || core > 2) core = 2;
            t->affinity = 0x7ull;
        }
    }
    t->cond       = wiiu_cond_create();
    t->sched_cond = wiiu_cond_create();
    t->obj.type   = KOBJ_THREAD;
    t->entry      = entry;
    t->prio       = prio;
    t->boost_prio = prio;
    t->core       = (core < 0) ? 0 : core;

    t->cpu.x[0]      = arg;
    tex->thread_type_ga = is_main ? 0ull : arg;
    t->cpu.sp        = stack_top & ~15ull;
    t->cpu.excl_addr = ~0ull;
    t->cpu.mem       = g_guest_base;   // CRITICAL: cached arena base pointer
    t->cpu.thread    = t;
#if CPU_HAS_INLINE_DCACHE
    {
        CpuDcacheSlot *dslot = cpu_dcache_slot(&t->cpu);
        dslot->dcache      = t->dcache;
        dslot->dcache_mask = t->dcache_mask;
    }
#endif

    wiiu_mutex_lock(g_klock);
    t->id  = g_next_thread_id++;
    if (g_tls_freelist_cnt > 0) {
        t->tlr = g_tls_freelist[--g_tls_freelist_cnt];
    } else {
        t->tlr = g_tls_next;
        g_tls_next += 0x200ull;
        if (g_tls_next > TLS_BASE + TLS_SIZE) {
            wiiu_mutex_unlock(g_klock);
            FATAL("kernel: TLS_BASE exhausted");
        }
    }
    g_zero(t->tlr, 0x200);
    t->cpu.tpidrro = t->tlr;
    t->anext = g_threads;
    g_threads = t;
    wiiu_mutex_unlock(g_klock);
    return t;
}

static void thread_start(KThread *t) {
    char name[32];
    uint32_t init_aff = t->is_main ? 0u : kernel_worker_affinity_for_thread(t);
    if (t->is_main) {
        snprintf(name, sizeof(name), "AcnhMain");
    } else if (kthread_ex(t)->pinned_host_name[0] != '\0') {
        snprintf(name, sizeof(name), "%s", kthread_ex(t)->pinned_host_name);
    } else {
        snprintf(name, sizeof(name), "AcnhThr%u", (unsigned)t->id);
    }
    int wcore = WIIU_CORE_IO;
    if (t->is_main) {
        wcore = WIIU_CORE_MAIN;
    } else if (init_aff == WORKER_SW_MASK_WIIU_CORE0) {
        wcore = WIIU_CORE_AUX;
    } else if (init_aff == WORKER_SW_MASK_WIIU_CORE2) {
        wcore = WIIU_CORE_IO;
    } else if (init_aff == WORKER_SW_MASK_WIIU_CORE1) {
        wcore = WIIU_CORE_MAIN;
    }
    int wprio = thread_active_wiiu_prio(t);
    uint32_t hstack;
    if (t->is_main) {
        hstack = HOST_MAIN_THREAD_STACK_SZ;
    } else if (t->prio <= 36 || kthread_ex(t)->is_presentation_thread ||
               (kthread_ex(t)->pinned_wiiu_prio != 0 &&
                kthread_ex(t)->pinned_wiiu_prio <= WORKER_DOUBUTSUGO_WIIU_PRIO)) {
        // Keep audio (sw_prio <= 36), Presentation Thread, and pinned heavy/critical workers
        // (Doubutsugo, SeadWorker, ActorCalcSub, AsysParSub2, UIJob) at full 64 KiB!
        hstack = HOST_HEAVY_WORKER_THREAD_STACK_SZ;
    } else if (t->prio >= 47) {
        // Non-main unpinned background guest workers (sw_prio >= 47): 48 KiB stack.
        hstack = HOST_BG_WORKER_THREAD_STACK_SZ;
    } else {
        // Non-audio / non-pinned mid-tier workers (sw_prio 37..46): 48 KiB stack.
        hstack = HOST_WORKER_THREAD_STACK_SZ;
    }
    wiiu_mutex_lock(g_klock);
    t->started = true;
    wiiu_mutex_unlock(g_klock);
    WiiuThread *h = wiiu_thread_create(name, guest_thread_entry, t,
                                       hstack, wprio, wcore);
    if (!h) {
        FATAL("kernel: failed to spawn Wii U thread '%s' (core=%d, prio=%d)", name, wcore, wprio);
    }
    if (!t->is_main) {
        uint32_t cur_os_mask =
            (wcore == WIIU_CORE_MAIN) ? WORKER_SW_MASK_WIIU_CORE1 :
            (wcore == WIIU_CORE_AUX)  ? WORKER_SW_MASK_WIIU_CORE0 :
                                        WORKER_SW_MASK_WIIU_CORE2;
        // Publish t->host under g_klock and reconcile against any concurrent LOAD <-> 3D transition
        // strictly outside g_klock while holding host_pin_cnt so a new 47..48 loader can never
        // miss a LOAD -> 3D restore or retain a stale affinity mask.
        wiiu_mutex_lock(g_klock);
        t->host = h;
        KThreadEx *tex = kthread_ex(t);
        tex->host_pin_cnt++;
        int      seen_mode     = __atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE);
        uint32_t seen_ui_boost = __atomic_load_n(&s_ui_boost_mask, __ATOMIC_ACQUIRE);
        uint32_t post_aff   = kernel_worker_affinity_for_thread(t);
        int      post_wprio = thread_active_wiiu_prio(t);
        uint32_t snap_gen   = kthread_bump_sched_gen_locked(tex);
        tex->last_applied_sw_mask   = 0u;
        tex->last_applied_wiiu_prio = 0;
        wiiu_mutex_unlock(g_klock);

        bool aff_ok = true;
        if (post_aff != cur_os_mask) {
            aff_ok = wiiu_thread_set_affinity_mask(h, post_aff);
            if (aff_ok) cur_os_mask = post_aff;
        }
        if (post_wprio != wprio) {
            wiiu_thread_set_priority(h, post_wprio);
            wprio = post_wprio;
        }

        wiiu_mutex_lock(g_klock);
        int      final_mode     = __atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE);
        uint32_t final_ui_boost = __atomic_load_n(&s_ui_boost_mask, __ATOMIC_ACQUIRE);
        if ((final_mode != seen_mode || final_ui_boost != seen_ui_boost) && !t->finished) {
            post_aff   = kernel_worker_affinity_for_thread(t);
            post_wprio = thread_active_wiiu_prio(t);
            snap_gen   = kthread_bump_sched_gen_locked(tex);
            tex->last_applied_sw_mask   = 0u;
            tex->last_applied_wiiu_prio = 0;
            wiiu_mutex_unlock(g_klock);
            if (post_aff != cur_os_mask) {
                aff_ok = wiiu_thread_set_affinity_mask(h, post_aff);
                if (aff_ok) cur_os_mask = post_aff;
            }
            if (post_wprio != wprio) {
                wiiu_thread_set_priority(h, post_wprio);
            }
            wiiu_mutex_lock(g_klock);
        }
        if (tex->sched_gen == snap_gen) {
            if (aff_ok) {
                tex->last_applied_sw_mask = post_aff;
                tex->aff_retry_pend       = false;
            } else {
                tex->last_applied_sw_mask = 0u;
                tex->aff_retry_pend       = true;
                __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
            }
            tex->last_applied_wiiu_prio = post_wprio;
        } else {
            (void)kthread_bump_sched_gen_locked(tex);
            tex->last_applied_sw_mask   = 0u;
            tex->last_applied_wiiu_prio = 0;
            if (!aff_ok) {
                tex->aff_retry_pend = true;
                __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
            }
        }
        tex->host_pin_cnt--;
        wiiu_mutex_unlock(g_klock);
    } else {
        wiiu_mutex_lock(g_klock);
        t->host = h;
        wiiu_mutex_unlock(g_klock);
    }
}

void kernel_invalidate_dcache_addr(uint32_t addr32) {
    if (!g_klock) return;
    wiiu_mutex_lock(g_klock);
    for (KThread *t = g_threads; t; t = t->anext) {
        if (t->dcache) {
            uint32_t h = dcache_hash(addr32, t->dcache_mask);
            if (t->dcache[h].addr == addr32) {
                t->dcache[h].addr = 0;
                t->dcache[h].fn   = NULL;
            }
            if (t->dcache[h + 1u].addr == addr32) {
                t->dcache[h + 1u].addr = 0;
                t->dcache[h + 1u].fn   = NULL;
            }
        }
    }
    wiiu_mutex_unlock(g_klock);
}

KThread *kernel_create_main_thread(uint64_t entry, uint64_t stack_size, int prio, int core) {
    if (stack_size == 0) stack_size = 0x100000ull;
    if (stack_size > STACK_SIZE) stack_size = STACK_SIZE;
    uint64_t aligned = (stack_size + 0xFFFFull) & ~0xFFFFull;
    uint64_t stack = STACK_BASE + STACK_SIZE - aligned;
    g_zero(stack, (size_t)aligned);
    region_add(stack, aligned, 0xB, 3);
    g_default_core = (core >= 0 && core < 4) ? core : 0;

    KThread *t = thread_new(entry, 0, stack + aligned, prio, g_default_core, true);
    t->is_main = true;
    t->handle = kernel_new_handle(&t->obj);
    return t;
}

void kernel_run_main(KThread *t, uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4) {
    t->cpu.x[0] = x0;
    t->cpu.x[1] = x1;
    t->cpu.x[2] = x2;
    t->cpu.x[3] = x3;
    t->cpu.x[4] = x4;
    __atomic_store_n(&g_main_finished, 0u, __ATOMIC_RELEASE);
    wiiu_mutex_lock(g_klock);
    g_main_thread = t;
    wiiu_mutex_unlock(g_klock);
    thread_start(t);
}

bool kernel_main_finished(void) {
    return __atomic_load_n(&g_main_finished, __ATOMIC_ACQUIRE) != 0u;
}

uint32_t kernel_current_thread_handle(void) {
    KThread *t = get_cur_thread();
    return t ? t->handle : 0;
}

Cpu *kernel_current_cpu(void) {
    KThread *t = get_cur_thread();
    return t ? &t->cpu : NULL;
}

KThread *kernel_current_thread(void) {
    return get_cur_thread();
}

uint64_t kernel_current_thread_id(void) {
    KThread *t = get_cur_thread();
    return t ? t->id : 0;
}

// ============================================================================
// Horizon Mutex / CondVar / Address Arbiter (100% BE-safe atomics)
// ============================================================================
static bool mutex_acquire_or_mark(uint64_t m_ga, uint32_t tag) {
    for (;;) {
        uint32_t v = g_atomic_ld32(m_ga);
        if (v == 0) {
            if (g_atomic_cas32(m_ga, &v, tag)) return true;
        } else {
            if ((v & WAITERS_BIT) || g_atomic_cas32(m_ga, &v, v | WAITERS_BIT)) {
                return false;
            }
        }
    }
}

static void waitlist_add_bucket(KThread **bucket, KThread *t) {
    KThread **p = bucket;
    while (*p) p = &(*p)->wnext;
    t->wnext = NULL;
    *p = t;
    kthread_ex(t)->wait_bucket = bucket;
}

static void waitlist_remove_cur(KThread *t) {
    KThreadEx *tex = kthread_ex(t);
    KThread **bucket = tex->wait_bucket;
    if (!bucket) return;
    for (KThread **p = bucket; *p; p = &(*p)->wnext) {
        if (*p == t) {
            *p = t->wnext;
            break;
        }
    }
    t->wnext = NULL;
    tex->wait_bucket = NULL;
}

static void waitlist_move_bucket(KThread *t, KThread **new_bucket) {
    waitlist_remove_cur(t);
    waitlist_add_bucket(new_bucket, t);
}

static bool mutex_release(uint64_t addr_ga) {
    KThread *cur = get_cur_thread();
    bool need_restore = (cur && cur->host && cur->boost_prio != cur->prio);
    if (need_restore) {
        cur->boost_prio = cur->prio;
        (void)kthread_bump_sched_gen_locked(kthread_ex(cur));
    }
    KThread *next = NULL;
    int count = 0;
    KThread **bucket = &g_waitlist_ht[waitlist_bucket(addr_ga)];
    for (KThread *t = *bucket; t; t = t->wnext) {
        if (t->wait_kind == WAIT_MUTEX && t->wait_addr == addr_ga) {
            if (!next || t->prio < next->prio) next = t;
            count++;
        }
    }
    if (!next) {
        g_atomic_st32(addr_ga, 0);
        return need_restore;
    }
    uint32_t next_tag = next->wait_tag ? next->wait_tag : next->handle;
    g_atomic_st32(addr_ga, next_tag | (count > 1 ? WAITERS_BIT : 0u));
    next->wait_kind = WAIT_NONE;
    next->wait_result = R_OK;
    waitlist_remove_cur(next);
    wake_thread(next);
    return need_restore;
}

static uint32_t block_current_on(WiiuMutex *mtx, WiiuCond *fallback_cv, KThread **bucket, int64_t timeout_ns) {
    KThread *t = get_cur_thread();
    bool has_timeout = (timeout_ns >= 0);
    uint64_t now = wiiu_time_ns();
    uint64_t deadline_ns = has_timeout ? (now + (uint64_t)timeout_ns) : 0ull;
    t->wait_since = now;
    waitlist_add_bucket(bucket, t);
    while (t->wait_kind != WAIT_NONE) {
        if (g_rt_unwind) {
            t->wait_kind = WAIT_NONE;
            t->wait_result = R_CANCELLED;
            break;
        }
        if (!kwait_until_lock(mtx, fallback_cv, has_timeout ? timeout_ns : -1, deadline_ns)) {
            if (t->wait_kind == WAIT_NONE) break;
            t->wait_kind = WAIT_NONE;
            t->wait_result = R_TIMEOUT;
            break;
        }
    }
    waitlist_remove_cur(t);
#ifdef __WIIU__
    if (kernel_is_main_thread(t)) {
        uint64_t end_ns = wiiu_time_ns();
        if (end_ns > now) {
            extern void acnh_c1_record_wait_ns(uint64_t dt_ns) __attribute__((weak));
            if (acnh_c1_record_wait_ns) acnh_c1_record_wait_ns(end_ns - now);
        }
    }
#endif
    return t->wait_result;
}

static uint32_t block_current(int64_t timeout_ns) {
    KThread *t = get_cur_thread();
    return block_current_on(g_klock, g_nothread_cond,
                            &g_waitlist_ht[waitlist_bucket(t->wait_addr)], timeout_ns);
}

static uint32_t svc_arbitrate_lock(uint32_t owner, uint64_t addr, uint32_t tag) {
    wiiu_mutex_lock(g_klock);
    uint32_t v = g_atomic_ld32(addr);
    if (v != (owner | WAITERS_BIT)) {
        wiiu_mutex_unlock(g_klock);
        return R_OK;
    }
    KThread *t = get_cur_thread();
    // Bounded Horizon OS Priority Inheritance: temporarily boost a worker mutex owner to
    // outrun peer workers (16..27), capped at WORKER_PI_CEILING_WIIU_PRIO (15: strictly below
    // AcnhMain/AcnhProfSampler=14, AcnhRndSmp1/Present/AcnhCondTimer=13, aal/Audio=8..12, GX2=10;
    // matches AppJob/UIJob/ActorCalcSub0/SeadWorkerC2=15 so locking pool+0x80 never demotes a
    // prio-15 holder while lifting prio 16..27 holders to 15 when waited on by Main/AppJob).
    // NEVER call wiiu_thread_set_priority/affinity while holding g_klock!
    KThread    *boost_thr  = NULL;
    WiiuThread *boost_host = NULL;
    int         boost_wp   = 0;
    bool        boost_aff  = false;
    uint32_t    boost_snap_gen = 0u;
    uint32_t own_h = owner & ~WAITERS_BIT;
    KObject *own_obj = handle_get(own_h);
    KThread *own_thr = (own_obj && own_obj->type == KOBJ_THREAD) ? (KThread *)own_obj : NULL;
    if (own_h != 0u &&
        (own_thr == NULL || own_thr->finished ||
         __atomic_load_n(&kthread_ex(own_thr)->exited, __ATOMIC_ACQUIRE) != 0u)) {
        if (g_atomic_ld32(addr) == (owner | WAITERS_BIT)) {
            static uint32_t s_dead_owner_logs = 0u;
            acnh_anomaly_report(FDR_KERN_DEAD_LOCK_OWNER, FDR_SEV_ERROR, ANOM_KERN_DEAD_OWNER,
                                t ? (uint32_t)t->cpu.pc : 0u, own_h, addr, false);
            if (s_dead_owner_logs < 16u) {
                s_dead_owner_logs++;
                LOG("[kernel] DEAD LOCK OWNER in svcArbitrateLock: waiter thr=%llu (h=0x%x pc=0x%llx) "
                    "mutex=0x%llx owner_h=0x%x (%s)\n",
                    (unsigned long long)(t ? t->id : 0ull),
                    t ? t->handle : 0u,
                    (unsigned long long)(t ? t->cpu.pc : 0ull),
                    (unsigned long long)addr, own_h,
                    own_thr ? "exited" : "invalid/reaped");
            }
        }
    }
    if (own_thr) {
        KThread *own = own_thr;
        int own_pinned_wp = kthread_ex(own)->pinned_wiiu_prio;
        if (own->host && !own->is_main && !kthread_ex(own)->is_presentation_thread &&
            (own_pinned_wp == 0 || own_pinned_wp > WORKER_PI_CEILING_WIIU_PRIO) &&
            !own->finished && t) {
            int waiter_wp = thread_effective_wiiu_prio(t);
            if (waiter_wp < WORKER_PI_CEILING_WIIU_PRIO) waiter_wp = WORKER_PI_CEILING_WIIU_PRIO;
            int own_wp = thread_effective_wiiu_prio(own);
            if (waiter_wp < own_wp) {
                own->boost_prio = -waiter_wp;
                KThreadEx *own_ex = kthread_ex(own);
                own_ex->host_pin_cnt++;
                boost_snap_gen = kthread_bump_sched_gen_locked(own_ex);
                boost_thr  = own;
                boost_host = own->host;
                boost_wp   = waiter_wp;
                boost_aff  = (__atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE) != 0 &&
                              own->prio > WORKER_FRAME_CRITICAL_PRIO &&
                              own_ex->pinned_sw_mask == 0u &&
                              !own_ex->is_ui_load);
                own_ex->last_applied_wiiu_prio = 0;
                if (boost_aff) own_ex->last_applied_sw_mask = 0u;
            }
        }
    }
    if (boost_thr) {
        wiiu_mutex_unlock(g_klock);
        if (!g_rt_unwind) {
            wiiu_thread_set_priority(boost_host, boost_wp);
            if (boost_aff) {
                (void)wiiu_thread_set_affinity_mask(boost_host,
                    __atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE)
                        ? WORKER_SW_MASK_3D_CRIT : WORKER_SW_MASK_LOADING);
            }
        }
        wiiu_mutex_lock(g_klock);
        if (kthread_ex(boost_thr)->sched_gen != boost_snap_gen) {
            (void)kthread_bump_sched_gen_locked(kthread_ex(boost_thr));
            kthread_ex(boost_thr)->last_applied_wiiu_prio = 0;
            if (boost_aff) kthread_ex(boost_thr)->last_applied_sw_mask = 0u;
        }
        if (g_atomic_ld32(addr) != (owner | WAITERS_BIT)) {
            // Owner already released while g_klock was dropped; undo stale boost if unboosted.
            // Keep boost_thr pinned across the undo OS calls so reap_dead_threads() cannot UAF it.
            WiiuThread *undo_host = NULL;
            int         undo_wp   = 0;
            uint32_t    undo_aff  = 0;
            if (boost_thr->host == boost_host && !boost_thr->finished &&
                boost_thr->boost_prio == boost_thr->prio) {
                undo_host = boost_thr->host;
                undo_wp   = thread_active_wiiu_prio(boost_thr);
                undo_aff  = kernel_worker_affinity_for_thread(boost_thr);
            }
            if (undo_host && !g_rt_unwind) {
                uint32_t undo_snap_gen = kthread_bump_sched_gen_locked(kthread_ex(boost_thr));
                kthread_ex(boost_thr)->last_applied_wiiu_prio = 0;
                if (boost_aff) kthread_ex(boost_thr)->last_applied_sw_mask = 0u;
                wiiu_mutex_unlock(g_klock);
                wiiu_thread_set_priority(undo_host, undo_wp);
                bool undo_aff_ok = true;
                if (boost_aff) {
                    undo_aff_ok = wiiu_thread_set_affinity_mask(undo_host, undo_aff);
                }
                wiiu_mutex_lock(g_klock);
                if (kthread_ex(boost_thr)->sched_gen != undo_snap_gen) {
                    (void)kthread_bump_sched_gen_locked(kthread_ex(boost_thr));
                    kthread_ex(boost_thr)->last_applied_wiiu_prio = 0;
                    if (boost_aff) kthread_ex(boost_thr)->last_applied_sw_mask = 0u;
                }
                if (boost_aff && !undo_aff_ok) {
                    kthread_ex(boost_thr)->last_applied_sw_mask = 0u;
                    kthread_ex(boost_thr)->aff_retry_pend       = true;
                    __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
                }
            }
            kthread_ex(boost_thr)->host_pin_cnt--;
            wiiu_mutex_unlock(g_klock);
            return R_OK;
        }
        kthread_ex(boost_thr)->host_pin_cnt--;
    }
    t->wait_kind = WAIT_MUTEX;
    t->wait_addr = addr;
    t->wait_tag  = tag;
    uint32_t r = block_current(-1);
    wiiu_mutex_unlock(g_klock);
    return r == R_CANCELLED ? R_OK : r;
}

static uint32_t svc_arbitrate_unlock(uint64_t addr) {
    wiiu_mutex_lock(g_klock);
    bool need_restore = mutex_release(addr);
    KThread *cur = need_restore ? get_cur_thread() : NULL;
    int restore_wp = (cur && cur->host) ? thread_active_wiiu_prio(cur) : 0;
    bool restore_bg_aff = (need_restore && cur && cur->host && !cur->is_main &&
                           __atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE) &&
                           cur->prio > WORKER_FRAME_CRITICAL_PRIO &&
                           kthread_cex(cur)->pinned_sw_mask == 0u &&
                           !kthread_cex(cur)->is_ui_load);
    uint32_t restore_aff = restore_bg_aff ? kernel_worker_affinity_for_thread(cur) : 0u;
    uint32_t snap_gen = 0u;
    if (need_restore && cur && cur->host) {
        snap_gen = kthread_bump_sched_gen_locked(kthread_ex(cur));
        kthread_ex(cur)->last_applied_wiiu_prio = 0;
        if (restore_bg_aff) kthread_ex(cur)->last_applied_sw_mask = 0u;
    }
    wiiu_mutex_unlock(g_klock);
    // Restore base priority & affinity STRICTLY AFTER releasing g_klock so a lower-prio thread
    // is never preempted while still holding the global kernel mutex!
    if (need_restore && cur && cur->host) {
        wiiu_thread_set_priority(cur->host, restore_wp);
        bool aff_ok = true;
        if (restore_bg_aff) {
            aff_ok = wiiu_thread_set_affinity_mask(cur->host, restore_aff);
        }
        if (__builtin_expect(!aff_ok || __atomic_load_n(&kthread_ex(cur)->sched_gen, __ATOMIC_ACQUIRE) != snap_gen, 0)) {
            wiiu_mutex_lock(g_klock);
            if (__atomic_load_n(&kthread_ex(cur)->sched_gen, __ATOMIC_RELAXED) != snap_gen) {
                (void)kthread_bump_sched_gen_locked(kthread_ex(cur));
                kthread_ex(cur)->last_applied_wiiu_prio = 0;
                if (restore_bg_aff) kthread_ex(cur)->last_applied_sw_mask = 0u;
            }
            if (!aff_ok) {
                kthread_ex(cur)->last_applied_sw_mask = 0u;
                kthread_ex(cur)->aff_retry_pend       = true;
                __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
            }
            wiiu_mutex_unlock(g_klock);
        }
    }
    return R_OK;
}

static uint32_t svc_wait_process_wide_key(uint64_t mutex, uint64_t key, uint32_t tag, int64_t timeout) {
    wiiu_mutex_lock(g_klock);
    KThread *t = get_cur_thread();
    t->wait_kind  = WAIT_CONDVAR;
    t->wait_addr  = key;
    t->wait_mutex = mutex;
    t->wait_tag   = tag;
    g_atomic_st32(key, 1u);
    bool need_restore = mutex_release(mutex);
    uint32_t r = block_current(timeout);
    if (r == R_TIMEOUT) {
        bool more = false;
        for (KThread *w = g_waitlist_ht[waitlist_bucket(key)]; w; w = w->wnext) {
            if (w->wait_kind == WAIT_CONDVAR && w->wait_addr == key) { more = true; break; }
        }
        if (!more) g_atomic_st32(key, 0u);
        // Horizon ABI: svcWaitProcessWideKeyAtomic MUST re-acquire mutex before returning R_TIMEOUT!
        if (!mutex_acquire_or_mark(mutex, tag)) {
            t->wait_kind = WAIT_MUTEX;
            t->wait_addr = mutex;
            t->wait_tag  = tag;
            (void)block_current(-1);
        }
    }
    // Restore host base priority STRICTLY AFTER releasing g_klock (and only if not freshly
    // re-boosted after re-acquiring the mutex on wakeup) so workers never leak PI boosts!
    bool do_restore = need_restore && t && t->host && (t->boost_prio == t->prio);
    int  restore_wp = do_restore ? thread_active_wiiu_prio(t) : 0;
    bool restore_bg_aff = (do_restore && !t->is_main &&
                           __atomic_load_n(&s_worker_3d_mode, __ATOMIC_ACQUIRE) &&
                           t->prio > WORKER_FRAME_CRITICAL_PRIO &&
                           kthread_cex(t)->pinned_sw_mask == 0u &&
                           !kthread_cex(t)->is_ui_load);
    uint32_t restore_aff = restore_bg_aff ? kernel_worker_affinity_for_thread(t) : 0u;
    uint32_t snap_gen = 0u;
    if (do_restore) {
        snap_gen = kthread_bump_sched_gen_locked(kthread_ex(t));
        kthread_ex(t)->last_applied_wiiu_prio = 0;
        if (restore_bg_aff) kthread_ex(t)->last_applied_sw_mask = 0u;
    }
    wiiu_mutex_unlock(g_klock);
    if (do_restore) {
        wiiu_thread_set_priority(t->host, restore_wp);
        bool aff_ok = true;
        if (restore_bg_aff) {
            aff_ok = wiiu_thread_set_affinity_mask(t->host, restore_aff);
        }
        if (__builtin_expect(!aff_ok || __atomic_load_n(&kthread_ex(t)->sched_gen, __ATOMIC_ACQUIRE) != snap_gen, 0)) {
            wiiu_mutex_lock(g_klock);
            if (__atomic_load_n(&kthread_ex(t)->sched_gen, __ATOMIC_RELAXED) != snap_gen) {
                (void)kthread_bump_sched_gen_locked(kthread_ex(t));
                kthread_ex(t)->last_applied_wiiu_prio = 0;
                if (restore_bg_aff) kthread_ex(t)->last_applied_sw_mask = 0u;
            }
            if (!aff_ok) {
                kthread_ex(t)->last_applied_sw_mask = 0u;
                kthread_ex(t)->aff_retry_pend       = true;
                __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
            }
            wiiu_mutex_unlock(g_klock);
        }
    }
    if (kernel_is_main_thread(t)) {
        acnh_clock_tick(ACNH_CLK_MAIN);
    }
    return r;
}

static void svc_signal_process_wide_key(uint64_t key, int32_t count) {
    wiiu_mutex_lock(g_klock);
    KThread **key_bucket = &g_waitlist_ht[waitlist_bucket(key)];
    int woken = 0;
    for (;;) {
        if (count > 0 && woken >= count) break;
        KThread *best = NULL;
        for (KThread *t = *key_bucket; t; t = t->wnext) {
            if (t->wait_kind == WAIT_CONDVAR && t->wait_addr == key &&
                (!best || t->prio < best->prio)) {
                best = t;
            }
        }
        if (!best) break;
        woken++;
        uint64_t m = best->wait_mutex;
        best->wait_result = R_OK;
        if (mutex_acquire_or_mark(m, best->wait_tag)) {
            best->wait_kind = WAIT_NONE;
            waitlist_remove_cur(best);
            wake_thread(best);
        } else {
            best->wait_kind = WAIT_MUTEX;
            best->wait_addr = m;
            waitlist_move_bucket(best, &g_waitlist_ht[waitlist_bucket(m)]);
        }
    }
    bool any_left = false;
    for (KThread *t = *key_bucket; t; t = t->wnext) {
        if (t->wait_kind == WAIT_CONDVAR && t->wait_addr == key) {
            any_left = true;
            break;
        }
    }
    if (!any_left) g_atomic_st32(key, 0u);
    wiiu_mutex_unlock(g_klock);
}

enum { ARB_WAIT_LESS = 0, ARB_DEC_WAIT_LESS = 1, ARB_WAIT_EQ = 2 };
enum { ARB_SIGNAL = 0, ARB_SIGNAL_INC_EQ = 1, ARB_SIGNAL_MOD_EQ = 2 };

static uint32_t svc_wait_for_address(uint64_t addr, uint32_t type, int32_t value, int64_t timeout) {
    wiiu_mutex_lock(g_arb_lock);
    int32_t cur = (int32_t)g_atomic_ld32(addr);
    bool wait = false;
    if (type == ARB_WAIT_LESS) {
        wait = cur < value;
    } else if (type == ARB_DEC_WAIT_LESS) {
        uint32_t v = (uint32_t)cur;
        while ((wait = ((int32_t)v < value)) && !g_atomic_cas32(addr, &v, v - 1u)) {}
    } else if (type == ARB_WAIT_EQ) {
        wait = cur == value;
    } else {
        wiiu_mutex_unlock(g_arb_lock);
        return R_INVALID_ENUM;
    }
    if (!wait) {
        wiiu_mutex_unlock(g_arb_lock);
        return R_INVALID_STATE;
    }
    if (timeout == 0) {
        wiiu_mutex_unlock(g_arb_lock);
        return R_TIMEOUT;
    }
    KThread *t = get_cur_thread();
    t->wait_kind = WAIT_ARBITER;
    t->wait_addr = addr;
    uint32_t r = block_current_on(g_arb_lock, g_arb_nothread_cond,
                                  &g_arb_waitlist_ht[waitlist_bucket(addr)], timeout);
    wiiu_mutex_unlock(g_arb_lock);
    return r;
}

static int arbiter_wake(uint64_t addr, int32_t count) {
    KThread **bucket = &g_arb_waitlist_ht[waitlist_bucket(addr)];
    int woken = 0;
    while (count <= 0 || woken < count) {
        KThread *best = NULL;
        for (KThread *t = *bucket; t; t = t->wnext) {
            if (t->wait_kind == WAIT_ARBITER && t->wait_addr == addr &&
                (!best || t->prio < best->prio)) {
                best = t;
            }
        }
        if (!best) break;
        best->wait_kind = WAIT_NONE;
        best->wait_result = R_OK;
        waitlist_remove_cur(best);
        wake_thread(best);
        woken++;
    }
    return woken;
}

static bool arbiter_update(uint64_t addr, int32_t expected, int32_t desired) {
    uint32_t e = (uint32_t)expected;
    return g_atomic_cas32(addr, &e, (uint32_t)desired);
}

static uint32_t svc_signal_to_address(uint64_t addr, uint32_t type, int32_t value, int32_t count) {
    wiiu_mutex_lock(g_arb_lock);
    uint32_t r = R_OK;
    if (type == ARB_SIGNAL) {
        arbiter_wake(addr, count);
    } else if (type == ARB_SIGNAL_INC_EQ) {
        if (!arbiter_update(addr, value, value + 1)) r = R_INVALID_STATE;
        else arbiter_wake(addr, count);
    } else if (type == ARB_SIGNAL_MOD_EQ) {
        int waiting = 0;
        for (KThread *t = g_arb_waitlist_ht[waitlist_bucket(addr)]; t; t = t->wnext) {
            if (t->wait_kind == WAIT_ARBITER && t->wait_addr == addr) waiting++;
        }
        int32_t nv;
        if (count <= 0) nv = waiting > 0 ? value - 2 : value + 1;
        else nv = waiting == 0 ? value + 1 : (waiting <= count ? value - 1 : value);
        if (!arbiter_update(addr, value, nv)) r = R_INVALID_STATE;
        else arbiter_wake(addr, count);
    } else {
        r = R_INVALID_ENUM;
    }
    wiiu_mutex_unlock(g_arb_lock);
    return r;
}

static uint32_t svc_wait_synchronization(uint64_t handles_ptr, int32_t count, int64_t timeout, int32_t *out_index) {
    wiiu_mutex_lock(g_klock);
    bool has_timeout = (timeout >= 0);
    uint64_t start_ns = (timeout > 0) ? wiiu_time_ns() : 0ull;
    uint64_t deadline_ns = (timeout > 0) ? (start_ns + (uint64_t)timeout) : 0ull;
    KThread *t = get_cur_thread();
    KThreadEx *tex = kthread_ex(t);
    uint32_t r;
    for (;;) {
        int32_t cached = 0;
        bool overflow = (count > KTHREAD_SYNC_CACHE_MAX);
        for (int i = 0; i < count; i++) {
            uint32_t h = g_ld32(handles_ptr + (uint64_t)i * 4ull);
            KObject *o = handle_get(h);
            if (!o) { r = R_INVALID_HANDLE; goto out; }
            if (o->signaled) { *out_index = i; r = R_OK; goto out; }
            if (cached < KTHREAD_SYNC_CACHE_MAX) {
                tex->sync_objs[cached++] = o;
            }
        }
        if (timeout == 0) { r = R_TIMEOUT; goto out; }
        if (t->cancel) { t->cancel = false; r = R_CANCELLED; goto out; }
        if (g_rt_unwind) { r = R_CANCELLED; goto out; }

        if (start_ns == 0ull) start_ns = wiiu_time_ns();
        t->in_sync_wait     = true;
        t->wait_since       = start_ns;
        t->sync_handles     = handles_ptr;
        t->sync_count       = count;
        tex->sync_obj_count = cached;
        tex->sync_overflow  = overflow;
        t->snext = g_syncwaiters;
        g_syncwaiters = t;

        bool ok = kwait_until(has_timeout ? timeout : -1, deadline_ns);

        for (KThread **p = &g_syncwaiters; *p; p = &(*p)->snext) {
            if (*p == t) { *p = t->snext; break; }
        }
        t->in_sync_wait     = false;
        tex->sync_obj_count = 0;
        tex->sync_overflow  = false;
        if (!ok) { r = R_TIMEOUT; goto out; }
    }
out:
    wiiu_mutex_unlock(g_klock);
    if (kernel_is_main_thread(t)) {
#ifdef __WIIU__
        if (start_ns != 0ull) {
            uint64_t end_ns = wiiu_time_ns();
            if (end_ns > start_ns) {
                extern void acnh_c1_record_wait_ns(uint64_t dt_ns) __attribute__((weak));
                if (acnh_c1_record_wait_ns) acnh_c1_record_wait_ns(end_ns - start_ns);
            }
        }
#endif
        acnh_clock_tick(ACNH_CLK_MAIN);
    }
    return r;
}

// ============================================================================
// PRNG for svcGetInfo(11) RandomEntropy (portable across devkitPPC & host)
// ============================================================================
static uint64_t kernel_random_u64(void) {
    static uint64_t s = 0;
    if (!s) s = wiiu_time_ns() ^ 0x9E3779B97F4A7C15ull;
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

// Fast cacheable-MEM2 zeroing via PowerPC Espresso 32-byte `dcbz` (avoids read-for-ownership
// on 50 MiB boot arena prefix & 772 MiB svcSetHeapSize, saving ~1.0s on real Wii U hardware).
// Handles arbitrary dst/len with scalar head/tail around 32B-aligned dcbz.
// WARNING: Cacheable MEM2 ONLY — NEVER call on uncached / write-combined / MMIO memory!
void espresso_memset_zero(void *dst, size_t len) {
    if (!dst || len == 0u) return;
#ifdef __WIIU__
    uint8_t *p = (uint8_t *)dst;
    uintptr_t mis = (uintptr_t)p & 31u;
    if (mis != 0u) {
        size_t head = 32u - mis;
        if (head > len) head = len;
        memset(p, 0, head);
        p   += head;
        len -= head;
    }
    const size_t o32 = 32u, o64 = 64u, o96 = 96u;
    while (len >= 128u) {
        __asm__ volatile(
            "dcbz 0, %0\n\t"
            "dcbz %0, %1\n\t"
            "dcbz %0, %2\n\t"
            "dcbz %0, %3"
            :: "b"(p), "r"(o32), "r"(o64), "r"(o96) : "memory"
        );
        p   += 128u;
        len -= 128u;
    }
    while (len >= 32u) {
        __asm__ volatile("dcbz 0, %0" :: "r"(p) : "memory");
        p   += 32u;
        len -= 32u;
    }
    if (len != 0u) {
        memset(p, 0, len);
    }
#else
    memset(dst, 0, len);
#endif
}

void kernel_espresso_memset_zero(void *dst, size_t len) {
    espresso_memset_zero(dst, len);
}

// ============================================================================
// Horizon SVC dispatcher (all 28+ SVCs)
// ============================================================================
static void svc_impl(Cpu *c, uint32_t imm, uint64_t pc) {
    uint64_t *x = c->x;
    switch (imm) {
    case 0x01: {  // SetHeapSize
        uint64_t size = x[1];
        LOG("[kernel] SetHeapSize 0x%llx (%llu MiB / max %llu MiB)\n",
            (unsigned long long)size, (unsigned long long)(size >> 20),
            (unsigned long long)(g_heap_max >> 20));
        if (size > g_heap_max) {
            x[0] = R_OUT_OF_RESOURCE;
            break;
        }
        if (size > g_heap_size) {
            espresso_memset_zero(g_ptr(HEAP_BASE + g_heap_size), (size_t)(size - g_heap_size));
        }
        g_heap_size = size;
        region_replace(HEAP_BASE, size, 5, 3);
        x[0] = R_OK;
        x[1] = HEAP_BASE;
        break;
    }
    case 0x02:  // SetMemoryPermission
    case 0x03:  // SetMemoryAttribute
        x[0] = R_OK;
        break;
    case 0x04:  // MapMemory(dst, src, size)
        if (x[0] < GUEST_LO || x[0] + x[2] > GUEST_HI || x[1] < GUEST_LO || x[1] + x[2] > GUEST_HI) {
            FATAL("svcMapMemory OOB dst=0x%llx src=0x%llx sz=0x%llx",
                  (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)x[2]);
        }
        memcpy(g_ptr(x[0]), g_cptr(x[1]), (size_t)x[2]);
        region_add(x[0], x[2], 0xB, 3);
        x[0] = R_OK;
        break;
    case 0x05:  // UnmapMemory(dst, src, size)
        if (x[0] < GUEST_LO || x[0] + x[2] > GUEST_HI || x[1] < GUEST_LO || x[1] + x[2] > GUEST_HI) {
            FATAL("svcUnmapMemory OOB dst=0x%llx src=0x%llx sz=0x%llx",
                  (unsigned long long)x[0], (unsigned long long)x[1], (unsigned long long)x[2]);
        }
        memcpy(g_ptr(x[1]), g_cptr(x[0]), (size_t)x[2]);
        region_remove(x[0]);
        x[0] = R_OK;
        break;
    case 0x06:  // QueryMemory(out_info, _, addr)
        query_memory(x[2], x[0]);
        x[0] = R_OK;
        x[1] = 0;
        break;
    case 0x07:  // ExitProcess
        LOG("[kernel] ExitProcess\n");
        __atomic_store_n(&g_rt_unwind, 1, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        rt_unwind_point();
        break;
    case 0x08: {  // CreateThread(_, entry, arg, stack_top, prio, core)
        KThread *t = thread_new(x[1], x[2], x[3], (int)x[4], (int)(int32_t)x[5], false);
        t->handle = kernel_new_handle(&t->obj);
        LOG("[kernel] CreateThread entry=0x%llx arg=0x%llx stack=0x%llx prio=%d core=%d -> h=0x%x\n",
            (unsigned long long)x[1], (unsigned long long)x[2], (unsigned long long)x[3],
            (int)x[4], (int)(int32_t)x[5], t->handle);
        x[0] = R_OK;
        x[1] = t->handle;
        break;
    }
    case 0x09: {  // StartThread
        KObject *o = handle_get((uint32_t)x[0]);
        if (!o || o->type != KOBJ_THREAD) { x[0] = R_INVALID_HANDLE; break; }
        thread_start((KThread *)o);
        x[0] = R_OK;
        break;
    }
    case 0x0A: {  // ExitThread
        KThread *cur = get_cur_thread();
        if (cur) longjmp(cur->unwind, 1);
        break;
    }
    case 0x0B: {  // SleepThread
        int64_t ns = (int64_t)x[0];
        KThread *cur = get_cur_thread();
        if (ns <= 0) {
            if (cur && cur->sched_core >= 0) {
                sched_release(cur);
                cur->sched_resched = true;
            } else {
                wiiu_thread_yield();
            }
            if (kernel_is_main_thread(cur)) {
                acnh_clock_tick(ACNH_CLK_MAIN);
            }
            break;
        }
        if (cur && cur->sched_core >= 0) {
            sched_release(cur);
            cur->sched_resched = true;
        }
        if (cur) cur->sleeping = true;
        uint64_t t_sleep0 = wiiu_time_ns();
        uint64_t end = t_sleep0 + (uint64_t)ns;
        while (!g_rt_unwind) {
            uint64_t now = wiiu_time_ns();
            if (now >= end) break;
            uint64_t d = end - now;
            if (d > 50000000ull) d = 50000000ull;
            wiiu_sleep_ns(d);
        }
        if (cur) cur->sleeping = false;
        if (kernel_is_main_thread(cur)) {
#ifdef __WIIU__
            uint64_t t_sleep1 = wiiu_time_ns();
            if (t_sleep1 > t_sleep0) {
                extern void acnh_c1_record_wait_ns(uint64_t dt_ns) __attribute__((weak));
                if (acnh_c1_record_wait_ns) acnh_c1_record_wait_ns(t_sleep1 - t_sleep0);
            }
#endif
            acnh_clock_tick(ACNH_CLK_MAIN);
        }
        break;
    }
    case 0x0C: {  // GetThreadPriority(_, handle)
        KObject *o = handle_get((uint32_t)x[1]);
        x[0] = (o && o->type == KOBJ_THREAD) ? R_OK : R_INVALID_HANDLE;
        x[1] = (o && o->type == KOBJ_THREAD) ? (uint64_t)((KThread *)o)->prio : 0;
        break;
    }
    case 0x0D: {  // SetThreadPriority
        wiiu_mutex_lock(g_klock);
        KObject *o = handle_get((uint32_t)x[0]);
        KThread    *pin_thr  = NULL;
        WiiuThread *host     = NULL;
        int         wprio    = 0;
        bool        set_aff  = false;
        uint32_t    aff      = 0u;
        uint32_t    snap_gen = 0u;
        if (o && o->type == KOBJ_THREAD) {
            KThread *t = (KThread *)o;
            t->prio = (int)x[1];
            t->boost_prio = t->prio;
            snap_gen = kthread_bump_sched_gen_locked(kthread_ex(t));
            if (t->host && !t->finished) {
                kthread_ex(t)->host_pin_cnt++;
                pin_thr = t;
                host    = t->host;
                if (!t->is_main) {
                    set_aff = true;
                    aff     = kernel_worker_affinity_for_thread(t);
                    kthread_ex(t)->last_applied_sw_mask = 0u;
                }
                wprio   = thread_active_wiiu_prio(t);
                kthread_ex(t)->last_applied_wiiu_prio = 0;
            }
            x[0] = R_OK;
        } else {
            x[0] = R_INVALID_HANDLE;
        }
        wiiu_mutex_unlock(g_klock);
        if (pin_thr) {
            wiiu_thread_set_priority(host, wprio);
            bool aff_ok = true;
            if (set_aff) {
                aff_ok = wiiu_thread_set_affinity_mask(host, aff);
            }
            wiiu_mutex_lock(g_klock);
            KThreadEx *pin_ex = kthread_ex(pin_thr);
            if (pin_ex->sched_gen != snap_gen) {
                (void)kthread_bump_sched_gen_locked(pin_ex);
                pin_ex->last_applied_wiiu_prio = 0;
                if (set_aff) pin_ex->last_applied_sw_mask = 0u;
            }
            if (set_aff && !aff_ok) {
                pin_ex->last_applied_sw_mask = 0u;
                pin_ex->aff_retry_pend       = true;
                __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
            }
            pin_ex->host_pin_cnt--;
            wiiu_mutex_unlock(g_klock);
        }
        break;
    }
    case 0x0E: {  // GetThreadCoreMask(_, _, handle)
        KObject *o = handle_get((uint32_t)x[2]);
        if (o && o->type == KOBJ_THREAD) {
            KThread *t = (KThread *)o;
            x[0] = R_OK;
            x[1] = (uint64_t)t->core;
            x[2] = t->affinity;
        } else {
            x[0] = R_INVALID_HANDLE;
            x[1] = 0;
            x[2] = 0;
        }
        break;
    }
    case 0x0F: {  // SetThreadCoreMask(handle, ideal, mask)
        wiiu_mutex_lock(g_klock);
        KObject *o = handle_get((uint32_t)x[0]);
        if (!o || o->type != KOBJ_THREAD) {
            wiiu_mutex_unlock(g_klock);
            x[0] = R_INVALID_HANDLE;
            break;
        }
        KThread *t = (KThread *)o;
        int ideal = (int)(int32_t)x[1];
        uint64_t mask = x[2] & 0x7ull;
        if (ideal == -2) { ideal = g_default_core; mask = 1ull << ideal; }
        else if (ideal == -3) { ideal = t->core; }
        if (!mask) mask = t->affinity;
        if (ideal == -1 || !((mask >> ideal) & 1ull)) {
            ideal = mask ? __builtin_ctzll(mask) : t->core;
        }
        KThread *cur = get_cur_thread();
        bool need_sched_rel = (t == cur && t->sched_core >= 0 && t->sched_core != ideal);
        t->core = ideal;
        t->affinity = mask;
        KThread    *pin_thr  = NULL;
        WiiuThread *host     = NULL;
        uint32_t    aff      = 0u;
        int         new_pp   = 0;
        uint32_t    snap_gen = kthread_bump_sched_gen_locked(kthread_ex(t));
        if (t->host && !t->is_main && !t->finished) {
            int prev_pp = kthread_ex(t)->pinned_wiiu_prio;
            kthread_ex(t)->host_pin_cnt++;
            pin_thr = t;
            host    = t->host;
            aff     = kernel_worker_affinity_for_thread(t);
            kthread_ex(t)->last_applied_sw_mask = 0u;
            if (prev_pp == 0 && kthread_ex(t)->pinned_wiiu_prio > 0) {
                new_pp = kthread_ex(t)->pinned_wiiu_prio;
                kthread_ex(t)->last_applied_wiiu_prio = 0;
            }
        }
        wiiu_mutex_unlock(g_klock);
        if (need_sched_rel) {
            sched_release(cur);
            cur->sched_resched = true;
        }
        if (pin_thr) {
            // Selective 3-core worker affinity: frame-critical (<=48) on 0x7, bg (>=49) on 0x6 in 3D mode.
            bool aff_ok = wiiu_thread_set_affinity_mask(host, aff);
            if (new_pp > 0) {
                wiiu_thread_set_priority(host, new_pp);
            }
            wiiu_mutex_lock(g_klock);
            KThreadEx *pin_ex = kthread_ex(pin_thr);
            if (pin_ex->sched_gen == snap_gen) {
                if (aff_ok) {
                    pin_ex->last_applied_sw_mask = aff;
                    pin_ex->aff_retry_pend       = false;
                } else {
                    pin_ex->last_applied_sw_mask = 0u;
                    pin_ex->aff_retry_pend       = true;
                    __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
                }
                if (new_pp > 0) pin_ex->last_applied_wiiu_prio = new_pp;
            } else {
                (void)kthread_bump_sched_gen_locked(pin_ex);
                pin_ex->last_applied_sw_mask = 0u;
                if (new_pp > 0) pin_ex->last_applied_wiiu_prio = 0;
                if (!aff_ok) {
                    pin_ex->aff_retry_pend = true;
                    __atomic_store_n(&s_ui_load_reconcile_pend, 1u, __ATOMIC_RELEASE);
                }
            }
            pin_ex->host_pin_cnt--;
            wiiu_mutex_unlock(g_klock);
        }
        x[0] = R_OK;
        break;
    }
    case 0x10: {  // GetCurrentProcessorNumber
        x[0] = (uint64_t)kernel_current_switch_core();
        break;
    }
    case 0x11:  // SignalEvent
    case 0x12:  // ClearEvent
    case 0x17: {  // ResetSignal
        wiiu_mutex_lock(g_klock);
        KObject *o = handle_get((uint32_t)x[0]);
        if (!o || o->type != KOBJ_EVENT) {
            x[0] = R_INVALID_HANDLE;
        } else if (imm == 0x11) {
            kernel_signal(o);
            x[0] = R_OK;
        } else if (imm == 0x17 && !o->signaled) {
            x[0] = R_INVALID_STATE;
        } else {
            o->signaled = false;
            x[0] = R_OK;
        }
        wiiu_mutex_unlock(g_klock);
        break;
    }
    case 0x13: {  // MapSharedMemory(handle, addr, size, perm)
        wiiu_mutex_lock(g_klock);
        KObject *o = handle_get((uint32_t)x[0]);
        if (!o || o->type != KOBJ_SHMEM) {
            wiiu_mutex_unlock(g_klock);
            x[0] = R_INVALID_HANDLE;
            break;
        }
        o->refs++;
        wiiu_mutex_unlock(g_klock);
        if (x[1] < GUEST_LO || x[1] + x[2] > GUEST_HI) {
            FATAL("svcMapSharedMemory OOB addr=0x%llx sz=0x%llx",
                  (unsigned long long)x[1], (unsigned long long)x[2]);
        }
        KSharedMem *s = (KSharedMem *)o;
        g_zero(x[1], (size_t)x[2]);
        s->guest_addr = x[1];
        region_add(x[1], x[2], 6, 3);
        if (s->on_map) s->on_map(s);
        wiiu_mutex_lock(g_klock);
        o->refs--;
        KObject *dead = (o->refs <= 0) ? o : NULL;
        wiiu_mutex_unlock(g_klock);
        if (dead) kernel_destroy_object(dead);
        x[0] = R_OK;
        break;
    }
    case 0x14:  // UnmapSharedMemory
        region_remove(x[1]);
        x[0] = R_OK;
        break;
    case 0x15: {  // CreateTransferMemory(_, addr, size, perm)
        KTransferMem *tm = (KTransferMem *)wiiu_mem2_alloc(sizeof(KTransferMem), 16);
        if (!tm) { x[0] = R_OUT_OF_RESOURCE; break; }
        memset(tm, 0, sizeof(*tm));
        tm->obj.type = KOBJ_TMEM;
        tm->addr     = x[1];
        tm->size     = x[2];
        x[0] = R_OK;
        x[1] = kernel_new_handle(&tm->obj);
        break;
    }
    case 0x16: {  // CloseHandle
        wiiu_mutex_lock(g_klock);
        KObject *dead = handle_close_locked((uint32_t)x[0]);
        wiiu_mutex_unlock(g_klock);
        if (dead) kernel_destroy_object(dead);
        x[0] = R_OK;
        break;
    }
    case 0x18: {  // WaitSynchronization(_, handles, count, timeout)
        int32_t idx = -1;
        x[0] = svc_wait_synchronization(x[1], (int32_t)x[2], (int64_t)x[3], &idx);
        x[1] = (uint32_t)idx;
        break;
    }
    case 0x19: {  // CancelSynchronization
        wiiu_mutex_lock(g_klock);
        KObject *o = handle_get((uint32_t)x[0]);
        if (o && o->type == KOBJ_THREAD) {
            KThread *wt = (KThread *)o;
            wt->cancel = true;
            if (wt->in_sync_wait) wake_thread(wt);
            x[0] = R_OK;
        } else {
            x[0] = R_INVALID_HANDLE;
        }
        wiiu_mutex_unlock(g_klock);
        break;
    }
    case 0x1A: x[0] = svc_arbitrate_lock((uint32_t)x[0], x[1], (uint32_t)x[2]); break;
    case 0x1B: x[0] = svc_arbitrate_unlock(x[0]); break;
    case 0x1C: x[0] = svc_wait_process_wide_key(x[0], x[1], (uint32_t)x[2], (int64_t)x[3]); break;
    case 0x1D: svc_signal_process_wide_key(x[0], (int32_t)x[1]); x[0] = R_OK; break;
    case 0x1E: x[0] = rt_ticks(); break;
    case 0x1F: {  // ConnectToNamedPort(_, name_ga)
        const char *name = (const char *)g_cptr(x[1]);
        uint32_t h = ipc_connect_named_port(name);
        x[0] = h ? R_OK : R_NOT_FOUND;
        x[1] = h;
        break;
    }
    case 0x21:  // SendSyncRequest
        kernel_block_begin();
        x[0] = (uint32_t)ipc_handle_request(c, (uint32_t)x[0]);
        break;
    case 0x22: {  // SendSyncRequestWithUserBuffer(buf, size, handle)
        kernel_block_begin();
        uint64_t saved = c->tpidrro;
        c->tpidrro = x[0];
        x[0] = (uint32_t)ipc_handle_request(c, (uint32_t)x[2]);
        c->tpidrro = saved;
        break;
    }
    case 0x24:  // GetProcessId
        x[0] = R_OK;
        x[1] = 0x81;
        break;
    case 0x25: {  // GetThreadId(_, handle)
        KObject *o = handle_get((uint32_t)x[1]);
        x[0] = (o && o->type == KOBJ_THREAD) ? R_OK : R_INVALID_HANDLE;
        x[1] = (o && o->type == KOBJ_THREAD) ? ((KThread *)o)->id : 0;
        break;
    }
    case 0x26:  // Break
        if (x[0] & 0x80000000u) {
            LOG("[kernel] Break notification 0x%llx\n", (unsigned long long)x[0]);
            x[0] = R_OK;
            break;
        }
        {
            KThread *cur_t = get_cur_thread();
            uint64_t ttype = cur_t ? g_ld64(cur_t->tlr + 0x1F8ull) : 0;
            uint32_t t_tag = (ttype >= GUEST_LO && ttype < GUEST_HI) ? g_ld32(ttype + 0x1B0ull) : 0;
            uint32_t fs_mtx = g_ld32(0x061ECE18ull);
            uint32_t info_v = (x[1] >= GUEST_LO && x[1] < GUEST_HI) ? g_ld32(x[1]) : 0;
            LOG("[break-diag] cur_handle=0x%x tlr=0x%llx ttype=0x%llx ttype_tag=0x%x fs_mtx[0x61ece18]=0x%x info_u32=0x%x\n",
                cur_t ? cur_t->handle : 0, (unsigned long long)(cur_t ? cur_t->tlr : 0),
                (unsigned long long)ttype, t_tag, fs_mtx, info_v);
        }
        FATAL("svcBreak(reason=0x%llx, info=0x%llx, size=0x%llx) at 0x%llx",
              (unsigned long long)x[0], (unsigned long long)x[1],
              (unsigned long long)x[2], (unsigned long long)pc);
    case 0x27: {  // OutputDebugString
        const char *str = (const char *)g_cptr(x[0]);
        int slen = (int)(x[1] > 256 ? 256 : x[1]);
        LOG("[guest] %.*s\n", slen, str);
        x[0] = R_OK;
        break;
    }
    case 0x29: {  // GetInfo(_, id0, handle, id1)
        uint32_t id0 = (uint32_t)x[1];
        uint64_t v = 0;
        uint32_t r = R_OK;
        uint64_t mods = 0;
        for (int i = 0; i < g_nmodules; i++) mods += g_modules[i].size;
        const uint64_t used_slack = 0x01000000ull;  // 16 MiB slack
        switch (id0) {
        case 0:  v = 0x7ull; break;                 // CoreMask (3 cores)
        case 1:  v = 0xFFFFFFFFFFFFFFFFull; break;  // PriorityMask
        case 2:  v = ALIAS_BASE; break;
        case 3:  v = ALIAS_SIZE; break;
        case 4:  v = HEAP_BASE; break;
        case 5:  v = g_heap_max; break;
        case 6:  // TotalMemoryAvailable: exact compact Wii U budget (~577 MiB) matching patched budget table!
        case 21: v = g_heap_max + mods + used_slack; break;
        case 7:  // TotalMemoryUsage: Total - Used == g_heap_max - g_heap_size
        case 22: v = g_heap_size + mods + used_slack; break;
        case 8:  v = 0; break;
        case 9:  v = 0; break;
        case 11: v = kernel_random_u64(); break;
        case 12: v = HEAP_BASE + g_heap_max; break;  // Dedicated 2 MiB 100%-free ASLR/Shmem window (eliminates 20% random MapSharedMemory failure!)
        case 13: v = (GUEST_LO + (uint64_t)g_guest_arena_size) - (HEAP_BASE + g_heap_max); break;
        case 14: v = STACK_BASE; break;
        case 15: v = STACK_SIZE; break;
        case 16: case 17: v = 0; break;
        case 18: v = ACNH_TITLE_ID; break;
        case 20: v = 0; break;
        default:
            r = R_INVALID_ENUM;
            LOG("[kernel] GetInfo unknown id0=%u id1=%llu\n", id0, (unsigned long long)x[3]);
            break;
        }
        x[0] = r;
        x[1] = v;
        break;
    }
    case 0x2C:  // MapPhysicalMemory(addr, size)
        if (x[0] < GUEST_LO || x[0] + x[1] > GUEST_HI) {
            FATAL("svcMapPhysicalMemory OOB addr=0x%llx sz=0x%llx",
                  (unsigned long long)x[0], (unsigned long long)x[1]);
        }
        g_zero(x[0], (size_t)x[1]);
        region_add(x[0], x[1], 0x7, 3);
        x[0] = R_OK;
        break;
    case 0x2D:  // UnmapPhysicalMemory
        region_remove(x[0]);
        x[0] = R_OK;
        break;
    case 0x34: x[0] = svc_wait_for_address(x[0], (uint32_t)x[1], (int32_t)x[2], (int64_t)x[3]); break;
    case 0x35: x[0] = svc_signal_to_address(x[0], (uint32_t)x[1], (int32_t)x[2], (int32_t)x[3]); break;
    case 0x45: {  // CreateEvent -> x1 writable, x2 readable
        KObject *ev = (KObject *)wiiu_mem2_alloc(sizeof(KObject), 8);
        if (!ev) { x[0] = R_OUT_OF_RESOURCE; break; }
        memset(ev, 0, sizeof(*ev));
        ev->type = KOBJ_EVENT;
        x[0] = R_OK;
        x[1] = kernel_new_handle(ev);
        x[2] = kernel_new_handle(ev);
        break;
    }
    default:
        FATAL("unimplemented svc 0x%x at 0x%llx (x0=0x%llx x1=0x%llx x2=0x%llx)",
              imm, (unsigned long long)pc, (unsigned long long)x[0],
              (unsigned long long)x[1], (unsigned long long)x[2]);
    }
}

void rt_svc(Cpu *c, uint32_t imm, uint64_t pc) {
    rt_unwind_point();
    kernel_sched_point();
    KThread *cur = get_cur_thread();
    if (cur && (imm == 0x0B || imm == 0x18 || imm == 0x1A || imm == 0x1C || imm == 0x34)) {
        cur->block_seq++;
    }
    svc_impl(c, imm, pc);
    kernel_sched_point();
    rt_unwind_point();
}

// ============================================================================
// Kernel init, teardown, object helpers, diagnostics
// ============================================================================
static void kernel_watchdog_stall_cb(void) {
    kernel_dump_threads("[wd-thr]");
}

void kernel_init(void) {
    ensure_klock();
    init_core_sched();
    wiiu_register_stall_cb(kernel_watchdog_stall_cb);
    g_heap_size = 0;
    g_tls_next = TLS_BASE;
    g_rt_unwind = 0;
    __atomic_store_n(&s_worker_3d_mode, 0, __ATOMIC_RELEASE);
    s_worker_mode_streak = 0u;
    s_worker_3d_dwell_frames = 0u;
    s_stage_hint_3d_frames = 0u;
    s_load_stall_frames = 0u;
    s_ever_seen_3d = 0u;
    __atomic_store_n(&s_stage_load_hint, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_ui_boost_mask, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_ui_load_reconcile_pend, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_ui_io_last_tb32, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_ui_load_detect_idx, 0u, __ATOMIC_RELAXED);
    s_ui_load_frames_left    = 0u;
    s_ui_load_start_ns       = 0ull;
    s_ui_load_deadline_ns    = 0ull;
    __atomic_store_n(&g_main_finished, 0u, __ATOMIC_RELEASE);

    wiiu_mutex_lock(g_region_lock);
    g_nregions = 0;
    region_add_locked(TLS_BASE, TLS_SIZE, 0xC, 3);
    for (int i = 0; i < g_nmodules; i++) {
        const Module *m = &g_modules[i];
        region_add_locked(m->base + m->text_off, m->ro_off - m->text_off, 3, 5);
        region_add_locked(m->base + m->ro_off,   m->data_off - m->ro_off, 3, 1);
        region_add_locked(m->base + m->data_off, m->size - m->data_off,   4, 3);
    }
    wiiu_mutex_unlock(g_region_lock);
    LOG("[kernel] initialized (%d modules, heap_max=%llu MiB, host_stack=%u/%u/%u/%u KiB)\n",
        g_nmodules, (unsigned long long)(g_heap_max >> 20),
        (unsigned)(HOST_MAIN_THREAD_STACK_SZ >> 10),
        (unsigned)(HOST_HEAVY_WORKER_THREAD_STACK_SZ >> 10),
        (unsigned)(HOST_WORKER_THREAD_STACK_SZ >> 10),
        (unsigned)(HOST_BG_WORKER_THREAD_STACK_SZ >> 10));
}

// ============================================================================
// Lightweight Core-0 500 Hz Guest CPU Profiler (Phase 0 measurement)
// ============================================================================
#define CPROF_HT_CAP 1024u
#define CPROF_HT_MASK (CPROF_HT_CAP - 1u)

typedef struct CProfSlot {
    uint32_t addr;
    uint32_t self_hits;
    uint32_t pc_hits;
    uint32_t incl_hits;
    uint32_t wk_hits;
    uint32_t wait_hits;
} CProfSlot;

static CProfSlot  *s_cprof_ht = NULL;
static WiiuThread *s_cprof_thr = NULL;
static uint32_t    s_cprof_exited = 0u;
static volatile uint32_t s_cprof_total = 0;
static volatile uint32_t s_cprof_cpu = 0;
static volatile uint32_t s_cprof_wait = 0;
static volatile uint32_t s_cprof_wkind[5] = {0,0,0,0,0}; // mut, cv, arb, sync, sleep
static volatile uint32_t s_cprof_rpc = 0;
static volatile uint32_t s_cprof_wk_sum = 0;
static volatile int      s_cprof_reset = 0;
static uint32_t          s_rt_prof_prev[32];
static uint64_t          s_rt_prof_prev_frame = 0;

static void cprof_add(uint32_t addr, int kind) {
    if (!s_cprof_ht || !addr) return;
    uint32_t h = ((addr >> 2) * 2654435761u) & CPROF_HT_MASK;
    for (uint32_t i = 0; i < 32u; i++) {
        uint32_t idx = (h + i) & CPROF_HT_MASK;
        uint32_t cur = s_cprof_ht[idx].addr;
        if (cur == addr || cur == 0u) {
            if (cur == 0u) s_cprof_ht[idx].addr = addr;
            if      (kind == 0) s_cprof_ht[idx].self_hits++;
            else if (kind == 1) s_cprof_ht[idx].pc_hits++;
            else if (kind == 2) s_cprof_ht[idx].incl_hits++;
            else if (kind == 3) s_cprof_ht[idx].wk_hits++;
            else                s_cprof_ht[idx].wait_hits++;
            return;
        }
    }
}

static void cprof_sampler_main(void *arg) {
    (void)arg;
    while (!g_rt_unwind) {
        wiiu_sleep_ns(2000000ull); // 500 Hz on Core 2 (prio 16)
        if (s_cprof_reset) {
            if (s_cprof_ht) memset(s_cprof_ht, 0, CPROF_HT_CAP * sizeof(CProfSlot));
            s_cprof_total = s_cprof_cpu = s_cprof_wait = s_cprof_rpc = s_cprof_wk_sum = 0;
            for (int k = 0; k < 5; k++) s_cprof_wkind[k] = 0;
            s_cprof_reset = 0;
        }
        if (g_nvn_last_frame_draws < 60u) continue;
        KThread *mt = g_main_thread;
        if (!mt || !mt->started || mt->finished) continue;
        s_cprof_total++;
        // Wave J: g_gx2_in_rpc is strictly incremented only on AcnhMain (never AcnhPresent/workers),
        // so Core-2 Presentation Thread VSync sleeps never corrupt [cpuprof] rpc!
        if (__atomic_load_n(&g_gx2_in_rpc, __ATOMIC_RELAXED) != 0u) {
            s_cprof_rpc++;
        } else if (mt->wait_kind != WAIT_NONE || mt->in_sync_wait || mt->sleeping) {
            s_cprof_wait++;
            if      (mt->wait_kind == WAIT_MUTEX)   s_cprof_wkind[0]++;
            else if (mt->wait_kind == WAIT_CONDVAR) s_cprof_wkind[1]++;
            else if (mt->wait_kind == WAIT_ARBITER) s_cprof_wkind[2]++;
            else if (mt->in_sync_wait)              s_cprof_wkind[3]++;
            else                                    s_cprof_wkind[4]++;
            uint32_t wlr = dispatch_enclosing_fn((uint32_t)mt->cpu.x[30]);
            if (wlr) cprof_add(wlr, 4);
            uint64_t fp = mt->cpu.x[29];
            if (fp >= GUEST_LO && fp + 16ull <= GUEST_HI && (fp & 7ull) == 0ull) {
                uint32_t ffn = dispatch_enclosing_fn((uint32_t)g_ld64(fp + 8ull));
                if (ffn && ffn != wlr) cprof_add(ffn, 4);
            }
        } else {
            s_cprof_cpu++;
            uint32_t lr = (uint32_t)mt->cpu.x[30];
            uint32_t pc = (uint32_t)mt->cpu.pc;
            uint32_t lr_fn = dispatch_enclosing_fn(lr);
            uint32_t pc_fn = dispatch_enclosing_fn(pc);
            cprof_add(lr_fn, 0);
            cprof_add(pc_fn, 1);
            cprof_add(lr_fn, 2);
            uint64_t fp = mt->cpu.x[29];
            uint32_t prev_fn = lr_fn;
            for (int d = 0; d < 6 && fp >= GUEST_LO && fp + 16ull <= GUEST_HI && (fp & 7ull) == 0ull; d++) {
                uint64_t nfp = g_ld64(fp);
                uint64_t flr = g_ld64(fp + 8ull);
                uint32_t ffn = dispatch_enclosing_fn((uint32_t)flr);
                if (ffn && ffn != prev_fn) {
                    cprof_add(ffn, 2);
                    prev_fn = ffn;
                }
                if (nfp <= fp || nfp - fp > 0x100000ull) break;
                fp = nfp;
            }
        }
        uint32_t wk_act = 0;
        for (KThread *t = g_threads; t; t = t->anext) {
            if (t == mt || !t->started || t->finished) continue;
            if (t->wait_kind == WAIT_NONE && !t->in_sync_wait && !t->sleeping) {
                wk_act++;
                uint32_t wfn = dispatch_enclosing_fn((uint32_t)t->cpu.x[30]);
                cprof_add(wfn, 3);
            }
        }
        s_cprof_wk_sum += wk_act;
    }
    __atomic_store_n(&s_cprof_exited, 1u, __ATOMIC_RELEASE);
}

static void cprof_dump_top(const char *tag, int kind, int limit, uint32_t denom) {
    if (!s_cprof_ht || denom == 0u) return;
    uint32_t best_addr[64];
    uint32_t best_cnt[64];
    int n = 0;
    if (limit > 64) limit = 64;
    for (uint32_t i = 0; i < CPROF_HT_CAP; i++) {
        uint32_t a = s_cprof_ht[i].addr;
        if (!a) continue;
        uint32_t cnt = (kind == 0) ? s_cprof_ht[i].self_hits
                     : (kind == 1) ? s_cprof_ht[i].pc_hits
                     : (kind == 2) ? s_cprof_ht[i].incl_hits
                     : (kind == 3) ? s_cprof_ht[i].wk_hits
                                   : s_cprof_ht[i].wait_hits;
        if (cnt == 0u) continue;
        int pos = n;
        while (pos > 0 && best_cnt[pos - 1] < cnt) {
            if (pos < limit) {
                best_addr[pos] = best_addr[pos - 1];
                best_cnt[pos]  = best_cnt[pos - 1];
            }
            pos--;
        }
        if (pos < limit) {
            best_addr[pos] = a;
            best_cnt[pos]  = cnt;
            if (n < limit) n++;
        }
    }
    if (n == 0) return;
    char line[512];
    int off = snprintf(line, sizeof(line), "[cpuprof/%s]", tag);
    int chunk = 0;
    for (int i = 0; i < n; i++) {
        const char *hn = hle_name_at((uint64_t)best_addr[i]);
        uint64_t soff = 0;
        const char *sn = hn ? hn : loader_symbol_at((uint64_t)best_addr[i], &soff);
        float pct = (100.0f * (float)best_cnt[i]) / (float)denom;
        if (off >= (int)sizeof(line) - 64) {
            LOG("%s\n", line);
            chunk++;
            off = snprintf(line, sizeof(line), "[cpuprof/%s+%d]", tag, chunk);
        }
        if (sn && (!hn ? (soff == 0) : true)) {
            off += snprintf(line + off, sizeof(line) - (size_t)off, " %s:%.1f%%", sn, pct);
        } else {
            off += snprintf(line + off, sizeof(line) - (size_t)off, " 0x%08x:%.1f%%", best_addr[i], pct);
        }
    }
    LOG("%s\n", line);
}

#ifndef ACNH_CPUPROF
#define ACNH_CPUPROF 0
#endif

static bool cprof_enabled(void) {
#if ACNH_CPUPROF
    return true;
#else
    // Called by the GX2 owner only. Latch once: normal runs never allocate a
    // profiler table/thread or poll the SD card again after this first check.
    static int enabled = -1;
    if (enabled < 0) {
        enabled = 0;
        int fd = open("/vol/external01/acnh_prof.txt", O_RDONLY);
        if (fd >= 0) {
            unsigned char marker = 0;
            if (read(fd, &marker, 1u) == 1 && marker != 0 && marker != '0')
                enabled = 1;
            close(fd);
        }
        if (enabled) LOG("[cpuprof] enabled by acnh_prof.txt (restart to disable)\n");
    }
    return enabled != 0;
#endif
}

void kernel_prof_on_frame(uint64_t frame_count) {
    if (!cprof_enabled()) return;
    if (!s_cprof_ht) {
        s_cprof_ht = (CProfSlot *)calloc(CPROF_HT_CAP, sizeof(CProfSlot));
        if (s_cprof_ht && !s_cprof_thr) {
            __atomic_store_n(&s_cprof_exited, 0u, __ATOMIC_RELEASE);
            s_cprof_thr = wiiu_thread_create("AcnhProfSampler", cprof_sampler_main, NULL, 32768u, 14, WIIU_CORE_IO);
        }
    }
    (void)s_rt_prof_prev;
    s_rt_prof_prev_frame = frame_count;

    uint32_t tot = s_cprof_total;
    if (tot >= 40u) {
        uint32_t cpu = s_cprof_cpu, wt = s_cprof_wait, rpc = s_cprof_rpc, wk = s_cprof_wk_sum;
        LOG("[cpuprof] f=%llu samp=%u (cpu=%u[%.0f%%] wait=%u[%.0f%%:m=%u,cv=%u,arb=%u,sy=%u,sl=%u] rpc=%u[%.0f%%] wk_avg=%.2f)\n",
            (unsigned long long)frame_count, tot,
            cpu, 100.0f * (float)cpu / (float)tot,
            wt,  100.0f * (float)wt  / (float)tot,
            s_cprof_wkind[0], s_cprof_wkind[1], s_cprof_wkind[2], s_cprof_wkind[3], s_cprof_wkind[4],
            rpc, 100.0f * (float)rpc / (float)tot,
            (float)wk / (float)tot);
        cprof_dump_top("self", 0, 64, cpu ? cpu : 1u);
        cprof_dump_top("pc",   1, 32, cpu ? cpu : 1u);
        cprof_dump_top("incl", 2, 24, cpu ? cpu : 1u);
        if (wt > 10u) cprof_dump_top("wait", 4, 10, wt);
        if (wk > 10u) cprof_dump_top("wk", 3, 8, wk);
        s_cprof_reset = 1;
    }
}

void kernel_signal_stop_threads(void) {
    __atomic_store_n(&g_rt_unwind, 1, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    if (g_klock) {
        bool locked = false;
        for (int attempt = 0; attempt < 5; attempt++) {
            locked = wiiu_mutex_trylock(g_klock);
            if (locked) break;
            wiiu_thread_yield();
        }
        if (locked) {
            for (KThread *t = g_threads; t; t = t->anext) {
                if (t->started && !t->finished) {
                    wake_thread(t);
                    if (t->sched_cond) wiiu_cond_signal(t->sched_cond);
                }
            }
            for (uint32_t b = 0; b < WAITLIST_BUCKETS; b++) {
                for (KThread *t = g_waitlist_ht[b]; t; t = t->wnext) {
                    wake_thread(t);
                }
            }
            for (KThread *t = g_syncwaiters; t; t = t->snext) {
                wake_thread(t);
            }
            if (g_nothread_cond) wiiu_cond_broadcast(g_nothread_cond);
            wiiu_mutex_unlock(g_klock);
        } else {
            // Never deadlock exit if a guest thread died/stalled holding g_klock.
            if (g_nothread_cond) wiiu_cond_broadcast(g_nothread_cond);
            int guard = 0;
            for (KThread *t = g_threads; t && guard < 256; t = t->anext, guard++) {
                if (t->started && !t->finished) {
                    wake_thread(t);
                    if (t->sched_cond) wiiu_cond_signal(t->sched_cond);
                }
            }
        }
    }

    if (g_arb_lock) {
        bool locked = false;
        for (int attempt = 0; attempt < 5; attempt++) {
            locked = wiiu_mutex_trylock(g_arb_lock);
            if (locked) break;
            wiiu_thread_yield();
        }
        if (locked) {
            for (uint32_t b = 0; b < WAITLIST_BUCKETS; b++) {
                for (KThread *t = g_arb_waitlist_ht[b]; t; t = t->wnext) {
                    wake_thread(t);
                }
            }
            if (g_arb_nothread_cond) wiiu_cond_broadcast(g_arb_nothread_cond);
            wiiu_mutex_unlock(g_arb_lock);
        } else {
            if (g_arb_nothread_cond) wiiu_cond_broadcast(g_arb_nothread_cond);
        }
    }

    if (s_cxa_guard_mtx && s_cxa_guard_cv) {
        bool locked = wiiu_mutex_trylock(s_cxa_guard_mtx);
        wiiu_cond_broadcast(s_cxa_guard_cv);
        if (locked) wiiu_mutex_unlock(s_cxa_guard_mtx);
    }

#ifndef __WIIU__
    for (int i = 0; i < 4; i++) {
        if (g_cs[i].m && wiiu_mutex_trylock(g_cs[i].m)) {
            for (int w = 0; w < g_cs[i].nw; w++) {
                KThread *wt = g_cs[i].waiters[w];
                if (wt && wt->sched_cond) wiiu_cond_signal(wt->sched_cond);
            }
            wiiu_mutex_unlock(g_cs[i].m);
        }
    }
#endif
}

static void kernel_thread_name_safe(const KThread *t, char *out, size_t out_sz);

static bool klock_trylock_bounded(int max_attempts) {
    if (!g_klock) return false;
    for (int attempt = 0; attempt < max_attempts; attempt++) {
        if (wiiu_mutex_trylock(g_klock)) return true;
        wiiu_thread_yield();
    }
    return false;
}

void kernel_stop_threads_bounded(uint64_t timeout_ns) {
    kernel_signal_stop_threads();
    if (!g_klock) return;

    WiiuThread *to_join[128];
    uint64_t deadline = wiiu_time_ns() + timeout_ns;
    uint32_t slice    = 0u;
    for (;;) {
        int remaining = 0;
        if (s_cprof_thr) {
            if (__atomic_load_n(&s_cprof_exited, __ATOMIC_ACQUIRE) != 0u) {
                WiiuThread *ph = s_cprof_thr;
                s_cprof_thr = NULL;
                wiiu_thread_join(ph);
            } else {
                remaining++;
            }
        }
        int njoin = 0;
        if (klock_trylock_bounded(8)) {
            int guard = 0;
            for (KThread *t = g_threads; t && guard < 256; t = t->anext, guard++) {
                if (!t->started || !t->host) continue;
                if (__atomic_load_n(&kthread_ex(t)->exited, __ATOMIC_ACQUIRE) != 0u &&
                    kthread_ex(t)->host_pin_cnt == 0u) {
                    if (njoin < 128) {
                        to_join[njoin++] = t->host;
                        t->host = NULL;
                    } else {
                        remaining++;
                    }
                } else {
                    remaining++;
                }
            }
            wiiu_mutex_unlock(g_klock);
        } else {
            remaining++;
        }
        for (int i = 0; i < njoin; i++) {
            wiiu_thread_join(to_join[i]);
        }
        if (remaining == 0) break;
        uint64_t now = wiiu_time_ns();
        if (now >= deadline) break;
        if ((slice++ & 1u) == 0u) {
            kernel_signal_stop_threads();
        }
        uint64_t rem_ns = deadline - now;
        wiiu_sleep_ns(rem_ns < 2000000ull ? rem_ns : 2000000ull);
    }

    if (s_cprof_thr) {
        if (__atomic_load_n(&s_cprof_exited, __ATOMIC_ACQUIRE) != 0u) {
            WiiuThread *ph = s_cprof_thr;
            s_cprof_thr = NULL;
            wiiu_thread_join(ph);
        } else {
            LOG("[kernel] bounded exit: skipping blocking join on live AcnhProfSampler\n");
            s_cprof_thr = NULL;
        }
    }
    int nfinal = 0;
    if (klock_trylock_bounded(16)) {
        int guard = 0;
        for (KThread *t = g_threads; t && guard < 256; t = t->anext, guard++) {
            if (!t->started || !t->host) continue;
            if (__atomic_load_n(&kthread_ex(t)->exited, __ATOMIC_ACQUIRE) != 0u &&
                kthread_ex(t)->host_pin_cnt == 0u && nfinal < 128) {
                to_join[nfinal++] = t->host;
                t->host = NULL;
            } else {
                char tname[28];
                kernel_thread_name_safe(t, tname, sizeof(tname));
                acnh_anomaly_report(FDR_KERN_JOIN_TIMEOUT, FDR_SEV_ERROR, ANOM_KERN_JOIN_TIMEOUT,
                                    (uint32_t)t->cpu.pc, t->handle, t->id, false);
                LOG("[kernel] bounded exit: skipping blocking join on live thread "
                    "name='%s' id=%llu h=0x%x main=%d pc=0x%llx lr=0x%llx wait=%d addr=0x%llx\n",
                    tname, (unsigned long long)t->id, t->handle, t->is_main ? 1 : 0,
                    (unsigned long long)t->cpu.pc, (unsigned long long)t->cpu.x[30],
                    (int)t->wait_kind, (unsigned long long)t->wait_addr);
                if (kthread_ex(t)->host_pin_cnt == 0u) {
                    t->host = NULL;
                }
            }
        }
        wiiu_mutex_unlock(g_klock);
        for (int i = 0; i < nfinal; i++) {
            wiiu_thread_join(to_join[i]);
        }
    } else {
        LOG("[kernel] bounded exit: g_klock held past timeout; skipping thread joins\n");
    }
}

void kernel_stop_threads(void) {
#ifdef __WIIU__
    kernel_stop_threads_bounded(400000000ull);
#else
    if (!g_klock) return;
    kernel_signal_stop_threads();
    for (int tries = 0; tries < 250; tries++) {
        int live = 0;
        wiiu_mutex_lock(g_klock);
        for (KThread *t = g_threads; t; t = t->anext) {
            if (t->started && !t->finished) {
                live++;
                wake_thread(t);
                if (t->sched_cond) wiiu_cond_signal(t->sched_cond);
            }
        }
        for (uint32_t b = 0; b < WAITLIST_BUCKETS; b++) {
            for (KThread *t = g_waitlist_ht[b]; t; t = t->wnext) {
                wake_thread(t);
            }
        }
        for (KThread *t = g_syncwaiters; t; t = t->snext) {
            wake_thread(t);
        }
        wiiu_cond_broadcast(g_nothread_cond);
        wiiu_mutex_unlock(g_klock);
        if (g_arb_lock) {
            wiiu_mutex_lock(g_arb_lock);
            for (uint32_t b = 0; b < WAITLIST_BUCKETS; b++) {
                for (KThread *t = g_arb_waitlist_ht[b]; t; t = t->wnext) {
                    wake_thread(t);
                }
            }
            if (g_arb_nothread_cond) wiiu_cond_broadcast(g_arb_nothread_cond);
            wiiu_mutex_unlock(g_arb_lock);
        }
        if (s_cxa_guard_mtx && s_cxa_guard_cv) {
            wiiu_mutex_lock(s_cxa_guard_mtx);
            wiiu_cond_broadcast(s_cxa_guard_cv);
            wiiu_mutex_unlock(s_cxa_guard_mtx);
        }
        if (live == 0) break;
        wiiu_sleep_ns(4000000ull);
    }
    if (s_cprof_thr) {
        uint64_t prof_deadline = wiiu_time_ns() + 2000000000ull;
        while (__atomic_load_n(&s_cprof_exited, __ATOMIC_ACQUIRE) == 0u &&
               wiiu_time_ns() < prof_deadline) {
            wiiu_sleep_ns(5000000ull);
        }
        if (__atomic_load_n(&s_cprof_exited, __ATOMIC_ACQUIRE) != 0u) {
            wiiu_thread_join(s_cprof_thr);
        } else {
            acnh_anomaly_report(FDR_KERN_JOIN_TIMEOUT, FDR_SEV_ERROR, ANOM_KERN_JOIN_TIMEOUT,
                                0u, 0u, 0ull, false);
            LOG("[kernel] JOIN TIMEOUT (>2000 ms): skipping blocking join on stuck thread AcnhProfSampler\n");
        }
        s_cprof_thr = NULL;
    }

    // Bounded teardown: poll atomic exited flag with 5 ms sleeps up to 2,000 ms total.
    uint64_t join_deadline = wiiu_time_ns() + 2000000000ull;
    for (;;) {
        int remaining = 0;
        for (KThread *t = g_threads; t; t = t->anext) {
            if (!t->started || !t->host) continue;
            if (__atomic_load_n(&kthread_ex(t)->exited, __ATOMIC_ACQUIRE) != 0u) {
                wiiu_thread_join(t->host);
                t->host = NULL;
            } else {
                remaining++;
            }
        }
        if (remaining == 0 || wiiu_time_ns() >= join_deadline) {
            break;
        }
        wiiu_sleep_ns(5000000ull);
    }
    for (KThread *t = g_threads; t; t = t->anext) {
        if (!t->started || !t->host) continue;
        if (__atomic_load_n(&kthread_ex(t)->exited, __ATOMIC_ACQUIRE) != 0u) {
            wiiu_thread_join(t->host);
            t->host = NULL;
        } else {
            acnh_anomaly_report(FDR_KERN_JOIN_TIMEOUT, FDR_SEV_ERROR, ANOM_KERN_JOIN_TIMEOUT,
                                (uint32_t)t->cpu.pc, t->handle, t->id, false);
            LOG("[kernel] JOIN TIMEOUT (>2000 ms): skipping blocking join on stuck thread "
                "id=%llu h=0x%x main=%d pc=0x%llx lr=0x%llx wait=%d addr=0x%llx\n",
                (unsigned long long)t->id, t->handle, t->is_main ? 1 : 0,
                (unsigned long long)t->cpu.pc, (unsigned long long)t->cpu.x[30],
                (int)t->wait_kind, (unsigned long long)t->wait_addr);
            t->host = NULL;
        }
    }
#endif
}

KEvent *kernel_create_event_pair(uint32_t *writable, uint32_t *readable) {
    KObject *ev = (KObject *)wiiu_mem2_alloc(sizeof(KObject), 8);
    if (!ev) FATAL("kernel_create_event_pair: OOM");
    memset(ev, 0, sizeof(*ev));
    ev->type = KOBJ_EVENT;
    *writable = kernel_new_handle(ev);
    *readable = kernel_new_handle(ev);
    return ev;
}

KSharedMem *kernel_create_shared_memory(uint64_t size, void (*on_map)(KSharedMem *), uint32_t *handle) {
    KSharedMem *s = (KSharedMem *)wiiu_mem2_alloc(sizeof(KSharedMem), 16);
    if (!s) FATAL("kernel_create_shared_memory: OOM");
    memset(s, 0, sizeof(*s));
    s->obj.type = KOBJ_SHMEM;
    s->size     = size;
    s->on_map   = on_map;
    *handle     = kernel_new_handle(&s->obj);
    return s;
}

static void kernel_thread_name_safe(const KThread *t, char *out, size_t out_sz) {
    if (!out || out_sz == 0u) return;
    if (!t) {
        snprintf(out, out_sz, "?");
        return;
    }
    if (t->is_main) {
        snprintf(out, out_sz, "AcnhMain");
        return;
    }
    const KThreadEx *tex = kthread_cex(t);
    if (tex->pinned_host_name[0] != '\0') {
        snprintf(out, out_sz, "%s", tex->pinned_host_name);
        return;
    }
    if (g_guest_base != NULL) {
        uint64_t hi    = kernel_arena_hi_safe();
        uint64_t ttype = tex->thread_type_ga ? tex->thread_type_ga : t->nn_ttype_ga;
        if (ttype >= GUEST_LO && hi >= 0x1A8ull && ttype <= hi - 0x1A8ull && (ttype & 7ull) == 0ull) {
            uint64_t name_ga = g_ld64(ttype + 0x1A0ull);
            if (name_ga >= GUEST_LO && name_ga < hi) {
                const char *gname = (const char *)g_cptr(name_ga);
                size_t max_len = (size_t)((hi - name_ga) < (uint64_t)(out_sz - 1u)
                                              ? (hi - name_ga)
                                              : (uint64_t)(out_sz - 1u));
                size_t n = 0u;
                while (n < max_len) {
                    unsigned char ch = (unsigned char)gname[n];
                    if (ch == 0u) break;
                    out[n++] = (ch >= 0x20u && ch < 0x7fu) ? (char)ch : '?';
                }
                if (n > 0u) {
                    out[n] = '\0';
                    return;
                }
            }
        }
    }
    snprintf(out, out_sz, "AcnhThr%llu", (unsigned long long)t->id);
}

static void kernel_dump_one_thread(const char *prefix, KThread *t, uint64_t now, bool with_bt) {
    static const char *const kinds[] = { "-", "mutex", "condvar", "arbiter" };
    char name_buf[28];
    kernel_thread_name_safe(t, name_buf, sizeof(name_buf));
    const char *state_str = t->in_sync_wait ? "WAIT_SYNC"
                          : (t->wait_kind == WAIT_MUTEX)   ? "WAIT_MUTEX"
                          : (t->wait_kind == WAIT_CONDVAR) ? "WAIT_CV"
                          : (t->wait_kind == WAIT_ARBITER) ? "WAIT_ARB"
                          : t->sleeping      ? "SLEEP"
                          : t->sched_waiting ? "SCHED"
                                             : "RUN";
    bool waiting = (t->wait_kind != WAIT_NONE) || t->in_sync_wait;
    uint64_t hi = kernel_arena_hi_safe();
    uint32_t mval = (g_guest_base != NULL && t->wait_kind == WAIT_MUTEX &&
                     t->wait_addr >= GUEST_LO && hi >= 4ull && t->wait_addr <= hi - 4ull)
                  ? g_ld32(t->wait_addr) : 0u;
    bool dead_owner = false;
    uint32_t own_h = 0u;
    if (t->wait_kind == WAIT_MUTEX && mval != 0u) {
        own_h = mval & ~WAITERS_BIT;
        if (own_h != 0u) {
            KObject *own_obj = handle_get(own_h);
            KThread *own_thr = (own_obj && own_obj->type == KOBJ_THREAD) ? (KThread *)own_obj : NULL;
            if (own_thr == NULL || own_thr->finished ||
                __atomic_load_n(&kthread_ex(own_thr)->exited, __ATOMIC_ACQUIRE) != 0u) {
                dead_owner = true;
                acnh_anomaly_report(FDR_KERN_DEAD_LOCK_OWNER, FDR_SEV_ERROR, ANOM_KERN_DEAD_OWNER,
                                    (uint32_t)t->cpu.pc, own_h, t->wait_addr, false);
            }
        }
    }
    char bt_buf[128];
    bt_buf[0] = '\0';
    if (with_bt && g_guest_base != NULL) {
        int pos = 0;
        uint64_t fp = t->cpu.x[29];
        for (int depth = 0; depth < 6; depth++) {
            if (fp < GUEST_LO || hi < 16ull || fp > hi - 16ull || (fp & 7ull) != 0ull) break;
            uint64_t next_fp = g_ld64(fp);
            uint64_t lr_va   = g_ld64(fp + 8ull);
            if (lr_va < 0x01000000ull || lr_va > 0x06600000ull) break;
            int n = snprintf(bt_buf + pos, sizeof(bt_buf) - (size_t)pos, "%s0x%llx",
                             depth == 0 ? " bt=" : ",", (unsigned long long)lr_va);
            if (n <= 0 || pos + n >= (int)sizeof(bt_buf)) break;
            pos += n;
            if (next_fp <= fp || next_fp - fp > 0x40000ull) break;
            fp = next_fp;
        }
    }
    LOG("%s thr %llu name='%s' h=0x%x st=%s prio=%d core=%d sc=%d sw=%d pc=0x%llx lr=0x%llx x0=0x%llx sp=0x%llx wait=%s addr=0x%llx%s (m=0x%x %llu ms)%s%s\n",
        prefix ? prefix : "[thr]",
        (unsigned long long)t->id, name_buf, t->handle, state_str, t->prio, t->core,
        t->sched_core, t->sched_waiting ? 1 : 0,
        (unsigned long long)t->cpu.pc, (unsigned long long)t->cpu.x[30],
        (unsigned long long)t->cpu.x[0], (unsigned long long)t->cpu.sp,
        (unsigned)t->wait_kind < 4 ? kinds[t->wait_kind] : "?",
        (unsigned long long)t->wait_addr,
        t->in_sync_wait ? " [WaitSync]" : "",
        (unsigned)mval,
        (waiting && t->wait_since != 0ull && now >= t->wait_since) ? (unsigned long long)((now - t->wait_since) / 1000000ull) : 0ull,
        dead_owner ? " [DEAD-LOCK-OWNER!]" : "",
        bt_buf);
}

void kernel_dump_threads(const char *prefix) {
    if (!g_klock) return;
    bool locked = wiiu_mutex_trylock(g_klock);
    uint64_t now = wiiu_time_ns();
    // Pass 1: priority threads (AcnhMain h=0x101, low IDs <= 24, running, mutex-blocked, WaitSync, or sched_waiting)
    int guard = 0;
    for (KThread *t = g_threads; t && guard < 256; t = t->anext, guard++) {
        if (!t->started || t->finished) continue;
        bool hi = (t->handle == 0x101u) || (t->id <= 24ull) || (t->wait_kind == WAIT_NONE) ||
                  (t->wait_kind == WAIT_MUTEX) || t->in_sync_wait || t->sched_waiting;
        if (hi) kernel_dump_one_thread(prefix, t, now, true);
    }
    // Pass 2: recently active condvar/arbiter workers (< 60s wait), capped at 32 so ring buffer never drops Pass 1
    int p2_count = 0;
    guard = 0;
    for (KThread *t = g_threads; t && p2_count < 32 && guard < 256; t = t->anext, guard++) {
        if (!t->started || t->finished) continue;
        bool hi = (t->handle == 0x101u) || (t->id <= 24ull) || (t->wait_kind == WAIT_NONE) ||
                  (t->wait_kind == WAIT_MUTEX) || t->in_sync_wait || t->sched_waiting;
        if (hi) continue;
        uint64_t wait_ms = (t->wait_since != 0ull && now >= t->wait_since) ? ((now - t->wait_since) / 1000000ull) : 0ull;
        if (wait_ms < 60000ull) {
            kernel_dump_one_thread(prefix, t, now, false);
            p2_count++;
        }
    }
    if (locked) wiiu_mutex_unlock(g_klock);
}

// ============================================================================
// Native C HLE overrides for hot Horizon SDK TLS & CriticalSection routines
// (eliminates ~11-15% of AcnhMain & worker CPU + ~54K ldx32/stx32 calls/frame;
//  uses c->mem + cached KThread nn_tag_le/nn_ttype_le for zero-bswap, zero-frame leaf fast paths!)
// ============================================================================
#define K_ONE_LE (ACNH_HOST_BE ? 0x01000000u : 1u)

static inline void kthread_ensure_nn_cache(KThread *kt, Cpu *c, uint64_t *out_ttype, uint32_t *out_tag) {
    uint8_t *mem   = c->mem;
    uint64_t ttype = le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    uint32_t tag   = le_ld32(mem + (uint32_t)ttype + 0x1B0u);
    if (kt && ttype >= GUEST_LO && ttype < GUEST_HI && tag != 0u && tag != 0xFFFFFFFFu) {
        kt->nn_ttype_ga = ttype;
        kt->nn_ttype_le = ACNH_HOST_BE ? __builtin_bswap32((uint32_t)ttype) : (uint32_t)ttype;
        kt->nn_tag_le   = ACNH_HOST_BE ? __builtin_bswap32(tag) : tag;
    }
    *out_ttype = ttype;
    *out_tag   = tag;
}

ACNH_HOT void hle_nn_os_get_tls_value(Cpu *c) {
    uint8_t *mem   = c->mem;
    KThread *kt    = (KThread *)c->thread;
    uint32_t ttype = (kt && kt->nn_ttype_ga) ? (uint32_t)kt->nn_ttype_ga
                                             : (uint32_t)le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    c->x[0] = le_ld64(mem + ttype + 0x80u + ((uint32_t)c->x[0] << 3));
}

ACNH_HOT void hle_nn_os_set_tls_value(Cpu *c) {
    uint8_t *mem   = c->mem;
    KThread *kt    = (KThread *)c->thread;
    uint32_t ttype = (kt && kt->nn_ttype_ga) ? (uint32_t)kt->nn_ttype_ga
                                             : (uint32_t)le_ld64(mem + (uint32_t)c->tpidrro + 0x1F8u);
    le_st64(mem + ttype + 0x80u + ((uint32_t)c->x[0] << 3), c->x[1]);
}

__attribute__((noinline))
static void cs_enter_slow(uint8_t *mem, uint32_t cs_ga32, uint32_t tag, uint32_t v) {
    uint64_t cs_ga = (uint64_t)cs_ga32;
    uint8_t *rawp  = mem + cs_ga32;
#ifdef __WIIU__
    // Wave I: Core 1 bounded ~12 us (750 TB ticks @ 62.15625 MHz) read-only spin-before-sleep.
    // ZERO lwarx/stwcx. inside spin (plain lwbrx + isync only) so we never disturb the owner's
    // release CAS on Core 0/2; retries CAS once when unlocked (0) and breaks immediately if a
    // waiter queues (WAITERS_BIT) or 750 TB ticks elapse.
    if (v != 0u && !(v & WAITERS_BIT) &&
        ((uintptr_t)rawp & 3u) == 0u &&
        wiiu_current_core() == WIIU_CORE_MAIN) {
        uint32_t t0;
        __asm__ __volatile__("mftb %0" : "=r"(t0));
        for (;;) {
            uint32_t cur;
            __asm__ __volatile__(
                "lwbrx %0, 0, %1\n\t"
                "isync"
                : "=r"(cur)
                : "r"(rawp), "m"(*(const volatile uint32_t *)rawp)
                : "memory"
            );
            if ((cur & ~WAITERS_BIT) == 0u) {
                v = 0u;
                if (g_atomic_cas32_acq_ptr(rawp, cs_ga, &v, tag)) return;
                break;
            }
            v = cur;
            if (cur & WAITERS_BIT) break;
            uint32_t now;
            __asm__ __volatile__("mftb %0" : "=r"(now));
            if ((uint32_t)(now - t0) >= 750u) break;
        }
    }
#endif
    for (;;) {
        while (v != 0u && !(v & WAITERS_BIT)) {
            if (g_atomic_cas32_acqrel_ptr(rawp, cs_ga, &v, v | WAITERS_BIT)) {
                v |= WAITERS_BIT;
                break;
            }
        }
        if (v == 0u) {
            if (g_atomic_cas32_acq_ptr(rawp, cs_ga, &v, tag)) return;
            continue;
        }
        (void)svc_arbitrate_lock(v & ~WAITERS_BIT, cs_ga, tag);
        if (__builtin_expect(__atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0, 0)) {
            rt_unwind_point();
            return;
        }
        v = g_atomic_ld32_ptr(rawp, cs_ga);
        if ((v & ~WAITERS_BIT) == tag) return;
    }
}

__attribute__((noinline))
static void cs_leave_slow(uint32_t cs_ga32, uint32_t v) {
    if (v & WAITERS_BIT) {
        (void)svc_arbitrate_unlock((uint64_t)cs_ga32);
    }
}

__attribute__((noinline))
static void sead_cs_unlock_wake(uint32_t cs_ga32, uint32_t got_le) {
    uint32_t v = ACNH_HOST_BE ? __builtin_bswap32(got_le) : got_le;
    if (v & WAITERS_BIT) {
        (void)svc_arbitrate_unlock((uint64_t)cs_ga32);
    }
}

static inline void cs_enter_mem(uint8_t *mem, uint32_t cs_ga32, uint32_t tag) {
    uint8_t *rawp = mem + cs_ga32;
    uint32_t v = 0u;
    if (__builtin_expect(g_atomic_cas32_acq_ptr(rawp, (uint64_t)cs_ga32, &v, tag), 1)) {
        return;
    }
    cs_enter_slow(mem, cs_ga32, tag, v);
}

static inline uint64_t cs_try_enter_mem(uint8_t *mem, uint32_t cs_ga32, uint32_t tag) {
    uint8_t *rawp = mem + cs_ga32;
    uint32_t v = 0u;
    return g_atomic_cas32_acq_ptr(rawp, (uint64_t)cs_ga32, &v, tag) ? 1ull : 0ull;
}

static inline void cs_leave_mem(uint8_t *mem, uint32_t cs_ga32, uint32_t tag) {
    uint8_t *rawp = mem + cs_ga32;
    uint32_t v = tag;
    if (__builtin_expect(g_atomic_cas32_rel_ptr(rawp, (uint64_t)cs_ga32, &v, 0u), 1)) {
        return;
    }
    cs_leave_slow(cs_ga32, v);
}

__attribute__((noinline))
static void cs_enter_slow_c(Cpu *c, uint32_t cs_ga32) {
    uint64_t ttype;
    uint32_t tag;
    kthread_ensure_nn_cache((KThread *)c->thread, c, &ttype, &tag);
    cs_enter_mem(c->mem, cs_ga32, tag);
}

__attribute__((noinline))
static void cs_leave_slow_c(Cpu *c, uint32_t cs_ga32) {
    uint64_t ttype;
    uint32_t tag;
    kthread_ensure_nn_cache((KThread *)c->thread, c, &ttype, &tag);
    cs_leave_mem(c->mem, cs_ga32, tag);
}

ACNH_HOT void hle_nn_os_cs_enter(Cpu *c) {
    uint32_t cs_ga = (uint32_t)c->x[0];
#ifdef __WIIU__
    KThread *kt     = (KThread *)c->thread;
    uint32_t tag_le = kt ? kt->nn_tag_le : 0u;
    uint8_t *rawp   = c->mem + cs_ga;
    if (__builtin_expect(tag_le != 0u && (((uintptr_t)rawp & 3u) == 0u), 1)) {
        if (__builtin_expect(k_ppc_cas32_raw_zero_to_acq((volatile uint32_t *)rawp, tag_le) == 0u, 1)) {
            return;
        }
    }
#endif
    TAIL_CALL(cs_enter_slow_c(c, cs_ga));
}

void hle_nn_os_cs_try_enter(Cpu *c) {
    uint8_t *mem   = c->mem;
    uint32_t cs_ga = (uint32_t)c->x[0];
#ifdef __WIIU__
    uint8_t *rawp  = mem + cs_ga;
    KThread *kt     = (KThread *)c->thread;
    uint32_t tag_le = kt ? kt->nn_tag_le : 0u;
    if (__builtin_expect(tag_le != 0u && (((uintptr_t)rawp & 3u) == 0u), 1)) {
        c->x[0] = (k_ppc_cas32_raw_zero_to_acq((volatile uint32_t *)rawp, tag_le) == 0u) ? 1ull : 0ull;
        return;
    }
#endif
    uint64_t ttype;
    uint32_t tag;
    kthread_ensure_nn_cache((KThread *)c->thread, c, &ttype, &tag);
    c->x[0] = cs_try_enter_mem(mem, cs_ga, tag);
}

ACNH_HOT void hle_nn_os_cs_leave(Cpu *c) {
    uint32_t cs_ga = (uint32_t)c->x[0];
#ifdef __WIIU__
    KThread *kt     = (KThread *)c->thread;
    uint32_t tag_le = kt ? kt->nn_tag_le : 0u;
    uint8_t *rawp   = c->mem + cs_ga;
    if (__builtin_expect(tag_le != 0u && (((uintptr_t)rawp & 3u) == 0u), 1)) {
        uint32_t got_le = k_ppc_cas32_raw_to_zero_rel((volatile uint32_t *)rawp, tag_le);
        if (__builtin_expect(got_le == tag_le, 1)) {
            return;
        }
        TAIL_CALL(sead_cs_unlock_wake(cs_ga, got_le));
    }
#endif
    TAIL_CALL(cs_leave_slow_c(c, cs_ga));
}

// Native C HLE: nn::os::GetCurrentCoreNumber (0x050cd3f0 / 0x050ced60 / 0x050d4780)
void hle_nn_os_get_current_core_number(Cpu *c) {
    c->x[0] = (uint64_t)kernel_current_switch_core();
}

// Native C HLE: nn::os::LockMutex / TryLockMutex / UnlockMutex
// Exact MutexType layout verified from sdk 0x050cc4c0 / 0x050cc510 / 0x050cc5a0:
//   +0x01 (u8):  isRecursive
//   +0x08 (u32): lockLevel
//   +0x10 (u64): owner (ThreadType* from TPIDRRO_EL0 + 0x1F8)
//   +0x18 (u32): InternalCriticalSectionImplByHorizon futex word
__attribute__((noinline))
static void sead_cs_lock_slow(Cpu *c, uint32_t m_ga32) {
    uint8_t *mem = c->mem;
    uint8_t *mp  = mem + m_ga32;
    uint64_t ttype;
    uint32_t tag;
    kthread_ensure_nn_cache((KThread *)c->thread, c, &ttype, &tag);
    if (__builtin_expect(mp[0x01u] == 0u || le_ld64(mp + 0x10u) != ttype, 1)) {
        uint32_t cs_ga = m_ga32 + 0x18u;
        uint32_t v     = 0u;
        if (__builtin_expect(!g_atomic_cas32_acq_ptr(mp + 0x18u, (uint64_t)cs_ga, &v, tag), 0)) {
            cs_enter_slow(mem, cs_ga, tag, v);
        }
    }
    uint32_t lvl = le_ld32(mp + 0x08u);
    le_st32(mp + 0x08u, lvl + 1u);
    le_st64(mp + 0x10u, ttype);
}

__attribute__((noinline))
static void sead_cs_unlock_slow(Cpu *c, uint32_t m_ga32) {
    uint8_t *mem = c->mem;
    uint8_t *mp  = mem + m_ga32;
    uint64_t ttype;
    uint32_t tag;
    kthread_ensure_nn_cache((KThread *)c->thread, c, &ttype, &tag);
    uint32_t lvl = le_ld32(mp + 0x08u) - 1u;
    le_st32(mp + 0x08u, lvl);
    if (__builtin_expect(lvl == 0u, 1)) {
        le_st64(mp + 0x10u, 0ull);
        uint32_t cs_ga = m_ga32 + 0x18u;
        uint32_t v     = tag;
        if (__builtin_expect(g_atomic_cas32_rel_ptr(mp + 0x18u, (uint64_t)cs_ga, &v, 0u), 1)) {
            return;
        }
        cs_leave_slow(cs_ga, v);
    }
}

static inline void lock_mutex_fast(Cpu *c, uint32_t m_ga32) {
#ifdef __WIIU__
    KThread *kt     = (KThread *)c->thread;
    uint32_t tag_le = kt ? kt->nn_tag_le : 0u;
    uint8_t *mp     = c->mem + m_ga32;
    if (__builtin_expect(tag_le != 0u && (((uintptr_t)mp & 3u) == 0u), 1)) {
        uint32_t ttype_le = kt->nn_ttype_le;
        uint32_t owner_lo = *(const acnh_u32u *)(mp + 0x10u);
        if (__builtin_expect(owner_lo != ttype_le, 1)) {
            uint32_t got_le = k_ppc_cas32_raw_zero_to_acq((volatile uint32_t *)(mp + 0x18u), tag_le);
            if (__builtin_expect(got_le == 0u, 1)) {
                *(acnh_u32u *)(mp + 0x08u) = K_ONE_LE;
                *(acnh_u32u *)(mp + 0x10u) = ttype_le;
                *(acnh_u32u *)(mp + 0x14u) = 0u;
                return;
            }
            TAIL_CALL(sead_cs_lock_slow(c, m_ga32));
        }
        if (__builtin_expect(mp[0x01u] != 0u && *(const acnh_u32u *)(mp + 0x14u) == 0u, 1)) {
            le_st32(mp + 0x08u, le_ld32(mp + 0x08u) + 1u);
            return;
        }
    }
#endif
    TAIL_CALL(sead_cs_lock_slow(c, m_ga32));
}

static inline void unlock_mutex_fast(Cpu *c, uint32_t m_ga32) {
#ifdef __WIIU__
    KThread *kt     = (KThread *)c->thread;
    uint32_t tag_le = kt ? kt->nn_tag_le : 0u;
    uint8_t *mp     = c->mem + m_ga32;
    if (__builtin_expect(tag_le != 0u && (((uintptr_t)mp & 3u) == 0u), 1)) {
        uint32_t lvl_le = *(const acnh_u32u *)(mp + 0x08u);
        if (__builtin_expect(lvl_le == K_ONE_LE, 1)) {
            *(acnh_u32u *)(mp + 0x08u) = 0u;
            *(acnh_u32u *)(mp + 0x10u) = 0u;
            *(acnh_u32u *)(mp + 0x14u) = 0u;
            uint32_t got_le = k_ppc_cas32_raw_to_zero_rel((volatile uint32_t *)(mp + 0x18u), tag_le);
            if (__builtin_expect(got_le == tag_le, 1)) {
                return;
            }
            TAIL_CALL(sead_cs_unlock_wake(m_ga32 + 0x18u, got_le));
        }
    }
#endif
    TAIL_CALL(sead_cs_unlock_slow(c, m_ga32));
}

ACNH_HOT void hle_nn_os_lock_mutex(Cpu *c) {
    lock_mutex_fast(c, (uint32_t)c->x[0]);
}

void hle_nn_os_try_lock_mutex(Cpu *c) {
    uint8_t *mem    = c->mem;
    uint64_t m_ga   = c->x[0];
    uint8_t *mp     = mem + (uint32_t)m_ga;
    uint64_t ttype;
    uint32_t tag;
    kthread_ensure_nn_cache((KThread *)c->thread, c, &ttype, &tag);
    if (mp[0x01u] == 0u || le_ld64(mp + 0x10u) != ttype) {
        if (!cs_try_enter_mem(mem, (uint32_t)m_ga + 0x18u, tag)) {
            c->x[0] = 0ull;
            return;
        }
    }
    uint32_t lvl = le_ld32(mp + 0x08u);
    le_st64(mp + 0x10u, ttype);
    le_st32(mp + 0x08u, lvl + 1u);
    c->x[0] = 1ull;
}

ACNH_HOT void hle_nn_os_unlock_mutex(Cpu *c) {
    unlock_mutex_fast(c, (uint32_t)c->x[0]);
}

// Native C HLE: sead::CriticalSection::lock (0x029a25a0) / tryLock (0x029a25b0) / unlock (0x029a25c0)
// Verified from main disassembly: each simply adds 0x20 to x0 and tail-calls nn::os::{Lock,TryLock,Unlock}Mutex.
ACNH_HOT void hle_sead_cs_lock(Cpu *c) {
    uint64_t m_ga = c->x[0] + 0x20ull;
    c->x[0] = m_ga;
    lock_mutex_fast(c, (uint32_t)m_ga);
}

void hle_sead_cs_try_lock(Cpu *c) {
    c->x[0] += 0x20ull;
    hle_nn_os_try_lock_mutex(c);
}

ACNH_HOT void hle_sead_cs_unlock(Cpu *c) {
    uint64_t m_ga = c->x[0] + 0x20ull;
    c->x[0] = m_ga;
    unlock_mutex_fast(c, (uint32_t)m_ga);
}

// Native C HLE: __cxa_guard_acquire (0x054c5f30) / __cxa_guard_release (0x054c5fe8) / __cxa_guard_abort (0x054c6068)
// Verified from sdk disassembly: byte 0 = initialized (1), byte 1 = init-in-progress (0x100).
// Dedicated native mutex+condvar replaces global libc++ shim mutex+condvar + 4-hop PLT dispatch.
__attribute__((noinline))
static void hle_cxa_guard_acquire_slow(Cpu *c, uint32_t guard_ga32) {
    uint8_t *gp = c->mem + guard_ga32;
    ensure_klock();
    wiiu_mutex_lock(s_cxa_guard_mtx);
    while ((le_ld64(gp) & 0xFF00ull) != 0ull) {
        if (__builtin_expect(__atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0, 0)) {
            wiiu_mutex_unlock(s_cxa_guard_mtx);
            rt_unwind_point();
            c->x[0] = 0ull;
            return;
        }
        wiiu_cond_wait(s_cxa_guard_cv, s_cxa_guard_mtx);
    }
    if (le_ld8(gp) != 0u) {
        wiiu_mutex_unlock(s_cxa_guard_mtx);
        c->x[0] = 0ull;
        return;
    }
    le_st64(gp, 0x100ull);
    wiiu_mutex_unlock(s_cxa_guard_mtx);
    c->x[0] = 1ull;
}

void hle_cxa_guard_acquire(Cpu *c) {
    uint32_t guard_ga32 = (uint32_t)c->x[0];
    if (__builtin_expect(le_ld8(c->mem + guard_ga32) != 0u, 1)) {
#ifdef __WIIU__
        __asm__ volatile("lwsync" ::: "memory");
#else
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
        c->x[0] = 0ull;
        return;
    }
    hle_cxa_guard_acquire_slow(c, guard_ga32);
}

void hle_cxa_guard_release(Cpu *c) {
    uint8_t *gp = c->mem + (uint32_t)c->x[0];
    ensure_klock();
    wiiu_mutex_lock(s_cxa_guard_mtx);
#ifdef __WIIU__
    __asm__ volatile("lwsync" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
    le_st64(gp, 1ull);
    wiiu_cond_broadcast(s_cxa_guard_cv);
    wiiu_mutex_unlock(s_cxa_guard_mtx);
}

void hle_cxa_guard_abort(Cpu *c) {
    uint8_t *gp = c->mem + (uint32_t)c->x[0];
    ensure_klock();
    wiiu_mutex_lock(s_cxa_guard_mtx);
    le_st64(gp, 0ull);
    wiiu_cond_broadcast(s_cxa_guard_cv);
    wiiu_mutex_unlock(s_cxa_guard_mtx);
}
