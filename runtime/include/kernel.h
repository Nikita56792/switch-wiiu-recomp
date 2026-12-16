// Horizon kernel object types & synchronization API shared by kernel.c, dispatch.c, and IPC/service layer.
// Portable across Wii U Cafe OS / WUT (PPC32 Big-Endian) and POSIX hosts.
#pragma once
#include <setjmp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "rt.h"
#include "wiiu_platform.h"

typedef enum {
    KOBJ_THREAD = 1,
    KOBJ_EVENT,
    KOBJ_SESSION,
    KOBJ_SHMEM,
    KOBJ_TMEM,
} KType;

typedef enum {
    WAIT_NONE = 0,
    WAIT_MUTEX,
    WAIT_CONDVAR,
    WAIT_ARBITER,
} WaitKind;

typedef struct KObject {
    KType type;
    int   refs;
    bool  signaled;
} KObject;

typedef KObject KEvent;

// Per-thread indirect-call 2-way set-associative cache (owned by dispatch.c / KThread).
// 1024 sets x 2 ways = 2048 entries = 16 KiB (main) / 256 sets x 2 ways = 512 entries = 4 KiB (workers).
// Both ways of a set ({dc[h], dc[h + 1]}) occupy 16 contiguous bytes in the exact same 32-byte L1D line,
// halving L1D footprint vs 32 KiB direct-mapped while eliminating 2-way conflict thrashing.
#define DISPATCH_CACHE_WAYS        2u
#define DISPATCH_CACHE_SIZE        2048u
#define DISPATCH_CACHE_MASK        (DISPATCH_CACHE_SIZE - 1u)
#define DISPATCH_CACHE_WORKER_SIZE 512u
#define DISPATCH_CACHE_WORKER_MASK (DISPATCH_CACHE_WORKER_SIZE - 1u)

// Returns the EVEN base index `h` of the 2-way set {dc[h], dc[h + 1]} (h & 1 == 0 always).
// Mixes bits [3:2] into upper set bits so 16-byte aligned AArch64 functions use 100% of sets
// while 4/8/12-byte aligned targets hash cleanly without collisions.
static inline uint32_t dcache_hash(uint32_t a32, uint32_t mask) {
    return ((((a32 >> 4) << 1) ^ ((a32 & 0xCu) << 6)) & mask);
}

typedef struct DispatchCacheEntry {
    uint32_t addr;
    GuestFn  fn;
} DispatchCacheEntry;

struct KThread {
    KObject     obj;             // MUST be FIRST field (offset 0) so (KThread *)KObject* casts are valid!
    DispatchCacheEntry *dcache;  // per-thread indirect-call direct-mapped cache
    uint32_t    dcache_mask;     // DISPATCH_CACHE_MASK (main) or DISPATCH_CACHE_WORKER_MASK (workers)
    Cpu         cpu;
    WiiuThread *host;
    uint64_t    entry, tlr, id;
    uint32_t    handle;
    int         prio, core;      // core: ideal Switch core (0..2)
    int         boost_prio;      // active effective Switch prio (for Priority Inheritance)
    uint64_t    affinity;        // Switch core affinity mask
    bool        cancel, in_sync_wait;
    volatile bool sleeping;
    bool        is_main;
    // wait state (protected by g_klock)
    WaitKind    wait_kind;
    uint64_t    wait_addr, wait_mutex;
    uint32_t    wait_tag, wait_result;
    KThread    *wnext;
    KThread    *snext;           // in WaitSynchronization (g_syncwaiters)
    WiiuCond   *cond;            // private condition variable for direct wakes
    WiiuCond   *sched_cond;      // private condition variable for per-core scheduler
    // unwind / exit point
    jmp_buf     unwind;
    bool        started, finished;
    KThread    *anext;           // all threads list (g_klock)
    // diagnostics
    uint64_t    wait_since;
    uint64_t    sync_handles;
    int32_t     sync_count;
    // per-core cooperative/priority scheduling
    volatile uint32_t block_seq;
    KThread    *start_after;
    uint32_t    start_seq;
    int         sched_core;
    uint64_t    sched_ticket;
    volatile bool sched_preempt;
    bool        sched_resched, sched_waiting;
    // Cached Horizon nn::os::ThreadType & mutex owner tag (raw guest-LE words for zero-bswap fast path)
    uint64_t    nn_ttype_ga;
    uint32_t    nn_ttype_le;
    uint32_t    nn_tag_le;
};

typedef struct KSharedMem {
    KObject  obj;
    uint64_t size;
    uint64_t guest_addr;          // guest address where mapped (0 if unmapped)
    void   (*on_map)(struct KSharedMem *s);
    void    *owner;
} KSharedMem;

typedef struct KTransferMem {
    KObject  obj;
    uint64_t addr;
    uint64_t size;
} KTransferMem;

extern WiiuMutex *g_klock;
extern KThread   *g_waitlist;
extern volatile int g_rt_unwind;
extern uint64_t   g_heap_max;

KObject    *handle_get(uint32_t h);
uint32_t    kernel_new_handle(KObject *o);
void        kernel_signal(KObject *o);         // caller holds g_klock
void        kernel_signal_locked(KObject *o);  // acquires g_klock internally
KEvent     *kernel_create_event_pair(uint32_t *writable, uint32_t *readable);
KSharedMem *kernel_create_shared_memory(uint64_t size, void (*on_map)(KSharedMem *), uint32_t *handle);
KThread    *kernel_current_thread(void);
uint64_t    kernel_current_thread_id(void);
void        kernel_dump_threads(const char *prefix);
uint64_t    kernel_heap_size(void);
void        kernel_stop_threads(void);
void        kernel_signal_stop_threads(void);
void        kernel_stop_threads_bounded(uint64_t timeout_ns);
void        kernel_yield_to_urgent(uint64_t max_ns);
void        rt_unwind_point(void);
bool        kernel_main_finished(void);
void        kernel_invalidate_dcache_addr(uint32_t addr32);
void        setjmp_thread_exit(uint64_t tid);
void        kernel_notify_stage_loading(void);
bool        kernel_has_stage_load_hint(void);
void        kernel_notify_ui_loading(void);
void        kernel_note_ui_io_activity(void);
void        kernel_pin_appjob_worker(KThread *t, uint32_t sw_mask, int wiiu_prio);
// Exported under kernel_espresso_memset_zero() so rt_rpl_stub.c (which includes kernel.h
// and defines its own static espresso_memset_zero(uint8_t *, size_t)) compiles cleanly.
// Cacheable MEM2 ONLY — NEVER call on uncached memory!
void        kernel_espresso_memset_zero(void *dst, size_t len);
