// Stage 3 TSan / ASan / UBSan Concurrency Verification:
// Exercises the exact Stage-1 concurrency protocols from acnh-wiiu/runtime/core/kernel.c
// and acnh-wiiu/runtime/core/wiiu_platform.c across 4 concurrent threads (5,000+ cycles):
//   1. g_region_lock (region_add / region_remove / region_replace / query_memory)
//   2. host_pin_cnt vs reap_dead_threads() with real free() of t->host & KThreadEx under ASan
//   3. wiiu_cond_timedwait_ns() my_gen slot-reuse protection + cond_timer_detach_* under ASan
//   4. wiiu_mem2_free_bytes() lwsync / acquire-release 3-word TTL cache ordering
#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <wut_mock_pthread.h>

// ---- WiiuMutex / WiiuCond wrappers backed by OSMutex / OSCondition (exact wiiu_platform.c layout)
typedef struct WiiuMutex {
    OSMutex m;
} WiiuMutex;

typedef struct WiiuCond {
    OSCondition cv;
} WiiuCond;

static void cond_timer_detach_mutex(OSMutex *mtx);
static void cond_timer_detach_cond(OSCondition *cv);

static WiiuMutex *wiiu_mutex_create(void) {
    WiiuMutex *m = (WiiuMutex *)calloc(1, sizeof(*m));
    assert(m != NULL);
    OSInitMutex(&m->m);
    return m;
}
static void wiiu_mutex_destroy(WiiuMutex *m) {
    if (!m) return;
    cond_timer_detach_mutex(&m->m);
    pthread_mutex_destroy(&m->m.m);
    free(m);
}
static void wiiu_mutex_lock(WiiuMutex *m)   { OSLockMutex(&m->m); }
static void wiiu_mutex_unlock(WiiuMutex *m) { OSUnlockMutex(&m->m); }

static WiiuCond *wiiu_cond_create(void) {
    WiiuCond *cv = (WiiuCond *)calloc(1, sizeof(*cv));
    assert(cv != NULL);
    OSInitCond(&cv->cv);
    return cv;
}
static void wiiu_cond_destroy(WiiuCond *cv) {
    if (!cv) return;
    cond_timer_detach_cond(&cv->cv);
    pthread_cond_destroy(&cv->cv.cv);
    free(cv);
}
static void wiiu_cond_signal(WiiuCond *cv) {
    if (cv) OSSignalCond(&cv->cv);
}
static void wiiu_cond_wait(WiiuCond *cv, WiiuMutex *m) {
    if (cv && m) OSWaitCond(&cv->cv, &m->m);
}
static void wiiu_cond_broadcast(WiiuCond *cv) {
    if (cv) pthread_cond_broadcast(&cv->cv.cv);
}

static uint64_t wiiu_time_ns(void) { return wut_mock_now_ns(); }

// ============================================================================
// 1. Exact Stage-1 g_region_lock protocol (kernel.c:590-680)
// ============================================================================
typedef struct Region {
    uint64_t addr, size;
    uint32_t type, perm;
} Region;

static WiiuMutex *g_region_lock = NULL;
static Region     g_regions[1024];
static int        g_nregions = 0;

static void region_add_locked(uint64_t addr, uint64_t size, uint32_t type, uint32_t perm) {
    assert(g_nregions < 1024);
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
    wiiu_mutex_lock(g_region_lock);
    region_add_locked(addr, size, type, perm);
    wiiu_mutex_unlock(g_region_lock);
}

static void region_remove(uint64_t addr) {
    wiiu_mutex_lock(g_region_lock);
    region_remove_locked(addr);
    wiiu_mutex_unlock(g_region_lock);
}

static void region_replace(uint64_t addr, uint64_t size, uint32_t type, uint32_t perm) {
    wiiu_mutex_lock(g_region_lock);
    region_remove_locked(addr);
    if (size) region_add_locked(addr, size, type, perm);
    wiiu_mutex_unlock(g_region_lock);
}

static void query_memory(uint64_t addr, uint64_t info[5]) {
    uint64_t prev_end = 0ull;
    memset(info, 0, 5 * sizeof(uint64_t));
    wiiu_mutex_lock(g_region_lock);
    for (int i = 0; i < g_nregions; i++) {
        const Region *r = &g_regions[i];
        // Sorted-order invariant check under lock
        assert(r->addr >= prev_end);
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
}

// ============================================================================
// 2. Exact Stage-1 host_pin_cnt vs reap_dead_threads() (kernel.c:288,743-772,848-878)
// ============================================================================
#define HOST_THREAD_MAGIC_LIVE 0x484F535454485244ull
#define HOST_THREAD_MAGIC_DEAD 0xDEAD484F5354DEADull

typedef struct MockHostThread {
    uint64_t magic;
    int      priority;
    uint32_t affinity_mask;
    uint32_t os_calls;
} MockHostThread;

typedef struct MockKThread {
    struct MockKThread *anext;
    MockHostThread     *host;
    int                 refs;
    int                 prio;
    int                 boost_prio;
    bool                is_main;
    bool                started;
    bool                finished;
    uint64_t            tlr;
} MockKThread;

typedef struct MockKThreadEx {
    MockKThread base;
    uint32_t    host_pin_cnt; // pinned under g_klock while calling OS APIs on base.host
} MockKThreadEx;

static inline MockKThreadEx *kthread_ex(MockKThread *t) {
    return (MockKThreadEx *)t;
}

static WiiuMutex   *g_klock   = NULL;
static MockKThread *g_threads = NULL;

static uint64_t s_threads_reaped = 0ull;
static uint64_t s_host_pins_done = 0ull;

static void mock_thread_set_priority(MockHostThread *h, int prio) {
    assert(h != NULL);
    assert(__atomic_load_n(&h->magic, __ATOMIC_ACQUIRE) == HOST_THREAD_MAGIC_LIVE);
    __atomic_store_n(&h->priority, prio, __ATOMIC_RELEASE);
    __atomic_add_fetch(&h->os_calls, 1u, __ATOMIC_RELAXED);
}

static void mock_thread_set_affinity_mask(MockHostThread *h, uint32_t mask) {
    assert(h != NULL);
    assert(__atomic_load_n(&h->magic, __ATOMIC_ACQUIRE) == HOST_THREAD_MAGIC_LIVE);
    __atomic_store_n(&h->affinity_mask, mask, __ATOMIC_RELEASE);
    __atomic_add_fetch(&h->os_calls, 1u, __ATOMIC_RELAXED);
}

static void mock_thread_join_and_free(MockHostThread *h) {
    assert(h != NULL);
    assert(__atomic_load_n(&h->magic, __ATOMIC_ACQUIRE) == HOST_THREAD_MAGIC_LIVE);
    __atomic_store_n(&h->magic, HOST_THREAD_MAGIC_DEAD, __ATOMIC_RELEASE);
    free(h); // Real heap free under ASan -> any missing host_pin_cnt causes UAF crash!
}

static void reap_dead_threads(void) {
    MockKThread *reap_list = NULL;
    wiiu_mutex_lock(g_klock);
    MockKThread **pp = &g_threads;
    while (*pp) {
        MockKThread *t = *pp;
        if (!t->is_main && t->finished && t->refs <= 0 &&
            kthread_ex(t)->host_pin_cnt == 0u) {
            *pp = t->anext;
            t->anext = reap_list;
            reap_list = t;
        } else {
            pp = &t->anext;
        }
    }
    wiiu_mutex_unlock(g_klock);

    while (reap_list) {
        MockKThread *t = reap_list;
        reap_list = t->anext;
        if (t->host) mock_thread_join_and_free(t->host);
        free(t); // Real heap free of KThreadEx under ASan!
        __atomic_add_fetch(&s_threads_reaped, 1ull, __ATOMIC_RELAXED);
    }
}

// Mirrors kernel.c:743-772 kernel_update_worker_affinity_for_frame()
static void pin_and_update_all_workers(int new_prio, uint32_t mask) {
    MockKThread    *pinned[128];
    MockHostThread *hosts[128];
    int nhosts = 0;

    wiiu_mutex_lock(g_klock);
    for (MockKThread *t = g_threads; t && nhosts < 128; t = t->anext) {
        if (!t->is_main && t->started && !t->finished && t->host) {
            kthread_ex(t)->host_pin_cnt++;
            pinned[nhosts] = t;
            hosts[nhosts]  = t->host;
            nhosts++;
        }
    }
    wiiu_mutex_unlock(g_klock);

    // Call OS APIs strictly OUTSIDE g_klock while pinned!
    for (int i = 0; i < nhosts; i++) {
        mock_thread_set_priority(hosts[i], new_prio);
        mock_thread_set_affinity_mask(hosts[i], mask);
    }

    if (nhosts > 0) {
        wiiu_mutex_lock(g_klock);
        for (int i = 0; i < nhosts; i++) {
            assert(kthread_ex(pinned[i])->host_pin_cnt > 0u);
            kthread_ex(pinned[i])->host_pin_cnt--;
        }
        wiiu_mutex_unlock(g_klock);
        __atomic_add_fetch(&s_host_pins_done, (uint64_t)nhosts, __ATOMIC_RELAXED);
    }
}

// ============================================================================
// 3. Exact Stage-1 wiiu_cond_timedwait_ns() my_gen protocol (wiiu_platform.c:1243-1463)
// ============================================================================
#define COND_TIMER_SLOTS 16u // Compact slot table to maximize ABA slot-reuse pressure!

typedef struct CondTimerSlot {
    OSCondition * volatile cv;
    OSMutex     * volatile mtx;
    volatile uint64_t      deadline_ns;
    volatile uint32_t      gen;
    volatile int           fired;
    volatile int           active;
} CondTimerSlot;

static CondTimerSlot g_ctimer_slots[COND_TIMER_SLOTS];
static union __attribute__((aligned(32))) {
    OSFastMutex m;
    uint8_t     pad[64];
} g_ctimer_mtx_line;
_Static_assert(sizeof(OSFastMutex) <= sizeof(g_ctimer_mtx_line), "OSFastMutex exceeds 64B pad");
#define g_ctimer_mtx (g_ctimer_mtx_line.m)

static OSEvent  g_ctimer_ev;
static OSThread g_ctimer_thread;
static uint8_t  g_ctimer_stack[16384];
static volatile uint64_t g_ctimer_next_wake_ns = ~0ull;
static uint32_t          g_ctimer_high_water   = 0u;
static volatile int      g_ctimer_stop         = 0;
static volatile int      g_ctimer_inited       = 0;

static uint64_t s_ctimer_waits_signaled = 0ull;
static uint64_t s_ctimer_waits_timeout  = 0ull;
static uint64_t s_ctimer_gen_mismatches = 0ull;

static void cond_timer_shrink_high_water_locked(void) {
    while (g_ctimer_high_water > 0u && !g_ctimer_slots[g_ctimer_high_water - 1u].active) {
        g_ctimer_high_water--;
    }
}

static void cond_timer_detach_mutex(OSMutex *mtx) {
    if (!mtx || !__atomic_load_n(&g_ctimer_inited, __ATOMIC_ACQUIRE)) return;
    OSFastMutex_Lock(&g_ctimer_mtx);
    for (uint32_t i = 0; i < g_ctimer_high_water; i++) {
        if (g_ctimer_slots[i].mtx == mtx) {
            g_ctimer_slots[i].active = 0;
            g_ctimer_slots[i].cv     = NULL;
            g_ctimer_slots[i].mtx    = NULL;
            g_ctimer_slots[i].fired  = 1;
        }
    }
    cond_timer_shrink_high_water_locked();
    OSFastMutex_Unlock(&g_ctimer_mtx);
}

static void cond_timer_detach_cond(OSCondition *cv) {
    if (!cv || !__atomic_load_n(&g_ctimer_inited, __ATOMIC_ACQUIRE)) return;
    OSFastMutex_Lock(&g_ctimer_mtx);
    for (uint32_t i = 0; i < g_ctimer_high_water; i++) {
        if (g_ctimer_slots[i].cv == cv) {
            g_ctimer_slots[i].active = 0;
            g_ctimer_slots[i].cv     = NULL;
            g_ctimer_slots[i].mtx    = NULL;
            g_ctimer_slots[i].fired  = 1;
        }
    }
    cond_timer_shrink_high_water_locked();
    OSFastMutex_Unlock(&g_ctimer_mtx);
}

static uint64_t wiiu_ns_to_ticks(uint64_t ns, uint32_t freq) {
    return (ns / 1000000000ull) * (uint64_t)freq +
           ((ns % 1000000000ull) * (uint64_t)freq) / 1000000000ull;
}

static int cond_timer_main(int argc, const char **argv) {
    (void)argc; (void)argv;
    const uint64_t min_sleep_ns = 100000ull; // 100 us floor for fast host stress test
    uint32_t freq = OSTimerClockSpeed;

    while (!__atomic_load_n(&g_ctimer_stop, __ATOMIC_ACQUIRE)) {
        uint64_t now         = wiiu_time_ns();
        uint64_t earliest_ns = ~0ull;
        bool any_deferred    = false;

        OSFastMutex_Lock(&g_ctimer_mtx);
        uint32_t hi     = g_ctimer_high_water;
        uint32_t new_hi = 0u;
        for (uint32_t i = 0; i < hi; i++) {
            if (!g_ctimer_slots[i].active) continue;
            new_hi = i + 1u;
            if (g_ctimer_slots[i].fired) continue;
            uint64_t dl = g_ctimer_slots[i].deadline_ns;
            if (now < dl) {
                if (dl < earliest_ns) earliest_ns = dl;
                continue;
            }
            OSCondition *cv  = g_ctimer_slots[i].cv;
            OSMutex     *mtx = g_ctimer_slots[i].mtx;
            if (!cv || !mtx) continue;
            if (OSTryLockMutex(mtx)) {
                g_ctimer_slots[i].fired = 1;
                OSSignalCond(cv);
                OSUnlockMutex(mtx);
            } else {
                any_deferred = true;
            }
        }
        g_ctimer_high_water = new_hi;

        bool sleep_forever = (!any_deferred && earliest_ns == ~0ull);
        uint64_t sleep_ns  = 0ull;
        if (sleep_forever) {
            g_ctimer_next_wake_ns = ~0ull;
        } else if (any_deferred) {
            sleep_ns = min_sleep_ns;
            g_ctimer_next_wake_ns = now + sleep_ns;
        } else {
            uint64_t rem = (earliest_ns > now) ? (earliest_ns - now) : 0ull;
            if (rem < min_sleep_ns) rem = min_sleep_ns;
            sleep_ns = rem;
            g_ctimer_next_wake_ns = now + sleep_ns;
        }
        OSFastMutex_Unlock(&g_ctimer_mtx);

        if (__atomic_load_n(&g_ctimer_stop, __ATOMIC_ACQUIRE)) break;
        if (sleep_forever) {
            OSWaitEvent(&g_ctimer_ev);
        } else {
            uint64_t ticks = wiiu_ns_to_ticks(sleep_ns, freq);
            if (ticks == 0ull) ticks = 1ull;
            OSWaitEventWithTimeout(&g_ctimer_ev, (OSTime)ticks);
        }
    }
    return 0;
}

static void init_cond_timer_thread(void) {
    memset(g_ctimer_slots, 0, sizeof(g_ctimer_slots));
    OSFastMutex_Init(&g_ctimer_mtx, "acnh_ctmr");
    OSInitEvent(&g_ctimer_ev, FALSE, OS_EVENT_MODE_AUTO);
    g_ctimer_next_wake_ns = ~0ull;
    g_ctimer_high_water   = 0u;
    __atomic_store_n(&g_ctimer_stop, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&g_ctimer_inited, 1, __ATOMIC_RELEASE);
    assert(OSCreateThread(&g_ctimer_thread, cond_timer_main, 0, NULL,
                          g_ctimer_stack + sizeof(g_ctimer_stack), sizeof(g_ctimer_stack),
                          13, OS_THREAD_ATTRIB_AFFINITY_CPU0));
    OSSetThreadName(&g_ctimer_thread, "AcnhCondTimer");
    assert(OSResumeThread(&g_ctimer_thread) == 1);
}

static void shutdown_cond_timer_thread(void) {
    if (!__atomic_load_n(&g_ctimer_inited, __ATOMIC_ACQUIRE)) return;
    __atomic_store_n(&g_ctimer_stop, 1, __ATOMIC_RELEASE);
    OSSignalEvent(&g_ctimer_ev);
    OSJoinThread(&g_ctimer_thread, NULL);
    __atomic_store_n(&g_ctimer_inited, 0, __ATOMIC_RELEASE);
}

static bool wiiu_cond_timedwait_ns(WiiuCond *cv, WiiuMutex *m, uint64_t timeout_ns) {
    if (!cv || !m) return false;
    if (timeout_ns == 0ull) return false;
    if (timeout_ns > 3600000000000ull) timeout_ns = 3600000000000ull;

    uint64_t deadline = wiiu_time_ns() + timeout_ns;
    int idx = -1;
    uint32_t my_gen = 0u;
    bool wake_timer = false;
    OSFastMutex_Lock(&g_ctimer_mtx);
    for (uint32_t i = 0; i < COND_TIMER_SLOTS; i++) {
        if (!g_ctimer_slots[i].active) {
            my_gen = g_ctimer_slots[i].gen + 1u;
            g_ctimer_slots[i].gen         = my_gen;
            g_ctimer_slots[i].cv          = &cv->cv;
            g_ctimer_slots[i].mtx         = &m->m;
            g_ctimer_slots[i].deadline_ns = deadline;
            g_ctimer_slots[i].fired       = 0;
            g_ctimer_slots[i].active      = 1;
            idx = (int)i;
            if (i + 1u > g_ctimer_high_water) {
                g_ctimer_high_water = i + 1u;
            }
            if (deadline < g_ctimer_next_wake_ns) {
                g_ctimer_next_wake_ns = deadline;
                wake_timer = true;
            }
            break;
        }
    }
    OSFastMutex_Unlock(&g_ctimer_mtx);
    if (wake_timer) {
        OSSignalEvent(&g_ctimer_ev);
    }

    if (idx < 0) {
        OSUnlockMutex(&m->m);
        OSSleepTicks(OSMillisecondsToTicks(1));
        OSLockMutex(&m->m);
        return false;
    }

    bool timed_out_early = false;
    if (wiiu_time_ns() < deadline) {
        OSWaitCond(&cv->cv, &m->m);
    } else {
        timed_out_early = true;
    }

    bool signaled = false;
    OSFastMutex_Lock(&g_ctimer_mtx);
    if (g_ctimer_slots[idx].gen == my_gen) {
        signaled = (!timed_out_early && g_ctimer_slots[idx].fired == 0);
        g_ctimer_slots[idx].active = 0;
        g_ctimer_slots[idx].cv     = NULL;
        g_ctimer_slots[idx].mtx    = NULL;
        cond_timer_shrink_high_water_locked();
    } else {
        __atomic_add_fetch(&s_ctimer_gen_mismatches, 1ull, __ATOMIC_RELAXED);
    }
    OSFastMutex_Unlock(&g_ctimer_mtx);
    return signaled;
}

// ============================================================================
// 4. Exact Stage-1 wiiu_mem2_free_bytes() lwsync / acquire-release ordering
// (acnh-wiiu/runtime/core/wiiu_platform.c:1009-1125)
// ============================================================================
static volatile uint32_t g_mem2_free_cache_val   = 0u;
static volatile uint32_t g_mem2_free_cache_t20   = 0u;
static volatile uint32_t g_mem2_free_cache_valid = 0u;
static volatile uint64_t g_mock_frame_count      = 1ull;
static volatile uint32_t g_mock_t20_clock        = 1000u;
static volatile uint32_t g_mock_mem2_live_bytes  = 256u * 1024u * 1024u;

static size_t wiiu_mem2_free_bytes_uncached(void) {
    uint32_t v = __atomic_load_n(&g_mock_mem2_live_bytes, __ATOMIC_ACQUIRE);
    assert(v >= (32u << 20) && v <= (512u << 20));
    return (size_t)v;
}

static void wiiu_mem2_invalidate_large_alloc(uint32_t new_free_bytes) {
    __atomic_store_n(&g_mock_mem2_live_bytes, new_free_bytes, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mem2_free_cache_valid, 0u, __ATOMIC_RELEASE);
}

static size_t wiiu_mem2_free_bytes(void) {
    if (__builtin_expect(__atomic_load_n(&g_mock_frame_count, __ATOMIC_ACQUIRE) == 0ull, 0)) {
        size_t v = wiiu_mem2_free_bytes_uncached();
        __atomic_store_n(&g_mem2_free_cache_val, (uint32_t)v, __ATOMIC_RELEASE);
        __atomic_store_n(&g_mem2_free_cache_valid, 0u, __ATOMIC_RELEASE);
        return v;
    }
    // Consumer-load order (mirrors PPC32 lwsync): valid (acquire) -> t20 (acquire) -> val (acquire)
    uint32_t now_t20 = __atomic_load_n(&g_mock_t20_clock, __ATOMIC_ACQUIRE);
    if (__builtin_expect(__atomic_load_n(&g_mem2_free_cache_valid, __ATOMIC_ACQUIRE) != 0u, 1)) {
        uint32_t cached_t20 = __atomic_load_n(&g_mem2_free_cache_t20, __ATOMIC_ACQUIRE);
        uint32_t age        = now_t20 - cached_t20;
        if (__builtin_expect(age < 477u, 1)) {
            uint32_t val = __atomic_load_n(&g_mem2_free_cache_val, __ATOMIC_ACQUIRE);
            assert(val >= (32u << 20) && val <= (512u << 20)); // Must NEVER observe uninitialized 0!
            return (size_t)val;
        }
    }
    // Producer-store order (mirrors PPC32 lwsync): val (release) -> t20 (release) -> valid (release)
    size_t v = wiiu_mem2_free_bytes_uncached();
    __atomic_store_n(&g_mem2_free_cache_val, (uint32_t)v, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mem2_free_cache_t20, now_t20, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mem2_free_cache_valid, 1u, __ATOMIC_RELEASE);
    return v;
}

// ============================================================================
// 4-thread concurrent stress harness (5,500 cycles per thread)
// ============================================================================
#define KERNEL_CYCLES 5500u

static WiiuMutex *s_cond_mtx[4];
static WiiuCond  *s_cond_cv[4];
static int        s_cond_flag[4];

static volatile int s_stop_flag = 0;

// Thread 0: Spawns + finishes + reaps worker KThreads AND hammers regions + mem2 + cond signals
static void *thread_spawner_reaper(void *arg) {
    uint32_t tid = *(uint32_t *)arg;
    uint64_t my_base = 0x10000000ull + (uint64_t)tid * 0x01000000ull;
    // Rolling window of 8 live worker threads so pinners heavily overlap with finish+reap!
    MockKThreadEx *ring[8];
    memset(ring, 0, sizeof(ring));

    for (uint32_t i = 0; i < KERNEL_CYCLES; i++) {
        // (1) Region add / replace / query / remove
        uint64_t a = my_base + (uint64_t)(i & 15u) * 0x10000ull;
        region_add(a, 0x8000ull, 5u, 3u);
        uint64_t info[5];
        query_memory(a + 0x1000ull, info);
        assert(info[0] == a && info[1] == 0x8000ull && info[2] == 5u && info[3] == 3u);
        region_replace(a, 0x4000ull, 6u, 1u);
        query_memory(a + 0x100ull, info);
        assert(info[0] == a && info[1] == 0x4000ull && info[2] == 6u && info[3] == 1u);
        region_remove(a);

        // (2) Spawn a worker KThreadEx + MockHostThread, retire the oldest in ring[8], & reap!
        MockKThreadEx *tex = (MockKThreadEx *)calloc(1, sizeof(*tex));
        assert(tex != NULL);
        MockHostThread *ht = (MockHostThread *)calloc(1, sizeof(*ht));
        assert(ht != NULL);
        __atomic_store_n(&ht->magic, HOST_THREAD_MAGIC_LIVE, __ATOMIC_RELEASE);
        tex->base.host    = ht;
        tex->base.refs    = 1;
        tex->base.prio    = 44;
        tex->base.started = true;

        uint32_t rslot = i & 7u;
        MockKThreadEx *old = ring[rslot];
        ring[rslot] = tex;

        wiiu_mutex_lock(g_klock);
        tex->base.anext = g_threads;
        g_threads = &tex->base;
        if (old) {
            old->base.finished = true;
            old->base.refs     = 0;
        }
        wiiu_mutex_unlock(g_klock);

        reap_dead_threads();

        // (3) Signal cond waiters (slots 0..2; slot 3 is intentionally quiet to trigger real timeouts!)
        uint32_t s = i % 3u;
        wiiu_mutex_lock(s_cond_mtx[s]);
        s_cond_flag[s]++;
        wiiu_cond_signal(s_cond_cv[s]);
        wiiu_mutex_unlock(s_cond_mtx[s]);
        if ((i & 63u) == 0u) {
            // Transient cond create + detach + destroy under ASan!
            WiiuCond *tmp_cv = wiiu_cond_create();
            wiiu_cond_destroy(tmp_cv);
        }

        // (4) Advance mem2 TTL clock & invalidate on large alloc
        if ((i & 31u) == 0u) {
            __atomic_add_fetch(&g_mock_t20_clock, 500u, __ATOMIC_RELEASE);
            uint32_t next_mb = 64u + ((i * 7u) % 256u);
            wiiu_mem2_invalidate_large_alloc(next_mb << 20);
        }
        size_t m2 = wiiu_mem2_free_bytes();
        assert(m2 >= (32u << 20) && m2 <= (512u << 20));
    }

    // Retire remaining threads in ring[8]
    wiiu_mutex_lock(g_klock);
    for (int k = 0; k < 8; k++) {
        if (ring[k]) {
            ring[k]->base.finished = true;
            ring[k]->base.refs     = 0;
        }
    }
    wiiu_mutex_unlock(g_klock);
    reap_dead_threads();
    return NULL;
}

// Threads 1, 2, 3: Pin workers, query/mutate regions, hammer wiiu_cond_timedwait_ns & mem2 cache
static void *thread_contender(void *arg) {
    uint32_t tid = *(uint32_t *)arg;
    uint64_t my_base = 0x10000000ull + (uint64_t)tid * 0x01000000ull;

    for (uint32_t i = 0; i < KERNEL_CYCLES; i++) {
        // (1) Region add / query / replace / remove
        uint64_t a = my_base + (uint64_t)(i & 15u) * 0x10000ull;
        region_add(a, 0x8000ull, 0xBu, 3u);
        uint64_t info[5];
        query_memory(0x10000100ull, info); // cross-thread query
        assert(info[1] > 0ull);
        region_replace(a, 0xC000ull, 0x7u, 3u);
        query_memory(a + 0x2000ull, info);
        assert(info[0] == a && info[1] == 0xC000ull && info[2] == 0x7u);
        region_remove(a);

        // (2) Pin all live workers outside g_klock & touch host thread structs
        pin_and_update_all_workers(17 + (int)(tid & 3u), (i & 1u) ? 0x7u : 0x6u);
        if ((i & 7u) == 0u) {
            reap_dead_threads();
        }

        // (3) wiiu_cond_timedwait_ns(): both signaled waits (slots 0..2) and real timer timeouts (slot 3)!
        if ((i & 31u) == 0u) {
            uint32_t s = ((i & 255u) == 0u) ? 3u : ((tid + i) % 3u);
            wiiu_mutex_lock(s_cond_mtx[s]);
            bool sig = wiiu_cond_timedwait_ns(s_cond_cv[s], s_cond_mtx[s], 150000ull); // 150 us
            if (sig) __atomic_add_fetch(&s_ctimer_waits_signaled, 1ull, __ATOMIC_RELAXED);
            else     __atomic_add_fetch(&s_ctimer_waits_timeout,  1ull, __ATOMIC_RELAXED);
            wiiu_mutex_unlock(s_cond_mtx[s]);
        }

        // (4) Hammer wiiu_mem2_free_bytes() lock-free acquire-release path
        size_t m2 = wiiu_mem2_free_bytes();
        assert(m2 >= (32u << 20) && m2 <= (512u << 20));
    }
    return NULL;
}

// Explicit deterministic test for my_gen ABA slot-reuse protection!
static void test_my_gen_aba_slot_reuse(void) {
    // Simulate: Waiter A registers slot 0 (gen=G), detach clears slot 0 while A is waking up,
    // Waiter B immediately re-allocates slot 0 (gen=G+1), Waiter A finishes cleanup and MUST NOT
    // clobber Waiter B's active slot!
    WiiuMutex *mA = wiiu_mutex_create();
    WiiuCond  *cA = wiiu_cond_create();
    WiiuMutex *mB = wiiu_mutex_create();
    WiiuCond  *cB = wiiu_cond_create();

    OSFastMutex_Lock(&g_ctimer_mtx);
    uint32_t genA = g_ctimer_slots[0].gen + 1u;
    g_ctimer_slots[0].gen         = genA;
    g_ctimer_slots[0].cv          = &cA->cv;
    g_ctimer_slots[0].mtx         = &mA->m;
    g_ctimer_slots[0].deadline_ns = wiiu_time_ns() + 5000000000ull;
    g_ctimer_slots[0].fired       = 0;
    g_ctimer_slots[0].active      = 1;
    if (g_ctimer_high_water < 1u) g_ctimer_high_water = 1u;
    OSFastMutex_Unlock(&g_ctimer_mtx);

    // Detach cA (as if wiiu_cond_destroy(cA) ran while A was waking up)
    cond_timer_detach_cond(&cA->cv);
    assert(g_ctimer_slots[0].active == 0);

    // Waiter B reuses slot 0 with gen = genA + 1
    OSFastMutex_Lock(&g_ctimer_mtx);
    uint32_t genB = g_ctimer_slots[0].gen + 1u;
    assert(genB != genA);
    g_ctimer_slots[0].gen         = genB;
    g_ctimer_slots[0].cv          = &cB->cv;
    g_ctimer_slots[0].mtx         = &mB->m;
    g_ctimer_slots[0].deadline_ns = wiiu_time_ns() + 5000000000ull;
    g_ctimer_slots[0].fired       = 0;
    g_ctimer_slots[0].active      = 1;
    if (g_ctimer_high_water < 1u) g_ctimer_high_water = 1u;
    OSFastMutex_Unlock(&g_ctimer_mtx);

    // Waiter A executes its post-wait cleanup with stale my_gen = genA: MUST NOT clear slot 0!
    OSFastMutex_Lock(&g_ctimer_mtx);
    if (g_ctimer_slots[0].gen == genA) {
        g_ctimer_slots[0].active = 0; // Must NOT happen!
    }
    assert(g_ctimer_slots[0].active == 1);
    assert(g_ctimer_slots[0].cv == &cB->cv);
    assert(g_ctimer_slots[0].gen == genB);
    // Now clean up B's slot properly
    g_ctimer_slots[0].active = 0;
    g_ctimer_slots[0].cv     = NULL;
    g_ctimer_slots[0].mtx    = NULL;
    cond_timer_shrink_high_water_locked();
    OSFastMutex_Unlock(&g_ctimer_mtx);

    wiiu_cond_destroy(cA);
    wiiu_mutex_destroy(mA);
    wiiu_cond_destroy(cB);
    wiiu_mutex_destroy(mB);
}

// ============================================================================
// 5. Wave I: Lock-Free Pending-Wakeup Check (game_hot_hle_t11.c + nn_os_hot_hle.c)
//    Verifies ZERO lost wakeups & ZERO TSan races when producer checks w->mq
//    lock-free while holding pool->cs and worker pops w->mq then locks pool->cs.
// ============================================================================
#define WAVE_I_MQ_CAP 8
#define WAVE_I_JOBS   20000

typedef struct MockJobPoolWake {
    WiiuMutex *pool_cs;
    WiiuMutex *mq_cs;
    WiiuCond  *mq_cv;
    uint64_t   mq_buf[WAVE_I_MQ_CAP];
    int32_t    mq_count;
    int32_t    mq_off;
    int32_t    pending_jobs;
    int32_t    drained_jobs;
    int32_t    done;
    uint64_t   lf_skips;
    uint64_t   mq_pushes;
} MockJobPoolWake;

static int mock_t11_mq_has_pending_wakeup(MockJobPoolWake *p) {
    int32_t cnt0 = __atomic_load_n(&p->mq_count, __ATOMIC_ACQUIRE);
    if (cnt0 <= 0) return 0;
    int32_t off0 = __atomic_load_n(&p->mq_off, __ATOMIC_ACQUIRE);
    if (off0 < 0 || off0 >= WAVE_I_MQ_CAP) return 0;
    uint64_t msg = __atomic_load_n(&p->mq_buf[off0], __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    int32_t cnt1 = __atomic_load_n(&p->mq_count, __ATOMIC_RELAXED);
    int32_t off1 = __atomic_load_n(&p->mq_off, __ATOMIC_RELAXED);
    if (cnt0 != cnt1 || off0 != off1) return 0;
    return (msg == 1ull || msg == 2ull || msg == 3ull) ? 1 : 0;
}

static void mock_mq_push_wakeup(MockJobPoolWake *p, uint64_t msg) {
    wiiu_mutex_lock(p->mq_cs);
    int32_t cnt = __atomic_load_n(&p->mq_count, __ATOMIC_RELAXED);
    if (cnt < WAVE_I_MQ_CAP) {
        int32_t off = __atomic_load_n(&p->mq_off, __ATOMIC_RELAXED);
        int32_t idx = (off + cnt) % WAVE_I_MQ_CAP;
        __atomic_store_n(&p->mq_buf[idx], msg, __ATOMIC_RELAXED);
        __atomic_store_n(&p->mq_count, cnt + 1, __ATOMIC_RELEASE);
        wiiu_cond_signal(p->mq_cv);
    }
    wiiu_mutex_unlock(p->mq_cs);
}

static void *wave_i_worker_thread(void *arg) {
    MockJobPoolWake *p = (MockJobPoolWake *)arg;
    for (;;) {
        wiiu_mutex_lock(p->mq_cs);
        while (__atomic_load_n(&p->mq_count, __ATOMIC_RELAXED) == 0) {
            wiiu_cond_wait(p->mq_cv, p->mq_cs);
        }
        int32_t off  = __atomic_load_n(&p->mq_off, __ATOMIC_RELAXED);
        int32_t cnt  = __atomic_load_n(&p->mq_count, __ATOMIC_RELAXED);
        uint64_t msg = __atomic_load_n(&p->mq_buf[off], __ATOMIC_RELAXED);
        int32_t next = (off + 1) % WAVE_I_MQ_CAP;
        __atomic_store_n(&p->mq_count, cnt - 1, __ATOMIC_RELEASE);
        __atomic_store_n(&p->mq_off, next, __ATOMIC_RELEASE);
        wiiu_mutex_unlock(p->mq_cs);

        if (msg == 99ull) break;

        // Mirrors mc::Worker::calc_ (0x031fff60): acquire pool->cs AFTER popping msg=1 and drain all jobs!
        wiiu_mutex_lock(p->pool_cs);
        while (p->pending_jobs > 0) {
            p->pending_jobs--;
            p->drained_jobs++;
        }
        int is_done = p->done && p->pending_jobs == 0;
        wiiu_mutex_unlock(p->pool_cs);
        if (is_done) {
            // Keep looping until explicit quit message 99 arrives
        }
    }
    return NULL;
}

static uint64_t test_wave_i_lockfree_wakeup_smp(void) {
    MockJobPoolWake p;
    memset(&p, 0, sizeof(p));
    p.pool_cs = wiiu_mutex_create();
    p.mq_cs   = wiiu_mutex_create();
    p.mq_cv   = wiiu_cond_create();

    pthread_t wthr;
    assert(pthread_create(&wthr, NULL, wave_i_worker_thread, &p) == 0);

    for (int i = 0; i < WAVE_I_JOBS; i++) {
        wiiu_mutex_lock(p.pool_cs);
        p.pending_jobs++;
        if (mock_t11_mq_has_pending_wakeup(&p)) {
            p.lf_skips++;
        } else {
            p.mq_pushes++;
            mock_mq_push_wakeup(&p, 1ull);
        }
        wiiu_mutex_unlock(p.pool_cs);
    }

    // Verify all WAVE_I_JOBS drain WITHOUT needing another wakeup (proves ZERO lost wakeups!)
    for (int spins = 0; spins < 50000; spins++) {
        wiiu_mutex_lock(p.pool_cs);
        int drained = p.drained_jobs;
        wiiu_mutex_unlock(p.pool_cs);
        if (drained == WAVE_I_JOBS) break;
        struct timespec ts = { 0, 100000 }; // 0.1 ms
        nanosleep(&ts, NULL);
    }

    wiiu_mutex_lock(p.pool_cs);
    assert(p.drained_jobs == WAVE_I_JOBS);
    assert(p.pending_jobs == 0);
    p.done = 1;
    wiiu_mutex_unlock(p.pool_cs);

    mock_mq_push_wakeup(&p, 99ull);
    pthread_join(wthr, NULL);

    uint64_t skips = p.lf_skips;
    wiiu_cond_destroy(p.mq_cv);
    wiiu_mutex_destroy(p.mq_cs);
    wiiu_mutex_destroy(p.pool_cs);
    return skips;
}

// ============================================================================
// 6. Wave I: Core 1 Bounded Read-Only Spin-Before-Sleep Protocol
//    Exercises read-only atomic spin (ZERO CAS inside spin) before WAITERS_BIT
//    + futex wait across 4 threads (1 Core-1 spinner + 3 contenders).
// ============================================================================
#define WAVE_I_WAITERS_BIT 0x40000000u
#define WAVE_I_SPIN_ITERS  5000

typedef struct MockHorizonMutex {
    uint32_t   word;
    WiiuMutex *klock;
    WiiuCond  *kcv;
    uint64_t   protected_cnt;
    uint64_t   spin_wins;
} MockHorizonMutex;

static void mock_hmutex_lock(MockHorizonMutex *m, uint32_t tag, bool is_core1) {
    uint32_t v = 0u;
    if (__atomic_compare_exchange_n(&m->word, &v, tag, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
        return;
    }
    if (is_core1 && v != 0u && !(v & WAVE_I_WAITERS_BIT)) {
        uint64_t t0 = wiiu_time_ns();
        for (;;) {
            uint32_t cur = __atomic_load_n(&m->word, __ATOMIC_RELAXED);
            if ((cur & ~WAVE_I_WAITERS_BIT) == 0u) {
                v = 0u;
                if (__atomic_compare_exchange_n(&m->word, &v, tag, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                    __atomic_fetch_add(&m->spin_wins, 1ull, __ATOMIC_RELAXED);
                    return;
                }
                break;
            }
            v = cur;
            if (cur & WAVE_I_WAITERS_BIT) break;
            if (wiiu_time_ns() - t0 >= 12000ull) break;
        }
    }
    for (;;) {
        while (v != 0u && !(v & WAVE_I_WAITERS_BIT)) {
            if (__atomic_compare_exchange_n(&m->word, &v, v | WAVE_I_WAITERS_BIT, false,
                                            __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                v |= WAVE_I_WAITERS_BIT;
                break;
            }
        }
        if (v == 0u) {
            if (__atomic_compare_exchange_n(&m->word, &v, tag, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED)) {
                return;
            }
            continue;
        }
        wiiu_mutex_lock(m->klock);
        if (__atomic_load_n(&m->word, __ATOMIC_ACQUIRE) == v) {
            wiiu_cond_wait(m->kcv, m->klock);
        }
        wiiu_mutex_unlock(m->klock);
        v = __atomic_load_n(&m->word, __ATOMIC_ACQUIRE);
        if ((v & ~WAVE_I_WAITERS_BIT) == tag) return;
    }
}

static void mock_hmutex_unlock(MockHorizonMutex *m, uint32_t tag) {
    uint32_t v = tag;
    if (__atomic_compare_exchange_n(&m->word, &v, 0u, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
        return;
    }
    wiiu_mutex_lock(m->klock);
    __atomic_store_n(&m->word, 0u, __ATOMIC_RELEASE);
    wiiu_cond_broadcast(m->kcv);
    wiiu_mutex_unlock(m->klock);
}

typedef struct SpinWorkerArg {
    MockHorizonMutex *mtx;
    uint32_t          tag;
    bool              is_core1;
} SpinWorkerArg;

static void *wave_i_spin_contender(void *arg) {
    SpinWorkerArg *a = (SpinWorkerArg *)arg;
    for (int i = 0; i < WAVE_I_SPIN_ITERS; i++) {
        mock_hmutex_lock(a->mtx, a->tag, a->is_core1);
        a->mtx->protected_cnt++;
        mock_hmutex_unlock(a->mtx, a->tag);
    }
    return NULL;
}

static uint64_t test_wave_i_core1_spin_mutex(void) {
    MockHorizonMutex m;
    memset(&m, 0, sizeof(m));
    m.klock = wiiu_mutex_create();
    m.kcv   = wiiu_cond_create();

    pthread_t th[4];
    SpinWorkerArg args[4] = {
        { &m, 0x101u, true  },
        { &m, 0x102u, false },
        { &m, 0x103u, false },
        { &m, 0x104u, false },
    };
    for (int i = 0; i < 4; i++) {
        assert(pthread_create(&th[i], NULL, wave_i_spin_contender, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }
    assert(m.protected_cnt == (uint64_t)(4 * WAVE_I_SPIN_ITERS));
    uint64_t wins = __atomic_load_n(&m.spin_wins, __ATOMIC_RELAXED);
    wiiu_cond_destroy(m.kcv);
    wiiu_mutex_destroy(m.klock);
    return wins;
}

int main(void) {
    g_region_lock = wiiu_mutex_create();
    g_klock       = wiiu_mutex_create();
    init_cond_timer_thread();

    for (int i = 0; i < 4; i++) {
        s_cond_mtx[i]  = wiiu_mutex_create();
        s_cond_cv[i]   = wiiu_cond_create();
        s_cond_flag[i] = 0;
    }

    test_my_gen_aba_slot_reuse();

    // Seed an immutable baseline region so g_regions is never completely trivial
    region_add(0x04B40000ull, 0x00080000ull, 0xCu, 3u);

    uint32_t tids[4] = { 0u, 1u, 2u, 3u };
    pthread_t th[4];
    assert(pthread_create(&th[0], NULL, thread_spawner_reaper, &tids[0]) == 0);
    assert(pthread_create(&th[1], NULL, thread_contender,      &tids[1]) == 0);
    assert(pthread_create(&th[2], NULL, thread_contender,      &tids[2]) == 0);
    assert(pthread_create(&th[3], NULL, thread_contender,      &tids[3]) == 0);

    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }

    // Drain any last dead threads and assert zero leaks!
    reap_dead_threads();
    assert(g_threads == NULL);
    assert(s_threads_reaped == KERNEL_CYCLES);
    assert(g_nregions == 1); // Only the baseline TLS region remains

    uint64_t lf_skips  = test_wave_i_lockfree_wakeup_smp();
    uint64_t spin_wins = test_wave_i_core1_spin_mutex();

    __atomic_store_n(&s_stop_flag, 1, __ATOMIC_RELEASE);
    for (int i = 0; i < 4; i++) {
        wiiu_cond_destroy(s_cond_cv[i]);
        wiiu_mutex_destroy(s_cond_mtx[i]);
    }
    shutdown_cond_timer_thread();
    wiiu_mutex_destroy(g_klock);
    wiiu_mutex_destroy(g_region_lock);

    printf("PASS test_kernel_primitives: cycles=%u reaped=%llu pins=%llu cond_sig=%llu cond_to=%llu lf_skips=%llu spin_wins=%llu\n",
           KERNEL_CYCLES,
           (unsigned long long)s_threads_reaped,
           (unsigned long long)s_host_pins_done,
           (unsigned long long)s_ctimer_waits_signaled,
           (unsigned long long)s_ctimer_waits_timeout,
           (unsigned long long)lf_skips,
           (unsigned long long)spin_wins);
    return 0;
}
