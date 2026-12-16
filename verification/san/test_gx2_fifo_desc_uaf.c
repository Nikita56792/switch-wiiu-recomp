// Stage 3 TSan / ASan / UBSan Concurrency Verification:
// Tests the REAL production GX2 async FIFO, descriptor op ring, owner thread,
// synchronous RPC stack lifetime, fence timestamp eviction, and ProcUI release shutdown
// from acnh-wiiu/runtime/nvn/gx2/gx2_device.c under heavy multi-threaded contention.
#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <wut_mock_pthread.h>

// Include real production gx2_device.c directly!
#include "gx2/gx2_device.c"

// ---- Required runtime globals
uint8_t          *g_guest_base      = NULL;
volatile uint32_t g_gx2_in_rpc      = 0u;
const char       *g_shader_pak_path = NULL;

// ---- Pthread-backed WiiuMutex / WiiuCond / WiiuThread implementations
struct WiiuMutex {
    pthread_mutex_t m;
};

struct WiiuCond {
    pthread_cond_t cv;
};

struct WiiuThread {
    pthread_t    pt;
    WiiuThreadFn fn;
    void        *arg;
};

static void *wiiu_thread_trampoline(void *p) {
    WiiuThread *t = (WiiuThread *)p;
    t->fn(t->arg);
    return NULL;
}

WiiuMutex *wiiu_mutex_create(void) {
    WiiuMutex *m = (WiiuMutex *)calloc(1, sizeof(*m));
    assert(m != NULL);
    pthread_mutex_init(&m->m, NULL);
    return m;
}
void wiiu_mutex_destroy(WiiuMutex *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->m);
    free(m);
}
void wiiu_mutex_lock(WiiuMutex *m)   { if (m) pthread_mutex_lock(&m->m); }
void wiiu_mutex_unlock(WiiuMutex *m) { if (m) pthread_mutex_unlock(&m->m); }

WiiuCond *wiiu_cond_create(void) {
    WiiuCond *cv = (WiiuCond *)calloc(1, sizeof(*cv));
    assert(cv != NULL);
    pthread_cond_init(&cv->cv, NULL);
    return cv;
}
void wiiu_cond_destroy(WiiuCond *cv) {
    if (!cv) return;
    pthread_cond_destroy(&cv->cv);
    free(cv);
}
void wiiu_cond_wait(WiiuCond *cv, WiiuMutex *m) {
    if (cv && m) pthread_cond_wait(&cv->cv, &m->m);
}
bool wiiu_cond_timedwait_ns(WiiuCond *cv, WiiuMutex *m, uint64_t timeout_ns) {
    if (!cv || !m) return false;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    uint64_t ns = (uint64_t)ts.tv_nsec + timeout_ns;
    ts.tv_sec  += (time_t)(ns / 1000000000ull);
    ts.tv_nsec  = (long)(ns % 1000000000ull);
    return pthread_cond_timedwait(&cv->cv, &m->m, &ts) == 0;
}
void wiiu_cond_signal(WiiuCond *cv)    { if (cv) pthread_cond_signal(&cv->cv); }
void wiiu_cond_broadcast(WiiuCond *cv) { if (cv) pthread_cond_broadcast(&cv->cv); }

WiiuThread *wiiu_thread_create(const char *name, WiiuThreadFn fn, void *arg,
                               size_t stack_size, int priority, int core_affinity) {
    (void)name; (void)stack_size; (void)priority; (void)core_affinity;
    WiiuThread *t = (WiiuThread *)calloc(1, sizeof(*t));
    assert(t != NULL);
    t->fn  = fn;
    t->arg = arg;
    int rc = pthread_create(&t->pt, NULL, wiiu_thread_trampoline, t);
    assert(rc == 0);
    return t;
}
void wiiu_thread_join(WiiuThread *t) {
    if (!t) return;
    pthread_join(t->pt, NULL);
    free(t);
}

uint64_t wiiu_time_ns(void) { return wut_mock_now_ns(); }
void wiiu_sleep_ns(uint64_t ns) {
    struct timespec req;
    req.tv_sec  = (time_t)(ns / 1000000000ull);
    req.tv_nsec = (long)(ns % 1000000000ull);
    nanosleep(&req, NULL);
}

void *wiiu_mem1_alloc(size_t sz, size_t align) {
    (void)align;
    return calloc(1, sz ? sz : 16u);
}
void   wiiu_mem1_free(void *p) { free(p); }
size_t wiiu_mem1_free_bytes(void) { return 32u * 1024u * 1024u; }

void *wiiu_mem2_alloc(size_t sz, size_t align) {
    (void)align;
    return calloc(1, sz ? sz : 16u);
}
void   wiiu_mem2_free(void *p) { free(p); }
size_t wiiu_mem2_free_bytes(void) { return 512u * 1024u * 1024u; }
void  *wiiu_mem2_rt_alloc(size_t sz, size_t align) { (void)sz; (void)align; return NULL; }
void   wiiu_mem2_rt_free(void *p) { (void)p; }
bool   wiiu_mem2_rt_owns(const void *p) { (void)p; return false; }
void   gx2_shaders_forget_program(const struct NvnProgram *np) { (void)np; }
size_t gx2_tex_mem2_bytes(void) { return 0u; }
size_t gx2_tex_mem2_budget_bytes(void) { return 12u * 1024u * 1024u; }

void wiiu_log(const char *fmt, ...) { (void)fmt; }
void wiiu_log_flush(void) {}
void wiiu_log_flush_sync(void) {}
void wiiu_log_set_perf_counters(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    (void)a; (void)b; (void)c; (void)d;
}
void wiiu_log_set_gpu_diag(uint64_t a, uint32_t b, uint32_t c, uint64_t d, uint64_t e,
                           uint64_t f, uint64_t g, uint32_t h, uint32_t i) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i;
}
void rt_fatal_trace(void) { abort(); }
void vi_notify_vsync(void) {}
void fs_get_rom_stats(uint32_t *a, uint32_t *b) { if (a) *a = 0; if (b) *b = 0; }
void fs_wiiu_trim_save_cache(void) {}
void kernel_prof_on_frame(uint64_t f) { (void)f; }
void acnh_render_trace_frame(uint32_t d) { (void)d; }
void acnh_perf_on_frame_end(uint64_t a, uint32_t b, uint64_t c) { (void)a; (void)b; (void)c; }
void acnh_perf_log_stats(void) {}

// ---- Mock GX2 GPU timestamps (atomic so Core-0 flush & Core-1/2 wait_seq are TSan-clean)
static int64_t s_mock_ts_submitted = 0;
static int64_t s_mock_ts_retired   = 0;

void GX2Flush(void) {
    int64_t next = __atomic_add_fetch(&s_mock_ts_submitted, 1, __ATOMIC_ACQ_REL);
    // Retire with slight lag (2 behind) to exercise GX2WaitTimeStamp + eviction paths
    if (next > 2) {
        int64_t cur = __atomic_load_n(&s_mock_ts_retired, __ATOMIC_ACQUIRE);
        while (cur < next - 2 &&
               !__atomic_compare_exchange_n(&s_mock_ts_retired, &cur, next - 2,
                                            false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
    }
}
void GX2DrawDone(void) {
    int64_t sub = __atomic_load_n(&s_mock_ts_submitted, __ATOMIC_ACQUIRE);
    int64_t cur = __atomic_load_n(&s_mock_ts_retired, __ATOMIC_ACQUIRE);
    while (cur < sub &&
           !__atomic_compare_exchange_n(&s_mock_ts_retired, &cur, sub,
                                        false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
}
OSTime GX2GetLastSubmittedTimeStamp(void) {
    return __atomic_load_n(&s_mock_ts_submitted, __ATOMIC_ACQUIRE);
}
OSTime GX2GetRetiredTimeStamp(void) {
    return __atomic_load_n(&s_mock_ts_retired, __ATOMIC_ACQUIRE);
}
void GX2WaitTimeStamp(OSTime target) {
    int64_t cur = __atomic_load_n(&s_mock_ts_retired, __ATOMIC_ACQUIRE);
    while (cur < target &&
           !__atomic_compare_exchange_n(&s_mock_ts_retired, &cur, target,
                                        false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
}
void GX2WaitForVsync(void) {}

// ---- Core-0 owned descriptor pool + texture lifecycle verification
// Under ASan, every NvnTexture is heap-allocated with malloc() and freed inside
// nvn_desc_apply_finalize_tex() on Core 0. If gx2_drain_desc_ops_to() ever reorders
// REG_TEX / ENQUEUE_BATCH / FINALIZE_TEX, Core 0 will dereference a freed NvnTexture
// and immediately crash with an ASan heap-use-after-free!
#define TEX_MAGIC_ALIVE 0x544558414C495645ull
#define TEX_MAGIC_FREED 0xDEADDEADDEADDEADull
#define TEST_POOL_SLOTS 64

static NvnDescPool  s_tex_pool;
static NvnTexEntry  s_tex_entries[TEST_POOL_SLOTS];

// Core-0 only counters
static uint64_t s_core0_reg_tex_ops      = 0ull;
static uint64_t s_core0_finalize_tex_ops = 0ull;
static uint64_t s_core0_batch_execs      = 0ull;
static uint64_t s_core0_sync_fn_execs    = 0ull;
static uint64_t s_core0_live_textures    = 0ull;

// Each producer owns a disjoint range of descriptor slots so its own
// REG_TEX -> ENQUEUE_BATCH -> FINALIZE_TEX sequence is strictly ordered in FIFO order.
void nvn_desc_apply_reg_tex(NvnDescPool *pool, int id, NvnTexture *tex,
                            const NvnTextureView *view, bool has_view) {
    (void)view; (void)has_view;
    assert(OSGetCurrentThread() == g_gx2.owner_thread);
    assert(pool == &s_tex_pool);
    assert(id >= 0 && id < TEST_POOL_SLOTS);
    assert(tex != NULL);
    assert(tex->debug_id == TEX_MAGIC_ALIVE);
    NvnTexEntry *entries = (NvnTexEntry *)pool->entries;
    entries[id].tex = tex;
    tex->pool_refs++;
    s_core0_reg_tex_ops++;
    s_core0_live_textures++;
}

void nvn_desc_apply_reg_smp(NvnDescPool *pool, int id, const NvnSamplerDesc *src) {
    (void)pool; (void)id; (void)src;
}

void nvn_desc_apply_finalize_tex(NvnTexture *tex) {
    assert(OSGetCurrentThread() == g_gx2.owner_thread);
    assert(tex != NULL);
    assert(tex->debug_id == TEX_MAGIC_ALIVE);
    int slot = tex->tracked_idx;
    assert(slot >= 0 && slot < TEST_POOL_SLOTS);
    NvnTexEntry *entries = (NvnTexEntry *)s_tex_pool.entries;
    if (entries[slot].tex == tex) {
        entries[slot].tex = NULL;
    }
    tex->debug_id = TEX_MAGIC_FREED;
    free(tex); // Real heap free under ASan!
    s_core0_finalize_tex_ops++;
    s_core0_live_textures--;
}

void nvn_desc_apply_finalize_tex_pool(NvnDescPool *pool) { (void)pool; }
void nvn_desc_apply_finalize_smp_pool(NvnDescPool *pool) { (void)pool; }

void nvn_cmdbuf_on_submit(const uint64_t *handles, int count, uint64_t batch_seq) {
    (void)handles; (void)count; (void)batch_seq;
}
void nvn_cmdbuf_trim_overflow(uint64_t done_seq, uint64_t frame_count) {
    (void)done_seq; (void)frame_count;
}

void gx2_replay_execute_batch_direct(const uint64_t *handles, int count) {
    assert(OSGetCurrentThread() == g_gx2.owner_thread);
    NvnTexEntry *entries = (NvnTexEntry *)s_tex_pool.entries;
    for (int i = 0; i < count; i++) {
        uint64_t h = handles[i];
        int slot = (int)(h & 0xFFFFu);
        uint32_t expected_gen = (uint32_t)(h >> 16);
        assert(slot >= 0 && slot < TEST_POOL_SLOTS);
        NvnTexture *tex = entries[slot].tex;
        // MUST still be alive! REG_TEX happened before ENQUEUE_BATCH, and FINALIZE_TEX
        // was enqueued AFTER ENQUEUE_BATCH so desc_tail MUST NOT have drained FINALIZE_TEX yet!
        assert(tex != NULL);
        assert(tex->debug_id == TEX_MAGIC_ALIVE);
        assert(tex->width == expected_gen);
        tex->height++; // touch memory inside NvnTexture on Core 0
    }
    s_core0_batch_execs++;
}

void gx2_textures_init(void) {}
void gx2_textures_shutdown(void) {
    // Clean up any textures still bound in pool at shutdown
    NvnTexEntry *entries = (NvnTexEntry *)s_tex_pool.entries;
    for (int i = 0; i < TEST_POOL_SLOTS; i++) {
        if (entries[i].tex) {
            assert(entries[i].tex->debug_id == TEX_MAGIC_ALIVE);
            entries[i].tex->debug_id = TEX_MAGIC_FREED;
            free(entries[i].tex);
            entries[i].tex = NULL;
            s_core0_live_textures--;
        }
    }
}
Gx2TexBackend *gx2_tex_get_or_create(NvnTexture *t, bool for_rt) { (void)t; (void)for_rt; return NULL; }
void gx2_tex_flush_pending_uploads(void) {}
void gx2_tex_reap_deferred(void) {}
void gx2_tex_trim_mem2_budget(void) {}
void gx2_destroy_tex_backend_on_owner(Gx2TexBackend *b) { free(b); }
void gx2_destroy_sampler_backend_on_owner(void *sb) { free(sb); }
void gx2_shaders_init(const char *p) { (void)p; }
void gx2_shaders_shutdown(void) {}
Gx2ShaderProg *gx2_shader_get_cas(void) { return NULL; }
GX2FetchShader *gx2_fetch_shader_get_fs_tri(void) { return NULL; }
void gx2_compute_init(void) {}
void gx2_compute_shutdown(void) {}
void gx2_replay_init(void) {}
void gx2_replay_shutdown(void) {}
void gx2_replay_end_active_pass(void) {}
void gx2_replay_invalidate_state_cache(void) {}
void gx2_replay_forget_program(const NvnProgram *p) { (void)p; }
void gx2_replay_flip_ubo_ring(void) {}
void gx2_replay_on_gpu_sync(void) {}

// ---- Synchronous RPC callback touching caller's stack-local struct
typedef struct SyncStackArg {
    uint64_t magic;
    uint32_t producer_id;
    uint32_t iter;
    uint32_t observed;
} SyncStackArg;

#define SYNC_STACK_MAGIC 0x53594E4341524731ull

static void test_sync_fn(void *p) {
    assert(OSGetCurrentThread() == g_gx2.owner_thread);
    SyncStackArg *a = (SyncStackArg *)p;
    assert(a->magic == SYNC_STACK_MAGIC);
    a->observed = a->iter ^ (a->producer_id * 0x9E3779B9u);
    s_core0_sync_fn_execs++;
}

// ---- Producer threads (Core 1 & Core 2)
typedef struct ProducerCtx {
    uint32_t id;
    uint32_t iters;
    int      slot_base;
    int      slot_count;
} ProducerCtx;

static void *producer_main(void *arg) {
    ProducerCtx *ctx = (ProducerCtx *)arg;
    for (uint32_t i = 0; i < ctx->iters; i++) {
        int slot = ctx->slot_base + (int)(i % (uint32_t)ctx->slot_count);
        uint32_t gen = (ctx->id << 24) | (i + 1u);

        NvnTexture *tex = (NvnTexture *)calloc(1, sizeof(NvnTexture));
        assert(tex != NULL);
        tex->debug_id    = TEX_MAGIC_ALIVE;
        tex->tracked_idx = slot;
        tex->width       = gen;

        // 1. REG_TEX
        backend_desc_reg_tex(&s_tex_pool, slot, tex, NULL, false);

        // 2. ENQUEUE_BATCH referencing slot + expected gen
        uint64_t handle = ((uint64_t)gen << 16) | (uint64_t)(uint32_t)slot;
        gx2_enqueue_batch(&handle, 1);

        // 3. FINALIZE_TEX (Core 0 will free(tex) ONLY AFTER batch above runs!)
        backend_desc_finalize_tex(tex);

        // 4. Periodically exercise EXEC_ON_OWNER with stack-local arg + done flag
        if ((i & 31u) == 0u) {
            SyncStackArg sarg = {
                .magic       = SYNC_STACK_MAGIC,
                .producer_id = ctx->id,
                .iter        = i,
                .observed    = 0u,
            };
            gx2_exec_on_owner(test_sync_fn, &sarg);
            if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
                assert(sarg.observed == (i ^ (ctx->id * 0x9E3779B9u)));
            }
        }

        // 5. Periodically exercise backend_fence_seq + backend_wait_seq
        //    (including bursts of >64 fences to exercise evicted-slot fallback!)
        if ((i & 127u) == 63u) {
            uint64_t fseq = backend_fence_seq();
            if (fseq != 0ull) {
                backend_wait_seq(fseq);
            }
        }
        if ((i & 1023u) == 511u) {
            uint64_t first = backend_fence_seq();
            for (int k = 0; k < 70; k++) {
                (void)backend_fence_seq();
            }
            if (first != 0ull) {
                backend_wait_seq(first); // Exercises s_fence_ts[64] eviction fallback!
            }
        }
    }
    return NULL;
}

// Phase 2: Deterministically stress STOP_OWNER_FOR_RELEASE while TWO EXEC_ON_OWNER calls
// (one actively executing on Core 0, one queued behind it in s_fifo) are blocked in
// `while (!done && !s_owner_exited)` with stack-local `volatile bool done` and `SyncStackArg`.
// If callers woke prematurely on `rpc_shutdown`, Core 0 writing `*job->u.sync_fn.done = true`
// would immediately trigger ASan stack-use-after-return!
static pthread_mutex_t s_p2_mtx  = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  s_p2_cv   = PTHREAD_COND_INITIALIZER;
static bool            s_p2_in_job1  = false;
static bool            s_p2_release1 = false;

static void p2_job1_fn(void *p) {
    assert(OSGetCurrentThread() == g_gx2.owner_thread);
    SyncStackArg *a = (SyncStackArg *)p;
    assert(a->magic == SYNC_STACK_MAGIC);

    // Notify main() & r2 that Core 0 is actively executing Job 1 (r1 is waiting on stack `done`)
    pthread_mutex_lock(&s_p2_mtx);
    s_p2_in_job1 = true;
    pthread_cond_broadcast(&s_p2_cv);
    while (!s_p2_release1) {
        pthread_cond_wait(&s_p2_cv, &s_p2_mtx);
    }
    pthread_mutex_unlock(&s_p2_mtx);

    // Wait briefly so gx2_device_stop_owner_for_release() has already broadcast rpc_done_cv
    // and entered wiiu_thread_join() before Job 1 finishes and writes `*done = true`!
    wiiu_sleep_ns(1500000ull); // 1.5 ms
    a->observed = 0xCAFEBABEu;
}

static void p2_job2_fn(void *p) {
    // Should be skipped when rpc_shutdown is set, or run safely if reached earlier
    SyncStackArg *a = (SyncStackArg *)p;
    assert(a->magic == SYNC_STACK_MAGIC);
    a->observed = 0xBEEF0002u;
}

static void *p2_caller1_thread(void *arg) {
    uint32_t round = *(uint32_t *)arg;
    SyncStackArg sarg = {
        .magic       = SYNC_STACK_MAGIC,
        .producer_id = 1u,
        .iter        = round,
        .observed    = 0u,
    };
    gx2_exec_on_owner(p2_job1_fn, &sarg);
    assert(sarg.observed == 0xCAFEBABEu);
    return NULL;
}

static void *p2_caller2_thread(void *arg) {
    uint32_t round = *(uint32_t *)arg;
    pthread_mutex_lock(&s_p2_mtx);
    while (!s_p2_in_job1) {
        pthread_cond_wait(&s_p2_cv, &s_p2_mtx);
    }
    pthread_mutex_unlock(&s_p2_mtx);

    SyncStackArg sarg = {
        .magic       = SYNC_STACK_MAGIC,
        .producer_id = 2u,
        .iter        = round,
        .observed    = 0u,
    };
    gx2_exec_on_owner(p2_job2_fn, &sarg);
    return NULL;
}

int main(void) {
    memset(&s_tex_pool, 0, sizeof(s_tex_pool));
    memset(s_tex_entries, 0, sizeof(s_tex_entries));
    s_tex_pool.count   = TEST_POOL_SLOTS;
    s_tex_pool.entries = s_tex_entries;

    // ---- Phase 1: Heavy 12,000-iteration (6,000 x 2 producers) FIFO + desc ring + fence hammer
    gx2_device_init();

    ProducerCtx c1 = { .id = 1u, .iters = 6000u, .slot_base = 0,  .slot_count = 32 };
    ProducerCtx c2 = { .id = 2u, .iters = 6000u, .slot_base = 32, .slot_count = 32 };
    pthread_t t1, t2;
    assert(pthread_create(&t1, NULL, producer_main, &c1) == 0);
    assert(pthread_create(&t2, NULL, producer_main, &c2) == 0);
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);

    // Drain everything synchronously before verifying counters
    backend_drain_fifo();
    assert(s_core0_reg_tex_ops == 12000ull);
    assert(s_core0_batch_execs == 12000ull);
    assert(s_core0_finalize_tex_ops == 12000ull);
    assert(s_core0_live_textures == 0ull);
    assert(s_core0_sync_fn_execs > 0ull);

    // Clean stop via real gx2_device_stop_owner_for_release() + gx2_device_shutdown()
    gx2_device_stop_owner_for_release();
    gx2_device_shutdown();

    // ---- Phase 2: Mid-flight STOP_OWNER_FOR_RELEASE while TWO EXEC_ON_OWNER calls hold stack `done`
    for (uint32_t round = 0; round < 10u; round++) {
        s_p2_in_job1  = false;
        s_p2_release1 = false;
        gx2_device_init();

        pthread_t r1, r2;
        assert(pthread_create(&r1, NULL, p2_caller1_thread, &round) == 0);
        assert(pthread_create(&r2, NULL, p2_caller2_thread, &round) == 0);

        // Wait until Job 1 is actively executing on Core 0
        pthread_mutex_lock(&s_p2_mtx);
        while (!s_p2_in_job1) {
            pthread_cond_wait(&s_p2_cv, &s_p2_mtx);
        }
        pthread_mutex_unlock(&s_p2_mtx);

        // Wait until r2 has published Job 2 into s_fifo (fifo_tail == 2) and entered cond_wait
        while (__atomic_load_n(&g_gx2.fifo_tail, __ATOMIC_ACQUIRE) < 2u) {
            wiiu_sleep_ns(50000ull);
        }
        // Briefly acquire/release rpc_mtx so r2 has definitely entered wiiu_cond_wait(rpc_done_cv)
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);

        // Unblock Job 1 (which sleeps 1.5ms) and immediately trigger STOP_OWNER_FOR_RELEASE!
        pthread_mutex_lock(&s_p2_mtx);
        s_p2_release1 = true;
        pthread_cond_broadcast(&s_p2_cv);
        pthread_mutex_unlock(&s_p2_mtx);

        gx2_device_stop_owner_for_release();
        pthread_join(r1, NULL);
        pthread_join(r2, NULL);
        gx2_device_shutdown();
    }

    printf("PASS test_gx2_fifo_desc_uaf: reg=%llu batch=%llu finalize=%llu sync_fn=%llu live=%llu shutdown_rounds=10\n",
           (unsigned long long)s_core0_reg_tex_ops,
           (unsigned long long)s_core0_batch_execs,
           (unsigned long long)s_core0_finalize_tex_ops,
           (unsigned long long)s_core0_sync_fn_execs,
           (unsigned long long)s_core0_live_textures);
    return 0;
}
