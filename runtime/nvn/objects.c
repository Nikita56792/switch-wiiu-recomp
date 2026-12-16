// 100% Big-Endian safe NVN objects, builders, pools, shaders, window, and state objects.
// Exposes nvn_register_all() and nvn_lookup_proc() for nvn_boot.c / nvnDeviceGetProcAddress.
#include <stdlib.h>
#include <string.h>

#ifdef __WIIU__
#include <coreinit/fastmutex.h>
#endif

#include "acnh_bot.h"
#include "kernel.h"
#include "nvn.h"

#define A(i)            NVN_A(i)
#define AF(i)           NVN_AF(i)
#define RET(v)          NVN_RET(v)
#define RETF(f)         NVN_RETF(f)
#define HOST(T, g)      NVN_HOST_C(T, c, (g))
#define SET_HOST(g, p)  NVN_SET_HOST(g, p)

#define NVN_FN(name)     static void hle_##name(Cpu * __restrict c)
#define NVN_PUB_FN(name) void hle_##name(Cpu * __restrict c)

static uint64_t   s_next_debug_id = 1;
volatile uint32_t g_nvn_window_origin      = 0u;
volatile uint32_t g_nvn_depth_mode         = 0u;
volatile uint32_t g_nvn_tex_pool_write_gen = 2u; // even = idle, odd = writer active
volatile uint32_t g_nvn_smp_pool_write_gen = 2u; // even = idle, odd = writer active
volatile uint32_t g_nvn_has_no_access_pool = 0u; // R3a: 1 iff any CPU_NO_ACCESS pool initialized
#ifdef __WIIU__
static OSFastMutex s_pool_lock;
static OSFastMutex s_vpool_lock;
static bool        s_locks_inited = false;
// Wave Q17: Weak fallback for Core-1 active wait accounting (strong def in acnh_perf_hooks.c; 0 undef weak relocs!)
__attribute__((weak)) void acnh_c1_record_wait_ns(uint64_t dt_ns) {
    (void)dt_ns;
}
#else
static WiiuMutex  *s_pool_lock    = NULL;
static WiiuMutex  *s_vpool_lock   = NULL;
#endif

volatile uint64_t g_nvn_presents         = 0;
volatile uint32_t g_nvn_frame_draws      = 0;
volatile uint32_t g_nvn_last_frame_draws = 0;
volatile int      g_present_interval     = 2;

static inline void ensure_locks(void) {
#ifdef __WIIU__
    if (!s_locks_inited) {
        OSFastMutex_Init(&s_pool_lock,  "nvn_pool");
        OSFastMutex_Init(&s_vpool_lock, "nvn_vpool");
        s_locks_inited = true;
    }
#else
    if (!s_pool_lock)  s_pool_lock  = wiiu_mutex_create();
    if (!s_vpool_lock) s_vpool_lock = wiiu_mutex_create();
#endif
}

static inline void pool_mtx_lock(void) {
    ensure_locks();
#ifdef __WIIU__
    OSFastMutex_Lock(&s_pool_lock);
#else
    wiiu_mutex_lock(s_pool_lock);
#endif
}

static inline void pool_mtx_unlock(void) {
#ifdef __WIIU__
    if (s_locks_inited) OSFastMutex_Unlock(&s_pool_lock);
#else
    if (s_pool_lock) wiiu_mutex_unlock(s_pool_lock);
#endif
}

static inline void vpool_mtx_lock(void) {
    ensure_locks();
#ifdef __WIIU__
    OSFastMutex_Lock(&s_vpool_lock);
#else
    wiiu_mutex_lock(s_vpool_lock);
#endif
}

static inline void vpool_mtx_unlock(void) {
#ifdef __WIIU__
    if (s_locks_inited) OSFastMutex_Unlock(&s_vpool_lock);
#else
    if (s_vpool_lock) wiiu_mutex_unlock(s_vpool_lock);
#endif
}

static inline bool pool_mtx_ready(void) {
#ifdef __WIIU__
    return s_locks_inited;
#else
    return s_pool_lock != NULL;
#endif
}

static inline uint32_t ppc_xchg_u32(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    uint32_t old;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   stwcx. %3, 0, %2\n"
        "   bne-   1b\n"
        "   isync\n"
        : "=&r"(old), "+m"(*ptr)
        : "r"(ptr), "r"(val)
        : "cc", "memory");
    return old;
#else
    return __atomic_exchange_n(ptr, val, __ATOMIC_RELAXED);
#endif
}

void nvn_pool_lock(void)   { pool_mtx_lock(); }
void nvn_pool_unlock(void) { pool_mtx_unlock(); }

uint32_t nvn_window_origin(void) { return g_nvn_window_origin; }
uint32_t nvn_depth_mode(void)    { return g_nvn_depth_mode; }

uint64_t nvn_shader_code_hash(const uint8_t *code, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        h ^= code[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

uint64_t nvn_shader_stage_hash(const NvnShaderStage *s) {
    if (!s || !s->code_addr) return 0;
    const uint8_t *code = (const uint8_t *)g_cptr(s->code_addr);
    // Offline-stripped Maxwell microcode stub ("WUSH" @ +0x04, "HSUW" @ +0x18):
    // preserves original 64-bit FNV-1a hash @ +0x08 while reclaiming ~20-30 MiB of Wii U MEM2.
    if (le_ld32(code + 0x04) == 0x57555348u && le_ld32(code + 0x18) == 0x48535557u) {
        return le_ld64(code + 0x08);
    }
    if (!s->const_offset) return 0;
    return nvn_shader_code_hash(code, (size_t)s->const_offset + (size_t)s->const_size);
}

// ================================================================== device
static uint32_t device_integer(uint32_t which) {
    static const uint32_t v[] = {
        [0] = 53, [1] = 400,           // API version 53.400 (ACNH checks >= 53.312)
        [2] = 14, [3] = 65536, [4] = 256, [5] = 8, [6] = 16, [7] = 4, [8] = 16, [9] = 32,
        [10] = 16, [11] = 4, [12] = 4, [13] = 4, [14] = 16, [15] = 32, [16] = 32,
        [17] = 256, [18] = 256,        // reserved texture / sampler descriptors
        [19] = 4, [20] = 8, [21] = 0x10000, [22] = 0x1000,
        [23] = 256, [24] = 256, [25] = 4096, [26] = 0x20000, [27] = 16,
        [28] = 1536, [29] = 1024, [30] = 64, [31] = 1536,
        [32] = 0x7FFFFFFFu, [33] = 65535, [34] = 65535,
        [35] = 8, [36] = 1048576, [37] = 4096, [38] = 16, [39] = 0x10000,
        [40] = 1, [41] = 1, [42] = 1,  // min/max filtering, stencil8, ASTC
        [43] = 0x40000, [44] = 15, [45] = 2048,
        [46] = 1, [47] = 5, [48] = 1, [49] = 15,
        [50] = 256, [51] = 1, [52] = 0, [53] = 0, [54] = 0, [55] = 256, [56] = 1, [57] = 32,
        [58] = 1, [59] = 1, [60] = 1, [61] = 1, [62] = 1, [63] = 1, [64] = 1,
    };
    return which < (sizeof v / sizeof *v) ? v[which] : 0;
}

NVN_FN(nvnDeviceBuilderSetDefaults) { g_st32(A(0), 0); }
NVN_FN(nvnDeviceBuilderSetFlags)    { g_st32(A(0), (uint32_t)A(1)); }
NVN_FN(nvnDeviceBuilderGetFlags)    { RET(g_ld32(A(0))); }

NVN_FN(nvnDeviceInitialize) {
    static bool s_once = false;
    ensure_locks();
    if (!s_once) {
        s_once = true;
        backend_init();
    }
    LOG("[nvn] device initialized (Wii U GX2 backend)\n");
    RET(1);
}
NVN_FN(nvnDeviceFinalize)      { (void)c; }
NVN_FN(nvnDeviceSetDebugLabel) { (void)c; }
NVN_FN(nvnDeviceGetInteger)    {
    if (A(2)) g_st32(A(2), device_integer((uint32_t)A(1)));
}
NVN_FN(nvnDeviceGetProcAddress) {
    const char *name = A(1) ? (const char *)g_cptr(A(1)) : NULL;
    if (!name || !*name) { RET(0); return; }
    HostFn fn = nvn_lookup_proc(name);
    if (!fn) {
        LOG("[nvn] GetProcAddress: unresolved '%s'\n", name);
        RET(0);
        return;
    }
    RET(hle_register(name, fn));
}
NVN_FN(nvnDeviceGetCurrentTimestampInNanoseconds) { RET(rt_game_ns()); }
NVN_FN(nvnDeviceGetTimestampInNanoseconds) {
    // 614.4 MHz Switch GPU ticks -> ns without __uint128_t (PPC32 portable)
    uint64_t ticks = A(1) ? g_ld64(A(1) + 8u) : 0;
    uint64_t ns    = (ticks / 384ull) * 625ull + ((ticks % 384ull) * 625ull) / 384ull;
    RET(ns);
}
NVN_FN(nvnDeviceSetIntermediateShaderCache) { (void)c; }
NVN_PUB_FN(nvnDeviceGetTextureHandle)           { RET((A(1) & 0xFFFFFull) | ((A(2) & 0xFFFull) << 20)); }
NVN_FN(nvnDeviceGetTexelFetchHandle)        { RET(A(1) & 0xFFFFFull); }
NVN_FN(nvnDeviceGetImageHandle)             { RET(A(1) & 0xFFFFFull); }
NVN_FN(nvnDeviceGetSeparateTextureHandle)   { RET(A(1) & 0xFFFFFull); }
NVN_FN(nvnDeviceGetSeparateSamplerHandle)   { RET((A(1) & 0xFFFull) << 20); }
NVN_FN(nvnDeviceInstallDebugCallback)       { (void)c; }
NVN_FN(nvnDeviceGenerateDebugDomainId)      { RET(1); }
NVN_FN(nvnDeviceSetWindowOriginMode) {
    uint32_t v = (uint32_t)A(1);
    __atomic_store_n(&g_nvn_window_origin, v, __ATOMIC_RELEASE);
    LOG("[nvn] window origin mode %u\n", v);
}
NVN_FN(nvnDeviceGetWindowOriginMode) { RET(g_nvn_window_origin); }
NVN_FN(nvnDeviceSetDepthMode) {
    uint32_t v = (uint32_t)A(1);
    __atomic_store_n(&g_nvn_depth_mode, v, __ATOMIC_RELEASE);
    LOG("[nvn] depth mode %u\n", v);
}
NVN_FN(nvnDeviceGetDepthMode)             { RET(g_nvn_depth_mode); }
NVN_FN(nvnDeviceRegisterFastClearColor)   { RET(1); }
NVN_FN(nvnDeviceRegisterFastClearColori)  { RET(1); }
NVN_FN(nvnDeviceRegisterFastClearColorui) { RET(1); }
NVN_FN(nvnDeviceRegisterFastClearDepth)   { RET(1); }
NVN_FN(nvnDeviceApplyDeferredFinalizes)   { (void)c; }
NVN_FN(nvnDeviceFinalizeCommandHandle)    { (void)c; }
NVN_FN(nvnDeviceIsExternalDebuggerAttached) { RET(0); }
NVN_FN(nvnDeviceWalkDebugDatabase)        { (void)c; }

// ================================================================== queue
// QueueBuilder guest layout:
//   device@0 flags@8 cmd@0xC compute@0x10 control@0x14 mem@0x18 memsize@0x20 flush@0x28 priority@0x2C
NVN_FN(nvnQueueBuilderSetDevice) { g_st64(A(0) + 0x00, A(1)); }
NVN_FN(nvnQueueBuilderSetDefaults) {
    g_zero(A(0), 0x30);
    g_st32(A(0) + 0x0C, 0x10000u);
    g_st32(A(0) + 0x10, 0x40000u);
    g_st32(A(0) + 0x14, 0x04000u);
    g_st32(A(0) + 0x28, 0x08000u);
    g_st32(A(0) + 0x2C, 1u);
}
NVN_FN(nvnQueueBuilderSetFlags)                 { g_st32(A(0) + 0x08, (uint32_t)A(1)); }
NVN_FN(nvnQueueBuilderSetCommandMemorySize)     { g_st32(A(0) + 0x0C, (uint32_t)A(1)); }
NVN_FN(nvnQueueBuilderSetComputeMemorySize)     { g_st32(A(0) + 0x10, (uint32_t)A(1)); }
NVN_FN(nvnQueueBuilderSetControlMemorySize)     { g_st32(A(0) + 0x14, (uint32_t)A(1)); }
NVN_FN(nvnQueueBuilderSetQueueMemory)           { g_st64(A(0) + 0x18, A(1)); g_st64(A(0) + 0x20, A(2)); }
NVN_FN(nvnQueueBuilderSetCommandFlushThreshold) { g_st32(A(0) + 0x28, (uint32_t)A(1)); }
NVN_FN(nvnQueueBuilderSetQueuePriority)         { g_st32(A(0) + 0x2C, (uint32_t)A(1)); }
NVN_FN(nvnQueueBuilderGetDevice)                { RET(g_ld64(A(0) + 0x00)); }
NVN_FN(nvnQueueBuilderGetFlags)                 { RET(g_ld32(A(0) + 0x08)); }
NVN_FN(nvnQueueBuilderGetCommandMemorySize)     { if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x0C)); RET(1); }
NVN_FN(nvnQueueBuilderGetComputeMemorySize)     { if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x10)); RET(1); }
NVN_FN(nvnQueueBuilderGetControlMemorySize)     { if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x14)); RET(1); }
NVN_FN(nvnQueueBuilderGetCommandFlushThreshold) { if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x28)); RET(1); }
NVN_FN(nvnQueueBuilderGetQueuePriority)         { RET(g_ld32(A(0) + 0x2C)); }
NVN_FN(nvnQueueBuilderGetMemorySize)            { RET(0x10000u); }
NVN_FN(nvnQueueBuilderGetQueueMemorySize)       { RET(g_ld64(A(0) + 0x20)); }
NVN_FN(nvnQueueBuilderGetMemory)                { RET(g_ld64(A(0) + 0x18)); }

NVN_FN(nvnQueueInitialize) {
    static uint32_t s_queue_init_logs;
    uint32_t n = __atomic_fetch_add(&s_queue_init_logs, 1u, __ATOMIC_RELAXED);
    if (n < 8u) LOG("[nvn/queue] init queue=%08x builder=%08x\n", (unsigned)A(0), (unsigned)A(1));
    RET(1);
}
NVN_FN(nvnQueueFinalize)                 { (void)c; }
NVN_FN(nvnQueueSetDebugLabel)            { (void)c; }
NVN_FN(nvnQueueGetError)                 { (void)c; RET(0); }
NVN_FN(nvnQueueGetTotalCommandMemoryUsed){ (void)c; RET(0); }
NVN_FN(nvnQueueGetTotalControlMemoryUsed){ (void)c; RET(0); }
NVN_FN(nvnQueueGetTotalComputeMemoryUsed){ (void)c; RET(0); }
NVN_FN(nvnQueueResetMemoryUsageCounts)   { (void)c; }

NVN_FN(nvnQueueSubmitCommands) {
    // Diagnostic only: record each of the first eight distinct queue identities once.
    // This distinguishes actual multi-queue state inheritance from mutable-data bugs.
    static uint32_t s_submit_queues[8];
    uint32_t qid = (uint32_t)A(0);
    for (uint32_t qi = 0u; qid && qi < 8u; qi++) {
        uint32_t seen = __atomic_load_n(&s_submit_queues[qi], __ATOMIC_RELAXED);
        if (seen == qid) break;
        if (!seen) {
            uint32_t empty = 0u;
            if (__atomic_compare_exchange_n(&s_submit_queues[qi], &empty, qid, false,
                                            __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
                LOG("[nvn/queue] submit queue=%08x index=%u count=%u\n", qid,
                    (unsigned)qi, (unsigned)A(1));
                break;
            }
            if (empty == qid) break;
        }
    }
    int n = (int)A(1);
    uint64_t handles_ga = A(2);
    if (n <= 0 || !handles_ga) return;
    if (n == 1) {
        uint64_t handle = g_ld64(handles_ga);
        if (handle) {
            backend_execute(handle);
        }
        return;
    }
    uint64_t batch[32];
    int pos = 0;
    while (pos < n) {
        int chunk = n - pos;
        if (chunk > 32) chunk = 32;
        int valid = 0;
        for (int i = 0; i < chunk; i++) {
            uint64_t h = g_ld64(handles_ga + (uint64_t)(pos + i) * 8ull);
            if (h) batch[valid++] = h;
        }
        if (valid > 0) {
            backend_execute_batch(batch, valid);
        }
        pos += chunk;
    }
}
NVN_FN(nvnQueueFlush)  { (void)c; backend_flush(); }
NVN_FN(nvnQueueFinish) {
    (void)c;
    KThread *kt = kernel_current_thread();
    bool prev_sleep = kt ? kt->sleeping : false;
    if (kt) kt->sleeping = true;
    backend_sync();
    if (kt) kt->sleeping = prev_sleep;
}

static NvnSync *sync_of(uint64_t guest) {
    NvnSync *s = NVN_HOST(NvnSync, guest);
    if (!s) {
        s = (NvnSync *)calloc(1, sizeof *s);
        SET_HOST(guest, s);
    }
    return s;
}

NVN_FN(nvnQueueFenceSync) {
    NvnSync *s = sync_of(A(1));
    s->signaled  = 1;
    s->seq       = backend_fence_seq();
    s->batch_seq = 0ull;
    __atomic_store_n(&s->pending, 0u, __ATOMIC_RELEASE);
}
void nvn_sync_mark_pending(uint64_t guest) {
    if (!guest) return;
    NvnSync *s = sync_of(guest);
    s->signaled  = 0;
    s->seq       = 0ull;
    s->batch_seq = 0ull;
    __atomic_store_n(&s->pending, 1u, __ATOMIC_RELEASE);
}
void nvn_sync_set_batch_seq(uint64_t guest, uint64_t batch_seq) {
    if (!guest || !batch_seq) return;
    NvnSync *s = NVN_HOST(NvnSync, guest);
    if (!s) return;
    if (__atomic_load_n(&s->pending, __ATOMIC_ACQUIRE)) {
        s->batch_seq = batch_seq;
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
}
void nvn_sync_set_seq(uint64_t guest, uint64_t seq) {
    if (!guest) return;
    NvnSync *s = sync_of(guest);
    s->signaled  = 1;
    s->seq       = seq;
    s->batch_seq = 0ull;
    __atomic_store_n(&s->pending, 0u, __ATOMIC_RELEASE);
}
void nvn_sync_signal(uint64_t guest) {
    if (!guest) return;
    NvnSync *s = sync_of(guest);
    s->signaled  = 1;
    s->seq       = 0ull;
    s->batch_seq = 0ull;
    __atomic_store_n(&s->pending, 0u, __ATOMIC_RELEASE);
}
NVN_FN(nvnQueueWaitSync) { (void)c; RET(1); }

// ================================================================== sync / event
NVN_FN(nvnSyncInitialize) { SET_HOST(A(0), calloc(1, sizeof(NvnSync))); RET(1); }
NVN_FN(nvnSyncFinalize) {
    NvnSync *s = HOST(NvnSync, A(0));
    if (s) {
        if (__atomic_load_n(&s->pending, __ATOMIC_ACQUIRE)) {
            backend_drain_fifo();
        }
        free(s);
    }
    SET_HOST(A(0), NULL);
}
NVN_FN(nvnSyncSetDebugLabel) { (void)c; }
NVN_FN(nvnSyncWait) {
    NvnSync *s = sync_of(A(0));
    uint64_t timeout = A(1);
    if (timeout == 0ull) {
        // A recorded fence is pending until replay publishes its actual GPU
        // sequence. CPU batch completion (or an unsubmitted batch) cannot signal it.
        if (__atomic_load_n(&s->pending, __ATOMIC_ACQUIRE)) { RET(2); return; }
        uint64_t seq = s->seq;
        if (seq && !backend_seq_is_done(seq)) { RET(2); return; }
        RET(0);
        return;
    }
    KThread *kt = kernel_current_thread();
    bool prev_sleep = kt ? kt->sleeping : false;
    uint64_t start_ns = wiiu_time_ns();
    uint32_t stuck_sleeps = 0u;
    while (__atomic_load_n(&s->pending, __ATOMIC_ACQUIRE)) {
#ifdef __WIIU__
        if (__builtin_expect(__atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0, 0)) {
            if (kt) kt->sleeping = prev_sleep;
            RET(2);
            return;
        }
#endif
        if (kt) kt->sleeping = true;
        uint64_t target = s->batch_seq;
        if (target && target > backend_batch_done_seq()) {
            backend_wait_batch_seq(target);
        } else {
            // No batch has published the fence yet (batch_seq == 0 unsubmitted cmdbuf fence,
            // or batch already retired without signaling). Never treat global submit==done==0
            // as completion, and bound infinite waits so an unsubmitted fence cannot hang forever.
#ifdef __WIIU__
            bool is_main = (kt != NULL && (kt->is_main || kt->id <= 1ull));
            uint64_t t_sl0 = is_main ? wiiu_time_ns() : 0ull;
            wiiu_sleep_ns(100000ull);
            if (is_main) {
                uint64_t t_sl1 = wiiu_time_ns();
                if (t_sl1 > t_sl0) {
                    acnh_c1_record_wait_ns(t_sl1 - t_sl0);
                }
            }
#else
            wiiu_sleep_ns(100000ull);
#endif
            stuck_sleeps++;
            if (timeout == ~0ull) {
                if (stuck_sleeps == 10000u) {
                    LOG("[nvn] nvnSyncWait: pending fence unresolved after ~1s (sync=0x%llx batch_seq=%llu done=%llu)\n",
                        (unsigned long long)A(0), (unsigned long long)target,
                        (unsigned long long)backend_batch_done_seq());
                } else if (stuck_sleeps >= 50000u && __atomic_load_n(&s->pending, __ATOMIC_ACQUIRE)) {
                    LOG("[nvn] nvnSyncWait: breaking stuck unsubmitted/orphaned fence after ~5s (sync=0x%llx batch_seq=%llu done=%llu)\n",
                        (unsigned long long)A(0), (unsigned long long)target,
                        (unsigned long long)backend_batch_done_seq());
                    if (kt) kt->sleeping = prev_sleep;
                    RET(2);
                    return;
                }
            }
        }
        if (timeout != ~0ull && wiiu_time_ns() - start_ns >= timeout &&
            __atomic_load_n(&s->pending, __ATOMIC_ACQUIRE)) {
            if (kt) kt->sleeping = prev_sleep;
            RET(2);
            return;
        }
    }
#ifdef __WIIU__
    if (__builtin_expect(__atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0, 0)) {
        if (kt) kt->sleeping = prev_sleep;
        RET(2);
        return;
    }
#endif
    // The pending acquire pairs with nvn_sync_set_seq's release publication.
    // Load the GPU sequence AFTER any CPU batch wait, not its earlier zero value.
    uint64_t seq = s->seq;
    if (seq && !backend_seq_is_done(seq)) {
        if (kt) kt->sleeping = true;
        backend_wait_seq(seq);
    }
    if (kt) kt->sleeping = prev_sleep;
    RET(0);
}

NVN_FN(nvnSyncCreateGLSync)               { (void)c; RET(0); }
NVN_FN(nvnSyncInitializeFromFencedGLSync) { (void)c; RET(0); }

// EventBuilder: pool@0 offset@8; Event: storage_ga@0 pool@8 offset@16
NVN_FN(nvnEventBuilderSetDefaults)     { g_st64(A(0) + 0, 0); g_st64(A(0) + 8, 0); }
NVN_FN(nvnEventBuilderSetStorage)      { g_st64(A(0) + 0, A(1)); g_st64(A(0) + 8, A(2)); }
NVN_FN(nvnEventBuilderGetStorage)      { RET(g_ld64(A(0) + 0)); }
NVN_FN(nvnEventBuilderGetMemoryPool)   { RET(g_ld64(A(0) + 0)); }
NVN_FN(nvnEventBuilderGetMemoryOffset) { RET(g_ld64(A(0) + 8)); }
NVN_FN(nvnEventInitialize) {
    uint64_t pool_ga = g_ld64(A(1) + 0);
    uint64_t off     = g_ld64(A(1) + 8);
    NvnPool *p       = HOST(NvnPool, pool_ga);
    g_st64(A(0) + 0,  p ? (p->storage + off) : off);
    g_st64(A(0) + 8,  pool_ga);
    g_st64(A(0) + 16, off);
    RET(1);
}
NVN_FN(nvnEventFinalize)        { (void)c; }
NVN_FN(nvnEventGetValue)        { uint64_t ea = g_ld64(A(0)); RET(ea ? g_ld32(ea) : 0); }
NVN_FN(nvnEventSignal)          { uint64_t ea = g_ld64(A(0)); if (ea) g_st32(ea, (uint32_t)A(2)); }
NVN_FN(nvnEventGetMemoryPool)   { RET(g_ld64(A(0) + 8)); }
NVN_FN(nvnEventGetMemoryOffset) { RET(g_ld64(A(0) + 16)); }

// ================================================================== memory pools
// MemoryPoolBuilder: device@0 flags@8 storage@0x10 size@0x18
NVN_FN(nvnMemoryPoolBuilderSetDevice)   { g_st64(A(0) + 0x00, A(1)); }
NVN_FN(nvnMemoryPoolBuilderSetDefaults) { g_zero(A(0), 0x20); g_st32(A(0) + 0x08, 0x9u); }
NVN_FN(nvnMemoryPoolBuilderSetFlags)    { g_st32(A(0) + 0x08, (uint32_t)A(1)); }
NVN_FN(nvnMemoryPoolBuilderSetStorage)  { g_st64(A(0) + 0x10, A(1)); g_st64(A(0) + 0x18, A(2)); }
NVN_FN(nvnMemoryPoolBuilderGetDevice)   { RET(g_ld64(A(0) + 0x00)); }
NVN_FN(nvnMemoryPoolBuilderGetFlags)    { RET(g_ld32(A(0) + 0x08)); }
NVN_FN(nvnMemoryPoolBuilderGetMemory)   { RET(g_ld64(A(0) + 0x10)); }
NVN_FN(nvnMemoryPoolBuilderGetSize)     { RET(g_ld64(A(0) + 0x18)); }

static NvnPool *s_pools      = NULL;
static int      s_npools     = 0;
static int      s_pool_cap   = 0;
// Lockless seqlock-protected mirror of s_pools[] for fast Core 0 pool coherency queries
#define POOL_FAST_CAP 512
static NvnPool           s_pools_fast[POOL_FAST_CAP];
static volatile int      s_npools_fast = 0;
static volatile uint32_t s_pool_seq    = 0u; // even = stable, odd = writer in progress
// Pure GPU-only virtual address space for NVN_MEMORY_POOL_FLAGS_VIRTUAL (0x200) and
// redirected CPU_NO_ACCESS render-target pools (0x189, 0xa1, 0x91, swapchain):
// never CPU-mapped, zero physical guest RAM; Latte GX2 surfaces live in MEM1/MEM2.
// Growable coalescing free-list over [NVN_VPOOL_LO, NVN_VPOOL_HI) recycles scene pools
// cleanly without ever silently dropping freed GPU VA in long sessions!
#define VPOOL_FREE_INIT_CAP 512
typedef struct {
    uint64_t base;
    uint64_t size;
} VpoolRange;
static VpoolRange  s_vpool_free_init[VPOOL_FREE_INIT_CAP];
static VpoolRange *s_vpool_free   = s_vpool_free_init;
static int         s_vpool_cap    = VPOOL_FREE_INIT_CAP;
static int         s_vpool_nfree  = 0;
static bool        s_vpool_inited = false;

static void vpool_init_locked(void) {
    if (s_vpool_inited) return;
    s_vpool_free         = s_vpool_free_init;
    s_vpool_cap          = VPOOL_FREE_INIT_CAP;
    s_vpool_free[0].base = NVN_VPOOL_LO;
    s_vpool_free[0].size = NVN_VPOOL_HI - NVN_VPOOL_LO;
    s_vpool_nfree        = 1;
    s_vpool_inited       = true;
}

static bool vpool_ensure_cap_locked(int need) {
    if (need <= s_vpool_cap) return true;
    int new_cap = s_vpool_cap ? (s_vpool_cap * 2) : VPOOL_FREE_INIT_CAP;
    while (new_cap < need) new_cap *= 2;
    VpoolRange *grown;
    if (s_vpool_free == s_vpool_free_init) {
        grown = (VpoolRange *)malloc((size_t)new_cap * sizeof(VpoolRange));
        if (grown && s_vpool_nfree > 0) {
            memcpy(grown, s_vpool_free_init, (size_t)s_vpool_nfree * sizeof(VpoolRange));
        }
    } else {
        grown = (VpoolRange *)realloc(s_vpool_free, (size_t)new_cap * sizeof(VpoolRange));
    }
    if (!grown) return false;
    s_vpool_free = grown;
    s_vpool_cap  = new_cap;
    return true;
}

static void vpool_insert_coalesce_locked(uint64_t base, uint64_t size) {
    if (!size || base < NVN_VPOOL_LO || base >= NVN_VPOOL_HI) return;
    if (base + size > NVN_VPOOL_HI) size = NVN_VPOOL_HI - base;
    int pos = 0;
    while (pos < s_vpool_nfree && s_vpool_free[pos].base < base) pos++;
    // Guard against double-free / overlapping range
    if (pos > 0 && s_vpool_free[pos - 1].base + s_vpool_free[pos - 1].size > base) return;
    if (pos < s_vpool_nfree && base + size > s_vpool_free[pos].base) return;
    bool merge_prev = (pos > 0 && s_vpool_free[pos - 1].base + s_vpool_free[pos - 1].size == base);
    bool merge_next = (pos < s_vpool_nfree && base + size == s_vpool_free[pos].base);
    if (merge_prev && merge_next) {
        s_vpool_free[pos - 1].size += size + s_vpool_free[pos].size;
        memmove(&s_vpool_free[pos], &s_vpool_free[pos + 1],
                (size_t)(s_vpool_nfree - pos - 1) * sizeof(VpoolRange));
        s_vpool_nfree--;
    } else if (merge_prev) {
        s_vpool_free[pos - 1].size += size;
    } else if (merge_next) {
        s_vpool_free[pos].base = base;
        s_vpool_free[pos].size += size;
    } else if (vpool_ensure_cap_locked(s_vpool_nfree + 1)) {
        memmove(&s_vpool_free[pos + 1], &s_vpool_free[pos],
                (size_t)(s_vpool_nfree - pos) * sizeof(VpoolRange));
        s_vpool_free[pos].base = base;
        s_vpool_free[pos].size = size;
        s_vpool_nfree++;
    } else if (s_vpool_nfree > 0) {
        // OOM fallback: never drop a large freed range in favor of a smaller fragment.
        int min_idx = 0;
        for (int k = 1; k < s_vpool_nfree; k++) {
            if (s_vpool_free[k].size < s_vpool_free[min_idx].size) min_idx = k;
        }
        if (size > s_vpool_free[min_idx].size) {
            memmove(&s_vpool_free[min_idx], &s_vpool_free[min_idx + 1],
                    (size_t)(s_vpool_nfree - min_idx - 1) * sizeof(VpoolRange));
            s_vpool_nfree--;
            if (min_idx < pos) pos--;
            memmove(&s_vpool_free[pos + 1], &s_vpool_free[pos],
                    (size_t)(s_vpool_nfree - pos) * sizeof(VpoolRange));
            s_vpool_free[pos].base = base;
            s_vpool_free[pos].size = size;
            s_vpool_nfree++;
        }
    }
}

uint64_t nvn_vpool_alloc(uint64_t size, uint64_t align) {
    if (size == 0) size = 0x10000ull;
    size = (size + 0xFFFFull) & ~0xFFFFull;
    if (align < 0x10000ull) align = 0x10000ull;
    // Round align up to power of 2
    if (align & (align - 1ull)) {
        uint64_t p = 0x10000ull;
        while (p < align && p < (1ull << 24)) p <<= 1;
        align = p;
    }
    vpool_mtx_lock();
    vpool_init_locked();
    for (int i = 0; i < s_vpool_nfree; i++) {
        uint64_t b = s_vpool_free[i].base;
        uint64_t e = b + s_vpool_free[i].size;
        uint64_t a = (b + align - 1ull) & ~(align - 1ull);
        if (a < b || a + size < a || a + size > e) continue;
        uint64_t lead  = a - b;
        uint64_t trail = e - (a + size);
        if (lead == 0 && trail == 0) {
            memmove(&s_vpool_free[i], &s_vpool_free[i + 1],
                    (size_t)(s_vpool_nfree - i - 1) * sizeof(VpoolRange));
            s_vpool_nfree--;
        } else if (lead == 0) {
            s_vpool_free[i].base = a + size;
            s_vpool_free[i].size = trail;
        } else if (trail == 0) {
            s_vpool_free[i].size = lead;
        } else if (vpool_ensure_cap_locked(s_vpool_nfree + 1)) {
            s_vpool_free[i].size = lead;
            memmove(&s_vpool_free[i + 2], &s_vpool_free[i + 1],
                    (size_t)(s_vpool_nfree - i - 1) * sizeof(VpoolRange));
            s_vpool_free[i + 1].base = a + size;
            s_vpool_free[i + 1].size = trail;
            s_vpool_nfree++;
        } else if (trail > lead) {
            // OOM fallback: retain the larger remainder instead of dropping trail.
            s_vpool_free[i].base = a + size;
            s_vpool_free[i].size = trail;
        } else {
            s_vpool_free[i].size = lead;
        }
        vpool_mtx_unlock();
        return a;
    }
    vpool_mtx_unlock();
    FATAL("nvn: virtual memory pools exceeded 1024 MiB GPU VA range");
    return 0;
}

void nvn_vpool_free(uint64_t base, uint64_t size) {
    if (base < NVN_VPOOL_LO || base >= NVN_VPOOL_HI || size == 0) return;
    size = (size + 0xFFFFull) & ~0xFFFFull;
    vpool_mtx_lock();
    vpool_init_locked();
    vpool_insert_coalesce_locked(base, size);
    vpool_mtx_unlock();
}

static uint64_t vpool_alloc(uint64_t size) {
    return nvn_vpool_alloc(size, 0x10000ull);
}

NVN_FN(nvnMemoryPoolInitialize) {
    NvnPool *p = (NvnPool *)calloc(1, sizeof *p);
    p->storage = g_ld64(A(1) + 0x10);
    p->size    = g_ld64(A(1) + 0x18);
    p->flags   = g_ld32(A(1) + 0x08);
    if ((p->flags & 0x200u) && !p->storage) {
        p->storage = vpool_alloc(p->size);
        LOG("[nvn] virtual memory pool: %llu KiB at 0x%08llx\n",
            (unsigned long long)(p->size >> 10), (unsigned long long)p->storage);
    } else if (p->size >= (1ull << 20)) {
        LOG("[nvn] memory pool: %llu.%02llu MiB at 0x%08llx flags=0x%x\n",
            (unsigned long long)(p->size >> 20),
            (unsigned long long)(((p->size & 0xFFFFFull) * 100ull) >> 20),
            (unsigned long long)p->storage, p->flags);
    }
    SET_HOST(A(0), p);
    pool_mtx_lock();
    if (s_npools >= s_pool_cap) {
        int new_cap = s_pool_cap ? (s_pool_cap * 2) : 512;
        NvnPool *grown = (NvnPool *)realloc(s_pools, (size_t)new_cap * sizeof(NvnPool));
        if (grown) {
            s_pools    = grown;
            s_pool_cap = new_cap;
        }
    }
    uint32_t seq = __atomic_load_n(&s_pool_seq, __ATOMIC_RELAXED);
    __atomic_store_n(&s_pool_seq, seq + 1u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (s_npools < s_pool_cap) s_pools[s_npools++] = *p;
    if (s_npools <= POOL_FAST_CAP) {
        if (s_npools > 0) s_pools_fast[s_npools - 1] = *p;
        s_npools_fast = s_npools;
    } else {
        s_npools_fast = -1;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&s_pool_seq, seq + 2u, __ATOMIC_RELAXED);
    if ((p->flags & 0x01u) && !(p->flags & 0x06u)) {
        __atomic_store_n(&g_nvn_has_no_access_pool, 1u, __ATOMIC_RELEASE);
    }
    pool_mtx_unlock();
    // Mark initial pool pages dirty (and invalidate cached coherency bits) lazily without stalling
    // init on a synchronous 30 MiB DCFlushRange: first bind of each 64 KiB page flushes once!
    if (!(p->flags & 0x200u) && p->storage >= GUEST_LO && p->storage < GUEST_HI && p->size > 0) {
        extern void gx2_guest_pool_changed(uint64_t guest_addr, uint64_t size) __attribute__((weak));
        if (gx2_guest_pool_changed) gx2_guest_pool_changed(p->storage, p->size);
    }
    RET(1);
}

int nvn_pool_flags_at(uint64_t addr) {
    for (int tries = 0; tries < 4; tries++) {
        uint32_t seq0 = __atomic_load_n(&s_pool_seq, __ATOMIC_ACQUIRE);
        if (__builtin_expect((seq0 & 1u) != 0u, 0)) continue;
        int n = s_npools_fast;
        if (__builtin_expect(n < 0 || n > POOL_FAST_CAP, 0)) break;
        int flags = -1;
        for (int i = n - 1; i >= 0; i--) {
            uint64_t ps = s_pools_fast[i].storage;
            if (addr >= ps && addr < ps + s_pools_fast[i].size) {
                flags = (int)s_pools_fast[i].flags;
                break;
            }
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__builtin_expect(__atomic_load_n(&s_pool_seq, __ATOMIC_RELAXED) == seq0, 1)) {
            return flags;
        }
    }
    int flags = -1;
    if (pool_mtx_ready()) pool_mtx_lock();
    for (int i = s_npools - 1; i >= 0; i--) {
        if (addr >= s_pools[i].storage && addr < s_pools[i].storage + s_pools[i].size) {
            flags = (int)s_pools[i].flags;
            break;
        }
    }
    if (pool_mtx_ready()) pool_mtx_unlock();
    return flags;
}

int nvn_pool_range_coherency(uint64_t start, uint64_t size) {
    uint64_t end = start + size;
    for (int tries = 0; tries < 4; tries++) {
        uint32_t seq0 = __atomic_load_n(&s_pool_seq, __ATOMIC_ACQUIRE);
        if (__builtin_expect((seq0 & 1u) != 0u, 0)) continue;
        int n = s_npools_fast;
        if (__builtin_expect(n < 0 || n > POOL_FAST_CAP, 0)) break;
        bool found_any = false;
        bool any_coh = false;
        for (int i = 0; i < n; i++) {
            uint64_t ps = s_pools_fast[i].storage;
            uint64_t pe = ps + s_pools_fast[i].size;
            if (ps < end && pe > start) {
                found_any = true;
                if ((s_pools_fast[i].flags & 0x06u) != 0u) {
                    any_coh = true;
                    break;
                }
            }
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__builtin_expect(__atomic_load_n(&s_pool_seq, __ATOMIC_RELAXED) == seq0, 1)) {
            if (!found_any) return -1;
            return any_coh ? 1 : 0;
        }
    }
    bool found_any = false;
    bool any_coh = false;
    if (pool_mtx_ready()) pool_mtx_lock();
    for (int i = 0; i < s_npools; i++) {
        uint64_t ps = s_pools[i].storage;
        uint64_t pe = ps + s_pools[i].size;
        if (ps < end && pe > start) {
            found_any = true;
            // Treat BOTH CPU_UNCACHED (0x02) and CPU_CACHED (0x04) pools as CPU-writable/coherent:
            // ACNH's double-buffered GfxDrawArray pools use flags=0x24 (CPU_CACHED|GPU_CACHED) and
            // update terrain/plaza/structure vertex & index buffers without per-subrange FlushMappedRange.
            if ((s_pools[i].flags & 0x06u) != 0u) {
                any_coh = true;
                break;
            }
        }
    }
    if (pool_mtx_ready()) pool_mtx_unlock();
    if (!found_any) return -1;
    return any_coh ? 1 : 0;
}

#ifndef __WIIU__
__attribute__((weak)) void gx2_tex_evict_guest_range(uint64_t base, uint64_t size) {
    (void)base;
    (void)size;
}
#endif

NVN_FN(nvnMemoryPoolFinalize) {
    NvnPool *p = HOST(NvnPool, A(0));
    if (p) {
        extern bool nvn_cmdbuf_has_overflow_in_range(uint64_t base, uint64_t size);
        extern void nvn_cmdbuf_free_overflow_range(uint64_t base, uint64_t size);
        if (p->storage && p->size && nvn_cmdbuf_has_overflow_in_range(p->storage, p->size)) {
            // Drain Core 0 replay FIFO ONLY when this pool actually backs cmdbuf overflow
            // segments (skips synchronous Core 0 stalls on >95% of BFRES texture/mesh pools!).
            backend_drain_fifo();
            nvn_cmdbuf_free_overflow_range(p->storage, p->size);
        }
        pool_mtx_lock();
        uint32_t seq = __atomic_load_n(&s_pool_seq, __ATOMIC_RELAXED);
        __atomic_store_n(&s_pool_seq, seq + 1u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        for (int i = s_npools - 1; i >= 0; i--) {
            if (s_pools[i].storage == p->storage && s_pools[i].size == p->size &&
                s_pools[i].flags == p->flags) {
                s_pools[i] = s_pools[--s_npools];
                break;
            }
        }
        if (s_npools <= POOL_FAST_CAP) {
            if (s_npools > 0) memcpy(s_pools_fast, s_pools, (size_t)s_npools * sizeof(NvnPool));
            s_npools_fast = s_npools;
        } else {
            s_npools_fast = -1;
        }
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(&s_pool_seq, seq + 2u, __ATOMIC_RELAXED);
        pool_mtx_unlock();
        if (p->storage && p->size) {
            extern void gx2_tex_evict_guest_range(uint64_t base, uint64_t size);
            gx2_tex_evict_guest_range(p->storage, p->size);
        }
        if (!(p->flags & 0x200u) && p->storage >= GUEST_LO && p->storage < GUEST_HI && p->size > 0) {
            extern void gx2_guest_pool_changed(uint64_t guest_addr, uint64_t size) __attribute__((weak));
            if (gx2_guest_pool_changed) gx2_guest_pool_changed(p->storage, p->size);
        }
        if (p->storage >= NVN_VPOOL_LO && p->storage < NVN_VPOOL_HI && p->size > 0) {
            nvn_vpool_free(p->storage, p->size);
        }
        free(p);
    }
    SET_HOST(A(0), NULL);
}
NVN_FN(nvnMemoryPoolSetDebugLabel)     { (void)c; }
NVN_FN(nvnMemoryPoolMap)               { NvnPool *p = HOST(NvnPool, A(0)); RET((p && !(p->flags & 0x200u) && p->storage < NVN_VPOOL_LO) ? p->storage : 0); }
NVN_FN(nvnMemoryPoolGetBufferAddress)  { NvnPool *p = HOST(NvnPool, A(0)); RET(p ? p->storage : 0); }
NVN_FN(nvnMemoryPoolGetSize)           { NvnPool *p = HOST(NvnPool, A(0)); RET(p ? p->size : 0); }
NVN_FN(nvnMemoryPoolGetFlags)          { NvnPool *p = HOST(NvnPool, A(0)); RET(p ? p->flags : 0); }
NVN_FN(nvnMemoryPoolFlushMappedRange) {
    NvnPool *p = HOST(NvnPool, A(0));
    if (p) backend_pool_written(p->storage + A(1), A(2));
}
NVN_FN(nvnMemoryPoolInvalidateMappedRange) { (void)c; }
NVN_FN(nvnMemoryPoolMapVirtual) {
    static int s_nlog = 0;
    uint64_t reqs = A(2);
    for (int i = 0; i < (int)A(1) && s_nlog < 16; i++, s_nlog++) {
        uint64_t base = reqs + (uint64_t)i * 0x28ull;
        LOG("[nvn] MapVirtual 0x%08llx: phys+0x%llx -> virt+0x%llx size 0x%llx\n",
            (unsigned long long)A(0),
            (unsigned long long)g_ld64(base + 0x08),
            (unsigned long long)g_ld64(base + 0x10),
            (unsigned long long)g_ld64(base + 0x18));
    }
    RET(1);
}

// ================================================================== buffers
// BufferBuilder: device@0 pool@8 offset@0x10 size@0x18
// Buffer:        addr@0   pool@8 offset@0x10 size@0x18 id@0x20
NVN_FN(nvnBufferBuilderSetDevice)   { g_st64(A(0) + 0x00, A(1)); }
NVN_FN(nvnBufferBuilderSetDefaults) { g_zero(A(0) + 0x08, 0x18); }
NVN_FN(nvnBufferBuilderSetStorage) {
    g_st64(A(0) + 0x08, A(1));
    g_st64(A(0) + 0x10, A(2));
    g_st64(A(0) + 0x18, A(3));
}
NVN_FN(nvnBufferBuilderGetDevice)       { RET(g_ld64(A(0) + 0x00)); }
NVN_FN(nvnBufferBuilderGetMemoryPool)   { RET(g_ld64(A(0) + 0x08)); }
NVN_FN(nvnBufferBuilderGetMemoryOffset) { RET(g_ld64(A(0) + 0x10)); }
NVN_FN(nvnBufferBuilderGetSize)         { RET(g_ld64(A(0) + 0x18)); }

NVN_FN(nvnBufferInitialize) {
    uint64_t pool_ga = g_ld64(A(1) + 0x08);
    uint64_t off     = g_ld64(A(1) + 0x10);
    uint64_t sz      = g_ld64(A(1) + 0x18);
    NvnPool *p       = HOST(NvnPool, pool_ga);
    uint64_t addr    = (p ? p->storage : 0) + off;
    g_st64(A(0) + 0x00, addr);
    g_st64(A(0) + 0x08, pool_ga);
    g_st64(A(0) + 0x10, off);
    g_st64(A(0) + 0x18, sz);
    g_st64(A(0) + 0x20, s_next_debug_id++);
    if (p && !(p->flags & 0x200u) && addr >= GUEST_LO && addr < GUEST_HI && sz > 0) {
        extern void gx2_guest_mark_dirty(uint64_t guest_addr, uint64_t size) __attribute__((weak));
        if (gx2_guest_mark_dirty) gx2_guest_mark_dirty(addr, sz);
    }
    RET(1);
}
NVN_FN(nvnBufferFinalize)         { (void)c; }
NVN_FN(nvnBufferSetDebugLabel)    { (void)c; }
NVN_FN(nvnBufferMap)              { RET(g_ld64(A(0) + 0x00)); }
NVN_PUB_FN(nvnBufferGetAddress)   { RET(g_ld64(A(0) + 0x00)); }
NVN_FN(nvnBufferGetMemoryPool)    { RET(g_ld64(A(0) + 0x08)); }
NVN_FN(nvnBufferGetMemoryOffset)  { RET(g_ld64(A(0) + 0x10)); }
NVN_FN(nvnBufferGetSize)          { RET(g_ld64(A(0) + 0x18)); }
NVN_FN(nvnBufferGetDebugID)       { RET(g_ld64(A(0) + 0x20)); }
NVN_FN(nvnBufferFlushMappedRange) { backend_pool_written(g_ld64(A(0) + 0x00) + A(1), A(2)); }
NVN_FN(nvnBufferInvalidateMappedRange) { (void)c; }

// ================================================================== textures
// TextureBuilder guest layout:
//   device@0 flags@8 target@0xC width@0x10 height@0x14 depth@0x18 levels@0x1C
//   format@0x20 samples@0x24 swizzle@0x28 dsmode@0x2C stride@0x30 pool@0x38 offset@0x40
//   packaged@0x48 layout@0x50 glname@0x58
NVN_FN(nvnTextureBuilderSetDevice) { g_st64(A(0) + 0x00, A(1)); }
NVN_FN(nvnTextureBuilderSetDefaults) {
    g_zero(A(0) + 0x08, 0x58);
    g_st32(A(0) + 0x0C, 1u); // 2D
    g_st32(A(0) + 0x10, 1u);
    g_st32(A(0) + 0x14, 1u);
    g_st32(A(0) + 0x18, 1u);
    g_st32(A(0) + 0x1C, 1u);
    g_st8(A(0) + 0x28, 2u);  // R
    g_st8(A(0) + 0x29, 3u);  // G
    g_st8(A(0) + 0x2A, 4u);  // B
    g_st8(A(0) + 0x2B, 5u);  // A
}
NVN_FN(nvnTextureBuilderSetFlags)  { g_st32(A(0) + 0x08, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetTarget) { g_st32(A(0) + 0x0C, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetWidth)  { g_st32(A(0) + 0x10, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetHeight) { g_st32(A(0) + 0x14, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetDepth)  { g_st32(A(0) + 0x18, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetSize1D) {
    g_st32(A(0) + 0x10, (uint32_t)A(1));
    g_st32(A(0) + 0x14, 1u);
    g_st32(A(0) + 0x18, 1u);
}
NVN_FN(nvnTextureBuilderSetSize2D) {
    g_st32(A(0) + 0x10, (uint32_t)A(1));
    g_st32(A(0) + 0x14, (uint32_t)A(2));
    g_st32(A(0) + 0x18, 1u);
}
NVN_FN(nvnTextureBuilderSetSize3D) {
    g_st32(A(0) + 0x10, (uint32_t)A(1));
    g_st32(A(0) + 0x14, (uint32_t)A(2));
    g_st32(A(0) + 0x18, (uint32_t)A(3));
}
NVN_FN(nvnTextureBuilderSetLevels)  { g_st32(A(0) + 0x1C, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetFormat)  { g_st32(A(0) + 0x20, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetSamples) { g_st32(A(0) + 0x24, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetSwizzle) {
    g_st8(A(0) + 0x28, (uint8_t)A(1));
    g_st8(A(0) + 0x29, (uint8_t)A(2));
    g_st8(A(0) + 0x2A, (uint8_t)A(3));
    g_st8(A(0) + 0x2B, (uint8_t)A(4));
}
NVN_FN(nvnTextureBuilderSetDepthStencilMode)    { g_st32(A(0) + 0x2C, (uint32_t)A(1)); }
NVN_FN(nvnTextureBuilderSetStride)              { g_st64(A(0) + 0x30, A(1)); }
NVN_FN(nvnTextureBuilderSetStorage)             { g_st64(A(0) + 0x38, A(1)); g_st64(A(0) + 0x40, A(2)); }
NVN_FN(nvnTextureBuilderSetPackagedTextureData) { g_st64(A(0) + 0x48, A(1)); }
NVN_FN(nvnTextureBuilderSetPackagedTextureLayout) {
    g_st64(A(0) + 0x50, A(1) ? g_ld64(A(1)) : 0ull);
    g_st32(A(0) + 0x5C, A(1) ? 1u : 0u);
}
NVN_FN(nvnTextureBuilderSetGLTextureName) { g_st32(A(0) + 0x58, (uint32_t)A(1)); }

NVN_FN(nvnTextureBuilderGetDevice)  { RET(g_ld64(A(0) + 0x00)); }
NVN_FN(nvnTextureBuilderGetFlags)   { RET(g_ld32(A(0) + 0x08)); }
NVN_FN(nvnTextureBuilderGetTarget)  { RET(g_ld32(A(0) + 0x0C)); }
NVN_FN(nvnTextureBuilderGetWidth)   { RET(g_ld32(A(0) + 0x10)); }
NVN_FN(nvnTextureBuilderGetHeight)  { RET(g_ld32(A(0) + 0x14)); }
NVN_FN(nvnTextureBuilderGetDepth)   { RET(g_ld32(A(0) + 0x18)); }
NVN_FN(nvnTextureBuilderGetLevels)  { RET(g_ld32(A(0) + 0x1C)); }
NVN_FN(nvnTextureBuilderGetFormat)  { RET(g_ld32(A(0) + 0x20)); }
NVN_FN(nvnTextureBuilderGetSamples) { RET(g_ld32(A(0) + 0x24)); }
NVN_FN(nvnTextureBuilderGetSwizzle) {
    for (int i = 0; i < 4; i++) {
        if (A(1 + i)) g_st32(A(1 + i), g_ld8(A(0) + 0x28 + (uint64_t)i));
    }
}
NVN_FN(nvnTextureBuilderGetDepthStencilMode)     { RET(g_ld32(A(0) + 0x2C)); }
NVN_FN(nvnTextureBuilderGetStride)               { RET(g_ld64(A(0) + 0x30)); }
NVN_FN(nvnTextureBuilderGetMemoryPool)           { RET(g_ld64(A(0) + 0x38)); }
NVN_FN(nvnTextureBuilderGetMemoryOffset)         { RET(g_ld64(A(0) + 0x40)); }
NVN_FN(nvnTextureBuilderGetPackagedTextureData)  { RET(g_ld64(A(0) + 0x48)); }
NVN_FN(nvnTextureBuilderGetPackagedTextureLayout){ (void)c; RET(0); }
NVN_FN(nvnTextureBuilderGetGLTextureName)        { RET(g_ld32(A(0) + 0x58)); }
NVN_FN(nvnTextureBuilderGetSparseTileLayout)     { (void)c; RET(0); }
NVN_FN(nvnTextureBuilderGetZCullStorageSize)     { (void)c; RET(0); }
NVN_FN(nvnTextureBuilderGetStorageClass)         { (void)c; RET(0); }
NVN_FN(nvnTextureBuilderGetRawStorageClass)      { (void)c; RET(0); }

static bool target_is_array(uint32_t t) {
    return t == 3u || t == 4u || t == 6u || t == 8u || t == 9u;
}

static void builder_layout(uint64_t b, TexLayout *t) {
    memset(t, 0, sizeof *t);
    uint32_t target = g_ld32(b + 0x0C);
    t->fmt    = nvn_format_info(g_ld32(b + 0x20));
    t->width  = g_ld32(b + 0x10);
    t->height = (target == 0u || target == 3u) ? 1u : g_ld32(b + 0x14);
    if (target == 3u) t->layers = g_ld32(b + 0x14);
    t->depth  = (target == 2u) ? g_ld32(b + 0x18) : 1u;
    if (target_is_array(target) && target != 3u) t->layers = g_ld32(b + 0x18);
    if (target == 8u) t->layers = 6u;
    if (!t->layers) t->layers = 1u;
    uint32_t lv = g_ld32(b + 0x1C);
    t->levels = lv ? lv : 1u;
    tegra_layout_init(t);
    uint64_t pl = g_ld64(b + 0x50);
    if (pl && (uint32_t)pl <= 5u) t->block_height_log2 = (uint32_t)pl;
}

static bool is_linear_builder(uint64_t b) {
    return NVN_TEX_LINEAR(g_ld32(b + 0x08)) || g_ld32(b + 0x0C) == 10u;
}

static uint64_t builder_storage_size(uint64_t b) {
    if (g_ld32(b + 0x0C) == 10u) {
        return (uint64_t)g_ld32(b + 0x10) * nvn_format_info(g_ld32(b + 0x20))->bpb;
    }
    if (is_linear_builder(b)) {
        uint64_t stride = g_ld64(b + 0x30);
        uint32_t levels = g_ld32(b + 0x1C);
        if (!levels) levels = 1u;
        uint32_t fmt = g_ld32(b + 0x20);
        if (g_ld32(b + 0x5C) || stride == 0ull || levels > 1u || nvn_format_is_compressed(fmt)) {
            TexLayout t;
            builder_layout(b, &t);
            uint32_t bpb = (t.fmt && t.fmt->bpb) ? t.fmt->bpb : 4u;
            uint64_t cur = 0;
            for (uint32_t mip = 0; mip < t.levels; mip++) {
                cur = (cur + 63ull) & ~63ull;
                LevelLayout ll = tegra_level(&t, mip);
                cur += (uint64_t)ll.wb * (uint64_t)ll.hb * (uint64_t)ll.d * (uint64_t)bpb;
            }
            uint64_t layer_sz = (t.layers > 1u) ? ((cur + 511ull) & ~511ull) : cur;
            return layer_sz * (uint64_t)(t.layers ? t.layers : 1u);
        }
        return stride * (uint64_t)g_ld32(b + 0x14);
    }
    TexLayout t;
    builder_layout(b, &t);
    return tegra_total_size(&t);
}

NVN_FN(nvnTextureBuilderGetStorageSize)      { RET(builder_storage_size(A(0))); }
NVN_FN(nvnTextureBuilderGetStorageAlignment) { RET(is_linear_builder(A(0)) ? 32u : 512u); }

static NvnTexture *texture_from_builder(uint64_t b) {
    NvnTexture *t = (NvnTexture *)calloc(1, sizeof *t);
    if (!t) return NULL;
    t->target  = g_ld32(b + 0x0C);
    t->flags   = g_ld32(b + 0x08);
    t->width   = g_ld32(b + 0x10);
    t->height  = g_ld32(b + 0x14);
    t->depth   = g_ld32(b + 0x18);
    uint32_t lv = g_ld32(b + 0x1C);
    t->levels  = lv ? lv : 1u;
    t->format  = g_ld32(b + 0x20);
    t->samples = g_ld32(b + 0x24);
    for (int i = 0; i < 4; i++) t->swizzle[i] = g_ld8(b + 0x28 + (uint64_t)i);
    t->ds_mode = g_ld32(b + 0x2C);
    t->stride  = g_ld64(b + 0x30);
    t->packaged_layout = (g_ld32(b + 0x5C) != 0u);
    uint64_t pool_ga = g_ld64(b + 0x38);
    t->pool        = (pool_ga >= GUEST_LO && pool_ga + 8 <= GUEST_HI) ? NVN_HOST(NvnPool, pool_ga) : NULL;
    t->pool_offset = g_ld64(b + 0x40);
    t->pool_flags  = t->pool ? t->pool->flags : 0u;
    t->addr        = t->pool ? (t->pool->storage + t->pool_offset) : 0ull;
    builder_layout(b, &t->layout);
    t->debug_id    = s_next_debug_id++;
    t->tracked_idx = -1;
    return t;
}

static void pool_entries_forget(NvnTexture *t);

NVN_FN(nvnTextureInitialize) {
    NvnTexture *t = texture_from_builder(A(1));
    SET_HOST(A(0), t);
    RET(t ? 1 : 0);
}
NVN_FN(nvnTextureFinalize) {
    NvnTexture *t = HOST(NvnTexture, A(0));
    // Immediately clear the guest 128-byte blob pointer on Core 1 so the guest can safely
    // reuse that memory for a fresh NvnTexture right away, while deferring pool unlinking,
    // backend destruction, and free(t) onto Core 0's FIFO-ordered descriptor op queue.
    SET_HOST(A(0), NULL);
    if (t) {
        backend_desc_finalize_tex(t);
    }
}
NVN_FN(nvnTextureSetDebugLabel) {
    NvnTexture *t = HOST(NvnTexture, A(0));
    if (t && A(1)) {
        const char *s = (const char *)g_cptr(A(1));
        strncpy(t->label, s, sizeof(t->label) - 1);
        t->label[sizeof(t->label) - 1] = '\0';
    }
}

#define TEX HOST(NvnTexture, A(0))
NVN_FN(nvnTextureGetFlags)            { NvnTexture *t = TEX; RET(t ? t->flags : 0); }
NVN_FN(nvnTextureGetTarget)           { NvnTexture *t = TEX; RET(t ? t->target : 0); }
NVN_FN(nvnTextureGetWidth)            { NvnTexture *t = TEX; RET(t ? t->width : 0); }
NVN_FN(nvnTextureGetHeight)           { NvnTexture *t = TEX; RET(t ? t->height : 0); }
NVN_FN(nvnTextureGetDepth)            { NvnTexture *t = TEX; RET(t ? t->depth : 0); }
NVN_FN(nvnTextureGetLevels)           { NvnTexture *t = TEX; RET(t ? t->levels : 0); }
NVN_FN(nvnTextureGetFormat)           { NvnTexture *t = TEX; RET(t ? t->format : 0); }
NVN_FN(nvnTextureGetSamples)          { NvnTexture *t = TEX; RET(t ? t->samples : 0); }
NVN_FN(nvnTextureGetSwizzle) {
    NvnTexture *t = TEX;
    if (!t) return;
    for (int i = 0; i < 4; i++) {
        if (A(1 + i)) g_st32(A(1 + i), t->swizzle[i]);
    }
}
NVN_FN(nvnTextureGetDepthStencilMode)  { NvnTexture *t = TEX; RET(t ? t->ds_mode : 0); }
NVN_FN(nvnTextureGetStride)            { NvnTexture *t = TEX; RET(t ? t->stride : 0); }
NVN_FN(nvnTextureGetTextureAddress)    { NvnTexture *t = TEX; RET(t ? t->addr : 0); }
NVN_FN(nvnTextureGetMemoryPool)        { (void)c; RET(0); }
NVN_FN(nvnTextureGetMemoryOffset)      { NvnTexture *t = TEX; RET(t ? t->pool_offset : 0); }
NVN_FN(nvnTextureGetStorageSize)       { NvnTexture *t = TEX; RET(t ? tegra_total_size(&t->layout) : 0); }
NVN_FN(nvnTextureGetDebugID)           { NvnTexture *t = TEX; RET(t ? t->debug_id : 0); }
NVN_FN(nvnTextureGetViewOffset)        { (void)c; RET(0); }
NVN_FN(nvnTextureGetStorageClass)      { (void)c; RET(0); }
NVN_FN(nvnTextureGetRawStorageClass)   { (void)c; RET(0); }
NVN_FN(nvnTextureGetSparseTileLayout)  { (void)c; RET(0); }
NVN_FN(nvnTextureGetZCullStorageSize)  { (void)c; RET(0); }
NVN_FN(nvnTextureCompare)              { RET(A(0) == A(1)); }
static uint64_t texture_storage_size(const NvnTexture *t) {
    if (!t) return 0ull;
    if (t->target == 10u) {
        const FormatInfo *f = t->layout.fmt ? t->layout.fmt : nvn_format_info(t->format);
        return (uint64_t)t->width * (uint64_t)(f->bpb ? f->bpb : 4u);
    }
    if (NVN_TEX_LINEAR(t->flags)) {
        if (!t->packaged_layout && t->stride && t->levels <= 1u && !nvn_format_is_compressed(t->format)) {
            uint32_t layers = t->layout.layers ? t->layout.layers : 1u;
            return t->stride * (uint64_t)t->height * (uint64_t)layers;
        }
        const FormatInfo *f = t->layout.fmt ? t->layout.fmt : nvn_format_info(t->format);
        uint32_t bpb = (f && f->bpb) ? f->bpb : 4u;
        uint32_t levels = t->layout.levels ? t->layout.levels : 1u;
        uint32_t layers = t->layout.layers ? t->layout.layers : 1u;
        uint64_t cur = 0ull;
        for (uint32_t mip = 0; mip < levels; mip++) {
            cur = (cur + 63ull) & ~63ull;
            LevelLayout ll = tegra_level(&t->layout, mip);
            cur += (uint64_t)ll.wb * (uint64_t)ll.hb * (uint64_t)(ll.d ? ll.d : 1u) * (uint64_t)bpb;
        }
        uint64_t layer_sz = (layers > 1u) ? ((cur + 511ull) & ~511ull) : cur;
        return layer_sz * (uint64_t)layers;
    }
    return tegra_total_size(&t->layout);
}

NVN_FN(nvnTextureFlushTexels) {
    NvnTexture *t = HOST(NvnTexture, A(0));
    if (!t || !t->addr) return;
    uint64_t sz = texture_storage_size(t);
    if (sz) backend_pool_written(t->addr, sz);
}
NVN_FN(nvnTextureInvalidateTexels)     { (void)c; }

// ---- Texture views (guest struct 0x28 bytes, all fields LE)
//   setmask@0x00 base_level@0x04 num_levels@0x06 min_layer@0x08 num_layers@0x0A
//   format@0x0C  target@0x10     ds_mode@0x14    swizzle[4]@0x18
NVN_FN(nvnTextureViewSetDefaults) { g_zero(A(0), 0x28); }
NVN_FN(nvnTextureViewSetLevels) {
    g_st32(A(0) + 0x00, g_ld32(A(0) + 0x00) | 1u);
    g_st16(A(0) + 0x04, (uint16_t)A(1));
    g_st16(A(0) + 0x06, (uint16_t)A(2));
}
NVN_FN(nvnTextureViewSetLayers) {
    g_st32(A(0) + 0x00, g_ld32(A(0) + 0x00) | 2u);
    g_st16(A(0) + 0x08, (uint16_t)A(1));
    g_st16(A(0) + 0x0A, (uint16_t)A(2));
}
NVN_PUB_FN(nvnTextureViewSetFormat) {
    g_st32(A(0) + 0x00, g_ld32(A(0) + 0x00) | 4u);
    g_st32(A(0) + 0x0C, (uint32_t)A(1));
}
NVN_FN(nvnTextureViewSetSwizzle) {
    g_st32(A(0) + 0x00, g_ld32(A(0) + 0x00) | 8u);
    g_st8(A(0) + 0x18, (uint8_t)A(1));
    g_st8(A(0) + 0x19, (uint8_t)A(2));
    g_st8(A(0) + 0x1A, (uint8_t)A(3));
    g_st8(A(0) + 0x1B, (uint8_t)A(4));
}
NVN_FN(nvnTextureViewSetDepthStencilMode) {
    g_st32(A(0) + 0x00, g_ld32(A(0) + 0x00) | 16u);
    g_st32(A(0) + 0x14, (uint32_t)A(1));
}
NVN_FN(nvnTextureViewSetTarget) {
    g_st32(A(0) + 0x00, g_ld32(A(0) + 0x00) | 32u);
    g_st32(A(0) + 0x10, (uint32_t)A(1));
}
NVN_FN(nvnTextureViewGetLevels) {
    if (A(1)) g_st32(A(1), g_ld16(A(0) + 0x04));
    if (A(2)) g_st32(A(2), g_ld16(A(0) + 0x06));
    RET((g_ld32(A(0)) & 1u) != 0u);
}
NVN_FN(nvnTextureViewGetLayers) {
    if (A(1)) g_st32(A(1), g_ld16(A(0) + 0x08));
    if (A(2)) g_st32(A(2), g_ld16(A(0) + 0x0A));
    RET((g_ld32(A(0)) & 2u) != 0u);
}
NVN_FN(nvnTextureViewGetFormat) {
    if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x0C));
    RET((g_ld32(A(0)) & 4u) != 0u);
}
NVN_FN(nvnTextureViewGetSwizzle) {
    for (int i = 0; i < 4; i++) {
        if (A(1 + i)) g_st32(A(1 + i), g_ld8(A(0) + 0x18 + (uint64_t)i));
    }
    RET((g_ld32(A(0)) & 8u) != 0u);
}
NVN_FN(nvnTextureViewGetDepthStencilMode) {
    if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x14));
    RET((g_ld32(A(0)) & 16u) != 0u);
}
NVN_FN(nvnTextureViewGetTarget) {
    if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x10));
    RET((g_ld32(A(0)) & 32u) != 0u);
}
NVN_FN(nvnTextureViewCompare) {
    RET(memcmp(g_cptr(A(0)), g_cptr(A(1)), 0x1C) == 0);
}

static void texture_write_texels_common(NvnTexture *t, uint64_t view_ga, uint64_t region_ga,
                                        uint64_t data_ga, uint64_t row_stride, uint64_t img_stride) {
    if (!t || !region_ga || !data_ga || t->addr < GUEST_LO || t->addr >= GUEST_HI) return;
    int32_t r[6];
    for (int i = 0; i < 6; i++) r[i] = (int32_t)g_ld32(region_ga + (uint64_t)i * 4ull);
    if (r[3] <= 0 || r[4] <= 0) return;
    uint32_t rx = (r[0] > 0) ? (uint32_t)r[0] : 0u;
    uint32_t ry = (r[1] > 0) ? (uint32_t)r[1] : 0u;
    uint32_t rz = (r[2] > 0) ? (uint32_t)r[2] : 0u;
    uint32_t rw = (uint32_t)r[3];
    uint32_t rh = (uint32_t)r[4];
    uint32_t rd = (r[5] > 0) ? (uint32_t)r[5] : 1u;

    uint32_t mip = 0u;
    uint32_t base_layer = 0u;
    if (view_ga) {
        NvnTextureView view;
        nvn_read_texture_view(view_ga, &view);
        if (view.setmask & 1u) mip = view.base_level;
        if (view.setmask & 2u) base_layer = view.min_layer;
    }
    uint32_t max_levels = t->layout.levels ? t->layout.levels : 1u;
    if (mip >= max_levels) return;
    uint32_t max_layers = t->layout.layers ? t->layout.layers : 1u;
    bool is_3d = (t->target == 2u);

    const FormatInfo *f = t->layout.fmt ? t->layout.fmt : nvn_format_info(t->format);
    uint32_t bw  = f->bw ? f->bw : 1u;
    uint32_t bh  = f->bh ? f->bh : 1u;
    uint32_t bpb = f->bpb ? f->bpb : 4u;
    uint32_t x0  = rx / bw;
    uint32_t y0  = ry / bh;
    uint32_t wb  = (rw + bw - 1u) / bw;
    uint32_t hb  = (rh + bh - 1u) / bh;
    uint32_t copy_bytes = wb * bpb;
    size_t src_row_stride = row_stride ? (size_t)row_stride : (size_t)copy_bytes;
    size_t src_img_stride = img_stride ? (size_t)img_stride : (src_row_stride * (size_t)hb);

    const uint8_t *src = (const uint8_t *)g_cptr(data_ga);
    uint8_t *dst_base  = (uint8_t *)g_ptr(t->addr);

    if (NVN_TEX_LINEAR(t->flags)) {
        bool preconv_linear = (t->packaged_layout || max_levels > 1u || max_layers > 1u || nvn_format_is_compressed(t->format) || t->stride == 0ull);
        LevelLayout ll = tegra_level(&t->layout, mip);
        uint32_t dst_row_pitch = (!preconv_linear && mip == 0u && t->stride)
                               ? (uint32_t)t->stride : (ll.wb * bpb);
        uint64_t mip_off = 0ull;
        uint64_t layer_stride = (uint64_t)dst_row_pitch * (uint64_t)ll.hb * (uint64_t)(ll.d ? ll.d : 1u);
        if (preconv_linear) {
            uint64_t cur = 0ull;
            for (uint32_t m = 0; m < max_levels; m++) {
                cur = (cur + 63ull) & ~63ull;
                if (m == mip) mip_off = cur;
                LevelLayout lm = tegra_level(&t->layout, m);
                cur += (uint64_t)lm.wb * (uint64_t)lm.hb * (uint64_t)(lm.d ? lm.d : 1u) * (uint64_t)bpb;
            }
            layer_stride = (max_layers > 1u) ? ((cur + 511ull) & ~511ull) : cur;
        }
        if (x0 + wb > ll.wb || y0 + hb > ll.hb) return;
        bool wrote_lin = false;
        for (uint32_t z = 0; z < rd; z++) {
            uint8_t *zdst;
            if (is_3d) {
                if (rz + z >= (ll.d ? ll.d : 1u)) break;
                zdst = dst_base + mip_off + (size_t)(rz + z) * (size_t)ll.hb * (size_t)dst_row_pitch;
            } else {
                uint32_t layer = base_layer + rz + z;
                if (layer >= max_layers) break;
                zdst = dst_base + (uint64_t)layer * layer_stride + mip_off;
            }
            const uint8_t *zsrc = src + (size_t)z * src_img_stride;
            for (uint32_t y = 0; y < hb; y++) {
                memcpy(zdst + (size_t)(y0 + y) * dst_row_pitch + (size_t)x0 * bpb,
                       zsrc + (size_t)y * src_row_stride, copy_bytes);
            }
            wrote_lin = true;
        }
        if (wrote_lin) {
            uint64_t tsz = texture_storage_size(t);
            if (tsz) backend_pool_written(t->addr, tsz);
            backend_texture_written(t);
        }
        return;
    }

    LevelLayout l = tegra_level(&t->layout, mip);
    if (!t->layout.fmt || x0 + wb > l.wb || y0 + hb > l.hb) return;
    uint64_t layer_stride = tegra_layer_size(&t->layout);
    bool need_repack = (src_row_stride != (size_t)copy_bytes);
    uint8_t *tmp = need_repack ? (uint8_t *)malloc((size_t)copy_bytes * (size_t)hb) : NULL;
    if (need_repack && !tmp) return;

    bool full_2d = (!is_3d && x0 == 0u && y0 == 0u && wb == l.wb && hb == l.hb);
    bool wrote = false;
    for (uint32_t z = 0; z < rd; z++) {
        const uint8_t *zsrc = src + (size_t)z * src_img_stride;
        const uint8_t *packed = zsrc;
        if (need_repack) {
            for (uint32_t y = 0; y < hb; y++) {
                memcpy(tmp + (size_t)y * copy_bytes, zsrc + (size_t)y * src_row_stride, copy_bytes);
            }
            packed = tmp;
        }
        if (is_3d) {
            if (rz + z >= (l.d ? l.d : 1u)) break;
            tegra_swizzle_region(packed, dst_base + l.offset, l.wb, l.hb, bpb,
                                 l.block_height_log2, l.block_depth_log2,
                                 x0, y0, rz + z, wb, hb, 1u);
            wrote = true;
        } else {
            uint32_t layer = base_layer + rz + z;
            if (layer >= max_layers) break;
            uint8_t *dst_mip = dst_base + (uint64_t)layer * layer_stride + l.offset;
            if (full_2d) {
                tegra_swizzle(packed, dst_mip, l.wb, l.hb, 1u, bpb,
                              l.block_height_log2, l.block_depth_log2);
            } else {
                tegra_swizzle_region(packed, dst_mip, l.wb, l.hb, bpb,
                                     l.block_height_log2, l.block_depth_log2,
                                     x0, y0, 0u, wb, hb, 1u);
            }
            wrote = true;
        }
    }
    free(tmp);
    if (wrote) {
        backend_pool_written(t->addr, tegra_total_size(&t->layout));
        backend_texture_written(t);
    }
}

static void texture_read_texels_common(NvnTexture *t, uint64_t view_ga, uint64_t region_ga,
                                       uint64_t data_ga, uint64_t row_stride, uint64_t img_stride) {
    if (!t || !region_ga || !data_ga) return;
    if (region_ga < GUEST_LO || region_ga + 24ull > GUEST_HI) return;
    if (data_ga < GUEST_LO || data_ga >= GUEST_HI) return;

    int32_t r[6];
    for (int i = 0; i < 6; i++) r[i] = (int32_t)g_ld32(region_ga + (uint64_t)i * 4ull);
    if (r[3] <= 0 || r[4] <= 0) return;
    uint32_t rx = (r[0] > 0) ? (uint32_t)r[0] : 0u;
    uint32_t ry = (r[1] > 0) ? (uint32_t)r[1] : 0u;
    uint32_t rz = (r[2] > 0) ? (uint32_t)r[2] : 0u;
    uint32_t rw = (uint32_t)r[3];
    uint32_t rh = (uint32_t)r[4];
    uint32_t rd = (r[5] > 0) ? (uint32_t)r[5] : 1u;

    uint32_t mip = 0u;
    uint32_t base_layer = 0u;
    if (view_ga) {
        NvnTextureView view;
        nvn_read_texture_view(view_ga, &view);
        if (view.setmask & 1u) mip = view.base_level;
        if (view.setmask & 2u) base_layer = view.min_layer;
    }
    uint32_t max_levels = t->layout.levels ? t->layout.levels : 1u;
    if (mip >= max_levels) return;
    uint32_t max_layers = t->layout.layers ? t->layout.layers : 1u;
    bool is_3d = (t->target == 2u);

    const FormatInfo *f = t->layout.fmt ? t->layout.fmt : nvn_format_info(t->format);
    uint32_t bw  = f->bw ? f->bw : 1u;
    uint32_t bh  = f->bh ? f->bh : 1u;
    uint32_t bpb = f->bpb ? f->bpb : 4u;
    uint32_t wb  = (rw + bw - 1u) / bw;
    uint32_t hb  = (rh + bh - 1u) / bh;
    if (wb == 0u || hb == 0u) return;
    uint32_t copy_bytes   = wb * bpb;
    size_t dst_row_stride = row_stride ? (size_t)row_stride : (size_t)copy_bytes;
    size_t dst_img_stride = img_stride ? (size_t)img_stride : (dst_row_stride * (size_t)hb);
    size_t row_copy_bytes = ((size_t)copy_bytes <= dst_row_stride) ? (size_t)copy_bytes : dst_row_stride;
    size_t slice_need     = (hb > 1u ? (size_t)(hb - 1u) * dst_row_stride : 0u) + row_copy_bytes;

    LevelLayout ll = tegra_level(&t->layout, mip);
    uint32_t max_slices = is_3d ? (ll.d ? ll.d : 1u) : max_layers;

#ifdef __WIIU__
    extern void gx2_tex_readback_linear_region(NvnTexture *src_tex, uint8_t *dst_bytes,
                                               uint32_t dst_row_pitch, uint32_t x, uint32_t y,
                                               uint32_t w, uint32_t h, uint32_t mip, uint32_t slice);
    for (uint32_t z = 0u; z < rd; z++) {
        uint32_t slice = is_3d ? (rz + z) : (base_layer + rz + z);
        if (slice >= max_slices) break;
        uint64_t zdst_ga = data_ga + (uint64_t)z * (uint64_t)dst_img_stride;
        if (zdst_ga < GUEST_LO || zdst_ga >= GUEST_HI ||
            slice_need > (size_t)(GUEST_HI - zdst_ga)) break;
        gx2_tex_readback_linear_region(t, (uint8_t *)g_ptr(zdst_ga), (uint32_t)dst_row_stride,
                                       rx, ry, rw, rh, mip, slice);
    }
#else
    if (t->addr < GUEST_LO || t->addr >= GUEST_HI) return;
    uint32_t x0 = rx / bw;
    uint32_t y0 = ry / bh;
    if (x0 >= ll.wb || y0 >= ll.hb) return;
    uint32_t rwb = (wb > ll.wb - x0) ? (ll.wb - x0) : wb;
    uint32_t rhb = (hb > ll.hb - y0) ? (ll.hb - y0) : hb;
    uint32_t rcb = rwb * bpb;
    if ((size_t)rcb > dst_row_stride) rcb = (uint32_t)dst_row_stride;
    const uint8_t *src_base = (const uint8_t *)g_cptr(t->addr);

    if (NVN_TEX_LINEAR(t->flags)) {
        bool preconv_linear = (t->packaged_layout || max_levels > 1u || max_layers > 1u ||
                               nvn_format_is_compressed(t->format) || t->stride == 0ull);
        uint32_t src_row_pitch = (!preconv_linear && mip == 0u && t->stride)
                               ? (uint32_t)t->stride : (ll.wb * bpb);
        uint64_t mip_off = 0ull;
        uint64_t layer_stride = (uint64_t)src_row_pitch * (uint64_t)ll.hb * (uint64_t)(ll.d ? ll.d : 1u);
        if (preconv_linear) {
            uint64_t cur = 0ull;
            for (uint32_t m = 0u; m < max_levels; m++) {
                cur = (cur + 63ull) & ~63ull;
                if (m == mip) mip_off = cur;
                LevelLayout lm = tegra_level(&t->layout, m);
                cur += (uint64_t)lm.wb * (uint64_t)lm.hb * (uint64_t)(lm.d ? lm.d : 1u) * (uint64_t)bpb;
            }
            layer_stride = (max_layers > 1u) ? ((cur + 511ull) & ~511ull) : cur;
        }
        for (uint32_t z = 0u; z < rd; z++) {
            uint32_t slice = is_3d ? (rz + z) : (base_layer + rz + z);
            if (slice >= max_slices) break;
            uint64_t zdst_ga = data_ga + (uint64_t)z * (uint64_t)dst_img_stride;
            if (zdst_ga < GUEST_LO || zdst_ga >= GUEST_HI ||
                slice_need > (size_t)(GUEST_HI - zdst_ga)) break;
            uint8_t *zdst = (uint8_t *)g_ptr(zdst_ga);
            const uint8_t *zsrc = is_3d
                ? (src_base + mip_off + (size_t)slice * (size_t)ll.hb * (size_t)src_row_pitch)
                : (src_base + (uint64_t)slice * layer_stride + mip_off);
            for (uint32_t y = 0u; y < rhb; y++) {
                memcpy(zdst + (size_t)y * dst_row_stride,
                       zsrc + (size_t)(y0 + y) * src_row_pitch + (size_t)x0 * bpb,
                       rcb);
            }
        }
        return;
    }

    if (!t->layout.fmt) return;
    uint64_t layer_stride = tegra_layer_size(&t->layout);
    for (uint32_t z = 0u; z < rd; z++) {
        uint32_t slice = is_3d ? (rz + z) : (base_layer + rz + z);
        if (slice >= max_slices) break;
        uint64_t zdst_ga = data_ga + (uint64_t)z * (uint64_t)dst_img_stride;
        if (zdst_ga < GUEST_LO || zdst_ga >= GUEST_HI ||
            slice_need > (size_t)(GUEST_HI - zdst_ga)) break;
        uint8_t *zdst = (uint8_t *)g_ptr(zdst_ga);
        const uint8_t *src_mip = is_3d
            ? (src_base + ll.offset)
            : (src_base + (uint64_t)slice * layer_stride + ll.offset);
        tegra_deswizzle_region(src_mip, zdst, ll.wb, ll.hb, bpb,
                               ll.block_height_log2, ll.block_depth_log2,
                               x0, y0, is_3d ? slice : 0u, rwb, rhb, 1u, dst_row_stride);
    }
#endif
}

NVN_FN(nvnTextureWriteTexels) {
    texture_write_texels_common(HOST(NvnTexture, A(0)), A(1), A(2), A(3), 0ull, 0ull);
}
NVN_FN(nvnTextureWriteTexelsStrided) {
    texture_write_texels_common(HOST(NvnTexture, A(0)), A(1), A(2), A(3), A(4), A(5));
}
NVN_FN(nvnTextureReadTexels) {
    texture_read_texels_common(HOST(NvnTexture, A(0)), A(1), A(2), A(3), 0ull, 0ull);
}
NVN_FN(nvnTextureReadTexelsStrided) {
    texture_read_texels_common(HOST(NvnTexture, A(0)), A(1), A(2), A(3), A(4), A(5));
}

// ================================================================== samplers
// SamplerBuilder guest layout (all LE):
//   0x00: device (u64)
//   0x08: min_filter (u32), 0x0C: mag_filter (u32)
//   0x10: wrap[0..2] (3 x u32)
//   0x1C: compare_mode (u32), 0x20: compare_func (u32), 0x24: reduction (u32)
//   0x28: lod_min (f32), 0x2C: lod_max (f32), 0x30: lod_bias (f32), 0x34: max_aniso (f32)
//   0x38: border[0..3] (4 x f32)
static void read_sampler_builder(uint64_t b, NvnSamplerDesc *d) {
    memset(d, 0, sizeof *d);
    d->min_filter   = g_ld32(b + 0x08);
    d->mag_filter   = g_ld32(b + 0x0C);
    d->wrap[0]      = g_ld32(b + 0x10);
    d->wrap[1]      = g_ld32(b + 0x14);
    d->wrap[2]      = g_ld32(b + 0x18);
    d->compare_mode = g_ld32(b + 0x1C);
    d->compare_func = g_ld32(b + 0x20);
    d->reduction    = g_ld32(b + 0x24);
    d->lod_min      = g_ldf32(b + 0x28);
    d->lod_max      = g_ldf32(b + 0x2C);
    d->lod_bias     = g_ldf32(b + 0x30);
    d->max_aniso    = g_ldf32(b + 0x34);
    for (int i = 0; i < 4; i++) d->border[i] = g_ldf32(b + 0x38 + (uint64_t)i * 4ull);
}

NVN_FN(nvnSamplerBuilderSetDevice) { g_st64(A(0) + 0x00, A(1)); }
NVN_FN(nvnSamplerBuilderSetDefaults) {
    g_zero(A(0) + 0x08, 0x40);
    g_st32(A(0) + 0x10, 1u); // REPEAT
    g_st32(A(0) + 0x14, 1u);
    g_st32(A(0) + 0x18, 1u);
    g_st32(A(0) + 0x20, 4u); // LEQUAL
    g_stf32(A(0) + 0x28, 0.0f);
    g_stf32(A(0) + 0x2C, 1000.0f);
    g_stf32(A(0) + 0x30, 0.0f);
    g_stf32(A(0) + 0x34, 1.0f);
}
NVN_FN(nvnSamplerBuilderSetMinMagFilter) {
    g_st32(A(0) + 0x08, (uint32_t)A(1));
    g_st32(A(0) + 0x0C, (uint32_t)A(2));
}
NVN_FN(nvnSamplerBuilderSetWrapMode) {
    g_st32(A(0) + 0x10, (uint32_t)A(1));
    g_st32(A(0) + 0x14, (uint32_t)A(2));
    g_st32(A(0) + 0x18, (uint32_t)A(3));
}
NVN_FN(nvnSamplerBuilderSetLodClamp) {
    g_stf32(A(0) + 0x28, AF(0));
    g_stf32(A(0) + 0x2C, AF(1));
}
NVN_FN(nvnSamplerBuilderSetLodBias) { g_stf32(A(0) + 0x30, AF(0)); }
NVN_FN(nvnSamplerBuilderSetCompare) {
    g_st32(A(0) + 0x1C, (uint32_t)A(1));
    g_st32(A(0) + 0x20, (uint32_t)A(2));
}
NVN_FN(nvnSamplerBuilderSetBorderColor) {
    if (A(1)) {
        for (int i = 0; i < 4; i++) g_st32(A(0) + 0x38 + (uint64_t)i * 4ull, g_ld32(A(1) + (uint64_t)i * 4ull));
    }
}
NVN_FN(nvnSamplerBuilderSetBorderColori)  { hle_nvnSamplerBuilderSetBorderColor(c); }
NVN_FN(nvnSamplerBuilderSetBorderColorui) { hle_nvnSamplerBuilderSetBorderColor(c); }
NVN_FN(nvnSamplerBuilderSetMaxAnisotropy)  { g_stf32(A(0) + 0x34, AF(0)); }
NVN_FN(nvnSamplerBuilderSetReductionFilter){ g_st32(A(0) + 0x24, (uint32_t)A(1)); }
NVN_FN(nvnSamplerBuilderSetLodSnap)        { (void)c; }

NVN_FN(nvnSamplerBuilderGetDevice) { RET(g_ld64(A(0) + 0x00)); }
NVN_FN(nvnSamplerBuilderGetMinMagFilter) {
    if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x08));
    if (A(2)) g_st32(A(2), g_ld32(A(0) + 0x0C));
}
NVN_FN(nvnSamplerBuilderGetWrapMode) {
    for (int i = 0; i < 3; i++) {
        if (A(1 + i)) g_st32(A(1 + i), g_ld32(A(0) + 0x10 + (uint64_t)i * 4ull));
    }
}
NVN_FN(nvnSamplerBuilderGetLodClamp) {
    if (A(1)) g_stf32(A(1), g_ldf32(A(0) + 0x28));
    if (A(2)) g_stf32(A(2), g_ldf32(A(0) + 0x2C));
}
NVN_FN(nvnSamplerBuilderGetLodBias) { RETF(g_ldf32(A(0) + 0x30)); }
NVN_FN(nvnSamplerBuilderGetCompare) {
    if (A(1)) g_st32(A(1), g_ld32(A(0) + 0x1C));
    if (A(2)) g_st32(A(2), g_ld32(A(0) + 0x20));
}
NVN_FN(nvnSamplerBuilderGetBorderColor) {
    if (A(1)) {
        for (int i = 0; i < 4; i++) g_st32(A(1) + (uint64_t)i * 4ull, g_ld32(A(0) + 0x38 + (uint64_t)i * 4ull));
    }
}
NVN_FN(nvnSamplerBuilderGetBorderColori)   { hle_nvnSamplerBuilderGetBorderColor(c); }
NVN_FN(nvnSamplerBuilderGetBorderColorui)  { hle_nvnSamplerBuilderGetBorderColor(c); }
NVN_FN(nvnSamplerBuilderGetMaxAnisotropy)  { RETF(g_ldf32(A(0) + 0x34)); }
NVN_FN(nvnSamplerBuilderGetReductionFilter){ RET(g_ld32(A(0) + 0x24)); }
NVN_FN(nvnSamplerBuilderGetLodSnap)        { RETF(0.0f); }

NVN_FN(nvnSamplerInitialize) {
    NvnSamplerDesc *d = (NvnSamplerDesc *)calloc(1, sizeof *d);
    read_sampler_builder(A(1), d);
    SET_HOST(A(0), d);
    RET(1);
}
NVN_FN(nvnSamplerFinalize) {
    NvnSamplerDesc *d = HOST(NvnSamplerDesc, A(0));
    if (d) {
        pool_mtx_lock();
        void *old_be = d->backend;
        d->backend = NULL;
        pool_mtx_unlock();
        if (old_be) backend_sampler_destroyed(old_be);
        free(d);
    }
    SET_HOST(A(0), NULL);
}
NVN_FN(nvnSamplerSetDebugLabel) { (void)c; }

#define SMP HOST(NvnSamplerDesc, A(0))
NVN_FN(nvnSamplerGetMinMagFilter) {
    NvnSamplerDesc *d = SMP;
    if (!d) return;
    if (A(1)) g_st32(A(1), d->min_filter);
    if (A(2)) g_st32(A(2), d->mag_filter);
}
NVN_FN(nvnSamplerGetWrapMode) {
    NvnSamplerDesc *d = SMP;
    if (!d) return;
    for (int i = 0; i < 3; i++) if (A(1 + i)) g_st32(A(1 + i), d->wrap[i]);
}
NVN_FN(nvnSamplerGetLodClamp) {
    NvnSamplerDesc *d = SMP;
    if (!d) return;
    if (A(1)) g_stf32(A(1), d->lod_min);
    if (A(2)) g_stf32(A(2), d->lod_max);
}
NVN_FN(nvnSamplerGetLodBias) { NvnSamplerDesc *d = SMP; RETF(d ? d->lod_bias : 0.0f); }
NVN_FN(nvnSamplerGetCompare) {
    NvnSamplerDesc *d = SMP;
    if (!d) return;
    if (A(1)) g_st32(A(1), d->compare_mode);
    if (A(2)) g_st32(A(2), d->compare_func);
}
NVN_FN(nvnSamplerGetBorderColor) {
    NvnSamplerDesc *d = SMP;
    if (!d || !A(1)) return;
    for (int i = 0; i < 4; i++) g_stf32(A(1) + (uint64_t)i * 4ull, d->border[i]);
}
NVN_FN(nvnSamplerGetBorderColori)   { hle_nvnSamplerGetBorderColor(c); }
NVN_FN(nvnSamplerGetBorderColorui)  { hle_nvnSamplerGetBorderColor(c); }
NVN_FN(nvnSamplerGetMaxAnisotropy)  { NvnSamplerDesc *d = SMP; RETF(d ? d->max_aniso : 1.0f); }
NVN_FN(nvnSamplerGetReductionFilter){ NvnSamplerDesc *d = SMP; RET(d ? d->reduction : 0); }
NVN_FN(nvnSamplerCompare) {
    NvnSamplerDesc *a = HOST(NvnSamplerDesc, A(0));
    NvnSamplerDesc *b = HOST(NvnSamplerDesc, A(1));
    if (!a || !b) { RET(a == b); return; }
    RET(memcmp(a, b, offsetof(NvnSamplerDesc, backend)) == 0);
}
NVN_FN(nvnSamplerGetDebugID) { RET(A(0)); }

// ================================================================== descriptor pools
NvnDescPool *g_texture_pools[64];
NvnDescPool *g_sampler_pools[64];

static NvnDescPool *desc_pool_init(uint64_t guest, uint64_t pool_ga, uint64_t off,
                                   int count, size_t entry_sz, NvnDescPool **reg) {
    ensure_locks();
    NvnPool *p = NVN_HOST(NvnPool, pool_ga);
    NvnDescPool *d = (NvnDescPool *)calloc(1, sizeof *d);
    d->addr    = (p ? p->storage : 0) + off;
    d->count   = count;
    d->entries = calloc((size_t)(count > 0 ? count : 1), entry_sz);
    SET_HOST(guest, d);
    g_st64(guest + 8,  pool_ga);
    g_st64(guest + 16, off);
    g_st32(guest + 24, (uint32_t)count);
    pool_mtx_lock();
    for (int i = 0; i < 64; i++) {
        if (!reg[i]) { reg[i] = d; break; }
    }
    pool_mtx_unlock();
    return d;
}

NVN_FN(nvnTexturePoolInitialize) {
    desc_pool_init(A(0), A(1), A(2), (int)A(3), sizeof(NvnTexEntry), g_texture_pools);
    RET(1);
}
NVN_FN(nvnTexturePoolFinalize) {
    NvnDescPool *d = HOST(NvnDescPool, A(0));
    SET_HOST(A(0), NULL);
    if (d) {
        backend_desc_finalize_tex_pool(d);
    }
}
NVN_FN(nvnTexturePoolSetDebugLabel)   { (void)c; }
NVN_FN(nvnTexturePoolGetMemoryPool)   { RET(g_ld64(A(0) + 8)); }
NVN_FN(nvnTexturePoolGetMemoryOffset) { RET(g_ld64(A(0) + 16)); }
NVN_FN(nvnTexturePoolGetSize)         { RET(g_ld32(A(0) + 24)); }

void nvn_desc_apply_reg_tex(NvnDescPool *d, int id, NvnTexture *new_tex,
                            const NvnTextureView *view, bool has_view) {
    if (!d || !d->entries || id < 0 || id >= d->count) return;
    if (has_view && view) {
        nvn_texture_note_view(new_tex, view);
    }
    NvnTexEntry *e = &((NvnTexEntry *)d->entries)[id];
    pool_mtx_lock();
    uint32_t pg = g_nvn_tex_pool_write_gen;
    __atomic_store_n(&g_nvn_tex_pool_write_gen, pg + 1u, __ATOMIC_RELEASE);
    // Even/odd seqlock on e->view_gen so readers never observe a torn entry
    uint32_t g = e->view_gen;
    __atomic_store_n(&e->view_gen, g + 1u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // O(1) unlink from previous texture's intrusive doubly-linked entry list
    NvnTexture *old_tex = e->tex;
    if (old_tex) {
        if (e->tex_prev) e->tex_prev->tex_next = e->tex_next;
        else if (old_tex->pool_entry_head == e) old_tex->pool_entry_head = e->tex_next;
        if (e->tex_next) e->tex_next->tex_prev = e->tex_prev;
        e->tex_prev = NULL;
        e->tex_next = NULL;
        if (old_tex->pool_refs) old_tex->pool_refs--;
    }

    // O(1) prepend onto new texture's intrusive doubly-linked entry list
    e->tex = new_tex;
    if (new_tex) {
        e->tex_prev = NULL;
        e->tex_next = new_tex->pool_entry_head;
        if (new_tex->pool_entry_head) new_tex->pool_entry_head->tex_prev = e;
        new_tex->pool_entry_head = e;
        new_tex->pool_refs++;
    }

    e->dead_format = 0;
    e->has_view    = has_view;
    if (has_view && view) e->view = *view;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&e->view_gen, g + 2u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    uint32_t pg_done = pg + 2u;
    __atomic_store_n(&g_nvn_tex_pool_write_gen, pg_done ? pg_done : 2u, __ATOMIC_RELEASE);
    pool_mtx_unlock();
}

static void register_texture(Cpu * __restrict c) {
    NvnDescPool *d = HOST(NvnDescPool, A(0));
    int id = (int)A(1);
    if (!d || id < 0 || id >= d->count) return;
    NvnTexture *new_tex = HOST(NvnTexture, A(2));
    NvnTextureView tmp_view;
    bool has_view = (A(3) != 0);
    if (has_view) {
        nvn_read_texture_view(A(3), &tmp_view);
    }
    backend_desc_reg_tex(d, id, new_tex, has_view ? &tmp_view : NULL, has_view);
}

static void pool_entries_forget(NvnTexture *t) {
    // O(1) lock-free fast-skip for unregistered textures (eliminates mutex + O(N) pool scan!)
    if (!t || !__atomic_load_n(&t->pool_entry_head, __ATOMIC_RELAXED) || !pool_mtx_ready()) return;
    pool_mtx_lock();
    NvnTexEntry *e = t->pool_entry_head;
    if (!e) { pool_mtx_unlock(); return; }
    uint32_t pg = g_nvn_tex_pool_write_gen;
    __atomic_store_n(&g_nvn_tex_pool_write_gen, pg + 1u, __ATOMIC_RELEASE);
    while (e) {
        NvnTexEntry *next = e->tex_next;
        uint32_t g = e->view_gen;
        __atomic_store_n(&e->view_gen, g + 1u, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        e->tex         = NULL;
        e->has_view    = false;
        e->dead_format = t->format + 1u;
        e->tex_prev    = NULL;
        e->tex_next    = NULL;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(&e->view_gen, g + 2u, __ATOMIC_RELAXED);
        e = next;
    }
    t->pool_entry_head = NULL;
    t->pool_refs       = 0u;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    uint32_t pg_done = pg + 2u;
    __atomic_store_n(&g_nvn_tex_pool_write_gen, pg_done ? pg_done : 2u, __ATOMIC_RELEASE);
    pool_mtx_unlock();
}

void nvn_desc_apply_finalize_tex(NvnTexture *t) {
    if (!t) return;
    backend_forget_nvn_tex(t);
    pool_entries_forget(t);
    backend_texture_destroyed(t);
    free(t);
}

void nvn_desc_apply_finalize_tex_pool(NvnDescPool *d) {
    if (!d) return;
    backend_forget_tex_pool(d);
    pool_mtx_lock();
    for (int i = 0; i < 64; i++) {
        if (g_texture_pools[i] == d) { g_texture_pools[i] = NULL; break; }
    }
    uint32_t pg = g_nvn_tex_pool_write_gen;
    __atomic_store_n(&g_nvn_tex_pool_write_gen, pg + 1u, __ATOMIC_RELEASE);
    if (d->entries) {
        NvnTexEntry *arr = (NvnTexEntry *)d->entries;
        for (int i = 0; i < d->count; i++) {
            NvnTexEntry *e = &arr[i];
            NvnTexture *old_tex = e->tex;
            if (old_tex) {
                if (e->tex_prev) e->tex_prev->tex_next = e->tex_next;
                else if (old_tex->pool_entry_head == e) old_tex->pool_entry_head = e->tex_next;
                if (e->tex_next) e->tex_next->tex_prev = e->tex_prev;
                e->tex_prev = NULL;
                e->tex_next = NULL;
                e->tex      = NULL;
                if (old_tex->pool_refs) old_tex->pool_refs--;
            }
            if (e->view_cache) {
                free(e->view_cache);
                e->view_cache = NULL;
            }
        }
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    uint32_t pg_done = pg + 2u;
    __atomic_store_n(&g_nvn_tex_pool_write_gen, pg_done ? pg_done : 2u, __ATOMIC_RELEASE);
    pool_mtx_unlock();
    free(d->entries);
    free(d);
}

void nvn_dead_slot_sampled(const NvnTexEntry *e, uint32_t slot) {
    static int s_nlog = 0;
    if (s_nlog < 8) {
        s_nlog++;
        LOG("[nvn] draw samples finalized texture slot %u (fmt 0x%x)\n",
            slot, e ? (e->dead_format - 1u) : 0u);
    }
}

NVN_FN(nvnTexturePoolRegisterTexture) { register_texture(c); }
NVN_FN(nvnTexturePoolRegisterImage)   { register_texture(c); }

NVN_FN(nvnSamplerPoolInitialize) {
    desc_pool_init(A(0), A(1), A(2), (int)A(3), sizeof(NvnSamplerDesc), g_sampler_pools);
    RET(1);
}
NVN_FN(nvnSamplerPoolFinalize) {
    NvnDescPool *d = HOST(NvnDescPool, A(0));
    SET_HOST(A(0), NULL);
    if (d) {
        backend_desc_finalize_smp_pool(d);
    }
}
NVN_FN(nvnSamplerPoolSetDebugLabel)   { (void)c; }
NVN_FN(nvnSamplerPoolGetMemoryPool)   { RET(g_ld64(A(0) + 8)); }
NVN_FN(nvnSamplerPoolGetMemoryOffset) { RET(g_ld64(A(0) + 16)); }
NVN_FN(nvnSamplerPoolGetSize)         { RET(g_ld32(A(0) + 24)); }

void nvn_desc_apply_reg_smp(NvnDescPool *d, int id, const NvnSamplerDesc *src) {
    if (!d || !d->entries || !src || id < 0 || id >= d->count) return;
    pool_mtx_lock();
    uint32_t pg = g_nvn_smp_pool_write_gen;
    __atomic_store_n(&g_nvn_smp_pool_write_gen, pg + 1u, __ATOMIC_RELEASE);
    NvnSamplerDesc *dst = &((NvnSamplerDesc *)d->entries)[id];
    uint32_t g = dst->gen;
    __atomic_store_n(&dst->gen, g + 1u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    void *old_be = dst->backend;
    dst->backend = NULL;
    memcpy(dst, src, offsetof(NvnSamplerDesc, backend));
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&dst->gen, g + 2u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    uint32_t pg_done = pg + 2u;
    __atomic_store_n(&g_nvn_smp_pool_write_gen, pg_done ? pg_done : 2u, __ATOMIC_RELEASE);
    pool_mtx_unlock();
    if (old_be) backend_sampler_destroyed(old_be);
}

void nvn_desc_apply_finalize_smp_pool(NvnDescPool *d) {
    if (!d) return;
    backend_forget_smp_pool(d);
    pool_mtx_lock();
    for (int i = 0; i < 64; i++) {
        if (g_sampler_pools[i] == d) { g_sampler_pools[i] = NULL; break; }
    }
    uint32_t pg = g_nvn_smp_pool_write_gen;
    __atomic_store_n(&g_nvn_smp_pool_write_gen, pg + 1u, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    uint32_t pg_done = pg + 2u;
    __atomic_store_n(&g_nvn_smp_pool_write_gen, pg_done ? pg_done : 2u, __ATOMIC_RELEASE);
    pool_mtx_unlock();
    if (d->entries) {
        NvnSamplerDesc *arr = (NvnSamplerDesc *)d->entries;
        for (int i = 0; i < d->count; i++) {
            void *old_be = arr[i].backend;
            arr[i].backend = NULL;
            if (old_be) backend_sampler_destroyed(old_be);
        }
    }
    free(d->entries);
    free(d);
}

NVN_FN(nvnSamplerPoolRegisterSampler) {
    NvnDescPool *d = HOST(NvnDescPool, A(0));
    NvnSamplerDesc *src = HOST(NvnSamplerDesc, A(2));
    int id = (int)A(1);
    if (d && src && id >= 0 && id < d->count) {
        backend_desc_reg_smp(d, id, src);
    }
}
NVN_FN(nvnSamplerPoolRegisterSamplerBuilder) {
    NvnDescPool *d = HOST(NvnDescPool, A(0));
    int id = (int)A(1);
    if (d && A(2) && id >= 0 && id < d->count) {
        NvnSamplerDesc tmp;
        memset(&tmp, 0, sizeof tmp);
        read_sampler_builder(A(2), &tmp);
        backend_desc_reg_smp(d, id, &tmp);
    }
}

// ================================================================== programs
NVN_FN(nvnProgramInitialize)       { SET_HOST(A(0), calloc(1, sizeof(NvnProgram))); RET(1); }
NVN_FN(nvnProgramFinalize) {
    NvnProgram *p = HOST(NvnProgram, A(0));
    SET_HOST(A(0), NULL);
    if (p) backend_program_destroyed(p);
}
NVN_FN(nvnProgramSetDebugLabel)    { (void)c; }
NVN_FN(nvnProgramSetSampleShading) { (void)c; }
NVN_FN(nvnProgramSetSubroutineLinkage) { (void)c; RET(1); }

static void set_shaders(Cpu * __restrict c, uint64_t stride) {
    NvnProgram *p = HOST(NvnProgram, A(0));
    int n = (int)A(1);
    uint64_t data_ga = A(2);
    if (!p || !data_ga) { RET(0); return; }
    if (p->backend != NULL || p->stage_mask != 0u) {
        backend_drain_fifo();
    }
    memset(p->stages, 0, sizeof p->stages);
    p->stage_mask = 0;
    p->backend    = NULL;
    for (int i = 0; i < n; i++) {
        uint64_t entry_ga   = data_ga + (uint64_t)i * stride;
        uint64_t code_ga    = g_ld64(entry_ga + 0x00);
        uint64_t control_ga = g_ld64(entry_ga + 0x08);
        if (!code_ga || !control_ga) continue;
        uint32_t magic = g_ld32(code_ga);
        uint32_t sph0  = g_ld32(code_ga + 0x30);
        uint32_t stage;
        if (magic != 0x12345678u) {
            stage = 5u; // compute (no NVN graphics header)
        } else {
            switch ((sph0 >> 10) & 0xFu) {
            case 1u: stage = 0u; break; // vertex
            case 5u: stage = 1u; break; // fragment
            case 4u: stage = 2u; break; // geometry
            case 2u: stage = 3u; break; // tess control
            case 3u: stage = 4u; break; // tess eval
            default: stage = 5u; break; // compute
            }
        }
        NvnShaderStage *st = &p->stages[stage];
        st->stage        = stage;
        st->code_addr    = code_ga;
        st->control_addr = control_ga;
        st->const_offset = g_ld32(control_ga + 0x700);
        st->const_size   = g_ld32(control_ga + 0x6FC);
        st->hash         = nvn_shader_stage_hash(st);
        st->backend      = NULL;
        p->stage_mask   |= (1u << stage);
    }
    RET(1);
}

NVN_FN(nvnProgramSetShaders)    { set_shaders(c, 16ull); }
NVN_FN(nvnProgramSetShadersExt) { set_shaders(c, 24ull); }

// ================================================================== window
// WindowBuilder guest layout:
//   device@0 native@8 num@0x10 textures@0x18 interval@0x20 active@0x24
NVN_FN(nvnWindowBuilderSetDevice)       { g_st64(A(0) + 0x00, A(1)); }
NVN_FN(nvnWindowBuilderSetDefaults)     { g_zero(A(0) + 0x08, 0x20); g_st32(A(0) + 0x20, 1u); }
NVN_FN(nvnWindowBuilderSetNativeWindow) { g_st64(A(0) + 0x08, A(1)); }
NVN_FN(nvnWindowBuilderSetTextures) {
    g_st32(A(0) + 0x10, (uint32_t)A(1));
    g_st64(A(0) + 0x18, A(2));
}
NVN_FN(nvnWindowBuilderSetPresentInterval)   { g_st32(A(0) + 0x20, (uint32_t)A(1)); }
NVN_FN(nvnWindowBuilderSetNumActiveTextures) { g_st32(A(0) + 0x24, (uint32_t)A(1)); }
NVN_FN(nvnWindowBuilderGetDevice)            { RET(g_ld64(A(0) + 0x00)); }
NVN_FN(nvnWindowBuilderGetNativeWindow)      { RET(g_ld64(A(0) + 0x08)); }
NVN_FN(nvnWindowBuilderGetNumTextures)       { RET(g_ld32(A(0) + 0x10)); }
NVN_FN(nvnWindowBuilderGetTexture) {
    int i   = (int)A(1);
    int num = (int)g_ld32(A(0) + 0x10);
    uint64_t arr = g_ld64(A(0) + 0x18);
    RET((arr && i >= 0 && i < num) ? g_ld64(arr + (uint64_t)i * 8ull) : 0ull);
}
NVN_FN(nvnWindowBuilderGetPresentInterval)   { RET(g_ld32(A(0) + 0x20)); }
NVN_FN(nvnWindowBuilderGetNumActiveTextures) { RET(g_ld32(A(0) + 0x24)); }

NVN_FN(nvnWindowInitialize) {
    NvnWindow *w = (NvnWindow *)calloc(1, sizeof *w);
    w->num = (int)g_ld32(A(1) + 0x10);
    if (w->num > 8) w->num = 8;
    uint64_t arr = g_ld64(A(1) + 0x18);
    for (int i = 0; i < w->num; i++) {
        w->textures[i] = arr ? g_ld64(arr + (uint64_t)i * 8ull) : 0ull;
        NvnTexture *t  = HOST(NvnTexture, w->textures[i]);
        if (t) t->flags |= NVN_TEX_HOST_WINDOW;
    }
    w->interval = (int)g_ld32(A(1) + 0x20);
    uint32_t act = g_ld32(A(1) + 0x24);
    w->active   = act ? (int)act : w->num;
    SET_HOST(A(0), w);
    g_present_interval = w->interval > 0 ? w->interval : 2;
    backend_set_swap_interval(g_present_interval);
    LOG("[nvn] window initialized: %d textures, interval=%d\n", w->num, w->interval);
    RET(1);
}
NVN_FN(nvnWindowFinalize)      { backend_sync(); free(HOST(NvnWindow, A(0))); SET_HOST(A(0), NULL); }
NVN_FN(nvnWindowSetDebugLabel) { (void)c; }

#define WIN HOST(NvnWindow, A(0))
NVN_FN(nvnWindowGetNativeWindow)      { (void)c; RET(0); }
NVN_FN(nvnWindowGetNumTextures)       { NvnWindow *w = WIN; RET(w ? w->num : 0); }
NVN_FN(nvnWindowGetNumActiveTextures) { NvnWindow *w = WIN; RET(w ? w->active : 0); }
NVN_FN(nvnWindowSetNumActiveTextures) { NvnWindow *w = WIN; if (w) w->active = (int)A(1); }
NVN_FN(nvnWindowGetPresentInterval)   { NvnWindow *w = WIN; RET(w ? w->interval : 1); }
NVN_FN(nvnWindowSetPresentInterval) {
    NvnWindow *w = WIN;
    if (w) {
        w->interval        = (int)A(1);
        g_present_interval = w->interval > 0 ? w->interval : 1;
        backend_set_swap_interval(g_present_interval);
    }
}
NVN_FN(nvnWindowSetCrop) {
    NvnWindow *w = WIN;
    if (!w) return;
    w->crop[0] = (int)A(1); w->crop[1] = (int)A(2);
    w->crop[2] = (int)A(3); w->crop[3] = (int)A(4);
}
NVN_FN(nvnWindowGetCrop) {
    NvnWindow *w = WIN;
    if (!w || !A(1)) return;
    for (int i = 0; i < 4; i++) g_st32(A(1) + (uint64_t)i * 4ull, (uint32_t)w->crop[i]);
}
NVN_FN(nvnWindowAcquireTexture) {
    NvnWindow *w = WIN;
    if (!w) { RET(0); return; }
    if (A(1)) {
        NvnSync *s = sync_of(A(1));
        s->signaled  = 1;
        s->seq       = 0ull;
        s->batch_seq = 0ull;
        __atomic_store_n(&s->pending, 0u, __ATOMIC_RELEASE);
    }
    if (A(2)) g_st32(A(2), (uint32_t)w->next);
    w->next = (w->next + 1) % (w->active > 0 ? w->active : 1);
    RET(0); // NVN_WINDOW_ACQUIRE_TEXTURE_RESULT_SUCCESS
}
NVN_FN(nvnQueueAcquireTexture) {
    NvnWindow *w = HOST(NvnWindow, A(1));
    if (!w) { RET(0); return; }
    if (A(2)) g_st32(A(2), (uint32_t)w->next);
    w->next = (w->next + 1) % (w->active > 0 ? w->active : 1);
    RET(0);
}
NVN_FN(nvnQueuePresentTexture) {
    g_nvn_presents++;
    uint32_t draws = ppc_xchg_u32(&g_nvn_frame_draws, 0u);
    g_nvn_last_frame_draws = draws;
    if (acnh_bot_enabled()) {
        acnh_bot_on_present(g_nvn_presents, draws);
    }
    if (g_nvn_presents == 1 || acnh_bot_should_dump_watermarks()) {
        acnh_dump_heap_watermarks(c);
    }
    NvnWindow *w = HOST(NvnWindow, A(1));
    int idx = (int)A(2);
    if (w && idx >= 0 && idx < w->num) {
        NvnTexture *tex = HOST(NvnTexture, w->textures[idx]);
        if (tex) backend_present(tex, w->crop);
    }
}

// ================================================================== small state objects
// BlendState (8 bytes): target, srcC, dstC, srcA, dstA, eqC, eqA, advanced
NVN_PUB_FN(nvnBlendStateSetDefaults) {
    g_st8(A(0) + 0, 0); g_st8(A(0) + 1, 2); g_st8(A(0) + 2, 1);
    g_st8(A(0) + 3, 2); g_st8(A(0) + 4, 1); g_st8(A(0) + 5, 1);
    g_st8(A(0) + 6, 1); g_st8(A(0) + 7, 0);
}
NVN_PUB_FN(nvnBlendStateSetBlendTarget) { g_st8(A(0) + 0, (uint8_t)A(1)); }
NVN_PUB_FN(nvnBlendStateSetBlendFunc) {
    g_st8(A(0) + 1, (uint8_t)A(1));
    g_st8(A(0) + 2, (uint8_t)A(2));
    g_st8(A(0) + 3, (uint8_t)A(3));
    g_st8(A(0) + 4, (uint8_t)A(4));
}
NVN_PUB_FN(nvnBlendStateSetBlendEquation) {
    g_st8(A(0) + 5, (uint8_t)A(1));
    g_st8(A(0) + 6, (uint8_t)A(2));
}
NVN_FN(nvnBlendStateSetAdvancedMode)            { g_st8(A(0) + 7, (uint8_t)A(1)); }
NVN_FN(nvnBlendStateSetAdvancedOverlap)         { (void)c; }
NVN_FN(nvnBlendStateSetAdvancedPremultipliedSrc){ (void)c; }
NVN_FN(nvnBlendStateSetAdvancedNormalizedDst)   { (void)c; }
NVN_FN(nvnBlendStateGetBlendTarget)             { RET(g_ld8(A(0) + 0)); }
NVN_FN(nvnBlendStateGetBlendFunc) {
    for (int i = 0; i < 4; i++) if (A(1 + i)) g_st32(A(1 + i), g_ld8(A(0) + 1 + (uint64_t)i));
}
NVN_FN(nvnBlendStateGetBlendEquation) {
    if (A(1)) g_st32(A(1), g_ld8(A(0) + 5));
    if (A(2)) g_st32(A(2), g_ld8(A(0) + 6));
}
NVN_FN(nvnBlendStateGetAdvancedMode)            { RET(g_ld8(A(0) + 7)); }
NVN_FN(nvnBlendStateGetAdvancedOverlap)         { (void)c; RET(0); }
NVN_FN(nvnBlendStateGetAdvancedPremultipliedSrc){ (void)c; RET(1); }
NVN_FN(nvnBlendStateGetAdvancedNormalizedDst)   { (void)c; RET(1); }

// ChannelMaskState (4 bytes LE): 4 bits per target
NVN_FN(nvnChannelMaskStateSetDefaults) { g_st32(A(0), 0xFFFFFFFFu); }
NVN_PUB_FN(nvnChannelMaskStateSetChannelMask) {
    int t = (int)A(1) & 7;
    uint32_t m = (A(2) ? 1u : 0u) | (A(3) ? 2u : 0u) | (A(4) ? 4u : 0u) | (A(5) ? 8u : 0u);
    uint32_t v = g_ld32(A(0));
    g_st32(A(0), (v & ~(0xFu << (t * 4))) | (m << (t * 4)));
}
NVN_FN(nvnChannelMaskStateGetChannelMask) {
    uint32_t m = g_ld32(A(0)) >> (((int)A(1) & 7) * 4);
    for (int i = 0; i < 4; i++) if (A(2 + i)) g_st8(A(2 + i), (uint8_t)((m >> i) & 1u));
}

// ColorState (4 bytes): [0]=blendEnableMask, [1]=logicOp, [2]=alphaTest
NVN_PUB_FN(nvnColorStateSetDefaults) {
    g_st8(A(0) + 0, 0);
    g_st8(A(0) + 1, 3); // COPY
    g_st8(A(0) + 2, 8); // ALWAYS
    g_st8(A(0) + 3, 0);
}
NVN_PUB_FN(nvnColorStateSetBlendEnable) {
    uint8_t m = g_ld8(A(0) + 0);
    uint8_t bit = (uint8_t)(1u << (A(1) & 7u));
    g_st8(A(0) + 0, A(2) ? (uint8_t)(m | bit) : (uint8_t)(m & ~bit));
}
NVN_PUB_FN(nvnColorStateSetLogicOp)    { g_st8(A(0) + 1, (uint8_t)A(1)); }
NVN_FN(nvnColorStateSetAlphaTest)  { g_st8(A(0) + 2, (uint8_t)A(1)); }
NVN_FN(nvnColorStateGetBlendEnable){ RET((g_ld8(A(0) + 0) >> (A(1) & 7u)) & 1u); }
NVN_FN(nvnColorStateGetLogicOp)    { RET(g_ld8(A(0) + 1)); }
NVN_FN(nvnColorStateGetAlphaTest)  { RET(g_ld8(A(0) + 2)); }

// DepthStencilState (8 bytes):
//   [0]=depthTest [1]=depthWrite [2]=depthFunc [3]=stencilTest
//   [4]=frontFunc|(backFunc<<4) [5..7]=packed ops (front fail,zfail,zpass; back fail,zfail,zpass)
NVN_FN(nvnDepthStencilStateSetDefaults) {
    g_st8(A(0) + 0, 0);
    g_st8(A(0) + 1, 1);
    g_st8(A(0) + 2, 2); // LESS
    g_st8(A(0) + 3, 0);
    g_st8(A(0) + 4, 0x88);
    g_st8(A(0) + 5, 0x11);
    g_st8(A(0) + 6, 0x11);
    g_st8(A(0) + 7, 0x11);
}
NVN_PUB_FN(nvnDepthStencilStateSetDepthTestEnable)   { g_st8(A(0) + 0, (uint8_t)A(1)); }
NVN_PUB_FN(nvnDepthStencilStateSetDepthWriteEnable)  { g_st8(A(0) + 1, (uint8_t)A(1)); }
NVN_PUB_FN(nvnDepthStencilStateSetDepthFunc)         { g_st8(A(0) + 2, (uint8_t)A(1)); }
NVN_PUB_FN(nvnDepthStencilStateSetStencilTestEnable) { g_st8(A(0) + 3, (uint8_t)A(1)); }
NVN_PUB_FN(nvnDepthStencilStateSetStencilFunc) {
    uint8_t d4 = g_ld8(A(0) + 4);
    int face = (int)A(1);
    if (face & 1) d4 = (uint8_t)((d4 & 0xF0u) | ((uint8_t)A(2) & 0x0Fu));
    if (face & 2) d4 = (uint8_t)((d4 & 0x0Fu) | (((uint8_t)A(2) & 0x0Fu) << 4));
    g_st8(A(0) + 4, d4);
}
NVN_PUB_FN(nvnDepthStencilStateSetStencilOp) {
    int face = (int)A(1);
    uint32_t ops = (uint32_t)((A(2) & 0xFu) | ((A(3) & 0xFu) << 4) | ((A(4) & 0xFu) << 8));
    uint32_t packed = (uint32_t)g_ld8(A(0) + 5)
                    | ((uint32_t)g_ld8(A(0) + 6) << 8)
                    | ((uint32_t)g_ld8(A(0) + 7) << 16);
    if (face & 1) packed = (packed & ~0xFFFu) | ops;
    if (face & 2) packed = (packed & 0xFFFu) | (ops << 12);
    g_st8(A(0) + 5, (uint8_t)(packed & 0xFFu));
    g_st8(A(0) + 6, (uint8_t)((packed >> 8) & 0xFFu));
    g_st8(A(0) + 7, (uint8_t)((packed >> 16) & 0xFFu));
}
NVN_FN(nvnDepthStencilStateGetDepthTestEnable)   { RET(g_ld8(A(0) + 0)); }
NVN_FN(nvnDepthStencilStateGetDepthWriteEnable)  { RET(g_ld8(A(0) + 1)); }
NVN_FN(nvnDepthStencilStateGetDepthFunc)         { RET(g_ld8(A(0) + 2)); }
NVN_FN(nvnDepthStencilStateGetStencilTestEnable) { RET(g_ld8(A(0) + 3)); }
NVN_FN(nvnDepthStencilStateGetStencilFunc) {
    uint8_t d4 = g_ld8(A(0) + 4);
    RET((A(1) & 2u) ? (d4 >> 4) : (d4 & 0x0Fu));
}
NVN_FN(nvnDepthStencilStateGetStencilOp) {
    uint32_t packed = (uint32_t)g_ld8(A(0) + 5)
                    | ((uint32_t)g_ld8(A(0) + 6) << 8)
                    | ((uint32_t)g_ld8(A(0) + 7) << 16);
    if (A(1) & 2u) packed >>= 12;
    for (int i = 0; i < 3; i++) {
        if (A(2 + i)) g_st32(A(2 + i), (packed >> (4 * i)) & 0xFu);
    }
}

// MultisampleState (0x18 bytes): enable@0 samples@4 raster@8 a2c@0xC a2cdither@0xD cov2color@0xE output@0xF mod@0x10
NVN_FN(nvnMultisampleStateSetDefaults) {
    g_zero(A(0), 0x18);
    g_st8(A(0) + 0x00, 1);
    g_st8(A(0) + 0x0D, 1);
}
NVN_FN(nvnMultisampleStateSetMultisampleEnable)       { g_st8(A(0) + 0x00, (uint8_t)A(1)); }
NVN_FN(nvnMultisampleStateSetSamples)                 { g_st32(A(0) + 0x04, (uint32_t)A(1)); }
NVN_FN(nvnMultisampleStateSetRasterSamples)           { g_st32(A(0) + 0x08, (uint32_t)A(1)); }
NVN_FN(nvnMultisampleStateSetAlphaToCoverageEnable)   { g_st8(A(0) + 0x0C, (uint8_t)A(1)); }
NVN_FN(nvnMultisampleStateSetAlphaToCoverageDither)   { g_st8(A(0) + 0x0D, (uint8_t)A(1)); }
NVN_FN(nvnMultisampleStateSetCoverageToColorEnable)   { g_st8(A(0) + 0x0E, (uint8_t)A(1)); }
NVN_FN(nvnMultisampleStateSetCoverageToColorOutput)   { g_st8(A(0) + 0x0F, (uint8_t)A(1)); }
NVN_FN(nvnMultisampleStateSetCoverageModulationMode)  { g_st8(A(0) + 0x10, (uint8_t)A(1)); }
NVN_FN(nvnMultisampleStateSetSampleLocations)         { (void)c; }
NVN_FN(nvnMultisampleStateSetSampleLocationsEnable)   { (void)c; }
NVN_FN(nvnMultisampleStateSetSampleLocationsGridEnable){ (void)c; }
NVN_FN(nvnMultisampleStateGetMultisampleEnable)       { RET(g_ld8(A(0) + 0x00)); }
NVN_FN(nvnMultisampleStateGetSamples)                 { RET(g_ld32(A(0) + 0x04)); }
NVN_FN(nvnMultisampleStateGetRasterSamples)           { RET(g_ld32(A(0) + 0x08)); }
NVN_FN(nvnMultisampleStateGetAlphaToCoverageEnable)   { RET(g_ld8(A(0) + 0x0C)); }
NVN_FN(nvnMultisampleStateGetAlphaToCoverageDither)   { RET(g_ld8(A(0) + 0x0D)); }
NVN_FN(nvnMultisampleStateGetCoverageToColorEnable)   { RET(g_ld8(A(0) + 0x0E)); }
NVN_FN(nvnMultisampleStateGetCoverageToColorOutput)   { RET(g_ld8(A(0) + 0x0F)); }
NVN_FN(nvnMultisampleStateGetCoverageModulationMode)  { RET(g_ld8(A(0) + 0x10)); }
NVN_FN(nvnMultisampleStateGetSampleLocationsEnable)   { (void)c; RET(0); }
NVN_FN(nvnMultisampleStateGetSampleLocationsGrid)     { (void)c; }
NVN_FN(nvnMultisampleStateGetSampleLocationsGridEnable){ (void)c; RET(0); }

// PolygonState (4 bytes): [0]=cull, [1]=frontFace, [2]=polygonMode, [3]=offsetEnables
NVN_FN(nvnPolygonStateSetDefaults) {
    g_st8(A(0) + 0, 0);
    g_st8(A(0) + 1, 1); // CCW
    g_st8(A(0) + 2, 2); // FILL
    g_st8(A(0) + 3, 0);
}
NVN_PUB_FN(nvnPolygonStateSetCullFace)             { g_st8(A(0) + 0, (uint8_t)A(1)); }
NVN_PUB_FN(nvnPolygonStateSetFrontFace)            { g_st8(A(0) + 1, (uint8_t)A(1)); }
NVN_PUB_FN(nvnPolygonStateSetPolygonMode)          { g_st8(A(0) + 2, (uint8_t)A(1)); }
NVN_PUB_FN(nvnPolygonStateSetPolygonOffsetEnables) { g_st8(A(0) + 3, (uint8_t)A(1)); }
NVN_FN(nvnPolygonStateGetCullFace)             { RET(g_ld8(A(0) + 0)); }
NVN_FN(nvnPolygonStateGetFrontFace)            { RET(g_ld8(A(0) + 1)); }
NVN_FN(nvnPolygonStateGetPolygonMode)          { RET(g_ld8(A(0) + 2)); }
NVN_FN(nvnPolygonStateGetPolygonOffsetEnables) { RET(g_ld8(A(0) + 3)); }

// VertexAttribState (4 bytes LE): format[7:0], stream[12:8], relOffset[31:13]
NVN_FN(nvnVertexAttribStateSetDefaults) { g_st32(A(0), 0); }
NVN_FN(nvnVertexAttribStateSetFormat) {
    uint32_t v = g_ld32(A(0));
    g_st32(A(0), (v & 0x1F00u) | (uint32_t)(A(1) & 0xFFu) | ((uint32_t)A(2) << 13));
}
NVN_FN(nvnVertexAttribStateSetStreamIndex) {
    uint32_t v = g_ld32(A(0));
    g_st32(A(0), (v & ~0x1F00u) | (((uint32_t)A(1) & 0x1Fu) << 8));
}
NVN_FN(nvnVertexAttribStateGetFormat) {
    uint32_t v = g_ld32(A(0));
    if (A(1)) g_st32(A(1), v & 0xFFu);
    if (A(2)) g_st64(A(2), (uint64_t)(v >> 13));
}
NVN_FN(nvnVertexAttribStateGetStreamIndex) { RET((g_ld32(A(0)) >> 8) & 0x1Fu); }

// VertexStreamState (8 bytes LE): stride@0 (u32), divisor@4 (u32)
NVN_FN(nvnVertexStreamStateSetDefaults) { g_st64(A(0), 0); }
NVN_FN(nvnVertexStreamStateSetStride)   { g_st32(A(0) + 0, (uint32_t)A(1)); }
NVN_FN(nvnVertexStreamStateSetDivisor)  { g_st32(A(0) + 4, (uint32_t)A(1)); }
NVN_FN(nvnVertexStreamStateGetStride)   { RET(g_ld32(A(0) + 0)); }
NVN_FN(nvnVertexStreamStateGetDivisor)  { RET(g_ld32(A(0) + 4)); }

// ================================================================== proc registry
#define E(name) { #name, hle_##name }

const NvnProcEntry g_nvn_object_procs[] = {
    E(nvnDeviceBuilderSetDefaults), E(nvnDeviceBuilderSetFlags), E(nvnDeviceBuilderGetFlags),
    E(nvnDeviceInitialize), E(nvnDeviceFinalize), E(nvnDeviceSetDebugLabel),
    E(nvnDeviceGetInteger), E(nvnDeviceGetProcAddress),
    E(nvnDeviceGetCurrentTimestampInNanoseconds), E(nvnDeviceGetTimestampInNanoseconds),
    E(nvnDeviceSetIntermediateShaderCache),
    E(nvnDeviceGetTextureHandle), E(nvnDeviceGetTexelFetchHandle), E(nvnDeviceGetImageHandle),
    E(nvnDeviceGetSeparateTextureHandle), E(nvnDeviceGetSeparateSamplerHandle),
    E(nvnDeviceInstallDebugCallback), E(nvnDeviceGenerateDebugDomainId),
    E(nvnDeviceSetWindowOriginMode), E(nvnDeviceGetWindowOriginMode),
    E(nvnDeviceSetDepthMode), E(nvnDeviceGetDepthMode),
    E(nvnDeviceRegisterFastClearColor), E(nvnDeviceRegisterFastClearColori),
    E(nvnDeviceRegisterFastClearColorui), E(nvnDeviceRegisterFastClearDepth),
    E(nvnDeviceApplyDeferredFinalizes), E(nvnDeviceFinalizeCommandHandle),
    E(nvnDeviceIsExternalDebuggerAttached), E(nvnDeviceWalkDebugDatabase),

    E(nvnQueueBuilderSetDevice), E(nvnQueueBuilderSetDefaults), E(nvnQueueBuilderSetFlags),
    E(nvnQueueBuilderSetCommandMemorySize), E(nvnQueueBuilderSetComputeMemorySize),
    E(nvnQueueBuilderSetControlMemorySize), E(nvnQueueBuilderSetQueueMemory),
    E(nvnQueueBuilderSetCommandFlushThreshold), E(nvnQueueBuilderSetQueuePriority),
    E(nvnQueueBuilderGetDevice), E(nvnQueueBuilderGetFlags),
    E(nvnQueueBuilderGetCommandMemorySize), E(nvnQueueBuilderGetComputeMemorySize),
    E(nvnQueueBuilderGetControlMemorySize), E(nvnQueueBuilderGetCommandFlushThreshold),
    E(nvnQueueBuilderGetQueuePriority), E(nvnQueueBuilderGetMemorySize),
    E(nvnQueueBuilderGetQueueMemorySize), E(nvnQueueBuilderGetMemory),
    E(nvnQueueInitialize), E(nvnQueueFinalize), E(nvnQueueSetDebugLabel),
    E(nvnQueueGetError), E(nvnQueueGetTotalCommandMemoryUsed),
    E(nvnQueueGetTotalControlMemoryUsed), E(nvnQueueGetTotalComputeMemoryUsed),
    E(nvnQueueResetMemoryUsageCounts), E(nvnQueueSubmitCommands),
    E(nvnQueueFlush), E(nvnQueueFinish), E(nvnQueueFenceSync), E(nvnQueueWaitSync),
    E(nvnQueueAcquireTexture), E(nvnQueuePresentTexture),

    E(nvnSyncInitialize), E(nvnSyncFinalize), E(nvnSyncSetDebugLabel), E(nvnSyncWait),
    E(nvnSyncCreateGLSync), E(nvnSyncInitializeFromFencedGLSync),

    E(nvnEventBuilderSetDefaults), E(nvnEventBuilderSetStorage), E(nvnEventBuilderGetStorage),
    E(nvnEventBuilderGetMemoryPool), E(nvnEventBuilderGetMemoryOffset),
    E(nvnEventInitialize), E(nvnEventFinalize), E(nvnEventGetValue), E(nvnEventSignal),
    E(nvnEventGetMemoryPool), E(nvnEventGetMemoryOffset),

    E(nvnMemoryPoolBuilderSetDevice), E(nvnMemoryPoolBuilderSetDefaults),
    E(nvnMemoryPoolBuilderSetFlags), E(nvnMemoryPoolBuilderSetStorage),
    E(nvnMemoryPoolBuilderGetDevice), E(nvnMemoryPoolBuilderGetFlags),
    E(nvnMemoryPoolBuilderGetMemory), E(nvnMemoryPoolBuilderGetSize),
    E(nvnMemoryPoolInitialize), E(nvnMemoryPoolFinalize), E(nvnMemoryPoolSetDebugLabel),
    E(nvnMemoryPoolMap), E(nvnMemoryPoolGetBufferAddress), E(nvnMemoryPoolGetSize),
    E(nvnMemoryPoolGetFlags), E(nvnMemoryPoolFlushMappedRange),
    E(nvnMemoryPoolInvalidateMappedRange), E(nvnMemoryPoolMapVirtual),

    E(nvnBufferBuilderSetDevice), E(nvnBufferBuilderSetDefaults), E(nvnBufferBuilderSetStorage),
    E(nvnBufferBuilderGetDevice), E(nvnBufferBuilderGetMemoryPool),
    E(nvnBufferBuilderGetMemoryOffset), E(nvnBufferBuilderGetSize),
    E(nvnBufferInitialize), E(nvnBufferFinalize), E(nvnBufferSetDebugLabel),
    E(nvnBufferMap), E(nvnBufferGetAddress), E(nvnBufferGetMemoryPool),
    E(nvnBufferGetMemoryOffset), E(nvnBufferGetSize), E(nvnBufferGetDebugID),
    E(nvnBufferFlushMappedRange), E(nvnBufferInvalidateMappedRange),

    E(nvnTextureBuilderSetDevice), E(nvnTextureBuilderSetDefaults),
    E(nvnTextureBuilderSetFlags), E(nvnTextureBuilderSetTarget),
    E(nvnTextureBuilderSetWidth), E(nvnTextureBuilderSetHeight), E(nvnTextureBuilderSetDepth),
    E(nvnTextureBuilderSetSize1D), E(nvnTextureBuilderSetSize2D), E(nvnTextureBuilderSetSize3D),
    E(nvnTextureBuilderSetLevels), E(nvnTextureBuilderSetFormat), E(nvnTextureBuilderSetSamples),
    E(nvnTextureBuilderSetSwizzle), E(nvnTextureBuilderSetDepthStencilMode),
    E(nvnTextureBuilderSetStride), E(nvnTextureBuilderSetStorage),
    E(nvnTextureBuilderSetPackagedTextureData), E(nvnTextureBuilderSetPackagedTextureLayout),
    E(nvnTextureBuilderSetGLTextureName), E(nvnTextureBuilderGetDevice),
    E(nvnTextureBuilderGetFlags), E(nvnTextureBuilderGetTarget),
    E(nvnTextureBuilderGetWidth), E(nvnTextureBuilderGetHeight), E(nvnTextureBuilderGetDepth),
    E(nvnTextureBuilderGetLevels), E(nvnTextureBuilderGetFormat), E(nvnTextureBuilderGetSamples),
    E(nvnTextureBuilderGetSwizzle), E(nvnTextureBuilderGetDepthStencilMode),
    E(nvnTextureBuilderGetStride), E(nvnTextureBuilderGetMemoryPool),
    E(nvnTextureBuilderGetMemoryOffset), E(nvnTextureBuilderGetPackagedTextureData),
    E(nvnTextureBuilderGetPackagedTextureLayout), E(nvnTextureBuilderGetGLTextureName),
    E(nvnTextureBuilderGetSparseTileLayout), E(nvnTextureBuilderGetZCullStorageSize),
    E(nvnTextureBuilderGetStorageClass), E(nvnTextureBuilderGetRawStorageClass),
    E(nvnTextureBuilderGetStorageSize), E(nvnTextureBuilderGetStorageAlignment),

    E(nvnTextureInitialize), E(nvnTextureFinalize), E(nvnTextureSetDebugLabel),
    E(nvnTextureGetFlags), E(nvnTextureGetTarget), E(nvnTextureGetWidth),
    E(nvnTextureGetHeight), E(nvnTextureGetDepth), E(nvnTextureGetLevels),
    E(nvnTextureGetFormat), E(nvnTextureGetSamples), E(nvnTextureGetSwizzle),
    E(nvnTextureGetDepthStencilMode), E(nvnTextureGetStride), E(nvnTextureGetTextureAddress),
    E(nvnTextureGetMemoryPool), E(nvnTextureGetMemoryOffset), E(nvnTextureGetStorageSize),
    E(nvnTextureGetDebugID), E(nvnTextureGetViewOffset), E(nvnTextureGetStorageClass),
    E(nvnTextureGetRawStorageClass), E(nvnTextureGetSparseTileLayout),
    E(nvnTextureGetZCullStorageSize), E(nvnTextureCompare),
    E(nvnTextureFlushTexels), E(nvnTextureInvalidateTexels),
    E(nvnTextureWriteTexels), E(nvnTextureWriteTexelsStrided),
    E(nvnTextureReadTexels), E(nvnTextureReadTexelsStrided),

    E(nvnTextureViewSetDefaults), E(nvnTextureViewSetLevels), E(nvnTextureViewSetLayers),
    E(nvnTextureViewSetFormat), E(nvnTextureViewSetSwizzle),
    E(nvnTextureViewSetDepthStencilMode), E(nvnTextureViewSetTarget),
    E(nvnTextureViewGetLevels), E(nvnTextureViewGetLayers), E(nvnTextureViewGetFormat),
    E(nvnTextureViewGetSwizzle), E(nvnTextureViewGetDepthStencilMode),
    E(nvnTextureViewGetTarget), E(nvnTextureViewCompare),

    E(nvnSamplerBuilderSetDevice), E(nvnSamplerBuilderSetDefaults),
    E(nvnSamplerBuilderSetMinMagFilter), E(nvnSamplerBuilderSetWrapMode),
    E(nvnSamplerBuilderSetLodClamp), E(nvnSamplerBuilderSetLodBias),
    E(nvnSamplerBuilderSetCompare), E(nvnSamplerBuilderSetBorderColor),
    E(nvnSamplerBuilderSetBorderColori), E(nvnSamplerBuilderSetBorderColorui),
    E(nvnSamplerBuilderSetMaxAnisotropy), E(nvnSamplerBuilderSetReductionFilter),
    E(nvnSamplerBuilderSetLodSnap), E(nvnSamplerBuilderGetDevice),
    E(nvnSamplerBuilderGetMinMagFilter), E(nvnSamplerBuilderGetWrapMode),
    E(nvnSamplerBuilderGetLodClamp), E(nvnSamplerBuilderGetLodBias),
    E(nvnSamplerBuilderGetCompare), E(nvnSamplerBuilderGetBorderColor),
    E(nvnSamplerBuilderGetBorderColori), E(nvnSamplerBuilderGetBorderColorui),
    E(nvnSamplerBuilderGetMaxAnisotropy), E(nvnSamplerBuilderGetReductionFilter),
    E(nvnSamplerBuilderGetLodSnap),
    E(nvnSamplerInitialize), E(nvnSamplerFinalize), E(nvnSamplerSetDebugLabel),
    E(nvnSamplerGetMinMagFilter), E(nvnSamplerGetWrapMode), E(nvnSamplerGetLodClamp),
    E(nvnSamplerGetLodBias), E(nvnSamplerGetCompare), E(nvnSamplerGetBorderColor),
    E(nvnSamplerGetBorderColori), E(nvnSamplerGetBorderColorui),
    E(nvnSamplerGetMaxAnisotropy), E(nvnSamplerGetReductionFilter),
    E(nvnSamplerCompare), E(nvnSamplerGetDebugID),

    E(nvnTexturePoolInitialize), E(nvnTexturePoolFinalize), E(nvnTexturePoolSetDebugLabel),
    E(nvnTexturePoolGetMemoryPool), E(nvnTexturePoolGetMemoryOffset), E(nvnTexturePoolGetSize),
    E(nvnTexturePoolRegisterTexture), E(nvnTexturePoolRegisterImage),
    E(nvnSamplerPoolInitialize), E(nvnSamplerPoolFinalize), E(nvnSamplerPoolSetDebugLabel),
    E(nvnSamplerPoolGetMemoryPool), E(nvnSamplerPoolGetMemoryOffset), E(nvnSamplerPoolGetSize),
    E(nvnSamplerPoolRegisterSampler), E(nvnSamplerPoolRegisterSamplerBuilder),

    E(nvnProgramInitialize), E(nvnProgramFinalize), E(nvnProgramSetDebugLabel),
    E(nvnProgramSetSampleShading), E(nvnProgramSetSubroutineLinkage),
    E(nvnProgramSetShaders), E(nvnProgramSetShadersExt),

    E(nvnWindowBuilderSetDevice), E(nvnWindowBuilderSetDefaults),
    E(nvnWindowBuilderSetNativeWindow), E(nvnWindowBuilderSetTextures),
    E(nvnWindowBuilderSetPresentInterval), E(nvnWindowBuilderSetNumActiveTextures),
    E(nvnWindowBuilderGetDevice), E(nvnWindowBuilderGetNativeWindow),
    E(nvnWindowBuilderGetNumTextures), E(nvnWindowBuilderGetTexture),
    E(nvnWindowBuilderGetPresentInterval), E(nvnWindowBuilderGetNumActiveTextures),
    E(nvnWindowInitialize), E(nvnWindowFinalize), E(nvnWindowSetDebugLabel),
    E(nvnWindowGetNativeWindow), E(nvnWindowGetNumTextures), E(nvnWindowGetNumActiveTextures),
    E(nvnWindowSetNumActiveTextures), E(nvnWindowGetPresentInterval),
    E(nvnWindowSetPresentInterval), E(nvnWindowSetCrop), E(nvnWindowGetCrop),
    E(nvnWindowAcquireTexture),

    E(nvnBlendStateSetDefaults), E(nvnBlendStateSetBlendTarget), E(nvnBlendStateSetBlendFunc),
    E(nvnBlendStateSetBlendEquation), E(nvnBlendStateSetAdvancedMode),
    E(nvnBlendStateSetAdvancedOverlap), E(nvnBlendStateSetAdvancedPremultipliedSrc),
    E(nvnBlendStateSetAdvancedNormalizedDst), E(nvnBlendStateGetBlendTarget),
    E(nvnBlendStateGetBlendFunc), E(nvnBlendStateGetBlendEquation),
    E(nvnBlendStateGetAdvancedMode), E(nvnBlendStateGetAdvancedOverlap),
    E(nvnBlendStateGetAdvancedPremultipliedSrc), E(nvnBlendStateGetAdvancedNormalizedDst),

    E(nvnChannelMaskStateSetDefaults), E(nvnChannelMaskStateSetChannelMask),
    E(nvnChannelMaskStateGetChannelMask),

    E(nvnColorStateSetDefaults), E(nvnColorStateSetBlendEnable),
    E(nvnColorStateSetLogicOp), E(nvnColorStateSetAlphaTest),
    E(nvnColorStateGetBlendEnable), E(nvnColorStateGetLogicOp), E(nvnColorStateGetAlphaTest),

    E(nvnDepthStencilStateSetDefaults), E(nvnDepthStencilStateSetDepthTestEnable),
    E(nvnDepthStencilStateSetDepthWriteEnable), E(nvnDepthStencilStateSetDepthFunc),
    E(nvnDepthStencilStateSetStencilTestEnable), E(nvnDepthStencilStateSetStencilFunc),
    E(nvnDepthStencilStateSetStencilOp), E(nvnDepthStencilStateGetDepthTestEnable),
    E(nvnDepthStencilStateGetDepthWriteEnable), E(nvnDepthStencilStateGetDepthFunc),
    E(nvnDepthStencilStateGetStencilTestEnable), E(nvnDepthStencilStateGetStencilFunc),
    E(nvnDepthStencilStateGetStencilOp),

    E(nvnMultisampleStateSetDefaults), E(nvnMultisampleStateSetMultisampleEnable),
    E(nvnMultisampleStateSetSamples), E(nvnMultisampleStateSetRasterSamples),
    E(nvnMultisampleStateSetAlphaToCoverageEnable), E(nvnMultisampleStateSetAlphaToCoverageDither),
    E(nvnMultisampleStateSetCoverageToColorEnable), E(nvnMultisampleStateSetCoverageToColorOutput),
    E(nvnMultisampleStateSetCoverageModulationMode), E(nvnMultisampleStateSetSampleLocations),
    E(nvnMultisampleStateSetSampleLocationsEnable), E(nvnMultisampleStateSetSampleLocationsGridEnable),
    E(nvnMultisampleStateGetMultisampleEnable), E(nvnMultisampleStateGetSamples),
    E(nvnMultisampleStateGetRasterSamples), E(nvnMultisampleStateGetAlphaToCoverageEnable),
    E(nvnMultisampleStateGetAlphaToCoverageDither), E(nvnMultisampleStateGetCoverageToColorEnable),
    E(nvnMultisampleStateGetCoverageToColorOutput), E(nvnMultisampleStateGetCoverageModulationMode),
    E(nvnMultisampleStateGetSampleLocationsEnable), E(nvnMultisampleStateGetSampleLocationsGrid),
    E(nvnMultisampleStateGetSampleLocationsGridEnable),

    E(nvnPolygonStateSetDefaults), E(nvnPolygonStateSetCullFace), E(nvnPolygonStateSetFrontFace),
    E(nvnPolygonStateSetPolygonMode), E(nvnPolygonStateSetPolygonOffsetEnables),
    E(nvnPolygonStateGetCullFace), E(nvnPolygonStateGetFrontFace),
    E(nvnPolygonStateGetPolygonMode), E(nvnPolygonStateGetPolygonOffsetEnables),

    E(nvnVertexAttribStateSetDefaults), E(nvnVertexAttribStateSetFormat),
    E(nvnVertexAttribStateSetStreamIndex), E(nvnVertexAttribStateGetFormat),
    E(nvnVertexAttribStateGetStreamIndex),

    E(nvnVertexStreamStateSetDefaults), E(nvnVertexStreamStateSetStride),
    E(nvnVertexStreamStateSetDivisor), E(nvnVertexStreamStateGetStride),
    E(nvnVertexStreamStateGetDivisor),
};
const size_t g_nvn_object_proc_count = sizeof(g_nvn_object_procs) / sizeof(g_nvn_object_procs[0]);

// O(1) open-addressed hash table for nvn_lookup_proc
#define NVN_HASH_CAP 1024u
static struct {
    const char *name;
    HostFn      fn;
} s_proc_ht[NVN_HASH_CAP];
static bool s_proc_ht_ready = false;

static uint32_t proc_hash(const char *s) {
    uint32_t h = 2166136261u;
    for (; *s; s++) {
        h ^= (uint8_t)*s;
        h *= 16777619u;
    }
    return h;
}

static void proc_ht_insert(const char *name, HostFn fn) {
    uint32_t mask = NVN_HASH_CAP - 1u;
    uint32_t slot = proc_hash(name) & mask;
    while (s_proc_ht[slot].name) {
        if (strcmp(s_proc_ht[slot].name, name) == 0) {
            s_proc_ht[slot].fn = fn;
            return;
        }
        slot = (slot + 1u) & mask;
    }
    s_proc_ht[slot].name = name;
    s_proc_ht[slot].fn   = fn;
}

static void proc_ht_build(void) {
    if (s_proc_ht_ready) return;
    memset(s_proc_ht, 0, sizeof s_proc_ht);
    for (size_t i = 0; i < g_nvn_object_proc_count; i++) {
        proc_ht_insert(g_nvn_object_procs[i].name, g_nvn_object_procs[i].fn);
    }
    for (size_t i = 0; i < g_nvn_cmdbuf_proc_count; i++) {
        proc_ht_insert(g_nvn_cmdbuf_procs[i].name, g_nvn_cmdbuf_procs[i].fn);
    }
    s_proc_ht_ready = true;
}

void nvn_register_all(void) {
    static bool s_nvn_registered = false;
    if (s_nvn_registered) return;
    s_nvn_registered = true;
    ensure_locks();
    proc_ht_build();
    for (size_t i = 0; i < g_nvn_object_proc_count; i++) {
        hle_register(g_nvn_object_procs[i].name, g_nvn_object_procs[i].fn);
    }
    for (size_t i = 0; i < g_nvn_cmdbuf_proc_count; i++) {
        hle_register(g_nvn_cmdbuf_procs[i].name, g_nvn_cmdbuf_procs[i].fn);
    }
    LOG("[nvn] registered %zu NVN procedures\n", g_nvn_object_proc_count + g_nvn_cmdbuf_proc_count);
}

HostFn nvn_lookup_proc(const char *name) {
    if (!name) return NULL;
    proc_ht_build();
    uint32_t mask = NVN_HASH_CAP - 1u;
    uint32_t slot = proc_hash(name) & mask;
    while (s_proc_ht[slot].name) {
        if (strcmp(s_proc_ht[slot].name, name) == 0) return s_proc_ht[slot].fn;
        slot = (slot + 1u) & mask;
    }
    return NULL;
}
