// Cafe OS / WUT platform abstraction for acnh-wiiu:
//   - Core 0/1/2 threading (OSThread, OSFastMutex, OSFastCondition, OSAlarm timed waits)
//   - MEM2 (default expanded heap) & MEM1 (eDRAM expanded heap wrapped over MEM1 frame heap)
//   - Zero-stall Core 0 async SD ring-buffer logger + OSReport (explicit FSGetMountSource(SD) + FSMount)
//   - High-resolution OSGetSystemTime() clock (64-bit overflow-free ns & 19.2 MHz Switch ticks)
//   - Per-frame hardware phase profiler
//   - Clean POSIX/pthreads fallback when built without __WIIU__ (for macOS/Linux host testing)
#include "wiiu_platform.h"
#include "acnh_telemetry.h"
#ifdef __WIIU__
#include "wiiu_twin.h"
#endif

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __WIIU__
#include <malloc.h>
#include <unistd.h>
#include <coreinit/alarm.h>
#include <coreinit/cache.h>
#include <coreinit/condition.h>
#include <coreinit/core.h>
#include <coreinit/debug.h>
#include <coreinit/event.h>
#include <coreinit/exception.h>
#include <coreinit/fastcondition.h>
#include <coreinit/fastmutex.h>
#include <coreinit/filesystem.h>
#include <coreinit/foreground.h>
#include <coreinit/memdefaultheap.h>
#include <coreinit/memexpheap.h>
#include <coreinit/memfrmheap.h>
#include <coreinit/memheap.h>
#include <coreinit/memory.h>
#include <coreinit/mutex.h>
#include <coreinit/systeminfo.h>
#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <coreinit/title.h>
#include <proc_ui/procui.h>
#include <sysapp/launch.h>
#else
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>
#endif

// ============================================================================
// Shared lightweight GPU/runtime telemetry snapshot (lock-free, read by Core 0
// watchdog & Espresso exception crash handler)
// ============================================================================
typedef struct WiiuGpuDiag {
    volatile uint64_t frame_count;
    volatile uint32_t frame_draws;
    volatile uint32_t in_render_pass;
    volatile uint64_t last_vs_hash;
    volatile uint64_t last_fs_hash;
    volatile uint64_t gx2_submitted;
    volatile uint64_t gx2_retired;
    volatile uint32_t mem1_fallbacks;
    volatile uint32_t shader_misses;
    volatile uint32_t last_mem2_free_mb;
    volatile uint32_t last_mem1_free_kb;
    volatile uint32_t gx2_drains;
    volatile uint32_t gx2_flushes;
    volatile uint32_t rom_reads;
    volatile uint32_t lz4_misses;
} WiiuGpuDiag;

static WiiuGpuDiag g_gpu_diag;
#ifdef __WIIU__
static uint64_t    g_boot_time_ns = 0;
#endif
static void      (*g_stall_cb)(void) = NULL;
static char        g_last_fatal_msg[160] = "";

static void record_last_fatal_msg(const char *msg) {
    if (!msg) return;
    if (strncmp(msg, "FATAL:", 6) == 0) {
        const char *p = msg + 6;
        while (*p == ' ') p++;
        size_t i = 0;
        while (p[i] != '\0' && p[i] != '\n' && p[i] != '\r' && i + 1u < sizeof(g_last_fatal_msg)) {
            g_last_fatal_msg[i] = p[i];
            i++;
        }
        g_last_fatal_msg[i] = '\0';
    }
}

const char *wiiu_log_last_fatal(void) {
    return g_last_fatal_msg[0] ? g_last_fatal_msg : "unknown";
}

void wiiu_register_stall_cb(void (*cb)(void)) {
    g_stall_cb = cb;
}

void wiiu_log_set_perf_counters(uint32_t gx2_drains, uint32_t gx2_flushes,
                                uint32_t rom_reads, uint32_t lz4_misses) {
    if (rom_reads != g_gpu_diag.rom_reads) {
        acnh_clock_tick(ACNH_CLK_PROGRESS);
    }
    g_gpu_diag.gx2_drains  = gx2_drains;
    g_gpu_diag.gx2_flushes = gx2_flushes;
    g_gpu_diag.rom_reads   = rom_reads;
    g_gpu_diag.lz4_misses  = lz4_misses;
}

void wiiu_log_set_gpu_diag(uint64_t frame_count, uint32_t frame_draws, uint32_t in_render_pass,
                           uint64_t last_vs_hash, uint64_t last_fs_hash,
                           uint64_t gx2_submitted, uint64_t gx2_retired,
                           uint32_t mem1_fallbacks, uint32_t shader_misses) {
    if (frame_count != g_gpu_diag.frame_count && acnh_clock_get(ACNH_CLK_RENDER) < frame_count) {
        acnh_clock_set(ACNH_CLK_RENDER, frame_count);
    }
    if (gx2_retired != g_gpu_diag.gx2_retired) {
        acnh_clock_set(ACNH_CLK_GPU_RETIRE, gx2_retired);
    }
    g_gpu_diag.frame_count    = frame_count;
    g_gpu_diag.frame_draws    = frame_draws;
    g_gpu_diag.in_render_pass = in_render_pass;
    g_gpu_diag.last_vs_hash   = last_vs_hash;
    g_gpu_diag.last_fs_hash   = last_fs_hash;
    g_gpu_diag.gx2_submitted  = gx2_submitted;
    g_gpu_diag.gx2_retired    = gx2_retired;
    g_gpu_diag.mem1_fallbacks = mem1_fallbacks;
    g_gpu_diag.shader_misses  = shader_misses;
}

uint64_t wiiu_log_get_frame_count(void) {
    return g_gpu_diag.frame_count;
}

// ============================================================================
// Platform state & logger
// ============================================================================

#ifdef __WIIU__

#define LOG_RING_SIZE     131072u
#define LOG_RING_MASK     (LOG_RING_SIZE - 1u)
#define LOG_WRITER_STACK  32768u
#define LOG_DRAIN_CHUNK   4096u

static FSClient    g_fs_client;
static FSCmdBlock  g_fs_cmd;
// Dedicated pre-registered FSClient used ONLY inside CPU exception crash dumps
// so a crash while Core 0 holds g_fs_client can still write acnh_wiiu_crash.log cleanly.
static FSClient    g_crash_fs_client;
static FSCmdBlock  g_crash_fs_cmd;
static int         g_crash_fs_inited = 0;

static OSFastMutex g_log_mtx;
static OSThread    g_log_thread;
static uint8_t __attribute__((aligned(16))) g_log_stack[LOG_WRITER_STACK];
static char    __attribute__((aligned(64))) g_log_ring[LOG_RING_SIZE];
static char    __attribute__((aligned(64))) g_log_drain[LOG_DRAIN_CHUNK];
static char        g_log_path[256]   = "/vol/external01/acnh_wiiu.log";
static char        g_crash_path[256] = "/vol/external01/acnh_wiiu_crash.log";

static volatile uint32_t g_ring_head = 0;
static volatile uint32_t g_ring_tail = 0;
static volatile uint32_t g_ring_dropped = 0;
static volatile int      g_log_flush_req = 0;
static volatile uint32_t g_log_flush_req_gen = 0;
static volatile uint32_t g_log_flush_done_gen = 0;
static volatile int      g_log_stop = 0;
static volatile uint32_t g_log_exited = 0u;
static volatile int      g_log_inited = 0;
static volatile int      g_in_exception = 0;
static int               g_sd_ready = 0;
static int               g_sd_tried = 0;

// Direct Cafe OS ProcUI foreground / exit lifecycle state
static volatile uint32_t g_proc_exiting     = 0u;
static volatile uint32_t g_in_foreground    = 0u;
static volatile uint32_t g_mem1_allow_alloc = 0u;
static volatile uint32_t g_mem1_epoch       = 1u;
static volatile uint32_t g_hbl_relaunched         = 0u;
static volatile uint32_t s_fg_released_for_procui = 0u;
static volatile uint32_t s_fg_acquire_pending     = 0u;
static bool              g_procui_inited          = false;
static bool              g_procui_shutdown        = false;
static bool              g_from_hbl               = false;
static void            (*g_fg_release_cb)(void)                = NULL;
static void            (*g_fg_acquire_cb)(void)                = NULL;
static void            (*g_save_flush_cb)(uint64_t timeout_ns) = NULL;
static OSFastMutex       g_mem1_mtx;
static volatile int      g_mem1_mtx_inited        = 0;

// Dynamic Foreground Bucket (MEM_BASE_HEAP_FG) expanded sub-heap state
static volatile uint32_t g_fg_allow_alloc         = 0u;
static volatile uint32_t g_fg_epoch               = 1u;
static OSFastMutex       g_fg_mtx;
static volatile int      g_fg_mtx_inited          = 0;
static MEMHeapHandle     g_fg_exp                 = NULL;
static uintptr_t         g_fg_base                = 0u;
static uintptr_t         g_fg_end                 = 0u;
static size_t            g_fg_total_bytes         = 0u;
static volatile uint32_t g_fg_range_seq           = 0u; // Even = stable, odd = updating (seqlock)

extern void gx2_device_acquire_foreground_wait(void) __attribute__((weak));
extern void gx2_device_log_boot_state(const char *tag) __attribute__((weak));
extern void kernel_dump_threads(const char *prefix) __attribute__((weak));

// Static buffers & recovery stack for Espresso exception handler (exception stack is only 4 KiB!)
typedef struct CrashInfo {
    const char *kind;
    uint32_t    core;
    char        th_name[64];
    uint32_t    srr0;
    uint32_t    lr;
    uint32_t    ctr;
    uint32_t    cr;
    uint32_t    xer;
    uint32_t    srr1;
    uint32_t    dar;
    uint32_t    dsisr;
    uint32_t    gpr[32];
    uint32_t    bt_sp[16];
    uint32_t    bt_lr[16];
    int         bt_depth;
} CrashInfo;

static CrashInfo g_crash_info;
static uint8_t __attribute__((aligned(16))) g_crash_recovery_stack[16384];
static char    __attribute__((aligned(64))) g_crash_buf[3584];
static char                                 g_crash_fatal_msg[384];
static char    __attribute__((aligned(64))) g_crash_ring_tail[4096];

// MEM1 eDRAM expanded heap wrapped over MEM1 base frame heap
static MEMHeapHandle g_mem1_exp = NULL;
static bool          g_mem1_owns_exp = false;
// Dedicated coalescing MEM2 render-target expanded heap (carved once after guest arena)
static MEMHeapHandle g_mem2_rt_exp  = NULL;
static void         *g_mem2_rt_base = NULL;
static size_t        g_mem2_rt_size = 0;

// Dedicated coalescing MEM2 command-buffer expanded heap (FIRST_FREE, mutex-protected)
static MEMHeapHandle g_mem2_cmdbuf_exp  = NULL;
static void         *g_mem2_cmdbuf_base = NULL;
static size_t        g_mem2_cmdbuf_size = 0;
static WiiuMutex    *g_mem2_cmdbuf_mtx  = NULL;
volatile uint32_t    g_mem2_cmdbuf_used_bytes = 0u;

// Optional Cemu Retail-844M parity test harness state (zero effect when acnh_mem.cfg absent)
static bool          g_retail_test_cfg_applied = false;
static bool          g_mem2_frag_test_enabled  = false;
static bool          g_mem2_frag_test_applied  = false;
#define MEM2_TEST_MAX_BALLOONS 64u
#define MEM2_TEST_MAX_FRAG_PINS 256u
static void         *g_test_balloon_ptrs[MEM2_TEST_MAX_BALLOONS];
static uint32_t      g_test_balloon_count = 0u;
static void         *g_test_frag_pins[MEM2_TEST_MAX_FRAG_PINS];
static uint32_t      g_test_frag_pin_count = 0u;

extern bool g_gx2_retail_mem_policy __attribute__((weak));
extern bool g_hle_real_wiiu_policy  __attribute__((weak));

// Dedicated coalescing MEM2 movie-slab expanded heap (carved at boot; leased whole for H.264)
typedef enum Mem2MovieState {
    MEM2_MOVIE_NORMAL   = 0,
    MEM2_MOVIE_DRAINING = 1,
    MEM2_MOVIE_LEASED   = 2,
    MEM2_MOVIE_DISABLED = 3,
} Mem2MovieState;

static MEMHeapHandle     g_mem2_movie_exp            = NULL;
static void             *g_mem2_movie_base           = NULL;
static size_t            g_mem2_movie_size           = 0u;
static volatile uint32_t s_mem2_movie_geom_seq       = 0u; // Even = stable, odd = updating (seqlock)
static volatile uint32_t g_mem2_movie_state          = MEM2_MOVIE_NORMAL;
static volatile uint32_t g_mem2_movie_reserved_for_h264 = 1u; // 1 while pre-movie H264DEC may still run; 0 once post-movie or on existing-save cTitle/MainField
static uint32_t          g_mem2_movie_live_allocs    = 0u;
static bool              g_mem2_movie_dissolve_pending = false;
static void             *g_mem2_movie_fallback_slab  = NULL;
static size_t            g_mem2_movie_fallback_size  = 0u;
static OSFastMutex       g_mem2_movie_mtx;
static volatile int      g_mem2_movie_mtx_inited     = 0;
static OSThread * volatile g_mem2_movie_mtx_owner    = NULL;
static uint32_t          g_mem2_movie_mtx_depth      = 0u;
static OSThread * volatile g_gx2_owner_os_thread     = NULL;

static void init_mem2_movie_mutex(void) {
    if (!g_mem2_movie_mtx_inited) {
        OSFastMutex_Init(&g_mem2_movie_mtx, "acnh_m2m");
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem2_movie_mtx_inited = 1;
    }
}

static inline void mem2_movie_lock(void) {
    if (__builtin_expect(!g_mem2_movie_mtx_inited, 0)) init_mem2_movie_mutex();
    OSFastMutex_Lock(&g_mem2_movie_mtx);
    g_mem2_movie_mtx_owner = OSGetCurrentThread();
    g_mem2_movie_mtx_depth++;
}

static inline void mem2_movie_unlock(void) {
    if (g_mem2_movie_mtx_depth > 0u) {
        g_mem2_movie_mtx_depth--;
        if (g_mem2_movie_mtx_depth == 0u) {
            g_mem2_movie_mtx_owner = NULL;
        }
    }
    OSFastMutex_Unlock(&g_mem2_movie_mtx);
}

// Must be called while holding mem2_movie_lock().
// 32-bit even/odd seqlock guarantees lock-free wiiu_mem2_movie_owns() never sees a torn (base, size) pair.
static inline void mem2_movie_set_geom_locked(void *base, size_t size) {
    uint32_t seq = __atomic_load_n(&s_mem2_movie_geom_seq, __ATOMIC_RELAXED);
    __atomic_store_n(&s_mem2_movie_geom_seq, seq + 1u, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&g_mem2_movie_base, base, __ATOMIC_RELAXED);
    __atomic_store_n(&g_mem2_movie_size, size, __ATOMIC_RELAXED);
    __atomic_store_n(&s_mem2_movie_geom_seq, seq + 2u, __ATOMIC_RELEASE);
}

static OSFastMutex       g_mem2_breakdown_mtx;
static volatile int      g_mem2_breakdown_mtx_inited = 0;
static OSThread * volatile g_mem2_breakdown_mtx_owner = NULL;
static uint32_t          g_mem2_breakdown_mtx_depth  = 0u;

static void init_mem2_breakdown_mutex(void) {
    if (!g_mem2_breakdown_mtx_inited) {
        OSFastMutex_Init(&g_mem2_breakdown_mtx, "acnh_m2b");
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem2_breakdown_mtx_inited = 1;
    }
}

static inline void mem2_breakdown_lock(void) {
    if (__builtin_expect(!g_mem2_breakdown_mtx_inited, 0)) init_mem2_breakdown_mutex();
    OSFastMutex_Lock(&g_mem2_breakdown_mtx);
    g_mem2_breakdown_mtx_owner = OSGetCurrentThread();
    g_mem2_breakdown_mtx_depth++;
}

static inline void mem2_breakdown_unlock(void) {
    if (g_mem2_breakdown_mtx_depth > 0u) {
        g_mem2_breakdown_mtx_depth--;
        if (g_mem2_breakdown_mtx_depth == 0u) {
            g_mem2_breakdown_mtx_owner = NULL;
        }
    }
    OSFastMutex_Unlock(&g_mem2_breakdown_mtx);
}

static bool          g_platform_inited = false;

// 64-bucket striped OSFastMutexes padded to 64-byte boundaries (2x 32B PPC750CL cache lines)
// so ZERO adjacent buckets share a cache line across cores.
typedef struct __attribute__((aligned(64))) AtomicMtxBucket {
    OSFastMutex m;
    uint8_t     pad[64u - sizeof(OSFastMutex)];
} AtomicMtxBucket;
_Static_assert(sizeof(AtomicMtxBucket) == 64u, "AtomicMtxBucket must be 64 bytes");
_Static_assert(sizeof(WiiuFastMutex) >= sizeof(OSFastMutex), "WiiuFastMutex too small for OSFastMutex");

static AtomicMtxBucket g_atomic_mtx[64];
static bool            g_atomic_mtx_inited = false;

static void init_atomic_mutexes(void) {
    if (g_atomic_mtx_inited) return;
    for (int i = 0; i < 64; i++) {
        OSFastMutex_Init(&g_atomic_mtx[i].m, "acnh_at");
    }
    g_atomic_mtx_inited = true;
}

void wiiu_atomic_lock(uint32_t bucket) {
    if (__builtin_expect(!g_atomic_mtx_inited, 0)) init_atomic_mutexes();
    OSFastMutex_Lock(&g_atomic_mtx[bucket & 63u].m);
}

void wiiu_atomic_unlock(uint32_t bucket) {
    OSFastMutex_Unlock(&g_atomic_mtx[bucket & 63u].m);
}

void rt_atomic_lock(uint32_t bucket)   { wiiu_atomic_lock(bucket); }
void rt_atomic_unlock(uint32_t bucket) { wiiu_atomic_unlock(bucket); }

// Persistent SD log file handle (owned exclusively by Core 0 AcnhLogWriter / g_fs_client)
// to eliminate per-4KiB FSOpenFile/FSCloseFile IOSU churn during boot & gameplay.
static FSFileHandle g_log_fh = 0;
static bool         g_log_fh_open = false;
static uint32_t     g_log_unflushed_bytes = 0;
static uint64_t     g_log_last_flush_ns = 0;

static void flush_persistent_sd_log(bool force) {
    if (!g_log_fh_open) return;
    if (!force && g_log_unflushed_bytes == 0u) return;
    uint64_t now = wiiu_time_ns();
    if (!force && g_log_unflushed_bytes < 32768u &&
        (now >= g_log_last_flush_ns) && (now - g_log_last_flush_ns) < 2000000000ull) {
        return;
    }
    FSFlushFile(&g_fs_client, &g_fs_cmd, g_log_fh, FS_ERROR_FLAG_ALL);
    g_log_unflushed_bytes = 0u;
    g_log_last_flush_ns = now;
}

static void close_persistent_sd_log(void) {
    if (!g_log_fh_open) return;
    if (g_log_unflushed_bytes > 0u) {
        FSFlushFile(&g_fs_client, &g_fs_cmd, g_log_fh, FS_ERROR_FLAG_ALL);
    }
    FSCloseFile(&g_fs_client, &g_fs_cmd, g_log_fh, FS_ERROR_FLAG_ALL);
    g_log_fh = 0;
    g_log_fh_open = false;
    g_log_unflushed_bytes = 0u;
}

static int try_create_sd_log(const char *path) {
    FSFileHandle fh = 0;
    if (FSOpenFile(&g_fs_client, &g_fs_cmd, path, "w", &fh, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
        static const char hdr[] = "=== ACNH Wii U Runtime Log ===\n";
        uint32_t hlen = (uint32_t)(sizeof(hdr) - 1);
        memcpy(g_log_drain, hdr, hlen);
        DCFlushRange(g_log_drain, hlen);
        FSWriteFile(&g_fs_client, &g_fs_cmd, (uint8_t *)g_log_drain, 1, hlen, fh, 0, FS_ERROR_FLAG_ALL);
        FSCloseFile(&g_fs_client, &g_fs_cmd, fh, FS_ERROR_FLAG_ALL);
        return 1;
    }
    return 0;
}

static void set_crash_path_from_dir(const char *dir) {
    snprintf(g_crash_path, sizeof(g_crash_path), "%s/acnh_wiiu_crash.log", dir);
}

static void rotate_prev_sd_log(const char *dir) {
    if (!dir || !dir[0]) return;
    char cur_path[256];
    char prev_path[256];
    int n1 = snprintf(cur_path, sizeof(cur_path), "%s/acnh_wiiu.log", dir);
    int n2 = snprintf(prev_path, sizeof(prev_path), "%s/acnh_wiiu.prev.log", dir);
    if (n1 <= 0 || (size_t)n1 >= sizeof(cur_path) || n2 <= 0 || (size_t)n2 >= sizeof(prev_path)) {
        return;
    }
    // Preserve previous boot log as acnh_wiiu.prev.log so a Quick Start relaunch never
    // destroys a failed Wii U Menu boot log (only rotate when acnh_wiiu.log exists).
    FSFileHandle probe = 0;
    if (FSOpenFile(&g_fs_client, &g_fs_cmd, cur_path, "r", &probe, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
        FSCloseFile(&g_fs_client, &g_fs_cmd, probe, FS_ERROR_FLAG_ALL);
        (void)FSRemove(&g_fs_client, &g_fs_cmd, prev_path, FS_ERROR_FLAG_ALL);
        (void)FSRename(&g_fs_client, &g_fs_cmd, cur_path, prev_path, FS_ERROR_FLAG_ALL);
    }
}

static void init_sd_sync(void) {
    if (g_sd_tried) return;
    g_sd_tried = 1;
    FSAddClient(&g_fs_client, FS_ERROR_FLAG_ALL);
    FSInitCmdBlock(&g_fs_cmd);

    rotate_prev_sd_log("/vol/external01");
    if (try_create_sd_log("/vol/external01/acnh_wiiu.log")) {
        set_crash_path_from_dir("/vol/external01");
        g_sd_ready = 1;
        return;
    }
    // Explicit synchronous SD mount (for titles where /vol/external01 isn't pre-mounted).
    // IOS IPC buffers MUST be 64-byte aligned in static BSS (never unaligned on stack).
    static FSMountSource __attribute__((aligned(64))) src;
    static char          __attribute__((aligned(64))) mnt[128];
    memset(&src, 0, sizeof(src));
    memset(mnt, 0, sizeof(mnt));
    if (FSGetMountSource(&g_fs_client, &g_fs_cmd, FS_MOUNT_SOURCE_SD, &src, FS_ERROR_FLAG_ALL) == FS_STATUS_OK &&
        FSMount(&g_fs_client, &g_fs_cmd, &src, mnt, sizeof(mnt), FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
        size_t mlen = strlen(mnt);
        static const char suf[] = "/acnh_wiiu.log";
        if (mlen + sizeof(suf) < sizeof(g_log_path)) {
            memcpy(g_log_path, mnt, mlen);
            memcpy(g_log_path + mlen, suf, sizeof(suf));
            rotate_prev_sd_log(mnt);
            if (try_create_sd_log(g_log_path)) {
                set_crash_path_from_dir(mnt);
                g_sd_ready = 1;
                return;
            }
        }
    }
    // Fallback to common save dir
    static const char fb[] = "/vol/save/common/acnh_wiiu.log";
    memcpy(g_log_path, fb, sizeof(fb));
    set_crash_path_from_dir("/vol/save/common");
    rotate_prev_sd_log("/vol/save/common");
    if (try_create_sd_log(g_log_path)) g_sd_ready = 1;
}

static void append_direct_to_sd(const char *path, const char *data, uint32_t len,
                                FSClient *client, FSCmdBlock *cmd, const char *mode) {
    if (!data || !len || !path || !path[0]) return;
    DCFlushRange((void *)(uintptr_t)data, len);
    // Persistent handle fast-path for Core 0 AcnhLogWriter appending to g_log_path
    if (client == &g_fs_client && path == g_log_path && mode && mode[0] == 'a') {
        if (!g_log_fh_open) {
            if (FSOpenFile(client, cmd, path, "a", &g_log_fh, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
                g_log_fh_open = true;
                g_log_unflushed_bytes = 0u;
                g_log_last_flush_ns = wiiu_time_ns();
            } else {
                return;
            }
        }
        FSStatus st = FSWriteFile(client, cmd, (uint8_t *)data, 1, len, g_log_fh, 0, FS_ERROR_FLAG_ALL);
        if (st < 0) {
            FSCloseFile(client, cmd, g_log_fh, FS_ERROR_FLAG_ALL);
            g_log_fh = 0;
            g_log_fh_open = false;
            g_log_unflushed_bytes = 0u;
            return;
        }
        g_log_unflushed_bytes += len;
        flush_persistent_sd_log(false);
        return;
    }
    // Direct one-shot path for crash handler (g_crash_fs_client) or alternate files
    FSFileHandle fh = 0;
    if (FSOpenFile(client, cmd, path, mode, &fh, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
        FSWriteFile(client, cmd, (uint8_t *)data, 1, len, fh, 0, FS_ERROR_FLAG_ALL);
        FSFlushFile(client, cmd, fh, FS_ERROR_FLAG_ALL);
        FSCloseFile(client, cmd, fh, FS_ERROR_FLAG_ALL);
    }
}

static void drain_ring_to_sd(bool force_flush) {
    if (!g_sd_tried) init_sd_sync();
    if (!g_sd_ready) {
        OSFastMutex_Lock(&g_log_mtx);
        g_ring_tail = g_ring_head;
        OSFastMutex_Unlock(&g_log_mtx);
        return;
    }
    for (int chunks = 0; chunks < 64; chunks++) {
        OSFastMutex_Lock(&g_log_mtx);
        uint32_t h = g_ring_head;
        uint32_t t = g_ring_tail;
        uint32_t avail = h - t;
        if (avail > LOG_DRAIN_CHUNK) avail = LOG_DRAIN_CHUNK;
        for (uint32_t i = 0; i < avail; i++) {
            g_log_drain[i] = g_log_ring[(t + i) & LOG_RING_MASK];
        }
        OSFastMutex_Unlock(&g_log_mtx);
        if (avail == 0) break;

        append_direct_to_sd(g_log_path, g_log_drain, avail, &g_fs_client, &g_fs_cmd, "a");

        // Advance g_ring_tail ONLY AFTER FSWriteFile has returned so sync flush / crash dumps
        // never observe an empty ring while the final chunk is still in flight to SD.
        OSFastMutex_Lock(&g_log_mtx);
        g_ring_tail = t + avail;
        OSFastMutex_Unlock(&g_log_mtx);

        if (!force_flush && avail < LOG_DRAIN_CHUNK) break;
    }
    if (force_flush) {
        flush_persistent_sd_log(true);
    }
}

static int log_writer_main(int argc, const char **argv) {
    (void)argc;
    (void)argv;
    if (!g_sd_tried) init_sd_sync();
    if (g_sd_ready) {
        char info[256];
        uint32_t m1_addr = 0, m1_sz = 0, m2_addr = 0, m2_sz = 0;
        OSGetMemBound(OS_MEM1, &m1_addr, &m1_sz);
        OSGetMemBound(OS_MEM2, &m2_addr, &m2_sz);
        int n = snprintf(info, sizeof(info),
                         "[+0.00s C0] [platform] SD log ready: %s (crash=%s) | MEM1=0x%08x(%uM) MEM2=0x%08x(%uM)\n",
                         g_log_path, g_crash_path,
                         m1_addr, m1_sz >> 20, m2_addr, m2_sz >> 20);
        if (n > 0) {
            uint32_t ulen = (uint32_t)n < sizeof(g_log_drain) ? (uint32_t)n : (uint32_t)sizeof(g_log_drain) - 1u;
            memcpy(g_log_drain, info, ulen);
            append_direct_to_sd(g_log_path, g_log_drain, ulen, &g_fs_client, &g_fs_cmd, "a");
        }
        OSReport("%s", info);
    } else {
        OSReport("[platform] WARNING: SD log unavailable (failed /vol/external01 & /vol/save/common)\n");
    }

    uint64_t last_anom_log_ns  = wiiu_time_ns();
    uint64_t last_wdg_dump_ns  = 0ull;
    bool     boot_wdg_fired    = false;

    while (!g_log_stop) {
        int slept_ms = 0;
        while (slept_ms < 1000 && !g_log_flush_req &&
               g_log_flush_req_gen == g_log_flush_done_gen && !g_log_stop) {
            OSSleepTicks(OSMillisecondsToTicks(50));
            slept_ms += 50;
        }
        // Wave W5.10: Run lock-free 4-clock watchdog check FIRST (before drain_ring_to_sd() and
        // wiiu_mem2_free_bytes() / wiiu_mem1_free_bytes()) so a stall holding __malloc_lock,
        // MEM_BASE_HEAP_MEM2, g_mem1_mtx, or FSA locks can NEVER silence [watchdog] OSReport!
        bool in_fg = wiiu_platform_in_foreground();
        AcnhClockSnapshot snap;
        acnh_clock_snapshot(&snap);
        uint64_t now = snap.now_ns;

        // Arm 4-Clock Watchdog only while in foreground, not exiting, and after RENDER > 5, rate-limited to 30s
        if (in_fg && !g_log_stop && __atomic_load_n(&g_proc_exiting, __ATOMIC_ACQUIRE) == 0u &&
            snap.count[ACNH_CLK_RENDER] > 5ull &&
            (last_wdg_dump_ns == 0ull || (now > last_wdg_dump_ns && (now - last_wdg_dump_ns) >= 30000000000ull))) {
            uint64_t render_age_ns = (now > snap.last_ns[ACNH_CLK_RENDER])     ? (now - snap.last_ns[ACNH_CLK_RENDER])     : 0ull;
            uint64_t main_age_ns   = (now > snap.last_ns[ACNH_CLK_MAIN])       ? (now - snap.last_ns[ACNH_CLK_MAIN])       : 0ull;
            uint64_t prog_age_ns   = (now > snap.last_ns[ACNH_CLK_PROGRESS])   ? (now - snap.last_ns[ACNH_CLK_PROGRESS])   : 0ull;
            uint64_t retire_age_ns = (now > snap.last_ns[ACNH_CLK_GPU_RETIRE]) ? (now - snap.last_ns[ACNH_CLK_GPU_RETIRE]) : 0ull;

            uint64_t gx2_sub = g_gpu_diag.gx2_submitted;
            uint64_t gx2_ret = g_gpu_diag.gx2_retired;
            uint32_t draws   = g_gpu_diag.frame_draws;

            bool has_main    = (snap.count[ACNH_CLK_MAIN] > 0ull);
            bool gpu_stall   = (gx2_sub > gx2_ret && retire_age_ns >= 10000000000ull);
            bool render_st   = (render_age_ns >= 15000000000ull);
            bool main_st     = (has_main && main_age_ns >= 15000000000ull);
            bool softlock    = (render_age_ns < 5000000000ull &&
                                has_main && main_age_ns < 5000000000ull &&
                                prog_age_ns >= 15000000000ull &&
                                draws < 300u);

            if (gpu_stall || render_st || main_st || softlock) {
                last_wdg_dump_ns = now;
                const char *reason = "STALL";
                AcnhFdrKind fdr_kind = FDR_WDG_RENDER_STALL;
                uint64_t stall_s = 0ull;

                if (gpu_stall) {
                    reason   = "GPU_RETIRE_STALL";
                    fdr_kind = FDR_WDG_GPU_RETIRE_STALL;
                    stall_s  = retire_age_ns / 1000000000ull;
                    acnh_anom_add(ANOM_WDG_GPU_STALL, 1u);
                } else if (render_st) {
                    reason   = "RENDER_STALL";
                    fdr_kind = FDR_WDG_RENDER_STALL;
                    stall_s  = render_age_ns / 1000000000ull;
                } else if (main_st) {
                    reason   = "MAIN_STALL";
                    fdr_kind = FDR_WDG_MAIN_STALL;
                    stall_s  = main_age_ns / 1000000000ull;
                } else {
                    reason   = "LOGIC_SOFTLOCK";
                    fdr_kind = FDR_WDG_LOGIC_SOFTLOCK;
                    stall_s  = prog_age_ns / 1000000000ull;
                    acnh_anom_add(ANOM_WDG_LOGIC_SOFTLOCK, 1u);
                }

                acnh_fdr_record(fdr_kind, FDR_SEV_WARN, draws,
                                (uint32_t)stall_s, snap.count[ACNH_CLK_RENDER]);

                uint64_t up_ms = (g_boot_time_ns && now > g_boot_time_ns)
                               ? ((now - g_boot_time_ns) / 1000000ull) : 0ull;
                int64_t gx2_lag = (int64_t)gx2_sub - (int64_t)gx2_ret;
                int wn = snprintf(g_log_drain, sizeof(g_log_drain),
                                  "[+%llu.%02llus C0] [watchdog] %s %llus | clk(rnd=%llu/%llus main=%llu/%llus prog=%llu/%llus ret=%llu/%llus) "
                                  "frame=%llu draws=%u pass=%u last_sh=%016llx/%016llx gx2_ts(sub=%llu ret=%llu lag=%lld drn=%u fl=%u) "
                                  "rom(r=%u lz4m=%u) MEM2_free=%uM MEM1_free=%uK fb=%u sh_miss=%u log_drop=%u\n",
                                  (unsigned long long)(up_ms / 1000ull),
                                  (unsigned long long)((up_ms % 1000ull) / 10ull),
                                  reason,
                                  (unsigned long long)stall_s,
                                  (unsigned long long)snap.count[ACNH_CLK_RENDER],
                                  (unsigned long long)(render_age_ns / 1000000000ull),
                                  (unsigned long long)snap.count[ACNH_CLK_MAIN],
                                  (unsigned long long)(main_age_ns / 1000000000ull),
                                  (unsigned long long)snap.count[ACNH_CLK_PROGRESS],
                                  (unsigned long long)(prog_age_ns / 1000000000ull),
                                  (unsigned long long)snap.count[ACNH_CLK_GPU_RETIRE],
                                  (unsigned long long)(retire_age_ns / 1000000000ull),
                                  (unsigned long long)g_gpu_diag.frame_count,
                                  (unsigned)draws,
                                  (unsigned)g_gpu_diag.in_render_pass,
                                  (unsigned long long)g_gpu_diag.last_vs_hash,
                                  (unsigned long long)g_gpu_diag.last_fs_hash,
                                  (unsigned long long)gx2_sub,
                                  (unsigned long long)gx2_ret,
                                  (long long)gx2_lag,
                                  (unsigned)g_gpu_diag.gx2_drains,
                                  (unsigned)g_gpu_diag.gx2_flushes,
                                  (unsigned)g_gpu_diag.rom_reads,
                                  (unsigned)g_gpu_diag.lz4_misses,
                                  (unsigned)g_gpu_diag.last_mem2_free_mb,
                                  (unsigned)g_gpu_diag.last_mem1_free_kb,
                                  (unsigned)g_gpu_diag.mem1_fallbacks,
                                  (unsigned)g_gpu_diag.shader_misses,
                                  (unsigned)g_ring_dropped);
                if (wn > 0) {
                    uint32_t uwn = (uint32_t)wn < sizeof(g_log_drain) ? (uint32_t)wn : (uint32_t)sizeof(g_log_drain) - 1u;
                    OSReport("%s", g_log_drain);
                    if (g_sd_ready) {
                        append_direct_to_sd(g_log_path, g_log_drain, uwn, &g_fs_client, &g_fs_cmd, "a");
                        flush_persistent_sd_log(true);
                    }
                }
                acnh_fdr_dump_tail(24);
                if (g_stall_cb) {
                    g_stall_cb();
                }
                if (g_sd_ready && g_ring_head != g_ring_tail) {
                    drain_ring_to_sd(true);
                }
            }
        }

        uint32_t req = g_log_flush_req_gen;
        __asm__ __volatile__("lwsync" ::: "memory");
        int want_flush = g_log_flush_req || (req != g_log_flush_done_gen);
        g_log_flush_req = 0;
        if (g_ring_head != g_ring_tail) {
            drain_ring_to_sd(want_flush != 0);
        } else if (want_flush) {
            flush_persistent_sd_log(true);
        }
        if (req != g_log_flush_done_gen) {
            __asm__ __volatile__("lwsync" ::: "memory");
            g_log_flush_done_gen = req;
            __asm__ __volatile__("lwsync" ::: "memory");
        }

        // Refresh cached MEM1/MEM2 snapshot every second (after lock-free watchdog above)
        // so crash handler & watchdog stay lock-free. Guard MEM1 stat with foreground check!
        in_fg = wiiu_platform_in_foreground();
        g_gpu_diag.last_mem2_free_mb = (uint32_t)(wiiu_mem2_free_bytes() >> 20);
        g_gpu_diag.last_mem1_free_kb = in_fg ? (uint32_t)(wiiu_mem1_free_bytes() >> 10) : 0u;

        // Every 5s, log compact non-zero anomaly deltas (completely silent when 0)
        if (now >= last_anom_log_ns && (now - last_anom_log_ns) >= 5000000000ull) {
            last_anom_log_ns = now;
            acnh_telemetry_log_deltas("[ACNH/ANOM]");
        }

        // Pre-Frame-1 Boot Watchdog (once per boot): if RENDER == 0 after >= 60s uptime while
        // in foreground, dump guest threads, g_gx2 init/fg/fifo flags, and MEM2 breakdown, then flush SD log.
        if (!boot_wdg_fired && in_fg && !g_log_stop &&
            __atomic_load_n(&g_proc_exiting, __ATOMIC_ACQUIRE) == 0u &&
            snap.count[ACNH_CLK_RENDER] == 0ull &&
            g_boot_time_ns != 0ull && now > g_boot_time_ns &&
            (now - g_boot_time_ns) >= 60000000000ull) {
            boot_wdg_fired = true;
            uint64_t up_ms = (now - g_boot_time_ns) / 1000000ull;
            size_t sbrk_tail = 0u, fordblks = 0u, exp_free = 0u;
            wiiu_mem2_free_breakdown(&sbrk_tail, &fordblks, &exp_free);
            size_t gen_free = sbrk_tail + fordblks + exp_free;
            int bn = snprintf(g_log_drain, sizeof(g_log_drain),
                              "[+%llu.%02llus C0] [boot-wdg] PRE-FRAME-1 STALL (>=60s, RENDER=0) | "
                              "clk(main=%llu prog=%llu ret=%llu) procui(fg=%u rel=%u acq_pend=%u) "
                              "MEM2(gen=%zuM sbrk=%zuM ford=%zuM exp=%zuM rt=%zuM mov=%zuM cmd=%zuK) "
                              "MEM1=%zuK log_drop=%u\n",
                              (unsigned long long)(up_ms / 1000ull),
                              (unsigned long long)((up_ms % 1000ull) / 10ull),
                              (unsigned long long)snap.count[ACNH_CLK_MAIN],
                              (unsigned long long)snap.count[ACNH_CLK_PROGRESS],
                              (unsigned long long)snap.count[ACNH_CLK_GPU_RETIRE],
                              in_fg ? 1u : 0u,
                              (unsigned)__atomic_load_n(&s_fg_released_for_procui, __ATOMIC_ACQUIRE),
                              (unsigned)__atomic_load_n(&s_fg_acquire_pending, __ATOMIC_ACQUIRE),
                              gen_free >> 20, sbrk_tail >> 20, fordblks >> 20, exp_free >> 20,
                              wiiu_mem2_rt_free_bytes() >> 20,
                              wiiu_mem2_movie_free_bytes() >> 20,
                              wiiu_mem2_cmdbuf_free_bytes() >> 10,
                              in_fg ? (wiiu_mem1_free_bytes() >> 10) : 0u,
                              (unsigned)g_ring_dropped);
            if (bn > 0) {
                uint32_t ubn = (uint32_t)bn < sizeof(g_log_drain) ? (uint32_t)bn : (uint32_t)sizeof(g_log_drain) - 1u;
                OSReport("%s", g_log_drain);
                if (g_sd_ready) {
                    append_direct_to_sd(g_log_path, g_log_drain, ubn, &g_fs_client, &g_fs_cmd, "a");
                    flush_persistent_sd_log(true);
                }
            }
            if (gx2_device_log_boot_state) {
                gx2_device_log_boot_state("[boot-wdg]");
            }
            if (kernel_dump_threads) {
                kernel_dump_threads("[boot-wdg]");
            }
            acnh_fdr_dump_tail(24);
            if (g_sd_ready) {
                if (g_ring_head != g_ring_tail) {
                    drain_ring_to_sd(true);
                } else {
                    flush_persistent_sd_log(true);
                }
            }
        }
    }
    if (g_ring_head != g_ring_tail) {
        drain_ring_to_sd(true);
    }
    close_persistent_sd_log();
    __asm__ __volatile__("lwsync" ::: "memory");
    g_log_flush_done_gen = g_log_flush_req_gen;
    __asm__ __volatile__("lwsync" ::: "memory");
    if (g_sd_tried) {
        FSDelClient(&g_fs_client, FS_ERROR_FLAG_ALL);
        g_sd_tried = 0;
        g_sd_ready = 0;
    }
    __atomic_store_n(&g_log_exited, 1u, __ATOMIC_RELEASE);
    return 0;
}

// ============================================================================
// Espresso CPU Exception Crash Dumper (DSI / ISI / ALIGNMENT / PROGRAM)
// Callback runs on tiny 4-16 KiB exception stack -> ZERO snprintf/FS/OSFatal!
// Captures registers + bounded backtrace into static g_crash_info, then redirects
// execution context onto a 16 KiB static recovery stack in normal thread context.
// ============================================================================
static int crash_append_fmt(int off, int cap, const char *fmt, ...) {
    if (off >= cap - 1) return cap - 1;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(g_crash_buf + off, (size_t)(cap - off), fmt, ap);
    va_end(ap);
    if (n <= 0) return off;
    off += n;
    if (off >= cap) off = cap - 1;
    return off;
}

static void __attribute__((noreturn, noinline)) crash_recovery_landing(void) {
    uint64_t now = wiiu_time_ns();
    uint64_t up_ms = (g_boot_time_ns && now > g_boot_time_ns)
                   ? ((now - g_boot_time_ns) / 1000000ull) : 0ull;

    const char *kind    = g_crash_info.kind ? g_crash_info.kind : "UNKNOWN";
    const char *th_name = g_crash_info.th_name[0] ? g_crash_info.th_name : "?";

    int off = 0;
    int cap = (int)sizeof(g_crash_buf);
    off = crash_append_fmt(off, cap,
                           "\n================ ACNH WII U CPU EXCEPTION ================\n"
                           "Type: %s | Core: %u | Thread: %s | Uptime: %llu.%02llus\n"
                           "SRR0(PC)=0x%08x  LR=0x%08x  CTR=0x%08x  CR=0x%08x  XER=0x%08x\n"
                           "SRR1=0x%08x      DAR=0x%08x DSISR=0x%08x\n"
                           "ACNH State: frame=%llu draws=%u pass=%u last_sh=%016llx/%016llx\n"
                           "GX2 TS: sub=%llu ret=%llu | MEM2_free=%uM MEM1_free=%uK fb=%u sh_miss=%u\n"
                           "GPRs:\n",
                           kind, (unsigned)g_crash_info.core, th_name,
                           (unsigned long long)(up_ms / 1000ull), (unsigned long long)((up_ms % 1000ull) / 10ull),
                           g_crash_info.srr0, g_crash_info.lr, g_crash_info.ctr,
                           g_crash_info.cr, g_crash_info.xer,
                           g_crash_info.srr1, g_crash_info.dar, g_crash_info.dsisr,
                           (unsigned long long)g_gpu_diag.frame_count,
                           (unsigned)g_gpu_diag.frame_draws,
                           (unsigned)g_gpu_diag.in_render_pass,
                           (unsigned long long)g_gpu_diag.last_vs_hash,
                           (unsigned long long)g_gpu_diag.last_fs_hash,
                           (unsigned long long)g_gpu_diag.gx2_submitted,
                           (unsigned long long)g_gpu_diag.gx2_retired,
                           (unsigned)g_gpu_diag.last_mem2_free_mb,
                           (unsigned)g_gpu_diag.last_mem1_free_kb,
                           (unsigned)g_gpu_diag.mem1_fallbacks,
                           (unsigned)g_gpu_diag.shader_misses);

    for (int i = 0; i < 32 && off < cap - 64; i += 4) {
        off = crash_append_fmt(off, cap,
                               "  r%-2d=%08x  r%-2d=%08x  r%-2d=%08x  r%-2d=%08x\n",
                               i, g_crash_info.gpr[i], i + 1, g_crash_info.gpr[i + 1],
                               i + 2, g_crash_info.gpr[i + 2], i + 3, g_crash_info.gpr[i + 3]);
    }
    off = crash_append_fmt(off, cap, "PPC Backtrace:\n");
    for (int d = 0; d < g_crash_info.bt_depth && off < cap - 48; d++) {
        off = crash_append_fmt(off, cap,
                               "  #%02d sp=0x%08x lr=0x%08x\n",
                               d, g_crash_info.bt_sp[d], g_crash_info.bt_lr[d]);
    }
    {
        extern void *kernel_current_cpu(void);
        typedef struct { uint64_t x[32]; uint64_t sp; uint64_t pc; } CrashCpuView;
        const CrashCpuView *cc = (const CrashCpuView *)kernel_current_cpu();
        if (cc) {
            off = crash_append_fmt(off, cap,
                                   "Guest AArch64: pc=0x%08llx lr=0x%08llx sp=0x%08llx\n"
                                   "  x0=0x%08llx x1=0x%08llx x2=0x%08llx x3=0x%08llx\n",
                                   (unsigned long long)cc->pc, (unsigned long long)cc->x[30],
                                   (unsigned long long)cc->sp, (unsigned long long)cc->x[0],
                                   (unsigned long long)cc->x[1], (unsigned long long)cc->x[2],
                                   (unsigned long long)cc->x[3]);
        }
    }
    off = crash_append_fmt(off, cap,
                           "==========================================================\n");
    g_crash_buf[off] = '\0';

    OSReport("%s", g_crash_buf);

    // Record crash event & dump lock-free FDR tail before flushing ring tail to SD
    acnh_fdr_record(FDR_CRASH_RECOVERY, FDR_SEV_FATAL,
                    g_crash_info.srr0, g_crash_info.core, (uint64_t)g_crash_info.dar);
    acnh_fdr_dump_tail(24);

    // Synchronously flush ring buffer tail + crash dump using dedicated pre-registered FSClient
    if (g_crash_fs_inited && g_sd_ready) {
        // Lock-free snapshot of unwritten ring bytes so we never deadlock on g_log_mtx
        uint32_t h = g_ring_head;
        uint32_t t = g_ring_tail;
        uint32_t avail = h - t;
        if (avail > sizeof(g_crash_ring_tail)) {
            t = h - (uint32_t)sizeof(g_crash_ring_tail);
            avail = (uint32_t)sizeof(g_crash_ring_tail);
        }
        for (uint32_t i = 0; i < avail; i++) {
            g_crash_ring_tail[i] = g_log_ring[(t + i) & LOG_RING_MASK];
        }
        DCFlushRange(g_crash_ring_tail, sizeof(g_crash_ring_tail));
        DCFlushRange(g_crash_buf, sizeof(g_crash_buf));
        if (avail > 0) {
            append_direct_to_sd(g_log_path, g_crash_ring_tail, avail,
                                &g_crash_fs_client, &g_crash_fs_cmd, "a");
        }
        append_direct_to_sd(g_log_path, g_crash_buf, (uint32_t)off,
                            &g_crash_fs_client, &g_crash_fs_cmd, "a");
        append_direct_to_sd(g_crash_path, g_crash_buf, (uint32_t)off,
                            &g_crash_fs_client, &g_crash_fs_cmd, "w");
        // On real Wii U, AcnhLogWriter holds g_log_fh open on g_log_path so the appends above
        // can fail silently; always append the ring + 24-entry FDR tail to g_crash_path too
        // (which AcnhLogWriter never holds open). Capture up to 4 KiB ending at g_ring_head
        // so even bytes recently drained into AcnhLogWriter's unflushed handle are preserved.
        uint32_t crash_tail_len = (h >= (uint32_t)sizeof(g_crash_ring_tail))
                                ? (uint32_t)sizeof(g_crash_ring_tail) : h;
        if (avail > crash_tail_len) {
            crash_tail_len = avail;
        }
        if (crash_tail_len > 0u) {
            if (crash_tail_len > avail) {
                uint32_t t2 = h - crash_tail_len;
                for (uint32_t i = 0; i < crash_tail_len; i++) {
                    g_crash_ring_tail[i] = g_log_ring[(t2 + i) & LOG_RING_MASK];
                }
                DCFlushRange(g_crash_ring_tail, sizeof(g_crash_ring_tail));
            }
            static char __attribute__((aligned(64))) s_crash_tail_hdr[] =
                "\n================ RECENT LOG & FDR TAIL ================\n";
            append_direct_to_sd(g_crash_path, s_crash_tail_hdr,
                                (uint32_t)(sizeof(s_crash_tail_hdr) - 1u),
                                &g_crash_fs_client, &g_crash_fs_cmd, "a");
            append_direct_to_sd(g_crash_path, g_crash_ring_tail, crash_tail_len,
                                &g_crash_fs_client, &g_crash_fs_cmd, "a");
        }
    }

    snprintf(g_crash_fatal_msg, sizeof(g_crash_fatal_msg),
             "ACNH Wii U CPU Exception: %s (Core %u, Thread %s)\n"
             "PC(SRR0)=0x%08X  LR=0x%08X  DAR=0x%08X\n"
             "Frame=%llu  MEM2_free=%uM  MEM1_free=%uK\n"
             "Full dump saved to SD:/acnh_wiiu_crash.log & acnh_wiiu.log",
             kind, (unsigned)g_crash_info.core, th_name,
             g_crash_info.srr0, g_crash_info.lr, g_crash_info.dar,
             (unsigned long long)g_gpu_diag.frame_count,
             (unsigned)g_gpu_diag.last_mem2_free_mb, (unsigned)g_gpu_diag.last_mem1_free_kb);

    OSSleepTicks(OSMillisecondsToTicks(200));
    OSFatal(g_crash_fatal_msg);
    for (;;) {
        OSSleepTicks(OSMillisecondsToTicks(1000));
    }
}

static inline int ppc_xchg32_acqrel(volatile int *ptr, int new_val) {
    int old;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   stwcx. %3, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   isync"
        : "=&r"(old), "+m"(*ptr)
        : "r"(ptr), "r"(new_val)
        : "cc", "memory"
    );
    return old;
}

static __attribute__((noinline)) BOOL handle_cpu_exception(const char *kind, OSContext *ctx) {
    if (!ctx) {
        return FALSE;
    }
    if (ppc_xchg32_acqrel(&g_in_exception, 1) != 0) {
        return FALSE;
    }

    g_crash_info.kind  = kind ? kind : "UNKNOWN";
    g_crash_info.core  = OSGetCoreId();
    g_crash_info.srr0  = ctx->srr0;
    g_crash_info.lr    = ctx->lr;
    g_crash_info.ctr   = ctx->ctr;
    g_crash_info.cr    = ctx->cr;
    g_crash_info.xer   = ctx->xer;
    g_crash_info.srr1  = ctx->srr1;
    g_crash_info.dar   = ctx->dar;
    g_crash_info.dsisr = ctx->dsisr;

    OSThread *cur_th = OSGetCurrentThread();
    const char *tn = (cur_th && OSGetThreadName(cur_th)) ? OSGetThreadName(cur_th) : "?";
    size_t ti = 0;
    for (; ti + 1u < sizeof(g_crash_info.th_name) && tn[ti] != '\0'; ti++) {
        g_crash_info.th_name[ti] = tn[ti];
    }
    g_crash_info.th_name[ti] = '\0';

    for (int i = 0; i < 32; i++) {
        g_crash_info.gpr[i] = ctx->gpr[i];
    }

    // Bounded PowerPC EABI stack backtrace walking r1 -> [sp]=prev_sp, [sp+4]=saved_lr
    g_crash_info.bt_depth = 0;
    uint32_t sp = ctx->gpr[1];
    for (int d = 0; d < 16; d++) {
        if (sp < 0x0e000000u || sp >= 0x4FFFFFF0u || (sp & 3u) != 0u) break;
        uint32_t next_sp  = *(const volatile uint32_t *)(uintptr_t)sp;
        uint32_t saved_lr = *(const volatile uint32_t *)(uintptr_t)(sp + 4u);
        g_crash_info.bt_sp[d] = sp;
        g_crash_info.bt_lr[d] = saved_lr;
        g_crash_info.bt_depth = d + 1;
        if (next_sp <= sp || next_sp - sp > 0x00100000u) break;
        sp = next_sp;
    }

    // Redirect faulting thread onto 16 KiB static recovery stack in normal thread context
    uint8_t *rec_sp = g_crash_recovery_stack + sizeof(g_crash_recovery_stack) - 64u;
    *(uint32_t *)(void *)rec_sp = 0u;
    ctx->gpr[1] = (uint32_t)(uintptr_t)rec_sp;
    ctx->srr0   = (uint32_t)(uintptr_t)crash_recovery_landing;
    return TRUE;
}

static __attribute__((noinline)) BOOL exc_cb_dsi(OSContext *ctx)   { return handle_cpu_exception("DSI (Data Storage / Segfault)", ctx); }
static __attribute__((noinline)) BOOL exc_cb_isi(OSContext *ctx)   { return handle_cpu_exception("ISI (Instruction Storage)", ctx); }
static __attribute__((noinline)) BOOL exc_cb_align(OSContext *ctx) { return handle_cpu_exception("ALIGNMENT", ctx); }
static __attribute__((noinline)) BOOL exc_cb_prog(OSContext *ctx)  { return handle_cpu_exception("PROGRAM (Illegal Insn / Trap)", ctx); }

static void init_crash_handlers(void) {
    if (!g_crash_fs_inited) {
        FSAddClient(&g_crash_fs_client, FS_ERROR_FLAG_ALL);
        FSInitCmdBlock(&g_crash_fs_cmd);
        g_crash_fs_inited = 1;
    }
    OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_DSI,       exc_cb_dsi);
    OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_ISI,       exc_cb_isi);
    OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_ALIGNMENT, exc_cb_align);
    OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_PROGRAM,   exc_cb_prog);
}

void wiiu_platform_disarm_exception_handlers(void) {
    OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_DSI,       NULL);
    OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_ISI,       NULL);
    OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_ALIGNMENT, NULL);
    OSSetExceptionCallbackEx(OS_EXCEPTION_MODE_GLOBAL_ALL_CORES, OS_EXCEPTION_TYPE_PROGRAM,   NULL);
}

static void init_logger_thread(void) {
    if (g_log_inited) return;
    g_log_inited = 1;
    g_log_stop = 0;
    __atomic_store_n(&g_log_exited, 0u, __ATOMIC_RELEASE);
    OSFastMutex_Init(&g_log_mtx, "acnh_log");
    // Pin low-priority writer to Core 0 (priority 29): below background workers (20..26) & ACNHSaveC2 (22).
    if (OSCreateThread(&g_log_thread, log_writer_main, 0, NULL,
                       g_log_stack + LOG_WRITER_STACK, LOG_WRITER_STACK,
                       29, OS_THREAD_ATTRIB_AFFINITY_CPU0)) {
        OSSetThreadName(&g_log_thread, "AcnhLogWriter");
        OSResumeThread(&g_log_thread);
    } else {
        g_log_inited = 0;
        __atomic_store_n(&g_log_exited, 1u, __ATOMIC_RELEASE);
    }
}

static void init_mem1_mutex(void) {
    if (!g_mem1_mtx_inited) {
        OSFastMutex_Init(&g_mem1_mtx, "acnh_m1");
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem1_mtx_inited = 1;
    }
}

static inline void mem1_lock(void) {
    if (__builtin_expect(!g_mem1_mtx_inited, 0)) init_mem1_mutex();
    OSFastMutex_Lock(&g_mem1_mtx);
}

static inline void mem1_unlock(void) {
    OSFastMutex_Unlock(&g_mem1_mtx);
}

static void init_mem1_heap_locked(void) {
    if (g_mem1_exp) return;
    MEMHeapHandle base = MEMGetBaseHeapHandle(MEM_BASE_HEAP_MEM1);
    if (!base) return;
    if (base->tag == MEM_EXPANDED_HEAP_TAG) {
        g_mem1_exp = base;
        g_mem1_owns_exp = false;
        return;
    }
    if (base->tag == MEM_FRAME_HEAP_TAG) {
        uint32_t avail = MEMGetAllocatableSizeForFrmHeapEx(base, 0x1000);
        if (avail > 0x10000u) {
            void *block = MEMAllocFromFrmHeapEx(base, avail, 0x1000);
            if (block) {
                g_mem1_exp = MEMCreateExpHeapEx(block, avail, MEM_HEAP_FLAG_USE_LOCK);
                if (g_mem1_exp) {
                    MEMSetAllocModeForExpHeap(g_mem1_exp, MEM_EXP_HEAP_MODE_FIRST_FREE);
                }
                g_mem1_owns_exp = (g_mem1_exp != NULL);
            }
        }
    }
}

void wiiu_mem1_release_foreground(void) {
    __atomic_store_n(&g_mem1_allow_alloc, 0u, __ATOMIC_RELEASE);
    mem1_lock();
    if (g_mem1_exp) {
        if (g_mem1_owns_exp) {
            MEMDestroyExpHeap(g_mem1_exp);
        }
        g_mem1_exp      = NULL;
        g_mem1_owns_exp = false;
    }
    MEMHeapHandle base = MEMGetBaseHeapHandle(MEM_BASE_HEAP_MEM1);
    if (base && base->tag == MEM_FRAME_HEAP_TAG) {
        MEMFreeToFrmHeap(base, MEM_FRM_HEAP_FREE_ALL);
    }
    __atomic_store_n(&g_mem1_epoch, g_mem1_epoch + 1u, __ATOMIC_RELEASE);
    mem1_unlock();
}

bool wiiu_mem1_reinit(void) {
    mem1_lock();
    init_mem1_heap_locked();
    bool ok = (g_mem1_exp != NULL);
    if (ok) {
        __atomic_store_n(&g_mem1_allow_alloc, 1u, __ATOMIC_RELEASE);
    }
    mem1_unlock();
    return ok;
}

uint32_t wiiu_mem1_epoch(void) {
    return __atomic_load_n(&g_mem1_epoch, __ATOMIC_ACQUIRE);
}

static void init_fg_mutex(void) {
    if (!g_fg_mtx_inited) {
        OSFastMutex_Init(&g_fg_mtx, "acnh_fg");
        __asm__ __volatile__("lwsync" ::: "memory");
        g_fg_mtx_inited = 1;
    }
}

static inline void fg_lock(void) {
    if (__builtin_expect(!g_fg_mtx_inited, 0)) init_fg_mutex();
    OSFastMutex_Lock(&g_fg_mtx);
}

static inline void fg_unlock(void) {
    OSFastMutex_Unlock(&g_fg_mtx);
}

// Must be called while holding fg_lock().
// 32-bit even/odd seqlock guarantees lock-free wiiu_fg_owns() never sees a torn (base, end) pair.
static inline void fg_set_range_locked(uintptr_t base, uintptr_t end) {
    uint32_t seq = __atomic_load_n(&g_fg_range_seq, __ATOMIC_RELAXED);
    __atomic_store_n(&g_fg_range_seq, seq + 1u, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&g_fg_base, base, __ATOMIC_RELAXED);
    __atomic_store_n(&g_fg_end,  end,  __ATOMIC_RELAXED);
    __atomic_store_n(&g_fg_range_seq, seq + 2u, __ATOMIC_RELEASE);
}

// ONLY called by gx2_device.c strictly AFTER TV+DRC scanbuffers are allocated from MEM_BASE_HEAP_FG.
bool wiiu_fg_reinit(void) {
    uint32_t  logged_size  = 0u;
    uint32_t  logged_avail = 0u;
    uintptr_t logged_base  = 0u;
    bool      newly_created = false;
    bool      ok            = false;

    fg_lock();
    if (g_fg_exp) {
        __atomic_store_n(&g_fg_allow_alloc, 1u, __ATOMIC_RELEASE);
        fg_unlock();
        return true;
    }
    MEMHeapHandle fg = MEMGetBaseHeapHandle(MEM_BASE_HEAP_FG);
    if (fg && fg->tag == MEM_FRAME_HEAP_TAG) {
        uint32_t avail = MEMGetAllocatableSizeForFrmHeapEx(fg, 0x1000);
        logged_avail = avail;
        if (avail > (2u << 20)) {
            uint32_t size = (avail - (256u << 10)) & ~0xFFFu;
            void *block = MEMAllocFromFrmHeapEx(fg, size, 0x1000);
            if (block) {
                MEMHeapHandle exp = MEMCreateExpHeapEx(block, size, MEM_HEAP_FLAG_USE_LOCK);
                if (exp) {
                    MEMSetAllocModeForExpHeap(exp, MEM_EXP_HEAP_MODE_FIRST_FREE);
                    uintptr_t base = (uintptr_t)block;
                    uintptr_t end  = base + (uintptr_t)size;
                    g_fg_exp = exp;
                    __atomic_store_n(&g_fg_total_bytes, (size_t)size, __ATOMIC_RELAXED);
                    fg_set_range_locked(base, end);
                    __atomic_store_n(&g_fg_allow_alloc, 1u, __ATOMIC_RELEASE);
                    logged_size   = size;
                    logged_base   = base;
                    newly_created = true;
                    ok            = true;
                }
            }
        }
    }
    fg_unlock();

    if (newly_created) {
        wiiu_log("[mem] FG ExpHeap ready: %u KiB @ 0x%08x (frm_avail=%u KiB)\n",
                 (unsigned)(logged_size >> 10),
                 (unsigned)logged_base,
                 (unsigned)(logged_avail >> 10));
    } else if (logged_avail > 0u) {
        wiiu_log("[mem] FG ExpHeap skipped (frm_avail=%u KiB)\n",
                 (unsigned)(logged_avail >> 10));
    }
    return ok;
}

void wiiu_fg_release_foreground(void) {
    __atomic_store_n(&g_fg_allow_alloc, 0u, __ATOMIC_RELEASE);
    fg_lock();
    // STRICTLY destroy the ExpHeap BEFORE freeing the backing Frame Heap so Cafe OS's
    // global heap list never sees a dangling MEMExpHeap header in unmapped FG memory.
    if (g_fg_exp) {
        MEMDestroyExpHeap(g_fg_exp);
        g_fg_exp = NULL;
    }
    fg_set_range_locked(0u, 0u);
    __atomic_store_n(&g_fg_total_bytes, 0u, __ATOMIC_RELAXED);
    MEMHeapHandle fg = MEMGetBaseHeapHandle(MEM_BASE_HEAP_FG);
    if (fg && fg->tag == MEM_FRAME_HEAP_TAG) {
        MEMFreeToFrmHeap(fg, MEM_FRM_HEAP_FREE_ALL);
    }
    uint32_t next_ep = g_fg_epoch + 1u;
    if (next_ep == 0u) next_ep = 1u;
    __atomic_store_n(&g_fg_epoch, next_ep, __ATOMIC_RELEASE);
    fg_unlock();
}

uint32_t wiiu_fg_epoch(void) {
    return __atomic_load_n(&g_fg_epoch, __ATOMIC_ACQUIRE);
}

bool wiiu_fg_owns(const void *ptr) {
    if (!ptr) return false;
    uintptr_t base = 0u;
    uintptr_t end  = 0u;
    for (;;) {
        uint32_t s1 = __atomic_load_n(&g_fg_range_seq, __ATOMIC_ACQUIRE);
        if (__builtin_expect((s1 & 1u) != 0u, 0)) {
            OSYieldThread();
            continue;
        }
        base = __atomic_load_n(&g_fg_base, __ATOMIC_RELAXED);
        end  = __atomic_load_n(&g_fg_end,  __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t s2 = __atomic_load_n(&g_fg_range_seq, __ATOMIC_RELAXED);
        if (__builtin_expect(s1 == s2, 1)) {
            break;
        }
        OSYieldThread();
    }
    if (base == 0u || end <= base) return false;
    uintptr_t p = (uintptr_t)ptr;
    return p >= base && p < end;
}

bool wiiu_platform_in_foreground(void) {
    return __atomic_load_n(&g_in_foreground, __ATOMIC_ACQUIRE) != 0u;
}

void wiiu_platform_set_foreground(bool fg) {
    if (!fg) {
        __atomic_store_n(&g_mem1_allow_alloc, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_fg_allow_alloc,   0u, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&g_in_foreground, fg ? 1u : 0u, __ATOMIC_RELEASE);
}

void wiiu_platform_register_fg_cbs(void (*release_cb)(void), void (*acquire_cb)(void)) {
    __atomic_store_n(&g_fg_release_cb, release_cb, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fg_acquire_cb, acquire_cb, __ATOMIC_RELEASE);
}

void wiiu_platform_register_save_flush_cb(void (*save_flush_cb)(uint64_t timeout_ns)) {
    __atomic_store_n(&g_save_flush_cb, save_flush_cb, __ATOMIC_RELEASE);
}

static bool detect_from_hbl(void) {
    uint64_t tid = OSGetTitleID();
    if (tid == 0x0005000013374842ULL) return true;
    if (tid >= 0x000500101004A000ULL && tid <= 0x000500101004A200ULL) return true;
    return false;
}

static uint32_t acnh_proc_save_cb(void *arg) {
    (void)arg;
    void (*cb)(uint64_t) = __atomic_load_n(&g_save_flush_cb, __ATOMIC_ACQUIRE);
    wiiu_log("[procui] save_cb begin (cb=%d)\n", cb ? 1 : 0);
    if (cb) {
        cb(8000000000ull);
    }
    OSSavesDone_ReadyToRelease();
    wiiu_log("[procui] save_cb done -> OSSavesDone_ReadyToRelease\n");
    return 0u;
}

extern void nfc_wiiu_release_foreground(void) __attribute__((weak));
extern void wiiu_rumble_release_foreground(void) __attribute__((weak));
extern void wiiu_input_release_foreground(void) __attribute__((weak));
extern void wiiu_rumble_shutdown(void) __attribute__((weak));

static void perform_fg_release_once(const char *src) {
    if (__atomic_exchange_n(&s_fg_released_for_procui, 1u, __ATOMIC_ACQ_REL) != 0u) {
        wiiu_log("[procui] %s: foreground already released (idempotent skip)\n", src);
        return;
    }
    __atomic_store_n(&s_fg_acquire_pending, 0u, __ATOMIC_RELEASE);
    OSSetThreadPriority(OSGetCurrentThread(), 10);
    wiiu_platform_set_foreground(false);
    if (wiiu_rumble_release_foreground) {
        wiiu_rumble_release_foreground();
    }
    if (wiiu_input_release_foreground) {
        wiiu_input_release_foreground();
    }
    if (nfc_wiiu_release_foreground) {
        nfc_wiiu_release_foreground();
    }
    wiiu_log("[procui] %s -> releasing foreground\n", src);
    void (*rel_cb)(void) = __atomic_load_n(&g_fg_release_cb, __ATOMIC_ACQUIRE);
    if (rel_cb) {
        rel_cb();
    } else {
        wiiu_mem1_release_foreground();
        wiiu_fg_release_foreground();
    }
}

static uint32_t acnh_proc_release_cb(void *arg) {
    (void)arg;
    perform_fg_release_once("release_cb");
    // NEVER call wiiu_log_flush_sync() here (avoids 2s Core-0 stall & SD race during release).
    return 0u;
}

static uint32_t acnh_proc_acquire_cb(void *arg) {
    (void)arg;
    wiiu_log("[procui] acquire_cb\n");
    __atomic_store_n(&s_fg_released_for_procui, 0u, __ATOMIC_RELEASE);
    (void)wiiu_mem1_reinit();
    void (*acq_cb)(void) = __atomic_load_n(&g_fg_acquire_cb, __ATOMIC_ACQUIRE);
    if (acq_cb) {
        // Non-blocking begin only: Core 0 is still suspended by OSReleaseForeground() until
        // ACQUIRE returns! Wait for Core 0 AFTER ProcUIProcessMessages(TRUE) returns IN_FOREGROUND.
        acq_cb();
        __atomic_store_n(&s_fg_acquire_pending, 1u, __ATOMIC_RELEASE);
    }
    wiiu_platform_set_foreground(true);
    OSSetThreadPriority(OSGetCurrentThread(), 12);
    return 0u;
}

static uint32_t acnh_proc_home_denied_cb(void *arg) {
    (void)arg;
    if (__atomic_load_n(&g_hbl_relaunched, __ATOMIC_ACQUIRE) == 0u) {
        __atomic_store_n(&g_hbl_relaunched, 1u, __ATOMIC_RELEASE);
        wiiu_log("[procui] home_denied_cb -> SYSRelaunchTitle\n");
        SYSRelaunchTitle(0, NULL);
    }
    return 0u;
}

// Forward declarations for Core-0 AcnhCondTimer (replaces OSAlarm callbacks) & TB calibration
static void init_cond_timer_thread(void);
static void init_tb_calibration(void);
static volatile uint32_t g_tb_calibrated;

static void init_mem2_reclaim_mutex(void);
static void init_thr_stack_pool_mutex(void);
bool wiiu_platform_init(void) {
    if (g_platform_inited) return true;
    init_tb_calibration();
    g_boot_time_ns = wiiu_time_ns();
    init_atomic_mutexes();
    init_mem1_mutex();
    init_fg_mutex();
    init_mem2_movie_mutex();
    init_mem2_breakdown_mutex();
    init_mem2_reclaim_mutex();
    init_thr_stack_pool_mutex();

    g_from_hbl        = detect_from_hbl();
    g_procui_shutdown = false;
    __atomic_store_n(&g_proc_exiting,           0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_in_foreground,          0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_mem1_allow_alloc,       0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_fg_allow_alloc,         0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_hbl_relaunched,         0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_fg_released_for_procui, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_fg_acquire_pending,     0u, __ATOMIC_RELEASE);

    ProcUIInitEx(acnh_proc_save_cb, NULL);
    g_procui_inited = true;
    ProcUIRegisterCallback(PROCUI_CALLBACK_RELEASE, acnh_proc_release_cb, NULL, 100u);
    ProcUIRegisterCallback(PROCUI_CALLBACK_ACQUIRE, acnh_proc_acquire_cb, NULL, 100u);
    if (g_from_hbl) {
        OSEnableHomeButtonMenu(FALSE);
        ProcUIRegisterCallback(PROCUI_CALLBACK_HOME_BUTTON_DENIED, acnh_proc_home_denied_cb, NULL, 100u);
    } else {
        // Installed WUP / Aroma title: keep native Wii U HOME Menu enabled!
        OSEnableHomeButtonMenu(TRUE);
    }

    // Pump ProcUI immediately until foreground is acquired (or OS requests exit at boot).
    for (;;) {
        WiiuProcState st = wiiu_platform_proc_poll();
        if (st == WIIU_PROC_FOREGROUND) break;
        if (st == WIIU_PROC_EXITING) {
            if (!g_procui_shutdown) {
                g_procui_shutdown = true;
                ProcUIShutdown();
            }
            return false;
        }
    }
    wiiu_platform_set_foreground(true);
    FSInit();
    (void)wiiu_mem1_reinit();
    // Synchronously mount SD card before spawning AcnhLogWriter or returning to main()
    init_sd_sync();
    init_crash_handlers();
    init_cond_timer_thread();
    init_logger_thread();
    g_platform_inited = true;
    wiiu_log("[platform] Wii U Cafe OS initialized (core=%d, timer=%u Hz, tb_fast=%u, sd=%d, hbl=%d, home_menu=%d, crash_handlers=DSI/ISI/ALIGN/PROG)\n",
             (int)OSGetCoreId(), (unsigned)OSTimerClockSpeed, (unsigned)g_tb_calibrated,
             g_sd_ready, g_from_hbl ? 1 : 0, g_from_hbl ? 0 : 1);
    return true;
}

void wiiu_platform_flush_log_for_exit(uint64_t timeout_ns) {
    if (timeout_ns == 0ull || timeout_ns > 250000000ull) {
        timeout_ns = 250000000ull;
    }
    if (!g_log_inited) {
        if (g_crash_fs_inited) {
            FSDelClient(&g_crash_fs_client, FS_ERROR_FLAG_ALL);
            g_crash_fs_inited = 0;
        }
        return;
    }

    OSSetThreadPriority(&g_log_thread, 11);
    __asm__ __volatile__("lwsync" ::: "memory");
    g_log_stop      = 1;
    g_log_flush_req = 1;
    __asm__ __volatile__("lwsync" ::: "memory");

    uint64_t t0 = wiiu_time_ns();
    bool exited = false;
    for (;;) {
        if (__atomic_load_n(&g_log_exited, __ATOMIC_ACQUIRE) != 0u) {
            exited = true;
            break;
        }
        uint64_t now = wiiu_time_ns();
        if (now > t0 && (now - t0) >= timeout_ns) {
            break;
        }
        OSSleepTicks(OSMillisecondsToTicks(5));
    }

    if (exited) {
        OSJoinThread(&g_log_thread, NULL);
        g_log_inited = 0;
    } else if (g_crash_fs_inited && g_sd_ready && !g_in_exception) {
        // Bounded fallback: flush remaining ring tail synchronously via dedicated g_crash_fs_client
        // without calling blocking OSJoinThread on a non-exited Core 0 thread.
        uint32_t h = g_ring_head;
        uint32_t t = g_ring_tail;
        uint32_t rem = h - t;
        if (rem > LOG_RING_SIZE) {
            t = h - LOG_RING_SIZE;
            rem = LOG_RING_SIZE;
        }
        while (rem > 0u) {
            uint32_t chunk = (rem > (uint32_t)sizeof(g_crash_ring_tail))
                           ? (uint32_t)sizeof(g_crash_ring_tail) : rem;
            for (uint32_t j = 0u; j < chunk; j++) {
                g_crash_ring_tail[j] = g_log_ring[(t + j) & LOG_RING_MASK];
            }
            append_direct_to_sd(g_log_path, g_crash_ring_tail, chunk,
                                &g_crash_fs_client, &g_crash_fs_cmd, "a");
            t += chunk;
            rem -= chunk;
        }
    }

    if (g_crash_fs_inited) {
        FSDelClient(&g_crash_fs_client, FS_ERROR_FLAG_ALL);
        g_crash_fs_inited = 0;
    }
}

void wiiu_platform_exit_wiiu(void) {
    if (wiiu_rumble_shutdown) {
        wiiu_rumble_shutdown();
    }
    wiiu_log("[procui] exit_wiiu (hbl=%d relaunched=%u procui=%d/%d)\n",
             g_from_hbl ? 1 : 0,
             (unsigned)__atomic_load_n(&g_hbl_relaunched, __ATOMIC_ACQUIRE),
             g_procui_inited ? 1 : 0,
             g_procui_shutdown ? 1 : 0);
    if (g_from_hbl && __atomic_load_n(&g_hbl_relaunched, __ATOMIC_ACQUIRE) == 0u) {
        __atomic_store_n(&g_hbl_relaunched, 1u, __ATOMIC_RELEASE);
        SYSRelaunchTitle(0, NULL);
    }
    if (g_procui_inited && !g_procui_shutdown) {
        g_procui_shutdown = true;
        ProcUIShutdown();
    }
    _Exit(0);
}

void wiiu_platform_shutdown(void) {
    if (!g_platform_inited) return;
    // On Wii U, NEVER touch g_mem1_exp / MEM_BASE_HEAP_MEM1 after foreground loss,
    // NEVER call blocking OSJoinThread(&g_ctimer_thread), NEVER call FSShutdown(),
    // and NEVER call ProcUIShutdown() here (wiiu_platform_exit_wiiu() calls it strictly ONCE, LAST).
    wiiu_platform_flush_log_for_exit(250000000ull);
    g_platform_inited = false;
}

WiiuProcState wiiu_platform_proc_poll(void) {
    if (!g_procui_inited || g_procui_shutdown) {
        return WIIU_PROC_EXITING;
    }
    ProcUIStatus st = ProcUIProcessMessages(TRUE);
    switch (st) {
    case PROCUI_STATUS_IN_FOREGROUND:
        if (__atomic_exchange_n(&s_fg_acquire_pending, 0u, __ATOMIC_ACQ_REL) != 0u) {
            if (gx2_device_acquire_foreground_wait) {
                gx2_device_acquire_foreground_wait();
            }
        }
        return WIIU_PROC_FOREGROUND;
    case PROCUI_STATUS_RELEASE_FOREGROUND:
        // Drain & park Core 0 AcnhGx2Owner and release MEM1/FG BEFORE ProcUIDrawDoneRelease()
        // while Core 0 is still live and unpaused (eliminates 1500ms timeout & MEM1 UAF!).
        perform_fg_release_once("status=RELEASE_FOREGROUND");
        wiiu_log("[procui] status=RELEASE_FOREGROUND -> ProcUIDrawDoneRelease\n");
        ProcUIDrawDoneRelease();
        return WIIU_PROC_BACKGROUND;
    case PROCUI_STATUS_IN_BACKGROUND:
        return WIIU_PROC_BACKGROUND;
    case PROCUI_STATUS_EXITING:
    default:
        wiiu_log("[procui] status=EXITING (st=%d)\n", (int)st);
        __atomic_store_n(&g_proc_exiting, 1u, __ATOMIC_RELEASE);
        return WIIU_PROC_EXITING;
    }
}

bool wiiu_platform_proc_running(void) {
    // Non-mutating check: NEVER invokes ProcUIProcessMessages or ProcUIShutdown!
    return __atomic_load_n(&g_proc_exiting, __ATOMIC_ACQUIRE) == 0u;
}

// rA == 0 lwarx/stwcx. atomic increment on PPC32 (ZERO BAD_LWARX on Cemu 2.6 / Espresso).
static inline uint32_t wiiu_atomic_inc32_relaxed(volatile uint32_t *ptr) {
    uint32_t old, tmp;
    uint32_t inc = 1u;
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
}

void wiiu_log(const char *fmt, ...) {
    if (!fmt) return;
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    int mn = vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    if (mn <= 0) return;
    record_last_fatal_msg(msg);

    // Prepend uptime + Espresso Core ID for real-hardware profiling (skip pure "\n" continuations)
    char buf[560];
    size_t len = 0;
    if (!(mn == 1 && msg[0] == '\n') && g_boot_time_ns != 0) {
        uint64_t now = wiiu_time_ns();
        uint64_t up_ms = (now > g_boot_time_ns) ? ((now - g_boot_time_ns) / 1000000ull) : 0ull;
        int pn = snprintf(buf, sizeof(buf), "[+%llu.%02llus C%d] %s",
                          (unsigned long long)(up_ms / 1000ull),
                          (unsigned long long)((up_ms % 1000ull) / 10ull),
                          (int)OSGetCoreId(), msg);
        len = (pn > 0 && (size_t)pn < sizeof(buf)) ? (size_t)pn : sizeof(buf) - 1u;
    } else {
        len = (size_t)mn < sizeof(msg) ? (size_t)mn : sizeof(msg) - 1u;
        memcpy(buf, msg, len);
        buf[len] = '\0';
    }

    OSReport("%s", buf);

    if (!g_log_inited) return;
    // Non-blocking TryLock: Core 1 main thread NEVER stalls on SD I/O!
    if (!OSFastMutex_TryLock(&g_log_mtx)) {
        wiiu_atomic_inc32_relaxed(&g_ring_dropped);
        return;
    }
    uint32_t used = g_ring_head - g_ring_tail;
    if (LOG_RING_SIZE - used >= (uint32_t)len) {
        uint32_t h = g_ring_head;
        for (size_t i = 0; i < len; i++) {
            g_log_ring[(h + i) & LOG_RING_MASK] = buf[i];
        }
        g_ring_head = h + (uint32_t)len;
    } else {
        wiiu_atomic_inc32_relaxed(&g_ring_dropped);
    }
    OSFastMutex_Unlock(&g_log_mtx);
}

void wiiu_log_flush(void) {
    g_log_flush_req = 1;
}

void wiiu_log_flush_sync(void) {
    // If invoked directly on Core 0 AcnhLogWriter, drain synchronously on the owner client.
    if (g_log_inited && OSGetCurrentThread() == &g_log_thread) {
        drain_ring_to_sd(true);
        return;
    }
    __asm__ __volatile__("lwsync" ::: "memory");
    uint32_t target = wiiu_atomic_inc32_relaxed(&g_log_flush_req_gen) + 1u;
    g_log_flush_req = 1;
    __asm__ __volatile__("lwsync" ::: "memory");

    // Wait up to 2000ms for Core 0 AcnhLogWriter to finish BOTH FSWriteFile and FSFlushFile
    // for all log bytes enqueued prior to this call.
    bool flushed = false;
    if (g_log_inited && !g_log_stop) {
        for (int i = 0; i < 80; i++) {
            __asm__ __volatile__("lwsync" ::: "memory");
            uint32_t done = g_log_flush_done_gen;
            if ((int32_t)(done - target) >= 0 && g_ring_head == g_ring_tail) {
                flushed = true;
                break;
            }
            OSSleepTicks(OSMillisecondsToTicks(25));
        }
    }
    // Timeout or Core-0 starvation fallback: synchronously flush any remaining ring bytes
    // via the dedicated g_crash_fs_client (FSOpenFile + FSWriteFile + FSFlushFile + FSCloseFile).
    if (!flushed && g_crash_fs_inited && g_sd_ready && !g_in_exception) {
        uint32_t h = g_ring_head;
        uint32_t t = g_ring_tail;
        uint32_t rem = h - t;
        if (rem > LOG_RING_SIZE) {
            t = h - LOG_RING_SIZE;
            rem = LOG_RING_SIZE;
        }
        while (rem > 0u) {
            uint32_t chunk = (rem > (uint32_t)sizeof(g_crash_ring_tail))
                           ? (uint32_t)sizeof(g_crash_ring_tail) : rem;
            for (uint32_t j = 0u; j < chunk; j++) {
                g_crash_ring_tail[j] = g_log_ring[(t + j) & LOG_RING_MASK];
            }
            append_direct_to_sd(g_log_path, g_crash_ring_tail, chunk,
                                &g_crash_fs_client, &g_crash_fs_cmd, "a");
            t += chunk;
            rem -= chunk;
        }
    }
}

void wiiu_log_get_stats(uint32_t *out_dropped, const char **out_path) {
    if (out_dropped) *out_dropped = g_ring_dropped;
    if (out_path)    *out_path    = g_log_path;
}

// Exact Wii U Espresso bus/4 timer frequency: 248,625,000 / 4 = 62,156,250 Hz.
//   10^9 / 62,156,250       = 16 + 176/1989 -> M_ns  = ceil((176 << 64) / 1989)  = 0x16a71016a71016a8ull
//   19,200,000 / 62,156,250 = 1024/3315     -> M_sw  = ceil((1024 << 64) / 3315) = 0x4f14004f14004f15ull
//   62,156,250 / 10^9       = 1989/32000    -> M_tks = ceil((1989 << 64) / 32000)= 0x0fe978d4fdf3b646ull
// Zero 64-bit divisions (__udivdi3/__umoddi3), overflow-free to >100 years, < 1 ns error.
#define WIIU_ESPRESSO_TIMER_FREQ 62156250u
#define WIIU_TICKS_TO_NS_FRAC    0x16a71016a71016a8ull
#define WIIU_TICKS_TO_SW_MUL     0x4f14004f14004f15ull
#define WIIU_NS_TO_TICKS_MUL     0x0fe978d4fdf3b646ull

static inline uint64_t wiiu_umulh64(uint64_t a, uint64_t b) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static uint32_t g_timer_freq_cache = 0u;
static int64_t  g_tb_to_systime_delta = 0;
static volatile uint32_t g_tb_calibrated = 0u;

static inline uint32_t wiiu_get_timer_freq(void) {
    uint32_t f = g_timer_freq_cache;
    if (__builtin_expect(f == 0u, 0)) {
        f = (uint32_t)OSTimerClockSpeed;
        if (f == 0u) f = WIIU_ESPRESSO_TIMER_FREQ;
        g_timer_freq_cache = f;
    }
    return f;
}

static inline uint64_t ppc_read_tb(void) {
    uint32_t hi, lo, hi2;
    do {
        __asm__ volatile("mftbu %0" : "=r"(hi));
        __asm__ volatile("mftb  %0" : "=r"(lo));
        __asm__ volatile("mftbu %0" : "=r"(hi2));
    } while (__builtin_expect(hi != hi2, 0));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static void init_tb_calibration(void) {
    if (g_tb_calibrated) return;
    (void)wiiu_get_timer_freq();
    uint64_t tb0  = ppc_read_tb();
    int64_t  sys0 = (int64_t)OSGetSystemTime();
    uint64_t tb1  = ppc_read_tb();
    for (int i = 0; i < 1024 && tb1 == tb0; i++) {
        tb1 = ppc_read_tb();
    }
    if (tb0 != 0ull && tb1 > tb0) {
        int64_t  sys1 = (int64_t)OSGetSystemTime();
        uint64_t tb2  = ppc_read_tb();
        if (tb2 >= tb1) {
            uint64_t tb_mid = tb1 + ((tb2 - tb1) >> 1);
            int64_t  delta  = sys1 - (int64_t)tb_mid;
            int64_t  drift  = sys0 - ((int64_t)tb0 + delta);
            if (drift < 0) drift = -drift;
            // Require lockstep agreement (< 10 ms) and positive adjusted tick count
            if (drift < 621562ll && (int64_t)tb2 + delta > 0) {
                g_tb_to_systime_delta = delta;
                __asm__ __volatile__("lwsync" ::: "memory");
                g_tb_calibrated = 1u;
            }
        }
    }
}

int64_t wiiu_get_tb_to_systime_delta(void) {
    return g_tb_calibrated ? g_tb_to_systime_delta : 0;
}

static inline uint64_t wiiu_read_systime_ticks(void) {
    if (__builtin_expect(g_tb_calibrated != 0u, 1)) {
        int64_t t = (int64_t)ppc_read_tb() + g_tb_to_systime_delta;
        if (__builtin_expect(t >= 0, 1)) return (uint64_t)t;
        g_tb_calibrated = 0u;
    }
    return (uint64_t)OSGetSystemTime();
}

static inline uint64_t wiiu_ns_to_ticks(uint64_t ns, uint32_t freq) {
    if (__builtin_expect(freq == WIIU_ESPRESSO_TIMER_FREQ, 1)) {
        return wiiu_umulh64(ns, WIIU_NS_TO_TICKS_MUL);
    }
    uint64_t f64 = (uint64_t)freq;
    return (ns / 1000000000ull) * f64 + ((ns % 1000000000ull) * f64) / 1000000000ull;
}

__attribute__((noinline))
static uint64_t wiiu_time_ns_slow(void) {
    uint64_t ticks = wiiu_read_systime_ticks();
    uint32_t freq  = wiiu_get_timer_freq();
    if (freq == WIIU_ESPRESSO_TIMER_FREQ) {
        return (ticks << 4) + wiiu_umulh64(ticks, WIIU_TICKS_TO_NS_FRAC);
    }
    uint64_t f64 = (uint64_t)freq;
    uint64_t sec = ticks / f64;
    uint64_t rem = ticks % f64;
    return sec * 1000000000ull + (rem * 1000000000ull) / f64;
}

uint64_t wiiu_time_ns(void) {
    if (__builtin_expect(g_tb_calibrated != 0u && g_timer_freq_cache == WIIU_ESPRESSO_TIMER_FREQ, 1)) {
        int64_t st = (int64_t)ppc_read_tb() + g_tb_to_systime_delta;
        if (__builtin_expect(st >= 0, 1)) {
            uint64_t ticks = (uint64_t)st;
            return (ticks << 4) + wiiu_umulh64(ticks, WIIU_TICKS_TO_NS_FRAC);
        }
        // Cemu TBR can jump backwards on RPL load -> disable mftb fast-path and self-heal to OSGetSystemTime()
        g_tb_calibrated = 0u;
    }
    return wiiu_time_ns_slow();
}

__attribute__((noinline))
static uint64_t wiiu_switch_ticks_slow(void) {
    uint64_t ticks = wiiu_read_systime_ticks();
    uint32_t freq  = wiiu_get_timer_freq();
    if (freq == WIIU_ESPRESSO_TIMER_FREQ) {
        return wiiu_umulh64(ticks, WIIU_TICKS_TO_SW_MUL);
    }
    uint64_t f64 = (uint64_t)freq;
    uint64_t sec = ticks / f64;
    uint64_t rem = ticks % f64;
    return sec * 19200000ull + (rem * 19200000ull) / f64;
}

uint64_t wiiu_switch_ticks(void) {
    if (__builtin_expect(g_tb_calibrated != 0u && g_timer_freq_cache == WIIU_ESPRESSO_TIMER_FREQ, 1)) {
        int64_t st = (int64_t)ppc_read_tb() + g_tb_to_systime_delta;
        if (__builtin_expect(st >= 0, 1)) {
            return wiiu_umulh64((uint64_t)st, WIIU_TICKS_TO_SW_MUL);
        }
        g_tb_calibrated = 0u;
    }
    return wiiu_switch_ticks_slow();
}

void wiiu_sleep_ns(uint64_t ns) {
    if (ns == 0) {
        OSYieldThread();
        return;
    }
    uint64_t ticks = wiiu_ns_to_ticks(ns, wiiu_get_timer_freq());
    if (ticks == 0) ticks = 1;
    OSSleepTicks((OSTime)ticks);
}

// 500 ms TTL cache for wiiu_mem2_free_bytes() (32-bit tear-free on PPC32; bypassed during
// early boot before first frame and invalidated on large >=16 MiB MEM2 allocations).
static volatile uint32_t g_mem2_free_cache_val   = 0u;
static volatile uint32_t g_mem2_free_cache_t20   = 0u;
static volatile uint32_t g_mem2_free_cache_valid = 0u;

static void *wiiu_mem2_movie_alloc_post_movie_only(size_t size, size_t align);
static bool  wiiu_mem2_movie_try_free(void *ptr);
static void *wiiu_mem2_alloc_emergency_reclaim(size_t size, size_t align);

void *wiiu_mem2_alloc(size_t size, size_t align) {
    if (size == 0) size = 4;
    if (align < 4) align = 4;
    if (__builtin_expect(size >= (16u << 20), 0)) {
        g_mem2_free_cache_valid = 0u;
    }
    void *p = MEMAllocFromDefaultHeapEx((uint32_t)size, (int32_t)align);
    if (__builtin_expect(p == NULL, 0)) {
        // Run emergency reclaim against default heap FIRST so permanent generic allocations
        // (including wiiu_thread_create() stacks) NEVER pin the pre-movie >=18 MiB H264DEC slab.
        p = wiiu_mem2_alloc_emergency_reclaim(size, align);
    }
    if (__builtin_expect(p == NULL && g_mem2_movie_base != NULL &&
                         g_mem2_movie_state == MEM2_MOVIE_NORMAL &&
                         __atomic_load_n(&g_mem2_movie_size, __ATOMIC_RELAXED) > 0u &&
                         (__atomic_load_n(&g_mem2_movie_size, __ATOMIC_RELAXED) < (18u << 20) ||
                          __atomic_load_n(&g_mem2_movie_reserved_for_h264, __ATOMIC_ACQUIRE) == 0u), 0)) {
        p = wiiu_mem2_movie_alloc_post_movie_only(size, align);
    }
    return p;
}

void wiiu_mem2_free(void *ptr) {
    if (!ptr) return;
    if (wiiu_mem2_rt_owns(ptr)) {
        wiiu_mem2_rt_free(ptr);
        return;
    }
    if (wiiu_mem2_cmdbuf_owns(ptr)) {
        wiiu_mem2_cmdbuf_free(ptr);
        return;
    }
    if (wiiu_mem2_movie_try_free(ptr)) {
        return;
    }
    MEMFreeToDefaultHeap(ptr);
}

typedef struct SbrkSpanCtx {
    uintptr_t cur_brk;
    uintptr_t span_end;
} SbrkSpanCtx;

static void find_sbrk_span_cb(void *block, MEMHeapHandle heap, void *context) {
    (void)heap;
    SbrkSpanCtx *ctx = (SbrkSpanCtx *)context;
    if (!ctx || !block) return;
    uint32_t sz = MEMGetSizeForMBlockExpHeap(block);
    uintptr_t s = (uintptr_t)block;
    uintptr_t e = s + (uintptr_t)sz;
    if (ctx->cur_brk >= s && ctx->cur_brk <= e) {
        ctx->span_end = e;
    }
}

void wiiu_mem2_free_breakdown(size_t *sbrk_tail, size_t *fordblks, size_t *exp_free_out) {
    // Under WUT 1.9.1, __preinit_user/__init_wut_sbrk_heap reserves 100% of
    // MEM_BASE_HEAP_MEM2 in one contiguous sbrk block and redirects
    // MEMAllocFromDefaultHeapEx/MEMFreeToDefaultHeap to newlib memalign/free.
    // Free MEM2 = uncommitted sbrk tail + newlib mallinfo().fordblks + ExpHeap free.
    mem2_breakdown_lock();

    size_t exp_free = 0;
    MEMHeapHandle mem2 = MEMGetBaseHeapHandle(MEM_BASE_HEAP_MEM2);
    if (mem2) {
        if (mem2->tag == MEM_EXPANDED_HEAP_TAG) {
            uint32_t total = MEMGetTotalFreeSizeForExpHeap(mem2);
            if (total == 0) total = MEMGetAllocatableSizeForExpHeapEx(mem2, 4);
            exp_free = (size_t)total;
        } else if (mem2->tag == MEM_FRAME_HEAP_TAG) {
            exp_free = (size_t)MEMGetAllocatableSizeForFrmHeapEx(mem2, 4);
        }
    }

    uintptr_t cur_brk = (uintptr_t)sbrk(0);
    size_t sbrk_uncommitted = 0;
    if (cur_brk != 0 && cur_brk != (uintptr_t)-1) {
        uintptr_t span_end = 0;
        if (mem2 && mem2->tag == MEM_EXPANDED_HEAP_TAG) {
            SbrkSpanCtx ctx = { cur_brk, 0 };
            MEMVisitAllocatedForExpHeap(mem2, find_sbrk_span_cb, &ctx);
            span_end = ctx.span_end;
            if (span_end == 0 && mem2->dataEnd &&
                cur_brk >= (uintptr_t)mem2->dataStart && cur_brk <= (uintptr_t)mem2->dataEnd) {
                span_end = (uintptr_t)mem2->dataEnd;
            }
        }
        if (span_end == 0) {
            uint32_t mem2_addr = 0, mem2_size = 0;
            if (OSGetMemBound(OS_MEM2, &mem2_addr, &mem2_size) == 0 && mem2_size != 0) {
                uintptr_t b_start = (uintptr_t)mem2_addr;
                uintptr_t b_end   = b_start + (uintptr_t)mem2_size;
                if (cur_brk >= b_start && cur_brk <= b_end) {
                    span_end = b_end;
                }
            }
        }
        if (span_end > cur_brk) {
            sbrk_uncommitted = (size_t)(span_end - cur_brk);
        }
    }

    struct mallinfo mi = mallinfo();
    size_t malloc_free = (size_t)mi.fordblks;
    mem2_breakdown_unlock();

    if (sbrk_tail)    *sbrk_tail    = sbrk_uncommitted;
    if (fordblks)     *fordblks     = malloc_free;
    if (exp_free_out) *exp_free_out = exp_free;
}

static size_t mem2_movie_free_bytes_if_normal(void) {
    if (!g_mem2_movie_base) return 0u;
    mem2_movie_lock();
    size_t free_b = (g_mem2_movie_state == MEM2_MOVIE_NORMAL && g_mem2_movie_exp != NULL)
                  ? (size_t)MEMGetTotalFreeSizeForExpHeap(g_mem2_movie_exp) : 0u;
    mem2_movie_unlock();
    return free_b;
}

size_t wiiu_mem2_free_bytes_uncached(void) {
    size_t sbrk_tail = 0, fordblks = 0, exp_free = 0;
    wiiu_mem2_free_breakdown(&sbrk_tail, &fordblks, &exp_free);
    return sbrk_tail + fordblks + exp_free + mem2_movie_free_bytes_if_normal();
}

void wiiu_mem2_free_cache_invalidate(void) {
    __atomic_store_n(&g_mem2_free_cache_valid, 0u, __ATOMIC_RELEASE);
}

size_t wiiu_mem2_free_bytes(void) {
    // Bypass cache during early boot (before first rendered frame) so arena sizing and
    // boot diagnostics always observe exact live MEM2 free bytes.
    if (__builtin_expect(g_gpu_diag.frame_count == 0ull, 0)) {
        size_t v = wiiu_mem2_free_bytes_uncached();
        g_mem2_free_cache_val = (uint32_t)v;
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem2_free_cache_valid = 0u;
        return v;
    }
    // 1 << 20 ns = 1.048576 ms -> 96 units ~= 100 ms TTL with zero 64-bit divisions
    // (tightened from 500 ms so dense 5-star texture upload bursts trigger LRU eviction
    // before general MEM2 drains to 0 MiB).
    // Consumer-load order: read valid -> acquire(lwsync) -> read t20 -> acquire(lwsync) -> read val.
    uint32_t now_t20 = (uint32_t)(wiiu_time_ns() >> 20);
    if (__builtin_expect(g_mem2_free_cache_valid != 0u, 1)) {
        __asm__ __volatile__("lwsync" ::: "memory");
        uint32_t cached_t20 = g_mem2_free_cache_t20;
        uint32_t age = now_t20 - cached_t20;
        if (__builtin_expect(age < 96u, 1)) {
            __asm__ __volatile__("lwsync" ::: "memory");
            return (size_t)g_mem2_free_cache_val;
        }
    }
    // Producer-store order: write val -> release(lwsync) -> write t20 -> release(lwsync) -> write valid.
    size_t v = wiiu_mem2_free_bytes_uncached();
    g_mem2_free_cache_val = (uint32_t)v;
    __asm__ __volatile__("lwsync" ::: "memory");
    g_mem2_free_cache_t20 = now_t20;
    __asm__ __volatile__("lwsync" ::: "memory");
    g_mem2_free_cache_valid = 1u;
    return v;
}

uint32_t wiiu_platform_mem2_total_mb(void) {
    uint32_t m2_addr = 0, m2_sz = 0;
    (void)OSGetMemBound(OS_MEM2, &m2_addr, &m2_sz);
    return (m2_sz != 0u) ? (m2_sz >> 20) : 0u;
}

bool wiiu_mem2_rt_init(size_t bytes) {
    if (g_mem2_rt_exp) return true;
    if (bytes < (1u << 20)) return false;

    const size_t min_general_reserve = 24u * 1024u * 1024u;
    size_t avail = wiiu_mem2_free_bytes_uncached();
    if (avail <= min_general_reserve) {
        wiiu_log("[mem2-rt] skipped init: general MEM2 free=%zu MiB <= 24 MiB reserve\n",
                 avail >> 20);
        return false;
    }
    size_t max_safe = avail - min_general_reserve;

    size_t candidates[5] = {
        bytes,
        22u * 1024u * 1024u,
        20u * 1024u * 1024u,
        18u * 1024u * 1024u,
        16u * 1024u * 1024u,
    };
    for (size_t i = 0; i < 5; i++) {
        size_t sz = candidates[i];
        if (i > 0 && sz >= candidates[i - 1]) continue;
        if (sz > bytes || sz > max_safe) continue;
        void *base = wiiu_mem2_alloc(sz, 4096u);
        if (!base) continue;
        MEMHeapHandle exp = MEMCreateExpHeapEx(base, (uint32_t)sz, MEM_HEAP_FLAG_USE_LOCK);
        if (!exp) {
            MEMFreeToDefaultHeap(base);
            continue;
        }
        MEMSetAllocModeForExpHeap(exp, MEM_EXP_HEAP_MODE_FIRST_FREE);
        g_mem2_rt_base = base;
        g_mem2_rt_size = sz;
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem2_rt_exp = exp;
        g_mem2_free_cache_valid = 0u;
        wiiu_log("[mem2-rt] init %u MiB base=%p (gen_mem2_free=%zu MiB)\n",
                 (unsigned)(sz >> 20), base, wiiu_mem2_free_bytes_uncached() >> 20);
        return true;
    }
    wiiu_log("[mem2-rt] init failed (req=%zu MiB, gen_mem2_free=%zu MiB)\n",
             bytes >> 20, avail >> 20);
    return false;
}

void *wiiu_mem2_rt_alloc(size_t size, size_t align) {
    if (!g_mem2_rt_exp) return NULL;
    if (size == 0) size = 4;
    if (align < 4) align = 4;
    // 2-zone head/tail segregation matching wiiu_mem1_alloc (>= 1536 KiB at head +align,
    // < 1536 KiB at tail -align) so medium 512-1320 KiB RTs never checker-fragment head space.
    int exp_align = (size < (1536u << 10)) ? -(int)align : (int)align;
    return MEMAllocFromExpHeapEx(g_mem2_rt_exp, (uint32_t)size, exp_align);
}

bool wiiu_mem2_rt_owns(const void *ptr) {
    if (!ptr || !g_mem2_rt_base || g_mem2_rt_size == 0u) return false;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t b = (uintptr_t)g_mem2_rt_base;
    return p >= b && (p - b) < g_mem2_rt_size;
}

void wiiu_mem2_rt_free(void *ptr) {
    if (g_mem2_rt_exp && wiiu_mem2_rt_owns(ptr)) {
        MEMFreeToExpHeap(g_mem2_rt_exp, ptr);
    }
}

size_t wiiu_mem2_rt_free_bytes(void) {
    return g_mem2_rt_exp ? (size_t)MEMGetTotalFreeSizeForExpHeap(g_mem2_rt_exp) : 0u;
}

size_t wiiu_mem2_rt_max_alloc_bytes(size_t align) {
    if (!g_mem2_rt_exp) return 0u;
    if (align < 4u) align = 4u;
    return (size_t)MEMGetAllocatableSizeForExpHeapEx(g_mem2_rt_exp, (int)align);
}

size_t wiiu_mem2_rt_total_bytes(void) {
    return g_mem2_rt_size;
}

bool wiiu_mem2_cmdbuf_init(size_t bytes) {
    if (g_mem2_cmdbuf_exp) return true;
    if (bytes < (256u << 10)) return false;

    const size_t min_general_reserve = 16u * 1024u * 1024u;
    size_t sbrk_tail = 0, fordblks = 0, exp_free = 0;
    wiiu_mem2_free_breakdown(&sbrk_tail, &fordblks, &exp_free);
    size_t avail = sbrk_tail + fordblks + exp_free;
    if (avail <= min_general_reserve) {
        wiiu_log("[mem2-cmdbuf] skipped init: general MEM2 free=%zu MiB <= 16 MiB reserve\n",
                 avail >> 20);
        return false;
    }
    size_t max_safe = avail - min_general_reserve;

    // Auto-upgrade 6 MiB cmdbuf_arena when general MEM2 is plentiful:
    // - avail >= 36 MiB (FG-freed MEM2): 8,192 KiB (8.0 MiB) -> soft_cap=6,272 KiB /
    //   urgent=6,784 KiB (1,408 KiB headroom) while preserving min_general_reserve = 16 MiB
    //   + cOpeningMovie general MEM2 margin.
    size_t target_bytes = bytes;
    if (bytes == 6u * 1024u * 1024u && avail >= (36u * 1024u * 1024u)) {
        target_bytes = 8192u * 1024u;
    }

    size_t candidates[8] = {
        target_bytes,
        8192u * 1024u,
        7680u * 1024u,
        bytes,
        (bytes * 3u) / 4u,
        bytes / 2u,
        4u * 1024u * 1024u,
        2u * 1024u * 1024u,
    };
    const size_t num_candidates = sizeof(candidates) / sizeof(candidates[0]);
    for (size_t i = 0; i < num_candidates; i++) {
        size_t sz = (candidates[i] + 4095u) & ~(size_t)4095u;
        if (sz < (256u << 10) || sz > target_bytes || sz > max_safe) continue;
        bool dup = false;
        for (size_t j = 0; j < i; j++) {
            size_t prev = (candidates[j] + 4095u) & ~(size_t)4095u;
            if (prev == sz) { dup = true; break; }
        }
        if (dup) continue;

        // Carve directly from default MEM2 heap (NEVER movie_slab).
        void *base = MEMAllocFromDefaultHeapEx((uint32_t)sz, 4096);
        if (!base) continue;
        MEMHeapHandle exp = MEMCreateExpHeapEx(base, (uint32_t)sz, 0);
        if (!exp) {
            MEMFreeToDefaultHeap(base);
            continue;
        }
        MEMSetAllocModeForExpHeap(exp, MEM_EXP_HEAP_MODE_FIRST_FREE);
        WiiuMutex *mtx = wiiu_mutex_create();
        if (!mtx) {
            MEMDestroyExpHeap(exp);
            MEMFreeToDefaultHeap(base);
            continue;
        }
        g_mem2_cmdbuf_mtx        = mtx;
        g_mem2_cmdbuf_base       = base;
        g_mem2_cmdbuf_size       = sz;
        g_mem2_cmdbuf_used_bytes = 0u;
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem2_cmdbuf_exp  = exp;
        g_mem2_free_cache_valid = 0u;
        wiiu_log("[mem2-cmdbuf] init %u KiB base=%p (gen_mem2_free=%zu MiB)\n",
                 (unsigned)(sz >> 10), base, wiiu_mem2_free_bytes_uncached() >> 20);
        return true;
    }
    wiiu_log("[mem2-cmdbuf] init failed (req=%zu KiB, gen_mem2_free=%zu MiB)\n",
             target_bytes >> 10, avail >> 20);
    return false;
}

void *wiiu_mem2_cmdbuf_alloc(size_t size, size_t align) {
    if (!g_mem2_cmdbuf_exp || !g_mem2_cmdbuf_mtx) return NULL;
    if (size == 0u) size = 4u;
    if (align < 4u) align = 4u;
    wiiu_mutex_lock(g_mem2_cmdbuf_mtx);
    void *p = MEMAllocFromExpHeapEx(g_mem2_cmdbuf_exp, (uint32_t)size, (int)align);
    if (p) {
        uint32_t msz = MEMGetSizeForMBlockExpHeap(p);
        uint32_t cur = g_mem2_cmdbuf_used_bytes;
        uint32_t nxt = cur + (msz ? msz : (uint32_t)size);
        g_mem2_cmdbuf_used_bytes = (nxt >= cur) ? nxt : 0xFFFFFFFFu;
    }
    wiiu_mutex_unlock(g_mem2_cmdbuf_mtx);
    return p;
}

bool wiiu_mem2_cmdbuf_owns(const void *ptr) {
    void  *base = g_mem2_cmdbuf_base;
    size_t sz   = g_mem2_cmdbuf_size;
    if (!ptr || !base || sz == 0u) return false;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t b = (uintptr_t)base;
    return p >= b && (p - b) < sz;
}

void wiiu_mem2_cmdbuf_free(void *ptr) {
    if (!ptr || !g_mem2_cmdbuf_exp || !g_mem2_cmdbuf_mtx || !wiiu_mem2_cmdbuf_owns(ptr)) return;
    wiiu_mutex_lock(g_mem2_cmdbuf_mtx);
    uint32_t msz = MEMGetSizeForMBlockExpHeap(ptr);
    MEMFreeToExpHeap(g_mem2_cmdbuf_exp, ptr);
    uint32_t cur = g_mem2_cmdbuf_used_bytes;
    g_mem2_cmdbuf_used_bytes = (cur >= msz) ? (cur - msz) : 0u;
    wiiu_mutex_unlock(g_mem2_cmdbuf_mtx);
}

size_t wiiu_mem2_cmdbuf_resize_in_place(void *ptr, size_t new_size) {
    if (!ptr || !g_mem2_cmdbuf_exp || !g_mem2_cmdbuf_mtx || !wiiu_mem2_cmdbuf_owns(ptr)) return 0u;
    if (new_size == 0u) new_size = 4u;
    if (new_size > (size_t)UINT32_MAX) return 0u;
    wiiu_mutex_lock(g_mem2_cmdbuf_mtx);
    uint32_t old_msz = MEMGetSizeForMBlockExpHeap(ptr);
    uint32_t actual  = MEMResizeForMBlockExpHeap(g_mem2_cmdbuf_exp, ptr, (uint32_t)new_size);
    if (actual > 0u) {
        uint32_t cur = g_mem2_cmdbuf_used_bytes;
        if (actual < old_msz) {
            uint32_t saved = old_msz - actual;
            g_mem2_cmdbuf_used_bytes = (cur >= saved) ? (cur - saved) : 0u;
        } else if (actual > old_msz) {
            uint32_t grow = actual - old_msz;
            uint32_t nxt  = cur + grow;
            g_mem2_cmdbuf_used_bytes = (nxt >= cur) ? nxt : 0xFFFFFFFFu;
        }
    }
    wiiu_mutex_unlock(g_mem2_cmdbuf_mtx);
    return (size_t)actual;
}

size_t wiiu_mem2_cmdbuf_free_bytes(void) {
    if (!g_mem2_cmdbuf_exp || !g_mem2_cmdbuf_mtx) return 0u;
    wiiu_mutex_lock(g_mem2_cmdbuf_mtx);
    size_t free_b = (size_t)MEMGetTotalFreeSizeForExpHeap(g_mem2_cmdbuf_exp);
    wiiu_mutex_unlock(g_mem2_cmdbuf_mtx);
    return free_b;
}

uint32_t wiiu_mem2_cmdbuf_used_bytes(void) {
    return g_mem2_cmdbuf_used_bytes;
}

size_t wiiu_mem2_cmdbuf_free_approx(void) {
    size_t   tot  = g_mem2_cmdbuf_size;
    uint32_t used = g_mem2_cmdbuf_used_bytes;
    return (tot > (size_t)used) ? (tot - (size_t)used) : 0u;
}

size_t wiiu_mem2_cmdbuf_total_bytes(void) {
    return g_mem2_cmdbuf_size;
}

static bool read_retail_test_cfg_bytes(char *out_buf, size_t out_cap, size_t *out_len) {
    if (!out_buf || out_cap < 2u || !out_len) return false;
    *out_len = 0u;

    // Try direct Cafe OS FSA first (works reliably on both Cemu and Aroma without stdio devoptab).
    FSClient client;
    FSCmdBlock cmd;
    memset(&client, 0, sizeof(client));
    memset(&cmd, 0, sizeof(cmd));
    if (FSAddClient(&client, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
        FSInitCmdBlock(&cmd);
        FSFileHandle fh = 0;
        if (FSOpenFile(&client, &cmd, "/vol/external01/acnh_mem.cfg", "r",
                       &fh, FS_ERROR_FLAG_ALL) == FS_STATUS_OK) {
            DCInvalidateRange(out_buf, (uint32_t)out_cap);
            FSStatus rd = FSReadFile(&client, &cmd, (uint8_t *)out_buf, 1u,
                                     (uint32_t)(out_cap - 1u), fh, 0u, FS_ERROR_FLAG_ALL);
            FSCloseFile(&client, &cmd, fh, FS_ERROR_FLAG_ALL);
            FSDelClient(&client, FS_ERROR_FLAG_ALL);
            if (rd >= 0) {
                size_t n = (size_t)rd;
                if (n >= out_cap) n = out_cap - 1u;
                out_buf[n] = '\0';
                *out_len = n;
                return true;
            }
            return false;
        }
        FSDelClient(&client, FS_ERROR_FLAG_ALL);
    }

    FILE *fp = fopen("/vol/external01/acnh_mem.cfg", "rb");
    if (!fp) return false;
    size_t n = fread(out_buf, 1u, out_cap - 1u, fp);
    fclose(fp);
    out_buf[n] = '\0';
    *out_len = n;
    return true;
}

static void parse_retail_test_cfg_buf(const char *buf, bool *out_policy,
                                      uint32_t *out_target_mb, bool *out_frag,
                                      bool *out_real_wiiu_policy) {
    const char *p = buf;
    while (p && *p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        const char *line = p;
        while (*p && *p != '\n' && *p != '\r') p++;
        size_t len = (size_t)(p - line);
        if (len == 0u || line[0] == '#' || line[0] == ';') continue;

        const char *eq = NULL;
        for (size_t i = 0; i < len; i++) {
            if (line[i] == '=') { eq = line + i; break; }
        }
        if (!eq) continue;

        size_t klen = (size_t)(eq - line);
        while (klen > 0u && (line[klen - 1u] == ' ' || line[klen - 1u] == '\t')) klen--;

        const char *val = eq + 1;
        size_t vlen = (size_t)((line + len) - val);
        while (vlen > 0u && (*val == ' ' || *val == '\t')) { val++; vlen--; }
        while (vlen > 0u && (val[vlen - 1u] == ' ' || val[vlen - 1u] == '\t')) vlen--;
        if (vlen == 0u) continue;

        unsigned long num = strtoul(val, NULL, 10);
        if (klen == 17u && strncmp(line, "retail_mem_policy", 17u) == 0) {
            *out_policy = (num != 0ul);
        } else if (klen == 16u && strncmp(line, "real_wiiu_policy", 16u) == 0) {
            if (out_real_wiiu_policy) *out_real_wiiu_policy = (num != 0ul);
        } else if (klen == 20u && strncmp(line, "mem2_target_total_mb", 20u) == 0) {
            *out_target_mb = (uint32_t)num;
        } else if (klen == 14u && strncmp(line, "mem2_frag_test", 14u) == 0) {
            *out_frag = (num != 0ul);
        }
#ifdef __WIIU__
        else if (klen > 0u && klen < 64u) {
            char kbuf[64], vbuf[64];
            size_t vcopy = (vlen < sizeof(vbuf) - 1u) ? vlen : (sizeof(vbuf) - 1u);
            memcpy(kbuf, line, klen);
            kbuf[klen] = '\0';
            memcpy(vbuf, val, vcopy);
            vbuf[vcopy] = '\0';
            (void)wiiu_twin_parse_cfg_line(kbuf, vbuf);
        }
#endif
    }
}

void wiiu_mem2_apply_retail_test_cfg(void) {
    if (g_retail_test_cfg_applied) return;
    g_retail_test_cfg_applied = true;

    static char __attribute__((aligned(64))) cfg_buf[1024];
    size_t cfg_len = 0u;
    if (!read_retail_test_cfg_bytes(cfg_buf, sizeof(cfg_buf), &cfg_len)) {
        return; // Absent config -> zero effect.
    }

    bool     want_policy           = false;
    uint32_t target_mb             = 0u;
    bool     want_frag_test        = false;
    bool     want_real_wiiu_policy = false;
    parse_retail_test_cfg_buf(cfg_buf, &want_policy, &target_mb, &want_frag_test, &want_real_wiiu_policy);

    if (want_policy) {
        // NEVER flip g_gx2_is_real_wiiu here: preserves Cemu MoltenVK/endianness ABI.
        if (&g_gx2_retail_mem_policy) {
            g_gx2_retail_mem_policy = true;
        }
        wiiu_log("[mem2/test] retail_mem_policy=1 enabled from /vol/external01/acnh_mem.cfg\n");
    }

    if (&g_hle_real_wiiu_policy) {
        // NEVER flip g_gx2_is_real_wiiu here: preserves Cemu MoltenVK/endianness ABI.
        g_hle_real_wiiu_policy = want_real_wiiu_policy;
    }
    if (want_real_wiiu_policy) {
        wiiu_log("[platform] real_wiiu_policy=%d\n", want_real_wiiu_policy ? 1 : 0);
    }

    if (target_mb > 0u) {
        size_t target_bytes = (size_t)target_mb << 20;
        size_t free_before  = wiiu_mem2_free_bytes_uncached();
        if (free_before > target_bytes) {
            size_t want_balloon = free_before - target_bytes;
            size_t pinned_total = 0u;
            size_t rem          = want_balloon;
            const size_t max_chunk = 64u << 20;
            while (rem >= (1u << 20) && g_test_balloon_count < MEM2_TEST_MAX_BALLOONS) {
                size_t chunk = (rem > max_chunk) ? max_chunk : (rem & ~((size_t)(1u << 20) - 1u));
                void *p = NULL;
                while (chunk >= (1u << 20)) {
                    p = MEMAllocFromDefaultHeapEx((uint32_t)chunk, 4096);
                    if (p) break;
                    chunk >>= 1;
                }
                if (!p) break;
                g_test_balloon_ptrs[g_test_balloon_count++] = p;
                pinned_total += chunk;
                rem = (rem > chunk) ? (rem - chunk) : 0u;
            }
            g_mem2_free_cache_valid = 0u;
            size_t free_after = wiiu_mem2_free_bytes_uncached();
            wiiu_log("[mem2/test] retail balloon pinned=%zu MiB (%u chunks) target=%u MiB (free: %zu MiB -> %zu MiB)\n",
                     pinned_total >> 20, (unsigned)g_test_balloon_count, (unsigned)target_mb,
                     free_before >> 20, free_after >> 20);
        } else {
            wiiu_log("[mem2/test] retail balloon skipped: free=%zu MiB <= target=%u MiB\n",
                     free_before >> 20, (unsigned)target_mb);
        }
    }

    if (want_frag_test) {
        g_mem2_frag_test_enabled = true;
        wiiu_log("[mem2/test] mem2_frag_test=1 armed\n");
    }
}

void wiiu_mem2_apply_frag_test_if_enabled(void) {
    if (!g_mem2_frag_test_enabled || g_mem2_frag_test_applied) return;
    g_mem2_frag_test_applied = true;

    void    *spacers[MEM2_TEST_MAX_FRAG_PINS];
    uint32_t n_spacers = 0u;
    const size_t spacer_sz = 32u << 10;
    const size_t pin_sz    = 4u  << 10;
    const size_t min_keep  = 12u << 20;

    for (uint32_t i = 0; i < MEM2_TEST_MAX_FRAG_PINS; i++) {
        if ((i & 15u) == 0u && wiiu_mem2_free_bytes_uncached() <= min_keep) {
            break;
        }
        void *sp = MEMAllocFromDefaultHeapEx((uint32_t)spacer_sz, 64);
        void *pn = MEMAllocFromDefaultHeapEx((uint32_t)pin_sz, 64);
        if (!sp || !pn) {
            if (sp) MEMFreeToDefaultHeap(sp);
            if (pn) MEMFreeToDefaultHeap(pn);
            break;
        }
        spacers[n_spacers++] = sp;
        g_test_frag_pins[g_test_frag_pin_count++] = pn;
    }
    for (uint32_t i = 0; i < n_spacers; i++) {
        MEMFreeToDefaultHeap(spacers[i]);
    }
    g_mem2_free_cache_valid = 0u;
    wiiu_log("[mem2/test] checkerboard frag applied: pinned=%u x 4 KiB (%u KiB), freed=%u x 32 KiB spacers (mem2_free=%zu MiB)\n",
             (unsigned)g_test_frag_pin_count, (unsigned)((g_test_frag_pin_count * pin_sz) >> 10),
             (unsigned)n_spacers, wiiu_mem2_free_bytes_uncached() >> 20);
}

typedef struct MovieSlabVisitCtx {
    uint32_t count;
    uint32_t total_bytes;
    void    *sample_ptrs[8];
    uint32_t sample_sizes[8];
} MovieSlabVisitCtx;

static void movie_slab_visit_cb(void *block, MEMHeapHandle heap, void *context) {
    (void)heap;
    MovieSlabVisitCtx *ctx = (MovieSlabVisitCtx *)context;
    if (!ctx || !block) return;
    uint32_t sz = MEMGetSizeForMBlockExpHeap(block);
    if (ctx->count < 8u) {
        ctx->sample_ptrs[ctx->count]  = block;
        ctx->sample_sizes[ctx->count] = sz;
    }
    ctx->count++;
    ctx->total_bytes += sz;
}

bool wiiu_mem2_movie_init(size_t bytes) {
    if (g_mem2_movie_base) return true;
    if (bytes < (1u << 20)) return false;
    if (__builtin_expect(!g_mem2_movie_mtx_inited, 0)) init_mem2_movie_mutex();

    const size_t min_general_reserve = 32u << 20;
    size_t avail = wiiu_mem2_free_bytes_uncached();
    if (avail <= min_general_reserve) {
        wiiu_log("[mem2-movie] skipped init: general MEM2 free=%zu MiB <= 32 MiB reserve\n",
                 avail >> 20);
        return false;
    }
    size_t max_safe = avail - min_general_reserve;

    size_t candidates[3] = {
        bytes,
        23u << 20,
        22u << 20,
    };
    for (size_t i = 0; i < 3; i++) {
        size_t sz = candidates[i];
        if (sz == 0u || sz > bytes || sz > max_safe) continue;
        bool dup = false;
        for (size_t j = 0; j < i; j++) {
            if (candidates[j] == sz) { dup = true; break; }
        }
        if (dup) continue;

        // Allocate avoiding 256 MiB UVD boundary straddle (retry holding up to 4 straddling blocks).
        void *held[4] = { NULL, NULL, NULL, NULL };
        int   n_held  = 0;
        void *base    = NULL;
        for (int attempt = 0; attempt < 5; attempt++) {
            void *p = MEMAllocFromDefaultHeapEx((uint32_t)sz, 4096);
            if (!p) break;
            uintptr_t lo = (uintptr_t)p;
            uintptr_t hi = lo + (uintptr_t)sz - 1u;
            if ((lo >> 28) == (hi >> 28)) {
                base = p;
                break;
            }
            if (n_held < 4) {
                held[n_held++] = p;
            } else {
                MEMFreeToDefaultHeap(p);
                break;
            }
        }
        for (int h = 0; h < n_held; h++) {
            MEMFreeToDefaultHeap(held[h]);
        }
        if (!base) continue;

        MEMHeapHandle exp = MEMCreateExpHeapEx(base, (uint32_t)sz, MEM_HEAP_FLAG_USE_LOCK);
        if (!exp) {
            MEMFreeToDefaultHeap(base);
            continue;
        }
        MEMSetAllocModeForExpHeap(exp, MEM_EXP_HEAP_MODE_FIRST_FREE);

        mem2_movie_lock();
        mem2_movie_set_geom_locked(base, sz);
        g_mem2_movie_live_allocs      = 0u;
        g_mem2_movie_dissolve_pending = false;
        g_mem2_movie_state            = MEM2_MOVIE_NORMAL;
        __atomic_store_n(&g_mem2_movie_reserved_for_h264, (sz >= (18u << 20)) ? 1u : 0u, __ATOMIC_RELEASE);
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem2_movie_exp              = exp;
        mem2_movie_unlock();

        g_mem2_free_cache_valid = 0u;
        wiiu_log("[mem2-movie] init %u KiB base=%p (uvd_seg=0x%x, gen_mem2_free=%zu MiB)\n",
                 (unsigned)(sz >> 10), base, (unsigned)((uintptr_t)base >> 28),
                 wiiu_mem2_free_bytes_uncached() >> 20);
        return true;
    }
    wiiu_log("[mem2-movie] init failed (req=%zu KiB, gen_mem2_free=%zu MiB)\n",
             bytes >> 10, avail >> 20);
    return false;
}

static void *wiiu_mem2_movie_alloc_only_dir(size_t size, size_t align, bool from_head) {
    if (!g_mem2_movie_base) return NULL;
    if (size == 0u) size = 4u;
    if (align < 4u) align = 4u;
    mem2_movie_lock();
    void *ptr = NULL;
    if (g_mem2_movie_state == MEM2_MOVIE_NORMAL && g_mem2_movie_exp != NULL) {
        int exp_align = from_head ? (int)align : -(int)align;
        ptr = MEMAllocFromExpHeapEx(g_mem2_movie_exp, (uint32_t)size, exp_align);
        if (ptr) {
            g_mem2_movie_live_allocs++;
        }
    }
    mem2_movie_unlock();
    return ptr;
}

static void *wiiu_mem2_movie_alloc_only(size_t size, size_t align) {
    // Non-RT evictable textures, LZ4/zstd scratch, VBOs, and shaders ALWAYS pack at TAIL (-align)
    // so they never puncture large RT allocations packing from HEAD (+align)!
    return wiiu_mem2_movie_alloc_only_dir(size, align, false);
}

static void *wiiu_mem2_movie_alloc_post_movie_only(size_t size, size_t align) {
    // Generic wiiu_mem2_alloc() fallback ONLY allowed after post-movie shrink (< 18 MiB)
    // OR once H264DEC is known not needed on this boot (existing-save cTitle/MainField).
    // Re-checked under mem2_movie_lock() so pre-movie H264DEC slab can never be pinned.
    if (!g_mem2_movie_base || g_mem2_movie_state != MEM2_MOVIE_NORMAL) return NULL;
    if (size == 0u) size = 4u;
    if (align < 4u) align = 4u;
    mem2_movie_lock();
    void *ptr = NULL;
    if (g_mem2_movie_base != NULL &&
        g_mem2_movie_state == MEM2_MOVIE_NORMAL &&
        g_mem2_movie_exp != NULL &&
        g_mem2_movie_size > 0u &&
        (g_mem2_movie_size < (18u << 20) ||
         __atomic_load_n(&g_mem2_movie_reserved_for_h264, __ATOMIC_ACQUIRE) == 0u)) {
        ptr = MEMAllocFromExpHeapEx(g_mem2_movie_exp, (uint32_t)size, -(int)align);
        if (ptr) {
            g_mem2_movie_live_allocs++;
        }
    }
    mem2_movie_unlock();
    return ptr;
}

void wiiu_mem2_movie_set_h264_reserved(bool reserved) {
    uint32_t v = reserved ? 1u : 0u;
    uint32_t prev = __atomic_exchange_n(&g_mem2_movie_reserved_for_h264, v, __ATOMIC_ACQ_REL);
    if (prev != v) {
        wiiu_log("[mem2-movie] h264_reserved=%u (slab=%zu KiB, free=%zu KiB)\n",
                 (unsigned)v,
                 wiiu_mem2_movie_total_bytes() >> 10,
                 wiiu_mem2_movie_free_bytes() >> 10);
    }
}

void *wiiu_mem2_movie_alloc_rt(size_t size, size_t align) {
    // Dedicated RT spill into movie_slab ONLY — never silently falls back to
    // general MEM2 dlmalloc (caller enforces general-MEM2 guard explicitly).
    // 2-zone head/tail segregation matching MEM1 and mem2-rt:
    // Large RTs (>= 1536 KiB, e.g. 2304K/3600K/4608K) allocate from HEAD (+align);
    // smaller RTs & small relocated gpu_owned textures allocate from TAIL (-align)
    // so 576K/1152K transient RTs never puncture contiguous 4608 KiB slots.
    return wiiu_mem2_movie_alloc_only_dir(size, align, size >= (1536u << 10));
}

void *wiiu_mem2_movie_alloc_strict(size_t size, size_t align) {
    // Optional cache tail allocs strictly inside movie_slab ONLY — NEVER falls back to
    // general MEM2 / newlib _sbrk_r when movie_slab is full or fragmented!
    return wiiu_mem2_movie_alloc_only(size, align);
}

void *wiiu_mem2_movie_alloc(size_t size, size_t align) {
    void *ptr = wiiu_mem2_movie_alloc_only(size, align);
    if (ptr) return ptr;
    // Invalidate free-bytes TTL cache whenever movie_slab misses into general MEM2.
    g_mem2_free_cache_valid = 0u;
    // Fallback to general MEM2 when slab is full, size > 24 MiB (e.g. 26.84 MiB archive),
    // or slab is DRAINING/LEASED during Opening Movie playback. wiiu_mem2_free() routes both.
    if (size == 0u) size = 4u;
    if (align < 4u) align = 4u;
    return MEMAllocFromDefaultHeapEx((uint32_t)size, (int32_t)align);
}

bool wiiu_mem2_movie_owns(const void *ptr) {
    if (!ptr) return false;
    void  *base = NULL;
    size_t sz   = 0u;
    for (;;) {
        uint32_t s1 = __atomic_load_n(&s_mem2_movie_geom_seq, __ATOMIC_ACQUIRE);
        if (__builtin_expect((s1 & 1u) != 0u, 0)) {
            OSYieldThread();
            continue;
        }
        base = __atomic_load_n(&g_mem2_movie_base, __ATOMIC_RELAXED);
        sz   = __atomic_load_n(&g_mem2_movie_size, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t s2 = __atomic_load_n(&s_mem2_movie_geom_seq, __ATOMIC_RELAXED);
        if (__builtin_expect(s1 == s2, 1)) {
            break;
        }
        OSYieldThread();
    }
    if (!base || sz == 0u) return false;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t b = (uintptr_t)base;
    return p >= b && (p - b) < sz;
}

bool wiiu_mem2_movie_is_draining(void) {
    return g_mem2_movie_base != NULL && g_mem2_movie_state != MEM2_MOVIE_NORMAL;
}

static void mem2_movie_try_dissolve(bool force_mark_pending, bool keep_post_movie_slab) {
    mem2_movie_lock();
    if (!g_mem2_movie_base) {
        if (force_mark_pending) g_mem2_movie_state = MEM2_MOVIE_DISABLED;
        mem2_movie_unlock();
        return;
    }
    if (force_mark_pending) {
        g_mem2_movie_dissolve_pending = true;
        if (g_mem2_movie_state == MEM2_MOVIE_NORMAL) {
            g_mem2_movie_state = MEM2_MOVIE_DRAINING;
        }
    }
    if (g_mem2_movie_live_allocs != 0u) {
        mem2_movie_unlock();
        return;
    }
    if (g_mem2_movie_exp != NULL) {
        MovieSlabVisitCtx visited;
        memset(&visited, 0, sizeof visited);
        MEMVisitAllocatedForExpHeap(g_mem2_movie_exp, movie_slab_visit_cb, &visited);
        if (visited.count != 0u) {
            g_mem2_movie_live_allocs = visited.count;
            mem2_movie_unlock();
            return;
        }
        MEMDestroyExpHeap(g_mem2_movie_exp);
        g_mem2_movie_exp = NULL;
    } else if (g_mem2_movie_state == MEM2_MOVIE_LEASED) {
        DCInvalidateRange(g_mem2_movie_base, (uint32_t)g_mem2_movie_size);
    }
    size_t sz   = g_mem2_movie_size;
    void  *base = g_mem2_movie_base;
    mem2_movie_set_geom_locked(NULL, 0u);
    g_mem2_movie_live_allocs      = 0u;
    g_mem2_movie_dissolve_pending = false;
    __asm__ __volatile__("lwsync" ::: "memory");
    g_mem2_movie_state            = MEM2_MOVIE_DISABLED;
    mem2_movie_unlock();

    MEMFreeToDefaultHeap(base);
    (void)malloc_trim(0);

    if (keep_post_movie_slab && sz >= (18u << 20)) {
        // Post-movie Island anti-fragmentation shield: return +8 MiB contiguous to general
        // dlmalloc (for calloc/shaders/cmdbuf/KThread) while re-carving a fresh 16 MiB
        // First-Fit 2-zone coalescing MEMExpHeap (paired with movie_free < 4 MiB LRU eviction and
        // <=256 KiB BC mem2_rt fallback) so neither dlmalloc nor textures can ever starve!
        size_t want = 16u << 20;
        void *pbase = MEMAllocFromDefaultHeapEx((uint32_t)want, 4096);
        if (!pbase) {
            want = 12u << 20;
            pbase = MEMAllocFromDefaultHeapEx((uint32_t)want, 4096);
        }
        if (pbase) {
            MEMHeapHandle pexp = MEMCreateExpHeapEx(pbase, (uint32_t)want, MEM_HEAP_FLAG_USE_LOCK);
            if (pexp) {
                MEMSetAllocModeForExpHeap(pexp, MEM_EXP_HEAP_MODE_FIRST_FREE);
                mem2_movie_lock();
                mem2_movie_set_geom_locked(pbase, want);
                g_mem2_movie_live_allocs      = 0u;
                g_mem2_movie_dissolve_pending = false;
                g_mem2_movie_state            = MEM2_MOVIE_NORMAL;
                __asm__ __volatile__("lwsync" ::: "memory");
                g_mem2_movie_exp              = pexp;
                mem2_movie_unlock();
                g_mem2_free_cache_valid = 0u;
                size_t sb = 0u, fb = 0u, ef = 0u;
                wiiu_mem2_free_breakdown(&sb, &fb, &ef);
                wiiu_log("[mem2-movie] shrunk %u KiB -> %u KiB post-movie coalescing slab base=%p (gen_free=%zu MiB, total_mem2_free=%zu MiB)\n",
                         (unsigned)(sz >> 10), (unsigned)(want >> 10), pbase,
                         (sb + fb + ef) >> 20, wiiu_mem2_free_bytes_uncached() >> 20);
                return;
            }
            MEMFreeToDefaultHeap(pbase);
        }
    }

    g_mem2_free_cache_valid = 0u;
    {
        size_t sb = 0u, fb = 0u, ef = 0u;
        wiiu_mem2_free_breakdown(&sb, &fb, &ef);
        wiiu_log("[mem2-movie] dissolved %zu KiB slab back to default heap (gen_free=%zu MiB, total_mem2_free=%zu MiB)\n",
                 sz >> 10, (sb + fb + ef) >> 20, wiiu_mem2_free_bytes_uncached() >> 20);
    }
}

static void mem2_movie_restore_normal_if_draining(const char *tag) {
    mem2_movie_lock();
    if (g_mem2_movie_base != NULL &&
        g_mem2_movie_exp != NULL &&
        g_mem2_movie_state == MEM2_MOVIE_DRAINING) {
        uint32_t live = g_mem2_movie_live_allocs;
        size_t   sz   = g_mem2_movie_size;
        g_mem2_movie_dissolve_pending = false;
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem2_movie_state = MEM2_MOVIE_NORMAL;
        mem2_movie_unlock();
        g_mem2_free_cache_valid = 0u;
        wiiu_log("[mem2-movie] %s: live=%u blocked dissolve (%u KiB); restored MEM2_MOVIE_NORMAL\n",
                 tag, (unsigned)live, (unsigned)(sz >> 10));
        return;
    }
    mem2_movie_unlock();
}

static bool wiiu_mem2_movie_try_free(void *ptr) {
    if (!ptr || !wiiu_mem2_movie_owns(ptr)) return false;
    bool should_dissolve = false;
    uint32_t freed_sz = 0u;
    mem2_movie_lock();
    bool owned = (g_mem2_movie_exp != NULL &&
                  g_mem2_movie_state != MEM2_MOVIE_LEASED &&
                  g_mem2_movie_base != NULL &&
                  (uintptr_t)ptr >= (uintptr_t)g_mem2_movie_base &&
                  ((uintptr_t)ptr - (uintptr_t)g_mem2_movie_base) < g_mem2_movie_size);
    if (owned) {
        freed_sz = MEMGetSizeForMBlockExpHeap(ptr);
        MEMFreeToExpHeap(g_mem2_movie_exp, ptr);
        if (g_mem2_movie_live_allocs > 0u) {
            g_mem2_movie_live_allocs--;
        }
        if (g_mem2_movie_live_allocs == 0u && g_mem2_movie_dissolve_pending) {
            should_dissolve = true;
        }
    }
    mem2_movie_unlock();
    if (!owned) {
        return false;
    }
    if (freed_sz >= (256u << 10)) {
        wiiu_mem2_free_cache_invalidate();
    }
    if (should_dissolve) {
        mem2_movie_try_dissolve(false, true);
    }
    return true;
}

void wiiu_mem2_movie_free(void *ptr) {
    (void)wiiu_mem2_movie_try_free(ptr);
}

size_t wiiu_mem2_movie_free_bytes(void) {
    if (!g_mem2_movie_base) return 0u;
    mem2_movie_lock();
    size_t free_b = (g_mem2_movie_exp != NULL && g_mem2_movie_state != MEM2_MOVIE_LEASED)
                  ? (size_t)MEMGetTotalFreeSizeForExpHeap(g_mem2_movie_exp) : 0u;
    mem2_movie_unlock();
    return free_b;
}

size_t wiiu_mem2_movie_max_alloc_bytes(size_t align) {
    if (!g_mem2_movie_base) return 0u;
    if (align < 4u) align = 4u;
    mem2_movie_lock();
    size_t max_b = (g_mem2_movie_exp != NULL && g_mem2_movie_state == MEM2_MOVIE_NORMAL)
                 ? (size_t)MEMGetAllocatableSizeForExpHeapEx(g_mem2_movie_exp, (int)align) : 0u;
    mem2_movie_unlock();
    return max_b;
}

size_t wiiu_mem2_movie_total_bytes(void) {
    return g_mem2_movie_size;
}

uint32_t wiiu_mem2_movie_live_allocs(void) {
    if (!g_mem2_movie_base) return 0u;
    mem2_movie_lock();
    uint32_t live = g_mem2_movie_live_allocs;
    mem2_movie_unlock();
    return live;
}

void *wiiu_mem2_movie_acquire_slab(size_t min_bytes, size_t *out_size) {
    if (out_size) *out_size = 0u;
    if (__builtin_expect(!g_mem2_movie_mtx_inited, 0)) init_mem2_movie_mutex();
    // If a post-movie 16 MiB coalescing slab is active but a subsequent movie requests >16 MiB,
    // dissolve it cleanly back to unified default MEM2 first so the fallback slab can succeed.
    if (g_mem2_movie_base && g_mem2_movie_size < min_bytes &&
        g_mem2_movie_state == MEM2_MOVIE_DRAINING && g_mem2_movie_live_allocs == 0u) {
        mem2_movie_try_dissolve(true, false);
    }
    if (!g_mem2_movie_base) {
        // Post-dissolution fallback (e.g. if a second movie plays after Opening Movie):
        // allocate a temporary 4 KiB-aligned UVD-unsegmented block from unified default MEM2.
        if (min_bytes == 0u) return NULL;
        mem2_movie_lock();
        bool busy = (g_mem2_movie_fallback_slab != NULL);
        mem2_movie_unlock();
        if (busy) return NULL;

        size_t want_size = (min_bytes + 4095u) & ~(size_t)4095u;
        void *held[4] = { NULL, NULL, NULL, NULL };
        int   n_held  = 0;
        void *fb      = NULL;
        for (int attempt = 0; attempt < 5; attempt++) {
            void *p = MEMAllocFromDefaultHeapEx((uint32_t)want_size, 4096);
            if (!p) break;
            uintptr_t lo = (uintptr_t)p;
            uintptr_t hi = lo + (uintptr_t)want_size - 1u;
            if ((lo >> 28) == (hi >> 28)) {
                fb = p;
                break;
            }
            if (n_held < 4) {
                held[n_held++] = p;
            } else {
                MEMFreeToDefaultHeap(p);
                break;
            }
        }
        for (int h = 0; h < n_held; h++) {
            MEMFreeToDefaultHeap(held[h]);
        }
        if (!fb) return NULL;

        mem2_movie_lock();
        if (g_mem2_movie_fallback_slab != NULL) {
            mem2_movie_unlock();
            MEMFreeToDefaultHeap(fb);
            return NULL;
        }
        g_mem2_movie_fallback_slab = fb;
        g_mem2_movie_fallback_size = want_size;
        mem2_movie_unlock();

        DCFlushRange(fb, (uint32_t)want_size);
        g_mem2_free_cache_valid = 0u;
        if (out_size) *out_size = want_size;
        wiiu_log("[mem2-movie] acquired fallback slab %p (%zu KiB)\n", fb, want_size >> 10);
        return fb;
    }
    mem2_movie_lock();
    if (!g_mem2_movie_base ||
        g_mem2_movie_state != MEM2_MOVIE_DRAINING ||
        g_mem2_movie_exp == NULL ||
        g_mem2_movie_size < min_bytes ||
        g_mem2_movie_live_allocs != 0u) {
        mem2_movie_unlock();
        return NULL;
    }
    MovieSlabVisitCtx visited;
    memset(&visited, 0, sizeof visited);
    MEMVisitAllocatedForExpHeap(g_mem2_movie_exp, movie_slab_visit_cb, &visited);
    if (visited.count != 0u) {
        mem2_movie_unlock();
        wiiu_log("[mem2-movie] acquire_slab refused: visited=%u (%u KiB) live_allocs=0\n",
                 (unsigned)visited.count, (unsigned)(visited.total_bytes >> 10));
        return NULL;
    }
    MEMDestroyExpHeap(g_mem2_movie_exp);
    g_mem2_movie_exp   = NULL;
    g_mem2_movie_state = MEM2_MOVIE_LEASED;
    void  *base = g_mem2_movie_base;
    size_t sz   = g_mem2_movie_size;
    mem2_movie_unlock();

    DCFlushRange(base, (uint32_t)sz);
    g_mem2_free_cache_valid = 0u;
    if (out_size) *out_size = sz;
    wiiu_log("[mem2-movie] acquired slab %p (%u KiB)\n", base, (unsigned)(sz >> 10));
    return base;
}

void wiiu_mem2_movie_release_slab(void *slab) {
    // Release any post-dissolution fallback slab cleanly back to default heap.
    mem2_movie_lock();
    if (g_mem2_movie_fallback_slab != NULL &&
        (slab == NULL || slab == g_mem2_movie_fallback_slab)) {
        void  *fb    = g_mem2_movie_fallback_slab;
        size_t fb_sz = g_mem2_movie_fallback_size;
        g_mem2_movie_fallback_slab = NULL;
        g_mem2_movie_fallback_size = 0u;
        mem2_movie_unlock();
        DCInvalidateRange(fb, (uint32_t)fb_sz);
        MEMFreeToDefaultHeap(fb);
        (void)malloc_trim(0);
        g_mem2_free_cache_valid = 0u;
        wiiu_log("[mem2-movie] released fallback slab %p (%zu KiB)\n", fb, fb_sz >> 10);
        return;
    }
    if (!g_mem2_movie_base || (slab != NULL && slab != g_mem2_movie_base)) {
        mem2_movie_unlock();
        return;
    }
    if (g_mem2_movie_state == MEM2_MOVIE_LEASED || g_mem2_movie_state == MEM2_MOVIE_DRAINING) {
        // Dissolve leased 24 MiB slab and immediately replace with permanent 16 MiB post-movie
        // First-Fit 2-zone coalescing slab (returning ~8 MiB to MEMDefaultHeap).
        mem2_movie_unlock();
        mem2_movie_try_dissolve(true, true);
        // Never leave the slab permanently stranded in MEM2_MOVIE_DRAINING if live > 0.
        mem2_movie_restore_normal_if_draining("release_slab");
        return;
    }
    mem2_movie_unlock();
}

void *wiiu_mem1_alloc(size_t size, size_t align) {
    if (__builtin_expect(__atomic_load_n(&g_mem1_allow_alloc, __ATOMIC_ACQUIRE) == 0u, 0)) {
        return NULL;
    }
    if (size == 0) size = 4;
    if (align < 4) align = 4;
    // 2-zone MEM1 placement: head (+align) for >= 1536 KiB large primary RTs,
    // tail (-align) for < 1536 KiB Tier-2 half-res RTs.
    int exp_align = (size < (1536u << 10)) ? -(int)align : (int)align;
    mem1_lock();
    void *p = (g_mem1_exp && __atomic_load_n(&g_mem1_allow_alloc, __ATOMIC_ACQUIRE) != 0u)
            ? MEMAllocFromExpHeapEx(g_mem1_exp, (uint32_t)size, exp_align) : NULL;
    mem1_unlock();
    return p;
}

void wiiu_mem1_free(void *ptr) {
    if (!ptr) return;
    mem1_lock();
    if (g_mem1_exp) MEMFreeToExpHeap(g_mem1_exp, ptr);
    mem1_unlock();
}

size_t wiiu_mem1_free_bytes(void) {
    if (__builtin_expect(__atomic_load_n(&g_in_foreground, __ATOMIC_ACQUIRE) == 0u, 0)) {
        return 0;
    }
    mem1_lock();
    size_t fb = g_mem1_exp ? (size_t)MEMGetTotalFreeSizeForExpHeap(g_mem1_exp) : 0;
    mem1_unlock();
    return fb;
}

size_t wiiu_mem1_max_alloc_bytes(size_t align) {
    if (__builtin_expect(__atomic_load_n(&g_in_foreground, __ATOMIC_ACQUIRE) == 0u, 0)) {
        return 0;
    }
    if (align < 4u) align = 4u;
    mem1_lock();
    size_t mb = g_mem1_exp ? (size_t)MEMGetAllocatableSizeForExpHeapEx(g_mem1_exp, (int)align) : 0;
    mem1_unlock();
    return mb;
}

static void *wiiu_fg_alloc_dir(size_t size, size_t align, bool from_head) {
    if (__builtin_expect(__atomic_load_n(&g_fg_allow_alloc, __ATOMIC_ACQUIRE) == 0u, 0)) {
        return NULL;
    }
    if (size == 0u) size = 4u;
    if (align < 4u) align = 4u;
    if (align > 0x40000000u) return NULL;
    int exp_align = from_head ? (int)align : -(int)align;
    fg_lock();
    void *p = (g_fg_exp && __atomic_load_n(&g_fg_allow_alloc, __ATOMIC_ACQUIRE) != 0u)
            ? MEMAllocFromExpHeapEx(g_fg_exp, (uint32_t)size, exp_align) : NULL;
    fg_unlock();
    return p;
}

void *wiiu_fg_alloc(size_t size, size_t align) {
    // Head (+align): >= 256 KiB large textures
    return wiiu_fg_alloc_dir(size, align, true);
}

void *wiiu_fg_alloc_tail(size_t size, size_t align) {
    // Tail (-align): < 256 KiB VBOs / small textures (2-zone anti-fragmentation packing)
    return wiiu_fg_alloc_dir(size, align, false);
}

void wiiu_fg_free_epoch(void *ptr, uint32_t alloc_epoch) {
    if (!ptr) return;
    if (alloc_epoch != wiiu_fg_epoch()) return;
    if (!wiiu_fg_owns(ptr)) return;
    fg_lock();
    uintptr_t p = (uintptr_t)ptr;
    if (g_fg_exp &&
        alloc_epoch == __atomic_load_n(&g_fg_epoch, __ATOMIC_ACQUIRE) &&
        p >= g_fg_base && p < g_fg_end) {
        MEMFreeToExpHeap(g_fg_exp, ptr);
    }
    fg_unlock();
}

size_t wiiu_fg_free_bytes(void) {
    if (__builtin_expect(__atomic_load_n(&g_fg_allow_alloc, __ATOMIC_ACQUIRE) == 0u, 0)) {
        return 0u;
    }
    fg_lock();
    size_t fb = (g_fg_exp && __atomic_load_n(&g_fg_allow_alloc, __ATOMIC_ACQUIRE) != 0u)
              ? (size_t)MEMGetTotalFreeSizeForExpHeap(g_fg_exp) : 0u;
    fg_unlock();
    return fb;
}

size_t wiiu_fg_total_bytes(void) {
    return __atomic_load_n(&g_fg_total_bytes, __ATOMIC_ACQUIRE);
}

void wiiu_dcache_flush(const void *ptr, size_t size) {
    if (ptr && size) DCFlushRange((void *)(uintptr_t)ptr, (uint32_t)size);
}

void wiiu_dcache_invalidate(void *ptr, size_t size) {
    if (ptr && size) DCInvalidateRange(ptr, (uint32_t)size);
}

// ---- Fast Mutex (OSFastMutex: zero global scheduler spinlock in Cafe OS)
void wiiu_fast_mutex_init(WiiuFastMutex *m, const char *name) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
    OSFastMutex_Init((OSFastMutex *)m->opaque, name ? name : "acnh_fm");
}

void wiiu_fast_mutex_lock(WiiuFastMutex *m) {
    if (m) OSFastMutex_Lock((OSFastMutex *)m->opaque);
}

bool wiiu_fast_mutex_trylock(WiiuFastMutex *m) {
    return m ? (OSFastMutex_TryLock((OSFastMutex *)m->opaque) != FALSE) : false;
}

void wiiu_fast_mutex_unlock(WiiuFastMutex *m) {
    if (m) OSFastMutex_Unlock((OSFastMutex *)m->opaque);
}

// ---- Synchronization primitives (OSMutex + OSCondition: scheduler-lock atomic across cores)
// Using OSMutex/OSCondition instead of OSFastMutex/OSFastCondition eliminates cross-core
// lost-wakeup races on Cemu 2.6 while providing full priority inheritance on real Wii U!
struct WiiuMutex {
    OSMutex m;
};

struct WiiuCond {
    OSCondition cv;
};

static void cond_timer_detach_mutex(OSMutex *mtx);
static void cond_timer_detach_cond(OSCondition *cv);

WiiuMutex *wiiu_mutex_create(void) {
    WiiuMutex *m = (WiiuMutex *)wiiu_mem2_alloc(sizeof(WiiuMutex), 16);
    if (!m) return NULL;
    memset(m, 0, sizeof(*m));
    OSInitMutex(&m->m);
    return m;
}

void wiiu_mutex_destroy(WiiuMutex *m) {
    if (!m) return;
    cond_timer_detach_mutex(&m->m);
    wiiu_mem2_free(m);
}

void wiiu_mutex_lock(WiiuMutex *m) {
    if (m) OSLockMutex(&m->m);
}

bool wiiu_mutex_trylock(WiiuMutex *m) {
    return m ? (OSTryLockMutex(&m->m) != FALSE) : false;
}

void wiiu_mutex_unlock(WiiuMutex *m) {
    if (m) OSUnlockMutex(&m->m);
}

WiiuCond *wiiu_cond_create(void) {
    WiiuCond *cv = (WiiuCond *)wiiu_mem2_alloc(sizeof(WiiuCond), 16);
    if (!cv) return NULL;
    memset(cv, 0, sizeof(*cv));
    OSInitCond(&cv->cv);
    return cv;
}

void wiiu_cond_destroy(WiiuCond *cv) {
    if (!cv) return;
    cond_timer_detach_cond(&cv->cv);
    wiiu_mem2_free(cv);
}

void wiiu_cond_wait(WiiuCond *cv, WiiuMutex *m) {
    if (cv && m) OSWaitCond(&cv->cv, &m->m);
}

// Lock-safe, OSAlarm-free Core-0 timer thread for wiiu_cond_timedwait_ns().
// Avoids Cafe OS Alarm Thread IRQ-context signal races & protects OSCondition with its OSMutex.
#define COND_TIMER_SLOTS 128u
typedef struct CondTimerSlot {
    OSCondition * volatile cv;
    OSMutex     * volatile mtx;
    volatile uint64_t      deadline_ns;
    volatile uint32_t      gen;
    volatile int           fired;
    volatile int           active;
} CondTimerSlot;

static CondTimerSlot g_ctimer_slots[COND_TIMER_SLOTS];
// Isolate g_ctimer_mtx on its own 32B-aligned cache lines (64 B = 2x 32B PPC750CL lines)
// completely separate from g_ctimer_ev to prevent cross-core false sharing.
// Safe to use OSFastMutex: never paired with OSCondition (eliminates scheduler spinlock!).
static union __attribute__((aligned(32))) {
    OSFastMutex m;
    uint8_t pad[64];
} g_ctimer_mtx_line;
_Static_assert(sizeof(OSFastMutex) <= sizeof(g_ctimer_mtx_line), "OSFastMutex exceeds 64-byte line pad");
#define g_ctimer_mtx (g_ctimer_mtx_line.m)

static OSEvent __attribute__((aligned(32))) g_ctimer_ev;
static OSThread      g_ctimer_thread;
static uint8_t __attribute__((aligned(16))) g_ctimer_stack[16384];
static volatile uint64_t __attribute__((aligned(32))) g_ctimer_next_wake_ns = ~0ull;
static uint32_t      g_ctimer_high_water = 0u;
static volatile int  g_ctimer_stop = 0;
static volatile int  g_ctimer_inited = 0;

static void cond_timer_shrink_high_water_locked(void) {
    while (g_ctimer_high_water > 0u && !g_ctimer_slots[g_ctimer_high_water - 1u].active) {
        g_ctimer_high_water--;
    }
}

static void cond_timer_detach_mutex(OSMutex *mtx) {
    if (!mtx || !g_ctimer_inited) return;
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
    if (!cv || !g_ctimer_inited) return;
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

static int cond_timer_main(int argc, const char **argv) {
    (void)argc;
    (void)argv;
    const uint64_t min_sleep_ns = 1000000ull; // 1 ms floor when busy/deferred
    uint32_t freq = (uint32_t)OSTimerClockSpeed;
    if (!freq) freq = WIIU_ESPRESSO_TIMER_FREQ;

    while (!g_ctimer_stop) {
        uint64_t now = wiiu_time_ns();
        uint64_t earliest_ns = ~0ull;
        bool any_deferred = false;

        // Hold g_ctimer_mtx across all active/deadline_ns reads (prevents 64-bit torn reads on PPC32)
        // and across non-blocking OSTryLockMutex + OSSignalCond (eliminates UAF vs destroy).
        OSFastMutex_Lock(&g_ctimer_mtx);
        uint32_t hi = g_ctimer_high_water;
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
        uint64_t sleep_ns = 0ull;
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

        if (g_ctimer_stop) break;
        if (sleep_forever) {
            // Zero active timers: infinite sleep with ZERO idle Core-0 wakeups!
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
    if (g_ctimer_inited) return;
    memset(g_ctimer_slots, 0, sizeof(g_ctimer_slots));
    OSFastMutex_Init(&g_ctimer_mtx, "acnh_ctmr");
    OSInitEvent(&g_ctimer_ev, FALSE, OS_EVENT_MODE_AUTO);
    g_ctimer_next_wake_ns = ~0ull;
    g_ctimer_high_water = 0u;
    g_ctimer_stop = 0;
    g_ctimer_inited = 1;
    // Prio 13 on CPU0: below AcnhGx2Owner (10) and Audio/Vsync (11-12), above AcnhMain (14) and workers (17-23).
    if (OSCreateThread(&g_ctimer_thread, cond_timer_main, 0, NULL,
                       g_ctimer_stack + sizeof(g_ctimer_stack), sizeof(g_ctimer_stack),
                       13, OS_THREAD_ATTRIB_AFFINITY_CPU0)) {
        OSSetThreadName(&g_ctimer_thread, "AcnhCondTimer");
        OSResumeThread(&g_ctimer_thread);
    }
}

bool wiiu_cond_timedwait_ns(WiiuCond *cv, WiiuMutex *m, uint64_t timeout_ns) {
    if (!cv || !m) return false;
    if (timeout_ns == 0) return false;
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
        OSSleepTicks((OSTime)OSMillisecondsToTicks(2));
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
    }
    OSFastMutex_Unlock(&g_ctimer_mtx);
    return signaled;
}

void wiiu_cond_signal(WiiuCond *cv) {
    if (cv) OSSignalCond(&cv->cv);
}

void wiiu_cond_broadcast(WiiuCond *cv) {
    // OSSignalCond wakes all waiters on the OSCondition queue in Cafe OS.
    if (cv) OSSignalCond(&cv->cv);
}

// ---- Native Cafe OS threads
struct WiiuThread {
    OSThread     thread;
    void        *stack;
    size_t       stack_size;
    WiiuThreadFn fn;
    void        *arg;
    char         name[32];
};

// Recycled thread-stack & WiiuThread descriptor pool (general MEM2 only; never caches
// movie_slab pointers so H264DEC slab dissolution is never blocked). Eliminates dlmalloc
// fragmentation OOM when ACNH spawns/destroys 150+ worker threads across scene changes.
#define THR_STACK_POOL_48K_CAP 8u
#define THR_STACK_POOL_64K_CAP 4u
#define THR_OBJ_POOL_CAP       12u
static OSFastMutex      g_thr_stack_pool_mtx;
static volatile int     g_thr_stack_pool_mtx_inited = 0;
static void            *g_thr_stack_48k[THR_STACK_POOL_48K_CAP];
static uint32_t         g_thr_stack_48k_cnt = 0u;
static void            *g_thr_stack_64k[THR_STACK_POOL_64K_CAP];
static uint32_t         g_thr_stack_64k_cnt = 0u;
static WiiuThread      *g_thr_obj_pool[THR_OBJ_POOL_CAP];
static uint32_t         g_thr_obj_pool_cnt  = 0u;

static void init_thr_stack_pool_mutex(void) {
    if (!g_thr_stack_pool_mtx_inited) {
        OSFastMutex_Init(&g_thr_stack_pool_mtx, "acnh_tsp");
        __asm__ __volatile__("lwsync" ::: "memory");
        g_thr_stack_pool_mtx_inited = 1;
    }
}

static void *thr_stack_pool_pop(size_t stack_size) {
    if (stack_size != 49152u && stack_size != 65536u) return NULL;
    if (__builtin_expect(!g_thr_stack_pool_mtx_inited, 0)) init_thr_stack_pool_mutex();
    void *p = NULL;
    OSFastMutex_Lock(&g_thr_stack_pool_mtx);
    if (stack_size == 49152u && g_thr_stack_48k_cnt > 0u) {
        p = g_thr_stack_48k[--g_thr_stack_48k_cnt];
    } else if (stack_size == 65536u && g_thr_stack_64k_cnt > 0u) {
        p = g_thr_stack_64k[--g_thr_stack_64k_cnt];
    }
    OSFastMutex_Unlock(&g_thr_stack_pool_mtx);
    return p;
}

static bool thr_stack_pool_push(void *stack, size_t stack_size) {
    if (!stack || (stack_size != 49152u && stack_size != 65536u)) return false;
    if (wiiu_mem2_movie_owns(stack)) return false; // Never hold movie_slab blocks in pool!
    if (__builtin_expect(!g_thr_stack_pool_mtx_inited, 0)) init_thr_stack_pool_mutex();
    bool pushed = false;
    OSFastMutex_Lock(&g_thr_stack_pool_mtx);
    if (stack_size == 49152u && g_thr_stack_48k_cnt < THR_STACK_POOL_48K_CAP) {
        g_thr_stack_48k[g_thr_stack_48k_cnt++] = stack;
        pushed = true;
    } else if (stack_size == 65536u && g_thr_stack_64k_cnt < THR_STACK_POOL_64K_CAP) {
        g_thr_stack_64k[g_thr_stack_64k_cnt++] = stack;
        pushed = true;
    }
    OSFastMutex_Unlock(&g_thr_stack_pool_mtx);
    return pushed;
}

static WiiuThread *thr_obj_pool_pop(void) {
    if (__builtin_expect(!g_thr_stack_pool_mtx_inited, 0)) init_thr_stack_pool_mutex();
    WiiuThread *t = NULL;
    OSFastMutex_Lock(&g_thr_stack_pool_mtx);
    if (g_thr_obj_pool_cnt > 0u) {
        t = g_thr_obj_pool[--g_thr_obj_pool_cnt];
    }
    OSFastMutex_Unlock(&g_thr_stack_pool_mtx);
    return t;
}

static bool thr_obj_pool_push(WiiuThread *t) {
    if (!t || wiiu_mem2_movie_owns(t)) return false;
    if (__builtin_expect(!g_thr_stack_pool_mtx_inited, 0)) init_thr_stack_pool_mutex();
    bool pushed = false;
    OSFastMutex_Lock(&g_thr_stack_pool_mtx);
    if (g_thr_obj_pool_cnt < THR_OBJ_POOL_CAP) {
        g_thr_obj_pool[g_thr_obj_pool_cnt++] = t;
        pushed = true;
    }
    OSFastMutex_Unlock(&g_thr_stack_pool_mtx);
    return pushed;
}

static int wiiu_thread_trampoline(int argc, const char **argv) {
    (void)argc;
    WiiuThread *t = (WiiuThread *)(void *)argv;
    if (t && t->fn) t->fn(t->arg);
    return 0;
}

WiiuThread *wiiu_thread_create(const char *name, WiiuThreadFn fn, void *arg,
                               size_t stack_size, int priority, int core_affinity) {
    if (!fn) return NULL;
    if (stack_size < 16384u) stack_size = 16384u;
    stack_size = (stack_size + 15u) & ~15u;

    WiiuThread *t = thr_obj_pool_pop();
    if (!t) t = (WiiuThread *)wiiu_mem2_alloc(sizeof(WiiuThread), 16);
    if (!t) return NULL;
    memset(t, 0, sizeof(*t));
    t->stack = thr_stack_pool_pop(stack_size);
    if (!t->stack) t->stack = wiiu_mem2_alloc(stack_size, 16);
    if (!t->stack) {
        if (!thr_obj_pool_push(t)) wiiu_mem2_free(t);
        return NULL;
    }
    t->stack_size = stack_size;
    t->fn = fn;
    t->arg = arg;
    snprintf(t->name, sizeof(t->name), "%s", name ? name : "acnh_thr");

    // Keep ACNHSaveC2 at prio 22: below audio (8/9), vsync (12), AcnhMsC2 (13),
    // Gx2ComputeAux (18), and render SMP, while never starved by prio 24..26 guest workers.
    if (name && strcmp(name, "ACNHSaveC2") == 0 && priority > 22) {
        priority = 22;
    }

    if (priority < 1) priority = 1;
    if (priority > 30) priority = 30;

    OSThreadAttributes attrib;
    switch (core_affinity) {
    case WIIU_CORE_AUX:  attrib = OS_THREAD_ATTRIB_AFFINITY_CPU0; break;
    case WIIU_CORE_MAIN: attrib = OS_THREAD_ATTRIB_AFFINITY_CPU1; break;
    case WIIU_CORE_IO:   attrib = OS_THREAD_ATTRIB_AFFINITY_CPU2; break;
    default:             attrib = OS_THREAD_ATTRIB_AFFINITY_ANY;  break;
    }

    if (!OSCreateThread(&t->thread, wiiu_thread_trampoline, 0, (char *)t,
                        (uint8_t *)t->stack + stack_size, (uint32_t)stack_size,
                        priority, attrib)) {
        if (!thr_stack_pool_push(t->stack, t->stack_size)) wiiu_mem2_free(t->stack);
        if (!thr_obj_pool_push(t)) wiiu_mem2_free(t);
        return NULL;
    }
    OSSetThreadName(&t->thread, t->name);
    if (strcmp(t->name, "AcnhGx2Owner") == 0) {
        g_gx2_owner_os_thread = &t->thread;
        __asm__ __volatile__("lwsync" ::: "memory");
    }
    OSResumeThread(&t->thread);
    return t;
}

bool wiiu_thread_set_affinity_mask(WiiuThread *t, uint32_t switch_core_mask) {
    if (!t) return false;
    uint32_t attr = 0;
    if (switch_core_mask & 1u) attr |= OS_THREAD_ATTRIB_AFFINITY_CPU1; // Switch Core 0 -> Wii U Core 1 (Main, 2 MiB L2)
    if (switch_core_mask & 2u) attr |= OS_THREAD_ATTRIB_AFFINITY_CPU0; // Switch Core 1 -> Wii U Core 0 (Aux)
    if (switch_core_mask & 4u) attr |= OS_THREAD_ATTRIB_AFFINITY_CPU2; // Switch Core 2 -> Wii U Core 2 (IO/Audio)
    if (!attr) attr = OS_THREAD_ATTRIB_AFFINITY_ANY;
    return OSSetThreadAffinity(&t->thread, attr) != FALSE;
}

void wiiu_thread_set_priority(WiiuThread *t, int priority) {
    if (!t) return;
    if (priority < 1) priority = 1;
    if (priority > 30) priority = 30;
    OSSetThreadPriority(&t->thread, priority);
}

void wiiu_thread_join(WiiuThread *t) {
    if (!t) return;
    OSJoinThread(&t->thread, NULL);
    if (&t->thread == g_gx2_owner_os_thread) {
        g_gx2_owner_os_thread = NULL;
        __asm__ __volatile__("lwsync" ::: "memory");
    }
    void *st = t->stack;
    size_t st_sz = t->stack_size;
    t->stack = NULL;
    t->stack_size = 0u;
    if (!thr_stack_pool_push(st, st_sz)) {
        wiiu_mem2_free(st);
    }
    if (!thr_obj_pool_push(t)) {
        wiiu_mem2_free(t);
    }
}

void wiiu_thread_yield(void) {
    OSYieldThread();
}

int wiiu_current_core(void) {
    return (int)OSGetCoreId();
}

#else  // =====================================================================
// POSIX / macOS host fallback implementation
// ============================================================================

static pthread_mutex_t g_host_log_mtx    = PTHREAD_MUTEX_INITIALIZER;
static volatile bool   g_host_running    = true;
static volatile bool   g_host_foreground = true;
static volatile uint32_t g_host_mem1_epoch = 1u;

bool wiiu_platform_init(void) {
    g_host_running    = true;
    g_host_foreground = true;
    setvbuf(stderr, NULL, _IOLBF, 0);
    wiiu_log("[platform] POSIX host backend initialized\n");
    return true;
}

void wiiu_platform_shutdown(void) {
    g_host_running = false;
    fflush(stderr);
}

WiiuProcState wiiu_platform_proc_poll(void) {
    if (!g_host_running) return WIIU_PROC_EXITING;
    return g_host_foreground ? WIIU_PROC_FOREGROUND : WIIU_PROC_BACKGROUND;
}

bool wiiu_platform_proc_running(void) {
    return g_host_running;
}

bool wiiu_platform_in_foreground(void) {
    return g_host_foreground;
}

void wiiu_platform_set_foreground(bool fg) {
    g_host_foreground = fg;
}

void wiiu_platform_register_fg_cbs(void (*release_cb)(void), void (*acquire_cb)(void)) {
    (void)release_cb;
    (void)acquire_cb;
}

void wiiu_platform_register_save_flush_cb(void (*save_flush_cb)(uint64_t timeout_ns)) {
    (void)save_flush_cb;
}

void wiiu_mem1_release_foreground(void) {
    __atomic_add_fetch(&g_host_mem1_epoch, 1u, __ATOMIC_RELEASE);
}

bool wiiu_mem1_reinit(void) {
    return true;
}

uint32_t wiiu_mem1_epoch(void) {
    return __atomic_load_n(&g_host_mem1_epoch, __ATOMIC_ACQUIRE);
}

void wiiu_platform_disarm_exception_handlers(void) {
}

void wiiu_platform_flush_log_for_exit(uint64_t timeout_ns) {
    (void)timeout_ns;
    fflush(stderr);
}

void wiiu_platform_exit_wiiu(void) {
    fflush(stderr);
    _Exit(0);
}

void wiiu_log(const char *fmt, ...) {
    if (!fmt) return;
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    record_last_fatal_msg(buf);
    pthread_mutex_lock(&g_host_log_mtx);
    fputs(buf, stderr);
    pthread_mutex_unlock(&g_host_log_mtx);
}

void wiiu_log_flush(void) {
    fflush(stderr);
}

void wiiu_log_flush_sync(void) {
    fflush(stderr);
}

void wiiu_log_get_stats(uint32_t *out_dropped, const char **out_path) {
    if (out_dropped) *out_dropped = 0u;
    if (out_path)    *out_path    = "stderr";
}

uint64_t wiiu_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

uint64_t wiiu_switch_ticks(void) {
    uint64_t ns = wiiu_time_ns();
    uint64_t sec = ns / 1000000000ull;
    uint64_t rem = ns % 1000000000ull;
    return sec * 19200000ull + (rem * 19200000ull) / 1000000000ull;
}

int64_t wiiu_get_tb_to_systime_delta(void) {
    return 0;
}

void wiiu_sleep_ns(uint64_t ns) {
    if (ns == 0) {
        sched_yield();
        return;
    }
    struct timespec ts;
    ts.tv_sec = (time_t)(ns / 1000000000ull);
    ts.tv_nsec = (long)(ns % 1000000000ull);
    nanosleep(&ts, NULL);
}

static void *wiiu_mem2_alloc_emergency_reclaim(size_t size, size_t align);

void *wiiu_mem2_alloc(size_t size, size_t align) {
    if (size == 0) size = 16;
    if (align < sizeof(void *)) align = sizeof(void *);
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) {
        p = wiiu_mem2_alloc_emergency_reclaim(size, align);
    }
    return p;
}

void wiiu_mem2_free(void *ptr) {
    if (!ptr) return;
    if (wiiu_mem2_cmdbuf_owns(ptr)) {
        wiiu_mem2_cmdbuf_free(ptr);
        return;
    }
    free(ptr);
}

size_t wiiu_mem2_free_bytes(void) {
    return 1024u * 1024u * 1024u;  // 1 GiB synthetic host budget
}

size_t wiiu_mem2_free_bytes_uncached(void) {
    return wiiu_mem2_free_bytes();
}

void wiiu_mem2_free_cache_invalidate(void) {
}

void wiiu_mem2_free_breakdown(size_t *sbrk_tail, size_t *fordblks, size_t *exp_free) {
    if (sbrk_tail) *sbrk_tail = 1024u * 1024u * 1024u;
    if (fordblks)  *fordblks  = 0u;
    if (exp_free)  *exp_free  = 0u;
}

uint32_t wiiu_platform_mem2_total_mb(void) {
    return 1024u;
}

bool wiiu_mem2_rt_init(size_t bytes) {
    (void)bytes;
    return false;
}

void *wiiu_mem2_rt_alloc(size_t size, size_t align) {
    (void)size;
    (void)align;
    return NULL;
}

void wiiu_mem2_rt_free(void *ptr) {
    (void)ptr;
}

bool wiiu_mem2_rt_owns(const void *ptr) {
    (void)ptr;
    return false;
}

size_t wiiu_mem2_rt_free_bytes(void) {
    return 0u;
}

size_t wiiu_mem2_rt_max_alloc_bytes(size_t align) {
    (void)align;
    return 0u;
}

size_t wiiu_mem2_rt_total_bytes(void) {
    return 0u;
}

typedef struct HostCmdBufAlloc {
    void  *ptr;
    size_t size;
} HostCmdBufAlloc;

static pthread_mutex_t  g_host_cmdbuf_mtx   = PTHREAD_MUTEX_INITIALIZER;
static HostCmdBufAlloc *g_host_cmdbuf_slots = NULL;
static size_t           g_host_cmdbuf_cap   = 0u;
static size_t           g_host_cmdbuf_total = 0u;
static size_t           g_host_cmdbuf_used  = 0u;
static bool             g_host_cmdbuf_ready = false;
volatile uint32_t       g_mem2_cmdbuf_used_bytes = 0u;

bool wiiu_mem2_cmdbuf_init(size_t bytes) {
    if (bytes == 0u) return false;
    pthread_mutex_lock(&g_host_cmdbuf_mtx);
    if (!g_host_cmdbuf_ready) {
        g_host_cmdbuf_total = bytes;
        g_host_cmdbuf_used  = 0u;
        __atomic_store_n(&g_mem2_cmdbuf_used_bytes, 0u, __ATOMIC_RELAXED);
        g_host_cmdbuf_ready = true;
    }
    pthread_mutex_unlock(&g_host_cmdbuf_mtx);
    return true;
}

void *wiiu_mem2_cmdbuf_alloc(size_t size, size_t align) {
    if (size == 0u) size = 16u;
    if (align < sizeof(void *)) align = sizeof(void *);
    if ((align & (align - 1u)) != 0u) {
        size_t pow2 = sizeof(void *);
        while (pow2 < align) pow2 <<= 1;
        align = pow2;
    }
    pthread_mutex_lock(&g_host_cmdbuf_mtx);
    if (!g_host_cmdbuf_ready || size > g_host_cmdbuf_total - g_host_cmdbuf_used) {
        pthread_mutex_unlock(&g_host_cmdbuf_mtx);
        return NULL;
    }
    size_t slot = g_host_cmdbuf_cap;
    for (size_t i = 0; i < g_host_cmdbuf_cap; i++) {
        if (g_host_cmdbuf_slots[i].ptr == NULL) {
            slot = i;
            break;
        }
    }
    if (slot == g_host_cmdbuf_cap) {
        size_t new_cap = (g_host_cmdbuf_cap == 0u) ? 256u : (g_host_cmdbuf_cap * 2u);
        HostCmdBufAlloc *ns = (HostCmdBufAlloc *)realloc(g_host_cmdbuf_slots, new_cap * sizeof(*ns));
        if (!ns) {
            pthread_mutex_unlock(&g_host_cmdbuf_mtx);
            return NULL;
        }
        memset(ns + g_host_cmdbuf_cap, 0, (new_cap - g_host_cmdbuf_cap) * sizeof(*ns));
        g_host_cmdbuf_slots = ns;
        g_host_cmdbuf_cap   = new_cap;
    }
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) {
        pthread_mutex_unlock(&g_host_cmdbuf_mtx);
        return NULL;
    }
    g_host_cmdbuf_slots[slot].ptr  = p;
    g_host_cmdbuf_slots[slot].size = size;
    g_host_cmdbuf_used += size;
    __atomic_store_n(&g_mem2_cmdbuf_used_bytes,
                     (g_host_cmdbuf_used > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)g_host_cmdbuf_used,
                     __ATOMIC_RELAXED);
    pthread_mutex_unlock(&g_host_cmdbuf_mtx);
    return p;
}

bool wiiu_mem2_cmdbuf_owns(const void *ptr) {
    if (!ptr) return false;
    pthread_mutex_lock(&g_host_cmdbuf_mtx);
    bool found = false;
    if (g_host_cmdbuf_ready) {
        for (size_t i = 0; i < g_host_cmdbuf_cap; i++) {
            if (g_host_cmdbuf_slots[i].ptr == ptr) {
                found = true;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_host_cmdbuf_mtx);
    return found;
}

void wiiu_mem2_cmdbuf_free(void *ptr) {
    if (!ptr) return;
    bool owned = false;
    pthread_mutex_lock(&g_host_cmdbuf_mtx);
    if (g_host_cmdbuf_ready) {
        for (size_t i = 0; i < g_host_cmdbuf_cap; i++) {
            if (g_host_cmdbuf_slots[i].ptr == ptr) {
                size_t sz = g_host_cmdbuf_slots[i].size;
                g_host_cmdbuf_slots[i].ptr  = NULL;
                g_host_cmdbuf_slots[i].size = 0u;
                g_host_cmdbuf_used = (g_host_cmdbuf_used >= sz) ? (g_host_cmdbuf_used - sz) : 0u;
                __atomic_store_n(&g_mem2_cmdbuf_used_bytes,
                                 (g_host_cmdbuf_used > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)g_host_cmdbuf_used,
                                 __ATOMIC_RELAXED);
                owned = true;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_host_cmdbuf_mtx);
    if (owned) free(ptr);
}

size_t wiiu_mem2_cmdbuf_resize_in_place(void *ptr, size_t new_size) {
    if (!ptr || new_size == 0u) return 0u;
    size_t ret = 0u;
    pthread_mutex_lock(&g_host_cmdbuf_mtx);
    if (g_host_cmdbuf_ready) {
        for (size_t i = 0; i < g_host_cmdbuf_cap; i++) {
            if (g_host_cmdbuf_slots[i].ptr == ptr) {
                if (new_size <= g_host_cmdbuf_slots[i].size) {
                    size_t freed = g_host_cmdbuf_slots[i].size - new_size;
                    g_host_cmdbuf_slots[i].size = new_size;
                    g_host_cmdbuf_used = (g_host_cmdbuf_used >= freed) ? (g_host_cmdbuf_used - freed) : 0u;
                    __atomic_store_n(&g_mem2_cmdbuf_used_bytes,
                                     (g_host_cmdbuf_used > (size_t)UINT32_MAX) ? UINT32_MAX : (uint32_t)g_host_cmdbuf_used,
                                     __ATOMIC_RELAXED);
                    ret = new_size;
                }
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_host_cmdbuf_mtx);
    return ret;
}

size_t wiiu_mem2_cmdbuf_free_bytes(void) {
    pthread_mutex_lock(&g_host_cmdbuf_mtx);
    size_t fb = (g_host_cmdbuf_ready && g_host_cmdbuf_total > g_host_cmdbuf_used)
              ? (g_host_cmdbuf_total - g_host_cmdbuf_used) : 0u;
    pthread_mutex_unlock(&g_host_cmdbuf_mtx);
    return fb;
}

uint32_t wiiu_mem2_cmdbuf_used_bytes(void) {
    return __atomic_load_n(&g_mem2_cmdbuf_used_bytes, __ATOMIC_RELAXED);
}

size_t wiiu_mem2_cmdbuf_free_approx(void) {
    return wiiu_mem2_cmdbuf_free_bytes();
}

size_t wiiu_mem2_cmdbuf_total_bytes(void) {
    pthread_mutex_lock(&g_host_cmdbuf_mtx);
    size_t tb = g_host_cmdbuf_ready ? g_host_cmdbuf_total : 0u;
    pthread_mutex_unlock(&g_host_cmdbuf_mtx);
    return tb;
}

void wiiu_mem2_apply_retail_test_cfg(void) {
    // Host no-op unless explicitly tested via Wii U build
}

void wiiu_mem2_apply_frag_test_if_enabled(void) {
    // Host no-op
}

bool wiiu_mem2_movie_init(size_t bytes) {
    (void)bytes;
    return false;
}

void *wiiu_mem2_movie_alloc(size_t size, size_t align) {
    return wiiu_mem2_alloc(size, align);
}

void *wiiu_mem2_movie_alloc_strict(size_t size, size_t align) {
    return wiiu_mem2_alloc(size, align);
}

void *wiiu_mem2_movie_alloc_rt(size_t size, size_t align) {
    return wiiu_mem2_alloc(size, align);
}

void wiiu_mem2_movie_free(void *ptr) {
    (void)ptr;
}

bool wiiu_mem2_movie_owns(const void *ptr) {
    (void)ptr;
    return false;
}

bool wiiu_mem2_movie_is_draining(void) {
    return false;
}

size_t wiiu_mem2_movie_free_bytes(void) {
    return 0u;
}

size_t wiiu_mem2_movie_max_alloc_bytes(size_t align) {
    (void)align;
    return 0u;
}

size_t wiiu_mem2_movie_total_bytes(void) {
    return 0u;
}

uint32_t wiiu_mem2_movie_live_allocs(void) {
    return 0u;
}

void *wiiu_mem2_movie_acquire_slab(size_t min_bytes, size_t *out_size) {
    (void)min_bytes;
    if (out_size) *out_size = 0u;
    return NULL;
}

void wiiu_mem2_movie_release_slab(void *slab) {
    (void)slab;
}

void wiiu_mem2_movie_set_h264_reserved(bool reserved) {
    (void)reserved;
}

void *wiiu_mem1_alloc(size_t size, size_t align) {
    return wiiu_mem2_alloc(size, align);
}

void wiiu_mem1_free(void *ptr) {
    free(ptr);
}

size_t wiiu_mem1_free_bytes(void) {
    return 32u * 1024u * 1024u;  // 32 MiB synthetic eDRAM budget
}

size_t wiiu_mem1_max_alloc_bytes(size_t align) {
    (void)align;
    return wiiu_mem1_free_bytes();
}

bool wiiu_fg_reinit(void) {
    return false;
}

void wiiu_fg_release_foreground(void) {
}

void *wiiu_fg_alloc(size_t size, size_t align) {
    (void)size;
    (void)align;
    return NULL;
}

void *wiiu_fg_alloc_tail(size_t size, size_t align) {
    (void)size;
    (void)align;
    return NULL;
}

void wiiu_fg_free_epoch(void *ptr, uint32_t alloc_epoch) {
    (void)ptr;
    (void)alloc_epoch;
}

bool wiiu_fg_owns(const void *ptr) {
    (void)ptr;
    return false;
}

uint32_t wiiu_fg_epoch(void) {
    return 0u;
}

size_t wiiu_fg_free_bytes(void) {
    return 0u;
}

size_t wiiu_fg_total_bytes(void) {
    return 0u;
}

void wiiu_dcache_flush(const void *ptr, size_t size) {
    (void)ptr;
    (void)size;
}

void wiiu_dcache_invalidate(void *ptr, size_t size) {
    (void)ptr;
    (void)size;
}

_Static_assert(sizeof(WiiuFastMutex) >= sizeof(pthread_mutex_t), "WiiuFastMutex too small for pthread_mutex_t");

void wiiu_fast_mutex_init(WiiuFastMutex *m, const char *name) {
    (void)name;
    if (!m) return;
    memset(m, 0, sizeof(*m));
    pthread_mutex_init((pthread_mutex_t *)m->opaque, NULL);
}

void wiiu_fast_mutex_lock(WiiuFastMutex *m) {
    if (m) pthread_mutex_lock((pthread_mutex_t *)m->opaque);
}

bool wiiu_fast_mutex_trylock(WiiuFastMutex *m) {
    return m ? (pthread_mutex_trylock((pthread_mutex_t *)m->opaque) == 0) : false;
}

void wiiu_fast_mutex_unlock(WiiuFastMutex *m) {
    if (m) pthread_mutex_unlock((pthread_mutex_t *)m->opaque);
}

struct WiiuMutex {
    pthread_mutex_t m;
};

struct WiiuCond {
    pthread_cond_t cv;
};

WiiuMutex *wiiu_mutex_create(void) {
    WiiuMutex *m = (WiiuMutex *)calloc(1, sizeof(*m));
    if (!m) return NULL;
    pthread_mutex_init(&m->m, NULL);
    return m;
}

void wiiu_mutex_destroy(WiiuMutex *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->m);
    free(m);
}

void wiiu_mutex_lock(WiiuMutex *m) {
    if (m) pthread_mutex_lock(&m->m);
}

bool wiiu_mutex_trylock(WiiuMutex *m) {
    return m ? (pthread_mutex_trylock(&m->m) == 0) : false;
}

void wiiu_mutex_unlock(WiiuMutex *m) {
    if (m) pthread_mutex_unlock(&m->m);
}

WiiuCond *wiiu_cond_create(void) {
    WiiuCond *cv = (WiiuCond *)calloc(1, sizeof(*cv));
    if (!cv) return NULL;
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
    if (timeout_ns == 0) return false;
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += (time_t)(timeout_ns / 1000000000ull);
    ts.tv_nsec += (long)(timeout_ns % 1000000000ull);
    if (ts.tv_nsec >= 1000000000L) {
        ts.tv_sec++;
        ts.tv_nsec -= 1000000000L;
    }
    return pthread_cond_timedwait(&cv->cv, &m->m, &ts) == 0;
}

void wiiu_cond_signal(WiiuCond *cv) {
    if (cv) pthread_cond_signal(&cv->cv);
}

void wiiu_cond_broadcast(WiiuCond *cv) {
    if (cv) pthread_cond_broadcast(&cv->cv);
}

struct WiiuThread {
    pthread_t    th;
    WiiuThreadFn fn;
    void        *arg;
};

static void *host_thread_trampoline(void *p) {
    WiiuThread *t = (WiiuThread *)p;
    if (t && t->fn) t->fn(t->arg);
    return NULL;
}

WiiuThread *wiiu_thread_create(const char *name, WiiuThreadFn fn, void *arg,
                               size_t stack_size, int priority, int core_affinity) {
    (void)name;
    (void)priority;
    (void)core_affinity;
    if (!fn) return NULL;
    WiiuThread *t = (WiiuThread *)calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->fn = fn;
    t->arg = arg;

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    if (stack_size >= 65536u) {
        pthread_attr_setstacksize(&attr, stack_size);
    }
    int r = pthread_create(&t->th, &attr, host_thread_trampoline, t);
    pthread_attr_destroy(&attr);
    if (r != 0) {
        free(t);
        return NULL;
    }
    return t;
}

bool wiiu_thread_set_affinity_mask(WiiuThread *t, uint32_t switch_core_mask) {
    (void)switch_core_mask;
    return t != NULL;
}

void wiiu_thread_set_priority(WiiuThread *t, int priority) {
    (void)t;
    (void)priority;
}

void wiiu_thread_join(WiiuThread *t) {
    if (!t) return;
    pthread_join(t->th, NULL);
    free(t);
}

void wiiu_thread_yield(void) {
    sched_yield();
}

int wiiu_current_core(void) {
    return WIIU_CORE_MAIN;
}

typedef struct __attribute__((aligned(64))) HostAtomicMtxBucket {
    pthread_mutex_t m;
} HostAtomicMtxBucket;
static HostAtomicMtxBucket g_host_atomic_mtx[64];
static pthread_once_t      g_host_atomic_once = PTHREAD_ONCE_INIT;
static void init_host_atomic_mutexes(void) {
    for (int i = 0; i < 64; i++) pthread_mutex_init(&g_host_atomic_mtx[i].m, NULL);
}
void wiiu_atomic_lock(uint32_t bucket) {
    pthread_once(&g_host_atomic_once, init_host_atomic_mutexes);
    pthread_mutex_lock(&g_host_atomic_mtx[bucket & 63u].m);
}
void wiiu_atomic_unlock(uint32_t bucket) {
    pthread_mutex_unlock(&g_host_atomic_mtx[bucket & 63u].m);
}
void rt_atomic_lock(uint32_t bucket)   { wiiu_atomic_lock(bucket); }
void rt_atomic_unlock(uint32_t bucket) { wiiu_atomic_unlock(bucket); }

#endif  // __WIIU__

// ============================================================================
// Priority-ordered MEM2 reclaim callback registry (shared across Wii U & host)
// ============================================================================
#define MAX_MEM2_RECLAIM_CBS 16

typedef struct Mem2ReclaimEntry {
    int  priority;
    void (*cb)(void);
} Mem2ReclaimEntry;

static Mem2ReclaimEntry g_mem2_reclaim_cbs[MAX_MEM2_RECLAIM_CBS];
static volatile int     g_mem2_reclaim_cb_count = 0;
static volatile int     s_in_reclaim = 0;
static volatile uint32_t s_last_fail_reclaim_t20  = 0u;
static volatile uint32_t s_last_fail_reclaim_size = 0u;
static void           (*g_movie_finish_cbs[MAX_MEM2_RECLAIM_CBS])(void);
static int              g_movie_finish_cb_count = 0;
#ifdef __WIIU__
static OSFastMutex      g_mem2_reclaim_mtx;
static volatile int     g_mem2_reclaim_mtx_inited = 0;
static OSThread * volatile g_mem2_reclaim_mtx_owner = NULL;
static uint32_t         g_mem2_reclaim_mtx_depth = 0u;
static void init_mem2_reclaim_mutex(void) {
    if (!g_mem2_reclaim_mtx_inited) {
        OSFastMutex_Init(&g_mem2_reclaim_mtx, "acnh_m2r");
        __asm__ __volatile__("lwsync" ::: "memory");
        g_mem2_reclaim_mtx_inited = 1;
    }
}
static inline void mem2_reclaim_lock(void) {
    if (__builtin_expect(!g_mem2_reclaim_mtx_inited, 0)) init_mem2_reclaim_mutex();
    OSFastMutex_Lock(&g_mem2_reclaim_mtx);
    g_mem2_reclaim_mtx_owner = OSGetCurrentThread();
    g_mem2_reclaim_mtx_depth++;
}
static inline bool mem2_reclaim_trylock(void) {
    if (__builtin_expect(!g_mem2_reclaim_mtx_inited, 0)) init_mem2_reclaim_mutex();
    if (!OSFastMutex_TryLock(&g_mem2_reclaim_mtx)) return false;
    g_mem2_reclaim_mtx_owner = OSGetCurrentThread();
    g_mem2_reclaim_mtx_depth++;
    return true;
}
static inline void mem2_reclaim_unlock(void) {
    if (g_mem2_reclaim_mtx_depth > 0u) {
        g_mem2_reclaim_mtx_depth--;
        if (g_mem2_reclaim_mtx_depth == 0u) {
            g_mem2_reclaim_mtx_owner = NULL;
        }
    }
    OSFastMutex_Unlock(&g_mem2_reclaim_mtx);
}
#else
static pthread_mutex_t  g_mem2_reclaim_mtx = PTHREAD_MUTEX_INITIALIZER;
static inline void mem2_reclaim_lock(void)    { pthread_mutex_lock(&g_mem2_reclaim_mtx); }
static inline bool mem2_reclaim_trylock(void) { return pthread_mutex_trylock(&g_mem2_reclaim_mtx) == 0; }
static inline void mem2_reclaim_unlock(void)  { pthread_mutex_unlock(&g_mem2_reclaim_mtx); }
#endif

void wiiu_register_mem2_reclaim_cb(int priority, void (*cb)(void)) {
    if (!cb) return;
    mem2_reclaim_lock();
    __atomic_store_n(&s_last_fail_reclaim_t20, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&s_last_fail_reclaim_size, 0u, __ATOMIC_RELAXED);
    for (int i = 0; i < g_mem2_reclaim_cb_count; i++) {
        if (g_mem2_reclaim_cbs[i].cb == cb) {
            g_mem2_reclaim_cbs[i].priority = priority;
            // Re-sort by ascending priority
            for (int a = 1; a < g_mem2_reclaim_cb_count; a++) {
                Mem2ReclaimEntry key = g_mem2_reclaim_cbs[a];
                int b = a - 1;
                while (b >= 0 && g_mem2_reclaim_cbs[b].priority > key.priority) {
                    g_mem2_reclaim_cbs[b + 1] = g_mem2_reclaim_cbs[b];
                    b--;
                }
                g_mem2_reclaim_cbs[b + 1] = key;
            }
            mem2_reclaim_unlock();
            return;
        }
    }
    if (g_mem2_reclaim_cb_count < MAX_MEM2_RECLAIM_CBS) {
        int pos = g_mem2_reclaim_cb_count;
        while (pos > 0 && g_mem2_reclaim_cbs[pos - 1].priority > priority) {
            g_mem2_reclaim_cbs[pos] = g_mem2_reclaim_cbs[pos - 1];
            pos--;
        }
        g_mem2_reclaim_cbs[pos].priority = priority;
        g_mem2_reclaim_cbs[pos].cb       = cb;
        g_mem2_reclaim_cb_count++;
    }
    mem2_reclaim_unlock();
}

static void *wiiu_mem2_alloc_emergency_reclaim(size_t size, size_t align) {
#ifdef __WIIU__
    // Skip emergency reclaim in re-entrant, pre-init, exception, GX2-owner, daemon-thread,
    // or lock-held contexts to prevent deadlocks with g_gx2 / g_mem2_movie_mtx and mid-draw
    // GX2 state corruption.
    if (s_in_reclaim != 0 || g_in_exception != 0 || !g_platform_inited) return NULL;
    if (g_mem2_reclaim_cb_count <= 0) return NULL;
    if (size >= (64u << 20)) return NULL;

    OSThread *cur = OSGetCurrentThread();
    if (!cur || cur == &g_log_thread || cur == &g_ctimer_thread) return NULL;
    if (cur == g_gx2_owner_os_thread) return NULL;
    if (cur == g_mem2_movie_mtx_owner ||
        cur == g_mem2_breakdown_mtx_owner ||
        cur == g_mem2_reclaim_mtx_owner) {
        return NULL;
    }

    // 32-bit tear-free PPC32 cooldown (~251 ms = 240 * 1.048576 ms) after a full-pass OOM.
    // Size-aware: only throttles requests >= the smallest recently failed size (< 4 MiB),
    // so a failed 18 MiB H264DEC OOM never blocks a 48 KiB thread-stack reclaim 30 ms later.
    uint32_t now_t20   = (uint32_t)(wiiu_time_ns() >> 20);
    uint32_t last_fail = __atomic_load_n(&s_last_fail_reclaim_t20, __ATOMIC_ACQUIRE);
    uint32_t last_sz   = __atomic_load_n(&s_last_fail_reclaim_size, __ATOMIC_RELAXED);
    if (last_fail != 0u && last_sz != 0u &&
        (uint32_t)(now_t20 - last_fail) < 240u &&
        size >= (size_t)last_sz) {
        return NULL;
    }

    if (!mem2_reclaim_trylock()) return NULL;
    if (s_in_reclaim != 0 || g_mem2_reclaim_cb_count <= 0) {
        mem2_reclaim_unlock();
        return NULL;
    }
    s_in_reclaim++;
    void (*cbs[MAX_MEM2_RECLAIM_CBS])(void);
    int n = g_mem2_reclaim_cb_count;
    for (int i = 0; i < n; i++) {
        cbs[i] = g_mem2_reclaim_cbs[i].cb;
    }
    mem2_reclaim_unlock();

    void *p = NULL;
    int ran = 0;
    for (int i = 0; i < n && !p; i++) {
        if (!cbs[i]) continue;
        cbs[i]();
        ran++;
        (void)malloc_trim(0);
        p = MEMAllocFromDefaultHeapEx((uint32_t)size, (int32_t)align);
    }
    if (!p && g_mem2_movie_base != NULL &&
        g_mem2_movie_state == MEM2_MOVIE_NORMAL &&
        __atomic_load_n(&g_mem2_movie_size, __ATOMIC_RELAXED) > 0u &&
        __atomic_load_n(&g_mem2_movie_size, __ATOMIC_RELAXED) < (18u << 20)) {
        p = wiiu_mem2_movie_alloc_post_movie_only(size, align);
    }
    g_mem2_free_cache_valid = 0u;

    mem2_reclaim_lock();
    if (p == NULL) {
        // Do NOT arm cooldown for large (>= 4 MiB) OOMs (e.g. 18 MiB H264DEC);
        // for < 4 MiB failures, keep the smallest failed size within the active window.
        if (size < (4u << 20)) {
            uint32_t t20      = (uint32_t)(wiiu_time_ns() >> 20);
            uint32_t fail_t20 = t20 ? t20 : 1u;
            uint32_t prev_t20 = __atomic_load_n(&s_last_fail_reclaim_t20, __ATOMIC_RELAXED);
            uint32_t prev_sz  = __atomic_load_n(&s_last_fail_reclaim_size, __ATOMIC_RELAXED);
            uint32_t sz32     = (size > 0u) ? (uint32_t)size : 4u;
            if (prev_t20 != 0u && prev_sz != 0u &&
                (uint32_t)(fail_t20 - prev_t20) < 240u &&
                prev_sz < sz32) {
                sz32 = prev_sz;
            }
            __atomic_store_n(&s_last_fail_reclaim_size, sz32, __ATOMIC_RELAXED);
            __atomic_store_n(&s_last_fail_reclaim_t20, fail_t20, __ATOMIC_RELEASE);
        }
    } else {
        __atomic_store_n(&s_last_fail_reclaim_t20, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&s_last_fail_reclaim_size, 0u, __ATOMIC_RELAXED);
    }
    if (s_in_reclaim > 0) s_in_reclaim--;
    mem2_reclaim_unlock();

    wiiu_log("[mem2] emergency reclaim in wiiu_mem2_alloc(size=%zu, align=%zu): ran %d/%d cbs -> %s\n",
             size, align, ran, n, p ? "recovered" : "OOM");
    return p;
#else
    if (s_in_reclaim != 0 || g_mem2_reclaim_cb_count <= 0) return NULL;
    if (!mem2_reclaim_trylock()) return NULL;
    if (s_in_reclaim != 0 || g_mem2_reclaim_cb_count <= 0) {
        mem2_reclaim_unlock();
        return NULL;
    }
    s_in_reclaim++;
    void (*cbs[MAX_MEM2_RECLAIM_CBS])(void);
    int n = g_mem2_reclaim_cb_count;
    for (int i = 0; i < n; i++) {
        cbs[i] = g_mem2_reclaim_cbs[i].cb;
    }
    mem2_reclaim_unlock();

    void *p = NULL;
    for (int i = 0; i < n && !p; i++) {
        if (!cbs[i]) continue;
        cbs[i]();
        if (posix_memalign(&p, align, size) != 0) {
            p = NULL;
        }
    }

    mem2_reclaim_lock();
    if (s_in_reclaim > 0) s_in_reclaim--;
    mem2_reclaim_unlock();
    return p;
#endif
}

void wiiu_mem2_prepare_for_movie(void) {
#ifdef __WIIU__
    // Block new allocations from entering movie_slab BEFORE running reclaim callbacks
    if (g_mem2_movie_base) {
        mem2_movie_lock();
        if (g_mem2_movie_state == MEM2_MOVIE_NORMAL) {
            g_mem2_movie_state = MEM2_MOVIE_DRAINING;
        }
        mem2_movie_unlock();
    }
#endif

    void (*cbs[MAX_MEM2_RECLAIM_CBS])(void);
    int n = 0;
    mem2_reclaim_lock();
    s_in_reclaim++;
    n = g_mem2_reclaim_cb_count;
    for (int i = 0; i < n; i++) {
        cbs[i] = g_mem2_reclaim_cbs[i].cb;
    }
    mem2_reclaim_unlock();

#ifdef __WIIU__
    g_mem2_free_cache_valid = 0u;
    size_t gen_before = wiiu_mem2_free_bytes_uncached();
#else
    size_t gen_before = wiiu_mem2_free_bytes();
#endif
    size_t rt_before = wiiu_mem2_rt_free_bytes();

    for (int i = 0; i < n; i++) {
        if (cbs[i]) cbs[i]();
    }

    mem2_reclaim_lock();
    if (s_in_reclaim > 0) s_in_reclaim--;
    mem2_reclaim_unlock();

#ifdef __WIIU__
    (void)malloc_trim(0);
    g_mem2_free_cache_valid = 0u;
    size_t gen_after = wiiu_mem2_free_bytes_uncached();
#else
    size_t gen_after = wiiu_mem2_free_bytes();
#endif
    size_t rt_after = wiiu_mem2_rt_free_bytes();
    uint32_t movie_live = wiiu_mem2_movie_live_allocs();
    size_t   movie_free = wiiu_mem2_movie_free_bytes();

    long long gen_delta_kib = ((int64_t)gen_after - (int64_t)gen_before) / 1024ll;
    long long rt_delta_kib  = ((int64_t)rt_after  - (int64_t)rt_before)  / 1024ll;
    wiiu_log("[mem2] prepare_for_movie: ran %d reclaim cbs | gen=%zu->%zu KiB (%+lld KiB) | rt=%zu->%zu KiB (%+lld KiB) | movie_slab live=%u free=%zu KiB\n",
             n,
             gen_before >> 10, gen_after >> 10, gen_delta_kib,
             rt_before >> 10, rt_after >> 10, rt_delta_kib,
             (unsigned)movie_live, movie_free >> 10);

#ifdef __WIIU__
    if (movie_live > 0u && g_mem2_movie_base) {
        MovieSlabVisitCtx visited;
        memset(&visited, 0, sizeof visited);
        mem2_movie_lock();
        if (g_mem2_movie_exp != NULL && g_mem2_movie_state != MEM2_MOVIE_LEASED) {
            MEMVisitAllocatedForExpHeap(g_mem2_movie_exp, movie_slab_visit_cb, &visited);
        }
        mem2_movie_unlock();
        uint32_t show = (visited.count < 8u) ? visited.count : 8u;
        wiiu_log("[mem2-movie] prepare_for_movie: %u live blocks remaining (%u KiB total), showing %u:\n",
                 (unsigned)visited.count, (unsigned)(visited.total_bytes >> 10), (unsigned)show);
        for (uint32_t i = 0u; i < show; i++) {
            wiiu_log("[mem2-movie]   block[%u] ptr=%p size=%u B\n",
                     (unsigned)i, visited.sample_ptrs[i], (unsigned)visited.sample_sizes[i]);
        }
    }
#endif
}

void wiiu_mem2_register_movie_finish_cb(void (*cb)(void)) {
    if (!cb) return;
    mem2_reclaim_lock();
    for (int i = 0; i < g_movie_finish_cb_count; i++) {
        if (g_movie_finish_cbs[i] == cb) {
            mem2_reclaim_unlock();
            return;
        }
    }
    if (g_movie_finish_cb_count < MAX_MEM2_RECLAIM_CBS) {
        g_movie_finish_cbs[g_movie_finish_cb_count++] = cb;
    }
    mem2_reclaim_unlock();
}

void wiiu_mem2_finish_movie(void) {
#ifdef __WIIU__
    __atomic_store_n(&g_mem2_movie_reserved_for_h264, 0u, __ATOMIC_RELEASE);
    // Check BEFORE release_slab() whether caller skipped wiiu_mem2_prepare_for_movie()
    // (slab still NORMAL >= 18 MiB), so a DRAINING->NORMAL restore in release_slab()
    // doesn't trigger a redundant second prepare_for_movie() pass.
    bool need_prepare_shrink = false;
    if (g_mem2_movie_base) {
        mem2_movie_lock();
        if (g_mem2_movie_base != NULL &&
            g_mem2_movie_state == MEM2_MOVIE_NORMAL &&
            g_mem2_movie_size >= (18u << 20)) {
            need_prepare_shrink = true;
        }
        mem2_movie_unlock();
    }
#endif
    // Release any leased/fallback slab and transition movie_slab to permanent post-movie
    // 16 MiB First-Fit coalescing mode BEFORE finish callbacks re-allocate caches.
    wiiu_mem2_movie_release_slab(NULL);
#ifdef __WIIU__
    if (need_prepare_shrink) {
        mem2_movie_lock();
        need_prepare_shrink = (g_mem2_movie_base != NULL &&
                               g_mem2_movie_state == MEM2_MOVIE_NORMAL &&
                               g_mem2_movie_size >= (18u << 20));
        mem2_movie_unlock();
    }
    if (need_prepare_shrink) {
        // Even if force_eos or absent H.264 skipped wiiu_mem2_prepare_for_movie(), drain
        // live GX2 textures/RTs out of the >=18 MiB boot movie_slab so mem2_movie_try_dissolve()
        // immediately shrinks 23552 -> 16384 KiB (+7 MiB returned to general MEM2).
        wiiu_mem2_prepare_for_movie();
    }
    if (g_mem2_movie_base && g_mem2_movie_state != MEM2_MOVIE_NORMAL) {
        mem2_movie_try_dissolve(true, true);
        // If live > 0 prevented dissolution, NEVER leave 22+ MiB permanently stranded in
        // MEM2_MOVIE_DRAINING: restore MEM2_MOVIE_NORMAL and clear dissolve_pending!
        mem2_movie_restore_normal_if_draining("finish_movie");
    }
#endif

    void (*cbs[MAX_MEM2_RECLAIM_CBS])(void);
    int n = 0;
    mem2_reclaim_lock();
    n = g_movie_finish_cb_count;
    for (int i = 0; i < n; i++) {
        cbs[i] = g_movie_finish_cbs[i];
    }
    mem2_reclaim_unlock();

    for (int i = 0; i < n; i++) {
        if (cbs[i]) cbs[i]();
    }
#ifdef __WIIU__
    g_mem2_free_cache_valid = 0u;
#endif
}

// ============================================================================
// Per-frame hardware phase profiler (zero heap allocs, shared across Wii U & host)
// ============================================================================

#define PROF_MAX_PHASES 8

typedef struct ProfPhase {
    const char *name;
    uint64_t    sum_ns;
} ProfPhase;

static ProfPhase g_prof_phases[PROF_MAX_PHASES];
static int       g_prof_nphases = 0;
static uint64_t  g_prof_frame_t0 = 0;
static uint64_t  g_prof_last_mark = 0;
static uint64_t  g_prof_win_t0 = 0;
static uint64_t  g_prof_sum_frame_ns = 0;
static uint64_t  g_prof_max_frame_ns = 0;
static uint32_t  g_prof_frames = 0;

void wiiu_prof_frame_begin(void) {
    uint64_t now = wiiu_time_ns();
    if (g_prof_win_t0 == 0) g_prof_win_t0 = now;
    g_prof_frame_t0 = now;
    g_prof_last_mark = now;
}

void wiiu_prof_mark(const char *phase) {
    uint64_t now = wiiu_time_ns();
    uint64_t dt = (now >= g_prof_last_mark) ? (now - g_prof_last_mark) : 0;
    g_prof_last_mark = now;
    if (!phase) return;

    for (int i = 0; i < g_prof_nphases; i++) {
        if (g_prof_phases[i].name == phase || strcmp(g_prof_phases[i].name, phase) == 0) {
            g_prof_phases[i].sum_ns += dt;
            return;
        }
    }
    if (g_prof_nphases < PROF_MAX_PHASES) {
        g_prof_phases[g_prof_nphases].name = phase;
        g_prof_phases[g_prof_nphases].sum_ns = dt;
        g_prof_nphases++;
    }
}

void wiiu_prof_frame_end(void) {
    uint64_t now = wiiu_time_ns();
    if (g_prof_frame_t0 != 0 && now >= g_prof_frame_t0) {
        uint64_t ft = now - g_prof_frame_t0;
        g_prof_sum_frame_ns += ft;
        if (ft > g_prof_max_frame_ns) g_prof_max_frame_ns = ft;
        g_prof_frames++;
    }
    if (g_prof_frames >= 120u) {
        uint64_t span_ns = (now > g_prof_win_t0) ? (now - g_prof_win_t0) : 1;
        uint32_t fps10 = (uint32_t)(((uint64_t)g_prof_frames * 10000000000ull) / span_ns);
        uint32_t avg_us = (uint32_t)((g_prof_sum_frame_ns / g_prof_frames) / 1000ull);
        uint32_t max_ms = (uint32_t)(g_prof_max_frame_ns / 1000000ull);

        char line[384];
        int off = snprintf(line, sizeof(line), "[prof] fps=%u.%u avg=%u.%ums max=%ums",
                           fps10 / 10u, fps10 % 10u, avg_us / 1000u, (avg_us % 1000u) / 100u, max_ms);
        for (int i = 0; i < g_prof_nphases && off < (int)sizeof(line) - 32; i++) {
            uint32_t pus = (uint32_t)((g_prof_phases[i].sum_ns / g_prof_frames) / 1000ull);
            off += snprintf(line + off, sizeof(line) - (size_t)off, " %s=%u.%u",
                            g_prof_phases[i].name, pus / 1000u, (pus % 1000u) / 100u);
            g_prof_phases[i].sum_ns = 0;
        }
        wiiu_log("%s\n", line);
        g_prof_win_t0 = now;
        g_prof_sum_frame_ns = 0;
        g_prof_max_frame_ns = 0;
        g_prof_frames = 0;
    }
}
