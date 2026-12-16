// Cafe OS / WUT platform abstraction: Core 0/1/2 threading, MEM1/MEM2 allocators,
// zero-stall Core 0 async SD/UDP logger, and OSGetSystemTime hardware profiler.
// Also provides a clean POSIX host implementation when compiled without __WIIU__ (for macOS unit tests).
#pragma once
#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Espresso core assignments
#define WIIU_CORE_AUX   0   // 512 KiB L2: Cafe OS + telemetry + compute/culling workers
#define WIIU_CORE_MAIN  1   // 2 MiB L2:   Main ACNH thread + AppCalc/AppDraw + GX2 submit
#define WIIU_CORE_IO    2   // 512 KiB L2: Audio DSP feeder + async LZ4 RomFS I/O + atomic saves

// Platform lifecycle & Cafe OS ProcUI foreground state
typedef enum WiiuProcState {
    WIIU_PROC_FOREGROUND = 0,
    WIIU_PROC_BACKGROUND = 1,
    WIIU_PROC_EXITING    = 2,
} WiiuProcState;

bool          wiiu_platform_init(void);
void          wiiu_platform_shutdown(void);
WiiuProcState wiiu_platform_proc_poll(void);
bool          wiiu_platform_proc_running(void);
bool          wiiu_platform_in_foreground(void);
void          wiiu_platform_set_foreground(bool fg);
void          wiiu_platform_register_fg_cbs(void (*release_cb)(void), void (*acquire_cb)(void));
void          wiiu_platform_register_save_flush_cb(void (*save_flush_cb)(uint64_t timeout_ns));
void          wiiu_mem1_release_foreground(void);
bool          wiiu_mem1_reinit(void);
uint32_t      wiiu_mem1_epoch(void);
void          wiiu_platform_disarm_exception_handlers(void);
void          wiiu_platform_flush_log_for_exit(uint64_t timeout_ns);
void          wiiu_platform_exit_wiiu(void);

// Zero-stall async logger (writes to OSReport + Core 0 SD ring buffer + crash dump)
void     wiiu_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void     wiiu_log_flush(void);
void     wiiu_log_flush_sync(void);
void     wiiu_log_set_gpu_diag(uint64_t frame_count, uint32_t frame_draws, uint32_t in_render_pass,
                               uint64_t last_vs_hash, uint64_t last_fs_hash,
                               uint64_t gx2_submitted, uint64_t gx2_retired,
                               uint32_t mem1_fallbacks, uint32_t shader_misses);
uint64_t wiiu_log_get_frame_count(void);
void     wiiu_log_set_perf_counters(uint32_t gx2_drains, uint32_t gx2_flushes,
                                    uint32_t rom_reads, uint32_t lz4_misses);
void     wiiu_register_stall_cb(void (*cb)(void));
void     wiiu_log_get_stats(uint32_t *out_dropped, const char **out_path);

// High-resolution monotonic clock (nanoseconds & Switch 19.2 MHz ticks)
uint64_t wiiu_time_ns(void);
uint64_t wiiu_switch_ticks(void);  // 19,200,000 Hz
int64_t  wiiu_get_tb_to_systime_delta(void);
void     wiiu_sleep_ns(uint64_t ns);

// Memory allocation & cache maintenance
void    *wiiu_mem2_alloc(size_t size, size_t align);
void     wiiu_mem2_free(void *ptr);
size_t   wiiu_mem2_free_bytes(void);
size_t   wiiu_mem2_free_bytes_uncached(void);
void     wiiu_mem2_free_cache_invalidate(void);
void     wiiu_mem2_free_breakdown(size_t *sbrk_tail, size_t *fordblks, size_t *exp_free);
uint32_t wiiu_platform_mem2_total_mb(void);

// Dedicated coalescing MEM2 render-target heap (MEMExpHeap on Wii U, stubs on host)
bool     wiiu_mem2_rt_init(size_t bytes);
void    *wiiu_mem2_rt_alloc(size_t size, size_t align);
void     wiiu_mem2_rt_free(void *ptr);
bool     wiiu_mem2_rt_owns(const void *ptr);
size_t   wiiu_mem2_rt_free_bytes(void);
size_t   wiiu_mem2_rt_max_alloc_bytes(size_t align);
size_t   wiiu_mem2_rt_total_bytes(void);

// Dedicated coalescing MEM2 command-buffer heap (MEMExpHeap on Wii U, malloc fallback on host)
bool     wiiu_mem2_cmdbuf_init(size_t bytes);
void    *wiiu_mem2_cmdbuf_alloc(size_t size, size_t align);
void     wiiu_mem2_cmdbuf_free(void *ptr);
size_t   wiiu_mem2_cmdbuf_resize_in_place(void *ptr, size_t new_size);
bool     wiiu_mem2_cmdbuf_owns(const void *ptr);
size_t   wiiu_mem2_cmdbuf_free_bytes(void);
size_t   wiiu_mem2_cmdbuf_total_bytes(void);

// Optional Cemu Retail-844M parity test mode (reads /vol/external01/acnh_mem.cfg)
void     wiiu_mem2_apply_retail_test_cfg(void);
void     wiiu_mem2_apply_frag_test_if_enabled(void);

// Dedicated coalescing MEM2 movie-slab heap (MEMExpHeap on Wii U; leased whole for H.264 playback)
bool     wiiu_mem2_movie_init(size_t bytes);
void    *wiiu_mem2_movie_alloc(size_t size, size_t align);
void    *wiiu_mem2_movie_alloc_strict(size_t size, size_t align);
void    *wiiu_mem2_movie_alloc_rt(size_t size, size_t align);
void     wiiu_mem2_movie_free(void *ptr);
bool     wiiu_mem2_movie_owns(const void *ptr);
bool     wiiu_mem2_movie_is_draining(void);
size_t   wiiu_mem2_movie_free_bytes(void);
size_t   wiiu_mem2_movie_max_alloc_bytes(size_t align);
size_t   wiiu_mem2_movie_total_bytes(void);
uint32_t wiiu_mem2_movie_live_allocs(void);
void    *wiiu_mem2_movie_acquire_slab(size_t min_bytes, size_t *out_size);
void     wiiu_mem2_movie_release_slab(void *slab);
void     wiiu_mem2_movie_set_h264_reserved(bool reserved);

// Priority-ordered MEM2 reclaim callback registry (ascending priority)
void     wiiu_register_mem2_reclaim_cb(int priority, void (*cb)(void));
void     wiiu_mem2_prepare_for_movie(void);
void     wiiu_mem2_register_movie_finish_cb(void (*cb)(void));
void     wiiu_mem2_finish_movie(void);

void    *wiiu_mem1_alloc(size_t size, size_t align);
void     wiiu_mem1_free(void *ptr);
size_t   wiiu_mem1_free_bytes(void);
size_t   wiiu_mem1_max_alloc_bytes(size_t align);

// Dynamic Foreground Bucket (MEM_BASE_HEAP_FG) coalescing expanded sub-heap
// (carved by gx2_device.c strictly AFTER TV/DRC scanbuffers; released on foreground loss)
bool     wiiu_fg_reinit(void);
void     wiiu_fg_release_foreground(void);
void    *wiiu_fg_alloc(size_t size, size_t align);
void    *wiiu_fg_alloc_tail(size_t size, size_t align);
void     wiiu_fg_free_epoch(void *ptr, uint32_t alloc_epoch);
bool     wiiu_fg_owns(const void *ptr);
uint32_t wiiu_fg_epoch(void);
size_t   wiiu_fg_free_bytes(void);
size_t   wiiu_fg_total_bytes(void);

void     wiiu_dcache_flush(const void *ptr, size_t size);
void     wiiu_dcache_invalidate(void *ptr, size_t size);

// Native threading & sync primitives (backed by coreinit OSThread/OSMutex/OSCondition on Wii U, pthread on host)
typedef struct WiiuMutex WiiuMutex;
typedef struct WiiuCond  WiiuCond;
typedef struct WiiuThread WiiuThread;

// Lightweight zero-scheduler-spinlock fast mutex (64-byte aligned value type:
// OSFastMutex [44 B] on Wii U Cafe OS, pthread_mutex_t [<=64 B] on POSIX host).
typedef struct __attribute__((aligned(64))) WiiuFastMutex {
    uint64_t opaque[8];
} WiiuFastMutex;

void        wiiu_fast_mutex_init(WiiuFastMutex *m, const char *name);
void        wiiu_fast_mutex_lock(WiiuFastMutex *m);
bool        wiiu_fast_mutex_trylock(WiiuFastMutex *m);
void        wiiu_fast_mutex_unlock(WiiuFastMutex *m);

WiiuMutex  *wiiu_mutex_create(void);
void        wiiu_mutex_destroy(WiiuMutex *m);
void        wiiu_mutex_lock(WiiuMutex *m);
bool        wiiu_mutex_trylock(WiiuMutex *m);
void        wiiu_mutex_unlock(WiiuMutex *m);

WiiuCond   *wiiu_cond_create(void);
void        wiiu_cond_destroy(WiiuCond *cv);
void        wiiu_cond_wait(WiiuCond *cv, WiiuMutex *m);
bool        wiiu_cond_timedwait_ns(WiiuCond *cv, WiiuMutex *m, uint64_t timeout_ns);
void        wiiu_cond_signal(WiiuCond *cv);
void        wiiu_cond_broadcast(WiiuCond *cv);

typedef void (*WiiuThreadFn)(void *arg);
WiiuThread *wiiu_thread_create(const char *name, WiiuThreadFn fn, void *arg,
                               size_t stack_size, int priority, int core_affinity);
bool        wiiu_thread_set_affinity_mask(WiiuThread *t, uint32_t switch_core_mask);
void        wiiu_thread_set_priority(WiiuThread *t, int priority);
void        wiiu_thread_join(WiiuThread *t);
void        wiiu_thread_yield(void);
int         wiiu_current_core(void);

// Per-frame hardware phase profiler
void        wiiu_prof_frame_begin(void);
void        wiiu_prof_mark(const char *phase);
void        wiiu_prof_frame_end(void);

// 64-bucket striped OSFastMutex locks for guest LL/SC & kernel atomics (zero lwarx/stwcx. hazards)
void        wiiu_atomic_lock(uint32_t bucket);
void        wiiu_atomic_unlock(uint32_t bucket);
