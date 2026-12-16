#include "acnh_render_trace.h"
// Native Wii U Latte GX2 device lifecycle, 32 MiB MEM1 eDRAM RT allocator,
// Cemu-2.6-safe & real-HW-safe timestamp completion drain, DRS controller, and
// 1-pass Luma AMD FidelityFX CAS present pipeline with DRC GamePad mirroring.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <coreinit/fastmutex.h>

#include "acnh_perf_hooks.h"
#include "gx2/gx2_backend.h"
#include "gx2/gx2_internal.h"
#ifdef __WIIU__
#include "wiiu_twin.h"
#endif

extern void vi_notify_vsync(void);
extern void gx2_shaders_forget_program(const NvnProgram *prog);
#ifdef __WIIU__
extern volatile int g_rt_unwind;
#endif
__attribute__((weak)) bool t22_is_main_l3d_active(void) { return false; }
__attribute__((weak)) uint32_t wiiu_mem2_cmdbuf_used_bytes(void) { return 0u; }
__attribute__((weak)) uint32_t nvn_cmdbuf_overflow_bytes(void) { return 0u; }
__attribute__((weak)) size_t   nvn_cmdbuf_urgent_trim_bytes(void) { return (5632u << 10); }
__attribute__((weak)) size_t   wiiu_mem2_cmdbuf_free_approx(void) { return 0u; }
__attribute__((weak)) size_t   wiiu_mem2_cmdbuf_total_bytes(void) { return 0u; }
#ifndef __WIIU__
__attribute__((weak)) bool wiiu_fg_reinit(void) { return false; }
__attribute__((weak)) void gx2_tex_evict_guest_range_on_owner(uint64_t base, uint64_t end) {
    (void)base;
    (void)end;
}
__attribute__((weak)) void nvn_register_all(void) {}
__attribute__((weak)) void fs_wiiu_trim_save_cache_ex(uint32_t snap_draws, bool in_load_mode, bool sustained_3d) {
    (void)snap_draws;
    (void)in_load_mode;
    (void)sustained_3d;
    extern void fs_wiiu_trim_save_cache(void) __attribute__((weak));
    if (fs_wiiu_trim_save_cache) fs_wiiu_trim_save_cache();
}
__attribute__((weak)) bool kernel_has_stage_load_hint(void) { return false; }
__attribute__((weak)) AcnhC1Tel g_acnh_c1_tel;
__attribute__((weak)) void acnh_c1_tel_log_5s(uint32_t frame_num, uint32_t frames,
                                              float cpu_work_ms, float cpu_wait_ms,
                                              float rep_ms) {
    (void)frame_num;
    (void)frames;
    (void)cpu_work_ms;
    (void)cpu_wait_ms;
    (void)rep_ms;
}
#else
extern void fs_wiiu_trim_save_cache_ex(uint32_t snap_draws, bool in_load_mode, bool sustained_3d) __attribute__((weak));
extern void fs_wiiu_trim_save_cache(void) __attribute__((weak));
extern bool kernel_has_stage_load_hint(void) __attribute__((weak));
extern void gx2_replay_release_fg_on_owner(void) __attribute__((weak));
extern void gx2_textures_release_fg_on_owner(void) __attribute__((weak));
#endif

static inline bool gx2_query_stage_load_hint(void) {
#ifdef __WIIU__
    return kernel_has_stage_load_hint && kernel_has_stage_load_hint();
#else
    return kernel_has_stage_load_hint();
#endif
}

static inline void gx2_invoke_fs_trim_save_cache(uint32_t snap_draws, bool in_load_mode, bool sustained_3d) {
#ifdef __WIIU__
    if (fs_wiiu_trim_save_cache_ex) {
        fs_wiiu_trim_save_cache_ex(snap_draws, in_load_mode, sustained_3d);
    } else if (fs_wiiu_trim_save_cache) {
        fs_wiiu_trim_save_cache();
    }
#else
    fs_wiiu_trim_save_cache_ex(snap_draws, in_load_mode, sustained_3d);
#endif
}

Gx2Device g_gx2;
// Boot-detected real Wii U hardware flag (initialized in main_wiiu.c before gx2_device_init()).
bool g_gx2_is_real_wiiu = false;
// HLE retail Wii U policy flag (set on real Wii U or retail_mem_policy=1 on Cemu;
// strictly separate from g_gx2_is_real_wiiu which detects physical Wii U hardware).
bool g_hle_real_wiiu_policy = false;
// Retail MEM2 policy flag (set on real Wii U or via acnh_mem.cfg retail_mem_policy=1 on Cemu).
bool g_gx2_retail_mem_policy = false;
// Boot-probed GX2InitPolygonOffsetReg() parameter order (true if arg0 writes front_scale at +0x00).
bool g_gx2_poly_offset_arg0_is_scale = false;
// Wave 25: non-zero while AcnhGx2Owner is actively replaying a GX2 command batch on Core 0.
volatile uint32_t g_gx2_replaying = 0u;
volatile float    g_gx2_last_rep_ms = 0.0f;
// Wave J: non-zero while GX2 FIFO has queued jobs OR AcnhGx2Owner is actively executing/replaying.
// Cleared to 0 under rpc_mtx only when fifo_head == fifo_tail and replay is idle.
volatile uint32_t g_gx2_fifo_pending = 0u;

// ================================================================== MEM1 eDRAM RT allocator
void *gx2_rt_alloc(size_t size, size_t align, bool *out_in_mem1) {
    if (align < 256u) align = 256u;
    if (size == 0)    size  = align;
    void *p = wiiu_mem1_alloc(size, align);
    if (p) {
        if (out_in_mem1) *out_in_mem1 = true;
        g_gx2.mem1_rt_allocs++;
        return p;
    }
    p = wiiu_mem2_rt_alloc(size, align);
    if (!p) {
        p = wiiu_mem2_alloc(size, align);
    }
    if (out_in_mem1) *out_in_mem1 = false;
    g_gx2.mem2_rt_fallbacks++;
    if (g_gx2.mem2_rt_fallbacks <= 8u) {
        LOG("[gx2] MEM1 full (free=%zu KiB): RT %zu KiB fell back to MEM2 (rt_heap=%d)\n",
            wiiu_mem1_free_bytes() >> 10, size >> 10, wiiu_mem2_rt_owns(p) ? 1 : 0);
    }
    return p;
}

void gx2_rt_free(void *ptr, bool in_mem1) {
    if (!ptr) return;
    if (in_mem1)                     wiiu_mem1_free(ptr);
    else if (wiiu_mem2_rt_owns(ptr)) wiiu_mem2_rt_free(ptr);
    else                             wiiu_mem2_free(ptr);
}

// ================================================================== Staged CPU->GPU flush & fence coalescing (Core 0 owner-only)
static OSTime   s_last_flush_ts         = 0;
static uint64_t s_last_flush_batch_seq  = 0ull;
static uint64_t s_last_flush_frame      = ~0ull;
static uint32_t s_last_flush_draws      = 0u;
static uint32_t s_last_flush_passes     = 0u;
static uint32_t s_last_flush_clears     = 0u;
static uint32_t s_last_flush_uploads    = 0u;
static uint32_t s_last_flush_upload_gen = 0u;
static uint64_t s_batch_started_seq     = 0ull;

static inline void gx2_flush_staged_cpu_to_gpu_hook(void) {
#if defined(GX2_WAIT_TS_BOUNDED_AVAIL) && !defined(WIIU_MOCK_TIMER_FREQ)
    gx2_replay_flush_staged_cpu_to_gpu();
#endif
}

static inline void gx2_note_flush_on_owner(OSTime ts) {
    s_last_flush_ts         = ts;
    s_last_flush_batch_seq  = s_batch_started_seq;
    s_last_flush_frame      = g_gx2.frame_count;
    s_last_flush_draws      = g_gx2.frame_draws;
    s_last_flush_passes     = g_gx2.frame_passes;
    s_last_flush_clears     = g_gx2.frame_clears;
    s_last_flush_uploads    = g_gx2.frame_tex_uploads;
#if defined(GX2_WAIT_TS_BOUNDED_AVAIL) && !defined(WIIU_MOCK_TIMER_FREQ)
    s_last_flush_upload_gen = g_gx2_upload_flush_gen;
#endif
}

static inline void gx2_reset_flush_coalesce_state(void) {
    s_last_flush_ts         = 0;
    s_last_flush_batch_seq  = 0ull;
    s_last_flush_frame      = ~0ull;
    s_last_flush_draws      = 0u;
    s_last_flush_passes     = 0u;
    s_last_flush_clears     = 0u;
    s_last_flush_uploads    = 0u;
    s_last_flush_upload_gen = 0u;
    s_batch_started_seq     = 0ull;
}

static OSTime gx2_fence_flush_coalesced_on_owner(void) {
#if defined(GX2_WAIT_TS_BOUNDED_AVAIL) && !defined(WIIU_MOCK_TIMER_FREQ)
    gx2_replay_flush_staged_cpu_to_gpu();
    OSTime cur_ts = GX2GetLastSubmittedTimeStamp();
    bool redundant =
        (cur_ts > 0 && cur_ts == s_last_flush_ts &&
         s_last_flush_batch_seq  == s_batch_started_seq &&
         s_last_flush_frame      == g_gx2.frame_count &&
         s_last_flush_draws      == g_gx2.frame_draws &&
         s_last_flush_passes     == g_gx2.frame_passes &&
         s_last_flush_clears     == g_gx2.frame_clears &&
         s_last_flush_uploads    == g_gx2.frame_tex_uploads &&
         s_last_flush_upload_gen == g_gx2_upload_flush_gen &&
         !gx2_tex_has_pending_uploads());
    if (!redundant) {
        GX2Flush();
        cur_ts = GX2GetLastSubmittedTimeStamp();
        gx2_note_flush_on_owner(cur_ts);
    }
    return cur_ts;
#else
    gx2_flush_staged_cpu_to_gpu_hook();
    GX2Flush();
    OSTime ts = GX2GetLastSubmittedTimeStamp();
    gx2_note_flush_on_owner(ts);
    return ts;
#endif
}

// ================================================================== Cemu-2.6 & real-HW safe sync
// Cemu 2.6 exports GX2DrawDone as void even though WUT declares BOOL.
// Never trust GX2DrawDone()'s return value: flush and enforce bounded timestamp retirement.
bool gx2_drain_completed(void) {
    if (!g_gx2.initialized) return true;
    g_gx2.frame_drains++;
    g_gx2.total_drains++;
    gx2_flush_staged_cpu_to_gpu_hook();
    GX2Flush();
    OSTime submitted = GX2GetLastSubmittedTimeStamp();
    gx2_note_flush_on_owner(submitted);
    if (submitted <= 0) return true;
    uint64_t timeout_ns = __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
                        ? GX2_WAIT_TS_TEARDOWN_NS : GX2_WAIT_TS_DEFAULT_NS;
    return gx2_wait_timestamp_bounded((uint64_t)submitted, timeout_ns, GX2_WAIT_SITE_DRAIN_COMPLETE);
}

// ================================================================== Cafe OS Core 0 GX2 owner + Async FIFO
// Wii U Cafe OS (gx2.rpl) and Cemu 2.6 bind the GX2 PM4 command ring to the thread/core
// that called GX2Init(). Running AcnhGx2Owner on Core 0 (WIIU_CORE_AUX) leaves Core 1's
// 2 MiB L2 cache 100% dedicated to AcnhMain while overlapping Guest CPU with GX2 replay!
typedef enum Gx2JobKind {
    GX2_JOB_SYNC_FN = 0,
    GX2_JOB_BATCH,
    GX2_JOB_FENCE,
    GX2_JOB_FLUSH,
    GX2_JOB_DESTROY_TEX,
    GX2_JOB_DESTROY_SMP,
    GX2_JOB_DESTROY_PROG,
    GX2_JOB_EVICT_TEX_RANGE,
    GX2_JOB_DESC_SYNC,
    GX2_JOB_PRESENT,
} Gx2JobKind;

#define GX2_FIFO_CAP 64u

typedef struct __attribute__((aligned(32))) Gx2FifoJob {
    Gx2JobKind kind;
    uint32_t   desc_tail; // Core 0 drains s_desc_ring up to desc_tail BEFORE running this job
    union {
        struct {
            void (*fn)(void *);
            void *arg;
            uint64_t seq;
        } sync_fn;
        struct {
            uint64_t handles[32];
            int      count;
            uint64_t seq;
        } batch;
        struct {
            uint64_t seq;
        } fence;
        struct {
            Gx2TexBackend *tex_backend;
        } destroy_tex;
        struct {
            void *smp_backend;
        } destroy_smp;
        struct {
            NvnProgram *prog;
        } destroy_prog;
        struct {
            uint64_t evict_base;
            uint64_t evict_end;
        } evict_tex;
        struct {
            NvnTexture *tex;
            int         crop[4];
            bool        has_crop;
        } present;
    } u;
} Gx2FifoJob;

typedef struct __attribute__((aligned(32))) Gx2FenceSlot {
    uint64_t      seq;
    OSTime        ts;
    volatile bool done;
} Gx2FenceSlot;

static Gx2FifoJob    s_fifo[GX2_FIFO_CAP];
static Gx2FenceSlot  s_fence_ts[64];
static uint64_t      s_fence_submitted_seq = 0ull;
static uint64_t      s_fence_retired_seq   = 0ull;
static uint64_t      s_sync_submit_seq     = 0ull;
static uint64_t      s_sync_done_seq       = 0ull;
static uint64_t      s_sync_running_seq    = 0ull;
static volatile bool s_owner_exited        = false;

// ================================================================== Core-0 Descriptor & Texture-Finalize Op Queue
// Zero-stall, FIFO-ordered ring buffer (4096 entries in static BSS) for ALL descriptor-pool
// mutations and texture/pool finalizations. Core 1 enqueues ops with a ~15 ns OSFastMutex
// (zero rpc_mtx traffic on the common path); every Gx2FifoJob snapshots s_desc_write into
// job.desc_tail, and Core 0 executes gx2_drain_desc_ops_to(job.desc_tail) right BEFORE
// executing each job — eliminating all Core-1 <-> Core-0 async descriptor/finalize races!
#define GX2_DESC_RING_CAP 4096u

typedef enum Gx2DescOpKind {
    DESC_OP_REG_TEX = 0,
    DESC_OP_REG_SMP,
    DESC_OP_FINALIZE_TEX,
    DESC_OP_FINALIZE_TEX_POOL,
    DESC_OP_FINALIZE_SMP_POOL,
} Gx2DescOpKind;

typedef struct Gx2DescOp {
    uint8_t      kind;
    uint8_t      has_view;
    int32_t      id;
    NvnDescPool *pool;
    union {
        struct {
            NvnTexture    *tex;
            NvnTextureView view;
        } reg_tex;
        struct {
            NvnSamplerDesc desc;
        } reg_smp;
        NvnTexture *tex;
    } u;
} Gx2DescOp;

static Gx2DescOp         s_desc_ring[GX2_DESC_RING_CAP];
static OSFastMutex       s_desc_lock;
static bool              s_desc_lock_inited = false;
static volatile uint32_t s_desc_write   __attribute__((aligned(32))) = 0u;
static volatile uint32_t s_desc_waiters = 0u;
static volatile uint32_t s_desc_read    __attribute__((aligned(32))) = 0u;

static inline uint32_t desc_ring_write_tail(void) {
    return __atomic_load_n(&s_desc_write, __ATOMIC_ACQUIRE);
}

// Cemu-2.6-safe & Espresso-safe Dekker SEQ_CST 32-bit exchange:
//   - On Cemu 2.6, standalone `sync` (hwsync) is JIT'd to a NOP, allowing Store-Load
//     reordering between Core 0 progress stores (s_desc_read, fifo_head, batch_done,
//     g_gx2_replaying) and waiter-count reads; rA==0 lwarx/stwcx. lowers to host
//     LOCK CMPXCHG / CASAL (full SC barrier).
//   - On real Espresso PPC32, lwsync releases prior work and sync orders the store
//     before subsequent waiter-count loads.
//   - Out-of-line (noinline) so all call sites emit zero inline barriers.
static __attribute__((noinline)) uint32_t gx2_xchg32_seqcst(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    uint32_t old;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   stwcx. %3, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   sync"
        : "=&r"(old), "+m"(*ptr)
        : "b"(ptr), "r"(val)
        : "cr0", "memory"
    );
    return old;
#else
    uint32_t old = __atomic_exchange_n(ptr, val, __ATOMIC_SEQ_CST);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return old;
#endif
}

static void gx2_desc_exec_op(const Gx2DescOp *op) {
    switch (op->kind) {
    case DESC_OP_REG_TEX:
        nvn_desc_apply_reg_tex(op->pool, op->id, op->u.reg_tex.tex,
                               op->has_view ? &op->u.reg_tex.view : NULL,
                               op->has_view != 0u);
        break;
    case DESC_OP_REG_SMP:
        nvn_desc_apply_reg_smp(op->pool, op->id, &op->u.reg_smp.desc);
        break;
    case DESC_OP_FINALIZE_TEX:
        nvn_desc_apply_finalize_tex(op->u.tex);
        break;
    case DESC_OP_FINALIZE_TEX_POOL:
        nvn_desc_apply_finalize_tex_pool(op->pool);
        break;
    case DESC_OP_FINALIZE_SMP_POOL:
        nvn_desc_apply_finalize_smp_pool(op->pool);
        break;
    default:
        break;
    }
}

static void gx2_drain_desc_ops_to(uint32_t target) {
    uint32_t r = s_desc_read;
    if (__builtin_expect((int32_t)(target - r) <= 0, 1)) return;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    while ((int32_t)(target - r) > 0) {
        const Gx2DescOp *op = &s_desc_ring[r & (GX2_DESC_RING_CAP - 1u)];
        gx2_desc_exec_op(op);
        r++;
    }
    (void)gx2_xchg32_seqcst(&s_desc_read, r);
    if (__builtin_expect(__atomic_load_n(&s_desc_waiters, __ATOMIC_ACQUIRE) > 0u, 0)) {
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        wiiu_cond_broadcast(g_gx2.rpc_done_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    }
}
static uint64_t     s_batch_submit_seq   = 0ull;
static uint64_t     s_batch_pub_seq      = 0ull;
static bool         s_batch_pub_inited   = false;
static uint32_t     s_low_draw_streak    = 0u;
static int          s_hw_swap_interval   = 1;

// Diagnostic only: serialize CPU frame production against actual GPU retirement.
static bool s_gfx_serial_present;
static bool s_gfx_serial_config_read;
static void read_gfx_serial_config(void) {
    if (s_gfx_serial_config_read) return;
    s_gfx_serial_config_read = true;
    FILE *f = fopen("/vol/external01/acnh_gfx_serial.txt", "rb");
    if (f) {
        s_gfx_serial_present = (fgetc(f) == '1');
        fclose(f);
    }
    LOG("[gx2/diag] serial_gpu_present=%u (SD acnh_gfx_serial.txt)\n",
        (unsigned)s_gfx_serial_present);
}

// Diagnostic only: let CPU replay consume a submitted batch before its producer
// continues. This does not flush GX2 or wait for GPU completion, and isolates
// deferred guest-memory reads from the separate serial-present experiment.
static bool s_gfx_submit_serial;
static bool s_gfx_submit_config_read;
static void read_gfx_submit_config(void) {
    if (s_gfx_submit_config_read) return;
    s_gfx_submit_config_read = true;
    FILE *f = fopen("/vol/external01/acnh_gfx_submit_serial.txt", "rb");
    if (f) {
        s_gfx_submit_serial = (fgetc(f) == '1');
        fclose(f);
    }
    LOG("[gx2/diag] serial_cpu_submit=%u (SD acnh_gfx_submit_serial.txt)\n",
        (unsigned)s_gfx_submit_serial);
}

// 576p TV color buffer (1024x576) + 100%-DRS direct HW scanout bypass + 1-pass Luma-FXAA present
// (both default ON; opt-out rollback via hw_scanout_576p=0 / enable_fxaa=0 in /vol/external01/acnh_mem.cfg).
static bool    s_hw_scanout_576p = true;
static bool    s_enable_fxaa     = true;
static bool    s_fxaa_active     = true;
static uint8_t s_fxaa_streak     = 0u;
static bool    s_hw_scanout_576p_config_read = false;

static bool parse_hw_scanout_576p_buf(const char *buf, bool default_val) {
    bool val = default_val;
    const char *p = buf;
    while (p && *p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        const char *line = p;
        while (*p && *p != '\n' && *p != '\r') p++;
        size_t len = (size_t)(p - line);
        if (len == 0u || line[0] == '#' || line[0] == ';') continue;
        const char *eq = NULL;
        for (size_t i = 0u; i < len; i++) {
            if (line[i] == '=') { eq = line + i; break; }
        }
        if (!eq) continue;
        size_t klen = (size_t)(eq - line);
        while (klen > 0u && (line[klen - 1u] == ' ' || line[klen - 1u] == '\t')) klen--;
        if (klen == 15u && strncmp(line, "hw_scanout_576p", 15u) == 0) {
            const char *v = eq + 1;
            size_t vlen = (size_t)((line + len) - v);
            while (vlen > 0u && (*v == ' ' || *v == '\t')) { v++; vlen--; }
            if (vlen > 0u) {
                val = (strtoul(v, NULL, 10) != 0ul);
            }
        }
    }
    return val;
}

static bool parse_enable_fxaa_buf(const char *buf, bool default_val) {
    bool val = default_val;
    const char *p = buf;
    while (p && *p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (!*p) break;
        const char *line = p;
        while (*p && *p != '\n' && *p != '\r') p++;
        size_t len = (size_t)(p - line);
        if (len == 0u || line[0] == '#' || line[0] == ';') continue;
        const char *eq = NULL;
        for (size_t i = 0u; i < len; i++) {
            if (line[i] == '=') { eq = line + i; break; }
        }
        if (!eq) continue;
        size_t klen = (size_t)(eq - line);
        while (klen > 0u && (line[klen - 1u] == ' ' || line[klen - 1u] == '\t')) klen--;
        if (klen == 11u && strncmp(line, "enable_fxaa", 11u) == 0) {
            const char *v = eq + 1;
            size_t vlen = (size_t)((line + len) - v);
            while (vlen > 0u && (*v == ' ' || *v == '\t')) { v++; vlen--; }
            if (vlen > 0u) {
                val = (strtoul(v, NULL, 10) != 0ul);
            }
        }
    }
    return val;
}

static void read_hw_scanout_576p_config(void) {
    if (s_hw_scanout_576p_config_read) return;
    s_hw_scanout_576p_config_read = true;
    s_hw_scanout_576p = true;
    s_enable_fxaa     = true;
    FILE *f = fopen("/vol/external01/acnh_mem.cfg", "rb");
    if (!f) f = fopen("acnh_mem.cfg", "rb");
    if (f) {
        char buf[1024];
        size_t n = fread(buf, 1u, sizeof(buf) - 1u, f);
        buf[n] = '\0';
        fclose(f);
        s_hw_scanout_576p = parse_hw_scanout_576p_buf(buf, true);
        s_enable_fxaa     = parse_enable_fxaa_buf(buf, true);
    }
    LOG("[gx2/cfg] hw_scanout_576p=%u (acnh_mem.cfg default=1)\n",
        (unsigned)s_hw_scanout_576p);
    LOG("[gx2/cfg] enable_fxaa=%u (acnh_mem.cfg default=1)\n",
        (unsigned)s_enable_fxaa);
}

bool gx2_hw_scanout_576p_enabled(void) {
    return g_gx2.hw_scanout_576p;
}

bool gx2_fxaa_enabled(void) {
    return g_gx2.enable_fxaa;
}

// ================================================================== 4-Level GPU Safe-Mode Circuit Breaker & Bounded Waits
static OSFastMutex       s_safe_mode_lock;
static bool              s_safe_mode_lock_inited  = false;
static volatile uint32_t s_gpu_safe_level         = GPU_SAFE_L0_NORMAL;
static uint32_t          s_gpu_fault_window_count = 0u;
static uint64_t          s_gpu_last_fault_ns      = 0ull;
static uint64_t          s_gpu_clean_since_ns     = 0ull;
static bool              s_gfx_submit_serial_cfg  = false;
static bool              s_in_gpu_recovery        = false; // Core-0 only re-entrancy guard

static inline void safe_mode_ensure_lock(void) {
    if (!s_safe_mode_lock_inited) {
        OSFastMutex_Init(&s_safe_mode_lock, "gx2_safe");
        s_safe_mode_lock_inited = true;
    }
}

uint32_t gx2_safe_mode_level(void) {
    return __atomic_load_n(&s_gpu_safe_level, __ATOMIC_ACQUIRE);
}

static void gx2_safe_mode_apply_locked(uint32_t level) {
    bool serial_sub = s_gfx_submit_serial_cfg || (level >= GPU_SAFE_L2_SERIAL_SUBMIT);
    __atomic_store_n(&s_gfx_submit_serial, serial_sub, __ATOMIC_RELEASE);
}

void gx2_safe_mode_record_fault(uint32_t site, uint64_t arg) {
    safe_mode_ensure_lock();
    uint64_t now = wiiu_time_ns();
    // Severe 2,000 ms GPU/FIFO hang timeouts escalate immediately; lighter faults escalate on >=2 within 10s.
    bool severe = (site >= GX2_WAIT_SITE_FENCE_FALLBACK && site <= GX2_WAIT_SITE_DRAIN_COMPLETE);

    OSFastMutex_Lock(&s_safe_mode_lock);
    s_gpu_clean_since_ns = 0ull;
    if (s_gpu_last_fault_ns != 0ull && now >= s_gpu_last_fault_ns &&
        (now - s_gpu_last_fault_ns) <= GX2_SAFE_FAULT_WINDOW_NS) {
        s_gpu_fault_window_count++;
    } else {
        s_gpu_fault_window_count = 1u;
    }
    s_gpu_last_fault_ns = now;

    uint32_t escalated_from = 0u;
    uint32_t escalated_to   = 0u;
    bool did_escalate = false;
    if (severe || s_gpu_fault_window_count >= 2u) {
        uint32_t cur = __atomic_load_n(&s_gpu_safe_level, __ATOMIC_RELAXED);
        if (cur < GPU_SAFE_L3_SERIAL_DRAW) {
            uint32_t next = cur + 1u;
            __atomic_store_n(&s_gpu_safe_level, next, __ATOMIC_RELEASE);
            s_gpu_fault_window_count = 0u;
            gx2_safe_mode_apply_locked(next);
            escalated_from = cur;
            escalated_to   = next;
            did_escalate   = true;
        }
    }
    OSFastMutex_Unlock(&s_safe_mode_lock);

    if (did_escalate) {
        gx2_telem_set_gpu_safe_level(escalated_to);
        gx2_telem_anom_add(ANOM_GPU_SAFEMODE_UP, 1u);
        gx2_telem_fdr_record(FDR_GPU_SAFEMODE_ENTER, FDR_SEV_WARN, site, escalated_to, arg);
        LOG("[gx2/safemode] ESCALATED L%u -> L%u (site=0x%08x arg=%llu)\n",
            escalated_from, escalated_to, site, (unsigned long long)arg);
    }
}

void gx2_safe_mode_on_present(void) {
    if (__builtin_expect(__atomic_load_n(&s_gpu_safe_level, __ATOMIC_ACQUIRE) == GPU_SAFE_L0_NORMAL, 1)) {
        return;
    }
    safe_mode_ensure_lock();
    uint64_t now = wiiu_time_ns();
    uint32_t prev_level = 0u;
    uint32_t new_level  = 0u;
    bool did_recover    = false;

    OSFastMutex_Lock(&s_safe_mode_lock);
    uint32_t cur = __atomic_load_n(&s_gpu_safe_level, __ATOMIC_RELAXED);
    if (cur > GPU_SAFE_L0_NORMAL) {
        if (s_gpu_clean_since_ns == 0ull) {
            s_gpu_clean_since_ns = now;
        } else if (now >= s_gpu_clean_since_ns &&
                   (now - s_gpu_clean_since_ns) >= GX2_SAFE_CLEAN_RECOVER_NS) {
            uint32_t next = cur - 1u;
            __atomic_store_n(&s_gpu_safe_level, next, __ATOMIC_RELEASE);
            s_gpu_clean_since_ns     = (next > GPU_SAFE_L0_NORMAL) ? now : 0ull;
            s_gpu_fault_window_count = 0u;
            gx2_safe_mode_apply_locked(next);
            prev_level  = cur;
            new_level   = next;
            did_recover = true;
        }
    }
    OSFastMutex_Unlock(&s_safe_mode_lock);

    if (did_recover) {
        gx2_telem_set_gpu_safe_level(new_level);
        gx2_telem_fdr_record(FDR_GPU_SAFEMODE_RECOVER, FDR_SEV_INFO, 0u, new_level, g_gx2.frame_count);
        LOG("[gx2/safemode] RECOVERED L%u -> L%u after 30s clean frames (frame=%llu)\n",
            prev_level, new_level, (unsigned long long)g_gx2.frame_count);
    }
}

void gx2_recover_from_gpu_fault_on_owner(uint32_t site) {
    if (!g_gx2.initialized) return;
    if (g_gx2.owner_thread && OSGetCurrentThread() != g_gx2.owner_thread) {
        __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
        return;
    }
    if (s_in_gpu_recovery) return;
    s_in_gpu_recovery = true;

    gx2_replay_end_active_pass();
    gx2_flush_staged_cpu_to_gpu_hook();
    GX2Flush();
    gx2_note_flush_on_owner(GX2GetLastSubmittedTimeStamp());
    GX2Invalidate(GX2_INVALIDATE_MODE_RECOVERY_ALL, NULL, 0u);
    gx2_restore_context_state();
    gx2_replay_invalidate_state_cache();
    __atomic_store_n(&g_gx2.gpu_faulted, false, __ATOMIC_RELEASE);

    OSTime ret_ts = GX2GetRetiredTimeStamp();
    gx2_telem_fdr_record(FDR_GPU_RECOVERY_OK, FDR_SEV_WARN, site,
                         gx2_safe_mode_level(), (uint64_t)(ret_ts > 0 ? ret_ts : 0));
    LOG("[gx2/recovery] GPU fault recovery OK on Core 0 (site=0x%08x safe=L%u retired=%lld)\n",
        site, gx2_safe_mode_level(), (long long)ret_ts);
    s_in_gpu_recovery = false;
}

bool gx2_wait_timestamp_bounded(uint64_t ts, uint64_t timeout_ns, uint32_t site) {
    if (!g_gx2.initialized || ts == 0ull) return true;
    OSTime target  = (OSTime)ts;
    OSTime retired = GX2GetRetiredTimeStamp();
    if (retired > 0) {
        gx2_telem_clock_set(ACNH_CLK_GPU_RETIRE, (uint64_t)retired);
    }
    if (retired >= target) return true;

#ifdef WIIU_MOCK_TIMER_FREQ
    // Standalone pthread mock advances s_mock_ts_retired inside GX2WaitTimeStamp().
    (void)timeout_ns;
    (void)site;
    GX2WaitTimeStamp(target);
    retired = GX2GetRetiredTimeStamp();
    if (retired > 0) {
        gx2_telem_clock_set(ACNH_CLK_GPU_RETIRE, (uint64_t)retired);
    }
    return retired >= target;
#else
    if (timeout_ns == 0ull) timeout_ns = GX2_WAIT_TS_DEFAULT_NS;
#ifdef __WIIU__
    // Wave W5.10: On Cemu (!g_gx2_is_real_wiiu), cold MoltenVK pipeline compilation on
    // scene entry (e.g. MainField's first 3,072-draw terrain-bake frame) can legitimately
    // pause GPU retirement ~2-5s; widen ONLY Cemu's default wait ceiling to 10s so nvnSyncWait()
    // never returns ALREADY_SIGNALED prematurely and corrupts one-shot terrain bake RTs.
    // Real Wii U hardware (g_gx2_is_real_wiiu == true) keeps the strict 2,000 ms hang ceiling!
    if (!g_gx2_is_real_wiiu && timeout_ns == GX2_WAIT_TS_DEFAULT_NS) {
        timeout_ns = GX2_WAIT_TS_CEMU_NS;
    }
#endif
    uint64_t t0           = wiiu_time_ns();
    OSTime   last_retired = retired;
    bool     flushed_once = false;
    for (;;) {
        retired = GX2GetRetiredTimeStamp();
        if (retired > last_retired) {
            last_retired = retired;
            if (retired > 0) {
                gx2_telem_clock_set(ACNH_CLK_GPU_RETIRE, (uint64_t)retired);
            }
        }
        if (retired >= target) return true;

        uint64_t now     = wiiu_time_ns();
        uint64_t elapsed = (now > t0) ? (now - t0) : 0ull;
        if (!flushed_once && elapsed >= 50000000ull &&
            g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread) {
            flushed_once = true;
            if (target > GX2GetLastSubmittedTimeStamp()) {
                gx2_flush_staged_cpu_to_gpu_hook();
                GX2Flush();
                gx2_note_flush_on_owner(GX2GetLastSubmittedTimeStamp());
            }
        }
        uint64_t eff_to  = timeout_ns;
        if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) ||
                             __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u, 0) &&
            eff_to > GX2_WAIT_TS_TEARDOWN_NS) {
            eff_to = GX2_WAIT_TS_TEARDOWN_NS;
        }
        if (elapsed >= eff_to) {
            gx2_telem_anomaly_report(FDR_GPU_TS_TIMEOUT, FDR_SEV_ERROR, ANOM_GPU_TS_TIMEOUT,
                                     site, (uint32_t)(ts & 0xFFFFFFFFu),
                                     (uint64_t)(retired > 0 ? retired : 0), false);
            LOG("[gx2/timeout] GPU timestamp wait timed out site=0x%08x target=%llu retired=%lld elapsed_ms=%llu\n",
                site, (unsigned long long)ts, (long long)retired,
                (unsigned long long)(elapsed / 1000000ULL));
            if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
                && __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u
#endif
                ) {
                gx2_safe_mode_record_fault(site, ts);
                if (g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread) {
                    gx2_recover_from_gpu_fault_on_owner(site);
                } else {
                    __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
                }
            }
            return false;
        }
#ifdef __WIIU__
        OSSleepTicks(OSMicrosecondsToTicks(100));
#else
        wiiu_sleep_ns(100000ULL);
#endif
    }
#endif
}

static float        s_last_cas_ubo[3][8];
static bool         s_cas_ubo_valid[3];
static volatile uint32_t s_flip_cb_count = 0u;
static uint64_t     s_pace_deadline_ns     = 0ull;
static uint64_t     s_prev_gpu_retire_ns   = 0ull;
static uint64_t     s_prev_flip_end_ns     = 0ull;
static bool         s_in_present_flip_wait = false;
static bool         s_flip_wait_had_flush  = false;
static bool         s_in_fifo_present      = false;
static bool         s_present_slot_released = false;
static bool         s_trimmed_for_3d       = false;
static uint32_t     s_sustained_3d_frames  = 0u;
static bool         s_load_hint_latched    = false;
#ifdef __WIIU__
static OSThread    *s_present_thread       = NULL;
static OSThread    *s_acnh_main_thread     = NULL;
static inline bool gx2_is_acnh_main_thread(void) {
    OSThread *cur   = OSGetCurrentThread();
    OSThread *amain = __atomic_load_n(&s_acnh_main_thread, __ATOMIC_ACQUIRE);
    return (amain != NULL && cur == amain);
}
static inline bool gx2_is_cpu_main_thread(void) {
    OSThread *cur   = OSGetCurrentThread();
    OSThread *amain = __atomic_load_n(&s_acnh_main_thread, __ATOMIC_ACQUIRE);
    OSThread *pres  = __atomic_load_n(&s_present_thread,   __ATOMIC_ACQUIRE);
    return (amain != NULL && cur == amain) || (pres != NULL && cur == pres);
}
static inline void gx2_account_cpu_wait_locked(uint64_t dt_ns) {
    OSThread *cur   = OSGetCurrentThread();
    OSThread *pres  = __atomic_load_n(&s_present_thread,   __ATOMIC_ACQUIRE);
    OSThread *amain = __atomic_load_n(&s_acnh_main_thread, __ATOMIC_ACQUIRE);
    if (amain != NULL && cur == amain) {
        g_gx2.cpu_main_wait_ns += dt_ns;
        extern void acnh_c1_record_wait_ns(uint64_t dt_ns) __attribute__((weak));
        if (acnh_c1_record_wait_ns) acnh_c1_record_wait_ns(dt_ns);
    } else if (pres != NULL && cur == pres) {
        g_gx2.cpu_rpc_wait_ns += dt_ns;
    }
}
#endif
void gx2_register_cpu_main_thread(void) {
#ifdef __WIIU__
    OSThread *cur = OSGetCurrentThread();
    if (cur && cur != g_gx2.owner_thread &&
        __atomic_load_n(&s_acnh_main_thread, __ATOMIC_RELAXED) != cur) {
        __atomic_store_n(&s_acnh_main_thread, cur, __ATOMIC_RELEASE);
    }
#endif
}
static inline void gx2_notify_amc_idle(void) {
#ifdef __WIIU__
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    {
        extern void t12_amc_notify_gx2_idle(void) __attribute__((weak));
        if (t12_amc_notify_gx2_idle) t12_amc_notify_gx2_idle();
    }
#endif
}

// Core-0 owner-thread-only flag tracking whether Core 0 ran a present or batch replay
// since the last idle notification (guarantees helpers that slept on g_gx2_replaying==1
// while g_gx2_fifo_pending==0 still get woken when Core 0 goes idle).
static bool s_gx2_need_idle_notify = false;

static inline bool gx2_clear_fifo_pending_locked(void) {
    bool was_pending = (__atomic_load_n(&g_gx2_fifo_pending, __ATOMIC_RELAXED) != 0u);
    bool need_notify = s_gx2_need_idle_notify || was_pending;
    if (was_pending) {
        __atomic_store_n(&g_gx2_fifo_pending, 0u, __ATOMIC_RELEASE);
    }
    s_gx2_need_idle_notify = false;
    return need_notify;
}

static inline void gx2_clear_fifo_pending_and_notify_idle(void) {
    if (gx2_clear_fifo_pending_locked()) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        gx2_notify_amc_idle();
    }
}

// 5-second rolling telemetry window (Core 0 only)
static uint64_t     s_5s_start_ns      = 0ull;
static uint32_t     s_5s_frames        = 0u;
static uint64_t     s_5s_draws_sum       = 0ull;
static uint64_t     s_5s_depth_draws_sum = 0ull;
static uint64_t     s_5s_passes_sum      = 0ull;
static uint64_t     s_5s_cpu_work_ns     = 0ull;
static uint64_t     s_5s_cpu_wait_ns     = 0ull;
static uint64_t     s_5s_rep_ns          = 0ull;
static uint64_t     s_5s_gpu_ns          = 0ull;
static float        s_5s_max_frame_ms    = 0.0f;
static uint32_t     s_5s_prev_c1_act_k   = 0u;
static uint32_t     s_5s_prev_c1_act_f   = 0u;

// 8 quantized Latte-tile-aligned DRS steps (exact 64x36 increments on 1024x576; exact integers on 512x288)
#define DRS_STEP_COUNT         8u
#define DRS_ISLAND_EMERG_STEP  0u // 0.5625f (576x324, 31.64% pixels; rain/night/5-star outdoor >=700 draws, ema>28.5ms x6)
#define DRS_PANIC_STEP         1u // 0.625f  (640x360, 39.06% pixels; emergency panic floor for <700 draws)
#define DRS_MIN_AUTO_STEP      2u // 0.6875f (704x396, 47.27% pixels; outdoor Island >=600 draws auto floor)
#define DRS_ISLAND_STEP        3u // 0.75f   (768x432, 56.25% pixels; preemptive outdoor Island >=800 draws start)
#define DRS_INTERIOR_AUTO_STEP 5u // 0.875f  (896x504, 76.56% pixels; Airport/interiors <600 draws auto floor)
#define DRS_MAX_STEP           (DRS_STEP_COUNT - 1u)
static const float s_drs_steps[DRS_STEP_COUNT] = {
    0.5625f,  // 576x324  (56.25% heavy outdoor emergency step; 576 = 9x64, 324 = 9x36; 288x162 on 512x288)
    0.625f,   // 640x360  (62.50% panic step; 640 = 10x64, 360 = 10x36)
    0.6875f,  // 704x396  (68.75%; 704 = 11x64, 396 = 11x36)
    0.75f,    // 768x432  (75.00%)
    0.8125f,  // 832x468  (81.25%)
    0.875f,   // 896x504  (87.50%)
    0.9375f,  // 960x540  (93.75%)
    1.0f      // 1024x576 (100.00%)
};
static float s_drs_cpu_ema_ms  = 0.0f;
static float s_drs_pending_cpu = -1.0f;

// Safe PPC32 rA=0 atomic add/sub (avoids Cemu 2.6 lwarx/stwcx. rA!=0 JIT hazard)
static inline void gx2_atomic_add_u32(volatile uint32_t *ptr, int32_t delta) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   add    %0, %0, %3\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        : "=&r"(tmp), "+m"(*ptr)
        : "r"(ptr), "r"(delta)
        : "cc", "memory");
#else
    __atomic_add_fetch(ptr, (uint32_t)delta, __ATOMIC_RELAXED);
#endif
}

// Lock-free tear-free 64-bit monotonic sequence load/store on 32-bit PowerPC (zero lwarx, zero libatomic)
static inline void seq64_store(volatile uint32_t *hi_pre, volatile uint32_t *lo,
                               volatile uint32_t *hi_post, uint64_t val) {
    uint32_t nh = (uint32_t)(val >> 32);
    uint32_t nl = (uint32_t)val;
    if (__builtin_expect(*hi_pre != nh, 0)) {
        *hi_pre = nh;
#ifdef __WIIU__
        __asm__ __volatile__("lwsync" ::: "memory");
#else
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
        *lo = nl;
#ifdef __WIIU__
        __asm__ __volatile__("lwsync" ::: "memory");
#else
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
        *hi_post = nh;
    } else {
#ifdef __WIIU__
        __asm__ __volatile__("lwsync" ::: "memory");
#else
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
        *lo = nl;
    }
}

// Dekker SEQ_CST variant of seq64_store for batch_done publication before reading
// batch_waiters/fifo_tail. Uses gx2_xchg32_seqcst on the final publishing 32-bit word
// (*lo on the common hi-unchanged path, *hi_post on 32-bit carry) so Core 0 writes ONLY
// its own cacheline (zero write-stealing of Core 1's batch_waiters line) while issuing
// a true LOCK CMPXCHG/CASAL + sync barrier on Cemu 2.6 & Espresso.
static inline void seq64_store_seqcst(volatile uint32_t *hi_pre, volatile uint32_t *lo,
                                      volatile uint32_t *hi_post, uint64_t val) {
    uint32_t nh = (uint32_t)(val >> 32);
    uint32_t nl = (uint32_t)val;
    if (__builtin_expect(*hi_pre != nh, 0)) {
        *hi_pre = nh;
#ifdef __WIIU__
        __asm__ __volatile__("lwsync" ::: "memory");
#else
        __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
        *lo = nl;
        (void)gx2_xchg32_seqcst(hi_post, nh);
    } else {
        (void)gx2_xchg32_seqcst(lo, nl);
    }
}

static inline uint64_t seq64_load(const volatile uint32_t *hi_pre, const volatile uint32_t *lo,
                                  const volatile uint32_t *hi_post) {
    for (;;) {
        uint32_t h2 = *hi_post;
#ifdef __WIIU__
        __asm__ __volatile__("lwsync" ::: "memory");
#else
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
        uint32_t l  = *lo;
#ifdef __WIIU__
        __asm__ __volatile__("lwsync" ::: "memory");
#else
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
        uint32_t h1 = *hi_pre;
        if (__builtin_expect(h1 == h2, 1)) {
            return ((uint64_t)h1 << 32) | (uint64_t)l;
        }
    }
}

static void gx2_flip_event_cb(GX2EventType type, void *user_data) {
    (void)type;
    (void)user_data;
    __atomic_store_n(&s_flip_cb_count, __atomic_load_n(&s_flip_cb_count, __ATOMIC_RELAXED) + 1u, __ATOMIC_RELEASE);
    if (g_gx2.rpc_req_cv) {
        wiiu_cond_signal(g_gx2.rpc_req_cv);
    }
}

static void gx2_device_init_on_owner(void);
#ifndef __WIIU__
static void gx2_device_shutdown_on_owner(void);
#else
static void gx2_fg_release_and_park_on_owner(void);
#endif
static void flush_on_owner(void *arg);

#ifdef __WIIU__
// Parks non-owner guest threads cleanly while foreground is released (e.g. HOME Menu open).
// Returns false immediately if shutdown or kernel unwind has started. Caller must hold ZERO GX2 locks.
static inline bool gx2_wait_foreground_or_exit(void) {
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) ||
                         __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0, 0)) {
        return false;
    }
    if (__builtin_expect(__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u &&
                         __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) == 0u, 1)) {
        return true;
    }
    if (g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread) {
        return !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED);
    }
    if (!g_gx2.rpc_mtx || !g_gx2.fg_resume_cv) {
        return false;
    }
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    while ((__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u ||
            __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) != 0u) &&
           !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
           __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0) {
        wiiu_cond_timedwait_ns(g_gx2.fg_resume_cv, g_gx2.rpc_mtx, 50000000ull);
    }
    bool ok = !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
              __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0;
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
    return ok;
}
#endif

static inline void fifo_publish_tail_with_desc_locked(uint32_t desc_tail) {
    s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)].desc_tail = desc_tail;
    uint32_t next_tail = g_gx2.fifo_tail + 1u;
    __atomic_store_n(&g_gx2_fifo_pending, 1u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_gx2.fifo_tail, next_tail, __ATOMIC_RELEASE);
    if (__atomic_load_n(&g_gx2.owner_sleeping, __ATOMIC_ACQUIRE) != 0u) {
        wiiu_cond_signal(g_gx2.rpc_req_cv);
    }
}

static inline void fifo_publish_tail_locked(void) {
    fifo_publish_tail_with_desc_locked(desc_ring_write_tail());
}

static void fifo_wait_space_locked(void) {
    uint32_t head = __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE);
    if ((g_gx2.fifo_tail - head) < GX2_FIFO_CAP) return;
    uint64_t tw0 = wiiu_time_ns();
    __atomic_fetch_add(&g_gx2.fifo_waiters, 1u, __ATOMIC_SEQ_CST);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#ifdef __WIIU__
    bool rpc_is_main = gx2_is_acnh_main_thread();
    if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
    gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
    bool timed_out = false;
    while ((g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) >= GX2_FIFO_CAP &&
           !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
           && __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
           ) {
        uint64_t now     = wiiu_time_ns();
#ifdef __WIIU__
        if (__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u ||
            __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) != 0u) {
            tw0 = now;
            wiiu_cond_timedwait_ns(g_gx2.fg_resume_cv, g_gx2.rpc_mtx, 50000000ull);
            continue;
        }
#endif
        uint64_t elapsed = (now > tw0) ? (now - tw0) : 0ull;
        if (elapsed >= GX2_FIFO_WAIT_TIMEOUT_NS) {
            timed_out = true;
            break;
        }
        uint64_t rem = GX2_FIFO_WAIT_TIMEOUT_NS - elapsed;
        if (rem > 250000000ULL) rem = 250000000ULL;
        wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, rem);
    }
#ifdef __WIIU__
    if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
    gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
    __atomic_fetch_sub(&g_gx2.fifo_waiters, 1u, __ATOMIC_SEQ_CST);
    uint64_t dt = wiiu_time_ns() - tw0;
#ifdef __WIIU__
    gx2_account_cpu_wait_locked(dt);
    wiiu_twin_note_fifo_pending_wait((uint32_t)(dt / 1000ull));
#else
    g_gx2.cpu_rpc_wait_ns += dt;
#endif
    if (timed_out) {
        uint32_t depth = g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE);
        __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
        gx2_telem_anomaly_report(FDR_GPU_FIFO_TIMEOUT, FDR_SEV_ERROR, ANOM_GPU_FIFO_TIMEOUT,
                                 GX2_WAIT_SITE_FIFO_SPACE, depth, dt, false);
        gx2_safe_mode_record_fault(GX2_WAIT_SITE_FIFO_SPACE, dt);
        LOG("[gx2/timeout] FIFO wait timed out depth=%u elapsed_ms=%llu\n",
            depth, (unsigned long long)(dt / 1000000ULL));
    }
}

static void gx2_desc_wait_drain(uint32_t target) {
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return;
    }
    if ((int32_t)(target - __atomic_load_n(&s_desc_read, __ATOMIC_ACQUIRE)) > 0) {
        fifo_wait_space_locked();
        if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
            (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) < GX2_FIFO_CAP) {
            Gx2FifoJob *slot = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
            slot->kind       = GX2_JOB_DESC_SYNC;
            fifo_publish_tail_locked();
        }
    }
    if ((int32_t)(target - __atomic_load_n(&s_desc_read, __ATOMIC_ACQUIRE)) > 0 &&
        !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
        uint64_t tw0 = wiiu_time_ns();
        __atomic_fetch_add(&s_desc_waiters, 1u, __ATOMIC_SEQ_CST);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#ifdef __WIIU__
        bool rpc_is_main = gx2_is_acnh_main_thread();
        if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
        gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
        bool timed_out = false;
        while ((int32_t)(target - __atomic_load_n(&s_desc_read, __ATOMIC_ACQUIRE)) > 0 &&
               !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
               && __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
               ) {
            uint64_t now     = wiiu_time_ns();
#ifdef __WIIU__
            if (__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u ||
                __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) != 0u) {
                tw0 = now;
                wiiu_cond_timedwait_ns(g_gx2.fg_resume_cv, g_gx2.rpc_mtx, 50000000ull);
                continue;
            }
#endif
            uint64_t elapsed = (now > tw0) ? (now - tw0) : 0ull;
            uint64_t fifo_to =
#ifdef __WIIU__
                (!g_gx2_is_real_wiiu) ? GX2_FIFO_WAIT_CEMU_NS : GX2_FIFO_WAIT_TIMEOUT_NS;
#else
                GX2_FIFO_WAIT_TIMEOUT_NS;
#endif
            if (elapsed >= fifo_to) {
                timed_out = true;
                break;
            }
            uint64_t rem = fifo_to - elapsed;
            if (rem > 250000000ULL) rem = 250000000ULL;
            wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, rem);
        }
#ifdef __WIIU__
        if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
        gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
        __atomic_fetch_sub(&s_desc_waiters, 1u, __ATOMIC_SEQ_CST);
        uint64_t dt = wiiu_time_ns() - tw0;
#ifdef __WIIU__
        gx2_account_cpu_wait_locked(dt);
        wiiu_twin_note_fifo_pending_wait((uint32_t)(dt / 1000ull));
#else
        g_gx2.cpu_rpc_wait_ns += dt;
#endif
        if (timed_out) {
            __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
            gx2_telem_anomaly_report(FDR_GPU_FIFO_TIMEOUT, FDR_SEV_ERROR, ANOM_GPU_FIFO_TIMEOUT,
                                     GX2_WAIT_SITE_DESC_DRAIN, target, dt, false);
            gx2_safe_mode_record_fault(GX2_WAIT_SITE_DESC_DRAIN, dt);
        }
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
}

static void gx2_desc_enqueue(const Gx2DescOp *op) {
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) {
        return;
    }
#ifdef __WIIU__
    if (__builtin_expect(!gx2_wait_foreground_or_exit(), 0)) {
        return;
    }
#endif
    if (!g_gx2.initialized || !g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) {
            return;
        }
        if (g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread) {
            gx2_drain_desc_ops_to(desc_ring_write_tail());
        }
        gx2_desc_exec_op(op);
        return;
    }
    for (;;) {
        OSFastMutex_Lock(&s_desc_lock);
        if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) {
            OSFastMutex_Unlock(&s_desc_lock);
            return;
        }
        if (!g_gx2.initialized || !g_gx2.owner_thread) {
            OSFastMutex_Unlock(&s_desc_lock);
            if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) {
                return;
            }
            gx2_desc_exec_op(op);
            return;
        }
        uint32_t w = s_desc_write;
        uint32_t r = __atomic_load_n(&s_desc_read, __ATOMIC_ACQUIRE);
        if (__builtin_expect((w - r) < GX2_DESC_RING_CAP, 1)) {
            s_desc_ring[w & (GX2_DESC_RING_CAP - 1u)] = *op;
            __atomic_store_n(&s_desc_write, w + 1u, __ATOMIC_RELEASE);
            OSFastMutex_Unlock(&s_desc_lock);
            return;
        }
        OSFastMutex_Unlock(&s_desc_lock);
        gx2_desc_wait_drain(w);
#ifdef __WIIU__
        if (__builtin_expect(__atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0, 0)) {
            return;
        }
#endif
    }
}

void backend_desc_reg_tex(NvnDescPool *pool, int id, NvnTexture *tex,
                          const NvnTextureView *view, bool has_view) {
    Gx2DescOp op;
    memset(&op, 0, sizeof op);
    op.kind          = DESC_OP_REG_TEX;
    op.has_view      = (has_view && view) ? 1u : 0u;
    op.id            = id;
    op.pool          = pool;
    op.u.reg_tex.tex = tex;
    if (op.has_view) op.u.reg_tex.view = *view;
    gx2_desc_enqueue(&op);
}

void backend_desc_reg_smp(NvnDescPool *pool, int id, const NvnSamplerDesc *src) {
    if (!src) return;
    Gx2DescOp op;
    memset(&op, 0, sizeof op);
    op.kind = DESC_OP_REG_SMP;
    op.id   = id;
    op.pool = pool;
    memcpy(&op.u.reg_smp.desc, src, offsetof(NvnSamplerDesc, backend));
    gx2_desc_enqueue(&op);
}

void backend_desc_finalize_tex(NvnTexture *tex) {
    if (!tex) return;
    Gx2DescOp op;
    memset(&op, 0, sizeof op);
    op.kind  = DESC_OP_FINALIZE_TEX;
    op.u.tex = tex;
    gx2_desc_enqueue(&op);
}

void backend_desc_finalize_tex_pool(NvnDescPool *pool) {
    if (!pool) return;
    Gx2DescOp op;
    memset(&op, 0, sizeof op);
    op.kind = DESC_OP_FINALIZE_TEX_POOL;
    op.pool = pool;
    gx2_desc_enqueue(&op);
}

void backend_desc_finalize_smp_pool(NvnDescPool *pool) {
    if (!pool) return;
    Gx2DescOp op;
    memset(&op, 0, sizeof op);
    op.kind = DESC_OP_FINALIZE_SMP_POOL;
    op.pool = pool;
    gx2_desc_enqueue(&op);
}

void gx2_exec_on_owner(void (*fn)(void *), void *arg) {
    if (!fn) return;
    if (g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_drain_desc_ops_to(desc_ring_write_tail());
        fn(arg);
        return;
    }
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) {
        return;
    }
#ifdef __WIIU__
    if (__builtin_expect(!gx2_wait_foreground_or_exit(), 0)) {
        return;
    }
#endif
    if (!g_gx2.initialized || !g_gx2.owner_thread) {
        fn(arg);
        return;
    }
    uint64_t tw0 = wiiu_time_ns();

    wiiu_mutex_lock(g_gx2.rpc_mtx);
    if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return;
    }
    fifo_wait_space_locked();
    if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) ||
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) >= GX2_FIFO_CAP) {
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return;
    }
    uint64_t my_sync_seq = ++s_sync_submit_seq;
    Gx2FifoJob *slot     = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
    slot->kind           = GX2_JOB_SYNC_FN;
    slot->u.sync_fn.fn   = fn;
    slot->u.sync_fn.arg  = arg;
    slot->u.sync_fn.seq  = my_sync_seq;
    fifo_publish_tail_locked();

#ifdef __WIIU__
    bool rpc_is_main = gx2_is_acnh_main_thread();
    if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
    gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
    // Wait with 50 ms timed waits until Core 0 finishes my_sync_seq (or exits).
    // If rpc_shutdown or g_rt_unwind fires while Core 0 has NOT claimed my_sync_seq yet
    // (s_sync_running_seq != my_sync_seq), Core 0 will skip fn(arg) under rpc_mtx, so we can
    // exit cleanly with zero stack-use-after-return; if Core 0 IS actively running my_sync_seq,
    // wait until it finishes (or s_owner_exited) so caller stack `arg` stays valid.
#ifdef __WIIU__
    bool sync_waited = false;
#endif
    while (s_sync_done_seq < my_sync_seq &&
           !s_owner_exited &&
           __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u) {
        bool stop_req = __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
            || (__atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0)
#endif
            ;
        if (stop_req && s_sync_running_seq != my_sync_seq) {
            break;
        }
#ifdef __WIIU__
        sync_waited = true;
#endif
        wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, 50000000ull);
    }
#ifdef __WIIU__
    if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
    gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
#ifdef __WIIU__
    {
        uint64_t dt_sync = wiiu_time_ns() - tw0;
        gx2_account_cpu_wait_locked(dt_sync);
        if (sync_waited) {
            wiiu_twin_note_fifo_pending_wait((uint32_t)(dt_sync / 1000ull));
        }
    }
#else
    g_gx2.cpu_rpc_wait_ns += wiiu_time_ns() - tw0;
#endif
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
}

void gx2_enqueue_batch(const uint64_t *handles, int count) {
    if (!handles || count <= 0) return;
    if (count == 1 && !handles[0]) return;
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) return;
#ifdef __WIIU__
    if (__builtin_expect(!gx2_wait_foreground_or_exit(), 0)) return;
#endif
    if (!g_gx2.initialized || !g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        if (g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread) {
            gx2_drain_desc_ops_to(desc_ring_write_tail());
        }
        // No asynchronous consumer can race this path, but its nested command lists
        // still need their lifetime/last-used accounting before execution.
        uint64_t bseq = backend_batch_submit_seq();
        nvn_cmdbuf_on_submit(handles, count, bseq ? bseq : 1ull);
        __atomic_store_n(&g_gx2_replaying, 1u, __ATOMIC_RELEASE);
#ifdef __WIIU__
        __atomic_store_n(&g_gx2_fifo_pending, 1u, __ATOMIC_RELEASE);
#endif
        __asm__ __volatile__("" ::: "memory");
        gx2_replay_execute_batch_direct(handles, count);
        __asm__ __volatile__("" ::: "memory");
        __atomic_store_n(&g_gx2_replaying, 0u, __ATOMIC_RELEASE);
#ifdef __WIIU__
        s_gx2_need_idle_notify = true;
        if (g_gx2.fifo_head == __atomic_load_n(&g_gx2.fifo_tail, __ATOMIC_ACQUIRE)) {
            if (g_gx2.rpc_mtx) {
                wiiu_mutex_lock(g_gx2.rpc_mtx);
                if (g_gx2.fifo_head == g_gx2.fifo_tail) {
                    gx2_clear_fifo_pending_and_notify_idle();
                }
                wiiu_mutex_unlock(g_gx2.rpc_mtx);
            } else {
                gx2_clear_fifo_pending_and_notify_idle();
            }
        } else {
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
        }
#endif
        return;
    }
    int pos = 0;
#ifdef __WIIU__
    const bool _c1_sub = gx2_is_acnh_main_thread();
#endif
    while (pos < count) {
        int chunk = count - pos;
        if (chunk > 32) chunk = 32;
        uint32_t desc_tail;
        uint64_t bseq;
        // Phase 1: reserve the exact monotonic batch sequence and snapshot desc_tail under
        // rpc_mtx, then release rpc_mtx BEFORE nvn_cmdbuf_on_submit() so Core 0 wakeups and
        // other RPC callers never stall behind cmdbuf stamping and rpc_mtx/s_overflow_lock
        // are never nested. Snapshotting desc_tail here ensures later concurrent desc ops
        // are never drained ahead of this batch.
        {
#ifdef __WIIU__
            ACNH_C1_BEGIN();
#endif
            wiiu_mutex_lock(g_gx2.rpc_mtx);
            if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
                wiiu_mutex_unlock(g_gx2.rpc_mtx);
                return;
            }
            desc_tail = desc_ring_write_tail();
            if (__builtin_expect(!s_batch_pub_inited, 0)) {
                uint64_t cur_bseq = seq64_load(&g_gx2.batch_submit_hi_pre, &g_gx2.batch_submit_lo,
                                               &g_gx2.batch_submit_hi_post);
                s_batch_submit_seq = cur_bseq;
                s_batch_pub_seq    = cur_bseq;
                s_batch_pub_inited = true;
            }
            bseq = ++s_batch_submit_seq;
            seq64_store(&g_gx2.batch_submit_hi_pre, &g_gx2.batch_submit_lo,
                        &g_gx2.batch_submit_hi_post, bseq);
            wiiu_mutex_unlock(g_gx2.rpc_mtx);

            // Phase 2: pin the complete CALL/JUMP graph and fence batch_seqs outside rpc_mtx,
            // strictly BEFORE the release-store exposes this batch to Core 0 and trim_overflow.
            nvn_cmdbuf_on_submit(handles + pos, chunk, bseq);
#ifdef __WIIU__
            if (_c1_sub) ACNH_C1_END(ACNH_C1_SUB);
#endif
        }

        // Phase 3: publish to s_fifo in strict monotonic bseq order so batch_done_seq stays
        // monotonic even with concurrent producer threads.
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        while (s_batch_pub_seq + 1ull != bseq &&
               !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
               && !s_owner_exited &&
               __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
               __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
               ) {
#ifdef __WIIU__
            wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, 50000000ull);
#else
            wiiu_cond_wait(g_gx2.rpc_done_cv, g_gx2.rpc_mtx);
#endif
        }
        if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
            && !s_owner_exited &&
            __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
            __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
            ) {
            fifo_wait_space_locked();
        }
        if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
            || s_owner_exited ||
            __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) != 0u ||
            __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) != 0
#endif
            ) {
            wiiu_cond_broadcast(g_gx2.rpc_done_cv);
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
            return;
        }
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
        if ((g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) >= GX2_FIFO_CAP) {
            // Bounded FIFO wait timed out: advance s_batch_pub_seq so peer producers never deadlock.
            s_batch_pub_seq = bseq;
            wiiu_cond_broadcast(g_gx2.rpc_done_cv);
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
            return;
        }
#endif
        {
#ifdef __WIIU__
            ACNH_C1_BEGIN();
#endif
            Gx2FifoJob *slot     = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
            slot->kind           = GX2_JOB_BATCH;
            slot->u.batch.count  = chunk;
            slot->u.batch.seq    = bseq;
            if (chunk == 1) {
                slot->u.batch.handles[0] = handles[pos];
            } else {
                memcpy(slot->u.batch.handles, handles + pos, (size_t)chunk * sizeof(uint64_t));
            }
            s_batch_pub_seq      = bseq;
            fifo_publish_tail_with_desc_locked(desc_tail);
            if (__builtin_expect(s_batch_submit_seq > bseq, 0)) {
                wiiu_cond_broadcast(g_gx2.rpc_done_cv);
            }
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
#ifdef __WIIU__
            if (_c1_sub) ACNH_C1_END(ACNH_C1_SUB);
#endif
        }
        // The owner needs rpc_mtx to wake waiters, so never wait while holding
        // the producer lock. Wait for this exact batch, not later GPU work.
        if (__atomic_load_n(&s_gfx_submit_serial, __ATOMIC_ACQUIRE)) backend_wait_batch_seq(bseq);
        pos += chunk;
    }
}

uint64_t backend_batch_submit_seq(void) {
    if (!g_gx2.initialized) return 0ull;
    return seq64_load(&g_gx2.batch_submit_hi_pre, &g_gx2.batch_submit_lo,
                      &g_gx2.batch_submit_hi_post);
}

uint64_t backend_batch_done_seq(void) {
    if (!g_gx2.initialized) return ~0ull;
    return seq64_load(&g_gx2.batch_done_hi_pre, &g_gx2.batch_done_lo,
                      &g_gx2.batch_done_hi_post);
}

void backend_wait_batch_seq(uint64_t seq) {
    if (!g_gx2.initialized || !g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) return;
    // Fast lock-free exit if already completed
    uint64_t sub_now = backend_batch_submit_seq();
    uint64_t target  = (seq > sub_now) ? sub_now : seq;
    if (backend_batch_done_seq() >= target) return;

    wiiu_mutex_lock(g_gx2.rpc_mtx);
    sub_now = backend_batch_submit_seq();
    target  = (seq > sub_now) ? sub_now : seq;
    if (backend_batch_done_seq() < target && !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
        uint64_t tw0 = wiiu_time_ns();
        __atomic_fetch_add(&g_gx2.batch_waiters, 1u, __ATOMIC_SEQ_CST);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#ifdef __WIIU__
        bool rpc_is_main = gx2_is_acnh_main_thread();
        if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
        gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
        bool timed_out = false;
        while (backend_batch_done_seq() < target &&
               !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
               && __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
               ) {
            uint64_t now     = wiiu_time_ns();
#ifdef __WIIU__
            if (__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u ||
                __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) != 0u) {
                tw0 = now;
                wiiu_cond_timedwait_ns(g_gx2.fg_resume_cv, g_gx2.rpc_mtx, 50000000ull);
                continue;
            }
#endif
            uint64_t elapsed = (now > tw0) ? (now - tw0) : 0ull;
            uint64_t fifo_to =
#ifdef __WIIU__
                (!g_gx2_is_real_wiiu) ? GX2_FIFO_WAIT_CEMU_NS : GX2_FIFO_WAIT_TIMEOUT_NS;
#else
                GX2_FIFO_WAIT_TIMEOUT_NS;
#endif
            if (elapsed >= fifo_to) {
                timed_out = true;
                break;
            }
            uint64_t rem = fifo_to - elapsed;
            if (rem > 250000000ULL) rem = 250000000ULL;
            wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, rem);
        }
#ifdef __WIIU__
        if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
        gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
        __atomic_fetch_sub(&g_gx2.batch_waiters, 1u, __ATOMIC_SEQ_CST);
        uint64_t dt = wiiu_time_ns() - tw0;
#ifdef __WIIU__
        gx2_account_cpu_wait_locked(dt);
        wiiu_twin_note_fifo_pending_wait((uint32_t)(dt / 1000ull));
#else
        g_gx2.cpu_rpc_wait_ns += dt;
#endif
        if (timed_out) {
            __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
            gx2_telem_anomaly_report(FDR_GPU_FIFO_TIMEOUT, FDR_SEV_ERROR, ANOM_GPU_FIFO_TIMEOUT,
                                     GX2_WAIT_SITE_BATCH_WAIT, (uint32_t)(target & 0xFFFFFFFFu), dt, false);
            gx2_safe_mode_record_fault(GX2_WAIT_SITE_BATCH_WAIT, target);
            LOG("[gx2/timeout] backend_wait_batch_seq timed out target=%llu done=%llu elapsed_ms=%llu\n",
                (unsigned long long)target, (unsigned long long)backend_batch_done_seq(),
                (unsigned long long)(dt / 1000000ULL));
        }
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
}

void gx2_enqueue_destroy_tex(Gx2TexBackend *b) {
    if (!b) return;
#ifdef __WIIU__
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) return;
#endif
    if (!g_gx2.initialized || !g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_destroy_tex_backend_on_owner(b);
        return;
    }
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    fifo_wait_space_locked();
    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) < GX2_FIFO_CAP) {
        Gx2FifoJob *slot = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
        slot->kind                    = GX2_JOB_DESTROY_TEX;
        slot->u.destroy_tex.tex_backend = b;
        fifo_publish_tail_locked();
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return;
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
#ifndef __WIIU__
    gx2_destroy_tex_backend_on_owner(b);
#endif
}

void gx2_enqueue_destroy_sampler(void *sb) {
    if (!sb) return;
#ifdef __WIIU__
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) return;
#endif
    if (!g_gx2.initialized || !g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_destroy_sampler_backend_on_owner(sb);
        return;
    }
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    fifo_wait_space_locked();
    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) < GX2_FIFO_CAP) {
        Gx2FifoJob *slot = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
        slot->kind                    = GX2_JOB_DESTROY_SMP;
        slot->u.destroy_smp.smp_backend = sb;
        fifo_publish_tail_locked();
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return;
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
#ifndef __WIIU__
    gx2_destroy_sampler_backend_on_owner(sb);
#endif
}

void gx2_enqueue_destroy_program(NvnProgram *prog) {
    if (!prog) return;
#ifdef __WIIU__
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) return;
#endif
    if (!g_gx2.initialized || !g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_shaders_forget_program(prog);
        gx2_replay_forget_program(prog);
        free(prog);
        return;
    }
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    fifo_wait_space_locked();
    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) < GX2_FIFO_CAP) {
        Gx2FifoJob *slot = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
        slot->kind               = GX2_JOB_DESTROY_PROG;
        slot->u.destroy_prog.prog = prog;
        fifo_publish_tail_locked();
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return;
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
#ifndef __WIIU__
    free(prog);
#endif
}

void backend_program_destroyed(NvnProgram *prog) {
    gx2_enqueue_destroy_program(prog);
}

bool gx2_enqueue_evict_tex_range(uint64_t base, uint64_t end) {
    if (end <= base) return true;
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) {
        return false;
    }
#ifdef __WIIU__
    if (__builtin_expect(!gx2_wait_foreground_or_exit(), 0)) {
        return false;
    }
#endif
    if (!g_gx2.initialized || !g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        if (g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread) {
            gx2_drain_desc_ops_to(desc_ring_write_tail());
        }
        gx2_tex_evict_guest_range_on_owner(base, end);
        return true;
    }
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) ||
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) >= GX2_FIFO_CAP) {
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return false;
    }
    Gx2FifoJob *slot             = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
    slot->kind                   = GX2_JOB_EVICT_TEX_RANGE;
    slot->u.evict_tex.evict_base = base;
    slot->u.evict_tex.evict_end  = end;
    fifo_publish_tail_locked();
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
    return true;
}

void gx2_pump_owner_queue(uint64_t wait_ns) {
    // GX2 is owned by dedicated Core 0 AcnhGx2Owner thread; Core 1 main() sleeps so
    // AcnhMain gets 100% of Core 1 and its 2 MiB L2 cache.
    if (wait_ns) wiiu_sleep_ns(wait_ns);
}

// Executes a non-present FIFO job on Core 0 without holding rpc_mtx (zero mutex traffic on
// batch/flush/destroy jobs when no waiter is blocked!).
static void gx2_owner_exec_non_present_job(const Gx2FifoJob *job) {
    bool shutting_down = __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED);
#ifdef __WIIU__
    if (shutting_down) {
        // Advance s_desc_read without touching GX2/MEM1 so any waiting producer unblocks cleanly.
        if ((int32_t)(job->desc_tail - s_desc_read) > 0) {
            (void)gx2_xchg32_seqcst(&s_desc_read, job->desc_tail);
            if (__atomic_load_n(&s_desc_waiters, __ATOMIC_ACQUIRE) > 0u) {
                wiiu_mutex_lock(g_gx2.rpc_mtx);
                wiiu_cond_broadcast(g_gx2.rpc_done_cv);
                wiiu_mutex_unlock(g_gx2.rpc_mtx);
            }
        }
    } else {
        gx2_drain_desc_ops_to(job->desc_tail);
    }
#else
    gx2_drain_desc_ops_to(job->desc_tail);
#endif
    switch (job->kind) {
    case GX2_JOB_SYNC_FN: {
        bool run_fn = false;
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        if (!shutting_down &&
            !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
            && __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
            ) {
            s_sync_running_seq = job->u.sync_fn.seq;
            run_fn = true;
        }
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        if (run_fn && job->u.sync_fn.fn) {
            job->u.sync_fn.fn(job->u.sync_fn.arg);
        }
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        if (s_sync_running_seq == job->u.sync_fn.seq) {
            s_sync_running_seq = 0ull;
        }
        if (job->u.sync_fn.seq > s_sync_done_seq) {
            s_sync_done_seq = job->u.sync_fn.seq;
        }
        wiiu_cond_broadcast(g_gx2.rpc_done_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        break;
    }

    case GX2_JOB_BATCH:
        if (!shutting_down && !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
            s_batch_started_seq++;
            __atomic_store_n(&g_gx2_replaying, 1u, __ATOMIC_RELEASE);
            __asm__ __volatile__("" ::: "memory");
            gx2_replay_execute_batch_direct(job->u.batch.handles, job->u.batch.count);
            if (__builtin_expect(gx2_safe_mode_level() >= GPU_SAFE_L2_SERIAL_SUBMIT, 0)) {
                gx2_flush_staged_cpu_to_gpu_hook();
                GX2Flush();
                gx2_note_flush_on_owner(GX2GetLastSubmittedTimeStamp());
            }
            __asm__ __volatile__("" ::: "memory");
            (void)gx2_xchg32_seqcst(&g_gx2_replaying, 0u);
            s_gx2_need_idle_notify = true;
        }
        seq64_store_seqcst(&g_gx2.batch_done_hi_pre, &g_gx2.batch_done_lo,
                           &g_gx2.batch_done_hi_post, job->u.batch.seq);
        {
            bool wake_waiters = (__atomic_load_n(&g_gx2.batch_waiters, __ATOMIC_ACQUIRE) > 0u);
            bool fifo_empty   = (g_gx2.fifo_head == __atomic_load_n(&g_gx2.fifo_tail, __ATOMIC_ACQUIRE));
            if (wake_waiters || fifo_empty) {
                bool notify_idle = false;
                if (g_gx2.rpc_mtx) {
                    wiiu_mutex_lock(g_gx2.rpc_mtx);
                    if (g_gx2.fifo_head == g_gx2.fifo_tail) {
                        notify_idle = gx2_clear_fifo_pending_locked();
                    }
                    if (wake_waiters) {
                        wiiu_cond_broadcast(g_gx2.rpc_done_cv);
                    }
                    wiiu_mutex_unlock(g_gx2.rpc_mtx);
                } else if (fifo_empty) {
                    notify_idle = gx2_clear_fifo_pending_locked();
                }
                if (notify_idle) {
                    __atomic_thread_fence(__ATOMIC_SEQ_CST);
                    gx2_notify_amc_idle();
                }
            }
        }
        break;

    case GX2_JOB_FENCE: {
        OSTime ts = 0;
        if (!shutting_down && !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
            ts = gx2_fence_flush_coalesced_on_owner();
        }
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        uint32_t idx = (uint32_t)(job->u.fence.seq & 63u);
        if (s_fence_ts[idx].seq == job->u.fence.seq) {
            s_fence_ts[idx].ts   = ts;
            s_fence_ts[idx].done = true;
        }
        if (job->u.fence.seq > s_fence_submitted_seq) {
            s_fence_submitted_seq = job->u.fence.seq;
        }
        wiiu_cond_broadcast(g_gx2.rpc_done_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        break;
    }

    case GX2_JOB_FLUSH:
        if (!shutting_down && !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
            flush_on_owner(NULL);
        }
        break;

    case GX2_JOB_DESTROY_TEX:
#ifdef __WIIU__
        if (!shutting_down)
#endif
            gx2_destroy_tex_backend_on_owner(job->u.destroy_tex.tex_backend);
        break;

    case GX2_JOB_DESTROY_SMP:
#ifdef __WIIU__
        if (!shutting_down)
#endif
            gx2_destroy_sampler_backend_on_owner(job->u.destroy_smp.smp_backend);
        break;

    case GX2_JOB_DESTROY_PROG:
#ifdef __WIIU__
        if (!shutting_down)
#endif
        {
            gx2_shaders_forget_program(job->u.destroy_prog.prog);
            gx2_replay_forget_program(job->u.destroy_prog.prog);
            free(job->u.destroy_prog.prog);
        }
        break;

    case GX2_JOB_EVICT_TEX_RANGE:
#ifdef __WIIU__
        if (!shutting_down && !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED))
#endif
            gx2_tex_evict_guest_range_on_owner(job->u.evict_tex.evict_base,
                                               job->u.evict_tex.evict_end);
        break;

    case GX2_JOB_DESC_SYNC:
        // gx2_drain_desc_ops_to(job->desc_tail) above already drained the ring up to desc_tail.
        break;

    default:
        break;
    }
}

static inline void fifo_advance_head_lockfree(void) {
    uint32_t next_head = g_gx2.fifo_head + 1u;
    (void)gx2_xchg32_seqcst(&g_gx2.fifo_head, next_head);
    if (__builtin_expect(__atomic_load_n(&g_gx2.fifo_waiters, __ATOMIC_ACQUIRE) > 0u, 0)) {
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        wiiu_cond_broadcast(g_gx2.rpc_done_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    }
}

static inline bool gx2_job_is_drainable(Gx2JobKind kind, bool allow_batch) {
    if (kind == GX2_JOB_PRESENT) return false;
    if (!allow_batch && (kind == GX2_JOB_BATCH || kind == GX2_JOB_SYNC_FN)) return false;
    // Includes GX2_JOB_EVICT_TEX_RANGE, GX2_JOB_DESTROY_*, GX2_JOB_DESC_SYNC, GX2_JOB_FENCE, GX2_JOB_FLUSH
    // so pool eviction runs immediately during pace_sleep without stalling behind VSync.
    return true;
}

// Pops and executes AT MOST 1 currently queued non-present FIFO job on Core 0 without blocking.
// When allow_batch is false, only lightweight non-batch/non-sync jobs are drained so Core 0
// never overruns an imminent hardware VSync deadline. Caller must NOT hold g_gx2.rpc_mtx.
static bool gx2_owner_drain_one_non_present_now(bool allow_batch) {
    if (!g_gx2.rpc_mtx) return false;
    uint32_t head = g_gx2.fifo_head;
    uint32_t tail = __atomic_load_n(&g_gx2.fifo_tail, __ATOMIC_ACQUIRE);
    if (head == tail) return false;
    const Gx2FifoJob *slot = &s_fifo[head & (GX2_FIFO_CAP - 1u)];
    if (!gx2_job_is_drainable(slot->kind, allow_batch)) return false;
    Gx2FifoJob job = *slot;
    fifo_advance_head_lockfree();
    gx2_owner_exec_non_present_job(&job);
    return true;
}

static void gx2_owner_thread_main(void *arg) {
    (void)arg;
    gx2_device_init_on_owner();

    wiiu_mutex_lock(g_gx2.rpc_mtx);
    __atomic_store_n(&g_gx2.rpc_init_done, true, __ATOMIC_RELEASE);
    wiiu_cond_broadcast(g_gx2.rpc_done_cv);
    wiiu_mutex_unlock(g_gx2.rpc_mtx);

    while (1) {
#ifdef __WIIU__
        if (__builtin_expect(__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u &&
                             !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) {
            gx2_fg_release_and_park_on_owner();
            continue;
        }
#endif
        uint32_t head = g_gx2.fifo_head;
        uint32_t tail = __atomic_load_n(&g_gx2.fifo_tail, __ATOMIC_ACQUIRE);
        if (head == tail) {
            bool     track_idle       = (g_gx2.t_first_flush_ns != 0ull);
            uint64_t t_idle0          = track_idle ? wiiu_time_ns() : 0ull;
            OSTime   sub_before_sleep = track_idle ? GX2GetLastSubmittedTimeStamp() : 0;
            wiiu_mutex_lock(g_gx2.rpc_mtx);
            __atomic_store_n(&g_gx2.owner_sleeping, 1u, __ATOMIC_RELEASE);
            while (g_gx2.fifo_head == g_gx2.fifo_tail &&
                   !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
                   && __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u
#endif
                   ) {
                gx2_clear_fifo_pending_and_notify_idle();
                wiiu_cond_wait(g_gx2.rpc_req_cv, g_gx2.rpc_mtx);
            }
            __atomic_store_n(&g_gx2.owner_sleeping, 0u, __ATOMIC_RELEASE);
            bool done_exit = (g_gx2.fifo_head == g_gx2.fifo_tail &&
                              __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED));
            if (done_exit) {
                gx2_clear_fifo_pending_and_notify_idle();
                s_owner_exited = true;
                wiiu_cond_broadcast(g_gx2.rpc_done_cv);
                if (g_gx2.fg_state_cv) wiiu_cond_broadcast(g_gx2.fg_state_cv);
            }
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
            if (done_exit) break;
            if (track_idle && t_idle0 != 0ull) {
                uint64_t t_idle1 = wiiu_time_ns();
                if (t_idle1 > t_idle0 &&
                    (sub_before_sleep <= 0 || GX2GetRetiredTimeStamp() >= sub_before_sleep)) {
                    g_gx2.cur_frame_owner_idle_after_flush_ns += (t_idle1 - t_idle0);
                }
            }
            continue;
        }
        Gx2FifoJob job = s_fifo[head & (GX2_FIFO_CAP - 1u)];
        fifo_advance_head_lockfree();

        if (job.kind == GX2_JOB_PRESENT) {
            bool shutting_down = __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED);
#ifdef __WIIU__
            if (!shutting_down) {
                gx2_drain_desc_ops_to(job.desc_tail);
            }
#else
            gx2_drain_desc_ops_to(job.desc_tail);
#endif
            s_in_fifo_present       = true;
            s_present_slot_released = false;
            if (!shutting_down
#ifdef __WIIU__
                && __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u
#endif
                ) {
                gx2_present(job.u.present.tex, job.u.present.has_crop ? job.u.present.crop : NULL);
            }
            s_in_fifo_present = false;
            bool notify_idle = false;
            wiiu_mutex_lock(g_gx2.rpc_mtx);
            if (!s_present_slot_released && g_gx2.in_flight_presents > 0u) {
                g_gx2.in_flight_presents--;
            }
            s_present_slot_released = false;
            if (g_gx2.fifo_head == g_gx2.fifo_tail) {
                notify_idle = gx2_clear_fifo_pending_locked();
            }
            wiiu_cond_broadcast(g_gx2.rpc_done_cv);
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
            if (notify_idle) {
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                gx2_notify_amc_idle();
            }
        } else {
            gx2_owner_exec_non_present_job(&job);
        }
    }

#ifdef __WIIU__
    // On Wii U exit: NEVER call GX2Shutdown() or tear down MEM1/MEM2 GX2 objects on Core 0
    // (foreground release already drained GPU & freed MEM1/FG; OSBlockThreadsOnExit + _Exit(0)
    // completes process exit cleanly without gx2.rpl conflicts).
    g_gx2.initialized = false;
    __atomic_store_n(&g_gx2.owner_exited, 1u, __ATOMIC_RELEASE);
#else
    gx2_drain_desc_ops_to(desc_ring_write_tail());
    gx2_device_shutdown_on_owner();
    __atomic_store_n(&g_gx2.owner_exited, 1u, __ATOMIC_RELEASE);
#endif
}

static void sync_on_owner(void *arg) {
    (void)arg;
    gx2_replay_end_active_pass();
    gx2_tex_flush_pending_uploads();
    if (!gx2_drain_completed()) {
        __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
        LOG("[gx2] WARNING: gx2_drain_completed() retired < submitted\n");
    }
    gx2_replay_on_gpu_sync();
}

static void movie_drain_owner_cb(void *arg) {
    (void)arg;
    gx2_replay_end_active_pass();
    gx2_tex_flush_pending_uploads();
    (void)gx2_drain_completed();
}

void gx2_movie_drain_on_owner(void) {
    if (!g_gx2.initialized) return;
    if (!g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        movie_drain_owner_cb(NULL);
        return;
    }
    gx2_exec_on_owner(movie_drain_owner_cb, NULL);
}

static void noop_on_owner(void *arg) { (void)arg; }

void backend_sync(void) {
    if (!g_gx2.initialized) return;
    gx2_exec_on_owner(sync_on_owner, NULL);
}

void backend_drain_fifo(void) {
    if (!g_gx2.initialized) return;
    gx2_exec_on_owner(noop_on_owner, NULL);
}

static void flush_on_owner(void *arg) {
    (void)arg;
    g_gx2.frame_flushes++;
    g_gx2.total_flushes++;
    gx2_flush_staged_cpu_to_gpu_hook();
    GX2Flush();
    gx2_note_flush_on_owner(GX2GetLastSubmittedTimeStamp());
    if (s_in_present_flip_wait) {
        s_flip_wait_had_flush = true;
    } else if (g_gx2.t_first_flush_ns == 0ull) {
        g_gx2.t_first_flush_ns = wiiu_time_ns();
    }
}

void backend_flush(void) {
    if (!g_gx2.initialized) return;
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) return;
#ifdef __WIIU__
    if (__builtin_expect(!gx2_wait_foreground_or_exit(), 0)) return;
#endif
    if (!g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        flush_on_owner(NULL);
        return;
    }
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    fifo_wait_space_locked();
    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) < GX2_FIFO_CAP) {
        Gx2FifoJob *slot = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
        slot->kind       = GX2_JOB_FLUSH;
        fifo_publish_tail_locked();
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
}

uint64_t backend_fence_seq(void) {
    if (!g_gx2.initialized) return 0ull;
    if (!g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
#if defined(GX2_WAIT_TS_BOUNDED_AVAIL) && !defined(WIIU_MOCK_TIMER_FREQ)
        OSTime ts = gx2_fence_flush_coalesced_on_owner();
#else
        gx2_flush_staged_cpu_to_gpu_hook();
        GX2Flush();
        OSTime ts = GX2GetLastSubmittedTimeStamp();
#endif
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        uint64_t seq = ++g_gx2.submit_seq;
        uint32_t idx = (uint32_t)(seq & 63u);
        s_fence_ts[idx].seq  = seq;
        s_fence_ts[idx].ts   = ts;
        s_fence_ts[idx].done = true;
        if (seq > s_fence_submitted_seq) s_fence_submitted_seq = seq;
        wiiu_cond_broadcast(g_gx2.rpc_done_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return seq;
    }
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    fifo_wait_space_locked();
    uint64_t seq = ++g_gx2.submit_seq;
    uint32_t idx = (uint32_t)(seq & 63u);
    s_fence_ts[idx].seq  = seq;
    s_fence_ts[idx].ts   = 0;
    s_fence_ts[idx].done = false;
    bool can_publish = !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED);
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
    if (can_publish &&
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) >= GX2_FIFO_CAP) {
        can_publish = false;
    }
#endif
    if (can_publish) {
        Gx2FifoJob *slot  = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
        slot->kind        = GX2_JOB_FENCE;
        slot->u.fence.seq = seq;
        fifo_publish_tail_locked();
    } else {
        s_fence_ts[idx].done = true;
        if (seq > s_fence_submitted_seq) s_fence_submitted_seq = seq;
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
    return seq;
}

bool backend_seq_is_done(uint64_t seq) {
    if (!g_gx2.initialized || seq == 0ull) return true;
    uint32_t idx = (uint32_t)(seq & 63u);
    OSTime ts = 0;
    bool done = true;
    bool evicted_unretired = false;
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    if (seq <= s_fence_retired_seq) {
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return true;
    }
    if (s_fence_ts[idx].seq == seq) {
        done = s_fence_ts[idx].done;
        ts   = s_fence_ts[idx].ts;
    } else if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
        if (seq <= g_gx2.submit_seq && s_fence_submitted_seq < seq) {
            done = false;
        } else {
            evicted_unretired = true;
        }
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
    if (!done) return false;
    if (evicted_unretired) {
        OSTime last_sub = GX2GetLastSubmittedTimeStamp();
        return (last_sub <= 0 || GX2GetRetiredTimeStamp() >= last_sub);
    }
    return (ts <= 0 || GX2GetRetiredTimeStamp() >= ts);
}

void backend_wait_seq(uint64_t seq) {
    if (!g_gx2.initialized || seq == 0ull) return;
    uint32_t idx = (uint32_t)(seq & 63u);
    OSTime ts = 0;
    bool slot_matched = false;
    bool need_fallback_wait = false;
    bool is_owner = (g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread);

    wiiu_mutex_lock(g_gx2.rpc_mtx);
    if (seq <= s_fence_retired_seq) {
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        return;
    }
    if (!is_owner && s_fence_ts[idx].seq == seq && !s_fence_ts[idx].done &&
        !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
        uint64_t tw0 = wiiu_time_ns();
#ifdef __WIIU__
        bool rpc_is_main = gx2_is_acnh_main_thread();
        if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
        gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
        while (s_fence_ts[idx].seq == seq && !s_fence_ts[idx].done &&
               !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
               && __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
               ) {
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
            uint64_t now     = wiiu_time_ns();
#ifdef __WIIU__
            if (__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u ||
                __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) != 0u) {
                tw0 = now;
                wiiu_cond_timedwait_ns(g_gx2.fg_resume_cv, g_gx2.rpc_mtx, 50000000ull);
                continue;
            }
#endif
            uint64_t elapsed = (now > tw0) ? (now - tw0) : 0ull;
            uint64_t fifo_to =
#ifdef __WIIU__
                (!g_gx2_is_real_wiiu) ? GX2_FIFO_WAIT_CEMU_NS : GX2_FIFO_WAIT_TIMEOUT_NS;
#else
                GX2_FIFO_WAIT_TIMEOUT_NS;
#endif
            if (elapsed >= fifo_to) {
                __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
                gx2_telem_anomaly_report(FDR_GPU_FIFO_TIMEOUT, FDR_SEV_ERROR, ANOM_GPU_FIFO_TIMEOUT,
                                         GX2_WAIT_SITE_FENCE_DIRECT, (uint32_t)(seq & 0xFFFFFFFFu), elapsed, false);
                gx2_safe_mode_record_fault(GX2_WAIT_SITE_FENCE_DIRECT, seq);
                break;
            }
            uint64_t rem = fifo_to - elapsed;
            if (rem > 250000000ULL) rem = 250000000ULL;
            wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, rem);
#else
            wiiu_cond_wait(g_gx2.rpc_done_cv, g_gx2.rpc_mtx);
#endif
        }
#ifdef __WIIU__
        if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
        gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
#ifdef __WIIU__
        gx2_account_cpu_wait_locked(wiiu_time_ns() - tw0);
#else
        g_gx2.cpu_rpc_wait_ns += wiiu_time_ns() - tw0;
#endif
    }
    if (s_fence_ts[idx].seq == seq) {
        slot_matched = true;
        ts = s_fence_ts[idx].ts;
    } else if (seq > s_fence_retired_seq &&
               !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
        // Slot was evicted by >= 64 newer fences while seq is still unretired;
        // ensure Core 0 has submitted up to seq, then wait for GPU retirement.
        if (!is_owner && seq <= g_gx2.submit_seq && s_fence_submitted_seq < seq) {
            uint64_t tw0 = wiiu_time_ns();
#ifdef __WIIU__
            bool rpc_is_main = gx2_is_acnh_main_thread();
            if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
            gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
            while (s_fence_submitted_seq < seq &&
                   !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
                   && __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
                   ) {
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
                uint64_t now     = wiiu_time_ns();
#ifdef __WIIU__
                if (__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u ||
                    __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) != 0u) {
                    tw0 = now;
                    wiiu_cond_timedwait_ns(g_gx2.fg_resume_cv, g_gx2.rpc_mtx, 50000000ull);
                    continue;
                }
#endif
                uint64_t elapsed = (now > tw0) ? (now - tw0) : 0ull;
                uint64_t fifo_to =
#ifdef __WIIU__
                    (!g_gx2_is_real_wiiu) ? GX2_FIFO_WAIT_CEMU_NS : GX2_FIFO_WAIT_TIMEOUT_NS;
#else
                    GX2_FIFO_WAIT_TIMEOUT_NS;
#endif
                if (elapsed >= fifo_to) {
                    __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
                    gx2_telem_anomaly_report(FDR_GPU_FIFO_TIMEOUT, FDR_SEV_ERROR, ANOM_GPU_FIFO_TIMEOUT,
                                             GX2_WAIT_SITE_FENCE_FALLBACK, (uint32_t)(seq & 0xFFFFFFFFu), elapsed, false);
                    gx2_safe_mode_record_fault(GX2_WAIT_SITE_FENCE_FALLBACK, seq);
                    break;
                }
                uint64_t rem = fifo_to - elapsed;
                if (rem > 250000000ULL) rem = 250000000ULL;
                wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, rem);
#else
                wiiu_cond_wait(g_gx2.rpc_done_cv, g_gx2.rpc_mtx);
#endif
            }
#ifdef __WIIU__
            if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
            gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
#ifdef __WIIU__
            gx2_account_cpu_wait_locked(wiiu_time_ns() - tw0);
#else
            g_gx2.cpu_rpc_wait_ns += wiiu_time_ns() - tw0;
#endif
        }
        if (seq > s_fence_retired_seq &&
            !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
            need_fallback_wait = true;
        }
    }
    wiiu_mutex_unlock(g_gx2.rpc_mtx);

    if (need_fallback_wait) {
        OSTime last_sub = GX2GetLastSubmittedTimeStamp();
        uint64_t dt_ts_wait = 0ull;
        bool waited_ok = true;
        if (last_sub > 0 && GX2GetRetiredTimeStamp() < last_sub) {
            uint64_t tw0 = wiiu_time_ns();
#ifdef __WIIU__
            bool rpc_is_main = gx2_is_acnh_main_thread();
            if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
            gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
            waited_ok = gx2_wait_timestamp_bounded((uint64_t)last_sub, GX2_WAIT_TS_DEFAULT_NS,
                                                   GX2_WAIT_SITE_FENCE_FALLBACK);
#else
            GX2WaitTimeStamp(last_sub);
#endif
#ifdef __WIIU__
            if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
            gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
            dt_ts_wait = wiiu_time_ns() - tw0;
        }
        if (waited_ok && (last_sub <= 0 || GX2GetRetiredTimeStamp() < last_sub) &&
            !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
            if (is_owner) {
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
                gx2_drain_completed();
#else
                GX2DrawDone();
#endif
            } else {
                backend_sync();
            }
        }
        if (g_gx2.rpc_mtx) {
            wiiu_mutex_lock(g_gx2.rpc_mtx);
#ifdef __WIIU__
            gx2_account_cpu_wait_locked(dt_ts_wait);
#else
            g_gx2.cpu_rpc_wait_ns += dt_ts_wait;
#endif
            if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
                waited_ok && seq > s_fence_retired_seq) {
                s_fence_retired_seq = seq;
            }
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
        } else {
#ifdef __WIIU__
            gx2_account_cpu_wait_locked(dt_ts_wait);
#else
            g_gx2.cpu_rpc_wait_ns += dt_ts_wait;
#endif
        }
        return;
    }

    if (!slot_matched) return;
    if (ts <= 0 || GX2GetRetiredTimeStamp() >= ts) {
        if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) && g_gx2.rpc_mtx) {
            wiiu_mutex_lock(g_gx2.rpc_mtx);
            if (seq > s_fence_retired_seq) s_fence_retired_seq = seq;
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
        }
        return;
    }
    // Wait directly on the calling guest thread instead of stalling Core 0's AcnhGx2Owner FIFO,
    // and account GPU-wait duration to cpu_main_wait_ns / cpu_rpc_wait_ns per calling thread.
    uint64_t tw0 = wiiu_time_ns();
#ifdef __WIIU__
    bool rpc_is_main = gx2_is_acnh_main_thread();
    if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
    gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
    (void)gx2_wait_timestamp_bounded((uint64_t)ts, GX2_WAIT_TS_DEFAULT_NS, GX2_WAIT_SITE_FENCE_DIRECT);
#else
    GX2WaitTimeStamp(ts);
#endif
#ifdef __WIIU__
    if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
    gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
    uint64_t dt_wait = wiiu_time_ns() - tw0;
    if (g_gx2.rpc_mtx) {
        wiiu_mutex_lock(g_gx2.rpc_mtx);
#ifdef __WIIU__
        gx2_account_cpu_wait_locked(dt_wait);
#else
        g_gx2.cpu_rpc_wait_ns += dt_wait;
#endif
        if (GX2GetRetiredTimeStamp() >= ts && seq > s_fence_retired_seq) {
            s_fence_retired_seq = seq;
        }
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    } else {
#ifdef __WIIU__
        gx2_account_cpu_wait_locked(dt_wait);
#else
        g_gx2.cpu_rpc_wait_ns += dt_wait;
#endif
    }
}

static void swap_interval_on_owner(void *arg) {
    int interval = *(int *)arg;
    s_low_draw_streak     = 0u;
    s_load_hint_latched   = false;
    s_sustained_3d_frames = 0u;
    // Hardware swap interval stays at 1 (60Hz flip) for 30fps soft pacing (interval>=2) or 1
    int hw = (interval <= 0) ? 0 : 1;
    s_hw_swap_interval = hw;
    GX2SetSwapInterval((uint32_t)hw);
}

void backend_set_swap_interval(int interval) {
    int requested = interval;
    if (interval < 1) interval = 1;
    if (interval > 4) interval = 4;
    g_gx2.swap_interval = interval;
    static uint32_t swap_diag_count;
    if (swap_diag_count++ < 8u) {
        LOG("[nvn/swap] requested=%d stored=%d initialized=%u\n",
            requested, interval, (unsigned)g_gx2.initialized);
    }
    if (g_gx2.initialized) gx2_exec_on_owner(swap_interval_on_owner, &interval);
}

// Cadence is requested by the NVN window, never inferred from scene complexity.
// Keep hardware flips at60Hz; larger intervals use a cumulative soft deadline.
static uint64_t pace_frame_period_ns(int interval) {
    if (interval < 1) interval = 1;
    if (interval > 4) interval = 4;
    return ((uint64_t)interval * 1000000000ull) / 60ull;
}

static uint64_t pace_next_deadline_ns(int interval, uint64_t previous_deadline,
                                      uint64_t frame_start, uint64_t now) {
    if (interval <= 1) return 0ull;
    // The actual prior flip is a lower bound: missed deadlines must not turn
    // subsequent frames into catch-up frames or accumulate an old timing debt.
    uint64_t base = previous_deadline > frame_start ? previous_deadline : frame_start;
    if (!base) base = now;
    uint64_t deadline = base + pace_frame_period_ns(interval);
    return deadline < now ? now : deadline;
}

static uint64_t pace_sleep_remaining_ns(uint64_t deadline, uint64_t now) {
    const uint64_t lead_margin_ns = 12000000ull;
    if (deadline <= now || deadline - now <= lead_margin_ns) return 0ull;
    return deadline - now - lead_margin_ns;
}

// ================================================================== DRS & CAS controls
static uint8_t drs_quantize_step(float s) {
    uint8_t best = DRS_MAX_STEP;
    float best_d = 10.0f;
    for (uint8_t i = 0; i < DRS_STEP_COUNT; i++) {
        float d = fabsf(s - s_drs_steps[i]);
        if (d < best_d) { best_d = d; best = i; }
    }
    return best;
}

void gx2_drs_set_scale(float sx, float sy) {
    if (sx < 0.5625f) sx = 0.5625f;
    if (sx > 1.0f)    sx = 1.0f;
    if (sy < 0.5625f) sy = 0.5625f;
    if (sy > 1.0f)    sy = 1.0f;
    uint8_t idx = drs_quantize_step(sx);
    g_gx2.drs_step_idx    = idx;
    g_gx2.drs_scale_x     = s_drs_steps[idx];
    g_gx2.drs_scale_y     = s_drs_steps[idx];
    g_gx2.frame_drs_scale = s_drs_steps[idx];
}

void gx2_drs_get_scale(float *sx, float *sy) {
    if (sx) *sx = g_gx2.frame_drs_scale;
    if (sy) *sy = g_gx2.frame_drs_scale;
}

void gx2_drs_set_override(int step_idx) {
    if (step_idx >= 0 && step_idx <= (int)DRS_MAX_STEP) {
        g_gx2.drs_override_step = (int8_t)step_idx;
        g_gx2.drs_step_idx      = (uint8_t)step_idx;
        g_gx2.drs_scale_x       = s_drs_steps[step_idx];
        g_gx2.drs_scale_y       = s_drs_steps[step_idx];
        g_gx2.frame_drs_scale   = s_drs_steps[step_idx];
    } else {
        g_gx2.drs_override_step = -1;
    }
}

// Wave W.3 / W.10 GPU-busy adaptive DRS controller (recalibrated for Real Wii U shared
// 12.8 GB/s MEM2 DDR3 bus + 576p scanout, 30 FPS / 33.3 ms target):
// Active on 3D / DRS-eligible frames (draws >= 60 || passes >= 16) with 8-frame low-draw debounce:
//   - Hard GPU budget (NEVER inflated to 46 ms by cpu_ema, which saturated MEM2 DDR3,
//     inflated c1_active_ms by +5.5..7 ms, and stalled nvnSyncWait on Real Wii U MainField!):
//       eff_high_ms  = 25.0 ms (or > 23.5 ms when dt_ms > 36.0 ms & step >= recover_target) -> step down (4f)
//       eff_up_ms    = 20.0 ms (or < 20.5 ms when dt_ms <= 34.5 ms) -> step up (30f)
//       eff_panic_ms = 28.5 ms (x6 heavy outdoor >= 700 draws) / 28.0 ms (x4 < 700 draws)
//   - Still tracks asymmetric s_drs_cpu_ema_ms for telemetry (0.75/0.25 up, 0.50/0.50 down).
//   - Airport / Tent / interiors (< 600 draws): crisp 87.5%..100% auto floor (step 5..7);
//     < 500 draws below 87.5% recover cleanly to 87.5% even when CPU-bound (~22 FPS, dt=45.5 ms).
//   - Outdoor Island (>= 600 draws): preemptively drops to 75% on Real Wii U entry (>= 800 draws)
//     and settles smoothly in 68.75%..75% (~22..25 ms GPU, ~0 ms cpu_wait_ms); on Cemu (gpu_ms ~2..5 ms),
//     holds 100% continuously without preemptive drop.
//   - Heavy outdoor emergency floor 56.25% (576x324, step 0) strictly gated on snap_draws >= 700 &&
//     drs_ema_ms > 28.5 ms for >= 6 consecutive frames.
//   - Reset to crisp 100% only after >= 8 consecutive non-3D frames (draws < 60 && passes < 16).
void gx2_drs_update_gpu(float gpu_busy_ms, uint32_t snap_draws, uint32_t snap_passes, float dt_ms) {
    float cpu_ms = s_drs_pending_cpu;
    s_drs_pending_cpu = -1.0f;
    g_gx2.last_gpu_busy_ms = gpu_busy_ms;
    if (g_gx2.drs_override_step >= 0 && g_gx2.drs_override_step <= (int)DRS_MAX_STEP) {
        if (cpu_ms >= 0.0f) {
            if (cpu_ms > 100.0f) cpu_ms = 100.0f;
            if (s_drs_cpu_ema_ms <= 0.01f) {
                s_drs_cpu_ema_ms = cpu_ms;
            } else if (cpu_ms < s_drs_cpu_ema_ms) {
                s_drs_cpu_ema_ms = s_drs_cpu_ema_ms * 0.50f + cpu_ms * 0.50f;
            } else {
                s_drs_cpu_ema_ms = s_drs_cpu_ema_ms * 0.75f + cpu_ms * 0.25f;
            }
        }
        uint8_t st = (uint8_t)g_gx2.drs_override_step;
        g_gx2.drs_step_idx        = st;
        g_gx2.drs_low_draw_streak = 0u;
        g_gx2.drs_scale_x         = s_drs_steps[st];
        g_gx2.drs_scale_y         = s_drs_steps[st];
        g_gx2.frame_drs_scale     = s_drs_steps[st];
        return;
    }
    static bool s_was_island_heavy = false;
    if (gpu_busy_ms > 200.0f) gpu_busy_ms = 200.0f;
    if (dt_ms < 0.0f)         dt_ms = 0.0f;
    if (dt_ms > 200.0f)       dt_ms = 200.0f;

    if (!g_gx2.drs_enabled) {
        s_was_island_heavy        = false;
        g_gx2.drs_low_draw_streak = 0u;
        g_gx2.drs_step_idx        = DRS_MAX_STEP;
        g_gx2.drs_panic_streak    = 0u;
        g_gx2.drs_high_streak     = 0u;
        g_gx2.drs_low_streak      = 0u;
        g_gx2.drs_ema_ms          = 0.0f;
        s_drs_cpu_ema_ms          = 0.0f;
        g_gx2.drs_scale_x         = 1.0f;
        g_gx2.drs_scale_y         = 1.0f;
        g_gx2.frame_drs_scale     = 1.0f;
        return;
    }

    bool scene_3d_eligible = (snap_draws >= 60u || snap_passes >= 16u);
    if (!scene_3d_eligible) {
        if (g_gx2.drs_low_draw_streak < 1000u) g_gx2.drs_low_draw_streak++;
        if (g_gx2.drs_low_draw_streak < 8u) {
            // Hold current DRS step & EMA across single-frame transitions/dips
            return;
        }
        s_was_island_heavy     = false;
        g_gx2.drs_step_idx     = DRS_MAX_STEP;
        g_gx2.drs_panic_streak = 0u;
        g_gx2.drs_high_streak  = 0u;
        g_gx2.drs_low_streak   = 0u;
        g_gx2.drs_ema_ms       = 0.0f;
        s_drs_cpu_ema_ms       = 0.0f;
        g_gx2.drs_scale_x      = 1.0f;
        g_gx2.drs_scale_y      = 1.0f;
        g_gx2.frame_drs_scale  = 1.0f;
        return;
    }
    g_gx2.drs_low_draw_streak = 0u;

    if (cpu_ms >= 0.0f) {
        if (cpu_ms > 100.0f) cpu_ms = 100.0f;
        if (s_drs_cpu_ema_ms <= 0.01f) {
            s_drs_cpu_ema_ms = cpu_ms;
        } else if (cpu_ms < s_drs_cpu_ema_ms) {
            s_drs_cpu_ema_ms = s_drs_cpu_ema_ms * 0.50f + cpu_ms * 0.50f;
        } else {
            s_drs_cpu_ema_ms = s_drs_cpu_ema_ms * 0.75f + cpu_ms * 0.25f;
        }
    }

    bool first_heavy    = (g_gx2.drs_ema_ms <= 0.01f);
    bool entered_island = false;
    if (snap_draws >= 800u) {
        entered_island     = !s_was_island_heavy;
        s_was_island_heavy = true;
    } else {
        s_was_island_heavy = false;
    }
    g_gx2.drs_ema_ms = first_heavy ? gpu_busy_ms : (g_gx2.drs_ema_ms * 0.75f + gpu_busy_ms * 0.25f);

    // Wave W.3 / W.10: Strict 25.0 ms GPU / MEM2 DDR3 budget (keeps outdoor DDR3-safe in 68.75%-75%,
    // lets light 75% outdoor views ~22 ms hold cleanly while heavy views drop safely to 68.75%).
    // Never let high cpu_ema inflate eff_high_ms/eff_up_ms and force DRS=100% when gpu_ms > 25.0 ms.
    const float   eff_high_ms    = 25.0f;
    const float   eff_up_ms      = 20.0f;
    const float   eff_panic_ms   = 28.5f;
    // Wave Q1 + W.3 + W.10: Panic/sub-floor recovery after transient load/entry spikes:
    //   - Interiors (< 500 draws: Airport ~90, CharaMake ~241, Tent ~350-450) below DRS_INTERIOR_AUTO_STEP (87.5%)
    //   - Any scene below DRS_MIN_AUTO_STEP (68.75%) in panic/emergency steps
    // Gate the CPU-bound (dt_ms > 36.0f && drs_ema_ms > 23.5f) step-down penalty on
    // drs_step_idx >= recover_target so Tent (~22 FPS, dt=45.5 ms, gpu=24.5 ms) never gets
    // trapped at 68.75%-75% and recovers cleanly to 87.5% + FXAA whenever drs_ema_ms < eff_high_ms.
    const uint8_t recover_target = (snap_draws < 500u) ? DRS_INTERIOR_AUTO_STEP : DRS_MIN_AUTO_STEP;
    const bool    want_step_down = (g_gx2.drs_ema_ms > eff_high_ms) ||
                                   (g_gx2.drs_step_idx >= recover_target &&
                                    dt_ms > 36.0f && g_gx2.drs_ema_ms > 23.5f);
    const bool    panic_recover  = (g_gx2.drs_step_idx < recover_target) &&
                                   (g_gx2.drs_ema_ms < eff_high_ms);
    const bool    want_step_up   = (g_gx2.drs_ema_ms < eff_up_ms) ||
                                   (dt_ms <= 34.5f && g_gx2.drs_ema_ms < 20.5f) ||
                                   panic_recover;

    if (snap_draws >= 800u && g_gx2.drs_step_idx > DRS_ISLAND_STEP &&
        ((g_gx2_is_real_wiiu && entered_island) || g_gx2.drs_ema_ms > eff_high_ms)) {
        g_gx2.drs_step_idx     = DRS_ISLAND_STEP;
        g_gx2.drs_panic_streak = 0u;
        g_gx2.drs_high_streak  = 0u;
        g_gx2.drs_low_streak   = 0u;
    } else if (want_step_down) {
        g_gx2.drs_low_streak = 0u;
        if (g_gx2.drs_high_streak < 250u) g_gx2.drs_high_streak++;
        const bool    is_outdoor    = (snap_draws >= 600u);
        const bool    heavy_outdoor = (snap_draws >= 700u);
        const uint8_t auto_floor    = is_outdoor ? DRS_MIN_AUTO_STEP : DRS_INTERIOR_AUTO_STEP;
        const uint8_t panic_floor   = heavy_outdoor ? DRS_ISLAND_EMERG_STEP : DRS_PANIC_STEP;
        const float   panic_thresh  = heavy_outdoor ? eff_panic_ms : 28.0f;
        const uint8_t panic_frames  = heavy_outdoor ? 6u : 4u;
        if (g_gx2.drs_ema_ms > panic_thresh && g_gx2.drs_step_idx > panic_floor) {
            if (g_gx2.drs_panic_streak < 250u) g_gx2.drs_panic_streak++;
        } else {
            g_gx2.drs_panic_streak = 0u;
        }
        if (g_gx2.drs_panic_streak >= panic_frames) {
            if (g_gx2.drs_step_idx > panic_floor) g_gx2.drs_step_idx--;
            g_gx2.drs_panic_streak = 0u;
            g_gx2.drs_high_streak  = 0u;
        } else if (g_gx2.drs_high_streak >= 4u) {
            if (g_gx2.drs_step_idx > auto_floor) {
                g_gx2.drs_step_idx--;
                g_gx2.drs_panic_streak = 0u;
            }
            g_gx2.drs_high_streak = 0u;
        }
    } else if (want_step_up) {
        g_gx2.drs_panic_streak = 0u;
        g_gx2.drs_high_streak  = 0u;
        if (g_gx2.drs_low_streak < 250u) g_gx2.drs_low_streak++;
        const uint8_t up_frames = panic_recover ? 15u : 30u;
        if (g_gx2.drs_low_streak >= up_frames) {
            if (g_gx2.drs_step_idx < DRS_MAX_STEP) g_gx2.drs_step_idx++;
            g_gx2.drs_low_streak = 0u;
        }
    } else {
        g_gx2.drs_panic_streak = 0u;
        g_gx2.drs_high_streak  = 0u;
        g_gx2.drs_low_streak   = 0u;
    }
    if (snap_draws < 700u && g_gx2.drs_step_idx < DRS_PANIC_STEP) {
        g_gx2.drs_step_idx = DRS_PANIC_STEP;
    }
    if (g_gx2.drs_step_idx > DRS_MAX_STEP) g_gx2.drs_step_idx = DRS_MAX_STEP;
    float s = s_drs_steps[g_gx2.drs_step_idx];
    if (s < g_gx2.drs_min_scale) s = g_gx2.drs_min_scale;
    if (s > g_gx2.drs_max_scale) s = g_gx2.drs_max_scale;
    g_gx2.drs_scale_x     = s;
    g_gx2.drs_scale_y     = s;
    g_gx2.frame_drs_scale = s;
}

void gx2_drs_update_gpu_cpu(float gpu_busy_ms, float cpu_ms, uint32_t snap_draws, uint32_t snap_passes, float dt_ms) {
    if (cpu_ms < 0.0f)   cpu_ms = 0.0f;
    if (cpu_ms > 100.0f) cpu_ms = 100.0f;
    s_drs_pending_cpu = cpu_ms;
    gx2_drs_update_gpu(gpu_busy_ms, snap_draws, snap_passes, dt_ms);
    g_gx2.drs_cpu_ema_ms = s_drs_cpu_ema_ms;
}

void gx2_drs_update(uint64_t frame_ns) {
    float ms = (float)frame_ns * 1e-6f;
    gx2_drs_update_gpu(ms, g_gx2.frame_draws, g_gx2.frame_passes, ms);
}

void gx2_cas_set_sharpness(float sharpness) {
    if (sharpness < 0.0f) sharpness = 0.0f;
    if (sharpness > 1.0f) sharpness = 1.0f;
    g_gx2.cas_sharpness = sharpness;
}

// ================================================================== init & shutdown
static void *alloc_fg_or_mem2(uint32_t size, uint32_t align, bool *out_fg) {
    MEMHeapHandle fg = MEMGetBaseHeapHandle(MEM_BASE_HEAP_FG);
    if (fg) {
        void *p = MEMAllocFromFrmHeapEx(fg, size, (int)align);
        if (p) {
            if (out_fg) *out_fg = true;
            return p;
        }
    }
    if (out_fg) *out_fg = false;
    return wiiu_mem2_alloc(size, align);
}

static bool init_primary_color_buffer_mem2(GX2ColorBuffer *cb, uint32_t w, uint32_t h) {
    memset(cb, 0, sizeof *cb);
    cb->surface.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    cb->surface.width     = w;
    cb->surface.height    = h;
    cb->surface.depth     = 1;
    cb->surface.mipLevels = 1;
    cb->surface.format    = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    cb->surface.aa        = GX2_AA_MODE1X;
    cb->surface.use       = GX2_SURFACE_USE_TEXTURE_COLOR_BUFFER_TV;
    cb->surface.tileMode  = GX2_TILE_MODE_DEFAULT;
    cb->surface.swizzle   = 0;
    cb->viewMip           = 0;
    cb->viewFirstSlice    = 0;
    cb->viewNumSlices     = 1;
    GX2CalcSurfaceSizeAndAlignment(&cb->surface);
    size_t align = cb->surface.alignment < 256u ? 256u : cb->surface.alignment;
    cb->surface.image = wiiu_mem2_alloc(cb->surface.imageSize, align);
    if (!cb->surface.image) return false;
    GX2InitColorBufferRegs(cb);
    memset(cb->surface.image, 0, cb->surface.imageSize);
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                  cb->surface.image, cb->surface.imageSize);
    return true;
}

static bool init_primary_depth_buffer_mem2(GX2DepthBuffer *db, uint32_t w, uint32_t h) {
    memset(db, 0, sizeof *db);
    db->surface.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    db->surface.width     = w;
    db->surface.height    = h;
    db->surface.depth     = 1;
    db->surface.mipLevels = 1;
    db->surface.format    = GX2_SURFACE_FORMAT_UNORM_R24_X8;
    db->surface.aa        = GX2_AA_MODE1X;
    db->surface.use       = GX2_SURFACE_USE_DEPTH_BUFFER;
    db->surface.tileMode  = GX2_TILE_MODE_DEFAULT;
    db->surface.swizzle   = 0;
    db->viewMip           = 0;
    db->viewFirstSlice    = 0;
    db->viewNumSlices     = 1;
    db->depthClear        = 1.0f;
    db->stencilClear      = 0;
    GX2CalcSurfaceSizeAndAlignment(&db->surface);
    db->surface.image = wiiu_mem2_alloc(db->surface.imageSize, db->surface.alignment);
    if (!db->surface.image) return false;
    GX2InitDepthBufferRegs(db);
    GX2InitDepthBufferHiZEnable(db, GX2_DISABLE);
    memset(db->surface.image, 0, db->surface.imageSize);
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_DEPTH_BUFFER,
                  db->surface.image, db->surface.imageSize);
    return true;
}

static void gx2_device_init_on_owner(void) {
    // 1. GX2 command buffer pool (1.0 MiB in MEM2, 64-byte aligned — saves 3.0 MiB vs 4 MiB default)
    const uint32_t cmd_buf_sz = 1024u * 1024u;
    g_gx2.cmd_buf_pool = (uint32_t *)wiiu_mem2_alloc(cmd_buf_sz, GX2_COMMAND_BUFFER_ALIGNMENT);
    if (!g_gx2.cmd_buf_pool) FATAL("gx2: failed to allocate 1 MiB GX2 command buffer pool");
    uint32_t init_attribs[] = {
        GX2_INIT_CMD_BUF_BASE,      (uint32_t)(uintptr_t)g_gx2.cmd_buf_pool,
        GX2_INIT_CMD_BUF_POOL_SIZE, cmd_buf_sz,
        GX2_INIT_ARGC,              0,
        GX2_INIT_ARGV,              0,
        GX2_INIT_END
    };
    GX2Init(init_attribs);
    GX2SetEventCallback(GX2_EVENT_TYPE_FLIP, gx2_flip_event_cb, NULL);

    // 2. Context state (256-byte aligned in MEM2)
    g_gx2.ctx = (GX2ContextState *)wiiu_mem2_alloc(sizeof(GX2ContextState), GX2_CONTEXT_STATE_ALIGNMENT);
    if (!g_gx2.ctx) FATAL("gx2: failed to allocate GX2ContextState");
    memset(g_gx2.ctx, 0, sizeof(GX2ContextState));
    GX2SetupContextStateEx(g_gx2.ctx, GX2_TRUE);
    GX2SetContextState(g_gx2.ctx);

    // 3. TV scanbuffer (WIDE_720P on 720p/1080p TVs, 480p on SD/480p TVs) + DRC 854x480 scanbuffer.
    //    tv_scan_buf lives in FG (0 MEM2). GX2CopyColorBufferToScanBuffer(&cb [1024x576], TV) already
    //    upscales 1024x576 to fill the entire 1280x720 tv_scan_buf (just as it scales 1024x576 -> 854x480
    //    on DRC), so GX2SetTVScale(GX2_TV_WIDTH, GX2_TV_HEIGHT) MUST match the full 1280x720 scanbuffer
    //    (passing 1024x576 crops Latte D1 CRTC scanout to the top-left 80%x80% corner!).
    const bool use_576p = g_gx2.hw_scanout_576p;
    const uint32_t tv_cb_w = use_576p ? GX2_TV_576P_WIDTH  : GX2_TV_WIDTH;
    const uint32_t tv_cb_h = use_576p ? GX2_TV_576P_HEIGHT : GX2_TV_HEIGHT;

    GX2TVScanMode tv_scan_mode = GX2GetSystemTVScanMode();
    GX2DrcRenderMode drc_mode  = GX2GetSystemDRCMode();
    GX2TVRenderMode tv_render_mode = GX2_TV_RENDER_MODE_WIDE_720P;
    uint32_t tv_scale_w = GX2_TV_WIDTH, tv_scale_h = GX2_TV_HEIGHT;
    if (tv_scan_mode == GX2_TV_SCAN_MODE_576I || tv_scan_mode == GX2_TV_SCAN_MODE_480I ||
        tv_scan_mode == GX2_TV_SCAN_MODE_480P) {
        if (GX2GetSystemTVAspectRatio() == GX2_ASPECT_RATIO_4_3) {
            tv_render_mode = GX2_TV_RENDER_MODE_STANDARD_480P;
            tv_scale_w = 640u; tv_scale_h = 480u;
        } else {
            tv_render_mode = GX2_TV_RENDER_MODE_WIDE_480P;
            tv_scale_w = 854u; tv_scale_h = 480u;
        }
    }
    uint32_t unk = 0;
    GX2CalcTVSize(tv_render_mode, GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8,
                  GX2_BUFFERING_MODE_DOUBLE, &g_gx2.tv_scan_size, &unk);
    g_gx2.tv_scan_buf = alloc_fg_or_mem2(g_gx2.tv_scan_size, GX2_SCAN_BUFFER_ALIGNMENT, &g_gx2.tv_scan_fg);
    if (!g_gx2.tv_scan_buf) FATAL("gx2: failed to allocate TV scanbuffer (%u bytes)", g_gx2.tv_scan_size);
    memset(g_gx2.tv_scan_buf, 0, g_gx2.tv_scan_size);
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU, g_gx2.tv_scan_buf, g_gx2.tv_scan_size);
    GX2SetTVBuffer(g_gx2.tv_scan_buf, g_gx2.tv_scan_size, tv_render_mode,
                   GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8, GX2_BUFFERING_MODE_DOUBLE);
    GX2SetTVScale(tv_scale_w, tv_scale_h);

    g_gx2.drc_enabled = (drc_mode != GX2_DRC_RENDER_MODE_DISABLED);
    if (g_gx2.drc_enabled) {
        GX2CalcDRCSize(drc_mode, GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8,
                       GX2_BUFFERING_MODE_DOUBLE, &g_gx2.drc_scan_size, &unk);
        g_gx2.drc_scan_buf = alloc_fg_or_mem2(g_gx2.drc_scan_size, GX2_SCAN_BUFFER_ALIGNMENT, &g_gx2.drc_scan_fg);
        if (!g_gx2.drc_scan_buf) FATAL("gx2: failed to allocate DRC scanbuffer (%u bytes)", g_gx2.drc_scan_size);
        memset(g_gx2.drc_scan_buf, 0, g_gx2.drc_scan_size);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU, g_gx2.drc_scan_buf, g_gx2.drc_scan_size);
        GX2SetDRCBuffer(g_gx2.drc_scan_buf, g_gx2.drc_scan_size, drc_mode,
                        GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8, GX2_BUFFERING_MODE_DOUBLE);
        GX2SetDRCScale(GX2_DRC_WIDTH, GX2_DRC_HEIGHT);
    }

    // Carve Dynamic Foreground Bucket ExpHeap out of remaining MEM_BASE_HEAP_FG
    // strictly AFTER TV + DRC scanbuffers are allocated.
    (void)wiiu_fg_reinit();

    // 4. Primary TV color & depth buffers in MEM2:
    //    1024x576 RGBA8 (2.25 MiB exact 64x64 tile multiple vs 3.75 MiB for 1280x720 -> -1.50 MiB MEM2,
    //    -36% CAS fragment pixels when DRS < 100%, and direct HW scanout bypass at DRS == 100%).
    g_gx2.tv_cb_mem1 = false;
    if (!init_primary_color_buffer_mem2(&g_gx2.tv_cb, tv_cb_w, tv_cb_h)) {
        FATAL("gx2: failed to allocate TV color buffer in MEM2");
    }
    // Tiny 64x64 dummy depth buffer (~16-32 KiB vs 3.8 MiB for 1280x720): tv_db is only ever
    // bound with depth/stencil test & write disabled (CAS present and color-only replay passes).
    g_gx2.tv_db_mem1 = false;
    if (!init_primary_depth_buffer_mem2(&g_gx2.tv_db, 64u, 64u)) {
        FATAL("gx2: failed to allocate dummy TV depth buffer in MEM2");
    }

    // 5. Present 1-pass Luma AMD FidelityFX CAS fullscreen triangle VBO, UBO, and sampler
    static const float s_fs_tri[12] = {
        // pos.xy,    uv.xy
        -1.0f, -1.0f, 0.0f, 1.0f,
         3.0f, -1.0f, 2.0f, 1.0f,
        -1.0f,  3.0f, 0.0f, -1.0f
    };
    g_gx2.cas_vbo = wiiu_mem2_alloc(256u, GX2_VERTEX_BUFFER_ALIGNMENT);
    {
        uint8_t *cas_ubo_blk = (uint8_t *)wiiu_mem2_alloc(3u * GX2_UNIFORM_BLOCK_ALIGNMENT,
                                                          GX2_UNIFORM_BLOCK_ALIGNMENT);
        for (uint32_t i = 0u; i < 3u; i++) {
            g_gx2.cas_ubo[i] = cas_ubo_blk ? (cas_ubo_blk + (size_t)i * GX2_UNIFORM_BLOCK_ALIGNMENT) : NULL;
        }
    }
    if (g_gx2.cas_vbo) {
        memcpy(g_gx2.cas_vbo, s_fs_tri, sizeof s_fs_tri);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, g_gx2.cas_vbo, 256u);
    }
    GX2InitSampler(&g_gx2.cas_sampler, GX2_TEX_CLAMP_MODE_CLAMP, GX2_TEX_XY_FILTER_MODE_LINEAR);
    GX2InitSamplerLOD(&g_gx2.cas_sampler, 0.0f, 0.0f, 0.0f);
    GX2InitSamplerZMFilter(&g_gx2.cas_sampler, GX2_TEX_Z_FILTER_MODE_NONE, GX2_TEX_MIP_FILTER_MODE_NONE);

    // 6. Initialize default GPU state (TV/DRC enabled AFTER first GX2SwapScanBuffers like WUT WHBGfxFinishRender!)
    GX2SetColorBuffer(&g_gx2.tv_cb, GX2_RENDER_TARGET_0);
    GX2SetDepthBuffer(&g_gx2.tv_db);
    GX2SetDepthOnlyControl(GX2_DISABLE, GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS);
    GX2SetViewport(0.0f, 0.0f, (float)tv_cb_w, (float)tv_cb_h, 0.0f, 1.0f);
    GX2SetScissor(0, 0, tv_cb_w, tv_cb_h);
    GX2SetRasterizerClipControlHalfZ(GX2_TRUE, GX2_TRUE, GX2_TRUE);
    gx2_set_default_shader_mode();
    g_gx2.ctx_dirty      = false;
    s_low_draw_streak    = 0u;
    s_load_hint_latched  = false;
    s_sustained_3d_frames = 0u;
    s_hw_swap_interval   = 1;
    s_pace_deadline_ns   = 0ull;
    s_prev_gpu_retire_ns = 0ull;
    s_trimmed_for_3d     = false;
    gx2_reset_flush_coalesce_state();
    GX2SetSwapInterval(1u);

    g_gx2.owner_thread   = OSGetCurrentThread();
    g_gx2.owner_core     = (int)OSGetCoreId();
    g_gx2.initialized    = true;
    g_gx2.frame_start_ns = wiiu_time_ns();
    s_5s_start_ns        = g_gx2.frame_start_ns;

    // 7. Bring up subsystems on the GX2 owner thread
    gx2_textures_init();
    {
        // One-time hardware probe of gx2.rpl default SQ_TEX_RESOURCE_WORD4.ENDIAN_SWAP vs CB_COLOR_INFO.ENDIAN
        static const struct { const char *name; GX2SurfaceFormat fmt; bool is_cb; } k_probe[] = {
            { "RGBA8",  GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8,       true  },
            { "R10A2",  GX2_SURFACE_FORMAT_UNORM_R10_G10_B10_A2,    true  },
            { "R11G11", GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10,       true  },
            { "RGBA16", GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16,   true  },
            { "R16F",   GX2_SURFACE_FORMAT_FLOAT_R16,               true  },
            { "R32F",   GX2_SURFACE_FORMAT_FLOAT_R32,               false },
            { "D24S8",  GX2_SURFACE_FORMAT_FLOAT_D24_S8,            false },
            { "R16U",   GX2_SURFACE_FORMAT_UNORM_R16,               false },
            { "U32x4",  GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32,    false },
        };
        char pbuf[256];
        size_t pos = 0;
        for (size_t i = 0; i < sizeof(k_probe) / sizeof(k_probe[0]); i++) {
            GX2Texture pt;
            memset(&pt, 0, sizeof pt);
            pt.surface.dim = GX2_SURFACE_DIM_TEXTURE_2D;
            pt.surface.width = 16; pt.surface.height = 16; pt.surface.depth = 1; pt.surface.mipLevels = 1;
            pt.surface.format = k_probe[i].fmt;
            pt.surface.aa = GX2_AA_MODE1X;
            pt.surface.use = GX2_SURFACE_USE_TEXTURE | (k_probe[i].is_cb ? GX2_SURFACE_USE_COLOR_BUFFER : 0u);
            pt.surface.tileMode = GX2_TILE_MODE_DEFAULT;
            GX2CalcSurfaceSizeAndAlignment(&pt.surface);
            pt.viewNumMips = 1; pt.viewNumSlices = 1;
            pt.compMap = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A);
            GX2InitTextureRegs(&pt);
            uint32_t te = (pt.regs[2] >> 12) & 3u;
            int ce = -1;
            if (k_probe[i].is_cb) {
                GX2ColorBuffer pcb;
                memset(&pcb, 0, sizeof pcb);
                pcb.surface = pt.surface;
                pcb.viewNumSlices = 1;
                GX2InitColorBufferRegs(&pcb);
                ce = (int)(pcb.regs[1] & 3u); // CB_COLOR_INFO.ENDIAN[1:0]
            }
            if (ce >= 0) pos += (size_t)snprintf(pbuf + pos, sizeof(pbuf) - pos, " %s=%u/%d", k_probe[i].name, (unsigned)te, ce);
            else         pos += (size_t)snprintf(pbuf + pos, sizeof(pbuf) - pos, " %s=%u", k_probe[i].name, (unsigned)te);
            if (pos >= sizeof(pbuf) - 16) break;
        }
        LOG("[gx2/endian-probe] tex/cb:%s\n", pbuf);
        GX2Texture bc4;
        memset(&bc4, 0, sizeof bc4);
        bc4.surface.dim = GX2_SURFACE_DIM_TEXTURE_2D;
        bc4.surface.width = 16; bc4.surface.height = 16; bc4.surface.depth = 1; bc4.surface.mipLevels = 1;
        bc4.surface.format = GX2_SURFACE_FORMAT_UNORM_BC4;
        bc4.surface.aa = GX2_AA_MODE1X;
        bc4.surface.use = GX2_SURFACE_USE_TEXTURE;
        bc4.surface.tileMode = GX2_TILE_MODE_DEFAULT;
        GX2CalcSurfaceSizeAndAlignment(&bc4.surface);
        bc4.viewNumMips = 1; bc4.viewNumSlices = 1;
        bc4.compMap = 0x00000000u; GX2InitTextureRegs(&bc4); uint32_t r2_zero = bc4.regs[2];
        bc4.compMap = 0x05050500u; GX2InitTextureRegs(&bc4); uint32_t r2_111r = bc4.regs[2];
        LOG("[gx2/endian-probe] BC4 compMap=0x00000000 regs[2]=0x%08x vs 0x05050500 regs[2]=0x%08x\n",
            r2_zero, r2_111r);
#ifdef __WIIU__
        {
            // One-time hardware probe of GX2InitFetchShaderEx words for 0x20B (SNORM_10_10_10_2)
            // and 0x007 (UNORM_16_16) with GX2_ENDIAN_SWAP_NONE (verifies H-1 on real hardware).
            GX2AttribStream fa[2];
            memset(fa, 0, sizeof fa);
            fa[0].location   = 0;
            fa[0].buffer     = 0;
            fa[0].offset     = 0;
            fa[0].format     = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_TYPE_10_10_10_2); // 0x20B
            fa[0].type       = GX2_ATTRIB_INDEX_PER_VERTEX;
            fa[0].mask       = GX2_SEL_MASK(0, 1, 2, 3);
            fa[0].endianSwap = GX2_ENDIAN_SWAP_NONE;

            fa[1].location   = 1;
            fa[1].buffer     = 0;
            fa[1].offset     = 4;
            fa[1].format     = (GX2AttribFormat)GX2_ATTRIB_TYPE_16_16; // 0x007
            fa[1].type       = GX2_ATTRIB_INDEX_PER_VERTEX;
            fa[1].mask       = GX2_SEL_MASK(0, 1, 4, 5);
            fa[1].endianSwap = GX2_ENDIAN_SWAP_NONE;

            uint32_t fsz = GX2CalcFetchShaderSizeEx(2, GX2_FETCH_SHADER_TESSELLATION_NONE,
                                                    GX2_TESSELLATION_MODE_DISCRETE);
            void *fbuf = wiiu_mem2_alloc(fsz ? fsz : 256u, GX2_SHADER_PROGRAM_ALIGNMENT);
            if (fbuf) {
                memset(fbuf, 0, fsz ? fsz : 256u);
                GX2FetchShader fsh;
                memset(&fsh, 0, sizeof fsh);
                GX2InitFetchShaderEx(&fsh, (uint8_t *)fbuf, 2, fa,
                                     GX2_FETCH_SHADER_TESSELLATION_NONE, GX2_TESSELLATION_MODE_DISCRETE);
                const uint8_t *fb = (const uint8_t *)fbuf;
                uint32_t nw = fsz / 4u;
                if (nw > 12u) nw = 12u;
                uint32_t w[12];
                memset(w, 0, sizeof w);
                for (uint32_t i = 0u; i < nw; i++) {
                    w[i] = le_ld32(fb + i * 4u);
                }
                LOG("[gx2/fetch-probe] sz=%u (0x20B+0x007 SWAP_NONE): w0..w11=%08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x\n",
                    (unsigned)fsz,
                    w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11]);
                wiiu_mem2_free(fbuf);
            }
        }
        {
            GX2PolygonOffsetReg po;
            memset(&po, 0, sizeof po);
            GX2InitPolygonOffsetReg(&po, 1.0f, 100.0f, 2.0f, 200.0f, 3.0f);
            float reg_scale = 0.0f, reg_offset = 0.0f;
            memcpy(&reg_scale, &po.pa_su_poly_offset_front_scale, 4u);
            memcpy(&reg_offset, &po.pa_su_poly_offset_front_offset, 4u);
            g_gx2_poly_offset_arg0_is_scale =
                (fabsf(reg_scale) > 0.0f && fabsf(reg_offset) > 0.0f &&
                 fabsf(reg_scale) < fabsf(reg_offset));
            LOG("[gx2/po-probe] init(1,100) -> reg_scale(+0)=%.2f reg_offset(+4)=%.2f arg0_is_scale=%d\n",
                reg_scale, reg_offset, (int)g_gx2_poly_offset_arg0_is_scale);
        }
#endif
    }
    gx2_shaders_init(g_shader_pak_path ? g_shader_pak_path : "/vol/content/wiiu_shaders.pak");
    gx2_replay_init();
    gx2_compute_init();

    LOG("[gx2] initialized on Core %d (async FIFO=%u): TV %ux%u cb=%ux%u(%uK hw576=%d scan=%d mode=%d MEM1=%d FG=%d) + DRC %ux%u (mode=%d FG=%d mirror=%d), MEM1 free=%zu KiB\n",
        g_gx2.owner_core, GX2_FIFO_CAP,
        tv_scale_w, tv_scale_h, tv_cb_w, tv_cb_h, (unsigned)(g_gx2.tv_cb.surface.imageSize >> 10),
        use_576p ? 1 : 0, (int)tv_scan_mode, (int)tv_render_mode, g_gx2.tv_cb_mem1 ? 1 : 0, g_gx2.tv_scan_fg ? 1 : 0,
        GX2_DRC_WIDTH, GX2_DRC_HEIGHT, (int)drc_mode, g_gx2.drc_scan_fg ? 1 : 0, g_gx2.drc_mirror_tv ? 1 : 0,
        wiiu_mem1_free_bytes() >> 10);
}

#ifndef __WIIU__
static void gx2_device_shutdown_on_owner(void) {
    gx2_replay_end_active_pass();
    gx2_drain_completed();
    gx2_compute_shutdown();
    gx2_replay_shutdown();
    gx2_shaders_shutdown();
    gx2_textures_shutdown();

    GX2SetEventCallback(GX2_EVENT_TYPE_FLIP, NULL, NULL);
    GX2SetTVEnable(GX2_FALSE);
    GX2SetDRCEnable(GX2_FALSE);
    GX2Shutdown();

    gx2_rt_free(g_gx2.tv_cb.surface.image, g_gx2.tv_cb_mem1);
    gx2_rt_free(g_gx2.tv_db.surface.image, g_gx2.tv_db_mem1);
    if (g_gx2.drc_cb.surface.image) gx2_rt_free(g_gx2.drc_cb.surface.image, g_gx2.drc_cb_mem1);
    if (!g_gx2.tv_scan_fg)  wiiu_mem2_free(g_gx2.tv_scan_buf);
    if (!g_gx2.drc_scan_fg) wiiu_mem2_free(g_gx2.drc_scan_buf);
    wiiu_mem2_free(g_gx2.cas_vbo);
    wiiu_mem2_free(g_gx2.cas_ubo[0]);
    g_gx2.cas_ubo[0] = g_gx2.cas_ubo[1] = g_gx2.cas_ubo[2] = NULL;
    wiiu_mem2_free(g_gx2.ctx);
    wiiu_mem2_free(g_gx2.cmd_buf_pool);
    memset(s_cas_ubo_valid, 0, sizeof s_cas_ubo_valid);
    s_pace_deadline_ns     = 0ull;
    s_prev_gpu_retire_ns   = 0ull;
    s_prev_flip_end_ns     = 0ull;
    s_in_present_flip_wait  = false;
    s_flip_wait_had_flush   = false;
    s_in_fifo_present       = false;
    s_present_slot_released = false;
    s_gx2_need_idle_notify  = false;
    s_trimmed_for_3d        = false;
    s_low_draw_streak       = 0u;
    s_load_hint_latched     = false;
    s_sustained_3d_frames   = 0u;
    gx2_reset_flush_coalesce_state();
    g_gx2.initialized      = false;
}

static void gx2_device_stop_owner_for_release(void) {
    if (!g_gx2.owner_wiiu_thread) return;
    if (g_gx2.rpc_mtx) {
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        __atomic_store_n(&g_gx2.rpc_shutdown, true, __ATOMIC_RELEASE);
        wiiu_cond_signal(g_gx2.rpc_req_cv);
        wiiu_cond_broadcast(g_gx2.rpc_done_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    } else {
        __atomic_store_n(&g_gx2.rpc_shutdown, true, __ATOMIC_RELEASE);
    }
    wiiu_thread_join(g_gx2.owner_wiiu_thread);
    g_gx2.initialized       = false;
    g_gx2.owner_wiiu_thread = NULL;
    g_gx2.owner_thread      = NULL;
}
#endif

#ifdef __WIIU__
static void gx2_fg_acquire_on_owner(void) {
    // Re-allocate TV & DRC scanbuffers from freshly acquired MEM_BASE_HEAP_FG
    // (matching gx2_device_init_on_owner() exact mode/size/fullscreen TV scale logic).
    GX2TVScanMode tv_scan_mode = GX2GetSystemTVScanMode();
    GX2DrcRenderMode drc_mode  = GX2GetSystemDRCMode();
    GX2TVRenderMode tv_render_mode = GX2_TV_RENDER_MODE_WIDE_720P;
    uint32_t tv_scale_w = GX2_TV_WIDTH, tv_scale_h = GX2_TV_HEIGHT;
    if (tv_scan_mode == GX2_TV_SCAN_MODE_576I || tv_scan_mode == GX2_TV_SCAN_MODE_480I ||
        tv_scan_mode == GX2_TV_SCAN_MODE_480P) {
        if (GX2GetSystemTVAspectRatio() == GX2_ASPECT_RATIO_4_3) {
            tv_render_mode = GX2_TV_RENDER_MODE_STANDARD_480P;
            tv_scale_w = 640u; tv_scale_h = 480u;
        } else {
            tv_render_mode = GX2_TV_RENDER_MODE_WIDE_480P;
            tv_scale_w = 854u; tv_scale_h = 480u;
        }
    }

    uint32_t unk = 0;
    GX2CalcTVSize(tv_render_mode, GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8,
                  GX2_BUFFERING_MODE_DOUBLE, &g_gx2.tv_scan_size, &unk);
    if (!g_gx2.tv_scan_buf) {
        g_gx2.tv_scan_buf = alloc_fg_or_mem2(g_gx2.tv_scan_size, GX2_SCAN_BUFFER_ALIGNMENT, &g_gx2.tv_scan_fg);
    }
    if (g_gx2.tv_scan_buf) {
        memset(g_gx2.tv_scan_buf, 0, g_gx2.tv_scan_size);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU, g_gx2.tv_scan_buf, g_gx2.tv_scan_size);
        GX2SetTVBuffer(g_gx2.tv_scan_buf, g_gx2.tv_scan_size, tv_render_mode,
                       GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8, GX2_BUFFERING_MODE_DOUBLE);
        GX2SetTVScale(tv_scale_w, tv_scale_h);
    }

    g_gx2.drc_enabled = (drc_mode != GX2_DRC_RENDER_MODE_DISABLED);
    if (g_gx2.drc_enabled) {
        GX2CalcDRCSize(drc_mode, GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8,
                       GX2_BUFFERING_MODE_DOUBLE, &g_gx2.drc_scan_size, &unk);
        if (!g_gx2.drc_scan_buf) {
            g_gx2.drc_scan_buf = alloc_fg_or_mem2(g_gx2.drc_scan_size, GX2_SCAN_BUFFER_ALIGNMENT, &g_gx2.drc_scan_fg);
        }
        if (g_gx2.drc_scan_buf) {
            memset(g_gx2.drc_scan_buf, 0, g_gx2.drc_scan_size);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU, g_gx2.drc_scan_buf, g_gx2.drc_scan_size);
            GX2SetDRCBuffer(g_gx2.drc_scan_buf, g_gx2.drc_scan_size, drc_mode,
                            GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8, GX2_BUFFERING_MODE_DOUBLE);
            GX2SetDRCScale(GX2_DRC_WIDTH, GX2_DRC_HEIGHT);
        }
    }

    // Ensure 32 MiB MEM1 ExpHeap is re-initialized (idempotent if already valid)
    // so a 1500 ms HOME release timeout can never permanently lose MEM1.
    (void)wiiu_mem1_reinit();

    // Re-carve Dynamic Foreground Bucket ExpHeap out of remaining MEM_BASE_HEAP_FG
    // strictly AFTER TV + DRC scanbuffers are re-allocated.
    (void)wiiu_fg_reinit();

    if (g_gx2.frame_count > 0ull) {
        GX2SetTVEnable(GX2_TRUE);
        if (g_gx2.drc_enabled) {
            GX2SetDRCEnable(GX2_TRUE);
        }
    }

    if (g_gx2.ctx) {
        GX2SetContextState(g_gx2.ctx);
    }
    g_gx2.ctx_dirty = true;
    gx2_restore_context_state();
    GX2SetColorBuffer(&g_gx2.tv_cb, GX2_RENDER_TARGET_0);
    GX2SetDepthBuffer(&g_gx2.tv_db);
    GX2SetSwapInterval((uint32_t)s_hw_swap_interval);
    gx2_replay_invalidate_state_cache();
    gx2_replay_mark_targets_dirty();
    memset(s_cas_ubo_valid, 0, sizeof s_cas_ubo_valid);
    s_pace_deadline_ns   = 0ull;
    g_gx2.frame_start_ns = wiiu_time_ns();

    LOG("[gx2] foreground acquired on Core %d (TV_FG=%d DRC_FG=%d MEM1_free=%zu KiB)\n",
        g_gx2.owner_core, g_gx2.tv_scan_fg ? 1 : 0, g_gx2.drc_scan_fg ? 1 : 0,
        wiiu_mem1_free_bytes() >> 10);
}

static void gx2_fg_release_and_park_on_owner(void) {
    // 1. Drain any active pass/uploads, disable TV/DRC scanout, & wait bounded <= 250 ms for GPU idle
    //    so display disable is flushed cleanly to Latte before evicting MEM1 & FG bucket.
    gx2_replay_end_active_pass();
    gx2_tex_flush_pending_uploads();
    gx2_flush_staged_cpu_to_gpu_hook();
    GX2SetTVEnable(GX2_FALSE);
    GX2SetDRCEnable(GX2_FALSE);
    // Flush ALL deferred cb_inval_dirty / db_inval_dirty Latte tiles to MEM1/MEM2
    // strictly BEFORE GX2Flush() + GPU idle wait so MEM1/FG->MEM2 CPU memcpy never reads stale tiles.
    GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER, NULL, 0);
    GX2Flush();
    OSTime sub = GX2GetLastSubmittedTimeStamp();
    gx2_note_flush_on_owner(sub);
    if (sub > 0) {
        (void)gx2_wait_timestamp_bounded((uint64_t)sub, 250000000ull, GX2_WAIT_SITE_DRAIN_COMPLETE);
    }

    // 2. Evict/relocate 100% of FG-bucket caches/textures and MEM1 textures, RTs, pinned depth,
    //    recycle & deferred frees strictly AFTER GPU idle and BEFORE destroying FG/MEM1 heaps.
    if (gx2_replay_release_fg_on_owner)   gx2_replay_release_fg_on_owner();
    if (gx2_textures_release_fg_on_owner) gx2_textures_release_fg_on_owner();
    gx2_textures_release_mem1_on_owner();

    // 3. Destroy MEM1 ExpHeap and return full MEM1 frame heap to Cafe OS.
    wiiu_mem1_release_foreground();

    // 4. Release Foreground Bucket ExpHeap & scanbuffers (destroys g_fg_exp BEFORE freeing FG frame heap).
    if (g_gx2.tv_scan_fg)  g_gx2.tv_scan_buf  = NULL;
    if (g_gx2.drc_scan_fg) g_gx2.drc_scan_buf = NULL;
    wiiu_fg_release_foreground();

    // 5. Signal Core 1 release callback and park Core 0 until acquire or shutdown!
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    gx2_clear_fifo_pending_and_notify_idle();
    __atomic_store_n(&g_gx2.fg_released,  1u, __ATOMIC_RELEASE);
    wiiu_cond_broadcast(g_gx2.fg_state_cv);

    while (__atomic_load_n(&g_gx2.fg_acquire_req, __ATOMIC_ACQUIRE) == 0u &&
           !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
        wiiu_cond_wait(g_gx2.fg_resume_cv, g_gx2.rpc_mtx);
    }
    bool do_acquire = (__atomic_load_n(&g_gx2.fg_acquire_req, __ATOMIC_ACQUIRE) != 0u &&
                       !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED));
    wiiu_mutex_unlock(g_gx2.rpc_mtx);

    if (do_acquire) {
        gx2_fg_acquire_on_owner();
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        __atomic_store_n(&g_gx2.fg_acquire_req, 0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_gx2.fg_releasing,   0u, __ATOMIC_RELEASE);
        __atomic_store_n(&g_gx2.fg_released,    0u, __ATOMIC_RELEASE);
        wiiu_cond_broadcast(g_gx2.fg_state_cv);
        wiiu_cond_broadcast(g_gx2.fg_resume_cv);
        wiiu_cond_broadcast(g_gx2.rpc_done_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    }
}

static inline void gx2_fg_wake_owner_lockfree(void) {
    if (!g_gx2.rpc_mtx) return;
    if (wiiu_mutex_trylock(g_gx2.rpc_mtx)) {
        if (g_gx2.rpc_req_cv)   wiiu_cond_broadcast(g_gx2.rpc_req_cv);
        if (g_gx2.fg_resume_cv) wiiu_cond_broadcast(g_gx2.fg_resume_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    } else {
        if (g_gx2.rpc_req_cv)   wiiu_cond_broadcast(g_gx2.rpc_req_cv);
        if (g_gx2.fg_resume_cv) wiiu_cond_broadcast(g_gx2.fg_resume_cv);
    }
}
#endif

void gx2_device_release_foreground(void) {
#ifdef __WIIU__
    if (__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) != 0u) return;
    if (!g_gx2.owner_wiiu_thread || !g_gx2.rpc_mtx) {
        wiiu_mem1_release_foreground();
        wiiu_fg_release_foreground();
        __atomic_store_n(&g_gx2.fg_released, 1u, __ATOMIC_RELEASE);
        return;
    }

    // Wave U3: Lock-free foreground release (never blocks on rpc_mtx or Core 0 AcnhCondTimer prio 13).
    // Publish fg_acquire_req=0 and fg_releasing=1 BEFORE touching rpc_mtx, then wake Core 0 via
    // trylock+broadcast and poll fg_released / owner_exited with 2ms OSSleepTicks up to 1500ms.
    __atomic_store_n(&g_gx2.fg_acquire_req, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_gx2.fg_releasing,   1u, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);

    uint64_t t_rel0 = wiiu_time_ns();
    if (__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) == 0u &&
        __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
        !s_owner_exited) {
        gx2_fg_wake_owner_lockfree();

        while (__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) == 0u &&
               __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
               !s_owner_exited) {
            uint64_t now = wiiu_time_ns();
            if (now > t_rel0 && (now - t_rel0) >= 1500000000ull) {
                break;
            }
            OSSleepTicks(OSMillisecondsToTicks(2));
            if (__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) == 0u &&
                __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
                !s_owner_exited) {
                gx2_fg_wake_owner_lockfree();
            }
        }
    }
    bool released = (__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) != 0u);
    uint64_t t_rel1 = wiiu_time_ns();
    uint64_t rel_ms = (t_rel1 > t_rel0) ? ((t_rel1 - t_rel0) / 1000000ull) : 0ull;

    if (!released) {
        LOG("[gx2] WARNING: Core 0 foreground release timed out (>1500ms, %llu ms); forcing MEM1/FG release\n",
            (unsigned long long)rel_ms);
        wiiu_mem1_release_foreground();
        if (g_gx2.tv_scan_fg)  g_gx2.tv_scan_buf  = NULL;
        if (g_gx2.drc_scan_fg) g_gx2.drc_scan_buf = NULL;
        wiiu_fg_release_foreground();
        __atomic_store_n(&g_gx2.fg_released, 1u, __ATOMIC_RELEASE);
    } else {
        LOG("[gx2] Core 0 foreground release completed cleanly in %llu ms\n",
            (unsigned long long)rel_ms);
    }
#endif
}

// Non-blocking acquire begin invoked from acnh_proc_acquire_cb (while Core 0 is still
// suspended by OSReleaseForeground()): publishes fg_acquire_req=1 and broadcasts fg_resume_cv,
// returning immediately with ZERO mutex wait and ZERO sleep!
void gx2_device_acquire_foreground_begin(void) {
#ifdef __WIIU__
    if (!g_gx2.owner_wiiu_thread || !g_gx2.rpc_mtx) return;
    if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) return;
    if (__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) == 0u &&
        __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u) {
        return;
    }
    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
        __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
        !s_owner_exited) {
        __atomic_store_n(&g_gx2.fg_acquire_req, 1u, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        gx2_fg_wake_owner_lockfree();
    }
#endif
}

// Post-ProcUI acquire completion wait invoked AFTER ProcUIProcessMessages(TRUE) returns
// PROCUI_STATUS_IN_FOREGROUND (when Core 0 is live and unpaused again!).
void gx2_device_acquire_foreground_wait(void) {
#ifdef __WIIU__
    if (!g_gx2.owner_wiiu_thread || !g_gx2.rpc_mtx) return;
    if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) return;
    if (__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) == 0u &&
        __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u) {
        return;
    }

    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
        __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
        !s_owner_exited) {
        __atomic_store_n(&g_gx2.fg_acquire_req, 1u, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        gx2_fg_wake_owner_lockfree();

        uint64_t t0 = wiiu_time_ns();
        bool timed_out = false;
        while ((__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) != 0u ||
                __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u) &&
               !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
               __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
               !s_owner_exited) {
            uint64_t now = wiiu_time_ns();
            if (now > t0 && (now - t0) >= 1500000000ull) {
                timed_out = true;
                break;
            }
            OSSleepTicks(OSMillisecondsToTicks(2));
            if ((__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) != 0u ||
                 __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u) &&
                !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
                __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u &&
                !s_owner_exited) {
                gx2_fg_wake_owner_lockfree();
            }
        }
        uint64_t t1 = wiiu_time_ns();
        uint64_t dt_ms = (t1 > t0) ? ((t1 - t0) / 1000000ull) : 0ull;
        if (timed_out) {
            LOG("[gx2] WARNING: Core 0 foreground acquire timed out (%llu ms, released=%u releasing=%u)\n",
                (unsigned long long)dt_ms,
                (unsigned)__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE),
                (unsigned)__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED));
        } else {
            LOG("[gx2] Core 0 foreground acquire completed cleanly in %llu ms\n",
                (unsigned long long)dt_ms);
        }
    }
#endif
}

void gx2_device_acquire_foreground(void) {
    gx2_device_acquire_foreground_begin();
    gx2_device_acquire_foreground_wait();
}

void gx2_device_log_boot_state(const char *tag) {
    LOG("%s gx2: init=%d rpc_init_done=%d rpc_shutdown=%d owner_exited=%u "
        "fg(rel=%u reld=%u acq=%u) fifo(h=%u t=%u wait=%u) pres=%u "
        "sleep=%u pending=%u replaying=%u frame=%llu\n",
        tag ? tag : "[boot-wdg]",
        g_gx2.initialized ? 1 : 0,
        __atomic_load_n(&g_gx2.rpc_init_done, __ATOMIC_ACQUIRE) ? 1 : 0,
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) ? 1 : 0,
        (unsigned)__atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE),
        (unsigned)__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED),
        (unsigned)__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE),
        (unsigned)__atomic_load_n(&g_gx2.fg_acquire_req, __ATOMIC_ACQUIRE),
        (unsigned)__atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE),
        (unsigned)__atomic_load_n(&g_gx2.fifo_tail, __ATOMIC_ACQUIRE),
        (unsigned)__atomic_load_n(&g_gx2.fifo_waiters, __ATOMIC_ACQUIRE),
        (unsigned)g_gx2.in_flight_presents,
        (unsigned)__atomic_load_n(&g_gx2.owner_sleeping, __ATOMIC_ACQUIRE),
        (unsigned)__atomic_load_n(&g_gx2_fifo_pending, __ATOMIC_ACQUIRE),
        (unsigned)__atomic_load_n(&g_gx2_replaying, __ATOMIC_ACQUIRE),
        (unsigned long long)g_gx2.frame_count);
}

void gx2_device_signal_stop(void) {
    __atomic_store_n(&g_gx2.rpc_shutdown, true, __ATOMIC_RELEASE);
#ifdef __WIIU__
    gx2_compute_signal_stop();
    if (g_gx2.rpc_mtx) {
        if (wiiu_mutex_trylock(g_gx2.rpc_mtx)) {
            if (g_gx2.rpc_req_cv)   wiiu_cond_broadcast(g_gx2.rpc_req_cv);
            if (g_gx2.rpc_done_cv)  wiiu_cond_broadcast(g_gx2.rpc_done_cv);
            if (g_gx2.fg_state_cv)  wiiu_cond_broadcast(g_gx2.fg_state_cv);
            if (g_gx2.fg_resume_cv) wiiu_cond_broadcast(g_gx2.fg_resume_cv);
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
        } else {
            if (g_gx2.rpc_req_cv)   wiiu_cond_broadcast(g_gx2.rpc_req_cv);
            if (g_gx2.rpc_done_cv)  wiiu_cond_broadcast(g_gx2.rpc_done_cv);
            if (g_gx2.fg_state_cv)  wiiu_cond_broadcast(g_gx2.fg_state_cv);
            if (g_gx2.fg_resume_cv) wiiu_cond_broadcast(g_gx2.fg_resume_cv);
        }
    }
#else
    if (g_gx2.rpc_mtx) {
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        if (g_gx2.rpc_req_cv)   wiiu_cond_broadcast(g_gx2.rpc_req_cv);
        if (g_gx2.rpc_done_cv)  wiiu_cond_broadcast(g_gx2.rpc_done_cv);
        if (g_gx2.fg_state_cv)  wiiu_cond_broadcast(g_gx2.fg_state_cv);
        if (g_gx2.fg_resume_cv) wiiu_cond_broadcast(g_gx2.fg_resume_cv);
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    }
#endif
}

void gx2_device_shutdown_bounded(uint64_t timeout_ns) {
#ifdef __WIIU__
    if (!g_gx2.initialized && !g_gx2.owner_wiiu_thread && !g_gx2.rpc_mtx) return;
    if (__atomic_load_n(&g_gx2.fg_released, __ATOMIC_ACQUIRE) == 0u &&
        wiiu_platform_in_foreground()) {
        gx2_device_release_foreground();
    }
    gx2_device_signal_stop();

    uint64_t t0 = wiiu_time_ns();
    if (g_gx2.owner_wiiu_thread) {
        while (__atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u) {
            uint64_t now = wiiu_time_ns();
            if (timeout_ns == 0ull || (now > t0 && (now - t0) >= timeout_ns)) {
                break;
            }
            wiiu_sleep_ns(2000000ull);
        }
        if (__atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) != 0u) {
            wiiu_thread_join(g_gx2.owner_wiiu_thread);
            g_gx2.owner_wiiu_thread = NULL;
            g_gx2.owner_thread      = NULL;
        }
    }
    uint64_t now = wiiu_time_ns();
    uint64_t rem = (now > t0 && (now - t0) < timeout_ns) ? (timeout_ns - (now - t0)) : 0ull;
    gx2_compute_shutdown_bounded(rem);
    // NEVER call GX2Shutdown() or destroy rpc_mtx/conds on __WIIU__ exit.
    g_gx2.initialized = false;
#else
    (void)timeout_ns;
    gx2_device_shutdown();
#endif
}

static bool s_gx2_init_skip_wait = false;

void gx2_device_wait_init(void) {
    if (!g_gx2.owner_wiiu_thread || !g_gx2.rpc_mtx) return;
    if (!__atomic_load_n(&g_gx2.rpc_init_done, __ATOMIC_ACQUIRE)) {
#ifdef __WIIU__
        bool is_main_thread = (OSGetCurrentThread() == OSGetDefaultThread(1));
#endif
        wiiu_mutex_lock(g_gx2.rpc_mtx);
        while (!__atomic_load_n(&g_gx2.rpc_init_done, __ATOMIC_ACQUIRE) &&
               !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
               !s_owner_exited &&
               __atomic_load_n(&g_gx2.owner_exited, __ATOMIC_ACQUIRE) == 0u
#ifdef __WIIU__
               && __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
               ) {
            wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, 50000000ull);
#ifdef __WIIU__
            if (is_main_thread &&
                !__atomic_load_n(&g_gx2.rpc_init_done, __ATOMIC_ACQUIRE) &&
                !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)) {
                wiiu_mutex_unlock(g_gx2.rpc_mtx);
                WiiuProcState pst = wiiu_platform_proc_poll();
                wiiu_mutex_lock(g_gx2.rpc_mtx);
                if (pst == WIIU_PROC_EXITING) {
                    break;
                }
            }
#endif
        }
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    }
#ifdef __WIIU__
    wiiu_log_flush();
#endif
}

void gx2_device_init(void) {
    if (g_gx2.owner_wiiu_thread != NULL || __atomic_load_n(&g_gx2.rpc_init_done, __ATOMIC_ACQUIRE)) return;
    read_gfx_serial_config();
    read_gfx_submit_config();
    read_hw_scanout_576p_config();
    safe_mode_ensure_lock();
    OSFastMutex_Lock(&s_safe_mode_lock);
    s_gfx_submit_serial_cfg  = s_gfx_submit_serial;
    __atomic_store_n(&s_gpu_safe_level, GPU_SAFE_L0_NORMAL, __ATOMIC_RELEASE);
    s_gpu_fault_window_count = 0u;
    s_gpu_last_fault_ns      = 0ull;
    s_gpu_clean_since_ns     = 0ull;
    s_in_gpu_recovery        = false;
    OSFastMutex_Unlock(&s_safe_mode_lock);
    gx2_telem_set_gpu_safe_level(GPU_SAFE_L0_NORMAL);
    memset(&g_gx2, 0, sizeof g_gx2);
    memset(s_fence_ts, 0, sizeof s_fence_ts);
    s_fence_submitted_seq   = 0ull;
    s_fence_retired_seq     = 0ull;
    s_sync_submit_seq       = 0ull;
    s_sync_done_seq         = 0ull;
    s_sync_running_seq      = 0ull;
    s_owner_exited          = false;
    if (!s_desc_lock_inited) {
        OSFastMutex_Init(&s_desc_lock, "gx2_desc");
        s_desc_lock_inited = true;
    }
    s_desc_write            = 0u;
    s_desc_read             = 0u;
    s_desc_waiters          = 0u;
    s_batch_submit_seq      = 0ull;
    s_batch_pub_seq         = 0ull;
    s_batch_pub_inited      = false;
    s_prev_gpu_retire_ns    = 0ull;
    s_prev_flip_end_ns      = 0ull;
    s_in_present_flip_wait  = false;
    s_flip_wait_had_flush   = false;
    s_in_fifo_present       = false;
    s_present_slot_released = false;
    s_gx2_need_idle_notify  = false;
    __atomic_store_n(&g_gx2_fifo_pending, 0u, __ATOMIC_RELEASE);
    gx2_reset_flush_coalesce_state();
#ifdef __WIIU__
    s_present_thread        = NULL;
    s_acnh_main_thread      = NULL;
#endif
    memset(s_cas_ubo_valid, 0, sizeof s_cas_ubo_valid);
    g_gx2.drs_scale_x       = 1.0f;
    g_gx2.drs_scale_y       = 1.0f;
    g_gx2.drs_min_scale     = s_drs_steps[DRS_ISLAND_EMERG_STEP]; // 0.5625f heavy outdoor emergency floor (62.5% panic / 68.75% auto)
    g_gx2.drs_max_scale     = 1.0f;
    g_gx2.drs_ema_ms        = 0.0f;
    g_gx2.drs_cpu_ema_ms    = 0.0f;
    s_drs_cpu_ema_ms        = 0.0f;
    s_drs_pending_cpu       = -1.0f;
    g_gx2.frame_drs_scale   = 1.0f;
    g_gx2.drs_step_idx      = DRS_MAX_STEP; // Start at 100% (1024x576)
    g_gx2.drs_override_step = -1;
    // Adaptive 3D-scene DRS (68.75%..100% auto, 62.5% panic, 56.25% heavy outdoor emergency on whitelisted 1024x576 & rscale-verified 512x288 RTs;
    // UI/HUD 1280x720, shadows, NV12 video, and mipmapped DOF chains always stay 100% native).
    g_gx2.drs_enabled       = true;
    g_gx2.win_drawn_drs_x   = 1.0f;
    g_gx2.win_drawn_drs_y   = 1.0f;
    g_gx2.cas_sharpness     = 0.20f;
    g_gx2.swap_interval     = 2; // ACNH 30 FPS soft-paced target over 60 Hz hardware flip
    g_gx2.drc_mirror_tv     = true;
    g_gx2.hw_scanout_576p   = s_hw_scanout_576p;
    g_gx2.enable_fxaa       = s_enable_fxaa;
    s_fxaa_active           = true;
    s_fxaa_streak           = 0u;
    LOG("[nvn/swap] startup default stored=%d hardware=%d\n",
        g_gx2.swap_interval, s_hw_swap_interval);

    g_gx2.rpc_mtx      = wiiu_mutex_create();
    g_gx2.rpc_req_cv   = wiiu_cond_create();
    g_gx2.rpc_done_cv  = wiiu_cond_create();
    g_gx2.fg_state_cv  = wiiu_cond_create();
    g_gx2.fg_resume_cv = wiiu_cond_create();
    __atomic_store_n(&g_gx2.fg_releasing,   0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_gx2.fg_released,    0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_gx2.fg_acquire_req, 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&g_gx2.owner_exited,   0u, __ATOMIC_RELEASE);

#ifdef __WIIU__
    // Register ProcUI foreground callbacks BEFORE spawning Core 0 AcnhGx2Owner so a
    // pre-Frame-1 Wii U Menu foreground bounce can never miss Core 0 parking/resuming!
    wiiu_platform_register_fg_cbs(gx2_device_release_foreground, gx2_device_acquire_foreground_begin);
#endif

    // Spawn dedicated Core 0 GX2 owner thread (prio 10: higher than workers 16..24,
    // keeps Core 1's 2 MiB L2 cache 100% free for AcnhMain!)
    g_gx2.owner_wiiu_thread = wiiu_thread_create("AcnhGx2Owner", gx2_owner_thread_main,
                                                 NULL, 131072u, 10, WIIU_CORE_AUX);
    if (!g_gx2.owner_wiiu_thread) {
        FATAL("gx2: failed to create Core 0 AcnhGx2Owner thread");
    }
    if (!s_gx2_init_skip_wait) {
        gx2_device_wait_init();
    }
}

void gx2_device_init_async(void) {
    s_gx2_init_skip_wait = true;
    gx2_device_init();
    s_gx2_init_skip_wait = false;
}

int nvn_wiiu_init_async(void) {
    nvn_register_all();
    gx2_device_init_async();
    return 0;
}

int nvn_wiiu_wait_init(void) {
    gx2_device_wait_init();
    return 0;
}

void gx2_device_shutdown(void) {
#ifdef __WIIU__
    gx2_device_shutdown_bounded(300000000ull);
#else
    if (!g_gx2.initialized && !g_gx2.owner_wiiu_thread && !g_gx2.rpc_mtx) return;
    gx2_device_stop_owner_for_release();
    if (g_gx2.fg_resume_cv) { wiiu_cond_destroy(g_gx2.fg_resume_cv); g_gx2.fg_resume_cv = NULL; }
    if (g_gx2.fg_state_cv)  { wiiu_cond_destroy(g_gx2.fg_state_cv);  g_gx2.fg_state_cv  = NULL; }
    if (g_gx2.rpc_done_cv)  { wiiu_cond_destroy(g_gx2.rpc_done_cv);  g_gx2.rpc_done_cv  = NULL; }
    if (g_gx2.rpc_req_cv)   { wiiu_cond_destroy(g_gx2.rpc_req_cv);   g_gx2.rpc_req_cv   = NULL; }
    if (g_gx2.rpc_mtx)      { wiiu_mutex_destroy(g_gx2.rpc_mtx);     g_gx2.rpc_mtx      = NULL; }
    s_batch_submit_seq    = 0ull;
    s_batch_pub_seq       = 0ull;
    s_batch_pub_inited    = false;
    s_desc_write          = 0u;
    s_desc_read           = 0u;
    s_desc_waiters        = 0u;
    s_fence_submitted_seq = 0ull;
    s_fence_retired_seq   = 0ull;
    s_sync_submit_seq     = 0ull;
    s_sync_done_seq       = 0ull;
    s_sync_running_seq    = 0ull;
    s_owner_exited        = false;
    s_gx2_need_idle_notify = false;
    __atomic_store_n(&g_gx2_fifo_pending, 0u, __ATOMIC_RELEASE);
    gx2_reset_flush_coalesce_state();
    memset(&g_gx2, 0, sizeof g_gx2);
#endif
}

void backend_init(void)     { gx2_device_init(); }
void backend_shutdown(void) { gx2_device_shutdown(); }

// ================================================================== Present + Luma CAS + DRC Mirror
// Normalize SRGB_R8_G8_B8_A8 -> UNORM_R8_G8_B8_A8 before scanbuffer copy so both real Latte
// gx2.rpl (UNORM TV/DRC scanbuffers) and Cemu 2.6 Vulkan (UNORM host swapchain) copy raw
// display-referred sRGB bytes identically without double-gamma linearization.
static inline void gx2_scanout_copy_cb(const GX2ColorBuffer *cb) {
    GX2ColorBuffer scan_cb = *cb;
    if (scan_cb.surface.format == GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8) {
        scan_cb.surface.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
        GX2InitColorBufferRegs(&scan_cb);
    }
    GX2CopyColorBufferToScanBuffer(&scan_cb, GX2_SCAN_TARGET_TV);
    if (g_gx2.drc_enabled) {
        GX2CopyColorBufferToScanBuffer(&scan_cb, GX2_SCAN_TARGET_DRC);
    }
}

static bool gx2_can_direct_hw_scanout(const Gx2TexBackend *src, const int crop[4],
                                      uint32_t tv_w, uint32_t tv_h,
                                      float frame_drs_scale,
                                      float win_drawn_drs_x, float win_drawn_drs_y,
                                      bool hw_scanout_576p) {
    (void)frame_drs_scale;
    if (!hw_scanout_576p || !src) return false;
    // Bypass present shader whenever the swapchain RT itself was drawn full-frame (win_drawn_drs == 1.0):
    // ACNH tonemaps/upscales 3D DRS into the full 1024x576 swapchain, so any frame where FXAA turns OFF
    // (>28.5 ms panic or <16 draws) goes straight to zero-cost Direct HW Scanout instead of wasting
    // 1.5-2 ms amplifying raw jaggies with CAS.
    if (win_drawn_drs_x < 0.999f || win_drawn_drs_y < 0.999f) {
        return false;
    }
    if (!src->has_cb || !src->cb.surface.image || src->cb.surface.image != src->tex.surface.image) {
        return false;
    }
    if (src->width != tv_w || src->height != tv_h ||
        src->cb.surface.width != tv_w || src->cb.surface.height != tv_h) {
        return false;
    }
    if (src->cb.surface.dim != GX2_SURFACE_DIM_TEXTURE_2D ||
        src->cb.surface.aa != GX2_AA_MODE1X ||
        src->cb.viewMip != 0u || src->cb.viewFirstSlice != 0u || src->cb.viewNumSlices != 1u) {
        return false;
    }
    GX2SurfaceFormat fmt = src->cb.surface.format;
    if (fmt != GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8 &&
        fmt != GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8) {
        return false;
    }
    if (crop) {
        if (crop[0] != 0 || crop[1] != 0) return false;
        if ((crop[2] > 0 && (uint32_t)crop[2] < src->width) ||
            (crop[3] > 0 && (uint32_t)crop[3] < src->height)) {
            return false;
        }
    }
    return true;
}

// Wave Q1: Release the producer present slot immediately after Frame N's GX2SwapScanBuffers()+GX2Flush()
// (before flip_wait) so Core 2 (AcnhPresent) and Core 1 (AcnhMain) begin building Frame N+1 during Frame N's
// VBlank wait. GX2_JOB_PRESENT(N+1) stays strictly serialized behind flip_wait(N) in s_fifo on Core 0.
// Guarded by s_in_fifo_present/s_present_slot_released so in_flight_presents is decremented strictly once,
// and disabled in diagnostic s_gfx_serial_present mode.
static inline void gx2_release_present_slot_early(void) {
    if (!s_in_fifo_present || s_present_slot_released || s_gfx_serial_present || !g_gx2.rpc_mtx) {
        return;
    }
    bool notify_idle = false;
    wiiu_mutex_lock(g_gx2.rpc_mtx);
    if (g_gx2.in_flight_presents > 0u) {
        g_gx2.in_flight_presents--;
    }
    s_present_slot_released = true;
    // Frame N's GX2SwapScanBuffers()+GX2Flush()+GX2SetTVEnable() are committed before flip_wait:
    // if no Frame N+1 FIFO job is queued yet, clear g_gx2_fifo_pending=0 BEFORE waking Core 2/1
    // and notify Core 0 SMP helpers with a full barrier so they never sleep across flip_wait!
    if (g_gx2.fifo_head == g_gx2.fifo_tail) {
        notify_idle = gx2_clear_fifo_pending_locked();
    }
    wiiu_cond_broadcast(g_gx2.rpc_done_cv);
    wiiu_mutex_unlock(g_gx2.rpc_mtx);
    if (notify_idle) {
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        gx2_notify_amc_idle();
    }
}

// Wave W.3 / W.10: DRS-aware GPU-budget-gated 1-pass Luma-FXAA 3.11 Console with asymmetric
// frame-hold hysteresis:
//   - DRS floor 0.625f (62.5%..100%): keeps FXAA active across outdoor MainField (68.75%/75%),
//     Tent (87.5%), cTitle, Airport, and menus; only disables on 56.25% emergency DRS.
//   - DRS-aware GPU hysteresis (no cpu_ema inflation):
//       At DRS < 100%: OFF >= 28.5 ms (x4) -> Direct HW Scanout, ON <= 24.5 ms (x30).
//                      (FXAA replaces CAS at ~0 extra MEM2 bytes & ~0.6 ms TMU, staying ON on all
//                       normal 22-26 ms outdoor frames while dropping cleanly on >28.5 ms panic.)
//       At DRS = 100%: OFF >= 23.0 ms (x4) -> Direct HW Scanout, ON <= 20.0 ms (x30).
//   - Safety exclusions: opt-out, movie drain, < 16 draws, depth/compressed, tiny RTs, R8/RG8.
static bool gx2_present_select_fxaa(const Gx2TexBackend *src, uint32_t frame_draws,
                                    float frame_drs_scale, float gpu_ms,
                                    bool enable_fxaa, bool movie_draining,
                                    bool *fxaa_active_state, uint8_t *fxaa_hold_streak) {
    if (!enable_fxaa || !src || !src->tex.surface.image || !fxaa_active_state || !fxaa_hold_streak) {
        return false;
    }
    if (movie_draining || frame_draws < 16u || src->is_depth || src->is_compressed) {
        return false;
    }
    if (src->width < 256u || src->height < 144u) {
        return false;
    }
    if (src->gx2_fmt == GX2_SURFACE_FORMAT_UNORM_R8 ||
        src->gx2_fmt == GX2_SURFACE_FORMAT_UNORM_R8_G8) {
        return false;
    }
    if (frame_drs_scale < 0.625f) {
        *fxaa_active_state = false;
        *fxaa_hold_streak  = 0u;
        return false;
    }
    const bool    drs_active      = (frame_drs_scale < 0.999f);
    const float   fxaa_off_ms     = drs_active ? 28.5f : 23.0f;
    const float   fxaa_on_ms      = drs_active ? 24.5f : 20.0f;
    const uint8_t fxaa_off_frames = 4u;
    const uint8_t fxaa_on_frames  = 30u;
    if (*fxaa_active_state) {
        if (gpu_ms >= fxaa_off_ms) {
            if (*fxaa_hold_streak < 250u) (*fxaa_hold_streak)++;
            if (*fxaa_hold_streak >= fxaa_off_frames) {
                *fxaa_active_state = false;
                *fxaa_hold_streak  = 0u;
            }
        } else {
            *fxaa_hold_streak = 0u;
        }
    } else {
        if (gpu_ms <= fxaa_on_ms) {
            if (*fxaa_hold_streak < 250u) (*fxaa_hold_streak)++;
            if (*fxaa_hold_streak >= fxaa_on_frames) {
                *fxaa_active_state = true;
                *fxaa_hold_streak  = 0u;
            }
        } else {
            *fxaa_hold_streak = 0u;
        }
    }
    return *fxaa_active_state;
}

// Dynamic fallback CAS sharpness: gentle base_sharp at 100%, ramping 0.25 -> 0.30 across [85%, 100%),
// and hard-capped <= 0.10f whenever frame_drs_scale < 0.85f so fallback CAS NEVER sharpens
// staircased low-DRS edges even if triggered (e.g. sub-rect crop or FXAA shader absent).
static float gx2_present_cas_sharpness(float base_sharp, float frame_drs_scale) {
    float hi_sharp = (base_sharp > 0.30f) ? base_sharp : 0.30f;
    float t_sharp  = (1.0f - frame_drs_scale) * 4.0f; // 0.0 at 100%, 1.0 at <= 75%
    if (t_sharp < 0.0f) t_sharp = 0.0f;
    if (t_sharp > 1.0f) t_sharp = 1.0f;
    float dyn_sharp;
    if (frame_drs_scale >= 0.999f) {
        dyn_sharp = base_sharp;
    } else {
        float drs_lo = (base_sharp > 0.25f) ? base_sharp : 0.25f;
        dyn_sharp = drs_lo + t_sharp * (hi_sharp - drs_lo);
    }
    if (frame_drs_scale < 0.85f && dyn_sharp > 0.10f) {
        dyn_sharp = 0.10f;
    }
    if (dyn_sharp < 0.0f) dyn_sharp = 0.0f;
    if (dyn_sharp > 1.0f) dyn_sharp = 1.0f;
    return dyn_sharp;
}

void gx2_present(NvnTexture *tex, const int crop[4]) {
    if (!g_gx2.initialized) return;
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) return;
#ifdef __WIIU__
    if (__builtin_expect(__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u ||
                         __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) != 0u, 0)) return;
#endif
    s_gx2_need_idle_notify = true;
    uint64_t t_pres_start = wiiu_time_ns();

    // Close any active NVN render pass and drain queued surface copies outside pass
    gx2_replay_end_active_pass();
    gx2_tex_flush_pending_uploads();

    if (__builtin_expect(__atomic_load_n(&g_gx2.gpu_faulted, __ATOMIC_RELAXED), 0)) {
        LOG("[gx2] WARNING: gpu_faulted flag observed in present, running Core-0 recovery\n");
        gx2_recover_from_gpu_fault_on_owner(GX2_WAIT_SITE_PRESENT_RECOVER);
    }

    Gx2TexBackend *src = tex ? gx2_tex_get_or_create(tex, false) : NULL;
    if (src) {
        gx2_tex_flush_pending_uploads();
    }
    const uint32_t tv_w = g_gx2.tv_cb.surface.width  ? g_gx2.tv_cb.surface.width  : GX2_TV_WIDTH;
    const uint32_t tv_h = g_gx2.tv_cb.surface.height ? g_gx2.tv_cb.surface.height : GX2_TV_HEIGHT;

    if (src && src->tex.surface.image) {
        // Ensure source color buffer writes are visible to texture fetch / copy engine
        GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                      src->tex.surface.image, src->tex.surface.imageSize);
        src->cb_inval_dirty     = false;
        src->cb_inval_mip_dirty = false;
        gx2_tex_sync_fast_flags(src);

        const float fxaa_gpu_ms = (g_gx2.drs_ema_ms > 0.01f) ? g_gx2.drs_ema_ms : g_gx2.last_gpu_busy_ms;
        const bool  use_fxaa    = gx2_present_select_fxaa(src, g_gx2.frame_draws,
                                                          g_gx2.frame_drs_scale, fxaa_gpu_ms,
                                                          g_gx2.enable_fxaa,
                                                          wiiu_mem2_movie_is_draining(),
                                                          &s_fxaa_active, &s_fxaa_streak);
        Gx2ShaderProg *fxaa = use_fxaa ? gx2_shader_get_fxaa() : NULL;
        if (!fxaa &&
            gx2_can_direct_hw_scanout(src, crop, tv_w, tv_h,
                                      g_gx2.frame_drs_scale,
                                      g_gx2.win_drawn_drs_x, g_gx2.win_drawn_drs_y,
                                      g_gx2.hw_scanout_576p)) {
            // Full-swapchain 1024x576 RGBA8/SRGB (win_drawn_drs == 1.0, FXAA OFF/bypassed):
            // skip fullscreen present shader pass and scan out directly via Latte's D1 HW scaler.
            gx2_scanout_copy_cb(&src->cb);
            gx2_replay_after_direct_scanout();
            goto do_swap;
        }

        Gx2ShaderProg *present_prog = fxaa ? fxaa : gx2_shader_get_cas();
        uint32_t cas_slot = (uint32_t)(g_gx2.frame_count % 3u);
        void    *cas_ubo  = g_gx2.cas_ubo[cas_slot];
        if (present_prog && present_prog->vs && present_prog->ps && g_gx2.cas_vbo && cas_ubo) {
            // 1-pass Luma-FXAA (comfortable GPU headroom) or fallback Luma CAS into tv_cb
            float ubo_data[8];
            float sw = (float)(src->width  ? src->width  : tv_w);
            float sh = (float)(src->height ? src->height : tv_h);
            ubo_data[0] = 1.0f / sw;            // _MainTex_TexelSize.x
            ubo_data[1] = 1.0f / sh;            // _MainTex_TexelSize.y
            ubo_data[2] = sw;                   // _MainTex_TexelSize.z
            ubo_data[3] = sh;                   // _MainTex_TexelSize.w
            float crop_sx = 1.0f, crop_sy = 1.0f;
            if (crop && crop[2] > 0 && crop[3] > 0 && src->width && src->height) {
                crop_sx = (float)crop[2] / sw;
                crop_sy = (float)crop[3] / sh;
                if (crop_sx > 1.0f) crop_sx = 1.0f;
                if (crop_sy > 1.0f) crop_sy = 1.0f;
            }
            // Dynamic fallback CAS sharpness (capped <= 0.10f when frame_drs_scale < 0.85f)
            float dyn_sharp = gx2_present_cas_sharpness(g_gx2.cas_sharpness, g_gx2.frame_drs_scale);
            ubo_data[4] = dyn_sharp;                    // _CasParams.x (_CasSharpness)
            // Couple CAS/FXAA UV strictly to the DRS scale actually used when drawing into the swapchain RT
            ubo_data[5] = g_gx2.win_drawn_drs_x * crop_sx;
            ubo_data[6] = g_gx2.win_drawn_drs_y * crop_sy;
            ubo_data[7] = 0.0f;
            // Skip cas_ubo write + flush when this triple-buffered slot already holds identical params
            if (!s_cas_ubo_valid[cas_slot] || memcmp(ubo_data, s_last_cas_ubo[cas_slot], sizeof ubo_data) != 0) {
                // Latte R600 uniform blocks (GX2Set*UniformBlock) are read in Little-Endian byte order!
                uint8_t *dst_ubo = (uint8_t *)cas_ubo;
                for (int i = 0; i < 8; i++) {
                    uint32_t bits;
                    memcpy(&bits, &ubo_data[i], 4);
                    le_st32(dst_ubo + i * 4, bits);
                }
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK,
                              cas_ubo, GX2_UNIFORM_BLOCK_ALIGNMENT);
                memcpy(s_last_cas_ubo[cas_slot], ubo_data, sizeof ubo_data);
                s_cas_ubo_valid[cas_slot] = true;
            }

            // Always restore GX2ContextState + UNIFORM_BLOCK + HalfZ before CAS/FXAA present on real HW
            gx2_restore_context_state();
            GX2SetColorBuffer(&g_gx2.tv_cb, GX2_RENDER_TARGET_0);
            GX2SetDepthBuffer(&g_gx2.tv_db);
            GX2SetViewport(0.0f, 0.0f, (float)tv_w, (float)tv_h, 0.0f, 1.0f);
            GX2SetScissor(0, 0, tv_w, tv_h);
            GX2SetDepthOnlyControl(GX2_DISABLE, GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS);
            GX2SetPolygonControl(GX2_FRONT_FACE_CCW, GX2_DISABLE, GX2_DISABLE, GX2_DISABLE,
                                 GX2_POLYGON_MODE_TRIANGLE, GX2_POLYGON_MODE_TRIANGLE,
                                 GX2_DISABLE, GX2_DISABLE, GX2_DISABLE);
            GX2SetAlphaTest(GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
            GX2SetAlphaToMask(GX2_DISABLE, GX2_ALPHA_TO_MASK_MODE_NON_DITHERED);
            GX2SetColorControl(GX2_LOGIC_OP_COPY, 0, GX2_DISABLE, GX2_ENABLE);
            GX2SetTargetChannelMasks(GX2_CHANNEL_MASK_RGBA, (GX2ChannelMask)0,
                                     (GX2ChannelMask)0, (GX2ChannelMask)0,
                                     (GX2ChannelMask)0, (GX2ChannelMask)0,
                                     (GX2ChannelMask)0, (GX2ChannelMask)0);
            GX2SetFetchShader(gx2_fetch_shader_get_fs_tri());
            GX2SetVertexShader(present_prog->vs);
            GX2SetPixelShader(present_prog->ps);
            GX2SetAttribBuffer(0, 12u * sizeof(float), 4u * sizeof(float), g_gx2.cas_vbo);
            GX2SetPixelUniformBlock(0, GX2_UNIFORM_BLOCK_ALIGNMENT, cas_ubo);
            // Sample SRGB swapchain via raw UNORM view so CAS runs on display-referred sRGB bytes
            // and writes directly into UNORM tv_cb without linearizing without re-encoding.
            GX2Texture src_raw = src->tex;
            if (src_raw.surface.format == GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8) {
                src_raw.surface.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
                gx2_init_texture_regs_exact(&src_raw, false);
                GX2SetPixelTexture(&src_raw, 0);
            } else {
                GX2SetPixelTexture(&src->tex, 0);
            }
            GX2SetPixelSampler(&g_gx2.cas_sampler, 0);
            GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 3, 0, 1);
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          g_gx2.tv_cb.surface.image, g_gx2.tv_cb.surface.imageSize);
            gx2_replay_invalidate_state_cache();
        } else if (src->width == tv_w && src->height == tv_h &&
                   src->gx2_fmt == g_gx2.tv_cb.surface.format) {
            // Fast direct surface copy when CAS shader is not present in wiiu_shaders.pak
            GX2CopySurface(&src->tex.surface, 0, 0, &g_gx2.tv_cb.surface, 0, 0);
            g_gx2.ctx_dirty = true;
            gx2_replay_invalidate_state_cache();
        } else if (src->has_cb) {
            // Fallback direct scanout from source color buffer
            gx2_scanout_copy_cb(&src->cb);
            gx2_replay_after_direct_scanout();
            goto do_swap;
        }
    }

    // Hardware TV + DRC scanout (DRC mirrors TV via Latte's built-in scanout downscaler)
    GX2CopyColorBufferToScanBuffer(&g_gx2.tv_cb, GX2_SCAN_TARGET_TV);
    if (g_gx2.drc_enabled) {
        GX2CopyColorBufferToScanBuffer(&g_gx2.tv_cb, GX2_SCAN_TARGET_DRC);
    }
    // GX2CopyColorBufferToScanBuffer can clobber GX2ContextState on real hardware: force restore next frame!
    g_gx2.ctx_dirty = true;
    gx2_replay_invalidate_state_cache();

do_swap: {
    // Respect the requested window cadence on every scene, including low-draw
    // UI/loading animation. Draw count remains a cache/profiling classification.
    uint32_t snap_draws       = g_gx2.frame_draws;
    acnh_render_trace_frame(snap_draws);
    uint32_t snap_passes      = g_gx2.frame_passes;
    uint32_t snap_win_draws   = g_gx2.frame_win_draws;
    uint32_t snap_depth_draws = g_gx2.frame_depth_draws;
    uint32_t snap_clears      = g_gx2.frame_clears;
    uint32_t snap_tex_uploads = g_gx2.frame_tex_uploads;
    uint32_t snap_drains      = g_gx2.frame_drains;
    uint64_t snap_replay_ns      = g_gx2.cur_frame_replay_ns;
    uint64_t snap_owner_idle_ns  = g_gx2.cur_frame_owner_idle_after_flush_ns;
    uint64_t snap_first_kick_ns  = g_gx2.t_first_gpu_kick_ns;
    uint64_t snap_first_flush_ns = g_gx2.t_first_flush_ns;
    float    snap_drs_x          = g_gx2.frame_drs_scale;
    uint32_t snap_src_w         = src ? (uint32_t)src->width  : 0u;
    uint32_t snap_src_h         = src ? (uint32_t)src->height : 0u;

    bool is_loading_mode = false;
    if (snap_draws <= 42u) {
        if (s_low_draw_streak < 1000u) s_low_draw_streak++;
        if (gx2_query_stage_load_hint()) {
            s_load_hint_latched = true;
        }
        uint32_t load_thresh = s_load_hint_latched ? 4u : 30u;
        if (s_low_draw_streak >= load_thresh) {
            is_loading_mode = true;
        }
    } else {
        s_low_draw_streak   = 0u;
        s_load_hint_latched = false;
        is_loading_mode     = false;
    }

    bool reached_sustained_3d = false;
    if (snap_draws >= 60u) {
        if (s_sustained_3d_frames < 120u) {
            s_sustained_3d_frames++;
            if (s_sustained_3d_frames == 90u) {
                reached_sustained_3d = true;
            }
        }
    } else {
        s_sustained_3d_frames = 0u;
    }
    bool sustained_3d = (s_sustained_3d_frames >= 90u);

    // Pre-swap remains strictly zero-I/O: only classify mode transitions here;
    // run fs_wiiu_trim_save_cache_ex() after GX2SwapScanBuffers().
    bool entered_load_mode = false;
    if (is_loading_mode) {
        if (s_trimmed_for_3d) {
            entered_load_mode = true;
            s_trimmed_for_3d  = false;
        }
    }
    bool entered_3d_mode = (snap_draws >= 200u && !s_trimmed_for_3d);
    if (entered_3d_mode) {
        s_trimmed_for_3d = true;
    }

    // Kick Frame N's GPU work immediately, capture its exact submit timestamp BEFORE Frame N+1
    // jobs execute, and rotate the 3-slot UBO ring + reap deferred frees.
    gx2_flush_staged_cpu_to_gpu_hook();
    GX2Flush();
    OSTime   frame_submit_ts  = GX2GetLastSubmittedTimeStamp();
    gx2_note_flush_on_owner(frame_submit_ts);
    uint64_t t_pre_vsync      = wiiu_time_ns();
    if (snap_first_flush_ns == 0ull) {
        snap_first_flush_ns = t_pre_vsync;
    }

    g_gx2.flip_wait_ns = 0ull;
    gx2_replay_flip_ubo_ring();
    uint64_t snap_flip_wait_ns = g_gx2.flip_wait_ns;
    gx2_tex_reap_deferred();
    static uint32_t s_cmdbuf_trim_defer = 0u;
    {
        // Stagger periodic MEM2 trims: bounded single-pass tex trim on phases 0/15 (max 10/trim -> <0.2 ms),
        // cmdbuf trim deferred to post-swap on phases 8/23 when Stage 8 Layer3D is NOT active,
        // and VBO trim on frame % 60 == 25.
        uint32_t trim_phase = (uint32_t)(g_gx2.frame_count % 30u);
        if (trim_phase == 0u || trim_phase == 15u) {
            extern size_t gx2_tex_mem2_bytes(void);
            extern size_t gx2_tex_mem2_budget_bytes(void);
            if (gx2_tex_mem2_bytes() > gx2_tex_mem2_budget_bytes()) {
                gx2_tex_trim_mem2_budget();
            }
        } else if (trim_phase == 8u || trim_phase == 23u) {
            if (s_cmdbuf_trim_defer == 0u) {
                uint32_t ovf_b  = nvn_cmdbuf_overflow_bytes();
                size_t   cb_tot = wiiu_mem2_cmdbuf_total_bytes();
                if (ovf_b > (5200u * 1024u) ||
                    (cb_tot > 0u && wiiu_mem2_cmdbuf_free_approx() < (1536u * 1024u))) {
                    s_cmdbuf_trim_defer = 1u;
                }
            }
        } else if (trim_phase == 25u && (g_gx2.frame_count % 60u) == 25u) {
            if (wiiu_mem2_free_bytes() < (18u << 20)) {
                gx2_replay_trim_mem2(5u << 20, 60u);
            }
        }
    }
    uint64_t t_after_flip = wiiu_time_ns();

    g_gx2.frame_count++;
    uint64_t snap_frame_num   = g_gx2.frame_count;
    g_gx2.last_frame_draws    = snap_draws;
    g_gx2.cur_frame_replay_ns = 0ull;
    g_gx2.cur_frame_owner_idle_after_flush_ns = 0ull;
    g_gx2.t_first_gpu_kick_ns = 0ull;
    g_gx2.t_first_flush_ns    = 0ull;
    g_gx2.frame_draws         = 0u;
    g_gx2.frame_passes        = 0u;
    g_gx2.frame_clears        = 0u;
    g_gx2.frame_win_draws     = 0u;
    g_gx2.frame_depth_draws   = 0u;
    g_gx2.frame_tex_uploads   = 0u;
    g_gx2.frame_ubo_wraps     = 0u;
    g_gx2.frame_drains        = 0u;
    g_gx2.frame_flushes       = 0u;
    g_gx2.frame_sync_waits    = 0u;
    g_gx2.win_drawn_drs_x     = 1.0f;
    g_gx2.win_drawn_drs_y     = 1.0f;

    // Note: Do NOT call gx2_notify_amc_idle() here while g_gx2_fifo_pending==1 (and before
    // GX2SwapScanBuffers()): helpers wake, see g_gx2_fifo_pending==1, and immediately sleep again.
    // Instead, gx2_clear_fifo_pending_and_notify_idle() wakes helpers AFTER g_gx2_fifo_pending=0
    // + full SEQ_CST barrier inside pace_sleep, gx2_release_present_slot_early(), and flip_wait.

#ifdef __WIIU__
    uint64_t t_after_twin = t_after_flip;
    if (__builtin_expect(g_wiiu_twin_timing_active != 0u, 0) &&
        !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
        __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u) {
        uint64_t twin_submit_ns = snap_first_flush_ns ? snap_first_flush_ns
                                : (snap_first_kick_ns ? snap_first_kick_ns : t_pres_start);
        if (s_prev_gpu_retire_ns > twin_submit_ns) twin_submit_ns = s_prev_gpu_retire_ns;
        if (s_prev_flip_end_ns   > twin_submit_ns) twin_submit_ns = s_prev_flip_end_ns;
        if (twin_submit_ns > t_pre_vsync) twin_submit_ns = t_pre_vsync;
        wiiu_twin_sim_gpu_retire(snap_draws, twin_submit_ns);
        t_after_twin = wiiu_time_ns();
    }
    uint64_t t_gpu_retire = (GX2GetRetiredTimeStamp() >= frame_submit_ts) ? t_after_twin : 0ull;
#else
    uint64_t t_gpu_retire = (GX2GetRetiredTimeStamp() >= frame_submit_ts) ? t_after_flip : 0ull;
#endif
    uint64_t t_pace_start = wiiu_time_ns();
    uint64_t pace_slept_ns = 0ull;

    // Protect Frame N+1 early drains across BOTH pace_sleep and flip-wait so Frame N+1's
    // t_first_flush_ns / t_first_gpu_kick_ns never get stamped earlier than Frame N's flip.
    s_in_present_flip_wait = true;
    s_flip_wait_had_flush  = false;

    // Interval2/3/4 requests30/20/15fps over60Hz hardware flips. Preserve a
    //12ms lead so presentation lands on the target VSync without a hard divisor
    // dropping a slightly slow30fps frame directly to15fps.
    // Instead of dead sleeping during pace_sleep, opportunistically drain Frame N+1 non-present
    // FIFO jobs while rem > 0 and wake immediately on rpc_req_cv when Core 1 submits work.
    if (g_gx2.swap_interval >= 2) {
        s_pace_deadline_ns = pace_next_deadline_ns(g_gx2.swap_interval,
            s_pace_deadline_ns, g_gx2.frame_start_ns, t_pace_start);
        while (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
               && __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u
#endif
               ) {
                if (!t_gpu_retire && GX2GetRetiredTimeStamp() >= frame_submit_ts) {
                    t_gpu_retire = wiiu_time_ns();
                }
                uint64_t now_p = wiiu_time_ns();
                uint64_t rem = pace_sleep_remaining_ns(s_pace_deadline_ns, now_p);
                if (rem == 0ull) break;

                bool can_drain_pace = !__atomic_load_n(&g_gx2.gpu_faulted, __ATOMIC_RELAXED) &&
                                      (gx2_safe_mode_level() == GPU_SAFE_L0_NORMAL);
                // Never drain Frame N+1 GX2_JOB_BATCH before GX2SwapScanBuffers(N): inserting
                // Frame N+1 3D draws ahead of Frame N's flip packet in Latte's PM4 ring forces
                // Frame N to wait for Frame N+1's GPU work before flipping. Keep pace_sleep
                // limited to lightweight non-batch jobs (destroys/desc-syncs) and drain batches
                // strictly in the post-swap flip-wait loop.
                const bool allow_batch_pace = false;
                if (can_drain_pace && gx2_owner_drain_one_non_present_now(allow_batch_pace)) {
                    if (!t_gpu_retire && GX2GetRetiredTimeStamp() >= frame_submit_ts) {
                        t_gpu_retire = wiiu_time_ns();
                    }
                    continue;
                }

                uint64_t pace_cap = !t_gpu_retire
                                  ? ((snap_draws >= 350u) ? 2000000ull : 500000ull)
                                  : 16000000ull;
                uint64_t wait_to  = (rem > pace_cap) ? pace_cap : rem;
                if (g_gx2.rpc_mtx) {
                    wiiu_mutex_lock(g_gx2.rpc_mtx);
                    bool fifo_has_work = can_drain_pace &&
                        (g_gx2.fifo_head != g_gx2.fifo_tail) &&
                        gx2_job_is_drainable(s_fifo[g_gx2.fifo_head & (GX2_FIFO_CAP - 1u)].kind, allow_batch_pace);
                    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
#ifdef __WIIU__
                        __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u &&
#endif
                        !fifo_has_work) {
                        if (wait_to >= 2000000ull) {
                            gx2_clear_fifo_pending_and_notify_idle();
                        }
                        __atomic_store_n(&g_gx2.owner_sleeping, 1u, __ATOMIC_RELEASE);
                        wiiu_cond_timedwait_ns(g_gx2.rpc_req_cv, g_gx2.rpc_mtx, wait_to);
                        __atomic_store_n(&g_gx2.owner_sleeping, 0u, __ATOMIC_RELEASE);
                    }
                    wiiu_mutex_unlock(g_gx2.rpc_mtx);
                } else {
                    wiiu_sleep_ns(wait_to);
                }
            }
            if (g_gx2.fifo_head != __atomic_load_n(&g_gx2.fifo_tail, __ATOMIC_ACQUIRE)) {
                __atomic_store_n(&g_gx2_fifo_pending, 1u, __ATOMIC_RELEASE);
            }
            uint64_t t_pace_end = wiiu_time_ns();
            if (t_pace_end > t_pace_start) pace_slept_ns = t_pace_end - t_pace_start;
    } else {
        s_pace_deadline_ns = 0ull;
    }
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
                         || __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u
#endif
                         , 0)) {
        s_in_present_flip_wait = false;
        gx2_release_present_slot_early();
        return;
    }
    bool gpu_retired_before_swap = (t_gpu_retire != 0ull);

    uint32_t sc_before = 0u, fc_before = 0u;
    OSTime   lf_before = 0,  lv_before = 0;
    GX2GetSwapStatus(&sc_before, &fc_before, &lf_before, &lv_before);

    GX2SwapScanBuffers();
    gx2_flush_staged_cpu_to_gpu_hook();
    GX2Flush();
    gx2_note_flush_on_owner(GX2GetLastSubmittedTimeStamp());
    uint64_t t_after_swap_kick = wiiu_time_ns();
    // Exact WUT WHBGfxFinishRender() sequence: enable TV & DRC AFTER GX2SwapScanBuffers()+GX2Flush()
    GX2SetTVEnable(GX2_TRUE);
    if (g_gx2.drc_enabled) {
        GX2SetDRCEnable(GX2_TRUE);
    }
    // Frame N's swap is committed to Latte's PM4 ring: release in_flight_presents before flip_wait
    // so Core 2/Core 1 overlap Frame N+1 production with Frame N's VBlank wait.
    gx2_release_present_slot_early();

    // Event-driven flip wait via GX2SetEventCallback(GX2_EVENT_TYPE_FLIP) + bounded fallback timeout.
    OSTime lf_now = lf_before, lv_now = lv_before;
    bool vsync_notified = false;
    if (s_hw_swap_interval > 0) {
        uint32_t sc_now = 0u, fc_now = 0u;
        GX2GetSwapStatus(&sc_now, &fc_now, &lf_now, &lv_now);
        uint32_t sc_target = (sc_now != sc_before) ? sc_now : (sc_before + 1u);
        bool wait_by_flip  = ((int32_t)(sc_target - fc_now) >= 1);
        bool wait_by_vsync = (!wait_by_flip && fc_now == fc_before &&
                              lf_now == lf_before && lv_now == lv_before);

        if (wait_by_flip || wait_by_vsync) {
            const uint64_t t_swap_start = wiiu_time_ns();
            const uint64_t max_wait_ns  = wait_by_flip ? 80000000ull : 40000000ull;
            while (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
                   && __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u
#endif
                   ) {
                // Always check GPU retirement and flip completion BEFORE draining Frame N+1 work
                if (!t_gpu_retire && GX2GetRetiredTimeStamp() >= frame_submit_ts) {
                    t_gpu_retire = wiiu_time_ns();
                    // Wave P.2: Immediately reap retired MEM1/MEM2 surfaces before Frame N+1 early
                    // batches allocate transient RTs (prevents CharaMake MEM1 fragmentation fallbacks).
                    gx2_tex_reap_deferred();
                }
                uint32_t flip_snap = __atomic_load_n(&s_flip_cb_count, __ATOMIC_ACQUIRE);
                GX2GetSwapStatus(&sc_now, &fc_now, &lf_now, &lv_now);
                if ((wait_by_flip  && (int32_t)(fc_now - sc_target) >= 0) ||
                    (wait_by_vsync && (lv_now != lv_before || lf_now != lf_before))) {
                    vi_notify_vsync();
                    vsync_notified = true;
                    break;
                }

                uint64_t now_w   = wiiu_time_ns();
                uint64_t elapsed = (now_w > t_swap_start) ? (now_w - t_swap_start) : 0ull;
                if (elapsed >= max_wait_ns) {
                    // Only wait for VSync on timeout if the flip genuinely has not completed yet
                    GX2GetSwapStatus(&sc_now, &fc_now, &lf_now, &lv_now);
                    bool still_pending =
                        (wait_by_flip  && (int32_t)(fc_now - sc_target) < 0) ||
                        (wait_by_vsync && lv_now == lv_before && lf_now == lf_before);
                    if (still_pending &&
                        !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
                        && __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u
#endif
                        ) {
                        GX2WaitForVsync();
                        GX2GetSwapStatus(&sc_now, &fc_now, &lf_now, &lv_now);
                    }
                    vi_notify_vsync();
                    vsync_notified = true;
                    break;
                }

                // Wave Q1: If the hardware flip ISR fired since GX2GetSwapStatus(), re-check immediately
                // rather than starting another Frame N+1 batch.
                if (__atomic_load_n(&s_flip_cb_count, __ATOMIC_ACQUIRE) != flip_snap) {
                    continue;
                }

                // Wave P / Q1: Frame N's GX2SwapScanBuffers() is ALREADY queued in Latte's PM4 ring, so
                // draining Frame N+1 GX2_JOB_BATCH jobs cannot delay Frame N's hardware flip (and
                // gx2_job_is_drainable() always stops before GX2_JOB_PRESENT(N+1) so presents never collide).
                // Widen the drain window from 10 ms to 28 ms so Core 0 overlaps Frame N+1 replay across
                // the full VBlank wait instead of sitting idle for the final 10-19 ms.
                bool healthy = !__atomic_load_n(&g_gx2.gpu_faulted, __ATOMIC_RELAXED) &&
                               (gx2_safe_mode_level() == GPU_SAFE_L0_NORMAL);
                // Wave P.2: Hold early Frame N+1 batch replay if MEM1 free < 6 MiB (transient
                // CharaMake icon RT churn) so Frame N's MEM1 frees coalesce cleanly before N+1 allocs.
                bool mem1_ok = (wiiu_mem1_free_bytes() >= (6u << 20));
                // On real Wii U light/interior scenes (draws < 350: Airport cDeparture, CharaMake,
                // 2D UI), wait for Frame N's GPU timestamp to retire BEFORE draining Frame N+1's
                // GX2_JOB_BATCH. Replaying an N+1 batch while t_gpu_retire == 0 blocks
                // GX2GetRetiredTimeStamp() polling for 7-14 ms, blowing past swap_retire_slack_ns
                // and adj_tail_ms < 8.5 ms, trapping DRS at 88% (fullscreen CAS instead of 100%
                // Direct HW Scanout), and pushing N+1 final passes across VBlank #2.
                bool wait_retire_light = g_gx2_is_real_wiiu && (snap_draws < 350u) && !t_gpu_retire;
                // Keep early Frame N+1 batch draining during Frame N flip_wait on Real Wii U only:
                // Cemu replays in ~2.5 ms, and early N+1 flushes inject N+1 pipeline compiles into
                // Frame N's flip_wait (false lag=1.2B-4.6B & wait_ns spikes).
                bool can_drain_batch = g_gx2_is_real_wiiu && healthy && mem1_ok && !wait_retire_light &&
                                       (!t_gpu_retire || elapsed < 28000000ull);
                if (healthy && gx2_owner_drain_one_non_present_now(can_drain_batch)) {
                    continue;
                }

                uint64_t rem     = max_wait_ns - elapsed;
                if (wait_retire_light && elapsed < 2500000ull) {
                    // Tight 250 us OSSleepTicks poll right after GX2SwapScanBuffers() bypasses
                    // AcnhCondTimer's 1 ms floor so t_gpu_retire is stamped accurately inside
                    // swap_retire_slack_ns and Frame N+1 batch replay starts immediately on EOP.
                    // Wave W.4: NEVER call gx2_clear_fifo_pending_and_notify_idle() here (was both
                    // unlocked w.r.t. rpc_mtx and woke Core-0 SMP helpers straight into a 250 us preemption!).
                    wiiu_sleep_ns(rem < 250000ull ? rem : 250000ull);
                    continue;
                }
                // Use 2.0 ms !t_gpu_retire poll quantum on heavy scenes (>= 350 draws) or after
                // 3 ms (!wait_retire_light) so AcnhCondTimer/AcnhGx2Owner do not churn Core 0 at
                // 1 kHz during a 21-25 ms GPU frame; keep 500 us for light scenes' EOP precision.
                uint64_t cap_ns  = !t_gpu_retire
                                 ? ((snap_draws >= 350u || (elapsed >= 3000000ull && !wait_retire_light))
                                        ? 2000000ull : 500000ull)
                                 : (can_drain_batch ? 8000000ull : 4000000ull);
                uint64_t wait_to = (rem < cap_ns) ? rem : cap_ns;
                if (g_gx2.rpc_mtx) {
                    wiiu_mutex_lock(g_gx2.rpc_mtx);
                    bool fifo_has_work = healthy &&
                        (g_gx2.fifo_head != g_gx2.fifo_tail) &&
                        gx2_job_is_drainable(s_fifo[g_gx2.fifo_head & (GX2_FIFO_CAP - 1u)].kind, can_drain_batch);
                    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
#ifdef __WIIU__
                        __atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) == 0u &&
#endif
                        __atomic_load_n(&s_flip_cb_count, __ATOMIC_ACQUIRE) == flip_snap &&
                        !fifo_has_work) {
                        if (wait_to >= 2000000ull) {
                            gx2_clear_fifo_pending_and_notify_idle();
                        }
                        __atomic_store_n(&g_gx2.owner_sleeping, 1u, __ATOMIC_RELEASE);
                        wiiu_cond_timedwait_ns(g_gx2.rpc_req_cv, g_gx2.rpc_mtx, wait_to);
                        __atomic_store_n(&g_gx2.owner_sleeping, 0u, __ATOMIC_RELEASE);
                    }
                    wiiu_mutex_unlock(g_gx2.rpc_mtx);
                } else {
                    wiiu_sleep_ns(wait_to > 1000000ull ? 1000000ull : wait_to);
                }
            }
        }
    }
    s_in_present_flip_wait = false;
    if (g_gx2.fifo_head != __atomic_load_n(&g_gx2.fifo_tail, __ATOMIC_ACQUIRE)) {
        __atomic_store_n(&g_gx2_fifo_pending, 1u, __ATOMIC_RELEASE);
    }
    if (!vsync_notified) {
        vi_notify_vsync();
    }
    uint64_t t_post_vsync = wiiu_time_ns();
    // Never let Frame N+1 early drains during Frame N's pace/flip-wait stamp Frame N+1's GPU start
    // earlier than Frame N's flip completion (eliminates fake ~15.2 ms GPU floor on 2D screens).
    if (s_flip_wait_had_flush || (g_gx2.t_first_flush_ns != 0ull && g_gx2.t_first_flush_ns < t_post_vsync)) {
        g_gx2.t_first_flush_ns = t_post_vsync;
        s_flip_wait_had_flush  = false;
    }
    if (g_gx2.t_first_gpu_kick_ns != 0ull && g_gx2.t_first_gpu_kick_ns < t_post_vsync) {
        g_gx2.t_first_gpu_kick_ns = t_post_vsync;
    }
    if (!t_gpu_retire && GX2GetRetiredTimeStamp() >= frame_submit_ts) {
        t_gpu_retire = t_post_vsync;
    }

    // Anchor cadence & frame_start_ns to actual hardware flip timestamp (lf_now) on real Wii U
    // when within [0, 20 ms] of t_post_vsync, so a late return never shifts the next frame's
    // pace_sleep past the next hardware VSync!
    uint64_t t_flip_anchor = t_post_vsync;
#ifdef __WIIU__
    if (g_gx2_is_real_wiiu && s_hw_swap_interval > 0 && lf_now > 0 && lf_now != lf_before) {
        int64_t dt_ticks = (int64_t)OSGetSystemTime() - (int64_t)lf_now;
        if (dt_ticks < 0 || OSTicksToNanoseconds((uint64_t)dt_ticks) > 20000000ull) {
            dt_ticks = (int64_t)OSGetTime() - (int64_t)lf_now;
        }
        if (dt_ticks >= 0) {
            uint64_t delta_ns = OSTicksToNanoseconds((uint64_t)dt_ticks);
            if (delta_ns <= 20000000ull && t_post_vsync > delta_ns) {
                uint64_t cand = t_post_vsync - delta_ns;
                if (cand > g_gx2.frame_start_ns) {
                    t_flip_anchor = cand;
                }
            }
        }
    }
#endif

    // Phase-lock the requested cadence to real hardware flip time (prevents 59.94Hz drift
    // and keeps late frames cleanly anchored to the real VSync grid).
    if (s_pace_deadline_ns != 0ull) {
        uint64_t diff = (t_flip_anchor > s_pace_deadline_ns)
                      ? (t_flip_anchor - s_pace_deadline_ns)
                      : (s_pace_deadline_ns - t_flip_anchor);
        if (diff <= 5000000ull || t_flip_anchor > s_pace_deadline_ns) {
            s_pace_deadline_ns = t_flip_anchor;
        }
    }

    uint64_t gx2_sub = (uint64_t)GX2GetLastSubmittedTimeStamp();
    uint64_t gx2_ret = (uint64_t)GX2GetRetiredTimeStamp();
    int64_t  gx2_lag = (int64_t)gx2_sub - (int64_t)gx2_ret;
    gx2_telem_clock_tick(ACNH_CLK_RENDER);
    if (gx2_ret > 0ull) {
        gx2_telem_clock_set(ACNH_CLK_GPU_RETIRE, gx2_ret);
    }
    gx2_safe_mode_on_present();

    // Wave O (Cut O1): Run deferred/proactive cmdbuf overflow trim strictly post-swap when Core 1
    // is NOT recording Stage 8 Layer3D, eliminating s_overflow_lock convoys and Core-1 inline qsort
    // reclaim storms. Lower emergency MEM2 bypass from 32 -> 12 MiB and raise defer limit 6 -> 12f
    // so !l3d_busy defers properly when M2 = 24-25 MiB on Aroma-844M!
    {
        bool     l3d_busy = t22_is_main_l3d_active();
        uint32_t ovf_b    = nvn_cmdbuf_overflow_bytes();
        size_t   cb_tot   = wiiu_mem2_cmdbuf_total_bytes();
        bool proactive_trim = (!l3d_busy &&
                               ((size_t)ovf_b > nvn_cmdbuf_urgent_trim_bytes() ||
                                (cb_tot > 0u && wiiu_mem2_cmdbuf_free_approx() < (1024u * 1024u))));
        if (proactive_trim ||
            (s_cmdbuf_trim_defer != 0u &&
             (!l3d_busy || s_cmdbuf_trim_defer >= 12u || wiiu_mem2_free_bytes() < (12u << 20)))) {
            nvn_cmdbuf_trim_overflow(backend_batch_done_seq(), snap_frame_num);
            s_cmdbuf_trim_defer = 0u;
        } else if (s_cmdbuf_trim_defer != 0u) {
            s_cmdbuf_trim_defer++;
        }
    }

    // Wave W.1: Evict loading-only caches on 2D->3D transition, check proactive 3D table
    // yield once sustained 3D (90 consecutive frames >= 60 draws) is reached, request async
    // Core 2 RomFS table reload on genuine loading mode, or trim periodically every 60 frames
    // — strictly AFTER GX2SwapScanBuffers() so pre-swap stays zero-I/O!
    if (entered_3d_mode || reached_sustained_3d || entered_load_mode ||
        ((snap_frame_num % 60u) == 26u &&
         (is_loading_mode || wiiu_mem2_free_bytes() < 48u * 1024u * 1024u))) {
        gx2_invoke_fs_trim_save_cache(snap_draws, is_loading_mode, sustained_3d);
    }

    uint64_t now = t_flip_anchor;
    float frame_ms = 0.0f;
    if (g_gx2.frame_start_ns && now > g_gx2.frame_start_ns) {
        uint64_t dt_ns       = now - g_gx2.frame_start_ns;
        uint64_t work_ns     = (t_pre_vsync > g_gx2.frame_start_ns) ? (t_pre_vsync - g_gx2.frame_start_ns) : 0ull;
        uint64_t flip_ns     = (t_after_flip > t_pre_vsync) ? (t_after_flip - t_pre_vsync) : 0ull;
        uint64_t wait_ns     = (t_post_vsync > t_after_flip) ? (t_post_vsync - t_after_flip) : 0ull;
        uint64_t pres_ns     = (t_pre_vsync > t_pres_start) ? (t_pre_vsync - t_pres_start) : 0ull;
        uint64_t rep_ns      = snap_replay_ns;
        uint64_t cpu_ns      = 0ull;
        uint64_t cpu_wait_ns = 0ull;
        if (g_gx2.rpc_mtx) {
            wiiu_mutex_lock(g_gx2.rpc_mtx);
            cpu_ns      = g_gx2.last_cpu_frame_ns;
            cpu_wait_ns = g_gx2.last_cpu_wait_ns;
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
        } else {
            cpu_ns      = g_gx2.last_cpu_frame_ns;
            cpu_wait_ns = g_gx2.last_cpu_wait_ns;
        }
        if (cpu_ns == 0ull && t_pres_start > g_gx2.frame_start_ns) {
            cpu_ns = t_pres_start - g_gx2.frame_start_ns;
        }
        frame_ms = (float)dt_ns * 1e-6f;

        // True GPU active span: measure cleanly from t_first_flush_ns (fallback t_first_gpu_kick_ns)
        // -> t_gpu_retire (excluding post-retirement soft-pace sleep and Frame N-1 overlap), without
        // double-counting replay+present+tail or adding fake gx2_lag * 8.0 ms during unlocked loading.
        uint64_t t_gpu_start = snap_first_flush_ns ? snap_first_flush_ns
                             : (snap_first_kick_ns ? snap_first_kick_ns : t_pres_start);
        if (s_prev_gpu_retire_ns > t_gpu_start && s_prev_gpu_retire_ns < t_after_flip) {
            t_gpu_start = s_prev_gpu_retire_ns;
        }
        if (s_prev_flip_end_ns > t_gpu_start && s_prev_flip_end_ns < t_after_flip) {
            t_gpu_start = s_prev_flip_end_ns;
        }
        uint64_t gpu_active_ns       = 0ull;
        bool     stripped_pace_sleep = false;
        if (t_gpu_retire > 0ull) {
            gpu_active_ns = (t_gpu_retire > t_gpu_start) ? (t_gpu_retire - t_gpu_start) : 0ull;
            if (snap_owner_idle_ns > 0ull) {
                gpu_active_ns = (gpu_active_ns > snap_owner_idle_ns)
                              ? (gpu_active_ns - snap_owner_idle_ns) : 0ull;
            }
            // Real Cafe OS gx2.rpl does not arm an EOP interrupt during soft-pace sleep until
            // GX2SwapScanBuffers() executes, causing GX2GetRetiredTimeStamp() to report a fake
            // 17..20 ms floor on fast 30 FPS frames (e.g. 2 ms 2D loading/idle screens). When the GPU
            // retires immediately upon GX2SwapScanBuffers() after sleeping, strip pace_slept_ns!
            uint64_t swap_retire_slack_ns = (pace_slept_ns > 10000000ull && snap_draws < 100u)
                                          ? 3000000ull
                                          : ((g_gx2_is_real_wiiu && pace_slept_ns > 5000000ull && snap_draws < 350u)
                                             ? 2500000ull : 1500000ull);
            if (!gpu_retired_before_swap && pace_slept_ns > 0ull &&
                t_gpu_retire <= t_after_swap_kick + swap_retire_slack_ns) {
                if (gpu_active_ns > pace_slept_ns) {
                    gpu_active_ns -= pace_slept_ns;
                } else {
                    gpu_active_ns = snap_replay_ns + pres_ns;
                }
                stripped_pace_sleep = true;
            }
        } else if (s_hw_swap_interval == 0) {
            // Unlocked 2D loading (100+ FPS pipelined): never add fake gx2_lag * 8.0 ms
            gpu_active_ns = snap_replay_ns + pres_ns + snap_flip_wait_ns;
        } else if (dt_ns <= 35000000ull && snap_draws < 60u && pace_slept_ns > 0ull) {
            // Locked 30 FPS 2D loading frame whose EOP timestamp only caught up at VSync
            gpu_active_ns = snap_replay_ns + pres_ns + snap_flip_wait_ns;
        } else {
            gpu_active_ns = (t_post_vsync > t_gpu_start)
                          ? (t_post_vsync - t_gpu_start)
                          : (snap_replay_ns + pres_ns + snap_flip_wait_ns);
            if (t_post_vsync > t_gpu_start && snap_owner_idle_ns > 0ull) {
                gpu_active_ns = (gpu_active_ns > snap_owner_idle_ns)
                              ? (gpu_active_ns - snap_owner_idle_ns) : 0ull;
            }
        }
        float gpu_busy_ms = (float)gpu_active_ns * 1e-6f;
        if (!t_gpu_retire && s_hw_swap_interval > 0 && gx2_lag > 0) {
            // If GPU still hasn't retired by post-vsync in 3D VSync mode, add bounded lag penalty
            float lag_ms = (gx2_lag > 1000ll) ? ((float)gx2_lag / 62156.25f) : ((float)gx2_lag * 4.0f);
            if (lag_ms > 33.3f) lag_ms = 33.3f;
            if (lag_ms > 0.0f) gpu_busy_ms += lag_ms;
        }
        if (gpu_busy_ms > 100.0f) gpu_busy_ms = 100.0f;
        uint64_t gpu_busy_ns = (uint64_t)(gpu_busy_ms * 1e6f);

        // Wave P / Q1: Distinguish genuine Latte fillrate saturation from Core-0-replay-fed gpu_busy_ms.
        // On real Wii U interiors (draws < 350: Airport ~90, CharaMake ~241), Core 0 replay stretches
        // (t_gpu_retire - t_first_flush_ns) even when Latte finishes shortly after Core 0's final flush
        // (adj_tail_ms < 8.5 ms && gpu_busy_ms < 25.0 ms). Strip pace_slept_ns cleanly when EOP only
        // armed at swap so replay-fed interiors recover smoothly to 100% DRS + Direct HW Scanout.
        // Telemetry logs keep raw gpu_busy_ms 100% honest; only DRS sees the replay-adjusted signal.
        float drs_gpu_ms = gpu_busy_ms;
        if (g_gx2_is_real_wiiu && snap_draws < 350u && t_gpu_retire > 0ull) {
            float    rep_ms_cur  = (float)rep_ns * 1e-6f;
            uint64_t raw_tail_ns = (t_gpu_retire > t_pre_vsync)
                                 ? (t_gpu_retire - t_pre_vsync) : 0ull;
            if (stripped_pace_sleep) {
                raw_tail_ns = (raw_tail_ns > pace_slept_ns)
                            ? (raw_tail_ns - pace_slept_ns) : 0ull;
            }
            float adj_tail_ms = (float)raw_tail_ns * 1e-6f;
            if (rep_ms_cur > 5.0f && adj_tail_ms < 8.5f &&
                gpu_busy_ms < 25.0f && gpu_busy_ms > 16.0f) {
                float adj_gpu_ms = 12.0f + adj_tail_ms * 0.75f;
                if (adj_gpu_ms < drs_gpu_ms) drs_gpu_ms = adj_gpu_ms;
            }
        }
        const float cpu_ms = (float)cpu_ns * 1e-6f;
        gx2_drs_update_gpu_cpu(drs_gpu_ms, cpu_ms, snap_draws, snap_passes, frame_ms);
        uint64_t bottleneck_ns = cpu_ns;
        if (rep_ns > bottleneck_ns)      bottleneck_ns = rep_ns;
        if (gpu_busy_ns > bottleneck_ns) bottleneck_ns = gpu_busy_ns;
        acnh_perf_on_frame_end(snap_frame_num, snap_draws, bottleneck_ns);
        if (g_gx2.win_stat_frames == 0u) {
            g_gx2.win_stat_start_ns   = g_gx2.frame_start_ns;
            g_gx2.win_stat_min_ms     = frame_ms;
            g_gx2.win_stat_max_ms     = frame_ms;
            g_gx2.win_work_ns_sum     = 0ull;
            g_gx2.win_wait_ns_sum     = 0ull;
            g_gx2.win_cpu_ns_sum      = 0ull;
            g_gx2.win_cpu_wait_ns_sum = 0ull;
            g_gx2.win_replay_ns_sum   = 0ull;
            g_gx2.win_present_ns_sum  = 0ull;
            g_gx2.win_flip_ns_sum     = 0ull;
            g_gx2.win_gpu_ns_sum      = 0ull;
        } else {
            if (frame_ms < g_gx2.win_stat_min_ms) g_gx2.win_stat_min_ms = frame_ms;
            if (frame_ms > g_gx2.win_stat_max_ms) g_gx2.win_stat_max_ms = frame_ms;
        }
        g_gx2.win_work_ns_sum     += work_ns;
        g_gx2.win_wait_ns_sum     += wait_ns;
        g_gx2.win_cpu_ns_sum      += cpu_ns;
        g_gx2.win_cpu_wait_ns_sum += cpu_wait_ns;
        g_gx2.win_replay_ns_sum   += rep_ns;
        g_gx2.win_present_ns_sum  += pres_ns;
        g_gx2.win_flip_ns_sum     += flip_ns;
        g_gx2.win_gpu_ns_sum      += gpu_busy_ns;
        g_gx2.win_stat_frames++;

        // Accumulate 5-second rolling telemetry window
        if (s_5s_start_ns == 0ull) s_5s_start_ns = g_gx2.frame_start_ns;
        s_5s_frames++;
        s_5s_draws_sum       += snap_draws;
        s_5s_depth_draws_sum += snap_depth_draws;
        s_5s_passes_sum      += snap_passes;
        s_5s_cpu_work_ns     += cpu_ns;
        s_5s_cpu_wait_ns     += cpu_wait_ns;
        s_5s_rep_ns          += rep_ns;
        s_5s_gpu_ns          += gpu_busy_ns;
        if (frame_ms > s_5s_max_frame_ms) s_5s_max_frame_ms = frame_ms;
        {
            float r_ms = (float)rep_ns * 1e-6f;
            float prev = g_gx2_last_rep_ms;
            g_gx2_last_rep_ms = (prev <= 0.0f) ? r_ms : (prev * 0.75f + r_ms * 0.25f);
        }
    }
    g_gx2.frame_start_ns = now;
    s_prev_flip_end_ns   = t_post_vsync;
    if (t_gpu_retire > 0ull) {
        s_prev_gpu_retire_ns = t_gpu_retire;
    }

    // Emit clean 5-second 5-phase summary line for tools/wiiu_perf_model.py
    if (s_5s_frames > 0u && s_5s_start_ns && now > s_5s_start_ns &&
        (now - s_5s_start_ns) >= 5000000000ull) {
        float sec5   = (float)(now - s_5s_start_ns) * 1e-9f;
        float inv_f  = 1.0f / (float)s_5s_frames;
        float inv_ms = 1e-6f * inv_f;
        unsigned drs_pct5 = (unsigned)(snap_drs_x * 100.0f + 0.5f);
        float c1_active_ms5 = 0.0f;
#ifdef __WIIU__
        {
            extern uint32_t acnh_c1_active_snapshot(uint32_t *out_frames) __attribute__((weak));
            if (acnh_c1_active_snapshot) {
                uint32_t cur_f = 0u;
                uint32_t cur_k = acnh_c1_active_snapshot(&cur_f);
                uint32_t dk = cur_k - s_5s_prev_c1_act_k;
                uint32_t df = cur_f - s_5s_prev_c1_act_f;
                s_5s_prev_c1_act_k = cur_k;
                s_5s_prev_c1_act_f = cur_f;
                if (df > 0u) c1_active_ms5 = (float)dk * (1024.0f * 1e-6f) / (float)df;
            }
        }
#endif
        LOG("[ACNH/5S] f=%u fps=%.1f draws=%.0f passes=%.0f cpu_work_ms=%.2f cpu_wait_ms=%.2f "
            "rep_ms=%.2f gpu_ms=%.2f drs=%u%% mem1_free=%zuK mem2_free=%zuM dep=%.0f max_ms=%.1f "
            "c1_active_ms=%.2f\n",
            (unsigned)snap_frame_num,
            (float)s_5s_frames / sec5,
            (float)s_5s_draws_sum * inv_f,
            (float)s_5s_passes_sum * inv_f,
            (float)s_5s_cpu_work_ns * inv_ms,
            (float)s_5s_cpu_wait_ns * inv_ms,
            (float)s_5s_rep_ns * inv_ms,
            (float)s_5s_gpu_ns * inv_ms,
            drs_pct5,
            wiiu_mem1_free_bytes() >> 10,
            wiiu_mem2_free_bytes() >> 20,
            (float)s_5s_depth_draws_sum * inv_f,
            s_5s_max_frame_ms,
            c1_active_ms5);
        acnh_c1_tel_log_5s((uint32_t)snap_frame_num, s_5s_frames,
                           (c1_active_ms5 > 0.0f) ? c1_active_ms5 : ((float)s_5s_cpu_work_ns * inv_ms),
                           (float)s_5s_cpu_wait_ns * inv_ms,
                           (float)s_5s_rep_ns * inv_ms);
        acnh_perf_log_stats();
        s_5s_start_ns        = now;
        s_5s_frames          = 0u;
        s_5s_draws_sum       = 0ull;
        s_5s_depth_draws_sum = 0ull;
        s_5s_passes_sum      = 0ull;
        s_5s_cpu_work_ns     = 0ull;
        s_5s_cpu_wait_ns     = 0ull;
        s_5s_rep_ns          = 0ull;
        s_5s_gpu_ns          = 0ull;
        s_5s_max_frame_ms    = 0.0f;
    }

    extern void fs_get_rom_stats(uint32_t *out_reads, uint32_t *out_lz4_misses);
    uint32_t rom_reads = 0, lz4_misses = 0;
    fs_get_rom_stats(&rom_reads, &lz4_misses);
    wiiu_log_set_perf_counters(g_gx2.total_drains, g_gx2.total_flushes, rom_reads, lz4_misses);
    wiiu_log_set_gpu_diag(snap_frame_num, snap_draws, g_gx2.in_render_pass ? 1u : 0u,
                          g_gx2.last_vs_hash, g_gx2.last_fs_hash,
                          gx2_sub, gx2_ret,
                          g_gx2.mem2_rt_fallbacks, g_gx2.total_shader_misses);

    if (snap_frame_num == 1 || snap_frame_num == 5 || snap_frame_num == 10 ||
        snap_frame_num == 30 || (snap_frame_num % 60u) == 0u ||
        snap_frame_num == 150 || snap_frame_num == 220) {
        float win_sec = (g_gx2.win_stat_start_ns && now > g_gx2.win_stat_start_ns)
                      ? (float)(now - g_gx2.win_stat_start_ns) * 1e-9f : 0.0f;
        float avg_fps = (win_sec > 0.001f && g_gx2.win_stat_frames > 0u)
                      ? ((float)g_gx2.win_stat_frames / win_sec) : 0.0f;
        float avg_ms  = (g_gx2.win_stat_frames > 0u && win_sec > 0.0f)
                      ? ((win_sec * 1000.0f) / (float)g_gx2.win_stat_frames) : frame_ms;
        float work_ms = (g_gx2.win_stat_frames > 0u)
                      ? ((float)g_gx2.win_work_ns_sum * 1e-6f / (float)g_gx2.win_stat_frames) : 0.0f;
        float wait_ms = (g_gx2.win_stat_frames > 0u)
                      ? ((float)g_gx2.win_wait_ns_sum * 1e-6f / (float)g_gx2.win_stat_frames) : 0.0f;
        float cpu_ms  = (g_gx2.win_stat_frames > 0u)
                      ? ((float)g_gx2.win_cpu_ns_sum * 1e-6f / (float)g_gx2.win_stat_frames) : 0.0f;
        float rep_ms  = (g_gx2.win_stat_frames > 0u)
                      ? ((float)g_gx2.win_replay_ns_sum * 1e-6f / (float)g_gx2.win_stat_frames) : 0.0f;
        float pres_ms = (g_gx2.win_stat_frames > 0u)
                      ? ((float)g_gx2.win_present_ns_sum * 1e-6f / (float)g_gx2.win_stat_frames) : 0.0f;
        float flip_ms = (g_gx2.win_stat_frames > 0u)
                      ? ((float)g_gx2.win_flip_ns_sum * 1e-6f / (float)g_gx2.win_stat_frames) : 0.0f;
        float gpu_ms  = (g_gx2.win_stat_frames > 0u)
                      ? ((float)g_gx2.win_gpu_ns_sum * 1e-6f / (float)g_gx2.win_stat_frames) : 0.0f;
        float budget_ms = (float)pace_frame_period_ns(g_gx2.swap_interval) * 1e-6f;
        unsigned load_pct = (unsigned)((work_ms / budget_ms) * 100.0f + 0.5f);
        unsigned drs_pct  = (unsigned)(snap_drs_x * 100.0f + 0.5f);
        LOG("[ACNH] GX2 f=%u | fps=%.1f (avg=%.1f min=%.1f max=%.1f | cpu=%.1f rep=%.1f pres=%.1f gpu=%.1f wait=%.1f flip=%.1f ld=%u%%) "
            "d=%u(%u) p=%u clr=%u up=%u drn=%u | %ux%u drs=%u%% lag=%lld | M2=%zuM M1=%zuK fb=%u(g=%u)\n",
            (unsigned)snap_frame_num,
            avg_fps, avg_ms, g_gx2.win_stat_min_ms, g_gx2.win_stat_max_ms,
            cpu_ms, rep_ms, pres_ms, gpu_ms, wait_ms, flip_ms, load_pct,
            (unsigned)snap_draws, (unsigned)snap_win_draws, (unsigned)snap_passes, (unsigned)snap_clears,
            (unsigned)snap_tex_uploads, (unsigned)snap_drains,
            (unsigned)snap_src_w, (unsigned)snap_src_h,
            drs_pct,
            (long long)gx2_lag,
            wiiu_mem2_free_bytes() >> 20,
            wiiu_mem1_free_bytes() >> 10,
            (unsigned)g_gx2.mem2_rt_fallbacks,
            (unsigned)g_gx2.mem2_rt_gated);
        if (snap_frame_num <= 60u || (snap_frame_num % 120u) == 0u) {
            wiiu_log_flush();
        }
        kernel_prof_on_frame(snap_frame_num);
        g_gx2.win_stat_frames     = 0u;
        g_gx2.win_stat_start_ns   = now;
        g_gx2.win_stat_min_ms     = 0.0f;
        g_gx2.win_stat_max_ms     = 0.0f;
        g_gx2.win_work_ns_sum     = 0ull;
        g_gx2.win_wait_ns_sum     = 0ull;
        g_gx2.win_gpu_ns_sum      = 0ull;
        g_gx2.win_cpu_wait_ns_sum = 0ull;
    }
#ifdef __WIIU__
    wiiu_twin_on_frame_end((uint32_t)snap_frame_num);
#endif
}
}

static void serial_present_drain_on_owner(void *arg) {
    // gx2_exec_on_owner executes directly when called by the owner, so this is
    // safe in both backend_present paths and never queues a wait on itself.
#if defined(GX2_WAIT_TS_BOUNDED_AVAIL) && !defined(WIIU_MOCK_TIMER_FREQ)
    gx2_replay_flush_staged_cpu_to_gpu();
#endif
    GX2Flush();
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
    gx2_note_flush_on_owner(GX2GetLastSubmittedTimeStamp());
#endif
    sync_on_owner(arg);
    // GX2DrawDone's Cemu return type differs from WUT. Enforce retirement using
    // the timestamp even when that call returned before the GPU finished.
    OSTime ts = GX2GetLastSubmittedTimeStamp();
    if (ts > 0 && GX2GetRetiredTimeStamp() < ts) {
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
        (void)gx2_wait_timestamp_bounded((uint64_t)ts, GX2_WAIT_TS_DEFAULT_NS,
                                         GX2_WAIT_SITE_SERIAL_PRESENT);
#else
        GX2WaitTimeStamp(ts);
#endif
    }
}

static void serial_present_wait(void) {
    if (s_gfx_serial_present) gx2_exec_on_owner(serial_present_drain_on_owner, NULL);
}

void backend_present(NvnTexture *tex, const int crop[4]) {
    if (!g_gx2.initialized) return;
    if (__builtin_expect(__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED), 0)) return;
#ifdef __WIIU__
    if (__builtin_expect(!gx2_wait_foreground_or_exit(), 0)) return;
#endif
    if (!g_gx2.owner_thread || OSGetCurrentThread() == g_gx2.owner_thread) {
        if (g_gx2.owner_thread && OSGetCurrentThread() == g_gx2.owner_thread) {
            gx2_drain_desc_ops_to(desc_ring_write_tail());
        }
        gx2_present(tex, crop);
        serial_present_wait();
        return;
    }

    uint64_t t_now    = wiiu_time_ns();
    uint64_t tw_pres0 = t_now;
    wiiu_mutex_lock(g_gx2.rpc_mtx);
#ifdef __WIIU__
    OSThread *cur_pres = OSGetCurrentThread();
    if (__atomic_load_n(&s_present_thread, __ATOMIC_RELAXED) != cur_pres) {
        __atomic_store_n(&s_present_thread, cur_pres, __ATOMIC_RELEASE);
    }
    OSThread *amain = __atomic_load_n(&s_acnh_main_thread, __ATOMIC_ACQUIRE);
    uint64_t w_main = g_gx2.cpu_main_wait_ns;
    g_gx2.cpu_main_wait_ns = 0ull;
#endif
    uint64_t w_rpc = g_gx2.cpu_rpc_wait_ns;
    g_gx2.cpu_rpc_wait_ns = 0ull;
#ifdef __WIIU__
    // Wave J: never subtract Core-2 AcnhPresent's GPU/VSync wait (w_rpc) from Core-1 AcnhMain's
    // cpu_work_ms; use w_main once AcnhMain is registered (fall back to w_rpc only pre-init).
    uint64_t w_eff = (amain != NULL) ? w_main : w_rpc;
#else
    uint64_t w_eff = w_rpc;
#endif
    uint64_t cur_cpu_frame_ns = 0ull;
    bool     has_cpu_frame    = false;
    if (g_gx2.cpu_frame_start_ns && t_now > g_gx2.cpu_frame_start_ns) {
        uint64_t elapsed = t_now - g_gx2.cpu_frame_start_ns;
        cur_cpu_frame_ns = (elapsed > w_eff) ? (elapsed - w_eff) : 0ull;
        has_cpu_frame    = true;
    }
    if (g_gx2.in_flight_presents >= 1u ||
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) >= GX2_FIFO_CAP) {
        __atomic_fetch_add(&g_gx2.fifo_waiters, 1u, __ATOMIC_SEQ_CST);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#ifdef __WIIU__
        bool rpc_is_main = gx2_is_acnh_main_thread();
        if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#else
        gx2_atomic_add_u32(&g_gx2_in_rpc, 1);
#endif
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
        bool pres_timed_out = false;
#endif
        while ((g_gx2.in_flight_presents >= 1u ||
                (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) >= GX2_FIFO_CAP) &&
               !__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED)
#ifdef __WIIU__
               && __atomic_load_n(&g_rt_unwind, __ATOMIC_ACQUIRE) == 0
#endif
               ) {
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
            uint64_t now_p   = wiiu_time_ns();
#ifdef __WIIU__
            if (__atomic_load_n(&g_gx2.fg_releasing, __ATOMIC_RELAXED) != 0u ||
                __atomic_load_n(&g_gx2.fg_released,  __ATOMIC_ACQUIRE) != 0u) {
                tw_pres0 = now_p;
                wiiu_cond_timedwait_ns(g_gx2.fg_resume_cv, g_gx2.rpc_mtx, 50000000ull);
                continue;
            }
#endif
            uint64_t elapsed = (now_p > tw_pres0) ? (now_p - tw_pres0) : 0ull;
            if (elapsed >= GX2_FIFO_WAIT_TIMEOUT_NS) {
                pres_timed_out = true;
                break;
            }
            uint64_t rem = GX2_FIFO_WAIT_TIMEOUT_NS - elapsed;
            if (rem > 250000000ULL) rem = 250000000ULL;
            wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, rem);
#else
            wiiu_cond_wait(g_gx2.rpc_done_cv, g_gx2.rpc_mtx);
#endif
        }
#ifdef __WIIU__
        if (rpc_is_main) gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#else
        gx2_atomic_add_u32(&g_gx2_in_rpc, -1);
#endif
        __atomic_fetch_sub(&g_gx2.fifo_waiters, 1u, __ATOMIC_SEQ_CST);
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
        if (pres_timed_out) {
            uint64_t dt = wiiu_time_ns() - tw_pres0;
            __atomic_store_n(&g_gx2.gpu_faulted, true, __ATOMIC_RELEASE);
            gx2_telem_anomaly_report(FDR_GPU_FIFO_TIMEOUT, FDR_SEV_ERROR, ANOM_GPU_FIFO_TIMEOUT,
                                     GX2_WAIT_SITE_PRESENT_SLOT, g_gx2.in_flight_presents, dt, false);
            gx2_safe_mode_record_fault(GX2_WAIT_SITE_PRESENT_SLOT, dt);
            LOG("[gx2/timeout] backend_present slot wait timed out in_flight=%u elapsed_ms=%llu\n",
                g_gx2.in_flight_presents, (unsigned long long)(dt / 1000000ULL));
        }
#endif
    }
    if (!s_gfx_serial_present) {
        uint64_t t_after_pres = wiiu_time_ns();
        uint64_t pres_wait    = (t_after_pres > tw_pres0) ? (t_after_pres - tw_pres0) : 0ull;
        if (has_cpu_frame) {
            g_gx2.last_cpu_frame_ns = cur_cpu_frame_ns;
        }
        g_gx2.last_cpu_wait_ns   = w_eff + pres_wait;
        g_gx2.cpu_frame_start_ns = t_after_pres;
#ifdef __WIIU__
        // Frame N+1's elapsed window starts at t_after_pres; discard any AcnhMain wait
        // that overlapped pres_wait so it is never subtracted from Frame N+1's elapsed.
        g_gx2.cpu_main_wait_ns   = 0ull;
#endif
    }
    if (!__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_RELAXED) &&
        (g_gx2.fifo_tail - __atomic_load_n(&g_gx2.fifo_head, __ATOMIC_ACQUIRE)) < GX2_FIFO_CAP) {
#ifdef __WIIU__
        const bool _c1_sub = gx2_is_acnh_main_thread();
        ACNH_C1_BEGIN();
#endif
        Gx2FifoJob *slot = &s_fifo[g_gx2.fifo_tail & (GX2_FIFO_CAP - 1u)];
        slot->kind               = GX2_JOB_PRESENT;
        slot->u.present.tex      = tex;
        slot->u.present.has_crop = (crop != NULL);
        if (crop) memcpy(slot->u.present.crop, crop, sizeof slot->u.present.crop);
        g_gx2.in_flight_presents++;
        fifo_publish_tail_locked();
#ifdef __WIIU__
        if (_c1_sub) ACNH_C1_END(ACNH_C1_SUB);
#endif
    }
    if (!s_gfx_serial_present) {
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
    } else {
        if (has_cpu_frame) {
            g_gx2.last_cpu_frame_ns = cur_cpu_frame_ns;
        }
        g_gx2.last_cpu_wait_ns = w_eff;
        wiiu_mutex_unlock(g_gx2.rpc_mtx);
        serial_present_wait();
        uint64_t t_after_pres = wiiu_time_ns();
        if (g_gx2.rpc_mtx) {
            wiiu_mutex_lock(g_gx2.rpc_mtx);
            g_gx2.last_cpu_wait_ns  += (t_after_pres > tw_pres0) ? (t_after_pres - tw_pres0) : 0ull;
            g_gx2.cpu_frame_start_ns = t_after_pres;
#ifdef __WIIU__
            g_gx2.cpu_main_wait_ns   = 0ull;
#endif
            wiiu_mutex_unlock(g_gx2.rpc_mtx);
        }
    }
}
