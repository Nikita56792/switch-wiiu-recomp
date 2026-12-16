// 100% Big-Endian safe NVN command buffer recording.
// Converts all guest little-endian descriptors/arrays into host-endian CmdRec records at record time,
// so gx2_replay.c replays commands at native PPC32 speed with zero per-draw byte swapping.
//
// Hot-path architecture:
// - Fast/slow split: rec_try_fast() is a zero-frame inline leaf path; cold segment overflow &
//   guest OOM callback live in noinline rec_alloc_slow() so hot recorders never spill GPRs/LR.
// - Per-NvnCmdBufEx intra-command-buffer state deduplication skips identical redundant UBO,
//   texture, VBO, program, and fixed-function state binds within the same recording (strictly
//   invalidated across BeginRecording/EndRecording, CallCommands/CopyCommands, Barrier,
//   UpdateUniformBuffer, SetRenderTargets, SetTexturePool/SetSamplerPool, WaitSync/WaitEvent,
//   DispatchCompute, and buffer-mutation commands).
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#ifdef __WIIU__
#include <coreinit/fastmutex.h>
#include "wiiu_twin.h"
#endif

#include "nvn.h"

__attribute__((weak)) bool t22_is_main_l3d_active(void) { return false; }

#define A(i)            NVN_A(i)
#define RET(v)          NVN_RET(v)
#define HOST(T, g)      NVN_HOST_C(T, c, (g))
#define SET_HOST(g, p)  NVN_SET_HOST(g, p)
#define NVN_FN(name)         static void hle_##name(Cpu * __restrict c)
#define NVN_PUB_FN(name)     void hle_##name(Cpu * __restrict c)
#define NVN_HOT_FN(name)     static ACNH_HOT void hle_##name(Cpu * __restrict c)
#define NVN_HOT_PUB_FN(name) ACNH_HOT void hle_##name(Cpu * __restrict c)

#define JUMP_RESERVE      (sizeof(CmdRec1) + 8u)
#define OVERFLOW_INIT_MAX 0x800u
#define OVERFLOW_MAX      0x2000u
#ifndef CMD_NOP
#define CMD_NOP         ((uint32_t)CMD_COUNT + 1u)
#endif

#define REC_SIZE_H(h, e) ((uint32_t)(((uint32_t)(h) + (uint32_t)(e) + 7u) & ~7u))
#define REC_SIZE(extra)  REC_SIZE_H(sizeof(CmdRec), (extra))
#define REC_VSIZE(extra) ((uint32_t)((8u + (extra) + 7u) & ~7u))

static inline uint16_t clamp_u16(uint64_t v) {
    return (v > 0xFFFFull) ? 0xFFFFu : (uint16_t)v;
}

// Accurate Maxwell NVN pushbuffer equivalent byte cost for guest ring vused tracking.
static inline uint32_t cmd_nv_equiv_bytes(uint32_t op, uint32_t extra_bytes) {
    switch (op) {
    case CMD_NOP:                     return 0u;
    case CMD_JUMP:                    return 0u;
    case CMD_END:
    case CMD_BARRIER:
    case CMD_SET_RENDER_ENABLE:
    case CMD_SET_STENCIL:
    case CMD_SET_PRIMITIVE_RESTART:
    case CMD_SET_POLYGON_OFFSET:
    case CMD_SET_LINE_WIDTH:
    case CMD_SET_POINT_SIZE:          return 8u;
    case CMD_BIND_PROGRAM:
    case CMD_DRAW_ARRAYS:
    case CMD_SET_TEXTURE_POOL:
    case CMD_SET_SAMPLER_POOL:
    case CMD_SET_RENDER_ENABLE_CONDITIONAL:
    case CMD_SET_COPY_STRIDES:
    case CMD_FENCE_SYNC:
    case CMD_WAIT_SYNC:
    case CMD_WAIT_EVENT:              return 16u;
    case CMD_DRAW_ELEMENTS:           return 24u;
    case CMD_UPDATE_UNIFORM_BUFFER:   return (uint32_t)((16u + extra_bytes + 7u) & ~7u);
    case CMD_SET_RENDER_TARGETS:      return (uint32_t)((32u + extra_bytes + 7u) & ~7u);
#ifdef CMD_CALL_UBO_BATCH
    case CMD_CALL_UBO_BATCH:          return (uint32_t)((16u + extra_bytes * 2u + 7u) & ~7u);
#endif
    default:                          return REC_VSIZE(extra_bytes);
    }
}

enum {
    DEDUP_PROG          = 1u << 0,
    DEDUP_COLOR         = 1u << 1,
    DEDUP_DS            = 1u << 2,
    DEDUP_POLY          = 1u << 3,
    DEDUP_CMASK         = 1u << 4,
    DEDUP_VATTRIB       = 1u << 5,
    DEDUP_VSTREAM       = 1u << 6,
    DEDUP_LINEW         = 1u << 7,
    DEDUP_POINTSZ       = 1u << 8,
    DEDUP_VP            = 1u << 9,
    DEDUP_SCISSOR       = 1u << 10,
    DEDUP_DEPTHRANGE    = 1u << 11,
    DEDUP_BLEND_COLOR   = 1u << 12,
    DEDUP_POLY_OFFSET   = 1u << 13,
    DEDUP_STENCIL_REF_F = 1u << 14,
    DEDUP_STENCIL_REF_B = 1u << 15,
    DEDUP_STENCIL_MSK_F = 1u << 16,
    DEDUP_STENCIL_MSK_B = 1u << 17,
    DEDUP_STENCIL_VM_F  = 1u << 18,
    DEDUP_STENCIL_VM_B  = 1u << 19,
    DEDUP_PRIM_RESTART  = 1u << 20,
    DEDUP_RENDER_ENABLE = 1u << 21,
    DEDUP_TEX_POOL      = 1u << 22,
    DEDUP_SMP_POOL      = 1u << 23,
    DEDUP_FF_MASK       = (DEDUP_COLOR | DEDUP_DS | DEDUP_POLY | DEDUP_CMASK |
                           DEDUP_LINEW | DEDUP_POINTSZ |
                           DEDUP_VP | DEDUP_SCISSOR | DEDUP_DEPTHRANGE |
                           DEDUP_BLEND_COLOR | DEDUP_POLY_OFFSET |
                           DEDUP_STENCIL_REF_F | DEDUP_STENCIL_REF_B |
                           DEDUP_STENCIL_MSK_F | DEDUP_STENCIL_MSK_B |
                           DEDUP_STENCIL_VM_F  | DEDUP_STENCIL_VM_B  |
                           DEDUP_PRIM_RESTART  | DEDUP_RENDER_ENABLE),
};

enum {
    MUT_UBO   = 1u << 0,
    MUT_TEX   = 1u << 1,
    MUT_VBO   = 1u << 2,
    MUT_PROG  = 1u << 3,
    MUT_FF    = 1u << 4,
    MUT_OTHER = 1u << 5,
    MUT_ALL   = 0x3Fu,
    MUT_VALID = 0x80u,
};

#define CBX_INLINE_CALLS  16u
#define CBX_INLINE_JUMPS   8u
#define CBX_INLINE_FENCES  8u

typedef struct OvfRef {
    uint64_t origin;
    uint32_t slot;
} OvfRef;

// Private extended command buffer struct (NvnCmdBuf is only ever allocated/freed here).
typedef struct NvnCmdBufEx {
    NvnCmdBuf base;
    uint32_t  rec_draws;        // per-recording draw count summed once per submit (zero per-draw atomics!)
    struct NvnCmdBufEx *live_prev;
    struct NvnCmdBufEx *live_next;
    uint64_t  active_origin;       // origin currently backing base.mem (synchronized under s_overflow_lock)
    uint32_t  active_synced_vused; // last vused synced into active_origin->used_bytes on EndRecording
    uint32_t  prev_vused;          // vused of active_origin saved across AddCommandMemory before next overflow_seg
    uint64_t  start_origin;        // origin of current recording's CMD_NOP header (recording-thread private)
    uint32_t  start_slot;          // slot of current recording's CMD_NOP header (recording-thread private)
    uint64_t  pinned_start_origin; // cross-origin start_origin pinned under s_overflow_lock until EndRecording
    uint32_t  pinned_start_slot;
    CmdRec1  *tail_jump_rec;       // CMD_JUMP into current cb->mem (for safe tail shrink on EndRecording)
    uint64_t  tail_jump_origin;    // origin owning tail_jump_rec
    uint32_t  tail_jump_slot;      // slot owning tail_jump_rec
    uint8_t   active_ever_submitted; // cached o->ever_submitted for lock-free EndRecording shrink check
    uint8_t   in_live_list;          // 1 iff linked into s_live_cbs (lazily linked on first overflow_seg)
    uint8_t   tail_meta_abs;         // 1 iff current recording emitted CMD_META_TAIL_MAGIC abs ptr
    struct CbxPoolPin *pool_pin;     // non-NULL iff allocated from s_cbx_pool[3][8] (zero s_live_cbs lock!)
    // Per-recording sidecar scratch for O(1) submit stamping (recording-thread private; zero locks!)
    uint32_t  rec_calls_n,  rec_calls_cap;
    uint32_t  rec_jumps_n,  rec_jumps_cap;
    uint32_t  rec_fences_n, rec_fences_cap;
    uint8_t   rec_meta_oom;
    uint64_t *rec_calls_ext;
    OvfRef   *rec_jumps_ext;
    uint64_t *rec_fences_ext;
    uint64_t  rec_calls_inline[CBX_INLINE_CALLS];
    OvfRef    rec_jumps_inline[CBX_INLINE_JUMPS];
    uint64_t  rec_fences_inline[CBX_INLINE_FENCES];
    // Compact intra-command-buffer state-bind dedup cache
    uint32_t  ubo_valid[2];     // VS(0), FS(1) bitmask for UBO slots 0..15
    uint32_t  tex_valid[2];     // VS(0), FS(1) bitmask for texture slots 0..31
    uint32_t  vbo_valid;        // bitmask for VBO slots 0..15
    uint32_t  blend_valid;      // bitmask for blend targets 0..7
    uint32_t  ff_valid;         // DEDUP_* bitmask
    uint32_t  ubo_addr[2][16];  // compact 32-bit guest VA (upper32 == 0)
    uint32_t  ubo_size[2][16];
    uint32_t  vbo_addr[16];
    uint32_t  vbo_size[16];
    uint64_t  tex_handle[2][32];
    uint64_t  last_prog;
    uint64_t  last_prog_stages;
    uint64_t  last_blend[8];
    uint64_t  last_ds;
    uint32_t  last_color;
    uint32_t  last_poly;
    uint32_t  last_cmask;
    uint32_t  last_nattrib;
    uint32_t  last_attribs_raw[16];
    uint32_t  last_nstream;
    uint32_t  last_streams_raw[32];
    uint32_t  last_line_width_bits;
    uint32_t  last_point_size_bits;
    uint32_t  last_vp_bits[4];
    int32_t   last_scissor[4];
    uint32_t  last_depth_range_bits[2];
    uint32_t  last_blend_color_bits[4];
    uint32_t  last_poly_offset_bits[3];
    uint32_t  last_prim_restart_idx;
    uint64_t  last_tex_pool;
    uint64_t  last_smp_pool;
    uint8_t   last_stencil_ref[2];
    uint8_t   last_stencil_mask[2];
    uint8_t   last_stencil_vmask[2];
    uint8_t   last_prim_restart_en;
    uint8_t   last_render_enable;
    uint8_t   rec_mut_mask;
} NvnCmdBufEx;

static inline void dedup_reset(NvnCmdBufEx * __restrict cbx) {
    if (!cbx) return;
    cbx->ubo_valid[0] = 0u;
    cbx->ubo_valid[1] = 0u;
    cbx->tex_valid[0] = 0u;
    cbx->tex_valid[1] = 0u;
    cbx->vbo_valid    = 0u;
    cbx->blend_valid  = 0u;
    cbx->ff_valid     = 0u;
}

static inline void dedup_invalidate_mask(NvnCmdBufEx * __restrict cbx, uint8_t mut) {
    if (!cbx || mut == 0u) return;
    if (__builtin_expect((mut & MUT_OTHER) != 0u, 0)) {
        dedup_reset(cbx);
        return;
    }
    if (mut & MUT_UBO) {
        cbx->ubo_valid[0] = 0u;
        cbx->ubo_valid[1] = 0u;
    }
    if (mut & MUT_TEX) {
        cbx->tex_valid[0] = 0u;
        cbx->tex_valid[1] = 0u;
        cbx->ff_valid &= ~(DEDUP_TEX_POOL | DEDUP_SMP_POOL);
    }
    if (mut & MUT_VBO) {
        cbx->vbo_valid = 0u;
        cbx->ff_valid &= ~(DEDUP_VATTRIB | DEDUP_VSTREAM);
    }
    if (mut & MUT_PROG) {
        cbx->ff_valid &= ~DEDUP_PROG;
    }
    if (mut & MUT_FF) {
        cbx->blend_valid = 0u;
        cbx->ff_valid &= ~DEDUP_FF_MASK;
    }
}

// Fast host-pointer fetch using c->mem directly (avoids global g_guest_base load; single lwbrx on PPC32).
static inline NvnCmdBufEx *cbx_of_c(const Cpu * __restrict c) {
    uint64_t guest = c->x[0];
    if (__builtin_expect(guest == 0ull, 0)) return NULL;
#if UINTPTR_MAX == 0xFFFFFFFFu
    return (NvnCmdBufEx *)(uintptr_t)nvn_lwbrx32(c->mem, (uint32_t)guest);
#else
    return (NvnCmdBufEx *)(uintptr_t)le_ld64(c->mem + (uint32_t)guest);
#endif
}

static inline NvnCmdBuf *cb_of_c(const Cpu * __restrict c, uint64_t guest) {
    return NVN_HOST_C(NvnCmdBuf, c, guest);
}

static inline void ppc_atomic_add_u32(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   add    %0, %0, %3\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        : "=&r"(tmp), "+m"(*ptr)
        : "r"(ptr), "r"(val)
        : "cc", "memory");
#else
    __atomic_add_fetch(ptr, val, __ATOMIC_RELAXED);
#endif
}

static inline void note_draw(NvnCmdBufEx * __restrict cbx) {
    cbx->rec_draws++;
}

// Copy 64-bit guest register slots into CmdRec using 2 volatile GPRs at a time on PPC32
// so GCC never hoists 4-8 loads simultaneously and never spills r26..r31 or clobbers LR.
static inline __attribute__((always_inline)) void copy_u64_words(
    uint32_t * __restrict dst, const uint32_t * __restrict src, uint32_t n_u64) {
#ifdef __WIIU__
    __asm__ __volatile__("" ::: "memory");
    for (uint32_t k = 0; k < n_u64; k++) {
        uint32_t hi = src[k * 2u + 0u];
        uint32_t lo = src[k * 2u + 1u];
        dst[k * 2u + 0u] = hi;
        dst[k * 2u + 1u] = lo;
        __asm__ __volatile__("" ::: "memory");
    }
#else
    memcpy(dst, src, (size_t)n_u64 * 8u);
#endif
}

static CmdRec1 *raw_jump_rec(uint8_t *at, uint64_t target) {
    CmdRec1 *r = (CmdRec1 *)at;
    r->op     = (uint16_t)CMD_JUMP;
    r->hdr_sz = (uint8_t)sizeof(CmdRec1);
    r->flags  = 0u;
    r->size   = (uint32_t)sizeof(CmdRec1);
    r->x[0]   = target;
    return r;
}

// Per-chunk 3-slot ring-buffered host overflow segments keyed by guest chunk VA
// with monotonic Core 0 batch-completion fencing stamped accurately on submit so Core 1
// never stalls behind Core 0 replay, never overwrites in-flight CmdRecs, and bounds MEM2.
#define OVERFLOW_SLOTS          3
#define OVERFLOW_IDLE_CAP_BYTES (2u * 1024u * 1024u)

// Lazy per-slot sidecar metadata arena (allocated ONLY when a command list spills beyond
// the 4 inline CALL/JUMP/FENCE slots in its CMD_NOP header; >95% of DLs never allocate it).
typedef struct OvfMeta {
    uint64_t *calls;
    uint32_t  calls_n, calls_cap;
    OvfRef   *jumps;
    uint32_t  jumps_n, jumps_cap;
    uint64_t *fences;
    uint32_t  fences_n, fences_cap;
} OvfMeta;

// Lazy per-node extension for multi-segment (>1) slots and/or external sidecar metadata.
// Single-segment DLs store their sole segment inline in Overflow::seg0/sz0 with ZERO heap allocs!
typedef struct OvfExt {
    uint8_t  **segs[OVERFLOW_SLOTS];      // extra segments k >= 1 stored at index [k - 1]
    uint32_t  *sizes[OVERFLOW_SLOTS];
    uint16_t   cap[OVERFLOW_SLOTS];       // capacity of segs[s]/sizes[s] (extra segments beyond seg0)
    uint16_t   used_segs[OVERFLOW_SLOTS]; // total segments used by latest recording in slot
    OvfMeta   *meta[OVERFLOW_SLOTS];
} OvfExt;

typedef struct Overflow {
    uint64_t         origin;
    uint64_t         pool_base;       // backing NvnPool storage VA (same-pool ring-overlap guard)
    uint64_t         alloc_seq;       // monotonic sequence bumped on each idx==0 use of this origin
    uint64_t         overwritten_seq; // batch_submit_seq snapshot when a newer chunk overlapped this one
    uint64_t         slot_busy_seq[OVERFLOW_SLOTS];
    uint32_t         last_used_frame;
    uint32_t         slot_last_used_frame[OVERFLOW_SLOTS];
    uint32_t         used_bytes;      // max virtual NVN bytes recorded in this chunk (for exact overlap check)
    uint32_t         chunk_size;      // guest command-memory span granted on latest AddCommandMemory
    uint32_t         sz0[OVERFLOW_SLOTS];
    uint8_t         *seg0[OVERFLOW_SLOTS];
    int              n[OVERFLOW_SLOTS];
    OvfExt          *ext;             // lazy heap extension (NULL for single-seg inline-meta DLs)
    struct Overflow *next;
    uint8_t          slot;
    uint8_t          ever_submitted;    // 1 if ever submitted via nvnQueueSubmitCommands
    uint8_t          called_as_sublist; // 1 if ever reached via CMD_CALL (depth > 0; static/reusable DL)
    uint8_t          overwritten;       // 1 if a newer Overflow overlapped [origin, origin+used_bytes)
    uint8_t          pinned_slots;    // transient scratch mask during nvn_cmdbuf_trim_overflow()
    uint8_t          static_baked;    // 1 if non-overwritten depth>0 baked geometry sublist
} Overflow;
#ifdef __WIIU__
_Static_assert(sizeof(Overflow) <= 144u, "Overflow must stay <= 144 B on PPC32");
#endif

#define OVERFLOW_BUCKETS      1024u
#define OVERFLOW_TRIM_ARR_CAP 8192u
static Overflow   *s_overflow_tab[OVERFLOW_BUCKETS];
#ifndef __WIIU__
static Overflow   *s_trim_arr[OVERFLOW_TRIM_ARR_CAP];
#endif
static NvnCmdBufEx *s_live_cbs = NULL;
#ifdef __WIIU__
static OSFastMutex s_overflow_lock;
static bool        s_overflow_lock_inited = false;
#else
static WiiuMutex  *s_overflow_lock = NULL;
#endif
static uint32_t   s_overflow_gen         = 1u;
static uint32_t   s_overflow_total_bytes = 0u;
static uint64_t   s_overflow_cur_frame   = 0ull;
static uint64_t   s_submit_stamp_gen     = 0ull;
static bool       s_cmdbuf_reclaim_reg   = false;
#ifdef __WIIU__
typedef struct __attribute__((aligned(32))) OvfReaderSlot {
    volatile uint32_t count;
    uint32_t          _pad[7];
} OvfReaderSlot;
_Static_assert(sizeof(OvfReaderSlot) == 32u, "OvfReaderSlot must occupy a full 32B cache line");
static OvfReaderSlot     s_ovf_writer_line __attribute__((aligned(32)));
#define s_ovf_writer_active (s_ovf_writer_line.count)
static uint32_t          s_trim_cooldown_until = 0u;
static uint32_t          s_trim_urgent_until   = 0u;
#else
static volatile uint32_t s_submit_readers    __attribute__((aligned(32))) = 0u;
static uint32_t          s_submit_readers_pad[7] __attribute__((unused));
static volatile uint32_t s_ovf_writer_active __attribute__((aligned(32))) = 0u;
static uint32_t          s_ovf_writer_pad[7] __attribute__((unused));
#endif

static ACNH_HOT __attribute__((noinline)) void overflow_seg(NvnCmdBuf *cb, int idx, uint32_t min_bytes);
size_t nvn_cmdbuf_reclaim_mem2(size_t target_bytes);

static void nvn_cmdbuf_reclaim_cb(void) {
    nvn_cmdbuf_reclaim_mem2(0u);
}

static inline void overflow_lock_init(void) {
#ifdef __WIIU__
    if (!s_overflow_lock_inited) {
        OSFastMutex_Init(&s_overflow_lock, "nvn_ovf");
        s_overflow_lock_inited = true;
    }
#else
    if (!s_overflow_lock) s_overflow_lock = wiiu_mutex_create();
#endif
    if (!s_cmdbuf_reclaim_reg) {
        s_cmdbuf_reclaim_reg = true;
        wiiu_register_mem2_reclaim_cb(30, nvn_cmdbuf_reclaim_cb);
    }
}

static inline bool overflow_lock_ready(void) {
#ifdef __WIIU__
    return s_overflow_lock_inited;
#else
    return s_overflow_lock != NULL;
#endif
}

static inline void overflow_lock(void) {
    overflow_lock_init();
#ifdef __WIIU__
    OSFastMutex_Lock(&s_overflow_lock);
#else
    wiiu_mutex_lock(s_overflow_lock);
#endif
}

static inline void overflow_unlock(void) {
#ifdef __WIIU__
    if (s_overflow_lock_inited) OSFastMutex_Unlock(&s_overflow_lock);
#else
    if (s_overflow_lock) wiiu_mutex_unlock(s_overflow_lock);
#endif
}

// ---- C5: Lock-free submit reader-gate & atomic Overflow field helpers (PPC32-safe, ZERO rA!=0 lwarx)
static volatile uint32_t s_overflow_count = 0u;
#define CBX_POOL_CORES 3u
#define CBX_POOL_SLOTS 8u
#ifdef __WIIU__
static OvfReaderSlot s_submit_readers_core[CBX_POOL_CORES] __attribute__((aligned(32)));
#endif
typedef struct CbxPoolPin {
    uint64_t active_origin;
    uint64_t pinned_start_origin;
    int      active_slot;
    uint32_t pinned_start_slot;
} CbxPoolPin;
static CbxPoolPin s_cbx_pool_pins[CBX_POOL_CORES][CBX_POOL_SLOTS];
#define OVF_CORE_CACHE_WAYS 128u
static Overflow  *s_ovf_core_cache[CBX_POOL_CORES][OVF_CORE_CACHE_WAYS];
#ifdef __WIIU__
static volatile uint32_t s_overflow_alloc_seq_lo = 0u;
static volatile uint32_t s_overflow_alloc_seq_hi = 0u;
#else
static uint64_t   s_overflow_alloc_seq   = 0ull;
#endif
static inline uint32_t ovf_atomic_add_fetch_u32(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n"
        "   add    %0, %0, %3\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        "   sync\n"
        : "=&r"(tmp), "+m"(*ptr)
        : "r"(ptr), "r"(val)
        : "cc", "memory");
    return tmp;
#else
    return __atomic_add_fetch(ptr, val, __ATOMIC_SEQ_CST);
#endif
}

static inline uint32_t ovf_atomic_sub_fetch_u32(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   subf   %0, %3, %0\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        : "=&r"(tmp), "+m"(*ptr)
        : "r"(ptr), "r"(val)
        : "cc", "memory");
    return tmp;
#else
    return __atomic_sub_fetch(ptr, val, __ATOMIC_RELEASE);
#endif
}

static inline uint32_t ovf_atomic_load_seqcst_u32(const volatile uint32_t *ptr) {
#ifdef __WIIU__
    uint32_t v;
    __asm__ __volatile__(
        "lwz %0, 0(%1)\n"
        "lwsync\n"
        : "=r"(v)
        : "b"(ptr)
        : "memory");
    return v;
#else
    return __atomic_load_n(ptr, __ATOMIC_SEQ_CST);
#endif
}

#ifdef __WIIU__
static __attribute__((noinline)) void ovf_atomic_store_seqcst_u32(volatile uint32_t *p, uint32_t v) {
    // Cemu 2.6 JIT treats `sync` (hwsync) as a NOP, breaking Dekker store->load ordering in
    // ovf_writer_begin_locked() unless the store itself executes as a locked host RMW.
    // rA==0 lwarx/stwcx. emits host locked cmpxchg (full barrier on x86-64/ARM64), while
    // `lwsync` before + `sync` after preserves full seq_cst on real Espresso PPC32 and cuts
    // hwsync count (1 noinline lwsync+sync vs inlined sync;stw;sync across every caller).
    uint32_t old;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   stwcx. %3, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   sync"
        : "=&r"(old), "+m"(*p)
        : "b"(p), "r"(v)
        : "cr0", "memory");
}
#else
static inline void ovf_atomic_store_seqcst_u32(volatile uint32_t *p, uint32_t v) {
    __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
}
#endif

static inline void ovf_atomic_store_rel_u32(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    __asm__ __volatile__(
        "lwsync\n"
        "stw %1, 0(%0)\n"
        :
        : "b"(ptr), "r"(val)
        : "memory");
#else
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
#endif
}

#ifdef __WIIU__
static inline void ovf_atomic_max_u32(volatile uint32_t *ptr, uint32_t val) {
    if (__builtin_expect(*ptr >= val, 1)) return;
    uint32_t cur;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n"
        "   cmplw  %0, %3\n"
        "   bge-   2f\n"
        "   stwcx. %3, 0, %2\n"
        "   bne-   1b\n"
        "2:\n"
        : "=&r"(cur), "+m"(*ptr)
        : "r"(ptr), "r"(val)
        : "cc", "memory");
}
#endif

static inline Overflow *ovf_ptr_load_acq(Overflow * const *pp) {
#ifdef __WIIU__
    Overflow *p;
    __asm__ __volatile__(
        "lwz  %0, 0(%1)\n\t"
        "cmpw 0, %0, %0\n\t"
        "bne- 0, 1f\n\t"
        "1: isync"
        : "=&r"(p)
        : "b"(pp), "m"(*pp)
        : "cc", "memory");
    return p;
#else
    return __atomic_load_n(pp, __ATOMIC_ACQUIRE);
#endif
}

static inline void ovf_ptr_store_rel(Overflow **pp, Overflow *p) {
#ifdef __WIIU__
    __asm__ __volatile__(
        "lwsync\n"
        "stw %1, 0(%0)\n"
        :
        : "b"(pp), "r"(p)
        : "memory");
#else
    __atomic_store_n(pp, p, __ATOMIC_RELEASE);
#endif
}

static inline __attribute__((unused)) OvfExt *ovf_ext_load_acq(OvfExt * const *pp) {
#ifdef __WIIU__
    OvfExt *p;
    __asm__ __volatile__(
        "lwz  %0, 0(%1)\n\t"
        "cmpw 0, %0, %0\n\t"
        "bne- 0, 1f\n\t"
        "1: isync"
        : "=&r"(p)
        : "b"(pp), "m"(*pp)
        : "cc", "memory");
    return p;
#else
    return __atomic_load_n(pp, __ATOMIC_ACQUIRE);
#endif
}

static inline void ovf_ext_store_rel(OvfExt **pp, OvfExt *p) {
#ifdef __WIIU__
    __asm__ __volatile__(
        "lwsync\n"
        "stw %1, 0(%0)\n"
        :
        : "b"(pp), "r"(p)
        : "memory");
#else
    __atomic_store_n(pp, p, __ATOMIC_RELEASE);
#endif
}

static inline OvfMeta *ovf_meta_load_acq(OvfMeta * const *pp) {
#ifdef __WIIU__
    OvfMeta *p;
    __asm__ __volatile__(
        "lwz  %0, 0(%1)\n\t"
        "cmpw 0, %0, %0\n\t"
        "bne- 0, 1f\n\t"
        "1: isync"
        : "=&r"(p)
        : "b"(pp), "m"(*pp)
        : "cc", "memory");
    return p;
#else
    return __atomic_load_n(pp, __ATOMIC_ACQUIRE);
#endif
}

static inline void ovf_meta_store_rel(OvfMeta **pp, OvfMeta *p) {
#ifdef __WIIU__
    __asm__ __volatile__(
        "lwsync\n"
        "stw %1, 0(%0)\n"
        :
        : "b"(pp), "r"(p)
        : "memory");
#else
    __atomic_store_n(pp, p, __ATOMIC_RELEASE);
#endif
}

static inline uint16_t ovf_u16_load(const uint16_t *p) {
#ifdef __WIIU__
    return *(const volatile uint16_t *)p;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void ovf_u16_store(uint16_t *p, uint16_t v) {
#ifdef __WIIU__
    *(volatile uint16_t *)p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

#ifdef __WIIU__
static inline uint32_t ovf_atomic_inc_relaxed_u32(volatile uint32_t *ptr) {
    uint32_t tmp;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n"
        "   addi   %0, %0, 1\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        : "=&b"(tmp), "+m"(*ptr)
        : "r"(ptr)
        : "cc");
    return tmp;
}
#endif

static inline __attribute__((unused)) uint64_t ovf_next_alloc_seq(void) {
#ifdef __WIIU__
    uint32_t lo = ovf_atomic_inc_relaxed_u32(&s_overflow_alloc_seq_lo);
    uint32_t hi = (lo == 0u) ? ovf_atomic_inc_relaxed_u32(&s_overflow_alloc_seq_hi)
                             : *(const volatile uint32_t *)&s_overflow_alloc_seq_hi;
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#else
    return __atomic_add_fetch(&s_overflow_alloc_seq, 1ull, __ATOMIC_RELAXED);
#endif
}

static inline __attribute__((unused)) uint32_t ovf_core_cache_slot(uint64_t origin) {
    return (uint32_t)(((origin >> 4) ^ (origin >> 10)) & (OVF_CORE_CACHE_WAYS - 1u));
}

static inline void ovf_core_cache_clear_locked(void) {
    for (uint32_t ci = 0u; ci < CBX_POOL_CORES; ci++) {
        for (uint32_t si = 0u; si < OVF_CORE_CACHE_WAYS; si++) {
            ovf_ptr_store_rel(&s_ovf_core_cache[ci][si], NULL);
        }
    }
}

static inline int ovf_int_load_acq(const int *p) {
#ifdef __WIIU__
    int v;
    __asm__ __volatile__(
        "lwz  %0, 0(%1)\n\t"
        "cmpw 0, %0, %0\n\t"
        "bne- 0, 1f\n\t"
        "1: isync"
        : "=&r"(v)
        : "b"(p), "m"(*p)
        : "cc", "memory");
    return v;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void ovf_int_store_rel(int *p, int v) {
#ifdef __WIIU__
    __asm__ __volatile__(
        "lwsync\n"
        "stw %1, 0(%0)\n"
        :
        : "b"(p), "r"(v)
        : "memory");
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline uint8_t ovf_u8_load(const uint8_t *p) {
#ifdef __WIIU__
    return *(const volatile uint8_t *)p;
#else
    return __atomic_load_n(p, __ATOMIC_RELAXED);
#endif
}

static inline void ovf_u8_store(uint8_t *p, uint8_t v) {
#ifdef __WIIU__
    *(volatile uint8_t *)p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
#endif
}

static inline uint32_t ovf_frame_u32(uint64_t f) {
    return (f > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)f;
}

static inline uint32_t ovf_u32_load(const uint32_t *p) {
#ifdef __WIIU__
    return *(const volatile uint32_t *)p;
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void ovf_u32_store(uint32_t *p, uint32_t v) {
#ifdef __WIIU__
    *(volatile uint32_t *)p = v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline void ovf_u32_max_lockfree(uint32_t *p, uint32_t v) {
#ifdef __WIIU__
    ovf_atomic_max_u32((volatile uint32_t *)p, v);
#else
    uint32_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (cur < v && !__atomic_compare_exchange_n(
               p, &cur, v, true, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
#endif
}

static inline uint8_t *ovf_seg_ptr(const Overflow *o, int s, int k) {
    if (k == 0) return o->seg0[s];
    return (o->ext && o->ext->segs[s]) ? o->ext->segs[s][k - 1] : NULL;
}

static inline uint32_t ovf_seg_size(const Overflow *o, int s, int k) {
    if (k == 0) return o->sz0[s];
    return (o->ext && o->ext->sizes[s]) ? o->ext->sizes[s][k - 1] : 0u;
}

static inline void ovf_seg_set(Overflow *o, int s, int k, uint8_t *ptr, uint32_t sz) {
    if (k == 0) {
        o->seg0[s] = ptr;
        ovf_u32_store(&o->sz0[s], sz);
    } else {
        o->ext->segs[s][k - 1] = ptr;
        ovf_u32_store(&o->ext->sizes[s][k - 1], sz);
    }
}

static inline void ovf_free_meta_slot(OvfExt *ext, int s) {
    if (!ext || !ext->meta[s]) return;
    OvfMeta *m = ext->meta[s];
    free(m->calls);
    free(m->jumps);
    free(m->fences);
    free(m);
    ovf_meta_store_rel(&ext->meta[s], NULL);
}

static inline void ovf_free_struct_ptr(void *ptr) {
    if (!ptr) return;
    if (wiiu_mem2_cmdbuf_owns(ptr)) {
        wiiu_mem2_cmdbuf_free(ptr);
    } else {
        free(ptr);
    }
}

static inline void ovf_maybe_free_empty_ext(Overflow *o) {
    OvfExt *ext = o->ext;
    if (!ext) return;
    for (int s = 0; s < OVERFLOW_SLOTS; s++) {
        if (ext->segs[s] || ext->sizes[s] || ext->meta[s]) return;
    }
    ovf_free_struct_ptr(ext);
    ovf_ext_store_rel(&o->ext, NULL);
}

static inline uint64_t ovf_u64_load(const uint64_t *p) {
#ifdef __WIIU__
    const volatile uint32_t *w = (const volatile uint32_t *)p;
    for (;;) {
        uint32_t hi0 = w[0];
        uint32_t lo  = w[1];
        uint32_t hi1 = w[0];
        if (__builtin_expect(hi0 == hi1, 1)) {
            return ((uint64_t)hi0 << 32) | (uint64_t)lo;
        }
    }
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void ovf_u64_store(uint64_t *p, uint64_t v) {
#ifdef __WIIU__
    volatile uint32_t *w = (volatile uint32_t *)p;
    w[0] = (uint32_t)(v >> 32);
    w[1] = (uint32_t)v;
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline void ovf_pin_store_rel_u64(uint64_t *p, uint64_t v) {
#ifdef __WIIU__
    __asm__ __volatile__("lwsync" ::: "memory");
    ovf_u64_store(p, v);
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline bool ovf_u64_max_lockfree(uint64_t *p, uint64_t v) {
#ifdef __WIIU__
    if (__builtin_expect((v >> 32) != 0ull, 0)) return false;
    volatile uint32_t *w = (volatile uint32_t *)p;
    if (__builtin_expect(w[0] != 0u, 0)) return false;
    ovf_atomic_max_u32(&w[1], (uint32_t)v);
    return true;
#else
    uint64_t cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (cur < v && !__atomic_compare_exchange_n(
               p, &cur, v, true, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
    return true;
#endif
}

static inline int ovf_reader_try_enter_slot(void) {
#ifdef __WIIU__
    uint32_t core = (uint32_t)wiiu_current_core();
    if (core >= CBX_POOL_CORES) core = 0u;
    ovf_atomic_add_fetch_u32(&s_submit_readers_core[core].count, 1u);
    uint32_t w;
    __asm__ __volatile__(
        "lwz   %0, 0(%1)\n\t"
        "cmpwi 0, %0, 0\n\t"
        "bne-  0, 1f\n\t"
        "isync\n"
        "1:"
        : "=&r"(w)
        : "b"(&s_ovf_writer_active), "m"(s_ovf_writer_active)
        : "cc", "memory");
    if (__builtin_expect(w != 0u, 0)) {
        ovf_atomic_sub_fetch_u32(&s_submit_readers_core[core].count, 1u);
        return -1;
    }
    return (int)core;
#else
    ovf_atomic_add_fetch_u32(&s_submit_readers, 1u);
    if (__builtin_expect(ovf_atomic_load_seqcst_u32(&s_ovf_writer_active) != 0u, 0)) {
        ovf_atomic_sub_fetch_u32(&s_submit_readers, 1u);
        return -1;
    }
    return 0;
#endif
}

static inline void ovf_reader_exit_slot(int slot) {
#ifdef __WIIU__
    ovf_atomic_sub_fetch_u32(&s_submit_readers_core[slot].count, 1u);
#else
    (void)slot;
    ovf_atomic_sub_fetch_u32(&s_submit_readers, 1u);
#endif
}

#ifndef __WIIU__
static inline __attribute__((unused)) bool ovf_reader_try_enter(void) {
    return ovf_reader_try_enter_slot() >= 0;
}

static inline __attribute__((unused)) void ovf_reader_exit(void) {
    ovf_reader_exit_slot(0);
}
#endif

static inline bool ovf_any_submit_readers_active(void) {
#ifdef __WIIU__
    for (uint32_t c = 0u; c < CBX_POOL_CORES; c++) {
        if (ovf_atomic_load_seqcst_u32(&s_submit_readers_core[c].count) != 0u) return true;
    }
    return false;
#else
    return ovf_atomic_load_seqcst_u32(&s_submit_readers) != 0u;
#endif
}

static inline void ovf_writer_begin_locked(void) {
    ovf_atomic_store_seqcst_u32(&s_ovf_writer_active, 1u);
    uint32_t spins = 0u;
    while (ovf_any_submit_readers_active()) {
        if (++spins >= 64u) {
            spins = 0u;
#ifdef __WIIU__
            // Cafe OS fixed-priority safety: OSYieldThread() never schedules lower-prio
            // threads on the same core (e.g. prio-10 AcnhGx2Owner vs prio-16 SeadWorker1).
            wiiu_sleep_ns(50000ull);
#else
            wiiu_thread_yield();
#endif
        }
    }
}

static inline void ovf_writer_end_locked(void) {
    ovf_atomic_store_rel_u32(&s_ovf_writer_active, 0u);
}

static inline void ovf_u64_max_locked(uint64_t *p, uint64_t v) {
    if (__builtin_expect(ovf_u64_max_lockfree(p, v), 1)) return;
    ovf_writer_begin_locked();
    if (ovf_u64_load(p) < v) ovf_u64_store(p, v);
    ovf_writer_end_locked();
}

static inline uint64_t overflow_cur_frame_locked(void) {
#ifdef __WIIU__
    uint64_t f = (uint64_t)(uint32_t)g_nvn_presents;
#else
    uint64_t f = (uint64_t)(uint32_t)__atomic_load_n(&g_nvn_presents, __ATOMIC_RELAXED);
#endif
    uint64_t cf = ovf_u64_load(&s_overflow_cur_frame);
    if (cf > f) f = cf;
    return f;
}

static inline void overflow_free_seg_ptr(void *ptr) {
    if (!ptr) return;
    if (wiiu_mem2_cmdbuf_owns(ptr)) {
        wiiu_mem2_cmdbuf_free(ptr);
        return;
    }
#ifdef __WIIU__
    wiiu_mem2_free(ptr);
#else
    free(ptr);
#endif
}

static void overflow_free_slot(Overflow *o, int s) {
    uint32_t freed_bytes = 0u;
    int ns = o->n[s];
    for (int k = 0; k < ns; k++) {
        freed_bytes += ovf_seg_size(o, s, k);
        overflow_free_seg_ptr(ovf_seg_ptr(o, s, k));
    }
    o->seg0[s] = NULL;
    o->sz0[s]  = 0u;
    if (o->ext) {
        free(o->ext->segs[s]);
        free(o->ext->sizes[s]);
        o->ext->segs[s]  = NULL;
        o->ext->sizes[s] = NULL;
        ovf_u16_store(&o->ext->cap[s], 0u);
        ovf_u16_store(&o->ext->used_segs[s], 0u);
        ovf_free_meta_slot(o->ext, s);
        ovf_maybe_free_empty_ext(o);
    }
    ovf_int_store_rel(&o->n[s], 0);
    ovf_u32_store(&o->slot_last_used_frame[s], 0u);
    s_overflow_total_bytes = (s_overflow_total_bytes >= freed_bytes)
                           ? (s_overflow_total_bytes - freed_bytes) : 0u;
}

static void overflow_free_node(Overflow *o) {
    for (int s = 0; s < OVERFLOW_SLOTS; s++) {
        overflow_free_slot(o, s);
    }
    ovf_free_struct_ptr(o->ext);
    ovf_ext_store_rel(&o->ext, NULL);
    ovf_free_struct_ptr(o);
}

#define RING_POOL_CAP 32u
typedef struct RingPoolInfo {
    uint64_t pool_base;
    uint32_t overwrite_cnt;
    uint64_t latest_wrap_seq;
} RingPoolInfo;
static RingPoolInfo s_ring_pools[RING_POOL_CAP];
static uint64_t     s_last_overlap_scan_frame = 0ull;

typedef struct OvfFreedDiag {
    uint64_t origin;
    uint64_t pool_base;
    uint64_t arg0;
    uint64_t arg1;
    uint32_t reason;     // 1=free_range, 2=trim_overwritten, 3=trim_zombie, 4=trim_idle_dyn_ring
    uint32_t cur_frame;
    uint32_t last_frame;
    uint32_t used_bytes;
} OvfFreedDiag;
#define OVF_FREED_DIAG_CAP 128u
static OvfFreedDiag s_ovf_freed_diag[OVF_FREED_DIAG_CAP];
static uint32_t     s_ovf_freed_diag_pos = 0u;

static void ovf_record_freed_locked(const Overflow *o, uint32_t reason, uint32_t cur_frame,
                                    uint64_t arg0, uint64_t arg1) {
    OvfFreedDiag *d = &s_ovf_freed_diag[s_ovf_freed_diag_pos++ & (OVF_FREED_DIAG_CAP - 1u)];
    d->origin     = o->origin;
    d->pool_base  = o->pool_base;
    d->arg0       = arg0;
    d->arg1       = arg1;
    d->reason     = reason;
    d->cur_frame  = cur_frame;
    d->last_frame = o->last_used_frame;
    d->used_bytes = ovf_u32_load(&o->used_bytes);
}

static const OvfFreedDiag *ovf_find_freed_diag(uint64_t origin) {
    for (uint32_t k = 1u; k <= OVF_FREED_DIAG_CAP; k++) {
        uint32_t idx = (s_ovf_freed_diag_pos - k) & (OVF_FREED_DIAG_CAP - 1u);
        if (s_ovf_freed_diag[idx].origin == origin && s_ovf_freed_diag[idx].reason != 0u) {
            return &s_ovf_freed_diag[idx];
        }
    }
    return NULL;
}

static inline const RingPoolInfo *ring_pool_find_locked(uint64_t pool_base) {
    if (pool_base == 0ull) return NULL;
    for (uint32_t i = 0u; i < RING_POOL_CAP; i++) {
        if (s_ring_pools[i].pool_base == pool_base) {
            return &s_ring_pools[i];
        }
    }
    return NULL;
}

static void ring_pool_note_overwrite_locked(uint64_t pool_base, uint64_t wrap_seq) {
    if (pool_base == 0ull) return;
    int empty  = -1;
    int victim = 0;
    for (uint32_t i = 0u; i < RING_POOL_CAP; i++) {
        if (s_ring_pools[i].pool_base == pool_base) {
            if (s_ring_pools[i].overwrite_cnt < 0xFFFFFFFFu) {
                s_ring_pools[i].overwrite_cnt++;
            }
            if (wrap_seq > s_ring_pools[i].latest_wrap_seq) {
                s_ring_pools[i].latest_wrap_seq = wrap_seq;
            }
            return;
        }
        if (s_ring_pools[i].pool_base == 0ull && empty < 0) {
            empty = (int)i;
        }
        if (s_ring_pools[i].overwrite_cnt < s_ring_pools[victim].overwrite_cnt ||
            (s_ring_pools[i].overwrite_cnt == s_ring_pools[victim].overwrite_cnt &&
             s_ring_pools[i].latest_wrap_seq < s_ring_pools[victim].latest_wrap_seq)) {
            victim = (int)i;
        }
    }
    int dst = (empty >= 0) ? empty : victim;
    s_ring_pools[dst].pool_base       = pool_base;
    s_ring_pools[dst].overwrite_cnt   = 1u;
    s_ring_pools[dst].latest_wrap_seq = wrap_seq;
}

static void ring_pool_clear_range_locked(uint64_t base, uint64_t end) {
    for (uint32_t i = 0u; i < RING_POOL_CAP; i++) {
        if (s_ring_pools[i].pool_base >= base && s_ring_pools[i].pool_base < end) {
            s_ring_pools[i].pool_base       = 0ull;
            s_ring_pools[i].overwrite_cnt   = 0u;
            s_ring_pools[i].latest_wrap_seq = 0ull;
        }
    }
}

void nvn_cmdbuf_reset_overflow(void) {
    overflow_lock();
    ovf_writer_begin_locked();
    ovf_core_cache_clear_locked();
    ovf_u32_store(&s_overflow_gen, s_overflow_gen + 1u);
    memset(s_ring_pools, 0, sizeof s_ring_pools);
    s_last_overlap_scan_frame = 0ull;
#ifdef __WIIU__
    __atomic_store_n(&s_trim_cooldown_until, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&s_trim_urgent_until,   0u, __ATOMIC_RELAXED);
#endif
    for (uint32_t i = 0; i < OVERFLOW_BUCKETS; i++) {
        for (Overflow *o = s_overflow_tab[i], *next; o; o = next) {
            next = o->next;
            overflow_free_node(o);
        }
        ovf_ptr_store_rel(&s_overflow_tab[i], NULL);
    }
    for (NvnCmdBufEx *cbx = s_live_cbs; cbx; cbx = cbx->live_next) {
        cbx->active_origin       = 0ull;
        cbx->active_synced_vused = 0u;
        cbx->pinned_start_origin = 0ull;
        cbx->prev_vused          = 0u;
        cbx->tail_jump_rec       = NULL;
        cbx->tail_jump_origin    = 0ull;
    }
    for (uint32_t pc = 0u; pc < CBX_POOL_CORES; pc++) {
        for (uint32_t ps = 0u; ps < CBX_POOL_SLOTS; ps++) {
            ovf_pin_store_rel_u64(&s_cbx_pool_pins[pc][ps].active_origin, 0ull);
            ovf_pin_store_rel_u64(&s_cbx_pool_pins[pc][ps].pinned_start_origin, 0ull);
        }
    }
    s_overflow_total_bytes = 0u;
    ovf_atomic_store_rel_u32(&s_overflow_count, 0u);
    ovf_u64_store(&s_overflow_cur_frame, 0ull);
    ovf_writer_end_locked();
    overflow_unlock();
}

bool nvn_cmdbuf_has_overflow_in_range(uint64_t base, uint64_t size) {
    if (!base || !size || !overflow_lock_ready()) return false;
    if (ovf_atomic_load_seqcst_u32(&s_overflow_count) == 0u) return false;
    uint64_t end = base + size;
    if (end < base) end = ~0ull;
    bool found = false;
    overflow_lock();
    if (ovf_atomic_load_seqcst_u32(&s_overflow_count) > 0u) {
        for (uint32_t i = 0u; i < OVERFLOW_BUCKETS && !found; i++) {
            for (Overflow *o = s_overflow_tab[i]; o; o = o->next) {
                if ((o->origin >= base && o->origin < end) ||
                    (o->pool_base >= base && o->pool_base < end)) {
                    found = true;
                    break;
                }
                uint32_t span = ovf_u32_load(&o->used_bytes);
                if (o->chunk_size > span) span = o->chunk_size;
                if (span > 0u && o->origin < end && o->origin + (uint64_t)span > base) {
                    found = true;
                    break;
                }
            }
        }
    }
    overflow_unlock();
    return found;
}

void nvn_cmdbuf_free_overflow_range(uint64_t base, uint64_t size) {
    if (!base || !size || !overflow_lock_ready()) return;
    uint64_t end = base + size;
    overflow_lock();
    ovf_writer_begin_locked();
    bool     freed_any = false;
    uint32_t freed_cnt = 0u;
    for (uint32_t i = 0; i < OVERFLOW_BUCKETS; i++) {
        Overflow **pp = &s_overflow_tab[i];
        while (*pp) {
            Overflow *o = *pp;
            if (o->origin >= base && o->origin < end) {
                ovf_record_freed_locked(o, 1u, ovf_frame_u32(overflow_cur_frame_locked()), base, size);
                ovf_ptr_store_rel(pp, o->next);
                overflow_free_node(o);
                freed_any = true;
                freed_cnt++;
            } else {
                pp = &o->next;
            }
        }
    }
    if (freed_cnt > 0u) {
        uint32_t cur_cnt = ovf_atomic_load_seqcst_u32(&s_overflow_count);
        ovf_atomic_store_rel_u32(&s_overflow_count, (cur_cnt > freed_cnt) ? (cur_cnt - freed_cnt) : 0u);
    }
    ring_pool_clear_range_locked(base, end);
    if (freed_any) {
        for (NvnCmdBufEx *cbx = s_live_cbs; cbx; cbx = cbx->live_next) {
            if (cbx->active_origin >= base && cbx->active_origin < end) {
                cbx->active_origin       = 0ull;
                cbx->active_synced_vused = 0u;
                cbx->prev_vused          = 0u;
            }
            if (cbx->pinned_start_origin >= base && cbx->pinned_start_origin < end) {
                cbx->pinned_start_origin = 0ull;
            }
            if (cbx->tail_jump_origin >= base && cbx->tail_jump_origin < end) {
                cbx->tail_jump_rec    = NULL;
                cbx->tail_jump_origin = 0ull;
            }
        }
        for (uint32_t pc = 0u; pc < CBX_POOL_CORES; pc++) {
            for (uint32_t ps = 0u; ps < CBX_POOL_SLOTS; ps++) {
                CbxPoolPin *pin = &s_cbx_pool_pins[pc][ps];
                uint64_t ao = ovf_u64_load(&pin->active_origin);
                if (ao >= base && ao < end) {
                    ovf_pin_store_rel_u64(&pin->active_origin, 0ull);
                }
                uint64_t po = ovf_u64_load(&pin->pinned_start_origin);
                if (po >= base && po < end) {
                    ovf_pin_store_rel_u64(&pin->pinned_start_origin, 0ull);
                }
            }
        }
        ovf_core_cache_clear_locked();
        ovf_u32_store(&s_overflow_gen, s_overflow_gen + 1u);
    }
    ovf_writer_end_locked();
    overflow_unlock();
}

#ifndef __WIIU__
__attribute__((weak)) size_t wiiu_mem2_cmdbuf_total_bytes(void) { return 0u; }
__attribute__((weak)) size_t wiiu_mem2_cmdbuf_free_approx(void) { return 0u; }
#endif

// Scale overflow trim watermarks with the actual mem2-cmdbuf slab size while keeping
// >= 1,280 KiB headroom (and >= 1/6 of slab) below total slab capacity for Overflow/OvfExt
// and ExpHeap headers, with a 512 KiB hysteresis band between soft_cap and urgent:
//   - host (0) or small slab (<= 6,912 KiB): fallback 5,120 KiB / 5,632 KiB
//   - 7,680 KiB (7.5 MiB):  soft_cap = 5,888 KiB, urgent = 6,400 KiB (1,280 KiB headroom)
//   - 8,192 KiB (8.0 MiB, max slab): soft_cap = 6,272 KiB, urgent = 6,784 KiB (1,408 KiB headroom)
static inline void cmdbuf_trim_watermarks(uint32_t *out_soft, uint32_t *out_urgent) {
    uint32_t soft   = (5u * 1024u * 1024u);
    uint32_t urgent = (5632u << 10);
    size_t   cb_tot = wiiu_mem2_cmdbuf_total_bytes();
    if (cb_tot > (6912u << 10)) {
        size_t headroom = cb_tot / 6u;
        if (headroom < (1280u << 10)) {
            headroom = (1280u << 10);
        }
        size_t u = (cb_tot - headroom) & ~(size_t)((64u << 10) - 1u);
        if (u > (size_t)urgent) {
            if (u > (size_t)0xFFFFFFFFu) u = (size_t)0xFFFFFFFFu;
            urgent = (uint32_t)u;
            soft   = (urgent > (512u << 10)) ? (urgent - (512u << 10)) : soft;
        }
    }
    if (out_soft)   *out_soft   = soft;
    if (out_urgent) *out_urgent = urgent;
}

// Compact cache-friendly sort key for overlap scan: 8 B on PPC32 (4 keys per 32B cache line),
// eliminating qsort() indirect function calls and L2/MEM2 Overflow* pointer chases during sort
// and inner overlap-range break checks.
typedef struct OvfTrimKey {
    uint32_t  origin_lo;
    Overflow *o;
} OvfTrimKey;
#ifdef __WIIU__
_Static_assert(sizeof(OvfTrimKey) == 8u, "OvfTrimKey must be 8 B on PPC32");
#endif
static OvfTrimKey s_trim_keys[OVERFLOW_TRIM_ARR_CAP];

static void ovf_trim_insertion_sort_u32(OvfTrimKey *a, uint32_t lo, uint32_t hi) {
    for (uint32_t i = lo + 1u; i <= hi; i++) {
        OvfTrimKey key = a[i];
        uint32_t j = i;
        while (j > lo && a[j - 1u].origin_lo > key.origin_lo) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = key;
    }
}

static void ovf_trim_sift_down_u32(OvfTrimKey *a, uint32_t start, uint32_t len) {
    OvfTrimKey val  = a[start];
    uint32_t   root = start;
    uint32_t   half = len >> 1;
    while (root < half) {
        uint32_t child = (root << 1) + 1u;
        if (child + 1u < len && a[child + 1u].origin_lo > a[child].origin_lo) {
            child++;
        }
        if (val.origin_lo >= a[child].origin_lo) break;
        a[root] = a[child];
        root = child;
    }
    a[root] = val;
}

static void ovf_trim_heapsort_u32(OvfTrimKey *a, uint32_t len) {
    if (len < 2u) return;
    for (uint32_t i = len >> 1; i > 0u; i--) {
        ovf_trim_sift_down_u32(a, i - 1u, len);
    }
    for (uint32_t end = len - 1u; end > 0u; end--) {
        OvfTrimKey tmp = a[0];
        a[0]   = a[end];
        a[end] = tmp;
        ovf_trim_sift_down_u32(a, 0u, end);
    }
}

static __attribute__((noinline)) void ovf_trim_introsort_u32(OvfTrimKey *a, uint32_t n) {
    if (n < 2u) return;
    typedef struct SortSpan {
        uint32_t lo;
        uint32_t hi;
        uint32_t depth;
    } SortSpan;
    // Pushing the larger partition bounds stack depth strictly to <= ceil(log2(n)) <= 32.
    // 48 * 12 B = 576 B stack (zero recursion, zero VLAs, zero indirect calls).
    SortSpan stack[48];
    uint32_t sp = 0u;

    uint32_t init_depth = 0u;
    for (uint32_t tmp = n; tmp > 1u; tmp >>= 1) {
        init_depth += 2u;
    }

    uint32_t lo    = 0u;
    uint32_t hi    = n - 1u;
    uint32_t depth = init_depth;

    for (;;) {
        uint32_t len = hi - lo + 1u;
        if (len <= 16u) {
            if (len > 1u) {
                ovf_trim_insertion_sort_u32(a, lo, hi);
            }
            if (sp == 0u) break;
            sp--;
            lo    = stack[sp].lo;
            hi    = stack[sp].hi;
            depth = stack[sp].depth;
            continue;
        }
        if (depth == 0u) {
            ovf_trim_heapsort_u32(a + lo, len);
            if (sp == 0u) break;
            sp--;
            lo    = stack[sp].lo;
            hi    = stack[sp].hi;
            depth = stack[sp].depth;
            continue;
        }
        depth--;

        // Median-of-3 pivot ensures a[lo].origin_lo <= a[mid].origin_lo <= a[hi].origin_lo
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid].origin_lo < a[lo].origin_lo) {
            OvfTrimKey t = a[lo]; a[lo] = a[mid]; a[mid] = t;
        }
        if (a[hi].origin_lo < a[mid].origin_lo) {
            OvfTrimKey t = a[mid]; a[mid] = a[hi]; a[hi] = t;
            if (a[mid].origin_lo < a[lo].origin_lo) {
                OvfTrimKey t2 = a[lo]; a[lo] = a[mid]; a[mid] = t2;
            }
        }
        uint32_t pivot = a[mid].origin_lo;

        // Hoare partition preserves a[lo] <= pivot <= a[hi] and lo <= j < hi
        uint32_t i = lo;
        uint32_t j = hi;
        for (;;) {
            while (a[i].origin_lo < pivot) i++;
            while (a[j].origin_lo > pivot) j--;
            if (i >= j) break;
            OvfTrimKey t = a[i]; a[i] = a[j]; a[j] = t;
            i++;
            j--;
        }

        uint32_t left_len  = j - lo + 1u;
        uint32_t right_len = hi - j;
        if (left_len > right_len) {
            if (sp < 48u) {
                stack[sp].lo    = lo;
                stack[sp].hi    = j;
                stack[sp].depth = depth;
                sp++;
                lo = j + 1u;
            } else {
                ovf_trim_heapsort_u32(a + lo, len);
                if (sp == 0u) break;
                sp--;
                lo    = stack[sp].lo;
                hi    = stack[sp].hi;
                depth = stack[sp].depth;
            }
        } else {
            if (sp < 48u) {
                stack[sp].lo    = j + 1u;
                stack[sp].hi    = hi;
                stack[sp].depth = depth;
                sp++;
                hi = j;
            } else {
                ovf_trim_heapsort_u32(a + lo, len);
                if (sp == 0u) break;
                sp--;
                lo    = stack[sp].lo;
                hi    = stack[sp].hi;
                depth = stack[sp].depth;
            }
        }
    }
}

// Rare fallback if any synthetic/host origin ever spans >= 4 GiB (all real Wii U guest/vpool
// addresses lie strictly below 0xC0000000).
static void ovf_trim_sift_down_u64(OvfTrimKey *a, uint32_t start, uint32_t len) {
    OvfTrimKey val      = a[start];
    uint64_t   val_orig = val.o->origin;
    uint32_t   root     = start;
    uint32_t   half     = len >> 1;
    while (root < half) {
        uint32_t child      = (root << 1) + 1u;
        uint64_t child_orig = a[child].o->origin;
        if (child + 1u < len) {
            uint64_t right_orig = a[child + 1u].o->origin;
            if (right_orig > child_orig) {
                child++;
                child_orig = right_orig;
            }
        }
        if (val_orig >= child_orig) break;
        a[root] = a[child];
        root = child;
    }
    a[root] = val;
}

static __attribute__((noinline)) void ovf_trim_heapsort_u64(OvfTrimKey *a, uint32_t len) {
    if (len < 2u) return;
    for (uint32_t i = len >> 1; i > 0u; i--) {
        ovf_trim_sift_down_u64(a, i - 1u, len);
    }
    for (uint32_t end = len - 1u; end > 0u; end--) {
        OvfTrimKey tmp = a[0];
        a[0]   = a[end];
        a[end] = tmp;
        ovf_trim_sift_down_u64(a, 0u, end);
    }
}

static uint32_t overflow_trim_slot_tail(Overflow *o, int s) {
    OvfExt *ext = o->ext;
    if (!ext) return 0u;
    uint32_t freed = 0u;
    int keep = (int)ovf_u16_load(&ext->used_segs[s]);
    if (keep > 0 && keep < o->n[s]) {
        for (int k = keep; k < o->n[s]; k++) {
            uint32_t sz = ovf_seg_size(o, s, k);
            overflow_free_seg_ptr(ovf_seg_ptr(o, s, k));
            ovf_seg_set(o, s, k, NULL, 0u);
            s_overflow_total_bytes = (s_overflow_total_bytes >= sz) ? (s_overflow_total_bytes - sz) : 0u;
            freed += sz;
        }
        ovf_int_store_rel(&o->n[s], keep);
        if (keep <= 1) {
            free(ext->segs[s]);
            free(ext->sizes[s]);
            ext->segs[s]  = NULL;
            ext->sizes[s] = NULL;
            ovf_u16_store(&ext->cap[s], 0u);
        }
    }
    OvfMeta *m = ext->meta[s];
    if (m) {
        if (m->calls_n == 0u && m->calls) {
            free(m->calls);
            m->calls     = NULL;
            m->calls_cap = 0u;
        }
        if (m->jumps_n == 0u && m->jumps) {
            free(m->jumps);
            m->jumps     = NULL;
            m->jumps_cap = 0u;
        }
        if (m->fences_n == 0u && m->fences) {
            free(m->fences);
            m->fences     = NULL;
            m->fences_cap = 0u;
        }
        if (!m->calls && !m->jumps && !m->fences) {
            free(m);
            ovf_meta_store_rel(&ext->meta[s], NULL);
        }
    }
    ovf_maybe_free_empty_ext(o);
    return freed;
}

static uint32_t cmdbuf_trim_overflow_impl(uint64_t cur_done_seq, uint64_t cur_frame,
                                          uint32_t target_bytes, bool aggressive) {
    if (!overflow_lock_ready()) return 0u;
    overflow_lock();
    if (cur_frame > ovf_u64_load(&s_overflow_cur_frame)) {
        ovf_u64_max_locked(&s_overflow_cur_frame, cur_frame);
    } else if (cur_frame == 0ull) {
        cur_frame = overflow_cur_frame_locked();
    }
    if (s_overflow_total_bytes == 0u) {
        overflow_unlock();
        return 0u;
    }

    // Wave Q8 (Cut A1): Drain all lock-free submit & overflow_seg(idx==0) readers BEFORE
    // scanning s_cbx_pool_pins, running overlap scan, or unlinking/freeing nodes or slots.
    ovf_writer_begin_locked();

    // Pin all Overflow nodes currently referenced by live NvnCmdBufEx objects
    // (protects Core 1 rec_try_fast() direct writes into cb->mem) and sync their vused.
    // Track pinned nodes in a small fixed stack list so Pass-0 early exit clears pins in
    // O(pinned_count) instead of rescanning all 1,024 buckets.
    Overflow *pinned_nodes[64];
    uint32_t  pinned_count    = 0u;
    bool      pinned_overflow = false;
#define OVF_NOTE_PIN(node_) do {                                         \
        if ((node_)->pinned_slots == 0u) {                               \
            if (pinned_count < 64u) {                                    \
                pinned_nodes[pinned_count++] = (node_);                  \
            } else {                                                     \
                pinned_overflow = true;                                  \
            }                                                            \
        }                                                                \
    } while (0)
    for (NvnCmdBufEx *cbx = s_live_cbs; cbx; cbx = cbx->live_next) {
        uint64_t aorig = cbx->active_origin;
        if (aorig != 0ull) {
            Overflow *po = s_overflow_tab[(aorig >> 4) & (OVERFLOW_BUCKETS - 1u)];
            while (po && po->origin != aorig) po = po->next;
            if (po) {
                OVF_NOTE_PIN(po);
                po->pinned_slots |= 0x80u;
                int csl = cbx->base.overflow_slot;
                if (csl >= 0 && csl < OVERFLOW_SLOTS) {
                    po->pinned_slots |= (uint8_t)(1u << csl);
                }
                uint32_t vu = cbx->base.vused ? cbx->base.vused : cbx->prev_vused;
                if (vu > 0u) ovf_u32_max_lockfree(&po->used_bytes, vu);
            }
        }
        uint64_t sorig = cbx->pinned_start_origin;
        if (sorig != 0ull && sorig != aorig) {
            Overflow *so = s_overflow_tab[(sorig >> 4) & (OVERFLOW_BUCKETS - 1u)];
            while (so && so->origin != sorig) so = so->next;
            if (so) {
                OVF_NOTE_PIN(so);
                so->pinned_slots |= 0x80u;
                uint32_t ssl = cbx->pinned_start_slot;
                if (ssl < OVERFLOW_SLOTS) {
                    so->pinned_slots |= (uint8_t)(1u << ssl);
                }
            }
        }
    }
    // Wave O (Cut O1): Scan static 24-slot s_cbx_pool_pins directly via atomic acquire-loads
    // (eliminates s_live_cbs link/unlink s_overflow_lock on nvnCommandBufferFinalize!).
    for (uint32_t pc = 0u; pc < CBX_POOL_CORES; pc++) {
        for (uint32_t ps = 0u; ps < CBX_POOL_SLOTS; ps++) {
            const CbxPoolPin *pin = &s_cbx_pool_pins[pc][ps];
            uint64_t aorig = ovf_u64_load(&pin->active_origin);
            if (aorig != 0ull) {
                Overflow *po = s_overflow_tab[(aorig >> 4) & (OVERFLOW_BUCKETS - 1u)];
                while (po && po->origin != aorig) po = po->next;
                if (po) {
                    OVF_NOTE_PIN(po);
                    po->pinned_slots |= 0x80u;
                    int csl = ovf_int_load_acq(&pin->active_slot);
                    if (csl >= 0 && csl < OVERFLOW_SLOTS) {
                        po->pinned_slots |= (uint8_t)(1u << csl);
                    }
                }
            }
            uint64_t sorig = ovf_u64_load(&pin->pinned_start_origin);
            if (sorig != 0ull && sorig != aorig) {
                Overflow *so = s_overflow_tab[(sorig >> 4) & (OVERFLOW_BUCKETS - 1u)];
                while (so && so->origin != sorig) so = so->next;
                if (so) {
                    OVF_NOTE_PIN(so);
                    so->pinned_slots |= 0x80u;
                    uint32_t ssl = ovf_u32_load(&pin->pinned_start_slot);
                    if (ssl < OVERFLOW_SLOTS) {
                        so->pinned_slots |= (uint8_t)(1u << ssl);
                    }
                }
            }
        }
    }
#undef OVF_NOTE_PIN

    // Detect ring-overwritten Overflow nodes (strictly sound under NVN API):
    // In NVN, AddCommandMemory(pool, offset, chunk_size) only grants capacity; the guest
    // physically writes only [origin, origin + used_bytes) and frequently sub-allocates
    // sibling baked display lists further inside the same buffer (or re-records an earlier
    // display list with a generous chunk_size). Therefore overlap MUST ONLY be tested
    // against [oi->origin, oi->origin + min(oi->used_bytes, oi->chunk_size)) — NEVER hi_chunk!
    //
    // Wave W.9 / W.10 (A3 Win 2): ALWAYS run Pass-0 O(N) reap FIRST (even when aggressive == false!)
    // to reap already-marked overwritten nodes, idle dynamic chunks/zombies, retired non-current
    // slots, and dead tails BEFORE any overlap sort+scan (preserving pinned_slots across Pass 0).
    // Skip the expensive Pass-1 overlap sort+scan completely when:
    //   - !aggressive, s_overflow_total_bytes <= soft_cap_bytes, and dedicated cmdbuf slab headroom
    //     is healthy (>= 1,024 KiB) (eliminating 19-34 ms wasted steady-state sorts on Wii U), OR
    //   - Pass 0 already reclaimed >= 512 KiB (with healthy slab headroom), brought total <= soft_cap,
    //     satisfied aggressive target_bytes, or no overlap scan is due.
    // Always preserve Pass-1 when aggressive == true (OOM/reclaim), s_overflow_total_bytes > soft_cap,
    // or dedicated slab free space is critically low (< 1,024 KiB).
#ifndef __WIIU__
    (void)s_trim_arr;
#endif
    uint32_t soft_cap_bytes = (5u * 1024u * 1024u);
    uint32_t urgent_bytes   = (5632u << 10);
    cmdbuf_trim_watermarks(&soft_cap_bytes, &urgent_bytes);
    bool     freed_any     = false;
    uint32_t bytes_before  = s_overflow_total_bytes;
    uint32_t nodes_freed   = 0u;
    uint32_t slots_trimmed = 0u;
    uint32_t tails_trimmed = 0u;

    for (int trim_pass = 0; trim_pass < 2; trim_pass++) {
        if (trim_pass == 1) {
            if (cur_frame > s_last_overlap_scan_frame) {
                s_last_overlap_scan_frame = cur_frame;
            }
            static uint32_t s_trim_bucket_cursor = 0u;
            uint32_t    arr_cap      = OVERFLOW_TRIM_ARR_CAP;
            OvfTrimKey *keys         = s_trim_keys;
            OvfTrimKey *dyn_keys     = NULL;
            uint32_t    start_bucket = s_trim_bucket_cursor & (OVERFLOW_BUCKETS - 1u);
            uint32_t    n_nodes      = 0u;
            uint32_t    total_nodes  = 0u;
            bool        any_hi       = false;
            for (uint32_t bi = 0; bi < OVERFLOW_BUCKETS; bi++) {
                uint32_t i = (start_bucket + bi) & (OVERFLOW_BUCKETS - 1u);
                for (Overflow *o = s_overflow_tab[i]; o; o = o->next) {
                    total_nodes++;
                    if (n_nodes < arr_cap) {
                        uint64_t orig = o->origin;
                        if ((orig >> 32) != 0ull) any_hi = true;
                        keys[n_nodes].origin_lo = (uint32_t)orig;
                        keys[n_nodes].o         = o;
                        n_nodes++;
                    }
                }
            }
            if (total_nodes > arr_cap) {
                dyn_keys = (OvfTrimKey *)malloc((size_t)total_nodes * sizeof(OvfTrimKey));
                if (dyn_keys) {
                    keys     = dyn_keys;
                    arr_cap  = total_nodes;
                    n_nodes  = 0u;
                    any_hi   = false;
                    for (uint32_t i = 0; i < OVERFLOW_BUCKETS; i++) {
                        for (Overflow *o = s_overflow_tab[i]; o; o = o->next) {
                            if (n_nodes < arr_cap) {
                                uint64_t orig = o->origin;
                                if ((orig >> 32) != 0ull) any_hi = true;
                                keys[n_nodes].origin_lo = (uint32_t)orig;
                                keys[n_nodes].o         = o;
                                n_nodes++;
                            }
                        }
                    }
                    s_trim_bucket_cursor = 0u;
                } else {
                    s_trim_bucket_cursor = (s_trim_bucket_cursor + 64u) & (OVERFLOW_BUCKETS - 1u);
                }
            } else {
                s_trim_bucket_cursor = 0u;
            }
            if (n_nodes >= 2u) {
                if (__builtin_expect(!any_hi, 1)) {
                    ovf_trim_introsort_u32(keys, n_nodes);
                } else {
                    ovf_trim_heapsort_u64(keys, n_nodes);
                }
                uint64_t cur_sub = backend_batch_submit_seq();
                for (uint32_t i = 0; i < n_nodes; i++) {
                    Overflow *oi      = keys[i].o;
                    uint32_t  oi_used = ovf_u32_load(&oi->used_bytes);
                    if (oi_used == 0u) continue;
                    if (oi->chunk_size > 0u && oi_used > oi->chunk_size) {
                        oi_used = oi->chunk_size;
                    }
                    uint64_t oi_origin = !any_hi ? (uint64_t)keys[i].origin_lo : oi->origin;
                    uint64_t hi_used   = oi_origin + (uint64_t)oi_used;
                    for (uint32_t j = i + 1u; j < n_nodes; j++) {
                        uint64_t oj_origin = !any_hi ? (uint64_t)keys[j].origin_lo : keys[j].o->origin;
                        if (oj_origin >= hi_used) break;
                        Overflow *oj = keys[j].o;
                        if (oi->pool_base != oj->pool_base) continue;
                        Overflow *older = NULL;
                        Overflow *newer = NULL;
                        if (oi->alloc_seq > oj->alloc_seq) {
                            older = oj;
                            newer = oi;
                        } else if (oj->alloc_seq > oi->alloc_seq) {
                            older = oi;
                            newer = oj;
                        }
                        if (older && older->pinned_slots == 0u && ovf_u8_load(&older->overwritten) == 0u) {
                            uint64_t max_busy = 0ull;
                            for (int s = 0; s < OVERFLOW_SLOTS; s++) {
                                uint64_t sb = ovf_u64_load(&older->slot_busy_seq[s]);
                                if (sb > max_busy) {
                                    max_busy = sb;
                                }
                            }
                            if (max_busy > cur_sub) max_busy = cur_sub;
                            ovf_u8_store(&older->overwritten, 1u);
                            older->overwritten_seq = max_busy;
                            ring_pool_note_overwrite_locked(older->pool_base, newer->alloc_seq);
                        }
                    }
                }
            }
            free(dyn_keys);
        }

        const bool clear_pins = (trim_pass == 1);
        for (uint32_t i = 0; i < OVERFLOW_BUCKETS; i++) {
            Overflow **pp = &s_overflow_tab[i];
            while (*pp) {
                Overflow *o = *pp;
                uint8_t pmask = o->pinned_slots;
                if (clear_pins) {
                    o->pinned_slots = 0u;
                }
                bool pinned = (pmask != 0u);

                bool all_retired = true;
                for (int s = 0; s < OVERFLOW_SLOTS; s++) {
                    if (ovf_u64_load(&o->slot_busy_seq[s]) > cur_done_seq) {
                        all_retired = false;
                        break;
                    }
                }

                bool over_soft_cap = (s_overflow_total_bytes > soft_cap_bytes);
                bool high_pressure = (s_overflow_total_bytes > urgent_bytes);
                bool can_reap_node = false;
                // A retired submit is NOT the end of a display list's lifetime: NVN lets
                // callers retain its handle and submit it again after arbitrarily many frames.
                // Reap ONLY when:
                //   (a) a newer recording physically overlapped [origin, origin+hi_used), OR
                //   (b) the node is a top-level (!called_as_sublist && ever_submitted) dynamic ring
                //       chunk (chunk_size >= 64 KiB), retired, unpinned, and idle > 30f (>5 MiB) / 90f, OR
                //   (c) the node is a top-level (!called_as_sublist) proven ring-tail zombie inside
                //       a dynamic wrapping ring (rp->overwrite_cnt >= 16, alloc_seq < latest_wrap_seq,
                //       retired, unpinned, and idle > zombie_ttl: 60/180f).
                // All CMD_CALL sublists (which may share a giant NVNmemoryPool with dynamic buffers!)
                // and all baked static display lists are preserved indefinitely until overwritten/freed.
                uint64_t ovw_grace  = high_pressure ? 0u : ((aggressive || over_soft_cap) ? 1u : 4u);
                uint64_t last_frame = (uint64_t)ovf_u32_load(&o->last_used_frame);
                uint32_t reap_reason = 0u;
                uint64_t reap_arg0   = 0ull;
                uint64_t reap_arg1   = 0ull;
                if (!pinned && all_retired) {
                    uint8_t is_ovw = ovf_u8_load(&o->overwritten);
                    if (cur_frame > last_frame + ovw_grace &&
                        is_ovw && o->overwritten_seq <= cur_done_seq) {
                        can_reap_node = true;
                        reap_reason   = 2u;
                        reap_arg0     = o->overwritten_seq;
                        reap_arg1     = o->alloc_seq;
                    } else if (!is_ovw &&
                               ovf_u8_load(&o->ever_submitted) != 0u &&
                               ovf_u8_load(&o->called_as_sublist) == 0u) {
                        if (o->chunk_size >= 65536u) {
                            // Wave Q12: Reclaim idle top-level dynamic ring nodes (>= 64 KiB) without
                            // requiring rp->overwrite_cnt >= 16 (already strictly guarded by
                            // ovf_writer_begin_locked(), !pinned, and all_retired!).
                            uint64_t dyn_ttl = (s_overflow_total_bytes > soft_cap_bytes) ? 30u : 90u;
                            if (cur_frame > last_frame + dyn_ttl) {
                                ovf_u8_store(&o->overwritten, 1u);
                                o->overwritten_seq = cur_done_seq;
                                can_reap_node      = true;
                                reap_reason        = 4u;
                                reap_arg0          = o->chunk_size;
                                reap_arg1          = last_frame;
                            }
                        } else {
                            const RingPoolInfo *rp = ring_pool_find_locked(o->pool_base);
                            if (rp && rp->overwrite_cnt >= 16u && o->alloc_seq < rp->latest_wrap_seq) {
                                uint64_t zombie_ttl = (s_overflow_total_bytes > (4u << 20)) ? 60u : 180u;
                                if (cur_frame > last_frame + zombie_ttl) {
                                    ovf_u8_store(&o->overwritten, 1u);
                                    o->overwritten_seq = cur_done_seq;
                                    can_reap_node      = true;
                                    reap_reason        = 3u;
                                    reap_arg0          = rp->overwrite_cnt;
                                    reap_arg1          = rp->latest_wrap_seq;
                                }
                            }
                        }
                    }
                }

                if (can_reap_node) {
                    ovf_record_freed_locked(o, reap_reason, ovf_frame_u32(cur_frame), reap_arg0, reap_arg1);
                    ovf_ptr_store_rel(pp, o->next);
                    overflow_free_node(o);
                    freed_any = true;
                    nodes_freed++;
                    continue;
                }

                // Non-current retired slot trimming:
                // Track per-slot last_used_frame so stale retired non-current slots (s != o->slot)
                // on active ping-ponging nodes are still reclaimed after slot_grace frames, while
                // NEVER touching o->slot, pinned slots, or any in-flight submitted slot!
                bool tight_cap  = over_soft_cap || (aggressive && s_overflow_total_bytes > target_bytes);
                bool zero_grace = high_pressure || over_soft_cap;
#ifdef __WIIU__
                uint64_t slot_grace = zero_grace ? 0u : (over_soft_cap ? 1u : (tight_cap ? 2u : 8u));
#else
                uint64_t slot_grace = zero_grace ? 0u : (tight_cap ? 2u : 8u);
#endif
                bool node_can_trim_noncurrent =
                    (o->overwritten && o->overwritten_seq <= cur_done_seq) ||
                    (o->slot < OVERFLOW_SLOTS && o->n[o->slot] > 0);
                if (node_can_trim_noncurrent) {
                    for (int s = 0; s < OVERFLOW_SLOTS; s++) {
                        if ((uint32_t)s == (uint32_t)o->slot) continue;
                        if ((pmask & (uint8_t)(1u << s)) != 0u) continue;
                        if (o->n[s] <= 0) continue;
                        uint64_t s_busy = ovf_u64_load(&o->slot_busy_seq[s]);
                        if (s_busy > cur_done_seq) continue;
                        uint64_t s_lu = (uint64_t)ovf_u32_load(&o->slot_last_used_frame[s]);
                        uint64_t s_last = s_lu ? s_lu : (uint64_t)ovf_u32_load(&o->last_used_frame);
                        if (cur_frame > s_last + slot_grace ||
                            (aggressive && target_bytes == 0u && s_busy > 0ull)) {
                            overflow_free_slot(o, s);
                            slots_trimmed++;
                        }
                    }
                }

                // Free dead trailing segments (from earlier high-water-mark spikes) and empty
                // sidecar metadata allocations on retired unpinned slots.
                if (o->ext) {
                    for (int s = 0; s < OVERFLOW_SLOTS; s++) {
                        if (!o->ext) break;
                        if ((pmask & (uint8_t)(1u << s)) != 0u) continue;
                        if (o->n[s] <= 0) continue;
                        if (ovf_u64_load(&o->slot_busy_seq[s]) > cur_done_seq) continue;
                        uint64_t s_lu = (uint64_t)ovf_u32_load(&o->slot_last_used_frame[s]);
                        uint64_t s_last = s_lu ? s_lu : (uint64_t)ovf_u32_load(&o->last_used_frame);
                        uint16_t u_segs = ovf_u16_load(&o->ext->used_segs[s]);
                        bool has_dead_tail = (u_segs > 0u && (int)u_segs < o->n[s]);
                        if (has_dead_tail || aggressive || over_soft_cap || cur_frame > s_last + 4u) {
                            if (overflow_trim_slot_tail(o, s) > 0u) {
                                tails_trimmed++;
                            }
                        }
                    }
                }

                pp = &o->next;
            }
        }

        if (trim_pass == 0) {
            uint32_t pass0_reclaimed = (bytes_before > s_overflow_total_bytes)
                                     ? (bytes_before - s_overflow_total_bytes) : 0u;
            bool skip_pass1 = false;
            if (s_overflow_total_bytes == 0u) {
                skip_pass1 = true;
            } else if (aggressive) {
                if (target_bytes > 0u && pass0_reclaimed >= target_bytes) {
                    skip_pass1 = true;
                }
            } else {
                size_t cb_tot    = wiiu_mem2_cmdbuf_total_bytes();
                size_t slab_free = (cb_tot > 0u) ? wiiu_mem2_cmdbuf_free_approx() : 0u;
                bool   slab_low  = (cb_tot > 0u && slab_free < (1024u << 10));
                bool   under_cap = (s_overflow_total_bytes <= soft_cap_bytes);
                if (slab_low) {
                    // Dedicated cmdbuf slab free headroom is critically low (< 1 MiB) even after
                    // Pass-0: always run Pass-1 overlap sort/scan to recover dead ring segments.
                    skip_pass1 = false;
                } else {
                    bool periodic_due = ((cur_frame & 31ull) == 0ull) ||
                                        (cur_frame > 0ull &&
                                         (s_last_overlap_scan_frame == 0ull ||
                                          cur_frame >= s_last_overlap_scan_frame + 30ull));
                    bool brought_below_soft = (bytes_before > soft_cap_bytes && under_cap);
                    bool enough_reclaimed   = (pass0_reclaimed >= (512u << 10));
                    bool need_scan_now      = (target_bytes == 0u) ||
                                              !under_cap ||
                                              periodic_due;
                    if (enough_reclaimed || brought_below_soft || !need_scan_now) {
                        skip_pass1 = true;
                    }
                }
            }
            if (skip_pass1) {
                if (!pinned_overflow) {
                    for (uint32_t pi = 0u; pi < pinned_count; pi++) {
                        pinned_nodes[pi]->pinned_slots = 0u;
                    }
                } else {
                    for (uint32_t i = 0; i < OVERFLOW_BUCKETS; i++) {
                        for (Overflow *o = s_overflow_tab[i]; o; o = o->next) {
                            o->pinned_slots = 0u;
                        }
                    }
                }
                break;
            }
        }
    }

    if (nodes_freed > 0u) {
        uint32_t cur_cnt = ovf_atomic_load_seqcst_u32(&s_overflow_count);
        ovf_atomic_store_rel_u32(&s_overflow_count, (cur_cnt > nodes_freed) ? (cur_cnt - nodes_freed) : 0u);
    }
    if (freed_any) {
        ovf_core_cache_clear_locked();
        ovf_u32_store(&s_overflow_gen, s_overflow_gen + 1u);
    }
    uint32_t bytes_after = s_overflow_total_bytes;
    ovf_writer_end_locked();
    overflow_unlock();

    uint32_t reclaimed = (bytes_before > bytes_after) ? (bytes_before - bytes_after) : 0u;
    if (reclaimed > 0u) {
        static uint32_t s_trim_logs = 0u;
        if (aggressive || s_trim_logs < 8u || reclaimed >= (512u * 1024u)) {
            s_trim_logs++;
            LOG("[nvn] cmdbuf overflow trim%s: freed %u nodes, %u slots, %u tails (-%u KiB, now %u KiB)\n",
                aggressive ? " (reclaim)" : "",
                (unsigned)nodes_freed, (unsigned)slots_trimmed, (unsigned)tails_trimmed,
                (unsigned)(reclaimed >> 10), (unsigned)(bytes_after >> 10));
        }
    }
    return reclaimed;
}

uint32_t nvn_cmdbuf_overflow_bytes(void) {
    return ovf_u32_load(&s_overflow_total_bytes);
}

size_t nvn_cmdbuf_urgent_trim_bytes(void) {
    uint32_t urgent = 0u;
    cmdbuf_trim_watermarks(NULL, &urgent);
    return (size_t)urgent;
}

static inline __attribute__((unused)) bool cmdbuf_trim_is_urgent(
    uint32_t ovf_b, uint32_t soft_cap_b, uint32_t urgent_b,
    size_t cb_tot, size_t free_approx) {
    bool slab_low = (cb_tot > 0u && free_approx < (1024u << 10));
    if (ovf_b <= soft_cap_b && !slab_low) {
        return false;
    }
    return (ovf_b > urgent_b) || slab_low;
}

void nvn_cmdbuf_trim_overflow(uint64_t cur_done_seq, uint64_t cur_frame) {
#ifdef __WIIU__
    uint32_t f32         = (uint32_t)cur_frame;
    uint32_t ovf_b       = nvn_cmdbuf_overflow_bytes();
    uint32_t soft_cap_b  = 0u;
    uint32_t urgent_b    = 0u;
    cmdbuf_trim_watermarks(&soft_cap_b, &urgent_b);
    size_t   cb_tot      = wiiu_mem2_cmdbuf_total_bytes();
    size_t   free_approx = (cb_tot > 0u) ? wiiu_mem2_cmdbuf_free_approx() : 0u;
    bool     urgent      = cmdbuf_trim_is_urgent(ovf_b, soft_cap_b, urgent_b, cb_tot, free_approx);
    uint32_t until       = __atomic_load_n(urgent ? &s_trim_urgent_until : &s_trim_cooldown_until,
                                           __ATOMIC_RELAXED);
    if (until != 0u && (int32_t)(f32 - until) < 0) {
        return;
    }
    uint64_t t0 = wiiu_time_ns();
    uint32_t reclaimed = cmdbuf_trim_overflow_impl(cur_done_seq, cur_frame, soft_cap_b, false);
    uint64_t t1 = wiiu_time_ns();
    uint32_t elapsed_us = (t1 > t0) ? (uint32_t)((t1 - t0) / 1000ull) : 0u;
    wiiu_twin_note_cmdbuf_trim(elapsed_us, reclaimed);
    uint32_t after_b     = nvn_cmdbuf_overflow_bytes();
    size_t   after_free  = (cb_tot > 0u) ? wiiu_mem2_cmdbuf_free_approx() : 0u;
    bool     still_urg   = cmdbuf_trim_is_urgent(after_b, soft_cap_b, urgent_b, cb_tot, after_free);
    uint32_t norm_cd     = 150u;
    uint32_t urg_cd      = (reclaimed < (64u << 10)) ? 60u : (still_urg ? 15u : 30u);
    uint32_t next_norm   = (f32 + norm_cd) ? (f32 + norm_cd) : 1u;
    uint32_t next_urg    = (f32 + urg_cd)  ? (f32 + urg_cd)  : 1u;
    __atomic_store_n(&s_trim_cooldown_until, next_norm, __ATOMIC_RELAXED);
    __atomic_store_n(&s_trim_urgent_until,   next_urg,  __ATOMIC_RELAXED);
#else
    cmdbuf_trim_overflow_impl(cur_done_seq, cur_frame, OVERFLOW_IDLE_CAP_BYTES, false);
#endif
}

size_t nvn_cmdbuf_reclaim_mem2(size_t target_bytes) {
    if (!overflow_lock_ready()) return 0u;
    static uint32_t s_reclaim_cooldown_until = 0u;
    uint32_t cur_frame = (uint32_t)g_nvn_presents;
    if (target_bytes != 0u) {
        uint32_t until = __atomic_load_n(&s_reclaim_cooldown_until, __ATOMIC_RELAXED);
        if (until != 0u && (int32_t)(cur_frame - until) < 0) {
            return 0u;
        }
    }
    uint32_t target32 = (target_bytes >= (size_t)0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)target_bytes;
    size_t freed = (size_t)cmdbuf_trim_overflow_impl(backend_batch_done_seq(),
                                                     (uint64_t)cur_frame,
                                                     target32, true);
    if (target_bytes != 0u) {
        // Enforce >= 30-frame cooldown (60 frames if <64 KiB freed) so concurrent recording threads
        // inside jq NEVER thrash O(N log N) qsort reclaim across C0/C1/C2!
        uint32_t cd_frames  = (freed < (64u * 1024u)) ? 60u : 30u;
        uint32_t next_until = (cur_frame + cd_frames) ? (cur_frame + cd_frames) : 1u;
        __atomic_store_n(&s_reclaim_cooldown_until, next_until, __ATOMIC_RELAXED);
    } else {
        __atomic_store_n(&s_reclaim_cooldown_until, 0u, __ATOMIC_RELAXED);
    }
    if (freed > 0u) {
        wiiu_mem2_free_cache_invalidate();
#ifdef __WIIU__
        uint32_t next_norm = (cur_frame + 150u) ? (cur_frame + 150u) : 1u;
        __atomic_store_n(&s_trim_cooldown_until, next_norm, __ATOMIC_RELAXED);
#endif
    }
    return freed;
}

// A submitted list owns every segment reached through CALL and JUMP until replay retires.
// Record-time sidecar metadata stored in the CMD_NOP header (inline for <=4 total
// CALL/cross-origin JUMP/FENCE entries, or in the owning (Overflow*, slot) arena for
// larger lists) makes nvn_cmdbuf_on_submit() O(1) per segment/CALL/FENCE instead of
// scanning every draw/bind command in the byte stream.
//
// CMD_NOP header sidecar layout (fits in existing 80-byte CmdRec without changing size):
//   x[0]: start origin (guest chunk VA)
//   x[1]: start slot (0..OVERFLOW_SLOTS-1)
//   x[6]: last_stamp_gen (updated under s_overflow_lock for O(1) DAG/cycle dedup)
//   f[0]: uint32_t rec_draws (memcpy)
//   f[1]: uint32_t meta_tag (memcpy):
//           0                             -> legacy/synthetic list (fallback stream walk)
//           CMD_META_INLINE_MAGIC|counts  -> inline in x[2..5], f[2] (<=4 total entries)
//           CMD_META_EXT_MAGIC            -> slice in owner->meta_*[slot], off/cnt in x[2..4]
//   f[2]: uint32_t jump_slots_packed (2 bits per inline cross-origin jump, up to 4)
//   f[3]: uint32_t last_stamp_depth  (minimum depth already fully stamped for x[6])
#define CMD_META_MAGIC_MASK    0xFFFF0000u
#define CMD_META_INLINE_MAGIC  0xA5C10000u
#define CMD_META_EXT_MAGIC     0xA5C20000u
#define CMD_META_TRAIL_MAGIC   0xA5C30000u
#define CMD_META_TAIL_MAGIC    0xA5C40000u
#define CMD_META_MAX_INLINE    4u
#define CMD_META_MAX_TRAIL     64u
#define CMD_META_MAX_TAIL      256u

#define SUBMIT_WALK_MAX_RECORDS 1000000u
#define SUBMIT_WALK_MAX_DEPTH   8u

typedef struct SubmitWalk {
    uint64_t seq, frame, stamp_gen;
    uint32_t records;
    uint64_t path[SUBMIT_WALK_MAX_DEPTH + 1u];
} SubmitWalk;

static inline Overflow *overflow_find_origin_locked(uint64_t origin) {
    Overflow *o = ovf_ptr_load_acq(&s_overflow_tab[(origin >> 4) & (OVERFLOW_BUCKETS - 1u)]);
    while (o && o->origin != origin) o = ovf_ptr_load_acq(&o->next);
    return o;
}

static inline bool overflow_stamp_slot_lockfree(Overflow *o, uint32_t slot, uint64_t frame, uint64_t seq) {
    if (ovf_u8_load(&o->ever_submitted) == 0u) {
        ovf_u8_store(&o->ever_submitted, 1u);
    }
    uint32_t frame32 = ovf_frame_u32(frame);
    ovf_u32_max_lockfree(&o->last_used_frame, frame32);
    ovf_u32_max_lockfree(&o->slot_last_used_frame[slot], frame32);
    if (!ovf_u64_max_lockfree(&o->slot_busy_seq[slot], seq)) return false;
    return true;
}

static inline void overflow_stamp_slot_locked(Overflow *o, uint32_t slot, const SubmitWalk *w) {
    if (__builtin_expect(overflow_stamp_slot_lockfree(o, slot, w->frame, w->seq), 1)) {
        return;
    }
    // 64-bit wrap fallback (> 2^32 submits on PPC32): drain readers under overflow_lock.
    ovf_writer_begin_locked();
    ovf_u8_store(&o->ever_submitted, 1u);
    uint32_t frame32 = ovf_frame_u32(w->frame);
    if (ovf_u32_load(&o->last_used_frame) < frame32) ovf_u32_store(&o->last_used_frame, frame32);
    if (ovf_u32_load(&o->slot_last_used_frame[slot]) < frame32) ovf_u32_store(&o->slot_last_used_frame[slot], frame32);
    if (ovf_u64_load(&o->slot_busy_seq[slot]) < w->seq) ovf_u64_store(&o->slot_busy_seq[slot], w->seq);
    ovf_writer_end_locked();
}

static Overflow *overflow_header_owner_locked(const CmdHdr *h, uint32_t *slot) {
    if (h->op != CMD_NOP || h->size < (uint32_t)sizeof(CmdRec) || h->hdr_sz < (uint8_t)sizeof(CmdRec)) {
        return NULL;
    }
    const CmdRec *hdr = (const CmdRec *)h;
    if (!hdr->x[0] || hdr->x[1] >= OVERFLOW_SLOTS) return NULL;
    Overflow *o = overflow_find_origin_locked(hdr->x[0]);
    if (o) *slot = (uint32_t)hdr->x[1];
    return o;
}

static bool overflow_segment_bounds_locked(const Overflow *o, uint32_t slot,
                                           const uint8_t *p, size_t bytes,
                                           uintptr_t *out_lo, uintptr_t *out_hi) {
    uintptr_t addr = (uintptr_t)p;
    for (int i = 0; i < o->n[slot]; i++) {
        uintptr_t base = (uintptr_t)ovf_seg_ptr(o, (int)slot, i);
        size_t size = ovf_seg_size(o, (int)slot, i);
        if (addr >= base && bytes <= size && addr - base <= size - bytes) {
            if (out_lo) *out_lo = base;
            if (out_hi) *out_hi = base + size;
            return true;
        }
    }
    return false;
}

// Slow-path helper for legacy/synthetic lists without record-time sidecar metadata.
static Overflow *overflow_segment_owner_locked(const uint8_t *p, uint32_t *slot) {
    for (uint32_t b = 0u; b < OVERFLOW_BUCKETS; b++) {
        for (Overflow *o = s_overflow_tab[b]; o; o = o->next) {
            for (uint32_t sl = 0u; sl < OVERFLOW_SLOTS; sl++) {
                if (overflow_segment_bounds_locked(o, sl, p, sizeof(CmdHdr), NULL, NULL)) {
                    *slot = sl;
                    return o;
                }
            }
        }
    }
    return NULL;
}

static void overflow_stamp_list_locked(uint64_t handle, uint32_t depth, SubmitWalk *w);

// Legacy full-stream fallback for synthetic/unfinalized lists whose CMD_NOP header has tag == 0.
static __attribute__((noinline)) void overflow_stamp_list_slow_locked(
    uint64_t handle, uint32_t depth, SubmitWalk *w) {
    const uint8_t *p = (const uint8_t *)(uintptr_t)handle;
    uint32_t slot = 0u;
    Overflow *owner = overflow_header_owner_locked((const CmdHdr *)p, &slot);
    uintptr_t seg_lo = 0u, seg_hi = 0u;
    uint32_t prev_op = 0xffffffffu;
    if (owner) overflow_segment_bounds_locked(owner, slot, p, sizeof(CmdHdr), &seg_lo, &seg_hi);
    for (;;) {
        if (!p) return;
        if (++w->records > SUBMIT_WALK_MAX_RECORDS) {
            FATAL("nvn: cyclic or oversized submitted command graph");
        }
        uintptr_t addr = (uintptr_t)p;
        if (addr < seg_lo || addr >= seg_hi || seg_hi - addr < sizeof(CmdHdr)) {
            uint64_t prev_origin = owner ? owner->origin : 0ull;
            owner = overflow_segment_owner_locked(p, &slot);
            if (!owner || !overflow_segment_bounds_locked(owner, slot, p, sizeof(CmdHdr), &seg_lo, &seg_hi)) {
                // Never dereference the unknown target merely to print its opcode.
                FATAL("nvn: submitted command segment has no live owner handle=%llx p=%p depth=%u "
                      "prev_origin=%llx prev_op=%u seq=%llu records=%u",
                    (unsigned long long)handle, (const void *)p, depth,
                    (unsigned long long)prev_origin, prev_op,
                    (unsigned long long)w->seq, w->records);
            }
            if (depth > 0u) {
                if (ovf_u8_load(&owner->called_as_sublist) == 0u) {
                    ovf_u8_store(&owner->called_as_sublist, 1u);
                }
                if (ovf_u8_load(&owner->overwritten) == 0u &&
                    ovf_u8_load(&owner->static_baked) == 0u) {
                    ovf_u8_store(&owner->static_baked, 1u);
                }
            }
            overflow_stamp_slot_locked(owner, slot, w);
        } else if (w->records == 1u || p == (const uint8_t *)(uintptr_t)handle) {
            if (depth > 0u) {
                if (ovf_u8_load(&owner->called_as_sublist) == 0u) {
                    ovf_u8_store(&owner->called_as_sublist, 1u);
                }
                if (ovf_u8_load(&owner->overwritten) == 0u &&
                    ovf_u8_load(&owner->static_baked) == 0u) {
                    ovf_u8_store(&owner->static_baked, 1u);
                }
            }
            overflow_stamp_slot_locked(owner, slot, w);
        }
        const CmdHdr *h = (const CmdHdr *)p;
        prev_op = h->op;
        if (h->op == CMD_END) return;
        if (h->op == CMD_JUMP) {
            if (seg_hi - addr < sizeof(CmdRec1)) {
                FATAL("nvn: truncated CMD_JUMP record");
            }
            p = (const uint8_t *)(uintptr_t)((const CmdRec1 *)p)->x[0];
            continue;
        }
        if (h->size < sizeof(CmdHdr) || h->hdr_sz < sizeof(CmdHdr) ||
            h->hdr_sz > h->size || (size_t)h->size > seg_hi - addr) {
            FATAL("nvn: malformed submitted command record (op=%u hdr=%u size=%u)",
                  (unsigned)h->op, (unsigned)h->hdr_sz, (unsigned)h->size);
        }
        if (h->op == CMD_CALL) {
            if (h->hdr_sz < sizeof(CmdRec1)) {
                FATAL("nvn: malformed CALL header");
            }
            const CmdRec1 *rc = (const CmdRec1 *)p;
            uint64_t count = rc->x[0];
            if (count > (h->size - h->hdr_sz) / sizeof(uint64_t)) {
                FATAL("nvn: malformed CALL payload");
            }
            const uint64_t *handles = (const uint64_t *)(p + h->hdr_sz);
            for (uint32_t i = 0u; i < (uint32_t)count; i++) {
                overflow_stamp_list_locked(handles[i], depth + 1u, w);
            }
#ifdef CMD_CALL_UBO_BATCH
        } else if (h->op == CMD_CALL_UBO_BATCH) {
            if (h->size < sizeof(CmdCallUboBatchRec)) {
                FATAL("nvn: malformed CALL_UBO_BATCH record");
            }
            overflow_stamp_list_locked(((const CmdCallUboBatchRec *)p)->handle, depth + 1u, w);
#endif
        } else if (h->op == CMD_FENCE_SYNC) {
            if (h->size < sizeof(CmdRec1)) {
                FATAL("nvn: malformed FENCE_SYNC record");
            }
            nvn_sync_set_batch_seq(((const CmdRec1 *)p)->x[0], w->seq);
        }
        p += h->size;
    }
}

static void overflow_stamp_list_locked(uint64_t handle, uint32_t depth, SubmitWalk *w) {
    if (!handle || depth > SUBMIT_WALK_MAX_DEPTH) return; // same depth bound as replay_list
    for (uint32_t i = 0u; i < depth; i++) if (w->path[i] == handle) return;
    w->path[depth] = handle;

    CmdHdr *ch = (CmdHdr *)(uintptr_t)handle;
    if (__builtin_expect(ch->op == CMD_NOP && ch->size >= (uint32_t)sizeof(CmdRec), 1)) {
        CmdRec *hdr = (CmdRec *)ch;
        uint32_t tag = 0u;
        memcpy(&tag, &hdr->f[1], 4u);
        uint32_t magic = tag & CMD_META_MAGIC_MASK;
        if (__builtin_expect(magic == CMD_META_INLINE_MAGIC ||
                             magic == CMD_META_EXT_MAGIC ||
                             tag == CMD_META_TRAIL_MAGIC ||
                             tag == CMD_META_TAIL_MAGIC, 1)) {
            uint32_t prev_depth = 0u;
            memcpy(&prev_depth, &hdr->f[3], 4u);
            if (hdr->x[6] == w->stamp_gen && prev_depth <= depth) {
                if (depth > 0u && prev_depth == 0u) {
                    uint32_t dslot = 0u;
                    Overflow *downer = overflow_header_owner_locked(ch, &dslot);
                    if (downer && ovf_u8_load(&downer->called_as_sublist) == 0u) {
                        ovf_u8_store(&downer->called_as_sublist, 1u);
                    }
                }
                return; // O(1) DAG/cycle dedup: already stamped for this submit at <= depth
            }
            uint32_t slot = 0u;
            Overflow *owner = overflow_header_owner_locked(ch, &slot);
            if (__builtin_expect(!owner || owner->n[slot] <= 0, 0)) {
                const OvfFreedDiag *fd = ovf_find_freed_diag(hdr->x[0]);
                FATAL("nvn: submitted command segment has no live owner handle=%llx origin=%llx slot=%u seq=%llu "
                      "(owner=%p n=%d cur_slot=%u ovw=%u used=%u freed_r=%u cf=%u lf=%u pool=%llx a0=%llx a1=%llx)",
                    (unsigned long long)handle, (unsigned long long)hdr->x[0], slot,
                    (unsigned long long)w->seq,
                    (const void *)owner, owner ? owner->n[slot] : -1,
                    owner ? (unsigned)owner->slot : 0u,
                    owner ? (unsigned)owner->overwritten : 0u,
                    owner ? (unsigned)ovf_u32_load(&owner->used_bytes) : 0u,
                    fd ? (unsigned)fd->reason : 0u,
                    fd ? (unsigned)fd->cur_frame : 0u,
                    fd ? (unsigned)fd->last_frame : 0u,
                    fd ? (unsigned long long)fd->pool_base : 0ull,
                    fd ? (unsigned long long)fd->arg0 : 0ull,
                    fd ? (unsigned long long)fd->arg1 : 0ull);
            }
            if (depth > 0u) {
                if (ovf_u8_load(&owner->called_as_sublist) == 0u) {
                    ovf_u8_store(&owner->called_as_sublist, 1u);
                }
                if (ovf_u8_load(&owner->overwritten) == 0u &&
                    ovf_u8_load(&owner->static_baked) == 0u) {
                    ovf_u8_store(&owner->static_baked, 1u);
                }
            }
            overflow_stamp_slot_locked(owner, slot, w);
            hdr->x[6] = w->stamp_gen;
            memcpy(&hdr->f[3], &depth, 4u);

            if (__builtin_expect(magic == CMD_META_INLINE_MAGIC, 1)) {
                uint32_t n_calls  = (tag >> 0) & 0xFu;
                uint32_t n_jumps  = (tag >> 4) & 0xFu;
                uint32_t n_fences = (tag >> 8) & 0xFu;
                if (__builtin_expect((n_calls | n_jumps | n_fences) == 0u, 1)) {
                    return; // O(1) leaf display list fast exit (zero command scan!)
                }
                if (n_calls + n_jumps + n_fences > CMD_META_MAX_INLINE) {
                    FATAL("nvn: malformed inline cmdbuf metadata (tag=%08x)", tag);
                }
                if (n_jumps > 0u) {
                    uint32_t jslots = 0u;
                    memcpy(&jslots, &hdr->f[2], 4u);
                    uint32_t jidx = 2u + n_calls;
                    for (uint32_t i = 0u; i < n_jumps; i++) {
                        uint64_t jorig = hdr->x[jidx + i];
                        uint32_t jsl   = (jslots >> (i * 2u)) & 3u;
                        Overflow *jo   = overflow_find_origin_locked(jorig);
                        if (__builtin_expect(!jo || jsl >= OVERFLOW_SLOTS || jo->n[jsl] <= 0, 0)) {
                            FATAL("nvn: submitted cross-origin JUMP has no live owner handle=%llx origin=%llx slot=%u seq=%llu",
                                (unsigned long long)handle, (unsigned long long)jorig, jsl,
                                (unsigned long long)w->seq);
                        }
                        if (depth > 0u && ovf_u8_load(&jo->called_as_sublist) == 0u) {
                            ovf_u8_store(&jo->called_as_sublist, 1u);
                        }
                        overflow_stamp_slot_locked(jo, jsl, w);
                    }
                }
                if (n_fences > 0u) {
                    uint32_t fidx = 2u + n_calls + n_jumps;
                    for (uint32_t i = 0u; i < n_fences; i++) {
                        nvn_sync_set_batch_seq(hdr->x[fidx + i], w->seq);
                    }
                }
                for (uint32_t i = 0u; i < n_calls; i++) {
                    overflow_stamp_list_locked(hdr->x[2u + i], depth + 1u, w);
                }
                return;
            }

            if (tag == CMD_META_TRAIL_MAGIC) {
                uint32_t trail_off = (uint32_t)(hdr->x[2] >> 32);
                uint32_t nc        = (uint32_t)hdr->x[2];
                if (trail_off < (uint32_t)sizeof(CmdRec) || nc == 0u || nc > CMD_META_MAX_TRAIL) {
                    FATAL("nvn: malformed trailing cmdbuf metadata");
                }
                const CmdHdr *th = (const CmdHdr *)((const uint8_t *)hdr + trail_off);
                if (th->op != CMD_NOP || th->hdr_sz != (uint8_t)sizeof(CmdHdr) ||
                    th->size < (uint32_t)sizeof(CmdHdr) + nc * (uint32_t)sizeof(uint64_t)) {
                    FATAL("nvn: malformed trailing cmdbuf NOP record");
                }
                const uint64_t *cr = (const uint64_t *)((const uint8_t *)th + sizeof(CmdHdr));
                for (uint32_t i = 0u; i < nc; i++) {
                    overflow_stamp_list_locked(cr[i], depth + 1u, w);
                }
                return;
            }

            if (tag == CMD_META_TAIL_MAGIC) {
                const CmdHdr *th = (const CmdHdr *)(uintptr_t)hdr->x[2];
                uint32_t nc = (uint32_t)hdr->x[3];
                uint32_t nj = (uint32_t)hdr->x[4];
                uint32_t nf = (uint32_t)hdr->x[5];
                uint32_t total = nc + nj + nf;
                uint32_t need_bytes = (uint32_t)sizeof(CmdHdr) +
                                      nc * (uint32_t)sizeof(uint64_t) +
                                      nj * (uint32_t)sizeof(OvfRef) +
                                      nf * (uint32_t)sizeof(uint64_t);
                if (!th || total == 0u || total > CMD_META_MAX_TAIL ||
                    th->op != CMD_NOP || th->hdr_sz != (uint8_t)sizeof(CmdHdr) ||
                    th->size < need_bytes) {
                    FATAL("nvn: malformed tail cmdbuf metadata");
                }
                const uint8_t  *base = (const uint8_t *)th + sizeof(CmdHdr);
                const uint64_t *cr   = (const uint64_t *)base;
                const OvfRef   *jr   = (const OvfRef *)(base + nc * (uint32_t)sizeof(uint64_t));
                const uint64_t *fr   = (const uint64_t *)(base + nc * (uint32_t)sizeof(uint64_t) +
                                                                 nj * (uint32_t)sizeof(OvfRef));
                for (uint32_t i = 0u; i < nj; i++) {
                    Overflow *jo = overflow_find_origin_locked(jr[i].origin);
                    uint32_t jsl = jr[i].slot;
                    if (__builtin_expect(!jo || jsl >= OVERFLOW_SLOTS || jo->n[jsl] <= 0, 0)) {
                        FATAL("nvn: submitted cross-origin JUMP has no live owner handle=%llx origin=%llx slot=%u seq=%llu",
                            (unsigned long long)handle, (unsigned long long)jr[i].origin, jsl,
                            (unsigned long long)w->seq);
                    }
                    if (depth > 0u && ovf_u8_load(&jo->called_as_sublist) == 0u) {
                        ovf_u8_store(&jo->called_as_sublist, 1u);
                    }
                    overflow_stamp_slot_locked(jo, jsl, w);
                }
                for (uint32_t i = 0u; i < nf; i++) {
                    nvn_sync_set_batch_seq(fr[i], w->seq);
                }
                for (uint32_t i = 0u; i < nc; i++) {
                    overflow_stamp_list_locked(cr[i], depth + 1u, w);
                }
                return;
            }

            // External arena mode (CMD_META_EXT_MAGIC)
            uint32_t calls_off  = (uint32_t)(hdr->x[2] >> 32);
            uint32_t calls_cnt  = (uint32_t)hdr->x[2];
            uint32_t jumps_off  = (uint32_t)(hdr->x[3] >> 32);
            uint32_t jumps_cnt  = (uint32_t)hdr->x[3];
            uint32_t fences_off = (uint32_t)(hdr->x[4] >> 32);
            uint32_t fences_cnt = (uint32_t)hdr->x[4];
            const OvfMeta *meta = (owner->ext) ? owner->ext->meta[slot] : NULL;

            if (jumps_cnt > 0u) {
                if (!meta || jumps_off > meta->jumps_n ||
                    jumps_cnt > meta->jumps_n - jumps_off) {
                    FATAL("nvn: malformed external JUMP metadata");
                }
                const OvfRef *jr = meta->jumps + jumps_off;
                for (uint32_t i = 0u; i < jumps_cnt; i++) {
                    Overflow *jo = overflow_find_origin_locked(jr[i].origin);
                    uint32_t jsl = jr[i].slot;
                    if (__builtin_expect(!jo || jsl >= OVERFLOW_SLOTS || jo->n[jsl] <= 0, 0)) {
                        FATAL("nvn: submitted cross-origin JUMP has no live owner handle=%llx origin=%llx slot=%u seq=%llu",
                            (unsigned long long)handle, (unsigned long long)jr[i].origin, jsl,
                            (unsigned long long)w->seq);
                    }
                    if (depth > 0u && ovf_u8_load(&jo->called_as_sublist) == 0u) {
                        ovf_u8_store(&jo->called_as_sublist, 1u);
                    }
                    overflow_stamp_slot_locked(jo, jsl, w);
                }
            }
            if (fences_cnt > 0u) {
                if (!meta || fences_off > meta->fences_n ||
                    fences_cnt > meta->fences_n - fences_off) {
                    FATAL("nvn: malformed external FENCE metadata");
                }
                const uint64_t *fr = meta->fences + fences_off;
                for (uint32_t i = 0u; i < fences_cnt; i++) {
                    nvn_sync_set_batch_seq(fr[i], w->seq);
                }
            }
            if (calls_cnt > 0u) {
                if (!meta || calls_off > meta->calls_n ||
                    calls_cnt > meta->calls_n - calls_off) {
                    FATAL("nvn: malformed external CALL metadata");
                }
                const uint64_t *cr = meta->calls + calls_off;
                for (uint32_t i = 0u; i < calls_cnt; i++) {
                    overflow_stamp_list_locked(cr[i], depth + 1u, w);
                }
            }
            return;
        }
    }

    overflow_stamp_list_slow_locked(handle, depth, w);
}

#ifndef ACNH_HOT
#define ACNH_HOT
#endif
ACNH_HOT void nvn_cmdbuf_on_submit(const uint64_t *handles, int count, uint64_t batch_seq) {
    if (!handles || count <= 0 || !batch_seq) return;
    uint32_t batch_draws = 0u;
    bool can_lockfree = true;
    for (int i = 0; i < count; i++) {
        if (!handles[i]) continue;
        const CmdHdr *ch = (const CmdHdr *)(uintptr_t)handles[i];
        if (ch->op == CMD_NOP && ch->size >= (uint32_t)sizeof(CmdRec)) {
            const CmdRec *hdr = (const CmdRec *)ch;
            uint32_t d = 0u, tag = 0u;
            memcpy(&d, &hdr->f[0], 4u);
            memcpy(&tag, &hdr->f[1], 4u);
            batch_draws += d;
            uint32_t magic = tag & CMD_META_MAGIC_MASK;
            if (__builtin_expect(ch->hdr_sz < (uint8_t)sizeof(CmdRec) ||
                                 !hdr->x[0] || hdr->x[1] >= OVERFLOW_SLOTS, 0)) {
                can_lockfree = false;
            } else if (magic == CMD_META_INLINE_MAGIC) {
                uint32_t n_calls  = (tag >> 0) & 0xFu;
                uint32_t n_jumps  = (tag >> 4) & 0xFu;
                uint32_t n_fences = (tag >> 8) & 0xFu;
                if (n_jumps != 0u || n_fences != 0u || n_calls > CMD_META_MAX_INLINE) {
                    can_lockfree = false;
                }
            } else if (tag == CMD_META_TRAIL_MAGIC) {
                uint32_t trail_off = (uint32_t)(hdr->x[2] >> 32);
                uint32_t nc        = (uint32_t)hdr->x[2];
                if (trail_off < (uint32_t)sizeof(CmdRec) || nc == 0u || nc > CMD_META_MAX_TRAIL) {
                    can_lockfree = false;
                }
            } else if (tag == CMD_META_TAIL_MAGIC) {
                uint32_t nc = (uint32_t)hdr->x[3];
                uint32_t nj = (uint32_t)hdr->x[4];
                uint32_t nf = (uint32_t)hdr->x[5];
                if (!hdr->x[2] || nf != 0u || (nc + nj) == 0u || (nc + nj) > CMD_META_MAX_TAIL) {
                    can_lockfree = false;
                }
            } else if (tag == CMD_META_EXT_MAGIC) {
                uint32_t jumps_cnt  = (uint32_t)hdr->x[3];
                uint32_t fences_cnt = (uint32_t)hdr->x[4];
                if (jumps_cnt != 0u || fences_cnt != 0u) {
                    can_lockfree = false;
                }
            } else {
                can_lockfree = false;
            }
        } else {
            can_lockfree = false;
        }
    }
    if (batch_draws > 0u) ppc_atomic_add_u32(&g_nvn_frame_draws, batch_draws);
    if (!overflow_lock_ready()) return;

    // C5 + Wave M (M3.7): Lock-free reader fast-path for leaf batches AND depth-1 CMD_CALL
    // batches whose baked sublists already have called_as_sublist == 1u (zero s_overflow_lock!).
    // Falls back cleanly to overflow_lock() on any newly-seen sublist, depth>=2 call, jump,
    // fence, or active writer.
    if (__builtin_expect(can_lockfree, 1)) {
        int rslot = ovf_reader_try_enter_slot();
        if (rslot >= 0) {
            uint64_t cur_frame = overflow_cur_frame_locked();
            uint64_t last_co_orig = 0ull;
            uint32_t last_co_slot = 0xFFFFFFFFu;
            bool ok = true;
            for (int i = 0; i < count; i++) {
                if (!handles[i]) continue;
                const CmdRec *hdr = (const CmdRec *)(uintptr_t)handles[i];
                uint32_t slot = (uint32_t)hdr->x[1];
                Overflow *owner = overflow_find_origin_locked(hdr->x[0]);
                if (__builtin_expect(!owner || ovf_int_load_acq(&owner->n[slot]) <= 0, 0)) {
                    ok = false;
                    break;
                }
                if (__builtin_expect(!overflow_stamp_slot_lockfree(owner, slot, cur_frame, batch_seq), 0)) {
                    ok = false;
                    break;
                }
                uint32_t tag = 0u;
                memcpy(&tag, &hdr->f[1], 4u);
                if (tag == CMD_META_INLINE_MAGIC) {
                    continue; // Leaf DL (0 calls/jumps/fences)
                }
                const uint64_t *cr = NULL;
                uint32_t nc = 0u;
                if ((tag & CMD_META_MAGIC_MASK) == CMD_META_INLINE_MAGIC) {
                    nc = tag & 0xFu;
                    cr = &hdr->x[2];
                } else if (tag == CMD_META_TRAIL_MAGIC) {
                    uint32_t trail_off = (uint32_t)(hdr->x[2] >> 32);
                    nc = (uint32_t)hdr->x[2];
                    const CmdHdr *th = (const CmdHdr *)((const uint8_t *)hdr + trail_off);
                    if (__builtin_expect(th->op != CMD_NOP ||
                                         th->hdr_sz != (uint8_t)sizeof(CmdHdr) ||
                                         th->size < (uint32_t)sizeof(CmdHdr) + nc * (uint32_t)sizeof(uint64_t), 0)) {
                        ok = false;
                        break;
                    }
                    cr = (const uint64_t *)((const uint8_t *)th + sizeof(CmdHdr));
                } else if (tag == CMD_META_TAIL_MAGIC) {
                    const CmdHdr *th = (const CmdHdr *)(uintptr_t)hdr->x[2];
                    nc = (uint32_t)hdr->x[3];
                    uint32_t nj = (uint32_t)hdr->x[4];
                    uint32_t need_bytes = (uint32_t)sizeof(CmdHdr) +
                                          nc * (uint32_t)sizeof(uint64_t) +
                                          nj * (uint32_t)sizeof(OvfRef);
                    if (__builtin_expect(!th || th->op != CMD_NOP ||
                                         th->hdr_sz != (uint8_t)sizeof(CmdHdr) ||
                                         th->size < need_bytes, 0)) {
                        ok = false;
                        break;
                    }
                    const uint8_t *base = (const uint8_t *)th + sizeof(CmdHdr);
                    cr = (const uint64_t *)base;
                    if (nj > 0u) {
                        const OvfRef *jr = (const OvfRef *)(base + nc * (uint32_t)sizeof(uint64_t));
                        for (uint32_t ji = 0u; ji < nj; ji++) {
                            uint32_t jsl = jr[ji].slot;
                            Overflow *jo = (jsl < OVERFLOW_SLOTS) ? overflow_find_origin_locked(jr[ji].origin) : NULL;
                            if (__builtin_expect(!jo || ovf_int_load_acq(&jo->n[jsl]) <= 0 ||
                                                 !overflow_stamp_slot_lockfree(jo, jsl, cur_frame, batch_seq), 0)) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) break;
                    }
                } else {
                    uint32_t c_off = (uint32_t)(hdr->x[2] >> 32);
                    nc = (uint32_t)hdr->x[2];
                    const OvfExt *ext = ovf_ext_load_acq(&owner->ext);
                    const OvfMeta *meta = ext ? ovf_meta_load_acq(&ext->meta[slot]) : NULL;
                    if (__builtin_expect(!meta || c_off > ovf_u32_load(&meta->calls_n) ||
                                         nc > ovf_u32_load(&meta->calls_n) - c_off, 0)) {
                        ok = false;
                        break;
                    }
                    cr = meta->calls + c_off;
                }
                for (uint32_t ci = 0u; ci < nc; ci++) {
                    uint64_t ch_h = cr[ci];
                    if (!ch_h) continue;
                    const CmdHdr *sh = (const CmdHdr *)(uintptr_t)ch_h;
                    if (__builtin_expect(sh->op != CMD_NOP ||
                                         sh->size < (uint32_t)sizeof(CmdRec) ||
                                         sh->hdr_sz < (uint8_t)sizeof(CmdRec), 0)) {
                        ok = false;
                        break;
                    }
                    const CmdRec *shdr = (const CmdRec *)sh;
                    uint32_t stag = 0u;
                    memcpy(&stag, &shdr->f[1], 4u);
                    // Depth-1 leaf check: called sublist must itself have 0 nested calls/jumps/fences
                    if (__builtin_expect(stag != CMD_META_INLINE_MAGIC ||
                                         !shdr->x[0] || shdr->x[1] >= OVERFLOW_SLOTS, 0)) {
                        ok = false;
                        break;
                    }
                    uint64_t co_orig = shdr->x[0];
                    uint32_t csl     = (uint32_t)shdr->x[1];
                    if (co_orig == last_co_orig && csl == last_co_slot) {
                        continue; // Already stamped in this batch!
                    }
                    Overflow *co = overflow_find_origin_locked(co_orig);
                    if (__builtin_expect(!co || ovf_int_load_acq(&co->n[csl]) <= 0 ||
                                         ovf_u8_load(&co->called_as_sublist) == 0u, 0)) {
                        ok = false;
                        break;
                    }
                    if (__builtin_expect(!overflow_stamp_slot_lockfree(co, csl, cur_frame, batch_seq), 0)) {
                        ok = false;
                        break;
                    }
                    last_co_orig = co_orig;
                    last_co_slot = csl;
                }
                if (!ok) break;
            }
            ovf_reader_exit_slot(rslot);
            if (__builtin_expect(ok, 1)) return;
        }
    }

    overflow_lock();
    uint64_t stamp_gen = ++s_submit_stamp_gen;
    SubmitWalk walk = {
        .seq       = batch_seq,
        .frame     = overflow_cur_frame_locked(),
        .stamp_gen = stamp_gen,
        .records   = 0u,
    };
    for (int i = 0; i < count; i++) overflow_stamp_list_locked(handles[i], 0u, &walk);
    overflow_unlock();
}

// ================================================================== record-time sidecar helpers
static __attribute__((noinline)) void rec_note_call_slow(NvnCmdBufEx *cbx, uint64_t h) {
    uint32_t n = cbx->rec_calls_n;
    if (!cbx->rec_calls_ext) {
        uint32_t ncap = 64u;
        uint64_t *p = (uint64_t *)malloc((size_t)ncap * sizeof(uint64_t));
        if (!p) { cbx->rec_meta_oom = 1u; return; }
        if (n > 0u) memcpy(p, cbx->rec_calls_inline, (size_t)n * sizeof(uint64_t));
        cbx->rec_calls_ext = p;
        cbx->rec_calls_cap = ncap;
    }
    if (n > 0u && cbx->rec_calls_ext[n - 1u] == h) return;
    if (n == cbx->rec_calls_cap) {
        uint32_t ncap = cbx->rec_calls_cap * 2u;
        uint64_t *p = (uint64_t *)realloc(cbx->rec_calls_ext, (size_t)ncap * sizeof(uint64_t));
        if (!p) { cbx->rec_meta_oom = 1u; return; }
        cbx->rec_calls_ext = p;
        cbx->rec_calls_cap = ncap;
    }
    cbx->rec_calls_ext[n] = h;
    cbx->rec_calls_n = n + 1u;
}

static inline void rec_note_call(NvnCmdBufEx * __restrict cbx, uint64_t h) {
    if (__builtin_expect(!h || !cbx->base.recording, 0)) return;
    uint32_t n = cbx->rec_calls_n;
    if (__builtin_expect(cbx->rec_calls_ext == NULL && n < CBX_INLINE_CALLS, 1)) {
        if (n > 0u && cbx->rec_calls_inline[n - 1u] == h) return;
        cbx->rec_calls_inline[n] = h;
        cbx->rec_calls_n = n + 1u;
        return;
    }
    rec_note_call_slow(cbx, h);
}

static __attribute__((noinline)) void rec_note_jump(NvnCmdBufEx *cbx, uint64_t origin, uint32_t slot) {
    if (!origin || slot >= OVERFLOW_SLOTS) return;
    uint32_t n = cbx->rec_jumps_n;
    OvfRef *arr = cbx->rec_jumps_ext ? cbx->rec_jumps_ext : cbx->rec_jumps_inline;
    for (uint32_t i = 0u; i < n; i++) {
        if (arr[i].origin == origin && arr[i].slot == slot) return;
    }
    if (!cbx->rec_jumps_ext && n < CBX_INLINE_JUMPS) {
        cbx->rec_jumps_inline[n].origin = origin;
        cbx->rec_jumps_inline[n].slot   = slot;
        cbx->rec_jumps_n = n + 1u;
        return;
    }
    if (!cbx->rec_jumps_ext) {
        uint32_t ncap = CBX_INLINE_JUMPS * 2u;
        OvfRef *p = (OvfRef *)malloc((size_t)ncap * sizeof(OvfRef));
        if (!p) { cbx->rec_meta_oom = 1u; return; }
        if (n > 0u) memcpy(p, cbx->rec_jumps_inline, (size_t)n * sizeof(OvfRef));
        cbx->rec_jumps_ext = p;
        cbx->rec_jumps_cap = ncap;
    } else if (n == cbx->rec_jumps_cap) {
        uint32_t ncap = cbx->rec_jumps_cap * 2u;
        OvfRef *p = (OvfRef *)realloc(cbx->rec_jumps_ext, (size_t)ncap * sizeof(OvfRef));
        if (!p) { cbx->rec_meta_oom = 1u; return; }
        cbx->rec_jumps_ext = p;
        cbx->rec_jumps_cap = ncap;
    }
    cbx->rec_jumps_ext[n].origin = origin;
    cbx->rec_jumps_ext[n].slot   = slot;
    cbx->rec_jumps_n = n + 1u;
}

static __attribute__((noinline)) void rec_note_fence(NvnCmdBufEx *cbx, uint64_t guest_sync) {
    if (!guest_sync || !cbx->base.recording) return;
    uint32_t n = cbx->rec_fences_n;
    uint64_t *arr = cbx->rec_fences_ext ? cbx->rec_fences_ext : cbx->rec_fences_inline;
    for (uint32_t i = 0u; i < n; i++) {
        if (arr[i] == guest_sync) return;
    }
    if (!cbx->rec_fences_ext && n < CBX_INLINE_FENCES) {
        cbx->rec_fences_inline[n] = guest_sync;
        cbx->rec_fences_n = n + 1u;
        return;
    }
    if (!cbx->rec_fences_ext) {
        uint32_t ncap = CBX_INLINE_FENCES * 2u;
        uint64_t *p = (uint64_t *)malloc((size_t)ncap * sizeof(uint64_t));
        if (!p) { cbx->rec_meta_oom = 1u; return; }
        if (n > 0u) memcpy(p, cbx->rec_fences_inline, (size_t)n * sizeof(uint64_t));
        cbx->rec_fences_ext = p;
        cbx->rec_fences_cap = ncap;
    } else if (n == cbx->rec_fences_cap) {
        uint32_t ncap = cbx->rec_fences_cap * 2u;
        uint64_t *p = (uint64_t *)realloc(cbx->rec_fences_ext, (size_t)ncap * sizeof(uint64_t));
        if (!p) { cbx->rec_meta_oom = 1u; return; }
        cbx->rec_fences_ext = p;
        cbx->rec_fences_cap = ncap;
    }
    cbx->rec_fences_ext[n] = guest_sync;
    cbx->rec_fences_n = n + 1u;
}

static __attribute__((noinline)) void overflow_seg(
    NvnCmdBuf *cb, int idx, uint32_t min_bytes) {
    NvnCmdBufEx *cbx    = (NvnCmdBufEx *)cb;
    uint64_t origin     = cb->chunk;
    uint64_t chunk_size = cb->chunk_size;
    bool did_reclaim    = false;

    // Wave Q9 (Cut Q9-1A): 100% lock-free steady-state fast path for BOTH idx == 0 (including
    // ext != NULL!) AND idx >= 1 multi-segment continuation on the already-pinned slot.
    // Reuses ovf_reader_try_enter()/ovf_reader_exit() + per-core direct-mapped cache
    // s_ovf_core_cache[core][64] validated against s_overflow_gen. Falls back to
    // s_overflow_lock only on first alloc, grow, slot rotation, busy wait, cross-origin jump, or writer active.
    if (__builtin_expect(idx == 0 && overflow_lock_ready() &&
                         cbx->pool_pin != NULL &&
                         (!cb->recording || cb->start == NULL) &&
                         (cbx->active_origin == 0ull || cbx->active_origin == origin || cbx->prev_vused == 0u), 1)) {
        int rslot = ovf_reader_try_enter_slot();
        if (__builtin_expect(rslot >= 0, 1)) {
#ifdef __WIIU__
            uint32_t core = (uint32_t)rslot;
#else
            uint32_t core = (uint32_t)wiiu_current_core();
            if (core >= CBX_POOL_CORES) core = 0u;
#endif
            uint32_t cidx = ovf_core_cache_slot(origin);
            uint32_t gen  = ovf_u32_load(&s_overflow_gen);
            Overflow *o   = (cb->cached_ov && cb->cached_ov_gen == gen &&
                             ((Overflow *)cb->cached_ov)->origin == origin)
                          ? (Overflow *)cb->cached_ov : NULL;
            if (!o) {
                Overflow *co = ovf_ptr_load_acq(&s_ovf_core_cache[core][cidx]);
                if (co && co->origin == origin) {
                    o = co;
                } else {
                    o = overflow_find_origin_locked(origin);
                    if (o) ovf_ptr_store_rel(&s_ovf_core_cache[core][cidx], o);
                }
            }
            if (__builtin_expect(o != NULL, 1)) {
                uint32_t chunk_sz32 = (chunk_size > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)chunk_size;
                uint32_t prev_sl    = (uint32_t)ovf_u8_load(&o->slot);
                if (__builtin_expect(prev_sl < OVERFLOW_SLOTS &&
                                     ovf_u8_load(&o->overwritten) == 0u &&
                                     ovf_u8_load(&o->static_baked) == 0u &&
                                     ovf_u64_load(&o->pool_base) == cb->pool_base &&
                                     ovf_u32_load(&o->chunk_size) == chunk_sz32, 1)) {
                    // Wave Q10 (Cut Q10-1B): Probe ALL 3 ring slots lock-free (prev_sl first to
                    // avoid ping-pong when already retired, then (prev_sl+1)%3 and (prev_sl+2)%3
                    // whenever prev_sl is still in-flight on Core 0 GX2 replay!). Only falls back
                    // to s_overflow_lock if all 3 slots are unallocated, too small, or in-flight.
                    uint64_t cur_sub     = backend_batch_submit_seq();
                    uint64_t cur_done    = backend_batch_done_seq();
                    uint32_t picked      = OVERFLOW_SLOTS;
                    uint8_t *seg         = NULL;
                    uint32_t seg_size    = 0u;
                    uint64_t picked_wseq = 0ull;
                    for (uint32_t k = 0u; k < OVERFLOW_SLOTS; k++) {
                        uint32_t cand = prev_sl + k;
                        if (cand >= OVERFLOW_SLOTS) cand -= OVERFLOW_SLOTS;
                        if (ovf_int_load_acq(&o->n[cand]) <= 0) continue;
                        uint8_t *c_seg = o->seg0[cand];
                        uint32_t c_sz  = ovf_u32_load(&o->sz0[cand]);
                        if (c_seg == NULL || c_sz < min_bytes) continue;
                        uint64_t wseq = ovf_u64_load(&o->slot_busy_seq[cand]);
                        if (wseq <= cur_done) {
                            picked      = cand;
                            seg         = c_seg;
                            seg_size    = c_sz;
                            picked_wseq = wseq;
                            break;
                        }
                    }
                    if (__builtin_expect(picked < OVERFLOW_SLOTS, 1)) {
                        // Match slow-path conservative floor on prev_sl when rotating away from it.
                        bool floor_ok = true;
                        if (picked != prev_sl && ovf_int_load_acq(&o->n[prev_sl]) > 0 &&
                            ovf_u64_load(&o->slot_busy_seq[prev_sl]) < cur_sub + 1ull) {
                            floor_ok = ovf_u64_max_lockfree(&o->slot_busy_seq[prev_sl], cur_sub + 1ull);
                        }
                        if (__builtin_expect(floor_ok, 1)) {
                            uint32_t cur_frame32 = ovf_frame_u32(overflow_cur_frame_locked());
                            if (cbx->active_origin == origin && cbx->prev_vused > 0u) {
                                cbx->prev_vused = 0u;
                            }
                            if (picked != prev_sl) {
                                ovf_u8_store(&o->slot, (uint8_t)picked);
                            }
                            ovf_u32_max_lockfree(&o->last_used_frame, cur_frame32);
                            ovf_u32_max_lockfree(&o->slot_last_used_frame[picked], cur_frame32);
                            if (ovf_u32_load(&o->used_bytes) != 0u) {
                                ovf_u32_store(&o->used_bytes, 0u);
                            }
                            ovf_u64_store(&o->alloc_seq, ovf_next_alloc_seq());
                            if (picked_wseq != 0ull) {
                                ovf_u64_store(&o->slot_busy_seq[picked], 0ull);
                            }
                            OvfExt *ext = ovf_ext_load_acq(&o->ext);
                            if (ext) {
                                ovf_u16_store(&ext->used_segs[picked], 1u);
                                OvfMeta *meta = ovf_meta_load_acq(&ext->meta[picked]);
                                if (meta) {
                                    ovf_u32_store(&meta->calls_n, 0u);
                                    ovf_u32_store(&meta->jumps_n, 0u);
                                    ovf_u32_store(&meta->fences_n, 0u);
                                }
                            }
                            cb->cached_ov         = o;
                            cb->cached_ov_gen     = gen;
                            cb->overflow_slot     = (int)picked;
                            cb->mem               = seg;
                            cb->size              = seg_size;
                            cb->used              = 0u;
                            cbx->tail_jump_rec    = NULL;
                            cbx->tail_jump_origin = 0ull;
                            ovf_int_store_rel(&cbx->pool_pin->active_slot, (int)picked);
                            ovf_pin_store_rel_u64(&cbx->pool_pin->active_origin, origin);
                            cbx->active_origin         = origin;
                            cbx->active_synced_vused   = 0u;
                            cbx->active_ever_submitted = ovf_u8_load(&o->ever_submitted);
                            ovf_reader_exit_slot(rslot);
                            return;
                        }
                    }
                }
            }
            ovf_reader_exit_slot(rslot);
        }
    } else if (__builtin_expect(idx > 0 && overflow_lock_ready() &&
                                cbx->pool_pin != NULL &&
                                cb->recording && cb->start != NULL && cb->mem != NULL &&
                                cbx->active_origin == origin && cbx->start_origin == origin &&
                                cb->overflow_slot >= 0 && cb->overflow_slot < OVERFLOW_SLOTS &&
                                (uint32_t)cb->overflow_slot == cbx->start_slot, 1)) {
        int rslot = ovf_reader_try_enter_slot();
        if (__builtin_expect(rslot >= 0, 1)) {
            uint32_t gen = ovf_u32_load(&s_overflow_gen);
            Overflow *o  = (cb->cached_ov && cb->cached_ov_gen == gen &&
                            ((Overflow *)cb->cached_ov)->origin == origin)
                         ? (Overflow *)cb->cached_ov : NULL;
            if (__builtin_expect(o != NULL, 1)) {
                uint32_t sl   = (uint32_t)cb->overflow_slot;
                int      n_sl = ovf_int_load_acq(&o->n[sl]);
                OvfExt  *ext  = ovf_ext_load_acq(&o->ext);
                if (__builtin_expect(idx < n_sl && ext != NULL, 1)) {
                    uint32_t eidx = (uint32_t)(idx - 1);
                    if (__builtin_expect(eidx < (uint32_t)ovf_u16_load(&ext->cap[sl]) &&
                                         ext->segs[sl] != NULL && ext->sizes[sl] != NULL, 1)) {
                        uint8_t *seg      = ext->segs[sl][eidx];
                        uint32_t seg_size = ovf_u32_load(&ext->sizes[sl][eidx]);
                        if (__builtin_expect(seg != NULL && seg_size >= min_bytes, 1)) {
                            uint32_t cur_frame32 = ovf_frame_u32(overflow_cur_frame_locked());
                            ovf_u32_max_lockfree(&o->last_used_frame, cur_frame32);
                            ovf_u32_max_lockfree(&o->slot_last_used_frame[sl], cur_frame32);
                            if ((uint32_t)(idx + 1) > (uint32_t)ovf_u16_load(&ext->used_segs[sl])) {
                                ovf_u16_store(&ext->used_segs[sl], (uint16_t)(idx + 1));
                            }
                            CmdRec1 *jmp = raw_jump_rec(cb->mem + cb->used, (uint64_t)(uintptr_t)seg);
                            cbx->tail_jump_rec         = jmp;
                            cbx->tail_jump_origin      = origin;
                            cbx->tail_jump_slot        = sl;
                            cb->mem                    = seg;
                            cb->size                   = seg_size;
                            cb->used                   = 0u;
                            cbx->active_synced_vused   = ovf_u32_load(&o->used_bytes);
                            cbx->active_ever_submitted = ovf_u8_load(&o->ever_submitted);
                            ovf_reader_exit_slot(rslot);
                            return;
                        }
                    }
                }
            }
            ovf_reader_exit_slot(rslot);
        }
    }

    // Slow path under s_overflow_lock (first alloc, grow, slot rotation, busy wait, ext!=NULL,
    // mid-recording continuation, or writer active).
retry_ov:
    overflow_lock();
    uint64_t cur_frame = overflow_cur_frame_locked();
    uint64_t prev_orig = cbx->active_origin;
    int      prev_active_slot = cb->overflow_slot;
    if (prev_orig != 0ull && prev_orig != origin && cbx->prev_vused > 0u) {
        Overflow *po = s_overflow_tab[(prev_orig >> 4) & (OVERFLOW_BUCKETS - 1u)];
        while (po && po->origin != prev_orig) po = po->next;
        if (po && cbx->prev_vused > 0u) {
            ovf_u32_max_lockfree(&po->used_bytes, cbx->prev_vused);
        }
        cbx->prev_vused = 0u;
    }
    Overflow *o = (cb->cached_ov && cb->cached_ov_gen == s_overflow_gen &&
                   ((Overflow *)cb->cached_ov)->origin == origin)
                ? (Overflow *)cb->cached_ov : NULL;
    if (!o) {
        Overflow **b = &s_overflow_tab[(origin >> 4) & (OVERFLOW_BUCKETS - 1u)];
        o = *b;
        while (o && o->origin != origin) o = o->next;
        if (!o) {
            // Wave W.8.2: Keep tiny 144B Overflow metadata out of mem2_cmdbuf so the
            // dedicated segment arena stays 100% pure segments with zero checkerboard fragmentation!
            o = (Overflow *)calloc(1u, sizeof *o);
            if (!o && !did_reclaim) {
                extern void fs_wiiu_reclaim_cache(void);
                did_reclaim = true;
                overflow_unlock();
                fs_wiiu_reclaim_cache();
                nvn_cmdbuf_reclaim_mem2(512u * 1024u);
#ifdef __WIIU__
                {
                    extern bool gx2_tex_reclaim_mem2_for_alloc(size_t need);
                    gx2_tex_reclaim_mem2_for_alloc(sizeof *o);
                }
#endif
                goto retry_ov;
            }
            if (!o) {
                overflow_unlock();
                FATAL("nvn: OOM allocating Overflow struct (min=%u)", min_bytes);
            }
            o->origin    = origin;
            o->pool_base = cb->pool_base;
            o->next      = *b;
            ovf_ptr_store_rel(b, o);
            ovf_atomic_store_rel_u32(&s_overflow_count, ovf_atomic_load_seqcst_u32(&s_overflow_count) + 1u);
        }
        cb->cached_ov     = o;
        cb->cached_ov_gen = s_overflow_gen;
    }
    {
        uint32_t core = (uint32_t)wiiu_current_core();
        if (core >= CBX_POOL_CORES) core = 0u;
        ovf_ptr_store_rel(&s_ovf_core_cache[core][ovf_core_cache_slot(origin)], o);
    }
    uint32_t cur_frame32     = ovf_frame_u32(cur_frame);
    ovf_u32_max_lockfree(&o->last_used_frame, cur_frame32);
    if (idx == 0) {
        if (prev_orig == origin && cbx->prev_vused > 0u) {
            cbx->prev_vused = 0u;
        }
        // Reset used_bytes on every fresh recording at this origin so a stale larger high-water
        // mark from an earlier ring wrap cannot falsely overlap an adjacent smaller command list!
        ovf_u64_store(&o->pool_base, cb->pool_base);
        ovf_u32_store(&o->used_bytes, 0u);
        ovf_u64_store(&o->alloc_seq, ovf_next_alloc_seq());
        ovf_u32_store(&o->chunk_size, (chunk_size > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)chunk_size);
        ovf_u8_store(&o->overwritten, 0u);
        o->overwritten_seq = 0ull;
        ovf_u8_store(&o->static_baked, 0u);
        cbx->active_synced_vused = 0u;
        uint32_t prev_sl  = (uint32_t)ovf_u8_load(&o->slot);
        uint64_t cur_sub  = backend_batch_submit_seq();
        uint64_t cur_done = backend_batch_done_seq();
        // Prefer prev_sl FIRST (step = 0) when already retired so steady-state nodes reuse a
        // single slot instead of ping-ponging across all 3 slots and refreshing every slot's
        // last_used_frame; then check other already-allocated retired slots, then empty slots,
        // before ever waiting on an in-flight slot.
        uint32_t next_sl  = prev_sl;
        uint64_t eff_wait = 0ull;
        bool     found    = false;
        bool     has_wait = false;
        for (int pass = 0; pass < 2 && !found; pass++) {
            for (uint32_t step = 0u; step < OVERFLOW_SLOTS; step++) {
                uint32_t cand = (prev_sl + step) % OVERFLOW_SLOTS;
                if (cb->recording && cb->start != NULL &&
                    ((origin == cbx->start_origin && cand == cbx->start_slot) ||
                     (origin == prev_orig && prev_active_slot >= 0 && cand == (uint32_t)prev_active_slot))) {
                    continue;
                }
                if (pass == 0 && o->n[cand] == 0) continue;
                uint64_t wseq = ovf_u64_load(&o->slot_busy_seq[cand]);
                uint64_t ew   = (wseq > cur_sub) ? cur_sub : wseq;
                if (ew <= cur_done) {
                    next_sl  = cand;
                    eff_wait = 0ull;
                    found    = true;
                    break;
                }
                if (pass == 1 && (!has_wait || ew < eff_wait)) {
                    next_sl  = cand;
                    eff_wait = ew;
                    has_wait = true;
                }
            }
        }
        if (!found && has_wait && eff_wait > cur_done) {
            overflow_unlock();
            backend_wait_batch_seq(eff_wait);
            goto retry_ov;
        }
        // Conservative floor when rotating away from prev_sl until nvn_cmdbuf_on_submit()
        // stamps the exact submitted batch_seq (skip when reusing prev_sl directly).
        if (next_sl != prev_sl && o->n[prev_sl] > 0 && ovf_u64_load(&o->slot_busy_seq[prev_sl]) < cur_sub + 1ull) {
            if (!ovf_u64_max_lockfree(&o->slot_busy_seq[prev_sl], cur_sub + 1ull)) {
                ovf_writer_begin_locked();
                if (ovf_u64_load(&o->slot_busy_seq[prev_sl]) < cur_sub + 1ull) {
                    ovf_u64_store(&o->slot_busy_seq[prev_sl], cur_sub + 1ull);
                }
                ovf_writer_end_locked();
            }
        }
        ovf_u8_store(&o->slot, (uint8_t)next_sl);
        ovf_u64_store(&o->slot_busy_seq[next_sl], 0ull);
        ovf_u32_max_lockfree(&o->slot_last_used_frame[next_sl], cur_frame32);
        if (o->ext) {
            ovf_u16_store(&o->ext->used_segs[next_sl], 1u);
            OvfMeta *meta = ovf_meta_load_acq(&o->ext->meta[next_sl]);
            if (meta) {
                ovf_u32_store(&meta->calls_n, 0u);
                ovf_u32_store(&meta->jumps_n, 0u);
                ovf_u32_store(&meta->fences_n, 0u);
            }
        }
        cb->overflow_slot = (int)next_sl;
    }
    int sl = cb->overflow_slot;
    if (sl < 0 || sl >= OVERFLOW_SLOTS) sl = 0;
    ovf_u32_max_lockfree(&o->slot_last_used_frame[sl], cur_frame32);
    if (o->ext && (uint32_t)(idx + 1) > (uint32_t)ovf_u16_load(&o->ext->used_segs[sl])) {
        ovf_u16_store(&o->ext->used_segs[sl], (uint16_t)(idx + 1));
    }

    if (idx < o->n[sl] && ovf_seg_size(o, sl, idx) < min_bytes) {
        uint64_t cur_sub  = backend_batch_submit_seq();
        uint64_t wait_seq = ovf_u64_load(&o->slot_busy_seq[sl]);
        uint64_t eff_wait = (wait_seq > cur_sub) ? cur_sub : wait_seq;
        if (eff_wait > backend_batch_done_seq()) {
            overflow_unlock();
            backend_wait_batch_seq(eff_wait);
            goto retry_ov;
        }
        uint32_t old_sz = ovf_seg_size(o, sl, idx);
        uint8_t *old_ptr = ovf_seg_ptr(o, sl, idx);
        ovf_writer_begin_locked();
        ovf_seg_set(o, sl, idx, NULL, 0u);
        s_overflow_total_bytes = (s_overflow_total_bytes >= old_sz) ? (s_overflow_total_bytes - old_sz) : 0u;
        ovf_writer_end_locked();
        overflow_free_seg_ptr(old_ptr);
        uint8_t *nb = (uint8_t *)wiiu_mem2_cmdbuf_alloc(min_bytes, 16u);
        if (!nb && wiiu_mem2_cmdbuf_total_bytes() > 0u && !did_reclaim) {
            did_reclaim = true;
            overflow_unlock();
            // Use non-zero target (512 KiB) so s_reclaim_cooldown_until rate-limits to <=1x/frame
            // (and 30-frame backoff on empty reclaim), preventing +130 ms/f jq reclaim storms!
            nvn_cmdbuf_reclaim_mem2(512u * 1024u);
            goto retry_ov;
        }
        if (!nb) {
#ifdef __WIIU__
            nb = (uint8_t *)wiiu_mem2_alloc(min_bytes, 16u);
#else
            nb = (uint8_t *)malloc(min_bytes);
#endif
        }
        if (!nb && !did_reclaim) {
            extern void fs_wiiu_reclaim_cache(void);
            did_reclaim = true;
            overflow_unlock();
            fs_wiiu_reclaim_cache();
            nvn_cmdbuf_reclaim_mem2(512u * 1024u);
#ifdef __WIIU__
            {
                extern bool gx2_tex_reclaim_mem2_for_alloc(size_t need);
                gx2_tex_reclaim_mem2_for_alloc((size_t)min_bytes);
            }
#endif
            goto retry_ov;
        }
        if (!nb) {
#ifdef __WIIU__
            nb = (uint8_t *)wiiu_mem2_alloc(min_bytes, 16u);
#else
            nb = (uint8_t *)malloc(min_bytes);
#endif
        }
        ovf_writer_begin_locked();
        ovf_seg_set(o, sl, idx, nb, nb ? min_bytes : 0u);
        if (nb) {
            s_overflow_total_bytes += min_bytes;
        }
        ovf_writer_end_locked();
    }
    while (o->n[sl] <= idx) {
        int cur_n = o->n[sl];
        if (cur_n >= 1) {
            if (!o->ext) {
                OvfExt *ne = (OvfExt *)calloc(1u, sizeof *ne);
                if (!ne) {
                    if (!did_reclaim) {
                        extern void fs_wiiu_reclaim_cache(void);
                        did_reclaim = true;
                        overflow_unlock();
                        fs_wiiu_reclaim_cache();
                        nvn_cmdbuf_reclaim_mem2(512u * 1024u);
#ifdef __WIIU__
                        {
                            extern bool gx2_tex_reclaim_mem2_for_alloc(size_t need);
                            gx2_tex_reclaim_mem2_for_alloc(sizeof *ne);
                        }
#endif
                        goto retry_ov;
                    }
                    overflow_unlock();
                    FATAL("nvn: OOM allocating OvfExt (min=%u)", min_bytes);
                }
                ovf_ext_store_rel(&o->ext, ne);
            }
            if (ovf_u16_load(&o->ext->used_segs[sl]) == 0u) {
                ovf_u16_store(&o->ext->used_segs[sl], (uint16_t)cur_n);
            }
            int ext_idx = cur_n - 1;
            int old_cap = (int)ovf_u16_load(&o->ext->cap[sl]);
            if (ext_idx >= old_cap) {
                int new_cap = old_cap ? old_cap * 2 : 2;
                size_t segs_bytes  = sizeof(*o->ext->segs[sl])  * (size_t)new_cap;
                size_t sizes_bytes = sizeof(*o->ext->sizes[sl]) * (size_t)new_cap;
                uint8_t  **new_segs  = (uint8_t  **)malloc(segs_bytes);
                uint32_t  *new_sizes = new_segs ? (uint32_t *)malloc(sizes_bytes) : NULL;
                if (!new_segs || !new_sizes) {
                    free(new_segs);
                    free(new_sizes);
                    if (!did_reclaim) {
                        extern void fs_wiiu_reclaim_cache(void);
                        did_reclaim = true;
                        overflow_unlock();
                        fs_wiiu_reclaim_cache();
                        nvn_cmdbuf_reclaim_mem2(512u * 1024u);
#ifdef __WIIU__
                        {
                            extern bool gx2_tex_reclaim_mem2_for_alloc(size_t need);
                            gx2_tex_reclaim_mem2_for_alloc(segs_bytes + sizes_bytes);
                        }
#endif
                        goto retry_ov;
                    }
                    overflow_unlock();
                    FATAL("nvn: OOM growing overflow_seg table (cap=%d min=%u)", new_cap, min_bytes);
                }
                if (old_cap > 0) {
                    if (o->ext->segs[sl]) {
                        memcpy(new_segs, o->ext->segs[sl], sizeof(*new_segs) * (size_t)old_cap);
                    }
                    if (o->ext->sizes[sl]) {
                        memcpy(new_sizes, o->ext->sizes[sl], sizeof(*new_sizes) * (size_t)old_cap);
                    }
                }
                uint8_t  **old_segs  = o->ext->segs[sl];
                uint32_t  *old_sizes = o->ext->sizes[sl];
                ovf_writer_begin_locked();
                o->ext->segs[sl]  = new_segs;
                o->ext->sizes[sl] = new_sizes;
                ovf_u16_store(&o->ext->cap[sl], (uint16_t)new_cap);
                ovf_writer_end_locked();
                free(old_segs);
                free(old_sizes);
            }
        }
        uint64_t sz;
        if (cur_n == 0) {
            // Tight 128B-granularity seg0 sizing for static baked small DLs (<= 512 B cap),
            // while dynamic ring pools (chunk_size >= 64 KiB) start at up to 1024 B
            // (keeping cmdbuf overflow peak cleanly under the 6.5 MiB retail MEM2 invariant).
            uint64_t seg0_cap = (chunk_size >= 65536ull) ? 1024ull : 512ull;
            sz = (chunk_size + 0x7Full) & ~0x7Full;
            if (sz < 128ull)   sz = 128ull;
            if (sz > seg0_cap) sz = seg0_cap;
        } else {
            uint64_t ovf_max = OVERFLOW_MAX;
            sz = (uint64_t)ovf_seg_size(o, sl, cur_n - 1) * 2ull;
            if (sz < 512ull)  sz = 512ull;
            if (sz > ovf_max) sz = ovf_max;
        }
        if (sz < min_bytes)    sz = min_bytes;
        uint8_t *nb = (uint8_t *)wiiu_mem2_cmdbuf_alloc((size_t)sz, 16u);
        if (!nb && sz > min_bytes) {
            uint8_t *nb_min = (uint8_t *)wiiu_mem2_cmdbuf_alloc((size_t)min_bytes, 16u);
            if (nb_min) {
                sz = min_bytes;
                nb = nb_min;
            }
        }
        if (!nb && wiiu_mem2_cmdbuf_total_bytes() > 0u && !did_reclaim) {
            did_reclaim = true;
            overflow_unlock();
            // Use non-zero target (512 KiB) so s_reclaim_cooldown_until rate-limits to <=1x/frame
            // (and 30-frame backoff on empty reclaim), preventing +130 ms/f jq reclaim storms!
            nvn_cmdbuf_reclaim_mem2(512u * 1024u);
            goto retry_ov;
        }
        if (!nb) {
#ifdef __WIIU__
            nb = (uint8_t *)wiiu_mem2_alloc((size_t)sz, 16u);
            if (!nb && sz > min_bytes) {
                sz = min_bytes;
                nb = (uint8_t *)wiiu_mem2_alloc((size_t)sz, 16u);
            }
#else
            nb = (uint8_t *)malloc((size_t)sz);
            if (!nb && sz > min_bytes) {
                sz = min_bytes;
                nb = (uint8_t *)malloc((size_t)sz);
            }
#endif
        }
        if (!nb && !did_reclaim) {
            extern void fs_wiiu_reclaim_cache(void);
            did_reclaim = true;
            overflow_unlock();
            fs_wiiu_reclaim_cache();
            nvn_cmdbuf_reclaim_mem2(512u * 1024u);
#ifdef __WIIU__
            {
                extern bool gx2_tex_reclaim_mem2_for_alloc(size_t need);
                gx2_tex_reclaim_mem2_for_alloc((size_t)sz);
            }
#endif
            goto retry_ov;
        }
        if (!nb) {
#ifdef __WIIU__
            nb = (uint8_t *)wiiu_mem2_alloc((size_t)sz, 16u);
#else
            nb = (uint8_t *)malloc((size_t)sz);
#endif
        }
        ovf_seg_set(o, sl, cur_n, nb, nb ? (uint32_t)sz : 0u);
        if (o->ext && (uint32_t)(cur_n + 1) > (uint32_t)ovf_u16_load(&o->ext->used_segs[sl])) {
            ovf_u16_store(&o->ext->used_segs[sl], (uint16_t)(cur_n + 1));
        }
        ovf_int_store_rel(&o->n[sl], cur_n + 1);
        if (nb) {
            s_overflow_total_bytes += (uint32_t)sz;
        }
    }
    uint8_t *seg      = ovf_seg_ptr(o, sl, idx);
    uint32_t seg_size = ovf_seg_size(o, sl, idx);
    if (seg) {
        // Only chain CMD_JUMP from the previous segment when mid-recording (cb->start != NULL);
        // on BeginRecording (cb->start == NULL), cb->mem belongs to a prior completed recording
        // and may have just been freed/reallocated above when reusing prev_sl.
        if (cb->recording && cb->start != NULL && cb->mem && cbx->active_origin != 0ull) {
            CmdRec1 *jmp = raw_jump_rec(cb->mem + cb->used, (uint64_t)(uintptr_t)seg);
            if (prev_active_slot >= 0 && prev_active_slot < OVERFLOW_SLOTS) {
                cbx->tail_jump_rec    = jmp;
                cbx->tail_jump_origin = cbx->active_origin;
                cbx->tail_jump_slot   = (uint32_t)prev_active_slot;
            } else {
                cbx->tail_jump_rec    = NULL;
                cbx->tail_jump_origin = 0ull;
            }
        } else {
            cbx->tail_jump_rec    = NULL;
            cbx->tail_jump_origin = 0ull;
        }
        if (cb->recording && cb->start != NULL &&
            (origin != cbx->start_origin || (uint32_t)sl != cbx->start_slot)) {
            if (cbx->pinned_start_origin == 0ull && cbx->start_origin != 0ull) {
                cbx->pinned_start_origin = cbx->start_origin;
                cbx->pinned_start_slot   = cbx->start_slot;
                if (cbx->pool_pin) {
                    ovf_u32_store(&cbx->pool_pin->pinned_start_slot, cbx->start_slot);
                    ovf_pin_store_rel_u64(&cbx->pool_pin->pinned_start_origin, cbx->start_origin);
                }
            }
            rec_note_jump(cbx, origin, (uint32_t)sl);
        }
        cb->mem  = seg;
        cb->size = seg_size;
        cb->used = 0u;
        if (cbx->pool_pin) {
            ovf_int_store_rel(&cbx->pool_pin->active_slot, sl);
            ovf_pin_store_rel_u64(&cbx->pool_pin->active_origin, origin);
        } else if (!cbx->in_live_list) {
            cbx->live_prev = NULL;
            cbx->live_next = s_live_cbs;
            if (s_live_cbs) s_live_cbs->live_prev = cbx;
            s_live_cbs = cbx;
            cbx->in_live_list = 1u;
        }
        cbx->active_origin         = origin;
        cbx->active_synced_vused   = ovf_u32_load(&o->used_bytes);
        cbx->active_ever_submitted = ovf_u8_load(&o->ever_submitted);
    }
    overflow_unlock();
    if (!seg) FATAL("nvn: OOM allocating overflow_seg (min=%u)", min_bytes);
}

// Cold path: handles guest OOM callback, segment overflow, and zeroing for any compact record.
static __attribute__((noinline)) void *rec_alloc_hdr_slow(
    Cpu * __restrict c, NvnCmdBuf * __restrict cb,
    uint16_t op, uint8_t hdr_sz, uint8_t flags,
    uint32_t size, uint32_t vsize, bool zero_hdr) {
    for (int tries = 0;
         cb->callback && tries < 2 && (!cb->chunk || (uint64_t)cb->vused + (uint64_t)vsize > (uint64_t)cb->chunk_size);
         tries++) {
        uint64_t saved[8];
        memcpy(saved, c->x, sizeof saved);
        c->x[0] = cb->guest;
        c->x[1] = 0; // NVN_COMMAND_BUFFER_MEMORY_EVENT_OUT_OF_COMMAND_MEMORY
        c->x[2] = vsize;
        c->x[3] = cb->callback_data;
        guest_call(c, cb->callback);
        memcpy(c->x, saved, sizeof saved);
    }
    if (!cb->chunk) FATAL("nvn: command buffer recording without command memory");
    if (cb->segment_pending || (uint64_t)cb->used + (uint64_t)size + (uint64_t)JUMP_RESERVE > (uint64_t)cb->size) {
        cb->segment_pending = false;
        overflow_seg(cb, cb->overflow_next++, (uint32_t)(size + JUMP_RESERVE));
    }
    CmdHdr * __restrict h = (CmdHdr *)(cb->mem + cb->used);
    if (zero_hdr) {
        memset(h, 0, hdr_sz);
    }
    h->op     = op;
    h->hdr_sz = hdr_sz;
    h->flags  = flags;
    h->size   = size;
    cb->used  += size;
    cb->vused += vsize;
    return h;
}

// Ultra-fast leaf allocator: zero calls, zero stack spills, pure 32-bit arithmetic.
// Guarantees: segment_pending == false, chunk != 0 (AddCommandMemory sets segment_pending,
// Initialize sets size == 0), enough host segment space + JUMP_RESERVE, and vused within chunk_size.
static inline __attribute__((always_inline)) void *rec_try_hdr_fast(
    NvnCmdBuf * __restrict cb, uint16_t op, uint8_t hdr_sz, uint8_t flags,
    uint32_t size, uint32_t vsize) {
    uint32_t used   = cb->used;
    uint32_t seg_sz = cb->size;
    uint32_t vused  = cb->vused;
    uint32_t csz    = cb->chunk_size;
    if (__builtin_expect(!cb->segment_pending &&
                         size < 0x10000000u &&
                         used + size + (uint32_t)JUMP_RESERVE <= seg_sz &&
                         vused <= csz && vsize <= csz - vused, 1)) {
        CmdHdr * __restrict h = (CmdHdr *)(cb->mem + used);
        h->op     = op;
        h->hdr_sz = hdr_sz;
        h->flags  = flags;
        h->size   = size;
        cb->used  = used + size;
        cb->vused = vused + vsize;
        return h;
    }
    return NULL;
}

static inline void *rec_alloc_hdr(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                  uint16_t op, uint8_t hdr_sz, uint8_t flags,
                                  uint32_t extra, uint32_t vsize, bool zero_hdr) {
    uint32_t size = REC_SIZE_H(hdr_sz, extra);
    if (!zero_hdr) {
        void *r = rec_try_hdr_fast(cb, op, hdr_sz, flags, size, vsize);
        if (__builtin_expect(r != NULL, 1)) return r;
    }
    return rec_alloc_hdr_slow(c, cb, op, hdr_sz, flags, size, vsize, zero_hdr);
}

static inline CmdRec *rec_alloc(Cpu * __restrict c, NvnCmdBuf * __restrict cb, uint32_t op, uint32_t extra, bool zero_hdr) {
    return (CmdRec *)rec_alloc_hdr(c, cb, (uint16_t)op, (uint8_t)sizeof(CmdRec), 0u,
                                   extra, cmd_nv_equiv_bytes(op, extra), zero_hdr);
}

static void *rec_raw_size(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                          uint16_t op, uint8_t hdr_sz, uint8_t flags,
                          uint32_t size, uint32_t vsize) {
    return rec_alloc_hdr_slow(c, cb, op, hdr_sz, flags, size, vsize, false);
}

// ================================================================== lifecycle
// Per-core lock-free NvnCmdBufEx pool (indexed by wiiu_current_core() 0..2, ZERO __thread,
// ZERO __malloc_lock on SMP DL open/close; falls back cleanly to calloc/free when full).
// CBX_POOL_CORES / CBX_POOL_SLOTS and s_cbx_pool_pins are defined in the C5 block above.
static NvnCmdBufEx       s_cbx_pool[CBX_POOL_CORES][CBX_POOL_SLOTS];
static volatile uint32_t s_cbx_pool_used[CBX_POOL_CORES];

static inline bool cbx_atomic_cas_u32(volatile uint32_t *ptr, uint32_t *expected, uint32_t desired) {
#ifdef __WIIU__
    uint32_t old;
    uint32_t exp = *expected;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   cmplw  %0, %3\n"
        "   bne-   2f\n"
        "   stwcx. %4, 0, %2\n"
        "   bne-   1b\n"
        "   isync\n"
        "2:\n"
        : "=&r"(old), "+m"(*ptr)
        : "r"(ptr), "r"(exp), "r"(desired)
        : "cc", "memory");
    if (old == exp) return true;
    *expected = old;
    return false;
#else
    return __atomic_compare_exchange_n(ptr, expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#endif
}

static inline void cbx_atomic_clear_bit_rel_u32(volatile uint32_t *ptr, uint32_t bit) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   andc   %0, %0, %3\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        : "=&r"(tmp), "+m"(*ptr)
        : "r"(ptr), "r"(bit)
        : "cc", "memory");
#else
    __atomic_fetch_and(ptr, ~bit, __ATOMIC_RELEASE);
#endif
}

static inline NvnCmdBufEx *cbx_pool_alloc_core(bool for_fast_dl) {
    uint32_t core = (uint32_t)wiiu_current_core();
    if (core >= CBX_POOL_CORES) core = 0u;
    const uint32_t full_mask = (1u << CBX_POOL_SLOTS) - 1u;
#ifdef __WIIU__
    uint32_t cur = *(const volatile uint32_t *)&s_cbx_pool_used[core];
#else
    uint32_t cur = __atomic_load_n(&s_cbx_pool_used[core], __ATOMIC_RELAXED);
#endif
    while ((cur & full_mask) != full_mask) {
        uint32_t free_bits = (~cur) & full_mask;
        uint32_t slot = (uint32_t)__builtin_ctz(free_bits);
        uint32_t next = cur | (1u << slot);
        if (cbx_atomic_cas_u32(&s_cbx_pool_used[core], &cur, next)) {
            NvnCmdBufEx * __restrict cbx = &s_cbx_pool[core][slot];
            NvnCmdBuf   * __restrict cb  = &cbx->base;
            // Wave Q11 3: Zero ONLY the small active cursor/recording/shadow header (~64-96B)
            // instead of 220B memset! Pooled slots are BSS-init (live_prev/live_next/in_live_list
            // are always 0, rec_jumps_ext/rec_fences_ext are nulled in cbx_pool_free) and
            // rec_calls_ext/rec_calls_cap plus cached_ov (on fast_dl same-chunk hits) are preserved!
            cb->mem                 = NULL;
            cb->size                = 0u;
            cb->used                = 0u;
            cb->vused               = 0u;
            cb->start               = NULL;
            cb->overflow_next       = 0;
            cb->overflow_slot       = 0;
            cb->copy_row_stride     = 0ull;
            cb->copy_image_stride   = 0ull;
            if (!for_fast_dl) {
                cb->chunk_size      = 0u;
                cb->recording       = false;
                cb->segment_pending = false;
                cb->callback        = 0ull;
                cb->callback_data   = 0ull;
                cb->guest           = 0ull;
                cb->chunk           = 0ull;
                cb->pool_base       = 0ull;
                cb->cached_ov       = NULL;
                cb->cached_ov_gen   = 0u;
            }
            cbx->rec_draws             = 0u;
            cbx->active_origin         = 0ull;
            cbx->active_synced_vused   = 0u;
            cbx->prev_vused            = 0u;
            cbx->start_origin          = 0ull;
            cbx->start_slot            = 0u;
            cbx->pinned_start_origin   = 0ull;
            cbx->pinned_start_slot     = 0u;
            cbx->tail_jump_rec         = NULL;
            cbx->tail_jump_origin      = 0ull;
            cbx->tail_jump_slot        = 0u;
            cbx->active_ever_submitted = 0u;
            cbx->tail_meta_abs         = 0u;
            cbx->rec_calls_n           = 0u;
            cbx->rec_jumps_n           = 0u;
            cbx->rec_fences_n          = 0u;
            cbx->rec_meta_oom          = 0u;
            dedup_reset(cbx);
            cbx->rec_mut_mask          = 0u;
            cbx->pool_pin              = &s_cbx_pool_pins[core][slot];
            return cbx;
        }
    }
    return NULL;
}

static inline NvnCmdBufEx *cbx_pool_alloc(void) {
    return cbx_pool_alloc_core(false);
}

static inline void cbx_pool_free(NvnCmdBufEx *cbx) {
    if (!cbx) return;
    free(cbx->rec_jumps_ext);
    cbx->rec_jumps_ext = NULL;
    cbx->rec_jumps_cap = 0u;
    free(cbx->rec_fences_ext);
    cbx->rec_fences_ext = NULL;
    cbx->rec_fences_cap = 0u;
    if (cbx >= &s_cbx_pool[0][0] &&
        cbx < &s_cbx_pool[0][0] + (CBX_POOL_CORES * CBX_POOL_SLOTS)) {
        // Keep modest rec_calls_ext (<=256 entries) cached on the pool slot to avoid malloc/free churn.
        if (cbx->rec_calls_ext && cbx->rec_calls_cap > 256u) {
            free(cbx->rec_calls_ext);
            cbx->rec_calls_ext = NULL;
            cbx->rec_calls_cap = 0u;
        }
        uint32_t flat = (uint32_t)(cbx - &s_cbx_pool[0][0]);
        uint32_t core = flat / CBX_POOL_SLOTS;
        uint32_t slot = flat % CBX_POOL_SLOTS;
        uint32_t bit  = 1u << slot;
        cbx_atomic_clear_bit_rel_u32(&s_cbx_pool_used[core], bit);
        return;
    }
    free(cbx->rec_calls_ext);
    free(cbx);
}

NVN_FN(nvnCommandBufferInitialize) {
    NvnCmdBufEx *cbx = cbx_pool_alloc();
    if (!cbx) cbx = (NvnCmdBufEx *)calloc(1, sizeof *cbx);
    if (!cbx) {
        extern void fs_wiiu_reclaim_cache(void);
        fs_wiiu_reclaim_cache();
        nvn_cmdbuf_reclaim_mem2(512u * 1024u);
#ifdef __WIIU__
        {
            extern bool gx2_tex_reclaim_mem2_for_alloc(size_t need);
            gx2_tex_reclaim_mem2_for_alloc(sizeof *cbx);
        }
#endif
        cbx = (NvnCmdBufEx *)calloc(1, sizeof *cbx);
        if (!cbx) {
            LOG("[nvn/cmdbuf] OOM in nvnCommandBufferInitialize (sz=%zu)\n", sizeof *cbx);
            SET_HOST(A(0), NULL);
            RET(0);
            return;
        }
    }
    cbx->base.guest = A(0);
    // Lazily linked into s_live_cbs on first overflow_seg() (zero s_overflow_lock on init!).
    SET_HOST(A(0), &cbx->base);
    RET(1);
}
static inline bool end_rec_sync_vused_lockfree(NvnCmdBufEx * __restrict cbx, uint32_t vu);

NVN_FN(nvnCommandBufferFinalize) {
    NvnCmdBufEx *cbx = (NvnCmdBufEx *)cb_of_c(c, A(0));
    if (cbx) {
        if (cbx->pool_pin != NULL) {
            // Wave O (Cut O1): Lock-free Finalize for pooled NvnCmdBufEx (zero s_overflow_lock!).
            // EndRecording already synced vused in 99.9% of cases; try lock-free sync if needed.
            if (cbx->active_origin != 0ull) {
                uint32_t vu = cbx->base.vused ? cbx->base.vused : cbx->prev_vused;
                if (__builtin_expect(vu > cbx->active_synced_vused, 0)) {
                    if (!end_rec_sync_vused_lockfree(cbx, vu)) {
                        overflow_lock();
                        Overflow *po = (cbx->base.cached_ov && cbx->base.cached_ov_gen == s_overflow_gen &&
                                        ((Overflow *)cbx->base.cached_ov)->origin == cbx->active_origin)
                                     ? (Overflow *)cbx->base.cached_ov
                                     : overflow_find_origin_locked(cbx->active_origin);
                        if (po) ovf_u32_max_lockfree(&po->used_bytes, vu);
                        overflow_unlock();
                    }
                }
                cbx->active_origin = 0ull;
            }
            cbx->pinned_start_origin = 0ull;
            ovf_pin_store_rel_u64(&cbx->pool_pin->active_origin, 0ull);
            ovf_pin_store_rel_u64(&cbx->pool_pin->pinned_start_origin, 0ull);
        } else if (cbx->in_live_list || cbx->active_origin != 0ull || cbx->pinned_start_origin != 0ull) {
            overflow_lock();
            if (cbx->in_live_list) {
                if (cbx->live_prev) cbx->live_prev->live_next = cbx->live_next;
                else if (s_live_cbs == cbx) s_live_cbs = cbx->live_next;
                if (cbx->live_next) cbx->live_next->live_prev = cbx->live_prev;
                cbx->live_prev    = NULL;
                cbx->live_next    = NULL;
                cbx->in_live_list = 0u;
            }
            if (cbx->active_origin != 0ull) {
                uint32_t vu = cbx->base.vused ? cbx->base.vused : cbx->prev_vused;
                if (vu > cbx->active_synced_vused) {
                    Overflow *po = (cbx->base.cached_ov && cbx->base.cached_ov_gen == s_overflow_gen &&
                                    ((Overflow *)cbx->base.cached_ov)->origin == cbx->active_origin)
                                 ? (Overflow *)cbx->base.cached_ov
                                 : overflow_find_origin_locked(cbx->active_origin);
                    if (po) ovf_u32_max_lockfree(&po->used_bytes, vu);
                }
                cbx->active_origin = 0ull;
            }
            cbx->pinned_start_origin = 0ull;
            overflow_unlock();
        }
        cbx_pool_free(cbx);
    }
    SET_HOST(A(0), NULL);
}
NVN_FN(nvnCommandBufferSetDebugLabel) { (void)c; }

NVN_PUB_FN(nvnCommandBufferAddCommandMemory) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    if (!cbx) return;
    NvnCmdBuf *cb = &cbx->base;
    NvnPool *p = A(1) ? HOST(NvnPool, A(1)) : NULL;
    uint64_t mem    = p ? (p->storage + A(2)) : 0ull;
    uint64_t size64 = A(3);
    if (cb->vused > cbx->active_synced_vused) {
        cbx->prev_vused = cb->vused;
    } else if (cb->vused > 0u) {
        cbx->prev_vused = 0u;
    }
    if (cb->chunk != mem) {
        cb->cached_ov     = NULL;
        cb->cached_ov_gen = 0u;
    }
    cb->chunk           = mem;
    cb->pool_base       = p ? p->storage : 0ull;
    cb->chunk_size      = (size64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)size64;
    cb->vused           = 0u;
    cb->overflow_next   = 0;
    cb->segment_pending = true;
}
NVN_PUB_FN(nvnCommandBufferAddControlMemory)     { (void)c; }
NVN_FN(nvnCommandBufferGetCommandMemorySize) { NvnCmdBuf *cb = cb_of_c(c, A(0)); RET(cb ? cb->chunk_size : 0u); }
NVN_FN(nvnCommandBufferGetCommandMemoryUsed) { NvnCmdBuf *cb = cb_of_c(c, A(0)); RET(cb ? cb->vused : 0u); }
NVN_FN(nvnCommandBufferGetCommandMemoryFree) {
    NvnCmdBuf *cb = cb_of_c(c, A(0));
    RET((cb && cb->chunk_size > cb->vused) ? (cb->chunk_size - cb->vused) : 0u);
}
NVN_FN(nvnCommandBufferGetControlMemorySize) { (void)c; RET(0x10000u); }
NVN_FN(nvnCommandBufferGetControlMemoryUsed) { (void)c; RET(0); }
NVN_FN(nvnCommandBufferGetControlMemoryFree) { (void)c; RET(0x10000u); }
NVN_FN(nvnCommandBufferSetMemoryCallback)     { NvnCmdBuf *cb = cb_of_c(c, A(0)); if (cb) cb->callback = A(1); }
NVN_FN(nvnCommandBufferGetMemoryCallback)     { NvnCmdBuf *cb = cb_of_c(c, A(0)); RET(cb ? cb->callback : 0); }
NVN_FN(nvnCommandBufferSetMemoryCallbackData) { NvnCmdBuf *cb = cb_of_c(c, A(0)); if (cb) cb->callback_data = A(1); }
NVN_FN(nvnCommandBufferGetMemoryCallbackData) { NvnCmdBuf *cb = cb_of_c(c, A(0)); RET(cb ? cb->callback_data : 0); }
NVN_FN(nvnCommandBufferSetCommandMemoryCallbackEnabled) { (void)c; }

static inline bool can_shrink_active_tail(const NvnCmdBufEx * __restrict cbx) {
    if (cbx->active_origin == 0ull || !cbx->base.mem || cbx->base.overflow_next <= 0) return false;
    if (cbx->base.chunk_size >= 65536u) return false;
    // Wave Q12: Always allow tight 64B shrink of completed static baked DLs (!ever_submitted && <= 4 KiB)
    // even when Layer3D is active (baked during scene load / actor spawn, never hot per-frame draw);
    // keep skipping dynamic/previously-submitted DL shrinks during Layer3D to avoid lock contention!
    bool tight_baked = (!cbx->active_ever_submitted && cbx->base.chunk_size <= 4096u);
    if (!tight_baked && t22_is_main_l3d_active()) return false;
    uint32_t used = cbx->base.used;
    uint32_t cap  = cbx->base.size;
    if (used == 0u || cap <= used) return false;
    if (wiiu_mem2_cmdbuf_owns(cbx->base.mem)) {
        if (!tight_baked) {
            if (cap < 256u) return false;
            // Stop shrink-regrow ping-pong on dynamic/SMP DLs: only shrink severely oversized tails.
            uint32_t need = (used + (uint32_t)JUMP_RESERVE + 511u) & ~511u;
            return (need > used && cap >= 8192u && cap >= need * 2u);
        }
        // Wave Q12: Tight 64 B in-place shrink for completed static baked DLs (chunk_size <= 4096 B).
        // CMD_END is already written inside [0, used) and EndRecording/BeginRecording never chain
        // CMD_JUMP past used, so unused 24 B JUMP_RESERVE is safely dropped!
        if (cap < 128u) return false;
        uint32_t need = (used + 63u) & ~63u;
        return (need >= used && cap >= need + 64u);
    }
    // Relocating shrink is forbidden when CMD_META_TAIL_MAGIC stored an absolute pointer into cb->mem.
    if (cbx->tail_meta_abs != 0u) return false;
    if (cbx->base.start != cbx->base.mem && cbx->tail_jump_rec == NULL) return false;
#ifdef __WIIU__
    {
        uint32_t need = tight_baked
                      ? ((used + 63u) & ~63u)
                      : ((used + (uint32_t)JUMP_RESERVE + 511u) & ~511u);
        if (need > cap) need = cap;
        if (tight_baked ? (need < used) : (need <= used)) return false;
        if (!tight_baked) {
            return (cap >= 8192u && cap >= need * 2u) ||
                   (wiiu_mem2_cmdbuf_free_approx() >= (size_t)need + 65536u);
        }
        return (cap >= need + 64u) ||
               (wiiu_mem2_cmdbuf_free_approx() >= (size_t)need + 65536u);
    }
#else
    if (!tight_baked) {
        if (cap < 512u) return false;
        uint32_t need = (used + (uint32_t)JUMP_RESERVE + 511u) & ~511u;
        return (need > used && cap >= 8192u && cap >= need * 2u);
    }
    if (cap < 128u) return false;
    uint32_t need = (used + 63u) & ~63u;
    return (need >= used && cap >= need + 64u);
#endif
}

static __attribute__((noinline)) void shrink_active_tail_seg_locked(NvnCmdBufEx *cbx, Overflow *o) {
    NvnCmdBuf *cb = &cbx->base;
    if (!o || !cb->mem || cb->overflow_next <= 0) return;
    if (cb->chunk_size >= 65536u) return;
    cbx->active_ever_submitted = ovf_u8_load(&o->ever_submitted);
    bool tight_baked = (cbx->active_ever_submitted == 0u && cb->chunk_size <= 4096u);
    if (!tight_baked && t22_is_main_l3d_active()) return;
    int sl  = cb->overflow_slot;
    int seg = cb->overflow_next - 1;
    if (sl < 0 || sl >= OVERFLOW_SLOTS || seg < 0 || seg >= o->n[sl]) return;
    uint8_t *old_seg = ovf_seg_ptr(o, sl, seg);
    uint32_t old_sz  = ovf_seg_size(o, sl, seg);
    if (old_seg != cb->mem || old_sz != cb->size) return;

    uint32_t used = cb->used;
    if (used == 0u || old_sz <= used) return;

    // Never shrink while this slot is still in-flight or conservatively floored.
    if (ovf_u64_load(&o->slot_busy_seq[sl]) > backend_batch_done_seq()) return;

    // Check overflow_lock-synchronized heap fallback list + atomic pooled pin table (TSan-clean).
    for (NvnCmdBufEx *other = s_live_cbs; other; other = other->live_next) {
        if (other != cbx &&
            ((other->active_origin == o->origin && other->base.overflow_slot == sl) ||
             (other->pinned_start_origin == o->origin && (int)other->pinned_start_slot == sl))) {
            return;
        }
    }
    for (uint32_t pc = 0u; pc < CBX_POOL_CORES; pc++) {
        for (uint32_t ps = 0u; ps < CBX_POOL_SLOTS; ps++) {
            const CbxPoolPin *pin = &s_cbx_pool_pins[pc][ps];
            if (pin == cbx->pool_pin) continue;
            uint64_t ao = ovf_u64_load(&pin->active_origin);
            if (ao == o->origin && ovf_int_load_acq(&pin->active_slot) == sl) return;
            uint64_t po = ovf_u64_load(&pin->pinned_start_origin);
            if (po == o->origin && (int)ovf_u32_load(&pin->pinned_start_slot) == sl) return;
        }
    }

    // Isolated cmdbuf_arena path: shrink strictly in-place (zero pointer moves, zero UAF!).
    // Wave Q12: 64 B alignment & >= 64 B slack (dropping unused 24 B JUMP_RESERVE) for completed
    // static baked DLs (<= 4 KiB); 512 B hysteresis otherwise.
    if (wiiu_mem2_cmdbuf_owns(old_seg)) {
        if (!tight_baked) {
            if (old_sz < 256u) return;
            uint32_t new_sz = (used + (uint32_t)JUMP_RESERVE + 511u) & ~511u;
            if (new_sz <= used || old_sz < 8192u || old_sz < new_sz * 2u) return;
            size_t actual = wiiu_mem2_cmdbuf_resize_in_place(old_seg, (size_t)new_sz);
            if (actual >= (size_t)used && actual < (size_t)old_sz) {
                uint32_t actual32 = (uint32_t)actual;
                uint32_t saved    = old_sz - actual32;
                ovf_seg_set(o, sl, seg, old_seg, actual32);
                s_overflow_total_bytes = (s_overflow_total_bytes >= saved) ? (s_overflow_total_bytes - saved) : 0u;
                cb->size               = actual32;
            }
        } else {
            if (old_sz < 128u) return;
            uint32_t new_sz = (used + 63u) & ~63u;
            if (new_sz < used || old_sz < new_sz + 64u) return;
            size_t actual = wiiu_mem2_cmdbuf_resize_in_place(old_seg, (size_t)new_sz);
            if (actual >= (size_t)used && actual < (size_t)old_sz) {
                uint32_t actual32 = (uint32_t)actual;
                uint32_t saved    = old_sz - actual32;
                ovf_seg_set(o, sl, seg, old_seg, actual32);
                s_overflow_total_bytes = (s_overflow_total_bytes >= saved) ? (s_overflow_total_bytes - saved) : 0u;
                cb->size               = actual32;
            }
        }
        return;
    }
    // Relocating shrink is forbidden if CMD_META_TAIL_MAGIC recorded an absolute pointer into old_seg.
    if (cbx->tail_meta_abs != 0u) return;
#ifdef __WIIU__
    // On Wii U, non-cmdbuf_arena spill segments come from wiiu_mem2_alloc (general MEM2),
    // never newlib malloc(). Migrate-shrink back into the isolated cmdbuf_arena whenever
    // old_sz >= new_sz + 64u (tight_baked) OR cmdbuf_arena has >= new_sz + 64 KiB free, updating the
    // sole incoming pointer (cb->start or cbx->tail_jump_rec->x[0]) under ovf_writer_begin_locked().
    {
        uint32_t new_sz = tight_baked
                        ? ((used + 63u) & ~63u)
                        : ((used + (uint32_t)JUMP_RESERVE + 511u) & ~511u);
        if (new_sz > old_sz) new_sz = old_sz;
        bool can_shrink  = tight_baked ? (old_sz >= new_sz + 64u)
                                       : (old_sz >= 8192u && old_sz >= new_sz * 2u);
        bool can_migrate = (wiiu_mem2_cmdbuf_free_approx() >= (size_t)new_sz + 65536u);
        if ((tight_baked ? (new_sz < used) : (new_sz <= used)) || (!can_shrink && !can_migrate)) return;

        bool is_start_seg = (cb->start == old_seg);
        CmdRec1 *jmp = NULL;
        if (!is_start_seg) {
            jmp = cbx->tail_jump_rec;
            if (!jmp || cbx->tail_jump_origin == 0ull || cbx->tail_jump_slot >= OVERFLOW_SLOTS) return;
            Overflow *jo = (cbx->tail_jump_origin == o->origin)
                         ? o : overflow_find_origin_locked(cbx->tail_jump_origin);
            if (!jo || !overflow_segment_bounds_locked(jo, cbx->tail_jump_slot,
                                                       (const uint8_t *)jmp, sizeof(CmdRec1), NULL, NULL)) {
                return;
            }
            if (jmp->op != CMD_JUMP || jmp->x[0] != (uint64_t)(uintptr_t)old_seg) return;
        }

        uint8_t *new_seg = (uint8_t *)wiiu_mem2_cmdbuf_alloc((size_t)new_sz, 16u);
        if (!new_seg && can_shrink) {
            new_seg = (uint8_t *)wiiu_mem2_alloc((size_t)new_sz, 16u);
        }
        if (!new_seg) return;

        memcpy(new_seg, old_seg, (size_t)used);
        uint32_t saved = (old_sz > new_sz) ? (old_sz - new_sz) : 0u;
        ovf_writer_begin_locked();
        ovf_seg_set(o, sl, seg, new_seg, new_sz);
        s_overflow_total_bytes = (s_overflow_total_bytes >= saved) ? (s_overflow_total_bytes - saved) : 0u;
        cb->mem  = new_seg;
        cb->size = new_sz;
        if (is_start_seg) {
            cb->start = new_seg;
        } else if (jmp) {
            jmp->x[0] = (uint64_t)(uintptr_t)new_seg;
        }
        ovf_writer_end_locked();
        wiiu_mem2_free(old_seg);
    }
    return;
#else
    // Fallback dlmalloc path: tight 64 B shrink for static baked DLs; 512 B hysteresis otherwise.
    uint32_t new_sz;
    if (!tight_baked) {
        if (old_sz < 512u) return;
        new_sz = (used + (uint32_t)JUMP_RESERVE + 511u) & ~511u;
        if (new_sz <= used || old_sz < 8192u || old_sz < new_sz * 2u) return;
    } else {
        if (old_sz < 128u) return;
        new_sz = (used + 63u) & ~63u;
        if (new_sz < used || old_sz < new_sz + 64u) return;
    }

    // Verify we can safely update every pointer into old_seg if realloc moves it:
    // - Case A: single-segment recording starting at offset 0 (cb->start == old_seg).
    // - Case B: continuation segment entered via cbx->tail_jump_rec (CMD_JUMP -> old_seg).
    bool is_start_seg = (cb->start == old_seg);
    CmdRec1 *jmp = NULL;
    if (!is_start_seg) {
        jmp = cbx->tail_jump_rec;
        if (!jmp || cbx->tail_jump_origin == 0ull || cbx->tail_jump_slot >= OVERFLOW_SLOTS) return;
        Overflow *jo = (cbx->tail_jump_origin == o->origin)
                     ? o : overflow_find_origin_locked(cbx->tail_jump_origin);
        if (!jo || !overflow_segment_bounds_locked(jo, cbx->tail_jump_slot,
                                                   (const uint8_t *)jmp, sizeof(CmdRec1), NULL, NULL)) {
            return;
        }
        if (jmp->op != CMD_JUMP || jmp->x[0] != (uint64_t)(uintptr_t)old_seg) return;
    }

    ovf_writer_begin_locked();
    uint8_t *new_seg = (uint8_t *)realloc(old_seg, (size_t)new_sz);
    if (!new_seg) {
        ovf_writer_end_locked();
        return; // old_seg remains valid and untouched
    }

    uint32_t saved = old_sz - new_sz;
    ovf_seg_set(o, sl, seg, new_seg, new_sz);
    s_overflow_total_bytes = (s_overflow_total_bytes >= saved) ? (s_overflow_total_bytes - saved) : 0u;
    cb->mem  = new_seg;
    cb->size = new_sz;
    if (is_start_seg) {
        cb->start = new_seg;
    } else if (jmp) {
        jmp->x[0] = (uint64_t)(uintptr_t)new_seg;
    }
    ovf_writer_end_locked();
#endif
}

static __attribute__((noinline)) void end_rec_finish_origin_slow(NvnCmdBufEx *cbx) {
    uint64_t aorig = cbx->active_origin;
    if (!aorig) return;
    uint32_t vu          = cbx->base.vused;
    bool     need_vused  = (vu > cbx->active_synced_vused);
    bool     need_shrink = can_shrink_active_tail(cbx);
    if (!need_vused && !need_shrink) return;
    overflow_lock();
    Overflow *o = (cbx->base.cached_ov && cbx->base.cached_ov_gen == s_overflow_gen &&
                   ((Overflow *)cbx->base.cached_ov)->origin == aorig)
                ? (Overflow *)cbx->base.cached_ov
                : overflow_find_origin_locked(aorig);
    if (o) {
        if (need_vused) {
            ovf_u32_max_lockfree(&o->used_bytes, vu);
            cbx->active_synced_vused = ovf_u32_load(&o->used_bytes);
        }
        if (need_shrink) {
            shrink_active_tail_seg_locked(cbx, o);
        }
    }
    overflow_unlock();
}

static inline bool end_rec_sync_vused_lockfree(NvnCmdBufEx * __restrict cbx, uint32_t vu) {
    if (__builtin_expect(!cbx->base.cached_ov || !overflow_lock_ready(), 0)) return false;
    int rslot = ovf_reader_try_enter_slot();
    if (__builtin_expect(rslot < 0, 0)) return false;
    bool ok = false;
    if (__builtin_expect(ovf_u32_load(&s_overflow_gen) == cbx->base.cached_ov_gen, 1)) {
        Overflow *o = (Overflow *)cbx->base.cached_ov;
        if (__builtin_expect(o->origin == cbx->active_origin, 1)) {
            ovf_u32_max_lockfree(&o->used_bytes, vu);
            cbx->active_synced_vused = vu;
            ok = true;
        }
    }
    ovf_reader_exit_slot(rslot);
    return ok;
}

static inline bool try_finalize_rec_trail(NvnCmdBufEx * __restrict cbx) {
    if (!cbx->base.start || cbx->rec_meta_oom) return false;
    // Heap-fallback cbx with cross-origin pinned_start_origin needs overflow_lock to unpin;
    // pooled cbx unpins lock-free via s_cbx_pool_pins in EndRecording.
    if (cbx->pinned_start_origin != 0ull && !cbx->pool_pin) return false;
    uint32_t nc = cbx->rec_calls_n;
    uint32_t nj = cbx->rec_jumps_n;
    uint32_t nf = cbx->rec_fences_n;
    uint32_t total = nc + nj + nf;
    if (total > CMD_META_MAX_TAIL) return false;
    CmdRec * __restrict hdr = (CmdRec *)cbx->base.start;
    if (__builtin_expect(hdr->op != CMD_NOP, 0)) return false;
    NvnCmdBuf * __restrict cb = &cbx->base;
    if (!cb->mem || cb->segment_pending) return false;
    if (total <= CMD_META_MAX_INLINE) {
        if ((uint64_t)cb->used + (uint64_t)sizeof(CmdHdr) + (uint64_t)JUMP_RESERVE > (uint64_t)cb->size ||
            cb->vused > cb->chunk_size || 8u > cb->chunk_size - cb->vused) {
            return false;
        }
        const uint64_t *calls  = cbx->rec_calls_ext  ? cbx->rec_calls_ext  : cbx->rec_calls_inline;
        const OvfRef   *jumps  = cbx->rec_jumps_ext  ? cbx->rec_jumps_ext  : cbx->rec_jumps_inline;
        const uint64_t *fences = cbx->rec_fences_ext ? cbx->rec_fences_ext : cbx->rec_fences_inline;
        uint32_t idx = 2u;
        for (uint32_t i = 0u; i < nc; i++) hdr->x[idx++] = calls[i];
        uint32_t jslots = 0u;
        for (uint32_t i = 0u; i < nj; i++) {
            hdr->x[idx++] = jumps[i].origin;
            jslots |= (jumps[i].slot & 3u) << (i * 2u);
        }
        for (uint32_t i = 0u; i < nf; i++) hdr->x[idx++] = fences[i];
        uint32_t tag = CMD_META_INLINE_MAGIC | (nc << 0) | (nj << 4) | (nf << 8);
        memcpy(&hdr->f[0], &cbx->rec_draws, 4u);
        memcpy(&hdr->f[2], &jslots, 4u);
        memcpy(&hdr->f[1], &tag, 4u);
        return true;
    }

    bool same_seg = ((const uint8_t *)hdr >= cb->mem && (const uint8_t *)hdr < cb->mem + cb->used);
    bool use_rel_trail = (same_seg && nj == 0u && nf == 0u && nc <= CMD_META_MAX_TRAIL);

    uint32_t extra = nc * (uint32_t)sizeof(uint64_t) +
                     nj * (uint32_t)sizeof(OvfRef) +
                     nf * (uint32_t)sizeof(uint64_t);
    uint32_t tsz   = REC_SIZE_H(sizeof(CmdHdr), extra);
    if ((uint64_t)cb->used + (uint64_t)tsz + (uint64_t)sizeof(CmdHdr) + (uint64_t)JUMP_RESERVE > (uint64_t)cb->size ||
        cb->vused > cb->chunk_size || 8u > cb->chunk_size - cb->vused) {
        return false;
    }
    CmdHdr * __restrict th = (CmdHdr *)(cb->mem + cb->used);
    th->op     = (uint16_t)CMD_NOP;
    th->hdr_sz = (uint8_t)sizeof(CmdHdr);
    th->flags  = 0u;
    th->size   = tsz;
    uint8_t *dst = (uint8_t *)th + sizeof(CmdHdr);
    if (nc > 0u) {
        const uint64_t *calls = cbx->rec_calls_ext ? cbx->rec_calls_ext : cbx->rec_calls_inline;
        memcpy(dst, calls, (size_t)nc * sizeof(uint64_t));
        dst += (size_t)nc * sizeof(uint64_t);
    }
    if (nj > 0u) {
        const OvfRef *jumps = cbx->rec_jumps_ext ? cbx->rec_jumps_ext : cbx->rec_jumps_inline;
        memcpy(dst, jumps, (size_t)nj * sizeof(OvfRef));
        dst += (size_t)nj * sizeof(OvfRef);
    }
    if (nf > 0u) {
        const uint64_t *fences = cbx->rec_fences_ext ? cbx->rec_fences_ext : cbx->rec_fences_inline;
        memcpy(dst, fences, (size_t)nf * sizeof(uint64_t));
    }
    cb->used += tsz;
    memcpy(&hdr->f[0], &cbx->rec_draws, 4u);
    if (use_rel_trail) {
        uint32_t trail_off = (uint32_t)((const uint8_t *)th - (const uint8_t *)hdr);
        hdr->x[2] = ((uint64_t)trail_off << 32) | (uint64_t)nc;
        hdr->x[3] = 0ull;
        hdr->x[4] = 0ull;
        hdr->x[5] = 0ull;
        uint32_t tag = CMD_META_TRAIL_MAGIC;
        memcpy(&hdr->f[1], &tag, 4u);
    } else {
        // Wave O (Cut O1): Multi-segment / extended tail metadata (lock-free, zero calloc/realloc!).
        hdr->x[2] = (uint64_t)(uintptr_t)th;
        hdr->x[3] = (uint64_t)nc;
        hdr->x[4] = (uint64_t)nj;
        hdr->x[5] = (uint64_t)nf;
        cbx->tail_meta_abs = 1u;
        uint32_t tag = CMD_META_TAIL_MAGIC;
        memcpy(&hdr->f[1], &tag, 4u);
    }
    return true;
}

static __attribute__((noinline)) void begin_rec_slow(Cpu * __restrict c, NvnCmdBufEx * __restrict cbx) {
    NvnCmdBuf * __restrict cb = &cbx->base;
    CmdRec * __restrict hdr;
    // Wave Q11 3: When AddCommandMemory already supplied cb->chunk (99.9% of BeginRecording calls!),
    // resolve overflow_seg() directly (vsize==0 never triggers OOM callback) and write ONLY the
    // active CMD_NOP header fields instead of 80B memset(h, 0, sizeof(CmdRec))!
    if (__builtin_expect(cb->chunk != 0ull, 1)) {
        if (cb->segment_pending ||
            (uint64_t)cb->used + (uint64_t)sizeof(CmdRec) + (uint64_t)JUMP_RESERVE > (uint64_t)cb->size) {
            cb->segment_pending = false;
            overflow_seg(cb, cb->overflow_next++, (uint32_t)sizeof(CmdRec) + (uint32_t)JUMP_RESERVE);
        }
        hdr = (CmdRec *)(cb->mem + cb->used);
        hdr->op     = (uint16_t)CMD_NOP;
        hdr->hdr_sz = (uint8_t)sizeof(CmdRec);
        hdr->flags  = 0u;
        hdr->size   = (uint32_t)sizeof(CmdRec);
        cb->used   += (uint32_t)sizeof(CmdRec);
    } else {
        hdr = (CmdRec *)rec_alloc_hdr_slow(c, cb, (uint16_t)CMD_NOP, (uint8_t)sizeof(CmdRec), 0u,
                                           (uint32_t)sizeof(CmdRec), 0u, false);
    }
    hdr->x[0] = cb->chunk;
    hdr->x[1] = (uint64_t)(uint32_t)cb->overflow_slot;
    hdr->x[6] = 0ull;
    hdr->f[0] = 0.0f;
    hdr->f[1] = 0.0f;
    cbx->start_origin = cb->chunk;
    cbx->start_slot   = (uint32_t)cb->overflow_slot;
    cb->start         = (uint8_t *)hdr;
}
NVN_HOT_PUB_FN(nvnCommandBufferBeginRecording) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    dedup_reset(cbx);
    cbx->rec_mut_mask   = 0u;
    cbx->rec_draws      = 0u;
    cbx->rec_calls_n    = 0u;
    cbx->rec_jumps_n    = 0u;
    cbx->rec_fences_n   = 0u;
    cbx->rec_meta_oom   = 0u;
    cbx->tail_meta_abs  = 0u;
    if (__builtin_expect(cbx->pinned_start_origin != 0ull, 0)) {
        if (cbx->pool_pin) {
            cbx->pinned_start_origin = 0ull;
            ovf_pin_store_rel_u64(&cbx->pool_pin->pinned_start_origin, 0ull);
        } else {
            overflow_lock();
            cbx->pinned_start_origin = 0ull;
            overflow_unlock();
        }
    }
    cbx->base.start             = NULL;
    cbx->base.recording         = true;
    cbx->base.copy_row_stride   = 0ull;
    cbx->base.copy_image_stride = 0ull;
    cbx->tail_jump_rec          = NULL;
    cbx->tail_jump_origin = 0ull;
    CmdRec * __restrict hdr = (CmdRec *)rec_try_hdr_fast(&cbx->base, (uint16_t)CMD_NOP, (uint8_t)sizeof(CmdRec), 0u,
                                                         (uint32_t)sizeof(CmdRec), 0u);
    if (__builtin_expect(hdr != NULL, 1)) {
        hdr->x[0] = cbx->base.chunk;
        hdr->x[1] = (uint64_t)(uint32_t)cbx->base.overflow_slot;
        hdr->x[6] = 0ull;
        hdr->f[0] = 0.0f;
        hdr->f[1] = 0.0f;
        cbx->start_origin = cbx->base.chunk;
        cbx->start_slot   = (uint32_t)cbx->base.overflow_slot;
        cbx->base.start   = (uint8_t *)hdr;
        return;
    }
    begin_rec_slow(c, cbx);
}

// Wave Q8 (Cut A1) + Wave Q11 3: Fused Initialize + SetMemoryCallback + SetMemoryCallbackData +
// AddCommandMemory + BeginRecording in one direct C call for agl::DisplayList::beginDisplayList
// with minimal active-header reset + preserved pool_va->Overflow* caching!
void nvn_cmdbuf_begin_dl_fast(Cpu * __restrict c, uint64_t cb_guest,
                              uint64_t callback_va, uint64_t callback_data,
                              uint64_t pool_guest, uint64_t pool_off, uint32_t cmd_size) {
    NvnCmdBufEx * __restrict cbx = cbx_pool_alloc_core(true);
    if (__builtin_expect(!cbx, 0)) {
        cbx = (NvnCmdBufEx *)calloc(1, sizeof *cbx);
        if (!cbx) {
            extern void fs_wiiu_reclaim_cache(void);
            fs_wiiu_reclaim_cache();
            nvn_cmdbuf_reclaim_mem2(512u * 1024u);
#ifdef __WIIU__
            {
                extern bool gx2_tex_reclaim_mem2_for_alloc(size_t need);
                gx2_tex_reclaim_mem2_for_alloc(sizeof *cbx);
            }
#endif
            cbx = (NvnCmdBufEx *)calloc(1, sizeof *cbx);
            if (!cbx) {
                LOG("[nvn/cmdbuf] OOM in nvn_cmdbuf_begin_dl_fast (sz=%zu)\n", sizeof *cbx);
                SET_HOST(cb_guest, NULL);
                return;
            }
        }
    }
    NvnCmdBuf * __restrict cb = &cbx->base;
    cb->guest         = cb_guest;
    SET_HOST(cb_guest, cb);
    cb->callback      = callback_va;
    cb->callback_data = callback_data;

    NvnPool *p        = pool_guest ? HOST(NvnPool, pool_guest) : NULL;
    uint64_t mem      = p ? (p->storage + pool_off) : 0ull;
    if (cb->chunk != mem) {
        cb->cached_ov     = NULL;
        cb->cached_ov_gen = 0u;
    }
    cb->chunk         = mem;
    cb->pool_base     = p ? p->storage : 0ull;
    cb->chunk_size    = cmd_size;
    cb->vused         = 0u;
    cb->overflow_next = 0;
    cb->recording     = true;

    if (__builtin_expect(mem != 0ull, 1)) {
        overflow_seg(cb, 0, (uint32_t)sizeof(CmdRec) + (uint32_t)JUMP_RESERVE);
        cb->overflow_next   = 1;
        cb->segment_pending = false;
        if (__builtin_expect(cb->mem != NULL &&
                             (uint64_t)cb->used + (uint64_t)sizeof(CmdRec) + (uint64_t)JUMP_RESERVE <= (uint64_t)cb->size, 1)) {
            CmdRec * __restrict hdr = (CmdRec *)(cb->mem + cb->used);
            hdr->op     = (uint16_t)CMD_NOP;
            hdr->hdr_sz = (uint8_t)sizeof(CmdRec);
            hdr->flags  = 0u;
            hdr->size   = (uint32_t)sizeof(CmdRec);
            hdr->x[0]   = cb->chunk;
            hdr->x[1]   = (uint64_t)(uint32_t)cb->overflow_slot;
            hdr->x[6]   = 0ull;
            hdr->f[0]   = 0.0f;
            hdr->f[1]   = 0.0f;
            cb->used          += (uint32_t)sizeof(CmdRec);
            cbx->start_origin  = cb->chunk;
            cbx->start_slot    = (uint32_t)cb->overflow_slot;
            cb->start          = (uint8_t *)hdr;
            return;
        }
    }
    cb->segment_pending = true;
    begin_rec_slow(c, cbx);
}

static __attribute__((noinline)) void finalize_rec_meta_slow(NvnCmdBufEx *cbx, CmdRec *hdr) {
    if (cbx->rec_meta_oom) {
        if (cbx->pinned_start_origin != 0ull) {
            overflow_lock();
            cbx->pinned_start_origin = 0ull;
            overflow_unlock();
        }
        return; // leave hdr->f[1] = 0 so submit falls back safely to stream scan
    }
    uint32_t nc = cbx->rec_calls_n;
    uint32_t nj = cbx->rec_jumps_n;
    uint32_t nf = cbx->rec_fences_n;
    const uint64_t *calls  = cbx->rec_calls_ext  ? cbx->rec_calls_ext  : cbx->rec_calls_inline;
    const OvfRef   *jumps  = cbx->rec_jumps_ext  ? cbx->rec_jumps_ext  : cbx->rec_jumps_inline;
    const uint64_t *fences = cbx->rec_fences_ext ? cbx->rec_fences_ext : cbx->rec_fences_inline;

    if (nc + nj + nf <= CMD_META_MAX_INLINE) {
        uint32_t idx = 2u;
        for (uint32_t i = 0u; i < nc; i++) hdr->x[idx++] = calls[i];
        uint32_t jslots = 0u;
        for (uint32_t i = 0u; i < nj; i++) {
            hdr->x[idx++] = jumps[i].origin;
            jslots |= (jumps[i].slot & 3u) << (i * 2u);
        }
        for (uint32_t i = 0u; i < nf; i++) hdr->x[idx++] = fences[i];
        uint32_t tag = CMD_META_INLINE_MAGIC | (nc << 0) | (nj << 4) | (nf << 8);
        memcpy(&hdr->f[2], &jslots, 4u);
        memcpy(&hdr->f[1], &tag, 4u);
        if (cbx->pinned_start_origin != 0ull) {
            overflow_lock();
            cbx->pinned_start_origin = 0ull;
            overflow_unlock();
        }
        return;
    }

    uint64_t sorig = hdr->x[0];
    uint32_t ssl   = (uint32_t)hdr->x[1];
    overflow_lock();
    cbx->pinned_start_origin = 0ull;
    Overflow *so = (sorig && ssl < OVERFLOW_SLOTS) ? overflow_find_origin_locked(sorig) : NULL;
    if (so && so->n[ssl] > 0) {
        bool ok = true;
        bool need_writer = (!so->ext || !so->ext->meta[ssl] ||
                            (nc > 0u && so->ext->meta[ssl]->calls_n  + nc > so->ext->meta[ssl]->calls_cap) ||
                            (nj > 0u && so->ext->meta[ssl]->jumps_n  + nj > so->ext->meta[ssl]->jumps_cap) ||
                            (nf > 0u && so->ext->meta[ssl]->fences_n + nf > so->ext->meta[ssl]->fences_cap));
        if (need_writer) ovf_writer_begin_locked();
        if (!so->ext) {
            OvfExt *ne = (OvfExt *)calloc(1u, sizeof *ne);
            ovf_ext_store_rel(&so->ext, ne);
            if (!so->ext) ok = false;
        }
        OvfMeta *meta = (ok && so->ext) ? ovf_meta_load_acq(&so->ext->meta[ssl]) : NULL;
        if (ok && !meta) {
            meta = (OvfMeta *)calloc(1, sizeof *meta);
            if (meta) ovf_meta_store_rel(&so->ext->meta[ssl], meta);
            else ok = false;
        }
        uint32_t c_off = meta ? meta->calls_n  : 0u;
        uint32_t j_off = meta ? meta->jumps_n  : 0u;
        uint32_t f_off = meta ? meta->fences_n : 0u;
        if (ok && nc > 0u) {
            if (c_off + nc > meta->calls_cap) {
                uint32_t ncap = meta->calls_cap ? meta->calls_cap * 2u : 64u;
                while (ncap < c_off + nc) ncap *= 2u;
                uint64_t *np = (uint64_t *)realloc(meta->calls, (size_t)ncap * sizeof(uint64_t));
                if (np) { meta->calls = np; meta->calls_cap = ncap; }
                else ok = false;
            }
            if (ok) {
                memcpy(meta->calls + c_off, calls, (size_t)nc * sizeof(uint64_t));
                ovf_u32_store(&meta->calls_n, c_off + nc);
            }
        }
        if (ok && nj > 0u) {
            if (j_off + nj > meta->jumps_cap) {
                uint32_t ncap = meta->jumps_cap ? meta->jumps_cap * 2u : 8u;
                while (ncap < j_off + nj) ncap *= 2u;
                OvfRef *np = (OvfRef *)realloc(meta->jumps, (size_t)ncap * sizeof(OvfRef));
                if (np) { meta->jumps = np; meta->jumps_cap = ncap; }
                else ok = false;
            }
            if (ok) {
                memcpy(meta->jumps + j_off, jumps, (size_t)nj * sizeof(OvfRef));
                ovf_u32_store(&meta->jumps_n, j_off + nj);
            }
        }
        if (ok && nf > 0u) {
            if (f_off + nf > meta->fences_cap) {
                uint32_t ncap = meta->fences_cap ? meta->fences_cap * 2u : 8u;
                while (ncap < f_off + nf) ncap *= 2u;
                uint64_t *np = (uint64_t *)realloc(meta->fences, (size_t)ncap * sizeof(uint64_t));
                if (np) { meta->fences = np; meta->fences_cap = ncap; }
                else ok = false;
            }
            if (ok) {
                memcpy(meta->fences + f_off, fences, (size_t)nf * sizeof(uint64_t));
                ovf_u32_store(&meta->fences_n, f_off + nf);
            }
        }
        if (ok) {
            hdr->x[2] = ((uint64_t)c_off << 32) | (uint64_t)nc;
            hdr->x[3] = ((uint64_t)j_off << 32) | (uint64_t)nj;
            hdr->x[4] = ((uint64_t)f_off << 32) | (uint64_t)nf;
            hdr->x[5] = 0ull;
            uint32_t tag = CMD_META_EXT_MAGIC;
            memcpy(&hdr->f[1], &tag, 4u);
        }
        if (need_writer) ovf_writer_end_locked();
    }
    overflow_unlock();
}

static inline void finalize_rec_header(NvnCmdBufEx * __restrict cbx) {
    if (!cbx->base.start) return;
    CmdRec * __restrict hdr = (CmdRec *)cbx->base.start;
    if (__builtin_expect(hdr->op != CMD_NOP, 0)) return;
    memcpy(&hdr->f[0], &cbx->rec_draws, 4u);
    if (__builtin_expect((cbx->rec_calls_n | cbx->rec_jumps_n | cbx->rec_fences_n) == 0u &&
                         cbx->pinned_start_origin == 0ull && !cbx->rec_meta_oom, 1)) {
        uint32_t tag = CMD_META_INLINE_MAGIC;
        memcpy(&hdr->f[1], &tag, 4u);
        return;
    }
    finalize_rec_meta_slow(cbx, hdr);
}

static __attribute__((noinline)) void end_rec_slow(Cpu * __restrict c, NvnCmdBufEx * __restrict cbx) {
    bool had_pin = (cbx->pinned_start_origin != 0ull);
    rec_alloc_hdr_slow(c, &cbx->base, (uint16_t)CMD_END, (uint8_t)sizeof(CmdHdr), 0u,
                       (uint32_t)sizeof(CmdHdr), 8u, false);
    finalize_rec_header(cbx);
    if (cbx->base.start) {
        CmdHdr *sh = (CmdHdr *)cbx->base.start;
        if (sh->op == CMD_NOP) {
            sh->flags = (uint8_t)(MUT_VALID | (cbx->rec_mut_mask & MUT_ALL));
        }
    }
    if (__builtin_expect(had_pin, 0)) {
        cbx->pinned_start_origin = 0ull;
        if (cbx->pool_pin) ovf_pin_store_rel_u64(&cbx->pool_pin->pinned_start_origin, 0ull);
    }
    if (cbx->active_origin != 0ull) {
        if (cbx->base.vused > cbx->active_synced_vused) {
            end_rec_sync_vused_lockfree(cbx, cbx->base.vused);
        }
        if (__builtin_expect(cbx->base.vused > cbx->active_synced_vused ||
                             can_shrink_active_tail(cbx), 0)) {
            end_rec_finish_origin_slow(cbx);
        }
    }
    cbx->base.recording   = false;
    cbx->tail_meta_abs    = 0u;
    cbx->tail_jump_rec    = NULL;
    cbx->tail_jump_origin = 0ull;
    dedup_reset(cbx);
    RET((uint64_t)(uintptr_t)cbx->base.start);
}
NVN_HOT_PUB_FN(nvnCommandBufferEndRecording) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) { RET(0); return; }
    bool had_pin = (cbx->pinned_start_origin != 0ull);
    bool trail_finalized = false;
    if (__builtin_expect(cbx->rec_calls_n + cbx->rec_jumps_n + cbx->rec_fences_n > CMD_META_MAX_INLINE ||
                         (had_pin && cbx->pool_pin != NULL), 0)) {
        trail_finalized = try_finalize_rec_trail(cbx);
    }
    CmdHdr * __restrict r = (CmdHdr *)rec_try_hdr_fast(&cbx->base, (uint16_t)CMD_END, (uint8_t)sizeof(CmdHdr), 0u,
                                                       (uint32_t)sizeof(CmdHdr), 8u);
    if (__builtin_expect(r != NULL, 1)) {
        if (!trail_finalized) {
            finalize_rec_header(cbx);
        }
        if (cbx->base.start) {
            CmdHdr *sh = (CmdHdr *)cbx->base.start;
            if (sh->op == CMD_NOP) {
                sh->flags = (uint8_t)(MUT_VALID | (cbx->rec_mut_mask & MUT_ALL));
            }
        }
        if (__builtin_expect(had_pin, 0)) {
            cbx->pinned_start_origin = 0ull;
            if (cbx->pool_pin) ovf_pin_store_rel_u64(&cbx->pool_pin->pinned_start_origin, 0ull);
        }
        if (cbx->active_origin != 0ull) {
            if (cbx->base.vused > cbx->active_synced_vused) {
                end_rec_sync_vused_lockfree(cbx, cbx->base.vused);
            }
            if (__builtin_expect(cbx->base.vused > cbx->active_synced_vused ||
                                 can_shrink_active_tail(cbx), 0)) {
                end_rec_finish_origin_slow(cbx);
            }
        }
        cbx->base.recording   = false;
        cbx->tail_meta_abs    = 0u;
        cbx->tail_jump_rec    = NULL;
        cbx->tail_jump_origin = 0ull;
        dedup_reset(cbx);
        RET((uint64_t)(uintptr_t)cbx->base.start);
        return;
    }
    end_rec_slow(c, cbx);
}
NVN_FN(nvnCommandBufferIsRecording) { NvnCmdBuf *cb = cb_of_c(c, A(0)); RET(cb ? (uint64_t)cb->recording : 0); }

// ================================================================== snapshot & endian-safe helpers
typedef struct SnapFlt {
    uint64_t x[8];
    float    f[4];
} SnapFlt;

static SnapFlt snap_flt(const Cpu * __restrict c) {
    SnapFlt s;
    memcpy(s.x, c->x, sizeof s.x);
    for (int i = 0; i < 4; i++) s.f[i] = v_getf32(&c->v[i], 0);
    return s;
}

static inline CmdRec *record_int(Cpu * __restrict c, uint32_t op, uint32_t extra) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    CmdRec * __restrict r = rec_alloc(c, &cbx->base, op, extra, false);
    memcpy(r->x, c->x + 1, sizeof r->x);
    return r;
}

static CmdRec *record_flt(Cpu * __restrict c, uint32_t op, uint32_t extra, const SnapFlt *s) {
    CmdRec * __restrict r = rec_alloc(c, cb_of_c(c, s->x[0]), op, extra, false);
    memcpy(r->x, s->x + 1, sizeof r->x);
    memcpy(r->f, s->f, sizeof r->f);
    return r;
}

static CmdRec *record_u32_array(Cpu *c, uint32_t op, int arg, uint32_t count) {
    CmdRec *r = record_int(c, op, count * 4u);
    uint32_t *dst = (uint32_t *)r->extra;
    uint64_t ga = c->x[arg];
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0; i < count; i++) dst[i] = le_ld32(src + i * 4u);
    } else if (count) {
        memset(dst, 0, count * 4u);
    }
    return r;
}

static CmdRec *record_f32_array(Cpu *c, uint32_t op, int arg, uint32_t count) {
    CmdRec *r = record_int(c, op, count * 4u);
    float *dst = (float *)r->extra;
    uint64_t ga = c->x[arg];
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0; i < count; i++) dst[i] = le_ldf32(src + i * 4u);
    } else if (count) {
        memset(dst, 0, count * 4u);
    }
    return r;
}

#define PLAIN_INT(name, op)     NVN_FN(name) { record_int(c, op, 0); }
#define PLAIN_FLT(name, op)     NVN_FN(name) { SnapFlt s = snap_flt(c); record_flt(c, op, 0, &s); }
#define PLAIN_INT_PUB(name, op) NVN_PUB_FN(name) { record_int(c, op, 0); }
#define PLAIN_FLT_PUB(name, op) NVN_PUB_FN(name) { SnapFlt s = snap_flt(c); record_flt(c, op, 0, &s); }
#define PLAIN_INT_FF(name, op)  NVN_FN(name) { NvnCmdBufEx *cbx_ = cbx_of_c(c); if (cbx_) cbx_->rec_mut_mask |= MUT_FF; record_int(c, op, 0); }
#define PLAIN_FLT_FF(name, op)  NVN_FN(name) { NvnCmdBufEx *cbx_ = cbx_of_c(c); if (cbx_) cbx_->rec_mut_mask |= MUT_FF; SnapFlt s = snap_flt(c); record_flt(c, op, 0, &s); }
#define PLAIN_FLT_FF_PUB(name, op) NVN_PUB_FN(name) { NvnCmdBufEx *cbx_ = cbx_of_c(c); if (cbx_) cbx_->rec_mut_mask |= MUT_FF; SnapFlt s = snap_flt(c); record_flt(c, op, 0, &s); }

// ================================================================== state binding (hot zero-frame paths)

static __attribute__((noinline)) void bind_prog_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb) {
    uint64_t prog_ga = c->x[1];
    uint64_t prog_host = 0ull;
    if (prog_ga) {
#if UINTPTR_MAX == 0xFFFFFFFFu
        prog_host = (uint64_t)nvn_lwbrx32(c->mem, (uint32_t)prog_ga);
#else
        prog_host = le_ld64(c->mem + (uint32_t)prog_ga);
#endif
    }
    CmdRec2 * __restrict r = (CmdRec2 *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_BIND_PROGRAM, (uint8_t)sizeof(CmdRec2), 0u,
        (uint32_t)sizeof(CmdRec2), 16u, false);
    r->x[0] = prog_host;
    r->x[1] = c->x[2];
}
NVN_HOT_PUB_FN(nvnCommandBufferBindProgram) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t prog_ga = c->x[1];
    uint64_t prog_host = 0ull;
    if (__builtin_expect(prog_ga != 0ull, 1)) {
#if UINTPTR_MAX == 0xFFFFFFFFu
        prog_host = (uint64_t)nvn_lwbrx32(c->mem, (uint32_t)prog_ga);
#else
        prog_host = le_ld64(c->mem + (uint32_t)prog_ga);
#endif
    }
    uint64_t stages = c->x[2];
    if ((cbx->ff_valid & DEDUP_PROG) &&
        cbx->last_prog == prog_host && cbx->last_prog_stages == stages) {
        return;
    }
    cbx->ff_valid        |= DEDUP_PROG;
    cbx->last_prog        = prog_host;
    cbx->last_prog_stages = stages;
    cbx->rec_mut_mask    |= MUT_PROG;
    CmdRec2 * __restrict r = (CmdRec2 *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_PROGRAM, (uint8_t)sizeof(CmdRec2), 0u,
        (uint32_t)sizeof(CmdRec2), 16u);
    if (__builtin_expect(r != NULL, 1)) {
        r->x[0] = cbx->last_prog;
        r->x[1] = c->x[2];
        return;
    }
    bind_prog_slow(c, &cbx->base);
}

// Byte-packed state objects (endian-invariant) with intra-cmdbuf dedup
static __attribute__((noinline)) void bind_blend_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb) {
    uint64_t ga = c->x[1];
    uint64_t raw = 0ull;
    if (ga) memcpy(&raw, c->mem + (uint32_t)ga, 8u);
    uint8_t * __restrict r = (uint8_t *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_BIND_BLEND, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 8u), 16u, false);
    memcpy(r + sizeof(CmdHdr), &raw, 8u);
}
NVN_HOT_PUB_FN(nvnCommandBufferBindBlendState) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t ga = c->x[1];
    uint64_t raw = 0ull;
    if (__builtin_expect(ga != 0ull, 1)) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        memcpy(&raw, src, 8u);
        uint32_t tgt = (uint32_t)(src[0] & 7u);
        uint32_t bit = 1u << tgt;
        if ((cbx->blend_valid & bit) && cbx->last_blend[tgt] == raw) return;
        cbx->blend_valid    |= bit;
        cbx->last_blend[tgt] = raw;
    } else {
        cbx->blend_valid &= ~1u;
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_BLEND, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 8u), 16u);
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), &raw, 8u);
        return;
    }
    bind_blend_slow(c, &cbx->base);
}

static __attribute__((noinline)) void bind_u32_state_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb, uint32_t op) {
    uint64_t ga = c->x[1];
    uint32_t v = 0u;
    if (ga) {
        if (op == CMD_BIND_CHANNEL_MASK) v = nvn_lwbrx32(c->mem, (uint32_t)ga);
        else memcpy(&v, c->mem + (uint32_t)ga, 4u);
    }
    uint8_t * __restrict r = (uint8_t *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)op, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 16u, false);
    memcpy(r + sizeof(CmdHdr), &v, 4u);
}
NVN_HOT_PUB_FN(nvnCommandBufferBindColorState) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t ga = c->x[1];
    uint32_t raw = 0u;
    if (__builtin_expect(ga != 0ull, 1)) {
        memcpy(&raw, c->mem + (uint32_t)ga, 4u);
        if ((cbx->ff_valid & DEDUP_COLOR) && cbx->last_color == raw) return;
        cbx->ff_valid  |= DEDUP_COLOR;
        cbx->last_color = raw;
    } else {
        cbx->ff_valid &= ~DEDUP_COLOR;
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_COLOR, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), &raw, 4u);
        return;
    }
    bind_u32_state_slow(c, &cbx->base, CMD_BIND_COLOR);
}

static __attribute__((noinline)) void bind_ds_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb) {
    uint64_t ga = c->x[1];
    uint64_t raw = 0ull;
    if (ga) memcpy(&raw, c->mem + (uint32_t)ga, 8u);
    uint8_t * __restrict r = (uint8_t *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_BIND_DEPTH_STENCIL, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 8u), 16u, false);
    memcpy(r + sizeof(CmdHdr), &raw, 8u);
}
NVN_HOT_PUB_FN(nvnCommandBufferBindDepthStencilState) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t ga = c->x[1];
    uint64_t raw = 0ull;
    if (__builtin_expect(ga != 0ull, 1)) {
        memcpy(&raw, c->mem + (uint32_t)ga, 8u);
        if ((cbx->ff_valid & DEDUP_DS) && cbx->last_ds == raw) return;
        cbx->ff_valid |= DEDUP_DS;
        cbx->last_ds   = raw;
    } else {
        cbx->ff_valid &= ~DEDUP_DS;
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_DEPTH_STENCIL, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 8u), 16u);
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), &raw, 8u);
        return;
    }
    bind_ds_slow(c, &cbx->base);
}

NVN_HOT_PUB_FN(nvnCommandBufferBindPolygonState) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t ga = c->x[1];
    uint32_t raw = 0u;
    if (__builtin_expect(ga != 0ull, 1)) {
        memcpy(&raw, c->mem + (uint32_t)ga, 4u);
        if ((cbx->ff_valid & DEDUP_POLY) && cbx->last_poly == raw) return;
        cbx->ff_valid |= DEDUP_POLY;
        cbx->last_poly = raw;
    } else {
        cbx->ff_valid &= ~DEDUP_POLY;
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_POLYGON, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), &raw, 4u);
        return;
    }
    bind_u32_state_slow(c, &cbx->base, CMD_BIND_POLYGON);
}

NVN_HOT_PUB_FN(nvnCommandBufferBindChannelMaskState) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t ga = c->x[1];
    uint32_t v = 0u;
    if (__builtin_expect(ga != 0ull, 1)) {
        v = nvn_lwbrx32(c->mem, (uint32_t)ga);
        if ((cbx->ff_valid & DEDUP_CMASK) && cbx->last_cmask == v) return;
        cbx->ff_valid  |= DEDUP_CMASK;
        cbx->last_cmask = v;
    } else {
        cbx->ff_valid &= ~DEDUP_CMASK;
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_CHANNEL_MASK, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), &v, 4u);
        return;
    }
    bind_u32_state_slow(c, &cbx->base, CMD_BIND_CHANNEL_MASK);
}

NVN_FN(nvnCommandBufferBindMultisampleState) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    NvnMultisampleStateRec ms;
    memset(&ms, 0, sizeof ms);
    uint64_t ga = c->x[1];
    if (ga) {
        const uint8_t *p = c->mem + (uint32_t)ga;
        ms.enable           = p[0x00];
        ms.samples          = le_ld32(p + 0x04);
        ms.raster_samples   = le_ld32(p + 0x08);
        ms.a2c              = p[0x0C];
        ms.a2c_dither       = p[0x0D];
        ms.cov2color        = p[0x0E];
        ms.cov2color_output = p[0x0F];
        ms.cov_mod_mode     = p[0x10];
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint8_t *r = (uint8_t *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_MULTISAMPLE,
                                          (uint8_t)sizeof(CmdHdr), 0u,
                                          (uint32_t)sizeof ms, REC_VSIZE((uint32_t)sizeof ms), false);
    memcpy(r + sizeof(CmdHdr), &ms, sizeof ms);
}

NVN_HOT_FN(nvnCommandBufferBindVertexAttribState) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint32_t count = (uint32_t)c->x[1];
    uint64_t ga    = c->x[2];
    if (__builtin_expect(count <= 16u, 1)) {
        uint32_t extra = count * 4u;
        if (__builtin_expect(ga != 0ull && count != 0u, 1)) {
            const uint8_t *src = c->mem + (uint32_t)ga;
            if ((cbx->ff_valid & DEDUP_VATTRIB) && cbx->last_nattrib == count &&
                memcmp(cbx->last_attribs_raw, src, extra) == 0) {
                return;
            }
            cbx->ff_valid     |= DEDUP_VATTRIB;
            cbx->last_nattrib  = count;
            cbx->rec_mut_mask |= MUT_VBO;
            memcpy(cbx->last_attribs_raw, src, extra);
            CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_ATTRIB,
                                                  (uint8_t)sizeof(CmdRec1), 0u,
                                                  extra, REC_VSIZE(extra), false);
            r->x[0] = (uint64_t)count;
            uint32_t *dst = (uint32_t *)((uint8_t *)r + sizeof(CmdRec1));
            const uint8_t *raw_src = (const uint8_t *)cbx->last_attribs_raw;
            for (uint32_t i = 0u; i < count; i++) dst[i] = le_ld32(raw_src + i * 4u);
            return;
        }
        if (count == 0u) {
            if ((cbx->ff_valid & DEDUP_VATTRIB) && cbx->last_nattrib == 0u) return;
            cbx->ff_valid     |= DEDUP_VATTRIB;
            cbx->last_nattrib  = 0u;
            cbx->rec_mut_mask |= MUT_VBO;
            CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_ATTRIB,
                                                  (uint8_t)sizeof(CmdRec1), 0u,
                                                  0u, REC_VSIZE(0u), false);
            r->x[0] = 0ull;
            return;
        }
        uint32_t zeros[16];
        memset(zeros, 0, extra);
        if ((cbx->ff_valid & DEDUP_VATTRIB) && cbx->last_nattrib == count &&
            memcmp(cbx->last_attribs_raw, zeros, extra) == 0) {
            return;
        }
        cbx->ff_valid     |= DEDUP_VATTRIB;
        cbx->last_nattrib  = count;
        cbx->rec_mut_mask |= MUT_VBO;
        memset(cbx->last_attribs_raw, 0, extra);
        CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_ATTRIB,
                                              (uint8_t)sizeof(CmdRec1), 0u,
                                              extra, REC_VSIZE(extra), false);
        r->x[0] = (uint64_t)count;
        memset((uint8_t *)r + sizeof(CmdRec1), 0, extra);
        return;
    }
    cbx->ff_valid     &= ~DEDUP_VATTRIB;
    cbx->rec_mut_mask |= MUT_VBO;
    uint32_t extra = count * 4u;
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_ATTRIB,
                                          (uint8_t)sizeof(CmdRec1), 0u,
                                          extra, REC_VSIZE(extra), false);
    r->x[0] = (uint64_t)count;
    uint32_t *dst = (uint32_t *)((uint8_t *)r + sizeof(CmdRec1));
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0; i < count; i++) dst[i] = le_ld32(src + i * 4u);
    } else if (count) {
        memset(dst, 0, extra);
    }
}
NVN_HOT_FN(nvnCommandBufferBindVertexStreamState) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint32_t n     = (uint32_t)c->x[1];
    uint64_t ga    = c->x[2];
    if (__builtin_expect(n <= 16u, 1)) {
        uint32_t count = n * 2u;
        uint32_t extra = count * 4u;
        if (__builtin_expect(ga != 0ull && count != 0u, 1)) {
            const uint8_t *src = c->mem + (uint32_t)ga;
            if ((cbx->ff_valid & DEDUP_VSTREAM) && cbx->last_nstream == n &&
                memcmp(cbx->last_streams_raw, src, extra) == 0) {
                return;
            }
            cbx->ff_valid     |= DEDUP_VSTREAM;
            cbx->last_nstream  = n;
            cbx->rec_mut_mask |= MUT_VBO;
            memcpy(cbx->last_streams_raw, src, extra);
            CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_STREAM,
                                                  (uint8_t)sizeof(CmdRec1), 0u,
                                                  extra, REC_VSIZE(extra), false);
            r->x[0] = (uint64_t)n;
            uint32_t *dst = (uint32_t *)((uint8_t *)r + sizeof(CmdRec1));
            const uint8_t *raw_src = (const uint8_t *)cbx->last_streams_raw;
            for (uint32_t i = 0u; i < count; i++) dst[i] = le_ld32(raw_src + i * 4u);
            return;
        }
        if (count == 0u) {
            if ((cbx->ff_valid & DEDUP_VSTREAM) && cbx->last_nstream == 0u) return;
            cbx->ff_valid     |= DEDUP_VSTREAM;
            cbx->last_nstream  = 0u;
            cbx->rec_mut_mask |= MUT_VBO;
            CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_STREAM,
                                                  (uint8_t)sizeof(CmdRec1), 0u,
                                                  0u, REC_VSIZE(0u), false);
            r->x[0] = 0ull;
            return;
        }
        uint32_t zeros[32];
        memset(zeros, 0, extra);
        if ((cbx->ff_valid & DEDUP_VSTREAM) && cbx->last_nstream == n &&
            memcmp(cbx->last_streams_raw, zeros, extra) == 0) {
            return;
        }
        cbx->ff_valid     |= DEDUP_VSTREAM;
        cbx->last_nstream  = n;
        cbx->rec_mut_mask |= MUT_VBO;
        memset(cbx->last_streams_raw, 0, extra);
        CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_STREAM,
                                              (uint8_t)sizeof(CmdRec1), 0u,
                                              extra, REC_VSIZE(extra), false);
        r->x[0] = (uint64_t)n;
        memset((uint8_t *)r + sizeof(CmdRec1), 0, extra);
        return;
    }
    cbx->ff_valid     &= ~DEDUP_VSTREAM;
    cbx->rec_mut_mask |= MUT_VBO;
    uint32_t count = n * 2u;
    uint32_t extra = count * 4u;
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_STREAM,
                                          (uint8_t)sizeof(CmdRec1), 0u,
                                          extra, REC_VSIZE(extra), false);
    r->x[0] = (uint64_t)n;
    uint32_t *dst = (uint32_t *)((uint8_t *)r + sizeof(CmdRec1));
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0; i < count; i++) dst[i] = le_ld32(src + i * 4u);
    } else if (count) {
        memset(dst, 0, extra);
    }
}

NVN_HOT_FN(nvnCommandBufferBindVertexBuffers) {
    uint32_t first = (uint32_t)c->x[1];
    uint32_t count = (uint32_t)c->x[2];
    if (__builtin_expect(count == 0u, 0)) return;
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t base = c->x[3];
    if (__builtin_expect(first < 16u && count <= 16u - first, 1)) {
        NvnBufRange tmp[16];
        bool all_same = true;
        if (__builtin_expect(base != 0ull, 1)) {
            const uint8_t * __restrict src = c->mem + (uint32_t)base;
            for (uint32_t i = 0; i < count; i++) {
                uint32_t sl   = first + i;
                uint64_t addr = le_ld64(src + i * 16u + 0u);
                uint64_t sz   = le_ld64(src + i * 16u + 8u);
                tmp[i].address = addr;
                tmp[i].size    = sz;
                uint32_t hi   = (uint32_t)(addr >> 32) | (uint32_t)(sz >> 32);
                uint32_t bit  = 1u << sl;
                if (__builtin_expect(hi == 0u, 1)) {
                    uint32_t a32 = (uint32_t)addr, z32 = (uint32_t)sz;
                    if (!(cbx->vbo_valid & bit) || cbx->vbo_addr[sl] != a32 || cbx->vbo_size[sl] != z32) {
                        all_same = false;
                        cbx->vbo_valid    |= bit;
                        cbx->vbo_addr[sl]  = a32;
                        cbx->vbo_size[sl]  = z32;
                    }
                } else {
                    all_same = false;
                    cbx->vbo_valid &= ~bit;
                }
            }
        } else {
            for (uint32_t i = 0; i < count; i++) {
                uint32_t sl  = first + i;
                uint32_t bit = 1u << sl;
                tmp[i].address = 0ull;
                tmp[i].size    = 0ull;
                if (!(cbx->vbo_valid & bit) || cbx->vbo_addr[sl] != 0u || cbx->vbo_size[sl] != 0u) {
                    all_same = false;
                    cbx->vbo_valid    |= bit;
                    cbx->vbo_addr[sl]  = 0u;
                    cbx->vbo_size[sl]  = 0u;
                }
            }
        }
        if (all_same) return;
        cbx->rec_mut_mask |= MUT_VBO;
        uint32_t extra = count * (uint32_t)sizeof(NvnBufRange);
        CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr(
            c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
            extra, REC_VSIZE(extra), false);
        r->a = 0u;
        r->b = (uint16_t)first;
        r->c = count;
        memcpy((uint8_t *)r + sizeof(CmdBindRec), tmp, extra);
        return;
    }
    cbx->rec_mut_mask |= MUT_VBO;
    for (uint32_t i = 0; i < count && (first + i) < 16u; i++) {
        cbx->vbo_valid &= ~(1u << (first + i));
    }
    uint32_t extra = count * (uint32_t)sizeof(NvnBufRange);
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(
        c, &cbx->base, (uint16_t)CMD_BIND_VERTEX_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        extra, REC_VSIZE(extra), false);
    r->a = 0u;
    r->b = clamp_u16(c->x[1]);
    r->c = count;
    NvnBufRange *dst = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
    if (base) {
        const uint8_t *src = c->mem + (uint32_t)base;
        for (uint32_t i = 0; i < count; i++) {
            dst[i].address = le_ld64(src + i * 16u + 0u);
            dst[i].size    = le_ld64(src + i * 16u + 8u);
        }
    } else {
        memset(dst, 0, extra);
    }
}

static __attribute__((noinline)) void bind_vbo_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_BIND_VERTEX_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)), false);
    r->a = 0u;
    r->b = clamp_u16(c->x[1]);
    r->c = 1u;
    NvnBufRange *br = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
    br->address = c->x[2];
    br->size    = c->x[3];
}
NVN_HOT_PUB_FN(nvnCommandBufferBindVertexBuffer) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint32_t idx_hi = (uint32_t)(c->x[1] >> 32);
    uint32_t idx_lo = (uint32_t)c->x[1];
    if (__builtin_expect(idx_hi == 0u && idx_lo < 16u, 1)) {
        uint32_t bit = 1u << idx_lo;
        uint32_t hi  = (uint32_t)(c->x[2] >> 32) | (uint32_t)(c->x[3] >> 32);
        if (__builtin_expect(hi == 0u, 1)) {
            uint32_t a32 = (uint32_t)c->x[2];
            uint32_t z32 = (uint32_t)c->x[3];
            if ((cbx->vbo_valid & bit) && cbx->vbo_addr[idx_lo] == a32 && cbx->vbo_size[idx_lo] == z32) {
                return;
            }
            cbx->vbo_valid       |= bit;
            cbx->vbo_addr[idx_lo] = a32;
            cbx->vbo_size[idx_lo] = z32;
        } else {
            cbx->vbo_valid &= ~bit;
        }
    }
    cbx->rec_mut_mask |= MUT_VBO;
#ifdef __WIIU__
    __asm__ __volatile__("" ::: "memory");
#endif
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_VERTEX_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)));
    if (__builtin_expect(r != NULL, 1)) {
        r->a = 0u;
        r->b = clamp_u16(c->x[1]);
        r->c = 1u;
        copy_u64_words((uint32_t *)((uint8_t *)r + sizeof(CmdBindRec)), (const uint32_t *)&c->x[2], 2u);
        return;
    }
    bind_vbo_slow(c, &cbx->base);
}

NVN_HOT_FN(nvnCommandBufferBindUniformBuffers) {
    uint64_t stg64 = c->x[1];
    uint32_t first = (uint32_t)c->x[2];
    uint32_t count = (uint32_t)c->x[3];
    if (__builtin_expect(count == 0u, 0)) return;
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t base = c->x[4];
    if (__builtin_expect((uint32_t)(stg64 >> 32) == 0u && (uint32_t)stg64 < 2u, 1)) {
        uint32_t s = (uint32_t)stg64;
        if (__builtin_expect(first < 16u && count <= 16u - first, 1)) {
            NvnBufRange tmp[16];
            uint32_t chg_lo = count;
            uint32_t chg_hi = 0u;
            if (__builtin_expect(base != 0ull, 1)) {
                const uint8_t * __restrict src = c->mem + (uint32_t)base;
                for (uint32_t i = 0; i < count; i++) {
                    uint32_t sl   = first + i;
                    uint64_t addr = le_ld64(src + i * 16u + 0u);
                    uint64_t sz   = le_ld64(src + i * 16u + 8u);
                    tmp[i].address = addr;
                    tmp[i].size    = sz;
                    uint32_t hi   = (uint32_t)(addr >> 32) | (uint32_t)(sz >> 32);
                    uint32_t bit  = 1u << sl;
                    if (__builtin_expect(hi == 0u, 1)) {
                        uint32_t a32 = (uint32_t)addr, z32 = (uint32_t)sz;
                        if (!(cbx->ubo_valid[s] & bit) ||
                            cbx->ubo_addr[s][sl] != a32 || cbx->ubo_size[s][sl] != z32) {
                            if (i < chg_lo) chg_lo = i;
                            chg_hi = i;
                            cbx->ubo_valid[s]   |= bit;
                            cbx->ubo_addr[s][sl] = a32;
                            cbx->ubo_size[s][sl] = z32;
                        }
                    } else {
                        if (i < chg_lo) chg_lo = i;
                        chg_hi = i;
                        cbx->ubo_valid[s] &= ~bit;
                    }
                }
            } else {
                for (uint32_t i = 0; i < count; i++) {
                    uint32_t sl  = first + i;
                    uint32_t bit = 1u << sl;
                    tmp[i].address = 0ull;
                    tmp[i].size    = 0ull;
                    if (!(cbx->ubo_valid[s] & bit) ||
                        cbx->ubo_addr[s][sl] != 0u || cbx->ubo_size[s][sl] != 0u) {
                        if (i < chg_lo) chg_lo = i;
                        chg_hi = i;
                        cbx->ubo_valid[s]   |= bit;
                        cbx->ubo_addr[s][sl] = 0u;
                        cbx->ubo_size[s][sl] = 0u;
                    }
                }
            }
            if (chg_lo == count) return;
            cbx->rec_mut_mask |= MUT_UBO;
            uint32_t emit_cnt = chg_hi - chg_lo + 1u;
            uint32_t extra = emit_cnt * (uint32_t)sizeof(NvnBufRange);
            CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr(
                c, &cbx->base, (uint16_t)CMD_BIND_UNIFORM_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
                extra, REC_VSIZE(extra), false);
            r->a = (uint16_t)s;
            r->b = (uint16_t)(first + chg_lo);
            r->c = emit_cnt;
            memcpy((uint8_t *)r + sizeof(CmdBindRec), &tmp[chg_lo], extra);
            return;
        }
        for (uint32_t i = 0; i < count && (first + i) < 16u; i++) {
            cbx->ubo_valid[s] &= ~(1u << (first + i));
        }
    }
    cbx->rec_mut_mask |= MUT_UBO;
    uint32_t extra = count * (uint32_t)sizeof(NvnBufRange);
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(
        c, &cbx->base, (uint16_t)CMD_BIND_UNIFORM_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        extra, REC_VSIZE(extra), false);
    r->a = clamp_u16(c->x[1]);
    r->b = clamp_u16(c->x[2]);
    r->c = count;
    NvnBufRange *dst = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
    if (base) {
        const uint8_t *src = c->mem + (uint32_t)base;
        for (uint32_t i = 0; i < count; i++) {
            dst[i].address = le_ld64(src + i * 16u + 0u);
            dst[i].size    = le_ld64(src + i * 16u + 8u);
        }
    } else {
        memset(dst, 0, extra);
    }
}

static __attribute__((noinline)) void bind_ubo_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_BIND_UNIFORM_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)), false);
    r->a = clamp_u16(c->x[1]);
    r->b = clamp_u16(c->x[2]);
    r->c = 1u;
    NvnBufRange *br = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
    br->address = c->x[3];
    br->size    = c->x[4];
}
NVN_HOT_PUB_FN(nvnCommandBufferBindUniformBuffer) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint32_t s_hi = (uint32_t)(c->x[1] >> 32) | (uint32_t)(c->x[2] >> 32);
    uint32_t s    = (uint32_t)c->x[1];
    uint32_t i    = (uint32_t)c->x[2];
    if (__builtin_expect(s_hi == 0u && s < 2u && i < 16u, 1)) {
        uint32_t bit = 1u << i;
        uint32_t hi  = (uint32_t)(c->x[3] >> 32) | (uint32_t)(c->x[4] >> 32);
        if (__builtin_expect(hi == 0u, 1)) {
            uint32_t a32 = (uint32_t)c->x[3];
            uint32_t z32 = (uint32_t)c->x[4];
            if ((cbx->ubo_valid[s] & bit) &&
                cbx->ubo_addr[s][i] == a32 && cbx->ubo_size[s][i] == z32) {
                return;
            }
            cbx->ubo_valid[s]  |= bit;
            cbx->ubo_addr[s][i] = a32;
            cbx->ubo_size[s][i] = z32;
        } else {
            cbx->ubo_valid[s] &= ~bit;
        }
    }
    cbx->rec_mut_mask |= MUT_UBO;
#ifdef __WIIU__
    __asm__ __volatile__("" ::: "memory");
#endif
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_UNIFORM_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)));
    if (__builtin_expect(r != NULL, 1)) {
        r->a = clamp_u16(c->x[1]);
        r->b = clamp_u16(c->x[2]);
        r->c = 1u;
        copy_u64_words((uint32_t *)((uint8_t *)r + sizeof(CmdBindRec)), (const uint32_t *)&c->x[3], 2u);
        return;
    }
    bind_ubo_slow(c, &cbx->base);
}

NVN_FN(nvnCommandBufferBindStorageBuffers) {
    uint32_t count = (uint32_t)A(3);
    if (__builtin_expect(count == 0u, 0)) return;
    NvnCmdBufEx *cbx = cbx_of_c(c);
    uint32_t extra = count * (uint32_t)sizeof(NvnBufRange);
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(
        c, &cbx->base, (uint16_t)CMD_BIND_STORAGE_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        extra, REC_VSIZE(extra), false);
    r->a = clamp_u16(c->x[1]);
    r->b = clamp_u16(c->x[2]);
    r->c = count;
    NvnBufRange *dst = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
    uint64_t base = c->x[4];
    if (base) {
        const uint8_t *src = c->mem + (uint32_t)base;
        for (uint32_t i = 0; i < count; i++) {
            dst[i].address = le_ld64(src + i * 16u + 0u);
            dst[i].size    = le_ld64(src + i * 16u + 8u);
        }
    } else {
        memset(dst, 0, extra);
    }
}
static __attribute__((noinline)) void bind_ssbo_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_BIND_STORAGE_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)), false);
    r->a = clamp_u16(c->x[1]);
    r->b = clamp_u16(c->x[2]);
    r->c = 1u;
    NvnBufRange *br = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
    br->address = c->x[3];
    br->size    = c->x[4];
}
NVN_FN(nvnCommandBufferBindStorageBuffer) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_STORAGE_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)));
    if (__builtin_expect(r != NULL, 1)) {
        r->a = clamp_u16(c->x[1]);
        r->b = clamp_u16(c->x[2]);
        r->c = 1u;
        NvnBufRange *br = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
        br->address = c->x[3];
        br->size    = c->x[4];
        return;
    }
    bind_ssbo_slow(c, &cbx->base);
}

static ACNH_HOT void bind_textures_common(Cpu * __restrict c) {
    uint64_t stg64 = c->x[1];
    uint32_t first = (uint32_t)c->x[2];
    uint32_t count = (uint32_t)c->x[3];
    if (__builtin_expect(count == 0u, 0)) return;
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t base = c->x[4];
    if (__builtin_expect((uint32_t)(stg64 >> 32) == 0u && (uint32_t)stg64 < 2u, 1)) {
        uint32_t s = (uint32_t)stg64;
        if (__builtin_expect(first < 32u && count <= 32u - first, 1)) {
            uint64_t tmp[32];
            uint32_t chg_lo = count;
            uint32_t chg_hi = 0u;
            if (__builtin_expect(base != 0ull, 1)) {
                const uint8_t * __restrict src = c->mem + (uint32_t)base;
                for (uint32_t i = 0; i < count; i++) {
                    uint32_t sl  = first + i;
                    uint64_t h   = le_ld64(src + i * 8u);
                    tmp[i]       = h;
                    uint32_t bit = 1u << sl;
                    if (!(cbx->tex_valid[s] & bit) || cbx->tex_handle[s][sl] != h) {
                        if (i < chg_lo) chg_lo = i;
                        chg_hi = i;
                        cbx->tex_valid[s]     |= bit;
                        cbx->tex_handle[s][sl] = h;
                    }
                }
            } else {
                for (uint32_t i = 0; i < count; i++) {
                    uint32_t sl  = first + i;
                    uint32_t bit = 1u << sl;
                    tmp[i]       = 0ull;
                    if (!(cbx->tex_valid[s] & bit) || cbx->tex_handle[s][sl] != 0ull) {
                        if (i < chg_lo) chg_lo = i;
                        chg_hi = i;
                        cbx->tex_valid[s]     |= bit;
                        cbx->tex_handle[s][sl] = 0ull;
                    }
                }
            }
            if (chg_lo == count) return;
            cbx->rec_mut_mask |= MUT_TEX;
            uint32_t emit_cnt = chg_hi - chg_lo + 1u;
            uint32_t extra = emit_cnt * 8u;
            CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr(
                c, &cbx->base, (uint16_t)CMD_BIND_TEXTURES, (uint8_t)sizeof(CmdBindRec), 0u,
                extra, REC_VSIZE(extra), false);
            r->a = (uint16_t)s;
            r->b = (uint16_t)(first + chg_lo);
            r->c = emit_cnt;
            memcpy((uint8_t *)r + sizeof(CmdBindRec), &tmp[chg_lo], extra);
            return;
        }
        for (uint32_t i = 0; i < count && (first + i) < 32u; i++) {
            cbx->tex_valid[s] &= ~(1u << (first + i));
        }
    }
    cbx->rec_mut_mask |= MUT_TEX;
    uint32_t extra = count * 8u;
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(
        c, &cbx->base, (uint16_t)CMD_BIND_TEXTURES, (uint8_t)sizeof(CmdBindRec), 0u,
        extra, REC_VSIZE(extra), false);
    r->a = clamp_u16(c->x[1]);
    r->b = clamp_u16(c->x[2]);
    r->c = count;
    uint64_t *dst = (uint64_t *)((uint8_t *)r + sizeof(CmdBindRec));
    if (base) {
        const uint8_t *src = c->mem + (uint32_t)base;
        for (uint32_t i = 0; i < count; i++) dst[i] = le_ld64(src + i * 8u);
    } else {
        memset(dst, 0, extra);
    }
}

static __attribute__((noinline)) void bind_tex_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_BIND_TEXTURES, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 8u), REC_VSIZE(8u), false);
    r->a = clamp_u16(c->x[1]);
    r->b = clamp_u16(c->x[2]);
    r->c = 1u;
    uint64_t h = c->x[3];
    memcpy((uint8_t *)r + sizeof(CmdBindRec), &h, 8u);
}

static inline void bind_texture_single(Cpu * __restrict c) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint32_t s_hi = (uint32_t)(c->x[1] >> 32) | (uint32_t)(c->x[2] >> 32);
    uint32_t s    = (uint32_t)c->x[1];
    uint32_t i    = (uint32_t)c->x[2];
    if (__builtin_expect(s_hi == 0u && s < 2u && i < 32u, 1)) {
        uint64_t h   = c->x[3];
        uint32_t bit = 1u << i;
        if ((cbx->tex_valid[s] & bit) && cbx->tex_handle[s][i] == h) {
            return;
        }
        cbx->tex_valid[s]    |= bit;
        cbx->tex_handle[s][i] = h;
    }
    cbx->rec_mut_mask |= MUT_TEX;
#ifdef __WIIU__
    __asm__ __volatile__("" ::: "memory");
#endif
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_TEXTURES, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 8u), REC_VSIZE(8u));
    if (__builtin_expect(r != NULL, 1)) {
        r->a = clamp_u16(c->x[1]);
        r->b = clamp_u16(c->x[2]);
        r->c = 1u;
        copy_u64_words((uint32_t *)((uint8_t *)r + sizeof(CmdBindRec)), (const uint32_t *)&c->x[3], 1u);
        return;
    }
    bind_tex_slow(c, &cbx->base);
}

NVN_HOT_FN(nvnCommandBufferBindTextures)         { bind_textures_common(c); }
NVN_HOT_PUB_FN(nvnCommandBufferBindTexture)      { bind_texture_single(c); }
NVN_FN(nvnCommandBufferBindSeparateTextures)     { bind_textures_common(c); }
NVN_FN(nvnCommandBufferBindSeparateTexture)      { bind_texture_single(c); }

NVN_FN(nvnCommandBufferBindImages) {
    uint32_t count = (uint32_t)A(3);
    NvnCmdBufEx *cbx = cbx_of_c(c);
    uint32_t extra = count * 8u;
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(
        c, &cbx->base, (uint16_t)CMD_BIND_IMAGES, (uint8_t)sizeof(CmdBindRec), 0u,
        extra, REC_VSIZE(extra), false);
    r->a = clamp_u16(c->x[1]);
    r->b = clamp_u16(c->x[2]);
    r->c = count;
    uint64_t *dst = (uint64_t *)((uint8_t *)r + sizeof(CmdBindRec));
    uint64_t ga = c->x[4];
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0; i < count; i++) dst[i] = le_ld64(src + i * 8u);
    } else if (count) {
        memset(dst, 0, extra);
    }
}
NVN_FN(nvnCommandBufferBindImage) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(
        c, &cbx->base, (uint16_t)CMD_BIND_IMAGES, (uint8_t)sizeof(CmdBindRec), 0u,
        8u, REC_VSIZE(8u), false);
    r->a = clamp_u16(c->x[1]);
    r->b = clamp_u16(c->x[2]);
    r->c = 1u;
    memcpy((uint8_t *)r + sizeof(CmdBindRec), &c->x[3], 8u);
}

NVN_FN(nvnCommandBufferBindSeparateSamplers)          { (void)c; }
NVN_FN(nvnCommandBufferBindSeparateSampler)           { (void)c; }
NVN_FN(nvnCommandBufferBindTransformFeedbackBuffers)  { (void)c; }
NVN_FN(nvnCommandBufferBindTransformFeedbackBuffer)   { (void)c; }
NVN_FN(nvnCommandBufferBindCoverageModulationTable)   { (void)c; }

NVN_PUB_FN(nvnCommandBufferSetTexturePool) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    uint64_t hp = (uint64_t)(uintptr_t)HOST(NvnDescPool, c->x[1]);
    if ((cbx->ff_valid & DEDUP_TEX_POOL) && cbx->last_tex_pool == hp) return;
    cbx->ff_valid      |= DEDUP_TEX_POOL;
    cbx->last_tex_pool  = hp;
    cbx->tex_valid[0]   = 0u;
    cbx->tex_valid[1]   = 0u;
    cbx->rec_mut_mask  |= MUT_TEX;
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_TEXTURE_POOL,
                                          (uint8_t)sizeof(CmdRec1), 0u, 0u, 16u, false);
    r->x[0] = hp;
}
NVN_PUB_FN(nvnCommandBufferSetSamplerPool) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    uint64_t hp = (uint64_t)(uintptr_t)HOST(NvnDescPool, c->x[1]);
    if ((cbx->ff_valid & DEDUP_SMP_POOL) && cbx->last_smp_pool == hp) return;
    cbx->ff_valid      |= DEDUP_SMP_POOL;
    cbx->last_smp_pool  = hp;
    cbx->tex_valid[0]   = 0u;
    cbx->tex_valid[1]   = 0u;
    cbx->rec_mut_mask  |= MUT_TEX;
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_SAMPLER_POOL,
                                          (uint8_t)sizeof(CmdRec1), 0u, 0u, 16u, false);
    r->x[0] = hp;
}

// SetRenderTargets(cmd, n, colors[], colorViews[], depth, depthView) — compact variable-length encoding
NVN_PUB_FN(nvnCommandBufferSetRenderTargets) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    int n = (int)c->x[1];
    if (n < 0) n = 0;
    if (n > 8) n = 8;
    NvnTexture    *ptrs[9];
    NvnTextureView views[9];
    uint16_t       view_mask = 0u;
    uint32_t       n_views   = 0u;
    uint64_t       colors_ga = c->x[2];
    uint64_t       views_ga  = c->x[3];
    for (int i = 0; i < n; i++) {
        uint64_t ctex_ga = colors_ga ? g_ld64(colors_ga + (uint64_t)i * 8ull) : 0ull;
        ptrs[i] = ctex_ga ? HOST(NvnTexture, ctex_ga) : NULL;
        uint64_t v_ga = views_ga ? g_ld64(views_ga + (uint64_t)i * 8ull) : 0ull;
        if (v_ga) {
            view_mask |= (uint16_t)(1u << i);
            nvn_read_texture_view(v_ga, &views[n_views]);
            nvn_texture_note_view(ptrs[i], &views[n_views]);
            n_views++;
        }
    }
    NvnTexture *depth = c->x[4] ? HOST(NvnTexture, c->x[4]) : NULL;
    uint8_t has_depth = (depth != NULL || c->x[5] != 0ull) ? 1u : 0u;
    if (has_depth) {
        ptrs[n] = depth;
        if (c->x[5]) {
            view_mask |= (uint16_t)(1u << 8);
            nvn_read_texture_view(c->x[5], &views[n_views]);
            nvn_texture_note_view(depth, &views[n_views]);
            n_views++;
        }
    }
    uint32_t n_ptrs    = (uint32_t)n + (uint32_t)has_depth;
    uint32_t ptr_bytes = n_ptrs * (uint32_t)sizeof(NvnTexture *);
    uint32_t views_off = (ptr_bytes + 3u) & ~3u;
    uint32_t extra     = views_off + n_views * (uint32_t)sizeof(NvnTextureView);
    uint32_t vsize     = 32u + n_ptrs * 16u;
    CmdRtRec *r = (CmdRtRec *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_RENDER_TARGETS,
                                            (uint8_t)sizeof(CmdRtRec), (uint8_t)n,
                                            extra, vsize, false);
    r->view_mask = view_mask;
    r->has_depth = has_depth;
    r->pad0      = 0u;
    r->pad1      = 0u;
    uint8_t *payload = (uint8_t *)r + sizeof(CmdRtRec);
    if (ptr_bytes) memcpy(payload, ptrs, ptr_bytes);
    if (n_views)   memcpy(payload + views_off, views, n_views * sizeof(NvnTextureView));
}

// Viewports / scissors / depth ranges (Wave Q11 3: shadow state dedup + leaf rec_try_hdr_fast!)
static __attribute__((noinline)) void set_vp_1_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                                    const uint32_t vb[4]) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_SET_VIEWPORTS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 16u), REC_VSIZE(16u), false);
    r->a = 0u;
    r->b = 0u;
    r->c = 1u;
    memcpy((uint8_t *)r + sizeof(CmdBindRec), vb, 16u);
}
NVN_HOT_FN(nvnCommandBufferSetViewports) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t first64 = c->x[1];
    uint32_t count   = (uint32_t)A(2);
    uint64_t ga      = c->x[3];
    if (__builtin_expect(first64 == 0ull && count == 1u, 1)) {
        uint32_t vb[4];
        if (__builtin_expect(ga != 0ull, 1)) {
            const uint8_t * __restrict src = c->mem + (uint32_t)ga;
            vb[0] = le_ld32(src +  0u);
            vb[1] = le_ld32(src +  4u);
            vb[2] = le_ld32(src +  8u);
            vb[3] = le_ld32(src + 12u);
        } else {
            vb[0] = vb[1] = vb[2] = vb[3] = 0u;
        }
        if ((cbx->ff_valid & DEDUP_VP) &&
            cbx->last_vp_bits[0] == vb[0] && cbx->last_vp_bits[1] == vb[1] &&
            cbx->last_vp_bits[2] == vb[2] && cbx->last_vp_bits[3] == vb[3]) {
            return;
        }
        cbx->ff_valid        |= DEDUP_VP;
        cbx->last_vp_bits[0]  = vb[0];
        cbx->last_vp_bits[1]  = vb[1];
        cbx->last_vp_bits[2]  = vb[2];
        cbx->last_vp_bits[3]  = vb[3];
        cbx->rec_mut_mask    |= MUT_FF;
        CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
            &cbx->base, (uint16_t)CMD_SET_VIEWPORTS, (uint8_t)sizeof(CmdBindRec), 0u,
            REC_SIZE_H(sizeof(CmdBindRec), 16u), REC_VSIZE(16u));
        if (__builtin_expect(r != NULL, 1)) {
            r->a = 0u;
            r->b = 0u;
            r->c = 1u;
            memcpy((uint8_t *)r + sizeof(CmdBindRec), vb, 16u);
            return;
        }
        set_vp_1_slow(c, &cbx->base, vb);
        return;
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint32_t nfloats = count * 4u;
    uint32_t extra = nfloats * 4u;
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_VIEWPORTS,
                                                (uint8_t)sizeof(CmdBindRec), 0u,
                                                extra, REC_VSIZE(extra), false);
    r->a = 0u;
    r->b = clamp_u16(first64);
    r->c = count;
    uint32_t *dst = (uint32_t *)((uint8_t *)r + sizeof(CmdBindRec));
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0; i < nfloats; i++) dst[i] = le_ld32(src + i * 4u);
    } else if (extra) {
        memset(dst, 0, extra);
    }
    if (first64 == 0ull && count > 0u) {
        cbx->ff_valid       |= DEDUP_VP;
        cbx->last_vp_bits[0] = dst[0];
        cbx->last_vp_bits[1] = dst[1];
        cbx->last_vp_bits[2] = dst[2];
        cbx->last_vp_bits[3] = dst[3];
    }
}
NVN_HOT_FN(nvnCommandBufferSetViewport) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    float v[4] = {
        (float)(int32_t)c->x[1], (float)(int32_t)c->x[2],
        (float)(int32_t)c->x[3], (float)(int32_t)c->x[4]
    };
    uint32_t vb[4];
    memcpy(vb, v, 16u);
    if ((cbx->ff_valid & DEDUP_VP) &&
        cbx->last_vp_bits[0] == vb[0] && cbx->last_vp_bits[1] == vb[1] &&
        cbx->last_vp_bits[2] == vb[2] && cbx->last_vp_bits[3] == vb[3]) {
        return;
    }
    cbx->ff_valid        |= DEDUP_VP;
    cbx->last_vp_bits[0]  = vb[0];
    cbx->last_vp_bits[1]  = vb[1];
    cbx->last_vp_bits[2]  = vb[2];
    cbx->last_vp_bits[3]  = vb[3];
    cbx->rec_mut_mask    |= MUT_FF;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_VIEWPORTS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 16u), REC_VSIZE(16u));
    if (__builtin_expect(r != NULL, 1)) {
        r->a = 0u;
        r->b = 0u;
        r->c = 1u;
        memcpy((uint8_t *)r + sizeof(CmdBindRec), vb, 16u);
        return;
    }
    set_vp_1_slow(c, &cbx->base, vb);
}
static __attribute__((noinline)) void set_scissor_1_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                                         const int32_t sv[4]) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_SET_SCISSORS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 16u), REC_VSIZE(16u), false);
    r->a = 0u;
    r->b = 0u;
    r->c = 1u;
    memcpy((uint8_t *)r + sizeof(CmdBindRec), sv, 16u);
}
NVN_HOT_FN(nvnCommandBufferSetScissors) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t first64 = c->x[1];
    uint32_t count   = (uint32_t)A(2);
    uint64_t ga      = c->x[3];
    if (__builtin_expect(first64 == 0ull && count == 1u, 1)) {
        int32_t sv[4];
        if (__builtin_expect(ga != 0ull, 1)) {
            const uint8_t * __restrict src = c->mem + (uint32_t)ga;
            sv[0] = (int32_t)le_ld32(src +  0u);
            sv[1] = (int32_t)le_ld32(src +  4u);
            sv[2] = (int32_t)le_ld32(src +  8u);
            sv[3] = (int32_t)le_ld32(src + 12u);
        } else {
            sv[0] = sv[1] = sv[2] = sv[3] = 0;
        }
        if ((cbx->ff_valid & DEDUP_SCISSOR) &&
            cbx->last_scissor[0] == sv[0] && cbx->last_scissor[1] == sv[1] &&
            cbx->last_scissor[2] == sv[2] && cbx->last_scissor[3] == sv[3]) {
            return;
        }
        cbx->ff_valid        |= DEDUP_SCISSOR;
        cbx->last_scissor[0]  = sv[0];
        cbx->last_scissor[1]  = sv[1];
        cbx->last_scissor[2]  = sv[2];
        cbx->last_scissor[3]  = sv[3];
        cbx->rec_mut_mask    |= MUT_FF;
        CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
            &cbx->base, (uint16_t)CMD_SET_SCISSORS, (uint8_t)sizeof(CmdBindRec), 0u,
            REC_SIZE_H(sizeof(CmdBindRec), 16u), REC_VSIZE(16u));
        if (__builtin_expect(r != NULL, 1)) {
            r->a = 0u;
            r->b = 0u;
            r->c = 1u;
            memcpy((uint8_t *)r + sizeof(CmdBindRec), sv, 16u);
            return;
        }
        set_scissor_1_slow(c, &cbx->base, sv);
        return;
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint32_t nwords = count * 4u;
    uint32_t extra = nwords * 4u;
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_SCISSORS,
                                                (uint8_t)sizeof(CmdBindRec), 0u,
                                                extra, REC_VSIZE(extra), false);
    r->a = 0u;
    r->b = clamp_u16(first64);
    r->c = count;
    uint32_t *dst = (uint32_t *)((uint8_t *)r + sizeof(CmdBindRec));
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0; i < nwords; i++) dst[i] = le_ld32(src + i * 4u);
    } else if (extra) {
        memset(dst, 0, extra);
    }
    if (first64 == 0ull && count > 0u) {
        cbx->ff_valid       |= DEDUP_SCISSOR;
        cbx->last_scissor[0] = (int32_t)dst[0];
        cbx->last_scissor[1] = (int32_t)dst[1];
        cbx->last_scissor[2] = (int32_t)dst[2];
        cbx->last_scissor[3] = (int32_t)dst[3];
    }
}
NVN_HOT_FN(nvnCommandBufferSetScissor) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    int32_t sv[4] = { (int32_t)c->x[1], (int32_t)c->x[2], (int32_t)c->x[3], (int32_t)c->x[4] };
    if ((cbx->ff_valid & DEDUP_SCISSOR) &&
        cbx->last_scissor[0] == sv[0] && cbx->last_scissor[1] == sv[1] &&
        cbx->last_scissor[2] == sv[2] && cbx->last_scissor[3] == sv[3]) {
        return;
    }
    cbx->ff_valid        |= DEDUP_SCISSOR;
    cbx->last_scissor[0]  = sv[0];
    cbx->last_scissor[1]  = sv[1];
    cbx->last_scissor[2]  = sv[2];
    cbx->last_scissor[3]  = sv[3];
    cbx->rec_mut_mask    |= MUT_FF;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_SCISSORS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 16u), REC_VSIZE(16u));
    if (__builtin_expect(r != NULL, 1)) {
        r->a = 0u;
        r->b = 0u;
        r->c = 1u;
        memcpy((uint8_t *)r + sizeof(CmdBindRec), sv, 16u);
        return;
    }
    set_scissor_1_slow(c, &cbx->base, sv);
}
static __attribute__((noinline)) void set_depth_range_1_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                                             const uint32_t db[2]) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_SET_DEPTH_RANGES, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 8u), REC_VSIZE(8u), false);
    r->a = 0u;
    r->b = 0u;
    r->c = 1u;
    memcpy((uint8_t *)r + sizeof(CmdBindRec), db, 8u);
}
NVN_HOT_FN(nvnCommandBufferSetDepthRanges) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint64_t first64 = c->x[1];
    uint32_t count   = (uint32_t)A(2);
    uint64_t ga      = c->x[3];
    if (__builtin_expect(first64 == 0ull && count == 1u, 1)) {
        uint32_t db[2];
        if (__builtin_expect(ga != 0ull, 1)) {
            const uint8_t * __restrict src = c->mem + (uint32_t)ga;
            db[0] = le_ld32(src + 0u);
            db[1] = le_ld32(src + 4u);
        } else {
            db[0] = db[1] = 0u;
        }
        if ((cbx->ff_valid & DEDUP_DEPTHRANGE) &&
            cbx->last_depth_range_bits[0] == db[0] && cbx->last_depth_range_bits[1] == db[1]) {
            return;
        }
        cbx->ff_valid                |= DEDUP_DEPTHRANGE;
        cbx->last_depth_range_bits[0] = db[0];
        cbx->last_depth_range_bits[1] = db[1];
        cbx->rec_mut_mask            |= MUT_FF;
        CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
            &cbx->base, (uint16_t)CMD_SET_DEPTH_RANGES, (uint8_t)sizeof(CmdBindRec), 0u,
            REC_SIZE_H(sizeof(CmdBindRec), 8u), REC_VSIZE(8u));
        if (__builtin_expect(r != NULL, 1)) {
            r->a = 0u;
            r->b = 0u;
            r->c = 1u;
            memcpy((uint8_t *)r + sizeof(CmdBindRec), db, 8u);
            return;
        }
        set_depth_range_1_slow(c, &cbx->base, db);
        return;
    }
    cbx->rec_mut_mask |= MUT_FF;
    uint32_t nfloats = count * 2u;
    uint32_t extra = nfloats * 4u;
    CmdBindRec *r = (CmdBindRec *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_DEPTH_RANGES,
                                                (uint8_t)sizeof(CmdBindRec), 0u,
                                                extra, REC_VSIZE(extra), false);
    r->a = 0u;
    r->b = clamp_u16(first64);
    r->c = count;
    uint32_t *dst = (uint32_t *)((uint8_t *)r + sizeof(CmdBindRec));
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0; i < nfloats; i++) dst[i] = le_ld32(src + i * 4u);
    } else if (extra) {
        memset(dst, 0, extra);
    }
    if (first64 == 0ull && count > 0u) {
        cbx->ff_valid                |= DEDUP_DEPTHRANGE;
        cbx->last_depth_range_bits[0] = dst[0];
        cbx->last_depth_range_bits[1] = dst[1];
    }
}
NVN_HOT_FN(nvnCommandBufferSetDepthRange) {
    // Capture float args before potential OOM guest_call in rec_alloc_hdr_slow
    float dr[2] = { v_getf32(&c->v[0], 0), v_getf32(&c->v[1], 0) };
    uint32_t db[2];
    memcpy(db, dr, 8u);
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if ((cbx->ff_valid & DEDUP_DEPTHRANGE) &&
        cbx->last_depth_range_bits[0] == db[0] && cbx->last_depth_range_bits[1] == db[1]) {
        return;
    }
    cbx->ff_valid                |= DEDUP_DEPTHRANGE;
    cbx->last_depth_range_bits[0] = db[0];
    cbx->last_depth_range_bits[1] = db[1];
    cbx->rec_mut_mask            |= MUT_FF;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_DEPTH_RANGES, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 8u), REC_VSIZE(8u));
    if (__builtin_expect(r != NULL, 1)) {
        r->a = 0u;
        r->b = 0u;
        r->c = 1u;
        memcpy((uint8_t *)r + sizeof(CmdBindRec), db, 8u);
        return;
    }
    set_depth_range_1_slow(c, &cbx->base, db);
}
static __attribute__((noinline)) void set_blend_color_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                                           const uint32_t cb_bits[4]) {
    uint8_t * __restrict r = (uint8_t *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_SET_BLEND_COLOR, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 16u), REC_VSIZE(16u), false);
    memcpy(r + sizeof(CmdHdr), cb_bits, 16u);
}
NVN_HOT_PUB_FN(nvnCommandBufferSetBlendColor) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    uint32_t cb_bits[4];
    uint64_t ga = c->x[1];
    if (__builtin_expect(ga != 0ull, 1)) {
        const uint8_t * __restrict src = c->mem + (uint32_t)ga;
        cb_bits[0] = le_ld32(src +  0u);
        cb_bits[1] = le_ld32(src +  4u);
        cb_bits[2] = le_ld32(src +  8u);
        cb_bits[3] = le_ld32(src + 12u);
    } else {
        cb_bits[0] = cb_bits[1] = cb_bits[2] = cb_bits[3] = 0u;
    }
    if ((cbx->ff_valid & DEDUP_BLEND_COLOR) &&
        cbx->last_blend_color_bits[0] == cb_bits[0] &&
        cbx->last_blend_color_bits[1] == cb_bits[1] &&
        cbx->last_blend_color_bits[2] == cb_bits[2] &&
        cbx->last_blend_color_bits[3] == cb_bits[3]) {
        return;
    }
    cbx->ff_valid                 |= DEDUP_BLEND_COLOR;
    cbx->last_blend_color_bits[0]  = cb_bits[0];
    cbx->last_blend_color_bits[1]  = cb_bits[1];
    cbx->last_blend_color_bits[2]  = cb_bits[2];
    cbx->last_blend_color_bits[3]  = cb_bits[3];
    cbx->rec_mut_mask             |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_BLEND_COLOR, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 16u), REC_VSIZE(16u));
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), cb_bits, 16u);
        return;
    }
    set_blend_color_slow(c, &cbx->base, cb_bits);
}
static inline bool stencil_dedup_update(NvnCmdBufEx * __restrict cbx, uint32_t kind,
                                        uint16_t face, uint8_t v8) {
    uint32_t fbit, bbit;
    uint8_t *arr;
    if (kind == 0u) {
        fbit = DEDUP_STENCIL_REF_F; bbit = DEDUP_STENCIL_REF_B; arr = cbx->last_stencil_ref;
    } else if (kind == 1u) {
        fbit = DEDUP_STENCIL_MSK_F; bbit = DEDUP_STENCIL_MSK_B; arr = cbx->last_stencil_mask;
    } else {
        fbit = DEDUP_STENCIL_VM_F;  bbit = DEDUP_STENCIL_VM_B;  arr = cbx->last_stencil_vmask;
    }
    bool f_ok = ((face & 1u) == 0u) || ((cbx->ff_valid & fbit) && arr[0] == v8);
    bool b_ok = ((face & 2u) == 0u) || ((cbx->ff_valid & bbit) && arr[1] == v8);
    if (f_ok && b_ok) return true;
    if (face & 1u) { cbx->ff_valid |= fbit; arr[0] = v8; }
    if (face & 2u) { cbx->ff_valid |= bbit; arr[1] = v8; }
    return false;
}
static __attribute__((noinline)) void set_stencil_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                                       uint16_t kind, uint16_t face, uint32_t val) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_SET_STENCIL, (uint8_t)sizeof(CmdBindRec), 0u,
        (uint32_t)sizeof(CmdBindRec), 8u, false);
    r->a = kind;
    r->b = face;
    r->c = val;
}
static inline void record_set_stencil(Cpu * __restrict c, uint16_t kind) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    uint16_t face = clamp_u16(c->x[1]);
    uint32_t val  = (uint32_t)c->x[2];
    if (stencil_dedup_update(cbx, (uint32_t)kind, face, (uint8_t)val)) return;
    cbx->rec_mut_mask |= MUT_FF;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_STENCIL, (uint8_t)sizeof(CmdBindRec), 0u,
        (uint32_t)sizeof(CmdBindRec), 8u);
    if (__builtin_expect(r != NULL, 1)) {
        r->a = kind;
        r->b = face;
        r->c = val;
        return;
    }
    set_stencil_slow(c, &cbx->base, kind, face, val);
}
NVN_HOT_PUB_FN(nvnCommandBufferSetStencilRef)       { record_set_stencil(c, 0u); }
NVN_HOT_PUB_FN(nvnCommandBufferSetStencilMask)      { record_set_stencil(c, 1u); }
NVN_HOT_PUB_FN(nvnCommandBufferSetStencilValueMask) { record_set_stencil(c, 2u); }

static __attribute__((noinline)) void set_prim_restart_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                                            uint16_t en, uint32_t idx) {
    CmdBindRec * __restrict r = (CmdBindRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_SET_PRIMITIVE_RESTART, (uint8_t)sizeof(CmdBindRec), 0u,
        (uint32_t)sizeof(CmdBindRec), 8u, false);
    r->a = en;
    r->b = 0u;
    r->c = idx;
}
NVN_HOT_FN(nvnCommandBufferSetPrimitiveRestart) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    uint8_t  en  = (c->x[1] != 0ull) ? 1u : 0u;
    uint32_t idx = (uint32_t)c->x[2];
    if ((cbx->ff_valid & DEDUP_PRIM_RESTART) &&
        cbx->last_prim_restart_en == en && cbx->last_prim_restart_idx == idx) {
        return;
    }
    cbx->ff_valid              |= DEDUP_PRIM_RESTART;
    cbx->last_prim_restart_en   = en;
    cbx->last_prim_restart_idx  = idx;
    cbx->rec_mut_mask          |= MUT_FF;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_PRIMITIVE_RESTART, (uint8_t)sizeof(CmdBindRec), 0u,
        (uint32_t)sizeof(CmdBindRec), 8u);
    if (__builtin_expect(r != NULL, 1)) {
        r->a = (uint16_t)en;
        r->b = 0u;
        r->c = idx;
        return;
    }
    set_prim_restart_slow(c, &cbx->base, (uint16_t)en, idx);
}
PLAIN_FLT_FF(nvnCommandBufferSetAlphaRef,              CMD_SET_ALPHA_REF)
PLAIN_FLT_FF(nvnCommandBufferSetDepthBounds,           CMD_SET_DEPTH_BOUNDS)
static __attribute__((noinline)) void set_poly_offset_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                                           const uint32_t bits[3]) {
    uint8_t * __restrict r = (uint8_t *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_SET_POLYGON_OFFSET, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 12u), 8u, false);
    memcpy(r + sizeof(CmdHdr), bits, 12u);
}
NVN_HOT_PUB_FN(nvnCommandBufferSetPolygonOffsetClamp) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    float f0 = v_getf32(&c->v[0], 0);
    float f1 = v_getf32(&c->v[1], 0);
    float f2 = v_getf32(&c->v[2], 0);
    uint32_t bits[3];
    memcpy(&bits[0], &f0, 4u);
    memcpy(&bits[1], &f1, 4u);
    memcpy(&bits[2], &f2, 4u);
    if ((cbx->ff_valid & DEDUP_POLY_OFFSET) &&
        cbx->last_poly_offset_bits[0] == bits[0] &&
        cbx->last_poly_offset_bits[1] == bits[1] &&
        cbx->last_poly_offset_bits[2] == bits[2]) {
        return;
    }
    cbx->ff_valid                 |= DEDUP_POLY_OFFSET;
    cbx->last_poly_offset_bits[0]  = bits[0];
    cbx->last_poly_offset_bits[1]  = bits[1];
    cbx->last_poly_offset_bits[2]  = bits[2];
    cbx->rec_mut_mask             |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_POLYGON_OFFSET, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 12u), 8u);
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), bits, 12u);
        return;
    }
    set_poly_offset_slow(c, &cbx->base, bits);
}
static __attribute__((noinline)) void set_f32_ff_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb,
                                                      uint16_t op, uint32_t bits) {
    uint8_t * __restrict r = (uint8_t *)rec_alloc_hdr_slow(
        c, cb, op, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 8u, false);
    memcpy(r + sizeof(CmdHdr), &bits, 4u);
}
NVN_HOT_FN(nvnCommandBufferSetLineWidth) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    float w = v_getf32(&c->v[0], 0);
    uint32_t bits = 0u;
    memcpy(&bits, &w, 4u);
    if ((cbx->ff_valid & DEDUP_LINEW) && cbx->last_line_width_bits == bits) return;
    cbx->ff_valid             |= DEDUP_LINEW;
    cbx->last_line_width_bits  = bits;
    cbx->rec_mut_mask         |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_LINE_WIDTH, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 8u);
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), &bits, 4u);
        return;
    }
    set_f32_ff_slow(c, &cbx->base, (uint16_t)CMD_SET_LINE_WIDTH, bits);
}
NVN_HOT_FN(nvnCommandBufferSetPointSize) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    float sz = v_getf32(&c->v[0], 0);
    uint32_t bits = 0u;
    memcpy(&bits, &sz, 4u);
    if ((cbx->ff_valid & DEDUP_POINTSZ) && cbx->last_point_size_bits == bits) return;
    cbx->ff_valid              |= DEDUP_POINTSZ;
    cbx->last_point_size_bits   = bits;
    cbx->rec_mut_mask          |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_POINT_SIZE, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 8u);
    if (__builtin_expect(r != NULL, 1)) {
        memcpy(r + sizeof(CmdHdr), &bits, 4u);
        return;
    }
    set_f32_ff_slow(c, &cbx->base, (uint16_t)CMD_SET_POINT_SIZE, bits);
}
PLAIN_INT_FF(nvnCommandBufferSetSampleMask,            CMD_SET_SAMPLE_MASK)
NVN_HOT_PUB_FN(nvnCommandBufferSetRenderEnable) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    if (__builtin_expect(!cbx, 0)) return;
    uint8_t en = (c->x[1] != 0ull) ? 1u : 0u;
    if ((cbx->ff_valid & DEDUP_RENDER_ENABLE) && cbx->last_render_enable == en) return;
    cbx->ff_valid           |= DEDUP_RENDER_ENABLE;
    cbx->last_render_enable  = en;
    cbx->rec_mut_mask       |= MUT_FF;
    if (__builtin_expect(rec_try_hdr_fast(&cbx->base, (uint16_t)CMD_SET_RENDER_ENABLE,
                                          (uint8_t)sizeof(CmdHdr), en,
                                          (uint32_t)sizeof(CmdHdr), 8u) != NULL, 1)) {
        return;
    }
    (void)rec_alloc_hdr_slow(c, &cbx->base, (uint16_t)CMD_SET_RENDER_ENABLE,
                             (uint8_t)sizeof(CmdHdr), en, (uint32_t)sizeof(CmdHdr), 8u, false);
}
NVN_FN(nvnCommandBufferSetRenderEnableConditional) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    cbx->ff_valid     &= ~DEDUP_RENDER_ENABLE;
    cbx->rec_mut_mask |= MUT_FF;
    uint8_t mode = (uint8_t)(c->x[1] & 0xFFu);
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_RENDER_ENABLE_CONDITIONAL,
                                          (uint8_t)sizeof(CmdRec1), mode, 0u, 16u, false);
    r->x[0] = c->x[2];
}

NVN_PUB_FN(nvnCommandBufferSetDepthClamp)              { (void)c; }
NVN_FN(nvnCommandBufferSetRasterizerDiscard)       { (void)c; }
NVN_FN(nvnCommandBufferSetConservativeRasterEnable){ (void)c; }
NVN_FN(nvnCommandBufferSetConservativeRasterDilate){ (void)c; }
NVN_FN(nvnCommandBufferSetSubpixelPrecisionBias)   { (void)c; }
NVN_FN(nvnCommandBufferSetViewportSwizzles)        { (void)c; }
NVN_FN(nvnCommandBufferSetStencilCullCriteria)     { (void)c; }
NVN_FN(nvnCommandBufferSetColorReductionEnable)    { (void)c; }
NVN_FN(nvnCommandBufferSetColorReductionThresholds){ (void)c; }
NVN_FN(nvnCommandBufferSetTiledCacheAction)        { (void)c; }
NVN_FN(nvnCommandBufferSetTiledCacheTileSize)      { (void)c; }
NVN_PUB_FN(nvnCommandBufferSetShaderScratchMemory)     { (void)c; }
NVN_FN(nvnCommandBufferSetPatchSize)               { (void)c; }
NVN_FN(nvnCommandBufferSetInnerTessellationLevels) { (void)c; }
NVN_FN(nvnCommandBufferSetOuterTessellationLevels) { (void)c; }
NVN_FN(nvnCommandBufferSetProgramSubroutines)      { (void)c; }
NVN_FN(nvnCommandBufferSaveZCullData)              { (void)c; }
NVN_FN(nvnCommandBufferRestoreZCullData)           { (void)c; }

NVN_FN(nvnCommandBufferSetCopyRowStride) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    if (!cbx) return;
    cbx->base.copy_row_stride = c->x[1];
    CmdRec2 *r = (CmdRec2 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_COPY_STRIDES,
                                          (uint8_t)sizeof(CmdRec2), 0u, 0u, 16u, false);
    r->x[0] = cbx->base.copy_row_stride;
    r->x[1] = cbx->base.copy_image_stride;
}
NVN_FN(nvnCommandBufferSetCopyImageStride) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    if (!cbx) return;
    cbx->base.copy_image_stride = c->x[1];
    CmdRec2 *r = (CmdRec2 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_SET_COPY_STRIDES,
                                          (uint8_t)sizeof(CmdRec2), 0u, 0u, 16u, false);
    r->x[0] = cbx->base.copy_row_stride;
    r->x[1] = cbx->base.copy_image_stride;
}
NVN_FN(nvnCommandBufferGetCopyRowStride)   { NvnCmdBuf *cb = cb_of_c(c, A(0)); RET(cb ? cb->copy_row_stride : 0ull); }
NVN_FN(nvnCommandBufferGetCopyImageStride) { NvnCmdBuf *cb = cb_of_c(c, A(0)); RET(cb ? cb->copy_image_stride : 0ull); }

// ================================================================== clears
NVN_FN(nvnCommandBufferClearColor)   { CmdRec *r = record_f32_array(c, CMD_CLEAR_COLOR, 2, 4); r->x[5] = 0; }
NVN_FN(nvnCommandBufferClearColori)  { CmdRec *r = record_u32_array(c, CMD_CLEAR_COLOR, 2, 4); r->x[5] = 1; }
NVN_FN(nvnCommandBufferClearColorui) { CmdRec *r = record_u32_array(c, CMD_CLEAR_COLOR, 2, 4); r->x[5] = 2; }
PLAIN_FLT(nvnCommandBufferClearDepthStencil, CMD_CLEAR_DEPTH_STENCIL)

static void clear_texture(Cpu *c, int kind) {
    NvnClearTexRec ct;
    memset(&ct, 0, sizeof ct);
    ct.tex = c->x[1] ? HOST(NvnTexture, c->x[1]) : NULL;
    if (c->x[2]) {
        ct.has_view = 1;
        nvn_read_texture_view(c->x[2], &ct.view);
        nvn_texture_note_view(ct.tex, &ct.view);
    }
    if (c->x[3]) {
        const uint8_t *rp = c->mem + (uint32_t)c->x[3];
        for (int i = 0; i < 6; i++) ct.region[i] = (int32_t)le_ld32(rp + i * 4u);
    }
    if (c->x[4]) {
        const uint8_t *cp = c->mem + (uint32_t)c->x[4];
        for (int i = 0; i < 4; i++) ct.color_u32[i] = le_ld32(cp + i * 4u);
    }
    CmdRec *r = record_int(c, CMD_CLEAR_TEXTURE, (uint32_t)sizeof ct);
    r->x[6] = (uint64_t)kind;
    memcpy(r->extra, &ct, sizeof ct);
}
NVN_FN(nvnCommandBufferClearTexture)   { clear_texture(c, 0); }
NVN_FN(nvnCommandBufferClearTexturei)  { clear_texture(c, 1); }
NVN_FN(nvnCommandBufferClearTextureui) { clear_texture(c, 2); }
NVN_FN(nvnCommandBufferClearBuffer) {
    record_int(c, CMD_CLEAR_BUFFER, 0);
}

NVN_FN(nvnCommandBufferDiscardColor)        { (void)c; }
NVN_FN(nvnCommandBufferDiscardDepthStencil) { (void)c; }

// ================================================================== draws & compute (hot zero-frame paths)
static __attribute__((noinline)) void draw_arrays_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb, bool instanced) {
    uint8_t  mode      = (uint8_t)(c->x[1] & 0xFu);
    uint32_t first     = (uint32_t)c->x[2];
    uint32_t count     = (uint32_t)c->x[3];
    uint32_t base_inst = instanced ? (uint32_t)c->x[4] : 0u;
    uint32_t inst_cnt  = instanced ? (uint32_t)c->x[5] : 1u;
    CmdDrawArraysRec * __restrict r = (CmdDrawArraysRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_DRAW_ARRAYS, (uint8_t)sizeof(CmdDrawArraysRec), mode,
        (uint32_t)sizeof(CmdDrawArraysRec), 16u, false);
    r->first     = first;
    r->count     = count;
    r->base_inst = base_inst;
    r->inst_cnt  = inst_cnt;
}
NVN_HOT_FN(nvnCommandBufferDrawArrays) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    note_draw(cbx);
    uint8_t mode = (uint8_t)(c->x[1] & 0xFu);
    CmdDrawArraysRec * __restrict r = (CmdDrawArraysRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_DRAW_ARRAYS, (uint8_t)sizeof(CmdDrawArraysRec), mode,
        (uint32_t)sizeof(CmdDrawArraysRec), 16u);
    if (__builtin_expect(r != NULL, 1)) {
        r->first     = (uint32_t)c->x[2];
        r->count     = (uint32_t)c->x[3];
        r->base_inst = 0u;
        r->inst_cnt  = 1u;
        return;
    }
    draw_arrays_slow(c, &cbx->base, false);
}
NVN_HOT_FN(nvnCommandBufferDrawArraysInstanced) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    note_draw(cbx);
    uint8_t mode = (uint8_t)(c->x[1] & 0xFu);
    CmdDrawArraysRec * __restrict r = (CmdDrawArraysRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_DRAW_ARRAYS, (uint8_t)sizeof(CmdDrawArraysRec), mode,
        (uint32_t)sizeof(CmdDrawArraysRec), 16u);
    if (__builtin_expect(r != NULL, 1)) {
        r->first     = (uint32_t)c->x[2];
        r->count     = (uint32_t)c->x[3];
        r->base_inst = (uint32_t)c->x[4];
        r->inst_cnt  = (uint32_t)c->x[5];
        return;
    }
    draw_arrays_slow(c, &cbx->base, true);
}

static __attribute__((noinline)) void draw_elements_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb, uint32_t kind) {
    uint8_t  flags     = (uint8_t)((c->x[1] & 0xFu) | ((c->x[2] & 3u) << 4));
    uint32_t count     = (uint32_t)c->x[3];
    uint64_t idx_addr  = c->x[4];
    uint32_t base_vtx  = (kind >= 1u) ? (uint32_t)c->x[5] : 0u;
    uint32_t base_inst = (kind >= 2u) ? (uint32_t)c->x[6] : 0u;
    uint32_t inst_cnt  = (kind >= 2u) ? (uint32_t)c->x[7] : 1u;
    CmdDrawElemRec * __restrict r = (CmdDrawElemRec *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_DRAW_ELEMENTS, (uint8_t)sizeof(CmdDrawElemRec), flags,
        (uint32_t)sizeof(CmdDrawElemRec), 24u, false);
    r->idx_addr  = idx_addr;
    r->count     = count;
    r->base_vtx  = base_vtx;
    r->base_inst = base_inst;
    r->inst_cnt  = inst_cnt;
}
NVN_HOT_FN(nvnCommandBufferDrawElements) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    note_draw(cbx);
    uint8_t flags = (uint8_t)((c->x[1] & 0xFu) | ((c->x[2] & 3u) << 4));
    CmdDrawElemRec * __restrict r = (CmdDrawElemRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_DRAW_ELEMENTS, (uint8_t)sizeof(CmdDrawElemRec), flags,
        (uint32_t)sizeof(CmdDrawElemRec), 24u);
    if (__builtin_expect(r != NULL, 1)) {
        r->idx_addr  = c->x[4];
        r->count     = (uint32_t)c->x[3];
        r->base_vtx  = 0u;
        r->base_inst = 0u;
        r->inst_cnt  = 1u;
        return;
    }
    draw_elements_slow(c, &cbx->base, 0u);
}
NVN_HOT_FN(nvnCommandBufferDrawElementsBaseVertex) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    note_draw(cbx);
    uint8_t flags = (uint8_t)((c->x[1] & 0xFu) | ((c->x[2] & 3u) << 4));
    CmdDrawElemRec * __restrict r = (CmdDrawElemRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_DRAW_ELEMENTS, (uint8_t)sizeof(CmdDrawElemRec), flags,
        (uint32_t)sizeof(CmdDrawElemRec), 24u);
    if (__builtin_expect(r != NULL, 1)) {
        r->idx_addr  = c->x[4];
        r->count     = (uint32_t)c->x[3];
        r->base_vtx  = (uint32_t)c->x[5];
        r->base_inst = 0u;
        r->inst_cnt  = 1u;
        return;
    }
    draw_elements_slow(c, &cbx->base, 1u);
}
NVN_HOT_PUB_FN(nvnCommandBufferDrawElementsInstanced) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    note_draw(cbx);
    uint8_t flags = (uint8_t)((c->x[1] & 0xFu) | ((c->x[2] & 3u) << 4));
    CmdDrawElemRec * __restrict r = (CmdDrawElemRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_DRAW_ELEMENTS, (uint8_t)sizeof(CmdDrawElemRec), flags,
        (uint32_t)sizeof(CmdDrawElemRec), 24u);
    if (__builtin_expect(r != NULL, 1)) {
        r->idx_addr  = c->x[4];
        r->count     = (uint32_t)c->x[3];
        r->base_vtx  = (uint32_t)c->x[5];
        r->base_inst = (uint32_t)c->x[6];
        r->inst_cnt  = (uint32_t)c->x[7];
        return;
    }
    draw_elements_slow(c, &cbx->base, 2u);
}
NVN_FN(nvnCommandBufferDrawArraysIndirect)   { note_draw(cbx_of_c(c)); record_int(c, CMD_DRAW_ARRAYS_INDIRECT, 0); }
NVN_FN(nvnCommandBufferDrawElementsIndirect) { note_draw(cbx_of_c(c)); record_int(c, CMD_DRAW_ELEMENTS_INDIRECT, 0); }
NVN_FN(nvnCommandBufferMultiDrawArraysIndirectCount)   { (void)c; }
NVN_FN(nvnCommandBufferMultiDrawElementsIndirectCount) { (void)c; }
NVN_FN(nvnCommandBufferDrawTransformFeedback)          { (void)c; }
NVN_FN(nvnCommandBufferDrawTexture)                    { (void)c; }
NVN_FN(nvnCommandBufferDispatchCompute) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    dedup_reset(cbx);
    if (cbx) cbx->rec_mut_mask |= MUT_ALL;
    record_int(c, CMD_DISPATCH, 0);
}
NVN_FN(nvnCommandBufferDispatchComputeIndirect) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    dedup_reset(cbx);
    if (cbx) cbx->rec_mut_mask |= MUT_ALL;
    record_int(c, CMD_DISPATCH_INDIRECT, 0);
}
NVN_FN(nvnCommandBufferBeginTransformFeedback)  { (void)c; }
NVN_FN(nvnCommandBufferEndTransformFeedback)    { (void)c; }
NVN_FN(nvnCommandBufferPauseTransformFeedback)  { (void)c; }
NVN_FN(nvnCommandBufferResumeTransformFeedback) { (void)c; }

// ================================================================== copies
static void tex_ref_fill(const Cpu * __restrict c, NvnTexRefRec *t, uint64_t tex_ga, uint64_t view_ga, uint64_t region_ga) {
    memset(t, 0, sizeof *t);
    t->tex = tex_ga ? HOST(NvnTexture, tex_ga) : NULL;
    if (view_ga) {
        t->has_view = 1;
        nvn_read_texture_view(view_ga, &t->view);
        nvn_texture_note_view(t->tex, &t->view);
    }
    if (region_ga) {
        const uint8_t *rp = c->mem + (uint32_t)region_ga;
        for (int i = 0; i < 6; i++) t->region[i] = (int32_t)le_ld32(rp + (uint32_t)i * 4u);
    }
}

NVN_FN(nvnCommandBufferCopyBufferToTexture) {
    NvnTexRefRec t;
    tex_ref_fill(c, &t, c->x[2], c->x[3], c->x[4]);
    CmdRec *r = record_int(c, CMD_COPY_BUFFER_TO_TEXTURE, (uint32_t)sizeof t);
    memcpy(r->extra, &t, sizeof t);
}
NVN_FN(nvnCommandBufferCopyTextureToBuffer) {
    NvnTexRefRec t;
    tex_ref_fill(c, &t, c->x[1], c->x[2], c->x[3]);
    CmdRec *r = record_int(c, CMD_COPY_TEXTURE_TO_BUFFER, (uint32_t)sizeof t);
    memcpy(r->extra, &t, sizeof t);
}
NVN_FN(nvnCommandBufferCopyTextureToTexture) {
    NvnTexRefRec t[2];
    tex_ref_fill(c, &t[0], c->x[1], c->x[2], c->x[3]);
    tex_ref_fill(c, &t[1], c->x[4], c->x[5], c->x[6]);
    CmdRec *r = record_int(c, CMD_COPY_TEXTURE_TO_TEXTURE, (uint32_t)sizeof t);
    memcpy(r->extra, t, sizeof t);
}
NVN_FN(nvnCommandBufferCopyBufferToBuffer) {
    record_int(c, CMD_COPY_BUFFER_TO_BUFFER, 0);
}
NVN_FN(nvnCommandBufferDownsample) {
    NvnTexRefRec t[2];
    tex_ref_fill(c, &t[0], c->x[1], 0, 0);
    tex_ref_fill(c, &t[1], c->x[2], 0, 0);
    CmdRec *r = record_int(c, CMD_DOWNSAMPLE, (uint32_t)sizeof t);
    memcpy(r->extra, t, sizeof t);
}
NVN_FN(nvnCommandBufferDownsampleTextureView) {
    NvnTexRefRec t[2];
    tex_ref_fill(c, &t[0], c->x[1], c->x[2], 0);
    tex_ref_fill(c, &t[1], c->x[3], c->x[4], 0);
    CmdRec *r = record_int(c, CMD_DOWNSAMPLE, (uint32_t)sizeof t);
    memcpy(r->extra, t, sizeof t);
}
NVN_FN(nvnCommandBufferTiledDownsample)            { (void)c; }
NVN_FN(nvnCommandBufferTiledDownsampleTextureView) { (void)c; }
NVN_FN(nvnCommandBufferResolveDepthBuffer)         { (void)c; }
// UpdateUniformBuffer: payload bytes are raw LE bytes written into guest UBO memory
NVN_FN(nvnCommandBufferUpdateUniformBuffer) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    uint64_t addr  = c->x[1] + c->x[3];
    uint32_t len   = (uint32_t)c->x[4];
    uint64_t ga    = c->x[5];
    uint32_t vsize = (16u + len + 7u) & ~7u;
    CmdRec2 *r = (CmdRec2 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_UPDATE_UNIFORM_BUFFER,
                                          (uint8_t)sizeof(CmdRec2), 0u, len, vsize, false);
    r->x[0] = addr;
    r->x[1] = (uint64_t)len;
    uint8_t *dst = (uint8_t *)r + sizeof(CmdRec2);
    if (ga && len) memcpy(dst, c->mem + (uint32_t)ga, len);
    else if (len)  memset(dst, 0, len);
}

// ================================================================== sync & misc
NVN_FN(nvnCommandBufferFenceSync) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    uint64_t sync_ga = c->x[1];
    nvn_sync_mark_pending(sync_ga);
    if (cbx) rec_note_fence(cbx, sync_ga);
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_FENCE_SYNC,
                                          (uint8_t)sizeof(CmdRec1), 0u, 0u, 16u, false);
    r->x[0] = sync_ga;
}
NVN_FN(nvnCommandBufferWaitSync) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    uint64_t sync_ga = c->x[1];
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_WAIT_SYNC,
                                          (uint8_t)sizeof(CmdRec1), 0u, 0u, 16u, false);
    r->x[0] = sync_ga;
}
NVN_PUB_FN(nvnCommandBufferBarrier) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    (void)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_BARRIER,
                        (uint8_t)sizeof(CmdHdr), 0u, 0u, 8u, false);
}
PLAIN_INT(nvnCommandBufferSignalEvent, CMD_SIGNAL_EVENT)
NVN_FN(nvnCommandBufferWaitEvent) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    uint64_t ev_ga = c->x[1];
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_WAIT_EVENT,
                                          (uint8_t)sizeof(CmdRec1), 0u, 0u, 16u, false);
    r->x[0] = ev_ga;
}
NVN_PUB_FN(nvnCommandBufferReportCounter) { record_int(c, CMD_REPORT_COUNTER, 0); }
NVN_FN(nvnCommandBufferReportValue)   { record_int(c, CMD_REPORT_VALUE, 0); }
NVN_FN(nvnCommandBufferResetCounter)  { (void)c; }

static __attribute__((noinline)) void call_cmd_1_slow(Cpu * __restrict c, NvnCmdBuf * __restrict cb) {
    uint64_t h = le_ld64(c->mem + (uint32_t)c->x[2]);
    CmdRec1 * __restrict r = (CmdRec1 *)rec_alloc_hdr_slow(
        c, cb, (uint16_t)CMD_CALL, (uint8_t)sizeof(CmdRec1), 0u,
        REC_SIZE_H(sizeof(CmdRec1), 8u), 16u, false);
    r->x[0] = 1ull;
    memcpy((uint8_t *)r + sizeof(CmdRec1), &h, 8u);
}
NVN_HOT_PUB_FN(nvnCommandBufferCallCommands) {
    NvnCmdBufEx * __restrict cbx = cbx_of_c(c);
    uint32_t n = (uint32_t)c->x[1];
    if (__builtin_expect(n == 1u && c->x[2] != 0ull, 1)) {
        uint64_t h = le_ld64(c->mem + (uint32_t)c->x[2]);
        uint8_t mut = 0u;
        if (h) {
            mut = MUT_ALL;
            const CmdHdr *sh = (const CmdHdr *)(uintptr_t)h;
            if (sh->op == CMD_NOP && sh->size >= sizeof(CmdRec)) {
                uint32_t sd = 0u;
                memcpy(&sd, &((const CmdRec *)sh)->f[0], 4u);
                cbx->rec_draws += sd;
                if (sh->flags & MUT_VALID) {
                    mut = (uint8_t)(sh->flags & MUT_ALL);
                }
            }
            rec_note_call(cbx, h);
        }
        dedup_invalidate_mask(cbx, mut);
        cbx->rec_mut_mask |= mut;
        CmdRec1 * __restrict r = (CmdRec1 *)rec_try_hdr_fast(
            &cbx->base, (uint16_t)CMD_CALL, (uint8_t)sizeof(CmdRec1), 0u,
            REC_SIZE_H(sizeof(CmdRec1), 8u), 16u);
        if (__builtin_expect(r != NULL, 1)) {
            r->x[0] = 1ull;
            memcpy((uint8_t *)r + sizeof(CmdRec1), &h, 8u);
            return;
        }
        call_cmd_1_slow(c, &cbx->base);
        return;
    }
    uint64_t ga    = c->x[2];
    uint32_t extra = n * 8u;
    CmdRec1 *r = (CmdRec1 *)rec_alloc_hdr(c, &cbx->base, (uint16_t)CMD_CALL,
                                          (uint8_t)sizeof(CmdRec1), 0u,
                                          extra, 8u + extra, false);
    r->x[0] = (uint64_t)n;
    uint64_t *hs = (uint64_t *)((uint8_t *)r + sizeof(CmdRec1));
    if (ga) {
        const uint8_t *src = c->mem + (uint32_t)ga;
        for (uint32_t i = 0u; i < n; i++) hs[i] = le_ld64(src + i * 8u);
    } else if (n) {
        memset(hs, 0, extra);
    }
    uint8_t mut = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        if (!hs[i]) continue;
        uint8_t sm = MUT_ALL;
        const CmdHdr *sh = (const CmdHdr *)(uintptr_t)hs[i];
        if (sh->op == CMD_NOP && sh->size >= sizeof(CmdRec)) {
            uint32_t sd = 0u;
            memcpy(&sd, &((const CmdRec *)sh)->f[0], 4u);
            cbx->rec_draws += sd;
            if (sh->flags & MUT_VALID) {
                sm = (uint8_t)(sh->flags & MUT_ALL);
            }
        }
        mut |= sm;
        rec_note_call(cbx, hs[i]);
    }
    dedup_invalidate_mask(cbx, mut);
    cbx->rec_mut_mask |= mut;
}
NVN_FN(nvnCommandBufferCopyCommands) {
    NvnCmdBufEx *cbx = cbx_of_c(c);
    if (!cbx) return;
    dedup_reset(cbx);
    cbx->rec_mut_mask |= MUT_ALL;
    NvnCmdBuf *cb = &cbx->base;
    uint32_t n    = (uint32_t)A(1);
    uint64_t handles_ga = A(2);
    if (!handles_ga) return;
    uint64_t handles[64];
    if (n > 64u) n = 64u;
    for (uint32_t i = 0; i < n; i++) handles[i] = g_ld64(handles_ga + (uint64_t)i * 8ull);
    for (uint32_t i = 0; i < n; i++) {
        uint8_t *p = (uint8_t *)(uintptr_t)handles[i];
        if (p) {
            const CmdHdr *sh = (const CmdHdr *)p;
            if (sh->op == CMD_NOP && sh->size >= sizeof(CmdRec)) {
                uint32_t sd = 0u;
                memcpy(&sd, &((const CmdRec *)p)->f[0], 4u);
                cbx->rec_draws += sd;
            }
        }
        for (int guard = 0; p && guard < 1000000; guard++) {
            const CmdHdr *src = (const CmdHdr *)p;
            uint32_t op     = src->op;
            uint32_t size   = src->size;
            uint32_t hdr_sz = src->hdr_sz;
            if (op == CMD_END) break;
            if (op == CMD_JUMP) {
                if (size < sizeof(CmdRec1)) break;
                p = (uint8_t *)(uintptr_t)((const CmdRec1 *)p)->x[0];
                continue;
            }
            if (size < sizeof(CmdHdr) || hdr_sz < sizeof(CmdHdr) || hdr_sz > size || (size & 7u) != 0u) break;
            if (op == CMD_NOP) {
                p += size;
                continue;
            }
            uint32_t vsize = cmd_nv_equiv_bytes(op, size - hdr_sz);
            uint8_t *dst = (uint8_t *)rec_raw_size(c, cb, (uint16_t)op, (uint8_t)hdr_sz, src->flags, size, vsize);
            memcpy(dst, p, size);
            if (op == CMD_CALL && size >= sizeof(CmdRec1)) {
                uint64_t cnt = ((const CmdRec1 *)dst)->x[0];
                if (cnt <= (size - hdr_sz) / sizeof(uint64_t)) {
                    const uint64_t *sub = (const uint64_t *)(dst + hdr_sz);
                    for (uint32_t k = 0u; k < (uint32_t)cnt; k++) rec_note_call(cbx, sub[k]);
                }
#ifdef CMD_CALL_UBO_BATCH
            } else if (op == CMD_CALL_UBO_BATCH && size >= sizeof(CmdCallUboBatchRec)) {
                rec_note_call(cbx, ((const CmdCallUboBatchRec *)dst)->handle);
#endif
            } else if (op == CMD_FENCE_SYNC && size >= sizeof(CmdRec1)) {
                rec_note_fence(cbx, ((const CmdRec1 *)dst)->x[0]);
            }
            p += size;
        }
    }
}

NVN_FN(nvnCommandBufferInsertDebugMarker)        { (void)c; }
NVN_FN(nvnCommandBufferInsertDebugMarkerDynamic) { (void)c; }
NVN_FN(nvnCommandBufferInsertDebugMarkerStatic)  { (void)c; }
NVN_FN(nvnCommandBufferPushDebugGroup)           { (void)c; }
NVN_FN(nvnCommandBufferPushDebugGroupDynamic)    { (void)c; }
NVN_FN(nvnCommandBufferPushDebugGroupStatic)     { (void)c; }
NVN_FN(nvnCommandBufferPopDebugGroup)            { (void)c; }
NVN_FN(nvnCommandBufferPopDebugGroupId)          { (void)c; }

// ================================================================== Wave M direct host fast-paths
static __attribute__((noinline)) void *rec_alloc_hdr_no_cpu(
    NvnCmdBuf * __restrict cb, uint16_t op, uint8_t hdr_sz, uint8_t flags,
    uint32_t size, uint32_t vsize) {
    if (!cb->chunk) FATAL("nvn: direct cmdbuf recording without command memory");
    if (cb->segment_pending ||
        (uint64_t)cb->used + (uint64_t)size + (uint64_t)JUMP_RESERVE > (uint64_t)cb->size) {
        cb->segment_pending = false;
        overflow_seg(cb, cb->overflow_next++, (uint32_t)(size + JUMP_RESERVE));
    }
    CmdHdr * __restrict h = (CmdHdr *)(cb->mem + cb->used);
    h->op     = op;
    h->hdr_sz = hdr_sz;
    h->flags  = flags;
    h->size   = size;
    cb->used  += size;
    cb->vused += vsize;
    return h;
}

ACNH_HOT NvnCmdBufEx *nvn_resolve_cbx(const uint8_t *mem, uint32_t cmdbuf_va) {
    if (__builtin_expect(!mem || (uint64_t)cmdbuf_va < GUEST_LO ||
                         (uint64_t)cmdbuf_va > GUEST_HI - 8ull, 0)) {
        return NULL;
    }
    if (__builtin_expect(g_guest_arena_size != 0u &&
                         (uint64_t)cmdbuf_va - GUEST_LO + 8ull > (uint64_t)g_guest_arena_size, 0)) {
        return NULL;
    }
#if UINTPTR_MAX == 0xFFFFFFFFu
    return (NvnCmdBufEx *)(uintptr_t)nvn_lwbrx32(mem, cmdbuf_va);
#else
    return (NvnCmdBufEx *)(uintptr_t)le_ld64(mem + cmdbuf_va);
#endif
}

int nvn_pool_is_cpu_cached(const uint8_t *mem, uint32_t pool_va) {
    if (__builtin_expect(!mem || (uint64_t)pool_va < GUEST_LO ||
                         (uint64_t)pool_va > GUEST_HI - 8ull, 0)) {
        return 0;
    }
    if (__builtin_expect(g_guest_arena_size != 0u &&
                         (uint64_t)pool_va - GUEST_LO + 8ull > (uint64_t)g_guest_arena_size, 0)) {
        return 0;
    }
#if UINTPTR_MAX == 0xFFFFFFFFu
    const NvnPool *p = (const NvnPool *)(uintptr_t)nvn_lwbrx32(mem, pool_va);
#else
    const NvnPool *p = (const NvnPool *)(uintptr_t)le_ld64(mem + pool_va);
#endif
    return (p && (p->flags & 4u) != 0u) ? 1 : 0;
}

static inline void nvn_cbx_bind_ubo_one(NvnCmdBufEx * __restrict cbx, uint32_t stage,
                                        uint32_t idx, uint64_t gpu_addr, uint64_t size) {
    if (__builtin_expect(stage < 2u && idx < 16u, 1)) {
        uint32_t bit = 1u << idx;
        uint32_t hi  = (uint32_t)(gpu_addr >> 32) | (uint32_t)(size >> 32);
        if (__builtin_expect(hi == 0u, 1)) {
            uint32_t a32 = (uint32_t)gpu_addr;
            uint32_t z32 = (uint32_t)size;
            if ((cbx->ubo_valid[stage] & bit) &&
                cbx->ubo_addr[stage][idx] == a32 && cbx->ubo_size[stage][idx] == z32) {
                return;
            }
            cbx->ubo_valid[stage]    |= bit;
            cbx->ubo_addr[stage][idx] = a32;
            cbx->ubo_size[stage][idx] = z32;
        } else {
            cbx->ubo_valid[stage] &= ~bit;
        }
    }
    cbx->rec_mut_mask |= MUT_UBO;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_UNIFORM_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)));
    if (__builtin_expect(r == NULL, 0)) {
        r = (CmdBindRec *)rec_alloc_hdr_no_cpu(
            &cbx->base, (uint16_t)CMD_BIND_UNIFORM_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
            REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)));
    }
    r->a = clamp_u16((uint64_t)stage);
    r->b = clamp_u16((uint64_t)idx);
    r->c = 1u;
    NvnBufRange *br = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
    br->address = gpu_addr;
    br->size    = size;
}

ACNH_HOT void nvn_cbx_bind_ubo4(NvnCmdBufEx *cbx, uint32_t slot, uint64_t gpu_addr, uint64_t size) {
    if (__builtin_expect(!cbx || slot == 0xFFFFFFFFu, 0)) return;
    uint8_t b0 = (uint8_t)(slot & 0xFFu);
    if (b0 != 0xFFu) {
        nvn_cbx_bind_ubo_one(cbx, 0u, (uint32_t)(int32_t)(int8_t)b0, gpu_addr, size);
    }
    uint8_t b1 = (uint8_t)((slot >> 8) & 0xFFu);
    if (b1 != 0xFFu) {
        nvn_cbx_bind_ubo_one(cbx, 1u, (uint32_t)(int32_t)(int8_t)b1, gpu_addr, size);
    }
    if (__builtin_expect((slot >> 16) != 0xFFFFu, 0)) {
        uint8_t b2 = (uint8_t)((slot >> 16) & 0xFFu);
        if (b2 != 0xFFu) {
            nvn_cbx_bind_ubo_one(cbx, 2u, (uint32_t)(int32_t)(int8_t)b2, gpu_addr, size);
        }
        uint8_t b3 = (uint8_t)(slot >> 24);
        if (b3 != 0xFFu) {
            nvn_cbx_bind_ubo_one(cbx, 5u, (uint32_t)(int32_t)(int8_t)b3, gpu_addr, size);
        }
    }
}

ACNH_HOT void nvn_cbx_bind_tex(NvnCmdBufEx *cbx, uint32_t stage, uint32_t slot, uint64_t handle) {
    if (__builtin_expect(!cbx, 0)) return;
    if (__builtin_expect(stage < 2u && slot < 32u, 1)) {
        uint32_t bit = 1u << slot;
        if ((cbx->tex_valid[stage] & bit) && cbx->tex_handle[stage][slot] == handle) {
            return;
        }
        cbx->tex_valid[stage]      |= bit;
        cbx->tex_handle[stage][slot] = handle;
    }
    cbx->rec_mut_mask |= MUT_TEX;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_TEXTURES, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), 8u), REC_VSIZE(8u));
    if (__builtin_expect(r == NULL, 0)) {
        r = (CmdBindRec *)rec_alloc_hdr_no_cpu(
            &cbx->base, (uint16_t)CMD_BIND_TEXTURES, (uint8_t)sizeof(CmdBindRec), 0u,
            REC_SIZE_H(sizeof(CmdBindRec), 8u), REC_VSIZE(8u));
    }
    r->a = clamp_u16((uint64_t)stage);
    r->b = clamp_u16((uint64_t)slot);
    r->c = 1u;
    memcpy((uint8_t *)r + sizeof(CmdBindRec), &handle, 8u);
}

ACNH_HOT void nvn_cbx_call_cmd1(NvnCmdBufEx *cbx, uint64_t handle) {
    if (__builtin_expect(!cbx, 0)) return;
    uint8_t mut = 0u;
    if (handle) {
        mut = MUT_ALL;
        const CmdHdr *sh = (const CmdHdr *)(uintptr_t)handle;
        if (sh->op == CMD_NOP && sh->size >= sizeof(CmdRec)) {
            uint32_t sd = 0u;
            memcpy(&sd, &((const CmdRec *)sh)->f[0], 4u);
            cbx->rec_draws += sd;
            if (sh->flags & MUT_VALID) {
                mut = (uint8_t)(sh->flags & MUT_ALL);
            }
        }
        rec_note_call(cbx, handle);
    }
    dedup_invalidate_mask(cbx, mut);
    cbx->rec_mut_mask |= mut;
    CmdRec1 * __restrict r = (CmdRec1 *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_CALL, (uint8_t)sizeof(CmdRec1), 0u,
        REC_SIZE_H(sizeof(CmdRec1), 8u), 16u);
    if (__builtin_expect(r == NULL, 0)) {
        r = (CmdRec1 *)rec_alloc_hdr_no_cpu(
            &cbx->base, (uint16_t)CMD_CALL, (uint8_t)sizeof(CmdRec1), 0u,
            REC_SIZE_H(sizeof(CmdRec1), 8u), 16u);
    }
    r->x[0] = 1ull;
    memcpy((uint8_t *)r + sizeof(CmdRec1), &handle, 8u);
}

ACNH_HOT void nvn_cbx_call_ubo_batch(NvnCmdBufEx *cbx, uint64_t handle, uint32_t ubo_slot,
                                     uint32_t ubo_size, const uint64_t *gpu_addrs, uint32_t count) {
    if (__builtin_expect(!cbx || !gpu_addrs || count == 0u, 0)) return;
    if (count == 1u || handle == 0ull) {
        for (uint32_t i = 0u; i < count; i++) {
            if (ubo_slot != 0xFFFFFFFFu) {
                nvn_cbx_bind_ubo4(cbx, ubo_slot, gpu_addrs[i], (uint64_t)ubo_size);
            }
            nvn_cbx_call_cmd1(cbx, handle);
        }
        return;
    }
    uint8_t mut = MUT_ALL;
    const CmdHdr *sh = (const CmdHdr *)(uintptr_t)handle;
    if (sh->op == CMD_NOP && sh->size >= sizeof(CmdRec)) {
        uint32_t sd = 0u;
        memcpy(&sd, &((const CmdRec *)sh)->f[0], 4u);
        cbx->rec_draws += sd * count;
        if (sh->flags & MUT_VALID) {
            mut = (uint8_t)(sh->flags & MUT_ALL);
        }
    }
    rec_note_call(cbx, handle);
    uint8_t mut_eff = (uint8_t)(mut | ((ubo_slot != 0xFFFFFFFFu) ? MUT_UBO : 0u));
    dedup_invalidate_mask(cbx, mut_eff);
    cbx->rec_mut_mask |= mut_eff;

    uint32_t off = 0u;
    while (off < count) {
        uint32_t chunk = count - off;
        if (chunk > 64u) chunk = 64u;
        uint32_t extra = chunk * 8u;
        uint32_t rsz   = REC_SIZE_H(sizeof(CmdCallUboBatchRec), extra);
        uint32_t vsize = chunk * 16u;
        CmdCallUboBatchRec * __restrict r = (CmdCallUboBatchRec *)rec_try_hdr_fast(
            &cbx->base, (uint16_t)CMD_CALL_UBO_BATCH, (uint8_t)sizeof(CmdCallUboBatchRec), 0u,
            rsz, vsize);
        if (__builtin_expect(r == NULL, 0)) {
            r = (CmdCallUboBatchRec *)rec_alloc_hdr_no_cpu(
                &cbx->base, (uint16_t)CMD_CALL_UBO_BATCH, (uint8_t)sizeof(CmdCallUboBatchRec), 0u,
                rsz, vsize);
        }
        r->handle   = handle;
        r->ubo_slot = ubo_slot;
        r->ubo_size = ubo_size;
        r->count    = chunk;
        r->pad      = 0u;
        memcpy((uint8_t *)r + sizeof(CmdCallUboBatchRec), gpu_addrs + off, extra);
        off += chunk;
    }
}

ACNH_HOT void nvn_cbx_set_point_size(NvnCmdBufEx *cbx, float sz) {
    if (__builtin_expect(!cbx, 0)) return;
    uint32_t bits = 0u;
    memcpy(&bits, &sz, 4u);
    if ((cbx->ff_valid & DEDUP_POINTSZ) && cbx->last_point_size_bits == bits) return;
    cbx->ff_valid             |= DEDUP_POINTSZ;
    cbx->last_point_size_bits  = bits;
    cbx->rec_mut_mask         |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_POINT_SIZE, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 8u);
    if (__builtin_expect(r == NULL, 0)) {
        r = (uint8_t *)rec_alloc_hdr_no_cpu(
            &cbx->base, (uint16_t)CMD_SET_POINT_SIZE, (uint8_t)sizeof(CmdHdr), 0u,
            REC_SIZE_H(sizeof(CmdHdr), 4u), 8u);
    }
    memcpy(r + sizeof(CmdHdr), &bits, 4u);
}

ACNH_HOT void nvn_cbx_set_line_width(NvnCmdBufEx *cbx, float w) {
    if (__builtin_expect(!cbx, 0)) return;
    uint32_t bits = 0u;
    memcpy(&bits, &w, 4u);
    if ((cbx->ff_valid & DEDUP_LINEW) && cbx->last_line_width_bits == bits) return;
    cbx->ff_valid            |= DEDUP_LINEW;
    cbx->last_line_width_bits = bits;
    cbx->rec_mut_mask        |= MUT_FF;
    uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_LINE_WIDTH, (uint8_t)sizeof(CmdHdr), 0u,
        REC_SIZE_H(sizeof(CmdHdr), 4u), 8u);
    if (__builtin_expect(r == NULL, 0)) {
        r = (uint8_t *)rec_alloc_hdr_no_cpu(
            &cbx->base, (uint16_t)CMD_SET_LINE_WIDTH, (uint8_t)sizeof(CmdHdr), 0u,
            REC_SIZE_H(sizeof(CmdHdr), 4u), 8u);
    }
    memcpy(r + sizeof(CmdHdr), &bits, 4u);
}

ACNH_HOT void nvn_cbx_bind_vbo(NvnCmdBufEx *cbx, uint32_t idx, uint64_t gpu_addr, uint64_t size) {
    if (__builtin_expect(!cbx, 0)) return;
    if (__builtin_expect(idx < 16u, 1)) {
        uint32_t bit = 1u << idx;
        uint32_t hi  = (uint32_t)(gpu_addr >> 32) | (uint32_t)(size >> 32);
        if (__builtin_expect(hi == 0u, 1)) {
            uint32_t a32 = (uint32_t)gpu_addr;
            uint32_t z32 = (uint32_t)size;
            if ((cbx->vbo_valid & bit) && cbx->vbo_addr[idx] == a32 && cbx->vbo_size[idx] == z32) {
                return;
            }
            cbx->vbo_valid     |= bit;
            cbx->vbo_addr[idx]  = a32;
            cbx->vbo_size[idx]  = z32;
        } else {
            cbx->vbo_valid &= ~bit;
        }
    }
    cbx->rec_mut_mask |= MUT_VBO;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_VERTEX_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
        REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)));
    if (__builtin_expect(r == NULL, 0)) {
        r = (CmdBindRec *)rec_alloc_hdr_no_cpu(
            &cbx->base, (uint16_t)CMD_BIND_VERTEX_BUFFERS, (uint8_t)sizeof(CmdBindRec), 0u,
            REC_SIZE_H(sizeof(CmdBindRec), sizeof(NvnBufRange)), REC_VSIZE(sizeof(NvnBufRange)));
    }
    r->a = 0u;
    r->b = clamp_u16((uint64_t)idx);
    r->c = 1u;
    NvnBufRange *br = (NvnBufRange *)((uint8_t *)r + sizeof(CmdBindRec));
    br->address = gpu_addr;
    br->size    = size;
}

ACNH_HOT void nvn_cbx_bind_program(NvnCmdBufEx *cbx, uint64_t prog_va, uint32_t stages) {
    if (__builtin_expect(!cbx, 0)) return;
    uint64_t prog_host = 0ull;
    if (__builtin_expect(prog_va != 0ull, 1)) {
#if UINTPTR_MAX == 0xFFFFFFFFu
        prog_host = (uint64_t)nvn_lwbrx32(g_guest_base, (uint32_t)prog_va);
#else
        prog_host = le_ld64(g_guest_base + (uint32_t)prog_va);
#endif
    }
    uint64_t stg64 = (uint64_t)stages;
    if ((cbx->ff_valid & DEDUP_PROG) &&
        cbx->last_prog == prog_host && cbx->last_prog_stages == stg64) {
        return;
    }
    cbx->ff_valid        |= DEDUP_PROG;
    cbx->last_prog        = prog_host;
    cbx->last_prog_stages = stg64;
    cbx->rec_mut_mask    |= MUT_PROG;
    CmdRec2 * __restrict r = (CmdRec2 *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_BIND_PROGRAM, (uint8_t)sizeof(CmdRec2), 0u,
        (uint32_t)sizeof(CmdRec2), 16u);
    if (__builtin_expect(r == NULL, 0)) {
        r = (CmdRec2 *)rec_alloc_hdr_no_cpu(
            &cbx->base, (uint16_t)CMD_BIND_PROGRAM, (uint8_t)sizeof(CmdRec2), 0u,
            (uint32_t)sizeof(CmdRec2), 16u);
    }
    r->x[0] = prog_host;
    r->x[1] = stg64;
}

ACNH_HOT void nvn_cbx_set_render_enable(NvnCmdBufEx *cbx, bool enable) {
    if (__builtin_expect(!cbx, 0)) return;
    uint8_t en = enable ? 1u : 0u;
    if ((cbx->ff_valid & DEDUP_RENDER_ENABLE) && cbx->last_render_enable == en) return;
    cbx->ff_valid           |= DEDUP_RENDER_ENABLE;
    cbx->last_render_enable  = en;
    cbx->rec_mut_mask       |= MUT_FF;
    if (__builtin_expect(rec_try_hdr_fast(&cbx->base, (uint16_t)CMD_SET_RENDER_ENABLE,
                                          (uint8_t)sizeof(CmdHdr), en,
                                          (uint32_t)sizeof(CmdHdr), 8u) == NULL, 0)) {
        (void)rec_alloc_hdr_no_cpu(&cbx->base, (uint16_t)CMD_SET_RENDER_ENABLE,
                                   (uint8_t)sizeof(CmdHdr), en,
                                   (uint32_t)sizeof(CmdHdr), 8u);
    }
}

static inline void cbx_set_stencil_no_cpu(NvnCmdBufEx * __restrict cbx, uint16_t kind,
                                          uint16_t face, uint32_t val) {
    if (stencil_dedup_update(cbx, (uint32_t)kind, face, (uint8_t)val)) return;
    cbx->rec_mut_mask |= MUT_FF;
    CmdBindRec * __restrict r = (CmdBindRec *)rec_try_hdr_fast(
        &cbx->base, (uint16_t)CMD_SET_STENCIL, (uint8_t)sizeof(CmdBindRec), 0u,
        (uint32_t)sizeof(CmdBindRec), 8u);
    if (__builtin_expect(r == NULL, 0)) {
        r = (CmdBindRec *)rec_alloc_hdr_no_cpu(
            &cbx->base, (uint16_t)CMD_SET_STENCIL, (uint8_t)sizeof(CmdBindRec), 0u,
            (uint32_t)sizeof(CmdBindRec), 8u);
    }
    r->a = kind;
    r->b = face;
    r->c = val;
}

// Fused direct fixed-function apply for sead::GraphicsContext::apply (0x029a6380):
// zero guest-stack roundtrips, deduped compact records, drops no-op SetDepthClamp.
ACNH_HOT void nvn_cbx_apply_gfx_ctx(NvnCmdBufEx * __restrict cbx, const uint8_t * __restrict ctx) {
    if (__builtin_expect(!cbx || !ctx, 0)) return;
    uint32_t bm8 = le_ld32(ctx + 0x04u) & 0xffu;

    // 1. Per-target blend states
    if (bm8 != 0u) {
        uint32_t rem = bm8;
        while (rem != 0u) {
            uint32_t t = (uint32_t)__builtin_ctz(rem);
            rem &= (rem - 1u);
            const uint8_t *b = ctx + t * 6u;
            uint8_t bs[8];
            bs[0] = (uint8_t)t;
            bs[1] = b[0x28u];
            bs[2] = b[0x2au];
            bs[3] = b[0x29u];
            bs[4] = b[0x2bu];
            bs[5] = b[0x2cu];
            bs[6] = b[0x2du];
            bs[7] = 0u;
            uint64_t raw;
            memcpy(&raw, bs, 8u);
            uint32_t bit = 1u << t;
            if (!(cbx->blend_valid & bit) || cbx->last_blend[t] != raw) {
                cbx->blend_valid   |= bit;
                cbx->last_blend[t]  = raw;
                cbx->rec_mut_mask  |= MUT_FF;
                uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
                    &cbx->base, (uint16_t)CMD_BIND_BLEND, (uint8_t)sizeof(CmdHdr), 0u,
                    REC_SIZE_H(sizeof(CmdHdr), 8u), 16u);
                if (__builtin_expect(r == NULL, 0)) {
                    r = (uint8_t *)rec_alloc_hdr_no_cpu(
                        &cbx->base, (uint16_t)CMD_BIND_BLEND, (uint8_t)sizeof(CmdHdr), 0u,
                        REC_SIZE_H(sizeof(CmdHdr), 8u), 16u);
                }
                memcpy(r + sizeof(CmdHdr), &raw, 8u);
            }
        }
    }

    // 2. Color state
    {
        uint8_t cs[4] = { (uint8_t)bm8, 3u, 8u, 0u };
        uint32_t raw;
        memcpy(&raw, cs, 4u);
        if (!(cbx->ff_valid & DEDUP_COLOR) || cbx->last_color != raw) {
            cbx->ff_valid     |= DEDUP_COLOR;
            cbx->last_color    = raw;
            cbx->rec_mut_mask |= MUT_FF;
            uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
                &cbx->base, (uint16_t)CMD_BIND_COLOR, (uint8_t)sizeof(CmdHdr), 0u,
                REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
            if (__builtin_expect(r == NULL, 0)) {
                r = (uint8_t *)rec_alloc_hdr_no_cpu(
                    &cbx->base, (uint16_t)CMD_BIND_COLOR, (uint8_t)sizeof(CmdHdr), 0u,
                    REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
            }
            memcpy(r + sizeof(CmdHdr), &raw, 4u);
        }
    }

    // 3. Blend color
    {
        uint32_t cb_bits[4];
        cb_bits[0] = le_ld32(ctx + 0x08u);
        cb_bits[1] = le_ld32(ctx + 0x0cu);
        cb_bits[2] = le_ld32(ctx + 0x10u);
        cb_bits[3] = le_ld32(ctx + 0x14u);
        if (!(cbx->ff_valid & DEDUP_BLEND_COLOR) ||
            cbx->last_blend_color_bits[0] != cb_bits[0] ||
            cbx->last_blend_color_bits[1] != cb_bits[1] ||
            cbx->last_blend_color_bits[2] != cb_bits[2] ||
            cbx->last_blend_color_bits[3] != cb_bits[3]) {
            cbx->ff_valid                 |= DEDUP_BLEND_COLOR;
            cbx->last_blend_color_bits[0]  = cb_bits[0];
            cbx->last_blend_color_bits[1]  = cb_bits[1];
            cbx->last_blend_color_bits[2]  = cb_bits[2];
            cbx->last_blend_color_bits[3]  = cb_bits[3];
            cbx->rec_mut_mask             |= MUT_FF;
            uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
                &cbx->base, (uint16_t)CMD_SET_BLEND_COLOR, (uint8_t)sizeof(CmdHdr), 0u,
                REC_SIZE_H(sizeof(CmdHdr), 16u), REC_VSIZE(16u));
            if (__builtin_expect(r == NULL, 0)) {
                r = (uint8_t *)rec_alloc_hdr_no_cpu(
                    &cbx->base, (uint16_t)CMD_SET_BLEND_COLOR, (uint8_t)sizeof(CmdHdr), 0u,
                    REC_SIZE_H(sizeof(CmdHdr), 16u), REC_VSIZE(16u));
            }
            memcpy(r + sizeof(CmdHdr), cb_bits, 16u);
        }
    }

    // 4. Channel mask state
    {
        uint32_t cm = le_ld32(ctx + 0x1cu);
        if (!(cbx->ff_valid & DEDUP_CMASK) || cbx->last_cmask != cm) {
            cbx->ff_valid     |= DEDUP_CMASK;
            cbx->last_cmask    = cm;
            cbx->rec_mut_mask |= MUT_FF;
            uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
                &cbx->base, (uint16_t)CMD_BIND_CHANNEL_MASK, (uint8_t)sizeof(CmdHdr), 0u,
                REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
            if (__builtin_expect(r == NULL, 0)) {
                r = (uint8_t *)rec_alloc_hdr_no_cpu(
                    &cbx->base, (uint16_t)CMD_BIND_CHANNEL_MASK, (uint8_t)sizeof(CmdHdr), 0u,
                    REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
            }
            memcpy(r + sizeof(CmdHdr), &cm, 4u);
        }
    }

    // 5. Depth-stencil state + optional dynamic stencil ref/mask/vmask
    uint8_t stencil_en = ctx[0x03u];
    {
        uint8_t ds[8];
        ds[0] = ctx[0x00u];
        ds[1] = ctx[0x01u];
        ds[2] = ctx[0x64u];
        ds[3] = stencil_en;
        uint8_t sf = (uint8_t)(ctx[0x6au] & 0x0fu);
        ds[4] = (uint8_t)(sf | (sf << 4));
        uint32_t ops = ((uint32_t)ctx[0x67u] & 0x0fu) |
                       (((uint32_t)ctx[0x68u] & 0x0fu) << 4) |
                       (((uint32_t)ctx[0x69u] & 0x0fu) << 8);
        uint32_t pk = ops | (ops << 12);
        ds[5] = (uint8_t)(pk & 0xffu);
        ds[6] = (uint8_t)((pk >> 8) & 0xffu);
        ds[7] = (uint8_t)((pk >> 16) & 0xffu);
        uint64_t raw;
        memcpy(&raw, ds, 8u);
        if (!(cbx->ff_valid & DEDUP_DS) || cbx->last_ds != raw) {
            cbx->ff_valid     |= DEDUP_DS;
            cbx->last_ds       = raw;
            cbx->rec_mut_mask |= MUT_FF;
            uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
                &cbx->base, (uint16_t)CMD_BIND_DEPTH_STENCIL, (uint8_t)sizeof(CmdHdr), 0u,
                REC_SIZE_H(sizeof(CmdHdr), 8u), 16u);
            if (__builtin_expect(r == NULL, 0)) {
                r = (uint8_t *)rec_alloc_hdr_no_cpu(
                    &cbx->base, (uint16_t)CMD_BIND_DEPTH_STENCIL, (uint8_t)sizeof(CmdHdr), 0u,
                    REC_SIZE_H(sizeof(CmdHdr), 8u), 16u);
            }
            memcpy(r + sizeof(CmdHdr), &raw, 8u);
        }
    }
    if (__builtin_expect(stencil_en != 0u, 0)) {
        cbx_set_stencil_no_cpu(cbx, 2u, 3u, le_ld32(ctx + 0x24u));
        cbx_set_stencil_no_cpu(cbx, 1u, 3u, 0xffu);
        cbx_set_stencil_no_cpu(cbx, 0u, 3u, le_ld32(ctx + 0x20u));
    }

    // 6. Polygon state + compact 24B polygon offset clamp (SetDepthClamp is a no-op)
    {
        uint8_t po[4];
        po[0] = ctx[0x65u];
        po[1] = 1u;
        po[2] = ctx[0x6bu];
        po[3] = (ctx[0x6du] & 1u) ? 7u : 0u;
        uint32_t raw;
        memcpy(&raw, po, 4u);
        if (!(cbx->ff_valid & DEDUP_POLY) || cbx->last_poly != raw) {
            cbx->ff_valid     |= DEDUP_POLY;
            cbx->last_poly     = raw;
            cbx->rec_mut_mask |= MUT_FF;
            uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
                &cbx->base, (uint16_t)CMD_BIND_POLYGON, (uint8_t)sizeof(CmdHdr), 0u,
                REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
            if (__builtin_expect(r == NULL, 0)) {
                r = (uint8_t *)rec_alloc_hdr_no_cpu(
                    &cbx->base, (uint16_t)CMD_BIND_POLYGON, (uint8_t)sizeof(CmdHdr), 0u,
                    REC_SIZE_H(sizeof(CmdHdr), 4u), 16u);
            }
            memcpy(r + sizeof(CmdHdr), &raw, 4u);
        }
    }
    {
        uint32_t pof[3];
        pof[0] = le_ld32(ctx + 0x58u);
        pof[1] = le_ld32(ctx + 0x5cu);
        pof[2] = le_ld32(ctx + 0x60u);
        if (!(cbx->ff_valid & DEDUP_POLY_OFFSET) ||
            cbx->last_poly_offset_bits[0] != pof[0] ||
            cbx->last_poly_offset_bits[1] != pof[1] ||
            cbx->last_poly_offset_bits[2] != pof[2]) {
            cbx->ff_valid                 |= DEDUP_POLY_OFFSET;
            cbx->last_poly_offset_bits[0]  = pof[0];
            cbx->last_poly_offset_bits[1]  = pof[1];
            cbx->last_poly_offset_bits[2]  = pof[2];
            cbx->rec_mut_mask             |= MUT_FF;
            uint8_t * __restrict r = (uint8_t *)rec_try_hdr_fast(
                &cbx->base, (uint16_t)CMD_SET_POLYGON_OFFSET, (uint8_t)sizeof(CmdHdr), 0u,
                REC_SIZE_H(sizeof(CmdHdr), 12u), 8u);
            if (__builtin_expect(r == NULL, 0)) {
                r = (uint8_t *)rec_alloc_hdr_no_cpu(
                    &cbx->base, (uint16_t)CMD_SET_POLYGON_OFFSET, (uint8_t)sizeof(CmdHdr), 0u,
                    REC_SIZE_H(sizeof(CmdHdr), 12u), 8u);
            }
            memcpy(r + sizeof(CmdHdr), pof, 12u);
        }
    }
}

#define E(name) { #name, hle_##name }

const NvnProcEntry g_nvn_cmdbuf_procs[] = {
    E(nvnCommandBufferInitialize), E(nvnCommandBufferFinalize), E(nvnCommandBufferSetDebugLabel),
    E(nvnCommandBufferAddCommandMemory), E(nvnCommandBufferAddControlMemory),
    E(nvnCommandBufferGetCommandMemorySize), E(nvnCommandBufferGetCommandMemoryUsed),
    E(nvnCommandBufferGetCommandMemoryFree), E(nvnCommandBufferGetControlMemorySize),
    E(nvnCommandBufferGetControlMemoryUsed), E(nvnCommandBufferGetControlMemoryFree),
    E(nvnCommandBufferSetMemoryCallback), E(nvnCommandBufferGetMemoryCallback),
    E(nvnCommandBufferSetMemoryCallbackData), E(nvnCommandBufferGetMemoryCallbackData),
    E(nvnCommandBufferSetCommandMemoryCallbackEnabled),
    E(nvnCommandBufferBeginRecording), E(nvnCommandBufferEndRecording),
    E(nvnCommandBufferIsRecording),

    E(nvnCommandBufferBindProgram), E(nvnCommandBufferBindBlendState),
    E(nvnCommandBufferBindChannelMaskState), E(nvnCommandBufferBindColorState),
    E(nvnCommandBufferBindDepthStencilState), E(nvnCommandBufferBindMultisampleState),
    E(nvnCommandBufferBindPolygonState), E(nvnCommandBufferBindVertexAttribState),
    E(nvnCommandBufferBindVertexStreamState),
    E(nvnCommandBufferBindVertexBuffers), E(nvnCommandBufferBindVertexBuffer),
    E(nvnCommandBufferBindUniformBuffers), E(nvnCommandBufferBindUniformBuffer),
    E(nvnCommandBufferBindStorageBuffers), E(nvnCommandBufferBindStorageBuffer),
    E(nvnCommandBufferBindTextures), E(nvnCommandBufferBindTexture),
    E(nvnCommandBufferBindImages), E(nvnCommandBufferBindImage),
    E(nvnCommandBufferBindSeparateTextures), E(nvnCommandBufferBindSeparateTexture),
    E(nvnCommandBufferBindSeparateSamplers), E(nvnCommandBufferBindSeparateSampler),
    E(nvnCommandBufferBindTransformFeedbackBuffers), E(nvnCommandBufferBindTransformFeedbackBuffer),
    E(nvnCommandBufferBindCoverageModulationTable),
    E(nvnCommandBufferSetTexturePool), E(nvnCommandBufferSetSamplerPool),
    E(nvnCommandBufferSetRenderTargets),
    E(nvnCommandBufferSetViewports), E(nvnCommandBufferSetViewport),
    E(nvnCommandBufferSetScissors), E(nvnCommandBufferSetScissor),
    E(nvnCommandBufferSetDepthRanges), E(nvnCommandBufferSetDepthRange),
    E(nvnCommandBufferSetBlendColor), E(nvnCommandBufferSetStencilRef),
    E(nvnCommandBufferSetStencilMask), E(nvnCommandBufferSetStencilValueMask),
    E(nvnCommandBufferSetPrimitiveRestart), E(nvnCommandBufferSetAlphaRef),
    E(nvnCommandBufferSetDepthBounds), E(nvnCommandBufferSetPolygonOffsetClamp),
    E(nvnCommandBufferSetLineWidth), E(nvnCommandBufferSetPointSize),
    E(nvnCommandBufferSetSampleMask), E(nvnCommandBufferSetRenderEnable),
    E(nvnCommandBufferSetRenderEnableConditional),
    E(nvnCommandBufferSetDepthClamp), E(nvnCommandBufferSetRasterizerDiscard),
    E(nvnCommandBufferSetConservativeRasterEnable), E(nvnCommandBufferSetConservativeRasterDilate),
    E(nvnCommandBufferSetSubpixelPrecisionBias), E(nvnCommandBufferSetViewportSwizzles),
    E(nvnCommandBufferSetStencilCullCriteria), E(nvnCommandBufferSetColorReductionEnable),
    E(nvnCommandBufferSetColorReductionThresholds), E(nvnCommandBufferSetTiledCacheAction),
    E(nvnCommandBufferSetTiledCacheTileSize), E(nvnCommandBufferSetShaderScratchMemory),
    E(nvnCommandBufferSetPatchSize), E(nvnCommandBufferSetInnerTessellationLevels),
    E(nvnCommandBufferSetOuterTessellationLevels), E(nvnCommandBufferSetProgramSubroutines),
    E(nvnCommandBufferSaveZCullData), E(nvnCommandBufferRestoreZCullData),
    E(nvnCommandBufferSetCopyRowStride), E(nvnCommandBufferSetCopyImageStride),
    E(nvnCommandBufferGetCopyRowStride), E(nvnCommandBufferGetCopyImageStride),

    E(nvnCommandBufferClearColor), E(nvnCommandBufferClearColori), E(nvnCommandBufferClearColorui),
    E(nvnCommandBufferClearDepthStencil),
    E(nvnCommandBufferClearTexture), E(nvnCommandBufferClearTexturei), E(nvnCommandBufferClearTextureui),
    E(nvnCommandBufferClearBuffer),
    E(nvnCommandBufferDiscardColor), E(nvnCommandBufferDiscardDepthStencil),

    E(nvnCommandBufferDrawArrays), E(nvnCommandBufferDrawArraysInstanced),
    E(nvnCommandBufferDrawElements), E(nvnCommandBufferDrawElementsBaseVertex),
    E(nvnCommandBufferDrawElementsInstanced),
    E(nvnCommandBufferDrawArraysIndirect), E(nvnCommandBufferDrawElementsIndirect),
    E(nvnCommandBufferMultiDrawArraysIndirectCount), E(nvnCommandBufferMultiDrawElementsIndirectCount),
    E(nvnCommandBufferDrawTransformFeedback), E(nvnCommandBufferDrawTexture),
    E(nvnCommandBufferDispatchCompute), E(nvnCommandBufferDispatchComputeIndirect),
    E(nvnCommandBufferBeginTransformFeedback), E(nvnCommandBufferEndTransformFeedback),
    E(nvnCommandBufferPauseTransformFeedback), E(nvnCommandBufferResumeTransformFeedback),

    E(nvnCommandBufferCopyBufferToTexture), E(nvnCommandBufferCopyTextureToBuffer),
    E(nvnCommandBufferCopyTextureToTexture), E(nvnCommandBufferCopyBufferToBuffer),
    E(nvnCommandBufferDownsample), E(nvnCommandBufferDownsampleTextureView),
    E(nvnCommandBufferTiledDownsample), E(nvnCommandBufferTiledDownsampleTextureView),
    E(nvnCommandBufferResolveDepthBuffer), E(nvnCommandBufferUpdateUniformBuffer),

    E(nvnCommandBufferFenceSync), E(nvnCommandBufferWaitSync), E(nvnCommandBufferBarrier),
    E(nvnCommandBufferSignalEvent), E(nvnCommandBufferWaitEvent),
    E(nvnCommandBufferReportCounter), E(nvnCommandBufferReportValue),
    E(nvnCommandBufferResetCounter),
    E(nvnCommandBufferCallCommands), E(nvnCommandBufferCopyCommands),
    E(nvnCommandBufferInsertDebugMarker), E(nvnCommandBufferInsertDebugMarkerDynamic),
    E(nvnCommandBufferInsertDebugMarkerStatic), E(nvnCommandBufferPushDebugGroup),
    E(nvnCommandBufferPushDebugGroupDynamic), E(nvnCommandBufferPushDebugGroupStatic),
    E(nvnCommandBufferPopDebugGroup), E(nvnCommandBufferPopDebugGroupId),
};
const size_t g_nvn_cmdbuf_proc_count = sizeof(g_nvn_cmdbuf_procs) / sizeof(g_nvn_cmdbuf_procs[0]);
