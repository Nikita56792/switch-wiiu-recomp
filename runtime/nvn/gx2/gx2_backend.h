// Native Wii U Latte (GX2) backend internal interface for the Switch NVN API layer.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <coreinit/cache.h>
#include <coreinit/core.h>
#include <coreinit/memfrmheap.h>
#include <coreinit/memheap.h>
#include <coreinit/thread.h>
#include <coreinit/time.h>
#include <gfd.h>
#include <gx2/clear.h>
#include <gx2/context.h>
#include <gx2/display.h>
#include <gx2/draw.h>
#include <gx2/enum.h>
#include <gx2/event.h>
#include <gx2/mem.h>
#include <gx2/registers.h>
#include <gx2/sampler.h>
#include <gx2/shaders.h>
#include <gx2/state.h>
#include <gx2/surface.h>
#include <gx2/swap.h>
#include <gx2/texture.h>
#include <gx2/utils.h>

extern void GX2ExpandDepthBuffer(GX2DepthBuffer *depthBuffer);

#include "nvn.h"
#include "shader_pak.h"

// ---- Output display constants
#define GX2_TV_WIDTH         1280u
#define GX2_TV_HEIGHT         720u
#define GX2_TV_576P_WIDTH    1024u
#define GX2_TV_576P_HEIGHT    576u
#define GX2_DRC_WIDTH         854u
#define GX2_DRC_HEIGHT        480u

// Reserved hashes for built-in / present / compute-to-PS entries inside wiiu_shaders.pak ('WSPK')
#define WSHP_HASH_CAS_VS          0x4341535F56530001ull
#define WSHP_HASH_CAS_FS          0x4341535F46530001ull
#define WSHP_HASH_FALLBACK_VS     0x46424B5F56530001ull
#define WSHP_HASH_FALLBACK_SOLID  0x46424B5F46530001ull
#define WSHP_HASH_FALLBACK_TEX    0x46424B5F46530002ull

// Optional pre-transcoded Wii U native texture magic in guest pool storage ('WGTX')
#define WGTX_MAGIC                0x58544757u

// ---- Device state (gx2_device.c)
// Padded into distinct 32-byte-aligned cacheline blocks (Espresso L1/L2 cache line = 32 bytes)
// to eliminate false sharing between Core 0 (AcnhGx2Owner) and Core 1 (AcnhMain).
typedef struct Gx2Device {
    // ---- Block 0: Init-time / read-mostly handles & config
    bool             initialized __attribute__((aligned(32)));
    uint32_t        *cmd_buf_pool;
    GX2ContextState *ctx;

    // Foreground-bucket scanbuffers
    void            *tv_scan_buf;
    uint32_t         tv_scan_size;
    bool             tv_scan_fg;
    void            *drc_scan_buf;
    uint32_t         drc_scan_size;
    bool             drc_scan_fg;

    // Primary TV/DRC render targets in MEM2: tv_cb (1024x576 default when hw_scanout_576p=1,
    // 1280x720 if opt-out) + dummy 64x64 tv_db so MEM1 stays dedicated to 3D RTs + HiZ.
    GX2ColorBuffer   tv_cb;
    bool             tv_cb_mem1;
    GX2DepthBuffer   tv_db;
    bool             tv_db_mem1;

    GX2ColorBuffer   drc_cb;
    bool             drc_cb_mem1;
    bool             drc_mirror_tv;
    bool             drc_enabled;
    bool             hw_scanout_576p;    // 576p tv_cb + 100%-DRS direct HW scanout bypass (opt-out hw_scanout_576p=0)
    bool             enable_fxaa;        // 1-pass Luma-FXAA in 576p present pass (opt-out enable_fxaa=0)

    // Present CAS full-screen triangle & triple-buffered UBO + sampler
    void            *cas_vbo;
    void            *cas_ubo[3];
    GX2Sampler       cas_sampler;
    float            cas_sharpness;
    int              swap_interval;

    // Cafe OS GX2 owner thread & sync primitives (immutable after init)
    WiiuThread      *owner_wiiu_thread;
    OSThread        *owner_thread;
    int              owner_core;
    WiiuMutex       *rpc_mtx;
    WiiuCond        *rpc_req_cv;
    WiiuCond        *rpc_done_cv;
    volatile bool    rpc_init_done;
    volatile bool    rpc_shutdown;
    WiiuCond        *fg_state_cv;
    WiiuCond        *fg_resume_cv;
    volatile uint32_t fg_releasing;
    volatile uint32_t fg_released;
    volatile uint32_t fg_acquire_req;
    volatile uint32_t owner_exited;

    // ---- Block 1: Core 0 (AcnhGx2Owner) hot-written state
    bool             in_render_pass __attribute__((aligned(32)));
    bool             gpu_faulted;
    bool             ctx_dirty;          // true after GX2Clear*/GX2CopySurface/GX2CopyColorBufferToScanBuffer

    // Dynamic Resolution Scaling (DRS: 8 quantized Latte-tile-aligned steps, 56.25%..100%)
    float            drs_scale_x;
    float            drs_scale_y;
    float            drs_min_scale;
    float            drs_max_scale;
    float            drs_ema_ms;
    float            drs_cpu_ema_ms;     // asymmetric EMA of Core 1 CPU frame time (ms) for CPU-aware DRS & FXAA
    float            frame_drs_scale;    // latched per-frame DRS scale applied to 3D scene RTs only
    float            last_gpu_busy_ms;   // measured true GPU active span (t_first_gpu_kick -> t_gpu_retire)
    uint64_t         flip_wait_ns;       // GPU stall time inside gx2_replay_flip_ubo_ring()
    uint64_t         t_first_gpu_kick_ns;// wall time of first GPU batch kick in current frame
    uint64_t         t_first_flush_ns;   // wall time of first actual GX2Flush() in current frame
    uint8_t          drs_step_idx;       // 0=56.25%, 1=62.5%, 2=68.75%, 3=75%, 4=81.25%, 5=87.5%, 6=93.75%, 7=100%
    uint8_t          drs_panic_streak;   // consecutive frames above panic threshold (28.5ms x6 heavy outdoor / 28.0ms x4 <700)
    uint8_t          drs_high_streak;    // consecutive frames above high threshold (24.5ms or dt>36ms & ema>23.5ms)
    uint8_t          drs_low_streak;     // consecutive frames below step-up threshold (<18.5ms or dt<=34.5ms & <20.5ms)
    int8_t           drs_override_step;  // -1=auto, 0..7=forced DRS step
    bool             drs_enabled;
    uint32_t         drs_low_draw_streak;// consecutive non-3D frames before resetting DRS to 100%
    float            win_drawn_drs_x;
    float            win_drawn_drs_y;
    uint32_t         last_frame_draws;   // previous frame draw count (for adaptive 2x aniso cap)

    // Core 0 frame counters + live FPS/frametime/5-phase telemetry
    uint64_t         frame_count;
    uint64_t         frame_start_ns;
    uint64_t         win_stat_start_ns;
    uint32_t         win_stat_frames;
    float            win_stat_min_ms;
    float            win_stat_max_ms;
    uint64_t         win_work_ns_sum;    // Active CPU+GX2 work before swap/flip wait
    uint64_t         win_wait_ns_sum;    // VSync/GPU swap wait
    uint64_t         win_cpu_ns_sum;     // Core 1 CPU + NVN recording between present end & submit
    uint64_t         win_cpu_wait_ns_sum;// Core 1 wait time on Core 0 FIFO / present slot
    uint64_t         win_replay_ns_sum;  // Core 0 GX2 replay (execute_batch_direct)
    uint64_t         win_present_ns_sum; // Core 0 gx2_present (CAS + scanbuffer + swap + flush)
    uint64_t         win_flip_ns_sum;    // Post-swap flip_ubo_ring + reap + trim
    uint64_t         win_gpu_ns_sum;     // True GPU active span sum
    uint64_t         cur_frame_replay_ns;
    uint64_t         cur_frame_owner_idle_after_flush_ns;
    OSTime           submit_ts_cache;    // Cached GX2GetLastSubmittedTimeStamp() per submit
    OSTime           frame_end_ts[8];    // Exact post-present GX2Flush() timestamp per frame (ring indexed by frame & 7)
    uint64_t         frame_end_id[8];    // Frame number corresponding to frame_end_ts[i]
    uint32_t         frame_draws;
    uint32_t         frame_passes;
    uint32_t         frame_clears;
    uint32_t         frame_win_draws;
    uint32_t         frame_depth_draws;
    uint32_t         frame_tex_uploads;
    uint32_t         frame_ubo_wraps;
    uint32_t         frame_drains;
    uint32_t         frame_flushes;
    uint32_t         frame_sync_waits;
    uint32_t         total_drains;
    uint32_t         total_flushes;
    uint32_t         total_shader_misses;
    uint64_t         last_vs_hash;
    uint64_t         last_fs_hash;

    // MEM1 accounting (separating true MEM1 OOM fallbacks from reserve-gated MEM2 placements)
    uint32_t         mem1_rt_allocs;
    uint32_t         mem2_rt_fallbacks;  // true MEM1 OOM fallbacks inside gx2_rt_alloc()
    uint32_t         mem2_rt_gated;      // intentionally routed to MEM2 by reserve gate

    // Core 0 FIFO consumer indices (separate cacheline from Core 1 producer indices)
    volatile uint32_t fifo_head __attribute__((aligned(32)));
    volatile uint32_t owner_sleeping;
    volatile uint32_t batch_done_hi_pre;
    volatile uint32_t batch_done_lo;
    volatile uint32_t batch_done_hi_post;

    // ---- Block 2: Core 1 (AcnhMain) hot-written state
    uint64_t         cpu_frame_start_ns __attribute__((aligned(32))); // Core 1 AcnhMain wall time start
    uint64_t         cpu_rpc_wait_ns;    // Time Presentation Thread blocked waiting on Core 0 FIFO / present slot
    uint64_t         cpu_main_wait_ns;   // Time AcnhMain blocked waiting on GPU fences / Core 0 RPC
    uint64_t         last_cpu_frame_ns;  // Measured pure Core 1 CPU+NVN time for the latest frame
    uint64_t         last_cpu_wait_ns;   // Measured Core 1 FIFO/present wait time for the latest frame
    uint64_t         submit_seq;
    volatile uint32_t fifo_tail;
    volatile uint32_t fifo_waiters;
    uint32_t         in_flight_presents;
    volatile uint32_t batch_waiters;
    volatile uint32_t batch_submit_hi_pre;
    volatile uint32_t batch_submit_lo;
    volatile uint32_t batch_submit_hi_post;
} Gx2Device;

extern Gx2Device g_gx2;
// True on retail/Aroma 1 GiB Wii U hardware (boot MEM2 <= 920 MiB); false on Cemu 2.6 (~1014 MiB).
// Gates real-Latte native Little-Endian fast paths while keeping Cemu 2.6 100% byte-identical.
extern bool      g_gx2_is_real_wiiu;
// True when retail MEM2 policy is active (either real Wii U or retail_mem_policy=1 in acnh_mem.cfg).
// NEVER flips g_gx2_is_real_wiiu so Cemu MoltenVK/endianness ABI stays 100% intact.
extern bool      g_gx2_retail_mem_policy;
extern bool      g_gx2_poly_offset_arg0_is_scale;

typedef struct Gx2TexBackend Gx2TexBackend;

void  gx2_exec_on_owner(void (*fn)(void *), void *arg);
void  gx2_enqueue_batch(const uint64_t *handles, int count);
void  gx2_enqueue_destroy_tex(Gx2TexBackend *b);
void  gx2_enqueue_destroy_sampler(void *sb);
void  gx2_enqueue_destroy_program(NvnProgram *prog);
bool  gx2_enqueue_evict_tex_range(uint64_t base, uint64_t end);
void  gx2_destroy_tex_backend_on_owner(Gx2TexBackend *b);
void  gx2_destroy_sampler_backend_on_owner(void *sb);
void  gx2_tex_evict_guest_range_on_owner(uint64_t base, uint64_t end);
void  gx2_pump_owner_queue(uint64_t wait_ns);

// Static SQ GPR shader mode (VS + PS GPRs == 0xF8 = 248, stack == 0x100 = 256):
// Single static partition 0x30 (48 VS GPRs) / 0xC8 (200 PS GPRs) covers all 4,178 shaders
// (verified max_vs_gprs == 42 <= 48) with maximum PS wave occupancy and ZERO mid-frame
// GX2SetShaderModeEx() GPU pipeline drains!
static inline void gx2_set_default_shader_mode(void) {
    GX2SetShaderModeEx(GX2_SHADER_MODE_UNIFORM_BLOCK, 0x30, 0x40, 0, 0, 0xC8, 0xC0);
}
static inline void gx2_set_compact_shader_mode(void) {
    gx2_set_default_shader_mode();
}
static inline void gx2_set_high_vs_shader_mode(void) {
    GX2SetShaderModeEx(GX2_SHADER_MODE_UNIFORM_BLOCK, 0x50, 0x40, 0, 0, 0xA8, 0xC0);
}
// Real Wii U gx2.rpl hardware requirement (matching WUT WHBGfxClearColor):
// GX2ClearColor, GX2ClearDepthStencilEx, GX2CopySurface*, and GX2CopyColorBufferToScanBuffer
// run internal GX2 helper shaders that detach GX2ContextState and reset shader mode to
// UNIFORM_REGISTER. Restoring GX2SetContextState + UNIFORM_BLOCK + HalfZ before the next draw
// prevents all uniform blocks from reading 0.0 (pure black screen on real Latte hardware).
static inline void gx2_restore_context_state(void) {
    if (g_gx2.ctx) {
        GX2SetContextState(g_gx2.ctx);
    }
    gx2_set_default_shader_mode();
    GX2SetRasterizerClipControlHalfZ(GX2_TRUE, GX2_TRUE, GX2_TRUE);
    g_gx2.ctx_dirty = false;
}

// Program SQ_TEX_RESOURCE_WORD4.ENDIAN_SWAP (bits [13:12] of regs[2]) for CPU-uploaded BE textures.
// Real Wii U gx2.rpl GX2InitTextureRegs() writes ENDIAN_SWAP=0 (NONE = Little-Endian) for all 64
// formats, whereas Cemu 2.6 ignores WORD4.ENDIAN_SWAP and unconditionally byte-swaps ONLY
// UINT/SINT_R32_G32_B32_A32 (8in32) and UINT/SINT_R16_G16_B16_A16 (8in16), reading every other
// 16/32-bit format as Little-Endian. Pairing BE staging with WORD4.ENDIAN_SWAP for those two
// formats makes real Latte R700 hardware and Cemu 2.6 decode identically bit-for-bit.
static inline void gx2_init_texture_regs_cpu_be(GX2Texture *tex) {
    GX2InitTextureRegs(tex);
    switch (tex->surface.format) {
    case GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32:
    case GX2_SURFACE_FORMAT_SINT_R32_G32_B32_A32:
        tex->regs[2] = (tex->regs[2] & ~(3u << 12)) | (2u << 12); // SQ_ENDIAN_8IN32
        break;
    case GX2_SURFACE_FORMAT_UINT_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_SINT_R16_G16_B16_A16:
        tex->regs[2] = (tex->regs[2] & ~(3u << 12)) | (1u << 12); // SQ_ENDIAN_8IN16
        break;
    default:
        break;
    }
}

// Real Wii U gx2.rpl GX2InitTextureRegs() treats compMap == 0x00000000 (R,R,R,R) as unset
// and overwrites SQ_TEX_RESOURCE_WORD4 DST_SEL_X/Y/Z/W with default RGBA (0x00010203).
// Always re-stamp DST_SEL_X/Y/Z/W (regs[2] bits [27:16]) from tex->compMap unconditionally.
static inline void gx2_init_texture_regs_exact(GX2Texture *tex, bool cpu_be) {
    if (cpu_be) gx2_init_texture_regs_cpu_be(tex);
    else        GX2InitTextureRegs(tex);
    uint32_t cm = tex->compMap;
    uint32_t dst_sel = (((cm >> 24) & 7u) << 16)
                     | (((cm >> 16) & 7u) << 19)
                     | (((cm >>  8) & 7u) << 22)
                     | (((cm >>  0) & 7u) << 25);
    tex->regs[2] = (tex->regs[2] & ~(0xFFFu << 16)) | dst_sel;
}

// Native Little-Endian texture regs for tex2d cbuf/GMem buffers on real Wii U Latte HW
// (SQ_TEX_RESOURCE_WORD4.ENDIAN_SWAP = 0, verified via [gx2/endian-probe] U32x4=0).
// On Cemu 2.6 (!g_gx2_is_real_wiiu), falls back to BE-swapped regs matching Cemu's
// unconditional 8in32 swap on UINT_R32_G32_B32_A32.
static inline void gx2_init_texture_regs_tex2d(GX2Texture *tex) {
    if (g_gx2_is_real_wiiu) {
        GX2InitTextureRegs(tex);
        tex->regs[2] &= ~(3u << 12); // SQ_ENDIAN_NONE (0 = native Little-Endian)
    } else {
        gx2_init_texture_regs_cpu_be(tex);
    }
}

void  gx2_device_init(void);
void  gx2_device_init_async(void);
void  gx2_device_wait_init(void);
int   nvn_wiiu_init_async(void);
int   nvn_wiiu_wait_init(void);
void  gx2_device_shutdown(void);
void  gx2_device_signal_stop(void);
void  gx2_device_shutdown_bounded(uint64_t timeout_ns);
void  gx2_device_release_foreground(void);
void  gx2_device_acquire_foreground(void);
void  gx2_register_cpu_main_thread(void);
bool  gx2_drain_completed(void);
void  gx2_movie_drain_on_owner(void);
void  gx2_present(NvnTexture *tex, const int crop[4]);

// 32 MiB MEM1 eDRAM render-target allocator with automatic MEM2 fallback
void *gx2_rt_alloc(size_t size, size_t align, bool *out_in_mem1);
void  gx2_rt_free(void *ptr, bool in_mem1);

// DRS & CAS controls
void  gx2_drs_set_scale(float sx, float sy);
void  gx2_drs_get_scale(float *sx, float *sy);
void  gx2_drs_update(uint64_t frame_ns);
void  gx2_drs_update_gpu(float gpu_busy_ms, uint32_t snap_draws, uint32_t snap_passes, float dt_ms);
void  gx2_drs_update_gpu_cpu(float gpu_busy_ms, float cpu_ms, uint32_t snap_draws, uint32_t snap_passes, float dt_ms);
void  gx2_drs_set_override(int step_idx);
void  gx2_cas_set_sharpness(float sharpness);
bool  gx2_hw_scanout_576p_enabled(void);
bool  gx2_fxaa_enabled(void);

// ---- Textures, render targets, samplers, and zero-copy MEM2 buffers (gx2_textures.c)
typedef struct Gx2TexBackend {
    GX2Texture       tex;
    GX2ColorBuffer   cb;
    GX2DepthBuffer   db;
    bool             has_cb;
    bool             has_db;
    bool             image_mem1;
    bool             mip_mem1;
    bool             hiz_mem1;
    bool             is_depth;
    bool             is_compressed;
    bool             is_rt;
    bool             is_pinned_shadow; // persistent MEM1 768x768 D16 shadow surface (never recycled/freed)
    bool             is_zc_linear;   // true when tex.surface.image points directly into guest arena (e.g. font atlas)
    bool             gpu_owned;      // true once rendered into (don't overwrite from CPU pool)
    bool             dirty_upload;   // guest pool bytes modified; needs deswizzle + tiled copy
    bool             ready;          // true once tiled GX2CopySurface completed
    bool             db_needs_expand;// true after HiZ depth clear/draw until GX2ExpandDepthBuffer()
    bool             cb_inval_dirty; // true after color clear/draw until lazy CB->TEX GX2Invalidate
    bool             cb_inval_mip_dirty; // true after color clear/draw to mip > 0 until CB->TEX GX2Invalidate
    bool             db_inval_dirty; // true after depth/stencil clear/draw until lazy DB->TEX GX2Invalidate
    bool             needs_initial_clear; // lazy clear for recycled RTs (skipped if first op is full clear)
    uint8_t          fast_flags;     // R4: 1-byte summary of slow-path texture state (0 == clean & ready)
    float            drs_x;          // active DRS horizontal scale written into this RT (1.0 = unscaled)
    float            drs_y;          // active DRS vertical scale written into this RT (1.0 = unscaled)
    uint64_t         last_pool_gen;
    uint64_t         last_used_frame;
    uint64_t         last_hash_frame;// 1-based frame_count when linear texture was last hashed
    uint64_t         cleared_frame;  // ACNH clear-on-bind tracking
    uint64_t         guest_size;     // cached tegra_total_size(&t->layout)
    OSTime           last_used_ts;   // last GX2 timestamp when texture was touched
    uint32_t         last_zc_flush_sub; // submit gen when zero-copy linear texture was last flushed
    uint32_t         last_font_gen;  // s_font_atlas_write_gen when zero-copy font atlas was last invalidated
    uint32_t         surf_gen;       // bumped whenever tex.surface layout/ptr changes
    uint8_t          cemu_font_nonce;// Cemu 2.6 only: 4-bit LSB nonce at offset 0..3 to defeat sparse texture hash
    GX2SurfaceFormat gx2_fmt;
    uint32_t         nvn_fmt;
    uint32_t         width, height, depth, layers, levels;
    // Wave Q4 C1: Per-RT clean-clear tracking for 0-draw passes (0 = dirty/unknown).
    // clean_kind: 0=dirty, 1=color (clean_raw[0..3]), 2=depth/stencil (clean_raw[0]=depth_bits, clean_raw[1]=flags).
    uint8_t          clean_kind;
    uint8_t          clean_st_val;
    uint8_t          clean_st_mask;
    uint8_t          clean_mip;
    uint16_t         clean_slice;
    uint32_t         clean_raw[4];
    float            clean_drs_x;
    float            clean_drs_y;
    uint32_t         clean_surf_gen;  // must match surf_gen (catches recycle/realloc/DRS change)
    const void      *clean_image;     // must match surface.image (catches backing buffer swap)
    struct Gx2CbViewCache *cb_view_cache; // lazy 8-entry (mip, slice, nsl, fmt) CB view cache
    struct Gx2DbViewCache *db_view_cache; // lazy 8-entry (mip, slice, nsl) DB view cache
} Gx2TexBackend;

// R4: 1-byte fast_flags summary on Gx2TexBackend (0u == ready, uploaded, no inval/expand/clear/zc_linear).
#define GX2_TEX_FF_NOT_READY    ((uint8_t)(1u << 0))
#define GX2_TEX_FF_DIRTY_UPLOAD ((uint8_t)(1u << 1))
#define GX2_TEX_FF_NEEDS_CLEAR  ((uint8_t)(1u << 2))
#define GX2_TEX_FF_DB_EXPAND    ((uint8_t)(1u << 3))
#define GX2_TEX_FF_CB_INVAL     ((uint8_t)(1u << 4))
#define GX2_TEX_FF_DB_INVAL     ((uint8_t)(1u << 5))
#define GX2_TEX_FF_ZC_LINEAR    ((uint8_t)(1u << 6))
#define GX2_TEX_FF_INVAL_MASK   ((uint8_t)(GX2_TEX_FF_NEEDS_CLEAR | GX2_TEX_FF_DB_EXPAND | \
                                           GX2_TEX_FF_CB_INVAL | GX2_TEX_FF_DB_INVAL))

static inline void gx2_tex_sync_fast_flags(Gx2TexBackend *b) {
    uint8_t f = 0u;
    if (!b->ready)              f |= GX2_TEX_FF_NOT_READY;
    if (b->dirty_upload)        f |= GX2_TEX_FF_DIRTY_UPLOAD;
    if (b->needs_initial_clear) f |= GX2_TEX_FF_NEEDS_CLEAR;
    if (b->db_needs_expand)     f |= GX2_TEX_FF_DB_EXPAND;
    if (b->cb_inval_dirty)      f |= GX2_TEX_FF_CB_INVAL;
    if (b->db_inval_dirty)      f |= GX2_TEX_FF_DB_INVAL;
    if (b->is_zc_linear)        f |= GX2_TEX_FF_ZC_LINEAR;
    b->fast_flags = f;
}

GX2SurfaceFormat  gx2_format_from_nvn(uint32_t nvn_fmt, bool is_rt, bool *out_alpha_one);
GX2SurfaceDim     gx2_dim_from_nvn(uint32_t nvn_target);
uint32_t          gx2_comp_map_for_view(const NvnTexture *t, const NvnTextureView *view, bool alpha_one);
GX2AttribFormat   gx2_attrib_format_from_nvn(uint32_t nvn_fmt, GX2EndianSwapMode *out_swap, uint32_t *out_mask);
uint32_t          gx2_attrib_byte_size(uint32_t nvn_fmt);
uint32_t          gx2_guest_dirty_gen_at(uint64_t guest_addr, uint64_t size, bool *out_coherent);
bool              gx2_guest_range_is_coherent(uint64_t guest_addr, uint64_t size);
void              gx2_flush_guest_buffer_noncoh(uint64_t guest_addr, uint64_t size);
void              gx2_defer_free_mem2(void *ptr, OSTime retire_ts);
Gx2TexBackend    *gx2_tex_get_or_create(NvnTexture *t, bool for_rt);
GX2ColorBuffer   *gx2_tex_ensure_color_target(NvnTexture *t, const NvnTextureView *view);
GX2DepthBuffer   *gx2_tex_ensure_depth_target(NvnTexture *t, const NvnTextureView *view);
void              gx2_tex_ensure_initial_clear(Gx2TexBackend *b);
void              gx2_tex_mark_dirty(NvnTexture *t);
void              gx2_tex_queue_upload(NvnTexture *t, Gx2TexBackend *b);
extern volatile uint32_t g_gx2_pending_uploads;
extern volatile uint32_t g_gx2_upload_flush_gen;
extern uint32_t          g_gx2_drs_rt_live_count;
void              gx2_tex_set_drs(Gx2TexBackend *b, float dx, float dy);
bool              gx2_tex_has_pending_uploads(void);
void              gx2_tex_flush_pending_uploads(void);
void              gx2_tex_sync_dirty_linear_outside_pass(void);
void              gx2_tex_notify_font_atlas_updated(void);
void              gx2_tex_set_font_atlas_hook_active(void);
void              gx2_tex_mark_font_atlas_dirty_noflush(void);
void              gx2_tex_upload_linear_region(NvnTexture *dst_tex, const uint8_t *src_bytes,
                                               uint32_t src_row_pitch, uint32_t x, uint32_t y,
                                               uint32_t w, uint32_t h, uint32_t mip, uint32_t slice);
void              gx2_tex_readback_linear_region(NvnTexture *src_tex, uint8_t *dst_bytes,
                                                 uint32_t dst_row_pitch, uint32_t x, uint32_t y,
                                                 uint32_t w, uint32_t h, uint32_t mip, uint32_t slice);
uint64_t          gx2_tex_upload_linear_zerocopy(NvnTexture *dst_tex, const void *src_bytes,
                                                 size_t src_avail_bytes, uint32_t src_row_pitch,
                                                 uint32_t w, uint32_t h);
void              gx2_tex_copy_surface_queued(NvnTexture *src_tex, uint32_t src_mip, uint32_t src_slice,
                                              NvnTexture *dst_tex, uint32_t dst_mip, uint32_t dst_slice);
void              gx2_tex_copy_surface_region_queued(NvnTexture *src_tex, uint32_t src_mip, uint32_t src_slice,
                                                     int32_t sx, int32_t sy, int32_t sw, int32_t sh,
                                                     NvnTexture *dst_tex, uint32_t dst_mip, uint32_t dst_slice,
                                                     int32_t dx, int32_t dy);
GX2Sampler       *gx2_sampler_get_or_create(NvnSamplerDesc *d);
GX2Sampler       *gx2_sampler_get_point(NvnSamplerDesc *d);
GX2Sampler       *gx2_sampler_get_3d_linear(void);
GX2Sampler       *gx2_default_sampler(bool linear);
GX2Texture       *gx2_default_texture(void);
void              gx2_flush_guest_buffer(uint64_t guest_addr, uint64_t size, GX2InvalidateMode mode);
void              gx2_guest_mark_dirty(uint64_t guest_addr, uint64_t size);
void              gx2_guest_pool_changed(uint64_t guest_addr, uint64_t size);
#define GX2_DIRTY_PAGES ((uint32_t)((GUEST_SIZE + 0xFFFFull) >> 16))
extern volatile uint32_t g_gx2_pool_change_gen;
extern uint32_t          g_gx2_page_dirty_gen[GX2_DIRTY_PAGES];
extern uint32_t          g_gx2_noncoh_attr_clean_gen[GX2_DIRTY_PAGES];
extern uint32_t          g_gx2_noncoh_ubo_clean_gen[GX2_DIRTY_PAGES];
void              gx2_guest_flush_begin_submit(void);
uint32_t          gx2_guest_flush_cur_sub(void);
void              gx2_textures_init(void);
void              gx2_textures_shutdown(void);
void              gx2_textures_release_mem1_on_owner(void);
void              gx2_tex_reap_deferred(void);
void              gx2_tex_trim_mem2_budget(void);
void              gx2_tex_sweep_scene_rts(void);
void              gx2_tex_evict_guest_range(uint64_t base, uint64_t size);
bool              gx2_tex_reclaim_mem2_for_alloc(size_t need);

// ---- Shaders & FetchShader cache (gx2_shaders.c)
typedef struct Gx2ShaderProg {
    uint64_t         vs_hash;
    uint64_t         fs_hash;
    GX2VertexShader *vs;
    GX2PixelShader  *ps;
    ShaderPakEntry   pak;            // Full reflection metadata from 'WSPK' shader_pak.h
    bool             has_pak_meta;
    bool             is_fallback;
    bool             owns_shaders;
    // Precomputed compact binding tables & CB1 pointers (populated once in pak_slot_materialize)
    uint32_t         used_ubo_mask[2]; // bitmask of NVN UBO slots (k - 3) used per stage
    uint32_t         used_tex_mask[2]; // bitmask of NVN texture slots (0..31) used per stage
    uint8_t          ubo_to_bind[2][SHADER_PAK_MAX_CBUFS]; // NVN UBO slot -> GX2 bind (or SHADER_PAK_BIND_NONE)
    uint8_t          cbuf_cnt[2];
    uint8_t          cbuf_k[2][SHADER_PAK_MAX_CBUFS];
    uint8_t          cbuf_bind[2][SHADER_PAK_MAX_CBUFS];
    uint8_t          tex_cnt[2];
    uint8_t          tex_slot[2][SHADER_PAK_MAX_TEX];  // NVN texture slot index
    uint8_t          tex_unit[2][SHADER_PAK_MAX_TEX];  // GX2 texture unit
    uint8_t          tex_tslot[2][SHADER_PAK_MAX_TEX]; // original Maxwell t{i} index -> rscale[i + 1]
    uint8_t          tex_slot_to_unit[2][32];          // NVN tex slot -> GX2 unit (0xFF = unused; O(dirty) lookup)
    bool             tex_slot_unique[2];               // true when every used NVN tex slot maps to 1 GX2 unit
    const uint8_t   *cb1_ptr[2];
    uint32_t         cb1_sz[2];
    GX2Texture      *cb1_tex[2];     // cached static CB1-as-2D-texture (populated lazily in gx2_replay.c)
    uint16_t         ubo_max_sz[2][16]; // per-stage/bind clamped UBO byte size (0 = fallback 65536u)
    uint16_t         vs_attrib_mask;    // bitmask of VS semantic locations [0..15] read by sq_vtx_semantic[]
    int8_t           gpr_tier;          // 0=static(0x30/0xC8), 1=high-VS(0x50/0xA8, only if vs_gprs>48)
    uint32_t         lru_tick;
    uint64_t         last_used_frame;
    OSTime           last_used_ts;
} Gx2ShaderProg;

typedef struct VboSwapField {
    uint16_t off;
    uint16_t nbytes;
    uint8_t  swap;   // GX2EndianSwapMode
} VboSwapField;

#define VBO_SWAP_FIELDS_MAX 8u

typedef struct StreamSwapInfo {
    uint8_t      num_fields;
    uint32_t     max_end;       // max(off + hw_width) across all attribs on this stream
    uint32_t     stride;
    uint64_t     swap_sig;      // base FNV-1a signature over (num_fields, sorted fields[])
    VboSwapField fields[VBO_SWAP_FIELDS_MAX];
} StreamSwapInfo;

void             gx2_shaders_init(const char *pak_path);
void             gx2_shaders_shutdown(void);
void             gx2_shaders_clear_cb1_tex_ptrs(void);
extern uint32_t  g_gx2_shader_lru_clock;
Gx2ShaderProg   *gx2_shader_resolve(NvnProgram *prog, bool depth_only);
Gx2ShaderProg   *gx2_shader_lookup_key(uint64_t vs_hash, uint64_t fs_hash, uint32_t key_flags);
Gx2ShaderProg   *gx2_shader_lookup_vs_only(uint64_t vs_hash, uint32_t key_flags);
Gx2ShaderProg   *gx2_shader_lookup_hashes(uint64_t vs_hash, uint64_t fs_hash);
Gx2ShaderProg   *gx2_shader_get_cas(void);
Gx2ShaderProg   *gx2_shader_get_fxaa(void);
Gx2ShaderProg   *gx2_shader_get_fallback(bool textured);
Gx2ShaderProg   *gx2_shader_get_clear_color(void);
const uint8_t   *gx2_shader_cb1_lookup(uint64_t hash, uint32_t *out_size);
GX2FetchShader  *gx2_fetch_shader_get(uint16_t vs_attrib_mask, const uint32_t *attribs, int nattrib,
                                      const uint32_t streams[][2], int nstream);
GX2FetchShader  *gx2_fetch_shader_get_ex(uint16_t vs_attrib_mask, const uint32_t *attribs, int nattrib,
                                         const uint32_t streams[][2], int nstream,
                                         const StreamSwapInfo **out_swap,
                                         uint32_t *out_used_streams,
                                         uint16_t *out_swap_mask);
GX2FetchShader  *gx2_fetch_shader_get_fs_tri(void);
GX2FetchShader  *gx2_fetch_shader_get_clear_tri(void);

// ---- Compute fallback (gx2_compute_fb.c)
typedef struct Gx2ComputeBindings {
    NvnBufRange  ubos[16];
    NvnBufRange  ssbos[16];
    uint64_t     textures[16];
    uint64_t     images[8];
    NvnDescPool *tex_pool;
    NvnDescPool *smp_pool;
} Gx2ComputeBindings;

typedef void (*Gx2CpuComputeFn)(uint32_t gx, uint32_t gy, uint32_t gz,
                                const Gx2ComputeBindings *bindings);

void gx2_compute_init(void);
void gx2_compute_shutdown(void);
void gx2_compute_signal_stop(void);
bool gx2_compute_is_exited(void);
void gx2_compute_shutdown_bounded(uint64_t timeout_ns);
void gx2_compute_register_cpu(uint64_t cs_hash, const char *name, Gx2CpuComputeFn fn);
void gx2_compute_register_ps_pass(uint64_t cs_hash, const char *name, uint64_t ps_hash);
void gx2_compute_dispatch(NvnProgram *prog, uint32_t gx, uint32_t gy, uint32_t gz,
                          const Gx2ComputeBindings *bindings);

// ---- Replay helpers (gx2_replay.c)
void gx2_replay_init(void);
void gx2_replay_shutdown(void);
void gx2_replay_end_active_pass(void);
void gx2_replay_invalidate_state_cache(void);
void gx2_replay_after_copy_surface(const void *dst_img);
void gx2_replay_after_direct_scanout(void);
void gx2_register_cpu_main_thread(void);
void gx2_replay_forget_tex(const GX2Texture *tex);
void gx2_replay_forget_nvn_tex(const NvnTexture *tex);
void gx2_replay_forget_tex_pool(const NvnDescPool *pool);
void gx2_replay_forget_smp_pool(const NvnDescPool *pool);
void gx2_replay_forget_sampler(const GX2Sampler *smp);
void gx2_replay_forget_program(const NvnProgram *prog);
void gx2_replay_forget_shader_prog(const Gx2ShaderProg *sp);
void gx2_replay_mark_targets_dirty(void);
void gx2_replay_flip_ubo_ring(void);
void gx2_replay_on_gpu_sync(void);
void gx2_replay_flush_staged_cpu_to_gpu(void);
void gx2_replay_trim_mem2(size_t target_vbo_bytes, uint64_t min_idle_frames);
void gx2_replay_execute_batch_direct(const uint64_t *handles, int count);
