#!/usr/bin/env python3
"""Host unit tests for Wave B3 / Wave W.3 / Wave W.10 GX2 device invariants:
  1. 576p tv_cb (1024x576) + fullscreen GX2SetTVScale(1280, 720) + hw_scanout_576p=0 rollback config
  2. Full-swapchain Direct HW Scanout Bypass (win_drawn_drs == 1.0 even when 3D DRS < 100%)
     + SRGB->UNORM scanout normalization + fallback CAS sharpness cap <= 0.10f below 0.85f DRS
  3. Wave W.3 / W.10 GPU DRS Budget (<=25.0ms DDR3-safe cap, Airport/Tent 87.5-100% with
     dt=45.5ms Tent trap fix, Outdoor Island 68.75-75% smooth settle even when CPU-bound,
     Cemu 100%, 56.25% emergency >=700 draws & >28.5ms x6, and <20.0ms / <=34.5ms & <20.5ms step-up)
  4. Wave W.10 DRS-aware FXAA 3.11 Console hysteresis (0.625f DRS floor so outdoor 68.75%/75%
     and Tent 87.5% keep FXAA ON; DRS<100%: >=28.5ms x4 OFF -> Direct HW Scanout, <=24.5ms x30 ON;
     DRS=100%: >=23.0ms x4 OFF -> Direct HW Scanout, <=20.0ms x30 ON; safety exclusions)
  5. Wave W.3 SMP wakeup ordering + Wave W.10 HOME Menu safety (CB|DB GX2Invalidate before
     GX2Flush on release; wiiu_mem1_reinit before wiiu_fg_reinit on acquire)

Compiles real production helpers extracted directly from runtime/nvn/gx2/gx2_device.c.
"""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function

ROOT = Path(__file__).resolve().parents[1]
DEV_SRC = (ROOT / "runtime/nvn/gx2/gx2_device.c").read_text()
HDR_SRC = (ROOT / "runtime/nvn/gx2/gx2_backend.h").read_text()
PLAT_SRC = (ROOT / "runtime/core/wiiu_platform.c").read_text()
MAIN_SRC = (ROOT / "runtime/core/main_wiiu.c").read_text()

# ---- Structural invariants across gx2_backend.h & gx2_device.c
assert "#define GX2_TV_WIDTH         1280u" in HDR_SRC
assert "#define GX2_TV_HEIGHT         720u" in HDR_SRC
assert "#define GX2_TV_576P_WIDTH    1024u" in HDR_SRC
assert "#define GX2_TV_576P_HEIGHT    576u" in HDR_SRC
assert "bool             hw_scanout_576p;" in HDR_SRC
assert "bool  gx2_hw_scanout_576p_enabled(void);" in HDR_SRC
assert "float            drs_cpu_ema_ms;" in HDR_SRC
assert "void  gx2_drs_update_gpu_cpu(" in HDR_SRC

init_owner_fn = function(
    DEV_SRC[DEV_SRC.index("static void gx2_device_init_on_owner(void) {"):],
    "gx2_device_init_on_owner",
)
assert "const uint32_t tv_cb_w = use_576p ? GX2_TV_576P_WIDTH  : GX2_TV_WIDTH;" in init_owner_fn
assert "const uint32_t tv_cb_h = use_576p ? GX2_TV_576P_HEIGHT : GX2_TV_HEIGHT;" in init_owner_fn
assert "uint32_t tv_scale_w = GX2_TV_WIDTH, tv_scale_h = GX2_TV_HEIGHT;" in init_owner_fn
assert "uint32_t tv_scale_w = tv_cb_w" not in init_owner_fn
assert "GX2SetTVScale(tv_scale_w, tv_scale_h);" in init_owner_fn
assert "init_primary_color_buffer_mem2(&g_gx2.tv_cb, tv_cb_w, tv_cb_h)" in init_owner_fn
assert "GX2SetViewport(0.0f, 0.0f, (float)tv_cb_w, (float)tv_cb_h, 0.0f, 1.0f);" in init_owner_fn
assert "GX2SetScissor(0, 0, tv_cb_w, tv_cb_h);" in init_owner_fn
# SD 480p scanbuffers must NEVER receive 1280x720 or 1024x576 TV scale (stays 640x480 / 854x480)
assert "tv_scale_w = 640u; tv_scale_h = 480u;" in init_owner_fn
assert "tv_scale_w = 854u; tv_scale_h = 480u;" in init_owner_fn
# Scanbuffer allocation must keep valid GX2TVRenderMode (WIDE_720P / 480P)
assert "GX2TVRenderMode tv_render_mode = GX2_TV_RENDER_MODE_WIDE_720P;" in init_owner_fn
assert "GX2CalcTVSize(tv_render_mode," in init_owner_fn

fg_acq_owner_fn = function(
    DEV_SRC[DEV_SRC.index("static void gx2_fg_acquire_on_owner(void) {"):],
    "gx2_fg_acquire_on_owner",
)
assert "uint32_t tv_scale_w = GX2_TV_WIDTH, tv_scale_h = GX2_TV_HEIGHT;" in fg_acq_owner_fn
assert "GX2SetTVScale(tv_scale_w, tv_scale_h);" in fg_acq_owner_fn
assert "tv_scale_w = 640u; tv_scale_h = 480u;" in fg_acq_owner_fn
assert "tv_scale_w = 854u; tv_scale_h = 480u;" in fg_acq_owner_fn
assert "tv_cb_w" not in fg_acq_owner_fn and "tv_cb_h" not in fg_acq_owner_fn and "use_576p" not in fg_acq_owner_fn
# Wave W.4: Pre-Frame-1 foreground bounce must NEVER enable TV/DRC display before Frame 1!
assert "if (g_gx2.frame_count > 0ull)" in fg_acq_owner_fn
assert fg_acq_owner_fn.index("if (g_gx2.frame_count > 0ull)") < fg_acq_owner_fn.index("GX2SetTVEnable(GX2_TRUE);")
# Wave W.10 (H2 #3): Re-init 32 MiB MEM1 ExpHeap (idempotent) right before wiiu_fg_reinit()
assert "(void)wiiu_mem1_reinit();" in fg_acq_owner_fn
assert fg_acq_owner_fn.index("(void)wiiu_mem1_reinit();") < fg_acq_owner_fn.index("(void)wiiu_fg_reinit();")

init_dev_fn = function(DEV_SRC[DEV_SRC.index("void gx2_device_init("):], "gx2_device_init")
assert "read_hw_scanout_576p_config();" in init_dev_fn
assert "g_gx2.hw_scanout_576p   = s_hw_scanout_576p;" in init_dev_fn
assert "g_gx2.drs_cpu_ema_ms    = 0.0f;" in init_dev_fn
# Wave W.4: ProcUI fg callbacks MUST be registered BEFORE spawning Core 0 AcnhGx2Owner!
assert init_dev_fn.index("wiiu_platform_register_fg_cbs(gx2_device_release_foreground, gx2_device_acquire_foreground_begin);") < init_dev_fn.index('wiiu_thread_create("AcnhGx2Owner"')

wait_init_fn = function(DEV_SRC[DEV_SRC.index("void gx2_device_wait_init("):], "gx2_device_wait_init")
assert "wiiu_cond_wait(" not in wait_init_fn
assert "wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, 50000000ull);" in wait_init_fn
assert "wiiu_platform_proc_poll();" in wait_init_fn

exec_owner_fn = function(DEV_SRC[DEV_SRC.index("void gx2_exec_on_owner("):], "gx2_exec_on_owner")
assert "wiiu_cond_wait(" not in exec_owner_fn
assert "wiiu_cond_timedwait_ns(g_gx2.rpc_done_cv, g_gx2.rpc_mtx, 50000000ull);" in exec_owner_fn

present_fn = function(DEV_SRC[DEV_SRC.index("void gx2_present(NvnTexture *tex,"):], "gx2_present")
assert "gx2_can_direct_hw_scanout(src, crop, tv_w, tv_h," in present_fn
assert "gx2_scanout_copy_cb(&src->cb);" in present_fn
assert "GX2SetViewport(0.0f, 0.0f, (float)tv_w, (float)tv_h, 0.0f, 1.0f);" in present_fn
assert "GX2SetScissor(0, 0, tv_w, tv_h);" in present_fn
assert "gx2_present_cas_sharpness(g_gx2.cas_sharpness, g_gx2.frame_drs_scale)" in present_fn
assert "gx2_drs_update_gpu_cpu(drs_gpu_ms, cpu_ms, snap_draws, snap_passes, frame_ms);" in present_fn
# Wave W.4: Match W3.2 5 MiB VBO cache cap (no 4 MiB trim tug-of-war)
assert "gx2_replay_trim_mem2(5u << 20, 60u);" in present_fn
assert "gx2_replay_trim_mem2(4u << 20, 60u);" not in present_fn

# ---- Wave U3 + W.4 + W.10: Lock-free foreground release/acquire + ProcUI & cache-flush ordering invariants
fg_park_fn = function(DEV_SRC[DEV_SRC.index("static void gx2_fg_release_and_park_on_owner(void) {"):], "gx2_fg_release_and_park_on_owner")
assert fg_park_fn.index("GX2SetTVEnable(GX2_FALSE);") < fg_park_fn.index("GX2Flush();")
assert fg_park_fn.index("GX2SetDRCEnable(GX2_FALSE);") < fg_park_fn.index("GX2Flush();")
# Wave W.10 (H2 #1): Flush ALL deferred CB/DB tiles to MEM1/MEM2 strictly BEFORE GX2Flush() + idle wait
assert "GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER, NULL, 0);" in fg_park_fn
assert fg_park_fn.index("GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER, NULL, 0);") < fg_park_fn.index("GX2Flush();")

fg_rel_fn = function(DEV_SRC[DEV_SRC.index("void gx2_device_release_foreground(void) {"):], "gx2_device_release_foreground")
assert "wiiu_mutex_lock(" not in fg_rel_fn
assert "wiiu_cond_timedwait_ns(" not in fg_rel_fn
assert fg_rel_fn.index("&g_gx2.fg_acquire_req, 0u") < fg_rel_fn.index("gx2_fg_wake_owner_lockfree()")
assert fg_rel_fn.index("&g_gx2.fg_releasing,   1u") < fg_rel_fn.index("gx2_fg_wake_owner_lockfree()")
assert "OSSleepTicks(OSMillisecondsToTicks(2));" in fg_rel_fn

fg_acq_begin_fn = function(DEV_SRC[DEV_SRC.index("void gx2_device_acquire_foreground_begin(void) {"):], "gx2_device_acquire_foreground_begin")
assert "wiiu_mutex_lock(" not in fg_acq_begin_fn
assert "wiiu_cond_timedwait_ns(" not in fg_acq_begin_fn
assert "OSSleepTicks(" not in fg_acq_begin_fn
assert fg_acq_begin_fn.index("&g_gx2.fg_acquire_req, 1u") < fg_acq_begin_fn.index("gx2_fg_wake_owner_lockfree()")

fg_acq_wait_fn = function(DEV_SRC[DEV_SRC.index("void gx2_device_acquire_foreground_wait(void) {"):], "gx2_device_acquire_foreground_wait")
assert "wiiu_mutex_lock(" not in fg_acq_wait_fn
assert "wiiu_cond_timedwait_ns(" not in fg_acq_wait_fn
assert fg_acq_wait_fn.index("&g_gx2.fg_acquire_req, 1u") < fg_acq_wait_fn.index("gx2_fg_wake_owner_lockfree()")
assert "OSSleepTicks(OSMillisecondsToTicks(2));" in fg_acq_wait_fn

fg_acq_fn = function(DEV_SRC[DEV_SRC.index("void gx2_device_acquire_foreground(void) {"):], "gx2_device_acquire_foreground")
assert "gx2_device_acquire_foreground_begin();" in fg_acq_fn
assert "gx2_device_acquire_foreground_wait();" in fg_acq_fn

# ProcUI ordering in wiiu_platform.c: release BEFORE ProcUIDrawDoneRelease(), wait AFTER IN_FOREGROUND
proc_poll_fn = function(PLAT_SRC[PLAT_SRC.index("WiiuProcState wiiu_platform_proc_poll(void) {"):], "wiiu_platform_proc_poll")
assert proc_poll_fn.index('perform_fg_release_once("status=RELEASE_FOREGROUND");') < proc_poll_fn.index("ProcUIDrawDoneRelease();")
assert "gx2_device_acquire_foreground_wait();" in proc_poll_fn
assert "static FSMountSource __attribute__((aligned(64))) src;" in PLAT_SRC
assert "static char          __attribute__((aligned(64))) mnt[128];" in PLAT_SRC
assert "acnh_wiiu.prev.log" in PLAT_SRC
assert "avail >= (36u * 1024u * 1024u)" in PLAT_SRC
assert "PRE-FRAME-1 STALL" in PLAT_SRC

# main_wiiu.c boot ProcUI pump, 82 MiB reserve floor, and 50 ms (20 Hz) ProcUI loop
assert "const size_t MEM2_NON_ARENA_RESERVE_MIN = (82u << 20);" in MAIN_SRC
assert "gx2_pump_owner_queue(50000000ull);" in MAIN_SRC
assert "boot_pump_procui()" in MAIN_SRC

# ---- Wave W.3 + W.4: SMP idle wakeup ordering (g_gx2_fifo_pending=0 + SEQ_CST fence BEFORE gx2_notify_amc_idle)
notify_idle_fn = function(DEV_SRC[DEV_SRC.index("static inline void gx2_notify_amc_idle(void) {"):], "gx2_notify_amc_idle")
assert "__atomic_thread_fence(__ATOMIC_SEQ_CST);" in notify_idle_fn
assert "lwsync" not in notify_idle_fn

clear_notify_fn = function(DEV_SRC[DEV_SRC.index("static inline void gx2_clear_fifo_pending_and_notify_idle(void) {"):], "gx2_clear_fifo_pending_and_notify_idle")
assert clear_notify_fn.index("gx2_clear_fifo_pending_locked()") < clear_notify_fn.index("__atomic_thread_fence(__ATOMIC_SEQ_CST);")
assert clear_notify_fn.index("__atomic_thread_fence(__ATOMIC_SEQ_CST);") < clear_notify_fn.index("gx2_notify_amc_idle();")

owner_main_fn = function(DEV_SRC[DEV_SRC.index("static void gx2_owner_thread_main(void *arg) {"):], "gx2_owner_thread_main")
assert "if (g_gx2.frame_draws == 0u)" not in owner_main_fn
assert owner_main_fn.index("gx2_clear_fifo_pending_and_notify_idle();") < owner_main_fn.index("wiiu_cond_wait(g_gx2.rpc_req_cv, g_gx2.rpc_mtx);")
assert owner_main_fn.index("notify_idle = gx2_clear_fifo_pending_locked();") < owner_main_fn.index("if (notify_idle)")

rel_early_fn = function(DEV_SRC[DEV_SRC.index("static inline void gx2_release_present_slot_early(void) {"):], "gx2_release_present_slot_early")
assert rel_early_fn.index("notify_idle = gx2_clear_fifo_pending_locked();") < rel_early_fn.index("wiiu_cond_broadcast(g_gx2.rpc_done_cv);")
assert rel_early_fn.index("wiiu_mutex_unlock(g_gx2.rpc_mtx);") < rel_early_fn.index("gx2_notify_amc_idle();")

# Wave W.4 + W.8.1: Premature gx2_notify_amc_idle() AND unlocked wait_retire_light idle notify must be absent;
# pace_sleep and flip_wait only call gx2_clear_fifo_pending_and_notify_idle() under locked rpc_mtx when wait_to >= 2 ms.
assert "\n    gx2_notify_amc_idle();" not in present_fn
assert present_fn.count("gx2_clear_fifo_pending_and_notify_idle();") == 2
assert present_fn.count("if (wait_to >= 2000000ull) {") == 2
wait_retire_block = present_fn[present_fn.index("if (wait_retire_light && elapsed < 2500000ull) {"):]
wait_retire_block = wait_retire_block[:wait_retire_block.index("continue;")]
assert "gx2_clear_fifo_pending_and_notify_idle();" not in wait_retire_block
assert "gx2_present_select_fxaa(src, g_gx2.frame_draws," in present_fn
assert "&s_fxaa_active, &s_fxaa_streak);" in present_fn

parse_cfg_fn = function(DEV_SRC, "parse_hw_scanout_576p_buf")
scanout_copy_fn = function(DEV_SRC, "gx2_scanout_copy_cb")
can_bypass_fn = function(DEV_SRC, "gx2_can_direct_hw_scanout")
select_fxaa_fn = function(DEV_SRC, "gx2_present_select_fxaa")
cas_sharp_fn = function(DEV_SRC, "gx2_present_cas_sharpness")
assert "float hi_sharp = (base_sharp > 0.30f) ? base_sharp : 0.30f;" in cas_sharp_fn
assert "frame_drs_scale < 0.85f && dyn_sharp > 0.10f" in cas_sharp_fn
drs_decls_start = DEV_SRC.index("#define DRS_STEP_COUNT")
drs_decls_end = DEV_SRC.index("// Safe PPC32 rA=0")
drs_decls = DEV_SRC[drs_decls_start:drs_decls_end]
drs_update_fn = function(DEV_SRC, "gx2_drs_update_gpu")
drs_update_cpu_fn = function(DEV_SRC, "gx2_drs_update_gpu_cpu")

HARNESS = r'''
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint32_t GX2SurfaceDim;
typedef uint32_t GX2SurfaceFormat;
typedef uint32_t GX2AAMode;
typedef uint32_t GX2ScanTarget;

enum {
    GX2_SURFACE_DIM_TEXTURE_2D            = 1u,
    GX2_SURFACE_DIM_TEXTURE_3D            = 2u,
    GX2_AA_MODE1X                         = 0u,
    GX2_AA_MODE2X                         = 1u,
    GX2_SURFACE_FORMAT_UNORM_R8           = 0x0001u,
    GX2_SURFACE_FORMAT_UNORM_R8_G8        = 0x0007u,
    GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8  = 0x001Au,
    GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8   = 0x041Au,
    GX2_SURFACE_FORMAT_UNORM_R10_G10_B10_A2 = 0x0019u,
    GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10  = 0x0816u,
    GX2_SCAN_TARGET_TV                    = 1u << 0,
    GX2_SCAN_TARGET_DRC                   = 1u << 2,
};

typedef struct {
    GX2SurfaceDim    dim;
    uint32_t         width;
    uint32_t         height;
    GX2SurfaceFormat format;
    GX2AAMode        aa;
    void            *image;
} GX2Surface;

typedef struct {
    GX2Surface surface;
    uint32_t   viewMip;
    uint32_t   viewFirstSlice;
    uint32_t   viewNumSlices;
    uint32_t   regs[5];
} GX2ColorBuffer;

typedef struct {
    GX2Surface surface;
} GX2Texture;

typedef struct {
    GX2Texture       tex;
    GX2ColorBuffer   cb;
    bool             has_cb;
    bool             is_depth;
    bool             is_compressed;
    GX2SurfaceFormat gx2_fmt;
    uint32_t         width;
    uint32_t         height;
} Gx2TexBackend;

static bool g_gx2_is_real_wiiu = true;
static struct {
    bool     drc_enabled;
    float    last_gpu_busy_ms;
    int8_t   drs_override_step;
    bool     drs_enabled;
    uint32_t drs_low_draw_streak;
    uint8_t  drs_step_idx;
    uint8_t  drs_panic_streak;
    uint8_t  drs_high_streak;
    uint8_t  drs_low_streak;
    float    drs_ema_ms;
    float    drs_cpu_ema_ms;
    float    drs_scale_x;
    float    drs_scale_y;
    float    frame_drs_scale;
    float    drs_min_scale;
    float    drs_max_scale;
} g_gx2;

static uint32_t         g_init_cb_regs_calls = 0u;
static uint32_t         g_scan_copy_calls    = 0u;
static GX2ScanTarget    g_scan_targets[8];
static GX2SurfaceFormat g_scan_formats[8];
static uint32_t         g_scan_widths[8];
static uint32_t         g_scan_heights[8];
static uint32_t         g_scan_regs0[8];

static void GX2InitColorBufferRegs(GX2ColorBuffer *cb) {
    g_init_cb_regs_calls++;
    cb->regs[0] = (cb->surface.format << 16) | 0x5A5Au;
}

static void GX2CopyColorBufferToScanBuffer(const GX2ColorBuffer *cb, GX2ScanTarget target) {
    assert(g_scan_copy_calls < 8u);
    g_scan_targets[g_scan_copy_calls] = target;
    g_scan_formats[g_scan_copy_calls] = cb->surface.format;
    g_scan_widths[g_scan_copy_calls]  = cb->surface.width;
    g_scan_heights[g_scan_copy_calls] = cb->surface.height;
    g_scan_regs0[g_scan_copy_calls]   = cb->regs[0];
    g_scan_copy_calls++;
}

// PRODUCTION_CODE

static void reset_drs(bool real_wiiu, uint8_t start_step) {
    memset(&g_gx2, 0, sizeof g_gx2);
    g_gx2.drs_override_step = -1;
    g_gx2.drs_enabled       = true;
    g_gx2.drs_step_idx      = start_step;
    g_gx2.drs_min_scale     = s_drs_steps[DRS_ISLAND_EMERG_STEP];
    g_gx2.drs_max_scale     = 1.0f;
    g_gx2.frame_drs_scale   = s_drs_steps[start_step];
    g_gx2.drs_scale_x       = s_drs_steps[start_step];
    g_gx2.drs_scale_y       = s_drs_steps[start_step];
    g_gx2_is_real_wiiu      = real_wiiu;
    // Flush static s_was_island_heavy via 8 non-3D frames, then restore start_step.
    for (int i = 0; i < 8; i++) gx2_drs_update_gpu(0.0f, 0u, 0u, 16.6f);
    g_gx2.drs_step_idx        = start_step;
    g_gx2.drs_low_draw_streak = 0u;
    g_gx2.drs_ema_ms          = 0.0f;
    g_gx2.drs_cpu_ema_ms      = 0.0f;
    s_drs_cpu_ema_ms          = 0.0f;
    s_drs_pending_cpu         = -1.0f;
    g_gx2.drs_panic_streak    = 0u;
    g_gx2.drs_high_streak     = 0u;
    g_gx2.drs_low_streak      = 0u;
    g_gx2.frame_drs_scale     = s_drs_steps[start_step];
    g_gx2.drs_scale_x         = s_drs_steps[start_step];
    g_gx2.drs_scale_y         = s_drs_steps[start_step];
}

int main(void) {
    // ---- 1. hw_scanout_576p opt-out config parser
    assert(parse_hw_scanout_576p_buf("", true) == true);
    assert(parse_hw_scanout_576p_buf("arena_mb=744\nretail_mem_policy=1\n", true) == true);
    assert(parse_hw_scanout_576p_buf("# hw_scanout_576p=0\n; hw_scanout_576p=0\n", true) == true);
    assert(parse_hw_scanout_576p_buf("arena_mb=744\nhw_scanout_576p=0\n", true) == false);
    assert(parse_hw_scanout_576p_buf("  hw_scanout_576p = 0 \r\n", true) == false);
    assert(parse_hw_scanout_576p_buf("hw_scanout_576p=0\nhw_scanout_576p = 1\n", true) == true);
    puts("PASS: parse_hw_scanout_576p_buf defaults ON and honors acnh_mem.cfg opt-out");

    // ---- 2. Direct HW scanout bypass gating + SRGB->UNORM normalization
    uint8_t fake_img[64];
    Gx2TexBackend src;
    memset(&src, 0, sizeof src);
    src.width              = 1024u;
    src.height             = 576u;
    src.has_cb             = true;
    src.tex.surface.image  = fake_img;
    src.cb.surface.dim     = GX2_SURFACE_DIM_TEXTURE_2D;
    src.cb.surface.width   = 1024u;
    src.cb.surface.height  = 576u;
    src.cb.surface.format  = GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;
    src.cb.surface.aa      = GX2_AA_MODE1X;
    src.cb.surface.image   = fake_img;
    src.cb.viewMip         = 0u;
    src.cb.viewFirstSlice  = 0u;
    src.cb.viewNumSlices   = 1u;
    src.cb.regs[0]         = 0x11111111u;

    int full_crop[4]    = { 0, 0, 1024, 576 };
    int oversized_crop[4] = { 0, 0, 1280, 720 };
    int zero_crop[4]    = { 0, 0, 0, 0 };
    int sub_crop[4]     = { 0, 0, 768, 432 };
    int offset_crop[4]  = { 16, 0, 1024, 576 };

    // Positive: 100% DRS, 1024x576 SRGB/UNORM, full or NULL crop
    assert(gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    assert(gx2_can_direct_hw_scanout(&src, full_crop, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    assert(gx2_can_direct_hw_scanout(&src, oversized_crop, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    assert(gx2_can_direct_hw_scanout(&src, zero_crop, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    src.cb.surface.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    assert(gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    src.cb.surface.format = GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;

    // Positive: 3D DRS < 100% with full-frame swapchain (win_drawn_drs_x/y == 1.0f) MUST allow
    // zero-cost Direct HW Scanout when FXAA is OFF (no CAS jaggy-amplification!)
    assert(gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 0.875f,  1.0f, 1.0f, true));
    assert(gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 0.75f,   1.0f, 1.0f, true));
    assert(gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 0.6875f, 1.0f, 1.0f, true));
    assert(gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 0.625f,  1.0f, 1.0f, true));
    assert(gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 0.5625f, 1.0f, 1.0f, true));
    // Negative: swapchain RT itself drawn sub-rect (win_drawn_drs_x/y < 1.0f) MUST NOT bypass!
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 0.75f, 1.0f, true));
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 1.0f, 0.75f, true));
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 0.75f, 0.75f, 0.75f, true));
    // Negative: opt-out rollback flag disables bypass
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 1.0f, 1.0f, false));
    // Negative: sub-rect / offset crops must go through CAS
    assert(!gx2_can_direct_hw_scanout(&src, sub_crop, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    assert(!gx2_can_direct_hw_scanout(&src, offset_crop, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    // Negative: mismatched tv_cb dimensions (e.g. 1280x720)
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1280u, 720u, 1.0f, 1.0f, 1.0f, true));
    // Negative: unsupported format, missing CB, non-1x AA, or non-zero mip/slice
    src.cb.surface.format = GX2_SURFACE_FORMAT_UNORM_R10_G10_B10_A2;
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    src.cb.surface.format = GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;
    src.has_cb = false;
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    src.has_cb = true;
    src.cb.viewMip = 1u;
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    src.cb.viewMip = 0u;
    src.cb.surface.aa = GX2_AA_MODE2X;
    assert(!gx2_can_direct_hw_scanout(&src, NULL, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));
    src.cb.surface.aa = GX2_AA_MODE1X;

    // SRGB->UNORM normalization in gx2_scanout_copy_cb (does NOT mutate caller's src.cb!)
    g_gx2.drc_enabled = true;
    g_init_cb_regs_calls = 0u;
    g_scan_copy_calls = 0u;
    gx2_scanout_copy_cb(&src.cb);
    assert(g_init_cb_regs_calls == 1u);
    assert(g_scan_copy_calls == 2u);
    assert(g_scan_targets[0] == GX2_SCAN_TARGET_TV && g_scan_targets[1] == GX2_SCAN_TARGET_DRC);
    assert(g_scan_formats[0] == GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8);
    assert(g_scan_formats[1] == GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8);
    assert(g_scan_widths[0] == 1024u && g_scan_heights[0] == 576u);
    assert(g_scan_regs0[0] == ((GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8 << 16) | 0x5A5Au));
    assert(src.cb.surface.format == GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8); // original preserved!

    // UNORM CB copies directly with 0 GX2InitColorBufferRegs overhead
    src.cb.surface.format = GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    g_gx2.drc_enabled = false;
    g_init_cb_regs_calls = 0u;
    g_scan_copy_calls = 0u;
    gx2_scanout_copy_cb(&src.cb);
    assert(g_init_cb_regs_calls == 0u && g_scan_copy_calls == 1u);
    assert(g_scan_targets[0] == GX2_SCAN_TARGET_TV);
    puts("PASS: Full-swapchain direct HW scanout bypass (including DRS<100% when FXAA OFF) + SRGB->UNORM verified");

    // ---- 3. Recalibrated DRS: v10 CPU-bound immunity (Airport/interior stays 100%)
    reset_drs(true, DRS_MAX_STEP);
    for (int f = 0; f < 60; f++) {
        gx2_drs_update_gpu(20.0f, 450u, 20u, 42.0f); // CPU-bound 42ms, GPU only 20ms
    }
    assert(g_gx2.drs_step_idx == DRS_MAX_STEP && g_gx2.frame_drs_scale == 1.0f);
    for (int f = 0; f < 60; f++) {
        gx2_drs_update_gpu(23.0f, 550u, 20u, 42.0f); // CPU-bound 42ms, GPU 23ms <= 23.5ms
    }
    assert(g_gx2.drs_step_idx == DRS_MAX_STEP && g_gx2.frame_drs_scale == 1.0f);
    puts("PASS: CPU-bound frames (dt>36ms, gpu<=23.5ms) never trigger DRS step-down");

    // ---- 4. Airport / interiors (<600 draws): crisp 87.5-100% auto floor
    reset_drs(true, DRS_MAX_STEP);
    for (int f = 0; f < 40; f++) {
        gx2_drs_update_gpu(26.0f, 500u, 20u, 35.0f); // moderate GPU pressure, not panic (>28ms)
    }
    assert(g_gx2.drs_step_idx == DRS_INTERIOR_AUTO_STEP && g_gx2.frame_drs_scale == 0.875f);
    puts("PASS: Airport/interiors (<600 draws) stay crisp in 87.5%-100% under moderate GPU pressure");

    // ---- 5. Outdoor Island (>=600 draws): settles smoothly in 68.75%-75%; emergency 56.25% strictly >=700 & >28.5ms x6
    reset_drs(true, DRS_MAX_STEP);
    // Enter heavy outdoor Island on real Wii U -> preemptive jump to 75% (step 3)
    gx2_drs_update_gpu(21.0f, 850u, 30u, 33.3f);
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP && g_gx2.frame_drs_scale == 0.75f);
    // CPU-bound outdoor frames with GPU 22ms stay locked at 75%
    for (int f = 0; f < 30; f++) {
        gx2_drs_update_gpu(22.0f, 850u, 30u, 40.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP && g_gx2.frame_drs_scale == 0.75f);
    // Heavier outdoor GPU (26.5ms, <= 28.5ms) settles smoothly at 68.75% (step 2), NEVER drops to 62.5%/56.25%
    for (int f = 0; f < 40; f++) {
        gx2_drs_update_gpu(26.5f, 850u, 30u, 35.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_MIN_AUTO_STEP && g_gx2.frame_drs_scale == 0.6875f);
    // Even 28.2ms (<= 28.5ms) stays at 68.75% without triggering emergency panic!
    for (int f = 0; f < 30; f++) {
        gx2_drs_update_gpu(28.2f, 850u, 30u, 38.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_MIN_AUTO_STEP && g_gx2.frame_drs_scale == 0.6875f);
    // Genuine rain/night/5-star overload (>28.5ms) takes 6 consecutive frames to step 68.75->62.5,
    // and 6 more consecutive frames to reach emergency 56.25% (step 0)!
    g_gx2.drs_ema_ms = 29.5f;
    for (int f = 0; f < 5; f++) {
        gx2_drs_update_gpu(29.5f, 850u, 30u, 38.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_MIN_AUTO_STEP);
    gx2_drs_update_gpu(29.5f, 850u, 30u, 38.0f);
    assert(g_gx2.drs_step_idx == DRS_PANIC_STEP && g_gx2.frame_drs_scale == 0.625f);
    for (int f = 0; f < 5; f++) {
        gx2_drs_update_gpu(29.5f, 850u, 30u, 38.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_PANIC_STEP);
    gx2_drs_update_gpu(29.5f, 850u, 30u, 38.0f);
    assert(g_gx2.drs_step_idx == DRS_ISLAND_EMERG_STEP && g_gx2.frame_drs_scale == 0.5625f);
    // Leaving heavy outdoor (<700 draws) immediately clamps back up to 62.5%
    gx2_drs_update_gpu(29.5f, 650u, 25u, 38.0f);
    assert(g_gx2.drs_step_idx == DRS_PANIC_STEP && g_gx2.frame_drs_scale == 0.625f);
    puts("PASS: Outdoor Island settles in 68.75%-75%; emergency 56.25% requires >=700 draws & >28.5ms x6");

    // ---- 6. Step-up hysteresis: <20.5ms at <=34.5ms OR <20.0ms even when CPU-bound (dt>34.5ms)
    reset_drs(true, DRS_ISLAND_STEP); // start at 75% (step 3)
    for (int f = 0; f < 29; f++) {
        gx2_drs_update_gpu(20.2f, 500u, 20u, 33.3f); // <20.5ms & dt<=34.5ms
    }
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP);
    gx2_drs_update_gpu(20.2f, 500u, 20u, 33.3f);
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP + 1u && g_gx2.frame_drs_scale == 0.8125f);

    // CPU-bound frame (dt=44ms) with genuinely underloaded GPU (19.5ms < 20.0ms) MUST still step up!
    reset_drs(true, DRS_ISLAND_STEP);
    for (int f = 0; f < 29; f++) {
        gx2_drs_update_gpu(19.5f, 500u, 20u, 44.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP);
    gx2_drs_update_gpu(19.5f, 500u, 20u, 44.0f);
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP + 1u && g_gx2.frame_drs_scale == 0.8125f);

    // CPU-bound frame (dt=44ms) with mid GPU (20.3ms, between 20.0 and 20.5ms) holds steady!
    reset_drs(true, DRS_ISLAND_STEP);
    for (int f = 0; f < 50; f++) {
        gx2_drs_update_gpu(20.3f, 500u, 20u, 44.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP && g_gx2.frame_drs_scale == 0.75f);
    puts("PASS: Step-up hysteresis works for (<20.5ms & dt<=34.5ms) and CPU-bound (<20.0ms) x30");

    // ---- 7. Wave W.3 (Variant A): Hard <=24.5ms GPU DRS budget on Real Wii U (never forced to 100% by cpu_ema!)
    reset_drs(true, DRS_MAX_STEP);
    // Entering heavy outdoor Island (draws=900) while CPU-bound (cpu=55ms, gpu=25ms, dt=60ms)
    // immediately jumps to 75% (DRS_ISLAND_STEP) and settles smoothly at 68.75% (DRS_MIN_AUTO_STEP)!
    gx2_drs_update_gpu_cpu(25.0f, 55.0f, 900u, 30u, 60.0f);
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP && g_gx2.frame_drs_scale == 0.75f);
    for (int f = 0; f < 12; f++) {
        gx2_drs_update_gpu_cpu(25.0f, 55.0f, 900u, 30u, 60.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_MIN_AUTO_STEP && g_gx2.frame_drs_scale == 0.6875f);
    assert(fabsf(g_gx2.drs_cpu_ema_ms - 55.0f) < 0.05f);

    // cTitle/MainField (draws=726, cpu=55ms, gpu=26ms, dt=60ms) starting at 100% MUST step down to 68.75%!
    reset_drs(true, DRS_MAX_STEP);
    for (int f = 0; f < 30; f++) {
        gx2_drs_update_gpu_cpu(26.0f, 55.0f, 726u, 29u, 60.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_MIN_AUTO_STEP && g_gx2.frame_drs_scale == 0.6875f);

    // Starting at 68.75% on CPU-bound outdoor Island in the 21-23.5ms sweet spot (gpu=22.5ms, cpu=55ms)
    // MUST hold steady at 68.75% (never climbs to 100% and saturates MEM2 DDR3)!
    reset_drs(true, DRS_MIN_AUTO_STEP);
    for (int f = 0; f < 130; f++) {
        gx2_drs_update_gpu_cpu(22.5f, 55.0f, 726u, 29u, 60.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_MIN_AUTO_STEP && g_gx2.frame_drs_scale == 0.6875f);

    // Light outdoor view at 75% (measured W.9: 22.07ms GPU, 0ms wait) holds 75% comfortably!
    reset_drs(true, DRS_ISLAND_STEP);
    for (int f = 0; f < 60; f++) {
        gx2_drs_update_gpu_cpu(22.07f, 40.0f, 850u, 30u, 45.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_ISLAND_STEP && g_gx2.frame_drs_scale == 0.75f);

    // Outdoor panic recovery (56.25% -> 62.5% -> 68.75%) recovers cleanly under dt=45.5ms, gpu=24.5ms
    // and stops at 68.75% (NEVER overshoots to 87.5% on outdoor MainField!)
    reset_drs(true, DRS_ISLAND_EMERG_STEP);
    for (int f = 0; f < 60; f++) {
        gx2_drs_update_gpu_cpu(24.5f, 45.0f, 850u, 30u, 45.5f);
    }
    assert(g_gx2.drs_step_idx == DRS_MIN_AUTO_STEP && g_gx2.frame_drs_scale == 0.6875f);

    // Under genuinely light GPU load (gpu=17.5ms < 20.0ms, even with cpu=55ms), DRS still climbs smoothly!
    reset_drs(true, DRS_MIN_AUTO_STEP);
    for (int f = 0; f < 160; f++) {
        gx2_drs_update_gpu_cpu(17.5f, 55.0f, 726u, 29u, 60.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_MAX_STEP && g_gx2.frame_drs_scale == 1.0f);

    // On Cemu (g_gx2_is_real_wiiu=false), outdoor Island with fast desktop GPU (gpu=5ms) holds 100%!
    reset_drs(false, DRS_MAX_STEP);
    for (int f = 0; f < 60; f++) {
        gx2_drs_update_gpu_cpu(5.0f, 25.0f, 900u, 30u, 33.3f);
    }
    assert(g_gx2.drs_step_idx == DRS_MAX_STEP && g_gx2.frame_drs_scale == 1.0f);

    // Asymmetric EMA decay: exiting cpu_ema=55ms outdoor into 30 FPS interior (cpu=22ms) decays fast (0.5/0.5)
    reset_drs(true, DRS_MAX_STEP);
    gx2_drs_update_gpu_cpu(25.0f, 55.0f, 900u, 30u, 60.0f);
    assert(fabsf(g_gx2.drs_cpu_ema_ms - 55.0f) < 0.05f);
    gx2_drs_update_gpu_cpu(20.0f, 22.0f, 400u, 20u, 33.3f); // 55*0.5 + 22*0.5 = 38.5
    assert(fabsf(g_gx2.drs_cpu_ema_ms - 38.5f) < 0.05f);
    gx2_drs_update_gpu_cpu(20.0f, 22.0f, 400u, 20u, 33.3f); // 38.5*0.5 + 22*0.5 = 30.25
    assert(fabsf(g_gx2.drs_cpu_ema_ms - 30.25f) < 0.05f);
    puts("PASS: Variant A / W.10 DRS caps Real Wii U GPU budget <=25.0ms (outdoors 68.75-75%, Cemu 100%)");

    // ---- 8. 30 FPS interior thresholds + Wave W.10 Tent 87.5% recovery under dt=45.5ms, gpu=24.5ms
    reset_drs(true, DRS_MAX_STEP);
    for (int f = 0; f < 40; f++) {
        gx2_drs_update_gpu_cpu(24.8f, 22.0f, 450u, 20u, 33.3f); // <= 25.0ms holds 100%
    }
    assert(g_gx2.drs_step_idx == DRS_MAX_STEP && g_gx2.frame_drs_scale == 1.0f);
    for (int f = 0; f < 40; f++) {
        gx2_drs_update_gpu_cpu(25.5f, 22.0f, 450u, 20u, 33.3f); // > 25.0ms steps down to 87.5%
    }
    assert(g_gx2.drs_step_idx == DRS_INTERIOR_AUTO_STEP && g_gx2.frame_drs_scale == 0.875f);
    // At cpu=22ms & dt=44ms above interior floor (87.5%), gpu=20.3ms (> 20.0ms) holds, while gpu=19.5ms (< 20.0ms) steps up!
    reset_drs(true, DRS_INTERIOR_AUTO_STEP);
    for (int f = 0; f < 40; f++) {
        gx2_drs_update_gpu_cpu(20.3f, 22.0f, 450u, 20u, 44.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_INTERIOR_AUTO_STEP && g_gx2.frame_drs_scale == 0.875f);
    reset_drs(true, DRS_INTERIOR_AUTO_STEP);
    for (int f = 0; f < 30; f++) {
        gx2_drs_update_gpu_cpu(19.5f, 22.0f, 450u, 20u, 44.0f);
    }
    assert(g_gx2.drs_step_idx == DRS_INTERIOR_AUTO_STEP + 1u && g_gx2.frame_drs_scale == 0.9375f);

    // Tent trap fix (Wave W.10 B1): entering Tent (<500 draws, ~22 FPS, dt_ms=45.5ms, gpu_ms=24.5ms)
    // from MainField at 68.75% or 75% MUST recover cleanly to 87.5% (DRS_INTERIOR_AUTO_STEP) and hold!
    reset_drs(true, DRS_MIN_AUTO_STEP); // enter Tent from 68.75% outdoor MainField
    for (int f = 0; f < 45; f++) {      // 3 steps (68.75->75->81.25->87.5) x 15f = 45 frames
        gx2_drs_update_gpu_cpu(24.5f, 42.0f, 380u, 20u, 45.5f);
    }
    assert(g_gx2.drs_step_idx == DRS_INTERIOR_AUTO_STEP && g_gx2.frame_drs_scale == 0.875f);
    // Hold steady at 87.5% indefinitely (never drops back down, never oscillates)
    for (int f = 0; f < 60; f++) {
        gx2_drs_update_gpu_cpu(24.5f, 42.0f, 380u, 20u, 45.5f);
    }
    assert(g_gx2.drs_step_idx == DRS_INTERIOR_AUTO_STEP && g_gx2.frame_drs_scale == 0.875f);
    // Same check starting at 75% (DRS_ISLAND_STEP)
    reset_drs(true, DRS_ISLAND_STEP);
    for (int f = 0; f < 30; f++) {      // 2 steps (75->81.25->87.5) x 15f = 30 frames
        gx2_drs_update_gpu_cpu(24.5f, 42.0f, 420u, 20u, 45.5f);
    }
    assert(g_gx2.drs_step_idx == DRS_INTERIOR_AUTO_STEP && g_gx2.frame_drs_scale == 0.875f);
    puts("PASS: Interior 25.0ms/20.0ms thresholds + Tent 87.5% recovery under dt=45.5ms/gpu=24.5ms verified");

    // ---- 9. Wave W.10: DRS-aware GPU-budget FXAA hysteresis (0.625f floor; <100% DRS 28.5/24.5ms; 100% DRS 23.0/20.0ms)
    Gx2TexBackend fxaa_src;
    memset(&fxaa_src, 0, sizeof fxaa_src);
    fxaa_src.width             = 1024u;
    fxaa_src.height            = 576u;
    fxaa_src.has_cb            = true;
    fxaa_src.tex.surface.image = fake_img;
    fxaa_src.cb.surface.dim    = GX2_SURFACE_DIM_TEXTURE_2D;
    fxaa_src.cb.surface.width  = 1024u;
    fxaa_src.cb.surface.height = 576u;
    fxaa_src.cb.surface.format = GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;
    fxaa_src.cb.surface.aa     = GX2_AA_MODE1X;
    fxaa_src.cb.surface.image  = fake_img;
    fxaa_src.cb.viewMip        = 0u;
    fxaa_src.cb.viewFirstSlice = 0u;
    fxaa_src.cb.viewNumSlices  = 1u;
    fxaa_src.gx2_fmt           = GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;
    fxaa_src.is_depth          = false;
    fxaa_src.is_compressed     = false;

    // Menus / interiors / light scenes (gpu <= 22.9ms): stays ON, transient 1-3f spikes >=23ms filtered
    g_gx2.drs_cpu_ema_ms = 22.0f;
    bool    fxaa_st     = true;
    uint8_t fxaa_streak = 0u;
    assert(gx2_present_select_fxaa(&fxaa_src, 400u, 1.0f, 22.9f, true, false, &fxaa_st, &fxaa_streak) == true);
    for (int f = 0; f < 3; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 400u, 1.0f, 23.0f, true, false, &fxaa_st, &fxaa_streak) == true);
    }
    // Single frame below 23ms resets OFF streak -> no flicker!
    assert(gx2_present_select_fxaa(&fxaa_src, 400u, 1.0f, 22.5f, true, false, &fxaa_st, &fxaa_streak) == true);
    assert(fxaa_streak == 0u);

    // CPU-bound outdoor MainField (cpu_ema=55ms!): NO cpu_ema inflation -> 4 consecutive frames >=23.0ms disables FXAA!
    g_gx2.drs_cpu_ema_ms = 55.0f;
    for (int f = 0; f < 3; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 726u, 1.0f, 23.0f, true, false, &fxaa_st, &fxaa_streak) == true);
    }
    bool fxaa_after_4 = gx2_present_select_fxaa(&fxaa_src, 726u, 1.0f, 23.0f, true, false, &fxaa_st, &fxaa_streak);
    assert(fxaa_after_4 == false && fxaa_st == false && fxaa_streak == 0u);
    // Disabling FXAA at 100% DRS automatically enables Direct HW Scanout (!fxaa)!
    assert(!fxaa_after_4 && gx2_can_direct_hw_scanout(&fxaa_src, NULL, 1024u, 576u, 1.0f, 1.0f, 1.0f, true));

    // Deadband (20.1..22.9ms): stays OFF indefinitely (zero toggling after Direct HW Scanout drops gpu_ms to ~21ms!)
    for (int f = 0; f < 60; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 726u, 1.0f, 20.5f, true, false, &fxaa_st, &fxaa_streak) == false);
    }
    // Brief dip <=20.0ms (15f) interrupted by 21.0ms resets ON hold streak -> no rapid toggle!
    for (int f = 0; f < 15; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 400u, 1.0f, 19.5f, true, false, &fxaa_st, &fxaa_streak) == false);
    }
    assert(gx2_present_select_fxaa(&fxaa_src, 400u, 1.0f, 21.0f, true, false, &fxaa_st, &fxaa_streak) == false);
    assert(fxaa_streak == 0u);
    // Sustained light scene (<=20.0ms for 30 consecutive frames) cleanly re-enables FXAA!
    for (int f = 0; f < 29; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 400u, 1.0f, 20.0f, true, false, &fxaa_st, &fxaa_streak) == false);
    }
    assert(gx2_present_select_fxaa(&fxaa_src, 400u, 1.0f, 20.0f, true, false, &fxaa_st, &fxaa_streak) == true);
    assert(fxaa_st == true && fxaa_streak == 0u);

    // DRS floor 0.625f + DRS-aware hysteresis (28.5ms OFF / 24.5ms ON):
    // Tent (87.5%, 24.5ms) and outdoor MainField (75%/68.75%, 22-26ms) keep FXAA ON continuously!
    fxaa_st = true; fxaa_streak = 0u;
    assert(gx2_present_select_fxaa(&fxaa_src, 380u, 0.875f,  24.5f, true, false, &fxaa_st, &fxaa_streak) == true);
    for (int f = 0; f < 30; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 726u, 0.75f,   25.5f, true, false, &fxaa_st, &fxaa_streak) == true);
    }
    for (int f = 0; f < 30; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.6875f, 26.5f, true, false, &fxaa_st, &fxaa_streak) == true);
    }
    assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.625f,  28.4f, true, false, &fxaa_st, &fxaa_streak) == true);

    // Outdoor DRS panic (>=28.5ms x4) cleanly disables FXAA and routes directly to zero-cost Direct HW Scanout!
    for (int f = 0; f < 3; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.6875f, 28.5f, true, false, &fxaa_st, &fxaa_streak) == true);
    }
    // Single frame below 28.5ms resets OFF streak -> no flicker!
    assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.6875f, 28.0f, true, false, &fxaa_st, &fxaa_streak) == true);
    assert(fxaa_streak == 0u);
    for (int f = 0; f < 3; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.6875f, 28.5f, true, false, &fxaa_st, &fxaa_streak) == true);
    }
    bool outdoor_fxaa_off = gx2_present_select_fxaa(&fxaa_src, 850u, 0.6875f, 28.5f, true, false, &fxaa_st, &fxaa_streak);
    assert(outdoor_fxaa_off == false && fxaa_st == false && fxaa_streak == 0u);
    assert(!outdoor_fxaa_off && gx2_can_direct_hw_scanout(&fxaa_src, NULL, 1024u, 576u, 0.6875f, 1.0f, 1.0f, true));

    // DRS<100% deadband (24.6..28.4ms): stays OFF (zero toggling while Direct HW Scanout holds ~25.5ms)
    for (int f = 0; f < 60; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.6875f, 25.5f, true, false, &fxaa_st, &fxaa_streak) == false);
    }
    // Brief dip <=24.5ms (15f) interrupted by 25.0ms resets ON streak
    for (int f = 0; f < 15; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.75f, 24.0f, true, false, &fxaa_st, &fxaa_streak) == false);
    }
    assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.75f, 25.0f, true, false, &fxaa_st, &fxaa_streak) == false);
    assert(fxaa_streak == 0u);
    // Sustained normal outdoor load (<=24.5ms x30) cleanly re-enables FXAA at 75%/68.75%!
    for (int f = 0; f < 29; f++) {
        assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.75f, 24.5f, true, false, &fxaa_st, &fxaa_streak) == false);
    }
    assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.6875f, 24.5f, true, false, &fxaa_st, &fxaa_streak) == true);
    assert(fxaa_st == true && fxaa_streak == 0u);

    // Below 0.625f hard floor (0.5625f emergency DRS): FXAA immediately turns OFF -> Direct HW Scanout
    assert(gx2_present_select_fxaa(&fxaa_src, 850u, 0.5625f, 15.0f, true, false, &fxaa_st, &fxaa_streak) == false);
    assert(fxaa_st == false && fxaa_streak == 0u);
    assert(gx2_can_direct_hw_scanout(&fxaa_src, NULL, 1024u, 576u, 0.5625f, 1.0f, 1.0f, true));

    // Safety exclusions preserved: opt-out, movie drain, <16 draws, depth/compressed, R8/RG8
    fxaa_st = true; fxaa_streak = 0u;
    assert(gx2_present_select_fxaa(&fxaa_src, 900u, 1.0f, 15.0f, false, false, &fxaa_st, &fxaa_streak) == false);
    assert(gx2_present_select_fxaa(&fxaa_src, 900u, 1.0f, 15.0f, true,  true,  &fxaa_st, &fxaa_streak) == false);
    assert(gx2_present_select_fxaa(&fxaa_src, 15u,  0.75f, 15.0f, true,  false, &fxaa_st, &fxaa_streak) == false);
    fxaa_src.is_depth = true;
    assert(gx2_present_select_fxaa(&fxaa_src, 900u, 1.0f, 15.0f, true,  false, &fxaa_st, &fxaa_streak) == false);
    fxaa_src.is_depth = false;
    fxaa_src.is_compressed = true;
    assert(gx2_present_select_fxaa(&fxaa_src, 900u, 1.0f, 15.0f, true,  false, &fxaa_st, &fxaa_streak) == false);
    fxaa_src.is_compressed = false;
    fxaa_src.gx2_fmt = GX2_SURFACE_FORMAT_UNORM_R8;
    assert(gx2_present_select_fxaa(&fxaa_src, 900u, 1.0f, 15.0f, true,  false, &fxaa_st, &fxaa_streak) == false);
    fxaa_src.gx2_fmt = GX2_SURFACE_FORMAT_UNORM_R8_G8;
    assert(gx2_present_select_fxaa(&fxaa_src, 900u, 1.0f, 15.0f, true,  false, &fxaa_st, &fxaa_streak) == false);
    puts("PASS: DRS-aware FXAA hysteresis (0.625 floor, 68.75%/75% outdoor ON, >28.5ms->Direct HW Scanout) verified");

    // ---- 10. Wave W.10 (B2): Fallback CAS sharpness capped <= 0.10f whenever frame_drs_scale < 0.85f
    assert(fabsf(gx2_present_cas_sharpness(0.20f, 1.0f) - 0.20f) < 1e-5f);
    assert(fabsf(gx2_present_cas_sharpness(0.20f, 0.875f) - 0.275f) < 1e-5f);
    const float low_drs_scales[] = { 0.8125f, 0.75f, 0.6875f, 0.625f, 0.5625f };
    const float base_sharps[]    = { 0.0f, 0.05f, 0.20f, 0.50f, 1.0f };
    for (size_t i = 0; i < sizeof(low_drs_scales) / sizeof(low_drs_scales[0]); i++) {
        for (size_t j = 0; j < sizeof(base_sharps) / sizeof(base_sharps[0]); j++) {
            float s = gx2_present_cas_sharpness(base_sharps[j], low_drs_scales[i]);
            assert(s >= 0.0f && s <= 0.10f + 1e-6f);
        }
    }
    puts("PASS: Fallback CAS sharpness capped <= 0.10f for all DRS < 0.85f verified");

    return 0;
}
'''

prod = "\n".join([
    parse_cfg_fn,
    scanout_copy_fn,
    can_bypass_fn,
    select_fxaa_fn,
    cas_sharp_fn,
    drs_decls,
    drs_update_fn,
    drs_update_cpu_fn,
])
code = HARNESS.replace("// PRODUCTION_CODE", prod)

if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="acnh-gx2-drs-cas-") as tmp:
        c = Path(tmp) / "test.c"
        exe = Path(tmp) / "test"
        c.write_text(code)
        subprocess.run(
            ["cc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c), "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)
