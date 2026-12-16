// nn::vi (display/layer/vsync) and nv:: (graphics driver init) HLE for Wii U.
// Runs a 60 Hz VSync pacer on Core 0 (or accepts direct GX2 VSync notifications via vi_notify_vsync).
#include <stdbool.h>
#include <stdint.h>

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"

static uint32_t          g_vsync_handle;
static WiiuThread       *g_vsync_thread;
static volatile bool     g_vsync_running;
static volatile uint32_t g_vsync_exited;
static uint64_t          g_vsync_count;
static uint64_t      g_vsync_ns;
static uint64_t      g_last_gx2_vsync_ns;
static uint64_t      g_native_window_ga;

static WiiuFastMutex g_vi_mtx;
static volatile bool g_vi_mtx_inited;

static inline void vi_lock(void) {
    if (__builtin_expect(!g_vi_mtx_inited, 0)) {
        wiiu_fast_mutex_init(&g_vi_mtx, "acnh_vi");
        g_vi_mtx_inited = true;
    }
    wiiu_fast_mutex_lock(&g_vi_mtx);
}

static inline void vi_unlock(void) {
    wiiu_fast_mutex_unlock(&g_vi_mtx);
}

uint32_t vi_vsync_handle(void) {
    return g_vsync_handle;
}

static void vi_signal_vsync_internal(uint64_t now, bool from_gx2) {
    vi_lock();
    g_vsync_count++;
    g_vsync_ns = now;
    if (from_gx2) {
        g_last_gx2_vsync_ns = now;
    }
    vi_unlock();
    if (g_vsync_handle) {
        hle_event_signal(g_vsync_handle);
    }
}

void vi_notify_vsync(void) {
    extern void kernel_update_worker_affinity_for_frame(void);
    vi_signal_vsync_internal(wiiu_time_ns(), true);
    kernel_update_worker_affinity_for_frame();
}

static void vsync_thread_main(void *arg) {
    (void)arg;
    const uint64_t boot_period_ns   = 16666667ull;  // 60 Hz cadence before GX2 starts presenting
    const uint64_t active_period_ns = 100000000ull; // 100 ms watchdog cadence once GX2 VSync is active
    const uint64_t watchdog_ns      = 250000000ull; // ~250 ms silence from gx2_present() (never double-fires at 15-20 FPS)
    const uint64_t max_sleep_ns     = 8000000ull;   // <= 8 ms sleep slice so stop is noticed within <= 10 ms
    uint64_t next = wiiu_time_ns();
    while (__atomic_load_n(&g_vsync_running, __ATOMIC_ACQUIRE)) {
        vi_lock();
        uint64_t last_gx2 = g_last_gx2_vsync_ns;
        vi_unlock();

        uint64_t period_ns = (last_gx2 != 0ull) ? active_period_ns : boot_period_ns;
        next += period_ns;
        uint64_t now = wiiu_time_ns();
        if (next > now) {
            while (next > now && __atomic_load_n(&g_vsync_running, __ATOMIC_ACQUIRE)) {
                uint64_t rem = next - now;
                wiiu_sleep_ns(rem > max_sleep_ns ? max_sleep_ns : rem);
                now = wiiu_time_ns();
            }
        } else if (now - next > period_ns * 3) {
            next = now;
        }
        if (!__atomic_load_n(&g_vsync_running, __ATOMIC_ACQUIRE)) {
            break;
        }
        vi_lock();
        last_gx2 = g_last_gx2_vsync_ns;
        vi_unlock();
        // Fallback watchdog ONLY when vi_notify_vsync() hasn't fired in ~250 ms
        // (early boot before gx2_present(), or long scene loads) so VI stays
        // strictly lockstepped to GX2WaitForVsync() during normal gameplay.
        if (last_gx2 == 0ull || now < last_gx2 || (now - last_gx2) >= watchdog_ns) {
            vi_signal_vsync_internal(now, false);
        }
    }
    __atomic_store_n(&g_vsync_exited, 1u, __ATOMIC_RELEASE);
}

static void hle_vi_initialize(Cpu *c) { (void)c; }
static void hle_vi_finalize(Cpu *c)   { (void)c; }

void vi_wiiu_signal_stop(void) {
    __atomic_store_n(&g_vsync_running, false, __ATOMIC_RELEASE);
}

void vi_wiiu_shutdown_bounded(uint64_t timeout_ns) {
    vi_wiiu_signal_stop();
    WiiuThread *th = g_vsync_thread;
    if (!th) return;

    uint64_t start_ns = wiiu_time_ns();
    while (__atomic_load_n(&g_vsync_exited, __ATOMIC_ACQUIRE) == 0u) {
        uint64_t now_ns = wiiu_time_ns();
        uint64_t elapsed_ns = (now_ns >= start_ns) ? (now_ns - start_ns) : 0ull;
        if (timeout_ns == 0ull || elapsed_ns >= timeout_ns) {
            break;
        }
        uint64_t rem_ns = timeout_ns - elapsed_ns;
        wiiu_sleep_ns(rem_ns < 2000000ull ? rem_ns : 2000000ull);
    }

    if (__atomic_load_n(&g_vsync_exited, __ATOMIC_ACQUIRE) != 0u) {
        wiiu_thread_join(th);
        g_vsync_thread = NULL;
    } else {
        LOG("[vi] shutdown timeout: skipping join on ACNHVsync\n");
    }
}

void vi_wiiu_shutdown(void) {
    vi_wiiu_shutdown_bounded(150000000ull);
}

static void hle_vi_open_default_display(Cpu *c) {
    if (c->x[0]) {
        g_st64(c->x[0], hle_alloc_guest(0x100));
    }
    c->x[0] = RES_OK;
}

static void hle_vi_close_display(Cpu *c) { (void)c; }

static void hle_vi_create_layer(Cpu *c) {
    if (c->x[0]) {
        g_st64(c->x[0], hle_alloc_guest(0x100));
    }
    c->x[0] = RES_OK;
}

static void hle_vi_destroy_layer(Cpu *c)      { (void)c; }
static void hle_vi_set_layer_crop(Cpu *c)     { c->x[0] = RES_OK; }
static void hle_vi_set_scaling_mode(Cpu *c)   { c->x[0] = RES_OK; }

static void hle_vi_get_native_window(Cpu *c) {
    if (!g_native_window_ga) g_native_window_ga = hle_alloc_guest(0x100);
    if (c->x[0]) g_st64(c->x[0], g_native_window_ga);
    c->x[0] = RES_OK;
}

static void hle_vi_get_display_mode(Cpu *c) {
    // Report 1280x720@60Hz (matching Wii U TV & ACNH 720p Handheld budget)
    if (c->x[0]) {
        g_st32(c->x[0] + 0, 1280u);
        g_st32(c->x[0] + 4, 720u);
        g_stf32(c->x[0] + 8, 60.0f);
    }
    c->x[0] = RES_OK;
}

static void hle_vi_get_vsync_event(Cpu *c) {
    if (!g_vsync_handle) {
        g_vsync_handle = hle_event_create(false);
        __atomic_store_n(&g_vsync_exited, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&g_vsync_running, true, __ATOMIC_RELEASE);
        g_vsync_thread = wiiu_thread_create("ACNHVsync", vsync_thread_main, NULL,
                                            16384, 12, WIIU_CORE_IO);
    }
    uint64_t sys_ev = c->x[0];
    uint64_t attach_fn = guest_sym("_ZN2nn2os33AttachReadableHandleToSystemEventEPNS0_15SystemEventTypeEjbNS0_14EventClearModeE");
    if (attach_fn && sys_ev) {
        c->x[0] = sys_ev;
        c->x[1] = g_vsync_handle;
        c->x[2] = 0; // not managed
        c->x[3] = 1; // AutoClear
        guest_call(c, attach_fn);
    }
    c->x[0] = RES_OK;
}

// nv:: graphics initialization stubs
static void hle_nv_init_graphics(Cpu *c)      { (void)c; }
static void hle_nv_finalize_graphics(Cpu *c)  { (void)c; }
static void hle_nv_set_allocator(Cpu *c)      { (void)c; }
static void hle_nv_set_dt_allocator(Cpu *c)   { (void)c; }

void hle_vi_register(void) {
    if (!g_vi_mtx_inited) {
        wiiu_fast_mutex_init(&g_vi_mtx, "acnh_vi");
        g_vi_mtx_inited = true;
    }
    hle_register("_ZN2nn2vi10InitializeEv",                                  hle_vi_initialize);
    hle_register("_ZN2nn2vi8FinalizeEv",                                     hle_vi_finalize);
    hle_register("_ZN2nn2vi18OpenDefaultDisplayEPPNS0_7DisplayE",            hle_vi_open_default_display);
    hle_register("_ZN2nn2vi12CloseDisplayEPNS0_7DisplayE",                   hle_vi_close_display);
    hle_register("_ZN2nn2vi11CreateLayerEPPNS0_5LayerEPNS0_7DisplayE",       hle_vi_create_layer);
    hle_register("_ZN2nn2vi12DestroyLayerEPNS0_5LayerE",                     hle_vi_destroy_layer);
    hle_register("_ZN2nn2vi12SetLayerCropEPNS0_5LayerEiiii",                 hle_vi_set_layer_crop);
    hle_register("_ZN2nn2vi19SetLayerScalingModeEPNS0_5LayerENS0_11ScalingModeE", hle_vi_set_scaling_mode);
    hle_register("_ZN2nn2vi15GetNativeWindowEPPvPNS0_5LayerE",               hle_vi_get_native_window);
    hle_register("_ZN2nn2vi14GetDisplayModeEPNS0_15DisplayModeInfoEPKNS0_7DisplayE", hle_vi_get_display_mode);
    hle_register("_ZN2nn2vi20GetDisplayVsyncEventEPNS_2os15SystemEventTypeEPNS0_7DisplayE", hle_vi_get_vsync_event);

    hle_register("_ZN2nv18InitializeGraphicsEPvm",                                              hle_nv_init_graphics);
    hle_register("_ZN2nv16FinalizeGraphicsEv",                                                  hle_nv_finalize_graphics);
    hle_register("_ZN2nv20SetGraphicsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_",           hle_nv_set_allocator);
    hle_register("_ZN2nv28SetGraphicsDevtoolsAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_",   hle_nv_set_dt_allocator);
}
