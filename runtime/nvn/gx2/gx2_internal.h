// Internal GX2 high-assurance contracts: bounded GPU waits, 4-level safe-mode
// circuit breaker, typed 1x1 neutral fallback texture bank, telemetry bridge,
// and opt-in ACNH_LATTE_STRICT hook readiness.
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "acnh_telemetry.h"
#include "gx2/gx2_backend.h"

#ifdef ACNH_LATTE_STRICT
#include "gx2/gx2_latte_strict.h"
#endif

// Marker visible in all full GX2 translation units (absent in minimal
// single-function extractor unit tests that stub GX2WaitTimeStamp directly).
#define GX2_WAIT_TS_BOUNDED_AVAIL 1

// ---- Bounded wait & safe-mode timing constants (nanoseconds)
#define GX2_WAIT_TS_DEFAULT_NS     2000000000ULL  // 2,000 ms normal GPU wait ceiling (Real Wii U / host)
#define GX2_WAIT_TS_CEMU_NS       10000000000ULL  // 10,000 ms Cemu cold-pipeline compile wait ceiling
#define GX2_WAIT_TS_TEARDOWN_NS     500000000ULL  //   500 ms shutdown/teardown ceiling
#define GX2_FIFO_WAIT_TIMEOUT_NS   2000000000ULL  // 2,000 ms FIFO / batch slot ceiling (Real Wii U / host)
#define GX2_FIFO_WAIT_CEMU_NS     10000000000ULL  // 10,000 ms Cemu FIFO / batch wait ceiling during Vulkan pipeline compile
#define GX2_SAFE_FAULT_WINDOW_NS  10000000000ULL  //    10 s fault escalation window
#define GX2_SAFE_CLEAN_RECOVER_NS 30000000000ULL  //    30 s clean hysteresis step-down

// GPU-side full cache invalidation mask for fault recovery & L1 safe-mode barrier.
#ifdef WIIU_MOCK_TIMER_FREQ
#define GX2_INVALIDATE_MODE_RECOVERY_ALL \
    ((GX2InvalidateMode)(GX2_INVALIDATE_MODE_TEXTURE | \
                         GX2_INVALIDATE_MODE_UNIFORM_BLOCK | \
                         GX2_INVALIDATE_MODE_COLOR_BUFFER | \
                         GX2_INVALIDATE_MODE_DEPTH_BUFFER))
#else
#define GX2_INVALIDATE_MODE_RECOVERY_ALL \
    ((GX2InvalidateMode)(GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER | \
                         GX2_INVALIDATE_MODE_TEXTURE | \
                         GX2_INVALIDATE_MODE_UNIFORM_BLOCK | \
                         GX2_INVALIDATE_MODE_SHADER | \
                         GX2_INVALIDATE_MODE_COLOR_BUFFER | \
                         GX2_INVALIDATE_MODE_DEPTH_BUFFER))
#endif

// ---- Site tags for FDR_GPU_TS_TIMEOUT / FDR_GPU_FIFO_TIMEOUT / recovery
typedef enum Gx2WaitSite {
    GX2_WAIT_SITE_FENCE_FALLBACK  = 0x47580001u,
    GX2_WAIT_SITE_FENCE_DIRECT    = 0x47580002u,
    GX2_WAIT_SITE_SERIAL_PRESENT  = 0x47580003u,
    GX2_WAIT_SITE_DIAG_DRAW       = 0x47580004u,
    GX2_WAIT_SITE_TEX2D_POOL      = 0x47580005u,
    GX2_WAIT_SITE_UBO_RING        = 0x47580006u,
    GX2_WAIT_SITE_DEFER_FREE_CAP  = 0x47580007u,
    GX2_WAIT_SITE_DEFER_FREE_FULL = 0x47580008u,
    GX2_WAIT_SITE_TEX_SHUTDOWN    = 0x47580009u,
    GX2_WAIT_SITE_STAGING_RET_CAP = 0x4758000Au,
    GX2_WAIT_SITE_STAGING_ALLOC   = 0x4758000Bu,
    GX2_WAIT_SITE_FIFO_SPACE      = 0x4758000Cu,
    GX2_WAIT_SITE_BATCH_WAIT      = 0x4758000Du,
    GX2_WAIT_SITE_DESC_DRAIN      = 0x4758000Eu,
    GX2_WAIT_SITE_PRESENT_SLOT    = 0x4758000Fu,
    GX2_WAIT_SITE_DRAIN_COMPLETE  = 0x47580010u,
    GX2_WAIT_SITE_PRESENT_RECOVER = 0x47580020u,
} Gx2WaitSite;

// ---- Telemetry bridge (no-op when compiled standalone under wut_mock_pthread.h)
#ifdef WIIU_MOCK_TIMER_FREQ
static inline bool gx2_telem_strict_dev(void) { return false; }
static inline void gx2_telem_anomaly_report(AcnhFdrKind kind, AcnhFdrSev sev,
                                            AcnhAnomalyId anom_id, uint32_t site,
                                            uint32_t arg0, uint64_t arg1,
                                            bool abort_in_strict) {
    (void)kind; (void)sev; (void)anom_id; (void)site;
    (void)arg0; (void)arg1; (void)abort_in_strict;
}
static inline void gx2_telem_fdr_record(AcnhFdrKind kind, AcnhFdrSev sev,
                                        uint32_t site, uint32_t arg0, uint64_t arg1) {
    (void)kind; (void)sev; (void)site; (void)arg0; (void)arg1;
}
static inline void gx2_telem_anom_add(AcnhAnomalyId id, uint32_t delta) {
    (void)id; (void)delta;
}
static inline void gx2_telem_clock_tick(AcnhClockId clk) { (void)clk; }
static inline void gx2_telem_clock_set(AcnhClockId clk, uint64_t val) {
    (void)clk; (void)val;
}
static inline void gx2_telem_set_gpu_safe_level(uint32_t level) { (void)level; }
#else
static inline bool gx2_telem_strict_dev(void) { return acnh_strict_dev_enabled(); }
static inline void gx2_telem_anomaly_report(AcnhFdrKind kind, AcnhFdrSev sev,
                                            AcnhAnomalyId anom_id, uint32_t site,
                                            uint32_t arg0, uint64_t arg1,
                                            bool abort_in_strict) {
    acnh_anomaly_report(kind, sev, anom_id, site, arg0, arg1, abort_in_strict);
}
static inline void gx2_telem_fdr_record(AcnhFdrKind kind, AcnhFdrSev sev,
                                        uint32_t site, uint32_t arg0, uint64_t arg1) {
    acnh_fdr_record(kind, sev, site, arg0, arg1);
}
static inline void gx2_telem_anom_add(AcnhAnomalyId id, uint32_t delta) {
    acnh_anom_add(id, delta);
}
static inline void gx2_telem_clock_tick(AcnhClockId clk) { acnh_clock_tick(clk); }
static inline void gx2_telem_clock_set(AcnhClockId clk, uint64_t val) {
    acnh_clock_set(clk, val);
}
static inline void gx2_telem_set_gpu_safe_level(uint32_t level) {
    acnh_telemetry_set_gpu_safe_level(level);
}
#endif

// ---- Bounded GPU timestamp wait, fault recovery, & 4-level safe-mode circuit breaker (gx2_device.c)
bool     gx2_wait_timestamp_bounded(uint64_t ts, uint64_t timeout_ns, uint32_t site);
void     gx2_recover_from_gpu_fault_on_owner(uint32_t site);
void     gx2_safe_mode_record_fault(uint32_t site, uint64_t arg);
uint32_t gx2_safe_mode_level(void);
void     gx2_safe_mode_on_present(void);

// ---- Typed neutral 1x1 fallback texture bank (gx2_textures.c)
typedef enum Gx2FallbackTexKind {
    GX2_FB_GRAY   = 0,  // 1x1 RGBA8 0x808080FF (neutral albedo; magenta 0xFF00FFFF in strict-dev)
    GX2_FB_NORMAL = 1,  // 1x1 RGBA8 0x8080FFFF (flat tangent-space normal (0, 0, 1))
    GX2_FB_DEPTH  = 2,  // 1x1 R32_FLOAT 1.0f   (far depth; requires point sampler)
    GX2_FB_BLACK  = 3,  // 1x1 RGBA8 0x00000000 (transparent/black for UI/decals/masks/post-FX)
    GX2_FB_COUNT  = 4
} Gx2FallbackTexKind;

GX2Texture *gx2_get_fallback_texture(Gx2FallbackTexKind kind);

// ---- Cross-module MEM2 reclaim hooks (gx2_shaders.c, cmdbuf.c, fs_wiiu.c)
#ifdef __WIIU__
extern size_t gx2_shader_trim_to(size_t target_bytes);
extern size_t nvn_cmdbuf_reclaim_mem2(size_t target_bytes);
extern void   fs_wiiu_reclaim_cache(void);
#endif

// ---- Dynamic Foreground Bucket release hooks (gx2_replay.c, gx2_textures.c)
void gx2_replay_release_fg_on_owner(void);
void gx2_textures_release_fg_on_owner(void);
