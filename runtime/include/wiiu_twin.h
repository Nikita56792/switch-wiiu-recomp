// Wii U Hardware-Twin runtime module:
//   1. Cemu-ONLY Wii U I/O & GPU-retire timing simulation (HARD-DISABLED on real Wii U
//      hardware even if acnh_mem.cfg is present on SD).
//   2. Zero-barrier (__ATOMIC_RELAXED, 0 lwsync/hwsync/sync/isync) [ACNH/TWIN]
//      invisible-penalty telemetry emitted once per 300 frames on both Cemu and Real Wii U.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Hot-path feature flags (read-mostly, isolated on their own Espresso 32B cache line):
//   g_wiiu_twin_timing_active    : default 0; becomes 1 ONLY after wiiu_twin_finalize_config(true)
//                                  when at least one timing parameter is > 0.
//   g_wiiu_twin_telemetry_active : default 1; captures lightweight cold-event counters on both
//                                  Real Wii U and Cemu (override via wiiu_twin_telemetry=0/1).
extern volatile uint32_t g_wiiu_twin_timing_active;
extern volatile uint32_t g_wiiu_twin_telemetry_active;

// Read-only snapshot of active Hardware-Twin configuration
typedef struct WiiuTwinConfig {
    uint32_t telemetry;
    uint32_t io_mbps;
    uint32_t io_seek_us;
    uint32_t gpu_retire_us;
    uint32_t gpu_base_us;
    uint32_t gpu_max_us;
    bool     finalized;
    bool     is_cemu;
} WiiuTwinConfig;

// Config parsing & finalization (called during acnh_mem.cfg load & hardware detection)
bool     wiiu_twin_parse_cfg_line(const char *key, const char *val);
void     wiiu_twin_finalize_config(bool is_cemu);
void     wiiu_twin_get_config(WiiuTwinConfig *out);

// Slow paths for Cemu-only Wii U hardware timing simulation (never call directly on hot paths)
void     wiiu_twin_sim_io_open_slow(void);
void     wiiu_twin_sim_io_read_slow(uint32_t bytes);
void     wiiu_twin_sim_gpu_retire_slow(uint32_t draws, uint64_t submit_ns);

// Zero-overhead inline fast-paths (single predicted-not-taken branch when disabled / on real Wii U)
static inline void wiiu_twin_sim_io_open(void) {
    if (__builtin_expect(g_wiiu_twin_timing_active != 0u, 0))
        wiiu_twin_sim_io_open_slow();
}

static inline void wiiu_twin_sim_io_read(uint32_t bytes) {
    if (__builtin_expect(g_wiiu_twin_timing_active != 0u, 0))
        wiiu_twin_sim_io_read_slow(bytes);
}

static inline void wiiu_twin_sim_gpu_retire(uint32_t draws, uint64_t submit_ns) {
    if (__builtin_expect(g_wiiu_twin_timing_active != 0u, 0))
        wiiu_twin_sim_gpu_retire_slow(draws, submit_ns);
}

// Pure deterministic timing calculation helpers (shared by runtime & host unit tests)
uint32_t wiiu_twin_calc_io_read_us(uint32_t bytes, uint32_t io_mbps);
uint32_t wiiu_twin_calc_gpu_retire_us(uint32_t draws, uint32_t target_750_us,
                                      uint32_t base_us, uint32_t max_us);

// Zero-barrier (__ATOMIC_RELAXED) invisible-penalty telemetry counters
void     wiiu_twin_note_cmdbuf_trim(uint32_t elapsed_us, uint32_t freed_bytes);
void     wiiu_twin_note_dcflush(uint32_t bytes);
void     wiiu_twin_note_dcstore(uint32_t bytes);
void     wiiu_twin_note_fifo_pending_wait(uint32_t wait_us);
void     wiiu_twin_note_rom_table_evict(void);
void     wiiu_twin_note_vbo_evict(uint32_t count);
void     wiiu_twin_note_tex_evict(uint32_t count);
void     wiiu_twin_note_ui_boost(uint32_t duration_ms);

// Per-frame hook (emits one [ACNH/TWIN] summary line every 300 frames) & line formatter
void     wiiu_twin_on_frame_end(uint32_t frame_num);
int      wiiu_twin_format_line(char *buf, size_t cap, uint32_t frame_num, uint32_t win_frames);

#ifndef __WIIU__
// Host unit-test dependency injection (compiled out of Wii U RPX builds)
typedef uint64_t (*WiiuTwinTimeFn)(void);
typedef void     (*WiiuTwinSleepUsFn)(uint32_t us);
typedef void     (*WiiuTwinLogFn)(const char *line);

void     wiiu_twin_set_test_hooks(WiiuTwinTimeFn time_fn,
                                  WiiuTwinSleepUsFn sleep_fn,
                                  WiiuTwinLogFn log_fn);
void     wiiu_twin_reset_for_test(void);
#endif

#ifdef __cplusplus
}
#endif
