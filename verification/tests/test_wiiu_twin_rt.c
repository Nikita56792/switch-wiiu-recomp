// Host ASan+UBSan unit tests for runtime/core/wiiu_twin.c (Wii U Hardware-Twin).
//
// Build & run:
//   clang -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -pthread \
//     -Iruntime/include tools/test_wiiu_twin_rt.c runtime/core/wiiu_twin.c \
//     -o /tmp/test_wiiu_twin_rt && /tmp/test_wiiu_twin_rt
#define _POSIX_C_SOURCE 200809L

#include "wiiu_twin.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ============================================================================
// Minimal Test Framework & Mock Platform Hooks
// ============================================================================

static int g_tests_run    = 0;
static int g_tests_failed = 0;

#define ASSERT_TRUE(cond) do {                                                        \
    if (!(cond)) {                                                                    \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
        g_tests_failed++;                                                             \
        return;                                                                       \
    }                                                                                 \
} while (0)

#define ASSERT_EQ_U32(actual, expected) do {                                          \
    uint32_t _a = (uint32_t)(actual);                                                 \
    uint32_t _e = (uint32_t)(expected);                                               \
    if (_a != _e) {                                                                   \
        fprintf(stderr, "FAIL %s:%d: %s == %u (expected %u)\n",                       \
                __FILE__, __LINE__, #actual, (unsigned)_a, (unsigned)_e);             \
        g_tests_failed++;                                                             \
        return;                                                                       \
    }                                                                                 \
} while (0)

#define ASSERT_STREQ(actual, expected) do {                                           \
    const char *_a = (actual);                                                        \
    const char *_e = (expected);                                                      \
    if (!_a || !_e || strcmp(_a, _e) != 0) {                                          \
        fprintf(stderr, "FAIL %s:%d:\n  actual:   \"%s\"\n  expected: \"%s\"\n",      \
                __FILE__, __LINE__, _a ? _a : "(null)", _e ? _e : "(null)");          \
        g_tests_failed++;                                                             \
        return;                                                                       \
    }                                                                                 \
} while (0)

#define RUN_TEST(fn) do {                                                             \
    int _before = g_tests_failed;                                                     \
    g_tests_run++;                                                                    \
    reset_mocks();                                                                    \
    fn();                                                                             \
    if (g_tests_failed == _before) {                                                  \
        printf("[PASS] %s\n", #fn);                                                   \
    }                                                                                 \
} while (0)

// Mock clock, sleep recorder, and log capture buffer
#define MAX_MOCK_SLEEPS 64
#define MAX_MOCK_LOGS   32
#define MAX_LOG_LEN     512

static uint64_t g_mock_now_ns = 0ull;
static uint32_t g_mock_sleeps[MAX_MOCK_SLEEPS];
static uint32_t g_mock_sleep_count = 0u;
static uint64_t g_mock_sleep_total_us = 0ull;

static char     g_mock_logs[MAX_MOCK_LOGS][MAX_LOG_LEN];
static uint32_t g_mock_log_count = 0u;

static uint64_t mock_time_ns(void) {
    return g_mock_now_ns;
}

static void mock_sleep_us(uint32_t us) {
    if (g_mock_sleep_count < MAX_MOCK_SLEEPS) {
        g_mock_sleeps[g_mock_sleep_count] = us;
    }
    g_mock_sleep_count++;
    g_mock_sleep_total_us += (uint64_t)us;
    g_mock_now_ns += (uint64_t)us * 1000ull;
}

static void mock_log(const char *line) {
    if (g_mock_log_count < MAX_MOCK_LOGS) {
        snprintf(g_mock_logs[g_mock_log_count], MAX_LOG_LEN, "%s", line ? line : "");
    }
    g_mock_log_count++;
}

static void reset_mocks(void) {
    wiiu_twin_reset_for_test();
    g_mock_now_ns         = 1000000000ull;
    g_mock_sleep_count    = 0u;
    g_mock_sleep_total_us = 0ull;
    g_mock_log_count      = 0u;
    memset(g_mock_sleeps, 0, sizeof(g_mock_sleeps));
    memset(g_mock_logs, 0, sizeof(g_mock_logs));
    wiiu_twin_set_test_hooks(mock_time_ns, mock_sleep_us, mock_log);
}

// ============================================================================
// Tests
// ============================================================================

static void test_defaults_and_unfinalized_safety(void) {
    WiiuTwinConfig cfg;
    wiiu_twin_get_config(&cfg);

    ASSERT_EQ_U32(g_wiiu_twin_timing_active, 0u);
    ASSERT_EQ_U32(g_wiiu_twin_telemetry_active, 1u);
    ASSERT_EQ_U32(cfg.telemetry, 1u);
    ASSERT_EQ_U32(cfg.io_mbps, 0u);
    ASSERT_EQ_U32(cfg.io_seek_us, 0u);
    ASSERT_EQ_U32(cfg.gpu_retire_us, 0u);
    ASSERT_EQ_U32(cfg.gpu_base_us, 3500u);
    ASSERT_EQ_U32(cfg.gpu_max_us, 22000u);
    ASSERT_TRUE(!cfg.finalized);
    ASSERT_TRUE(!cfg.is_cemu);

    // Parsing timing settings before finalize must NEVER activate sleeps prematurely
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_mbps", "18"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_seek_us", "3000"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_retire_us", "17000"));
    ASSERT_EQ_U32(g_wiiu_twin_timing_active, 0u);

    wiiu_twin_sim_io_open();
    wiiu_twin_sim_io_read(1048576u);
    wiiu_twin_sim_gpu_retire(750u, 0ull);
    ASSERT_EQ_U32(g_mock_sleep_count, 0u);
}

static void test_cfg_parsing_and_clamping(void) {
    ASSERT_TRUE(!wiiu_twin_parse_cfg_line(NULL, "1"));
    ASSERT_TRUE(!wiiu_twin_parse_cfg_line("wiiu_twin_io_mbps", NULL));
    ASSERT_TRUE(!wiiu_twin_parse_cfg_line("", "1"));
    ASSERT_TRUE(!wiiu_twin_parse_cfg_line("retail_mem_policy", "1"));
    ASSERT_TRUE(!wiiu_twin_parse_cfg_line("wiiu_twin_unknown", "1"));

    // Upper clamp tests + whitespace trimming
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("  wiiu_twin_io_mbps  ", "  999  "));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_seek_us", "9999999"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_retire_us", "99999"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_base_us", "88888"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_max_us", "9999999999999999999999"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_telemetry", "0"));

    WiiuTwinConfig cfg;
    wiiu_twin_get_config(&cfg);
    ASSERT_EQ_U32(cfg.io_mbps, 200u);
    ASSERT_EQ_U32(cfg.io_seek_us, 50000u);
    ASSERT_EQ_U32(cfg.gpu_retire_us, 33000u);
    ASSERT_EQ_U32(cfg.gpu_base_us, 15000u);
    ASSERT_EQ_U32(cfg.gpu_max_us, 33000u);
    ASSERT_EQ_U32(cfg.telemetry, 0u);

    // Lower clamp tests
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_mbps", "-10"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_seek_us", "-1"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_retire_us", "-500"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_base_us", "-5"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_max_us", "100"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_telemetry", "42"));

    wiiu_twin_get_config(&cfg);
    ASSERT_EQ_U32(cfg.io_mbps, 0u);
    ASSERT_EQ_U32(cfg.io_seek_us, 0u);
    ASSERT_EQ_U32(cfg.gpu_retire_us, 0u);
    ASSERT_EQ_U32(cfg.gpu_base_us, 0u);
    ASSERT_EQ_U32(cfg.gpu_max_us, 4000u);
    ASSERT_EQ_U32(cfg.telemetry, 1u);

    // Non-numeric value on recognized key returns true and preserves prior value
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_mbps", "25"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_mbps", "not_a_number"));
    wiiu_twin_get_config(&cfg);
    ASSERT_EQ_U32(cfg.io_mbps, 25u);
}

static void test_real_wiiu_hard_disables_timing(void) {
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_mbps", "18"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_seek_us", "4000"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_retire_us", "17000"));

    // Finalize as REAL Wii U hardware (is_cemu = false)
    wiiu_twin_finalize_config(false);

    WiiuTwinConfig cfg;
    wiiu_twin_get_config(&cfg);
    ASSERT_EQ_U32(g_wiiu_twin_timing_active, 0u);
    ASSERT_EQ_U32(cfg.io_mbps, 0u);
    ASSERT_EQ_U32(cfg.io_seek_us, 0u);
    ASSERT_EQ_U32(cfg.gpu_retire_us, 0u);
    ASSERT_TRUE(cfg.finalized);
    ASSERT_TRUE(!cfg.is_cemu);

    // Exact 1-line warning must be emitted
    ASSERT_EQ_U32(g_mock_log_count, 1u);
    ASSERT_STREQ(g_mock_logs[0],
                 "[ACNH/TWIN] real Wii U detected \xE2\x80\x94 timing simulation force-disabled");

    // Neither inline fast paths nor direct slow paths may sleep on real Wii U
    wiiu_twin_sim_io_open();
    wiiu_twin_sim_io_read(4u * 1024u * 1024u);
    wiiu_twin_sim_gpu_retire(750u, 0ull);
    wiiu_twin_sim_io_open_slow();
    wiiu_twin_sim_io_read_slow(4u * 1024u * 1024u);
    wiiu_twin_sim_gpu_retire_slow(750u, 0ull);
    ASSERT_EQ_U32(g_mock_sleep_count, 0u);

    // Late config lines after real Wii U finalize cannot re-enable timing
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_mbps", "15"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_seek_us", "2000"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_retire_us", "15000"));
    wiiu_twin_get_config(&cfg);
    ASSERT_EQ_U32(cfg.io_mbps, 0u);
    ASSERT_EQ_U32(cfg.io_seek_us, 0u);
    ASSERT_EQ_U32(cfg.gpu_retire_us, 0u);
    ASSERT_EQ_U32(g_wiiu_twin_timing_active, 0u);

    // Clean real Wii U (no timing keys set) emits 0 warnings
    reset_mocks();
    wiiu_twin_finalize_config(false);
    ASSERT_EQ_U32(g_mock_log_count, 0u);
    ASSERT_EQ_U32(g_wiiu_twin_timing_active, 0u);
}

static void test_pure_timing_calculations(void) {
    // I/O read calculation
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(0u, 20u), 0u);
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(1048576u, 0u), 0u);
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(1048576u, 20u), 50000u);
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(1048576u, 18u), 55555u);
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(4096u, 20u), 195u);
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(512u, 20u), 0u);               // 24 us < 50 us floor -> 0
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(1048u, 20u), 0u);              // 49 us < 50 us floor -> 0
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(1050u, 20u), 50u);             // 50 us -> 50
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(100u * 1048576u, 10u), 250000u);
    ASSERT_EQ_U32(wiiu_twin_calc_io_read_us(UINT32_MAX, 1u), 250000u);     // no 64-bit overflow

    // GPU retire linear draw-scaling calculation
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(750u, 0u, 3500u, 22000u), 0u);
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(750u, 2000u, 3500u, 22000u), 2000u);
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(100u, 3500u, 3500u, 22000u), 3500u);
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(0u, 17000u, 3500u, 22000u), 3500u);
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(375u, 17000u, 3500u, 22000u), 10250u);
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(750u, 17000u, 3500u, 22000u), 17000u);
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(1000u, 17000u, 3500u, 22000u), 21500u);
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(1500u, 17000u, 3500u, 22000u), 22000u);
    ASSERT_EQ_U32(wiiu_twin_calc_gpu_retire_us(UINT32_MAX, 17000u, 3500u, 22000u), 22000u);
}

static void test_cemu_timing_simulation_sleeps(void) {
    // Cemu with all timing keys 0 stays inactive and quiet
    wiiu_twin_finalize_config(true);
    ASSERT_EQ_U32(g_wiiu_twin_timing_active, 0u);
    ASSERT_EQ_U32(g_mock_log_count, 0u);

    // Enable full Cemu Hardware-Twin timing profile
    reset_mocks();
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_mbps", "20"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_io_seek_us", "2500"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_retire_us", "17000"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_base_us", "3500"));
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_gpu_max_us", "22000"));
    wiiu_twin_finalize_config(true);

    ASSERT_EQ_U32(g_wiiu_twin_timing_active, 1u);
    ASSERT_EQ_U32(g_mock_log_count, 1u);
    ASSERT_TRUE(strstr(g_mock_logs[0], "io_mbps=20") != NULL);
    ASSERT_TRUE(strstr(g_mock_logs[0], "io_seek_us=2500") != NULL);
    ASSERT_TRUE(strstr(g_mock_logs[0], "gpu_retire_us=17000") != NULL);

    // I/O open + read
    wiiu_twin_sim_io_open();
    wiiu_twin_sim_io_read(1048576u);  // 50000 us
    wiiu_twin_sim_io_read(512u);      // < 50 us -> skipped
    ASSERT_EQ_U32(g_mock_sleep_count, 2u);
    ASSERT_EQ_U32(g_mock_sleeps[0], 2500u);
    ASSERT_EQ_U32(g_mock_sleeps[1], 50000u);

    // GPU retire with elapsed time already spent in MoltenVK (3 ms spent -> 14 ms sleep)
    uint64_t submit_ns = g_mock_now_ns;
    g_mock_now_ns += 3000000ull; // +3000 us
    wiiu_twin_sim_gpu_retire(750u, submit_ns);
    ASSERT_EQ_U32(g_mock_sleep_count, 3u);
    ASSERT_EQ_U32(g_mock_sleeps[2], 14000u);

    // GPU retire when Cemu already exceeded target (20 ms >= 17 ms -> 0 sleep)
    submit_ns = g_mock_now_ns;
    g_mock_now_ns += 20000000ull;
    wiiu_twin_sim_gpu_retire(750u, submit_ns);
    ASSERT_EQ_U32(g_mock_sleep_count, 3u);

    // GPU retire when remaining < 50 us jitter floor -> 0 sleep
    submit_ns = g_mock_now_ns;
    g_mock_now_ns += 16970000ull; // rem = 30 us
    wiiu_twin_sim_gpu_retire(750u, submit_ns);
    ASSERT_EQ_U32(g_mock_sleep_count, 3u);

    // GPU retire with submit_ns == 0 and 375 draws -> full 10250 us sleep
    wiiu_twin_sim_gpu_retire(375u, 0ull);
    ASSERT_EQ_U32(g_mock_sleep_count, 4u);
    ASSERT_EQ_U32(g_mock_sleeps[3], 10250u);

    // GPU retire with backward clock skew (submit_ns > now) -> elapsed=0, full clamped sleep
    wiiu_twin_sim_gpu_retire(1500u, g_mock_now_ns + 5000000ull);
    ASSERT_EQ_U32(g_mock_sleep_count, 5u);
    ASSERT_EQ_U32(g_mock_sleeps[4], 22000u);

    // Verify accumulated sim_io_ms (52.5 ms) and sim_gpu_ms (14.0 + 10.25 + 22.0 = 46.25 -> 46.2/46.3)
    char line[384];
    int n = wiiu_twin_format_line(line, sizeof(line), 300u, 300u);
    ASSERT_TRUE(n > 0);
    ASSERT_TRUE(strstr(line, "sim_io_ms=52.5 ") != NULL);
    // Exact check for sim_gpu_us = 14000 + 10250 + 22000 = 46250 us -> snprintf("%.1f", 46.25)
    char expected_gpu[48];
    snprintf(expected_gpu, sizeof(expected_gpu), "sim_gpu_ms=%.1f timing=1", 46250.0 / 1000.0);
    ASSERT_TRUE(strstr(line, expected_gpu) != NULL);
}

static void test_counters_format_and_window_reset(void) {
    char buf[384];
    ASSERT_TRUE(wiiu_twin_format_line(NULL, sizeof(buf), 1u, 1u) < 0);
    ASSERT_TRUE(wiiu_twin_format_line(buf, 0u, 1u, 1u) < 0);

    // Record all counter families
    wiiu_twin_note_cmdbuf_trim(1200u, 16384u);
    wiiu_twin_note_cmdbuf_trim(300u, 8192u);       // trims=2, trim_us=1500 -> trim_ms=1.5

    wiiu_twin_note_dcflush(2048u);
    wiiu_twin_note_dcflush(512u);
    wiiu_twin_note_dcflush(512u);                  // dcf=3, total=3072 B -> dcf_kb=3

    wiiu_twin_note_dcstore(4096u);
    wiiu_twin_note_dcstore(6144u);                 // dcs=2, total=10240 B -> dcs_kb=10

    wiiu_twin_note_fifo_pending_wait(400u);
    wiiu_twin_note_fifo_pending_wait(2750u);
    wiiu_twin_note_fifo_pending_wait(900u);        // fifo_w=3, fifo_max_us=2750

    wiiu_twin_note_rom_table_evict();
    wiiu_twin_note_rom_table_evict();              // tbl_ev=2

    wiiu_twin_note_vbo_evict(5u);
    wiiu_twin_note_vbo_evict(0u);                  // 0 ignored
    wiiu_twin_note_vbo_evict(7u);                  // vbo_ev=12

    wiiu_twin_note_tex_evict(4u);
    wiiu_twin_note_tex_evict(9u);                  // tex_ev=13

    wiiu_twin_note_ui_boost(150u);
    wiiu_twin_note_ui_boost(250u);                 // uib_n=2, uib_ms=400

    int n = wiiu_twin_format_line(buf, sizeof(buf), 300u, 300u);
    ASSERT_TRUE(n > 0 && (size_t)n < sizeof(buf));
    ASSERT_STREQ(
        buf,
        "[ACNH/TWIN] f=300 win=300 trims=2 trim_ms=1.5 dcf=3 dcf_kb=3 dcs=2 dcs_kb=10 "
        "fifo_w=3 fifo_max_us=2750 tbl_ev=2 vbo_ev=12 tex_ev=13 uib_n=2 uib_ms=400 "
        "sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0");

    // Second format immediately after must show all counters atomically reset to 0
    n = wiiu_twin_format_line(buf, sizeof(buf), 600u, 300u);
    ASSERT_TRUE(n > 0 && (size_t)n < sizeof(buf));
    ASSERT_STREQ(
        buf,
        "[ACNH/TWIN] f=600 win=300 trims=0 trim_ms=0.0 dcf=0 dcf_kb=0 dcs=0 dcs_kb=0 "
        "fifo_w=0 fifo_max_us=0 tbl_ev=0 vbo_ev=0 tex_ev=0 uib_n=0 uib_ms=0 "
        "sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0");
}

static void test_frame_end_cadence_and_telemetry_toggle(void) {
    // Normal 1..900 frame progression emits at 300, 600, 900
    for (uint32_t f = 1u; f <= 900u; f++) {
        wiiu_twin_note_dcflush(1024u);
        if (f == 150u) wiiu_twin_note_rom_table_evict();
        if (f == 450u) wiiu_twin_note_vbo_evict(3u);
        if (f == 750u) wiiu_twin_note_tex_evict(4u);
        wiiu_twin_on_frame_end(f);
    }

    ASSERT_EQ_U32(g_mock_log_count, 3u);
    ASSERT_STREQ(
        g_mock_logs[0],
        "[ACNH/TWIN] f=300 win=300 trims=0 trim_ms=0.0 dcf=300 dcf_kb=300 dcs=0 dcs_kb=0 "
        "fifo_w=0 fifo_max_us=0 tbl_ev=1 vbo_ev=0 tex_ev=0 uib_n=0 uib_ms=0 "
        "sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0");
    ASSERT_STREQ(
        g_mock_logs[1],
        "[ACNH/TWIN] f=600 win=300 trims=0 trim_ms=0.0 dcf=300 dcf_kb=300 dcs=0 dcs_kb=0 "
        "fifo_w=0 fifo_max_us=0 tbl_ev=0 vbo_ev=3 tex_ev=0 uib_n=0 uib_ms=0 "
        "sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0");
    ASSERT_STREQ(
        g_mock_logs[2],
        "[ACNH/TWIN] f=900 win=300 trims=0 trim_ms=0.0 dcf=300 dcf_kb=300 dcs=0 dcs_kb=0 "
        "fifo_w=0 fifo_max_us=0 tbl_ev=0 vbo_ev=0 tex_ev=4 uib_n=0 uib_ms=0 "
        "sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0");

    // Telemetry disabled via config -> zero counter accumulation and zero emissions
    reset_mocks();
    ASSERT_TRUE(wiiu_twin_parse_cfg_line("wiiu_twin_telemetry", "0"));
    ASSERT_EQ_U32(g_wiiu_twin_telemetry_active, 0u);
    for (uint32_t f = 1u; f <= 600u; f++) {
        wiiu_twin_note_cmdbuf_trim(500u, 4096u);
        wiiu_twin_note_dcflush(4096u);
        wiiu_twin_note_dcstore(4096u);
        wiiu_twin_note_fifo_pending_wait(1000u);
        wiiu_twin_note_rom_table_evict();
        wiiu_twin_note_vbo_evict(2u);
        wiiu_twin_note_tex_evict(2u);
        wiiu_twin_note_ui_boost(50u);
        wiiu_twin_on_frame_end(f);
    }
    ASSERT_EQ_U32(g_mock_log_count, 0u);
    char buf[384];
    wiiu_twin_format_line(buf, sizeof(buf), 600u, 300u);
    ASSERT_STREQ(
        buf,
        "[ACNH/TWIN] f=600 win=300 trims=0 trim_ms=0.0 dcf=0 dcf_kb=0 dcs=0 dcs_kb=0 "
        "fifo_w=0 fifo_max_us=0 tbl_ev=0 vbo_ev=0 tex_ev=0 uib_n=0 uib_ms=0 "
        "sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0");

    // Zero-based frames (0..299) emit on 300th call
    reset_mocks();
    for (uint32_t f = 0u; f < 300u; f++) {
        wiiu_twin_on_frame_end(f);
    }
    ASSERT_EQ_U32(g_mock_log_count, 1u);
    ASSERT_TRUE(strstr(g_mock_logs[0], "[ACNH/TWIN] f=299 win=300 ") != NULL);
}

typedef struct WorkerArg {
    uint32_t tid;
    uint32_t iters;
} WorkerArg;

static void *mt_counter_worker(void *p) {
    const WorkerArg *arg = (const WorkerArg *)p;
    for (uint32_t i = 0u; i < arg->iters; i++) {
        wiiu_twin_note_dcflush(1024u);
        wiiu_twin_note_dcstore(512u);
        wiiu_twin_note_fifo_pending_wait(arg->tid * 1000u + i);
        wiiu_twin_note_rom_table_evict();
        wiiu_twin_note_vbo_evict(1u);
        wiiu_twin_note_tex_evict(2u);
    }
    return NULL;
}

static void test_multithreaded_relaxed_counters(void) {
    enum { NTHREADS = 4, ITERS = 5000 };
    pthread_t threads[NTHREADS];
    WorkerArg args[NTHREADS];

    for (int t = 0; t < NTHREADS; t++) {
        args[t].tid   = (uint32_t)t;
        args[t].iters = (uint32_t)ITERS;
        ASSERT_TRUE(pthread_create(&threads[t], NULL, mt_counter_worker, &args[t]) == 0);
    }
    for (int t = 0; t < NTHREADS; t++) {
        ASSERT_TRUE(pthread_join(threads[t], NULL) == 0);
    }

    char buf[384];
    wiiu_twin_format_line(buf, sizeof(buf), 300u, 300u);
    // Expected:
    //   dcf=20000 dcf_kb=20000
    //   dcs=20000 dcs_kb=10000 (20000 * 512 B = 10000 KiB)
    //   fifo_w=20000 fifo_max_us=3*1000 + 4999 = 7999
    //   tbl_ev=20000 vbo_ev=20000 tex_ev=40000
    ASSERT_STREQ(
        buf,
        "[ACNH/TWIN] f=300 win=300 trims=0 trim_ms=0.0 dcf=20000 dcf_kb=20000 dcs=20000 dcs_kb=10000 "
        "fifo_w=20000 fifo_max_us=7999 tbl_ev=20000 vbo_ev=20000 tex_ev=40000 uib_n=0 uib_ms=0 "
        "sim_io_ms=0.0 sim_gpu_ms=0.0 timing=0");
}

int main(void) {
    RUN_TEST(test_defaults_and_unfinalized_safety);
    RUN_TEST(test_cfg_parsing_and_clamping);
    RUN_TEST(test_real_wiiu_hard_disables_timing);
    RUN_TEST(test_pure_timing_calculations);
    RUN_TEST(test_cemu_timing_simulation_sleeps);
    RUN_TEST(test_counters_format_and_window_reset);
    RUN_TEST(test_frame_end_cadence_and_telemetry_toggle);
    RUN_TEST(test_multithreaded_relaxed_counters);

    printf("Summary: %d/%d tests passed\n", g_tests_run - g_tests_failed, g_tests_run);
    return (g_tests_failed == 0) ? 0 : 1;
}
