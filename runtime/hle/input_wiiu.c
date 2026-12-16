// nn::hid HLE for Wii U: polls Wii U GamePad (VPAD) AND Wii U Pro / Classic Controller (KPAD) simultaneously.
// Maps GamePad buttons, sticks, 1280x720 calibrated touch screen, 6-axis gyro/accel, and rumble to Horizon HID.
// 100% Big-Endian safe guest struct serialization.
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#ifdef __WIIU__
#include <vpad/input.h>
#include <padscore/kpad.h>
#include <padscore/wpad.h>
#endif

#include "acnh_bot.h"
#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"

// Switch Npad button bit positions
enum {
    NX_BTN_A      = 0,
    NX_BTN_B      = 1,
    NX_BTN_X      = 2,
    NX_BTN_Y      = 3,
    NX_BTN_LSTICK = 4,
    NX_BTN_RSTICK = 5,
    NX_BTN_L      = 6,
    NX_BTN_R      = 7,
    NX_BTN_ZL     = 8,
    NX_BTN_ZR     = 9,
    NX_BTN_PLUS   = 10,
    NX_BTN_MINUS  = 11,
    NX_BTN_LEFT   = 12,
    NX_BTN_UP     = 13,
    NX_BTN_RIGHT  = 14,
    NX_BTN_DOWN   = 15,
};

#define NPAD_ID_NO1      0x00u
#define NPAD_ID_HANDHELD 0x20u

typedef struct {
    uint64_t buttons;
    int32_t  lx, ly, rx, ry;
    bool     touch_down;
    int32_t  touch_x, touch_y; // 0..1279, 0..719 (Switch 720p touch space)
    float    accel_x, accel_y, accel_z;
    float    gyro_x, gyro_y, gyro_z;
    float    angle_x, angle_y, angle_z;
    bool     pro_connected;
    int      pro_chan;
} WiiuPadSnapshot;

static WiiuPadSnapshot g_pad;
static WiiuPadSnapshot g_vpad_cache;
static WiiuPadSnapshot g_kpad_cache;
static bool            g_vpad_valid;
static bool            g_kpad_valid;
static WiiuMutex      *g_pad_lock;
static WiiuMutex      *g_poll_lock;
static int64_t         g_npad_sampling;
static int64_t         g_touch_sampling;
static int64_t         g_sixaxis_sampling;
static int64_t         g_other_sampling;
static bool            g_hid_hw_inited;
static uint64_t        g_last_poll_ns;
static uint64_t        g_last_kpad_scan_ns;

// Rumble state (guarded exclusively by g_rumble_lock; NEVER hold g_pad_lock across motor IPCs!)
static WiiuMutex      *g_rumble_lock;
static WiiuRumbleValue g_rumble_vals[2] = {
    {0.0f, 160.0f, 0.0f, 320.0f},
    {0.0f, 160.0f, 0.0f, 320.0f},
};
static bool            g_rumble_allowed = true;
static bool            g_rumble_motor_on;
static int             g_rumble_level;
static uint64_t        g_last_rumble_ns;
static bool            g_pro_motor_on;
static int32_t         g_pro_motor_chan = -1;
static bool            g_pro_pwm_active;
static uint64_t        g_pro_pwm_start_ns;

// Lock-free atomic snapshots (32-bit plain load/store -> zero lwarx/stwcx. hazards on Espresso)
static uint32_t        g_rumble_hw_active;
static int32_t         g_pro_chan_atomic        = -1;
static int32_t         g_pro_active_chan_atomic = -1;

static void ensure_pad_init(void) {
    if (!g_pad_lock) g_pad_lock = wiiu_mutex_create();
    if (!g_poll_lock) g_poll_lock = wiiu_mutex_create();
    if (!g_rumble_lock) g_rumble_lock = wiiu_mutex_create();
    if (g_hid_hw_inited) return;
    g_hid_hw_inited = true;
    g_vpad_cache.accel_y = -1.0f;
    g_pad.accel_y = -1.0f;
#ifdef __WIIU__
    VPADInit();
    KPADInit();
    WPADEnableURCC(TRUE);
#endif
    LOG("[hid] Wii U VPAD + KPAD (Pro Controller) initialized\n");
    acnh_bot_init();
}

static int32_t float_to_stick(float v) {
    if (!isfinite(v)) return 0;
    if (v > 1.0f) v = 1.0f;
    if (v < -1.0f) v = -1.0f;
    int32_t s = (int32_t)(v * 32767.0f);
    if (s > 32767) s = 32767;
    if (s < -32767) s = -32767;
    return s;
}

static void apply_stick_deadzone(float x, float y, int32_t *out_x, int32_t *out_y) {
    if (!isfinite(x) || !isfinite(y)) {
        *out_x = 0;
        *out_y = 0;
        return;
    }
    const float dz = 0.08f;
    float mag = sqrtf(x * x + y * y);
    if (!isfinite(mag) || mag < dz) {
        *out_x = 0;
        *out_y = 0;
        return;
    }
    float scale = (mag - dz) / (1.0f - dz);
    if (scale > 1.0f) scale = 1.0f;
    *out_x = float_to_stick((x / mag) * scale);
    *out_y = float_to_stick((y / mag) * scale);
}

static int32_t pick_stick(int32_t a, int32_t b) {
    int32_t aa = a < 0 ? -a : a;
    int32_t bb = b < 0 ? -b : b;
    return bb > aa ? b : a;
}

#ifdef __WIIU__
// 8-level front-loaded 16-bit PWM table (length = 16 bits = 2 bytes, LSB-first).
// Bit 0 is ALWAYS 1 for 0 ms attack; levels 2..8 are 2-bit pair aligned for exact
// duty-cycle parity between Real Wii U (16 bits @ 120 Hz = 133.3 ms) and Cemu 2.6
// (8 x 16 ms = 128 ms, 2-bit OR per slot).
static const uint8_t kRumblePwm[9][2] = {
    {0x00u, 0x00u}, // Level 0: OFF
    {0x01u, 0x00u}, // Level 1:  6.25% Wii U / 12.5% Cemu (crisp 1-slot tick)
    {0x03u, 0x03u}, // Level 2: 25.0%
    {0x33u, 0x03u}, // Level 3: 37.5%
    {0x33u, 0x33u}, // Level 4: 50.0%
    {0xCFu, 0x33u}, // Level 5: 62.5%
    {0xCFu, 0xCFu}, // Level 6: 75.0%
    {0xFFu, 0xCFu}, // Level 7: 87.5%
    {0xFFu, 0xFFu}, // Level 8: 100.0%
};
#endif

#define RUMBLE_JUMP_MIN_NS     33000000ull  // 33 ms: sharp jump (|delta| >= 2)
#define RUMBLE_SMALL_MIN_NS    66000000ull  // 66 ms: small delta (|delta| == 1)
#define RUMBLE_STEADY_NS      128000000ull  // 128 ms: sustained same-level refresh (<= 7.8 Hz)
#define RUMBLE_PRO_STEP_NS     50000000ull  // 50 ms: Pro Controller software PWM step
#define RUMBLE_TRYLOCK_MAX_NS  20000000ull  // 20 ms: bounded trylock on fg-release/shutdown

static float rumble_clamp_amp(float v) {
    if (!isfinite(v) || v <= 0.0f) return 0.0f;
    if (v >= 1.0f) return 1.0f;
    return v;
}

static float rumble_clamp_freq(float v, float lo, float hi, float def_hz) {
    if (!isfinite(v)) return def_hz;
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static WiiuRumbleValue sanitize_rumble_value(const WiiuRumbleValue *in) {
    WiiuRumbleValue out;
    out.low_amp  = rumble_clamp_amp(in->low_amp);
    out.low_hz   = rumble_clamp_freq(in->low_hz,  40.0f,  650.0f, 160.0f);
    out.high_amp = rumble_clamp_amp(in->high_amp);
    out.high_hz  = rumble_clamp_freq(in->high_hz, 80.0f, 1300.0f, 320.0f);
    return out;
}

static void rumble_reset_vals_locked(void) {
    for (int i = 0; i < 2; i++) {
        g_rumble_vals[i].low_amp  = 0.0f;
        g_rumble_vals[i].low_hz   = 160.0f;
        g_rumble_vals[i].high_amp = 0.0f;
        g_rumble_vals[i].high_hz  = 320.0f;
    }
}

static float rumble_compute_mag(const WiiuRumbleValue vals[2]) {
    float e[2];
    for (int s = 0; s < 2; s++) {
        float la = rumble_clamp_amp(vals[s].low_amp);
        float lf = rumble_clamp_freq(vals[s].low_hz,  40.0f,  650.0f, 160.0f);
        float ha = rumble_clamp_amp(vals[s].high_amp);
        float hf = rumble_clamp_freq(vals[s].high_hz, 80.0f, 1300.0f, 320.0f);
        float lw = (lf < 120.0f) ? 1.12f : 1.00f;
        float hw = (hf > 450.0f) ? 0.55f : 0.72f;
        float a  = la * lw;
        float b  = ha * hw;
        float hi = (a > b) ? a : b;
        float lo = (a < b) ? a : b;
        float es = hi + 0.35f * lo;
        e[s] = (es > 1.0f) ? 1.0f : es;
    }
    float mhi = (e[0] > e[1]) ? e[0] : e[1];
    float mlo = (e[0] < e[1]) ? e[0] : e[1];
    float mag = mhi + 0.20f * mlo;
    if (!isfinite(mag) || mag < 0.0f) return 0.0f;
    if (mag > 1.0f) mag = 1.0f;
    return mag;
}

static int rumble_mag_to_level(float mag) {
    if (!isfinite(mag) || mag <= 0.03f) return 0;
    if (mag <= 0.14f) return 1;
    if (mag <= 0.26f) return 2;
    if (mag <= 0.40f) return 3;
    if (mag <= 0.55f) return 4;
    if (mag <= 0.70f) return 5;
    if (mag <= 0.84f) return 6;
    if (mag <= 0.94f) return 7;
    return 8;
}

// Caller MUST hold g_rumble_lock and MUST NOT hold g_pad_lock or g_poll_lock.
static void apply_rumble_hw_locked(int32_t pro_chan) {
#ifdef __WIIU__
    float mag = g_rumble_allowed ? rumble_compute_mag(g_rumble_vals) : 0.0f;
    int new_lvl = rumble_mag_to_level(mag);
    bool want_on = (new_lvl > 0);

    // Idle fast path: 0 IPC when already off and remaining off.
    if (!want_on && !g_rumble_motor_on && !g_pro_motor_on && g_pro_motor_chan < 0) {
        return;
    }

    uint64_t now = wiiu_time_ns();

    if (!want_on) {
        // ON -> OFF: stop GamePad + Pro motor once and clear state.
        if (g_rumble_motor_on) {
            VPADStopMotor(VPAD_CHAN_0);
        }
        if (g_pro_motor_on && g_pro_motor_chan >= 0 && g_pro_motor_chan < 4) {
            WPADControlMotor((WPADChan)g_pro_motor_chan, FALSE);
        }
        g_rumble_motor_on  = false;
        g_rumble_level     = 0;
        g_last_rumble_ns   = now;
        g_pro_motor_on     = false;
        g_pro_motor_chan   = -1;
        g_pro_pwm_active   = false;
        g_pro_pwm_start_ns = 0ull;
        __atomic_store_n(&g_pro_active_chan_atomic, -1, __ATOMIC_RELEASE);
        __atomic_store_n(&g_rumble_hw_active, 0u, __ATOMIC_RELEASE);
        return;
    }

    // Re-check foreground & ProcUI running state inside g_rumble_lock BEFORE starting motors.
    if (!wiiu_platform_in_foreground() || !wiiu_platform_proc_running()) {
        return;
    }

    // Mark active before motor IPCs so concurrent fg-release/shutdown never skips stop.
    __atomic_store_n(&g_rumble_hw_active, 1u, __ATOMIC_RELEASE);

    // 1. GamePad (VPAD) with Cemu 5-slot FIFO rate-limiting
    uint8_t pat[16];
    memset(pat, 0, sizeof pat);
    pat[0] = kRumblePwm[new_lvl][0];
    pat[1] = kRumblePwm[new_lvl][1];

    if (!g_rumble_motor_on) {
        // OFF -> ON: 0 ms latency
        (void)VPADControlMotor(VPAD_CHAN_0, pat, 16u);
        g_rumble_motor_on = true;
        g_rumble_level    = new_lvl;
        g_last_rumble_ns  = now;
    } else {
        uint64_t elapsed = (now >= g_last_rumble_ns) ? (now - g_last_rumble_ns) : 0ull;
        int delta = new_lvl - g_rumble_level;
        int abs_delta = (delta < 0) ? -delta : delta;
        if (abs_delta >= 2 && elapsed >= RUMBLE_JUMP_MIN_NS) {
            // Sharp jump: flush Cemu FIFO for crisp attack
            VPADStopMotor(VPAD_CHAN_0);
            (void)VPADControlMotor(VPAD_CHAN_0, pat, 16u);
            g_rumble_level   = new_lvl;
            g_last_rumble_ns = now;
        } else if (abs_delta == 1 && elapsed >= RUMBLE_SMALL_MIN_NS) {
            (void)VPADControlMotor(VPAD_CHAN_0, pat, 16u);
            g_rumble_level   = new_lvl;
            g_last_rumble_ns = now;
        } else if (abs_delta == 0 && elapsed >= RUMBLE_STEADY_NS) {
            // Sustained same level: <= 7.8 Hz refresh
            (void)VPADControlMotor(VPAD_CHAN_0, pat, 16u);
            g_last_rumble_ns = now;
        }
    }

    // 2. Pro Controller (WPAD) edge-triggered 50 ms software PWM
    bool pro_valid = (pro_chan >= 0 && pro_chan < 4);
    if (g_pro_motor_chan >= 0 && (!pro_valid || g_pro_motor_chan != pro_chan)) {
        // Pro disconnected or changed channel: ALWAYS stop old channel!
        if (g_pro_motor_on) {
            WPADControlMotor((WPADChan)g_pro_motor_chan, FALSE);
        }
        g_pro_motor_on     = false;
        g_pro_motor_chan   = -1;
        g_pro_pwm_active   = false;
        g_pro_pwm_start_ns = 0ull;
        __atomic_store_n(&g_pro_active_chan_atomic, -1, __ATOMIC_RELEASE);
    }

    if (pro_valid) {
        if (WPADIsMotorEnabled() == FALSE) {
            if (g_pro_motor_on && g_pro_motor_chan >= 0 && g_pro_motor_chan < 4) {
                WPADControlMotor((WPADChan)g_pro_motor_chan, FALSE);
            }
            g_pro_motor_on     = false;
            g_pro_motor_chan   = -1;
            g_pro_pwm_active   = false;
            g_pro_pwm_start_ns = 0ull;
            __atomic_store_n(&g_pro_active_chan_atomic, -1, __ATOMIC_RELEASE);
        } else {
            if (!g_pro_pwm_active) {
                g_pro_pwm_start_ns = now;
                g_pro_pwm_active   = true;
            }
            uint64_t pro_elapsed = (now >= g_pro_pwm_start_ns) ? (now - g_pro_pwm_start_ns) : 0ull;
            uint64_t step = pro_elapsed / RUMBLE_PRO_STEP_NS;
            bool want_pro = false;
            if (new_lvl >= 5) {
                want_pro = true;
            } else if (new_lvl >= 2) {
                want_pro = ((step & 1ull) == 0ull);
            } else {
                // new_lvl == 1: 50 ms ON / 150 ms OFF
                want_pro = ((step & 3ull) == 0ull);
            }
            g_pro_motor_chan = pro_chan;
            if (want_pro != g_pro_motor_on) {
                if (want_pro) {
                    __atomic_store_n(&g_pro_active_chan_atomic, pro_chan, __ATOMIC_RELEASE);
                    WPADControlMotor((WPADChan)pro_chan, TRUE);
                    g_pro_motor_on = true;
                } else {
                    WPADControlMotor((WPADChan)pro_chan, FALSE);
                    g_pro_motor_on = false;
                    __atomic_store_n(&g_pro_active_chan_atomic, -1, __ATOMIC_RELEASE);
                }
            }
        }
    }
#else
    (void)pro_chan;
#endif
}

// Called from wiiu_input_poll() AFTER releasing g_pad_lock and g_poll_lock.
// Zero cost when idle (single atomic load); drives Pro 50 ms PWM edges,
// Pro disconnect motor-stop, and sustained VPAD refreshes while active.
static void wiiu_rumble_tick_from_poll(void) {
    if (__atomic_load_n(&g_rumble_hw_active, __ATOMIC_ACQUIRE) == 0u) return;
    if (!g_rumble_lock) return;
    int32_t pro_chan = __atomic_load_n(&g_pro_chan_atomic, __ATOMIC_ACQUIRE);
    wiiu_mutex_lock(g_rumble_lock);
    apply_rumble_hw_locked(pro_chan);
    wiiu_mutex_unlock(g_rumble_lock);
}

static void touch_step_locked(bool hw_down, int32_t tx, int32_t ty, uint64_t now_ns);
static void touch_reset_locked(void);
static void touch_step_from_pad(void);

void wiiu_input_poll(void) {
    if (!wiiu_platform_in_foreground()) return;
    ensure_pad_init();
#ifdef __WIIU__
    // Query bot touch override BEFORE acquiring g_poll_lock / g_pad_lock
    // to preserve lock ordering (never nest g_pad_lock -> g_bot.lock).
    bool bot_down = false;
    int32_t bot_x = 0;
    int32_t bot_y = 0;
    acnh_bot_apply_touch(&bot_down, &bot_x, &bot_y);

    wiiu_mutex_lock(g_poll_lock);

    // 1. Poll Wii U GamePad (VPAD_CHAN_0), retaining prior state on NO_SAMPLES / BUSY
    VPADStatus vpad;
    VPADReadError verr = VPAD_READ_NO_SAMPLES;
    int32_t vcnt = VPADRead(VPAD_CHAN_0, &vpad, 1, &verr);
    if (vcnt > 0 && verr == VPAD_READ_SUCCESS) {
        WiiuPadSnapshot vp;
        memset(&vp, 0, sizeof vp);
        uint32_t h = vpad.hold;
        if (h & VPAD_BUTTON_A)       vp.buttons |= 1ull << NX_BTN_A;
        if (h & VPAD_BUTTON_B)       vp.buttons |= 1ull << NX_BTN_B;
        if (h & VPAD_BUTTON_X)       vp.buttons |= 1ull << NX_BTN_X;
        if (h & VPAD_BUTTON_Y)       vp.buttons |= 1ull << NX_BTN_Y;
        if (h & VPAD_BUTTON_STICK_L) vp.buttons |= 1ull << NX_BTN_LSTICK;
        if (h & VPAD_BUTTON_STICK_R) vp.buttons |= 1ull << NX_BTN_RSTICK;
        if (h & VPAD_BUTTON_L)       vp.buttons |= 1ull << NX_BTN_L;
        if (h & VPAD_BUTTON_R)       vp.buttons |= 1ull << NX_BTN_R;
        if (h & VPAD_BUTTON_ZL)      vp.buttons |= 1ull << NX_BTN_ZL;
        if (h & VPAD_BUTTON_ZR)      vp.buttons |= 1ull << NX_BTN_ZR;
        if (h & VPAD_BUTTON_PLUS)    vp.buttons |= 1ull << NX_BTN_PLUS;
        if (h & VPAD_BUTTON_MINUS)   vp.buttons |= 1ull << NX_BTN_MINUS;
        if (h & VPAD_BUTTON_LEFT)    vp.buttons |= 1ull << NX_BTN_LEFT;
        if (h & VPAD_BUTTON_UP)      vp.buttons |= 1ull << NX_BTN_UP;
        if (h & VPAD_BUTTON_RIGHT)   vp.buttons |= 1ull << NX_BTN_RIGHT;
        if (h & VPAD_BUTTON_DOWN)    vp.buttons |= 1ull << NX_BTN_DOWN;

        apply_stick_deadzone(vpad.leftStick.x, vpad.leftStick.y, &vp.lx, &vp.ly);
        apply_stick_deadzone(vpad.rightStick.x, vpad.rightStick.y, &vp.rx, &vp.ry);

        // Calibrated GamePad touch screen -> Switch 1280x720 touch coordinates.
        // Use Cafe OS 1st-stage filtered sample (tpFiltered1) and hold last valid
        // coords across transient resistive ADC invalid glitches (e.g. mid-tap or
        // lift-off) so coordinates never jump outside a UI key rect or emit a
        // spurious release.
        const VPADTouchData *tp = &vpad.tpFiltered1;
        if (tp->touched) {
            if (tp->validity == VPAD_VALID) {
                VPADTouchData cal;
                memset(&cal, 0, sizeof cal);
                VPADGetTPCalibratedPointEx(VPAD_CHAN_0, VPAD_TP_1280X720, &cal, tp);
                vp.touch_down = true;
                vp.touch_x = (int32_t)cal.x;
                vp.touch_y = (int32_t)cal.y;
                if (vp.touch_x < 0) vp.touch_x = 0;
                if (vp.touch_x > 1279) vp.touch_x = 1279;
                if (vp.touch_y < 0) vp.touch_y = 0;
                if (vp.touch_y > 719) vp.touch_y = 719;
            } else if (g_vpad_cache.touch_down) {
                vp.touch_down = true;
                vp.touch_x = g_vpad_cache.touch_x;
                vp.touch_y = g_vpad_cache.touch_y;
            }
        } else {
            vp.touch_down = false;
        }

        // GamePad 6-axis sensor (accelerometer + gyro + integrated angle)
        vp.accel_x = vpad.accelorometer.acc.x;
        vp.accel_y = vpad.accelorometer.acc.y;
        vp.accel_z = vpad.accelorometer.acc.z;
        vp.gyro_x  = vpad.gyro.x;
        vp.gyro_y  = vpad.gyro.y;
        vp.gyro_z  = vpad.gyro.z;
        vp.angle_x = vpad.angle.x;
        vp.angle_y = vpad.angle.y;
        vp.angle_z = vpad.angle.z;
        g_vpad_cache = vp;
        g_vpad_valid = true;
        if (vp.buttons != 0ull || vp.lx != 0 || vp.ly != 0 || vp.rx != 0 || vp.ry != 0 || vp.touch_down) {
            static uint32_t s_vpad_nz_logs = 0u;
            if (s_vpad_nz_logs < 4u) {
                s_vpad_nz_logs++;
                LOG("[hid/vpad] non-zero #%u btn=0x%llx L=(%d,%d) R=(%d,%d) touch=%d(%d,%d)\n",
                    (unsigned)s_vpad_nz_logs, (unsigned long long)vp.buttons,
                    (int)vp.lx, (int)vp.ly, (int)vp.rx, (int)vp.ry,
                    vp.touch_down ? 1 : 0, (int)vp.touch_x, (int)vp.touch_y);
            }
        }
    } else if (verr == VPAD_READ_INVALID_CONTROLLER) {
        memset(&g_vpad_cache, 0, sizeof g_vpad_cache);
        g_vpad_cache.accel_y = -1.0f;
        g_vpad_valid = false;
    }

    // 2. Simultaneously poll Wii U Pro Controller & Classic Controller (KPAD channels 0..3),
    // retaining cached state on KPAD_ERROR_NO_SAMPLES / KPAD_ERROR_BUSY.
    // When no KPAD controller is connected, throttle channel scanning to once every 100 ms.
    uint64_t poll_now_ns = wiiu_time_ns();
    if (g_kpad_valid || g_last_kpad_scan_ns == 0ull ||
        (poll_now_ns - g_last_kpad_scan_ns) >= 100000000ull) {
        g_last_kpad_scan_ns = poll_now_ns;
        bool any_kpad_connected = false;
        for (int ch = 0; ch < 4; ch++) {
            KPADStatus kpad;
            KPADError kerr = KPAD_ERROR_NO_SAMPLES;
            uint32_t kcnt = KPADReadEx((KPADChan)ch, &kpad, 1, &kerr);
            if (kerr == KPAD_ERROR_NO_SAMPLES || kerr == KPAD_ERROR_BUSY) {
                if (g_kpad_valid && g_kpad_cache.pro_chan == ch) {
                    any_kpad_connected = true;
                    break;
                }
                continue;
            }
            if (kcnt == 0 || kerr != KPAD_ERROR_OK) continue;

            if (kpad.extensionType == WPAD_EXT_PRO_CONTROLLER) {
                WiiuPadSnapshot kp;
                memset(&kp, 0, sizeof kp);
                uint32_t h = kpad.pro.hold;
                kp.pro_connected = true;
                kp.pro_chan = ch;
                if (h & WPAD_PRO_BUTTON_A)       kp.buttons |= 1ull << NX_BTN_A;
                if (h & WPAD_PRO_BUTTON_B)       kp.buttons |= 1ull << NX_BTN_B;
                if (h & WPAD_PRO_BUTTON_X)       kp.buttons |= 1ull << NX_BTN_X;
                if (h & WPAD_PRO_BUTTON_Y)       kp.buttons |= 1ull << NX_BTN_Y;
                if (h & WPAD_PRO_BUTTON_STICK_L) kp.buttons |= 1ull << NX_BTN_LSTICK;
                if (h & WPAD_PRO_BUTTON_STICK_R) kp.buttons |= 1ull << NX_BTN_RSTICK;
                if (h & WPAD_PRO_BUTTON_L)       kp.buttons |= 1ull << NX_BTN_L;
                if (h & WPAD_PRO_BUTTON_R)       kp.buttons |= 1ull << NX_BTN_R;
                if (h & WPAD_PRO_BUTTON_ZL)      kp.buttons |= 1ull << NX_BTN_ZL;
                if (h & WPAD_PRO_BUTTON_ZR)      kp.buttons |= 1ull << NX_BTN_ZR;
                if (h & WPAD_PRO_BUTTON_PLUS)    kp.buttons |= 1ull << NX_BTN_PLUS;
                if (h & WPAD_PRO_BUTTON_MINUS)   kp.buttons |= 1ull << NX_BTN_MINUS;
                if (h & WPAD_PRO_BUTTON_LEFT)    kp.buttons |= 1ull << NX_BTN_LEFT;
                if (h & WPAD_PRO_BUTTON_UP)      kp.buttons |= 1ull << NX_BTN_UP;
                if (h & WPAD_PRO_BUTTON_RIGHT)   kp.buttons |= 1ull << NX_BTN_RIGHT;
                if (h & WPAD_PRO_BUTTON_DOWN)    kp.buttons |= 1ull << NX_BTN_DOWN;

                apply_stick_deadzone(kpad.pro.leftStick.x, kpad.pro.leftStick.y, &kp.lx, &kp.ly);
                apply_stick_deadzone(kpad.pro.rightStick.x, kpad.pro.rightStick.y, &kp.rx, &kp.ry);
                g_kpad_cache = kp;
                g_kpad_valid = true;
                any_kpad_connected = true;
                break;
            } else if (kpad.extensionType == WPAD_EXT_CLASSIC ||
                       kpad.extensionType == WPAD_EXT_MPLUS_CLASSIC) {
                WiiuPadSnapshot kp;
                memset(&kp, 0, sizeof kp);
                uint32_t h = kpad.classic.hold;
                kp.pro_connected = false;
                kp.pro_chan = ch;
                if (h & WPAD_CLASSIC_BUTTON_A)     kp.buttons |= 1ull << NX_BTN_A;
                if (h & WPAD_CLASSIC_BUTTON_B)     kp.buttons |= 1ull << NX_BTN_B;
                if (h & WPAD_CLASSIC_BUTTON_X)     kp.buttons |= 1ull << NX_BTN_X;
                if (h & WPAD_CLASSIC_BUTTON_Y)     kp.buttons |= 1ull << NX_BTN_Y;
                if (h & WPAD_CLASSIC_BUTTON_L)     kp.buttons |= 1ull << NX_BTN_L;
                if (h & WPAD_CLASSIC_BUTTON_R)     kp.buttons |= 1ull << NX_BTN_R;
                if (h & WPAD_CLASSIC_BUTTON_ZL)    kp.buttons |= 1ull << NX_BTN_ZL;
                if (h & WPAD_CLASSIC_BUTTON_ZR)    kp.buttons |= 1ull << NX_BTN_ZR;
                if (h & WPAD_CLASSIC_BUTTON_PLUS)  kp.buttons |= 1ull << NX_BTN_PLUS;
                if (h & WPAD_CLASSIC_BUTTON_MINUS) kp.buttons |= 1ull << NX_BTN_MINUS;
                if (h & WPAD_CLASSIC_BUTTON_LEFT)  kp.buttons |= 1ull << NX_BTN_LEFT;
                if (h & WPAD_CLASSIC_BUTTON_UP)    kp.buttons |= 1ull << NX_BTN_UP;
                if (h & WPAD_CLASSIC_BUTTON_RIGHT) kp.buttons |= 1ull << NX_BTN_RIGHT;
                if (h & WPAD_CLASSIC_BUTTON_DOWN)  kp.buttons |= 1ull << NX_BTN_DOWN;

                apply_stick_deadzone(kpad.classic.leftStick.x, kpad.classic.leftStick.y, &kp.lx, &kp.ly);
                apply_stick_deadzone(kpad.classic.rightStick.x, kpad.classic.rightStick.y, &kp.rx, &kp.ry);
                g_kpad_cache = kp;
                g_kpad_valid = true;
                any_kpad_connected = true;
                break;
            }
        }
        if (!any_kpad_connected && g_kpad_valid) {
            memset(&g_kpad_cache, 0, sizeof g_kpad_cache);
            g_kpad_cache.pro_chan = -1;
            g_kpad_valid = false;
        }
    }

    // Merge GamePad + Pro/Classic into unified Player 1 snapshot
    WiiuPadSnapshot merged = g_vpad_cache;
    if (g_kpad_valid) {
        merged.buttons |= g_kpad_cache.buttons;
        merged.lx = pick_stick(merged.lx, g_kpad_cache.lx);
        merged.ly = pick_stick(merged.ly, g_kpad_cache.ly);
        merged.rx = pick_stick(merged.rx, g_kpad_cache.rx);
        merged.ry = pick_stick(merged.ry, g_kpad_cache.ry);
        merged.pro_connected = g_kpad_cache.pro_connected;
        merged.pro_chan = g_kpad_cache.pro_chan;
    } else {
        merged.pro_connected = false;
        merged.pro_chan = -1;
    }

    wiiu_mutex_lock(g_pad_lock);
    bool still_fg = wiiu_platform_in_foreground();
    if (still_fg) {
        g_pad = merged;
        uint64_t poll_done_ns = wiiu_time_ns();
        g_last_poll_ns = poll_done_ns;
        touch_step_locked(bot_down ? true : merged.touch_down,
                          bot_down ? bot_x : merged.touch_x,
                          bot_down ? bot_y : merged.touch_y,
                          poll_done_ns);
    }
    wiiu_mutex_unlock(g_pad_lock);

    if (!still_fg) {
        memset(&g_vpad_cache, 0, sizeof g_vpad_cache);
        g_vpad_cache.accel_y = -1.0f;
        g_vpad_valid = false;
        memset(&g_kpad_cache, 0, sizeof g_kpad_cache);
        g_kpad_cache.pro_chan = -1;
        g_kpad_valid = false;
        g_last_kpad_scan_ns = 0ull;
        wiiu_mutex_unlock(g_poll_lock);
        return;
    }

    int32_t pro_chan = (merged.pro_connected && merged.pro_chan >= 0 && merged.pro_chan < 4)
                     ? (int32_t)merged.pro_chan : -1;
    __atomic_store_n(&g_pro_chan_atomic, pro_chan, __ATOMIC_RELEASE);

    wiiu_mutex_unlock(g_poll_lock);

    // Drive Pro Controller 50 ms PWM edges / disconnect motor-stop outside g_pad_lock & g_poll_lock.
    wiiu_rumble_tick_from_poll();
#else
    touch_step_from_pad();
#endif
}

static bool poll_if_stale(void) {
    ensure_pad_init();
    uint64_t now = wiiu_time_ns();
    wiiu_mutex_lock(g_pad_lock);
    bool stale = (now >= g_last_poll_ns && (now - g_last_poll_ns) >= 4000000ull);
    if (stale) g_last_poll_ns = now;
    wiiu_mutex_unlock(g_pad_lock);
    if (stale) {
        wiiu_input_poll();
    }
    return stale;
}

uint64_t wiiu_input_buttons_now(void) {
    poll_if_stale();
    if (!g_pad_lock) return 0;
    wiiu_mutex_lock(g_pad_lock);
    uint64_t b = g_pad.buttons;
    wiiu_mutex_unlock(g_pad_lock);
    acnh_bot_apply_npad(&b, NULL, NULL, NULL, NULL);
    return b;
}

// ---- Vibration helpers (shared with hid IPC service)
int wiiu_rumble_side(uint32_t h) {
    if ((h & ~1u) == 0x03000000u) return (int)(h & 1u);
    if ((h & 0xFF000000u) == 0u) {
        uint32_t dev_type = h & 0xFFu;
        uint32_t npad_id  = (h >> 8) & 0xFFu;
        uint32_t side     = (h >> 16) & 0xFFu;
        if (dev_type >= 1u && dev_type <= 7u &&
            (npad_id <= 7u || npad_id == NPAD_ID_HANDHELD) &&
            side <= 1u) {
            return (int)side;
        }
    }
    return -1;
}

void wiiu_rumble_send(uint32_t handle, const WiiuRumbleValue *val) {
    if (!wiiu_platform_in_foreground() || !wiiu_platform_proc_running()) return;
    ensure_pad_init();
    int side = wiiu_rumble_side(handle);
    if (side < 0 || !val) return;
    WiiuRumbleValue sanitized = sanitize_rumble_value(val);
    int32_t pro_chan = __atomic_load_n(&g_pro_chan_atomic, __ATOMIC_ACQUIRE);
    wiiu_mutex_lock(g_rumble_lock);
    if (g_rumble_allowed && wiiu_platform_in_foreground() && wiiu_platform_proc_running()) {
        g_rumble_vals[side] = sanitized;
        apply_rumble_hw_locked(pro_chan);
    }
    wiiu_mutex_unlock(g_rumble_lock);
}

WiiuRumbleValue wiiu_rumble_get(uint32_t handle) {
    WiiuRumbleValue v = {0.0f, 160.0f, 0.0f, 320.0f};
    if (!g_rumble_lock) return v;
    int side = wiiu_rumble_side(handle);
    if (side < 0) return v;
    wiiu_mutex_lock(g_rumble_lock);
    if (g_rumble_allowed) v = g_rumble_vals[side];
    wiiu_mutex_unlock(g_rumble_lock);
    return v;
}

void wiiu_rumble_permit(bool allowed) {
    ensure_pad_init();
    int32_t pro_chan = __atomic_load_n(&g_pro_chan_atomic, __ATOMIC_ACQUIRE);
    wiiu_mutex_lock(g_rumble_lock);
    g_rumble_allowed = allowed;
    if (!allowed) rumble_reset_vals_locked();
    apply_rumble_hw_locked(pro_chan);
    wiiu_mutex_unlock(g_rumble_lock);
}

bool wiiu_rumble_permitted(void) {
    if (!g_rumble_lock) return true;
    wiiu_mutex_lock(g_rumble_lock);
    bool a = g_rumble_allowed;
    wiiu_mutex_unlock(g_rumble_lock);
    return a;
}

static bool mutex_trylock_bounded(WiiuMutex *m, uint64_t timeout_ns) {
    if (!m) return false;
    if (wiiu_mutex_trylock(m)) return true;
    uint64_t start = wiiu_time_ns();
    for (int iter = 0; iter < 40; iter++) {
        uint64_t now = wiiu_time_ns();
        if (now >= start && (now - start) >= timeout_ns) return false;
        wiiu_sleep_ns(1000000ull); // 1 ms
        if (wiiu_mutex_trylock(m)) return true;
    }
    return false;
}

static void rumble_force_stop(void) {
    // O(1) lock-free fast path when no rumble hardware is active
    if (__atomic_load_n(&g_rumble_hw_active, __ATOMIC_ACQUIRE) == 0u) return;

    bool locked = mutex_trylock_bounded(g_rumble_lock, RUMBLE_TRYLOCK_MAX_NS);
    int32_t old_ch = -1;
    if (locked) {
        old_ch = (g_pro_motor_chan >= 0 && g_pro_motor_chan < 4)
               ? g_pro_motor_chan
               : __atomic_load_n(&g_pro_active_chan_atomic, __ATOMIC_ACQUIRE);
        rumble_reset_vals_locked();
        g_rumble_motor_on  = false;
        g_rumble_level     = 0;
        g_last_rumble_ns   = 0ull;
        g_pro_motor_on     = false;
        g_pro_motor_chan   = -1;
        g_pro_pwm_active   = false;
        g_pro_pwm_start_ns = 0ull;
    } else {
        old_ch = __atomic_load_n(&g_pro_active_chan_atomic, __ATOMIC_ACQUIRE);
        if (old_ch < 0 || old_ch >= 4) {
            int32_t cur_ch = __atomic_load_n(&g_pro_chan_atomic, __ATOMIC_ACQUIRE);
            if (cur_ch >= 0 && cur_ch < 4) old_ch = cur_ch;
        }
    }

#ifdef __WIIU__
    VPADStopMotor(VPAD_CHAN_0);
    if (old_ch >= 0 && old_ch < 4) {
        WPADControlMotor((WPADChan)old_ch, FALSE);
    }
#else
    (void)old_ch;
#endif

    __atomic_store_n(&g_pro_active_chan_atomic, -1, __ATOMIC_RELEASE);
    __atomic_store_n(&g_rumble_hw_active, 0u, __ATOMIC_RELEASE);

    if (locked) {
        wiiu_mutex_unlock(g_rumble_lock);
    }
}

void wiiu_input_release_foreground(void) {
    if (!g_poll_lock && !g_pad_lock) return;

    // Preserve lock order (g_poll_lock -> g_pad_lock) with bounded trylocks so
    // ProcUI foreground release never deadlocks against a concurrent hardware poll.
    bool poll_locked = mutex_trylock_bounded(g_poll_lock, RUMBLE_TRYLOCK_MAX_NS);
    if (poll_locked) {
        memset(&g_vpad_cache, 0, sizeof g_vpad_cache);
        g_vpad_cache.accel_y = -1.0f;
        g_vpad_valid = false;
        memset(&g_kpad_cache, 0, sizeof g_kpad_cache);
        g_kpad_cache.pro_chan = -1;
        g_kpad_valid = false;
        g_last_kpad_scan_ns = 0ull;
    }

    bool pad_locked = mutex_trylock_bounded(g_pad_lock, RUMBLE_TRYLOCK_MAX_NS);
    if (pad_locked) {
        memset(&g_pad, 0, sizeof g_pad);
        g_pad.accel_y  = -1.0f;
        g_pad.pro_chan = -1;
        g_last_poll_ns = 0ull;
        touch_reset_locked();
        wiiu_mutex_unlock(g_pad_lock);
    }

    if (poll_locked) {
        wiiu_mutex_unlock(g_poll_lock);
    }
}

void wiiu_rumble_release_foreground(void) {
    rumble_force_stop();
}

void wiiu_rumble_shutdown(void) {
    rumble_force_stop();
}

// ============================================================================
// nn::hid HLE functions
// ============================================================================

static void hle_hid_init_npad(Cpu *c) {
    (void)c;
    ensure_pad_init();
}

static void hle_hid_init_touch(Cpu *c) {
    (void)c;
    ensure_pad_init();
}

// NpadStyleSet: bit 0 = FullKey, bit 1 = Handheld, bit 2 = JoyDual, bit 3 = JoyLeft, bit 4 = JoyRight.
// Expose ONLY Handheld (id 0x20 -> style 2) with merged GamePad + Pro/Classic input so ACNH
// never sees duplicate button presses across both Handheld (0x20) and No1 (0x00).
static void hle_hid_style_set(Cpu *c) {
    uint32_t id = c->x[0] ? g_ld32(c->x[0]) : 0;
    if (id == NPAD_ID_HANDHELD) {
        c->x[0] = 2u; // NpadStyleHandheld
    } else {
        c->x[0] = 0u;
    }
}

static void hle_hid_joy_assignment(Cpu *c) {
    (void)c;
    c->x[0] = 0u; // NpadJoyAssignmentMode_Dual
}

static void fill_npad_state(uint64_t out_ga, uint32_t id) {
    if (!out_ga) return;
    poll_if_stale();
    g_zero(out_ga, 0x28);
    g_st64(out_ga + 0x00, (uint64_t)(++g_npad_sampling));
    if (id != NPAD_ID_HANDHELD) return;

    wiiu_mutex_lock(g_pad_lock);
    uint64_t b = g_pad.buttons;
    int32_t lx = g_pad.lx, ly = g_pad.ly;
    int32_t rx = g_pad.rx, ry = g_pad.ry;
    wiiu_mutex_unlock(g_pad_lock);
    acnh_bot_apply_npad(&b, &lx, &ly, &rx, &ry);
    if (acnh_bot_enabled() && (b != 0 || lx != 0 || ly != 0)) {
        static uint32_t s_bot_hid_log = 0;
        if (s_bot_hid_log < 10u) {
            s_bot_hid_log++;
            LOG("[bot-hid] delivered npad id=0x%x btn=0x%llx stick=(%d,%d)\n",
                (unsigned)id, (unsigned long long)b, (int)lx, (int)ly);
        }
    }

    // Virtual stick-direction button bits (16..23)
    if (lx < -16000) b |= 1ull << 16;
    if (ly >  16000) b |= 1ull << 17;
    if (lx >  16000) b |= 1ull << 18;
    if (ly < -16000) b |= 1ull << 19;
    if (rx < -16000) b |= 1ull << 20;
    if (ry >  16000) b |= 1ull << 21;
    if (rx >  16000) b |= 1ull << 22;
    if (ry < -16000) b |= 1ull << 23;

    g_st64(out_ga + 0x08, b);
    g_st32(out_ga + 0x10, (uint32_t)lx);
    g_st32(out_ga + 0x14, (uint32_t)ly);
    g_st32(out_ga + 0x18, (uint32_t)rx);
    g_st32(out_ga + 0x1C, (uint32_t)ry);
    g_st32(out_ga + 0x20, 1u); // NpadAttribute::IsConnected
}

static void hle_hid_get_npad_state(Cpu *c) {
    uint64_t out_ga = c->x[0];
    uint32_t id = c->x[1] ? g_ld32(c->x[1]) : 0;
    fill_npad_state(out_ga, id);
}

static void hle_hid_get_npad_states(Cpu *c) {
    uint64_t out_ga = c->x[0];
    int32_t count = (int32_t)c->x[1];
    if (count < 1 || !out_ga) {
        c->x[0] = 0;
        return;
    }
    uint32_t id = c->x[2] ? g_ld32(c->x[2]) : 0;
    fill_npad_state(out_ga, id);
    c->x[0] = 1;
}

static void hle_hid_controller_color(Cpu *c) {
    static const uint8_t color[8] = {0x2D, 0x2D, 0x2D, 0xFF, 0xE6, 0xE6, 0xE6, 0xFF};
    if (c->x[0]) g_write(c->x[0], color, 8);
    if (c->x[1]) g_write(c->x[1], color, 8);
    c->x[0] = RES_OK;
}

static void hle_hid_bind_style_event(Cpu *c) {
    uint32_t ev = hle_event_create(true);
    uint64_t sys_ev = c->x[1];
    uint64_t clear_mode = c->x[2];
    uint64_t attach_fn = guest_sym("_ZN2nn2os33AttachReadableHandleToSystemEventEPNS0_15SystemEventTypeEjbNS0_14EventClearModeE");
    if (attach_fn && sys_ev) {
        c->x[0] = sys_ev;
        c->x[1] = ev;
        c->x[2] = 0;
        c->x[3] = clear_mode;
        guest_call(c, attach_fn);
    }
}

// TouchScreenState<N> layout (0x10 + 0x28 * N bytes):
//   0x00: int64 sampling_number
//   0x08: int32 count
//   0x0C: int32 reserved
//   0x10 + i*0x28: TouchState {
//     0x00: int64 delta_time_ns
//     0x08: uint32 attributes (1 = TouchAttribute::Start, 2 = TouchAttribute::End)
//     0x0C: int32 finger_id
//     0x10: int32 x (0..1279)
//     0x14: int32 y (0..719)
//     0x18: int32 diameter_x
//     0x1C: int32 diameter_y
//     0x20: int32 rotation_angle
//     0x24: int32 reserved
//   }
#define TOUCH_RING_CAP            16u
#define TOUCH_STATES16_RECENT_NS  250000000ull // 250 ms: GetTouchScreenStates<16> active window
#define TOUCH_REL_PENDING_MAX_NS  120000000ull // 120 ms: max hold waiting for UI to poll Start

typedef struct {
    int64_t  sampling;
    uint32_t attributes; // 0 = hold, 1 = TouchAttribute::Start, 2 = TouchAttribute::End
    uint32_t finger_id;
    int32_t  x;
    int32_t  y;
    bool     listed;
} TouchRingEntry;

// All touch ring state is guarded by g_pad_lock (no lwarx/stwcx., no __thread).
static TouchRingEntry g_touch_ring[TOUCH_RING_CAP];
static uint32_t       g_touch_ring_head;
static uint32_t       g_touch_ring_count;
static bool           g_touch_active;
static bool           g_touch_ui_saw_down;
static uint64_t       g_touch_ui_saw_ns;
static bool           g_touch_rel_pending;
static uint64_t       g_touch_rel_pending_ns;
static uint64_t       g_last_states16_ns;
static uint32_t       g_touch_finger_id;
static int32_t        g_touch_last_x;
static int32_t        g_touch_last_y;

static void touch_ring_push_locked(bool listed, uint32_t attributes,
                                   uint32_t finger_id, int32_t x, int32_t y) {
    if (g_touch_ring_count == 0u) {
        g_touch_ring_head = 0u;
        g_touch_ring_count = 1u;
    } else {
        g_touch_ring_head = (g_touch_ring_head + 1u) % TOUCH_RING_CAP;
        if (g_touch_ring_count < TOUCH_RING_CAP) {
            g_touch_ring_count++;
        }
    }
    TouchRingEntry *e = &g_touch_ring[g_touch_ring_head];
    e->sampling   = ++g_touch_sampling;
    e->listed     = listed;
    e->attributes = attributes;
    e->finger_id  = finger_id;
    e->x          = x;
    e->y          = y;
}

static void touch_reset_locked(void) {
    if (g_touch_active) {
        touch_ring_push_locked(true, 2u /* TouchAttribute::End */,
                               g_touch_finger_id,
                               g_touch_last_x, g_touch_last_y);
        touch_ring_push_locked(false, 0u, 0u, 0, 0);
    } else if (g_touch_ring_count > 0u && g_touch_ring[g_touch_ring_head].listed) {
        touch_ring_push_locked(false, 0u, 0u, 0, 0);
    }
    g_touch_active         = false;
    g_touch_rel_pending    = false;
    g_touch_rel_pending_ns = 0ull;
    g_touch_ui_saw_down    = false;
    g_touch_ui_saw_ns      = 0ull;
    g_last_states16_ns     = 0ull;
}

static void touch_step_locked(bool hw_down, int32_t tx, int32_t ty, uint64_t now_ns) {
    if (!g_touch_active) {
        if (hw_down) {
            g_touch_active         = true;
            g_touch_ui_saw_down    = false;
            g_touch_rel_pending    = false;
            g_touch_rel_pending_ns = 0ull;
            g_touch_finger_id++;
            g_touch_last_x         = tx;
            g_touch_last_y         = ty;
            touch_ring_push_locked(true, 1u /* TouchAttribute::Start */,
                                   g_touch_finger_id, tx, ty);
        } else {
            // Push at most ONE idle sample after a listed sample (or on initial boot);
            // never push duplicate idle samples so lag spikes never evict End from the 16-entry ring.
            if (g_touch_ring_count == 0u || g_touch_ring[g_touch_ring_head].listed) {
                touch_ring_push_locked(false, 0u, 0u, 0, 0);
            }
        }
    } else {
        if (hw_down && !g_touch_rel_pending) {
            g_touch_last_x = tx;
            g_touch_last_y = ty;
            if (g_touch_ui_saw_down) {
                touch_ring_push_locked(true, 0u /* Hold */,
                                       g_touch_finger_id, tx, ty);
            }
        } else {
            if (!g_touch_ui_saw_down) {
                // Quick tap lifted before GetTouchScreenStates<16> observed Start.
                // Hold Start at ring head ONLY while GetTouchScreenStates<16> is recently
                // active (<250 ms) AND for at most 120 ms; otherwise emit End immediately so
                // GetTouchScreenState<1> never stays permanently stuck at count == 1 after
                // SwkbdPage/guiTouchManager closes.
                bool states16_recent = (g_last_states16_ns != 0ull &&
                                        now_ns >= g_last_states16_ns &&
                                        (now_ns - g_last_states16_ns) < TOUCH_STATES16_RECENT_NS);
                if (states16_recent) {
                    if (!g_touch_rel_pending) {
                        g_touch_rel_pending    = true;
                        g_touch_rel_pending_ns = now_ns;
                    }
                    if (now_ns >= g_touch_rel_pending_ns &&
                        (now_ns - g_touch_rel_pending_ns) < TOUCH_REL_PENDING_MAX_NS) {
                        return;
                    }
                }
                g_touch_active         = false;
                g_touch_rel_pending    = false;
                g_touch_rel_pending_ns = 0ull;
                touch_ring_push_locked(true, 2u /* TouchAttribute::End */,
                                       g_touch_finger_id,
                                       g_touch_last_x, g_touch_last_y);
            } else if (!g_touch_rel_pending ||
                       (now_ns >= g_touch_ui_saw_ns &&
                        (now_ns - g_touch_ui_saw_ns) >= 8000000ull)) {
                g_touch_active         = false;
                g_touch_rel_pending    = false;
                g_touch_rel_pending_ns = 0ull;
                touch_ring_push_locked(true, 2u /* TouchAttribute::End */,
                                       g_touch_finger_id,
                                       g_touch_last_x, g_touch_last_y);
            }
        }
    }
}

static void touch_step_from_pad(void) {
    ensure_pad_init();
    bool bot_down = false;
    int32_t bot_x = 0;
    int32_t bot_y = 0;
    acnh_bot_apply_touch(&bot_down, &bot_x, &bot_y);

    wiiu_mutex_lock(g_pad_lock);
    bool hw_down = bot_down ? true : g_pad.touch_down;
    int32_t tx   = bot_down ? bot_x : g_pad.touch_x;
    int32_t ty   = bot_down ? bot_y : g_pad.touch_y;
    touch_step_locked(hw_down, tx, ty, wiiu_time_ns());
    wiiu_mutex_unlock(g_pad_lock);
}

static void write_touch_screen_state(uint64_t out_ga, int max_touches, const TouchRingEntry *e) {
    g_zero(out_ga, (size_t)(0x10 + 0x28 * max_touches));
    g_st64(out_ga + 0x00, (uint64_t)e->sampling);
    if (e->listed) {
        g_st32(out_ga + 0x08, 1u); // count = 1
        uint64_t t0 = out_ga + 0x10;
        g_st64(t0 + 0x00, 16666667ull);
        g_st32(t0 + 0x08, e->attributes);
        g_st32(t0 + 0x0C, e->finger_id);
        g_st32(t0 + 0x10, (uint32_t)e->x);
        g_st32(t0 + 0x14, (uint32_t)e->y);
        g_st32(t0 + 0x18, 24u); // diameter_x
        g_st32(t0 + 0x1C, 24u); // diameter_y
        g_st32(t0 + 0x20, 0u);  // rotation_angle
    }
}

// Pure reader of newest ring entry (struct size 0x38): never mutates touch
// edge/latch state so GetTouchScreenState<1> cannot steal Start/End from
// GetTouchScreenStates<16>.
static void hle_hid_touch_state1(Cpu *c) {
    uint64_t out_ga = c->x[0];
    if (!out_ga) return;
    ensure_pad_init();
    TouchRingEntry newest;
    bool have = false;
    wiiu_mutex_lock(g_pad_lock);
    if (g_touch_ring_count > 0u) {
        newest = g_touch_ring[g_touch_ring_head];
        have = true;
    }
    wiiu_mutex_unlock(g_pad_lock);
    if (!have) {
        g_zero(out_ga, 0x38);
        return;
    }
    write_touch_screen_state(out_ga, 1, &newest);
}

// Horizon 16-entry TouchScreenState<16> reader (element stride 0x290), newest-first.
static void hle_hid_touch_states16(Cpu *c) {
    uint64_t out_ga = c->x[0];
    int32_t count = (int32_t)c->x[1];
    if (count < 1 || !out_ga) {
        c->x[0] = 0;
        return;
    }
    ensure_pad_init();
    wiiu_mutex_lock(g_pad_lock);
    g_last_states16_ns = wiiu_time_ns();
    wiiu_mutex_unlock(g_pad_lock);

    bool polled = poll_if_stale();
    if (!polled) {
        bool need_step = acnh_bot_enabled();
        if (!need_step) {
            wiiu_mutex_lock(g_pad_lock);
            uint64_t now_ns = wiiu_time_ns();
            need_step = (g_touch_ring_count == 0u) ||
                        (g_touch_active && g_touch_rel_pending && g_touch_ui_saw_down &&
                         now_ns >= g_touch_ui_saw_ns &&
                         (now_ns - g_touch_ui_saw_ns) >= 8000000ull);
            wiiu_mutex_unlock(g_pad_lock);
        }
        if (need_step) {
            touch_step_from_pad();
        }
    }

    TouchRingEntry snap[TOUCH_RING_CAP];
    uint32_t n = 0u;
    wiiu_mutex_lock(g_pad_lock);
    uint64_t now_ns = wiiu_time_ns();
    g_last_states16_ns = now_ns;
    if (g_touch_active && !g_touch_ui_saw_down) {
        g_touch_ui_saw_down = true;
        g_touch_ui_saw_ns = now_ns;
    }
    uint32_t avail = g_touch_ring_count;
    uint32_t req = (uint32_t)count;
    n = req < avail ? req : avail;
    if (n > TOUCH_RING_CAP) n = TOUCH_RING_CAP;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t idx = (g_touch_ring_head + TOUCH_RING_CAP - i) % TOUCH_RING_CAP;
        snap[i] = g_touch_ring[idx];
    }
    wiiu_mutex_unlock(g_pad_lock);

    for (uint32_t i = 0u; i < n; i++) {
        write_touch_screen_state(out_ga + (uint64_t)i * 0x290ull, 16, &snap[i]);
    }
    c->x[0] = (uint64_t)n;
}

static void hle_hid_keyboard_state(Cpu *c) {
    if (!c->x[0]) return;
    g_zero(c->x[0], 0x30);
    g_st64(c->x[0], (uint64_t)(++g_other_sampling));
}

static void hle_hid_mouse_states(Cpu *c) {
    int32_t count = (int32_t)c->x[1];
    if (count < 1 || !c->x[0]) {
        c->x[0] = 0;
        return;
    }
    g_zero(c->x[0], 0x28);
    g_st64(c->x[0], (uint64_t)(++g_other_sampling));
    c->x[0] = 1;
}

static void hle_hid_debug_pad_state(Cpu *c) {
    if (!c->x[0]) return;
    g_zero(c->x[0], 0x20);
    g_st64(c->x[0], (uint64_t)(++g_other_sampling));
}

// SixAxisSensorState (0x60 bytes):
//   0x00: delta_time (i64)
//   0x08: sampling_number (i64)
//   0x10: acceleration (float3)
//   0x1C: angular_velocity (float3)
//   0x28: angle (float3)
//   0x34: direction (3x3 float identity matrix)
//   0x58: attributes (u32: bit 0 = IsConnected)
static void hle_hid_sixaxis_handles(Cpu *c) {
    uint64_t out_ga = c->x[0];
    int32_t max_n = (int32_t)c->x[1];
    uint32_t id = c->x[2] ? g_ld32(c->x[2]) : 0;
    int32_t n = max_n >= 1 ? 1 : 0;
    if (out_ga && n > 0) {
        g_st32(out_ga, 1u | ((id & 0xFFu) << 8));
    }
    c->x[0] = (uint64_t)(uint32_t)n;
}

static void hle_hid_sixaxis_start_stop(Cpu *c) { (void)c; }

static void hle_hid_sixaxis_states(Cpu *c) {
    uint64_t out_ga = c->x[0];
    int32_t count = (int32_t)c->x[1];
    if (!out_ga || count < 1) {
        c->x[0] = 0;
        return;
    }
    poll_if_stale();
    g_zero(out_ga, 0x60);
    wiiu_mutex_lock(g_pad_lock);
    float ax = g_pad.accel_x, ay = g_pad.accel_y, az = g_pad.accel_z;
    float gx = g_pad.gyro_x,  gy = g_pad.gyro_y,  gz = g_pad.gyro_z;
    float nx = g_pad.angle_x, ny = g_pad.angle_y, nz = g_pad.angle_z;
    wiiu_mutex_unlock(g_pad_lock);

    g_st64(out_ga + 0x00, 16666667ull);
    g_st64(out_ga + 0x08, (uint64_t)(++g_sixaxis_sampling));
    g_stf32(out_ga + 0x10, ax); g_stf32(out_ga + 0x14, ay); g_stf32(out_ga + 0x18, az);
    g_stf32(out_ga + 0x1C, gx); g_stf32(out_ga + 0x20, gy); g_stf32(out_ga + 0x24, gz);
    g_stf32(out_ga + 0x28, nx); g_stf32(out_ga + 0x2C, ny); g_stf32(out_ga + 0x30, nz);
    // Identity 3x3 orientation basis
    g_stf32(out_ga + 0x34, 1.0f);
    g_stf32(out_ga + 0x44, 1.0f);
    g_stf32(out_ga + 0x54, 1.0f);
    g_st32(out_ga + 0x58, 1u); // IsConnected
    c->x[0] = 1;
}

static void hle_hid_init_vibration(Cpu *c) { (void)c; }

static void hle_hid_vibration_handles(Cpu *c) {
    uint64_t out_ga = c->x[0];
    int32_t max_n = (int32_t)c->x[1];
    uint32_t id = c->x[2] ? g_ld32(c->x[2]) : 0;
    uint32_t dev_type = (id == NPAD_ID_HANDHELD) ? 4u : 3u;
    int32_t n = max_n < 2 ? max_n : 2;
    if (n < 0) n = 0;
    for (int32_t i = 0; out_ga && i < n; i++) {
        g_st32(out_ga + (uint64_t)i * 4u, dev_type | ((id & 0xFFu) << 8) | ((uint32_t)i << 16));
    }
    c->x[0] = (uint64_t)(uint32_t)n;
}

static void hle_hid_vibration_info(Cpu *c) {
    uint64_t info_ga = c->x[0];
    uint32_t h = c->x[1] ? g_ld32(c->x[1]) : 0;
    int side = wiiu_rumble_side(h);
    if (info_ga) {
        g_st32(info_ga + 0, 1u); // LinearResonantActuator
        g_st32(info_ga + 4, side < 0 ? 0u : (uint32_t)(side + 1));
    }
}

static void hle_hid_send_vibration_value(Cpu *c) {
    uint32_t h = c->x[0] ? g_ld32(c->x[0]) : 0;
    uint64_t val_ga = c->x[1];
    if (!val_ga) return;
    WiiuRumbleValue v;
    v.low_amp  = g_ldf32(val_ga + 0);
    v.low_hz   = g_ldf32(val_ga + 4);
    v.high_amp = g_ldf32(val_ga + 8);
    v.high_hz  = g_ldf32(val_ga + 12);
    wiiu_rumble_send(h, &v);
}

static void hle_hid_show_controller_support(Cpu *c) {
    // nn::hid::ShowControllerSupport(ControllerSupportResultInfo *out, const ControllerSupportArg &arg)
    uint64_t out_ga = c->x[0];
    if (out_ga >= GUEST_LO && out_ga + 8 <= GUEST_HI) {
        g_st8(out_ga + 0, 1u);             // player_count = 1
        g_st32(out_ga + 4, NPAD_ID_HANDHELD); // selected_id = Handheld (0x20)
    }
    c->x[0] = 0u; // ResultSuccess
}

void hle_input_register(void) {
    ensure_pad_init();
    hle_register("_ZN2nn3hid21ShowControllerSupportEPNS0_27ControllerSupportResultInfoERKNS0_20ControllerSupportArgE", hle_hid_show_controller_support);
    hle_register("_ZN2nn3hid14InitializeNpadEv",        hle_hid_init_npad);
    hle_register("_ZN2nn3hid21InitializeTouchScreenEv", hle_hid_init_touch);
    hle_register("_ZN2nn3hid15GetNpadStyleSetERKj",     hle_hid_style_set);
    hle_register("_ZN2nn3hid20GetNpadJoyAssignmentERKj", hle_hid_joy_assignment);
    hle_register("_ZN2nn3hid22GetNpadControllerColorEPNS0_19NpadControllerColorES2_RKj", hle_hid_controller_color);
    hle_register("_ZN2nn3hid27BindNpadStyleSetUpdateEventERKjPNS_2os15SystemEventTypeENS3_14EventClearModeE", hle_hid_bind_style_event);

    hle_register("_ZN2nn3hid12GetNpadStateEPNS0_16NpadFullKeyStateERKj",  hle_hid_get_npad_state);
    hle_register("_ZN2nn3hid12GetNpadStateEPNS0_16NpadJoyDualStateERKj",  hle_hid_get_npad_state);
    hle_register("_ZN2nn3hid12GetNpadStateEPNS0_16NpadJoyLeftStateERKj",  hle_hid_get_npad_state);
    hle_register("_ZN2nn3hid12GetNpadStateEPNS0_17NpadHandheldStateERKj", hle_hid_get_npad_state);
    hle_register("_ZN2nn3hid12GetNpadStateEPNS0_17NpadJoyRightStateERKj", hle_hid_get_npad_state);

    hle_register("_ZN2nn3hid13GetNpadStatesEPNS0_16NpadFullKeyStateEiRKj",  hle_hid_get_npad_states);
    hle_register("_ZN2nn3hid13GetNpadStatesEPNS0_16NpadJoyDualStateEiRKj",  hle_hid_get_npad_states);
    hle_register("_ZN2nn3hid13GetNpadStatesEPNS0_16NpadJoyLeftStateEiRKj",  hle_hid_get_npad_states);
    hle_register("_ZN2nn3hid13GetNpadStatesEPNS0_17NpadHandheldStateEiRKj", hle_hid_get_npad_states);
    hle_register("_ZN2nn3hid13GetNpadStatesEPNS0_17NpadJoyRightStateEiRKj", hle_hid_get_npad_states);

    hle_register("_ZN2nn3hid19GetTouchScreenStateILm1EEEvPNS0_16TouchScreenStateIXT_EEE",   hle_hid_touch_state1);
    hle_register("_ZN2nn3hid20GetTouchScreenStatesILm16EEEiPNS0_16TouchScreenStateIXT_EEEi", hle_hid_touch_states16);
    hle_register("_ZN2nn3hid16GetKeyboardStateEPNS0_13KeyboardStateE",                     hle_hid_keyboard_state);
    hle_register("_ZN2nn3hid14GetMouseStatesEPNS0_10MouseStateEi",                         hle_hid_mouse_states);
    hle_register("_ZN2nn3hid16GetDebugPadStateEPNS0_13DebugPadStateE",                     hle_hid_debug_pad_state);

    hle_register("_ZN2nn3hid23GetSixAxisSensorHandlesEPNS0_19SixAxisSensorHandleEiRKjNS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE", hle_hid_sixaxis_handles);
    hle_register("_ZN2nn3hid18StartSixAxisSensorERKNS0_19SixAxisSensorHandleE",            hle_hid_sixaxis_start_stop);
    hle_register("_ZN2nn3hid17StopSixAxisSensorERKNS0_19SixAxisSensorHandleE",             hle_hid_sixaxis_start_stop);
    hle_register("_ZN2nn3hid22GetSixAxisSensorStatesEPNS0_18SixAxisSensorStateEiRKNS0_19SixAxisSensorHandleE", hle_hid_sixaxis_states);

    hle_register("_ZN2nn3hid25InitializeVibrationDeviceERKNS0_21VibrationDeviceHandleE",   hle_hid_init_vibration);
    hle_register("_ZN2nn3hid25GetVibrationDeviceHandlesEPNS0_21VibrationDeviceHandleEiRKjNS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE", hle_hid_vibration_handles);
    hle_register("_ZN2nn3hid22GetVibrationDeviceInfoEPNS0_19VibrationDeviceInfoERKNS0_21VibrationDeviceHandleE", hle_hid_vibration_info);
    hle_register("_ZN2nn3hid18SendVibrationValueERKNS0_21VibrationDeviceHandleERKNS0_14VibrationValueE", hle_hid_send_vibration_value);
}
