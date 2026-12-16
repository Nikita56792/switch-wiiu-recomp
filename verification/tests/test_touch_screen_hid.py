#!/usr/bin/env python3
"""Host unit tests for Wii U TouchScreen HID ring buffer & TouchAttribute::End.

Compiles the real production runtime/hle/input_wiiu.c with -D__WIIU__ against
lightweight mock WUT headers (vpad/input.h, padscore/kpad.h, padscore/wpad.h)
and exercises:
  1. Normal tap (Start -> Hold -> End) + simulated guiTouchManager::updateInput
     onDecide verification (both direct End and idle-after-End cases)
  2. Quick tap (< 1 UI frame: down + up before GetTouchScreenStates<16> polls)
     + same-frame latch protection + rapid double-tap separation
  3. Edge-stealing immunity: repeated GetTouchScreenState<1> calls never
     consume Start/End or mutate sampling/latch state; exact 0x38 / 0x290 layouts
  4. Idle ring preservation: 100 idle polls after End never evict End from the
     16-entry ring buffer (at most 1 idle entry pushed)
  5. vpad.tpFiltered1 selection + transient invalid ADC sample mid-tap/lift-off
     holds last_x/last_y without releasing or jumping + coordinate clamping
  6. acnh_bot_apply_touch compatibility & lock-ordering assertion (zero locks
     held when calling acnh_bot_apply_touch)
  7. 16-entry ring wraparound & newest-first strictly monotonic sampling order
  8. Photo 3 (F2): SwkbdPage closes (no more GetTouchScreenStates<16>) -> stylus
     tap within 50 ms releases cleanly via bounded 120 ms timeout -> count == 0
  9. Gameplay tap (>250 ms since last GetTouchScreenStates<16>) -> immediate End
     on lift & count == 0 on next poll with zero hang
 10. H2 #4: wiiu_input_release_foreground() clears held GamePad/Pro buttons,
     sticks, active touch, and pending-release touch cleanly across HOME Menu
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_C = ROOT / "runtime" / "hle" / "input_wiiu.c"
INC_DIR = ROOT / "runtime" / "include"

MOCK_VPAD_H = r"""#pragma once
#include <stdint.h>

typedef int BOOL;
#ifndef TRUE
#define TRUE 1
#endif
#ifndef FALSE
#define FALSE 0
#endif

typedef enum VPADChan { VPAD_CHAN_0 = 0 } VPADChan;

typedef enum VPADButtons {
    VPAD_BUTTON_A       = 0x8000,
    VPAD_BUTTON_B       = 0x4000,
    VPAD_BUTTON_X       = 0x2000,
    VPAD_BUTTON_Y       = 0x1000,
    VPAD_BUTTON_LEFT    = 0x0800,
    VPAD_BUTTON_RIGHT   = 0x0400,
    VPAD_BUTTON_UP      = 0x0200,
    VPAD_BUTTON_DOWN    = 0x0100,
    VPAD_BUTTON_ZL      = 0x0080,
    VPAD_BUTTON_ZR      = 0x0040,
    VPAD_BUTTON_L       = 0x0020,
    VPAD_BUTTON_R       = 0x0010,
    VPAD_BUTTON_PLUS    = 0x0008,
    VPAD_BUTTON_MINUS   = 0x0004,
    VPAD_BUTTON_STICK_R = 0x00020000,
    VPAD_BUTTON_STICK_L = 0x00040000,
} VPADButtons;

typedef enum VPADTouchPadValidity {
    VPAD_VALID     = 0x0,
    VPAD_INVALID_X = 0x1,
    VPAD_INVALID_Y = 0x2,
} VPADTouchPadValidity;

typedef enum VPADTouchPadResolution {
    VPAD_TP_1920X1080 = 0,
    VPAD_TP_1280X720  = 1,
    VPAD_TP_854X480   = 2,
} VPADTouchPadResolution;

typedef enum VPADReadError {
    VPAD_READ_SUCCESS            = 0,
    VPAD_READ_NO_SAMPLES         = -1,
    VPAD_READ_INVALID_CONTROLLER = -2,
    VPAD_READ_BUSY               = -4,
} VPADReadError;

typedef struct VPADVec2D { float x, y; } VPADVec2D;
typedef struct VPADVec3D { float x, y, z; } VPADVec3D;
typedef struct VPADAccStatus { VPADVec3D acc; } VPADAccStatus;
typedef struct VPADTouchData {
    uint16_t x;
    uint16_t y;
    uint16_t touched;
    uint16_t validity;
} VPADTouchData;

typedef struct VPADStatus {
    uint32_t      hold;
    VPADVec2D     leftStick;
    VPADVec2D     rightStick;
    VPADAccStatus accelorometer;
    VPADVec3D     gyro;
    VPADVec3D     angle;
    VPADTouchData tpNormal;
    VPADTouchData tpFiltered1;
    VPADTouchData tpFiltered2;
} VPADStatus;

void    VPADInit(void);
int32_t VPADRead(VPADChan chan, VPADStatus *buffers, uint32_t count, VPADReadError *outError);
void    VPADGetTPCalibratedPointEx(VPADChan chan, VPADTouchPadResolution res,
                                   VPADTouchData *cal, const VPADTouchData *uncal);
int32_t VPADControlMotor(VPADChan chan, uint8_t *pattern, uint8_t length);
void    VPADStopMotor(VPADChan chan);
"""

MOCK_WPAD_H = r"""#pragma once
#include <stdint.h>
typedef int WPADChan;
enum {
    WPAD_EXT_PRO_CONTROLLER = 0x1f,
    WPAD_EXT_CLASSIC        = 0x02,
    WPAD_EXT_MPLUS_CLASSIC  = 0x07,
    WPAD_PRO_BUTTON_A       = 0x0010,
    WPAD_PRO_BUTTON_B       = 0x0040,
    WPAD_PRO_BUTTON_X       = 0x0008,
    WPAD_PRO_BUTTON_Y       = 0x0020,
    WPAD_PRO_BUTTON_STICK_L = 0x00020000,
    WPAD_PRO_BUTTON_STICK_R = 0x00010000,
    WPAD_PRO_BUTTON_L       = 0x2000,
    WPAD_PRO_BUTTON_R       = 0x0200,
    WPAD_PRO_BUTTON_ZL      = 0x0080,
    WPAD_PRO_BUTTON_ZR      = 0x0004,
    WPAD_PRO_BUTTON_PLUS    = 0x0400,
    WPAD_PRO_BUTTON_MINUS   = 0x1000,
    WPAD_PRO_BUTTON_LEFT    = 0x0002,
    WPAD_PRO_BUTTON_UP      = 0x0100,
    WPAD_PRO_BUTTON_RIGHT   = 0x8000,
    WPAD_PRO_BUTTON_DOWN    = 0x4000,
    WPAD_CLASSIC_BUTTON_A     = 0x0010,
    WPAD_CLASSIC_BUTTON_B     = 0x0040,
    WPAD_CLASSIC_BUTTON_X     = 0x0008,
    WPAD_CLASSIC_BUTTON_Y     = 0x0020,
    WPAD_CLASSIC_BUTTON_L     = 0x2000,
    WPAD_CLASSIC_BUTTON_R     = 0x0200,
    WPAD_CLASSIC_BUTTON_ZL    = 0x0080,
    WPAD_CLASSIC_BUTTON_ZR    = 0x0004,
    WPAD_CLASSIC_BUTTON_PLUS  = 0x0400,
    WPAD_CLASSIC_BUTTON_MINUS = 0x1000,
    WPAD_CLASSIC_BUTTON_LEFT  = 0x0002,
    WPAD_CLASSIC_BUTTON_UP    = 0x0001,
    WPAD_CLASSIC_BUTTON_RIGHT = 0x8000,
    WPAD_CLASSIC_BUTTON_DOWN  = 0x4000,
};
void WPADEnableURCC(int enable);
void WPADControlMotor(WPADChan chan, int enabled);
int  WPADIsMotorEnabled(void);
"""

MOCK_KPAD_H = r"""#pragma once
#include <stdint.h>
#include <padscore/wpad.h>
typedef int KPADChan;
typedef enum KPADError {
    KPAD_ERROR_OK         = 0,
    KPAD_ERROR_NO_SAMPLES = -1,
    KPAD_ERROR_BUSY       = -2,
} KPADError;
typedef struct KPADVec2D { float x, y; } KPADVec2D;
typedef struct KPADStatus {
    uint8_t extensionType;
    struct { uint32_t hold; KPADVec2D leftStick, rightStick; } pro;
    struct { uint32_t hold; KPADVec2D leftStick, rightStick; } classic;
} KPADStatus;
void     KPADInit(void);
uint32_t KPADReadEx(KPADChan chan, KPADStatus *data, uint32_t size, KPADError *error);
"""

HARNESS_C = r"""
#include <assert.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vpad/input.h>
#include <padscore/kpad.h>
#include <padscore/wpad.h>

#include "acnh_bot.h"
#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"

// ---- Guest memory arena (compact 32-bit guest VA -> host buffer) ----
static uint8_t  g_arena_mem[128 * 1024];
uint8_t        *g_guest_arena      = g_arena_mem;
size_t          g_guest_arena_size = sizeof(g_arena_mem);
uint8_t        *g_guest_base       = NULL;

#define TEST_GA_STATE1    (GUEST_LO + 0x1000ull)
#define TEST_GA_STATES16  (GUEST_LO + 0x2000ull)
#define TEST_GA_NPAD_OUT  (GUEST_LO + 0x6000ull)
#define TEST_GA_NPAD_ID   (GUEST_LO + 0x6100ull)

// ---- Runtime / platform mocks with lock-depth tracking ----
struct WiiuMutex {
    int id;
    int locked;
};

static struct WiiuMutex g_mutexes[16];
static int              g_mutex_next = 0;
static int              g_held_lock_depth = 0;
static uint64_t         g_mock_time_ns = 1000000000ull; // Start at 1.0 s
static bool             g_mock_in_foreground = true;

WiiuMutex *wiiu_mutex_create(void) {
    assert(g_mutex_next < 16);
    struct WiiuMutex *m = &g_mutexes[g_mutex_next];
    m->id = g_mutex_next++;
    m->locked = 0;
    return m;
}
void wiiu_mutex_lock(WiiuMutex *m) {
    assert(m != NULL);
    assert(m->locked == 0); // Detect recursive deadlock
    m->locked = 1;
    g_held_lock_depth++;
}
bool wiiu_mutex_trylock(WiiuMutex *m) {
    assert(m != NULL);
    if (m->locked != 0) return false;
    m->locked = 1;
    g_held_lock_depth++;
    return true;
}
void wiiu_mutex_unlock(WiiuMutex *m) {
    assert(m != NULL);
    assert(m->locked == 1);
    m->locked = 0;
    g_held_lock_depth--;
}
uint64_t wiiu_time_ns(void) {
    return g_mock_time_ns;
}
void wiiu_sleep_ns(uint64_t ns) {
    g_mock_time_ns += ns;
}
void wiiu_log(const char *fmt, ...) {
    (void)fmt;
}
bool wiiu_platform_in_foreground(void) {
    return g_mock_in_foreground;
}
bool wiiu_platform_proc_running(void) {
    return true;
}

// ---- HLE registry mock capturing touch + npad handlers ----
static HostFn g_fn_touch_state1   = NULL;
static HostFn g_fn_touch_states16 = NULL;
static HostFn g_fn_npad_handheld  = NULL;

uint64_t hle_register(const char *name, HostFn fn) {
    if (strcmp(name, "_ZN2nn3hid19GetTouchScreenStateILm1EEEvPNS0_16TouchScreenStateIXT_EEE") == 0) {
        g_fn_touch_state1 = fn;
    } else if (strcmp(name, "_ZN2nn3hid20GetTouchScreenStatesILm16EEEiPNS0_16TouchScreenStateIXT_EEEi") == 0) {
        g_fn_touch_states16 = fn;
    } else if (strcmp(name, "_ZN2nn3hid12GetNpadStateEPNS0_17NpadHandheldStateERKj") == 0) {
        g_fn_npad_handheld = fn;
    }
    return 0;
}
uint32_t hle_event_create(bool initially_signaled) { (void)initially_signaled; return 1u; }
uint64_t guest_sym(const char *name) { (void)name; return 0; }
void     guest_call(Cpu *c, uint64_t addr) { (void)c; (void)addr; }

// ---- Bot mock (verifies lock ordering on every acnh_bot_apply_touch call!) ----
static bool    g_mock_bot_enabled    = false;
static bool    g_mock_bot_touch_down = false;
static int32_t g_mock_bot_touch_x    = 0;
static int32_t g_mock_bot_touch_y    = 0;
static int     g_bot_apply_calls     = 0;

void acnh_bot_init(void) {}
bool acnh_bot_enabled(void) { return g_mock_bot_enabled; }
void acnh_bot_apply_npad(uint64_t *b, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    (void)b; (void)lx; (void)ly; (void)rx; (void)ry;
}
void acnh_bot_apply_touch(bool *down, int32_t *x, int32_t *y) {
    // CRITICAL LOCK ORDERING INVARIANT: never hold g_pad_lock or g_poll_lock here!
    assert(g_held_lock_depth == 0);
    g_bot_apply_calls++;
    if (g_mock_bot_enabled && g_mock_bot_touch_down) {
        if (down) *down = true;
        if (x) *x = g_mock_bot_touch_x;
        if (y) *y = g_mock_bot_touch_y;
    }
}

// ---- Mock WUT VPAD / KPAD / WPAD ----
static VPADStatus    g_mock_vpad;
static VPADReadError g_mock_vpad_err = VPAD_READ_SUCCESS;
static int32_t       g_mock_vpad_cnt = 1;
static int           g_cal_calls     = 0;
static bool          g_mock_kpad_active = false;
static KPADStatus    g_mock_kpad;
static KPADError     g_mock_kpad_err = KPAD_ERROR_NO_SAMPLES;

void VPADInit(void) {}
void KPADInit(void) {}
void WPADEnableURCC(int enable) { (void)enable; }
void WPADControlMotor(WPADChan chan, int enabled) { (void)chan; (void)enabled; }
int  WPADIsMotorEnabled(void) { return 1; }
int32_t VPADControlMotor(VPADChan chan, uint8_t *p, uint8_t l) { (void)chan; (void)p; (void)l; return 0; }
void VPADStopMotor(VPADChan chan) { (void)chan; }

int32_t VPADRead(VPADChan chan, VPADStatus *buffers, uint32_t count, VPADReadError *outError) {
    (void)chan;
    if (outError) *outError = g_mock_vpad_err;
    if (g_mock_vpad_err != VPAD_READ_SUCCESS || g_mock_vpad_cnt <= 0 || count == 0) {
        return 0;
    }
    buffers[0] = g_mock_vpad;
    return 1;
}

void VPADGetTPCalibratedPointEx(VPADChan chan, VPADTouchPadResolution res,
                                VPADTouchData *cal, const VPADTouchData *uncal) {
    (void)chan;
    assert(res == VPAD_TP_1280X720);
    g_cal_calls++;
    cal->x        = uncal->x;
    cal->y        = uncal->y;
    cal->touched  = uncal->touched;
    cal->validity = uncal->validity;
}

uint32_t KPADReadEx(KPADChan chan, KPADStatus *data, uint32_t size, KPADError *error) {
    if (g_mock_kpad_active && chan == 0 && size > 0) {
        if (error) *error = g_mock_kpad_err;
        if (g_mock_kpad_err == KPAD_ERROR_OK) {
            data[0] = g_mock_kpad;
            return 1;
        }
        return 0;
    }
    if (error) *error = KPAD_ERROR_NO_SAMPLES;
    return 0;
}

typedef struct DecodedNpadState {
    uint64_t sampling;
    uint64_t buttons;
    int32_t  lx, ly, rx, ry;
    uint32_t attrs;
} DecodedNpadState;

static DecodedNpadState call_npad_handheld(void) {
    g_st32(TEST_GA_NPAD_ID, 0x20u); // NPAD_ID_HANDHELD
    Cpu cpu;
    memset(&cpu, 0, sizeof(cpu));
    cpu.x[0] = TEST_GA_NPAD_OUT;
    cpu.x[1] = TEST_GA_NPAD_ID;
    g_fn_npad_handheld(&cpu);
    DecodedNpadState d;
    d.sampling = g_ld64(TEST_GA_NPAD_OUT + 0x00);
    d.buttons  = g_ld64(TEST_GA_NPAD_OUT + 0x08);
    d.lx       = (int32_t)g_ld32(TEST_GA_NPAD_OUT + 0x10);
    d.ly       = (int32_t)g_ld32(TEST_GA_NPAD_OUT + 0x14);
    d.rx       = (int32_t)g_ld32(TEST_GA_NPAD_OUT + 0x18);
    d.ry       = (int32_t)g_ld32(TEST_GA_NPAD_OUT + 0x1C);
    d.attrs    = g_ld32(TEST_GA_NPAD_OUT + 0x20);
    return d;
}

// ---- Helpers to drive mock VPAD and decode guest TouchScreenState<N> ----
static void set_vpad_touch(bool touched, uint16_t validity, uint16_t x, uint16_t y) {
    memset(&g_mock_vpad, 0, sizeof(g_mock_vpad));
    // Intentionally poison tpNormal with opposite/bogus values so any read of
    // tpNormal instead of tpFiltered1 immediately fails the assertions!
    g_mock_vpad.tpNormal.touched  = touched ? 0u : 1u;
    g_mock_vpad.tpNormal.validity = VPAD_VALID;
    g_mock_vpad.tpNormal.x        = 99u;
    g_mock_vpad.tpNormal.y        = 88u;

    g_mock_vpad.tpFiltered1.touched  = touched ? 1u : 0u;
    g_mock_vpad.tpFiltered1.validity = validity;
    g_mock_vpad.tpFiltered1.x        = x;
    g_mock_vpad.tpFiltered1.y        = y;
    g_mock_vpad_err = VPAD_READ_SUCCESS;
    g_mock_vpad_cnt = 1;
}

typedef struct DecodedTouchState {
    int64_t  sampling;
    int32_t  count;
    int32_t  reserved0;
    int64_t  delta_time;
    uint32_t attributes;
    uint32_t finger_id;
    int32_t  x;
    int32_t  y;
    int32_t  diam_x;
    int32_t  diam_y;
    int32_t  rot;
    int32_t  reserved1;
} DecodedTouchState;

static DecodedTouchState decode_state_at(uint64_t ga) {
    DecodedTouchState d;
    d.sampling   = (int64_t)g_ld64(ga + 0x00);
    d.count      = (int32_t)g_ld32(ga + 0x08);
    d.reserved0  = (int32_t)g_ld32(ga + 0x0C);
    d.delta_time = (int64_t)g_ld64(ga + 0x10);
    d.attributes = g_ld32(ga + 0x18);
    d.finger_id  = g_ld32(ga + 0x1C);
    d.x          = (int32_t)g_ld32(ga + 0x20);
    d.y          = (int32_t)g_ld32(ga + 0x24);
    d.diam_x     = (int32_t)g_ld32(ga + 0x28);
    d.diam_y     = (int32_t)g_ld32(ga + 0x2C);
    d.rot        = (int32_t)g_ld32(ga + 0x30);
    d.reserved1  = (int32_t)g_ld32(ga + 0x34);
    return d;
}

static DecodedTouchState call_state1(void) {
    // Poison guard bytes right after 0x38 to verify exact struct size
    memset(g_ptr(TEST_GA_STATE1), 0xA5, 0x60);
    Cpu cpu;
    memset(&cpu, 0, sizeof(cpu));
    cpu.x[0] = TEST_GA_STATE1;
    g_fn_touch_state1(&cpu);
    // Guard bytes [0x38..0x5F] must remain untouched
    const uint8_t *raw = (const uint8_t *)g_cptr(TEST_GA_STATE1);
    for (size_t i = 0x38; i < 0x60; i++) {
        assert(raw[i] == 0xA5);
    }
    return decode_state_at(TEST_GA_STATE1);
}

static int call_states16(DecodedTouchState *out, int req_count) {
    size_t guard_off = (req_count > 0 ? (size_t)(req_count > 16 ? 16 : req_count) : 1u) * 0x290u;
    memset(g_ptr(TEST_GA_STATES16), 0x5A, guard_off + 0x40u);
    Cpu cpu;
    memset(&cpu, 0, sizeof(cpu));
    cpu.x[0] = TEST_GA_STATES16;
    cpu.x[1] = (uint64_t)(int64_t)req_count;
    g_fn_touch_states16(&cpu);
    int n = (int)(int64_t)cpu.x[0];
    assert(n >= 0 && n <= 16);
    if (req_count > 0) {
        assert(n <= req_count);
    } else {
        assert(n == 0);
    }
    // Guard bytes after written region must stay untouched
    const uint8_t *raw = (const uint8_t *)g_cptr(TEST_GA_STATES16);
    for (size_t i = (size_t)n * 0x290u; i < guard_off + 0x40u; i++) {
        assert(raw[i] == 0x5A);
    }
    for (int i = 0; i < n; i++) {
        uint64_t elem_ga = TEST_GA_STATES16 + (uint64_t)i * 0x290ull;
        out[i] = decode_state_at(elem_ga);
        // Verify trailing TouchState[1..15] bytes are zeroed
        const uint8_t *eraw = (const uint8_t *)g_cptr(elem_ga);
        for (size_t b = 0x38; b < 0x290; b++) {
            assert(eraw[b] == 0);
        }
    }
    return n;
}

// ---- Exact model of ACNH 1.0.0 main+0x14b8f60 guiTouchManager::updateInput ----
typedef struct SimGuiTouchMgr {
    int64_t  prev_sampling;
    bool     slot_active;
    uint32_t slot_finger_id;
    int32_t  slot_x;
    int32_t  slot_y;
    int      on_down_count;
    int      on_decide_count;
    int      on_cancel_count;
    int32_t  decided_x;
    int32_t  decided_y;
} SimGuiTouchMgr;

static void gui_touch_update(SimGuiTouchMgr *m, const DecodedTouchState *states, int ret) {
    assert(ret >= 1);
    const DecodedTouchState *cur = &states[0];
    bool cur_active = (cur->count > 0) && ((cur->attributes & 2u) == 0u);

    if (!m->slot_active) {
        if (cur_active) {
            m->slot_active    = true;
            m->slot_finger_id = cur->finger_id;
            m->slot_x         = cur->x;
            m->slot_y         = cur->y;
            m->on_down_count++;
        }
    } else {
        if (cur_active && cur->finger_id == m->slot_finger_id) {
            m->slot_x = cur->x;
            m->slot_y = cur->y;
        } else {
            // Lift-off: guiTouchManager sets is_cancelled = 1 by default and ONLY
            // clears it to 0 (firing onDecide) if it finds a state with
            // sampling > prev_sampling AND finger_id == slot->finger_id AND (attrs & 2) != 0!
            bool is_cancelled = true;
            int32_t end_x = m->slot_x;
            int32_t end_y = m->slot_y;
            for (int i = 0; i < ret; i++) {
                if (states[i].sampling <= m->prev_sampling) continue;
                if (states[i].count > 0 &&
                    states[i].finger_id == m->slot_finger_id &&
                    (states[i].attributes & 2u) != 0u) {
                    is_cancelled = false;
                    end_x = states[i].x;
                    end_y = states[i].y;
                    break;
                }
            }
            m->slot_active = false;
            if (!is_cancelled) {
                m->on_decide_count++;
                m->decided_x = end_x;
                m->decided_y = end_y;
            } else {
                m->on_cancel_count++;
            }
            // If a brand new finger already started in cur, latch it
            if (cur_active) {
                m->slot_active    = true;
                m->slot_finger_id = cur->finger_id;
                m->slot_x         = cur->x;
                m->slot_y         = cur->y;
                m->on_down_count++;
            }
        }
    }
    m->prev_sampling = cur->sampling;
}

int main(void) {
    g_guest_base = g_arena_mem - GUEST_LO;
    hle_input_register();
    assert(g_fn_touch_state1 != NULL);
    assert(g_fn_touch_states16 != NULL);
    assert(g_fn_npad_handheld != NULL);

    DecodedTouchState st[16];
    SimGuiTouchMgr gui;
    memset(&gui, 0, sizeof(gui));

    // Boundary checks on invalid args
    assert(call_states16(st, 0) == 0);
    assert(call_states16(st, -5) == 0);
    {
        Cpu cpu;
        memset(&cpu, 0, sizeof(cpu));
        cpu.x[0] = 0;
        cpu.x[1] = 16;
        g_fn_touch_states16(&cpu);
        assert(cpu.x[0] == 0);
    }

    // Initial pure read before any poll returns zeroed 0x38 state without mutating ring
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.sampling == 0 && s1.count == 0);
    }

    // ── Test 1: Normal tap (Frame 1 Start -> Frame 2 Hold -> Frame 3 Lift End) ──
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    int n = call_states16(st, 16);
    assert(n == 1 && st[0].count == 0 && st[0].sampling == 1);
    gui_touch_update(&gui, st, n);

    // Touch down at (640, 360) via tpFiltered1 (tpNormal has bogus 99, 88!)
    set_vpad_touch(true, VPAD_VALID, 640, 360);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();

    // Frame 1: Start (attr=1)
    n = call_states16(st, 16);
    assert(n == 2);
    assert(st[0].count == 1);
    assert(st[0].attributes == 1u); // TouchAttribute::Start
    assert(st[0].finger_id == 1u);
    assert(st[0].x == 640 && st[0].y == 360);
    assert(st[0].delta_time == 16666667ll);
    assert(st[0].diam_x == 24 && st[0].diam_y == 24 && st[0].rot == 0);
    assert(st[0].reserved0 == 0 && st[0].reserved1 == 0);
    assert(st[0].sampling > st[1].sampling);
    gui_touch_update(&gui, st, n);
    assert(gui.slot_active && gui.on_down_count == 1);

    // Frame 2: Hold (attr=0) with slight move to (645, 362)
    set_vpad_touch(true, VPAD_VALID, 645, 362);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    int64_t prev_s = gui.prev_sampling;
    n = call_states16(st, 16);
    assert(n == 3);
    assert(st[0].count == 1);
    assert(st[0].attributes == 0u); // Hold
    assert(st[0].finger_id == 1u);
    assert(st[0].x == 645 && st[0].y == 362);
    assert(st[0].sampling > prev_s);
    gui_touch_update(&gui, st, n);
    assert(gui.slot_active && gui.on_decide_count == 0);

    // Frame 3: Lift off -> End (attr=2) with exact finger_id and last_x/last_y (645, 362)
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    prev_s = gui.prev_sampling;
    n = call_states16(st, 16);
    assert(n == 4);
    assert(st[0].count == 1);
    assert(st[0].attributes == 2u); // TouchAttribute::End
    assert(st[0].finger_id == 1u);
    assert(st[0].x == 645 && st[0].y == 362);
    assert(st[0].sampling > prev_s);
    gui_touch_update(&gui, st, n);
    assert(!gui.slot_active && gui.on_decide_count == 1 && gui.on_cancel_count == 0);
    assert(gui.decided_x == 645 && gui.decided_y == 362);
    puts("PASS 1: Normal tap Start -> Hold -> End fires onDecide with exact coords");

    // ── Test 2: Quick tap (< 1 UI frame: down + up before UI polls!) ──
    set_vpad_touch(true, VPAD_VALID, 300, 420);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll(); // Start pushed, ui_saw_down = false

    // Finger lifts BEFORE GetTouchScreenStates<16> ever runs!
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll(); // rel_pending = true; Start stays latched at ring head!
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll(); // Still latched!

    // UI Frame 1 polls: MUST see Start (attr=1) at (300, 420)
    n = call_states16(st, 16);
    assert(st[0].count == 1);
    assert(st[0].attributes == 1u); // Start
    assert(st[0].finger_id == 2u);
    assert(st[0].x == 300 && st[0].y == 420);
    int64_t quick_start_s = st[0].sampling;
    gui_touch_update(&gui, st, n);
    assert(gui.slot_active && gui.on_down_count == 2);

    // Same-frame poll 2 ms later (< 8 ms): End must NOT fire yet!
    g_mock_time_ns += 2000000ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 1u && st[0].sampling == quick_start_s);

    // Boundary check: poll at +6 ms (< 8 ms) updates g_last_poll_ns, then UI Frame 2
    // arrives at +9 ms (only 3 ms since last poll < 4 ms stale threshold, >= 8 ms since ui_saw_ns!)
    g_mock_time_ns += 4000000ull; // total 6 ms since ui_saw_ns
    wiiu_input_poll();
    g_mock_time_ns += 3000000ull; // total 9 ms since ui_saw_ns, 3 ms since last poll
    n = call_states16(st, 16);
    assert(st[0].count == 1);
    assert(st[0].attributes == 2u); // TouchAttribute::End!
    assert(st[0].finger_id == 2u);
    assert(st[0].x == 300 && st[0].y == 420);
    assert(st[0].sampling > quick_start_s);
    gui_touch_update(&gui, st, n);
    assert(!gui.slot_active && gui.on_decide_count == 2 && gui.on_cancel_count == 0);
    assert(gui.decided_x == 300 && gui.decided_y == 420);

    // Rapid double-tap separation: tap A down+up, then tap B down before tap A's End emits
    set_vpad_touch(true, VPAD_VALID, 100, 200);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll(); // rel_pending = true for tap A (finger 3)
    set_vpad_touch(true, VPAD_VALID, 900, 500);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll(); // Must NOT merge tap B into tap A!
    n = call_states16(st, 16);
    assert(st[0].attributes == 1u && st[0].finger_id == 3u && st[0].x == 100 && st[0].y == 200);
    gui_touch_update(&gui, st, n);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll(); // Emits End for tap A (finger 3) at (100, 200)
    n = call_states16(st, 16);
    assert(st[0].attributes == 2u && st[0].finger_id == 3u && st[0].x == 100 && st[0].y == 200);
    gui_touch_update(&gui, st, n);
    assert(gui.on_decide_count == 3 && gui.decided_x == 100 && gui.decided_y == 200);
    // Next poll starts tap B (finger 4) at (900, 500)
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].attributes == 1u && st[0].finger_id == 4u && st[0].x == 900 && st[0].y == 500);
    gui_touch_update(&gui, st, n);
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].attributes == 2u && st[0].finger_id == 4u && st[0].x == 900 && st[0].y == 500);
    gui_touch_update(&gui, st, n);
    assert(gui.on_decide_count == 4 && gui.decided_x == 900 && gui.decided_y == 500);
    puts("PASS 2: Quick tap & rapid double-tap never dropped, exact Start -> End");

    // ── Test 3: Edge-stealing immunity (GetTouchScreenState<1> x5) ──
    set_vpad_touch(true, VPAD_VALID, 512, 256);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();

    // Call GetTouchScreenState<1> 5 times between frames (even advancing clock!)
    DecodedTouchState first_s1 = call_state1();
    assert(first_s1.count == 1 && first_s1.attributes == 1u && first_s1.finger_id == 5u);
    assert(first_s1.x == 512 && first_s1.y == 256);
    for (int k = 0; k < 5; k++) {
        g_mock_time_ns += 10000000ull;
        DecodedTouchState s1 = call_state1();
        assert(s1.sampling == first_s1.sampling);
        assert(s1.count == 1 && s1.attributes == 1u && s1.finger_id == 5u);
        assert(s1.x == 512 && s1.y == 256);
    }
    // Even if hardware lifts before GetTouchScreenStates<16>, Start was NOT stolen!
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    // GetTouchScreenStates<16> Frame 1 still observes Start (attr=1) with identical sampling!
    n = call_states16(st, 16);
    assert(st[0].sampling == first_s1.sampling);
    assert(st[0].count == 1 && st[0].attributes == 1u && st[0].finger_id == 5u);
    gui_touch_update(&gui, st, n);

    // Advance >= 8 ms so End is pushed
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();

    // Call GetTouchScreenState<1> 5 times BEFORE Frame 2!
    DecodedTouchState end_s1 = call_state1();
    assert(end_s1.count == 1 && end_s1.attributes == 2u && end_s1.finger_id == 5u);
    for (int k = 0; k < 5; k++) {
        g_mock_time_ns += 10000000ull;
        DecodedTouchState s1 = call_state1();
        assert(s1.sampling == end_s1.sampling);
        assert(s1.count == 1 && s1.attributes == 2u && s1.finger_id == 5u);
    }
    // Frame 2 still sees End (either at st[0] or st[1] if stale poll pushed 1 idle)!
    n = call_states16(st, 16);
    gui_touch_update(&gui, st, n);
    assert(!gui.slot_active && gui.on_decide_count == 5 && gui.on_cancel_count == 0);
    assert(gui.decided_x == 512 && gui.decided_y == 256);
    puts("PASS 3: GetTouchScreenState<1> x5 never steals Start or End");

    // ── Test 4: Idle ring preservation (100 idle polls after End) ──
    set_vpad_touch(true, VPAD_VALID, 222, 333);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].attributes == 1u && st[0].finger_id == 6u);
    gui_touch_update(&gui, st, n);

    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll(); // Pushes End for finger 6
    DecodedTouchState end_snap = call_state1();
    assert(end_snap.count == 1 && end_snap.attributes == 2u && end_snap.finger_id == 6u);
    int64_t end_sampling = end_snap.sampling;

    // 100 consecutive idle polls during a simulated 1.6-second lag spike!
    for (int i = 0; i < 100; i++) {
        g_mock_time_ns += 16666667ull;
        wiiu_input_poll();
    }
    n = call_states16(st, 16);
    assert(n >= 2);
    // Exactly ONE idle entry pushed at st[0]; End is STILL at st[1]!
    assert(st[0].count == 0);
    assert(st[0].sampling == end_sampling + 1);
    assert(st[1].count == 1);
    assert(st[1].attributes == 2u); // TouchAttribute::End preserved!
    assert(st[1].finger_id == 6u);
    assert(st[1].x == 222 && st[1].y == 333);
    assert(st[1].sampling == end_sampling);
    // guiTouchManager still finds End in st[1] and fires onDecide!
    gui_touch_update(&gui, st, n);
    assert(!gui.slot_active && gui.on_decide_count == 6 && gui.on_cancel_count == 0);
    assert(gui.decided_x == 222 && gui.decided_y == 333);
    puts("PASS 4: 100 idle polls after End never evict End from 16-entry ring");

    // ── Test 5: Invalid ADC sample mid-tap holds last_x/last_y + clamping ──
    // 5a: Invalid first sample while idle must NOT start a bogus (0,0) touch
    int cal_before = g_cal_calls;
    set_vpad_touch(true, VPAD_INVALID_X, 50, 50);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    assert(g_cal_calls == cal_before); // Never calibrated invalid sample
    n = call_states16(st, 16);
    assert(st[0].count == 0);

    // 5b: Valid touch down at (700, 400)
    set_vpad_touch(true, VPAD_VALID, 700, 400);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 1u && st[0].finger_id == 7u);
    assert(st[0].x == 700 && st[0].y == 400);
    gui_touch_update(&gui, st, n);

    // 5c: Transient invalid ADC glitch mid-tap / pre-liftoff with wild coords (12, 34)
    cal_before = g_cal_calls;
    set_vpad_touch(true, VPAD_INVALID_X | VPAD_INVALID_Y, 12, 34);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    assert(g_cal_calls == cal_before); // Invalid sample ignored
    n = call_states16(st, 16);
    assert(st[0].count == 1);
    assert(st[0].attributes == 0u);    // Still held (NOT cancelled/released!)
    assert(st[0].finger_id == 7u);
    assert(st[0].x == 700 && st[0].y == 400); // Exact last_x/last_y preserved!
    gui_touch_update(&gui, st, n);
    assert(gui.slot_active);

    // 5d: Lift-off emits End at held (700, 400), NOT (12, 34)!
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 2u && st[0].finger_id == 7u);
    assert(st[0].x == 700 && st[0].y == 400);
    gui_touch_update(&gui, st, n);
    assert(gui.on_decide_count == 7 && gui.decided_x == 700 && gui.decided_y == 400);

    // 5e: Clamping out-of-range calibrated coords to [0..1279, 0..719]
    set_vpad_touch(true, VPAD_VALID, 2000, 1500);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 1u && st[0].x == 1279 && st[0].y == 719);
    gui_touch_update(&gui, st, n);
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    gui_touch_update(&gui, st, n);
    assert(gui.on_decide_count == 8 && gui.decided_x == 1279 && gui.decided_y == 719);
    puts("PASS 5: Invalid ADC mid-tap holds last_x/last_y, tpFiltered1 used, coords clamped");

    // ── Test 6: Bot touch injection & lock-ordering check (< 4 ms polls) ──
    g_mock_bot_enabled    = true;
    g_mock_bot_touch_down = true;
    g_mock_bot_touch_x    = 888;
    g_mock_bot_touch_y    = 444;
    int bot_calls_before = g_bot_apply_calls;
    g_mock_time_ns += 1000000ull; // Only 1 ms (< 4 ms stale window)
    n = call_states16(st, 16);
    assert(g_bot_apply_calls > bot_calls_before);
    assert(st[0].count == 1 && st[0].attributes == 1u && st[0].x == 888 && st[0].y == 444);
    gui_touch_update(&gui, st, n);

    g_mock_bot_touch_down = false;
    g_mock_time_ns += 1000000ull; // Only 1 ms later
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 2u && st[0].x == 888 && st[0].y == 444);
    gui_touch_update(&gui, st, n);
    assert(gui.on_decide_count == 9 && gui.decided_x == 888 && gui.decided_y == 444);
    g_mock_bot_enabled = false;
    puts("PASS 6: Bot touch injection works with zero nested locks");

    // ── Test 7: 16-entry ring wraparound & newest-first monotonic order ──
    set_vpad_touch(true, VPAD_VALID, 100, 100);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].attributes == 1u && st[0].x == 100 && st[0].y == 100);
    gui_touch_update(&gui, st, n);

    for (int step = 1; step <= 25; step++) {
        set_vpad_touch(true, VPAD_VALID, (uint16_t)(100 + step * 10), (uint16_t)(100 + step * 5));
        g_mock_time_ns += 16666667ull;
        wiiu_input_poll();
    }
    n = call_states16(st, 16);
    assert(n == 16);
    for (int i = 0; i < 16; i++) {
        int step = 25 - i;
        assert(st[i].count == 1 && st[i].attributes == 0u);
        assert(st[i].x == 100 + step * 10);
        assert(st[i].y == 100 + step * 5);
        if (i > 0) {
            assert(st[i - 1].sampling == st[i].sampling + 1);
        }
    }
    // Also verify count=1 requests write only 1 entry and preserve guard bytes
    n = call_states16(st, 1);
    assert(n == 1 && st[0].x == 350 && st[0].y == 225);
    // And count=20 clamps to 16
    n = call_states16(st, 20);
    assert(n == 16 && st[0].x == 350 && st[0].y == 225);

    gui_touch_update(&gui, st, n);
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].attributes == 2u && st[0].x == 350 && st[0].y == 225);
    gui_touch_update(&gui, st, n);
    assert(gui.on_decide_count == 10 && gui.on_cancel_count == 0);
    assert(gui.decided_x == 350 && gui.decided_y == 225);
    assert(g_held_lock_depth == 0);
    puts("PASS 7: 16-entry ring wraparound, newest-first order, count clamping, and End verified");

    // ── Test 8: Photo 3 (F2) — Bulletin Board SwkbdPage closes, stylus tap within 50 ms ──
    // Active SwkbdPage polls GetTouchScreenStates<16>; normal tap works cleanly.
    set_vpad_touch(true, VPAD_VALID, 420, 310);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 1u && st[0].x == 420 && st[0].y == 310);
    gui_touch_update(&gui, st, n);
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 2u && st[0].x == 420 && st[0].y == 310);
    gui_touch_update(&gui, st, n);
    assert(gui.on_decide_count == 11 && gui.on_cancel_count == 0);

    // SwkbdPage closes NOW: NO more GetTouchScreenStates<16> calls!
    // Stylus taps within 50 ms (20 ms after close, lifts at 36 ms after close).
    set_vpad_touch(true, VPAD_VALID, 640, 360);
    g_mock_time_ns += 20000000ull; // +20 ms after SwkbdPage closed
    wiiu_input_poll();
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 1 && s1.attributes == 1u && s1.x == 640 && s1.y == 360);
    }

    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16000000ull; // +36 ms after close (< 50 ms, states16_recent == true)
    uint64_t lift_t = g_mock_time_ns;
    wiiu_input_poll();
    // On first lift while states16_recent, Start stays latched (< 120 ms)
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 1 && s1.attributes == 1u);
    }
    // At +119 ms since lift (< 120 ms), still latched for active-UI quick-tap safety
    g_mock_time_ns = lift_t + 119000000ull;
    wiiu_input_poll();
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 1 && s1.attributes == 1u);
    }
    // At exactly +120 ms since lift, timeout expires -> emits TouchAttribute::End
    g_mock_time_ns = lift_t + 120000000ull;
    wiiu_input_poll();
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 1 && s1.attributes == 2u && s1.x == 640 && s1.y == 360);
    }
    // Very next poll (at <= 120 ms elapsed or next frame) transitions ring head to idle (count == 0)!
    wiiu_input_poll();
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 0);
        assert((g_mock_time_ns - lift_t) <= 120000000ull);
    }
    // Subsequent idle polls keep count == 0 with zero permanent lockout
    for (int i = 0; i < 10; i++) {
        g_mock_time_ns += 16666667ull;
        wiiu_input_poll();
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 0);
    }
    puts("PASS 8: Photo 3 SwkbdPage-close quick tap releases cleanly to count == 0 within <= 120 ms");

    // ── Test 9: Gameplay tap with NO recent GetTouchScreenStates<16> (>250 ms idle) ──
    // Advance >250 ms without any GetTouchScreenStates<16> calls.
    g_mock_time_ns += 300000000ull; // +300 ms (well past 250 ms idle threshold)
    wiiu_input_poll();
    assert(call_state1().count == 0);

    // Tap down -> hold -> lift in gameplay: MUST emit End immediately on lift (ZERO 120 ms wait)
    set_vpad_touch(true, VPAD_VALID, 777, 444);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 1 && s1.attributes == 1u && s1.x == 777 && s1.y == 444);
    }
    set_vpad_touch(true, VPAD_VALID, 780, 448);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    assert(call_state1().count == 1);

    // Lift: immediate TouchAttribute::End on the very first lift poll!
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 1 && s1.attributes == 2u && s1.x == 780 && s1.y == 448);
    }
    // Next poll: immediate count == 0!
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    {
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 0);
        int64_t idle_sampling = s1.sampling;
        // Repeated idle polls do not spam sampling_number
        g_mock_time_ns += 16666667ull;
        wiiu_input_poll();
        DecodedTouchState s1_again = call_state1();
        assert(s1_again.count == 0 && s1_again.sampling == idle_sampling);
    }
    puts("PASS 9: Gameplay tap (>250 ms without GetTouchScreenStates<16>) releases immediately with zero hang");

    // ── Test 10: H2 #4 — wiiu_input_release_foreground() clears buttons, sticks, & active touch ──
    // Hold GamePad buttons + sticks + touch AND Pro Controller button + stick simultaneously.
    set_vpad_touch(true, VPAD_VALID, 555, 222);
    g_mock_vpad.hold        = VPAD_BUTTON_A | VPAD_BUTTON_ZL;
    g_mock_vpad.leftStick.x = 0.90f;
    g_mock_vpad.leftStick.y = -0.80f;
    g_mock_vpad.rightStick.x = -0.70f;
    g_mock_vpad.rightStick.y = 0.60f;

    memset(&g_mock_kpad, 0, sizeof(g_mock_kpad));
    g_mock_kpad.extensionType     = WPAD_EXT_PRO_CONTROLLER;
    g_mock_kpad.pro.hold          = WPAD_PRO_BUTTON_B;
    g_mock_kpad.pro.leftStick.x   = -0.95f;
    g_mock_kpad.pro.leftStick.y   = 0.0f;
    g_mock_kpad_active = true;
    g_mock_kpad_err    = KPAD_ERROR_OK;

    // Advance >= 100 ms so KPAD channel scan runs immediately
    g_mock_time_ns += 150000000ull;
    wiiu_input_poll();
    {
        uint64_t btn = wiiu_input_buttons_now();
        assert((btn & (1ull << 0)) != 0); // A (VPAD)
        assert((btn & (1ull << 1)) != 0); // B (KPAD Pro)
        assert((btn & (1ull << 8)) != 0); // ZL (VPAD)
        DecodedNpadState np = call_npad_handheld();
        assert(np.buttons != 0ull && np.lx != 0 && np.ly != 0 && np.rx != 0 && np.ry != 0);
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 1 && s1.attributes == 1u && s1.x == 555 && s1.y == 222);
    }

    // Enter HOME Menu: release foreground!
    g_mock_in_foreground = false;
    wiiu_input_release_foreground();
    assert(g_held_lock_depth == 0);

    // Immediately cleared: zero buttons, zero sticks, count == 0 on GetTouchScreenState<1>!
    assert(wiiu_input_buttons_now() == 0ull);
    {
        DecodedNpadState np = call_npad_handheld();
        assert(np.buttons == 0ull && np.lx == 0 && np.ly == 0 && np.rx == 0 && np.ry == 0);
        DecodedTouchState s1 = call_state1();
        assert(s1.count == 0);
        int64_t rel_idle_sampling = s1.sampling;

        // Idempotent second call must not push duplicate idle entries
        wiiu_input_release_foreground();
        assert(g_held_lock_depth == 0);
        DecodedTouchState s1_idem = call_state1();
        assert(s1_idem.count == 0 && s1_idem.sampling == rel_idle_sampling);
    }

    // Verify End was pushed right before idle in the 16-entry ring!
    n = call_states16(st, 16);
    assert(n >= 2);
    assert(st[0].count == 0);
    assert(st[1].count == 1 && st[1].attributes == 2u && st[1].x == 555 && st[1].y == 222);

    // Resume from HOME Menu with NO_SAMPLES on both VPAD and KPAD:
    // MUST NOT replay any pre-HOME cached buttons, sticks, or touch!
    g_mock_vpad_err    = VPAD_READ_NO_SAMPLES;
    g_mock_kpad_err    = KPAD_ERROR_NO_SAMPLES;
    g_mock_in_foreground = true;
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    assert(wiiu_input_buttons_now() == 0ull);
    {
        DecodedNpadState np = call_npad_handheld();
        assert(np.buttons == 0ull && np.lx == 0 && np.ly == 0 && np.rx == 0 && np.ry == 0);
        assert(call_state1().count == 0);
    }

    // Also verify wiiu_input_release_foreground() clears a pending-release quick tap cleanly!
    g_mock_kpad_active = false;
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16); // Refresh states16_recent
    set_vpad_touch(true, VPAD_VALID, 321, 123);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll(); // Now in g_touch_rel_pending == true state!
    assert(call_state1().count == 1 && call_state1().attributes == 1u);

    g_mock_in_foreground = false;
    wiiu_input_release_foreground();
    assert(call_state1().count == 0);
    n = call_states16(st, 16);
    assert(n >= 2 && st[0].count == 0 && st[1].attributes == 2u && st[1].x == 321 && st[1].y == 123);

    // Resume foreground and confirm normal post-HOME tap works cleanly
    g_mock_in_foreground = true;
    set_vpad_touch(true, VPAD_VALID, 600, 350);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    assert(call_state1().count == 1 && call_state1().attributes == 1u && call_state1().x == 600);
    set_vpad_touch(false, VPAD_VALID, 0, 0);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    // Refresh states16 wasn't called after resume -> wait: call_states16 above ran while !in_foreground,
    // which set g_last_states16_ns, so advance 120ms OR poll states16; test states16 works post-HOME!
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 1u && st[0].x == 600 && st[0].y == 350);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    n = call_states16(st, 16);
    assert(st[0].count == 1 && st[0].attributes == 2u && st[0].x == 600 && st[0].y == 350);
    g_mock_time_ns += 16666667ull;
    wiiu_input_poll();
    assert(call_state1().count == 0);
    assert(g_held_lock_depth == 0);
    puts("PASS 10: wiiu_input_release_foreground() clears held buttons/sticks/touch with zero HOME replay");

    puts("ALL TOUCH SCREEN HID TESTS PASSED!");
    return 0;
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="acnh-touch-hid-") as tmp:
        t = Path(tmp)
        (t / "vpad").mkdir()
        (t / "padscore").mkdir()
        (t / "vpad" / "input.h").write_text(MOCK_VPAD_H, encoding="utf-8")
        (t / "padscore" / "wpad.h").write_text(MOCK_WPAD_H, encoding="utf-8")
        (t / "padscore" / "kpad.h").write_text(MOCK_KPAD_H, encoding="utf-8")

        harness = t / "harness.c"
        harness.write_text(HARNESS_C, encoding="utf-8")
        exe = t / "test_touch_hid"

        cmd = [
            "cc",
            "-O2",
            "-std=c11",
            "-D__WIIU__",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-Wno-unused-function",
            "-Wno-sign-compare",
            f"-I{t}",
            f"-I{INC_DIR}",
            str(INPUT_C),
            str(harness),
            "-lm",
            "-o",
            str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
