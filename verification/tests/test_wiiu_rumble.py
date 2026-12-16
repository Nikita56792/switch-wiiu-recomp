#!/usr/bin/env python3
"""Host unit tests for Wii U GamePad + Pro Controller vibration driver & hid IPC.

Compiles the real production runtime/hle/input_wiiu.c (with -D__WIIU__ against mock
WUT VPAD/KPAD/WPAD headers) AND runtime/services/time_acc_am.c (hid cmds 200..211)
and verifies:
  1. Handle validation & generation (Handheld 0x00002004/0x00012004, 0x00002003,
     No1..No8, legacy 0x03000000/1, invalid rejection, GetVibrationDeviceInfo pos=1/2,
     CreateActiveVibrationDeviceList cmd 203, IsVibrationDeviceMounted cmd 211)
  2. Float sanitization (NaN/+Inf/-Inf/clamp) & perceptual HD-rumble -> ERM scalar
  3. All 8 front-loaded 16-bit PWM levels & Real Wii U / Cemu 2.6 2-bit pair parity
  4. Rate-limiting & Cemu 5-slot FIFO protection (idle fast path, 0ms OFF->ON,
     >=128ms steady, >=66ms |delta|==1, >=33ms |delta|>=2 with Stop flush, -1 ignored)
  5. Pro Controller WPADControlMotor (WPADIsMotorEnabled gate, literal TRUE/FALSE,
     50ms software PWM bands, disconnect & channel-change motor-stop, zero g_pad_lock)
  6. Foreground/proc_running guards, wiiu_rumble_release_foreground(),
     wiiu_rumble_shutdown() O(1) idle fast path & <=20ms trylock timeout force-stop
  7. End-to-end hid IPC service cmds 200, 201, 202, 203, 204, 205, 206, 211
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUT_C = ROOT / "runtime" / "hle" / "input_wiiu.c"
TIME_ACC_AM_C = ROOT / "runtime" / "services" / "time_acc_am.c"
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
    KPAD_ERROR_OK                 = 0,
    KPAD_ERROR_NO_SAMPLES         = -1,
    KPAD_ERROR_BUSY               = -2,
    KPAD_ERROR_INVALID_CONTROLLER = -3,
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
#include <math.h>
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

// ---- Guest memory arena ----
static uint8_t  g_arena_mem[128 * 1024];
uint8_t        *g_guest_arena      = g_arena_mem;
size_t          g_guest_arena_size = sizeof(g_arena_mem);
uint8_t        *g_guest_base       = NULL;

// ---- Mutex tracking (verifies g_pad_lock / g_poll_lock NEVER held during motor IPCs!) ----
struct WiiuMutex {
    int id; // 0 = g_pad_lock, 1 = g_poll_lock, 2 = g_rumble_lock (created in ensure_pad_init)
    int locked;
};

static struct WiiuMutex g_mutexes[16];
static int              g_mutex_next = 0;
static int              g_lock_ops   = 0;
static uint64_t         g_mock_time_ns = 1000000000ull; // Start at 1.0 s
static bool             g_mock_fg      = true;
static bool             g_mock_running = true;

WiiuMutex *wiiu_mutex_create(void) {
    assert(g_mutex_next < 16);
    struct WiiuMutex *m = &g_mutexes[g_mutex_next];
    m->id = g_mutex_next++;
    m->locked = 0;
    return m;
}
void wiiu_mutex_lock(WiiuMutex *m) {
    assert(m != NULL);
    assert(m->locked == 0);
    m->locked = 1;
    g_lock_ops++;
}
bool wiiu_mutex_trylock(WiiuMutex *m) {
    assert(m != NULL);
    g_lock_ops++;
    if (m->locked != 0) return false;
    m->locked = 1;
    return true;
}
void wiiu_mutex_unlock(WiiuMutex *m) {
    assert(m != NULL);
    assert(m->locked == 1);
    m->locked = 0;
}
uint64_t wiiu_time_ns(void) { return g_mock_time_ns; }
uint64_t wiiu_switch_ticks(void) { return (g_mock_time_ns / 1000ull) * 19200ull / 1000ull; }
void     wiiu_sleep_ns(uint64_t ns) { g_mock_time_ns += ns; }
void     wiiu_log(const char *fmt, ...) { (void)fmt; }
bool     wiiu_platform_in_foreground(void) { return g_mock_fg; }
bool     wiiu_platform_proc_running(void) { return g_mock_running; }

static void assert_no_pad_or_poll_lock_held(void) {
    // g_mutexes[0] = g_pad_lock, g_mutexes[1] = g_poll_lock
    if (g_mutex_next > 0) assert(g_mutexes[0].locked == 0);
    if (g_mutex_next > 1) assert(g_mutexes[1].locked == 0);
}

// ---- HLE & IPC Service Registry mock ----
static HostFn            g_fn_vib_handles = NULL;
static HostFn            g_fn_vib_info    = NULL;
static HostFn            g_fn_vib_send    = NULL;
static HleServiceHandler g_hid_svc_fn     = NULL;

uint64_t hle_register(const char *name, HostFn fn) {
    if (strcmp(name, "_ZN2nn3hid25GetVibrationDeviceHandlesEPNS0_21VibrationDeviceHandleEiRKjNS_4util10BitFlagSetILi32ENS0_12NpadStyleTagEEE") == 0) {
        g_fn_vib_handles = fn;
    } else if (strcmp(name, "_ZN2nn3hid22GetVibrationDeviceInfoEPNS0_19VibrationDeviceInfoERKNS0_21VibrationDeviceHandleE") == 0) {
        g_fn_vib_info = fn;
    } else if (strcmp(name, "_ZN2nn3hid18SendVibrationValueERKNS0_21VibrationDeviceHandleERKNS0_14VibrationValueE") == 0) {
        g_fn_vib_send = fn;
    }
    return 0;
}
void hle_register_ipc_service(const char *name, HleServiceHandler fn) {
    if (strcmp(name, "hid") == 0) g_hid_svc_fn = fn;
}
HleService *hle_service_new(const char *name, HleServiceHandler fn, void *state) {
    HleService *s = (HleService *)calloc(1, sizeof *s);
    s->name = name;
    s->handler = fn;
    s->state = state;
    s->refs = 1;
    return s;
}
void hle_ipc_return_object(HleIpcResp *resp, HleService *s) {
    if (resp && s && resp->nobjects < 8) resp->objects[resp->nobjects++] = s;
}
uint32_t hle_event_create(bool initially_signaled) { (void)initially_signaled; return 1u; }
void     hle_event_clear(uint32_t h) { (void)h; }
uint32_t hle_shmem_create(uint64_t size, uint64_t *out_ga) { (void)size; if (out_ga) *out_ga = 0; return 1u; }
void     fs_wiiu_flush_saves(void) {}
uint64_t guest_sym(const char *name) { (void)name; return 0; }
void     guest_call(Cpu *c, uint64_t addr) { (void)c; (void)addr; }

// ---- Bot stubs ----
void acnh_bot_init(void) {}
bool acnh_bot_enabled(void) { return false; }
void acnh_bot_apply_npad(uint64_t *b, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    (void)b; (void)lx; (void)ly; (void)rx; (void)ry;
}
void acnh_bot_apply_touch(bool *d, int32_t *x, int32_t *y) { (void)d; (void)x; (void)y; }

// ---- Event log for VPAD / WPAD motor calls ----
typedef enum MotorEvKind {
    EV_VPAD_CTRL = 1,
    EV_VPAD_STOP = 2,
    EV_WPAD_CTRL = 3,
} MotorEvKind;

typedef struct MotorEvent {
    MotorEvKind kind;
    int         chan;
    uint8_t     pat[2];
    uint8_t     len;
    int         wpad_enabled;
    uint64_t    ts_ns;
} MotorEvent;

static MotorEvent g_evs[512];
static int        g_ev_cnt = 0;
static int32_t    g_vpad_ctrl_rc = 0;
static int        g_wpad_motor_enabled = 1;
static int        g_mock_pro_chan = -1; // -1 = disconnected, 0..3 = Pro Controller on chan

static void clear_evs(void) { g_ev_cnt = 0; }

static int count_evs(MotorEvKind kind) {
    int n = 0;
    for (int i = 0; i < g_ev_cnt; i++) {
        if (g_evs[i].kind == kind) n++;
    }
    return n;
}

void VPADInit(void) {}
void KPADInit(void) {}
void WPADEnableURCC(int enable) { (void)enable; }

int WPADIsMotorEnabled(void) {
    assert_no_pad_or_poll_lock_held();
    return g_wpad_motor_enabled;
}

int32_t VPADControlMotor(VPADChan chan, uint8_t *pattern, uint8_t length) {
    assert_no_pad_or_poll_lock_held();
    assert(chan == VPAD_CHAN_0);
    assert(pattern != NULL);
    assert(length == 16u);
    assert(g_ev_cnt < 512);
    MotorEvent *e = &g_evs[g_ev_cnt++];
    memset(e, 0, sizeof *e);
    e->kind   = EV_VPAD_CTRL;
    e->chan   = (int)chan;
    e->pat[0] = pattern[0];
    e->pat[1] = pattern[1];
    e->len    = length;
    e->ts_ns  = g_mock_time_ns;
    return g_vpad_ctrl_rc;
}

void VPADStopMotor(VPADChan chan) {
    assert_no_pad_or_poll_lock_held();
    assert(chan == VPAD_CHAN_0);
    assert(g_ev_cnt < 512);
    MotorEvent *e = &g_evs[g_ev_cnt++];
    memset(e, 0, sizeof *e);
    e->kind  = EV_VPAD_STOP;
    e->chan  = (int)chan;
    e->ts_ns = g_mock_time_ns;
}

void WPADControlMotor(WPADChan chan, int enabled) {
    assert_no_pad_or_poll_lock_held();
    assert(chan >= 0 && chan < 4);
    // Must ALWAYS pass literal TRUE (1) or FALSE (0)
    assert(enabled == TRUE || enabled == FALSE);
    assert(g_ev_cnt < 512);
    MotorEvent *e = &g_evs[g_ev_cnt++];
    memset(e, 0, sizeof *e);
    e->kind         = EV_WPAD_CTRL;
    e->chan         = (int)chan;
    e->wpad_enabled = enabled;
    e->ts_ns        = g_mock_time_ns;
}

int32_t VPADRead(VPADChan chan, VPADStatus *buffers, uint32_t count, VPADReadError *outError) {
    (void)chan;
    if (outError) *outError = VPAD_READ_SUCCESS;
    if (count == 0) return 0;
    memset(&buffers[0], 0, sizeof buffers[0]);
    return 1;
}

void VPADGetTPCalibratedPointEx(VPADChan chan, VPADTouchPadResolution res,
                                VPADTouchData *cal, const VPADTouchData *uncal) {
    (void)chan; (void)res;
    *cal = *uncal;
}

uint32_t KPADReadEx(KPADChan chan, KPADStatus *data, uint32_t size, KPADError *error) {
    if (g_mock_pro_chan == (int)chan && size > 0) {
        memset(data, 0, sizeof *data);
        data->extensionType = WPAD_EXT_PRO_CONTROLLER;
        if (error) *error = KPAD_ERROR_OK;
        return 1;
    }
    if (error) *error = KPAD_ERROR_INVALID_CONTROLLER;
    return 0;
}

static int popcount16(uint8_t b0, uint8_t b1) {
    uint16_t v = (uint16_t)b0 | ((uint16_t)b1 << 8);
    int c = 0;
    for (int i = 0; i < 16; i++) if (v & (1u << i)) c++;
    return c;
}

static int cemu_active_pairs(uint8_t b0, uint8_t b1) {
    uint16_t v = (uint16_t)b0 | ((uint16_t)b1 << 8);
    int c = 0;
    for (int p = 0; p < 8; p++) {
        if (((v >> (p * 2)) & 3u) != 0u) c++;
    }
    return c;
}

static void send_both(float la, float lf, float ha, float hf) {
    WiiuRumbleValue v = { la, lf, ha, hf };
    wiiu_rumble_send(0x00002004u, &v);
    wiiu_rumble_send(0x00012004u, &v);
}

static void stop_both(void) {
    WiiuRumbleValue z = { 0.0f, 160.0f, 0.0f, 320.0f };
    wiiu_rumble_send(0x00002004u, &z);
    wiiu_rumble_send(0x00012004u, &z);
}

static void call_hid_ipc(uint32_t cmd, const uint8_t *in_data, uint32_t in_size,
                         HleIpcBuf *in_a0, HleIpcBuf *in_a1, HleIpcResp *resp) {
    HleIpcReq req;
    memset(&req, 0, sizeof req);
    memset(resp, 0, sizeof *resp);
    req.cmd       = cmd;
    req.data      = in_data;
    req.data_size = in_size;
    if (in_a0) { req.a[0] = *in_a0; req.na = 1; }
    if (in_a1) { req.a[1] = *in_a1; req.na = 2; }
    g_hid_svc_fn(NULL, &req, resp);
}

int main(void) {
    g_guest_base = g_arena_mem - GUEST_LO;
    hle_input_register();
    svc_time_acc_am_register();
    assert(g_fn_vib_handles != NULL);
    assert(g_fn_vib_info != NULL);
    assert(g_fn_vib_send != NULL);
    assert(g_hid_svc_fn != NULL);

    // ── Test 1: Handle validation, generation, and Info/Mounted/ActiveList ──
    assert(wiiu_rumble_side(0x00002004u) == 0); // Handheld Left (type 4)
    assert(wiiu_rumble_side(0x00012004u) == 1); // Handheld Right (type 4)
    assert(wiiu_rumble_side(0x00002003u) == 0); // Handheld Left (type 3)
    assert(wiiu_rumble_side(0x00012003u) == 1); // Handheld Right (type 3)
    assert(wiiu_rumble_side(0x00000003u) == 0); // No1 Left (type 3)
    assert(wiiu_rumble_side(0x00010003u) == 1); // No1 Right (type 3)
    assert(wiiu_rumble_side(0x00000707u) == 0); // No8 Left (type 7)
    assert(wiiu_rumble_side(0x00010701u) == 1); // No8 Right (type 1)
    assert(wiiu_rumble_side(0x03000000u) == 0); // Legacy synthetic Left
    assert(wiiu_rumble_side(0x03000001u) == 1); // Legacy synthetic Right

    // Invalid handles MUST be rejected
    assert(wiiu_rumble_side(0x00000000u) == -1);
    assert(wiiu_rumble_side(0x00002000u) == -1); // type 0
    assert(wiiu_rumble_side(0x00002008u) == -1); // type 8
    assert(wiiu_rumble_side(0x00000803u) == -1); // npad_id 8
    assert(wiiu_rumble_side(0x00001F04u) == -1); // npad_id 0x1F
    assert(wiiu_rumble_side(0x00002104u) == -1); // npad_id 0x21
    assert(wiiu_rumble_side(0x00022004u) == -1); // side 2
    assert(wiiu_rumble_side(0x01002004u) == -1); // top byte != 0
    assert(wiiu_rumble_side(0x03000002u) == -1); // legacy side 2

    // hle_hid_vibration_handles: Handheld (0x20) -> type 4; No1 (0x00) -> type 3
    {
        uint64_t out_ga = GUEST_LO + 0x1000ull;
        uint64_t id_ga  = GUEST_LO + 0x1020ull;
        Cpu cpu;
        memset(&cpu, 0, sizeof cpu);
        g_st32(id_ga, 0x20u);
        cpu.x[0] = out_ga;
        cpu.x[1] = 2;
        cpu.x[2] = id_ga;
        g_fn_vib_handles(&cpu);
        assert(cpu.x[0] == 2);
        assert(g_ld32(out_ga + 0) == 0x00002004u);
        assert(g_ld32(out_ga + 4) == 0x00012004u);
        assert(wiiu_rumble_side(g_ld32(out_ga + 0)) == 0);
        assert(wiiu_rumble_side(g_ld32(out_ga + 4)) == 1);

        // No1 (0x00) -> type 3
        g_st32(id_ga, 0x00u);
        cpu.x[0] = out_ga;
        cpu.x[1] = 2;
        cpu.x[2] = id_ga;
        g_fn_vib_handles(&cpu);
        assert(cpu.x[0] == 2);
        assert(g_ld32(out_ga + 0) == 0x00000003u);
        assert(g_ld32(out_ga + 4) == 0x00010003u);

        // hle_hid_vibration_info for Handheld Left/Right
        uint64_t info_ga = GUEST_LO + 0x1040ull;
        uint64_t h_ga    = GUEST_LO + 0x1060ull;
        g_st32(h_ga, 0x00002004u);
        cpu.x[0] = info_ga; cpu.x[1] = h_ga;
        g_fn_vib_info(&cpu);
        assert(g_ld32(info_ga + 0) == 1u && g_ld32(info_ga + 4) == 1u); // LRA, Left
        g_st32(h_ga, 0x00012004u);
        cpu.x[0] = info_ga; cpu.x[1] = h_ga;
        g_fn_vib_info(&cpu);
        assert(g_ld32(info_ga + 0) == 1u && g_ld32(info_ga + 4) == 2u); // LRA, Right
    }
    puts("PASS 1: Handheld 0x00002004/0x00012004, legacy 0x00002003, & invalid handles verified");

    // ── Test 2: Float sanitization (NaN/+Inf/-Inf/clamp) & perceptual weighting ──
    clear_evs();
    {
        WiiuRumbleValue bad = { NAN, NAN, INFINITY, -INFINITY };
        wiiu_rumble_send(0x00002004u, &bad);
        assert(g_ev_cnt == 0); // NaN/Inf amplitudes sanitized to 0 -> 0 IPC!
        WiiuRumbleValue got = wiiu_rumble_get(0x00002004u);
        assert(got.low_amp == 0.0f && got.high_amp == 0.0f);
        assert(got.low_hz == 160.0f && got.high_hz == 320.0f);

        WiiuRumbleValue neg = { -0.5f, 10.0f, -INFINITY, 9999.0f };
        wiiu_rumble_send(0x00002004u, &neg);
        assert(g_ev_cnt == 0);
        got = wiiu_rumble_get(0x00002004u);
        assert(got.low_amp == 0.0f && got.high_amp == 0.0f);
        assert(got.low_hz == 40.0f && got.high_hz == 1300.0f);

        // Over-range amp clamps to 1.0, low_hz clamps to 650.0, high_hz clamps to 80.0
        WiiuRumbleValue big = { 3.5f, 999.0f, 2.0f, 10.0f };
        wiiu_rumble_send(0x00002004u, &big);
        got = wiiu_rumble_get(0x00002004u);
        assert(got.low_amp == 1.0f && got.low_hz == 650.0f);
        assert(got.high_amp == 1.0f && got.high_hz == 80.0f);
        assert(g_ev_cnt == 1 && g_evs[0].kind == EV_VPAD_CTRL);
        assert(g_evs[0].pat[0] == 0xFFu && g_evs[0].pat[1] == 0xFFu); // Level 8
        stop_both();
        clear_evs();

        // Frequency perceptual weighting:
        // low_hz < 120 gets lw=1.12 -> la=0.50*1.12=0.56 -> Level 5 (0xCF, 0x33)
        // vs low_hz=160 gets lw=1.00 -> la=0.50*1.00=0.50 -> Level 4 (0x33, 0x33)
        WiiuRumbleValue bass = { 0.50f, 100.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &bass);
        assert(g_ev_cnt == 1 && g_evs[0].pat[0] == 0xCFu && g_evs[0].pat[1] == 0x33u); // Level 5
        stop_both();
        clear_evs();

        WiiuRumbleValue mid = { 0.50f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &mid);
        assert(g_ev_cnt == 1 && g_evs[0].pat[0] == 0x33u && g_evs[0].pat[1] == 0x33u); // Level 4
        stop_both();
        clear_evs();

        // High-freq weighting:
        // high_hz > 450 gets hw=0.55 -> ha=0.80*0.55=0.44 -> Level 4 (0x33, 0x33)
        // vs high_hz=320 gets hw=0.72 -> ha=0.80*0.72=0.576 -> Level 5 (0xCF, 0x33)
        WiiuRumbleValue hf_hi = { 0.0f, 160.0f, 0.80f, 500.0f };
        wiiu_rumble_send(0x00002004u, &hf_hi);
        assert(g_ev_cnt == 1 && g_evs[0].pat[0] == 0x33u && g_evs[0].pat[1] == 0x33u); // Level 4
        stop_both();
        clear_evs();

        WiiuRumbleValue hf_lo = { 0.0f, 160.0f, 0.80f, 320.0f };
        wiiu_rumble_send(0x00002004u, &hf_lo);
        assert(g_ev_cnt == 1 && g_evs[0].pat[0] == 0xCFu && g_evs[0].pat[1] == 0x33u); // Level 5
        stop_both();
        clear_evs();

        // Dual-band + dual-side combine:
        // Left: la=0.50 (a=0.50), ha=0.50@320 (b=0.36) -> e0 = 0.50 + 0.35*0.36 = 0.626 (Lvl 5)
        // Right: same -> e1 = 0.626 -> mag = 0.626 + 0.20*0.626 = 0.7512 (Lvl 6: 0xCF, 0xCF)
        WiiuRumbleValue dual = { 0.50f, 160.0f, 0.50f, 320.0f };
        wiiu_rumble_send(0x00002004u, &dual);
        assert(g_ev_cnt == 1 && g_evs[0].pat[0] == 0xCFu && g_evs[0].pat[1] == 0x33u); // Lvl 5
        g_mock_time_ns += 66000000ull; // allow |delta|==1 update
        wiiu_rumble_send(0x00012004u, &dual);
        assert(g_ev_cnt == 2 && g_evs[1].pat[0] == 0xCFu && g_evs[1].pat[1] == 0xCFu); // Lvl 6
        stop_both();
        clear_evs();
    }
    puts("PASS 2: NaN/Inf/clamp sanitization & perceptual HD-rumble -> ERM scalar verified");

    // ── Test 3: All 8 PWM levels + Real Wii U 120Hz & Cemu 2.6 2-bit pair duty parity ──
    {
        static const struct {
            float   amp;
            int     lvl;
            uint8_t b0;
            uint8_t b1;
            int     wiiu_bits;
            int     cemu_pairs;
        } kCases[8] = {
            { 0.10f, 1, 0x01u, 0x00u,  1, 1 },
            { 0.20f, 2, 0x03u, 0x03u,  4, 2 },
            { 0.35f, 3, 0x33u, 0x03u,  6, 3 },
            { 0.50f, 4, 0x33u, 0x33u,  8, 4 },
            { 0.65f, 5, 0xCFu, 0x33u, 10, 5 },
            { 0.80f, 6, 0xCFu, 0xCFu, 12, 6 },
            { 0.90f, 7, 0xFFu, 0xCFu, 14, 7 },
            { 0.98f, 8, 0xFFu, 0xFFu, 16, 8 },
        };

        // Level 0 threshold (<= 0.03f -> OFF, 0 IPC)
        WiiuRumbleValue tiny = { 0.03f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &tiny);
        assert(g_ev_cnt == 0);

        for (int i = 0; i < 8; i++) {
            clear_evs();
            WiiuRumbleValue v = { kCases[i].amp, 160.0f, 0.0f, 320.0f };
            wiiu_rumble_send(0x00002004u, &v);
            assert(g_ev_cnt == 1);
            assert(g_evs[0].kind == EV_VPAD_CTRL);
            assert(g_evs[0].len == 16u);
            assert(g_evs[0].pat[0] == kCases[i].b0);
            assert(g_evs[0].pat[1] == kCases[i].b1);
            // Bit 0 MUST ALWAYS be 1 for 0 ms attack!
            assert((g_evs[0].pat[0] & 1u) == 1u);
            // Verify Real Wii U 16-bit count & Cemu 2.6 2-bit pair count
            assert(popcount16(g_evs[0].pat[0], g_evs[0].pat[1]) == kCases[i].wiiu_bits);
            assert(cemu_active_pairs(g_evs[0].pat[0], g_evs[0].pat[1]) == kCases[i].cemu_pairs);
            if (kCases[i].lvl >= 2) {
                // Exact duty-cycle parity between Real Wii U (bits/16) and Cemu 2.6 (pairs/8)
                assert(kCases[i].wiiu_bits == kCases[i].cemu_pairs * 2);
            }
            stop_both();
        }
        clear_evs();
    }
    puts("PASS 3: All 8 PWM levels, bit-0=1 front-loading, & Wii U / Cemu 2-bit parity verified");

    // ── Test 4: Rate-limiting & Cemu 5-slot FIFO protection + -1 return ignore ──
    {
        // 4a. Idle fast path: 100 zero sends -> 0 IPC
        clear_evs();
        for (int i = 0; i < 100; i++) {
            g_mock_time_ns += 16666667ull;
            stop_both();
        }
        assert(g_ev_cnt == 0);

        // 4b. OFF -> ON: 0 ms latency
        WiiuRumbleValue lvl4 = { 0.50f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &lvl4);
        assert(g_ev_cnt == 1 && g_evs[0].kind == EV_VPAD_CTRL);

        // 4c. Sustained same level at 60 Hz for 1000 ms: refreshes ONLY at >=128ms (<= 7.8 Hz)
        clear_evs();
        for (int f = 1; f <= 60; f++) {
            g_mock_time_ns += 16666667ull; // 16.67 ms
            wiiu_rumble_send(0x00002004u, &lvl4);
        }
        // 60 frames = 1000 ms; 8 frames = 133.3 ms >= 128 ms -> exactly 7 refreshes in 1 s!
        assert(g_ev_cnt == 7);
        for (int i = 0; i < g_ev_cnt; i++) {
            assert(g_evs[i].kind == EV_VPAD_CTRL);
            if (i > 0) assert((g_evs[i].ts_ns - g_evs[i - 1].ts_ns) >= 128000000ull);
        }

        // 4d. Small delta (|delta| == 1: lvl 4 -> lvl 5): suppressed < 66 ms, fires >= 66 ms without Stop
        clear_evs();
        g_mock_time_ns = g_evs[6].ts_ns + 50000000ull; // +50 ms (< 66 ms)
        WiiuRumbleValue lvl5 = { 0.65f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &lvl5);
        assert(g_ev_cnt == 0);
        g_mock_time_ns += 16000000ull; // +66 ms total
        wiiu_rumble_send(0x00002004u, &lvl5);
        assert(g_ev_cnt == 1 && g_evs[0].kind == EV_VPAD_CTRL);
        assert(g_evs[0].pat[0] == 0xCFu && g_evs[0].pat[1] == 0x33u); // Level 5, NO Stop!

        // 4e. Sharp jump (|delta| >= 2: lvl 5 -> lvl 8): suppressed < 33 ms, fires >= 33 ms WITH Stop flush!
        clear_evs();
        g_mock_time_ns += 20000000ull; // +20 ms (< 33 ms)
        WiiuRumbleValue lvl8 = { 1.00f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &lvl8);
        assert(g_ev_cnt == 0);
        g_mock_time_ns += 13000000ull; // +33 ms total
        wiiu_rumble_send(0x00002004u, &lvl8);
        assert(g_ev_cnt == 2);
        assert(g_evs[0].kind == EV_VPAD_STOP);
        assert(g_evs[1].kind == EV_VPAD_CTRL);
        assert(g_evs[1].pat[0] == 0xFFu && g_evs[1].pat[1] == 0xFFu); // Level 8

        // 4f. VPADControlMotor returning -1 is ignored (no spin/retry)
        clear_evs();
        g_vpad_ctrl_rc = -1;
        g_mock_time_ns += 130000000ull;
        wiiu_rumble_send(0x00002004u, &lvl8);
        assert(g_ev_cnt == 1 && g_evs[0].kind == EV_VPAD_CTRL);
        g_vpad_ctrl_rc = 0;

        // 4g. ON -> OFF fires VPADStopMotor ONCE at 0 ms latency
        clear_evs();
        stop_both();
        assert(g_ev_cnt == 1 && g_evs[0].kind == EV_VPAD_STOP);
        stop_both();
        assert(g_ev_cnt == 1); // No duplicate stop!
    }
    puts("PASS 4: Cemu 5-slot FIFO rate-limiting (128ms/66ms/33ms+flush) & -1 ignore verified");

    // ── Test 5: Pro Controller (WPADControlMotor), 50ms PWM, disconnect & chan change ──
    {
        // Connect Pro Controller on ch 0 via wiiu_input_poll()
        g_mock_pro_chan = 0;
        g_wpad_motor_enabled = 0; // First test WPADIsMotorEnabled() == FALSE gate!
        g_mock_time_ns += 200000000ull;
        wiiu_input_poll();
        clear_evs();

        WiiuRumbleValue lvl6 = { 0.80f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &lvl6);
        assert(count_evs(EV_VPAD_CTRL) == 1);
        assert(count_evs(EV_WPAD_CTRL) == 0); // Gated off by WPADIsMotorEnabled() == FALSE!
        stop_both();
        clear_evs();

        // Enable motor globally and test Level 1 (50ms ON / 150ms OFF)
        g_wpad_motor_enabled = 1;
        WiiuRumbleValue lvl1 = { 0.10f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &lvl1);
        assert(count_evs(EV_WPAD_CTRL) == 1);
        assert(g_evs[g_ev_cnt - 1].kind == EV_WPAD_CTRL &&
               g_evs[g_ev_cnt - 1].chan == 0 &&
               g_evs[g_ev_cnt - 1].wpad_enabled == TRUE);

        // +25 ms: still ON (edge-triggered -> 0 new WPAD calls)
        clear_evs();
        g_mock_time_ns += 25000000ull;
        wiiu_input_poll();
        assert(count_evs(EV_WPAD_CTRL) == 0);

        // +50 ms total: edge to OFF!
        g_mock_time_ns += 25000000ull;
        wiiu_input_poll();
        assert(count_evs(EV_WPAD_CTRL) == 1);
        assert(g_evs[g_ev_cnt - 1].kind == EV_WPAD_CTRL && g_evs[g_ev_cnt - 1].wpad_enabled == FALSE);

        // +100 ms & +150 ms total: stays OFF (150ms OFF phase -> 0 new WPAD calls)
        clear_evs();
        g_mock_time_ns += 50000000ull;
        wiiu_input_poll();
        g_mock_time_ns += 50000000ull;
        wiiu_input_poll();
        assert(count_evs(EV_WPAD_CTRL) == 0);

        // +200 ms total: next cycle -> ON!
        g_mock_time_ns += 50000000ull;
        wiiu_input_poll();
        assert(count_evs(EV_WPAD_CTRL) == 1);
        assert(g_evs[g_ev_cnt - 1].kind == EV_WPAD_CTRL && g_evs[g_ev_cnt - 1].wpad_enabled == TRUE);

        stop_both();
        clear_evs();

        // Test Level 3 (50ms ON / 50ms OFF)
        WiiuRumbleValue lvl3 = { 0.35f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &lvl3);
        assert(count_evs(EV_WPAD_CTRL) == 1 && g_evs[g_ev_cnt - 1].wpad_enabled == TRUE);
        clear_evs();
        g_mock_time_ns += 50000000ull; // +50 ms -> OFF
        wiiu_input_poll();
        assert(count_evs(EV_WPAD_CTRL) == 1 && g_evs[g_ev_cnt - 1].wpad_enabled == FALSE);
        clear_evs();
        g_mock_time_ns += 50000000ull; // +100 ms -> ON
        wiiu_input_poll();
        assert(count_evs(EV_WPAD_CTRL) == 1 && g_evs[g_ev_cnt - 1].wpad_enabled == TRUE);
        stop_both();
        clear_evs();

        // Test Level 6 (continuous TRUE) + channel change (ch 0 -> ch 2) + disconnect stop!
        wiiu_rumble_send(0x00002004u, &lvl6);
        assert(count_evs(EV_WPAD_CTRL) == 1 && g_evs[g_ev_cnt - 1].chan == 0 && g_evs[g_ev_cnt - 1].wpad_enabled == TRUE);
        clear_evs();
        for (int k = 0; k < 4; k++) {
            g_mock_time_ns += 50000000ull;
            wiiu_input_poll();
        }
        assert(count_evs(EV_WPAD_CTRL) == 0); // Continuous ON: 0 redundant WPAD calls!

        // Switch Pro from ch 0 -> ch 2 mid-rumble!
        g_mock_pro_chan = 2;
        g_mock_time_ns += 16666667ull;
        wiiu_input_poll();
        assert(count_evs(EV_WPAD_CTRL) == 2);
        {
            int seen_stop0 = 0, seen_start2 = 0;
            for (int i = 0; i < g_ev_cnt; i++) {
                if (g_evs[i].kind == EV_WPAD_CTRL) {
                    if (!seen_stop0) {
                        assert(g_evs[i].chan == 0 && g_evs[i].wpad_enabled == FALSE);
                        seen_stop0 = 1;
                    } else {
                        assert(g_evs[i].chan == 2 && g_evs[i].wpad_enabled == TRUE);
                        seen_start2 = 1;
                    }
                }
            }
            assert(seen_stop0 && seen_start2);
        }

        // Pro disconnects mid-rumble (ch 2 -> -1) -> MUST immediately send WPADControlMotor(2, FALSE)!
        clear_evs();
        g_mock_pro_chan = -1;
        g_mock_time_ns += 16666667ull;
        wiiu_input_poll();
        assert(count_evs(EV_WPAD_CTRL) == 1);
        assert(g_evs[g_ev_cnt - 1].kind == EV_WPAD_CTRL &&
               g_evs[g_ev_cnt - 1].chan == 2 &&
               g_evs[g_ev_cnt - 1].wpad_enabled == FALSE);

        // Stopping GamePad now does NOT send duplicate WPAD FALSE
        clear_evs();
        stop_both();
        assert(count_evs(EV_VPAD_STOP) == 1 && count_evs(EV_WPAD_CTRL) == 0);
    }
    puts("PASS 5: Pro Controller WPAD gate, 50ms PWM bands, chan-switch & disconnect stop verified");

    // ── Test 6: Foreground guard, release_foreground(), shutdown() & trylock timeout ──
    {
        // 6a. O(1) lock-free fast path when idle: 0 lock ops, 0 motor IPCs!
        clear_evs();
        int locks_before = g_lock_ops;
        wiiu_rumble_release_foreground();
        wiiu_rumble_shutdown();
        assert(g_lock_ops == locks_before);
        assert(g_ev_cnt == 0);

        // 6b. Active rumble on GamePad + Pro ch 1 -> release_foreground() stops BOTH & zeros state
        g_mock_pro_chan = 1;
        g_mock_time_ns += 200000000ull;
        wiiu_input_poll();
        clear_evs();
        WiiuRumbleValue lvl7 = { 0.90f, 160.0f, 0.0f, 320.0f };
        wiiu_rumble_send(0x00002004u, &lvl7);
        assert(count_evs(EV_VPAD_CTRL) == 1 && count_evs(EV_WPAD_CTRL) == 1);

        clear_evs();
        wiiu_rumble_release_foreground();
        assert(count_evs(EV_VPAD_STOP) == 1);
        assert(count_evs(EV_WPAD_CTRL) == 1);
        assert(g_evs[1].kind == EV_WPAD_CTRL && g_evs[1].chan == 1 && g_evs[1].wpad_enabled == FALSE);
        // State zeroed to default
        WiiuRumbleValue got = wiiu_rumble_get(0x00002004u);
        assert(got.low_amp == 0.0f && got.low_hz == 160.0f && got.high_amp == 0.0f && got.high_hz == 320.0f);
        // Second call hits O(1) lock-free fast path!
        clear_evs();
        locks_before = g_lock_ops;
        wiiu_rumble_release_foreground();
        assert(g_lock_ops == locks_before && g_ev_cnt == 0);

        // 6c. Foreground / proc_running guards prevent motor starts
        g_mock_fg = false;
        wiiu_rumble_send(0x00002004u, &lvl7);
        assert(g_ev_cnt == 0);
        g_mock_fg = true;
        g_mock_running = false;
        wiiu_rumble_send(0x00002004u, &lvl7);
        assert(g_ev_cnt == 0);
        g_mock_running = true;

        // 6d. wiiu_rumble_shutdown() with CONTENDED g_rumble_lock (trylock timeout <= 20ms)
        // STILL stops both GamePad and Pro ch 1 without deadlocking!
        wiiu_rumble_send(0x00002004u, &lvl7);
        assert(count_evs(EV_VPAD_CTRL) == 1 && count_evs(EV_WPAD_CTRL) == 1);
        clear_evs();

        // Artificially hold g_rumble_lock (g_mutexes[2]) to simulate wedged worker
        assert(g_mutex_next >= 3);
        g_mutexes[2].locked = 1;
        uint64_t t0 = g_mock_time_ns;
        wiiu_rumble_shutdown();
        uint64_t dt = g_mock_time_ns - t0;
        g_mutexes[2].locked = 0;

        assert(dt <= 20000000ull); // Bounded <= 20 ms!
        assert(count_evs(EV_VPAD_STOP) == 1);
        assert(count_evs(EV_WPAD_CTRL) == 1);
        assert(g_evs[1].kind == EV_WPAD_CTRL && g_evs[1].chan == 1 && g_evs[1].wpad_enabled == FALSE);
        // Clean up internal state after forced unlock test
        g_mock_pro_chan = -1;
        g_mock_time_ns += 200000000ull;
        wiiu_input_poll();
        wiiu_rumble_permit(false);
        wiiu_rumble_permit(true);
        clear_evs();
    }
    puts("PASS 6: Foreground guards, O(1) idle fast path, & <=20ms shutdown force-stop verified");

    // ── Test 7: End-to-end hid IPC service cmds 200, 201, 202, 203, 204, 205, 206, 211 ──
    {
        HleIpcResp resp;
        uint8_t in[32];

        // Cmd 200: GetVibrationDeviceInfo
        le_st32(in, 0x00002004u);
        call_hid_ipc(200, in, 4, NULL, NULL, &resp);
        assert(resp.result == RES_OK && resp.data_size == 0x10);
        assert(le_ld32(resp.data + 0) == 1u && le_ld32(resp.data + 4) == 1u); // Left

        le_st32(in, 0x00012004u);
        call_hid_ipc(200, in, 4, NULL, NULL, &resp);
        assert(resp.result == RES_OK && le_ld32(resp.data + 0) == 1u && le_ld32(resp.data + 4) == 2u); // Right

        le_st32(in, 0x00000803u); // Invalid
        call_hid_ipc(200, in, 4, NULL, NULL, &resp);
        assert(resp.result == RES_OK && le_ld32(resp.data + 0) == 1u && le_ld32(resp.data + 4) == 0u); // None

        // Cmd 203: CreateActiveVibrationDeviceList -> dummy IActiveVibrationDeviceList
        call_hid_ipc(203, NULL, 0, NULL, NULL, &resp);
        assert(resp.result == RES_OK && resp.nobjects == 1 && resp.objects[0] != NULL);
        {
            HleIpcReq sub_req;
            HleIpcResp sub_resp;
            memset(&sub_req, 0, sizeof sub_req);
            memset(&sub_resp, 0, sizeof sub_resp);
            sub_req.cmd = 0; // ActivateVibrationDevice
            le_st32(in, 0x00002004u);
            sub_req.data = in;
            sub_req.data_size = 4;
            resp.objects[0]->handler(resp.objects[0], &sub_req, &sub_resp);
            assert(sub_resp.result == RES_OK);
            free(resp.objects[0]);
        }

        // Cmd 211: IsVibrationDeviceMounted
        le_st32(in, 0x00002004u);
        call_hid_ipc(211, in, 4, NULL, NULL, &resp);
        assert(resp.result == RES_OK && resp.data[0] == 1u);
        le_st32(in, 0x00012004u);
        call_hid_ipc(211, in, 4, NULL, NULL, &resp);
        assert(resp.result == RES_OK && resp.data[0] == 1u);
        le_st32(in, 0x00000803u);
        call_hid_ipc(211, in, 4, NULL, NULL, &resp);
        assert(resp.result == RES_OK && resp.data[0] == 0u);

        // Cmd 201: SendVibrationValue + Cmd 202: GetActualVibrationValue
        clear_evs();
        le_st32(in + 0, 0x00002004u);
        le_stf32(in + 4, 0.50f);
        le_stf32(in + 8, 160.0f);
        le_stf32(in + 12, 0.0f);
        le_stf32(in + 16, 320.0f);
        call_hid_ipc(201, in, 20, NULL, NULL, &resp);
        assert(resp.result == RES_OK && count_evs(EV_VPAD_CTRL) == 1);

        le_st32(in + 0, 0x00002004u);
        call_hid_ipc(202, in, 4, NULL, NULL, &resp);
        assert(resp.result == RES_OK);
        assert(le_ldf32(resp.data + 0) == 0.50f && le_ldf32(resp.data + 4) == 160.0f);

        // Cmd 206: SendVibrationValues (batch Left + Right)
        uint64_t hb_ga = GUEST_LO + 0x2000ull;
        uint64_t vb_ga = GUEST_LO + 0x2100ull;
        g_st32(hb_ga + 0, 0x00002004u);
        g_st32(hb_ga + 4, 0x00012004u);
        g_stf32(vb_ga + 0,  0.80f); g_stf32(vb_ga + 4,  100.0f);
        g_stf32(vb_ga + 8,  0.00f); g_stf32(vb_ga + 12, 320.0f);
        g_stf32(vb_ga + 16, 0.80f); g_stf32(vb_ga + 20, 100.0f);
        g_stf32(vb_ga + 24, 0.00f); g_stf32(vb_ga + 28, 320.0f);
        HleIpcBuf hb = { hb_ga, 8u };
        HleIpcBuf vb = { vb_ga, 32u };
        g_mock_time_ns += 40000000ull;
        call_hid_ipc(206, NULL, 0, &hb, &vb, &resp);
        assert(resp.result == RES_OK);
        assert(wiiu_rumble_get(0x00002004u).low_amp == 0.80f);
        assert(wiiu_rumble_get(0x00012004u).low_amp == 0.80f);

        // Cmd 204 (PermitVibration = 0) -> stops motor; Cmd 205 -> 0
        clear_evs();
        in[0] = 0u;
        call_hid_ipc(204, in, 1, NULL, NULL, &resp);
        assert(resp.result == RES_OK && count_evs(EV_VPAD_STOP) == 1);
        call_hid_ipc(205, NULL, 0, NULL, NULL, &resp);
        assert(resp.result == RES_OK && resp.data[0] == 0u);

        // Re-permit
        in[0] = 1u;
        call_hid_ipc(204, in, 1, NULL, NULL, &resp);
        call_hid_ipc(205, NULL, 0, NULL, NULL, &resp);
        assert(resp.result == RES_OK && resp.data[0] == 1u);
    }
    puts("PASS 7: End-to-end hid IPC cmds 200, 201, 202, 203, 204, 205, 206, 211 verified");

    // Verify zero locks leaked
    for (int i = 0; i < g_mutex_next; i++) {
        assert(g_mutexes[i].locked == 0);
    }
    puts("ALL WII U RUMBLE DRIVER TESTS PASSED!");
    return 0;
}
"""


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="acnh-wiiu-rumble-") as tmp:
        t = Path(tmp)
        (t / "vpad").mkdir()
        (t / "padscore").mkdir()
        (t / "vpad" / "input.h").write_text(MOCK_VPAD_H, encoding="utf-8")
        (t / "padscore" / "wpad.h").write_text(MOCK_WPAD_H, encoding="utf-8")
        (t / "padscore" / "kpad.h").write_text(MOCK_KPAD_H, encoding="utf-8")

        harness = t / "harness.c"
        harness.write_text(HARNESS_C, encoding="utf-8")

        input_o = t / "input_wiiu.o"
        time_o = t / "time_acc_am.o"
        harness_o = t / "harness.o"
        exe = t / "test_wiiu_rumble"

        common = [
            "cc",
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            "-Wno-unused-function",
            "-Wno-sign-compare",
            f"-I{t}",
            f"-I{INC_DIR}",
        ]

        # Compile real input_wiiu.c with -D__WIIU__ (full Wii U VPAD/KPAD/WPAD driver)
        subprocess.run(
            common + ["-D__WIIU__", "-c", str(INPUT_C), "-o", str(input_o)],
            check=True,
        )
        # Compile real time_acc_am.c (hid IPC cmds 200..211)
        subprocess.run(
            common + ["-c", str(TIME_ACC_AM_C), "-o", str(time_o)],
            check=True,
        )
        # Compile harness with -D__WIIU__
        subprocess.run(
            common + ["-D__WIIU__", "-c", str(harness), "-o", str(harness_o)],
            check=True,
        )
        subprocess.run(
            ["cc", str(input_o), str(time_o), str(harness_o), "-lm", "-o", str(exe)],
            check=True,
        )
        subprocess.run([str(exe)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
