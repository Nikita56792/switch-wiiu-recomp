#!/usr/bin/env python3
"""Tier-1 Host Verification Suite for Wii U GamePad NFC / amiibo (runtime/services/nfc_wiiu.c).

Compiles the real production runtime/services/nfc_wiiu.c with -DNFC_WIIU_TEST_MOCK and tests:
  1. Packed Wii U nn::nfp struct sizes/offsets (_Static_assert)
  2. TagInfo, RomInfo->ModelInfo (real ACNH AmiiboData.bcsv IDs), CommonInfo, RegisterInfo (UTF-16BE->UTF-8)
  3. Full ACNH IPC scan lifecycle: Initialize -> ListDevices -> GetNpadId(0x20) -> StartDetection ->
     TagFound -> GetTagInfo -> Mount(Amiibo, Rom) -> GetModelInfo -> TagRemoved -> StopDetection -> 2nd scan
  4. Application area create/open/read/write/flush/recreate + optional Restore=NULL safety (Cemu parity)
  5. Wii U Result -> Switch Module 115 error code mapping (NotAmiibo, Corrupted, NeedRetry, AppAreaMissing)
  6. Missing nn_nfp.rpl offline fallback (0 aborts; cmd 0/1/19/20/23 always RES_OK)
  7. ProcUI foreground release + background safety + foreground re-init recovery + no lock-order inversion
"""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

HARNESS_C = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFC_WIIU_TEST_MOCK 1

#include "hle_registry.h"
#include "wiiu_platform.h"

// ---- Minimal guest memory & runtime mocks matching runtime/include/*.h ----
static uint8_t g_test_guest[0x10000];
uint8_t *g_guest_arena = g_test_guest;
uint8_t *g_guest_base  = NULL;
size_t   g_guest_arena_size = sizeof(g_test_guest);

static bool g_mock_fg = true;
bool wiiu_platform_in_foreground(void) { return g_mock_fg; }

static int g_mtx_depth = 0;
struct WiiuMutex { int dummy; };
static struct WiiuMutex g_dummy_mtx;
struct WiiuMutex *wiiu_mutex_create(void) { return &g_dummy_mtx; }
void wiiu_mutex_destroy(struct WiiuMutex *m) { (void)m; }
void wiiu_mutex_lock(struct WiiuMutex *m) { (void)m; g_mtx_depth++; }
bool wiiu_mutex_trylock(struct WiiuMutex *m) { (void)m; g_mtx_depth++; return true; }
void wiiu_mutex_unlock(struct WiiuMutex *m) { (void)m; assert(g_mtx_depth > 0); g_mtx_depth--; }
void wiiu_log(const char *fmt, ...) { (void)fmt; }

static uint32_t g_next_ev = 0x100u;
static uint32_t g_sig_counts[16];
uint32_t hle_event_create(bool init) { (void)init; return g_next_ev++; }
void hle_event_signal(uint32_t h) {
    // CRITICAL lock-order invariant: s_nfc_mtx MUST be unlocked before signaling Horizon events!
    assert(g_mtx_depth == 0);
    if (h >= 0x100u && h < 0x110u) g_sig_counts[h - 0x100u]++;
}
void hle_event_clear(uint32_t h) { (void)h; }

static HleServiceHandler g_reg_root_fn = NULL;
static HleService        g_iuser_svc;

void hle_register_ipc_service(const char *name, HleServiceHandler fn) {
    if (strcmp(name, "nfp:user") == 0) g_reg_root_fn = fn;
}
HleService *hle_service_new(const char *name, HleServiceHandler fn, void *state) {
    g_iuser_svc.name    = name;
    g_iuser_svc.handler = fn;
    g_iuser_svc.state   = state;
    g_iuser_svc.refs    = 1;
    return &g_iuser_svc;
}
void hle_ipc_return_object(HleIpcResp *resp, HleService *s) {
    resp->objects[resp->nobjects++] = s;
}

// Include production runtime/services/nfc_wiiu.c directly!
#include "services/nfc_wiiu.c"

// ---- Mock Wii U nn_nfp.rpl backend ----
static uint32_t g_mock_state = WIIU_NFP_STATE_UNINITIALIZED;
static int      g_init_calls = 0, g_fin_calls = 0, g_start_calls = 0, g_stop_calls = 0;
static int      g_mount_rom_calls = 0, g_mount_ram_calls = 0, g_unmount_calls = 0;
static int32_t  g_next_mount_rc = 0, g_next_tag_rc = 0, g_next_rom_rc = 0;
static WiiuNfpTagInfo      g_mock_tag;
static WiiuNfpRomInfo      g_mock_rom;
static WiiuNfpCommonInfo   g_mock_common;
static WiiuNfpRegisterInfo g_mock_reg;
static uint8_t  g_mock_app_area[NFP_APP_AREA_SIZE];
static uint32_t g_mock_app_access_id = 0;
static bool     g_mock_app_exists = false;
static bool     g_mock_app_opened = false;
static int      g_flush_calls = 0;

static int32_t mock_init(void) { g_init_calls++; g_mock_state = WIIU_NFP_STATE_INITIALIZED; return 0; }
static int32_t mock_fin(void)  { g_fin_calls++;  g_mock_state = WIIU_NFP_STATE_UNINITIALIZED; return 0; }
static uint32_t mock_get_state(void) { return g_mock_state; }
static int32_t mock_start(void) { g_start_calls++; g_mock_state = WIIU_NFP_STATE_SEARCHING; return 0; }
static int32_t mock_stop(void)  { g_stop_calls++;  g_mock_state = WIIU_NFP_STATE_INITIALIZED; return 0; }
static int32_t mock_mount_rom(void) {
    g_mount_rom_calls++;
    if (g_next_mount_rc < 0) return g_next_mount_rc;
    g_mock_state = WIIU_NFP_STATE_MOUNTED_ROM;
    return 0;
}
static int32_t mock_mount(void) {
    g_mount_ram_calls++;
    if (g_next_mount_rc < 0) return g_next_mount_rc;
    g_mock_state = WIIU_NFP_STATE_MOUNTED;
    return 0;
}
static int32_t mock_unmount(void) {
    g_unmount_calls++;
    g_mock_state = WIIU_NFP_STATE_FOUND;
    return 0;
}
static int32_t mock_get_tag(WiiuNfpTagInfo *out) {
    if (g_next_tag_rc < 0) return g_next_tag_rc;
    *out = g_mock_tag;
    return 0;
}
static int32_t mock_get_rom(WiiuNfpRomInfo *out) {
    if (g_next_rom_rc < 0) return g_next_rom_rc;
    *out = g_mock_rom;
    return 0;
}
static int32_t mock_get_common(WiiuNfpCommonInfo *out) { *out = g_mock_common; return 0; }
static int32_t mock_get_reg(WiiuNfpRegisterInfo *out)  { *out = g_mock_reg; return 0; }
static int32_t mock_open_app(uint32_t aid) {
    if (!g_mock_app_exists) return (int32_t)(0xC0000000u | 0x10400u); // APP_AREA_MISSING
    if (aid != g_mock_app_access_id) return (int32_t)(0xC0000000u | 0x11300u); // ACCESS_ID_MISMATCH
    g_mock_app_opened = true;
    return 0;
}
static int32_t mock_read_app(void *buf, uint32_t sz) {
    if (!g_mock_app_opened) return (int32_t)(0xC0000000u | 0x06400u);
    memcpy(buf, g_mock_app_area, sz);
    return 0;
}
static int32_t mock_write_app(const void *buf, uint32_t sz, const WiiuNfpTagId *tid) {
    if (!g_mock_app_opened || !tid || tid->size != 7u) return (int32_t)(0xC0000000u | 0x06400u);
    memcpy(g_mock_app_area, buf, sz);
    return 0;
}
static int32_t mock_create_app(const WiiuNfpAppAreaCreateInfo *ci) {
    if (g_mock_app_exists) return (int32_t)(0xC0000000u | 0x10e00u);
    g_mock_app_exists    = true;
    g_mock_app_opened    = true;
    g_mock_app_access_id = ci->access_id;
    memset(g_mock_app_area, 0, sizeof g_mock_app_area);
    memcpy(g_mock_app_area, ci->data, ci->size);
    return 0;
}
static int32_t mock_delete_app(void) { g_mock_app_exists = false; g_mock_app_opened = false; return 0; }
static int32_t mock_flush(void) { g_flush_calls++; return 0; }

static void install_mock_ops(bool enable_hw) {
    memset(&s_ops, 0, sizeof s_ops);
    s_rpl_tried        = false;
    s_rpl_ok           = false;
    s_wiiu_nfp_inited  = 0u;
    s_logical_state    = 0;
    s_fallback_dev_st  = SW_NFP_DEV_INITIALIZED;
    s_last_dev_state   = SW_NFP_DEV_INITIALIZED;
    s_has_cached_tag_id = false;
    memset(s_nfp_evs, 0, sizeof s_nfp_evs);
    memset(g_sig_counts, 0, sizeof g_sig_counts);
    g_mock_state = WIIU_NFP_STATE_UNINITIALIZED;
    g_init_calls = g_fin_calls = g_start_calls = g_stop_calls = 0;
    g_mount_rom_calls = g_mount_ram_calls = g_unmount_calls = 0;
    g_next_mount_rc = g_next_tag_rc = g_next_rom_rc = 0;
    g_mock_app_exists = g_mock_app_opened = false;
    g_flush_calls = 0;
    if (enable_hw) {
        s_ops.initialize        = mock_init;
        s_ops.finalize          = mock_fin;
        s_ops.get_nfp_state     = mock_get_state;
        s_ops.start_detection   = mock_start;
        s_ops.stop_detection    = mock_stop;
        s_ops.mount             = mock_mount;
        s_ops.mount_rom         = mock_mount_rom;
        s_ops.unmount           = mock_unmount;
        s_ops.get_tag_info      = mock_get_tag;
        s_ops.get_rom_info      = mock_get_rom;
        s_ops.get_common_info   = mock_get_common;
        s_ops.get_register_info = mock_get_reg;
        s_ops.open_app_area     = mock_open_app;
        s_ops.read_app_area     = mock_read_app;
        s_ops.write_app_area    = mock_write_app;
        s_ops.create_app_area   = mock_create_app;
        s_ops.delete_app_area   = mock_delete_app;
        s_ops.flush             = mock_flush;
        s_ops.restore           = NULL; // Cemu parity: Restore absent!
    }
}

static void call_iuser(uint32_t cmd, const uint8_t *in_raw, uint32_t in_sz,
                       uint64_t a_addr, uint64_t a_sz,
                       uint64_t c_addr, uint64_t c_sz,
                       HleIpcResp *resp) {
    HleIpcReq req;
    memset(&req, 0, sizeof req);
    memset(resp, 0, sizeof *resp);
    req.cmd       = cmd;
    req.data      = in_raw;
    req.data_size = in_sz;
    if (a_sz) { req.na = 1; req.a[0].addr = GUEST_LO + a_addr; req.a[0].size = a_sz; }
    if (c_sz) { req.nc = 1; req.c[0].addr = GUEST_LO + c_addr; req.c[0].size = c_sz; }
    g_iuser_svc.handler(&g_iuser_svc, &req, resp);
    assert(g_mtx_depth == 0);
}

int main(void) {
    g_guest_base = g_test_guest - GUEST_LO;
    svc_nfc_register();
    assert(g_reg_root_fn != NULL);
    HleIpcReq root_req = {0};
    HleIpcResp root_resp = {0};
    g_reg_root_fn(NULL, &root_req, &root_resp);
    assert(root_resp.nobjects == 1 && root_resp.objects[0] == &g_iuser_svc);

    // ------------------------------------------------------------------
    // 1. Test missing nn_nfp.rpl offline fallback (NEVER aborts nnSdk!)
    // ------------------------------------------------------------------
    install_mock_ops(false);
    HleIpcResp r;
    call_iuser(0, NULL, 0, 0, 0, 0, 0, &r); assert(r.result == RES_OK);
    call_iuser(19, NULL, 0, 0, 0, 0, 0, &r); assert(r.result == RES_OK && le_ld32(r.data) == 1u);
    call_iuser(23, NULL, 0, 0, 0, 0, 0, &r); assert(r.result == RES_OK && r.ncopy == 1);
    call_iuser(2, NULL, 0, 0, 0, 0x100, 8, &r);
    assert(r.result == RES_OK && le_ld32(r.data) == 1u && le_ld64(g_test_guest + 0x100) == NFP_GAMEPAD_HANDLE);
    uint8_t h_in[16];
    le_st64(h_in, NFP_GAMEPAD_HANDLE);
    call_iuser(21, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK && le_ld32(r.data) == 0x20u);
    call_iuser(3, h_in, 8, 0, 0, 0, 0, &r);  assert(r.result == RES_OK);
    call_iuser(20, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK && le_ld32(r.data) == SW_NFP_DEV_SEARCHING_FOR_TAG);
    call_iuser(4, h_in, 8, 0, 0, 0, 0, &r);  assert(r.result == RES_OK);
    call_iuser(20, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK && le_ld32(r.data) == SW_NFP_DEV_INITIALIZED);
    call_iuser(1, NULL, 0, 0, 0, 0, 0, &r);  assert(r.result == RES_OK);
    printf("[PASS] 1. Offline fallback (missing nn_nfp.rpl) satisfies all nnSdk non-abort contracts\n");

    // ------------------------------------------------------------------
    // 2. Full ACNH amiibo scan sequence (Isabelle Winter 018100 / 024B)
    // ------------------------------------------------------------------
    install_mock_ops(true);
    memset(&g_mock_tag, 0, sizeof g_mock_tag);
    g_mock_tag.id.size = 7u;
    const uint8_t uid7[7] = { 0x04, 0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6 };
    memcpy(g_mock_tag.id.uid, uid7, 7u);
    g_mock_tag.technology = 0u; // NFC_TECHNOLOGY_A -> Switch 1 (TypeA)
    g_mock_tag.tag_type   = 2u; // Type2Tag -> Switch 2

    memset(&g_mock_rom, 0, sizeof g_mock_rom);
    g_mock_rom.character_id[0]    = 0x01u;
    g_mock_rom.character_id[1]    = 0x81u;
    g_mock_rom.character_id[2]    = 0x00u;
    g_mock_rom.series_id          = 0x05u; // Animal Crossing
    g_mock_rom.numbering_id_be[0] = 0x02u; // 0x024B big-endian (Isabelle Winter in AmiiboData.bcsv)
    g_mock_rom.numbering_id_be[1] = 0x4Bu;
    g_mock_rom.figure_type        = 0x00u; // Figure

    // Boot Frame 1: Initialize must NOT touch nn_nfp.rpl yet (strictly lazy!)
    call_iuser(0, NULL, 0, 0, 0, 0, 0, &r); assert(r.result == RES_OK);
    assert(g_init_calls == 0);
    call_iuser(17, h_in, 8, 0, 0, 0, 0, &r); uint32_t ev_act = r.copy_handles[0];
    call_iuser(18, h_in, 8, 0, 0, 0, 0, &r); uint32_t ev_deact = r.copy_handles[0];
    assert(g_init_calls == 0);

    // Player opens Nook Stop -> StartDetection lazily initializes nn_nfp.rpl
    call_iuser(3, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK);
    assert(g_init_calls == 1 && g_start_calls == 1);
    call_iuser(20, h_in, 8, 0, 0, 0, 0, &r); assert(le_ld32(r.data) == SW_NFP_DEV_SEARCHING_FOR_TAG);

    // Tap Isabelle amiibo on GamePad NFC -> TagFound + activate event edge
    g_mock_state = WIIU_NFP_STATE_FOUND;
    call_iuser(20, h_in, 8, 0, 0, 0, 0, &r); assert(le_ld32(r.data) == SW_NFP_DEV_TAG_FOUND);
    assert(g_sig_counts[ev_act - 0x100u] == 1u);

    // GetTagInfo -> verify uuid/len swap + LE protocol/tag_type
    call_iuser(13, h_in, 8, 0, 0, 0x200, 0x58, &r); assert(r.result == RES_OK);
    assert(memcmp(g_test_guest + 0x200, uid7, 7u) == 0);
    assert(g_test_guest[0x20A] == 7u);
    assert(le_ld32(g_test_guest + 0x220) == 1u); // TypeA
    assert(le_ld32(g_test_guest + 0x224) == 2u); // Type2Tag

    // ACNH calls Mount(h, model=0 Amiibo, target=1 Rom) -> MountRom()
    le_st64(h_in + 0, NFP_GAMEPAD_HANDLE);
    le_st32(h_in + 8, 0u);  // Amiibo
    le_st32(h_in + 12, 1u); // Rom
    call_iuser(5, h_in, 16, 0, 0, 0, 0, &r); assert(r.result == RES_OK);
    assert(g_mount_rom_calls == 1 && g_mount_ram_calls == 0);
    call_iuser(20, h_in, 8, 0, 0, 0, 0, &r); assert(le_ld32(r.data) == SW_NFP_DEV_TAG_MOUNTED);

    // GetModelInfo -> verify character_id raw BE + numbering_id LE (matches ACNH 0x01bd3820!)
    call_iuser(16, h_in, 8, 0, 0, 0x300, 0x40, &r); assert(r.result == RES_OK);
    assert(g_test_guest[0x300] == 0x01u && g_test_guest[0x301] == 0x81u && g_test_guest[0x302] == 0x00u);
    assert(g_test_guest[0x303] == 0x05u);
    assert(le_ld16(g_test_guest + 0x304) == 0x024Bu); // LE 4B 02!
    assert(g_test_guest[0x306] == 0x00u);

    // Tag removed -> deactivate event edge + StopDetection + 2nd amiibo card (#001 Isabelle 018100/0044)
    g_mock_state = WIIU_NFP_STATE_REMOVED;
    call_iuser(20, h_in, 8, 0, 0, 0, 0, &r); assert(le_ld32(r.data) == SW_NFP_DEV_TAG_REMOVED);
    assert(g_sig_counts[ev_deact - 0x100u] == 1u);
    call_iuser(4, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK && g_stop_calls == 1);

    g_mock_rom.numbering_id_be[0] = 0x00u;
    g_mock_rom.numbering_id_be[1] = 0x44u;
    g_mock_rom.figure_type        = 0x01u; // Card
    call_iuser(3, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK);
    g_mock_state = WIIU_NFP_STATE_FOUND;
    call_iuser(5, h_in, 16, 0, 0, 0, 0, &r); assert(r.result == RES_OK);
    call_iuser(16, h_in, 8, 0, 0, 0x300, 0x40, &r); assert(r.result == RES_OK);
    assert(le_ld16(g_test_guest + 0x304) == 0x0044u && g_test_guest[0x306] == 0x01u);
    printf("[PASS] 2. Full ACNH scan + MountRom + real AmiiboData.bcsv ModelInfo + 2nd card rescan\n");

    // ------------------------------------------------------------------
    // 3. CommonInfo, RegisterInfo (UTF-16BE ASCII + Japanese -> UTF-8), & AppArea
    // ------------------------------------------------------------------
    memset(&g_mock_common, 0, sizeof g_mock_common);
    g_mock_common.last_write_date.year_be[0] = 0x07u; g_mock_common.last_write_date.year_be[1] = 0xEAu; // 2026
    g_mock_common.last_write_date.month = 11u; // Dec (0-based -> 12)
    g_mock_common.last_write_date.day   = 14u; // 15th (0-based -> 15)
    g_mock_common.writes_be[0] = 0x00u; g_mock_common.writes_be[1] = 0x07u;
    g_mock_common.figure_version = 1u;
    g_mock_common.app_area_size_be[0] = 0x00u; g_mock_common.app_area_size_be[1] = 0xD8u;
    call_iuser(15, h_in, 8, 0, 0, 0x400, 0x40, &r); assert(r.result == RES_OK);
    assert(le_ld16(g_test_guest + 0x400) == 2026u && g_test_guest[0x402] == 12u && g_test_guest[0x403] == 15u);
    assert(le_ld16(g_test_guest + 0x404) == 7u && g_test_guest[0x406] == 1u && le_ld32(g_test_guest + 0x408) == 0xD8u);

    memset(&g_mock_reg, 0, sizeof g_mock_reg);
    // "Aしずえ" = U+0041, U+3057, U+305A, U+3048 (UTF-16BE)
    const uint16_t u16_name[5] = { 0x0041u, 0x3057u, 0x305Au, 0x3048u, 0x0000u };
    for (int i = 0; i < 5; i++) {
        g_mock_reg.name_utf16be[i * 2]     = (uint8_t)(u16_name[i] >> 8);
        g_mock_reg.name_utf16be[i * 2 + 1] = (uint8_t)(u16_name[i] & 0xFFu);
    }
    g_mock_reg.font_region = 0u;
    g_mock_reg.register_date.year_be[0] = 0x07u; g_mock_reg.register_date.year_be[1] = 0xE4u; // 2020
    g_mock_reg.register_date.month = 2u; g_mock_reg.register_date.day = 19u; // March 20, 2020
    call_iuser(14, h_in, 8, 0, 0, 0x500, 0x100, &r); assert(r.result == RES_OK);
    assert(le_ld16(g_test_guest + 0x558) == 2020u && g_test_guest[0x55A] == 3u && g_test_guest[0x55B] == 20u);
    assert(strcmp((const char *)(g_test_guest + 0x55C), "A\xE3\x81\x97\xE3\x81\x9A\xE3\x81\x88") == 0);

    // AppArea create -> open -> write -> read -> flush + Restore=NULL safety
    uint8_t app_in[12];
    le_st64(app_in + 0, NFP_GAMEPAD_HANDLE);
    le_st32(app_in + 8, 0x12345678u);
    memset(g_test_guest + 0x600, 0x5Au, 0xD8u);
    call_iuser(7, app_in, 12, 0, 0, 0, 0, &r); assert(r.result == NFP_RES_APP_AREA_NOT_FOUND);
    call_iuser(12, app_in, 12, 0x600, 0xD8u, 0, 0, &r); assert(r.result == RES_OK);
    call_iuser(7, app_in, 12, 0, 0, 0, 0, &r); assert(r.result == RES_OK);
    call_iuser(8, h_in, 8, 0, 0, 0x700, 0xD8u, &r); assert(r.result == RES_OK && le_ld32(r.data) == 0xD8u);
    assert(g_test_guest[0x700] == 0x5Au && g_test_guest[0x7D7] == 0x5Au);
    memset(g_test_guest + 0x600, 0xA5u, 0xD8u);
    call_iuser(9, h_in, 8, 0x600, 0xD8u, 0, 0, &r); assert(r.result == RES_OK);
    call_iuser(10, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK && g_flush_calls == 1);
    call_iuser(11, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == NFP_RES_NEED_RETRY); // Restore==NULL
    printf("[PASS] 3. CommonInfo, RegisterInfo (UTF-16BE->UTF-8), AppArea CRUD, & Restore=NULL\n");

    // ------------------------------------------------------------------
    // 4. Error mapping & ProcUI foreground release / re-init recovery
    // ------------------------------------------------------------------
    g_next_mount_rc = (int32_t)(0xC0000000u | 0x0c800u); // INVALID_TAG -> NotAmiibo
    call_iuser(5, h_in, 16, 0, 0, 0, 0, &r); assert(r.result == NFP_RES_NOT_AMIIBO);
    g_next_mount_rc = (int32_t)(0xC0000000u | 0x5db00u); // FATAL -> Corrupted
    call_iuser(5, h_in, 16, 0, 0, 0, 0, &r); assert(r.result == NFP_RES_DATA_CORRUPTED);
    g_next_mount_rc = (int32_t)(0xC0000000u | 0x06400u); // INVALID_STATE -> NeedRetry
    call_iuser(5, h_in, 16, 0, 0, 0, 0, &r); assert(r.result == NFP_RES_NEED_RETRY);
    g_next_mount_rc = 0;

    // Simulate HOME Menu ProcUI release while scanning -> cleanly stops & finalizes nn_nfp
    g_mock_fg = false;
    nfc_wiiu_release_foreground();
    assert(g_fin_calls == 1 && s_wiiu_nfp_inited == 0u);
    // Calls while backgrounded never poke hardware and never abort
    call_iuser(20, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK);
    assert(g_init_calls == 1);
    // Return to foreground -> next StartDetection cleanly re-initializes nn_nfp!
    g_mock_fg = true;
    call_iuser(3, h_in, 8, 0, 0, 0, 0, &r); assert(r.result == RES_OK && g_init_calls == 2);
    nfc_wiiu_shutdown();
    assert(g_fin_calls == 2 && s_wiiu_nfp_inited == 0u);
    printf("[PASS] 4. Error mapping & ProcUI foreground release / re-acquire / shutdown\n");

    printf("ALL NFC AMIIBO TESTS PASSED!\n");
    return 0;
}
'''

def main() -> None:
    with tempfile.TemporaryDirectory(prefix="test_nfc_amiibo_") as td:
        src = Path(td) / "test_nfc_amiibo.c"
        exe = Path(td) / "test_nfc_amiibo"
        src.write_text(HARNESS_C, encoding="utf-8")
        subprocess.run(
            [
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-function",
                f"-I{ROOT / 'runtime/include'}",
                f"-I{ROOT / 'runtime'}",
                str(src), "-o", str(exe),
            ],
            check=True,
        )
        subprocess.run([str(exe)], check=True)

if __name__ == "__main__":
    main()
