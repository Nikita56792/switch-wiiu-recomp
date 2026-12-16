// Core Horizon OS services for acnh-wiiu:
//  - time:u / time:a / time:s (Cafe OS OSGetTime() / OSTicksToCalendarTime())
//  - acc:u0 (default local islander account)
//  - appletOE (CRITICAL: reports Handheld 720p mode -> ACNH natively renders 720p, saving massive MEM1/MEM2 & GPU fillrate!)
//  - apm, lm, hid, hid:sys, set, set:sys, caps:su, caps:u, aoc:u
// 100% Big-Endian safe guest/IPC serialization.
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef __WIIU__
#include <coreinit/time.h>
#include <coreinit/userconfig.h>
#include <coreinit/mcp.h>
#endif

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"

// ============================================================================
// 0. System Language & Region (Wii U UC + MCP -> Horizon set / appletOE)
// ============================================================================
static char         g_sys_lang_code[16]     = "en-US";
static char         g_desired_lang_code[16] = "en-US";
static uint32_t     g_sys_region_code       = 1u; // 0=JPN, 1=USA, 2=EUR, 3=AUS, 4=HTK, 5=CHN
static volatile int g_locale_state          = 0;  // 0=uninit, 1=initing, 2=ready

#ifdef __WIIU__
// CRITICAL: IOS IPC requires 64-byte alignment in MEM2 (never unaligned stack locals!).
static UCSysConfig        s_cfg  __attribute__((aligned(64)));
static uint32_t           s_val  __attribute__((aligned(64)));
static MCPSysProdSettings s_prod __attribute__((aligned(64)));
#endif

static void set_locale_strings(const char *sys_lang, const char *desired_lang, uint32_t region) {
    snprintf(g_sys_lang_code, sizeof g_sys_lang_code, "%.8s", sys_lang);
    snprintf(g_desired_lang_code, sizeof g_desired_lang_code, "%.8s", desired_lang);
    g_sys_region_code = region;
}

static void init_system_locale_once(void) {
    if (__atomic_load_n(&g_locale_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (!__atomic_compare_exchange_n(&g_locale_state, &expected, 1, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        while (__atomic_load_n(&g_locale_state, __ATOMIC_ACQUIRE) != 2) {
            // Wait for initializing thread to complete.
        }
        return;
    }

#ifdef __WIIU__
    uint32_t cafe_lang = 1u; // Default: English
    UCHandle uch = UCOpen();
    if (uch >= 0) {
        memset(&s_cfg, 0, sizeof s_cfg);
        s_val = 1u;
        memcpy(s_cfg.name, "cafe.language", sizeof("cafe.language"));
        s_cfg.access   = 0x777u;
        s_cfg.dataType = UC_DATATYPE_UNSIGNED_INT;
        s_cfg.dataSize = 4u;
        s_cfg.data     = &s_val;
        if (UCReadSysConfig(uch, 1u, &s_cfg) == UC_ERROR_OK && s_cfg.error == UC_ERROR_OK) {
            cafe_lang = s_val;
        }
        UCClose(uch);
    }

    uint32_t mcp_region = (uint32_t)MCP_REGION_USA;
    MCPError mcp = MCP_Open();
    if (mcp >= 0) {
        memset(&s_prod, 0, sizeof s_prod);
        if (MCP_GetSysProdSettings(mcp, &s_prod) == 0) {
            uint32_t area = (uint32_t)s_prod.product_area;
            if (area == 0u) area = (uint32_t)s_prod.game_region;
            if (area != 0u) mcp_region = area;
        }
        MCP_Close(mcp);
    }

    switch (cafe_lang) {
    case 0u: // Japanese
        set_locale_strings("ja", "ja", 0u);
        break;
    case 1u: // English
        if (mcp_region == (uint32_t)MCP_REGION_EUROPE) {
            set_locale_strings("en-GB", "en-GB", 2u);
        } else {
            set_locale_strings("en-US", "en-US", 1u);
        }
        break;
    case 2u: // French
        if (mcp_region == (uint32_t)MCP_REGION_USA) {
            set_locale_strings("fr-CA", "fr-CA", 1u);
        } else {
            set_locale_strings("fr", "fr", 2u);
        }
        break;
    case 3u: // German
        set_locale_strings("de", "de", 2u);
        break;
    case 4u: // Italian
        set_locale_strings("it", "it", 2u);
        break;
    case 5u: // Spanish
        if (mcp_region == (uint32_t)MCP_REGION_USA) {
            set_locale_strings("es-419", "es-419", 1u);
        } else {
            set_locale_strings("es", "es", 2u);
        }
        break;
    case 6u: // Simplified Chinese
        set_locale_strings("zh-Hans", "zh-Hans", 5u);
        break;
    case 7u: // Korean
        set_locale_strings("ko", "ko", 4u);
        break;
    case 8u: // Dutch
        set_locale_strings("nl", "nl", 2u);
        break;
    case 9u: // Portuguese (ACNH v1.0.0 has no Message/*_EUpt or USpt -> fall back desired to en-GB/en-US)
        if (mcp_region == (uint32_t)MCP_REGION_EUROPE) {
            set_locale_strings("pt", "en-GB", 2u);
        } else {
            set_locale_strings("pt", "en-US", 1u);
        }
        break;
    case 10u: // Russian
        set_locale_strings("ru", "ru", 2u);
        break;
    case 11u: // Traditional Chinese
        set_locale_strings("zh-Hant", "zh-Hant", 4u);
        break;
    default:
        set_locale_strings("en-US", "en-US", 1u);
        break;
    }

    LOG("[lang] Wii U cafe.language=%u mcp_region=0x%x -> set=%s desired=%s region=%u\n",
        (unsigned)cafe_lang, (unsigned)mcp_region,
        g_sys_lang_code, g_desired_lang_code, (unsigned)g_sys_region_code);
#else
    const char *env_lang = getenv("ACNH_LANG");
    if (!env_lang || !env_lang[0]) env_lang = "en-US";
    const char *sys_lang = env_lang;
    const char *des_lang = env_lang;
    uint32_t region = 1u;

    if (strcmp(env_lang, "ja") == 0) {
        region = 0u;
    } else if (strcmp(env_lang, "en-GB") == 0 || strcmp(env_lang, "fr") == 0 ||
               strcmp(env_lang, "de") == 0    || strcmp(env_lang, "it") == 0 ||
               strcmp(env_lang, "es") == 0    || strcmp(env_lang, "nl") == 0 ||
               strcmp(env_lang, "ru") == 0) {
        region = 2u;
    } else if (strcmp(env_lang, "ko") == 0 || strcmp(env_lang, "zh-Hant") == 0 ||
               strcmp(env_lang, "zh-TW") == 0) {
        region = 4u;
    } else if (strcmp(env_lang, "zh-Hans") == 0 || strcmp(env_lang, "zh-CN") == 0) {
        region = 5u;
    } else if (strcmp(env_lang, "pt") == 0 || strcmp(env_lang, "pt-BR") == 0) {
        des_lang = "en-US";
        region = 1u;
    }

    set_locale_strings(sys_lang, des_lang, region);
    LOG("[lang] Wii U cafe.language=host mcp_region=0x0 -> set=%s desired=%s region=%u\n",
        g_sys_lang_code, g_desired_lang_code, (unsigned)g_sys_region_code);
#endif

    __atomic_store_n(&g_locale_state, 2, __ATOMIC_RELEASE);
}

const char *svc_get_desired_language_code(void) {
    init_system_locale_once();
    return g_desired_lang_code;
}

// ============================================================================
// 1. Default Islander Account (acc:u0)
// ============================================================================
uint8_t g_user_id[16] = {
    0x41, 0x43, 0x4E, 0x48, 0x57, 0x69, 0x69, 0x55,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01
};

static void acc_write_uid_list(HleIpcReq *req) {
    HleIpcBuf *b = ipc_out_buf(req, 0);
    if (!b || !b->addr) return;
    g_zero(b->addr, (size_t)b->size);
    if (b->size >= 16) g_write(b->addr, g_user_id, 16);
}

static void acc_profile_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: case 1: { // Get / GetBase -> ProfileBase (0x38 bytes)
        memset(resp->data, 0, 0x38);
        memcpy(resp->data, g_user_id, 16);
        le_st64(resp->data + 16, 1600000000ull);
        memcpy(resp->data + 24, "Islander", 9);
        ipc_resp_size(resp, 0x38);
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (req->cmd == 0 && b && b->addr) g_zero(b->addr, (size_t)b->size);
        break;
    }
    case 10: case 11:
        ipc_out_u32(resp, 0, 0u);
        break;
    default:
        break;
    }
}

static void acc_manager_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: break;
    case 1: ipc_out_u64(resp, 0, 0x1234567890ABCDEFull); break;
    default: ipc_resp_size(resp, 0x10); break;
    }
}

static void acc_u0_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: ipc_out_i32(resp, 0, 1); break; // GetUserCount
    case 1: ipc_out_u8(resp, 0, (req->data_size >= 16 && memcmp(req->data, g_user_id, 16) == 0) ? 1u : 0u); break;
    case 2: case 3: case 141: acc_write_uid_list(req); break;
    case 4: case 51: memcpy(resp->data, g_user_id, 16); ipc_resp_size(resp, 16); break;
    case 5: hle_ipc_return_object(resp, hle_service_new("IProfile", acc_profile_handler, NULL)); break;
    case 50: case 150: ipc_out_u8(resp, 0, 0u); break;
    case 100: case 140: break;
    case 101: hle_ipc_return_object(resp, hle_service_new("IManagerForApplication", acc_manager_handler, NULL)); break;
    default: ipc_resp_size(resp, 0x10); break;
    }
}

// ============================================================================
// 2. time:u / time:a / time:s (Cafe OS OSGetTime + OSTicksToCalendarTime)
// ============================================================================
// Cafe OS OSGetTime() epoch is Jan 1, 2000 00:00:00 (946684800 seconds after Unix epoch 1970).
#define WIIU_EPOCH_UNIX_OFFSET 946684800ll

static const uint8_t kClockUuid[16] = {
    0x41, 0x43, 0x4E, 0x48, 0x54, 0x69, 0x6D, 0x65,
    0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08
};

static int64_t steady_seconds(void) {
    return (int64_t)(wiiu_switch_ticks() / 19200000ull);
}

static int64_t utc_to_unix_sec(int32_t year, int32_t mon, int32_t mday,
                               int32_t hour, int32_t min, int32_t sec);
static void unix_sec_to_utc(int64_t unix_sec, int32_t *out_year, int32_t *out_mon,
                            int32_t *out_mday, int32_t *out_hour, int32_t *out_min,
                            int32_t *out_sec, int32_t *out_wday, int32_t *out_yday);

static int64_t unix_now_sec(void) {
#ifdef __WIIU__
    OSTime t = OSGetTime();
    OSCalendarTime cal;
    memset(&cal, 0, sizeof cal);
    OSTicksToCalendarTime(t, &cal);
    int32_t yr = cal.tm_year;
    int32_t mo = cal.tm_mon + 1;
    int32_t md = cal.tm_mday;
    int32_t hr = cal.tm_hour;
    int32_t mn = cal.tm_min;
    int32_t sc = cal.tm_sec;
    static bool s_logged = false;
    if (!s_logged) {
        s_logged = true;
        LOG("[time] Cafe OS calendar: %04d-%02d-%02d %02d:%02d:%02d (OSTime=%lld, hz=%u)\n",
            yr, mo, md, hr, mn, sc, (long long)t, (unsigned)OSTimerClockSpeed);
    }
    // ACNH EventFlowQueryIsGamePlayTime (0x01411a20) requires year in [2000..2060];
    // guard against dead Wii U CMOS battery or clock skew.
    if (yr < 2000 || yr > 2060) yr = 2026;
    if (mo < 1 || mo > 12) mo = 3;
    if (md < 1 || md > 31) md = 20;
    if (hr < 0 || hr > 23) hr = 12;
    if (mn < 0 || mn > 59) mn = 0;
    if (sc < 0 || sc > 59) sc = 0;
    return utc_to_unix_sec(yr, mo, md, hr, mn, sc);
#else
    int64_t now = (int64_t)time(NULL);
    int32_t yr = 2026, mo = 3, md = 20, hr = 12, mn = 0, sc = 0, wd = 0, yd = 0;
    unix_sec_to_utc(now, &yr, &mo, &md, &hr, &mn, &sc, &wd, &yd);
    if (yr < 2000 || yr > 2060) yr = 2026;
    if (mo < 1 || mo > 12) mo = 3;
    if (md < 1 || md > 31) md = 20;
    if (hr < 0 || hr > 23) hr = 12;
    if (mn < 0 || mn > 59) mn = 0;
    if (sc < 0 || sc > 59) sc = 0;
    return utc_to_unix_sec(yr, mo, md, hr, mn, sc);
#endif
}

// Exact proleptic Gregorian civil calendar <-> Unix seconds (works for all years including pre-2000 birthdays & >2038).
static void unix_sec_to_utc(int64_t unix_sec, int32_t *out_year, int32_t *out_mon,
                            int32_t *out_mday, int32_t *out_hour, int32_t *out_min,
                            int32_t *out_sec, int32_t *out_wday, int32_t *out_yday) {
    int64_t days = unix_sec / 86400ll;
    int64_t rem  = unix_sec % 86400ll;
    if (rem < 0) { rem += 86400ll; days -= 1ll; }

    int64_t z   = days + 719468ll;
    int64_t era = (z >= 0 ? z : z - 146096ll) / 146097ll;
    uint32_t doe = (uint32_t)(z - era * 146097ll);
    uint32_t yoe = (doe - doe / 1460u + doe / 36524u - doe / 146096u) / 365u;
    int64_t y    = (int64_t)yoe + era * 400ll;
    uint32_t doy = doe - (365u * yoe + yoe / 4u - yoe / 100u);
    uint32_t mp  = (5u * doy + 2u) / 153u;
    uint32_t d   = doy - (153u * mp + 2u) / 5u + 1u;
    uint32_t m   = mp < 10u ? mp + 3u : mp - 9u;
    if (m <= 2u) y += 1ll;

    bool leap = ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
    static const int kMonOff[12] = {0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334};
    int32_t yday = kMonOff[m - 1u] + (int32_t)(d - 1u) + ((m > 2u && leap) ? 1 : 0);
    int64_t wd   = (days + 4ll) % 7ll;
    if (wd < 0) wd += 7ll;

    *out_year = (int32_t)y;
    *out_mon  = (int32_t)m;
    *out_mday = (int32_t)d;
    *out_hour = (int32_t)(rem / 3600ll);
    *out_min  = (int32_t)((rem % 3600ll) / 60ll);
    *out_sec  = (int32_t)(rem % 60ll);
    *out_wday = (int32_t)wd;
    *out_yday = yday;
}

static int64_t utc_to_unix_sec(int32_t year, int32_t mon, int32_t mday,
                               int32_t hour, int32_t min, int32_t sec) {
    int64_t y = year;
    int32_t m = mon < 1 ? 1 : (mon > 12 ? 12 : mon);
    int32_t d = mday < 1 ? 1 : (mday > 31 ? 31 : mday);
    if (m <= 2) y -= 1ll;
    int64_t era = (y >= 0 ? y : y - 399ll) / 400ll;
    uint32_t yoe = (uint32_t)(y - era * 400ll);
    uint32_t mp  = (uint32_t)(m > 2 ? m - 3 : m + 9);
    uint32_t doy = (153u * mp + 2u) / 5u + (uint32_t)d - 1u;
    uint32_t doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    int64_t days = era * 146097ll + (int64_t)doe - 719468ll;
    return days * 86400ll + (int64_t)hour * 3600ll + (int64_t)min * 60ll + (int64_t)sec;
}

static void write_sys_clock_ctx(uint8_t *p) {
    int64_t steady = steady_seconds();
    le_st64(p + 0x00, (uint64_t)(unix_now_sec() - steady));
    le_st64(p + 0x08, (uint64_t)steady);
    memcpy(p + 0x10, kClockUuid, 16);
}

static void calendar_fill_le(uint8_t *o, int64_t unix_sec) {
    memset(o, 0, 0x20);
    int32_t yr = 2020, mo = 3, md = 20, hr = 12, mn = 0, sc = 0, wd = 5, yd = 79;
    unix_sec_to_utc(unix_sec, &yr, &mo, &md, &hr, &mn, &sc, &wd, &yd);
    le_st16(o + 0, (uint16_t)yr);
    o[2] = (uint8_t)mo;
    o[3] = (uint8_t)md;
    o[4] = (uint8_t)hr;
    o[5] = (uint8_t)mn;
    o[6] = (uint8_t)sc;
    le_st32(o + 8,  (uint32_t)wd);
    le_st32(o + 12, (uint32_t)yd);
    memcpy(o + 16, "UTC", 4);
    le_st32(o + 24, 0u);
    le_st32(o + 28, 0u);
}

static void fill_clock_snapshot_le(uint8_t *o, uint8_t type) {
    memset(o, 0, 0xD0);
    int64_t now = unix_now_sec();
    write_sys_clock_ctx(o + 0x00);
    write_sys_clock_ctx(o + 0x20);
    le_st64(o + 0x40, (uint64_t)now);
    le_st64(o + 0x48, (uint64_t)now);
    uint8_t cal[0x20];
    calendar_fill_le(cal, now);
    memcpy(o + 0x50, cal, 8);
    memcpy(o + 0x58, cal, 8);
    memcpy(o + 0x60, cal + 8, 0x18);
    memcpy(o + 0x78, cal + 8, 0x18);
    le_st64(o + 0x90, (uint64_t)steady_seconds());
    memcpy(o + 0x98, kClockUuid, 16);
    memcpy(o + 0xA8, "UTC", 4);
    o[0xCC] = 0;
    o[0xCD] = type;
}

static uint32_t g_sys_clock_ev;

static void sys_clock_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: ipc_out_i64(resp, 0, unix_now_sec()); break;
    case 2: write_sys_clock_ctx(resp->data); ipc_resp_size(resp, 0x20); break;
    case 4: // GetOperationEventReadableHandle
        if (!g_sys_clock_ev) g_sys_clock_ev = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_sys_clock_ev;
        break;
    default: break;
    }
}

static void steady_clock_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0) {
        ipc_out_i64(resp, 0, steady_seconds());
        memcpy(resp->data + 8, kClockUuid, 16);
        ipc_resp_size(resp, 0x18);
    } else {
        ipc_out_i64(resp, 0, 0);
    }
}

static void timezone_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0:
        memset(resp->data, 0, 0x24);
        memcpy(resp->data, "UTC", 4);
        ipc_resp_size(resp, 0x24);
        break;
    case 4: { // LoadTimeZoneRule
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size) g_zero(b->addr, (size_t)b->size);
        break;
    }
    case 100: case 101:
        calendar_fill_le(resp->data, ipc_in_i64(req, 0));
        ipc_resp_size(resp, 0x20);
        break;
    case 200: case 201: { // ToPosixTime / ToPosixTimeWithMyRule (UTC, handles pre-2000 birthdays & >2038)
        int32_t yr = (int32_t)(int16_t)le_ld16(req->data + 0);
        int32_t mo = (int32_t)req->data[2];
        int32_t md = (int32_t)req->data[3];
        int32_t hr = (int32_t)req->data[4];
        int32_t mn = (int32_t)req->data[5];
        int32_t sc = (int32_t)req->data[6];
        int64_t unix_t = utc_to_unix_sec(yr, mo, md, hr, mn, sc);
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 8) g_st64(b->addr, (uint64_t)unix_t);
        ipc_out_u32(resp, 0, 1u);
        break;
    }
    default:
        ipc_resp_size(resp, 0x10);
        break;
    }
}

static uint32_t g_time_shmem_handle;
static uint64_t g_time_shmem_ga;

static void time_static_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: case 1: case 4: case 5:
        hle_ipc_return_object(resp, hle_service_new("ISystemClock", sys_clock_handler, NULL));
        break;
    case 2:
        hle_ipc_return_object(resp, hle_service_new("ISteadyClock", steady_clock_handler, NULL));
        break;
    case 3:
        hle_ipc_return_object(resp, hle_service_new("ITimeZoneService", timezone_handler, NULL));
        break;
    case 20: { // GetSharedMemoryNativeHandle
        if (!g_time_shmem_handle) {
            g_time_shmem_handle = hle_shmem_create(0x1000, &g_time_shmem_ga);
            if (g_time_shmem_ga) {
                uint8_t *m = (uint8_t *)g_ptr(g_time_shmem_ga);
                memset(m, 0, 0x1000);
                le_st32(m + 0x00, 0);
                le_st64(m + 0x08, 0);
                memcpy(m + 0x10, kClockUuid, 16);
                le_st32(m + 0x38, 0);
                write_sys_clock_ctx(m + 0x40);
                le_st32(m + 0x80, 0);
                write_sys_clock_ctx(m + 0x88);
                le_st32(m + 0xC8, 0);
                m[0xCC] = 0;
            }
        }
        resp->copy_handles[resp->ncopy++] = g_time_shmem_handle;
        break;
    }
    case 100: case 101:
        ipc_out_u8(resp, 0, 0u);
        break;
    case 400: case 401: {
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 0xD0) {
            uint8_t snap[0xD0];
            fill_clock_snapshot_le(snap, ipc_in_u8(req, 0));
            g_write(b->addr, snap, 0xD0);
        }
        break;
    }
    default:
        ipc_resp_size(resp, 0x10);
        break;
    }
}

static void hle_time_std_user_now(Cpu *c) {
    if (c->x[0]) g_st64(c->x[0], (uint64_t)unix_now_sec());
    c->x[0] = RES_OK;
}

static void hle_time_get_device_location_name(Cpu *c) {
    if (c->x[0] >= GUEST_LO && c->x[0] + 0x24ull <= GUEST_HI) {
        g_zero(c->x[0], 0x24u);
        g_write(c->x[0], "UTC", 4u);
    }
    c->x[0] = RES_OK;
}

static void hle_time_load_tz_rule(Cpu *c) {
    // TimeZoneRule is 0x4000 bytes; zero-init is valid when ToCalendarTime is HLE'd to UTC.
    if (c->x[0] >= GUEST_LO && c->x[0] + 0x4000ull <= GUEST_HI) {
        g_zero(c->x[0], 0x4000u);
    }
    c->x[0] = RES_OK;
}

static void hle_time_to_calendar(Cpu *c) {
    // nn::time::ToCalendarTime(CalendarTime *out_cal, CalendarAdditionalInfo *out_add,
    //                          const PosixTime &posix, [const TimeZoneRule &rule])
    uint64_t cal_ga   = c->x[0];
    uint64_t add_ga   = c->x[1];
    uint64_t posix_ga = c->x[2];
    int64_t posix = (posix_ga >= GUEST_LO && posix_ga + 8ull <= GUEST_HI)
                  ? (int64_t)g_ld64(posix_ga) : unix_now_sec();
    uint8_t buf[0x20];
    calendar_fill_le(buf, posix);
    if (cal_ga >= GUEST_LO && cal_ga + 8ull <= GUEST_HI) {
        g_write(cal_ga, buf, 8u);
    }
    if (add_ga >= GUEST_LO && add_ga + 0x18ull <= GUEST_HI) {
        g_write(add_ga, buf + 8, 0x18u);
    }
    c->x[0] = RES_OK;
}

static void hle_time_to_calendar_in_utc(Cpu *c) {
    // CalendarTime nn::time::ToCalendarTimeInUtc(const PosixTime &posix)
    // Returns 8-byte CalendarTime packed in x0 (year:16, mon:8, day:8, hr:8, min:8, sec:8, pad:8).
    uint64_t posix_ga = c->x[0];
    int64_t posix = (posix_ga >= GUEST_LO && posix_ga + 8ull <= GUEST_HI)
                  ? (int64_t)g_ld64(posix_ga) : unix_now_sec();
    int32_t yr = 2026, mo = 3, md = 20, hr = 12, mn = 0, sc = 0, wd = 5, yd = 79;
    unix_sec_to_utc(posix, &yr, &mo, &md, &hr, &mn, &sc, &wd, &yd);
    uint64_t packed = (uint64_t)(uint16_t)yr
                    | ((uint64_t)(uint8_t)mo << 16)
                    | ((uint64_t)(uint8_t)md << 24)
                    | ((uint64_t)(uint8_t)hr << 32)
                    | ((uint64_t)(uint8_t)mn << 40)
                    | ((uint64_t)(uint8_t)sc << 48);
    c->x[0] = packed;
}

static void hle_time_to_posix_from_utc(Cpu *c) {
    // PosixTime nn::time::ToPosixTimeFromUtc(const CalendarTime &cal)
    uint64_t cal_ga = c->x[0];
    if (cal_ga >= GUEST_LO && cal_ga + 8ull <= GUEST_HI) {
        int32_t yr = (int32_t)(int16_t)g_ld16(cal_ga + 0ull);
        int32_t mo = (int32_t)(int8_t)g_ld8(cal_ga + 2ull);
        int32_t md = (int32_t)(int8_t)g_ld8(cal_ga + 3ull);
        int32_t hr = (int32_t)(int8_t)g_ld8(cal_ga + 4ull);
        int32_t mn = (int32_t)(int8_t)g_ld8(cal_ga + 5ull);
        int32_t sc = (int32_t)(int8_t)g_ld8(cal_ga + 6ull);
        c->x[0] = (uint64_t)utc_to_unix_sec(yr, mo, md, hr, mn, sc);
    } else {
        c->x[0] = (uint64_t)unix_now_sec();
    }
}

// ============================================================================
// 3. appletOE (Handheld 720p mode!), apm, lm
// ============================================================================
#define AM_NO_MESSAGE MAKE_RESULT(128, 3)
#define AM_NO_DATA    MAKE_RESULT(128, 2)

static uint32_t g_am_msg_ev;
static uint32_t g_am_msgs[8];
static int      g_am_msg_cnt;
static bool     g_am_preselected_popped;

static void am_init_once(void) {
    if (g_am_msg_ev) return;
    g_am_msg_ev = hle_event_create(true);
    g_am_msgs[g_am_msg_cnt++] = 15u; // FocusStateChanged
}

static uint32_t g_am_ev13;
static uint32_t g_am_ev61;
static uint32_t g_am_self_ev9;
static uint32_t g_am_app_ev130;
static uint32_t g_am_app_ev140;

static void am_common_state_getter(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: resp->copy_handles[resp->ncopy++] = g_am_msg_ev; break;
    case 1: // ReceiveMessage
        if (g_am_msg_cnt > 0) {
            ipc_out_u32(resp, 0, g_am_msgs[0]);
            memmove(g_am_msgs, g_am_msgs + 1, (size_t)(--g_am_msg_cnt) * 4u);
            if (g_am_msg_cnt == 0) hle_event_clear(g_am_msg_ev);
        } else {
            resp->result = AM_NO_MESSAGE;
        }
        break;
    // CRITICAL WII U OPTIMIZATION:
    // Report Handheld Mode (0) and 1280x720 default display resolution so ACNH natively
    // allocates 720p render targets instead of 1080p (huge MEM1/MEM2 & GX2 fillrate win!).
    case 5: ipc_out_u8(resp, 0, 0u); break;  // GetOperationMode: 0 = Handheld (720p!)
    case 6: ipc_out_u32(resp, 0, 0u); break; // GetPerformanceMode: 0 = Normal (Handheld)
    case 8: ipc_out_u8(resp, 0, 0u); break;  // GetBootMode
    case 9: ipc_out_u8(resp, 0, 1u); break;  // GetCurrentFocusState: InFocus
    case 13:
        if (!g_am_ev13) g_am_ev13 = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_am_ev13;
        break;
    case 61:
        if (!g_am_ev61) g_am_ev61 = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_am_ev61;
        break;
    case 60: // GetDefaultDisplayResolution -> 1280x720
        ipc_out_i32(resp, 0, 1280);
        ipc_out_i32(resp, 4, 720);
        break;
    default:
        break;
    }
}

static void am_self_controller(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: LOG("[am] Exit requested\n"); fs_wiiu_flush_saves(); break;
    case 9:
        if (!g_am_self_ev9) g_am_self_ev9 = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_am_self_ev9;
        break;
    case 40: ipc_out_u64(resp, 0, 1ull); break; // CreateManagedDisplayLayer
    case 69: ipc_out_u8(resp, 0, 0u); break;
    default: ipc_resp_size(resp, 0x10); break;
    }
}

static void am_window_controller(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 1) ipc_out_u64(resp, 0, 0x1234ull); // GetAppletResourceUserId
}

static void am_generic_ok(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s; (void)req;
    ipc_resp_size(resp, 0x10);
}

typedef struct {
    uint8_t *data;
    uint64_t size;
    int      refs;
} AmStorage;

static void am_storage_close(HleService *s) {
    AmStorage *st = (AmStorage *)s->state;
    if (!st) return;
    s->state = NULL;
    if (__atomic_sub_fetch(&st->refs, 1, __ATOMIC_ACQ_REL) <= 0) {
        free(st->data);
        free(st);
    }
}

static void am_storage_accessor(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    AmStorage *st = (AmStorage *)s->state;
    if (!st) return;
    switch (req->cmd) {
    case 0: ipc_out_i64(resp, 0, (int64_t)st->size); break;
    case 10: { // Write
        int64_t off = ipc_in_i64(req, 0);
        HleIpcBuf *a = ipc_in_buf(req, 0);
        if (a && a->addr && off >= 0 && (uint64_t)off < st->size) {
            uint64_t n = a->size;
            if ((uint64_t)off + n > st->size) n = st->size - (uint64_t)off;
            g_read(st->data + off, a->addr, (size_t)n);
        }
        break;
    }
    case 11: { // Read
        int64_t off = ipc_in_i64(req, 0);
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && off >= 0 && (uint64_t)off < st->size) {
            uint64_t n = b->size;
            if ((uint64_t)off + n > st->size) n = st->size - (uint64_t)off;
            g_write(b->addr, st->data + off, (size_t)n);
        }
        break;
    }
    default: break;
    }
}

static void am_storage_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    if (req->cmd == 0) {
        AmStorage *st = (AmStorage *)s->state;
        if (st) __atomic_add_fetch(&st->refs, 1, __ATOMIC_RELAXED);
        HleService *acc = hle_service_new("IStorageAccessor", am_storage_accessor, st);
        if (acc) acc->on_close = am_storage_close;
        hle_ipc_return_object(resp, acc);
    }
}

static HleService *am_new_storage(const void *data, uint64_t size) {
    AmStorage *st = (AmStorage *)calloc(1, sizeof *st);
    st->data = (uint8_t *)calloc(1, (size_t)(size ? size : 1));
    st->size = size;
    st->refs = 1;
    if (data && size) memcpy(st->data, data, (size_t)size);
    HleService *svc = hle_service_new("IStorage", am_storage_handler, st);
    if (svc) svc->on_close = am_storage_close;
    return svc;
}

static void am_app_functions(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 1: // PopLaunchParameter(kind)
        if (ipc_in_u32(req, 0) == 2u && !g_am_preselected_popped) {
            uint8_t p[0x88];
            memset(p, 0, sizeof p);
            le_st32(p + 0, 0xC79497CAu);
            le_st32(p + 4, 1u);
            memcpy(p + 8, g_user_id, 16);
            g_am_preselected_popped = true;
            hle_ipc_return_object(resp, am_new_storage(p, sizeof p));
        } else {
            resp->result = AM_NO_DATA;
        }
        break;
    case 20: ipc_out_u64(resp, 0, 0ull); break; // EnsureSaveData
    case 21: { // GetDesiredLanguage
        const char *lang = svc_get_desired_language_code();
        size_t len = strlen(lang);
        if (len > 8u) len = 8u;
        memset(resp->data, 0, 8);
        memcpy(resp->data, lang, len);
        ipc_resp_size(resp, 8);
        break;
    }
    case 23: // GetDisplayVersion
        memset(resp->data, 0, 0x10);
        memcpy(resp->data, "1.0.0", 6);
        ipc_resp_size(resp, 0x10);
        break;
    case 40: ipc_out_u8(resp, 0, 0u); break; // NotifyRunning
    case 130:
        if (!g_am_app_ev130) g_am_app_ev130 = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_am_app_ev130;
        break;
    case 140:
        if (!g_am_app_ev140) g_am_app_ev140 = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_am_app_ev140;
        break;
    default: ipc_resp_size(resp, 0x10); break;
    }
}

static void am_app_proxy(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    static const struct { uint32_t cmd; const char *name; HleServiceHandler fn; } kSubs[] = {
        {0,    "ICommonStateGetter",        am_common_state_getter},
        {1,    "ISelfController",           am_self_controller},
        {2,    "IWindowController",         am_window_controller},
        {3,    "IAudioController",          am_generic_ok},
        {4,    "IDisplayController",        am_generic_ok},
        {10,   "IProcessWindingController", am_generic_ok},
        {11,   "ILibraryAppletCreator",     am_generic_ok},
        {20,   "IApplicationFunctions",     am_app_functions},
        {1000, "IDebugFunctions",           am_generic_ok},
    };
    for (unsigned i = 0; i < sizeof(kSubs) / sizeof(kSubs[0]); i++) {
        if (kSubs[i].cmd == req->cmd) {
            hle_ipc_return_object(resp, hle_service_new(kSubs[i].name, kSubs[i].fn, NULL));
            return;
        }
    }
}

static void applet_oe_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    am_init_once();
    if (req->cmd == 0) {
        hle_ipc_return_object(resp, hle_service_new("IApplicationProxy", am_app_proxy, NULL));
    }
}

static void apm_session_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 1) ipc_out_u32(resp, 0, 0x00020003u); // Handheld normal perf config
}

static void apm_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0) hle_ipc_return_object(resp, hle_service_new("apm:ISession", apm_session_handler, NULL));
    else if (req->cmd == 1) ipc_out_u32(resp, 0, 0u);
}

static void lm_logger_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s; (void)resp;
    if (req->cmd != 0) return;
    HleIpcBuf *b = ipc_in_buf(req, 0);
    if (!b || !b->addr || b->size <= 0x18) return;
    const uint8_t *p = (const uint8_t *)g_cptr(b->addr);
    const uint8_t *end = p + b->size;
    p += 0x18;
    char line[512];
    int n = 0;
    while (p + 2 <= end) {
        uint8_t key = p[0], len = p[1];
        p += 2;
        if (p + len > end) break;
        if (key == 2 || key == 4 || key == 5 || key == 6 || key == 7) {
            n += snprintf(line + n, sizeof(line) - (size_t)n, "%s%.*s", n ? " | " : "", (int)len, (const char *)p);
            if (n >= (int)sizeof(line) - 1) break;
        }
        p += len;
    }
    if (n > 0) LOG("[lm] %s\n", line);
}

static void lm_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0) hle_ipc_return_object(resp, hle_service_new("lm:ILogger", lm_logger_handler, NULL));
}

// ============================================================================
// 4. hid, hid:sys, set, set:sys, caps:su, caps:u, aoc:u
// ============================================================================
static uint32_t g_hid_shmem_handle;
static uint64_t g_hid_shmem_ga;

static void hid_applet_resource(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0) {
        if (!g_hid_shmem_handle) g_hid_shmem_handle = hle_shmem_create(0x40000, &g_hid_shmem_ga);
        resp->copy_handles[resp->ncopy++] = g_hid_shmem_handle;
    }
}

static void hid_active_vibration_list(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s; (void)req;
    // Cmd 0: ActivateVibrationDevice(VibrationDeviceHandle) -> RES_OK
    resp->result = RES_OK;
}

static uint32_t g_hid_ev40;
static uint32_t g_hid_ev106;

static void hid_service_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: hle_ipc_return_object(resp, hle_service_new("IAppletResource", hid_applet_resource, NULL)); break;
    case 40:
        if (!g_hid_ev40) g_hid_ev40 = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_hid_ev40;
        break;
    case 106:
        if (!g_hid_ev106) g_hid_ev106 = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_hid_ev106;
        break;
    case 101: ipc_out_u32(resp, 0, 0x1Fu); break; // GetSupportedNpadStyleSet
    case 121: ipc_out_i64(resp, 0, 0); break;     // GetNpadJoyHoldType
    case 129: ipc_out_i64(resp, 0, 0); break;     // GetNpadHandheldActivationMode
    case 200: { // GetVibrationDeviceInfo
        memset(resp->data, 0, 0x10);
        ipc_out_u32(resp, 0, 1u); // VibrationDeviceType::LinearResonantActuator
        int side = (req->data_size >= 4u) ? wiiu_rumble_side(ipc_in_u32(req, 0)) : -1;
        uint32_t pos = (side >= 0) ? ((side == 0) ? 1u : 2u) : 0u;
        ipc_out_u32(resp, 4, pos); // VibrationDevicePosition: 0=None, 1=Left, 2=Right
        ipc_resp_size(resp, 0x10);
        break;
    }
    case 201: { // SendVibrationValue
        if (req->data_size < 20) { resp->result = 0xD401; break; }
        uint32_t h = ipc_in_u32(req, 0);
        WiiuRumbleValue v = {
            ipc_in_f32(req, 4), ipc_in_f32(req, 8),
            ipc_in_f32(req, 12), ipc_in_f32(req, 16)
        };
        wiiu_rumble_send(h, &v);
        break;
    }
    case 202: { // GetActualVibrationValue
        if (req->data_size < 4) { resp->result = 0xD401; break; }
        WiiuRumbleValue v = wiiu_rumble_get(ipc_in_u32(req, 0));
        ipc_out_f32(resp, 0, v.low_amp);
        ipc_out_f32(resp, 4, v.low_hz);
        ipc_out_f32(resp, 8, v.high_amp);
        ipc_out_f32(resp, 12, v.high_hz);
        break;
    }
    case 203: // CreateActiveVibrationDeviceList -> IActiveVibrationDeviceList
        hle_ipc_return_object(resp, hle_service_new("IActiveVibrationDeviceList", hid_active_vibration_list, NULL));
        break;
    case 204:
        if (req->data_size >= 1u) wiiu_rumble_permit((ipc_in_u8(req, 0) & 1u) != 0);
        break;
    case 205: ipc_out_u8(resp, 0, wiiu_rumble_permitted() ? 1u : 0u); break;
    case 206: { // SendVibrationValues
        HleIpcBuf *hb = ipc_in_buf(req, 0), *vb = ipc_in_buf(req, 1);
        if (!hb || !vb || !hb->addr || !vb->addr || (hb->size % 4u) || (vb->size % 16u)) {
            resp->result = 0xD401;
            break;
        }
        uint64_t n = hb->size / 4u;
        if (n > vb->size / 16u) n = vb->size / 16u;
        if (n > 64) n = 64;
        for (uint64_t i = 0; i < n; i++) {
            uint32_t h = g_ld32(hb->addr + i * 4u);
            uint64_t va = vb->addr + i * 16u;
            WiiuRumbleValue v = {g_ldf32(va), g_ldf32(va + 4), g_ldf32(va + 8), g_ldf32(va + 12)};
            wiiu_rumble_send(h, &v);
        }
        break;
    }
    case 211:
        ipc_out_u8(resp, 0, (req->data_size >= 4 && wiiu_rumble_side(ipc_in_u32(req, 0)) >= 0) ? 1u : 0u);
        break;
    default: break;
    }
}

static void hid_sys_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s; (void)req;
    ipc_resp_size(resp, 0x10);
}

static const char *const kLanguages[] = {
    "ja", "en-US", "fr", "de", "it", "es", "zh-CN", "ko", "nl",
    "pt", "ru", "zh-TW", "en-GB", "fr-CA", "es-419", "zh-Hans", "zh-Hant", "pt-BR"
};
#define NLANG 18

static uint64_t pack_lang_code_le(const char *s) {
    uint8_t b[8] = {0};
    size_t n = strlen(s);
    if (n > 8) n = 8;
    memcpy(b, s, n);
    return le_ld64(b);
}

static void set_language_list(HleIpcReq *req, HleIpcResp *resp, int max_n) {
    HleIpcBuf *b = ipc_out_buf(req, 0);
    int n = 0;
    if (b && b->addr) {
        for (; n < max_n && n < NLANG && (uint64_t)(n + 1) * 8u <= b->size; n++) {
            g_st64(b->addr + (uint64_t)n * 8u, pack_lang_code_le(kLanguages[n]));
        }
    }
    ipc_out_i32(resp, 0, n);
}

static void set_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0:
        init_system_locale_once();
        ipc_out_u64(resp, 0, pack_lang_code_le(g_sys_lang_code));
        break;
    case 1: set_language_list(req, resp, 15); break;
    case 2: {
        uint32_t idx = ipc_in_u32(req, 0);
        ipc_out_u64(resp, 0, idx < NLANG ? pack_lang_code_le(kLanguages[idx]) : 0ull);
        break;
    }
    case 3: ipc_out_i32(resp, 0, 15); break;
    case 4:
        init_system_locale_once();
        ipc_out_u32(resp, 0, g_sys_region_code);
        break;
    case 5: set_language_list(req, resp, NLANG); break;
    case 6: ipc_out_i32(resp, 0, NLANG); break;
    case 8: ipc_out_u8(resp, 0, 0u); break;
    default: ipc_resp_size(resp, 0x10); break;
    }
}

static void set_sys_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 3: case 4: { // GetFirmwareVersion(2)
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 0x100) {
            uint8_t v[0x100];
            memset(v, 0, sizeof v);
            v[0] = 9; v[1] = 2; v[2] = 0;
            v[4] = 9; v[5] = 2; v[6] = 0;
            memcpy(v + 0x68, "9.2.0", 6);
            memcpy(v + 0x80, "9.2.0-1.0", 10);
            g_write(b->addr, v, sizeof v);
        }
        break;
    }
    case 23: ipc_out_u32(resp, 0, 0u); break; // ColorSetId: BasicWhite
    default: ipc_resp_size(resp, 0x10); break;
    }
}

static void caps_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 32: break; // SetShimLibraryVersion
    case 201: case 203: case 205: case 210:
        memset(resp->data, 0, 0x20);
        le_st64(resp->data, 1280ull * 720ull * 4ull);
        ipc_resp_size(resp, 0x20);
        break;
    default:
        break;
    }
}

static uint32_t g_aoc_ev8;

static void aoc_u_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 2: case 3: ipc_out_u32(resp, 0, 0u); break; // No DLC
    case 5: ipc_out_u64(resp, 0, 0x01006F8002327000ull); break; // ACNH AOC base ID
    case 8:
        if (!g_aoc_ev8) g_aoc_ev8 = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_aoc_ev8;
        break;
    default: ipc_resp_size(resp, 0x10); break;
    }
}

void svc_time_acc_am_register(void) {
    init_system_locale_once();

    hle_register_ipc_service("time:u",   time_static_handler);
    hle_register_ipc_service("time:a",   time_static_handler);
    hle_register_ipc_service("time:s",   time_static_handler);
    hle_register_ipc_service("acc:u0",   acc_u0_handler);
    hle_register_ipc_service("appletOE", applet_oe_handler);
    hle_register_ipc_service("apm",      apm_handler);
    hle_register_ipc_service("lm",       lm_handler);
    hle_register_ipc_service("hid",      hid_service_handler);
    hle_register_ipc_service("hid:sys",  hid_sys_handler);
    hle_register_ipc_service("set",      set_handler);
    hle_register_ipc_service("set:sys",  set_sys_handler);
    hle_register_ipc_service("caps:su",  caps_handler);
    hle_register_ipc_service("caps:u",   caps_handler);
    hle_register_ipc_service("aoc:u",    aoc_u_handler);

    // Direct HLE for nn::time clock & calendar conversions (prevents uninitialized TimeZoneRule garbage in utc_offset_seconds!)
    hle_register("_ZN2nn4time23StandardUserSystemClock14GetCurrentTimeEPNS0_9PosixTimeE", hle_time_std_user_now);
    hle_register("_ZN2nn4time25AdjustableUserSystemClock14GetCurrentTimeEPNS0_9PosixTimeE", hle_time_std_user_now);
    hle_register("_ZN2nn4time26StandardNetworkSystemClock14GetCurrentTimeEPNS0_9PosixTimeE", hle_time_std_user_now);
    hle_register("_ZN2nn4time21GetDeviceLocationNameEPNS0_12LocationNameE", hle_time_get_device_location_name);
    hle_register("_ZN2nn4time16LoadTimeZoneRuleEPNS0_12TimeZoneRuleERKNS0_12LocationNameE", hle_time_load_tz_rule);
    hle_register("_ZN2nn4time14ToCalendarTimeEPNS0_12CalendarTimeEPNS0_22CalendarAdditionalInfoERKNS0_9PosixTimeERKNS0_12TimeZoneRuleE", hle_time_to_calendar);
    hle_register("_ZN2nn4time14ToCalendarTimeEPNS0_12CalendarTimeEPNS0_22CalendarAdditionalInfoERKNS0_9PosixTimeE", hle_time_to_calendar);
    hle_register("_ZN2nn4time19ToCalendarTimeInUtcERKNS0_9PosixTimeE", hle_time_to_calendar_in_utc);
    hle_register("_ZN2nn4time18ToPosixTimeFromUtcERKNS0_12CalendarTimeE", hle_time_to_posix_from_utc);
}
