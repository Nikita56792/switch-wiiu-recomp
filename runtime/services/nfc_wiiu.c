// Horizon OS nfp:user / nfp:IUser service bridged to Wii U GamePad NFC (nn_nfp.rpl).
//
// Design guarantees:
// - Zero boot/gameplay overhead: OSDynLoad_Acquire("nn_nfp.rpl") + nn::nfp::Initialize()
//   are strictly deferred until the first StartDetection() call in foreground.
// - Safe on BOTH real Wii U GamePad NFC AND Cemu (dynamically resolves the 10 core
//   symbols present in both real Cafe OS and Cemu's nn_nfp HLE; optional symbols are
//   NULL-checked; graceful offline fallback if nn_nfp.rpl is missing or init fails).
// - Endian-safe (BE Wii U structs <-> LE Switch CMIF structs, explicit byte helpers).
// - Clean ProcUI foreground release and exit teardown (never pokes Cafe OS NFC while
//   backgrounded, never calls hle_event_signal while holding s_nfc_mtx).
#include "hle_registry.h"
#include "wiiu_platform.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__WIIU__) && !defined(NFC_WIIU_TEST_MOCK)
#include <coreinit/dynload.h>
#endif

// ============================================================================
// Horizon OS nn::nfp Constants & Result Codes (Module 115)
// ============================================================================
#define NFP_MODULE 115u

#define NFP_RES_DEVICE_NOT_FOUND          MAKE_RESULT(NFP_MODULE, 64u)
#define NFP_RES_INVALID_ARGUMENT          MAKE_RESULT(NFP_MODULE, 65u)
#define NFP_RES_NEED_RETRY                MAKE_RESULT(NFP_MODULE, 88u)  // 0x0b073 (ACNH retries 3x)
#define NFP_RES_NEED_REGISTER             MAKE_RESULT(NFP_MODULE, 120u) // 0x0f073
#define NFP_RES_APP_AREA_NOT_FOUND        MAKE_RESULT(NFP_MODULE, 128u) // 0x10073
#define NFP_RES_INVALID_ACCESS_ID         MAKE_RESULT(NFP_MODULE, 136u) // 0x11073
#define NFP_RES_APP_AREA_ALREADY_EXISTS   MAKE_RESULT(NFP_MODULE, 168u) // 0x15073
#define NFP_RES_DATA_CORRUPTED            MAKE_RESULT(NFP_MODULE, 176u) // 0x16073 (ACNH err=2)
#define NFP_RES_NOT_AMIIBO                MAKE_RESULT(NFP_MODULE, 184u) // 0x17073 (ACNH err=1)

#define NFP_GAMEPAD_HANDLE                0x20ull  // Matches Handheld NpadId
#define NFP_HANDHELD_NPAD_ID              0x20u
#define NFP_APP_AREA_SIZE                 0xD8u    // 216 bytes (NTAG215 app area)

// Switch nn::nfp::DeviceState
enum {
    SW_NFP_DEV_INITIALIZED       = 0u,
    SW_NFP_DEV_SEARCHING_FOR_TAG = 1u,
    SW_NFP_DEV_TAG_FOUND         = 2u,
    SW_NFP_DEV_TAG_REMOVED       = 3u,
    SW_NFP_DEV_TAG_MOUNTED       = 4u,
    SW_NFP_DEV_UNAVAILABLE       = 5u,
};

// Wii U nn::nfp::NfpState
enum {
    WIIU_NFP_STATE_UNINITIALIZED = 0u,
    WIIU_NFP_STATE_INITIALIZED   = 1u,
    WIIU_NFP_STATE_SEARCHING     = 2u,
    WIIU_NFP_STATE_FOUND         = 3u,
    WIIU_NFP_STATE_REMOVED       = 4u,
    WIIU_NFP_STATE_MOUNTED       = 5u,
    WIIU_NFP_STATE_UNKNOWN6      = 6u,
    WIIU_NFP_STATE_MOUNTED_ROM   = 7u,
};

// ============================================================================
// Packed Wii U nn::nfp Binary Structs (Big-Endian wire bytes on PPC32)
// ============================================================================
typedef struct __attribute__((packed)) WiiuNfpDate {
    uint8_t year_be[2];
    uint8_t month; // 0..11 per wut nfp_cpp.h (defensively normalized on read)
    uint8_t day;   // 0..30 per wut nfp_cpp.h (defensively normalized on read)
} WiiuNfpDate;
_Static_assert(sizeof(WiiuNfpDate) == 4u, "WiiuNfpDate size");

typedef struct __attribute__((packed)) WiiuNfpTagId {
    uint8_t size;
    uint8_t uid[10];
} WiiuNfpTagId;
_Static_assert(sizeof(WiiuNfpTagId) == 11u, "WiiuNfpTagId size");

typedef struct __attribute__((packed)) WiiuNfpTagInfo {
    WiiuNfpTagId id;              // +0x00 (11B)
    uint8_t      reserved0[0x15]; // +0x0B
    uint8_t      technology;      // +0x20 (0=A, 1=B, 2=F, 6=15693)
    uint8_t      tag_type;        // +0x21 (2=Type2Tag)
    uint8_t      reserved1[0x32]; // +0x22
} WiiuNfpTagInfo;
_Static_assert(sizeof(WiiuNfpTagInfo) == 0x54u, "WiiuNfpTagInfo size");
_Static_assert(offsetof(WiiuNfpTagInfo, technology) == 0x20u, "WiiuNfpTagInfo.technology");
_Static_assert(offsetof(WiiuNfpTagInfo, tag_type) == 0x21u, "WiiuNfpTagInfo.tag_type");

typedef struct __attribute__((packed)) WiiuNfpRomInfo {
    uint8_t character_id[3];      // +0x00 (big-endian 24-bit char ID)
    uint8_t series_id;            // +0x03
    uint8_t numbering_id_be[2];   // +0x04 (big-endian uint16_t)
    uint8_t figure_type;          // +0x06
    uint8_t reserved[0x2F];       // +0x07
} WiiuNfpRomInfo;
_Static_assert(sizeof(WiiuNfpRomInfo) == 0x36u, "WiiuNfpRomInfo size");
_Static_assert(offsetof(WiiuNfpRomInfo, numbering_id_be) == 0x04u, "WiiuNfpRomInfo.numbering_id_be");

typedef struct __attribute__((packed)) WiiuNfpCommonInfo {
    WiiuNfpDate last_write_date;  // +0x00
    uint8_t     writes_be[2];     // +0x04
    uint8_t     character_id[3];  // +0x06
    uint8_t     series_id;        // +0x09
    uint8_t     numbering_id_be[2];// +0x0A
    uint8_t     figure_type;      // +0x0C
    uint8_t     figure_version;   // +0x0D
    uint8_t     app_area_size_be[2];// +0x0E
    uint8_t     reserved[0x30];   // +0x10
} WiiuNfpCommonInfo;
_Static_assert(sizeof(WiiuNfpCommonInfo) == 0x40u, "WiiuNfpCommonInfo size");
_Static_assert(offsetof(WiiuNfpCommonInfo, figure_version) == 0x0Du, "WiiuNfpCommonInfo.figure_version");
_Static_assert(offsetof(WiiuNfpCommonInfo, app_area_size_be) == 0x0Eu, "WiiuNfpCommonInfo.app_area_size_be");

typedef struct __attribute__((packed)) WiiuNfpRegisterInfo {
    uint8_t     mii[0x60];        // +0x00 FFLStoreData
    uint8_t     name_utf16be[22]; // +0x60 11 x uint16_t BE
    uint8_t     font_region;      // +0x76
    uint8_t     country;          // +0x77
    WiiuNfpDate register_date;    // +0x78
    uint8_t     reserved[0x2C];   // +0x7C
} WiiuNfpRegisterInfo;
_Static_assert(sizeof(WiiuNfpRegisterInfo) == 0xA8u, "WiiuNfpRegisterInfo size");
_Static_assert(offsetof(WiiuNfpRegisterInfo, name_utf16be) == 0x60u, "WiiuNfpRegisterInfo.name");
_Static_assert(offsetof(WiiuNfpRegisterInfo, register_date) == 0x78u, "WiiuNfpRegisterInfo.date");

typedef struct WiiuNfpAppAreaCreateInfo {
    uint32_t access_id;           // +0x00 (native PPC32 BE u32)
    void    *data;                // +0x04 (PPC32 4B ptr)
    uint32_t size;                // +0x08 (native PPC32 BE u32)
    uint8_t  reserved[0x30];      // +0x0C
} WiiuNfpAppAreaCreateInfo;
#ifdef __WIIU__
_Static_assert(sizeof(WiiuNfpAppAreaCreateInfo) == 0x3Cu, "WiiuNfpAppAreaCreateInfo size");
_Static_assert(offsetof(WiiuNfpAppAreaCreateInfo, size) == 0x08u, "WiiuNfpAppAreaCreateInfo.size");
#endif

// ============================================================================
// Pure Endian-Safe Conversion Helpers (Tested on Host LE & PPC32 BE)
// ============================================================================
static inline uint16_t nfc_be16(const uint8_t b[2]) {
    return (uint16_t)(((uint16_t)b[0] << 8) | (uint16_t)b[1]);
}

static inline void nfc_convert_date(const WiiuNfpDate *src, uint8_t dst[4]) {
    uint16_t yr = nfc_be16(src->year_be);
    le_st16(dst + 0u, yr);
    if (yr == 0u) {
        dst[2] = 0u;
        dst[3] = 0u;
        return;
    }
    // Wii U wut nfp_cpp.h documents month 0..11, day 0..30; defensively accept 1..12 / 1..31 if >= 12/31.
    uint8_t mo = (src->month < 12u) ? (uint8_t)(src->month + 1u) : 12u;
    uint8_t dy = (src->day < 31u)   ? (uint8_t)(src->day + 1u)   : 31u;
    dst[2] = mo;
    dst[3] = dy;
}

static uint32_t nfc_map_wiiu_state(uint32_t wiiu_state, bool logical_init) {
    switch (wiiu_state) {
    case WIIU_NFP_STATE_UNINITIALIZED:
        return logical_init ? SW_NFP_DEV_INITIALIZED : SW_NFP_DEV_UNAVAILABLE;
    case WIIU_NFP_STATE_INITIALIZED:
        return SW_NFP_DEV_INITIALIZED;
    case WIIU_NFP_STATE_SEARCHING:
        return SW_NFP_DEV_SEARCHING_FOR_TAG;
    case WIIU_NFP_STATE_FOUND:
        return SW_NFP_DEV_TAG_FOUND;
    case WIIU_NFP_STATE_REMOVED:
        return SW_NFP_DEV_TAG_REMOVED;
    case WIIU_NFP_STATE_MOUNTED:
    case WIIU_NFP_STATE_MOUNTED_ROM:
        return SW_NFP_DEV_TAG_MOUNTED;
    case WIIU_NFP_STATE_UNKNOWN6:
    default:
        return SW_NFP_DEV_INITIALIZED;
    }
}

static uint32_t nfc_map_wiiu_result(int32_t res) {
    if (res >= 0) return RES_OK;
    uint32_t desc = (uint32_t)res & 0xFFFFFu;
    switch (desc) {
    case 0x0c800u: // RESULT_INVALID_TAG
    case 0x0ca80u: // RESULT_INVALID_TAG_INFO
        return NFP_RES_NOT_AMIIBO;
    case 0x0e580u: // NO_BACKUPENTRY
    case 0x38880u: // NO_BACKUP_SAVEDATA
    case 0x5db00u: // FATAL
        return NFP_RES_DATA_CORRUPTED;
    case 0x10400u: // APP_AREA_MISSING
        return NFP_RES_APP_AREA_NOT_FOUND;
    case 0x10e00u: // APP_AREA_ALREADY_EXISTS
        return NFP_RES_APP_AREA_ALREADY_EXISTS;
    case 0x11300u: // ACCESS_ID_MISMATCH
        return NFP_RES_INVALID_ACCESS_ID;
    case 0x10900u: // NO_REGISTER_INFO
        return NFP_RES_NEED_REGISTER;
    case 0x06400u: // RESULT_INVALID_STATE
    case 0x3e880u: // SYSTEM_ERROR
    default:
        return NFP_RES_NEED_RETRY;
    }
}

static void nfc_convert_tag_info(const WiiuNfpTagInfo *src, uint8_t dst[0x58]) {
    memset(dst, 0, 0x58u);
    uint8_t uid_len = src->id.size;
    if (uid_len > 10u) uid_len = 10u;
    if (uid_len > 0u) {
        memcpy(dst + 0x00u, src->id.uid, uid_len);
    }
    dst[0x0Au] = uid_len;

    uint32_t proto = 1u; // TypeA default
    switch (src->technology) {
    case 0u: proto = 1u; break; // NFC_TECHNOLOGY_A -> TypeA
    case 1u: proto = 2u; break; // NFC_TECHNOLOGY_B -> TypeB
    case 2u: proto = 4u; break; // NFC_TECHNOLOGY_F -> TypeF
    case 6u: proto = 8u; break; // NFC_TECHNOLOGY_15693 -> Type15693
    default: proto = 1u; break;
    }
    le_st32(dst + 0x20u, proto);

    uint32_t ttype = src->tag_type ? (uint32_t)src->tag_type : 2u; // Type2/NTAG215 default
    le_st32(dst + 0x24u, ttype);
}

static void nfc_convert_rom_to_model_info(const WiiuNfpRomInfo *src, uint8_t dst[0x40]) {
    memset(dst, 0, 0x40u);
    // CharacterId is 3 raw big-endian bytes on BOTH Wii U and Switch (verified vs AmiiboData.bcsv)
    dst[0] = src->character_id[0];
    dst[1] = src->character_id[1];
    dst[2] = src->character_id[2];
    dst[3] = src->series_id;
    // NumberingId is BE u16 on Wii U, LE u16 on Switch (ACNH 0x01bd3820 uses ldrh without rev16)
    le_st16(dst + 4u, nfc_be16(src->numbering_id_be));
    dst[6] = src->figure_type;
}

static void nfc_convert_common_info(const WiiuNfpCommonInfo *src, uint8_t dst[0x40]) {
    memset(dst, 0, 0x40u);
    nfc_convert_date(&src->last_write_date, dst + 0x00u);
    le_st16(dst + 0x04u, nfc_be16(src->writes_be));
    dst[0x06u] = src->figure_version;
    dst[0x07u] = 0u;
    uint16_t aasz = nfc_be16(src->app_area_size_be);
    le_st32(dst + 0x08u, aasz ? (uint32_t)aasz : NFP_APP_AREA_SIZE);
}

static void nfc_convert_register_info(const WiiuNfpRegisterInfo *src, uint8_t dst[0x100]) {
    memset(dst, 0, 0x100u);
    // +0x00..+0x57: Switch CharInfo mii (zeroed; FFLStoreData is incompatible)
    // +0x58..+0x5B: first_write_date
    nfc_convert_date(&src->register_date, dst + 0x58u);
    // +0x5C..+0x85 (42 bytes): UTF-8 NUL-terminated nickname transcoded from up to 10 UTF-16BE units
    uint32_t out_pos = 0u;
    for (uint32_t i = 0u; i < 10u; i++) {
        uint16_t cp = nfc_be16(src->name_utf16be + i * 2u);
        if (cp == 0u) break;
        if (cp < 0x80u) {
            if (out_pos + 1u >= 0x2Au) break;
            dst[0x5Cu + out_pos++] = (uint8_t)cp;
        } else if (cp < 0x800u) {
            if (out_pos + 2u >= 0x2Au) break;
            dst[0x5Cu + out_pos++] = (uint8_t)(0xC0u | (cp >> 6));
            dst[0x5Cu + out_pos++] = (uint8_t)(0x80u | (cp & 0x3Fu));
        } else {
            if (out_pos + 3u >= 0x2Au) break;
            dst[0x5Cu + out_pos++] = (uint8_t)(0xE0u | (cp >> 12));
            dst[0x5Cu + out_pos++] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
            dst[0x5Cu + out_pos++] = (uint8_t)(0x80u | (cp & 0x3Fu));
        }
    }
    dst[0x5Cu + out_pos] = 0u;
    dst[0x86u] = src->font_region;
}

// ============================================================================
// Lazy Dynamic nn_nfp.rpl Backend Function Table (Mockable in Host Tests)
// ============================================================================
typedef struct NfcBackendOps {
    // 10 required core symbols (present on both real Wii U Cafe OS and Cemu)
    int32_t  (*initialize)(void);
    int32_t  (*finalize)(void);
    uint32_t (*get_nfp_state)(void);
    int32_t  (*start_detection)(void);
    int32_t  (*stop_detection)(void);
    int32_t  (*mount)(void);
    int32_t  (*mount_rom)(void);
    int32_t  (*unmount)(void);
    int32_t  (*get_tag_info)(WiiuNfpTagInfo *out);
    int32_t  (*get_rom_info)(WiiuNfpRomInfo *out);
    // Optional symbols (NULL-checked)
    int32_t  (*get_readonly_info)(WiiuNfpRomInfo *out);
    int32_t  (*get_common_info)(WiiuNfpCommonInfo *out);
    int32_t  (*get_register_info)(WiiuNfpRegisterInfo *out);
    int32_t  (*open_app_area)(uint32_t access_id);
    int32_t  (*read_app_area)(void *buf, uint32_t size);
    int32_t  (*write_app_area)(const void *buf, uint32_t size, const WiiuNfpTagId *tag_id);
    int32_t  (*create_app_area)(const WiiuNfpAppAreaCreateInfo *info);
    int32_t  (*delete_app_area)(void);
    int32_t  (*flush)(void);
    int32_t  (*restore)(void);
} NfcBackendOps;

static NfcBackendOps s_ops;
static WiiuMutex    *s_nfc_mtx          = NULL;
static bool          s_rpl_tried        = false;
static bool          s_rpl_ok           = false;
static volatile uint32_t s_wiiu_nfp_inited = 0u; // atomic fast-path for ProcUI release
static int           s_logical_state    = 0;     // 0=NonInit, 1=Init
static uint32_t      s_fallback_dev_st  = SW_NFP_DEV_INITIALIZED;
static uint32_t      s_last_dev_state   = SW_NFP_DEV_INITIALIZED;
static uint32_t      s_nfp_evs[3]       = { 0u, 0u, 0u }; // [0]=activate, [1]=deactivate, [2]=avail
static WiiuNfpTagId  s_cached_tag_id;
static bool          s_has_cached_tag_id = false;
#if defined(__WIIU__) && !defined(NFC_WIIU_TEST_MOCK)
static OSDynLoad_Module s_nfp_rpl       = NULL;
#endif

static inline void nfc_lock(void) {
    if (!s_nfc_mtx) {
        WiiuMutex *m = wiiu_mutex_create();
        WiiuMutex *expected = NULL;
        if (!__atomic_compare_exchange_n(&s_nfc_mtx, &expected, m, false,
                                         __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
            if (m) wiiu_mutex_destroy(m);
        }
    }
    if (s_nfc_mtx) wiiu_mutex_lock(s_nfc_mtx);
}

static inline void nfc_unlock(void) {
    if (s_nfc_mtx) wiiu_mutex_unlock(s_nfc_mtx);
}

static bool nfc_load_rpl_locked(void) {
    if (s_rpl_tried) return s_rpl_ok;
    s_rpl_tried = true;
    s_rpl_ok    = false;

#if defined(__WIIU__) && !defined(NFC_WIIU_TEST_MOCK)
    memset(&s_ops, 0, sizeof s_ops);
    OSDynLoad_Module mod = NULL;
    OSDynLoad_Error err = OSDynLoad_Acquire("nn_nfp.rpl", &mod);
    if (err != OS_DYNLOAD_OK || !mod) {
        LOG("[nfc] nn_nfp.rpl unavailable (err=%d) -> offline stub fallback\n", (int)err);
        return false;
    }

    struct SymBind {
        const char *name;
        void      **dst;
        bool        required;
    };
    const struct SymBind binds[] = {
        { "Initialize__Q2_2nn3nfpFv",                                      (void **)&s_ops.initialize,        true  },
        { "Finalize__Q2_2nn3nfpFv",                                        (void **)&s_ops.finalize,          true  },
        { "GetNfpState__Q2_2nn3nfpFv",                                     (void **)&s_ops.get_nfp_state,     true  },
        { "StartDetection__Q2_2nn3nfpFv",                                  (void **)&s_ops.start_detection,   true  },
        { "StopDetection__Q2_2nn3nfpFv",                                   (void **)&s_ops.stop_detection,    true  },
        { "Mount__Q2_2nn3nfpFv",                                           (void **)&s_ops.mount,             true  },
        { "MountRom__Q2_2nn3nfpFv",                                        (void **)&s_ops.mount_rom,         true  },
        { "Unmount__Q2_2nn3nfpFv",                                         (void **)&s_ops.unmount,           true  },
        { "GetTagInfo__Q2_2nn3nfpFPQ3_2nn3nfp7TagInfo",                    (void **)&s_ops.get_tag_info,      true  },
        { "GetNfpRomInfo__Q2_2nn3nfpFPQ3_2nn3nfp7RomInfo",                 (void **)&s_ops.get_rom_info,      true  },
        { "GetNfpReadOnlyInfo__Q2_2nn3nfpFPQ3_2nn3nfp12ReadOnlyInfo",      (void **)&s_ops.get_readonly_info, false },
        { "GetNfpCommonInfo__Q2_2nn3nfpFPQ3_2nn3nfp10CommonInfo",          (void **)&s_ops.get_common_info,   false },
        { "GetNfpRegisterInfo__Q2_2nn3nfpFPQ3_2nn3nfp12RegisterInfo",      (void **)&s_ops.get_register_info, false },
        { "OpenApplicationArea__Q2_2nn3nfpFUi",                            (void **)&s_ops.open_app_area,     false },
        { "ReadApplicationArea__Q2_2nn3nfpFPvUi",                          (void **)&s_ops.read_app_area,     false },
        { "WriteApplicationArea__Q2_2nn3nfpFPCvUiRCQ3_2nn3nfp5TagId",      (void **)&s_ops.write_app_area,    false },
        { "CreateApplicationArea__Q2_2nn3nfpFRCQ3_2nn3nfp25ApplicationAreaCreateInfo",
                                                                           (void **)&s_ops.create_app_area,   false },
        { "DeleteApplicationArea__Q2_2nn3nfpFv",                           (void **)&s_ops.delete_app_area,   false },
        { "Flush__Q2_2nn3nfpFv",                                           (void **)&s_ops.flush,             false },
        { "Restore__Q2_2nn3nfpFv",                                         (void **)&s_ops.restore,           false },
    };

    for (size_t i = 0u; i < sizeof(binds) / sizeof(binds[0]); i++) {
        void *sym = NULL;
        OSDynLoad_Error ferr = OSDynLoad_FindExport(mod, OS_DYNLOAD_EXPORT_FUNC, binds[i].name, &sym);
        if (ferr == OS_DYNLOAD_OK && sym) {
            *binds[i].dst = sym;
        } else if (binds[i].required) {
            LOG("[nfc] nn_nfp.rpl missing required export '%s' (err=%d) -> offline stub fallback\n",
                binds[i].name, (int)ferr);
            memset(&s_ops, 0, sizeof s_ops);
            OSDynLoad_Release(mod);
            return false;
        }
    }
    s_nfp_rpl = mod;
    s_rpl_ok  = true;
    LOG("[nfc] nn_nfp.rpl loaded lazily (GamePad NFC amiibo bridge ACTIVE)\n");
#elif defined(NFC_WIIU_TEST_MOCK)
    s_rpl_ok = (s_ops.initialize && s_ops.finalize && s_ops.get_nfp_state &&
                s_ops.start_detection && s_ops.stop_detection &&
                s_ops.mount && s_ops.mount_rom && s_ops.unmount &&
                s_ops.get_tag_info && s_ops.get_rom_info);
#endif
    return s_rpl_ok;
}

static bool nfc_ensure_hw_inited_locked(void) {
    if (!wiiu_platform_in_foreground()) return false;
    if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) != 0u) return true;
    if (!nfc_load_rpl_locked()) return false;
    int32_t rc = s_ops.initialize();
    if (rc < 0) {
        LOG("[nfc] nn::nfp::Initialize() failed (rc=0x%08x) -> offline stub fallback\n", (unsigned)rc);
        return false;
    }
    __atomic_store_n(&s_wiiu_nfp_inited, 1u, __ATOMIC_RELEASE);
    s_has_cached_tag_id = false;
    LOG("[nfc] GamePad NFC hardware initialized\n");
    return true;
}

static void nfc_hw_teardown_locked(const char *reason) {
    if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u) return;
    if (s_rpl_ok && s_ops.get_nfp_state && s_ops.stop_detection && s_ops.finalize) {
        uint32_t st = s_ops.get_nfp_state();
        if (st >= WIIU_NFP_STATE_SEARCHING) {
            (void)s_ops.stop_detection();
        }
        (void)s_ops.finalize();
    }
    __atomic_store_n(&s_wiiu_nfp_inited, 0u, __ATOMIC_RELEASE);
    s_has_cached_tag_id = false;
    s_fallback_dev_st   = SW_NFP_DEV_INITIALIZED;
    s_last_dev_state    = SW_NFP_DEV_INITIALIZED;
    LOG("[nfc] GamePad NFC finalized (%s)\n", reason ? reason : "teardown");
}

void nfc_wiiu_release_foreground(void) {
    // O(1) lock-free fast path when amiibo NFC was never used (99.9% of runs).
    if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u) return;
    nfc_lock();
    nfc_hw_teardown_locked("ProcUI foreground release");
    nfc_unlock();
}

void nfc_wiiu_shutdown(void) {
    if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u) return;
    nfc_lock();
    nfc_hw_teardown_locked("app shutdown");
    nfc_unlock();
}

// ============================================================================
// Horizon OS nfp:IUser CMIF Handler (cmds 0..24)
// ============================================================================
static inline bool nfc_handle_valid(uint64_t handle) {
    return (handle == NFP_GAMEPAD_HANDLE || handle == 0ull);
}

static void nfp_iuser_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    uint32_t ev_to_signal = 0u;

    nfc_lock();
    switch (req->cmd) {
    case 0: // Initialize (nnSdk ABORTS if resp->result != RES_OK!)
        s_logical_state   = 1;
        s_fallback_dev_st = SW_NFP_DEV_INITIALIZED;
        s_last_dev_state  = SW_NFP_DEV_INITIALIZED;
        resp->result      = RES_OK;
        break;

    case 1: // Finalize (nnSdk ABORTS if resp->result != RES_OK!)
        nfc_hw_teardown_locked("nfp:IUser Finalize");
        s_logical_state   = 0;
        s_fallback_dev_st = SW_NFP_DEV_INITIALIZED;
        s_last_dev_state  = SW_NFP_DEV_INITIALIZED;
        resp->result      = RES_OK;
        break;

    case 2: { // ListDevices -> 1 GamePad NFC reader (handle 0x20)
        HleIpcBuf *b = ipc_out_buf(req, 0);
        uint32_t n = 0u;
        if (b && b->addr && b->size >= 8u) {
            uint8_t hbuf[8];
            le_st64(hbuf, NFP_GAMEPAD_HANDLE);
            g_write(b->addr, hbuf, 8u);
            n = 1u;
        }
        ipc_out_u32(resp, 0u, n);
        resp->result = RES_OK;
        break;
    }

    case 3: { // StartDetection(u64 handle)
        uint64_t h = (req->data_size >= 8u) ? ipc_in_u64(req, 0u) : NFP_GAMEPAD_HANDLE;
        if (!nfc_handle_valid(h)) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (nfc_ensure_hw_inited_locked()) {
            uint32_t cur = s_ops.get_nfp_state();
            if (cur == WIIU_NFP_STATE_SEARCHING || cur == WIIU_NFP_STATE_FOUND ||
                cur == WIIU_NFP_STATE_MOUNTED || cur == WIIU_NFP_STATE_MOUNTED_ROM) {
                resp->result = RES_OK;
            } else {
                if (cur == WIIU_NFP_STATE_REMOVED) {
                    (void)s_ops.stop_detection();
                }
                int32_t rc = s_ops.start_detection();
                resp->result = nfc_map_wiiu_result(rc);
                if (rc >= 0) {
                    s_last_dev_state = SW_NFP_DEV_SEARCHING_FOR_TAG;
                }
            }
        } else {
            s_fallback_dev_st = SW_NFP_DEV_SEARCHING_FOR_TAG;
            s_last_dev_state  = SW_NFP_DEV_SEARCHING_FOR_TAG;
            resp->result      = RES_OK;
        }
        break;
    }

    case 4: { // StopDetection(u64 handle)
        uint64_t h = (req->data_size >= 8u) ? ipc_in_u64(req, 0u) : NFP_GAMEPAD_HANDLE;
        if (!nfc_handle_valid(h)) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        s_has_cached_tag_id = false;
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) != 0u &&
            wiiu_platform_in_foreground() && s_rpl_ok) {
            uint32_t cur = s_ops.get_nfp_state();
            if (cur >= WIIU_NFP_STATE_SEARCHING) {
                (void)s_ops.stop_detection();
            }
        }
        s_fallback_dev_st = SW_NFP_DEV_INITIALIZED;
        s_last_dev_state  = SW_NFP_DEV_INITIALIZED;
        resp->result      = RES_OK;
        break;
    }

    case 5: { // Mount(u64 handle, u32 model_type, u32 mount_target)
        uint64_t h      = (req->data_size >= 8u)  ? ipc_in_u64(req, 0u)  : NFP_GAMEPAD_HANDLE;
        uint32_t target = (req->data_size >= 16u) ? ipc_in_u32(req, 12u) : 1u;
        if (!nfc_handle_valid(h)) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        // ACNH always passes MountTarget=1 (Rom) -> MountRom(); target&2 (Ram/All) -> Mount().
        int32_t rc = (target == 1u) ? s_ops.mount_rom() : s_ops.mount();
        resp->result = nfc_map_wiiu_result(rc);
        if (rc >= 0) {
            s_last_dev_state = SW_NFP_DEV_TAG_MOUNTED;
        }
        break;
    }

    case 6: { // Unmount(u64 handle)
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        resp->result = nfc_map_wiiu_result(s_ops.unmount());
        break;
    }

    case 7: { // OpenApplicationArea(u64 handle, u32 access_id)
        uint32_t access_id = (req->data_size >= 12u) ? ipc_in_u32(req, 8u) : 0u;
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok || !s_ops.open_app_area) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        resp->result = nfc_map_wiiu_result(s_ops.open_app_area(access_id));
        break;
    }

    case 8: { // GetApplicationArea(u64 handle) -> u32 out_size, B-buf
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok || !s_ops.read_app_area) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (!b || !b->addr || b->size == 0u) {
            resp->result = NFP_RES_INVALID_ARGUMENT;
            break;
        }
        uint32_t sz = (b->size > NFP_APP_AREA_SIZE) ? NFP_APP_AREA_SIZE : (uint32_t)b->size;
        uint8_t tmp[NFP_APP_AREA_SIZE];
        memset(tmp, 0, sizeof tmp);
        int32_t rc = s_ops.read_app_area(tmp, sz);
        resp->result = nfc_map_wiiu_result(rc);
        if (rc >= 0) {
            g_write(b->addr, tmp, sz);
            ipc_out_u32(resp, 0u, sz);
        }
        break;
    }

    case 9: { // SetApplicationArea(u64 handle), A-buf
        HleIpcBuf *a = ipc_in_buf(req, 0);
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok || !s_ops.write_app_area) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (!a || !a->addr || a->size == 0u || a->size > NFP_APP_AREA_SIZE) {
            resp->result = NFP_RES_INVALID_ARGUMENT;
            break;
        }
        if (!s_has_cached_tag_id) {
            WiiuNfpTagInfo ti;
            memset(&ti, 0, sizeof ti);
            if (s_ops.get_tag_info(&ti) >= 0) {
                s_cached_tag_id     = ti.id;
                s_has_cached_tag_id = true;
            }
        }
        uint8_t tmp[NFP_APP_AREA_SIZE];
        g_read(tmp, a->addr, (size_t)a->size);
        int32_t rc = s_ops.write_app_area(tmp, (uint32_t)a->size, &s_cached_tag_id);
        resp->result = nfc_map_wiiu_result(rc);
        break;
    }

    case 10: { // Flush(u64 handle)
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok || !s_ops.flush) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        resp->result = nfc_map_wiiu_result(s_ops.flush());
        break;
    }

    case 11: { // Restore(u64 handle)
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        resp->result = s_ops.restore ? nfc_map_wiiu_result(s_ops.restore()) : NFP_RES_NEED_RETRY;
        break;
    }

    case 12: { // CreateApplicationArea(u64 handle, u32 access_id), A-buf
        uint32_t   access_id = (req->data_size >= 12u) ? ipc_in_u32(req, 8u) : 0u;
        HleIpcBuf *a         = ipc_in_buf(req, 0);
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok || !s_ops.create_app_area) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (!a || !a->addr || a->size == 0u || a->size > NFP_APP_AREA_SIZE) {
            resp->result = NFP_RES_INVALID_ARGUMENT;
            break;
        }
        uint8_t tmp[NFP_APP_AREA_SIZE];
        g_read(tmp, a->addr, (size_t)a->size);
        WiiuNfpAppAreaCreateInfo ci;
        memset(&ci, 0, sizeof ci);
        ci.access_id = access_id;
        ci.data      = tmp;
        ci.size      = (uint32_t)a->size;
        resp->result = nfc_map_wiiu_result(s_ops.create_app_area(&ci));
        break;
    }

    case 13: { // GetTagInfo(u64 handle) -> C-buf 0x58B
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (!b || !b->addr || b->size < 0x58u) {
            resp->result = NFP_RES_INVALID_ARGUMENT;
            break;
        }
        WiiuNfpTagInfo wti;
        memset(&wti, 0, sizeof wti);
        int32_t rc = s_ops.get_tag_info(&wti);
        resp->result = nfc_map_wiiu_result(rc);
        if (rc >= 0) {
            s_cached_tag_id     = wti.id;
            s_has_cached_tag_id = true;
            uint8_t sw_ti[0x58];
            nfc_convert_tag_info(&wti, sw_ti);
            g_write(b->addr, sw_ti, sizeof sw_ti);
        }
        break;
    }

    case 14: { // GetRegisterInfo(u64 handle) -> C-buf 0x100B
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok || !s_ops.get_register_info) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (!b || !b->addr || b->size < 0x100u) {
            resp->result = NFP_RES_INVALID_ARGUMENT;
            break;
        }
        WiiuNfpRegisterInfo wri;
        memset(&wri, 0, sizeof wri);
        int32_t rc = s_ops.get_register_info(&wri);
        resp->result = nfc_map_wiiu_result(rc);
        if (rc >= 0) {
            uint8_t sw_ri[0x100];
            nfc_convert_register_info(&wri, sw_ri);
            g_write(b->addr, sw_ri, sizeof sw_ri);
        }
        break;
    }

    case 15: { // GetCommonInfo(u64 handle) -> C-buf 0x40B
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok || !s_ops.get_common_info) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (!b || !b->addr || b->size < 0x40u) {
            resp->result = NFP_RES_INVALID_ARGUMENT;
            break;
        }
        WiiuNfpCommonInfo wci;
        memset(&wci, 0, sizeof wci);
        int32_t rc = s_ops.get_common_info(&wci);
        resp->result = nfc_map_wiiu_result(rc);
        if (rc >= 0) {
            uint8_t sw_ci[0x40];
            nfc_convert_common_info(&wci, sw_ci);
            g_write(b->addr, sw_ci, sizeof sw_ci);
        }
        break;
    }

    case 16: { // GetModelInfo(u64 handle) -> C-buf 0x40B
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (!b || !b->addr || b->size < 0x40u) {
            resp->result = NFP_RES_INVALID_ARGUMENT;
            break;
        }
        WiiuNfpRomInfo wrom;
        memset(&wrom, 0, sizeof wrom);
        int32_t rc = s_ops.get_rom_info(&wrom);
        if (rc < 0 && s_ops.get_readonly_info) {
            memset(&wrom, 0, sizeof wrom);
            rc = s_ops.get_readonly_info(&wrom);
        }
        resp->result = nfc_map_wiiu_result(rc);
        if (rc >= 0) {
            uint8_t sw_mi[0x40];
            nfc_convert_rom_to_model_info(&wrom, sw_mi);
            g_write(b->addr, sw_mi, sizeof sw_mi);
            LOG("[nfc] amiibo ModelInfo: char=%02x%02x%02x series=%02x num=0x%04x type=%u\n",
                (unsigned)wrom.character_id[0], (unsigned)wrom.character_id[1],
                (unsigned)wrom.character_id[2], (unsigned)wrom.series_id,
                (unsigned)nfc_be16(wrom.numbering_id_be), (unsigned)wrom.figure_type);
        }
        break;
    }

    case 17: // AttachActivateEvent (MUST return RES_OK)
    case 18: // AttachDeactivateEvent (MUST return RES_OK)
    case 23: // AttachAvailabilityChangeEvent (nnSdk ABORTS if != RES_OK!)
    {
        int idx = (req->cmd == 17u) ? 0 : (req->cmd == 18u ? 1 : 2);
        if (!s_nfp_evs[idx]) {
            s_nfp_evs[idx] = hle_event_create(false);
        }
        resp->copy_handles[resp->ncopy++] = s_nfp_evs[idx];
        resp->result = RES_OK;
        break;
    }

    case 19: // GetState -> u32 (nnSdk ABORTS if != RES_OK!)
        ipc_out_u32(resp, 0u, (uint32_t)s_logical_state);
        resp->result = RES_OK;
        break;

    case 20: { // GetDeviceState(u64 handle) -> u32 (nnSdk ABORTS if != RES_OK!)
        uint64_t h = (req->data_size >= 8u) ? ipc_in_u64(req, 0u) : NFP_GAMEPAD_HANDLE;
        uint32_t dev_st = SW_NFP_DEV_UNAVAILABLE;
        if (!nfc_handle_valid(h) || s_logical_state == 0) {
            dev_st = SW_NFP_DEV_UNAVAILABLE;
        } else if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) != 0u &&
                   wiiu_platform_in_foreground() && s_rpl_ok) {
            uint32_t wst = s_ops.get_nfp_state();
            dev_st = nfc_map_wiiu_state(wst, s_logical_state != 0);
        } else {
            dev_st = s_fallback_dev_st;
        }
        if (dev_st != s_last_dev_state) {
            if (dev_st == SW_NFP_DEV_TAG_FOUND && s_nfp_evs[0]) {
                ev_to_signal = s_nfp_evs[0];
            } else if (dev_st == SW_NFP_DEV_TAG_REMOVED && s_nfp_evs[1]) {
                ev_to_signal = s_nfp_evs[1];
            }
            s_last_dev_state = dev_st;
        }
        ipc_out_u32(resp, 0u, dev_st);
        resp->result = RES_OK;
        break;
    }

    case 21: // GetNpadId(u64 handle) -> u32 (Handheld 0x20 matches input_wiiu.c!)
        ipc_out_u32(resp, 0u, NFP_HANDHELD_NPAD_ID);
        resp->result = RES_OK;
        break;

    case 22: // GetApplicationAreaSize(u64 handle) -> u32 (0xD8)
        ipc_out_u32(resp, 0u, NFP_APP_AREA_SIZE);
        resp->result = RES_OK;
        break;

    case 24: { // RecreateApplicationArea(u64 handle, u32 access_id), A-buf
        uint32_t   access_id = (req->data_size >= 12u) ? ipc_in_u32(req, 8u) : 0u;
        HleIpcBuf *a         = ipc_in_buf(req, 0);
        if (__atomic_load_n(&s_wiiu_nfp_inited, __ATOMIC_ACQUIRE) == 0u ||
            !wiiu_platform_in_foreground() || !s_rpl_ok || !s_ops.create_app_area) {
            resp->result = NFP_RES_DEVICE_NOT_FOUND;
            break;
        }
        if (!a || !a->addr || a->size == 0u || a->size > NFP_APP_AREA_SIZE) {
            resp->result = NFP_RES_INVALID_ARGUMENT;
            break;
        }
        if (s_ops.delete_app_area) {
            (void)s_ops.delete_app_area();
        }
        uint8_t tmp[NFP_APP_AREA_SIZE];
        g_read(tmp, a->addr, (size_t)a->size);
        WiiuNfpAppAreaCreateInfo ci;
        memset(&ci, 0, sizeof ci);
        ci.access_id = access_id;
        ci.data      = tmp;
        ci.size      = (uint32_t)a->size;
        resp->result = nfc_map_wiiu_result(s_ops.create_app_area(&ci));
        break;
    }

    default:
        ipc_resp_size(resp, 0x10u);
        resp->result = RES_OK;
        break;
    }
    nfc_unlock();

    // Signal Horizon event strictly AFTER releasing s_nfc_mtx (prevents lock-order inversion with g_klock).
    if (ev_to_signal != 0u) {
        hle_event_signal(ev_to_signal);
    }
}

static void nfp_user_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0u) {
        hle_ipc_return_object(resp, hle_service_new("nfp:IUser", nfp_iuser_handler, NULL));
    }
}

void svc_nfc_register(void) {
    hle_register_ipc_service("nfp:user", nfp_user_handler);
}
