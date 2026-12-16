// nn::pl (Cafe OS built-in system fonts via OSGetSharedData), nn::ngc (offline profanity pass-through),
// and nn::swkbd (software keyboard returning clean UTF-8 default/initial name) for acnh-wiiu.
// 100% Big-Endian safe guest memory access.
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __WIIU__
#include <coreinit/memory.h>
#endif

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"

// ============================================================================
// 1. nn::pl shared system fonts — zero RomFS fonts needed on Wii U!
//    Uses Cafe OS built-in TrueType fonts from OSGetSharedData().
// ============================================================================
enum {
    PL_FONT_STANDARD    = 0,
    PL_FONT_ZH_CN       = 1,
    PL_FONT_ZH_CN_EXT   = 2,
    PL_FONT_ZH_TW       = 3,
    PL_FONT_KO          = 4,
    PL_FONT_NINTENDOEXT = 5,
    PL_FONT_COUNT       = 6
};

typedef struct {
    uint64_t guest_addr;
    uint64_t size;
} SharedFontSlot;

static SharedFontSlot g_fonts[PL_FONT_COUNT];
static volatile int   g_fonts_loaded;
static WiiuMutex     *g_fonts_mtx;

static uint32_t ttf_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

// Match Switch UD Shin Go OS/2 usWinAscent/usWinDescent metrics (1158/378 per 1024 upem)
// so Wii U Cafe OS system font text renders at identical sizing in ACNH UI boxes.
static void match_switch_font_metrics(uint8_t *d, size_t len) {
    if (!d || len < 12) return;
    unsigned ntab = ((unsigned)d[4] << 8) | (unsigned)d[5];
    if (12 + 16 * (size_t)ntab > len) return;
    const uint8_t *head = NULL;
    uint8_t *os2 = NULL;
    for (unsigned i = 0; i < ntab; i++) {
        const uint8_t *e = d + 12 + 16 * i;
        uint32_t off = ttf_be32(e + 8);
        uint32_t tlen = ttf_be32(e + 12);
        if (off > len || tlen > len - off) continue;
        if (memcmp(e, "head", 4) == 0 && tlen >= 20) head = d + off;
        if (memcmp(e, "OS/2", 4) == 0 && tlen >= 78) os2 = d + off;
    }
    if (!head || !os2) return;
    unsigned upem = ((unsigned)head[18] << 8) | (unsigned)head[19];
    if (!upem) return;
    unsigned asc  = (1158u * upem + 512u) / 1024u;
    unsigned desc = (378u  * upem + 512u) / 1024u;
    os2[74] = (uint8_t)(asc >> 8);
    os2[75] = (uint8_t)(asc & 0xFFu);
    os2[76] = (uint8_t)(desc >> 8);
    os2[77] = (uint8_t)(desc & 0xFFu);
}

static bool load_font_from_memory(const void *src, uint32_t sz, SharedFontSlot *dst,
                                  const char *label, uint64_t min_reserve) {
    if (!src || sz < 64) return false;
    uint64_t ga = hle_try_alloc_guest((uint64_t)sz + 16u, min_reserve);
    if (!ga) {
        LOG("[pl] skipping oversized %s (%u bytes) -> will alias FONT_STANDARD\n", label, sz);
        return false;
    }
    uint8_t *gp = (uint8_t *)g_ptr(ga);
    memcpy(gp, src, sz);
    match_switch_font_metrics(gp, sz);
    dst->guest_addr = ga;
    dst->size = (uint64_t)sz;
    LOG("[pl] loaded %s (%u bytes) -> guest 0x%llx\n", label, sz, (unsigned long long)ga);
    return true;
}

static bool load_font_from_file(const char *path, SharedFontSlot *dst) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz < 64 || sz > 6 * 1024 * 1024) {
        fclose(f);
        return false;
    }
    uint64_t ga = hle_try_alloc_guest((uint64_t)sz + 16u, 512u * 1024u);
    if (!ga) {
        fclose(f);
        return false;
    }
    uint8_t *gp = (uint8_t *)g_ptr(ga);
    bool ok = (fread(gp, 1, (size_t)sz, f) == (size_t)sz);
    fclose(f);
    if (!ok) return false;
    match_switch_font_metrics(gp, (size_t)sz);
    dst->guest_addr = ga;
    dst->size = (uint64_t)sz;
    LOG("[pl] loaded file font %s (%ld bytes)\n", path, sz);
    return true;
}

static void load_shared_fonts_once(void) {
    if (__atomic_load_n(&g_fonts_loaded, __ATOMIC_ACQUIRE)) return;
    if (g_fonts_mtx) wiiu_mutex_lock(g_fonts_mtx);
    if (__atomic_load_n(&g_fonts_loaded, __ATOMIC_ACQUIRE)) {
        if (g_fonts_mtx) wiiu_mutex_unlock(g_fonts_mtx);
        return;
    }

#ifdef __WIIU__
    void *ptr = NULL;
    uint32_t sz = 0;
    // Always reserve >= 512 KiB in HLE_HEAP for FONT_STANDARD and >= 1024 KiB for optional CJK fonts
    // so optional fonts can never starve movie_wiiu.c (2x256 KiB) or SMP workers/vi/misc runtime structs.
    // On retail Wii U, FONT_CHINESE/TAIWANESE are ~13 MiB each; aliasing them to FONT_STANDARD (2.44 MiB)
    // prevents HLE_HEAP exhaustion and saves ~28 MiB of MEM2!
    if (OSGetSharedData(OS_SHAREDDATATYPE_FONT_STANDARD, 0, &ptr, &sz) && ptr && sz) {
        load_font_from_memory(ptr, sz, &g_fonts[PL_FONT_STANDARD], "CafeOS FONT_STANDARD", 512u * 1024u);
    }
    if (OSGetSharedData(OS_SHAREDDATATYPE_FONT_CHINESE, 0, &ptr, &sz) && ptr && sz) {
        load_font_from_memory(ptr, sz, &g_fonts[PL_FONT_ZH_CN], "CafeOS FONT_CHINESE", 1024u * 1024u);
    }
    if (OSGetSharedData(OS_SHAREDDATATYPE_FONT_TAIWANESE, 0, &ptr, &sz) && ptr && sz) {
        load_font_from_memory(ptr, sz, &g_fonts[PL_FONT_ZH_TW], "CafeOS FONT_TAIWANESE", 1024u * 1024u);
    }
    if (OSGetSharedData(OS_SHAREDDATATYPE_FONT_KOREAN, 0, &ptr, &sz) && ptr && sz) {
        load_font_from_memory(ptr, sz, &g_fonts[PL_FONT_KO], "CafeOS FONT_KOREAN", 1024u * 1024u);
    }
#else
    static const char *const kHostFonts[] = {
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        NULL
    };
    for (int i = 0; kHostFonts[i] && !g_fonts[PL_FONT_STANDARD].guest_addr; i++) {
        load_font_from_file(kHostFonts[i], &g_fonts[PL_FONT_STANDARD]);
    }
#endif

    // Optional NintendoExt button glyph font override if placed in content/fonts/
    if (!g_fonts[PL_FONT_NINTENDOEXT].guest_addr) {
        load_font_from_file("/vol/content/fonts/nintendo_ext_003.ttf", &g_fonts[PL_FONT_NINTENDOEXT]);
    }

    // Fallback: any missing font type resolves to Standard
    if (!g_fonts[PL_FONT_STANDARD].guest_addr) {
        // Minimal valid empty guest buffer so null derefs never occur even in headless host tests
        g_fonts[PL_FONT_STANDARD].guest_addr = hle_alloc_guest(256);
        g_fonts[PL_FONT_STANDARD].size = 256;
    }
    for (int i = 1; i < PL_FONT_COUNT; i++) {
        if (!g_fonts[i].guest_addr) g_fonts[i] = g_fonts[PL_FONT_STANDARD];
    }
    __atomic_store_n(&g_fonts_loaded, 1, __ATOMIC_RELEASE);
    if (g_fonts_mtx) wiiu_mutex_unlock(g_fonts_mtx);
}

static const SharedFontSlot *font_for(uint64_t type) {
    load_shared_fonts_once();
    if (type >= PL_FONT_COUNT) return &g_fonts[PL_FONT_STANDARD];
    return &g_fonts[type];
}

static void hle_pl_get_load_state(Cpu *c) { c->x[0] = 1; } // Loaded
static void hle_pl_get_address(Cpu *c)    { c->x[0] = font_for(c->x[0])->guest_addr; }
static void hle_pl_get_size(Cpu *c)       { c->x[0] = font_for(c->x[0])->size; }
static void hle_pl_request_load(Cpu *c)   { (void)c; load_shared_fonts_once(); }

// Result GetSharedFont(int *count, SharedFontData *out, int max, LanguageCode)
// SharedFontData (24 bytes): u32 type@0, u64 address@8, u64 size@16
static void hle_pl_get_shared_font(Cpu *c) {
    uint64_t count_ga = c->x[0];
    uint64_t out_ga   = c->x[1];
    int32_t  max_n    = (int32_t)c->x[2];
    int32_t  n        = 0;
    for (int t = 0; t < PL_FONT_COUNT && n < max_n; t++, n++) {
        const SharedFontSlot *f = font_for((uint64_t)t);
        if (out_ga) {
            uint64_t entry = out_ga + (uint64_t)n * 24u;
            g_st32(entry + 0,  (uint32_t)t);
            g_st32(entry + 4,  0u);
            g_st64(entry + 8,  f->guest_addr);
            g_st64(entry + 16, f->size);
        }
    }
    if (count_ga) g_st32(count_ga, (uint32_t)n);
    c->x[0] = RES_OK;
}

// Result GetSharedFontInOrderOfPriority(int *count, SharedFontType *types, const void **addrs, size_t *sizes, int max, LanguageCode)
static void hle_pl_get_in_order(Cpu *c) {
    uint64_t count_ga = c->x[0];
    uint64_t types_ga = c->x[1];
    uint64_t addrs_ga = c->x[2];
    uint64_t sizes_ga = c->x[3];
    int32_t  max_n    = (int32_t)c->x[4];
    int32_t  n        = 0;
    for (int t = 0; t < PL_FONT_COUNT && n < max_n; t++, n++) {
        const SharedFontSlot *f = font_for((uint64_t)t);
        if (types_ga) g_st32(types_ga + (uint64_t)n * 4u, (uint32_t)t);
        if (addrs_ga) g_st64(addrs_ga + (uint64_t)n * 8u, f->guest_addr);
        if (sizes_ga) g_st64(sizes_ga + (uint64_t)n * 8u, f->size);
    }
    if (count_ga) g_st32(count_ga, (uint32_t)n);
    c->x[0] = RES_OK;
}

// ============================================================================
// 2. nn::ngc profanity filter — offline pass-through
// ============================================================================
static void hle_ngc_ok(Cpu *c)   { c->x[0] = RES_OK; }
static void hle_ngc_void(Cpu *c) { (void)c; }

static void hle_ngc_check_words(Cpu *c) {
    uint64_t out_ga = c->x[1];
    uint64_t count  = c->x[4];
    if (out_ga) {
        for (uint64_t i = 0; i < count; i++) {
            g_st32(out_ga + i * 4u, 0u);
        }
    }
    c->x[0] = RES_OK;
}

static void hle_ngc_mask_text(Cpu *c) {
    if (c->x[1]) g_st32(c->x[1], 0u);
    c->x[0] = RES_OK;
}

// int nn::ngc::CountNumbers(const char16_t *str)
static void hle_ngc_count_numbers(Cpu *c) {
    uint64_t s = c->x[0];
    uint32_t count = 0;
    if (s) {
        for (uint32_t i = 0; i < 4096; i++) {
            uint16_t ch = g_ld16(s + (uint64_t)i * 2u);
            if (!ch) break;
            if ((ch >= '0' && ch <= '9') || (ch >= 0xFF10 && ch <= 0xFF19)) count++;
        }
    }
    c->x[0] = count;
}

// ============================================================================
// 3. nn::swkbd — clean default/initial text return for island & villager naming
// ============================================================================
static uint32_t g_swkbd_call_seq;

static size_t swkbd_utf8_to_utf16(const char *src, uint16_t *dst, size_t dst_cap) {
    size_t out = 0;
    const uint8_t *p = (const uint8_t *)src;
    while (*p && out < dst_cap) {
        uint32_t cp = 0;
        if (p[0] < 0x80u) {
            cp = p[0];
            p += 1;
        } else if ((p[0] & 0xE0u) == 0xC0u && (p[1] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(p[0] & 0x1Fu) << 6) | (uint32_t)(p[1] & 0x3Fu);
            p += 2;
        } else if ((p[0] & 0xF0u) == 0xE0u && (p[1] & 0xC0u) == 0x80u && (p[2] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(p[0] & 0x0Fu) << 12) | ((uint32_t)(p[1] & 0x3Fu) << 6) | (uint32_t)(p[2] & 0x3Fu);
            p += 3;
        } else if ((p[0] & 0xF8u) == 0xF0u && (p[1] & 0xC0u) == 0x80u &&
                   (p[2] & 0xC0u) == 0x80u && (p[3] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(p[0] & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3Fu) << 12) |
                 ((uint32_t)(p[2] & 0x3Fu) << 6)  | (uint32_t)(p[3] & 0x3Fu);
            p += 4;
        } else {
            cp = '?';
            p += 1;
        }
        if (cp <= 0xFFFFu) {
            dst[out++] = (uint16_t)cp;
        } else if (cp <= 0x10FFFFu && out + 1u < dst_cap) {
            uint32_t v = cp - 0x10000u;
            dst[out++] = (uint16_t)(0xD800u | (v >> 10));
            dst[out++] = (uint16_t)(0xDC00u | (v & 0x3FFu));
        }
    }
    return out;
}

static size_t swkbd_utf16_to_utf8(const uint16_t *src, size_t src_len, char *dst, size_t dst_cap) {
    if (dst_cap == 0) return 0;
    size_t pos = 0;
    for (size_t i = 0; i < src_len; i++) {
        uint32_t cp = src[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu && i + 1u < src_len &&
            src[i + 1u] >= 0xDC00u && src[i + 1u] <= 0xDFFFu) {
            cp = 0x10000u + (((cp - 0xD800u) << 10) | ((uint32_t)src[i + 1u] - 0xDC00u));
            i++;
        } else if (cp >= 0xD800u && cp <= 0xDFFFu) {
            cp = '?';
        }

        if (cp < 0x80u) {
            if (pos + 1u >= dst_cap) break;
            dst[pos++] = (char)cp;
        } else if (cp < 0x800u) {
            if (pos + 2u >= dst_cap) break;
            dst[pos++] = (char)(0xC0u | (cp >> 6));
            dst[pos++] = (char)(0x80u | (cp & 0x3Fu));
        } else if (cp < 0x10000u) {
            if (pos + 3u >= dst_cap) break;
            dst[pos++] = (char)(0xE0u | (cp >> 12));
            dst[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            dst[pos++] = (char)(0x80u | (cp & 0x3Fu));
        } else {
            if (pos + 4u >= dst_cap) break;
            dst[pos++] = (char)(0xF0u | (cp >> 18));
            dst[pos++] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
            dst[pos++] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
            dst[pos++] = (char)(0x80u | (cp & 0x3Fu));
        }
    }
    dst[pos] = '\0';
    return pos;
}

// Result ShowKeyboard(nn::swkbd::String *out, const nn::swkbd::ShowKeyboardArg &arg [, Trigger])
// String { void *ptr; size_t bufSize }
// ShowKeyboardArg: +0x3AC max_len, +0x3C0 init_off, +0x3C4 init_len (UTF-16), +0x4D0 work_buf_ptr
static void hle_swkbd_show(Cpu *c) {
    uint64_t out_ga = c->x[0];
    uint64_t arg_ga = c->x[1];
    uint64_t ptr_ga = out_ga ? g_ld64(out_ga + 0) : 0;
    uint64_t buf_sz = out_ga ? g_ld64(out_ga + 8) : 0;

    uint8_t  use_utf8 = arg_ga ? g_ld8(arg_ga + 0x3A2) : 1u;
    int32_t  max_len  = arg_ga ? (int32_t)g_ld32(arg_ga + 0x3AC) : 10;
    uint32_t off      = arg_ga ? g_ld32(arg_ga + 0x3C0) : 0;
    uint32_t n        = arg_ga ? g_ld32(arg_ga + 0x3C4) : 0;
    uint64_t wb_ga    = arg_ga ? g_ld64(arg_ga + 0x4D0) : 0;

    uint16_t u16[96];
    size_t u16_len = 0;
    memset(u16, 0, sizeof u16);
    if (wb_ga && n > 0) {
        uint32_t lim = n < 95u ? n : 95u;
        for (uint32_t i = 0; i < lim; i++) {
            uint16_t ch = g_ld16(wb_ga + off + (uint64_t)i * 2u);
            if (ch == 0u) break;
            if (ch >= 0xD800u && ch <= 0xDBFFu) {
                if (i + 1u < lim) {
                    uint16_t lo = g_ld16(wb_ga + off + (uint64_t)(i + 1u) * 2u);
                    if (lo >= 0xDC00u && lo <= 0xDFFFu && u16_len + 2u <= 95u) {
                        u16[u16_len++] = ch;
                        u16[u16_len++] = lo;
                        i++;
                        continue;
                    }
                }
                u16[u16_len++] = '?';
            } else if ((ch >= 0xDC00u && ch <= 0xDFFFu) || ch < 0x20u || ch == 0x7Fu) {
                u16[u16_len++] = '?';
            } else {
                // Preserve full BMP (ASCII, Latin, Cyrillic U+0400..U+04FF, CJK, Kana, Hangul, etc.)
                u16[u16_len++] = ch;
            }
        }
    }
    if (u16_len == 0) {
        // Alternate friendly defaults for player name vs island name
        static const char *const kDefaults[] = {"Villager", "Horizon", "Nook", "Islander"};
        const char *def = kDefaults[g_swkbd_call_seq++ & 3u];
        u16_len = swkbd_utf8_to_utf16(def, u16, 95u);
    }
    if (max_len > 0 && (size_t)max_len < u16_len) {
        u16_len = (size_t)max_len;
        if (u16_len > 0 && u16[u16_len - 1u] >= 0xD800u && u16[u16_len - 1u] <= 0xDBFFu) {
            u16_len--;
        }
    }

    char utf8[300];
    size_t utf8_len = swkbd_utf16_to_utf8(u16, u16_len, utf8, sizeof utf8);
    LOG("[swkbd] ShowKeyboard (max=%d, utf8=%u) -> \"%s\"\n", max_len, (unsigned)use_utf8, utf8);

    if (ptr_ga && buf_sz) {
        g_zero(ptr_ga, (size_t)buf_sz);
        if (use_utf8) {
            size_t cap = (buf_sz > (uint64_t)sizeof(utf8)) ? sizeof(utf8) : (size_t)buf_sz;
            if (cap > 1u) {
                size_t out_bytes = utf8_len;
                if (out_bytes >= cap) {
                    // Re-encode directly to target capacity so we never split a UTF-8 codepoint
                    out_bytes = swkbd_utf16_to_utf8(u16, u16_len, utf8, cap);
                }
                g_write(ptr_ga, utf8, out_bytes);
            }
        } else {
            size_t max_chars = (buf_sz >= 2u) ? (size_t)(buf_sz / 2u - 1u) : 0u;
            size_t out_chars = u16_len < max_chars ? u16_len : max_chars;
            if (out_chars > 0 && u16[out_chars - 1u] >= 0xD800u && u16[out_chars - 1u] <= 0xDBFFu) {
                out_chars--;
            }
            for (size_t i = 0; i < out_chars; i++) {
                g_st16(ptr_ga + (uint64_t)i * 2u, u16[i]);
            }
        }
    }
    c->x[0] = RES_OK;
}

static void hle_swkbd_req_str_buf_size(Cpu *c) {
    c->x[0] = 0x1000u;
}

void hle_swkbd_pl_ngc_register(void) {
    if (!g_fonts_mtx) g_fonts_mtx = wiiu_mutex_create();

    // nn::pl
    hle_register("_ZN2nn2pl22GetSharedFontLoadStateENS0_14SharedFontTypeE", hle_pl_get_load_state);
    hle_register("_ZN2nn2pl20GetSharedFontAddressENS0_14SharedFontTypeE",   hle_pl_get_address);
    hle_register("_ZN2nn2pl17GetSharedFontSizeENS0_14SharedFontTypeE",      hle_pl_get_size);
    hle_register("_ZN2nn2pl21RequestSharedFontLoadENS0_14SharedFontTypeE",  hle_pl_request_load);
    hle_register("_ZN2nn2pl13GetSharedFontEPiPNS0_14SharedFontDataEiNS_8settings12LanguageCodeE", hle_pl_get_shared_font);
    hle_register("_ZN2nn2pl30GetSharedFontInOrderOfPriorityEPiPNS0_14SharedFontTypeEPPKvPmiNS_8settings12LanguageCodeE", hle_pl_get_in_order);

    // nn::ngc
    hle_register("_ZN2nn3ngc15ProfanityFilterC1Ev",                         hle_ngc_void);
    hle_register("_ZN2nn3ngc15ProfanityFilterC2Ev",                         hle_ngc_void);
    hle_register("_ZN2nn3ngc15ProfanityFilterD1Ev",                         hle_ngc_void);
    hle_register("_ZN2nn3ngc15ProfanityFilterD2Ev",                         hle_ngc_void);
    hle_register("_ZN2nn3ngc15ProfanityFilter10InitializeEPvmb",            hle_ngc_ok);
    hle_register("_ZN2nn3ngc15ProfanityFilter10InitializeEb",               hle_ngc_ok);
    hle_register("_ZN2nn3ngc15ProfanityFilter8FinalizeEv",                  hle_ngc_ok);
    hle_register("_ZN2nn3ngc15ProfanityFilter11SetMaskModeENS1_8MaskModeE", hle_ngc_void);
    hle_register("_ZN2nn3ngc15ProfanityFilter19CheckProfanityWordsEPjjPPKDsm", hle_ngc_check_words);
    hle_register("_ZN2nn3ngc15ProfanityFilter19CheckProfanityWordsEPjjPPKtm",  hle_ngc_check_words);
    hle_register("_ZN2nn3ngc15ProfanityFilter19CheckProfanityWordsEPjjPPKcm",  hle_ngc_check_words);
    hle_register("_ZN2nn3ngc15ProfanityFilter24MaskProfanityWordsInTextEPiPDsj", hle_ngc_mask_text);
    hle_register("_ZN2nn3ngc15ProfanityFilter24MaskProfanityWordsInTextEPiPtj",  hle_ngc_mask_text);
    hle_register("_ZN2nn3ngc15ProfanityFilter24MaskProfanityWordsInTextEPiPcj",  hle_ngc_mask_text);
    hle_register("_ZN2nn3ngc12CountNumbersEPKDs",                           hle_ngc_count_numbers);

    // nn::swkbd
    hle_register("_ZN2nn5swkbd12ShowKeyboardEPNS0_6StringERKNS0_15ShowKeyboardArgE", hle_swkbd_show);
    hle_register("_ZN2nn5swkbd12ShowKeyboardEPNS0_6StringERKNS0_15ShowKeyboardArgENS0_7TriggerE", hle_swkbd_show);
    hle_register("_ZN2nn5swkbd27GetRequiredStringBufferSizeEv", hle_swkbd_req_str_buf_size);
}
