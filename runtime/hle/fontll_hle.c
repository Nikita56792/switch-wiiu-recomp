// Native C HLE & sound memoization/caching for nn::fontll::ScalableFontEngine (SDK v1.0.0)
// and nn::font::TextureCache / ScalableFont (main v1.0.0).
// Eliminates the Wave 7 + Wave 10B dialogue CPU hotspot (29.2% Core 1 CPU during dialogue):
//   - Zero-thrash TextureCache font-slot resolution via lock-free per-font 64K BMP 2-bit tables
//   - Pure native C SetBoldWeight / SetOutlineWidth / SetFlags / SetAutoHint / SetScale / SetFont
//   - Pure native C TextureCache::{SetFontImpl, GetKerning, FindGlyphNode, CheckGlyphExist}
//     + GlyphTreeMap::Find + ScalableFont::{GetLineFeed, GetCharWidth, GetKerning}
//   - Lock-free seqlocked cache reads (zero OSFastMutex calls on hot-path hits!)
//
// Endianness: Wii U Espresso is Big-Endian, guest memory (c->mem) is Little-Endian.
// Every guest memory access uses le_ld*/le_st* helpers on c->mem + compact 32-bit VA.
// Thread-safety: Writes are serialized by WiiuMutex (OSFastMutex, never held across guest calls);
// reads use acquire/release seqlocks so cache hits take ZERO locks and are 100% race-free.
// FP exactness: FP contraction disabled so separate fmul+fmul+fadd match ARM64 0-ULP;
// AArch64 fcvtms/fcvtzs are emulated bit-exact by arm_fcvtms_f32() / arm_fcvtzs_f32().
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#include "cpu.h"
#include "fontll_hle.h"
#include "guest_mem.h"

#ifndef FONTLL_HLE_STANDALONE
#include "rt.h"
#include "wiiu_platform.h"
#else
void guest_call(Cpu *c, uint64_t addr);
#endif

// ============================================================================
// Compact 32-bit guest VA Little-Endian helpers & exact ARM64 conversions
// ============================================================================

static inline uint8_t  m_ld8(const uint8_t *m, uint32_t a)  { return le_ld8(m + a); }
static inline uint16_t m_ld16(const uint8_t *m, uint32_t a) { return le_ld16(m + a); }
static inline uint32_t m_ld32(const uint8_t *m, uint32_t a) { return le_ld32(m + a); }
static inline uint64_t m_ld64(const uint8_t *m, uint32_t a) { return le_ld64(m + a); }
static inline float    m_ldf32(const uint8_t *m, uint32_t a){ return le_ldf32(m + a); }

static inline void m_st8(uint8_t *m, uint32_t a, uint8_t v)   { le_st8(m + a, v); }
static inline void m_st16(uint8_t *m, uint32_t a, uint16_t v) { le_st16(m + a, v); }
static inline void m_st32(uint8_t *m, uint32_t a, uint32_t v) { le_st32(m + a, v); }
static inline void m_st64(uint8_t *m, uint32_t a, uint64_t v) { le_st64(m + a, v); }
static inline void m_stf32(uint8_t *m, uint32_t a, float v)   { le_stf32(m + a, v); }

static inline uint32_t f32_to_u32(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static inline void font_call_guest(Cpu *c, uint64_t target, uint64_t ret_lr) {
    uint64_t saved_lr = c->x[30];
    c->x[30] = ret_lr;
#ifndef FONTLL_HLE_STANDALONE
    c->pc = target;
    rt_dispatch(c);
#else
    guest_call(c, target);
#endif
    c->x[30] = saved_lr;
}

// Exact AArch64 FCVTMS (32-bit signed int, round toward -infinity, saturate, NaN -> 0)
__attribute__((noinline))
static int32_t arm_fcvtms_f32(float f) {
    if (isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    int32_t i = (int32_t)f;
    if ((float)i > f) i -= 1;
    return i;
}

// Exact AArch64 FCVTZS (32-bit signed int, round toward zero, saturate, NaN -> 0)
__attribute__((noinline))
static int32_t arm_fcvtzs_f32(float f) {
    if (isnan(f)) return 0;
    if (f >= 2147483648.0f) return INT32_MAX;
    if (f <= -2147483648.0f) return INT32_MIN;
    return (int32_t)f;
}

// Portable UB-free exact AArch64 signed arithmetic right shift (ASR)
static inline int32_t arm_asr32(int32_t v, uint32_t shift) {
    if (v >= 0) return (int32_t)((uint32_t)v >> shift);
    return (int32_t)(~((~(uint32_t)v) >> shift));
}

// ============================================================================
// SDK v1.0.0 nn::fontll & main v1.0.0 nn::font addresses
// ============================================================================

#define ADDR_FONTLL_CTOR                       0x052fc070ull
#define ADDR_FONTLL_INITIALIZE                 0x052fc0c0ull
#define ADDR_FONTLL_FINALIZE                   0x052fc190ull
#define ADDR_FONTLL_LOAD_FONT                  0x052fc1c0ull
#define ADDR_FONTLL_SET_SCALE                  0x052fc1d0ull
#define ADDR_FONTLL_SET_BOLD_WEIGHT            0x052fc1e0ull
#define ADDR_FONTLL_SET_FLAGS                  0x052fc1f0ull
#define ADDR_FONTLL_SET_OUTLINE_WIDTH          0x052fc200ull
#define ADDR_FONTLL_GET_KERNING                0x052fc240ull
#define ADDR_FONTLL_ACQUIRE_OTF_KERNING        0x052fc400ull
#define ADDR_FONTLL_ACQUIRE_RAW_OTF_KERNING    0x052fc450ull
#define ADDR_FONTLL_ACQUIRE_OTF_KERNING_FIRST  0x052fc650ull
#define ADDR_FONTLL_ACQUIRE_RAW_OTF_KERN_FIRST 0x052fc730ull
#define ADDR_FONTLL_ACQUIRE_OTF_KERNING_LAST   0x052fc7f0ull
#define ADDR_FONTLL_ACQUIRE_RAW_OTF_KERN_LAST  0x052fc8e0ull
#define ADDR_FONTLL_BSEARCH_OTF_KERNING        0x052fc9b0ull
#define ADDR_FONTLL_SET_FONT                   0x052fca60ull
#define ADDR_FONTLL_GET_ERROR                  0x052fcab0ull
#define ADDR_FONTLL_CHECK_GLYPH_EXIST          0x052fcad0ull
#define ADDR_FONTLL_SET_AUTO_HINT              0x052fcb00ull
#define ADDR_FONTLL_MAP_CHAR                   0x0530c910ull

// main v1.0.0 nn::font addresses
#define ADDR_FONT_GLYPH_TREE_FIND              0x029037b0ull
#define ADDR_FONT_GET_LINE_FEED                0x02904810ull
#define ADDR_FONT_SCALABLE_GET_CHAR_WIDTH      0x029048e0ull
#define ADDR_FONT_SCALABLE_GET_KERNING         0x02904d00ull
#define ADDR_FONT_TC_CHECK_GLYPH_EXIST         0x029084f0ull
#define ADDR_FONT_TC_GET_CHAR_WIDTH_UNCACHED   0x02908910ull
#define ADDR_FONT_TC_SET_FONT                  0x02908b20ull
#define ADDR_FONT_TC_GET_KERNING               0x02908c00ull
#define ADDR_FONT_TC_FIND_GLYPH_NODE           0x02909250ull
#define ADDR_FONT_CALC_STRING_RECT             0x0290ad70ull
#define ADDR_FONT_CALC_STRING_RECT_IMPL        0x0290afe0ull

// Known ACNH TagProcessor virtual methods (verified from main v1.0.0 NSO)
#define ADDR_TP_DIALOG_ACQUIRE_NEXT_LINE       0x01b1c560ull
#define ADDR_TP_DIALOG_BEGIN_CALC_RECT         0x01b1c8c0ull
#define ADDR_TP_BASE_CALC_RECT                 0x02905870ull
#define ADDR_TP_DEFAULT_ACQUIRE_NEXT_LINE      0x02905a30ull
#define ADDR_TP_NOOP_BEGIN_WHOLE               0x02905aa0ull
#define ADDR_TP_NOOP_END_WHOLE                 0x02905ab0ull
#define ADDR_TP_LAYOUT_CALC_RECT               0x02b5a710ull
#define ADDR_TP_LAYOUT_BEGIN_WHOLE             0x02b5a7d0ull
#define ADDR_TP_LAYOUT_END_WHOLE               0x02b5a810ull
#define ADDR_TP_LAYOUT_ACQUIRE_NEXT_LINE       0x02b5a820ull
#define ADDR_TP_LAYOUT_CALC_RECT_IMPL          0x02b5b290ull

#ifndef FONTLL_HLE_STANDALONE
static GuestFn s_orig_ctor              = NULL;
static GuestFn s_orig_initialize        = NULL;
static GuestFn s_orig_finalize          = NULL;
static GuestFn s_orig_load_font         = NULL;
static GuestFn s_orig_set_scale         = NULL;
static GuestFn s_orig_set_flags         = NULL;
static GuestFn s_orig_get_kerning       = NULL;
static GuestFn s_orig_set_font          = NULL;
static GuestFn s_orig_check_glyph_exist = NULL;
static GuestFn s_orig_map_char          = NULL;
static GuestFn s_orig_tc_get_cw_uncached= NULL;

static WiiuMutex *s_fontll_lock = NULL;

static inline void fontll_lock(void) {
    if (s_fontll_lock) wiiu_mutex_lock(s_fontll_lock);
}
static inline void fontll_unlock(void) {
    if (s_fontll_lock) wiiu_mutex_unlock(s_fontll_lock);
}

static inline void call_orig_fn(Cpu *c, GuestFn *slot, uint64_t addr) {
    GuestFn fn = *slot;
    if (!fn) {
        fn = dispatch_lookup(addr);
        *slot = fn;
    }
    if (__builtin_expect(fn != NULL, 1)) {
        fn(c);
    } else if (addr == ADDR_FONTLL_MAP_CHAR || addr == ADDR_FONT_TC_GET_CHAR_WIDTH_UNCACHED) {
        // Non-overridden callees may still resolve via guest_call / rt_dispatch.
        guest_call(c, addr);
    } else {
        // Self-overridden fontll target missing from recompiled tables: do NOT recurse via guest_call!
        LOG("[fontll-guard] missing original fn 0x%llx (lr=0x%llx)\n",
            (unsigned long long)addr, (unsigned long long)c->x[30]);
        c->x[0] = 0ull;
    }
}
#else
static inline void fontll_lock(void)   {}
static inline void fontll_unlock(void) {}
#endif

// ============================================================================
// Lock-free seqlocked caches:
//   1. Per-engine SetFont memoization (16 engines)
//   2. Per-font 64K BMP 2-bit glyph existence tables (24 fonts x 16 KiB = 384 KiB,
//      ZERO collisions across all 65,536 BMP codepoints!)
//   3. 4096-entry glyph existence cache (for non-BMP & multi-subfont sub_idx > 0)
//   4. 2048-entry ScalableFontEngine::GetKerning cache
//   5. 64-entry TextureCache (eng, fontId) -> (font_desc, cmap_pe) map
//   6. 4096-entry TextureCache::GetKerning result cache
// ============================================================================

#define FONTLL_MAX_ENGINES      16u
#define FONTLL_NAME_CAP         64u

#define FONTLL_BMP_MAX_FONTS    24u
#define FONTLL_BMP_HASH_SIZE    64u
#define FONTLL_BMP_HASH_MASK    (FONTLL_BMP_HASH_SIZE - 1u)
#define FONTLL_BMP_BYTES        16384u // 65536 codepoints * 2 bits / 8

#define FONTLL_GLYPH_CACHE_BITS 12u
#define FONTLL_GLYPH_CACHE_SIZE (1u << FONTLL_GLYPH_CACHE_BITS) // 4096
#define FONTLL_GLYPH_CACHE_MASK (FONTLL_GLYPH_CACHE_SIZE - 1u)

#define FONTLL_KERN_CACHE_BITS  11u
#define FONTLL_KERN_CACHE_SIZE  (1u << FONTLL_KERN_CACHE_BITS)  // 2048
#define FONTLL_KERN_CACHE_MASK  (FONTLL_KERN_CACHE_SIZE - 1u)

#define FONTLL_TC_FMAP_SIZE     64u
#define FONTLL_TC_FMAP_MASK     (FONTLL_TC_FMAP_SIZE - 1u)

#define FONTLL_TC_KERN_BITS     12u
#define FONTLL_TC_KERN_SIZE     (1u << FONTLL_TC_KERN_BITS)     // 4096
#define FONTLL_TC_KERN_MASK     (FONTLL_TC_KERN_SIZE - 1u)

#define FONTLL_CALC_RECT_SETS       128u
#define FONTLL_CALC_RECT_WAYS       2u
#define FONTLL_CALC_RECT_SIZE       (FONTLL_CALC_RECT_SETS * FONTLL_CALC_RECT_WAYS) // 256
#define FONTLL_CALC_RECT_SET_MASK   (FONTLL_CALC_RECT_SETS - 1u)
#define FONTLL_CALC_RECT_MAX_CHARS  256u

// Global font epoch: EVEN = stable, ODD = invalidation/reset in progress.
// Starts at 2 so 0 always means "empty/invalid".
static uint32_t s_global_font_epoch = 2u;

uint32_t fontll_hle_get_epoch(void) {
    return __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
}

typedef struct FontllEngineSlot {
    uint32_t seq;            // seqlock: even = stable, odd = updating
    uint32_t engine_ga;      // 0 = unused slot
    uint32_t last_font_desc; // [engine + 0x10]
    uint32_t last_cmap_pe;   // [engine + 0x40] (platform u16 | encoding u16 << 16)
    uint32_t last_ret;       // 0 on cached SetFont success
    uint8_t  valid;          // 1 if SetFont memoization is valid
    char     last_name[FONTLL_NAME_CAP];
} FontllEngineSlot;

// 2-bit per BMP codepoint encoding in FontllBmpTable::bits:
//   0 = uncached
//   1 = absent (exists = 0, sub_idx = 0)
//   2 = present in subfont 0 (exists = 1, sub_idx = 0)
//   3 = present or absent with sub_idx > 0 -> fall back to s_glyph_cache
typedef struct FontllBmpTable {
    uint32_t seq;            // seqlock: even = stable, odd = reallocating/clearing
    uint32_t epoch;          // 0 = empty; must match s_global_font_epoch
    uint32_t font_desc;      // [engine + 0x10]
    uint32_t cmap_pe;        // [engine + 0x40]
    uint8_t  bits[FONTLL_BMP_BYTES];
} FontllBmpTable;

typedef struct FontllGlyphEntry {
    uint32_t seq;
    uint32_t epoch;          // 0 = empty; must match s_global_font_epoch
    uint32_t font_desc;      // [engine + 0x10]
    uint32_t cmap_pe;        // [engine + 0x40]
    uint32_t codepoint;
    uint16_t sub_idx;        // [engine + 0x28] written by map_char
    uint8_t  exists;         // 0 or 1
    uint8_t  _pad;
} FontllGlyphEntry;

typedef struct FontllKernEntry {
    uint32_t seq;
    uint32_t epoch;          // 0 = empty; must match s_global_font_epoch
    uint32_t font_desc;      // [engine + 0x10]
    uint32_t cmap_pe;        // [engine + 0x40]
    uint32_t flags;          // [engine + 0x4c]
    uint32_t s00;            // [engine + 0x50]
    uint32_t s01;            // [engine + 0x54]
    uint32_t s10;            // [engine + 0x58]
    uint32_t s11;            // [engine + 0x5c]
    uint32_t bold;           // [engine + 0x64]
    uint32_t outline;        // [engine + 0x72] (u16)
    uint32_t c1;
    uint32_t c2;
    int32_t  dx;
    int32_t  dy;
    uint16_t sub_idx;        // [engine + 0x28] written by final map_char
    uint16_t _pad;
} FontllKernEntry;

// Maps (epoch, eng, fontId) -> (font_desc, cmap_pe) for zero-thrash TextureCache lookup.
typedef struct FontllTcFontMapEntry {
    uint32_t seq;
    uint32_t epoch;
    uint32_t eng;
    uint32_t name_ga;
    uint32_t font_desc;
    uint32_t cmap_pe;
} FontllTcFontMapEntry;

// Caches final TextureCache::GetKerning result keyed on exact resolved font properties.
typedef struct FontllTcKernEntry {
    uint32_t seq;
    uint32_t epoch;
    uint32_t font_desc;
    uint32_t cmap_pe;
    uint32_t otf_table;
    uint32_t font_size;
    uint32_t scale_f_bits;
    uint32_t bold_val;
    uint32_t c1;
    uint32_t c2;
    int32_t  result;
    uint8_t  outline_w;
    uint8_t  mode;           // 0 = pair (c1,c2), 1 = first (0,c2), 2 = last (c1,0)
    uint16_t _pad;
} FontllTcKernEntry;

// Caches TextWriterBase<uint16_t>::CalcStringRect (0x0290ad70, entry_flags bit0=1) and
// CalcStringRectImpl (0x0290afe0, entry_flags bit0=0) results when pure (ScalableFont,
// no side-effecting TagProcessor callbacks invoked, len <= 256; '\n' 0x0a allowed!).
typedef struct FontCalcRectEntry {
    uint32_t seq;
    uint32_t epoch;
    uint64_t fnv1a;
    uint32_t font_va;
    uint32_t tc_va;
    uint32_t fsize;
    uint32_t fheight;
    uint32_t flinefeed;
    uint32_t alt_cp;
    uint32_t scale_x_bits;
    uint32_t scale_y_bits;
    uint32_t cursor_y_bits;
    uint32_t fixed_w_bits;
    uint32_t width_limit_bits;
    uint32_t char_space_bits;
    uint32_t line_space_bits;
    uint32_t margin_bits;
    uint32_t tp_orig_sy_bits; // [tp + 0x30] when LayoutTP/DialogTP AcquireNextLine, else 0
    uint32_t dialog_lh_bits;  // [*(0x042f4d60)+0x1c] when tp_line_kind == 2, else 0
    uint32_t dialog_sub_lf;   // packed subfont linefeeds/flags when tp_line_kind == 2, else 0
    uint32_t len;
    uint32_t flags_pack;      // is_width_fixed | (flag61<<8) | (flag62<<16) | (flag63<<24)
    uint32_t font_pack;       // kern_en | (repl_flag<<8) | (fface<<16)
    uint32_t out_rect[4];
    uint32_t out_cx_bits;     // final self->mCursorX when entry_flags bit1 is set
    uint32_t out_cy_bits;     // final self->mCursorY when entry_flags bit1 is set
    uint32_t consumed_bytes;
    uint8_t  ret_val;
    uint8_t  alt_mode;        // [font + 0x2f]
    uint8_t  tp_line_kind;    // 0 = unused/default(0x02905a30), 1 = LayoutTP(0x02b5a820), 2 = DialogTP(0x01b1c560)
    uint8_t  entry_flags;     // bit0 = is_whole (0x0290ad70), bit1 = wrote_cursor (0x0290afe0)
    uint16_t chars[FONTLL_CALC_RECT_MAX_CHARS];
} FontCalcRectEntry;

static FontllEngineSlot     s_engines[FONTLL_MAX_ENGINES];
static uint32_t             s_engine_rr = 0u;

static FontllBmpTable       s_bmp_tables[FONTLL_BMP_MAX_FONTS];
static uint8_t              s_bmp_hash[FONTLL_BMP_HASH_SIZE]; // slot index + 1 (0 = none)
static uint32_t             s_bmp_rr = 0u;

static FontllGlyphEntry     s_glyph_cache[FONTLL_GLYPH_CACHE_SIZE];
static FontllKernEntry      s_kern_cache[FONTLL_KERN_CACHE_SIZE];
static FontllTcFontMapEntry s_tc_fmap[FONTLL_TC_FMAP_SIZE];
static FontllTcKernEntry    s_tc_kern_cache[FONTLL_TC_KERN_SIZE];
static FontCalcRectEntry    s_calc_rect_cache[FONTLL_CALC_RECT_SIZE];
static uint32_t             s_calc_rect_tags[FONTLL_CALC_RECT_SIZE];
static uint8_t              s_calc_rect_set_rr[FONTLL_CALC_RECT_SETS];

static inline uint32_t seq_begin_write(uint32_t *seq) {
    uint32_t v = *seq + 1u;
    __atomic_store_n(seq, v, __ATOMIC_RELEASE);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    return v;
}

static inline void seq_end_write(uint32_t *seq, uint32_t odd_v) {
    __atomic_store_n(seq, odd_v + 1u, __ATOMIC_RELEASE);
}

void fontll_hle_reset_caches(void) {
    fontll_lock();
    uint32_t ep = s_global_font_epoch;
    __atomic_store_n(&s_global_font_epoch, ep + 1u, __ATOMIC_RELEASE);
    memset(s_engines, 0, sizeof(s_engines));
    memset(s_bmp_tables, 0, sizeof(s_bmp_tables));
    memset(s_bmp_hash, 0, sizeof(s_bmp_hash));
    memset(s_glyph_cache, 0, sizeof(s_glyph_cache));
    memset(s_kern_cache, 0, sizeof(s_kern_cache));
    memset(s_tc_fmap, 0, sizeof(s_tc_fmap));
    memset(s_tc_kern_cache, 0, sizeof(s_tc_kern_cache));
    memset(s_calc_rect_cache, 0, sizeof(s_calc_rect_cache));
    memset(s_calc_rect_tags, 0, sizeof(s_calc_rect_tags));
    memset(s_calc_rect_set_rr, 0, sizeof(s_calc_rect_set_rr));
    s_engine_rr = 0u;
    s_bmp_rr = 0u;
    __atomic_store_n(&s_global_font_epoch, 2u, __ATOMIC_RELEASE);
    fontll_unlock();
}

static FontllEngineSlot *find_engine_locked(uint32_t eng) {
    for (uint32_t i = 0u; i < FONTLL_MAX_ENGINES; i++) {
        if (s_engines[i].engine_ga == eng) return &s_engines[i];
    }
    return NULL;
}

static FontllEngineSlot *get_or_alloc_engine_locked(uint32_t eng) {
    FontllEngineSlot *empty = NULL;
    for (uint32_t i = 0u; i < FONTLL_MAX_ENGINES; i++) {
        if (s_engines[i].engine_ga == eng) return &s_engines[i];
        if (!empty && s_engines[i].engine_ga == 0u) empty = &s_engines[i];
    }
    FontllEngineSlot *slot = empty ? empty : &s_engines[(s_engine_rr++) & (FONTLL_MAX_ENGINES - 1u)];
    uint32_t s = seq_begin_write(&slot->seq);
    slot->engine_ga      = eng;
    slot->last_font_desc = 0u;
    slot->last_cmap_pe   = 0u;
    slot->last_ret       = 0u;
    slot->valid          = 0u;
    slot->last_name[0]   = '\0';
    seq_end_write(&slot->seq, s);
    return slot;
}

static void bump_global_font_epoch_locked(void) {
    uint32_t ep = s_global_font_epoch;
    __atomic_store_n(&s_global_font_epoch, ep + 1u, __ATOMIC_RELEASE);
    uint32_t next_ep = ep + 2u;
    if (next_ep < 2u) {
        // Wrapped around 2^32: clear epoch tags while global epoch is odd
        for (uint32_t i = 0u; i < FONTLL_BMP_MAX_FONTS; i++) s_bmp_tables[i].epoch = 0u;
        memset(s_bmp_hash, 0, sizeof(s_bmp_hash));
        for (uint32_t i = 0u; i < FONTLL_GLYPH_CACHE_SIZE; i++) s_glyph_cache[i].epoch = 0u;
        for (uint32_t i = 0u; i < FONTLL_KERN_CACHE_SIZE; i++) s_kern_cache[i].epoch = 0u;
        for (uint32_t i = 0u; i < FONTLL_TC_FMAP_SIZE; i++) s_tc_fmap[i].epoch = 0u;
        for (uint32_t i = 0u; i < FONTLL_TC_KERN_SIZE; i++) s_tc_kern_cache[i].epoch = 0u;
        for (uint32_t i = 0u; i < FONTLL_CALC_RECT_SIZE; i++) {
            s_calc_rect_cache[i].epoch = 0u;
            s_calc_rect_tags[i] = 0u;
        }
        next_ep = 2u;
    }
    __atomic_store_n(&s_global_font_epoch, next_ep, __ATOMIC_RELEASE);
}

// Atomically advances s_global_font_epoch (EVEN -> ODD -> EVEN under fontll_lock(),
// ZERO lwarx/stwcx.) so UpdateTextureCache / CompleteTextureCache invalidate
// fontll_hle & TextBox print memoization caches cleanly across all cores.
void fontll_hle_bump_epoch(void) {
    fontll_lock();
    bump_global_font_epoch_locked();
    fontll_unlock();
}

static void invalidate_engine_and_epoch(uint32_t eng, bool bump_epoch) {
    fontll_lock();
    FontllEngineSlot *slot = find_engine_locked(eng);
    if (slot) {
        uint32_t s = seq_begin_write(&slot->seq);
        slot->valid          = 0u;
        slot->last_font_desc = 0u;
        slot->last_cmap_pe   = 0u;
        slot->last_name[0]   = '\0';
        seq_end_write(&slot->seq, s);
    }
    if (bump_epoch) {
        bump_global_font_epoch_locked();
    }
    fontll_unlock();
}

// ============================================================================
// Pure native C leaf HLEs:
//   - SetBoldWeight   (0x052fc1e0 -> FS_set_bold_pct      0x05300920)
//   - SetOutlineWidth (0x052fc200 -> FS_set_outline_width 0x05300960)
//   - SetFlags        (0x052fc1f0 -> FS_set_flags         0x052ffbb0)
//   - SetAutoHint     (0x052fcb00 -> FS_set_flags         0x052ffbb0)
//   - GetError        (0x052fcab0 -> FS_error             0x053002c0)
// ============================================================================

static inline uint32_t native_set_bold_weight(uint8_t *m, uint32_t eng, uint32_t pct) {
    if (pct > 0x10000u) {
        m_st32(m, eng + 0x48u, 0x265u);
        return 0x265u;
    }
    m_st32(m, eng + 0x64u, pct);
    m_st32(m, eng + 0x48u, 0u);
    return 0u;
}

void hle_fontll_set_bold_weight(Cpu *c) {
    uint32_t ret = native_set_bold_weight(c->mem, (uint32_t)c->x[0], (uint32_t)c->x[1]);
    c->x[0] = (uint64_t)ret;
}

static inline uint32_t native_set_outline_width(uint8_t *m, uint32_t eng, uint16_t width) {
    if ((uint16_t)(width - 1u) > 9u) {
        m_st32(m, eng + 0x48u, 0x266u);
        return 0x266u;
    }
    m_st16(m, eng + 0x72u, width);
    m_st32(m, eng + 0x48u, 0u);
    return 0u;
}

void hle_fontll_set_outline_width(Cpu *c) {
    uint32_t ret = native_set_outline_width(c->mem, (uint32_t)c->x[0], (uint16_t)c->x[1]);
    c->x[0] = (uint64_t)ret;
}

// Exact 100% bit-exact match of SDK FS_set_flags (0x052ffbb0..0x052fffbc)
static uint32_t native_fs_set_flags(uint8_t *m, uint32_t eng, uint32_t flag) {
    m_st32(m, eng + 0x48u, 0u);
    uint32_t cur = m_ld32(m, eng + 0x4cu);
    switch (flag) {
        case 0x00000004u:
        case 0x00000008u:
        case 0x00000010u:
        case 0x00000020u:
        case 0x00000040u:
        case 0x00000080u:
        case 0x00000100u:
            m_st32(m, eng + 0x4cu, (cur & 0xfffffe03u) | flag);
            return 0u;
        case 0xfffffe03u:
            m_st32(m, eng + 0x4cu, cur & 0xfffffe03u);
            return 0u;

        case 0x00000001u:
        case 0x00000002u:
        case 0x00001000u:
        case 0x00002000u:
        case 0x00004000u:
        case 0x00400000u:
        case 0x00800000u:
        case 0x01000000u:
        case 0x02000000u:
            m_st32(m, eng + 0x4cu, cur | flag);
            return 0u;

        case 0xfffffffeu: // ~0x1
        case 0xfffffffdu: // ~0x2
        case 0xfffffdffu: // ~0x200
        case 0xfffffbffu: // ~0x400
        case 0xfffff7ffu: // ~0x800
        case 0xffffefffu: // ~0x1000
        case 0xffffdfffu: // ~0x2000
        case 0xffffcfffu: // ~0x3000
        case 0xffffbfffu: // ~0x4000
        case 0xffbfffffu: // ~0x400000
        case 0xff7fffffu: // ~0x800000
        case 0xfeffffffu: // ~0x1000000
        case 0xfdffffffu: // ~0x2000000
            m_st32(m, eng + 0x4cu, cur & flag);
            return 0u;

        case 0x00000200u:
        case 0x00000400u:
        case 0x00000800u:
            m_st32(m, eng + 0x4cu, (cur & 0xfffff1ffu) | flag);
            return 0u;

        case 0x00008000u:
        case 0xffff7fffu:
            m_st32(m, eng + 0x48u, 0x1b6u);
            return 0x1b6u;

        case 0x00010000u:
        case 0x00020000u:
        case 0x00040000u:
            m_st32(m, eng + 0x4cu, (cur & 0xfff8ffffu) | flag);
            return 0u;

        case 0xfffeffffu: // ~0x10000
        case 0xfffdffffu: // ~0x20000
        case 0xfffbffffu: // ~0x40000
            m_st32(m, eng + 0x4cu, cur & 0xfff8ffffu);
            return 0u;

        default:
            m_st32(m, eng + 0x48u, 0x264u);
            return 0x264u;
    }
}

static inline uint32_t native_set_flags_enum(Cpu *c, uint32_t eng, uint32_t flag_idx) {
    static const uint32_t k_flags_lut[3] = {
        0xfffffe03u, // Flags_NoEffect (0)
        0x00000080u, // Flags_Shadow   (1)
        0x00000040u  // Flags_Outlined (2)
    };
    if (flag_idx < 3u) {
        return native_fs_set_flags(c->mem, eng, k_flags_lut[flag_idx]);
    }
    c->x[0] = (uint64_t)eng;
    c->x[1] = (uint64_t)flag_idx;
#ifndef FONTLL_HLE_STANDALONE
    call_orig_fn(c, &s_orig_set_flags, ADDR_FONTLL_SET_FLAGS);
#else
    guest_call(c, ADDR_FONTLL_SET_FLAGS);
#endif
    return (uint32_t)c->x[0];
}

void hle_fontll_set_flags(Cpu *c) {
    uint32_t ret = native_set_flags_enum(c, (uint32_t)c->x[0], (uint32_t)c->x[1]);
    c->x[0] = (uint64_t)ret;
}

void hle_fontll_set_auto_hint(Cpu *c) {
    uint32_t eng    = (uint32_t)c->x[0];
    uint32_t enable = (uint32_t)c->x[1];
    uint32_t flag   = (enable & 1u) ? 0x01000000u : 0xfeffffffu;
    c->x[0] = (uint64_t)native_fs_set_flags(c->mem, eng, flag);
}

void hle_fontll_get_error(Cpu *c) {
    uint32_t eng = (uint32_t)c->x[0];
    c->x[0] = (uint64_t)m_ld32(c->mem, eng + 0x48u);
}

// ============================================================================
// Native C hot path for ScalableFontEngine::SetScale (0x052fc1d0 -> FSS_set_scale 0x053002d0)
// Eliminates get_scale_inputs (4.2% PC!) and lifted FSS_set_scale overhead completely
// whenever s01 == 0 && s10 == 0 and the matching fscale nodes already exist in the LRU list.
// ============================================================================

static bool try_native_set_scale(uint8_t *m, uint32_t eng,
                                 int32_t s00, int32_t s01, int32_t s10, int32_t s11,
                                 uint32_t *out_ret) {
    uint32_t font_desc = m_ld32(m, eng + 0x10u);
    if (font_desc == 0u) {
        m_st32(m, eng + 0x48u, 0x131u);
        *out_ret = 0x131u;
        return true;
    }
    // Only handle orthogonal scales (s01 == 0 && s10 == 0) natively; rotated/sheared fall back.
    if (s01 != 0 || s10 != 0) return false;

    uint16_t num_sub    = m_ld16(m, font_desc + 0x20u);
    uint32_t ts_entries = m_ld32(m, eng + 0x20u);

    // Exact get_scale_inputs(s00, 0, 0, s11): y_scale = abs(s11) (wrapping INT32_MIN)
    uint32_t y_scale = (s11 < 0) ? (uint32_t)(0u - (uint32_t)s11) : (uint32_t)s11;
    uint16_t ppem    = (uint16_t)((y_scale + 0x8000u) >> 16);

    if (num_sub == 0u) {
        m_st32(m, eng + 0x50u, (uint32_t)s00);
        m_st32(m, eng + 0x54u, 0u);
        m_st32(m, eng + 0x58u, 0u);
        m_st32(m, eng + 0x5cu, (uint32_t)s11);
        m_st16(m, eng + 0x70u, ppem);
        m_st32(m, eng + 0x48u, 0u);
        *out_ret = 0u;
        return true;
    }
    if (ts_entries == 0u) {
        m_st32(m, eng + 0x50u, (uint32_t)s00);
        m_st32(m, eng + 0x54u, 0u);
        m_st32(m, eng + 0x58u, 0u);
        m_st32(m, eng + 0x5cu, (uint32_t)s11);
        m_st16(m, eng + 0x70u, ppem);
        m_st32(m, eng + 0x48u, 0x13bu);
        *out_ret = 0x13bu;
        return true;
    }

    uint32_t client_mgr = m_ld32(m, eng + 0x80u);
    if (client_mgr == 0u) return false;

    uint32_t eng_bold = m_ld32(m, eng + 0x64u);

    // Ultra-fast 1-subfont short-circuit (99.9% of all ACNH SetScale calls!)
    if (num_sub == 1u) {
        uint32_t desc = m_ld32(m, ts_entries);
        uint32_t sub  = m_ld32(m, desc + 0x38u);
        if (m_ld16(m, desc + 0x44u) != 0u || m_ld8(m, desc + 0x2bu) != 0u) return false;

        int32_t cs00 = s00, cs11 = s11;
        if ((m_ld8(m, sub + 0x24u) & 0x40u) != 0u && cs11 >= 1 && cs00 >= 1) {
            uint32_t w9  = (uint32_t)cs00 >> 16;
            uint32_t w10 = (uint32_t)cs11 >> 16;
            if ((cs00 & 0x10000) != 0) w9  -= 1u;
            if ((cs11 & 0x10000) != 0) w10 -= 1u;
            cs00 = (int32_t)(w9 << 16);
            cs11 = (int32_t)(w10 << 16);
        }
        uint32_t target_bold = eng_bold + m_ld32(m, desc + 0x2cu);

        // Guard shared client_mgr+8 LRU list traversal, head splicing, and fscale->refcount updates
        fontll_lock();
        uint32_t head = m_ld32(m, client_mgr + 8u);
        uint32_t prev = 0u;
        uint32_t cur  = head;
        while (cur != 0u) {
            if (m_ld32(m, cur + 0x00u) == sub &&
                m_ld32(m, cur + 0x08u) == (uint32_t)cs00 &&
                m_ld32(m, cur + 0x0cu) == 0u &&
                m_ld32(m, cur + 0x10u) == 0u &&
                m_ld32(m, cur + 0x14u) == (uint32_t)cs11 &&
                m_ld16(m, cur + 0x18u) == 0u &&
                m_ld32(m, cur + 0x20u) == target_bold) {
                // Commit exact FSS_set_scale state
                m_st32(m, eng + 0x50u, (uint32_t)s00);
                m_st32(m, eng + 0x54u, 0u);
                m_st32(m, eng + 0x58u, 0u);
                m_st32(m, eng + 0x5cu, (uint32_t)s11);
                m_st16(m, eng + 0x70u, ppem);
                if (cur != head) {
                    if (prev != 0u) {
                        m_st64(m, prev + 0x120u, m_ld64(m, cur + 0x120u));
                    }
                    m_st64(m, cur + 0x120u, (uint64_t)head);
                    m_st64(m, client_mgr + 8u, (uint64_t)cur);
                }
                uint32_t old_fs = m_ld32(m, ts_entries + 8u);
                if (old_fs != cur) {
                    if (old_fs != 0u) {
                        m_st32(m, old_fs + 0x114u, m_ld32(m, old_fs + 0x114u) - 1u);
                    }
                    m_st64(m, ts_entries + 8u, (uint64_t)cur);
                    m_st32(m, cur + 0x114u, m_ld32(m, cur + 0x114u) + 1u);
                }
                m_st16(m, eng + 0x28u, 0u);
                m_st64(m, eng + 0x30u, (uint64_t)sub);
                m_st64(m, eng + 0x38u, (uint64_t)cur);
                m_st32(m, eng + 0x48u, 0u);
                fontll_unlock();
                *out_ret = 0u;
                return true;
            }
            prev = cur;
            cur  = m_ld32(m, cur + 0x120u);
        }
        fontll_unlock();
        return false; // Not in LRU list yet -> let guest allocate 0x128-byte fscale
    }

    // Multi-subfont path (num_sub >= 2): prepare descriptors lock-free, then verify & splice under fontll_lock()
    if (num_sub > 16u) return false;
    int32_t  adj_s00[16], adj_s11[16];
    uint32_t adj_bold[16], subs[16];
    for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
        uint32_t desc = m_ld32(m, ts_entries + i * 0x18u);
        uint32_t sub  = m_ld32(m, desc + 0x38u);
        if (m_ld16(m, desc + 0x44u) != 0u || m_ld8(m, desc + 0x2bu) != 0u) return false;

        int32_t cs00 = s00, cs11 = s11;
        if ((m_ld8(m, sub + 0x24u) & 0x40u) != 0u && cs11 >= 1 && cs00 >= 1) {
            uint32_t w9  = (uint32_t)cs00 >> 16;
            uint32_t w10 = (uint32_t)cs11 >> 16;
            if ((cs00 & 0x10000) != 0) w9  -= 1u;
            if ((cs11 & 0x10000) != 0) w10 -= 1u;
            cs00 = (int32_t)(w9 << 16);
            cs11 = (int32_t)(w10 << 16);
        }
        adj_s00[i]  = cs00;
        adj_s11[i]  = cs11;
        adj_bold[i] = eng_bold + m_ld32(m, desc + 0x2cu);
        subs[i]     = sub;
    }

    fontll_lock();
    uint32_t head = m_ld32(m, client_mgr + 8u);
    if (head == 0u) {
        fontll_unlock();
        return false;
    }
    for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
        bool found = false;
        for (uint32_t cur = head; cur != 0u; cur = m_ld32(m, cur + 0x120u)) {
            if (m_ld32(m, cur + 0x00u) == subs[i] &&
                m_ld32(m, cur + 0x08u) == (uint32_t)adj_s00[i] &&
                m_ld32(m, cur + 0x0cu) == 0u &&
                m_ld32(m, cur + 0x10u) == 0u &&
                m_ld32(m, cur + 0x14u) == (uint32_t)adj_s11[i] &&
                m_ld16(m, cur + 0x18u) == 0u &&
                m_ld32(m, cur + 0x20u) == adj_bold[i]) {
                found = true;
                break;
            }
        }
        if (!found) {
            fontll_unlock();
            return false;
        }
    }

    // All subfonts verified -> commit exact FSS_set_scale updates in order
    m_st32(m, eng + 0x50u, (uint32_t)s00);
    m_st32(m, eng + 0x54u, 0u);
    m_st32(m, eng + 0x58u, 0u);
    m_st32(m, eng + 0x5cu, (uint32_t)s11);
    m_st16(m, eng + 0x70u, ppem);

    for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
        uint32_t ent = ts_entries + i * 0x18u;
        uint32_t cur_head = m_ld32(m, client_mgr + 8u);
        uint32_t prev = 0u;
        uint32_t cur  = cur_head;
        while (cur != 0u) {
            if (m_ld32(m, cur + 0x00u) == subs[i] &&
                m_ld32(m, cur + 0x08u) == (uint32_t)adj_s00[i] &&
                m_ld32(m, cur + 0x0cu) == 0u &&
                m_ld32(m, cur + 0x10u) == 0u &&
                m_ld32(m, cur + 0x14u) == (uint32_t)adj_s11[i] &&
                m_ld16(m, cur + 0x18u) == 0u &&
                m_ld32(m, cur + 0x20u) == adj_bold[i]) {
                break;
            }
            prev = cur;
            cur  = m_ld32(m, cur + 0x120u);
        }
        if (cur != cur_head) {
            if (prev != 0u) {
                m_st64(m, prev + 0x120u, m_ld64(m, cur + 0x120u));
            }
            m_st64(m, cur + 0x120u, (uint64_t)cur_head);
            m_st64(m, client_mgr + 8u, (uint64_t)cur);
        }
        uint32_t old_fs = m_ld32(m, ent + 8u);
        if (old_fs != cur) {
            if (old_fs != 0u) {
                m_st32(m, old_fs + 0x114u, m_ld32(m, old_fs + 0x114u) - 1u);
            }
            m_st64(m, ent + 8u, (uint64_t)cur);
            m_st32(m, cur + 0x114u, m_ld32(m, cur + 0x114u) + 1u);
        }
        m_st16(m, eng + 0x28u, (uint16_t)i);
        m_st64(m, eng + 0x30u, (uint64_t)subs[i]);
        m_st64(m, eng + 0x38u, (uint64_t)cur);
    }
    m_st32(m, eng + 0x48u, 0u);
    fontll_unlock();
    *out_ret = 0u;
    return true;
}

static uint32_t fontll_set_scale_direct(Cpu *c, uint32_t eng,
                                        int32_t s00, int32_t s01, int32_t s10, int32_t s11) {
    uint32_t ret = 0u;
    if (try_native_set_scale(c->mem, eng, s00, s01, s10, s11, &ret)) {
        return ret;
    }
    c->x[0] = (uint64_t)eng;
    c->x[1] = (uint64_t)(uint32_t)s00;
    c->x[2] = (uint64_t)(uint32_t)s01;
    c->x[3] = (uint64_t)(uint32_t)s10;
    c->x[4] = (uint64_t)(uint32_t)s11;
#ifndef FONTLL_HLE_STANDALONE
    call_orig_fn(c, &s_orig_set_scale, ADDR_FONTLL_SET_SCALE);
#else
    guest_call(c, ADDR_FONTLL_SET_SCALE);
#endif
    return (uint32_t)c->x[0];
}

void hle_fontll_set_scale(Cpu *c) {
    uint32_t ret = fontll_set_scale_direct(
        c, (uint32_t)c->x[0],
        (int32_t)(uint32_t)c->x[1], (int32_t)(uint32_t)c->x[2],
        (int32_t)(uint32_t)c->x[3], (int32_t)(uint32_t)c->x[4]);
    c->x[0] = (uint64_t)ret;
}

// ============================================================================
// Native C hot path for ScalableFontEngine::SetFont (0x052fca60)
//   Exact match of FSS_set_font (0x053010b0) + TYPESET_clear (0x05336fb0) +
//   TYPESET_init (0x05336eb0) + FSS_set_cmap (0x052ffb30) + map_font (0x0530c600)
//   + sub_0530c800 (0x0530c800) when the target font is already loaded.
// ============================================================================

static uint32_t native_find_cmap_subtable(uint8_t *m, uint32_t eng, uint32_t sub,
                                          uint16_t plat, uint16_t enc) {
    m_st32(m, eng + 0x48u, 0u);
    uint32_t loaded = m_ld32(m, sub + 0x38u);
    uint32_t cmap   = m_ld32(m, loaded + 0x50u);
    uint16_t ntables = (uint16_t)(((uint16_t)m_ld8(m, cmap + 2u) << 8) | (uint16_t)m_ld8(m, cmap + 3u));
    for (uint32_t j = 0u; j < (uint32_t)ntables; j++) {
        uint32_t rec = cmap + 4u + (j << 3);
        uint16_t p = (uint16_t)(((uint16_t)m_ld8(m, rec + 0u) << 8) | (uint16_t)m_ld8(m, rec + 1u));
        if (p != plat) continue;
        uint16_t e = (uint16_t)(((uint16_t)m_ld8(m, rec + 2u) << 8) | (uint16_t)m_ld8(m, rec + 3u));
        if (e != enc) continue;
        uint32_t off_raw = m_ld32(m, rec + 4u);
        if (off_raw == 0u) break;
        uint32_t off_be = ((off_raw & 0x000000ffu) << 24) |
                          ((off_raw & 0x0000ff00u) << 8)  |
                          ((off_raw & 0x00ff0000u) >> 8)  |
                          ((off_raw & 0xff000000u) >> 24);
        m_st32(m, eng + 0x48u, 0u);
        return off_be;
    }
    m_st32(m, eng + 0x48u, 0x192u);
    return 0u;
}

static uint32_t native_set_cmap(uint8_t *m, uint32_t eng, uint32_t font_desc,
                                uint32_t ts_entries, uint16_t num_sub,
                                uint16_t plat, uint16_t enc) {
    m_st32(m, eng + 0x40u, 0xffffffffu);
    if (num_sub >= 2u && plat == 3u && enc == 10u) {
        uint32_t first_err = 0u;
        uint8_t  any_ok    = 0u;
        for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
            uint32_t ent  = ts_entries + i * 0x18u;
            uint32_t desc = m_ld32(m, ent);
            uint32_t sub  = m_ld32(m, desc + 0x38u);
            uint32_t off  = native_find_cmap_subtable(m, eng, sub, 3u, 10u);
            m_st32(m, ent + 0x10u, off);
            uint32_t err  = m_ld32(m, eng + 0x48u);
            if (err == 0u) {
                any_ok = 1u;
            } else {
                if (first_err == 0u) first_err = err;
                off = native_find_cmap_subtable(m, eng, sub, 3u, 1u);
                m_st32(m, ent + 0x10u, off);
                if (m_ld32(m, eng + 0x48u) != 0u) {
                    m_st32(m, eng + 0x48u, first_err);
                    return first_err;
                }
            }
        }
        if (!any_ok) {
            m_st32(m, eng + 0x48u, first_err);
            return first_err;
        }
        m_st16(m, eng + 0x40u, plat);
        m_st16(m, eng + 0x42u, enc);
        m_st32(m, eng + 0x48u, 0u);
        return 0u;
    }

    if (num_sub == 0u) {
        m_st16(m, eng + 0x40u, plat);
        m_st16(m, eng + 0x42u, enc);
        m_st32(m, eng + 0x48u, 0u);
        return 0u;
    }
    for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
        uint32_t ent  = ts_entries + i * 0x18u;
        uint32_t desc = m_ld32(m, ent);
        uint32_t sub  = m_ld32(m, desc + 0x38u);
        uint32_t off  = native_find_cmap_subtable(m, eng, sub, plat, enc);
        m_st32(m, ent + 0x10u, off);
        uint32_t err  = m_ld32(m, eng + 0x48u);
        if (err != 0u) return err;
    }
    (void)font_desc;
    m_st16(m, eng + 0x40u, plat);
    m_st16(m, eng + 0x42u, enc);
    m_st32(m, eng + 0x48u, 0u);
    return 0u;
}

static bool try_native_set_font(uint8_t *m, uint32_t eng, uint32_t name_ga, uint32_t *out_ret) {
    uint32_t font_desc = 0u;
    uint32_t client = eng;
    if (name_ga != 0u) {
        const char *target = (const char *)(m + name_ga);
        while (client != 0u) {
            uint32_t node = m_ld32(m, client + 8u);
            while (node != 0u) {
                uint32_t n_name = m_ld32(m, node);
                if (n_name != 0u && strcmp((const char *)(m + n_name), target) == 0) {
                    font_desc = m_ld32(m, node + 8u);
                    if (font_desc != 0u) goto found_font;
                    break;
                }
                node = m_ld32(m, node + 0x18u);
            }
            client = m_ld32(m, client);
        }
    } else {
        while (client != 0u) {
            uint32_t node = m_ld32(m, client + 8u);
            while (node != 0u) {
                if (m_ld32(m, node) == 0u) {
                    font_desc = m_ld32(m, node + 8u);
                    if (font_desc != 0u) goto found_font;
                    break;
                }
                node = m_ld32(m, node + 0x18u);
            }
            client = m_ld32(m, client);
        }
    }
    return false;

found_font:;
    uint32_t cur_font_desc = m_ld32(m, eng + 0x10u);
    uint16_t ts_cap        = m_ld16(m, eng + 0x18u);
    uint32_t ts_entries    = m_ld32(m, eng + 0x20u);
    uint16_t num_sub       = m_ld16(m, font_desc + 0x20u);

    if (cur_font_desc == font_desc) {
        if (num_sub > 0u) {
            if (ts_entries == 0u) return false;
            for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
                uint32_t desc = m_ld32(m, ts_entries + i * 0x18u);
                if (desc == 0u) return false;
                uint32_t sub = m_ld32(m, desc + 0x38u);
                if (sub == 0u || m_ld32(m, sub + 0x38u) == 0u) return false;
            }
        }
        m_st32(m, eng + 0x48u, 0u);
    } else {
        if (num_sub > ts_cap) return false;
        uint32_t desc_arr = m_ld32(m, font_desc + 0x28u);
        if (num_sub > 0u) {
            if (ts_entries == 0u || desc_arr == 0u) return false;
            for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
                uint32_t sub = m_ld32(m, desc_arr + i * 0x48u + 0x38u);
                if (sub == 0u || m_ld32(m, sub + 0x38u) == 0u) return false;
            }
        }

        // Exact TYPESET_clear (0x05336fb0)
        m_st32(m, eng + 0x48u, 0u);
        if (cur_font_desc != 0u) {
            uint32_t rc = m_ld32(m, cur_font_desc + 0x78u);
            m_st32(m, cur_font_desc + 0x78u, rc - 1u);
        }
        for (uint32_t i = 0u; i < (uint32_t)ts_cap; i++) {
            uint32_t fnt = m_ld32(m, ts_entries + i * 0x18u + 8u);
            if (fnt != 0u) {
                uint32_t rc = m_ld32(m, fnt + 0x114u);
                m_st32(m, fnt + 0x114u, rc - 1u);
                m_st64(m, ts_entries + i * 0x18u + 8u, 0ull);
            }
        }
        m_st64(m, eng + 0x10u, 0ull);

        // Exact TYPESET_init (0x05336eb0, num_sub <= ts_cap path)
        m_st64(m, eng + 0x10u, (uint64_t)font_desc);
        m_st32(m, font_desc + 0x78u, m_ld32(m, font_desc + 0x78u) + 1u);
        for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
            uint32_t ent = ts_entries + i * 0x18u;
            m_st64(m, ent + 0u, (uint64_t)(desc_arr + i * 0x48u));
            m_st64(m, ent + 8u, 0ull);
            m_st32(m, ent + 0x10u, 0u);
        }
        m_st32(m, eng + 0x48u, 0u);

        // Reset transient state (0x053012f4..0x05301300)
        m_st64(m, eng + 0x50u, 0ull);
        m_st64(m, eng + 0x58u, 0ull);
        m_st64(m, eng + 0x30u, 0ull);
        m_st64(m, eng + 0x38u, 0ull);
        m_st32(m, eng + 0x40u, 0xffffffffu);

        // Subfont flag update loop (0x05301304..0x05301488)
        for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
            uint32_t desc_i = m_ld32(m, ts_entries + i * 0x18u);
            uint32_t sub    = m_ld32(m, desc_i + 0x38u);
            m_st32(m, eng + 0x48u, 0u);
            uint8_t fmt = m_ld8(m, sub + 0x41u);
            if (fmt == 6u) continue;

            uint32_t loaded = m_ld32(m, sub + 0x38u);
            uint32_t p_head = m_ld32(m, loaded + 0x30u);
            uint32_t p_os2  = m_ld32(m, loaded + 0x38u);
            uint16_t w8     = m_ld16(m, p_head + 0x34u);
            uint16_t w9_os2 = m_ld16(m, p_os2 + 0x14u);
            uint32_t flags  = m_ld32(m, sub + 0x24u);
            if (w9_os2 != 0u) flags |= 0x200u;
            else              flags &= ~0x200u;
            m_st32(m, sub + 0x24u, flags);

            uint32_t hi = (uint32_t)w8 & 0xff00u;
            if (hi == 0x200u || ((uint16_t)(w8 - 0x602u) <= 0xfdu)) {
                flags |= 0xau;
                m_st32(m, sub + 0x24u, flags);
            } else if (hi == 0x700u) {
                flags |= 0x12u;
                m_st32(m, sub + 0x24u, flags);
                m_st32(m, eng + 0x48u, 0x207u);
            } else if (((uint32_t)w8 >> 1) == 0x4b2au) {
                flags |= 2u;
                m_st32(m, sub + 0x24u, flags);
            } else if (hi == 0x500u) {
                flags |= 0x10u;
                m_st32(m, sub + 0x24u, flags);
                m_st32(m, eng + 0x48u, 0x207u);
            } else if (hi == 0x400u) {
                flags |= 8u;
                m_st32(m, sub + 0x24u, flags);
            }
            if (w8 == 0x9655u || w8 == 0x602u) {
                flags = m_ld32(m, sub + 0x24u) | 0xc0u;
                m_st32(m, sub + 0x24u, flags);
            }
            uint32_t loaded2 = m_ld32(m, sub + 0x38u);
            if (m_ld64(m, loaded2 + 0xc8u) != 0ull) {
                flags = m_ld32(m, sub + 0x24u) | 4u;
                m_st32(m, sub + 0x24u, flags);
            }
        }
        uint32_t fss_err = (num_sub == 0u) ? 0u : m_ld32(m, eng + 0x48u);
        if (fss_err != 0u) {
            *out_ret = fss_err;
            return true;
        }
    }

    uint32_t cmap_err = native_set_cmap(m, eng, font_desc, ts_entries, num_sub, 3u, 10u);
    if (cmap_err != 0u) {
        cmap_err = native_set_cmap(m, eng, font_desc, ts_entries, num_sub, 3u, 1u);
    }
    *out_ret = cmap_err;
    return true;
}

static uint32_t fontll_set_font_direct(Cpu *c, uint32_t eng, uint32_t name_ga) {
    uint8_t *m = c->mem;

    char   name_buf[FONTLL_NAME_CAP];
    size_t name_len = 0u;
    bool   name_ok  = false;
    if (name_ga != 0u) {
        const char *src = (const char *)(m + name_ga);
        while (name_len < FONTLL_NAME_CAP - 1u && src[name_len] != '\0') {
            name_buf[name_len] = src[name_len];
            name_len++;
        }
        if (src[name_len] == '\0') {
            name_buf[name_len] = '\0';
            name_ok = true;
        }
    }

    // Fast path 1: Lock-free seqlocked same-font memoization (ZERO mutexes!)
    if (name_ok) {
        uint32_t cur_desc = m_ld32(m, eng + 0x10u);
        uint32_t cur_cmap = m_ld32(m, eng + 0x40u);
        uint32_t cur_ents = m_ld32(m, eng + 0x20u);
        if (cur_desc != 0u && cur_ents != 0u) {
            for (uint32_t i = 0u; i < FONTLL_MAX_ENGINES; i++) {
                const FontllEngineSlot *slot = &s_engines[i];
                uint32_t s1 = __atomic_load_n(&slot->seq, __ATOMIC_ACQUIRE);
                if ((s1 & 1u) != 0u) continue;
                if (slot->engine_ga != eng) continue;
                bool match = (slot->valid && slot->last_ret == 0u &&
                              slot->last_font_desc == cur_desc &&
                              slot->last_cmap_pe == cur_cmap &&
                              strcmp(slot->last_name, name_buf) == 0);
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                uint32_t s2 = __atomic_load_n(&slot->seq, __ATOMIC_ACQUIRE);
                if (s1 == s2) {
                    if (match) {
                        m_st32(m, eng + 0x48u, 0u);
                        return 0u;
                    }
                    break;
                }
            }
        }
    }

    // Fast path 2: Native C hot font-switch (already-loaded font, zero guest calls)
    uint32_t ret = 0u;
    bool handled = try_native_set_font(m, eng, name_ga, &ret);
    if (!handled) {
        c->x[0] = (uint64_t)eng;
        c->x[1] = (uint64_t)name_ga;
#ifndef FONTLL_HLE_STANDALONE
        call_orig_fn(c, &s_orig_set_font, ADDR_FONTLL_SET_FONT);
#else
        guest_call(c, ADDR_FONTLL_SET_FONT);
#endif
        ret = (uint32_t)c->x[0];
    }

    // Update engine slot under lock + seqlock
    uint32_t new_desc = m_ld32(m, eng + 0x10u);
    uint32_t new_cmap = m_ld32(m, eng + 0x40u);
    fontll_lock();
    FontllEngineSlot *slot = get_or_alloc_engine_locked(eng);
    uint32_t s = seq_begin_write(&slot->seq);
    if (ret == 0u && name_ok && new_desc != 0u) {
        memcpy(slot->last_name, name_buf, name_len + 1u);
        slot->last_font_desc = new_desc;
        slot->last_cmap_pe   = new_cmap;
        slot->last_ret       = 0u;
        slot->valid          = 1u;
    } else {
        slot->valid          = 0u;
        slot->last_font_desc = new_desc;
        slot->last_cmap_pe   = new_cmap;
        slot->last_ret       = ret;
        slot->last_name[0]   = '\0';
    }
    seq_end_write(&slot->seq, s);
    fontll_unlock();
    return ret;
}

void hle_fontll_set_font(Cpu *c) {
    uint32_t ret = fontll_set_font_direct(c, (uint32_t)c->x[0], (uint32_t)c->x[1]);
    c->x[0] = (uint64_t)ret;
}

// ============================================================================
// Per-font 64K BMP 2-bit table + 4096-entry glyph existence cache (LOCK-FREE READS!)
// ============================================================================

static inline uint32_t hash_bmp_font(uint32_t font_desc, uint32_t cmap_pe) {
    uint32_t h = (font_desc >> 4) ^ (cmap_pe * 0x9e3779b1u);
    h ^= h >> 16;
    return h & FONTLL_BMP_HASH_MASK;
}

static inline uint32_t hash_glyph_key(uint32_t font_desc, uint32_t cmap_pe, uint32_t cp) {
    uint32_t h = cp ^ (font_desc * 0x9e3779b1u) ^ (cmap_pe * 0x85ebca6bu);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h & FONTLL_GLYPH_CACHE_MASK;
}

// Lock-free lookup of (font_desc, cmap_pe, cp).
// Returns true on cache hit (writing *out_exists and *out_sub), false on miss.
static inline bool lookup_glyph_cached_lockfree(uint32_t ep, uint32_t font_desc,
                                                uint32_t cmap_pe, uint32_t cp,
                                                uint8_t *out_exists, uint16_t *out_sub) {
    if ((ep & 1u) != 0u) return false;

    // 1) O(1) collision-free 64K BMP 2-bit table lookup!
    if (cp < 0x10000u) {
        uint32_t h = hash_bmp_font(font_desc, cmap_pe);
        uint8_t  slot_p1 = __atomic_load_n(&s_bmp_hash[h], __ATOMIC_ACQUIRE);
        if (slot_p1 > 0u && slot_p1 <= FONTLL_BMP_MAX_FONTS) {
            const FontllBmpTable *t = &s_bmp_tables[slot_p1 - 1u];
            uint32_t s1 = __atomic_load_n(&t->seq, __ATOMIC_ACQUIRE);
            if ((s1 & 1u) == 0u && t->epoch == ep &&
                t->font_desc == font_desc && t->cmap_pe == cmap_pe) {
                uint8_t byte = __atomic_load_n(&t->bits[cp >> 2], __ATOMIC_RELAXED);
                uint8_t st   = (byte >> ((cp & 3u) << 1)) & 3u;
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                uint32_t s2  = __atomic_load_n(&t->seq, __ATOMIC_ACQUIRE);
                uint32_t ep2 = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
                if (s1 == s2 && ep == ep2) {
                    if (st == 1u) { *out_exists = 0u; *out_sub = 0u; return true; }
                    if (st == 2u) { *out_exists = 1u; *out_sub = 0u; return true; }
                    if (st == 0u) return false;
                    // st == 3 -> multi-subfont entry stored in s_glyph_cache
                }
            }
        }
        // Hash slot collision across >1 font mapping to same bucket -> linear probe 24 tables
        // (only happens if two active fonts hash to same 64-entry bucket)
        for (uint32_t i = 0u; i < FONTLL_BMP_MAX_FONTS; i++) {
            const FontllBmpTable *t = &s_bmp_tables[i];
            if (t->font_desc != font_desc) continue;
            uint32_t s1 = __atomic_load_n(&t->seq, __ATOMIC_ACQUIRE);
            if ((s1 & 1u) != 0u) continue;
            if (t->epoch == ep && t->font_desc == font_desc && t->cmap_pe == cmap_pe) {
                uint8_t byte = __atomic_load_n(&t->bits[cp >> 2], __ATOMIC_RELAXED);
                uint8_t st   = (byte >> ((cp & 3u) << 1)) & 3u;
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                uint32_t s2  = __atomic_load_n(&t->seq, __ATOMIC_ACQUIRE);
                uint32_t ep2 = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
                if (s1 == s2 && ep == ep2) {
                    if (st == 1u) { *out_exists = 0u; *out_sub = 0u; return true; }
                    if (st == 2u) { *out_exists = 1u; *out_sub = 0u; return true; }
                    if (st == 0u) return false;
                }
                break;
            }
        }
    }

    // 2) Fallback 4096-entry direct-mapped cache (non-BMP or multi-subfont sub_idx > 0)
    uint32_t idx = hash_glyph_key(font_desc, cmap_pe, cp);
    const FontllGlyphEntry *e = &s_glyph_cache[idx];
    uint32_t s1 = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
    if ((s1 & 1u) != 0u) return false;
    if (e->epoch == ep && e->font_desc == font_desc &&
        e->cmap_pe == cmap_pe && e->codepoint == cp) {
        uint16_t sub = e->sub_idx;
        uint8_t  ex  = e->exists;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t s2  = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
        uint32_t ep2 = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
        if (s1 == s2 && ep == ep2) {
            *out_exists = ex;
            *out_sub    = sub;
            return true;
        }
    }
    return false;
}

static void store_glyph_cached(uint32_t snap_epoch, uint32_t font_desc, uint32_t cmap_pe,
                               uint32_t cp, uint8_t exists, uint16_t sub_idx) {
    if (snap_epoch == 0u || (snap_epoch & 1u) != 0u) return;
    fontll_lock();
    if (s_global_font_epoch == snap_epoch) {
        if (cp < 0x10000u) {
            // Find or allocate BMP table for (snap_epoch, font_desc, cmap_pe)
            FontllBmpTable *tbl = NULL;
            uint32_t tbl_idx = 0u;
            int32_t  free_idx = -1;
            for (uint32_t i = 0u; i < FONTLL_BMP_MAX_FONTS; i++) {
                if (s_bmp_tables[i].epoch == snap_epoch &&
                    s_bmp_tables[i].font_desc == font_desc &&
                    s_bmp_tables[i].cmap_pe == cmap_pe) {
                    tbl = &s_bmp_tables[i];
                    tbl_idx = i;
                    break;
                }
                if (free_idx < 0 && s_bmp_tables[i].epoch != snap_epoch) {
                    free_idx = (int32_t)i;
                }
            }
            if (!tbl) {
                tbl_idx = (free_idx >= 0) ? (uint32_t)free_idx
                                          : ((s_bmp_rr++) % FONTLL_BMP_MAX_FONTS);
                tbl = &s_bmp_tables[tbl_idx];
                uint32_t s = seq_begin_write(&tbl->seq);
                memset(tbl->bits, 0, sizeof(tbl->bits));
                tbl->epoch     = snap_epoch;
                tbl->font_desc = font_desc;
                tbl->cmap_pe   = cmap_pe;
                seq_end_write(&tbl->seq, s);
            }
            uint8_t st = (sub_idx == 0u) ? (exists ? 2u : 1u) : 3u;
            uint32_t shift = (cp & 3u) << 1;
            uint8_t  cur_b = tbl->bits[cp >> 2];
            uint8_t  new_b = (uint8_t)((cur_b & ~(uint8_t)(3u << shift)) | (uint8_t)(st << shift));
            __atomic_store_n(&tbl->bits[cp >> 2], new_b, __ATOMIC_RELEASE);
            uint32_t h = hash_bmp_font(font_desc, cmap_pe);
            __atomic_store_n(&s_bmp_hash[h], (uint8_t)(tbl_idx + 1u), __ATOMIC_RELEASE);

            if (st != 3u) {
                fontll_unlock();
                return;
            }
        }
        // Non-BMP or multi-subfont (sub_idx > 0): store in 4096-entry cache
        uint32_t idx = hash_glyph_key(font_desc, cmap_pe, cp);
        FontllGlyphEntry *e = &s_glyph_cache[idx];
        uint32_t s = seq_begin_write(&e->seq);
        e->epoch     = snap_epoch;
        e->font_desc = font_desc;
        e->cmap_pe   = cmap_pe;
        e->codepoint = cp;
        e->sub_idx   = sub_idx;
        e->exists    = exists;
        seq_end_write(&e->seq, s);
    }
    fontll_unlock();
}

static uint32_t fontll_check_glyph_exist_direct(Cpu *c, uint32_t eng, uint32_t cp) {
    uint8_t *m          = c->mem;
    uint32_t font_desc  = m_ld32(m, eng + 0x10u);
    uint32_t cmap_pe    = m_ld32(m, eng + 0x40u);
    uint32_t ts_entries = m_ld32(m, eng + 0x20u);

    uint32_t snap_epoch = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
    if (font_desc != 0u && ts_entries != 0u) {
        uint8_t  hit_exists = 0u;
        uint16_t hit_sub    = 0u;
        if (lookup_glyph_cached_lockfree(snap_epoch, font_desc, cmap_pe, cp,
                                         &hit_exists, &hit_sub)) {
            uint16_t num_sub = m_ld16(m, font_desc + 0x20u);
            if ((uint32_t)hit_sub < (uint32_t)num_sub) {
                uint32_t ent  = ts_entries + (uint32_t)hit_sub * 0x18u;
                uint32_t desc = m_ld32(m, ent);
                m_st16(m, eng + 0x28u, hit_sub);
                m_st64(m, eng + 0x30u, (uint64_t)m_ld32(m, desc + 0x38u));
                m_st64(m, eng + 0x38u, m_ld64(m, ent + 8u));
                m_st32(m, eng + 0x48u, 0u);
                return (uint32_t)hit_exists;
            }
        }
    }

    // Cache miss -> call original CheckGlyphExist unlocked
    c->x[0] = (uint64_t)eng;
    c->x[1] = (uint64_t)cp;
#ifndef FONTLL_HLE_STANDALONE
    call_orig_fn(c, &s_orig_check_glyph_exist, ADDR_FONTLL_CHECK_GLYPH_EXIST);
#else
    guest_call(c, ADDR_FONTLL_CHECK_GLYPH_EXIST);
#endif
    uint32_t ret = (uint32_t)c->x[0];

    uint32_t err = m_ld32(m, eng + 0x48u);
    if (err == 0u && font_desc != 0u && ts_entries != 0u &&
        m_ld32(m, eng + 0x10u) == font_desc &&
        m_ld32(m, eng + 0x40u) == cmap_pe) {
        uint16_t sub_idx = m_ld16(m, eng + 0x28u);
        uint8_t  exists  = (uint8_t)(ret & 1u);
        store_glyph_cached(snap_epoch, font_desc, cmap_pe, cp, exists, sub_idx);
    }
    return ret;
}

void hle_fontll_check_glyph_exist(Cpu *c) {
    uint32_t ret = fontll_check_glyph_exist_direct(c, (uint32_t)c->x[0], (uint32_t)c->x[1]);
    c->x[0] = (uint64_t)ret;
}

// ============================================================================
// ScalableFontEngine::GetKerning (0x052fc240) — 2048-entry lock-free seqlocked cache
// ============================================================================

static inline uint32_t hash_kern_key(uint32_t font_desc, uint32_t s00, uint32_t s11,
                                     uint32_t c1, uint32_t c2) {
    uint32_t h = (c1 * 0x9e3779b1u) ^ (c2 * 0x85ebca6bu) ^
                 (font_desc * 0xc2b2ae35u) ^ (s00 ^ (s11 >> 7));
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h & FONTLL_KERN_CACHE_MASK;
}

static uint32_t fontll_get_kerning_direct(Cpu *c, uint32_t eng,
                                          uint32_t dx_ga, uint32_t dy_ga,
                                          uint32_t c1, uint32_t c2,
                                          int32_t *out_dx, int32_t *out_dy) {
    uint8_t *m          = c->mem;
    uint32_t font_desc  = m_ld32(m, eng + 0x10u);
    uint32_t ts_entries = m_ld32(m, eng + 0x20u);
    uint32_t cmap_pe    = m_ld32(m, eng + 0x40u);
    uint32_t flags      = m_ld32(m, eng + 0x4cu);
    uint32_t s00        = m_ld32(m, eng + 0x50u);
    uint32_t s01        = m_ld32(m, eng + 0x54u);
    uint32_t s10        = m_ld32(m, eng + 0x58u);
    uint32_t s11        = m_ld32(m, eng + 0x5cu);
    uint32_t bold       = m_ld32(m, eng + 0x64u);
    uint32_t outline    = (uint32_t)m_ld16(m, eng + 0x72u);

    uint32_t snap_epoch = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
    if ((snap_epoch & 1u) == 0u && font_desc != 0u && ts_entries != 0u) {
        uint32_t idx = hash_kern_key(font_desc, s00, s11, c1, c2);
        const FontllKernEntry *e = &s_kern_cache[idx];
        uint32_t s1 = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
        if ((s1 & 1u) == 0u &&
            e->epoch == snap_epoch &&
            e->font_desc == font_desc &&
            e->cmap_pe == cmap_pe &&
            e->flags == flags &&
            e->s00 == s00 && e->s01 == s01 && e->s10 == s10 && e->s11 == s11 &&
            e->bold == bold && e->outline == outline &&
            e->c1 == c1 && e->c2 == c2) {
            int32_t  hit_dx  = e->dx;
            int32_t  hit_dy  = e->dy;
            uint16_t hit_sub = e->sub_idx;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            uint32_t s2  = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
            uint32_t ep2 = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
            if (s1 == s2 && snap_epoch == ep2) {
                uint16_t num_sub = m_ld16(m, font_desc + 0x20u);
                if ((uint32_t)hit_sub < (uint32_t)num_sub) {
                    uint32_t ent = ts_entries + (uint32_t)hit_sub * 0x18u;
                    uint64_t fnt_scale = m_ld64(m, ent + 8u);
                    if (fnt_scale != 0ull) {
                        uint32_t desc = m_ld32(m, ent);
                        if (dx_ga) m_st32(m, dx_ga, (uint32_t)hit_dx);
                        if (dy_ga) m_st32(m, dy_ga, (uint32_t)hit_dy);
                        if (out_dx) *out_dx = hit_dx;
                        if (out_dy) *out_dy = hit_dy;
                        m_st16(m, eng + 0x28u, hit_sub);
                        m_st64(m, eng + 0x30u, (uint64_t)m_ld32(m, desc + 0x38u));
                        m_st64(m, eng + 0x38u, fnt_scale);
                        m_st32(m, eng + 0x48u, 0u);
                        return 0u;
                    }
                }
            }
        }
    }

    // Cache miss -> call original GetKerning unlocked (allocate temp guest stack if needed)
    bool temp_stack = (dx_ga == 0u || dy_ga == 0u);
    if (temp_stack) {
        c->sp -= 16ull;
        dx_ga = (uint32_t)c->sp;
        dy_ga = dx_ga + 4u;
        m_st32(m, dx_ga, 0u);
        m_st32(m, dy_ga, 0u);
    }
    c->x[0] = (uint64_t)eng;
    c->x[1] = (uint64_t)dx_ga;
    c->x[2] = (uint64_t)dy_ga;
    c->x[3] = (uint64_t)c1;
    c->x[4] = (uint64_t)c2;
#ifndef FONTLL_HLE_STANDALONE
    call_orig_fn(c, &s_orig_get_kerning, ADDR_FONTLL_GET_KERNING);
#else
    guest_call(c, ADDR_FONTLL_GET_KERNING);
#endif
    uint32_t ret = (uint32_t)c->x[0];
    int32_t  dx  = (int32_t)m_ld32(m, dx_ga);
    int32_t  dy  = (int32_t)m_ld32(m, dy_ga);
    if (temp_stack) {
        c->sp += 16ull;
    }
    if (out_dx) *out_dx = dx;
    if (out_dy) *out_dy = dy;

    if (ret == 0u && m_ld32(m, eng + 0x48u) == 0u &&
        font_desc != 0u && ts_entries != 0u &&
        m_ld32(m, eng + 0x10u) == font_desc &&
        m_ld32(m, eng + 0x40u) == cmap_pe) {
        uint16_t sub_idx = m_ld16(m, eng + 0x28u);
        uint16_t num_sub = m_ld16(m, font_desc + 0x20u);
        if ((uint32_t)sub_idx < (uint32_t)num_sub &&
            m_ld64(m, ts_entries + (uint32_t)sub_idx * 0x18u + 8u) != 0ull) {
            uint32_t idx = hash_kern_key(font_desc, s00, s11, c1, c2);
            fontll_lock();
            if (s_global_font_epoch == snap_epoch && (snap_epoch & 1u) == 0u) {
                FontllKernEntry *e = &s_kern_cache[idx];
                uint32_t s = seq_begin_write(&e->seq);
                e->epoch     = snap_epoch;
                e->font_desc = font_desc;
                e->cmap_pe   = cmap_pe;
                e->flags     = flags;
                e->s00       = s00;
                e->s01       = s01;
                e->s10       = s10;
                e->s11       = s11;
                e->bold      = bold;
                e->outline   = outline;
                e->c1        = c1;
                e->c2        = c2;
                e->dx        = dx;
                e->dy        = dy;
                e->sub_idx   = sub_idx;
                seq_end_write(&e->seq, s);
            }
            fontll_unlock();
        }
    }
    return ret;
}

void hle_fontll_get_kerning(Cpu *c) {
    uint32_t ret = fontll_get_kerning_direct(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2],
        (uint32_t)c->x[3], (uint32_t)c->x[4], NULL, NULL);
    c->x[0] = (uint64_t)ret;
}

// ============================================================================
// Native C map_char fast-path + exact OTF kerning suite:
//   - BinarySearchForOtfKerning   (0x052fc9b0)
//   - AcquireRawOtfKerningFirst   (0x052fc730)
//   - AcquireOtfKerningFirst      (0x052fc650)
//   - AcquireRawOtfKerningLast    (0x052fc8e0)
//   - AcquireOtfKerningLast       (0x052fc7f0)
//   - AcquireRawOtfKerning        (0x052fc450)
//   - AcquireOtfKerning           (0x052fc400)
// ============================================================================

static uint16_t fast_map_char(Cpu *c, uint32_t eng, uint32_t cp) {
    uint8_t *m = c->mem;
    uint32_t font_desc = m_ld32(m, eng + 0x10u);
    if (font_desc != 0u && (cp >> 16) == 0u && (m_ld8(m, eng + 0x4du) & 0x40u) == 0u) {
        uint16_t plat = m_ld16(m, eng + 0x40u);
        uint16_t enc  = m_ld16(m, eng + 0x42u);
        uint16_t num_sub = m_ld16(m, font_desc + 0x20u);
        uint32_t ts_entries = m_ld32(m, eng + 0x20u);
        if (plat == 3u && (enc == 10u || enc == 1u) && num_sub > 0u && ts_entries != 0u) {
            uint32_t hash = cp * 0x41a7u;
            bool all_cached_zero = true;
            for (uint32_t i = 0u; i < (uint32_t)num_sub; i++) {
                uint32_t ent  = ts_entries + i * 0x18u;
                uint32_t desc = m_ld32(m, ent);
                uint32_t sub  = m_ld32(m, desc + 0x38u);
                if (sub == 0u) { all_cached_zero = false; break; }
                uint32_t cache_ptr = m_ld32(m, sub + 0x28u);
                if (cache_ptr == 0u) { all_cached_zero = false; break; }
                uint16_t mask = m_ld16(m, sub + 0x30u);
                uint32_t slot = (hash & (uint32_t)mask) & 0xffffu;
                uint32_t entry_ga = cache_ptr + (slot << 2);
                if (m_ld16(m, entry_ga) != (uint16_t)cp) {
                    all_cached_zero = false;
                    break;
                }
                uint16_t gid = m_ld16(m, entry_ga + 2u);
                if (gid != 0u) {
                    m_st16(m, eng + 0x28u, (uint16_t)i);
                    m_st64(m, eng + 0x30u, (uint64_t)sub);
                    m_st64(m, eng + 0x38u, m_ld64(m, ent + 8u));
                    m_st32(m, eng + 0x48u, 0u);
                    return gid;
                }
            }
            if (all_cached_zero) {
                uint32_t desc0 = m_ld32(m, ts_entries);
                m_st16(m, eng + 0x28u, 0u);
                m_st64(m, eng + 0x30u, (uint64_t)m_ld32(m, desc0 + 0x38u));
                m_st64(m, eng + 0x38u, m_ld64(m, ts_entries + 8u));
                m_st32(m, eng + 0x48u, 0u);
                return 0u;
            }
        }
    }

    c->x[0] = (uint64_t)eng;
    c->x[1] = (uint64_t)cp;
    c->x[2] = 0ull;
#ifndef FONTLL_HLE_STANDALONE
    call_orig_fn(c, &s_orig_map_char, ADDR_FONTLL_MAP_CHAR);
#else
    guest_call(c, ADDR_FONTLL_MAP_CHAR);
#endif
    return (uint16_t)(c->x[0] & 0xffffu);
}

static inline uint32_t otf_bsearch_single(const uint8_t *m, uint32_t pairs,
                                          int32_t hi, uint16_t gid) {
    if (hi < 0) return 0u;
    int32_t lo = 0;
    while (lo <= hi) {
        int32_t sum = lo + hi;
        if (sum < 0) sum += 1;
        int32_t mid = sum >> 1;
        uint32_t elem = pairs + (uint32_t)((int64_t)mid * 8);
        uint16_t first = m_ld16(m, elem);
        if (first > gid) {
            hi = mid - 1;
        } else if (first < gid) {
            lo = mid + 1;
        } else {
            int16_t sec = (int16_t)m_ld16(m, elem + 2u);
            if (sec == -1) return elem;
            lo = mid + 1;
        }
    }
    return 0u;
}

static inline uint32_t otf_bsearch_pair(const uint8_t *m, uint32_t pairs,
                                        int32_t hi, uint32_t g1, uint32_t g2) {
    if (hi < 0) return 0u;
    int32_t lo = 0;
    while (lo <= hi) {
        int32_t sum = lo + hi;
        if (sum < 0) sum += 1;
        int32_t mid = sum >> 1;
        uint32_t elem = pairs + (uint32_t)((int64_t)mid * 8);
        uint32_t first = (uint32_t)m_ld16(m, elem);
        if (first > g1) {
            hi = mid - 1;
            continue;
        }
        if (first == g1) {
            uint32_t second = (uint32_t)m_ld16(m, elem + 2u);
            if (second > g2) {
                hi = mid - 1;
                continue;
            }
            if (second >= g2) {
                return elem;
            }
        }
        lo = mid + 1;
    }
    return 0u;
}

void hle_fontll_binary_search_otf_kerning(Cpu *c) {
    uint8_t *m     = c->mem;
    uint32_t out0  = (uint32_t)c->x[1];
    uint32_t out1  = (uint32_t)c->x[2];
    uint32_t table = (uint32_t)c->x[3];
    uint32_t c1    = (uint32_t)c->x[4];
    uint32_t c2    = (uint32_t)c->x[5];

    m_st32(m, out0, 0u);
    m_st32(m, out1, 0u);
    int32_t count = (int32_t)m_ld32(m, table);
    if (count - 1 < 0) {
        c->x[0] = 0ull;
        return;
    }
    uint32_t pairs = m_ld32(m, table + 8u);
    uint32_t elem  = otf_bsearch_pair(m, pairs, count - 1, c1, c2);
    if (elem == 0u) {
        c->x[0] = 0ull;
        return;
    }
    int32_t v0 = (int32_t)(int16_t)m_ld16(m, elem + 4u);
    int32_t v1 = (int32_t)(int16_t)m_ld16(m, elem + 6u);
    m_st32(m, out0, (uint32_t)v0);
    m_st32(m, out1, (uint32_t)v1);
    c->x[0] = 1ull;
}

void hle_fontll_acquire_raw_otf_kerning_first(Cpu *c) {
    uint32_t eng   = (uint32_t)c->x[0];
    uint32_t table = (uint32_t)c->x[1];
    uint32_t cp    = (uint32_t)c->x[2];

    if (table == 0u) {
        c->x[0] = 0ull;
        return;
    }
    uint16_t gid = fast_map_char(c, eng, cp);
    const uint8_t *m = c->mem;
    int32_t count = (int32_t)m_ld32(m, table);
    if (count - 1 < 0) {
        c->x[0] = 0ull;
        return;
    }
    uint32_t pairs = m_ld32(m, table + 8u);
    uint32_t elem  = otf_bsearch_single(m, pairs, count - 1, gid);
    int32_t  raw   = (elem != 0u) ? (int32_t)(int16_t)m_ld16(m, elem + 6u) : 0;
    c->x[0] = (uint64_t)(uint32_t)raw;
}

static int32_t acquire_otf_kerning_first_impl(Cpu *c, uint32_t eng, uint32_t table,
                                              uint32_t cp, uint32_t font_size) {
    if (table == 0u) return 0;
    uint16_t gid = fast_map_char(c, eng, cp);
    const uint8_t *m = c->mem;
    float s8 = 0.0f;
    int32_t count = (int32_t)m_ld32(m, table);
    if (count - 1 >= 0) {
        uint32_t pairs = m_ld32(m, table + 8u);
        uint32_t elem  = otf_bsearch_single(m, pairs, count - 1, gid);
        if (elem != 0u) {
            int32_t x_place = (int32_t)(int16_t)m_ld16(m, elem + 6u);
            s8 = (float)x_place;
        }
    }
    float inv = m_ldf32(m, table + 0x10u);
    float s0  = s8 * inv;
    float s1  = (float)font_size;
    float s3  = s0 * s1;
    float res = s3 + 0.5f;
    return arm_fcvtms_f32(res);
}

void hle_fontll_acquire_otf_kerning_first(Cpu *c) {
    int32_t w0 = acquire_otf_kerning_first_impl(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2], (uint32_t)c->x[3]);
    c->x[0] = (uint64_t)(uint32_t)w0;
}

void hle_fontll_acquire_raw_otf_kerning_last(Cpu *c) {
    uint32_t eng   = (uint32_t)c->x[0];
    uint32_t table = (uint32_t)c->x[1];
    uint32_t cp    = (uint32_t)c->x[2];

    if (table == 0u) {
        c->x[0] = 0ull;
        return;
    }
    uint16_t gid = fast_map_char(c, eng, cp);
    const uint8_t *m = c->mem;
    int32_t count = (int32_t)m_ld32(m, table);
    int32_t v4 = 0, v6 = 0;
    if (count - 1 >= 0) {
        uint32_t pairs = m_ld32(m, table + 8u);
        uint32_t elem  = otf_bsearch_single(m, pairs, count - 1, gid);
        if (elem != 0u) {
            v4 = (int32_t)(int16_t)m_ld16(m, elem + 4u);
            v6 = (int32_t)(int16_t)m_ld16(m, elem + 6u);
        }
    }
    int32_t raw = (int32_t)(int16_t)(v4 - v6);
    c->x[0] = (uint64_t)(uint32_t)raw;
}

static int32_t acquire_otf_kerning_last_impl(Cpu *c, uint32_t eng, uint32_t table,
                                             uint32_t cp, uint32_t font_size) {
    if (table == 0u) return 0;
    uint16_t gid = fast_map_char(c, eng, cp);
    const uint8_t *m = c->mem;
    int32_t v4 = 0, v6 = 0;
    int32_t count = (int32_t)m_ld32(m, table);
    if (count - 1 >= 0) {
        uint32_t pairs = m_ld32(m, table + 8u);
        uint32_t elem  = otf_bsearch_single(m, pairs, count - 1, gid);
        if (elem != 0u) {
            v4 = (int32_t)(int16_t)m_ld16(m, elem + 4u);
            v6 = (int32_t)(int16_t)m_ld16(m, elem + 6u);
        }
    }
    int32_t diff = (int32_t)(int16_t)(v4 - v6);
    float s0  = (float)diff;
    float inv = m_ldf32(m, table + 0x10u);
    s0        = s0 * inv;
    float s1  = (float)font_size;
    float s3  = s0 * s1;
    float res = s3 + 0.5f;
    return arm_fcvtms_f32(res);
}

void hle_fontll_acquire_otf_kerning_last(Cpu *c) {
    int32_t w0 = acquire_otf_kerning_last_impl(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2], (uint32_t)c->x[3]);
    c->x[0] = (uint64_t)(uint32_t)w0;
}

static int32_t acquire_raw_otf_kerning_impl(Cpu *c, uint32_t eng, uint32_t table,
                                            uint32_t c1, uint32_t c2) {
    if (table == 0u) return 0;
    uint16_t gid1 = fast_map_char(c, eng, c1);
    uint16_t gid2 = fast_map_char(c, eng, c2);
    const uint8_t *m = c->mem;
    int32_t count = (int32_t)m_ld32(m, table);
    int32_t hi = count - 1;
    if (hi < 0) return 0;
    uint32_t pairs = m_ld32(m, table + 8u);

    int32_t w10 = 0;
    uint32_t e1 = otf_bsearch_single(m, pairs, hi, gid1);
    if (e1 != 0u) {
        int32_t a = (int32_t)(int16_t)m_ld16(m, e1 + 4u);
        int32_t b = (int32_t)(int16_t)m_ld16(m, e1 + 6u);
        w10 = a - b;
    }

    int32_t w12 = 0;
    uint32_t e2 = otf_bsearch_single(m, pairs, hi, gid2);
    if (e2 != 0u) {
        w12 = (int32_t)(int16_t)m_ld16(m, e2 + 6u);
    }
    w10 = w12 + w10;

    int32_t w8 = 0;
    uint32_t e3 = otf_bsearch_pair(m, pairs, hi, (uint32_t)gid1, (uint32_t)gid2);
    if (e3 != 0u) {
        w8 = (int32_t)(int16_t)m_ld16(m, e3 + 4u);
    }

    return (int32_t)(int16_t)(w8 + w10);
}

void hle_fontll_acquire_raw_otf_kerning(Cpu *c) {
    int32_t raw = acquire_raw_otf_kerning_impl(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2], (uint32_t)c->x[3]);
    c->x[0] = (uint64_t)(uint32_t)raw;
}

static int32_t acquire_otf_kerning_impl(Cpu *c, uint32_t eng, uint32_t table,
                                        uint32_t c1, uint32_t c2, uint32_t font_size) {
    if (table == 0u) return 0;
    int32_t raw = acquire_raw_otf_kerning_impl(c, eng, table, c1, c2);
    float inv = m_ldf32(c->mem, table + 0x10u);
    float s0  = inv * (float)raw;
    float s1  = (float)font_size;
    float s3  = s0 * s1;
    float res = s3 + 0.5f;
    return arm_fcvtms_f32(res);
}

void hle_fontll_acquire_otf_kerning(Cpu *c) {
    int32_t w0 = acquire_otf_kerning_impl(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1],
        (uint32_t)c->x[2], (uint32_t)c->x[3], (uint32_t)c->x[4]);
    c->x[0] = (uint64_t)(uint32_t)w0;
}

// ============================================================================
// main v1.0.0 nn::font native C HLEs:
//   - 0x029037b0 GlyphTreeMap::Find
//   - 0x02904810 ScalableFont::GetLineFeed
//   - 0x029048e0 ScalableFont::GetCharWidth
//   - 0x02904d00 ScalableFont::GetKerning
//   - 0x029084f0 TextureCache::CheckGlyphExist
//   - 0x02908b20 TextureCache::SetFontImpl
//   - 0x02908c00 TextureCache::GetKerning
//   - 0x02909250 TextureCache::FindGlyphNode
// ============================================================================

// 0x029037b0: GlyphTreeMap::Find(tree_ptr, codepoint, font_size, font_id)
static inline uint32_t native_glyph_tree_find(const uint8_t *m, uint32_t tree_ptr,
                                              uint32_t cp, uint32_t font_size, uint32_t font_id) {
    uint32_t node = m_ld32(m, tree_ptr);
    if (node == 0u) return 0u;
    uint64_t key = (uint64_t)cp
                 | ((uint64_t)(font_id & 0xffffu) << 32)
                 | ((uint64_t)(font_size & 0xffffu) << 48);
    while (node != 0u) {
        uint64_t nkey = m_ld64(m, node + 0x30u);
        if (nkey > key) {
            node = m_ld32(m, node + 0x20u);
        } else if (nkey < key) {
            node = m_ld32(m, node + 0x28u);
        } else {
            return node;
        }
    }
    return 0u;
}

void hle_font_glyph_tree_find(Cpu *c) {
    uint32_t node = native_glyph_tree_find(
        c->mem, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2], (uint32_t)c->x[3]);
    c->x[0] = (uint64_t)node;
}

// 0x02904810: ScalableFont::GetLineFeed() -> *(uint32_t*)(this + 0x28)
void hle_font_get_line_feed(Cpu *c) {
    c->x[0] = (uint64_t)m_ld32(c->mem, (uint32_t)c->x[0] + 0x28u);
}

// Helper: get thread index for TextureCache (0 if [tc+0x1bd1] == 0, else call [tc+0x1bd8])
static inline uint32_t tc_get_thread_idx(Cpu *c, uint32_t tc, bool *has_thr, uint32_t *cached_thr) {
    if (*has_thr) return *cached_thr;
    uint32_t thr = 0u;
    if (m_ld8(c->mem, tc + 0x1bd1u) != 0u) {
        uint64_t cb = m_ld64(c->mem, tc + 0x1bd8u);
        if (cb != 0ull) {
            guest_call(c, cb);
            thr = (uint32_t)c->x[0];
        }
    }
    *has_thr    = true;
    *cached_thr = thr;
    return thr;
}

static inline uint32_t hash_tc_fmap(uint32_t eng, uint32_t name_ga) {
    uint32_t h = (eng >> 4) ^ (name_ga * 0x9e3779b1u);
    h ^= h >> 16;
    return h & FONTLL_TC_FMAP_MASK;
}

static inline bool lookup_tc_fmap_lockfree(uint32_t ep, uint32_t eng, uint32_t name_ga,
                                           uint32_t *out_desc, uint32_t *out_cmap) {
    if ((ep & 1u) != 0u) return false;
    uint32_t idx = hash_tc_fmap(eng, name_ga);
    const FontllTcFontMapEntry *e = &s_tc_fmap[idx];
    uint32_t s1 = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
    if ((s1 & 1u) != 0u) return false;
    if (e->epoch == ep && e->eng == eng && e->name_ga == name_ga) {
        uint32_t fd = e->font_desc;
        uint32_t cm = e->cmap_pe;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t s2 = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
        uint32_t ep2 = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
        if (s1 == s2 && ep == ep2 && fd != 0u) {
            *out_desc = fd;
            *out_cmap = cm;
            return true;
        }
    }
    return false;
}

static void store_tc_fmap(uint32_t snap_epoch, uint32_t eng, uint32_t name_ga,
                          uint32_t font_desc, uint32_t cmap_pe) {
    if (snap_epoch == 0u || (snap_epoch & 1u) != 0u || font_desc == 0u) return;
    uint32_t idx = hash_tc_fmap(eng, name_ga);
    fontll_lock();
    if (s_global_font_epoch == snap_epoch) {
        FontllTcFontMapEntry *e = &s_tc_fmap[idx];
        uint32_t s = seq_begin_write(&e->seq);
        e->epoch     = snap_epoch;
        e->eng       = eng;
        e->name_ga   = name_ga;
        e->font_desc = font_desc;
        e->cmap_pe   = cmap_pe;
        seq_end_write(&e->seq, s);
    }
    fontll_unlock();
}

// 0x02908b20: TextureCache::SetFontImpl(tc, font_id, thr) — 100% bit-exact native C!
static uint32_t tc_set_font_impl(Cpu *c, uint32_t tc, uint32_t font_id, uint32_t thr) {
    uint8_t *m = c->mem;
    uint32_t cur_slot_ga = tc + thr * 4u + 0x1bacu;
    if (m_ld32(m, cur_slot_ga) == font_id) {
        return tc; // matches ARM64 untouched x0 on early-out
    }

    uint32_t eng_base   = m_ld32(m, tc + 0x10u);
    uint32_t names_base = m_ld32(m, tc + 0x18u);
    uint32_t eng        = eng_base + thr * 0xb8u;
    uint32_t name_ga    = names_base + font_id * 0x32u;

    uint32_t snap_epoch = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);

    // 1) ScalableFontEngine::SetFont(eng, name_ga)
    uint32_t sf_ret = fontll_set_font_direct(c, eng, name_ga);
    if (sf_ret == 0u) {
        uint32_t fd = m_ld32(m, eng + 0x10u);
        uint32_t cm = m_ld32(m, eng + 0x40u);
        store_tc_fmap(snap_epoch, eng, name_ga, fd, cm);
    }

    // 2) ScalableFontEngine::SetBoldWeight(eng, tc->bold[font_id])
    uint32_t bold_arr = m_ld32(m, tc + 0x1bf8u);
    uint32_t bold_val = m_ld32(m, bold_arr + font_id * 4u);
    native_set_bold_weight(m, eng, bold_val);

    // 3) OutlineWidth (if non-zero) + SetFlags(2 if outline != 0 else 0)
    uint32_t out_arr = m_ld32(m, tc + 0x1c00u);
    uint8_t  out_w   = m_ld8(m, out_arr + font_id);
    if (out_w != 0u) {
        native_set_outline_width(m, eng, (uint16_t)out_w);
        native_set_flags_enum(c, eng, 2u);
    } else {
        native_set_flags_enum(c, eng, 0u);
    }

    // 4) Final GetError + store m_CurrentFontId[thr] = font_id
    uint32_t final_err = m_ld32(m, eng + 0x48u);
    m_st32(m, cur_slot_ga, font_id);
    return final_err;
}

void hle_font_tc_set_font(Cpu *c) {
    uint32_t tc      = (uint32_t)c->x[0];
    uint32_t font_id = (uint32_t)c->x[1];
    uint32_t thr     = (uint32_t)c->x[2];
    uint32_t cur_slot_ga = tc + thr * 4u + 0x1bacu;
    if (m_ld32(c->mem, cur_slot_ga) == font_id) {
        return; // exact early-out leaves x0 unchanged
    }
    uint32_t ret = tc_set_font_impl(c, tc, font_id, thr);
    c->x[0] = (uint64_t)ret;
}

// Zero-thrash font-slot resolver shared by:
//   - TextureCache::CheckGlyphExist (0x029084f0)
//   - TextureCache::GetKerning      (0x02908c00)
//   - TextureCache::FindGlyphNode   (0x02909250)
// Returns matching font_id [0..255] or -1 if no font in font_face has codepoint `cp`.
// On warm BMP cache hits, NEVER calls SetFont / SetBoldWeight / SetFlags on the engine!
static int32_t tc_resolve_font_slot(Cpu *c, uint32_t tc, uint32_t cp, uint16_t font_face,
                                    bool *has_thr, uint32_t *cached_thr,
                                    uint32_t *out_font_desc, uint32_t *out_cmap_pe) {
    uint8_t *m     = c->mem;
    uint8_t  count = m_ld8(m, tc + (uint32_t)font_face + 0x1888u);
    if (count == 0u) return -1;

    uint32_t list_ga       = m_ld32(m, tc + (uint32_t)font_face * 8u + 0x18a8u);
    uint32_t range_cnt_arr = m_ld32(m, tc + 0x1c28u);
    uint32_t range_lo_arr  = m_ld32(m, tc + 0x1c30u);
    uint32_t range_hi_arr  = m_ld32(m, tc + 0x1c38u);
    uint32_t eng_base      = m_ld32(m, tc + 0x10u);
    uint32_t names_base    = m_ld32(m, tc + 0x18u);
    uint32_t snap_epoch    = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);

    for (uint32_t idx = 0u; idx < (uint32_t)count; idx++) {
        uint32_t fid  = (uint32_t)m_ld8(m, list_ga + idx);
        int32_t  rcnt = (int32_t)m_ld32(m, range_cnt_arr + fid * 4u);
        if (rcnt != 0) {
            if (rcnt < 1) continue;
            bool in_range = false;
            uint32_t lo_base = range_lo_arr + (fid << 6);
            uint32_t hi_base = range_hi_arr + (fid << 6);
            for (int32_t r = 0; r < rcnt; r++) {
                uint32_t lo = m_ld32(m, lo_base + (uint32_t)r * 4u);
                if (lo > cp) continue;
                uint32_t hi = m_ld32(m, hi_base + (uint32_t)r * 4u);
                if (hi >= cp) { in_range = true; break; }
            }
            if (!in_range) continue;
        }

        uint32_t thr     = tc_get_thread_idx(c, tc, has_thr, cached_thr);
        uint32_t eng     = eng_base + thr * 0xb8u;
        uint32_t name_ga = names_base + fid * 0x32u;

        // Fast lock-free path: check if (eng, name_ga) -> (font_desc, cmap_pe) AND
        // (font_desc, cmap_pe, cp) are BOTH cached -> ZERO engine switch!!
        uint32_t fd = 0u, cm = 0u;
        if (lookup_tc_fmap_lockfree(snap_epoch, eng, name_ga, &fd, &cm)) {
            uint8_t  hit_exists = 0u;
            uint16_t hit_sub    = 0u;
            if (lookup_glyph_cached_lockfree(snap_epoch, fd, cm, cp, &hit_exists, &hit_sub)) {
                if (hit_exists) {
                    if (out_font_desc) *out_font_desc = fd;
                    if (out_cmap_pe)   *out_cmap_pe   = cm;
                    return (int32_t)fid;
                }
                continue;
            }
        }

        // Cold miss: switch engine to `fid` and query CheckGlyphExist (populates BMP + fmap!)
        tc_set_font_impl(c, tc, fid, thr);
        uint32_t exists = fontll_check_glyph_exist_direct(c, eng, cp);
        if ((exists & 1u) != 0u) {
            if (out_font_desc) *out_font_desc = m_ld32(m, eng + 0x10u);
            if (out_cmap_pe)   *out_cmap_pe   = m_ld32(m, eng + 0x40u);
            return (int32_t)fid;
        }
    }
    return -1;
}

// 0x029084f0: TextureCache::CheckGlyphExist(tc, codepoint, font_face)
static uint32_t tc_check_glyph_exist_impl(Cpu *c, uint32_t tc, uint32_t cp, uint16_t font_face) {
    bool     has_thr = false;
    uint32_t thr     = 0u;
    int32_t  fid     = tc_resolve_font_slot(c, tc, cp, font_face, &has_thr, &thr, NULL, NULL);
    return (fid >= 0) ? 1u : 0u;
}

void hle_font_tc_check_glyph_exist(Cpu *c) {
    uint32_t ret = tc_check_glyph_exist_impl(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint16_t)c->x[2]);
    c->x[0] = (uint64_t)ret;
}

// 0x02909250: TextureCache::FindGlyphNode(tc, codepoint, font_size, font_face)
static uint32_t tc_find_glyph_node_impl(Cpu *c, uint32_t tc, uint32_t cp,
                                        uint32_t font_size, uint16_t font_face) {
    bool     has_thr = false;
    uint32_t thr     = 0u;
    int32_t  fid     = tc_resolve_font_slot(c, tc, cp, font_face, &has_thr, &thr, NULL, NULL);
    if (fid < 0) return 0u;
    return native_glyph_tree_find(c->mem, tc + 0x30u, cp, font_size, (uint32_t)fid);
}

void hle_font_tc_find_glyph_node(Cpu *c) {
    uint32_t node = tc_find_glyph_node_impl(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2], (uint16_t)c->x[3]);
    c->x[0] = (uint64_t)node;
}

// 0x029048e0: ScalableFont::GetCharWidth(self, codepoint)
static int32_t scalable_font_get_char_width_direct(Cpu *c, uint32_t self, uint32_t raw_cp,
                                                   bool *out_stable) {
    uint8_t *m     = c->mem;
    uint8_t  repl  = m_ld8(m, self + 0x30u);
    uint32_t cp    = (repl != 0u && raw_cp == 0x2011u) ? 0x2du : raw_cp;
    uint32_t tc    = m_ld32(m, self + 0x10u);
    uint32_t fsize = m_ld32(m, self + 0x18u);
    uint16_t fface = m_ld16(m, self + 0x32u);

    uint32_t node = tc_find_glyph_node_impl(c, tc, cp, fsize, fface);
    if (node != 0u && (m_ld8(m, node + 0x38u) & 0x42u) == 0u) {
        return (int32_t)(uint32_t)m_ld16(m, node + 0x4cu);
    }
    if (m_ld8(m, self + 0x2fu) != 2u) {
        if (tc_check_glyph_exist_impl(c, tc, cp, fface) != 0u) {
            c->x[0] = (uint64_t)tc;
            c->x[1] = (uint64_t)cp;
            c->x[2] = (uint64_t)fsize;
            c->x[3] = (uint64_t)fface;
#ifndef FONTLL_HLE_STANDALONE
            call_orig_fn(c, &s_orig_tc_get_cw_uncached, ADDR_FONT_TC_GET_CHAR_WIDTH_UNCACHED);
#else
            guest_call(c, ADDR_FONT_TC_GET_CHAR_WIDTH_UNCACHED);
#endif
            return (int32_t)(uint32_t)c->x[0];
        }
    } else if (out_stable) {
        // Fallback to alternate char only because glyph isn't yet materialized in GlyphTreeMap
        *out_stable = false;
    }
    uint32_t alt_cp = m_ld32(m, self + 0x34u);
    node = tc_find_glyph_node_impl(c, tc, alt_cp, fsize, fface);
    return (int32_t)(uint32_t)m_ld16(m, node + 0x4cu);
}

void hle_font_scalable_get_char_width(Cpu *c) {
    int32_t w = scalable_font_get_char_width_direct(c, (uint32_t)c->x[0], (uint32_t)c->x[1], NULL);
    c->x[0] = (uint64_t)(uint32_t)w;
}

// Lock-free TextureCache::GetKerning result cache helpers
static inline uint32_t hash_tc_kern_key(uint32_t font_desc, uint32_t font_size,
                                        uint32_t c1, uint32_t c2, uint8_t mode) {
    uint32_t h = (c1 * 0x9e3779b1u) ^ (c2 * 0x85ebca6bu) ^
                 (font_desc * 0xc2b2ae35u) ^ (font_size * 0x27d4eb2du) ^ ((uint32_t)mode << 24);
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h & FONTLL_TC_KERN_MASK;
}

// 0x02908c00: TextureCache::GetKerning(tc, c1, c2, font_size, font_face)
static int32_t tc_get_kerning_impl(Cpu *c, uint32_t tc, uint32_t c1, uint32_t c2,
                                   uint32_t font_size, uint16_t font_face) {
    uint8_t *m = c->mem;
    bool     has_thr = false;
    uint32_t thr     = 0u;
    uint32_t fd = 0u, cm = 0u;
    int32_t  fid = -1;
    uint8_t  mode = 0u; // 0 = pair(c1,c2), 1 = first(0,c2), 2 = last(c1,0)

    if (c1 == 0u) {
        // Case A: leading kerning for c2 (0x02908d2c -> 0x02908fa8)
        fid = tc_resolve_font_slot(c, tc, c2, font_face, &has_thr, &thr, &fd, &cm);
        if (fid < 0) return 0;
        mode = 1u;
    } else if (c2 == 0u) {
        // Case B: trailing kerning for c1 (0x02908e10 -> 0x02908fdc)
        fid = tc_resolve_font_slot(c, tc, c1, font_face, &has_thr, &thr, &fd, &cm);
        if (fid < 0) return 0;
        mode = 2u;
    } else {
        // Case C: pair kerning (c1, c2) (0x02908c54 -> 0x02908edc -> 0x02909010)
        int32_t fid1 = tc_resolve_font_slot(c, tc, c1, font_face, &has_thr, &thr, &fd, &cm);
        if (fid1 < 0) return 0;
        int32_t fid2 = tc_resolve_font_slot(c, tc, c2, font_face, &has_thr, &thr, NULL, NULL);
        if (fid2 < 0 || fid1 != fid2) return 0;
        fid  = fid1;
        mode = 0u;
    }

    uint32_t ufid = (uint32_t)fid;
    // Check kerning-disabled / fixed-width per-font flags ([tc+0x1c08] and [tc+0x1c18])
    uint32_t dis0 = m_ld32(m, tc + 0x1c08u);
    if (m_ld8(m, dis0 + ufid) != 0u) return 0;
    uint32_t dis1 = m_ld32(m, tc + 0x1c18u);
    if (m_ld8(m, dis1 + ufid) != 0u) return 0;

    uint32_t otf_arr   = m_ld32(m, tc + 0x1c40u);
    uint32_t otf_table = m_ld32(m, otf_arr + ufid * 8u);
    if (mode != 0u && otf_table == 0u) {
        // Note: in ARM64 0x02909050 / 0x029090c8, SetFontImpl+SetScale run before checking otf_table==0,
        // but returning 0 leaves engine consistent with m_CurrentFontId[thr]!
        return 0;
    }

    uint32_t metric_arr   = m_ld32(m, tc + 0x1bf0u);
    uint32_t scale_f_bits = m_ld32(m, metric_arr + ufid * 0x1cu + 0x10u);
    uint32_t bold_val     = m_ld32(m, m_ld32(m, tc + 0x1bf8u) + ufid * 4u);
    uint8_t  outline_w    = m_ld8(m, m_ld32(m, tc + 0x1c00u) + ufid);

    // Lock-free seqlocked result cache lookup!
    uint32_t snap_epoch = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
    if ((snap_epoch & 1u) == 0u && fd != 0u) {
        uint32_t idx = hash_tc_kern_key(fd, font_size, c1, c2, mode);
        const FontllTcKernEntry *e = &s_tc_kern_cache[idx];
        uint32_t s1 = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
        if ((s1 & 1u) == 0u &&
            e->epoch == snap_epoch &&
            e->font_desc == fd &&
            e->cmap_pe == cm &&
            e->otf_table == otf_table &&
            e->font_size == font_size &&
            e->scale_f_bits == scale_f_bits &&
            e->bold_val == bold_val &&
            e->outline_w == outline_w &&
            e->mode == mode &&
            e->c1 == c1 &&
            e->c2 == c2) {
            int32_t  res = e->result;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            uint32_t s2  = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
            uint32_t ep2 = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
            if (s1 == s2 && snap_epoch == ep2) {
                return res;
            }
        }
    }

    // Cache miss -> ensure engine has font `ufid` + scale `font_size << 16`
    uint32_t t   = tc_get_thread_idx(c, tc, &has_thr, &thr);
    uint32_t eng = m_ld32(m, tc + 0x10u) + t * 0xb8u;
    tc_set_font_impl(c, tc, ufid, t);
    int32_t fixed_sz = (int32_t)(font_size << 16);
    fontll_set_scale_direct(c, eng, fixed_sz, 0, 0, fixed_sz);

    float scale_f;
    memcpy(&scale_f, &scale_f_bits, sizeof(scale_f));
    int32_t result = 0;

    if (mode == 1u) {
        // AcquireOtfKerningFirst(eng, otf_table, c2, font_size)
        int32_t k = acquire_otf_kerning_first_impl(c, eng, otf_table, c2, font_size);
        result = arm_fcvtzs_f32(scale_f * (float)k);
    } else if (mode == 2u) {
        // AcquireOtfKerningLast(eng, otf_table, c1, font_size)
        int32_t k = acquire_otf_kerning_last_impl(c, eng, otf_table, c1, font_size);
        result = arm_fcvtzs_f32(scale_f * (float)k);
    } else {
        // Pair mode: try AcquireOtfKerning first (if otf_table != 0), else GetKerning
        bool got_otf = false;
        if (otf_table != 0u) {
            int32_t k = acquire_otf_kerning_impl(c, eng, otf_table, c1, c2, font_size);
            if (k != 0) {
                result  = arm_fcvtzs_f32(scale_f * (float)k);
                got_otf = true;
            }
        }
        if (!got_otf) {
            int32_t dx = 0, dy = 0;
            uint32_t kret = fontll_get_kerning_direct(c, eng, 0u, 0u, c1, c2, &dx, &dy);
            if (kret == 0u) {
                int32_t scaled = arm_fcvtzs_f32(scale_f * (float)dx);
                result = arm_asr32(scaled, 16u);
            } else {
                result = 0;
            }
        }
    }

    // Store in lock-free seqlocked TextureCache::GetKerning cache
    uint32_t cur_fd = m_ld32(m, eng + 0x10u);
    uint32_t cur_cm = m_ld32(m, eng + 0x40u);
    if (cur_fd != 0u && (snap_epoch & 1u) == 0u) {
        uint32_t idx = hash_tc_kern_key(cur_fd, font_size, c1, c2, mode);
        fontll_lock();
        if (s_global_font_epoch == snap_epoch) {
            FontllTcKernEntry *e = &s_tc_kern_cache[idx];
            uint32_t s = seq_begin_write(&e->seq);
            e->epoch        = snap_epoch;
            e->font_desc    = cur_fd;
            e->cmap_pe      = cur_cm;
            e->otf_table    = otf_table;
            e->font_size    = font_size;
            e->scale_f_bits = scale_f_bits;
            e->bold_val     = bold_val;
            e->c1           = c1;
            e->c2           = c2;
            e->result       = result;
            e->outline_w    = outline_w;
            e->mode         = mode;
            seq_end_write(&e->seq, s);
        }
        fontll_unlock();
    }

    return result;
}

void hle_font_tc_get_kerning(Cpu *c) {
    int32_t ret = tc_get_kerning_impl(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2],
        (uint32_t)c->x[3], (uint16_t)c->x[4]);
    c->x[0] = (uint64_t)(uint32_t)ret;
}

// 0x02904d00: ScalableFont::GetKerning(self, c1, c2)
static int32_t scalable_font_get_kerning_direct(Cpu *c, uint32_t self, uint32_t c1, uint32_t c2) {
    uint8_t *m = c->mem;
    if (m_ld8(m, self + 8u) == 0u) {
        return 0;
    }
    if (m_ld8(m, self + 0x30u) != 0u) {
        if (c1 == 0x2011u) c1 = 0x2du;
        if (c2 == 0x2011u) c2 = 0x2du;
    }
    uint32_t tc    = m_ld32(m, self + 0x10u);
    uint32_t fsize = m_ld32(m, self + 0x18u);
    uint16_t fface = m_ld16(m, self + 0x32u);
    return tc_get_kerning_impl(c, tc, c1, c2, fsize, fface);
}

void hle_font_scalable_get_kerning(Cpu *c) {
    int32_t ret = scalable_font_get_kerning_direct(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2]);
    c->x[0] = (uint64_t)(uint32_t)ret;
}

// ============================================================================
// 0x0290ad70: nn::font::TextWriterBase<uint16_t>::CalcStringRect
// 0x0290afe0: nn::font::TextWriterBase<uint16_t>::CalcStringRectImpl
//   - Native C FP arithmetic (fp-contract=off, 0-ULP bit-exact with ARM64)
//   - Direct inline calls into ScalableFont::{GetHeight, GetCharWidth, GetKerning, GetLineFeed}
//     and known ACNH TagProcessor hooks (GameDialogTP/LayoutTP Begin/EndWhole, BeginCalcRect,
//     AcquireNextLine) with exact rt_dispatch fallback for unknown subclasses
//   - 64-entry (32 sets x 2-way) lock-free seqlocked memoization cache (pure 32-bit atomics!)
//     covering both default TagProcessorBase and ACNH GameDialogTP/LayoutTP on control-free
//     UTF-16 strings (len <= 128, all code units > 0x1f)
//   - Zero-copy fast path in hle_0290ad70: skips guest stack frame & 0x68-byte tmp_writer copy
//     completely on memo hits, and calls calc_string_rect_impl_core directly on misses!
// ============================================================================

// Exact match of 0x0290a760: returns 0 for zero-width/bidi control codepoints, 1 otherwise.
static inline bool font_is_visible_char_0290a760(uint32_t ch) {
    if ((ch & 0xffffff00u) != 0x2000u) {
        return true;
    }
    if (ch == 0x200bu || ch == 0x200eu || ch == 0x200fu ||
        (ch >= 0x202au && ch <= 0x202eu) ||
        ch == 0x2060u ||
        (ch >= 0x2066u && ch <= 0x2069u)) {
        return false;
    }
    return true;
}

static inline bool font_is_noop_tp_fn(uint64_t va) {
    return va == 0x02905a40ull || va == 0x02905a50ull ||
           va == 0x02905a60ull || va == 0x02905a70ull ||
           va == 0x02905a80ull || va == 0x02905a90ull ||
           va == 0x02905aa0ull || va == 0x02905ab0ull;
}

// Computes 64-bit FNV-1a over UTF-16 code units + key state.
// Allows '\n' (0x0a: pure deterministic line break when TagProcessor is verified pure),
// while returning 0ull immediately on any OTHER control/tag char <= 0x1fu (0x0e/0x0f MSBT tags, etc.).
static inline uint64_t font_fnv1a_utf16_no_ctrl(const uint8_t *m, uint32_t str_ga, uint32_t len,
                                                uint32_t font_va, uint32_t scale_x_bits,
                                                uint32_t scale_y_bits, uint32_t cursor_y_bits,
                                                uint32_t flags_pack, uint32_t tp_orig_sy_bits,
                                                uint32_t extra_pack, bool *out_has_newline) {
    uint64_t h = 0xcbf29ce484222325ull;
    h ^= (uint64_t)font_va;         h *= 0x100000001b3ull;
    h ^= (uint64_t)scale_x_bits;    h *= 0x100000001b3ull;
    h ^= (uint64_t)scale_y_bits;    h *= 0x100000001b3ull;
    h ^= (uint64_t)cursor_y_bits;   h *= 0x100000001b3ull;
    h ^= (uint64_t)flags_pack;      h *= 0x100000001b3ull;
    h ^= (uint64_t)tp_orig_sy_bits; h *= 0x100000001b3ull;
    h ^= (uint64_t)extra_pack;      h *= 0x100000001b3ull;
    h ^= (uint64_t)len;             h *= 0x100000001b3ull;
    bool has_nl = false;
    const uint8_t *p = m + str_ga;
    for (uint32_t i = 0u; i < len; i++) {
        uint32_t b0 = (uint32_t)p[i * 2u];
        uint32_t b1 = (uint32_t)p[i * 2u + 1u];
        uint32_t ch = b0 | (b1 << 8);
        if (__builtin_expect(ch <= 0x1fu, 0)) {
            if (ch != 0x0au) {
                return 0ull;
            }
            has_nl = true;
        }
        h ^= (uint64_t)ch;
        h *= 0x100000001b3ull;
    }
    *out_has_newline = has_nl;
    return (h == 0ull) ? 1ull : h;
}

static inline uint32_t calc_rect_fold_tag32(uint64_t h) {
    uint32_t t = (uint32_t)(h ^ (h >> 32));
    return (t == 0u) ? 1u : t;
}

static inline uint32_t calc_rect_set_idx(uint32_t tag32) {
    uint32_t x = tag32 ^ (tag32 >> 11) ^ (tag32 >> 21);
    return x & FONTLL_CALC_RECT_SET_MASK;
}

typedef struct FontCalcRectKey {
    bool     can_memo;
    bool     tp_begin_is_dialog;
    bool     is_whole;
    bool     has_newline;
    uint32_t snap_epoch;
    uint64_t memo_hash;
    uint32_t memo_tag32;
    uint32_t set_idx;
    uint32_t font_va;
    uint32_t tp_va;
    uint32_t f_tc;
    uint32_t f_size;
    uint32_t f_height;
    uint32_t f_lf;
    uint32_t f_alt;
    uint32_t scale_x_bits;
    uint32_t scale_y_bits;
    uint32_t cursor_y_bits;
    uint32_t fixed_w_bits;
    uint32_t width_limit_bits;
    uint32_t char_space_bits;
    uint32_t line_space_bits;
    uint32_t margin_bits;
    uint32_t tp_orig_sy_bits;
    uint32_t dialog_lh_bits;
    uint32_t dialog_sub_lf;
    uint32_t len;
    uint32_t flags_pack;
    uint32_t font_pack;
    uint8_t  f_alt_mode;
    uint8_t  tp_line_kind;
} FontCalcRectKey;

static inline void calc_rect_prepare_key(const uint8_t *m, uint32_t self,
                                         bool override_cursor_y, uint32_t forced_cursor_y_bits,
                                         uint64_t str_start, int32_t len, bool is_whole,
                                         FontCalcRectKey *k) {
    k->can_memo           = false;
    k->tp_begin_is_dialog = false;
    k->is_whole           = is_whole;
    k->has_newline        = false;
    if (len < 0 || (uint32_t)len > FONTLL_CALC_RECT_MAX_CHARS) {
        return;
    }

    uint64_t font_va = m_ld64(m, self + 0x28u);
    uint64_t tp_va   = m_ld64(m, self + 0x58u);
    if (__builtin_expect(font_va == 0ull || tp_va == 0ull, 0)) {
        return;
    }

    uint64_t font_vt = m_ld64(m, (uint32_t)font_va);
    uint64_t tp_vt   = m_ld64(m, (uint32_t)tp_va);

    uint64_t fn_font_cc   = m_ld64(m, (uint32_t)font_vt + 0xb8u);
    uint64_t fn_font_h    = m_ld64(m, (uint32_t)font_vt + 0x28u);
    uint64_t fn_font_cw   = m_ld64(m, (uint32_t)font_vt + 0x80u);
    uint64_t fn_font_kern = m_ld64(m, (uint32_t)font_vt + 0xb0u);
    if (__builtin_expect(fn_font_cc   != 0x02904d60ull ||
                         fn_font_h    != 0x029047b0ull ||
                         fn_font_cw   != ADDR_FONT_SCALABLE_GET_CHAR_WIDTH ||
                         fn_font_kern != ADDR_FONT_SCALABLE_GET_KERNING, 0)) {
        return;
    }
    if (__builtin_expect(m_ld64(m, 0x04318b00u) != 0x029052c0ull, 0)) {
        return;
    }

    uint64_t fn_tp_begin = m_ld64(m, (uint32_t)tp_vt + 0x40u);
    uint64_t fn_tp_end   = m_ld64(m, (uint32_t)tp_vt + 0x48u);
    bool tp_begin_dialog = (fn_tp_begin == ADDR_TP_DIALOG_BEGIN_CALC_RECT);
    if (__builtin_expect(!(font_is_noop_tp_fn(fn_tp_begin) || tp_begin_dialog) ||
                         !font_is_noop_tp_fn(fn_tp_end), 0)) {
        return;
    }

    uint8_t is_width_fixed = m_ld8(m, self + 0x38u);
    uint8_t flag61         = m_ld8(m, self + 0x61u);
    uint8_t flag62         = m_ld8(m, self + 0x62u);
    uint8_t flag63         = m_ld8(m, self + 0x63u);

    uint32_t f32 = (uint32_t)font_va;
    uint64_t fn_tp_cr = m_ld64(m, (uint32_t)tp_vt + 0x20u);
    bool nl_cr_pure = (fn_tp_cr == ADDR_TP_BASE_CALC_RECT) ||
                      (fn_tp_cr == ADDR_TP_LAYOUT_CALC_RECT &&
                       m_ld64(m, (uint32_t)tp_vt + 0xc8u) == ADDR_TP_LAYOUT_CALC_RECT_IMPL);

    uint8_t  tp_line_kind    = 0u;
    uint32_t tp_orig_sy_bits = 0u;
    uint32_t dialog_lh_bits  = 0u;
    uint32_t dialog_sub_lf   = 0u;
    bool     tp_line_ok      = false;

    uint64_t fn_font_lf = m_ld64(m, (uint32_t)font_vt + 0x58u);
    uint64_t fn_tp_line = m_ld64(m, (uint32_t)tp_vt + 0x28u);
    if (fn_font_lf == ADDR_FONT_GET_LINE_FEED) {
        if (fn_tp_line == ADDR_TP_DEFAULT_ACQUIRE_NEXT_LINE) {
            tp_line_kind = 0u;
            tp_line_ok   = true;
        } else if (fn_tp_line == ADDR_TP_LAYOUT_ACQUIRE_NEXT_LINE) {
            tp_line_kind    = 1u;
            tp_orig_sy_bits = m_ld32(m, (uint32_t)tp_va + 0x30u);
            tp_line_ok      = true;
        }
#ifndef FONTLL_HLE_STANDALONE
        else if (fn_tp_line == ADDR_TP_DIALOG_ACQUIRE_NEXT_LINE) {
            uint32_t p_mgr_slot = m_ld32(m, 0x042d0f28u);
            uint32_t p_guard    = m_ld32(m, 0x042f48b8u);
            uint32_t p_cfg      = m_ld32(m, 0x042f4d60u);
            if (p_mgr_slot >= 0x03200000u && p_guard >= 0x03200000u &&
                p_cfg >= 0x03200000u && (m_ld8(m, p_guard) & 1u) != 0u) {
                uint32_t mgr = m_ld32(m, p_mgr_slot);
                if (mgr >= 0x03200000u) {
                    uint32_t x21 = mgr + 0x7658u;
                    uint32_t f0  = m_ld32(m, x21 + 0x00u);
                    uint32_t f8  = m_ld32(m, x21 + 0x08u);
                    uint32_t f18 = m_ld32(m, x21 + 0x18u);
                    uint32_t f20 = m_ld32(m, x21 + 0x20u);
                    if (f0 >= 0x03200000u && f8 >= 0x03200000u &&
                        f18 >= 0x03200000u && f20 >= 0x03200000u &&
                        m_ld64(m, m_ld32(m, f0) + 0x58u) == ADDR_FONT_GET_LINE_FEED &&
                        m_ld64(m, m_ld32(m, f20) + 0x58u) == ADDR_FONT_GET_LINE_FEED) {
                        uint32_t lf0     = m_ld32(m, f0 + 0x28u);
                        uint32_t lf20    = m_ld32(m, f20 + 0x28u);
                        uint32_t is_dbl  = (f32 == f8 || f32 == f18) ? 1u : 0u;
                        uint32_t f_match = ((f32 == f0 || f32 == f8) ? 1u : 0u) |
                                           ((f32 == f20 || f32 == f18) ? 2u : 0u);
                        tp_line_kind    = 2u;
                        tp_orig_sy_bits = m_ld32(m, (uint32_t)tp_va + 0x30u);
                        dialog_lh_bits  = m_ld32(m, p_cfg + 0x1cu);
                        dialog_sub_lf   = (lf0 & 0x3fffu) | ((lf20 & 0x3fffu) << 14) |
                                          (is_dbl << 28) | (f_match << 29);
                        tp_line_ok      = true;
                    }
                }
            }
        }
#endif
    }

    if (flag62 != 0u && !tp_line_ok) {
        return;
    }

    uint32_t snap_epoch = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
    if (__builtin_expect((snap_epoch & 1u) != 0u, 0)) {
        return;
    }

    uint32_t scale_x_bits     = m_ld32(m, self + 0x0cu);
    uint32_t scale_y_bits     = m_ld32(m, self + 0x10u);
    uint32_t cursor_y_bits    = override_cursor_y ? forced_cursor_y_bits : m_ld32(m, self + 0x18u);
    uint32_t width_limit_bits = m_ld32(m, self + 0x3cu);
    uint32_t flags_pack       = (uint32_t)is_width_fixed | ((uint32_t)flag61 << 8) |
                                ((uint32_t)flag62 << 16) | ((uint32_t)flag63 << 24);
    uint32_t extra_pack       = (is_whole ? 1u : 0u) ^ ((uint32_t)tp_line_kind << 1) ^
                                dialog_lh_bits ^ dialog_sub_lf;

    // Single pass over str[0..len-1]: computes FNV-1a, allows '\n' (0x0a), rejects other <= 0x1f!
    bool has_nl = false;
    uint64_t memo_hash = font_fnv1a_utf16_no_ctrl(m, (uint32_t)str_start, (uint32_t)len,
                                                  f32, scale_x_bits, scale_y_bits,
                                                  cursor_y_bits, flags_pack, tp_orig_sy_bits,
                                                  extra_pack, &has_nl);
    if (memo_hash == 0ull) {
        return;
    }

    // If '\n' is present or width-limit wrapping can synthesize '\n', require pure 0x0a path.
    if ((has_nl || u32_to_f32(width_limit_bits) < u32_to_f32(0x7f7fffffu)) &&
        (!nl_cr_pure || !tp_line_ok)) {
        return;
    }

    uint32_t tag32 = calc_rect_fold_tag32(memo_hash);
    k->can_memo           = true;
    k->tp_begin_is_dialog = tp_begin_dialog;
    k->is_whole           = is_whole;
    k->has_newline        = has_nl;
    k->snap_epoch         = snap_epoch;
    k->memo_hash          = memo_hash;
    k->memo_tag32         = tag32;
    k->set_idx            = calc_rect_set_idx(tag32);
    k->font_va            = f32;
    k->tp_va              = (uint32_t)tp_va;
    k->f_tc               = m_ld32(m, f32 + 0x10u);
    k->f_size             = m_ld32(m, f32 + 0x18u);
    k->f_height           = m_ld32(m, f32 + 0x1cu);
    k->f_lf               = m_ld32(m, f32 + 0x28u);
    k->f_alt              = m_ld32(m, f32 + 0x34u);
    k->f_alt_mode         = m_ld8(m, f32 + 0x2fu);
    k->scale_x_bits       = scale_x_bits;
    k->scale_y_bits       = scale_y_bits;
    k->cursor_y_bits      = cursor_y_bits;
    k->fixed_w_bits       = m_ld32(m, self + 0x20u);
    k->width_limit_bits   = width_limit_bits;
    k->char_space_bits    = m_ld32(m, self + 0x40u);
    k->line_space_bits    = m_ld32(m, self + 0x44u);
    k->margin_bits        = m_ld32(m, self + 0x48u);
    k->tp_orig_sy_bits    = tp_orig_sy_bits;
    k->dialog_lh_bits     = dialog_lh_bits;
    k->dialog_sub_lf      = dialog_sub_lf;
    k->len                = (uint32_t)len;
    k->flags_pack         = flags_pack;
    k->font_pack          = (uint32_t)m_ld8(m, f32 + 0x08u) |
                            ((uint32_t)m_ld8(m, f32 + 0x30u) << 8) |
                            ((uint32_t)m_ld16(m, f32 + 0x32u) << 16);
    k->tp_line_kind       = tp_line_kind;
}

// 128-set x 2-way lock-free seqlocked memo lookup (pure 32-bit atomics, PPC32-safe!)
static inline bool calc_rect_memo_lookup(const uint8_t *m, const FontCalcRectKey *k,
                                         uint64_t str_start,
                                         uint32_t out_rect_bits[4],
                                         uint32_t *out_consumed,
                                         uint8_t *out_ret,
                                         uint32_t *out_cx_bits,
                                         uint32_t *out_cy_bits,
                                         uint8_t *out_entry_flags) {
    uint32_t base      = k->set_idx << 1;
    uint32_t tag32     = k->memo_tag32;
    uint32_t str_bytes = k->len << 1;
    uint8_t  want_whole = k->is_whole ? 1u : 0u;
    for (uint32_t way = 0u; way < FONTLL_CALC_RECT_WAYS; way++) {
        uint32_t slot = base + way;
        if (__atomic_load_n(&s_calc_rect_tags[slot], __ATOMIC_RELAXED) != tag32) {
            continue;
        }
        const FontCalcRectEntry *e = &s_calc_rect_cache[slot];
        uint32_t s1 = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
        if ((s1 & 1u) != 0u) continue;
        if (e->epoch == k->snap_epoch &&
            (e->entry_flags & 1u) == want_whole &&
            e->fnv1a == k->memo_hash &&
            e->font_va == k->font_va &&
            e->tc_va == k->f_tc &&
            e->fsize == k->f_size &&
            e->fheight == k->f_height &&
            e->flinefeed == k->f_lf &&
            e->alt_cp == k->f_alt &&
            e->alt_mode == k->f_alt_mode &&
            e->scale_x_bits == k->scale_x_bits &&
            e->scale_y_bits == k->scale_y_bits &&
            e->cursor_y_bits == k->cursor_y_bits &&
            e->fixed_w_bits == k->fixed_w_bits &&
            e->width_limit_bits == k->width_limit_bits &&
            e->char_space_bits == k->char_space_bits &&
            e->line_space_bits == k->line_space_bits &&
            e->margin_bits == k->margin_bits &&
            e->tp_orig_sy_bits == k->tp_orig_sy_bits &&
            e->dialog_lh_bits == k->dialog_lh_bits &&
            e->dialog_sub_lf == k->dialog_sub_lf &&
            e->tp_line_kind == k->tp_line_kind &&
            e->len == k->len &&
            e->flags_pack == k->flags_pack &&
            e->font_pack == k->font_pack &&
            (str_bytes == 0u || memcmp(e->chars, m + (uint32_t)str_start, str_bytes) == 0)) {
            uint32_t r0 = e->out_rect[0], r1 = e->out_rect[1];
            uint32_t r2 = e->out_rect[2], r3 = e->out_rect[3];
            uint32_t cx = e->out_cx_bits, cy = e->out_cy_bits;
            uint32_t consumed = e->consumed_bytes;
            uint8_t  rv       = e->ret_val;
            uint8_t  ef       = e->entry_flags;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            uint32_t s2  = __atomic_load_n(&e->seq, __ATOMIC_ACQUIRE);
            uint32_t ep2 = __atomic_load_n(&s_global_font_epoch, __ATOMIC_ACQUIRE);
            if (s1 == s2 && k->snap_epoch == ep2) {
                out_rect_bits[0] = r0;
                out_rect_bits[1] = r1;
                out_rect_bits[2] = r2;
                out_rect_bits[3] = r3;
                *out_consumed    = consumed;
                *out_ret         = rv;
                if (out_cx_bits) *out_cx_bits = cx;
                if (out_cy_bits) *out_cy_bits = cy;
                if (out_entry_flags) *out_entry_flags = ef;
                return true;
            }
        }
    }
    return false;
}

static void calc_rect_memo_store(const uint8_t *m, const FontCalcRectKey *k,
                                 uint64_t str_start, uint32_t consumed,
                                 uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
                                 uint8_t ret, uint32_t cx_bits, uint32_t cy_bits,
                                 uint8_t entry_flags) {
    uint32_t str_bytes = k->len << 1;
    uint32_t set       = k->set_idx;
    uint32_t base      = set << 1;
    uint32_t tag32     = k->memo_tag32;

    fontll_lock();
    if (s_global_font_epoch == k->snap_epoch && (k->snap_epoch & 1u) == 0u) {
        uint32_t slot;
        if (s_calc_rect_cache[base].epoch != k->snap_epoch ||
            s_calc_rect_tags[base] == 0u ||
            (s_calc_rect_tags[base] == tag32 && s_calc_rect_cache[base].fnv1a == k->memo_hash)) {
            slot = base;
        } else if (s_calc_rect_cache[base + 1u].epoch != k->snap_epoch ||
                   s_calc_rect_tags[base + 1u] == 0u ||
                   (s_calc_rect_tags[base + 1u] == tag32 &&
                    s_calc_rect_cache[base + 1u].fnv1a == k->memo_hash)) {
            slot = base + 1u;
        } else {
            uint8_t w = s_calc_rect_set_rr[set];
            s_calc_rect_set_rr[set] = (uint8_t)(w ^ 1u);
            slot = base + (uint32_t)w;
        }

        FontCalcRectEntry *e = &s_calc_rect_cache[slot];
        uint32_t s = seq_begin_write(&e->seq);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        e->epoch            = k->snap_epoch;
        e->fnv1a            = k->memo_hash;
        e->font_va          = k->font_va;
        e->tc_va            = k->f_tc;
        e->fsize            = k->f_size;
        e->fheight          = k->f_height;
        e->flinefeed        = k->f_lf;
        e->alt_cp           = k->f_alt;
        e->scale_x_bits     = k->scale_x_bits;
        e->scale_y_bits     = k->scale_y_bits;
        e->cursor_y_bits    = k->cursor_y_bits;
        e->fixed_w_bits     = k->fixed_w_bits;
        e->width_limit_bits = k->width_limit_bits;
        e->char_space_bits  = k->char_space_bits;
        e->line_space_bits  = k->line_space_bits;
        e->margin_bits      = k->margin_bits;
        e->tp_orig_sy_bits  = k->tp_orig_sy_bits;
        e->dialog_lh_bits   = k->dialog_lh_bits;
        e->dialog_sub_lf    = k->dialog_sub_lf;
        e->len              = k->len;
        e->flags_pack       = k->flags_pack;
        e->font_pack        = k->font_pack;
        e->out_rect[0]      = r0;
        e->out_rect[1]      = r1;
        e->out_rect[2]      = r2;
        e->out_rect[3]      = r3;
        e->out_cx_bits      = cx_bits;
        e->out_cy_bits      = cy_bits;
        e->consumed_bytes   = consumed;
        e->ret_val          = ret;
        e->alt_mode         = k->f_alt_mode;
        e->tp_line_kind     = k->tp_line_kind;
        e->entry_flags      = entry_flags;
        if (str_bytes != 0u) {
            memcpy(e->chars, m + (uint32_t)str_start, str_bytes);
        }
        seq_end_write(&e->seq, s);
        __atomic_store_n(&s_calc_rect_tags[slot], tag32, __ATOMIC_RELEASE);
    }
    fontll_unlock();
}

static inline int32_t calc_rect_get_cw(Cpu *c, uint64_t font_va, uint32_t cp,
                                       bool *all_stable) {
    const uint8_t *m = c->mem;
    uint64_t vtbl = m_ld64(m, (uint32_t)font_va);
    uint64_t fn   = m_ld64(m, (uint32_t)vtbl + 0x80u);
    if (__builtin_expect(fn == ADDR_FONT_SCALABLE_GET_CHAR_WIDTH, 1)) {
        return scalable_font_get_char_width_direct(c, (uint32_t)font_va, cp, all_stable);
    }
    c->x[0] = font_va;
    c->x[1] = (uint64_t)cp;
    font_call_guest(c, fn, 0x0290b3d8ull);
    return (int32_t)(uint32_t)c->x[0];
}

static inline int32_t calc_rect_get_kern(Cpu *c, uint64_t font_va, uint32_t c1, uint32_t c2,
                                         uint64_t ret_lr) {
    const uint8_t *m = c->mem;
    uint64_t vtbl = m_ld64(m, (uint32_t)font_va);
    uint64_t fn   = m_ld64(m, (uint32_t)vtbl + 0xb0u);
    if (__builtin_expect(fn == ADDR_FONT_SCALABLE_GET_KERNING, 1)) {
        return scalable_font_get_kerning_direct(c, (uint32_t)font_va, c1, c2);
    }
    c->x[0] = font_va;
    c->x[1] = (uint64_t)c1;
    c->x[2] = (uint64_t)c2;
    font_call_guest(c, fn, ret_lr);
    return (int32_t)(uint32_t)c->x[0];
}

static inline float calc_rect_acquire_next_line(Cpu *c, uint32_t self, uint64_t tp_va,
                                                bool dialog_tp_pure,
                                                bool *custom_tp_called) {
    const uint8_t *m = c->mem;
    uint64_t tp_vtbl = m_ld64(m, (uint32_t)tp_va);
    uint64_t fn      = m_ld64(m, (uint32_t)tp_vtbl + 0x28u);
    if (__builtin_expect(fn == ADDR_TP_DEFAULT_ACQUIRE_NEXT_LINE ||
                         fn == ADDR_TP_LAYOUT_ACQUIRE_NEXT_LINE, 1)) {
        uint64_t fva = m_ld64(m, self + 0x28u);
        float lf_f = 0.0f;
        if (fva != 0ull) {
            uint64_t fvtbl = m_ld64(m, (uint32_t)fva);
            uint64_t fn_lf = m_ld64(m, (uint32_t)fvtbl + 0x58u);
            int32_t lf;
            if (__builtin_expect(fn_lf == ADDR_FONT_GET_LINE_FEED, 1)) {
                lf = (int32_t)m_ld32(m, (uint32_t)fva + 0x28u);
            } else {
                *custom_tp_called = true;
                c->x[0] = fva;
                font_call_guest(c, fn_lf,
                                (fn == ADDR_TP_DEFAULT_ACQUIRE_NEXT_LINE) ? 0x0290ad04ull
                                                                          : 0x02b5a848ull);
                lf = (int32_t)(uint32_t)c->x[0];
            }
            lf_f = (float)lf;
        }
        if (fn == ADDR_TP_DEFAULT_ACQUIRE_NEXT_LINE) {
            // Default TagProcessorBase::AcquireNextLine -> TextWriterBase::GetLineHeight (0x0290ace0)
            return (lf_f * m_ldf32(m, self + 0x10u)) + m_ldf32(m, self + 0x44u);
        }
        // LayoutTP::AcquireNextLine (0x02b5a820): exact ARM64 FP op order (fp-contract=off)
        float s1 = m_ldf32(m, self + 0x10u);
        float s2 = m_ldf32(m, (uint32_t)tp_va + 0x30u);
        float s3 = u32_to_f32(0x3f19999au); // rodata 0x039d5e28 (0.6f)
        float d  = s1 - s2;
        float m1 = d * s3;
        float sy = s2 + m1;
        float lh = lf_f * sy;
        return m_ldf32(m, self + 0x44u) + lh;
    }
    if (!(fn == ADDR_TP_DIALOG_ACQUIRE_NEXT_LINE && dialog_tp_pure)) {
        *custom_tp_called = true;
    }
    c->x[0] = tp_va;
    c->x[1] = (uint64_t)self;
    font_call_guest(c, fn, 0x0290b5c4ull);
    return v_getf32(&c->v[0], 0);
}

static inline uint32_t calc_rect_read_next_char(Cpu *c, uint32_t reader_va,
                                                uint64_t *io_reader_ptr,
                                                uint64_t read_fn, uint64_t read_adj,
                                                uint64_t ret_lr) {
    uint8_t *m = c->mem;
    if (__builtin_expect(read_fn == 0x029052c0ull && read_adj == 0ull, 1)) {
        uint64_t p  = *io_reader_ptr;
        uint32_t ch = (uint32_t)m_ld16(m, (uint32_t)p);
        *io_reader_ptr = p + 2ull;
        return ch;
    }
    m_st64(m, reader_va, *io_reader_ptr);
    uint64_t obj = (uint64_t)reader_va + (uint64_t)((int64_t)read_adj >> 1);
    uint64_t fn  = read_fn;
    if ((read_adj & 1ull) != 0ull) {
        uint64_t vt = m_ld64(m, (uint32_t)obj);
        fn = m_ld64(m, (uint32_t)(vt + fn));
    }
    c->x[0] = obj;
    font_call_guest(c, fn, ret_lr);
    *io_reader_ptr = m_ld64(m, reader_va);
    return (uint32_t)c->x[0];
}

// Internal direct C entry for TextWriterBase<uint16_t>::CalcStringRectImpl (0x0290afe0).
// If caller_owns_whole_cache is true, hle_0290ad70 caches the whole multi-line rect itself so
// we avoid inserting duplicate per-line entries while still reporting line purity via *out_pure.
static uint32_t calc_string_rect_impl_core(Cpu *c, uint32_t self, uint32_t out_rect,
                                           uint32_t pstr_va, int32_t len,
                                           bool caller_owns_whole_cache,
                                           bool caller_dialog_tp_pure,
                                           bool *out_pure) {
    uint8_t *m         = c->mem;
    uint64_t str_start = m_ld64(m, pstr_va);
    uint64_t str_end   = str_start + ((uint64_t)(int64_t)len << 1);

    FontCalcRectKey local_key;
    local_key.can_memo     = false;
    local_key.tp_line_kind = 0u;
    if (!caller_owns_whole_cache) {
        calc_rect_prepare_key(m, self, false, 0u, str_start, len, false, &local_key);
        if (__builtin_expect(local_key.can_memo, 1)) {
            uint32_t hr[4];
            uint32_t hcons = 0u, hcx = 0u, hcy = 0u;
            uint8_t  hret  = 0u, hfl = 0u;
            if (calc_rect_memo_lookup(m, &local_key, str_start, hr, &hcons, &hret,
                                      &hcx, &hcy, &hfl)) {
                if (local_key.tp_begin_is_dialog) {
                    m_st32(m, local_key.tp_va + 0x74u, 100u);
                }
                m_st32(m, out_rect + 0x00u, hr[0]);
                m_st32(m, out_rect + 0x04u, hr[1]);
                m_st32(m, out_rect + 0x08u, hr[2]);
                m_st32(m, out_rect + 0x0cu, hr[3]);
                if ((hfl & 2u) != 0u) {
                    m_st32(m, self + 0x14u, hcx);
                    m_st32(m, self + 0x18u, hcy);
                }
                m_st64(m, pstr_va, str_start + (uint64_t)hcons);
                if (out_pure) *out_pure = true;
                return (uint32_t)(hret & 1u);
            }
        }
    }
    const bool dialog_tp_pure = caller_owns_whole_cache
                                    ? caller_dialog_tp_pure
                                    : (local_key.can_memo && local_key.tp_line_kind == 2u);

    uint8_t  is_width_fixed   = m_ld8(m, self + 0x38u);
    uint8_t  flag63           = m_ld8(m, self + 0x63u);
    uint32_t skip_kerning     = (is_width_fixed != 0u && flag63 != 0u) ? 1u : 0u;
    uint32_t scale_x_bits     = m_ld32(m, self + 0x0cu);
    uint32_t scale_y_bits     = m_ld32(m, self + 0x10u);
    uint32_t width_limit_bits = m_ld32(m, self + 0x3cu);

    uint64_t font_va  = m_ld64(m, self + 0x28u);
    uint64_t tp_va    = m_ld64(m, self + 0x58u);
    uint64_t font_vt  = m_ld64(m, (uint32_t)font_va);
    uint64_t tp_vt    = m_ld64(m, (uint32_t)tp_va);

    uint64_t fn_font_cc   = m_ld64(m, (uint32_t)font_vt + 0xb8u);
    uint64_t fn_font_h    = m_ld64(m, (uint32_t)font_vt + 0x28u);
    uint64_t fn_tp_begin  = m_ld64(m, (uint32_t)tp_vt + 0x40u);

    // Reserve guest scratch stack for PrintContext, CharStrmReader, tag_rect, and tmp copy
    // Layout relative to sp_va (0x160 bytes):
    //   +0x000: tag_rect   (0x10)
    //   +0x010: tmp_rect   (0x10)
    //   +0x020: reader     (0x18: ptr, read_fn, read_adj)
    //   +0x040: ctx        (0x30: writer, str, str_end, xOrig, yOrig, sx, sy, flags, prev_char)
    //   +0x070: tmp_ctx    (0x30)
    //   +0x0a0: tmp_writer (0x68)
    uint64_t saved_sp  = c->sp;
    uint32_t sp_va     = (uint32_t)(saved_sp - 0x160ull);
    uint32_t tag_r_va  = sp_va + 0x000u;
    uint32_t tmp_r_va  = sp_va + 0x010u;
    uint32_t reader_va = sp_va + 0x020u;
    uint32_t ctx_va    = sp_va + 0x040u;
    uint32_t tctx_va   = sp_va + 0x070u;
    uint32_t twr_va    = sp_va + 0x0a0u;
    c->sp = (uint64_t)sp_va;

    float width_limit = u32_to_f32(width_limit_bits); // s8 (cached at entry, matches 0x0290afe0!)

    // Initialize CharStrmReader (inlined 0x029051b0: calls font->vtable[+0xb8])
    uint64_t read_fn = 0ull, read_adj = 0ull;
    if (__builtin_expect(fn_font_cc == 0x02904d60ull, 1)) {
        read_fn  = m_ld64(m, 0x04318b00u); // 0x029052c0 (ReadNextCharUTF16)
        read_adj = 0ull;
    } else {
        c->x[0] = font_va;
        c->x[1] = 0ull;
        font_call_guest(c, fn_font_cc, 0x029051ccull);
        read_fn  = ((uint32_t)c->x[0] == 1u) ? m_ld64(m, 0x04318b00u) : 0ull;
        read_adj = 0ull;
    }
    m_st64(m, reader_va + 0x00u, str_start);
    m_st64(m, reader_va + 0x08u, read_fn);
    m_st64(m, reader_va + 0x10u, read_adj);

    // Initialize PrintContext in guest stack
    m_st64(m, ctx_va + 0x00u, (uint64_t)self);
    m_st64(m, ctx_va + 0x08u, str_start);
    m_st64(m, ctx_va + 0x10u, str_end);
    m_st64(m, ctx_va + 0x18u, 0ull); // xOrigin=0, yOrigin=0
    m_st32(m, ctx_va + 0x20u, scale_x_bits);
    m_st32(m, ctx_va + 0x24u, scale_y_bits);
    m_st32(m, ctx_va + 0x28u, 0u);   // flags=0
    m_st32(m, ctx_va + 0x2cu, 0u);   // prev_char=0

    // Compute scaled font height (inlined 0x029022b0: calls font->vtable[+0x28])
    float fh;
    if (__builtin_expect(fn_font_h == 0x029047b0ull, 1)) {
        int32_t h_int = (int32_t)m_ld32(m, (uint32_t)font_va + 0x1cu);
        fh = u32_to_f32(scale_y_bits) * (float)h_int;
    } else {
        c->x[0] = font_va;
        font_call_guest(c, fn_font_h, 0x029022d0ull);
        int32_t h_int = (int32_t)(uint32_t)c->x[0];
        fh = u32_to_f32(scale_y_bits) * (float)h_int;
    }

    // Initialize out_rect
    float rect_l = 0.0f;
    float rect_t = (fh < 0.0f) ? fh : 0.0f;
    float rect_r = 0.0f;
    float rect_b = (fh > 0.0f) ? fh : 0.0f;
    m_stf32(m, out_rect + 0x00u, rect_l);
    m_stf32(m, out_rect + 0x04u, rect_t);
    m_stf32(m, out_rect + 0x08u, rect_r);
    m_stf32(m, out_rect + 0x0cu, rect_b);

    // Call TagProcessor::BeginCalculateRect (inline GameDialogTP 0x01b1c8c0 & skip known no-op ret)
    bool tp_side_effect = false;
    bool all_stable     = true;
    bool wrote_cursor   = false;
    if (fn_tp_begin == ADDR_TP_DIALOG_BEGIN_CALC_RECT) {
        m_st32(m, (uint32_t)tp_va + 0x74u, 100u);
    } else if (!font_is_noop_tp_fn(fn_tp_begin)) {
        tp_side_effect = true;
        c->x[0] = tp_va;
        c->x[1] = (uint64_t)ctx_va;
        font_call_guest(c, fn_tp_begin, 0x0290b0d8ull);
    }

    uint64_t reader_ptr = str_start;
    uint32_t code = calc_rect_read_next_char(c, reader_va, &reader_ptr,
                                             read_fn, read_adj, 0x0290b0f0ull);

    float    s11         = 0.0f;
    float    s12         = 0.0f;
    float    s13         = 0.0f;
    float    cur_x       = 0.0f;
    uint32_t x27_bits    = 0u;
    uint32_t has_drawn   = 0u;
    uint32_t prev_char   = m_ld32(m, ctx_va + 0x2cu);
    uint64_t prev_str    = 0ull;
    uint32_t was_wrapped = 0u;

    const float flt_max = u32_to_f32(0x7f7fffffu); // rodata 0x039d60c8

    if (str_end >= reader_ptr) {
        for (;;) {
            // L_290b1e8
            bool     limit_active = (width_limit < flt_max);
            s12 = cur_x;
            uint32_t check_limit  = (limit_active && prev_str != 0ull) ? 1u : 0u;
            uint32_t ctx_flag     = (~has_drawn) & 1u;

        L_process_code:;
            if (code <= 0x1fu) {
                if (code == 0x0au && m_ld8(m, self + 0x61u) == 0u) {
                    if (skip_kerning == 0u) {
                        uint64_t fva = m_ld64(m, self + 0x28u);
                        int32_t k = calc_rect_get_kern(c, fva, prev_char, 0u, 0x0290b240ull);
                        s12 = s13 + (m_ldf32(m, self + 0x0cu) * (float)k);
                        x27_bits = f32_to_u32(s12);
                        s11 = s12;
                    }
                    prev_char = 0u;
                }

                // Prepare tag_rect, ctx, and self->mCursorX
                m_st32(m, tag_r_va + 0x00u, x27_bits);
                m_st64(m, tag_r_va + 0x04u, 0ull);
                m_st32(m, tag_r_va + 0x0cu, 0u);
                m_st64(m, ctx_va + 0x08u, reader_ptr);
                m_st32(m, ctx_va + 0x28u, ctx_flag);
                m_st32(m, ctx_va + 0x2cu, prev_char);
                m_st32(m, self + 0x14u, x27_bits);

                // Width-limit lookahead probe for non-newline control tags
                if (prev_str != 0ull && limit_active && code != 0x0au) {
                    tp_side_effect = true;
                    memcpy(m + tctx_va, m + ctx_va, 0x30u);
                    memcpy(m + twr_va,  m + self,   0x68u);
                    m_st64(m, tctx_va + 0x00u, (uint64_t)twr_va);
                    m_st64(m, tmp_r_va + 0x00u, 0ull);
                    m_st64(m, tmp_r_va + 0x08u, 0ull);

                    uint64_t tp_cur = m_ld64(m, self + 0x58u);
                    uint64_t fn_cr  = m_ld64(m, (uint32_t)m_ld64(m, (uint32_t)tp_cur) + 0x20u);
                    c->x[0] = tp_cur;
                    c->x[1] = (uint64_t)tmp_r_va;
                    c->x[2] = (uint64_t)tctx_va;
                    c->x[3] = (uint64_t)code;
                    font_call_guest(c, fn_cr, 0x0290b304ull);

                    float tw = m_ldf32(m, tmp_r_va + 0x08u) - m_ldf32(m, tmp_r_va + 0x00u);
                    if (tw > 0.0f) {
                        float dx = m_ldf32(m, twr_va + 0x14u) - m_ldf32(m, ctx_va + 0x18u);
                        if (dx > m_ldf32(m, self + 0x3cu)) {
                            was_wrapped = 1u;
                            code        = 0x0au;
                            reader_ptr  = prev_str;
                            s13         = u32_to_f32(x27_bits);
                            if (str_end >= reader_ptr) {
                                goto L_process_code;
                            }
                            cur_x = s12;
                            goto L_finish;
                        }
                    }
                }

                // L_290b478: invoke TagProcessor::CalcRect (inline pure '\n' 0x0a fast-path!)
                cur_x = s12;
                uint64_t tp_cur = m_ld64(m, self + 0x58u);
                uint64_t tp_cvt = m_ld64(m, (uint32_t)tp_cur);
                uint64_t fn_cr  = m_ld64(m, (uint32_t)tp_cvt + 0x20u);
                uint32_t op;
                if (code == 0x0au &&
                    (fn_cr == ADDR_TP_BASE_CALC_RECT ||
                     (fn_cr == ADDR_TP_LAYOUT_CALC_RECT &&
                      m_ld64(m, (uint32_t)tp_cvt + 0xc8u) == ADDR_TP_LAYOUT_CALC_RECT_IMPL))) {
                    // Exact inlined 0x02905870 (w3 == 0x0a): zero guest dispatch on '\n' & keeps tp_side_effect=false!
                    uint32_t tr_r_bits  = m_ld32(m, self + 0x14u);
                    uint32_t tr_t_bits  = m_ld32(m, self + 0x18u);
                    uint32_t xorig_bits = m_ld32(m, ctx_va + 0x18u);
                    float lh = calc_rect_acquire_next_line(c, self, tp_cur, dialog_tp_pure,
                                                           &tp_side_effect);
                    float new_cy = u32_to_f32(tr_t_bits) + lh;
                    m_st32(m, self + 0x14u, xorig_bits);
                    m_stf32(m, self + 0x18u, new_cy);
                    wrote_cursor = true;

                    float tr_l = u32_to_f32(xorig_bits);
                    float tr_t = u32_to_f32(tr_t_bits);
                    float tr_r = u32_to_f32(tr_r_bits);
                    float tr_b = new_cy;
                    if (m_ld8(m, self + 0x62u) == 0u) {
                        uint64_t fva2 = m_ld64(m, self + 0x28u);
                        uint64_t fvt2 = m_ld64(m, (uint32_t)fva2);
                        uint64_t fnh2 = m_ld64(m, (uint32_t)fvt2 + 0x28u);
                        int32_t h2;
                        if (__builtin_expect(fnh2 == 0x029047b0ull, 1)) {
                            h2 = (int32_t)m_ld32(m, (uint32_t)fva2 + 0x1cu);
                        } else {
                            tp_side_effect = true;
                            c->x[0] = fva2;
                            font_call_guest(c, fnh2, 0x029022d0ull);
                            h2 = (int32_t)(uint32_t)c->x[0];
                        }
                        float fh2 = m_ldf32(m, self + 0x10u) * (float)h2;
                        tr_b = fh2 + tr_b; // exact 0x02905944: fadd s0, s0, s1
                    }
                    float dx_n = tr_r - tr_l;
                    float nl_l = (dx_n >= 0.0f) ? tr_l : tr_r;
                    float nl_r = (dx_n >= 0.0f) ? tr_r : tr_l;
                    float dy_n = tr_b - tr_t;
                    float nl_t = (dy_n >= 0.0f) ? tr_t : tr_b;
                    float nl_b = (dy_n >= 0.0f) ? tr_b : tr_t;
                    m_stf32(m, tag_r_va + 0x00u, nl_l);
                    m_stf32(m, tag_r_va + 0x04u, nl_t);
                    m_stf32(m, tag_r_va + 0x08u, nl_r);
                    m_stf32(m, tag_r_va + 0x0cu, nl_b);
                    op = 3u;
                } else {
                    tp_side_effect = true;
                    c->x[0] = tp_cur;
                    c->x[1] = (uint64_t)tag_r_va;
                    c->x[2] = (uint64_t)ctx_va;
                    c->x[3] = (uint64_t)code;
                    font_call_guest(c, fn_cr, 0x0290b498ull);
                    op = (uint32_t)c->x[0];
                }

                if (code == 0x0au && m_ld8(m, self + 0x62u) != 0u) {
                    float cy = m_ldf32(m, self + 0x18u);
                    float rb = m_ldf32(m, out_rect + 0x0cu);
                    if (cy < rb) {
                        m_stf32(m, self + 0x18u, rb);
                        wrote_cursor = true;
                    }
                }

                reader_ptr = m_ld64(m, ctx_va + 0x08u);
                prev_char  = m_ld32(m, ctx_va + 0x2cu);

                // Merge tag_rect into out_rect
                float tl = m_ldf32(m, tag_r_va + 0x00u);
                float tt = m_ldf32(m, tag_r_va + 0x04u);
                float tr = m_ldf32(m, tag_r_va + 0x08u);
                float tb = m_ldf32(m, tag_r_va + 0x0cu);
                rect_l = m_ldf32(m, out_rect + 0x00u);
                rect_t = m_ldf32(m, out_rect + 0x04u);
                rect_r = m_ldf32(m, out_rect + 0x08u);
                rect_b = m_ldf32(m, out_rect + 0x0cu);
                if (tl < rect_l) rect_l = tl;
                if (tt < rect_t) rect_t = tt;
                if (rect_r < tr) rect_r = tr;
                if (rect_b < tb) rect_b = tb;
                m_stf32(m, out_rect + 0x00u, rect_l);
                m_stf32(m, out_rect + 0x04u, rect_t);
                m_stf32(m, out_rect + 0x08u, rect_r);
                m_stf32(m, out_rect + 0x0cu, rect_b);

                x27_bits = m_ld32(m, self + 0x14u);
                s11      = u32_to_f32(x27_bits);
                cur_x    = s11;

                if (op == 1u) {
                    has_drawn = 0u;
                    s13       = s11;
                } else if (op == 2u) {
                    has_drawn = 1u;
                    s13       = s11;
                } else if (op == 3u) {
                    goto L_finish;
                } else if (op == 4u) {
                    // Operation_EndDraw: advance *pStr_inout by len*2 and return 0 without EndCalculateRect
                    uint64_t orig_p = m_ld64(m, pstr_va);
                    m_st64(m, pstr_va, orig_p + ((uint64_t)(int64_t)len << 1));
                    if (out_pure) *out_pure = false;
                    c->sp = saved_sp;
                    return 0u;
                } else {
                    // op == 0 or op >= 5: preserve has_drawn
                    s13 = s11;
                }
            } else {
                // Printable / Unicode character (> 0x1f)
                if (!font_is_visible_char_0290a760(code)) {
                    cur_x = s12;
                } else {
                    float s14 = s13;
                    if ((has_drawn & 1u) != 0u) {
                        s14 = s13 + m_ldf32(m, self + 0x40u);
                    }
                    float s15;
                    if (m_ld8(m, self + 0x38u) != 0u) {
                        s15 = s14 + m_ldf32(m, self + 0x20u);
                    } else {
                        uint64_t fva = m_ld64(m, self + 0x28u);
                        int32_t  cw  = calc_rect_get_cw(c, fva, code, &all_stable);
                        s15 = s14 + (m_ldf32(m, self + 0x0cu) * (float)cw);
                    }

                    if (skip_kerning != 0u) {
                        s14 = 0.0f;
                        s15 = s15 + s14;
                    } else {
                        uint64_t fva = m_ld64(m, self + 0x28u);
                        int32_t  k1  = calc_rect_get_kern(c, fva, prev_char, code, 0x0290b408ull);
                        s15 = s15 + (m_ldf32(m, self + 0x0cu) * (float)k1);
                        fva = m_ld64(m, self + 0x28u);
                        int32_t  k2  = calc_rect_get_kern(c, fva, code, 0u, 0x0290b430ull);
                        s14 = m_ldf32(m, self + 0x0cu) * (float)k2;
                        s15 = s15 + s14;
                    }

                    if (check_limit != 0u) {
                        float lim_check = s15 + m_ldf32(m, self + 0x48u);
                        if (lim_check > m_ldf32(m, self + 0x3cu)) {
                            was_wrapped = 1u;
                            reader_ptr  = prev_str;
                            code        = 0x0au;
                            if (str_end >= reader_ptr) {
                                goto L_process_code;
                            }
                            cur_x = s12;
                            goto L_finish;
                        }
                    }

                    // L_290b550: commit visible character extent
                    cur_x = s15;
                    if (s15 < rect_l) {
                        rect_l = s15;
                        m_stf32(m, out_rect + 0x00u, rect_l);
                    }
                    if (rect_r < s15) {
                        rect_r = s15;
                        m_stf32(m, out_rect + 0x08u, rect_r);
                    }
                    if (m_ld8(m, self + 0x62u) != 0u) {
                        float cy = m_ldf32(m, self + 0x18u);
                        if (cy < rect_t) {
                            rect_t = cy;
                            m_stf32(m, out_rect + 0x04u, rect_t);
                        }
                        uint64_t tp_cur = m_ld64(m, self + 0x58u);
                        float lh  = calc_rect_acquire_next_line(c, self, tp_cur, dialog_tp_pure,
                                                                &tp_side_effect);
                        float bot = cy + lh;
                        if (rect_b < bot) {
                            rect_b = bot;
                            m_stf32(m, out_rect + 0x0cu, rect_b);
                        }
                    }
                    s11       = s15 - s14;
                    prev_char = code;
                    x27_bits  = f32_to_u32(s11);
                    cur_x     = s11;
                    has_drawn = 1u;
                    s13       = s11;
                }
            }

            // L_290b60c: advance prev_str and read next character
            if (limit_active) {
                prev_str = reader_ptr;
            }
            code = calc_rect_read_next_char(c, reader_va, &reader_ptr,
                                            read_fn, read_adj, 0x0290b630ull);
            if (str_end < reader_ptr) {
                break;
            }
        }
    }

L_finish:;
    if (skip_kerning == 0u) {
        uint64_t fva = m_ld64(m, self + 0x28u);
        int32_t  k   = calc_rect_get_kern(c, fva, prev_char, 0u, 0x0290b124ull);
        s11   = s11 + (m_ldf32(m, self + 0x0cu) * (float)k);
        cur_x = s11;
    }
    if (s11 < rect_l) {
        rect_l = s11;
        m_stf32(m, out_rect + 0x00u, rect_l);
    }
    if (rect_r < s11) {
        rect_r = s11;
        m_stf32(m, out_rect + 0x08u, rect_r);
    }
    m_st64(m, pstr_va, reader_ptr);

    uint64_t tp_end = m_ld64(m, self + 0x58u);
    uint64_t fn_end = m_ld64(m, (uint32_t)m_ld64(m, (uint32_t)tp_end) + 0x48u);
    if (!font_is_noop_tp_fn(fn_end)) {
        tp_side_effect = true;
        m_st32(m, ctx_va + 0x2cu, prev_char);
        c->x[0] = tp_end;
        c->x[1] = (uint64_t)ctx_va;
        font_call_guest(c, fn_end, 0x0290b174ull);
    }

    uint32_t ret = was_wrapped & 1u;
    bool line_pure = (!tp_side_effect && all_stable && reader_ptr >= str_start);
    if (out_pure) *out_pure = line_pure;

    // Populate 64-entry (32x2-way) memoization cache ONLY when 100% pure (no tag side effects)
    if (!caller_owns_whole_cache && local_key.can_memo && line_pure) {
        uint32_t consumed = (uint32_t)(reader_ptr - str_start);
        uint32_t r0 = f32_to_u32(rect_l), r1 = f32_to_u32(rect_t);
        uint32_t r2 = f32_to_u32(rect_r), r3 = f32_to_u32(rect_b);
        uint32_t cx_bits = wrote_cursor ? m_ld32(m, self + 0x14u) : 0u;
        uint32_t cy_bits = wrote_cursor ? m_ld32(m, self + 0x18u) : 0u;
        calc_rect_memo_store(m, &local_key, str_start, consumed, r0, r1, r2, r3,
                             (uint8_t)ret, cx_bits, cy_bits, wrote_cursor ? 2u : 0u);
    }

    (void)cur_x;
    c->sp = saved_sp;
    return ret;
}

void hle_font_calc_string_rect_impl(Cpu *c) {
    uint32_t ret = calc_string_rect_impl_core(
        c, (uint32_t)c->x[0], (uint32_t)c->x[1], (uint32_t)c->x[2],
        (int32_t)(uint32_t)c->x[3], false, false, NULL);
    c->x[0] = (uint64_t)ret;
}

// Helper: execute TagProcessor::EndCalculateRectWhole (vtable[+0x68]) with inline fast paths
static inline void calc_rect_end_whole(Cpu *c, uint32_t self, uint64_t str, uint64_t str_end) {
    uint8_t *m = c->mem;
    uint64_t tp_end       = m_ld64(m, self + 0x58u);
    uint64_t tp_end_vt    = m_ld64(m, (uint32_t)tp_end);
    uint64_t fn_end_whole = m_ld64(m, (uint32_t)tp_end_vt + 0x68u);
    if (__builtin_expect(fn_end_whole == ADDR_TP_LAYOUT_END_WHOLE, 1)) {
        // 0x02b5a810: tp->mDepth--
        uint32_t tp32  = (uint32_t)tp_end;
        uint32_t depth = m_ld32(m, tp32 + 0x34u);
        m_st32(m, tp32 + 0x34u, depth - 1u);
    } else if (__builtin_expect(fn_end_whole != ADDR_TP_NOOP_END_WHOLE, 0)) {
        c->x[0] = tp_end;
        c->x[1] = (uint64_t)self;
        c->x[2] = str;
        c->x[3] = str_end;
        font_call_guest(c, fn_end_whole, 0x0290ae8cull);
    }
}

// 0x0290ad70: nn::font::TextWriterBase<uint16_t>::CalcStringRect(self, pRect, str, len)
void hle_0290ad70(Cpu *c) {
    uint8_t *m        = c->mem;
    uint32_t self     = (uint32_t)c->x[0];
    uint32_t out_rect = (uint32_t)c->x[1];
    uint64_t str      = c->x[2];
    int32_t  len      = (int32_t)(uint32_t)c->x[3];

    if (__builtin_expect(str == 0ull, 0)) {
        m_st64(m, out_rect + 0x00u, 0ull);
        m_st64(m, out_rect + 0x08u, 0ull);
        return;
    }

    uint64_t str_end = str + ((uint64_t)(int64_t)len << 1);
    uint64_t tp_va   = m_ld64(m, self + 0x58u);
    uint64_t tp_vt   = m_ld64(m, (uint32_t)tp_va);
    uint64_t fn_bw   = m_ld64(m, (uint32_t)tp_vt + 0x60u);

    bool did_begin_whole = false;
    FontCalcRectKey fast_key;
    fast_key.can_memo = false;

    // Inline known read-only-on-writer BeginCalculateRectWhole hooks to enable zero-copy memo hit!
    if (__builtin_expect(fn_bw == ADDR_TP_LAYOUT_BEGIN_WHOLE, 1)) {
        // 0x02b5a7d0 (GameDialogTP + LayoutTP)
        uint32_t tp32  = (uint32_t)tp_va;
        uint32_t depth = m_ld32(m, tp32 + 0x34u);
        if (depth == 0u) {
            m_st64(m, tp32 + 0x10u, m_ld64(m, self + 0x28u));
            m_st32(m, tp32 + 0x2cu, m_ld32(m, self + 0x0cu));
            m_st32(m, tp32 + 0x30u, m_ld32(m, self + 0x10u));
        }
        m_st32(m, tp32 + 0x34u, depth + 1u);
        m_st64(m, tp32 + 0x18u, m_ld64(m, self + 0x28u));
        did_begin_whole = true;
    } else if (fn_bw == ADDR_TP_NOOP_BEGIN_WHOLE) {
        // 0x02905aa0: ret
        did_begin_whole = true;
    }

    // Zero-copy fast path: probe 256-entry whole-string memo cache directly with cursor_y = 0.0f
    // (handles both single-line AND multi-line '\n' dialogue strings in 1 zero-copy lookup!).
    if (__builtin_expect(did_begin_whole, 1)) {
        calc_rect_prepare_key(m, self, true, 0u, str, len, true, &fast_key);
        if (__builtin_expect(fast_key.can_memo, 1)) {
            uint32_t hr[4];
            uint32_t hcons = 0u;
            uint8_t  hret  = 0u;
            if (calc_rect_memo_lookup(m, &fast_key, str, hr, &hcons, &hret, NULL, NULL, NULL)) {
                if (fast_key.tp_begin_is_dialog) {
                    m_st32(m, fast_key.tp_va + 0x74u, 100u);
                }
                m_st32(m, out_rect + 0x00u, hr[0]);
                m_st32(m, out_rect + 0x04u, hr[1]);
                m_st32(m, out_rect + 0x08u, hr[2]);
                m_st32(m, out_rect + 0x0cu, hr[3]);
                calc_rect_end_whole(c, self, str, str_end);
                return;
            }
        }
    }

    // Slow / miss / tagged path: exact AArch64 0x0290ad70 frame semantics.
    // Layout relative to sp_va (0x90 bytes, 16-byte aligned):
    //   +0x00: tmp_writer (0x68)
    //   +0x70: line_rect  (0x10)
    //   +0x80: cur_str    (0x08)
    uint64_t saved_sp      = c->sp;
    uint32_t sp_va         = (uint32_t)(saved_sp - 0x90ull);
    uint32_t tmp_writer_va = sp_va + 0x00u;
    uint32_t line_rect_va  = sp_va + 0x70u;
    uint32_t cur_str_va    = sp_va + 0x80u;
    c->sp = (uint64_t)sp_va;

    // Copy TextWriterBase (0x68 bytes) BEFORE unknown BeginCalculateRectWhole (matches 0x0290ad90..0x0290adec)
    memcpy(m + tmp_writer_va, m + self, 0x68u);

    if (!did_begin_whole) {
        c->x[0] = tp_va;
        c->x[1] = (uint64_t)self;
        c->x[2] = str;
        c->x[3] = str_end;
        font_call_guest(c, fn_bw, 0x0290adf0ull);
    }

    m_st64(m, cur_str_va, str);
    m_st64(m, out_rect + 0x00u, 0ull);
    m_st64(m, out_rect + 0x08u, 0ull);
    // Zero tmp_writer.mCursorX (+0x14) and tmp_writer.mCursorY (+0x18) (0x0290adf8: stur xzr, [sp, #0x1c])
    m_st64(m, tmp_writer_va + 0x14u, 0ull);

    int32_t  rem_len          = len;
    bool     whole_cache_able = (did_begin_whole && fast_key.can_memo);
    bool     whole_pure       = whole_cache_able;
    bool     dlg_tp_pure      = (whole_cache_able && fast_key.tp_line_kind == 2u);
    for (;;) {
        m_st64(m, line_rect_va + 0x00u, 0ull);
        m_st64(m, line_rect_va + 0x08u, 0ull);

        bool line_pure = false;
        (void)calc_string_rect_impl_core(c, tmp_writer_va, line_rect_va, cur_str_va, rem_len,
                                         whole_cache_able, dlg_tp_pure, &line_pure);
        whole_pure = whole_pure && line_pure;

        // Exact ARM64 fcmp + fcsel mi merge into out_rect (0x0290ae14..0x0290ae68)
        float ll = m_ldf32(m, line_rect_va + 0x00u);
        float ol = m_ldf32(m, out_rect + 0x00u);
        float ot = m_ldf32(m, out_rect + 0x04u);
        m_stf32(m, out_rect + 0x00u, (ll < ol) ? ll : ol);

        float lt = m_ldf32(m, line_rect_va + 0x04u);
        float or_ = m_ldf32(m, out_rect + 0x08u);
        float ob = m_ldf32(m, out_rect + 0x0cu);
        m_stf32(m, out_rect + 0x04u, (lt < ot) ? lt : ot);

        float lr = m_ldf32(m, line_rect_va + 0x08u);
        m_stf32(m, out_rect + 0x08u, (or_ < lr) ? lr : or_);

        float lb = m_ldf32(m, line_rect_va + 0x0cu);
        m_stf32(m, out_rect + 0x0cu, (ob < lb) ? lb : ob);

        uint64_t cur_str = m_ld64(m, cur_str_va);
        rem_len = (int32_t)(uint32_t)((uint64_t)(str_end - cur_str) >> 1);
        if (rem_len <= 0) {
            break;
        }
    }

    if (whole_pure) {
        calc_rect_memo_store(m, &fast_key, str, (uint32_t)len << 1,
                             m_ld32(m, out_rect + 0x00u), m_ld32(m, out_rect + 0x04u),
                             m_ld32(m, out_rect + 0x08u), m_ld32(m, out_rect + 0x0cu),
                             0u, 0u, 0u, 1u);
    }

    calc_rect_end_whole(c, self, str, str_end);
    // 0x0290ae90: bl 0x02902200 (~CharWriter, 1-instruction ret)
    c->sp = saved_sp;
}

// ============================================================================
// Pass-through cache-invalidation wrappers & registration (runtime build only)
// ============================================================================

#ifndef FONTLL_HLE_STANDALONE

static void hle_fontll_ctor_wrap(Cpu *c) {
    uint32_t eng = (uint32_t)c->x[0];
    invalidate_engine_and_epoch(eng, false);
    call_orig_fn(c, &s_orig_ctor, ADDR_FONTLL_CTOR);
}

static void hle_fontll_initialize_wrap(Cpu *c) {
    uint32_t eng = (uint32_t)c->x[0];
    invalidate_engine_and_epoch(eng, true);
    call_orig_fn(c, &s_orig_initialize, ADDR_FONTLL_INITIALIZE);
    invalidate_engine_and_epoch(eng, true);
}

static void hle_fontll_finalize_wrap(Cpu *c) {
    uint32_t eng = (uint32_t)c->x[0];
    invalidate_engine_and_epoch(eng, true);
    call_orig_fn(c, &s_orig_finalize, ADDR_FONTLL_FINALIZE);
    invalidate_engine_and_epoch(eng, true);
}

static void hle_fontll_load_font_wrap(Cpu *c) {
    uint32_t eng = (uint32_t)c->x[0];
    invalidate_engine_and_epoch(eng, true);
    call_orig_fn(c, &s_orig_load_font, ADDR_FONTLL_LOAD_FONT);
    invalidate_engine_and_epoch(eng, true);
}

void fontll_hle_register(void) {
    if (!s_fontll_lock) {
        s_fontll_lock = wiiu_mutex_create();
    }
    fontll_hle_reset_caches();

    // Capture original lifted GuestFn pointers BEFORE installing hle_override()!
    s_orig_ctor               = dispatch_lookup(ADDR_FONTLL_CTOR);
    s_orig_initialize         = dispatch_lookup(ADDR_FONTLL_INITIALIZE);
    s_orig_finalize           = dispatch_lookup(ADDR_FONTLL_FINALIZE);
    s_orig_load_font          = dispatch_lookup(ADDR_FONTLL_LOAD_FONT);
    s_orig_set_scale          = dispatch_lookup(ADDR_FONTLL_SET_SCALE);
    s_orig_set_flags          = dispatch_lookup(ADDR_FONTLL_SET_FLAGS);
    s_orig_get_kerning        = dispatch_lookup(ADDR_FONTLL_GET_KERNING);
    s_orig_set_font           = dispatch_lookup(ADDR_FONTLL_SET_FONT);
    s_orig_check_glyph_exist  = dispatch_lookup(ADDR_FONTLL_CHECK_GLYPH_EXIST);
    s_orig_map_char           = dispatch_lookup(ADDR_FONTLL_MAP_CHAR);
    s_orig_tc_get_cw_uncached = dispatch_lookup(ADDR_FONT_TC_GET_CHAR_WIDTH_UNCACHED);

    // SDK nn::fontll::ScalableFontEngine native C + cached HLEs (16 fns)
    hle_override(ADDR_FONTLL_SET_SCALE,                  hle_fontll_set_scale,                   "ScalableFontEngine::SetScale");
    hle_override(ADDR_FONTLL_SET_BOLD_WEIGHT,            hle_fontll_set_bold_weight,             "ScalableFontEngine::SetBoldWeight");
    hle_override(ADDR_FONTLL_SET_FLAGS,                  hle_fontll_set_flags,                   "ScalableFontEngine::SetFlags");
    hle_override(ADDR_FONTLL_SET_OUTLINE_WIDTH,          hle_fontll_set_outline_width,           "ScalableFontEngine::SetOutlineWidth");
    hle_override(ADDR_FONTLL_SET_AUTO_HINT,              hle_fontll_set_auto_hint,               "ScalableFontEngine::SetAutoHint");
    hle_override(ADDR_FONTLL_SET_FONT,                   hle_fontll_set_font,                    "ScalableFontEngine::SetFont");
    hle_override(ADDR_FONTLL_GET_ERROR,                  hle_fontll_get_error,                   "ScalableFontEngine::GetError");
    hle_override(ADDR_FONTLL_CHECK_GLYPH_EXIST,          hle_fontll_check_glyph_exist,           "ScalableFontEngine::CheckGlyphExist");
    hle_override(ADDR_FONTLL_GET_KERNING,                hle_fontll_get_kerning,                 "ScalableFontEngine::GetKerning");
    hle_override(ADDR_FONTLL_ACQUIRE_OTF_KERNING,        hle_fontll_acquire_otf_kerning,         "ScalableFontEngine::AcquireOtfKerning");
    hle_override(ADDR_FONTLL_ACQUIRE_RAW_OTF_KERNING,    hle_fontll_acquire_raw_otf_kerning,     "ScalableFontEngine::AcquireRawOtfKerning");
    hle_override(ADDR_FONTLL_ACQUIRE_OTF_KERNING_FIRST,  hle_fontll_acquire_otf_kerning_first,   "ScalableFontEngine::AcquireOtfKerningFirst");
    hle_override(ADDR_FONTLL_ACQUIRE_RAW_OTF_KERN_FIRST, hle_fontll_acquire_raw_otf_kerning_first, "ScalableFontEngine::AcquireRawOtfKerningFirst");
    hle_override(ADDR_FONTLL_ACQUIRE_OTF_KERNING_LAST,   hle_fontll_acquire_otf_kerning_last,    "ScalableFontEngine::AcquireOtfKerningLast");
    hle_override(ADDR_FONTLL_ACQUIRE_RAW_OTF_KERN_LAST,  hle_fontll_acquire_raw_otf_kerning_last, "ScalableFontEngine::AcquireRawOtfKerningLast");
    hle_override(ADDR_FONTLL_BSEARCH_OTF_KERNING,        hle_fontll_binary_search_otf_kerning,   "ScalableFontEngine::BinarySearchForOtfKerning");

    // SDK invalidation pass-through wrappers (4 fns)
    hle_override(ADDR_FONTLL_CTOR,       hle_fontll_ctor_wrap,       "ScalableFontEngine::C1");
    hle_override(ADDR_FONTLL_INITIALIZE, hle_fontll_initialize_wrap, "ScalableFontEngine::Initialize");
    hle_override(ADDR_FONTLL_FINALIZE,   hle_fontll_finalize_wrap,   "ScalableFontEngine::Finalize");
    hle_override(ADDR_FONTLL_LOAD_FONT,  hle_fontll_load_font_wrap,  "ScalableFontEngine::LoadFont");

    // main NSO nn::font native C HLEs (10 fns — kills 29.2% + 4.19% + 2.8% dialogue font hotspots!)
    hle_override(ADDR_FONT_GLYPH_TREE_FIND,         hle_font_glyph_tree_find,         "GlyphTreeMap::Find");
    hle_override(ADDR_FONT_GET_LINE_FEED,           hle_font_get_line_feed,           "ScalableFont::GetLineFeed");
    hle_override(ADDR_FONT_SCALABLE_GET_CHAR_WIDTH, hle_font_scalable_get_char_width, "ScalableFont::GetCharWidth");
    hle_override(ADDR_FONT_SCALABLE_GET_KERNING,    hle_font_scalable_get_kerning,    "ScalableFont::GetKerning");
    hle_override(ADDR_FONT_TC_CHECK_GLYPH_EXIST,    hle_font_tc_check_glyph_exist,    "TextureCache::CheckGlyphExist");
    hle_override(ADDR_FONT_TC_SET_FONT,             hle_font_tc_set_font,             "TextureCache::SetFontImpl");
    hle_override(ADDR_FONT_TC_GET_KERNING,          hle_font_tc_get_kerning,          "TextureCache::GetKerning");
    hle_override(ADDR_FONT_TC_FIND_GLYPH_NODE,      hle_font_tc_find_glyph_node,      "TextureCache::FindGlyphNode");
    hle_override(ADDR_FONT_CALC_STRING_RECT,        hle_0290ad70,                     "TextWriterBase::CalcStringRect");
    hle_override(ADDR_FONT_CALC_STRING_RECT_IMPL,   hle_font_calc_string_rect_impl,   "TextWriterBase::CalcStringRectImpl");
}

#endif // FONTLL_HLE_STANDALONE
