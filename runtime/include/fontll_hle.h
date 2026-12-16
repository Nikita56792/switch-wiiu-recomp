// Native C HLE & sound memoization/caching for nn::fontll::ScalableFontEngine (SDK v1.0.0)
// and nn::font::TextureCache / ScalableFont (main v1.0.0).
// 100% Big-Endian PPC32 (Wii U Espresso) safe, thread-safe, and Unicorn ARM64 bit-exact verified.
#pragma once
#include <stdint.h>

#include "cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

// Registers all nn::fontll + nn::font HLEs and cache-invalidation wrappers via hle_override().
void fontll_hle_register(void);

// Resets all internal fontll/font HLE caches (for tests / teardown).
void fontll_hle_reset_caches(void);

// ---- Direct SDK nn::fontll::ScalableFontEngine HLE entry points (exported for Unicorn tests)
void hle_fontll_set_scale(Cpu *c);                     // 0x052fc1d0 ScalableFontEngine::SetScale
void hle_fontll_set_bold_weight(Cpu *c);               // 0x052fc1e0 ScalableFontEngine::SetBoldWeight
void hle_fontll_set_flags(Cpu *c);                     // 0x052fc1f0 ScalableFontEngine::SetFlags
void hle_fontll_set_outline_width(Cpu *c);             // 0x052fc200 ScalableFontEngine::SetOutlineWidth
void hle_fontll_get_kerning(Cpu *c);                   // 0x052fc240 ScalableFontEngine::GetKerning
void hle_fontll_acquire_otf_kerning(Cpu *c);           // 0x052fc400 ScalableFontEngine::AcquireOtfKerning
void hle_fontll_acquire_raw_otf_kerning(Cpu *c);       // 0x052fc450 ScalableFontEngine::AcquireRawOtfKerning
void hle_fontll_acquire_otf_kerning_first(Cpu *c);     // 0x052fc650 ScalableFontEngine::AcquireOtfKerningFirst
void hle_fontll_acquire_raw_otf_kerning_first(Cpu *c); // 0x052fc730 ScalableFontEngine::AcquireRawOtfKerningFirst
void hle_fontll_acquire_otf_kerning_last(Cpu *c);      // 0x052fc7f0 ScalableFontEngine::AcquireOtfKerningLast
void hle_fontll_acquire_raw_otf_kerning_last(Cpu *c);  // 0x052fc8e0 ScalableFontEngine::AcquireRawOtfKerningLast
void hle_fontll_binary_search_otf_kerning(Cpu *c);     // 0x052fc9b0 ScalableFontEngine::BinarySearchForOtfKerning
void hle_fontll_set_font(Cpu *c);                      // 0x052fca60 ScalableFontEngine::SetFont
void hle_fontll_get_error(Cpu *c);                     // 0x052fcab0 ScalableFontEngine::GetError
void hle_fontll_check_glyph_exist(Cpu *c);             // 0x052fcad0 ScalableFontEngine::CheckGlyphExist
void hle_fontll_set_auto_hint(Cpu *c);                 // 0x052fcb00 ScalableFontEngine::SetAutoHint

// ---- Direct main NSO nn::font HLE entry points (exported for Unicorn tests)
void hle_font_glyph_tree_find(Cpu *c);                 // 0x029037b0 GlyphTreeMap::Find
void hle_font_get_line_feed(Cpu *c);                   // 0x02904810 ScalableFont::GetLineFeed
void hle_font_scalable_get_char_width(Cpu *c);         // 0x029048e0 ScalableFont::GetCharWidth
void hle_font_scalable_get_kerning(Cpu *c);            // 0x02904d00 ScalableFont::GetKerning
void hle_font_tc_check_glyph_exist(Cpu *c);            // 0x029084f0 TextureCache::CheckGlyphExist
void hle_font_tc_set_font(Cpu *c);                     // 0x02908b20 TextureCache::SetFontImpl
void hle_font_tc_get_kerning(Cpu *c);                  // 0x02908c00 TextureCache::GetKerning
void hle_font_tc_find_glyph_node(Cpu *c);              // 0x02909250 TextureCache::FindGlyphNode
void hle_0290ad70(Cpu *c);                             // 0x0290ad70 TextWriterBase::CalcStringRect
void hle_font_calc_string_rect_impl(Cpu *c);           // 0x0290afe0 TextWriterBase::CalcStringRectImpl

#ifdef __cplusplus
}
#endif
