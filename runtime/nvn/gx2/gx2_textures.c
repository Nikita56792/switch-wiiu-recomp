// Native Wii U Latte GX2 textures, render targets, samplers, Tegra->tiled upload queue,
// and zero-copy MEM2 vertex/index/uniform buffer cache maintenance.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __WIIU__
#include <malloc.h>
#include <coreinit/memexpheap.h>
#endif

#include "gx2/gx2_backend.h"
#include "gx2/gx2_internal.h"
#ifdef __WIIU__
#include "wiiu_twin.h"
#endif

extern size_t wiiu_mem1_max_alloc_bytes(size_t align);
#ifdef __WIIU__
__attribute__((weak)) void gx2_replay_trim_mem2(size_t target_vbo_bytes, uint64_t min_idle_frames);
extern bool fs_wiiu_evict_rom_tables_for_rt_oom(void);
#else
static inline bool fs_wiiu_evict_rom_tables_for_rt_oom(void) { return false; }
#endif

// ================================================================== NVN -> GX2 surface format mapping
GX2SurfaceFormat gx2_format_from_nvn(uint32_t f, bool is_rt, bool *out_alpha_one) {
    if (out_alpha_one) *out_alpha_one = false;
    switch (f) {
    // R8 / R16 / R32
    case 0x01: return GX2_SURFACE_FORMAT_UNORM_R8;
    case 0x02: return GX2_SURFACE_FORMAT_SNORM_R8;
    case 0x03: return GX2_SURFACE_FORMAT_UINT_R8;
    case 0x04: return GX2_SURFACE_FORMAT_SINT_R8;
    case 0x05: return GX2_SURFACE_FORMAT_FLOAT_R16;
    case 0x06: return GX2_SURFACE_FORMAT_UNORM_R16;
    case 0x07: return GX2_SURFACE_FORMAT_SNORM_R16;
    case 0x08: return GX2_SURFACE_FORMAT_UINT_R16;
    case 0x09: return GX2_SURFACE_FORMAT_SINT_R16;
    case 0x0A: return is_rt ? GX2_SURFACE_FORMAT_FLOAT_R16 : GX2_SURFACE_FORMAT_FLOAT_R32;
    case 0x0B: return GX2_SURFACE_FORMAT_UINT_R32;
    case 0x0C: return GX2_SURFACE_FORMAT_SINT_R32;

    // RG8 / RG16 / RG32 (Latte cannot filter 32F RTs: auto-downgrade RGFloat RT -> RGHalf!)
    case 0x0D: return GX2_SURFACE_FORMAT_UNORM_R8_G8;
    case 0x0E: return GX2_SURFACE_FORMAT_SNORM_R8_G8;
    case 0x0F: return GX2_SURFACE_FORMAT_UINT_R8_G8;
    case 0x10: return GX2_SURFACE_FORMAT_SINT_R8_G8;
    case 0x11: return GX2_SURFACE_FORMAT_FLOAT_R16_G16;
    case 0x12: return GX2_SURFACE_FORMAT_UNORM_R16_G16;
    case 0x13: return GX2_SURFACE_FORMAT_SNORM_R16_G16;
    case 0x14: return GX2_SURFACE_FORMAT_UINT_R16_G16;
    case 0x15: return GX2_SURFACE_FORMAT_SINT_R16_G16;
    case 0x16: return is_rt ? GX2_SURFACE_FORMAT_FLOAT_R16_G16 : GX2_SURFACE_FORMAT_FLOAT_R32_G32;
    case 0x17: return GX2_SURFACE_FORMAT_UINT_R32_G32;
    case 0x18: return GX2_SURFACE_FORMAT_SINT_R32_G32;

    // RGB8 / RGBA8 / RGBA16 / RGBA32 (auto-downgrade ARGBFloat RT -> ARGBHalf!)
    case 0x19: if (out_alpha_one) *out_alpha_one = true; return GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    case 0x25: return GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    case 0x26: return GX2_SURFACE_FORMAT_SNORM_R8_G8_B8_A8;
    case 0x27: return GX2_SURFACE_FORMAT_UINT_R8_G8_B8_A8;
    case 0x28: return GX2_SURFACE_FORMAT_SINT_R8_G8_B8_A8;
    case 0x29: return GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16;
    case 0x2A: return GX2_SURFACE_FORMAT_UNORM_R16_G16_B16_A16;
    case 0x2B: return GX2_SURFACE_FORMAT_SNORM_R16_G16_B16_A16;
    case 0x2C: return GX2_SURFACE_FORMAT_UINT_R16_G16_B16_A16;
    case 0x2D: return GX2_SURFACE_FORMAT_SINT_R16_G16_B16_A16;
    case 0x2E: return is_rt ? GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16 : GX2_SURFACE_FORMAT_FLOAT_R32_G32_B32_A32;
    case 0x2F: return GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32;
    case 0x30: return GX2_SURFACE_FORMAT_SINT_R32_G32_B32_A32;

    // Depth / Stencil
    case 0x31: return GX2_SURFACE_FORMAT_UINT_R8;
    case 0x32: return GX2_SURFACE_FORMAT_UNORM_R16;
    case 0x33: return GX2_SURFACE_FORMAT_UNORM_R24_X8;
    case 0x34: return GX2_SURFACE_FORMAT_FLOAT_R32;
    case 0x35: return GX2_SURFACE_FORMAT_UNORM_R24_X8;   // D24S8 hardware format
    case 0x36: return GX2_SURFACE_FORMAT_FLOAT_D24_S8;   // D32FS8 -> Latte float D24S8

    // sRGB & packed color
    case 0x37: if (out_alpha_one) *out_alpha_one = true; return GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;
    case 0x38: return GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;
    case 0x39: return GX2_SURFACE_FORMAT_UNORM_R4_G4_B4_A4;
    case 0x3A: return GX2_SURFACE_FORMAT_UNORM_R5_G6_B5;
    case 0x3B: return GX2_SURFACE_FORMAT_UNORM_R5_G5_B5_A1;
    case 0x3C: return GX2_SURFACE_FORMAT_UNORM_R5_G6_B5;
    case 0x3D: return GX2_SURFACE_FORMAT_UNORM_R10_G10_B10_A2;
    case 0x3E: return GX2_SURFACE_FORMAT_UINT_R10_G10_B10_A2;
    case 0x3F: return GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10;
    case 0x40: return GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16;

    // Hardware BC1..BC5 block-compressed formats
    case 0x41: case 0x42: return GX2_SURFACE_FORMAT_UNORM_BC1;
    case 0x43: return GX2_SURFACE_FORMAT_UNORM_BC2;
    case 0x44: return GX2_SURFACE_FORMAT_UNORM_BC3;
    case 0x45: case 0x46: return GX2_SURFACE_FORMAT_SRGB_BC1;
    case 0x47: return GX2_SURFACE_FORMAT_SRGB_BC2;
    case 0x48: return GX2_SURFACE_FORMAT_SRGB_BC3;
    case 0x49: return GX2_SURFACE_FORMAT_UNORM_BC4;
    case 0x4A: return GX2_SURFACE_FORMAT_SNORM_BC4;
    case 0x4B: return GX2_SURFACE_FORMAT_UNORM_BC5;
    case 0x4C: return GX2_SURFACE_FORMAT_SNORM_BC5;

    // RGBX variants
    case 0x6D: if (out_alpha_one) *out_alpha_one = true; return GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    case 0x71: if (out_alpha_one) *out_alpha_one = true; return GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16;
    case 0x76: if (out_alpha_one) *out_alpha_one = true;
               return is_rt ? GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16 : GX2_SURFACE_FORMAT_FLOAT_R32_G32_B32_A32;

    // BGR/BGRA variants (swizzled via compMap)
    case 0x95: case 0x96: case 0x97: return GX2_SURFACE_FORMAT_UNORM_A1_B5_G5_R5;
    case 0x98: if (out_alpha_one) *out_alpha_one = true; return GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    case 0x99: return GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    case 0x9A: if (out_alpha_one) *out_alpha_one = true; return GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;
    case 0x9B: return GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8;

    default:
        // ASTC / BC6H / BC7 offline-transcoded to BC3/RGBA8 on Wii U
        return nvn_format_is_srgb(f) ? GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8
                                     : GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8;
    }
}

// ================================================================== NVN -> GX2 vertex attribute format + HW endian swap
// Maps every NVN vertex attribute format so both Cemu 2.6 and real Wii U Latte hardware decode
// bit-identically. Formats with swap == GX2_ENDIAN_SWAP_NONE read guest LE VBOs zero-copy;
// formats with 8_IN_16 / 8_IN_32 are paired with caller-side byte-swapped staging in gx2_replay.c.
GX2AttribFormat gx2_attrib_format_from_nvn(uint32_t f, GX2EndianSwapMode *out_swap, uint32_t *out_mask) {
    GX2EndianSwapMode swap = GX2_ENDIAN_SWAP_NONE;
    uint32_t mask = GX2_SEL_MASK(GX2_SQ_SEL_X, GX2_SQ_SEL_Y, GX2_SQ_SEL_Z, GX2_SQ_SEL_W);
    GX2AttribFormat af = GX2_ATTRIB_FORMAT_FLOAT_32_32_32_32;

    switch (f) {
    case 0x01: af = GX2_ATTRIB_FORMAT_UNORM_8; mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x02: af = GX2_ATTRIB_FORMAT_SNORM_8_8; mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x03: af = GX2_ATTRIB_FORMAT_UINT_8;  mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x04: af = GX2_ATTRIB_FORMAT_SINT_8_8_8_8; mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x05: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16_FLOAT); mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x06: af = (GX2AttribFormat)(GX2_ATTRIB_TYPE_16); mask = GX2_SEL_MASK(0, 4, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x07: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x08: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_16); mask = GX2_SEL_MASK(0, 4, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x09: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 4, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x0A: af = GX2_ATTRIB_FORMAT_FLOAT_32; mask = GX2_SEL_MASK(0, 4, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_32; break;
    case 0x0B: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32); mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x0C: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32); mask = GX2_SEL_MASK(0, 4, 4, 5); break;

    case 0x0D: af = GX2_ATTRIB_FORMAT_UNORM_8_8; mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x0E: af = GX2_ATTRIB_FORMAT_SNORM_8_8; mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x0F: af = GX2_ATTRIB_FORMAT_UINT_8_8;  mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x10: af = GX2_ATTRIB_FORMAT_SINT_8_8_8_8; mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x11: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16_FLOAT); mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x12: af = (GX2AttribFormat)(GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 1, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x13: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x14: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 1, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x15: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 1, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x16: af = GX2_ATTRIB_FORMAT_FLOAT_32_32; mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x17: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32_32); mask = GX2_SEL_MASK(0, 1, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_32; break;
    case 0x18: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32_32); mask = GX2_SEL_MASK(0, 1, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_32; break;

    case 0x19: af = GX2_ATTRIB_FORMAT_UNORM_8_8_8_8; mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x1A: af = GX2_ATTRIB_FORMAT_SNORM_8_8_8_8; mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x1B: af = GX2_ATTRIB_FORMAT_UINT_8_8_8_8;  mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x1C: af = GX2_ATTRIB_FORMAT_SINT_8_8_8_8;  mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x1D: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16_16_16_FLOAT); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x1E: af = (GX2AttribFormat)(GX2_ATTRIB_TYPE_16_16_16_16); mask = GX2_SEL_MASK(0, 1, 2, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x1F: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_TYPE_16_16_16_16); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x20: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_16_16_16_16); mask = GX2_SEL_MASK(0, 1, 2, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x21: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_16_16_16_16); mask = GX2_SEL_MASK(0, 1, 2, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;

    case 0x22: af = GX2_ATTRIB_FORMAT_FLOAT_32_32_32; mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x23: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32_32_32); mask = GX2_SEL_MASK(0, 1, 2, 5); swap = GX2_ENDIAN_SWAP_8_IN_32; break;
    case 0x24: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32_32_32); mask = GX2_SEL_MASK(0, 1, 2, 5); swap = GX2_ENDIAN_SWAP_8_IN_32; break;

    case 0x25: af = GX2_ATTRIB_FORMAT_UNORM_8_8_8_8; break;
    case 0x26: af = GX2_ATTRIB_FORMAT_SNORM_8_8_8_8; break;
    case 0x27: af = GX2_ATTRIB_FORMAT_UINT_8_8_8_8;  break;
    case 0x28: af = GX2_ATTRIB_FORMAT_SINT_8_8_8_8;  break;
    case 0x29: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16_16_16_FLOAT); break;
    case 0x2A: af = (GX2AttribFormat)(GX2_ATTRIB_TYPE_16_16_16_16); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x2B: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_TYPE_16_16_16_16); break;
    case 0x2C: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_16_16_16_16); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x2D: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_16_16_16_16); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x2E: af = GX2_ATTRIB_FORMAT_FLOAT_32_32_32_32; break;
    case 0x2F: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32_32_32_32); swap = GX2_ENDIAN_SWAP_8_IN_32; break;
    case 0x30: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_32_32_32_32); swap = GX2_ENDIAN_SWAP_8_IN_32; break;

    case 0x3D: af = (GX2AttribFormat)(GX2_ATTRIB_TYPE_10_10_10_2); break;
    case 0x3E: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_10_10_10_2); break;
    case 0x3F: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_10_11_11_FLOAT); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x69: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_TYPE_10_10_10_2); swap = GX2_ENDIAN_SWAP_8_IN_32; break;
    case 0x6A: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_INTEGER | GX2_ATTRIB_TYPE_10_10_10_2); break;
    case 0x6B: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_10_10_10_2); break;
    case 0x6C: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_10_10_10_2); break;

    // Integer-to-float scaled vertex formats
    case 0x51: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_8_8); mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x52: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_8); mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x53: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 4, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x54: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 4, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x55: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_32); mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x56: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_32); mask = GX2_SEL_MASK(0, 4, 4, 5); break;
    case 0x57: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_8_8); mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x58: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_8_8); mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x59: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 1, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x5A: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16); mask = GX2_SEL_MASK(0, 1, 4, 5); swap = GX2_ENDIAN_SWAP_8_IN_16; break;
    case 0x5B: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_32_32); mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x5C: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_32_32); mask = GX2_SEL_MASK(0, 1, 4, 5); break;
    case 0x5D: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_8_8_8_8); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x5E: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_8_8_8_8); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x5F: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16_16_16); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x60: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16_16_16); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x61: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_32_32_32); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x62: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_32_32_32); mask = GX2_SEL_MASK(0, 1, 2, 5); break;
    case 0x63: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_8_8_8_8); break;
    case 0x64: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_8_8_8_8); break;
    case 0x65: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16_16_16); break;
    case 0x66: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_16_16_16_16); break;
    case 0x67: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_32_32_32_32); break;
    case 0x68: af = (GX2AttribFormat)(GX2_ATTRIB_FLAG_SIGNED | GX2_ATTRIB_FLAG_SCALED | GX2_ATTRIB_TYPE_32_32_32_32); break;
    default: break;
    }

    // Real Wii U Latte R700 hardware honors SQ_VTX_WORD2.ENDIAN_SWAP = 0 (GX2_ENDIAN_SWAP_NONE)
    // across all vertex attribute formats, reading Switch Little-Endian vertex streams zero-copy
    // directly into the Little-Endian R700 format unpacker (0 CPU byte-swap, 0 VBO cache MEM2).
    // Cemu 2.6 ignores ENDIAN_SWAP_NONE on the 8_IN_16/8_IN_32 formats above, so preserve the
    // swapped staging path whenever !g_gx2_is_real_wiiu.
    if (g_gx2_is_real_wiiu) {
        swap = GX2_ENDIAN_SWAP_NONE;
    }

    if (out_swap) *out_swap = swap;
    if (out_mask) *out_mask = mask;
    return af;
}

uint32_t gx2_attrib_byte_size(uint32_t f) {
    switch (f) {
    case 0x00:
        return 0u;
    case 0x01: case 0x02: case 0x03: case 0x04: // R8*
    case 0x51: case 0x52:                       // R8_USCALED/SSCALED
        return 1u;
    case 0x05: case 0x06: case 0x07: case 0x08: case 0x09: // R16*
    case 0x0D: case 0x0E: case 0x0F: case 0x10:            // RG8*
    case 0x53: case 0x54:                                  // R16_USCALED/SSCALED
    case 0x57: case 0x58:                                  // RG8_USCALED/SSCALED
        return 2u;
    case 0x19: case 0x1A: case 0x1B: case 0x1C: // RGB8*
    case 0x5D: case 0x5E:                       // RGB8_USCALED/SSCALED
        return 3u;
    case 0x0A: case 0x0B: case 0x0C:                       // R32*
    case 0x11: case 0x12: case 0x13: case 0x14: case 0x15: // RG16*
    case 0x25: case 0x26: case 0x27: case 0x28:            // RGBA8*
    case 0x3D: case 0x3E: case 0x3F: case 0x40:            // RGB10A2/R11G11B10F/RGB9E5
    case 0x55: case 0x56:                                  // R32_USCALED/SSCALED
    case 0x59: case 0x5A:                                  // RG16_USCALED/SSCALED
    case 0x63: case 0x64:                                  // RGBA8_USCALED/SSCALED
    case 0x69: case 0x6A: case 0x6B: case 0x6C:            // RGB10A2_SNORM/SINT/SCALED
    case 0x6D: case 0x6E: case 0x6F: case 0x70:            // RGBX8*
    case 0x98: case 0x99: case 0x9A: case 0x9B:            // BGRX8/BGRA8*
        return 4u;
    case 0x1D: case 0x1E: case 0x1F: case 0x20: case 0x21: // RGB16*
    case 0x5F: case 0x60:                                  // RGB16_USCALED/SSCALED
        return 6u;
    case 0x16: case 0x17: case 0x18:                       // RG32*
    case 0x29: case 0x2A: case 0x2B: case 0x2C: case 0x2D: // RGBA16*
    case 0x5B: case 0x5C:                                  // RG32_USCALED/SSCALED
    case 0x65: case 0x66:                                  // RGBA16_USCALED/SSCALED
    case 0x71: case 0x72: case 0x73: case 0x74: case 0x75: // RGBX16*
        return 8u;
    case 0x22: case 0x23: case 0x24: // RGB32*
    case 0x61: case 0x62:            // RGB32_USCALED/SSCALED
        return 12u;
    case 0x2E: case 0x2F: case 0x30: // RGBA32*
    case 0x67: case 0x68:            // RGBA32_USCALED/SSCALED
    case 0x76: case 0x77: case 0x78: // RGBX32*
        return 16u;
    default:
        return nvn_format_info(f)->bpb;
    }
}

// ================================================================== Deferred upload queue (outside active render pass!)
typedef struct PendingCopy {
    GX2Surface  src_surf;
    void       *staging_ptr;            // non-NULL if owned temporary linear staging buffer
    uint32_t    staging_size;
    bool        staging_from_ring;      // true => slice inside s_staging_base; false => wiiu_mem2_alloc fallback
    uint32_t    staging_ring_end;       // ring head offset immediately after this slice (FIFO retirement)
    uint32_t    staging_ring_prev_head; // ring head offset before this slice (for render-pass drop rollback)
    bool        skipped;                // scrubbed by scrub_pending_for_backend; retires staging_ring_end in FIFO order
    GX2Surface *dst_surf;
    uint32_t    src_mip;
    uint32_t    src_slice;
    uint32_t    dst_mip;
    uint32_t    dst_slice;
    bool        has_rect;
    GX2Rect     src_rect;
    GX2Point    dst_point;
    Gx2TexBackend *mark_ready;
} PendingCopy;

#define MAX_PENDING_COPIES 512u
static PendingCopy s_pending[MAX_PENDING_COPIES];
volatile uint32_t  g_gx2_pending_uploads = 0u;
volatile uint32_t  g_gx2_upload_flush_gen = 0u;
#define s_pending_count g_gx2_pending_uploads

// Dedicated MEM2 linear upload staging ring buffer: keeps temporary GX2_TILE_MODE_LINEAR_ALIGNED
// upload staging memory strictly isolated from tiled 2D_TILED_THIN1 texture allocations so physical
// addresses never alias across tile modes in Cemu 2.6's texture cache (and eliminates dlmalloc churn).
typedef struct StagingRetire {
    uint32_t end_off;
    OSTime   retire_ts;
} StagingRetire;

#define STAGING_RET_CAP 1024u // power of two
static uint8_t      *s_staging_base         = NULL;
static uint32_t      s_staging_cap          = 0u; // 4 MiB real Wii U / 8 MiB Cemu
static uint32_t      s_staging_head         = 0u; // next write offset in [0, s_staging_cap]
static uint32_t      s_staging_tail         = 0u; // oldest in-use offset in [0, s_staging_cap]
static uint32_t      s_staging_pending_live = 0u; // ring allocs queued in s_pending[] not yet pushed to s_staging_ret
static StagingRetire s_staging_ret[STAGING_RET_CAP];
static uint32_t      s_staging_ret_head     = 0u;
static uint32_t      s_staging_ret_tail     = 0u;
static uint32_t      s_staging_ret_count    = 0u;
static uint64_t      s_staging_frame_id     = ~0ull;
static uint32_t      s_staging_frame_bytes  = 0u;

static GX2Sampler  s_default_samplers[2];
static GX2Sampler  s_sampler_3d_linear;
static bool        s_default_samplers_init = false;
static GX2Texture  s_fb_tex[GX2_FB_COUNT];
static void       *s_fb_tex_slab           = NULL;
static bool        s_fb_tex_init           = false;
static bool        s_fb_tex_strict_dev     = false;

// Atomic texture mutation epoch bumped whenever any existing texture has dirty_upload set
// or surf_gen bumped (enables L1d-only cross-shader handle dedup in gx2_replay.c).
volatile uint32_t g_gx2_tex_mut_gen = 1u;

static uint32_t s_next_surf_gen = 1u;
static inline uint32_t next_surf_gen(void) {
    uint32_t g = ++s_next_surf_gen;
    if (!g) g = ++s_next_surf_gen;
    __atomic_add_fetch(&g_gx2_tex_mut_gen, 1u, __ATOMIC_RELEASE);
    return g;
}

// Live count of Gx2TexBackend objects currently carrying DRS scale (< 0.999f)
uint32_t g_gx2_drs_rt_live_count = 0u;

static inline bool drs_is_scaled(float dx, float dy) {
    return (dx < 0.999f || dy < 0.999f);
}

void gx2_tex_set_drs(Gx2TexBackend *b, float dx, float dy) {
    if (!b) return;
    bool changed = (b->drs_x != dx || b->drs_y != dy);
    bool was = drs_is_scaled(b->drs_x, b->drs_y);
    bool now = drs_is_scaled(dx, dy);
    b->drs_x = dx;
    b->drs_y = dy;
    if (changed) {
        b->surf_gen = next_surf_gen();
    }
    if (!was && now) {
        g_gx2_drs_rt_live_count++;
    } else if (was && !now) {
        if (g_gx2_drs_rt_live_count > 0u) g_gx2_drs_rt_live_count--;
    }
}

// Exponential OOM retry backoff keyed by NvnTexture* (prevents a failed RT or TEX from
// retrying every frame and causing thrashing under retail MEM2 pressure).
// Secondary RT: 15 -> 30 -> 60 -> 120 frames (reset on scene sweep or >= 2 MiB free recovery).
// Depth / Tier-1 RT: minimum 4 frames (4 -> 8 -> 16).
// Non-RT TEX: 30 -> 60 -> 120 frames.
#define OOM_BACKOFF_CAP 64u
typedef struct OomBackoffEntry {
    const NvnTexture *tex;
    uint64_t          retry_frame;
    uint8_t           streak;
    bool              is_rt;
    bool              low_free_at_oom;
} OomBackoffEntry;
static OomBackoffEntry s_oom_backoff[OOM_BACKOFF_CAP];
static uint32_t        s_oom_backoff_count = 0u;

static void oom_backoff_clear_all(void) {
    memset(s_oom_backoff, 0, sizeof s_oom_backoff);
    s_oom_backoff_count = 0u;
}

static bool oom_backoff_active(const NvnTexture *t, uint64_t cur_frame) {
    if (__builtin_expect(s_oom_backoff_count == 0u || !t, 1)) return false;
    for (uint32_t i = 0u; i < OOM_BACKOFF_CAP; i++) {
        if (s_oom_backoff[i].tex == t) {
            if (cur_frame < s_oom_backoff[i].retry_frame) {
                if (s_oom_backoff[i].low_free_at_oom) {
                    size_t avail = s_oom_backoff[i].is_rt
                                 ? (wiiu_mem2_rt_total_bytes() > 0u
                                        ? wiiu_mem2_rt_free_bytes()
                                        : wiiu_mem2_free_bytes())
                                 : wiiu_mem2_free_bytes();
                    if (avail >= (2u << 20)) {
                        memset(&s_oom_backoff[i], 0, sizeof s_oom_backoff[i]);
                        if (s_oom_backoff_count > 0u) s_oom_backoff_count--;
                        return false;
                    }
                }
                return true;
            }
            // Retry window reached: keep entry/streak alive so repeated OOMs escalate
            // exponentially; successful alloc or destroy calls oom_backoff_forget(t).
            return false;
        }
    }
    return false;
}

static void oom_backoff_record_fail(const NvnTexture *t, bool is_rt, bool is_primary_or_depth) {
    if (!t) return;
    int slot   = -1;
    int empty  = -1;
    int oldest = 0;
    for (uint32_t i = 0u; i < OOM_BACKOFF_CAP; i++) {
        if (s_oom_backoff[i].tex == t) {
            slot = (int)i;
            break;
        }
        if (s_oom_backoff[i].tex == NULL && empty < 0) empty = (int)i;
        if (s_oom_backoff[i].retry_frame < s_oom_backoff[oldest].retry_frame) oldest = (int)i;
    }
    uint8_t streak = 0u;
    if (slot >= 0) {
        if (s_oom_backoff[slot].streak < 3u) s_oom_backoff[slot].streak++;
        streak = s_oom_backoff[slot].streak;
    } else {
        slot = (empty >= 0) ? empty : oldest;
        if (s_oom_backoff[slot].tex == NULL) s_oom_backoff_count++;
        s_oom_backoff[slot].tex    = t;
        s_oom_backoff[slot].streak = 0u;
        streak = 0u;
    }

    uint64_t delay;
    if (is_primary_or_depth) {
        static const uint64_t k_pri[4] = { 4ull, 8ull, 16ull, 16ull };
        delay = k_pri[streak & 3u];
    } else if (is_rt) {
        static const uint64_t k_sec_rt[4] = { 15ull, 30ull, 60ull, 120ull };
        delay = k_sec_rt[streak & 3u];
    } else {
        static const uint64_t k_tex[4] = { 30ull, 60ull, 120ull, 120ull };
        delay = k_tex[streak & 3u];
    }
    size_t avail = is_rt
                 ? (wiiu_mem2_rt_total_bytes() > 0u ? wiiu_mem2_rt_free_bytes() : wiiu_mem2_free_bytes())
                 : wiiu_mem2_free_bytes();
    s_oom_backoff[slot].retry_frame     = g_gx2.frame_count + delay;
    s_oom_backoff[slot].is_rt           = is_rt;
    s_oom_backoff[slot].low_free_at_oom = (avail < (2u << 20));
}

static void oom_backoff_forget(const NvnTexture *t) {
    if (__builtin_expect(s_oom_backoff_count == 0u || !t, 1)) return;
    for (uint32_t i = 0u; i < OOM_BACKOFF_CAP; i++) {
        if (s_oom_backoff[i].tex == t) {
            memset(&s_oom_backoff[i], 0, sizeof s_oom_backoff[i]);
            if (s_oom_backoff_count > 0u) s_oom_backoff_count--;
            return;
        }
    }
}

static void oom_backoff_prune_stale(uint64_t cur_frame) {
    if (__builtin_expect(s_oom_backoff_count == 0u, 1)) return;
    for (uint32_t i = 0u; i < OOM_BACKOFF_CAP; i++) {
        if (s_oom_backoff[i].tex != NULL &&
            cur_frame >= s_oom_backoff[i].retry_frame + 240ull) {
            memset(&s_oom_backoff[i], 0, sizeof s_oom_backoff[i]);
            if (s_oom_backoff_count > 0u) s_oom_backoff_count--;
        }
    }
}

// Track textures whose gx2_tex_queue_upload() failed (e.g. mid-pass staging OOM) so they
// are retried cleanly outside render passes (in_pass=0) without per-draw spam in the same frame.
#define RETRY_UPLOAD_CAP 16u
typedef struct RetryUploadEntry {
    NvnTexture    *tex;
    Gx2TexBackend *be;
    uint64_t       last_try_frame;
    bool           failed_in_pass;
} RetryUploadEntry;
static RetryUploadEntry s_retry_upload_tex[RETRY_UPLOAD_CAP];
static uint32_t         s_retry_upload_count = 0u;

static void retry_upload_clear_all(void) {
    memset(s_retry_upload_tex, 0, sizeof s_retry_upload_tex);
    s_retry_upload_count = 0u;
}

static void retry_upload_record(NvnTexture *t, Gx2TexBackend *b) {
    if (!t || !b) return;
    int slot   = -1;
    int empty  = -1;
    int oldest = 0;
    for (uint32_t i = 0u; i < RETRY_UPLOAD_CAP; i++) {
        if (s_retry_upload_tex[i].tex == t) {
            slot = (int)i;
            break;
        }
        if (s_retry_upload_tex[i].tex == NULL && empty < 0) empty = (int)i;
        if (s_retry_upload_tex[i].last_try_frame < s_retry_upload_tex[oldest].last_try_frame) {
            oldest = (int)i;
        }
    }
    if (slot < 0) {
        slot = (empty >= 0) ? empty : oldest;
        if (s_retry_upload_tex[slot].tex == NULL) s_retry_upload_count++;
    }
    s_retry_upload_tex[slot].tex            = t;
    s_retry_upload_tex[slot].be             = b;
    s_retry_upload_tex[slot].last_try_frame = g_gx2.frame_count;
    s_retry_upload_tex[slot].failed_in_pass = g_gx2.in_render_pass;
}

static void retry_upload_forget_tex(const NvnTexture *t) {
    if (__builtin_expect(s_retry_upload_count == 0u || !t, 1)) return;
    for (uint32_t i = 0u; i < RETRY_UPLOAD_CAP; i++) {
        if (s_retry_upload_tex[i].tex == t) {
            memset(&s_retry_upload_tex[i], 0, sizeof s_retry_upload_tex[i]);
            if (s_retry_upload_count > 0u) s_retry_upload_count--;
            return;
        }
    }
}

static void retry_upload_forget_backend(const Gx2TexBackend *b) {
    if (__builtin_expect(s_retry_upload_count == 0u || !b, 1)) return;
    for (uint32_t i = 0u; i < RETRY_UPLOAD_CAP; i++) {
        if (s_retry_upload_tex[i].be == b) {
            memset(&s_retry_upload_tex[i], 0, sizeof s_retry_upload_tex[i]);
            if (s_retry_upload_count > 0u) s_retry_upload_count--;
        }
    }
}

static bool retry_upload_should_skip(const NvnTexture *t, uint64_t cur_frame, bool in_render_pass) {
    if (__builtin_expect(s_retry_upload_count == 0u || !t, 1)) return false;
    for (uint32_t i = 0u; i < RETRY_UPLOAD_CAP; i++) {
        if (s_retry_upload_tex[i].tex == t) {
            if (s_retry_upload_tex[i].last_try_frame != cur_frame) return false;
            if (in_render_pass) return true;
            return !s_retry_upload_tex[i].failed_in_pass;
        }
    }
    return false;
}

// Active texture tracking for backend_pool_written() dirty invalidation (mutex-protected + range fast-skip)
#define MAX_TRACKED_TEX 8192u
static NvnTexture *s_tracked_tex[MAX_TRACKED_TEX];
static uint32_t    s_tracked_tex_count       = 0u;
static WiiuMutex  *s_tracked_lock            = NULL;
static uint64_t    s_tracked_min_ga          = ~0ull;
static uint64_t    s_tracked_max_ga          = 0ull;
static volatile size_t s_tracked_nonrt_mem2_bytes = 0u;
static volatile size_t s_tracked_nonrt_fg_bytes   = 0u;
static uint64_t    s_tex_trim_noevict_until     = 0ull;
static uint64_t    s_tex_trim_low_contig_until  = 0ull;
static uint64_t    s_last_mem1_idle_sweep_frame    = 0ull;
static uint64_t    s_last_mem2_rt_idle_sweep_frame = 0ull;
static uint64_t    s_last_mem1_check_frame      = ~0ull;
static size_t      s_prev_mem1_free_bytes       = 0u;
static uint32_t    s_mem1_2d_streak             = 0u;
static bool        s_mem1_had_3d_scene          = false;
static bool        s_in_fg_mem1_release         = false;

// 256-slot open-addressed color-RT alias hash table keyed by t->addr (protected by s_tracked_lock).
// Replaces the O(N) s_tracked_tex linear scan on every new non-RT NvnTexture with O(1) probe;
// uses backward-shift deletion (zero tombstones) and falls back to linear scan only if >200 live color RTs.
#define COLOR_RT_HASH_CAP      256u
#define COLOR_RT_HASH_MASK     (COLOR_RT_HASH_CAP - 1u)
#define COLOR_RT_HASH_MAX_LOAD 200u
static NvnTexture *s_color_rt_hash[COLOR_RT_HASH_CAP];
static uint32_t    s_color_rt_hash_count    = 0u;
static uint32_t    s_color_rt_hash_overflow = 0u;

static inline uint32_t color_rt_hash_slot(uint64_t addr) {
    uint64_t x = addr >> 8;
    x ^= (x >> 16);
    x *= 0x9e3779b1u;
    return (uint32_t)((x ^ (x >> 12)) & COLOR_RT_HASH_MASK);
}

static inline bool color_rt_hash_eligible(const NvnTexture *t, const Gx2TexBackend *b) {
    return t && b && t->addr != 0ull &&
           b->is_rt && !b->is_depth &&
           ((t->flags & NVN_TEX_HOST_WINDOW) == 0u);
}

static void color_rt_hash_reset(void) {
    memset(s_color_rt_hash, 0, sizeof s_color_rt_hash);
    s_color_rt_hash_count    = 0u;
    s_color_rt_hash_overflow = 0u;
}

static void color_rt_hash_insert(NvnTexture *t) {
    if (!t || t->addr == 0ull) return;
    uint32_t slot = color_rt_hash_slot(t->addr);
    for (uint32_t p = 0u; p < COLOR_RT_HASH_CAP; p++) {
        uint32_t idx = (slot + p) & COLOR_RT_HASH_MASK;
        NvnTexture *cur = s_color_rt_hash[idx];
        if (cur == t) return;
        if (cur == NULL) {
            if (s_color_rt_hash_count >= COLOR_RT_HASH_MAX_LOAD) {
                s_color_rt_hash_overflow++;
                return;
            }
            s_color_rt_hash[idx] = t;
            s_color_rt_hash_count++;
            return;
        }
    }
    s_color_rt_hash_overflow++;
}

static void color_rt_hash_remove(const NvnTexture *t, bool was_eligible) {
    if (!t || t->addr == 0ull) return;
    uint32_t slot = color_rt_hash_slot(t->addr);
    uint32_t hole = COLOR_RT_HASH_CAP;
    for (uint32_t p = 0u; p < COLOR_RT_HASH_CAP; p++) {
        uint32_t idx = (slot + p) & COLOR_RT_HASH_MASK;
        NvnTexture *cur = s_color_rt_hash[idx];
        if (cur == NULL) break;
        if (cur == t) {
            hole = idx;
            break;
        }
    }
    if (hole == COLOR_RT_HASH_CAP) {
        if (was_eligible && s_color_rt_hash_overflow > 0u) s_color_rt_hash_overflow--;
        return;
    }
    if (s_color_rt_hash_count > 0u) s_color_rt_hash_count--;
    // Backward-shift deletion preserves linear-probing chains with zero tombstones.
    uint32_t cur = hole;
    for (uint32_t step = 0u; step < COLOR_RT_HASH_CAP; step++) {
        cur = (cur + 1u) & COLOR_RT_HASH_MASK;
        NvnTexture *cand = s_color_rt_hash[cur];
        if (cand == NULL) {
            s_color_rt_hash[hole] = NULL;
            return;
        }
        uint32_t ideal  = color_rt_hash_slot(cand->addr);
        uint32_t d_hole = (hole - ideal) & COLOR_RT_HASH_MASK;
        uint32_t d_cur  = (cur  - ideal) & COLOR_RT_HASH_MASK;
        if (d_hole < d_cur) {
            s_color_rt_hash[hole] = cand;
            hole = cur;
        }
    }
    s_color_rt_hash[hole] = NULL;
}

// Private FG metadata attached to every heap Gx2TexBackend allocated inside gx2_textures.c
// without altering Gx2TexBackend ABI in gx2_backend.h (C11 6.7.2.1p15 initial-member layout).
typedef struct Gx2TexBackendAlloc {
    Gx2TexBackend base;
    bool          image_fg;
    bool          mip_fg;
    uint32_t      fg_epoch;
    uint64_t      linear_hash;
    bool          linear_hash_valid;
} Gx2TexBackendAlloc;

_Static_assert(offsetof(Gx2TexBackendAlloc, base) == 0, "Gx2TexBackendAlloc.base must be at offset 0");

static inline Gx2TexBackendAlloc *tex_be_alloc(Gx2TexBackend *b) {
    return (Gx2TexBackendAlloc *)b;
}
static inline const Gx2TexBackendAlloc *tex_be_alloc_const(const Gx2TexBackend *b) {
    return (const Gx2TexBackendAlloc *)b;
}
static inline bool tex_be_image_fg(const Gx2TexBackend *b) {
    return b ? tex_be_alloc_const(b)->image_fg : false;
}
static inline bool tex_be_mip_fg(const Gx2TexBackend *b) {
    return b ? tex_be_alloc_const(b)->mip_fg : false;
}
static inline uint32_t tex_be_fg_epoch(const Gx2TexBackend *b) {
    return b ? tex_be_alloc_const(b)->fg_epoch : 0u;
}
static inline bool tex_be_any_fg(const Gx2TexBackend *b) {
    return b && (tex_be_alloc_const(b)->image_fg || tex_be_alloc_const(b)->mip_fg);
}
static inline size_t tex_fg_surface_bytes(const Gx2TexBackend *b) {
    if (!b) return 0u;
    size_t sz = 0u;
    if (tex_be_image_fg(b) && b->tex.surface.image)   sz += b->tex.surface.imageSize;
    if (tex_be_mip_fg(b)   && b->tex.surface.mipmaps) sz += b->tex.surface.mipmapSize;
    return sz;
}

// Zero-stall deferred-free ring (staging buffers + retired non-RT surfaces + evicted RT pool entries)
typedef struct DeferredFreeEntry {
    void    *ptr;
    bool     in_mem1;
    bool     is_fg;
    uint32_t fg_epoch;
    OSTime   retire_ts;
    uint64_t min_frame; // minimum g_gx2.frame_count before freeing (0 = no frame hold)
} DeferredFreeEntry;

#define DEFERRED_FREE_CAP 4096u
static uint32_t           s_deferred_free_count = 0u;
static DeferredFreeEntry *s_deferred_free = NULL;

// 64-slot RT surface recycle pool (eliminates per-frame MEM1/MEM2 alloc + memset + DCFlushRange)
typedef struct RetiredRtSurface {
    bool             used;
    GX2SurfaceDim    dim;
    uint32_t         width;
    uint32_t         height;
    uint32_t         depth;
    uint32_t         mipLevels;
    GX2SurfaceFormat gx2_fmt;
    GX2SurfaceUse    use;
    uint32_t         imageSize;
    uint32_t         mipmapSize;
    uint32_t         hiZSize;
    void            *image;
    void            *mipmaps;
    void            *hiZPtr;
    bool             image_mem1;
    bool             mip_mem1;
    bool             hiz_mem1;
    OSTime           retire_ts;
    uint64_t         retire_frame;
} RetiredRtSurface;

#define RT_RECYCLE_CAP 64u
static RetiredRtSurface *s_rt_recycle = NULL;

// Persistent MEM1 depth surfaces:
//   - slots 0..2: up to 3 simultaneous 384x384/512x512 D16 shadows (StaticDepthShadow lr=0x02aade4c/f0)
//   - slot  3:    1024x576 D32F main scene depth
//   - slots 4..5: up to 2 simultaneous 768x768 D16 dynamic DepthShadow maps (ModelSceneShadow, isolated from 384x384!)
// Transient ActorPreview 1024x576 D32F uses normal MEM1/recycle so its 2304 KiB returns on close!
#define PINNED_DEPTH_SLOTS 6u
static Gx2TexBackend *s_pinned_depth[PINNED_DEPTH_SLOTS]       = { NULL, NULL, NULL, NULL, NULL, NULL };
static NvnTexture    *s_pinned_depth_owner[PINNED_DEPTH_SLOTS] = { NULL, NULL, NULL, NULL, NULL, NULL };
static uint32_t       s_primary_rt_mem1_count                  = 0u;
// Hardware HTILE/HiZ strictly opt-in via /vol/external01/acnh_gfx_hiz.txt ('1' enables HiZ).
// Default OFF on real Wii U: enabling HiZ disables fast-tri depth clears and triggers
// GX2ExpandDepthBuffer() + gx2_replay_invalidate_state_cache() + GX2SetContextState() multiple
// times per frame (+5-8 ms Core 0 rep_ms, +4-6 ms Latte gpu_ms) and exposes HTILE hang risk
// under DRS < 100% and multi-view depth buffers.
static bool           s_hiz_pinned_enabled                     = false;

static inline bool is_pinned_hiz_eligible(const Gx2TexBackend *b) {
    return g_gx2_is_real_wiiu && s_hiz_pinned_enabled &&
           b != NULL && b->is_depth && b->is_pinned_shadow && b->image_mem1 &&
           b->levels <= 1u && b->layers <= 1u && b->depth <= 1u &&
           (b == s_pinned_depth[0] || b == s_pinned_depth[1] || b == s_pinned_depth[3]);
}

static bool gx2_tex_reclaim_mem2_for_alloc_ex(size_t need, size_t align, bool is_rt,
                                              bool is_primary_tier1, bool *io_drained);
static void *gx2_tex_rt_oom_rescue(size_t size, size_t align, bool is_primary_tier1,
                                   bool allow_mem1_fallback, bool *io_drained,
                                   bool *out_in_mem1);
static size_t gx2_tex_evict_idle_mem1_rts_ex_on_owner(OSTime retired, uint32_t min_idle_frames,
                                                      size_t stop_need_contig, size_t stop_need_total,
                                                      size_t align);
static size_t gx2_tex_evict_idle_mem1_rts_on_owner(uint32_t min_idle_frames);
static size_t gx2_tex_sweep_idle_mem2_rts_on_owner(OSTime retired, uint64_t movie_min_idle, uint64_t rt_min_idle);
static inline bool rt_tier2_primary_ready(void);
static void gx2_tex_prepare_for_movie(void);
static void gx2_tex_prepare_for_movie_reap_tail(void);
static void gx2_tex_finish_movie(void);
static inline void tex_flush_lazy_rt_inval(Gx2TexBackend *b);
static uint32_t gx2_tex_evict_fg_lru_on_owner(size_t target_fg_bytes, size_t need_fg_free);
static bool relocate_fg_backend_to_mem2_ex(Gx2TexBackend *b, bool gpu_idle, bool tracked);
static bool relocate_fg_backend_to_mem2(Gx2TexBackend *b, bool gpu_idle);
static void tex_promote_gpu_owned(NvnTexture *t, Gx2TexBackend *b);

static inline bool gx2_tex_is_retail_mem2(void) {
    uint32_t mem2_mb = wiiu_platform_mem2_total_mb();
    return g_gx2_retail_mem_policy || g_gx2_is_real_wiiu || (mem2_mb > 0u && mem2_mb <= 900u);
}

static size_t tex_mem2_max_alloc_bytes(size_t align) {
    if (align < 4u) align = 4u;
    size_t sbrk_tail = 0u, fordblks = 0u, exp_free = 0u;
    wiiu_mem2_free_breakdown(&sbrk_tail, &fordblks, &exp_free);
    size_t best = sbrk_tail;
#ifdef __WIIU__
    MEMHeapHandle mem2 = MEMGetBaseHeapHandle(MEM_BASE_HEAP_MEM2);
    if (mem2 && mem2->tag == MEM_EXPANDED_HEAP_TAG) {
        size_t exp_max = (size_t)MEMGetAllocatableSizeForExpHeapEx(mem2, (int)align);
        if (exp_max > best) best = exp_max;
    }
#else
    (void)align;
#endif
    return best;
}

static inline void *tex_alloc_evictable_mem2(size_t size, size_t align) {
    // Keep large (>= 4 MiB) surfaces out of movie_slab whenever general MEM2 has room
    // (preserving >= 4 MiB sacred general MEM2 headroom for malloc/shaders/audio/save)
    // so an 8 MiB monolith never camps in movie_slab and blocks Opening Movie playback.
    if (size >= (4u << 20)) {
        size_t total_free = wiiu_mem2_free_bytes_uncached();
        size_t movie_free = wiiu_mem2_movie_free_bytes();
        size_t gen_free   = (total_free > movie_free) ? (total_free - movie_free) : 0u;
        if (gen_free >= size + (4u << 20)) {
            void *p = wiiu_mem2_alloc(size, align);
            if (p) return p;
        }
        return wiiu_mem2_movie_alloc(size, align);
    }
    void *p = wiiu_mem2_movie_alloc(size, align);
    if (p) return p;
    // Never let evictable texture bursts drain general MEM2 below 4 MiB (would starve
    // malloc/calloc in nvnTextureInitialize and wiiu_shaders.pak loading!).
    size_t total_free = wiiu_mem2_free_bytes_uncached();
    size_t movie_free = wiiu_mem2_movie_free_bytes();
    size_t gen_free   = (total_free > movie_free) ? (total_free - movie_free) : 0u;
    if (gen_free >= size + (4u << 20)) {
        return wiiu_mem2_alloc(size, align);
    }
    return NULL;
}

static inline void gx2_tex_free_mem_ex(void *ptr, bool in_mem1, bool is_fg, uint32_t fg_epoch) {
    if (!ptr) return;
    if (is_fg) {
        wiiu_fg_free_epoch(ptr, fg_epoch);
    } else if (in_mem1) {
        wiiu_mem1_free(ptr);
    } else if (wiiu_fg_owns(ptr)) {
        wiiu_fg_free_epoch(ptr, wiiu_fg_epoch());
    } else if (wiiu_mem2_rt_owns(ptr)) {
        wiiu_mem2_rt_free(ptr);
    } else {
        wiiu_mem2_free(ptr);
    }
}

static inline void gx2_tex_free_mem(void *ptr, bool in_mem1) {
    gx2_tex_free_mem_ex(ptr, in_mem1, false, 0u);
}

// Dynamic Foreground Bucket non-RT guest-backed texture cache budget (55% of FG, capped at 16 MiB).
static inline size_t gx2_tex_fg_budget_bytes(void) {
    size_t fg_tot = wiiu_fg_total_bytes();
    size_t tex_fg_budget = (fg_tot >= (6u << 20)) ? ((fg_tot * 55u) / 100u) : 0u;
    if (tex_fg_budget > (16u << 20)) tex_fg_budget = (16u << 20);
    return tex_fg_budget;
}

static inline void *tex_fg_raw_alloc(size_t sz, size_t align) {
    if (align < 256u) align = 256u;
    if (sz == 0u) sz = align;
    return (sz >= (256u << 10)) ? wiiu_fg_alloc(sz, align)
                                : wiiu_fg_alloc_tail(sz, align);
}

// Allocate a MEM2 render-target surface from the dedicated coalescing RT MEMExpHeap first;
// on miss, reclaim RT heap entries and retry before spilling to MEM1 tail (< 1536 KiB when
// MEM1 has >= 6 MiB headroom) / movie_slab / general MEM2.
// Never spill < 4 MiB transient (non-Tier-1) RTs into general MEM2 dlmalloc unless
// wiiu_mem2_free_bytes() >= 12 MiB so transient RTs never fragment general MEM2 under pressure.
static void *gx2_tex_rt_alloc_mem2_or_mem1_tail(size_t size, size_t align, bool is_primary_tier1,
                                                bool *already_drained, bool *out_in_mem1) {
    if (out_in_mem1) *out_in_mem1 = false;
    if (align < 256u) align = 256u;
    if (size == 0u)   size  = align;
    bool init_drained = already_drained ? *already_drained : false;
    bool rt_drained   = init_drained;
    bool gen_drained  = init_drained;
    bool rt_heap = (wiiu_mem2_rt_total_bytes() > 0u);
    void *p = NULL;
    if (rt_heap) {
        p = wiiu_mem2_rt_alloc(size, align);
        if (p) return p;
        gx2_tex_reclaim_mem2_for_alloc_ex(size, align, true, is_primary_tier1, &rt_drained);
        p = wiiu_mem2_rt_alloc(size, align);
        if (p) {
            if (already_drained && rt_drained) *already_drained = true;
            return p;
        }
    }
    // Before spilling a < 1536 KiB RT from mem2_rt into movie_slab HEAD, try the idle MEM1
    // eDRAM tail (-align via wiiu_mem1_alloc) whenever Tier-1 primaries are resident,
    // movie_slab is not draining, MEM1 retains >= 6 MiB total headroom, AND the largest
    // contiguous MEM1 block still leaves >= 5120 KiB so Tier-3 < 1536 KiB RTs never slice
    // a contiguous 4608 KiB MEM1 gap (keeps fb=0 & movie_slab clean).
    if (out_in_mem1 && size < (1536u << 10) &&
        rt_tier2_primary_ready() && !wiiu_mem2_movie_is_draining() &&
        wiiu_mem1_free_bytes() >= size + (6u << 20) &&
        wiiu_mem1_max_alloc_bytes(align) >= size + (5120u << 10)) {
        p = wiiu_mem1_alloc(size, align);
        if (p) {
            *out_in_mem1 = true;
            g_gx2.mem1_rt_allocs++;
            if (already_drained && rt_drained) *already_drained = true;
            return p;
        }
    }
    bool large_spill     = (size >= (4u << 20));
    bool allow_gen_spill = (!rt_heap || large_spill || is_primary_tier1 ||
                            wiiu_mem2_free_bytes() >= (8u << 20));
    if (large_spill) {
        p = wiiu_mem2_alloc(size, align);
        if (!p) p = wiiu_mem2_movie_alloc_rt(size, align);
    } else {
        // Always try coalescing movie_slab HEAD (+align, isolated from non-RT TAIL!) before
        // checking the general-dlmalloc 8 MiB guard.
        p = wiiu_mem2_movie_alloc_rt(size, align);
        if (!p && allow_gen_spill) p = wiiu_mem2_alloc(size, align);
    }
    if (p) {
        if (already_drained && rt_drained) *already_drained = true;
        return p;
    }
    if (rt_drained) gen_drained = true;
    gx2_tex_reclaim_mem2_for_alloc_ex(size, align, false, is_primary_tier1, &gen_drained);
    if (rt_heap) p = wiiu_mem2_rt_alloc(size, align);
    if (!p) {
        size_t mem2_free_uncached = wiiu_mem2_free_bytes_uncached();
        bool small_rt_spill = (size <= (512u << 10) &&
                               mem2_free_uncached >= (4u << 20) &&
                               tex_mem2_max_alloc_bytes(align) >= size + (256u << 10));
        allow_gen_spill = (!rt_heap || large_spill || is_primary_tier1 ||
                           small_rt_spill ||
                           (mem2_free_uncached >= (4u << 20) &&
                            mem2_free_uncached >= size + (4u << 20)));
        if (large_spill) {
            p = wiiu_mem2_alloc(size, align);
            if (!p) p = wiiu_mem2_movie_alloc_rt(size, align);
        } else {
            p = wiiu_mem2_movie_alloc_rt(size, align);
            if (!p && allow_gen_spill) p = wiiu_mem2_alloc(size, align);
        }
    }
    if (already_drained && (rt_drained || gen_drained)) *already_drained = true;
    return p;
}

static void *gx2_tex_rt_alloc_mem2_ex(size_t size, size_t align, bool is_primary_tier1, bool *already_drained) {
    return gx2_tex_rt_alloc_mem2_or_mem1_tail(size, align, is_primary_tier1, already_drained, NULL);
}

static void reap_deferred_ring_now(OSTime retired, bool force_min_frame);

// Allocate an RT surface preferring 32 MiB MEM1 eDRAM, falling back to the dedicated MEM2 RT heap.
// Note: wiiu_mem1_alloc() (runtime/core/wiiu_platform.c) enforces 2-zone head/tail segregation on
// g_mem1_exp (MEM_HEAP_FLAG_USE_LOCK): >= 1536 KiB at head (+align), < 1536 KiB at tail (-align).
static void *gx2_tex_rt_alloc_prefer_mem1_ex(size_t size, size_t align, bool is_primary_tier1,
                                             bool *out_in_mem1, bool *already_drained) {
    if (align < 256u) align = 256u;
    if (size == 0u)   size  = align;
    void *p = wiiu_mem1_alloc(size, align);
    if (!p) {
        // Wave Q6: On MEM1 alloc miss, FIRST free all GPU-retired MEM1 entries from s_rt_recycle
        // AND reap retired deferred frees (zero GPU stall, drn=0!) before evicting active idle RTs
        // or falling back to slow DDR3 MEM2!
        OSTime retired = (already_drained && *already_drained) ? (OSTime)INT64_MAX
                       : (g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0);
        bool freed_mem1 = false;
        if (s_rt_recycle) {
            for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
                RetiredRtSurface *r = &s_rt_recycle[i];
                if (!r->used) continue;
                if (!r->image_mem1 && !r->mip_mem1 && !r->hiz_mem1) continue;
                if (r->retire_ts > retired) continue;
                gx2_tex_free_mem(r->image,   r->image_mem1);
                gx2_tex_free_mem(r->mipmaps, r->mip_mem1);
                gx2_tex_free_mem(r->hiZPtr,  r->hiz_mem1);
                r->used    = false;
                freed_mem1 = true;
            }
        }
        uint32_t def_before = s_deferred_free_count;
        reap_deferred_ring_now(retired, false);
        if (freed_mem1 || s_deferred_free_count < def_before) {
            p = wiiu_mem1_alloc(size, align);
        }
        if (!p) {
            // Before falling back to slow DDR3 MEM2, evict GPU-retired idle MEM1 RTs (min_idle=8/30f,
            // escalating to min_idle=1f for primary Tier-1 4608K HDR RTs during Swkbd transitions!)
            // to reclaim dead prior-scene surfaces and coalesce MEM1 holes with zero GPU stall (drn=0!).
            uint32_t min_idle = is_primary_tier1 ? 8u : 30u;
            size_t stop_sz = size;
            if (gx2_tex_evict_idle_mem1_rts_ex_on_owner(retired, min_idle, stop_sz, stop_sz, align) > 0u) {
                p = wiiu_mem1_alloc(size, align);
            }
            if (!p && is_primary_tier1 &&
                gx2_tex_evict_idle_mem1_rts_ex_on_owner(retired, 1u, stop_sz, stop_sz, align) > 0u) {
                p = wiiu_mem1_alloc(size, align);
            }
        }
    }
    if (p) {
        if (out_in_mem1) *out_in_mem1 = true;
        g_gx2.mem1_rt_allocs++;
        return p;
    }
    if (out_in_mem1) *out_in_mem1 = false;
    g_gx2.mem2_rt_fallbacks++;
    if (g_gx2.mem2_rt_fallbacks <= 8u) {
        LOG("[gx2] MEM1 full (free=%zu KiB, max=%zu KiB): RT %zu KiB fell back to MEM2 RT heap\n",
            wiiu_mem1_free_bytes() >> 10, wiiu_mem1_max_alloc_bytes(align) >> 10, size >> 10);
    }
    return gx2_tex_rt_alloc_mem2_ex(size, align, is_primary_tier1, already_drained);
}

static inline bool pinned_depth_slot_range(const NvnTexture *t, uint32_t *out_first, uint32_t *out_count) {
    if (!t || t->target != 1u || t->levels > 1u || t->layout.layers > 1u) return false;
    if (t->format == 0x32u &&
        ((t->width == 384u && t->height == 384u) ||
         (t->width == 512u && t->height == 512u))) {
        if (out_first) *out_first = 0u;
        if (out_count) *out_count = 3u;
        return true;
    }
    if (t->format == 0x32u && t->width == 768u && t->height == 768u) {
        if (out_first) *out_first = 4u;
        if (out_count) *out_count = 2u;
        return true;
    }
    if (t->format == 0x34u && t->width == 1024u && t->height == 576u) {
        if (out_first) *out_first = 3u;
        if (out_count) *out_count = 1u;
        return true;
    }
    return false;
}

static inline bool is_pinned_shadow_candidate(const NvnTexture *t) {
    return pinned_depth_slot_range(t, NULL, NULL);
}

static void reap_deferred_ring_now(OSTime retired, bool force_min_frame) {
    if (!s_deferred_free) return;
    uint64_t cur_frame = g_gx2.frame_count;
    uint32_t dst = 0u;
    for (uint32_t i = 0; i < s_deferred_free_count; i++) {
        if (retired >= s_deferred_free[i].retire_ts &&
            (force_min_frame || cur_frame >= s_deferred_free[i].min_frame)) {
            gx2_tex_free_mem_ex(s_deferred_free[i].ptr, s_deferred_free[i].in_mem1,
                                s_deferred_free[i].is_fg, s_deferred_free[i].fg_epoch);
        } else {
            if (dst != i) s_deferred_free[dst] = s_deferred_free[i];
            dst++;
        }
    }
    s_deferred_free_count = dst;
}

#define MEM1_TIER2_MIN_BYTES     (256u << 10)   // 256 KiB (admits 512x288 R16F 0x0a Half-Res Depth = 288 KiB)
#define MEM1_TIER2_MAX_BYTES     (1536u << 10)  // < 1536 KiB -> MEM1 tail (-align in wiiu_mem1_alloc)
#define MEM1_TIER2_RESERVE_BYTES (2048u << 10)  // 2.0 MiB headroom reserve (recovers +3 MiB MEM1 for Tier-2 RTs; movie_slab HEAD handles 4608K RTs)

typedef enum Mem1RtTier {
    MEM1_RT_NONE  = 0, // MEM2 always (NVN_TEX_HOST_WINDOW swapchain & non-RT)
    MEM1_RT_TIER1 = 1, // MEM1 head (+align) mandatory, drain-reclaimable (1024x576 3D + pinned 512/768 D16 shadow)
    MEM1_RT_TIER2 = 2, // MEM1 tail (-align) half-res 3D/Post-FX/Composite (256..1536 KiB, headroom >= 2.0 MiB)
    MEM1_RT_TIER3 = 3, // Banned from MEM1 during normal alloc; routed to coalescing mem2_rt
} Mem1RtTier;

static inline bool is_primary_tier1_backend(const Gx2TexBackend *b) {
    if (!b || !b->is_rt) return false;
    if (b->layers > 1u || b->depth > 1u || b->levels > 1u) return false;
    uint32_t w = b->width, h = b->height, fmt = b->nvn_fmt;
    if (b->tex.surface.dim == GX2_SURFACE_DIM_TEXTURE_2D && fmt == 0x32u &&
        ((w == 384u && h == 384u) || (w == 512u && h == 512u) || (w == 768u && h == 768u))) {
        return true;
    }
    if (w == 1024u && h == 576u) {
        // Wave Q8: Exclude 8 Bpp RGBA16F/RGB9E5 (0x29/0x40, 4608 KiB) from mandatory Tier-1 HEAD;
        // it is exclusively transient 25-draw ActorPreview UI during Swkbd and fragments HEAD
        // against 2304 KiB primary 3D RTs -> route cleanly to Tier-3 (mem2_rt_gated++, fb=0!).
        if (fmt == 0x3Fu || fmt == 0x3Du || fmt == 0x25u || fmt == 0x11u ||
            fmt == 0x0Au || fmt == 0x05u ||
            fmt == 0x34u || fmt == 0x35u || fmt == 0x36u) {
            return true;
        }
    }
    return false;
}

static Mem1RtTier classify_mem1_rt_tier(const NvnTexture *t, const Gx2TexBackend *b) {
    if (!t || !b || !b->is_rt) return MEM1_RT_NONE;
    if ((t->flags & NVN_TEX_HOST_WINDOW) != 0u) return MEM1_RT_NONE;

    uint32_t w = b->width, h = b->height, fmt = t->format;
    bool single_slice_mip = (b->layers <= 1u && b->depth <= 1u && b->levels <= 1u);

    // Tier 1 (mandatory, drain-reclaimable): exact pinned shadow + single-mip/layer 1024x576 3D RTs
    if (single_slice_mip) {
        if (is_pinned_shadow_candidate(t)) return MEM1_RT_TIER1;
        if (w == 1024u && h == 576u) {
            // Wave Q8: 1024x576 RGBA16F/RGB9E5 (0x29/0x40, 4608 KiB) is transient Swkbd ActorPreview UI
            // only (never Island/Flyover/CharaMake 3D); fall through to MEM1_RT_TIER3 -> mem2_rt_gated++.
            if (fmt == 0x3Fu || fmt == 0x3Du || fmt == 0x25u || fmt == 0x11u ||
                fmt == 0x0Au || fmt == 0x05u ||
                fmt == 0x34u || fmt == 0x35u || fmt == 0x36u) {
                return MEM1_RT_TIER1;
            }
        }
    }

    // Tier 2 (half-res Post-FX/Composite RTs allowed in MEM1 tail when 256 KiB <= size < 1536 KiB
    // and Tier-1 primaries are resident with >= 2.0 MiB headroom):
    if ((w == 512u && h == 288u) ||
        (w == 512u && h == 512u) ||
        (w == 384u && h == 384u)) {
        return MEM1_RT_TIER2;
    }

    // Tier 3 (banned from MEM1; always allocated in coalescing mem2_rt):
    return MEM1_RT_TIER3;
}

static inline bool mem1_has_room(size_t need_contig, size_t need_total, size_t align) {
    return wiiu_mem1_max_alloc_bytes(align) >= need_contig &&
           wiiu_mem1_free_bytes() >= need_total;
}

static bool gx2_tex_reclaim_mem1_for_alloc(size_t need_contig, size_t need_total,
                                           size_t align, bool is_primary, bool *io_drained) {
    if (align < 256u) align = 256u;
    if (need_total < need_contig) need_total = need_contig;
    if (mem1_has_room(need_contig, need_total, align)) return true;

    bool already_drained = (io_drained && *io_drained);
    OSTime retired = already_drained ? (OSTime)INT64_MAX
                   : (g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0);
    reap_deferred_ring_now(retired, already_drained);
    if (mem1_has_room(need_contig, need_total, align)) return true;

    // Evict retired MEM1 entries from s_rt_recycle (oldest retire_frame first)
    // whenever either contiguous block OR total free headroom is insufficient.
    while (s_rt_recycle && !mem1_has_room(need_contig, need_total, align)) {
        int best = -1;
        for (uint32_t i = 0; i < RT_RECYCLE_CAP; i++) {
            const RetiredRtSurface *r = &s_rt_recycle[i];
            if (!r->used) continue;
            if (!r->image_mem1 && !r->mip_mem1 && !r->hiz_mem1) continue;
            if (r->retire_ts > retired) continue;
            if (best < 0 || r->retire_frame < s_rt_recycle[best].retire_frame) {
                best = (int)i;
            }
        }
        if (best < 0) break;
        RetiredRtSurface *ev = &s_rt_recycle[best];
        gx2_tex_free_mem(ev->image,   ev->image_mem1);
        gx2_tex_free_mem(ev->mipmaps, ev->mip_mem1);
        gx2_tex_free_mem(ev->hiZPtr,  ev->hiz_mem1);
        ev->used = false;
    }
    if (mem1_has_room(need_contig, need_total, align)) return true;

    // Zero-stall eviction of GPU-retired idle MEM1 RTs (8f for Tier-1 burst / 30f for Tier-2)
    // from dead prior scenes BEFORE triggering any GPU drain or MEM2 fallback!
    gx2_tex_evict_idle_mem1_rts_ex_on_owner(retired, is_primary ? 8u : 30u, need_contig, need_total, align);
    if (mem1_has_room(need_contig, need_total, align)) return true;

    // For primary Tier 1 RTs only: if in-flight MEM1 entries exist and we have not
    // already drained during this RT allocation, drain once and flush all MEM1 entries.
    if (is_primary && g_gx2.initialized && !already_drained) {
        bool has_inflight_mem1 = false;
        if (s_deferred_free) {
            for (uint32_t i = 0; i < s_deferred_free_count; i++) {
                if (s_deferred_free[i].in_mem1) { has_inflight_mem1 = true; break; }
            }
        }
        if (!has_inflight_mem1 && s_rt_recycle) {
            for (uint32_t i = 0; i < RT_RECYCLE_CAP; i++) {
                if (s_rt_recycle[i].used &&
                    (s_rt_recycle[i].image_mem1 || s_rt_recycle[i].mip_mem1 || s_rt_recycle[i].hiz_mem1)) {
                    has_inflight_mem1 = true;
                    break;
                }
            }
        }
        if (has_inflight_mem1) {
            bool drained = gx2_drain_completed();
            if (drained && io_drained) *io_drained = true;
            retired = drained ? (OSTime)INT64_MAX : GX2GetRetiredTimeStamp();
            reap_deferred_ring_now(retired, drained);
            if (s_rt_recycle) {
                for (uint32_t i = 0; i < RT_RECYCLE_CAP; i++) {
                    RetiredRtSurface *ev = &s_rt_recycle[i];
                    if (!ev->used) continue;
                    if (!ev->image_mem1 && !ev->mip_mem1 && !ev->hiz_mem1) continue;
                    if (retired >= ev->retire_ts) {
                        gx2_tex_free_mem(ev->image,   ev->image_mem1);
                        gx2_tex_free_mem(ev->mipmaps, ev->mip_mem1);
                        gx2_tex_free_mem(ev->hiZPtr,  ev->hiz_mem1);
                        ev->used = false;
                    }
                }
            }
            if (!mem1_has_room(need_contig, need_total, align)) {
                gx2_tex_evict_idle_mem1_rts_ex_on_owner(retired, is_primary ? 8u : 30u, need_contig, need_total, align);
            }
        }
    }
    return mem1_has_room(need_contig, need_total, align);
}

static inline bool rt_tier2_primary_ready(void) {
    return (s_pinned_depth[3] != NULL && s_primary_rt_mem1_count >= 2u) ||
           (s_primary_rt_mem1_count >= 4u);
}

static bool rt_tier_allow_mem1(Mem1RtTier tier, uint32_t image_size, uint32_t align, bool *io_drained) {
    if (tier == MEM1_RT_NONE) {
        return false;
    }
    if (tier == MEM1_RT_TIER1) {
        if (image_size < (256u << 10)) return false;
        gx2_tex_reclaim_mem1_for_alloc(image_size, image_size, align, true, io_drained);
        return true;
    }
    if (tier == MEM1_RT_TIER2) {
        // Allow Tier-2 half-res RTs (512x288, 512x512, 384x384; 256 KiB <= size < 1536 KiB -> MEM1 tail -align)
        // once Tier-1 primaries are resident and MEM1 retains >= 2.0 MiB headroom for Tier-1 bursts!
        if (!rt_tier2_primary_ready() || image_size < MEM1_TIER2_MIN_BYTES || image_size >= MEM1_TIER2_MAX_BYTES) {
            return false;
        }
        size_t need_t2 = (size_t)image_size + MEM1_TIER2_RESERVE_BYTES;
        return gx2_tex_reclaim_mem1_for_alloc(image_size, need_t2, align, false, io_drained);
    }
    // Tier 3 (heterogeneous UI/portrait/mip RTs) stays strictly in coalescing mem2_rt to prevent
    // MEM1 tail fragmentation from spilling 4.5 MiB Tier-1 1024x576 HDR RTs out of eDRAM!
    return false;
}

static inline bool ptr_in_guest_arena(const void *p) {
    if (!p || !g_guest_arena || !g_guest_arena_size) return false;
    uintptr_t u  = (uintptr_t)p;
    uintptr_t lo = (uintptr_t)g_guest_arena;
    uintptr_t hi = lo + (uintptr_t)g_guest_arena_size;
    return u >= lo && u < hi;
}

static inline size_t tex_nonrt_mem2_size(const Gx2TexBackend *b) {
    if (!b || b->is_rt || b->gpu_owned) return 0u;
    size_t sz = 0u;
    if (!b->image_mem1 && !tex_be_image_fg(b) && b->tex.surface.image && !ptr_in_guest_arena(b->tex.surface.image)) {
        sz += b->tex.surface.imageSize;
    }
    if (!b->mip_mem1 && !tex_be_mip_fg(b) && b->tex.surface.mipmaps) {
        sz += b->tex.surface.mipmapSize;
    }
    return sz;
}

// Promote a texture backend to gpu_owned=true, persistently mark t->was_gpu_owned (and
// t->was_rt when genuine RT), keep s_tracked_nonrt_mem2_bytes drift-free, and relocate
// out of Foreground Bucket if still FG-backed. Must NOT be called while holding s_tracked_lock.
static void tex_promote_gpu_owned(NvnTexture *t, Gx2TexBackend *b) {
    if (!b) return;
    if (t) {
        t->was_gpu_owned = true;
        if (b->is_rt) t->was_rt = true;
    }
    if (!b->gpu_owned) {
        size_t sub_sz = tex_nonrt_mem2_size(b);
        b->gpu_owned = true;
        if (sub_sz > 0u && (!t || t->tracked)) {
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            s_tracked_nonrt_mem2_bytes = (s_tracked_nonrt_mem2_bytes > sub_sz)
                ? (s_tracked_nonrt_mem2_bytes - sub_sz) : 0u;
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        }
    }
    if (tex_be_any_fg(b)) {
        relocate_fg_backend_to_mem2_ex(b, false, (!t || t->tracked));
    }
}

static uint32_t gx2_fmt_8bit_noswap_bpb(GX2SurfaceFormat fmt) {
    switch (fmt) {
    case GX2_SURFACE_FORMAT_UNORM_R8:
    case GX2_SURFACE_FORMAT_SNORM_R8:
    case GX2_SURFACE_FORMAT_UINT_R8:
    case GX2_SURFACE_FORMAT_SINT_R8:
        return 1u;
    case GX2_SURFACE_FORMAT_UNORM_R8_G8:
    case GX2_SURFACE_FORMAT_SNORM_R8_G8:
    case GX2_SURFACE_FORMAT_UINT_R8_G8:
    case GX2_SURFACE_FORMAT_SINT_R8_G8:
        return 2u;
    case GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_SNORM_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_UINT_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_SINT_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8:
        return 4u;
    default:
        return 0u;
    }
}

// Full-content hash table for CPU-writable linear textures (font atlases)
typedef struct LinearHashEntry {
    Gx2TexBackend *key;
    NvnTexture    *tex;
    uint64_t       hash;
    uint64_t       font_inval_frame;
    uint8_t        font_inval_tail;
} LinearHashEntry;

#define LINEAR_HASH_CAP  512u
#define LINEAR_HASH_MASK (LINEAR_HASH_CAP - 1u)
static LinearHashEntry s_linear_hashes[LINEAR_HASH_CAP];
static uint32_t        s_linear_hash_live = 0u;

#define FONT_ATLAS_TRACK_MAX 4u
static uintptr_t         s_font_atlas_ptr[FONT_ATLAS_TRACK_MAX];
static uint32_t          s_font_atlas_sz[FONT_ATLAS_TRACK_MAX];
static volatile uint32_t s_font_atlas_track_seq = 0u;

static inline void font_atlas_seq_write_begin(void) {
    uint32_t s = __atomic_load_n(&s_font_atlas_track_seq, __ATOMIC_RELAXED);
    __atomic_store_n(&s_font_atlas_track_seq, s + 1u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
}

static inline void font_atlas_seq_write_end(void) {
    uint32_t s = __atomic_load_n(&s_font_atlas_track_seq, __ATOMIC_RELAXED);
    __atomic_store_n(&s_font_atlas_track_seq, s + 1u, __ATOMIC_RELEASE);
}

// Gate font-atlas detection on power-of-two dimensions so 1280x720 movie Y-planes
// never steal font slots, skip dirty invalidations, or get Cemu nonce-bumped!
static inline bool is_font_atlas_surface(const Gx2TexBackend *b) {
    if (!b || !b->width || !b->height) return false;
    if (b->gx2_fmt != GX2_SURFACE_FORMAT_UNORM_R8 &&
        b->gx2_fmt != GX2_SURFACE_FORMAT_UNORM_R8_G8) {
        return false;
    }
    if (b->tex.surface.imageSize < (512u * 1024u)) return false;
    return ((b->width & (b->width - 1u)) == 0u) && ((b->height & (b->height - 1u)) == 0u);
}

static bool font_atlas_track_register(void *ptr, uint32_t sz) {
    if (!ptr || !sz) return false;
    uintptr_t p = (uintptr_t)ptr;
    int empty = -1;
    for (uint32_t k = 0u; k < FONT_ATLAS_TRACK_MAX; k++) {
        uintptr_t cur_p = __atomic_load_n(&s_font_atlas_ptr[k], __ATOMIC_RELAXED);
        uint32_t  cur_s = __atomic_load_n(&s_font_atlas_sz[k],  __ATOMIC_RELAXED);
        if (cur_p == p) {
            if (cur_s != sz) {
                font_atlas_seq_write_begin();
                __atomic_store_n(&s_font_atlas_sz[k], sz, __ATOMIC_RELAXED);
                font_atlas_seq_write_end();
                return true;
            }
            return false;
        }
        if (cur_s == 0u && empty < 0) empty = (int)k;
    }
    uint32_t slot = (empty >= 0) ? (uint32_t)empty : 0u;
    font_atlas_seq_write_begin();
    __atomic_store_n(&s_font_atlas_sz[slot],  0u, __ATOMIC_RELAXED);
    __atomic_store_n(&s_font_atlas_ptr[slot], p,  __ATOMIC_RELAXED);
    __atomic_store_n(&s_font_atlas_sz[slot],  sz, __ATOMIC_RELAXED);
    font_atlas_seq_write_end();
    return true;
}

static void font_atlas_track_unregister(const void *ptr) {
    if (!ptr) return;
    uintptr_t p = (uintptr_t)ptr;
    for (uint32_t k = 0u; k < FONT_ATLAS_TRACK_MAX; k++) {
        if (__atomic_load_n(&s_font_atlas_ptr[k], __ATOMIC_RELAXED) == p) {
            font_atlas_seq_write_begin();
            __atomic_store_n(&s_font_atlas_sz[k],  0u, __ATOMIC_RELAXED);
            __atomic_store_n(&s_font_atlas_ptr[k], 0u, __ATOMIC_RELAXED);
            font_atlas_seq_write_end();
        }
    }
}

// Cemu 2.6 (!g_gx2_is_real_wiiu) ignores GX2Invalidate(CPU_TEXTURE) as an unconditional
// reload and relies on LatteTexture_CalculateTextureDataHash(), which for textures
// > 1,440,000 px (all ACNH font atlases: 1024x2048, 2048x2048, 2048x4096) samples ONLY
// 8 B / 256 B (isDynamic==0, 96.875% blind) or 37 qwords across 2-8 MiB (isDynamic==1,
// 99.986% blind). Both paths ALWAYS read offset 0..7. Stamping a non-zero 4-bit counter
// (1..15) into the LSBs of bytes [0..3] (top-left y=0, x=0..3 of the bottom-up atlas;
// max 1/255 alpha, pairwise-distinct mod 32 after both 0-bit and 47-bit rol64 folding)
// guarantees an immediate Vulkan reload on every glyph batch with 0 extra MEM2 and
// 0 cost on real Wii U hardware.
static inline void font_atlas_cemu_bump_nonce(Gx2TexBackend *b) {
    if (g_gx2_is_real_wiiu || !b || !b->tex.surface.image || b->tex.surface.imageSize < 4u) {
        return;
    }
    uint8_t n = (uint8_t)((b->cemu_font_nonce + 1u) & 0x0Fu);
    if (n == 0u) n = 1u;
    b->cemu_font_nonce = n;
    volatile uint8_t *p = (volatile uint8_t *)b->tex.surface.image;
    p[0] = (uint8_t)((p[0] & 0xFEu) | ((n >> 0) & 1u));
    p[1] = (uint8_t)((p[1] & 0xFEu) | ((n >> 1) & 1u));
    p[2] = (uint8_t)((p[2] & 0xFEu) | ((n >> 2) & 1u));
    p[3] = (uint8_t)((p[3] & 0xFEu) | ((n >> 3) & 1u));
}

static uint64_t hash_guest_linear_tex(const NvnTexture *t, const Gx2TexBackend *b) {
    const FormatInfo *fi = t->layout.fmt ? t->layout.fmt : nvn_format_info(t->format);
    uint32_t bpb       = (fi && fi->bpb) ? fi->bpb : 4u;
    uint32_t stride    = (!t->packaged_layout && t->stride) ? (uint32_t)t->stride : (b->width * bpb);
    uint32_t row_bytes = b->width * bpb;
    if (row_bytes > stride) row_bytes = stride;
    uint32_t height = b->height ? b->height : 1u;
    uint64_t total  = (uint64_t)stride * (uint64_t)height;
    if (t->addr < GUEST_LO || t->addr >= GUEST_HI) return 1ull;
    uint64_t avail = (uint64_t)g_guest_arena_size - (t->addr - GUEST_LO);
    if (total > avail) {
        total  = avail;
        height = stride ? (uint32_t)(total / stride) : 0u;
    }
    if (total == 0ull || height == 0u || row_bytes == 0u) return 1ull;

    const uint8_t *base = (const uint8_t *)g_cptr(t->addr);
    // Inspect every visible byte. Sparse glyph/texture writes can lie entirely
    // between sampled rows or words, so sampling cannot validate a cache hit.
    uint32_t acc0 = 0x811c9dc5u, acc1 = 0x9e3779b9u;
    uint32_t acc2 = 0x85ebca6bu, acc3 = 0xc2b2ae35u;
    for (uint32_t y = 0u; y < height; y++) {
        const uint8_t *row = base + (size_t)y * stride;
        uint32_t i = 0u;
        for (; i + 16u <= row_bytes; i += 16u) {
            uint32_t v0, v1, v2, v3;
            memcpy(&v0, row + i, 4u);
            memcpy(&v1, row + i + 4u, 4u);
            memcpy(&v2, row + i + 8u, 4u);
            memcpy(&v3, row + i + 12u, 4u);
            acc0 = acc0 * 33u + v0;
            acc1 = (acc1 + v1) ^ (acc1 >> 11);
            acc2 = acc2 * 33u + v2;
            acc3 = (acc3 + v3) ^ (acc3 >> 13);
        }
        for (; i + 4u <= row_bytes; i += 4u) {
            uint32_t v;
            memcpy(&v, row + i, 4u);
            acc0 = acc0 * 33u + v;
        }
        for (; i < row_bytes; i++) acc1 = (acc1 * 16777619u) ^ row[i];
    }
    uint64_t h = ((uint64_t)(acc0 ^ acc2) << 32) | (uint64_t)(acc1 ^ acc3);
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdull;
    h ^= (h >> 33);
    return h ? h : 1ull;
}

static bool linear_hash_check_and_update(NvnTexture *t, Gx2TexBackend *b, uint64_t new_hash, bool insert_only) {
    if (!b) return false;
    // O(1) authoritative per-backend hash (immune to table overflow across 818+ MyDesign slots).
    Gx2TexBackendAlloc *ba = tex_be_alloc(b);
    bool changed = ba->linear_hash_valid && (ba->linear_hash != new_hash);
    ba->linear_hash       = new_hash;
    ba->linear_hash_valid = true;

    // Only R8/RG8 linear textures (font atlases & movie planes) are scanned by
    // gx2_tex_sync_dirty_linear_outside_pass() / linear_hash_arm_font_tail(); keeping
    // RGBA8 linear textures (MyDesign) strictly per-backend avoids table overflow & O(N) scans.
    if (b->gx2_fmt == GX2_SURFACE_FORMAT_UNORM_R8 ||
        b->gx2_fmt == GX2_SURFACE_FORMAT_UNORM_R8_G8) {
        uint32_t slot = (uint32_t)(((uintptr_t)b >> 4) ^ ((uintptr_t)b >> 12)) & LINEAR_HASH_MASK;
        int empty = -1;
        int fallback_evict = -1;
        for (uint32_t p = 0u; p < LINEAR_HASH_CAP; p++) {
            uint32_t idx = (slot + p) & LINEAR_HASH_MASK;
            if (s_linear_hashes[idx].key == b) {
                s_linear_hashes[idx].tex  = t;
                s_linear_hashes[idx].hash = new_hash;
                return insert_only ? false : changed;
            }
            if (s_linear_hashes[idx].key == NULL) {
                if (empty < 0) empty = (int)idx;
            } else if (fallback_evict < 0 && !is_font_atlas_surface(s_linear_hashes[idx].key)) {
                fallback_evict = (int)idx;
            }
        }
        uint32_t ins = (empty >= 0) ? (uint32_t)empty
                     : ((fallback_evict >= 0) ? (uint32_t)fallback_evict : slot);
        if (s_linear_hashes[ins].key == NULL) {
            s_linear_hash_live++;
        }
        s_linear_hashes[ins].key              = b;
        s_linear_hashes[ins].tex              = t;
        s_linear_hashes[ins].hash             = new_hash;
        s_linear_hashes[ins].font_inval_frame = ~0ull;
        s_linear_hashes[ins].font_inval_tail  = 0u;
    }
    return insert_only ? false : changed;
}

static void linear_hash_arm_font_tail(const Gx2TexBackend *b, uint8_t tail, uint64_t frame) {
    if (!b || s_linear_hash_live == 0u) return;
    uint32_t slot = (uint32_t)(((uintptr_t)b >> 4) ^ ((uintptr_t)b >> 12)) & LINEAR_HASH_MASK;
    for (uint32_t p = 0u; p < LINEAR_HASH_CAP; p++) {
        uint32_t idx = (slot + p) & LINEAR_HASH_MASK;
        if (s_linear_hashes[idx].key == b) {
            if (tail > s_linear_hashes[idx].font_inval_tail) {
                s_linear_hashes[idx].font_inval_tail = tail;
            }
            s_linear_hashes[idx].font_inval_frame = frame;
            return;
        }
    }
}

static void linear_hash_forget(const Gx2TexBackend *b) {
    if (!b) return;
    if (b->tex.surface.image) {
        font_atlas_track_unregister(b->tex.surface.image);
    }
    if (s_linear_hash_live == 0u ||
        (b->gx2_fmt != GX2_SURFACE_FORMAT_UNORM_R8 &&
         b->gx2_fmt != GX2_SURFACE_FORMAT_UNORM_R8_G8)) {
        return;
    }
    uint32_t slot = (uint32_t)(((uintptr_t)b >> 4) ^ ((uintptr_t)b >> 12)) & LINEAR_HASH_MASK;
    for (uint32_t p = 0u; p < LINEAR_HASH_CAP; p++) {
        uint32_t idx = (slot + p) & LINEAR_HASH_MASK;
        if (s_linear_hashes[idx].key == b) {
            s_linear_hashes[idx].key              = NULL;
            s_linear_hashes[idx].tex              = NULL;
            s_linear_hashes[idx].hash             = 0ull;
            s_linear_hashes[idx].font_inval_frame = ~0ull;
            s_linear_hashes[idx].font_inval_tail  = 0u;
            if (s_linear_hash_live > 0u) s_linear_hash_live--;
            return;
        }
    }
}

static void defer_free_ptr_fg_ex(void *ptr, bool in_mem1, bool is_fg, uint32_t fg_epoch,
                                 OSTime retire_ts, uint64_t min_frame) {
    if (!ptr || ptr_in_guest_arena(ptr)) return;
    if (!is_fg && !in_mem1 && wiiu_fg_owns(ptr)) {
        is_fg    = true;
        fg_epoch = wiiu_fg_epoch();
    }
    if (!g_gx2.initialized || !s_deferred_free) {
        gx2_tex_free_mem_ex(ptr, in_mem1, is_fg, fg_epoch);
        return;
    }
    OSTime retired = GX2GetRetiredTimeStamp();
    if (retired >= retire_ts && g_gx2.frame_count >= min_frame) {
        gx2_tex_free_mem_ex(ptr, in_mem1, is_fg, fg_epoch);
        return;
    }
    if (s_deferred_free_count >= DEFERRED_FREE_CAP) {
        reap_deferred_ring_now(retired, false);
        if (s_deferred_free_count >= DEFERRED_FREE_CAP) {
            bool     has_eligible = false;
            OSTime   oldest       = 0;
            uint64_t cur_frame    = g_gx2.frame_count;
            for (uint32_t i = 0u; i < s_deferred_free_count; i++) {
                if (cur_frame < s_deferred_free[i].min_frame) continue;
                if (!has_eligible || s_deferred_free[i].retire_ts < oldest) {
                    oldest       = s_deferred_free[i].retire_ts;
                    has_eligible = true;
                }
            }
            if (has_eligible) {
                if (oldest > GX2GetLastSubmittedTimeStamp()) {
                    gx2_replay_flush_staged_cpu_to_gpu();
                    GX2Flush();
                }
                (void)gx2_wait_timestamp_bounded((uint64_t)oldest, GX2_WAIT_TS_DEFAULT_NS,
                                                 GX2_WAIT_SITE_DEFER_FREE_CAP);
                reap_deferred_ring_now(GX2GetRetiredTimeStamp(), false);
            }
        }
    }
    if (s_deferred_free_count < DEFERRED_FREE_CAP) {
        DeferredFreeEntry *e = &s_deferred_free[s_deferred_free_count++];
        e->ptr       = ptr;
        e->in_mem1   = in_mem1;
        e->is_fg     = is_fg;
        e->fg_epoch  = fg_epoch;
        e->retire_ts = retire_ts;
        e->min_frame = min_frame;
    } else {
        if (retire_ts > GX2GetLastSubmittedTimeStamp()) {
            gx2_replay_flush_staged_cpu_to_gpu();
            GX2Flush();
        }
        if (gx2_wait_timestamp_bounded((uint64_t)retire_ts, GX2_WAIT_TS_DEFAULT_NS,
                                       GX2_WAIT_SITE_DEFER_FREE_FULL)) {
            gx2_tex_free_mem_ex(ptr, in_mem1, is_fg, fg_epoch);
        }
    }
}

static void defer_free_ptr_fg(void *ptr, bool in_mem1, bool is_fg, uint32_t fg_epoch, OSTime retire_ts) {
    defer_free_ptr_fg_ex(ptr, in_mem1, is_fg, fg_epoch, retire_ts, 0ull);
}

static void defer_free_ptr_ex(void *ptr, bool in_mem1, OSTime retire_ts, uint64_t min_frame) {
    defer_free_ptr_fg_ex(ptr, in_mem1, false, 0u, retire_ts, min_frame);
}

static void defer_free_ptr(void *ptr, bool in_mem1, OSTime retire_ts) {
    defer_free_ptr_fg_ex(ptr, in_mem1, false, 0u, retire_ts, 0ull);
}

void gx2_defer_free_mem2(void *ptr, OSTime retire_ts) {
    defer_free_ptr(ptr, false, retire_ts);
}

#define RT_RECYCLE_MAX_BYTES  (3584u << 10)
#define RT_RECYCLE_MED_BYTES  (4u << 20)
#define RT_RECYCLE_HIGH_BYTES (6u << 20)

// Dynamic RT recycle ceiling: real Wii U lags 1 frame behind Core 0 (r->retire_ts > retired),
// so keeping BOTH in-flight (N-1) and retired (N-2) copies of ACNH's 2.25 MiB transient 1024x576
// RT + ~1.5 MiB post-FX RTs parked requires 6 MiB when MEM1 & mem2_rt have ample headroom.
// Reclaim paths (gx2_tex_reclaim_mem1/mem2) still evict retired parked RTs immediately on demand!
static inline size_t rt_recycle_budget_bytes(void) {
    size_t m1 = wiiu_mem1_free_bytes();
    size_t rt = wiiu_mem2_rt_free_bytes();
    if (rt >= (6u << 20) && m1 >= (4u << 20)) {
        return RT_RECYCLE_HIGH_BYTES;
    }
    if (rt >= (3u << 20) && m1 >= (2u << 20)) {
        return RT_RECYCLE_MED_BYTES;
    }
    return RT_RECYCLE_MAX_BYTES;
}

static inline size_t rt_recycle_entry_bytes(const RetiredRtSurface *r) {
    if (!r || !r->used) return 0u;
    return (r->image ? (size_t)r->imageSize : 0u) +
           (r->mipmaps ? (size_t)r->mipmapSize : 0u) +
           (r->hiZPtr ? (size_t)r->hiZSize : 0u);
}

static size_t rt_recycle_total_bytes(void) {
    if (!s_rt_recycle) return 0u;
    size_t total = 0u;
    for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
        total += rt_recycle_entry_bytes(&s_rt_recycle[i]);
    }
    return total;
}

static inline size_t rt_recycle_entry_mem1_bytes(const RetiredRtSurface *r) {
    if (!r || !r->used) return 0u;
    return (r->image && r->image_mem1 ? (size_t)r->imageSize : 0u) +
           (r->mipmaps && r->mip_mem1 ? (size_t)r->mipmapSize : 0u) +
           (r->hiZPtr && r->hiz_mem1 ? (size_t)r->hiZSize : 0u);
}

static size_t rt_recycle_mem1_bytes(void) {
    if (!s_rt_recycle) return 0u;
    size_t total = 0u;
    for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
        total += rt_recycle_entry_mem1_bytes(&s_rt_recycle[i]);
    }
    return total;
}

static int rt_recycle_pick_lru_victim_mem1(OSTime retired) {
    int best = -1;
    for (int i = 0; i < (int)RT_RECYCLE_CAP; i++) {
        const RetiredRtSurface *r = &s_rt_recycle[i];
        if (!r->used) continue;
        if (!r->image_mem1 && !r->mip_mem1 && !r->hiz_mem1) continue;
        if (best < 0) { best = i; continue; }
        bool best_ret = (retired >= s_rt_recycle[best].retire_ts);
        bool cur_ret  = (retired >= r->retire_ts);
        if ((cur_ret && !best_ret) ||
            (cur_ret == best_ret && r->retire_frame < s_rt_recycle[best].retire_frame)) {
            best = i;
        }
    }
    return best;
}

static int rt_recycle_pick_lru_victim(OSTime retired) {
    int best = -1;
    for (int i = 0; i < (int)RT_RECYCLE_CAP; i++) {
        if (!s_rt_recycle[i].used) continue;
        if (best < 0) { best = i; continue; }
        bool best_ret = (retired >= s_rt_recycle[best].retire_ts);
        bool cur_ret  = (retired >= s_rt_recycle[i].retire_ts);
        if ((cur_ret && !best_ret) ||
            (cur_ret == best_ret && s_rt_recycle[i].retire_frame < s_rt_recycle[best].retire_frame)) {
            best = i;
        }
    }
    return best;
}

// Caller contract (gx2_destroy_tex_backend_on_owner): lazy CB/DB caches MUST already be flushed
// via tex_flush_lazy_rt_inval(b) before parking so no RT enters s_rt_recycle with dirty CB/DB!
static void rt_recycle_park(const Gx2TexBackend *b, OSTime retire_ts, uint64_t retire_frame) {
    size_t incoming_bytes = (b->tex.surface.image ? (size_t)b->tex.surface.imageSize : 0u) +
                            (b->tex.surface.mipmaps ? (size_t)b->tex.surface.mipmapSize : 0u) +
                            (b->db.hiZPtr ? (size_t)b->db.hiZSize : 0u);
    bool incoming_has_mem1 = (b->image_mem1 || b->mip_mem1 || b->hiz_mem1);
    size_t incoming_mem1_bytes = (b->tex.surface.image && b->image_mem1 ? (size_t)b->tex.surface.imageSize : 0u) +
                                 (b->tex.surface.mipmaps && b->mip_mem1 ? (size_t)b->tex.surface.mipmapSize : 0u) +
                                 (b->db.hiZPtr && b->hiz_mem1 ? (size_t)b->db.hiZSize : 0u);
    size_t budget = rt_recycle_budget_bytes();
    if (!s_rt_recycle || incoming_bytes > budget) {
        defer_free_ptr(b->tex.surface.image,   b->image_mem1, retire_ts);
        defer_free_ptr(b->tex.surface.mipmaps, b->mip_mem1,   retire_ts);
        defer_free_ptr(b->db.hiZPtr,           b->hiz_mem1,   retire_ts);
        return;
    }
    OSTime retired = GX2GetRetiredTimeStamp();
    // Wave Q6: Track and cap parked MEM1 bytes separately from MEM2 so Airport Swkbd
    // never fragments MEM1 eDRAM (keep RT_RECYCLE_MAX_BYTES = 3584 KiB for MEM2 EUI RTs!).
    if (incoming_has_mem1) {
        size_t m1_free = wiiu_mem1_free_bytes();
        size_t m1_max  = wiiu_mem1_max_alloc_bytes(4096u);
        if (m1_max < (6u << 20) ||
            (incoming_bytes > (1536u << 10) && m1_free < (10u << 20))) {
            defer_free_ptr(b->tex.surface.image,   b->image_mem1, retire_ts);
            defer_free_ptr(b->tex.surface.mipmaps, b->mip_mem1,   retire_ts);
            defer_free_ptr(b->db.hiZPtr,           b->hiz_mem1,   retire_ts);
            return;
        }
        if (m1_free < (12u << 20)) {
            if (incoming_mem1_bytes > (1536u << 10)) {
                defer_free_ptr(b->tex.surface.image,   b->image_mem1, retire_ts);
                defer_free_ptr(b->tex.surface.mipmaps, b->mip_mem1,   retire_ts);
                defer_free_ptr(b->db.hiZPtr,           b->hiz_mem1,   retire_ts);
                return;
            }
            size_t parked_m1 = rt_recycle_mem1_bytes();
            while (parked_m1 + incoming_mem1_bytes > (1536u << 10)) {
                int victim = rt_recycle_pick_lru_victim_mem1(retired);
                if (victim < 0) break;
                RetiredRtSurface *ev = &s_rt_recycle[victim];
                size_t ev_m1 = rt_recycle_entry_mem1_bytes(ev);
                defer_free_ptr(ev->image,   ev->image_mem1, ev->retire_ts);
                defer_free_ptr(ev->mipmaps, ev->mip_mem1,   ev->retire_ts);
                defer_free_ptr(ev->hiZPtr,  ev->hiz_mem1,   ev->retire_ts);
                ev->used = false;
                parked_m1 = (parked_m1 > ev_m1) ? (parked_m1 - ev_m1) : 0u;
            }
        }
    }
    // Cap total parked bytes across ALL pools (MEM1, mem2_rt, general MEM2) at <= budget
    // by LRU-evicting oldest retired entries before parking.
    size_t parked = rt_recycle_total_bytes();
    while (parked + incoming_bytes > budget) {
        int victim = rt_recycle_pick_lru_victim(retired);
        if (victim < 0) break;
        RetiredRtSurface *ev = &s_rt_recycle[victim];
        size_t ev_bytes = rt_recycle_entry_bytes(ev);
        defer_free_ptr(ev->image,   ev->image_mem1, ev->retire_ts);
        defer_free_ptr(ev->mipmaps, ev->mip_mem1,   ev->retire_ts);
        defer_free_ptr(ev->hiZPtr,  ev->hiz_mem1,   ev->retire_ts);
        ev->used = false;
        parked = (parked > ev_bytes) ? (parked - ev_bytes) : 0u;
    }
    int slot = -1;
    for (int i = 0; i < (int)RT_RECYCLE_CAP; i++) {
        if (!s_rt_recycle[i].used) { slot = i; break; }
    }
    if (slot < 0) {
        int best = rt_recycle_pick_lru_victim(retired);
        if (best < 0) best = 0;
        RetiredRtSurface *ev = &s_rt_recycle[best];
        defer_free_ptr(ev->image,   ev->image_mem1, ev->retire_ts);
        defer_free_ptr(ev->mipmaps, ev->mip_mem1,   ev->retire_ts);
        defer_free_ptr(ev->hiZPtr,  ev->hiz_mem1,   ev->retire_ts);
        ev->used = false;
        slot = best;
    }
    RetiredRtSurface *r = &s_rt_recycle[slot];
    r->used         = true;
    r->dim          = b->tex.surface.dim;
    r->width        = b->tex.surface.width;
    r->height       = b->tex.surface.height;
    r->depth        = b->tex.surface.depth;
    r->mipLevels    = b->tex.surface.mipLevels;
    r->gx2_fmt      = b->tex.surface.format;
    r->use          = b->tex.surface.use;
    r->imageSize    = b->tex.surface.imageSize;
    r->mipmapSize   = b->tex.surface.mipmapSize;
    r->hiZSize      = b->db.hiZSize;
    r->image        = b->tex.surface.image;
    r->mipmaps      = b->tex.surface.mipmaps;
    r->hiZPtr       = b->db.hiZPtr;
    r->image_mem1   = b->image_mem1;
    r->mip_mem1     = b->mip_mem1;
    r->hiz_mem1     = b->hiz_mem1;
    r->retire_ts    = retire_ts;
    r->retire_frame = retire_frame;
}

static bool rt_recycle_take(const GX2Surface *s, Gx2TexBackend *b, Mem1RtTier tier) {
    if (!s_rt_recycle) return false;
    OSTime retired = GX2GetRetiredTimeStamp();
    bool mem1_banned = (tier == MEM1_RT_NONE || tier == MEM1_RT_TIER3 ||
                        (tier == MEM1_RT_TIER1 && s->imageSize < (256u << 10)) ||
                        (tier == MEM1_RT_TIER2 &&
                         (s->imageSize < MEM1_TIER2_MIN_BYTES || s->imageSize >= MEM1_TIER2_MAX_BYTES)));
    int best_mem1 = -1;
    int best_mem2 = -1;
    for (int i = 0; i < (int)RT_RECYCLE_CAP; i++) {
        const RetiredRtSurface *r = &s_rt_recycle[i];
        if (!r->used) continue;
        // Strictly never recycle a surface still in flight on the GPU!
        if (r->retire_ts > retired) continue;
        if (mem1_banned && (r->image_mem1 || r->mip_mem1 || r->hiz_mem1)) continue;
        if (r->dim != s->dim || r->width != s->width || r->height != s->height ||
            r->depth != s->depth || r->mipLevels != s->mipLevels ||
            r->gx2_fmt != s->format || r->use != s->use ||
            r->imageSize != s->imageSize || r->mipmapSize != s->mipmapSize) {
            continue;
        }
        if (r->mipmapSize > 0u && !r->mipmaps) continue;
        if (r->image_mem1) {
            best_mem1 = i;
            break; // ideal hit: retired + MEM1
        } else if (best_mem2 < 0) {
            best_mem2 = i;
        }
    }
    int best = -1;
    if (best_mem1 >= 0) {
        best = best_mem1;
    } else if (best_mem2 >= 0) {
        static uint64_t s_last_promote_frame = 0ull;
        bool promote_window = (s_last_promote_frame == 0ull ||
                               g_gx2.frame_count >= s_last_promote_frame + 30ull);
        if (tier == MEM1_RT_TIER1 && s->imageSize >= (256u << 10)) {
            // For Tier 1: only walk the MEM1 ExpHeap / try promotion when MEM1 total free
            // can plausibly hold imageSize AND at most once every 30 frames.
            if (promote_window && wiiu_mem1_free_bytes() >= (size_t)s->imageSize) {
                s_last_promote_frame = g_gx2.frame_count ? g_gx2.frame_count : 1ull;
                uint32_t al = s->alignment ? s->alignment : 256u;
                if (al < 256u) al = 256u;
                if (wiiu_mem1_max_alloc_bytes(al) < (size_t)s->imageSize &&
                    !gx2_tex_reclaim_mem1_for_alloc(s->imageSize, s->imageSize, al, false, NULL)) {
                    if (s_rt_recycle[best_mem2].used) {
                        best = best_mem2;
                    }
                }
            } else {
                best = best_mem2;
            }
        } else if (tier == MEM1_RT_TIER2 && rt_tier2_primary_ready() &&
                   s->imageSize >= MEM1_TIER2_MIN_BYTES && s->imageSize < MEM1_TIER2_MAX_BYTES) {
            // Once Tier-1 primary RTs are in MEM1, promote Tier-2 half-res RTs out of stale
            // MEM2 recycle entries at most once every 30 frames when MEM1 has imageSize + 2.0 MiB free.
            size_t need_t2 = (size_t)s->imageSize + MEM1_TIER2_RESERVE_BYTES;
            if (promote_window && wiiu_mem1_free_bytes() >= need_t2) {
                s_last_promote_frame = g_gx2.frame_count ? g_gx2.frame_count : 1ull;
                uint32_t al = s->alignment ? s->alignment : 256u;
                if (al < 256u) al = 256u;
                if (!mem1_has_room(s->imageSize, need_t2, al) &&
                    !gx2_tex_reclaim_mem1_for_alloc(s->imageSize, need_t2, al, false, NULL)) {
                    if (s_rt_recycle[best_mem2].used) {
                        best = best_mem2;
                    }
                }
            } else {
                best = best_mem2;
            }
        } else {
            best = best_mem2;
        }
    }
    if (best < 0) return false;
    RetiredRtSurface *r = &s_rt_recycle[best];
    b->tex.surface.image   = r->image;
    b->tex.surface.mipmaps = r->mipmaps;
    b->image_mem1          = r->image_mem1;
    b->mip_mem1            = r->mip_mem1;
    if (r->hiZPtr) {
        b->db.hiZPtr  = r->hiZPtr;
        b->db.hiZSize = r->hiZSize;
        b->hiz_mem1   = r->hiz_mem1;
    }
    r->used = false;
    b->drs_x               = 1.0f;
    b->drs_y               = 1.0f;
    b->cb_inval_dirty      = false;
    b->cb_inval_mip_dirty  = false;
    b->db_inval_dirty      = false;
    b->db_needs_expand     = false;
    // Defer clearing recycled RTs until first draw/copy/sample without an intervening full clear
    // (~95% of transient RTs are immediately cleared by ACNH's first CMD_CLEAR_COLOR/DEPTH_STENCIL!).
    b->needs_initial_clear = true;
    gx2_tex_sync_fast_flags(b);
    return true;
}

void gx2_tex_ensure_initial_clear(Gx2TexBackend *b) {
    if (!b || !b->needs_initial_clear) return;
    b->needs_initial_clear = false;
    gx2_tex_sync_fast_flags(b);
    const GX2Surface *s = &b->tex.surface;
    // Fast GPU clear for large (>256 KiB) single-mip/single-slice recycled RTs (and ALWAYS for
    // HiZ-enabled depth buffers, which MUST initialize HTILE via GX2ClearDepthStencilEx — NEVER
    // memset(hiZPtr, 0) which encodes MinZ=MaxZ=0 and causes 8x8 dark holes on Latte!).
    if (b->is_depth && b->db.hiZPtr && g_gx2.in_render_pass) {
        gx2_replay_end_active_pass();
    }
    bool gpu_cleared = false;
    if (g_gx2.initialized && !g_gx2.in_render_pass && s->image &&
        s->mipLevels <= 1u && s->depth <= 1u &&
        (s->imageSize > 262144u || (b->is_depth && b->db.hiZPtr != NULL))) {
        if (!b->is_depth && (s->use & GX2_SURFACE_USE_COLOR_BUFFER)) {
            GX2ColorBuffer tmp_cb;
            memset(&tmp_cb, 0, sizeof tmp_cb);
            tmp_cb.surface        = *s;
            tmp_cb.viewMip        = 0u;
            tmp_cb.viewFirstSlice = 0u;
            tmp_cb.viewNumSlices  = 1u;
            GX2InitColorBufferRegs(&tmp_cb);
            GX2ClearColor(&tmp_cb, 0.0f, 0.0f, 0.0f, 0.0f);
            g_gx2.ctx_dirty = true;
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          tmp_cb.surface.image, tmp_cb.surface.imageSize);
            gx2_replay_invalidate_state_cache();
            gx2_replay_mark_targets_dirty();
            gpu_cleared = true;
        } else if (b->is_depth && (s->use & GX2_SURFACE_USE_DEPTH_BUFFER)) {
            GX2DepthBuffer tmp_db;
            memset(&tmp_db, 0, sizeof tmp_db);
            tmp_db.surface        = *s;
            tmp_db.viewMip        = 0u;
            tmp_db.viewFirstSlice = 0u;
            tmp_db.viewNumSlices  = 1u;
            tmp_db.depthClear     = 1.0f;
            tmp_db.stencilClear   = 0u;
            tmp_db.hiZPtr         = b->db.hiZPtr;
            tmp_db.hiZSize        = b->db.hiZSize;
            GX2InitDepthBufferRegs(&tmp_db);
            GX2InitDepthBufferHiZEnable(&tmp_db, tmp_db.hiZPtr ? GX2_ENABLE : GX2_DISABLE);
            GX2ClearFlags cflags = nvn_format_has_stencil(b->nvn_fmt)
                                 ? GX2_CLEAR_FLAGS_BOTH : GX2_CLEAR_FLAGS_DEPTH;
            GX2ClearDepthStencilEx(&tmp_db, 1.0f, 0u, cflags);
            b->db     = tmp_db;
            b->has_db = true;
            if (b->db.hiZPtr) {
                b->db_needs_expand = true;
                gx2_tex_sync_fast_flags(b);
            }
            g_gx2.ctx_dirty = true;
            GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          tmp_db.surface.image, tmp_db.surface.imageSize);
            gx2_replay_invalidate_state_cache();
            gx2_replay_mark_targets_dirty();
            gpu_cleared = true;
        }
    }
    if (!gpu_cleared) {
        if (s->image && s->imageSize > 0u) {
            memset(s->image, 0, s->imageSize);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_COLOR_BUFFER |
                          GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          s->image, s->imageSize);
        }
    }
    if (s->mipmaps && s->mipmapSize > 0u) {
        memset(s->mipmaps, 0, s->mipmapSize);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_COLOR_BUFFER |
                      GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                      s->mipmaps, s->mipmapSize);
    }
}

// 64 KiB guest dirty-page bitmap (824 MiB -> 13,184 pages = 412 uint32_t words = 1.65 KiB)
// + cached pool-coherency bitmaps + per-page dirty generation + 4 KiB sub-page per-mode flush tracking
// + fast tracked-texture 64 KiB occupancy bitmap for lock-free buffer-only backend_pool_written().
#define GUEST_PAGE_SHIFT     16u
#define GUEST_PAGE_SIZE      (1u << GUEST_PAGE_SHIFT)
#define GUEST_SUBPAGE_SHIFT  12u
#define GUEST_SUBPAGE_SIZE   (1u << GUEST_SUBPAGE_SHIFT)
#define GUEST_MAX_PAGES      GX2_DIRTY_PAGES
#define GUEST_PAGE_WORDS     ((GUEST_MAX_PAGES + 31u) >> 5)

static uint32_t          g_guest_dirty_pages[GUEST_PAGE_WORDS];
static uint32_t          g_guest_coherent_known[GUEST_PAGE_WORDS];
static uint32_t          g_guest_coherent_pages[GUEST_PAGE_WORDS];
static uint32_t          g_guest_cpu_no_access_known[GUEST_PAGE_WORDS];
static uint32_t          g_guest_cpu_no_access_pages[GUEST_PAGE_WORDS];
uint32_t                 g_gx2_page_dirty_gen[GUEST_MAX_PAGES];
static volatile uint32_t s_global_dirty_gen = 1u;
static uint32_t          s_sub_page_flushed_gen[GUEST_MAX_PAGES];
static uint16_t          s_sub_page_flushed_mask[GUEST_MAX_PAGES][3];
uint32_t                 g_gx2_noncoh_attr_clean_gen[GUEST_MAX_PAGES];
uint32_t                 g_gx2_noncoh_ubo_clean_gen[GUEST_MAX_PAGES];
#define s_page_dirty_gen        g_gx2_page_dirty_gen
#define s_noncoh_attr_clean_gen g_gx2_noncoh_attr_clean_gen
#define s_noncoh_ubo_clean_gen  g_gx2_noncoh_ubo_clean_gen
static volatile uint32_t s_sub_flush_gen = 1u;
volatile uint32_t        g_gx2_pool_change_gen = 1u;
static uint32_t          s_tracked_tex_pages[GUEST_PAGE_WORDS];
static uint16_t          s_tracked_tex_page_cnt[GUEST_MAX_PAGES];
static volatile uint32_t s_linear_tex_explicit_dirty = 0u;
// loader.c always installs the TextureCache::Update hook at boot, so start at gen=1
// to avoid scanning 8-10 MiB of font atlases every frame prior to the first hook firing
// (newly registered atlases still DCFlushRange + GX2Invalidate + arm 2-frame tail!).
static volatile uint32_t s_font_atlas_write_gen      = 1u;
static volatile uint32_t s_font_atlas_hook_active    = 0u;
static uint32_t          s_last_seen_font_gen        = 0u;
static uint64_t          s_last_linear_sync_frame    = ~0ull;

// Exact (guest_addr, size) non-coherent BFRES VBO/IBO flush cache (512 sets x 4 ways = 2048 entries):
// - Brand-new sub-allocated buffers (e.g. Airport/Island BFRES streamed on Core 2 without
//   nvnMemoryPoolFlushMappedRange) ALWAYS miss and flush exact 64B-aligned [ga, ga+sz) immediately!
// - Reused sead::ExpHeap addresses are validated once per submit with a full-content hash.
// - Unchanged static BFRES buffers flush 0 bytes/frame (saves 10-16 MiB/frame DDR3 bandwidth)!
typedef struct NoncohFlushEntry {
    uint64_t addr;
    uint32_t size;
    uint32_t dirty_gen;
    uint64_t content_hash;
    uint64_t checked_submit;
    uint8_t  flushed_modes; // cache domains invalidated for this content version
} NoncohFlushEntry;

#define NONCOH_FLUSH_SETS 512u
#define NONCOH_FLUSH_WAYS 4u
#define NONCOH_FLUSH_CAP  (NONCOH_FLUSH_SETS * NONCOH_FLUSH_WAYS)
static NoncohFlushEntry s_noncoh_flush_cache[NONCOH_FLUSH_CAP];
static uint8_t          s_noncoh_flush_rr[NONCOH_FLUSH_SETS];

// Full-content 4x-unrolled exact hash (16 bytes/iter + 4B/1B exact tails, zero mullw in loop
// for dual-ALU Espresso PPC750 throughput while hashing 100% of every byte).
static inline uint64_t noncoh_buf_content_hash(const uint8_t *src, uint32_t sz) {
    uint32_t acc0 = 0x811c9dc5u ^ sz;
    uint32_t acc1 = 0x9e3779b9u + sz;
    uint32_t acc2 = 0x85ebca6bu ^ (sz * 33u);
    uint32_t acc3 = 0xc2b2ae35u + (sz << 3);
    uint32_t i = 0u;
    for (; i + 16u <= sz; i += 16u) {
        uint32_t v0, v1, v2, v3;
        memcpy(&v0, src + i,       4u);
        memcpy(&v1, src + i + 4u,  4u);
        memcpy(&v2, src + i + 8u,  4u);
        memcpy(&v3, src + i + 12u, 4u);
        acc0 = (acc0 * 33u) ^ v0;
        acc1 = ((acc1 << 5) | (acc1 >> 27)) + v1;
        acc2 = (acc2 * 65u) ^ v2;
        acc3 = ((acc3 << 13) | (acc3 >> 19)) + v3;
    }
    for (; i + 4u <= sz; i += 4u) {
        uint32_t v;
        memcpy(&v, src + i, 4u);
        acc0 = (acc0 * 33u) ^ v;
        acc1 = ((acc1 << 5) | (acc1 >> 27)) + v;
    }
    for (; i < sz; i++) {
        uint32_t b = src[i];
        acc2 = (acc2 * 33u) ^ b;
        acc3 = ((acc3 << 7) | (acc3 >> 25)) + b;
    }
    uint32_t hi = (acc0 ^ ((acc2 << 11) | (acc2 >> 21))) + acc3;
    uint32_t lo = (acc1 ^ ((acc3 << 17) | (acc3 >> 15))) + acc2;
    hi = (hi ^ (hi >> 16)) * 0x85ebca6bu;
    lo = (lo ^ (lo >> 16)) * 0xc2b2ae35u;
    hi ^= lo >> 13;
    lo ^= hi >> 15;
    uint64_t h = ((uint64_t)hi << 32) | (uint64_t)lo;
    return h ? h : 1ull;
}

static inline bool guest_page_range(uint64_t ga, uint64_t size, uint32_t *out_p0, uint32_t *out_p1) {
    if (!size || ga < GUEST_LO || ga >= GUEST_HI) return false;
    uint64_t end = ga + size;
    if (end > GUEST_HI) end = GUEST_HI;
    if (end <= ga) return false;
    uint32_t p0 = (uint32_t)((ga - GUEST_LO) >> GUEST_PAGE_SHIFT);
    uint32_t p1 = (uint32_t)(((end - 1ull) - GUEST_LO) >> GUEST_PAGE_SHIFT);
    if (p1 >= GUEST_MAX_PAGES) p1 = GUEST_MAX_PAGES - 1u;
    *out_p0 = p0;
    *out_p1 = p1;
    return true;
}

static inline uint16_t guest_page_submask_for_range(uint32_t page, uint64_t ga, uint32_t sz) {
    uint64_t p_lo = GUEST_LO + ((uint64_t)page << GUEST_PAGE_SHIFT);
    uint64_t p_hi = p_lo + GUEST_PAGE_SIZE;
    uint64_t r_lo = (ga > p_lo) ? ga : p_lo;
    uint64_t r_hi = ga + (uint64_t)sz;
    if (r_hi > p_hi) r_hi = p_hi;
    if (r_hi <= r_lo) return 0u;
    uint32_t s0 = (uint32_t)((r_lo - p_lo) >> GUEST_SUBPAGE_SHIFT);
    uint32_t s1 = (uint32_t)(((r_hi - 1ull) - p_lo) >> GUEST_SUBPAGE_SHIFT);
    if (s1 > 15u) s1 = 15u;
    uint32_t count = s1 - s0 + 1u;
    return (uint16_t)(((1u << count) - 1u) << s0);
}

// PowerPC Espresso & Cemu-2.6-safe atomic bitmap helpers:
// Cemu 2.6's PPC JIT clobbers rA when executing indexed lwarx/stwcx. with rA != 0
// (e.g. `lwarx r6, r3, r9`), causing out-of-bounds corruption across .bss.
// Hardcoding rA = 0 guarantees valid PowerPC ISA execution on both real Wii U and Cemu 2.6.
static inline void ppc_atomic_or_u32(uint32_t *ptr, uint32_t mask) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   or     %0, %0, %3\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        : "=&r"(tmp), "+m"(*ptr)
        : "r"(ptr), "r"(mask)
        : "cc", "memory");
#else
    __atomic_fetch_or(ptr, mask, __ATOMIC_RELEASE);
#endif
}

static inline void ppc_atomic_and_u32(uint32_t *ptr, uint32_t mask) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   and    %0, %0, %3\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        "   isync\n"
        : "=&r"(tmp), "+m"(*ptr)
        : "r"(ptr), "r"(mask)
        : "cc", "memory");
#else
    __atomic_fetch_and(ptr, mask, __ATOMIC_ACQ_REL);
#endif
}

static inline uint32_t ppc_atomic_inc_u32(volatile uint32_t *ptr) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n"
        "1: lwarx  %0, 0, %2\n"
        "   addi   %0, %0, 1\n"
        "   stwcx. %0, 0, %2\n"
        "   bne-   1b\n"
        "   isync\n"
        : "=&b"(tmp), "+m"(*ptr)
        : "r"(ptr)
        : "cc", "memory");
    return tmp;
#else
    return __atomic_add_fetch(ptr, 1u, __ATOMIC_ACQ_REL);
#endif
}

static bool guest_page_is_coherent(uint32_t page) {
    uint32_t w = page >> 5;
    uint32_t bit = 1u << (page & 31u);
    if (__atomic_load_n(&g_guest_coherent_known[w], __ATOMIC_ACQUIRE) & bit) {
        return (__atomic_load_n(&g_guest_coherent_pages[w], __ATOMIC_RELAXED) & bit) != 0u;
    }
    // Snapshot g_gx2_pool_change_gen BEFORE querying nvn_pool_range_coherency() so a concurrent
    // nvnMemoryPoolInitialize()/Finalize() cannot leave a stale coherency bit cached (TOCTOU fix).
    uint32_t gen = __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE);
    uint64_t ga = GUEST_LO + ((uint64_t)page << GUEST_PAGE_SHIFT);
    int res = nvn_pool_range_coherency(ga, GUEST_PAGE_SIZE);
    bool is_coh = (res != 0);
    if (__atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == gen) {
        if (is_coh) ppc_atomic_or_u32(&g_guest_coherent_pages[w], bit);
        else        ppc_atomic_and_u32(&g_guest_coherent_pages[w], ~bit);
        if (__atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == gen) {
            ppc_atomic_or_u32(&g_guest_coherent_known[w], bit);
        }
    }
    return is_coh;
}

static bool guest_page_is_cpu_no_access(uint32_t page) {
    uint32_t w   = page >> 5;
    uint32_t bit = 1u << (page & 31u);
    if (__builtin_expect((__atomic_load_n(&g_guest_cpu_no_access_known[w], __ATOMIC_ACQUIRE) & bit) != 0u, 1)) {
        return (__atomic_load_n(&g_guest_cpu_no_access_pages[w], __ATOMIC_RELAXED) & bit) != 0u;
    }
    uint32_t gen = __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE);
    uint64_t ga  = GUEST_LO + ((uint64_t)page << GUEST_PAGE_SHIFT);
    int res = nvn_pool_range_coherency(ga, GUEST_PAGE_SIZE);
    bool no_acc = false;
    if (res == 0) {
        int pf0 = nvn_pool_flags_at(ga);
        int pf1 = nvn_pool_flags_at(ga + (uint64_t)GUEST_PAGE_SIZE - 1ull);
        no_acc = (pf0 >= 0 && (pf0 & 0x01) != 0 && (pf0 & 0x06) == 0 &&
                  pf1 >= 0 && (pf1 & 0x01) != 0 && (pf1 & 0x06) == 0);
    }
    if (__atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == gen) {
        if (no_acc) ppc_atomic_or_u32(&g_guest_cpu_no_access_pages[w], bit);
        else        ppc_atomic_and_u32(&g_guest_cpu_no_access_pages[w], ~bit);
        if (__atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == gen) {
            ppc_atomic_or_u32(&g_guest_cpu_no_access_known[w], bit);
        }
    }
    return no_acc;
}

void gx2_guest_mark_dirty(uint64_t guest_addr, uint64_t size) {
    uint32_t p0, p1;
    if (!guest_page_range(guest_addr, size, &p0, &p1)) return;
    uint32_t g = ppc_atomic_inc_u32(&s_global_dirty_gen);
    if (__builtin_expect(g == 0u, 0)) {
        (void)ppc_atomic_inc_u32(&s_global_dirty_gen);
    }
    for (uint32_t p = p0; p <= p1; p++) {
        ppc_atomic_or_u32(&g_guest_dirty_pages[p >> 5], 1u << (p & 31u));
        // Strictly monotonic per-page atomic increment prevents concurrent multi-core writers
        // from rolling s_page_dirty_gen[p] back onto an older s_noncoh_attr_clean_gen[p].
        uint32_t ng = ppc_atomic_inc_u32(&s_page_dirty_gen[p]);
        if (__builtin_expect(ng == 0u, 0)) {
            (void)ppc_atomic_inc_u32(&s_page_dirty_gen[p]);
        }
        __atomic_store_n(&s_sub_page_flushed_gen[p], 0u, __ATOMIC_RELEASE);
    }
}

void gx2_guest_pool_changed(uint64_t guest_addr, uint64_t size) {
    uint32_t p0, p1;
    if (!guest_page_range(guest_addr, size, &p0, &p1)) return;
    // Increment g_gx2_pool_change_gen BEFORE clearing coherency bitmaps to close the TOCTOU window!
    (void)ppc_atomic_inc_u32(&g_gx2_pool_change_gen);
    uint32_t g = ppc_atomic_inc_u32(&s_global_dirty_gen);
    if (__builtin_expect(g == 0u, 0)) {
        (void)ppc_atomic_inc_u32(&s_global_dirty_gen);
    }
    for (uint32_t p = p0; p <= p1; p++) {
        uint32_t w = p >> 5;
        uint32_t bit = 1u << (p & 31u);
        ppc_atomic_and_u32(&g_guest_coherent_known[w], ~bit);
        ppc_atomic_and_u32(&g_guest_coherent_pages[w], ~bit);
        ppc_atomic_and_u32(&g_guest_cpu_no_access_known[w], ~bit);
        ppc_atomic_and_u32(&g_guest_cpu_no_access_pages[w], ~bit);
        ppc_atomic_or_u32(&g_guest_dirty_pages[w], bit);
        uint32_t ng = ppc_atomic_inc_u32(&s_page_dirty_gen[p]);
        if (__builtin_expect(ng == 0u, 0)) {
            (void)ppc_atomic_inc_u32(&s_page_dirty_gen[p]);
        }
        __atomic_store_n(&s_sub_page_flushed_gen[p], 0u, __ATOMIC_RELEASE);
    }
}

bool gx2_guest_range_is_coherent(uint64_t guest_addr, uint64_t size) {
    uint32_t p0, p1;
    if (!guest_page_range(guest_addr, size, &p0, &p1)) return true;
    if (__builtin_expect(p0 == p1, 1)) return guest_page_is_coherent(p0);
    for (uint32_t p = p0; p <= p1; p++) {
        if (guest_page_is_coherent(p)) return true;
    }
    return false;
}

uint32_t gx2_guest_dirty_gen_at(uint64_t guest_addr, uint64_t size, bool *out_coherent) {
    if (out_coherent) *out_coherent = false;
    uint32_t p0, p1;
    if (!guest_page_range(guest_addr, size, &p0, &p1)) {
        if (out_coherent) *out_coherent = true;
        return __atomic_load_n(&s_global_dirty_gen, __ATOMIC_ACQUIRE);
    }
    if (__builtin_expect(p0 == p1, 1)) {
        // Single-page fast path: load s_page_dirty_gen relaxed and pair with a single acquire
        // load of g_guest_coherent_known[w] (1 lwsync instead of 2 on Espresso PPC750!).
        uint32_t g = __atomic_load_n(&s_page_dirty_gen[p0], __ATOMIC_RELAXED);
        if (out_coherent) {
            uint32_t w   = p0 >> 5;
            uint32_t bit = 1u << (p0 & 31u);
            if (__builtin_expect((__atomic_load_n(&g_guest_coherent_known[w], __ATOMIC_ACQUIRE) & bit) != 0u, 1)) {
                *out_coherent = (__atomic_load_n(&g_guest_coherent_pages[w], __ATOMIC_RELAXED) & bit) != 0u;
                return g;
            }
            *out_coherent = guest_page_is_coherent(p0);
            return __atomic_load_n(&s_page_dirty_gen[p0], __ATOMIC_ACQUIRE);
        }
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        return g;
    }
    uint32_t max_gen = 0u;
    bool coh = false;
    for (uint32_t p = p0; p <= p1; p++) {
        uint32_t g = __atomic_load_n(&s_page_dirty_gen[p], __ATOMIC_ACQUIRE);
        if (g > max_gen) max_gen = g;
        if (out_coherent && !coh && guest_page_is_coherent(p)) coh = true;
    }
    if (out_coherent) *out_coherent = coh;
    return max_gen;
}

void gx2_guest_flush_begin_submit(void) {
    uint32_t g = ppc_atomic_inc_u32(&s_sub_flush_gen);
    if (__builtin_expect(g == 0u, 0)) {
        memset(s_sub_page_flushed_gen, 0, sizeof s_sub_page_flushed_gen);
        memset(s_sub_page_flushed_mask, 0, sizeof s_sub_page_flushed_mask);
        __atomic_store_n(&s_sub_flush_gen, 1u, __ATOMIC_RELEASE);
    }
}

// (s_next_surf_gen / next_surf_gen defined above gx2_tex_set_drs)

static void fb_tex_fill_gray_pixel(uint8_t *dst, uint32_t img_sz, bool strict_dev) {
    memset(dst, 0, img_sz);
    if (strict_dev) {
        // Bright magenta 0xFF00FFFF in strict-dev so missing textures scream visually
        dst[0] = 0xFFu;
        dst[1] = 0x00u;
        dst[2] = 0xFFu;
        dst[3] = 0xFFu;
    } else {
        // Neutral 50% gray 0x808080FF (prevents pitch-black foliage/walls)
        dst[0] = 0x80u;
        dst[1] = 0x80u;
        dst[2] = 0x80u;
        dst[3] = 0xFFu;
    }
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, dst, img_sz);
}

static void init_fallback_textures(void) {
    if (s_fb_tex_init) return;
    static const GX2SurfaceFormat k_fmts[GX2_FB_COUNT] = {
        GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8, // GX2_FB_GRAY
        GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8, // GX2_FB_NORMAL
        GX2_SURFACE_FORMAT_FLOAT_R32,         // GX2_FB_DEPTH
        GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8, // GX2_FB_BLACK
    };

    uint32_t slot_off[GX2_FB_COUNT];
    uint32_t total_sz  = 0u;
    uint32_t max_align = 256u;

    for (uint32_t k = 0u; k < (uint32_t)GX2_FB_COUNT; k++) {
        GX2Texture *t = &s_fb_tex[k];
        memset(t, 0, sizeof *t);
        t->surface.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
        t->surface.width     = 1u;
        t->surface.height    = 1u;
        t->surface.depth     = 1u;
        t->surface.mipLevels = 1u;
        t->surface.format    = k_fmts[k];
        t->surface.aa        = GX2_AA_MODE1X;
        t->surface.use       = GX2_SURFACE_USE_TEXTURE;
        t->surface.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
        GX2CalcSurfaceSizeAndAlignment(&t->surface);
        uint32_t al = t->surface.alignment ? t->surface.alignment : 256u;
        if (al < 256u) al = 256u;
        if (al > max_align) max_align = al;
        total_sz    = (total_sz + al - 1u) & ~(al - 1u);
        slot_off[k] = total_sz;
        uint32_t sz = t->surface.imageSize ? t->surface.imageSize : 256u;
        total_sz   += sz;
    }
    if (total_sz < 4096u) total_sz = 4096u;

    s_fb_tex_slab = wiiu_mem2_alloc(total_sz, max_align);
    if (!s_fb_tex_slab) return;
    memset(s_fb_tex_slab, 0, total_sz);

    bool strict = gx2_telem_strict_dev();
    s_fb_tex_strict_dev = strict;

    for (uint32_t k = 0u; k < (uint32_t)GX2_FB_COUNT; k++) {
        GX2Texture *t   = &s_fb_tex[k];
        uint8_t    *dst = (uint8_t *)s_fb_tex_slab + slot_off[k];
        uint32_t    sz  = t->surface.imageSize ? t->surface.imageSize : 256u;
        t->surface.image  = dst;
        t->viewFirstMip   = 0u;
        t->viewNumMips    = 1u;
        t->viewFirstSlice = 0u;
        t->viewNumSlices  = 1u;
        switch ((Gx2FallbackTexKind)k) {
        case GX2_FB_GRAY:
            t->compMap = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A);
            gx2_init_texture_regs_exact(t, false);
            fb_tex_fill_gray_pixel(dst, sz, strict);
            break;
        case GX2_FB_NORMAL:
            t->compMap = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A);
            gx2_init_texture_regs_exact(t, false);
            // Flat tangent-space normal (0, 0, 1) -> RGBA8 0x8080FFFF
            dst[0] = 0x80u;
            dst[1] = 0x80u;
            dst[2] = 0xFFu;
            dst[3] = 0xFFu;
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, dst, sz);
            break;
        case GX2_FB_DEPTH: {
            t->compMap = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_R, GX2_SQ_SEL_R, GX2_SQ_SEL_1);
            gx2_init_texture_regs_exact(t, false);
            // Match actual SQ_TEX_RESOURCE_WORD4.ENDIAN_SWAP programmed by GX2InitTextureRegs:
            // Both real Wii U gx2.rpl ([gx2/endian-probe] R32F=0) and Cemu 2.6 read FLOAT_R32 as
            // Little-Endian (ENDIAN_SWAP_NONE), where 1.0f is {0x00,0x00,0x80,0x3F}; writing BE
            // 0x3F800000 on PPC made Latte sample 4.6e-41f (near plane) and wipe out 3D depth!
            uint32_t r32f_swap = (t->regs[2] >> 12) & 3u;
            if (r32f_swap == (uint32_t)GX2_ENDIAN_SWAP_8_IN_32) {
                dst[0] = 0x3Fu;
                dst[1] = 0x80u;
                dst[2] = 0x00u;
                dst[3] = 0x00u;
            } else {
                dst[0] = 0x00u;
                dst[1] = 0x00u;
                dst[2] = 0x80u;
                dst[3] = 0x3Fu;
            }
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, dst, sz);
            break;
        }
        case GX2_FB_BLACK:
        default:
            t->compMap = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A);
            gx2_init_texture_regs_exact(t, false);
            // Transparent black 0x00000000 (already zeroed by memset)
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, dst, sz);
            break;
        }
    }
    s_fb_tex_init = true;
}

static bool s_bcn_lin_pitch_in_texels = false;
static bool s_bcn_lin_pitch_probed    = false;

static void probe_bcn_linear_pitch_units(void) {
    if (s_bcn_lin_pitch_probed) return;
    s_bcn_lin_pitch_probed = true;

    GX2Surface p256;
    memset(&p256, 0, sizeof p256);
    p256.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    p256.width     = 256u;
    p256.height    = 256u;
    p256.depth     = 1u;
    p256.mipLevels = 1u;
    p256.format    = GX2_SURFACE_FORMAT_UNORM_BC3;
    p256.aa        = GX2_AA_MODE1X;
    p256.use       = GX2_SURFACE_USE_TEXTURE;
    p256.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&p256);

    GX2Surface p16;
    memset(&p16, 0, sizeof p16);
    p16.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    p16.width     = 16u;
    p16.height    = 16u;
    p16.depth     = 1u;
    p16.mipLevels = 1u;
    p16.format    = GX2_SURFACE_FORMAT_UNORM_BC3;
    p16.aa        = GX2_AA_MODE1X;
    p16.use       = GX2_SURFACE_USE_TEXTURE;
    p16.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&p16);

    // For 256x256 UNORM_BC3 (wb=64 blocks, hb=64 block-rows, bpb=16 B/block):
    // - Real Wii U gx2.rpl reports LINEAR_ALIGNED BCn pitch in TEXELS (pitch >= 256 ->
    //   pitch * 16 * 64 >= 262144 > imageSize == 65536).
    // - Cemu 2.6 reports pitch in 4x4 BLOCKS (pitch == 64 -> pitch * 16 * 64 == 65536 <= imageSize).
    bool in_texels = (p256.imageSize > 0u) &&
                     ((uint64_t)p256.pitch * 16ull * 64ull > (uint64_t)p256.imageSize);
    s_bcn_lin_pitch_in_texels = in_texels;
    LOG("[gx2/pitch-probe] bc3_256 pitch=%u imgSz=%u bc3_16 pitch=%u imgSz=%u -> units=%s\n",
        (unsigned)p256.pitch, (unsigned)p256.imageSize,
        (unsigned)p16.pitch,  (unsigned)p16.imageSize,
        in_texels ? "texels" : "blocks");
}

static bool s_hw_surface_probed = false;

static void probe_hw_surface_and_sampler_regs(void) {
    if (s_hw_surface_probed) return;
    s_hw_surface_probed = true;

    GX2Surface bc4_128, bc4_16, bc5_128, bc5_32;
    GX2Surface *surfs[4]        = { &bc4_128, &bc4_16, &bc5_128, &bc5_32 };
    const uint32_t widths[4]    = { 128u, 16u, 128u, 32u };
    const uint32_t heights[4]   = { 128u, 16u, 128u, 32u };
    const GX2SurfaceFormat fmts[4] = {
        GX2_SURFACE_FORMAT_UNORM_BC4,
        GX2_SURFACE_FORMAT_UNORM_BC4,
        GX2_SURFACE_FORMAT_UNORM_BC5,
        GX2_SURFACE_FORMAT_UNORM_BC5,
    };
    for (int i = 0; i < 4; i++) {
        memset(surfs[i], 0, sizeof *surfs[i]);
        surfs[i]->dim       = GX2_SURFACE_DIM_TEXTURE_2D;
        surfs[i]->width     = widths[i];
        surfs[i]->height    = heights[i];
        surfs[i]->depth     = 1u;
        surfs[i]->mipLevels = 1u;
        surfs[i]->format    = fmts[i];
        surfs[i]->aa        = GX2_AA_MODE1X;
        surfs[i]->use       = GX2_SURFACE_USE_TEXTURE;
        surfs[i]->tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
        GX2CalcSurfaceSizeAndAlignment(surfs[i]);
    }

    GX2Sampler smp_neg;
    memset(&smp_neg, 0, sizeof smp_neg);
    GX2InitSampler(&smp_neg, GX2_TEX_CLAMP_MODE_CLAMP, GX2_TEX_XY_FILTER_MODE_LINEAR);
    GX2InitSamplerLOD(&smp_neg, -1000.0f, 14.0f, 0.0f);

    GX2Texture bc5s;
    memset(&bc5s, 0, sizeof bc5s);
    bc5s.surface.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    bc5s.surface.width     = 128u;
    bc5s.surface.height    = 128u;
    bc5s.surface.depth     = 1u;
    bc5s.surface.mipLevels = 1u;
    bc5s.surface.format    = GX2_SURFACE_FORMAT_SNORM_BC5;
    bc5s.surface.aa        = GX2_AA_MODE1X;
    bc5s.surface.use       = GX2_SURFACE_USE_TEXTURE;
    bc5s.surface.tileMode  = GX2_TILE_MODE_DEFAULT;
    GX2CalcSurfaceSizeAndAlignment(&bc5s.surface);
    bc5s.viewFirstMip   = 0u;
    bc5s.viewNumMips    = 1u;
    bc5s.viewFirstSlice = 0u;
    bc5s.viewNumSlices  = 1u;
    bc5s.compMap        = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_0, GX2_SQ_SEL_1);
    GX2InitTextureRegs(&bc5s);

    LOG("[gx2/probe] bc4_128=%u/%u bc4_16=%u/%u bc5_128=%u/%u bc5_32=%u/%u | lod_neg_reg1=0x%08x | snorm_bc5_regs=%08x,%08x,%08x,%08x,%08x\n",
        (unsigned)bc4_128.pitch, (unsigned)bc4_128.imageSize,
        (unsigned)bc4_16.pitch,  (unsigned)bc4_16.imageSize,
        (unsigned)bc5_128.pitch, (unsigned)bc5_128.imageSize,
        (unsigned)bc5_32.pitch,  (unsigned)bc5_32.imageSize,
        (unsigned)smp_neg.regs[1],
        (unsigned)bc5s.regs[0], (unsigned)bc5s.regs[1],
        (unsigned)bc5s.regs[2], (unsigned)bc5s.regs[3],
        (unsigned)bc5s.regs[4]);
}

void gx2_textures_init(void) {
    s_pending_count        = 0;
    s_staging_head         = 0u;
    s_staging_tail         = 0u;
    s_staging_pending_live = 0u;
    s_staging_ret_head     = 0u;
    s_staging_ret_tail     = 0u;
    s_staging_ret_count    = 0u;
    s_staging_frame_id     = ~0ull;
    s_staging_frame_bytes  = 0u;
    if (!s_staging_base) {
        bool retail = gx2_tex_is_retail_mem2();
        uint32_t want_cap = retail ? (1024u << 10) : (8u * 1024u * 1024u);
        s_staging_base = retail
                       ? (uint8_t *)tex_alloc_evictable_mem2(want_cap, 4096u)
                       : (uint8_t *)wiiu_mem2_alloc(want_cap, 4096u);
        s_staging_cap  = s_staging_base ? want_cap : 0u;
    }
    s_tracked_tex_count        = 0u;
    s_tracked_min_ga           = ~0ull;
    s_tracked_max_ga           = 0ull;
    s_tracked_nonrt_mem2_bytes   = 0u;
    s_tracked_nonrt_fg_bytes     = 0u;
    s_tex_trim_noevict_until     = 0ull;
    s_tex_trim_low_contig_until  = 0ull;
    s_last_mem1_idle_sweep_frame    = 0ull;
    s_last_mem2_rt_idle_sweep_frame = 0ull;
    s_last_mem1_check_frame      = ~0ull;
    s_prev_mem1_free_bytes       = 0u;
    s_mem1_2d_streak             = 0u;
    s_mem1_had_3d_scene          = false;
    s_in_fg_mem1_release         = false;
    g_gx2_drs_rt_live_count      = 0u;
    s_primary_rt_mem1_count    = 0u;
    color_rt_hash_reset();
    oom_backoff_clear_all();
    retry_upload_clear_all();
    s_deferred_free_count      = 0u;
    if (!s_tracked_lock) s_tracked_lock = wiiu_mutex_create();
    if (!s_deferred_free) s_deferred_free = (DeferredFreeEntry *)calloc(DEFERRED_FREE_CAP, sizeof(DeferredFreeEntry));
    if (!s_rt_recycle)    s_rt_recycle    = (RetiredRtSurface *)calloc(RT_RECYCLE_CAP, sizeof(RetiredRtSurface));
    memset(s_tracked_tex, 0, sizeof s_tracked_tex);
    if (s_rt_recycle) memset(s_rt_recycle, 0, RT_RECYCLE_CAP * sizeof(RetiredRtSurface));
    memset(s_linear_hashes, 0, sizeof s_linear_hashes);
    s_linear_hash_live = 0u;
    // Mark all 64 KiB guest pages dirty at boot so first flush always runs
    memset(g_guest_dirty_pages, 0xFF, sizeof g_guest_dirty_pages);
    memset(g_guest_coherent_known, 0, sizeof g_guest_coherent_known);
    memset(g_guest_coherent_pages, 0, sizeof g_guest_coherent_pages);
    memset(g_guest_cpu_no_access_known, 0, sizeof g_guest_cpu_no_access_known);
    memset(g_guest_cpu_no_access_pages, 0, sizeof g_guest_cpu_no_access_pages);
    for (uint32_t i = 0; i < GUEST_MAX_PAGES; i++) s_page_dirty_gen[i] = 1u;
    s_global_dirty_gen = 1u;
    memset(s_sub_page_flushed_gen, 0, sizeof s_sub_page_flushed_gen);
    memset(s_sub_page_flushed_mask, 0, sizeof s_sub_page_flushed_mask);
    memset(s_noncoh_attr_clean_gen, 0, sizeof s_noncoh_attr_clean_gen);
    memset(s_noncoh_ubo_clean_gen,  0, sizeof s_noncoh_ubo_clean_gen);
    s_sub_flush_gen = 1u;
    s_primary_rt_mem1_count = 0u;
    memset(s_tracked_tex_pages, 0, sizeof s_tracked_tex_pages);
    memset(s_tracked_tex_page_cnt, 0, sizeof s_tracked_tex_page_cnt);
    s_linear_tex_explicit_dirty = 0u;
    s_font_atlas_write_gen      = 1u;
    s_last_seen_font_gen        = 0u;
    s_last_linear_sync_frame    = ~0ull;
    s_hiz_pinned_enabled        = false;
    {
        FILE *hf = fopen("/vol/external01/acnh_gfx_hiz.txt", "rb");
        if (hf) {
            s_hiz_pinned_enabled = (fgetc(hf) == '1');
            fclose(hf);
            LOG("[gx2/tex] pinned MEM1 HiZ override=%d (SD acnh_gfx_hiz.txt)\n",
                s_hiz_pinned_enabled ? 1 : 0);
        }
    }
    memset(s_font_atlas_ptr, 0, sizeof s_font_atlas_ptr);
    memset(s_font_atlas_sz,  0, sizeof s_font_atlas_sz);
    __atomic_store_n(&s_font_atlas_track_seq, 0u, __ATOMIC_RELEASE);
    memset(s_noncoh_flush_cache, 0, sizeof s_noncoh_flush_cache);
    memset(s_noncoh_flush_rr,    0, sizeof s_noncoh_flush_rr);
    if (!s_default_samplers_init) {
        for (int i = 0; i < 2; i++) {
            GX2TexXYFilterMode f = i ? GX2_TEX_XY_FILTER_MODE_LINEAR : GX2_TEX_XY_FILTER_MODE_POINT;
            GX2InitSampler(&s_default_samplers[i], GX2_TEX_CLAMP_MODE_CLAMP, f);
            GX2InitSamplerLOD(&s_default_samplers[i], 0.0f, 14.0f, 0.0f);
            GX2InitSamplerZMFilter(&s_default_samplers[i],
                                   GX2_TEX_Z_FILTER_MODE_POINT,
                                   i ? GX2_TEX_MIP_FILTER_MODE_LINEAR : GX2_TEX_MIP_FILTER_MODE_NONE);
        }
        GX2InitSampler(&s_sampler_3d_linear, GX2_TEX_CLAMP_MODE_CLAMP, GX2_TEX_XY_FILTER_MODE_LINEAR);
        GX2InitSamplerClamping(&s_sampler_3d_linear,
                               GX2_TEX_CLAMP_MODE_CLAMP,
                               GX2_TEX_CLAMP_MODE_CLAMP,
                               GX2_TEX_CLAMP_MODE_CLAMP);
        GX2InitSamplerLOD(&s_sampler_3d_linear, 0.0f, 14.0f, 0.0f);
        GX2InitSamplerZMFilter(&s_sampler_3d_linear,
                               GX2_TEX_Z_FILTER_MODE_LINEAR,
                               GX2_TEX_MIP_FILTER_MODE_LINEAR);
        s_default_samplers_init = true;
    }
    init_fallback_textures();
    probe_bcn_linear_pitch_units();
    probe_hw_surface_and_sampler_regs();
    static bool s_movie_reclaim_cb_reg = false;
    if (!s_movie_reclaim_cb_reg) {
        wiiu_register_mem2_reclaim_cb(10, gx2_tex_prepare_for_movie);
        wiiu_register_mem2_reclaim_cb(45, gx2_tex_prepare_for_movie_reap_tail);
        wiiu_mem2_register_movie_finish_cb(gx2_tex_finish_movie);
        s_movie_reclaim_cb_reg = true;
    }
}

void gx2_textures_shutdown(void) {
    gx2_tex_flush_pending_uploads();
    if (s_rt_recycle) {
        for (uint32_t i = 0; i < RT_RECYCLE_CAP; i++) {
            if (s_rt_recycle[i].used) {
                gx2_tex_free_mem(s_rt_recycle[i].image,   s_rt_recycle[i].image_mem1);
                gx2_tex_free_mem(s_rt_recycle[i].mipmaps, s_rt_recycle[i].mip_mem1);
                gx2_tex_free_mem(s_rt_recycle[i].hiZPtr,  s_rt_recycle[i].hiz_mem1);
                s_rt_recycle[i].used = false;
            }
        }
    }
    if (s_deferred_free) {
        for (uint32_t i = 0; i < s_deferred_free_count; i++) {
            gx2_tex_free_mem_ex(s_deferred_free[i].ptr, s_deferred_free[i].in_mem1,
                                s_deferred_free[i].is_fg, s_deferred_free[i].fg_epoch);
        }
    }
    s_deferred_free_count = 0u;
    for (uint32_t i = 0; i < s_tracked_tex_count; i++) {
        if (s_tracked_tex[i]) {
            s_tracked_tex[i]->tracked     = false;
            s_tracked_tex[i]->tracked_idx = -1;
        }
        s_tracked_tex[i] = NULL;
    }
    s_tracked_tex_count        = 0u;
    s_tracked_min_ga           = ~0ull;
    s_tracked_max_ga           = 0ull;
    s_tracked_nonrt_mem2_bytes   = 0u;
    s_tracked_nonrt_fg_bytes     = 0u;
    s_tex_trim_noevict_until     = 0ull;
    s_tex_trim_low_contig_until  = 0ull;
    s_last_mem1_idle_sweep_frame    = 0ull;
    s_last_mem2_rt_idle_sweep_frame = 0ull;
    s_last_mem1_check_frame      = ~0ull;
    s_prev_mem1_free_bytes       = 0u;
    s_mem1_2d_streak             = 0u;
    s_mem1_had_3d_scene          = false;
    s_in_fg_mem1_release         = false;
    g_gx2_drs_rt_live_count      = 0u;
    s_primary_rt_mem1_count    = 0u;
    color_rt_hash_reset();
    oom_backoff_clear_all();
    retry_upload_clear_all();
    memset(s_linear_hashes, 0, sizeof s_linear_hashes);
    s_linear_hash_live = 0u;
    memset(s_tracked_tex_pages, 0, sizeof s_tracked_tex_pages);
    memset(s_tracked_tex_page_cnt, 0, sizeof s_tracked_tex_page_cnt);
    if (s_tracked_lock) {
        wiiu_mutex_destroy(s_tracked_lock);
        s_tracked_lock = NULL;
    }
    if (s_fb_tex_slab) {
        wiiu_mem2_free(s_fb_tex_slab);
        s_fb_tex_slab = NULL;
        s_fb_tex_init = false;
    }
    for (uint32_t ps = 0u; ps < PINNED_DEPTH_SLOTS; ps++) {
        if (s_pinned_depth[ps]) {
            gx2_tex_free_mem(s_pinned_depth[ps]->tex.surface.image,   s_pinned_depth[ps]->image_mem1);
            gx2_tex_free_mem(s_pinned_depth[ps]->tex.surface.mipmaps, s_pinned_depth[ps]->mip_mem1);
            gx2_tex_free_mem(s_pinned_depth[ps]->db.hiZPtr,           s_pinned_depth[ps]->hiz_mem1);
            free(s_pinned_depth[ps]->cb_view_cache);
            free(s_pinned_depth[ps]->db_view_cache);
            free(s_pinned_depth[ps]);
            s_pinned_depth[ps] = NULL;
        }
        s_pinned_depth_owner[ps] = NULL;
    }
    if (s_staging_base) {
        if (g_gx2.initialized && s_staging_ret_count > 0u) {
            OSTime newest = s_staging_ret[(s_staging_ret_tail + STAGING_RET_CAP - 1u) & (STAGING_RET_CAP - 1u)].retire_ts;
            if (newest > GX2GetLastSubmittedTimeStamp()) {
                gx2_replay_flush_staged_cpu_to_gpu();
                GX2Flush();
            }
            (void)gx2_wait_timestamp_bounded((uint64_t)newest, GX2_WAIT_TS_TEARDOWN_NS,
                                             GX2_WAIT_SITE_TEX_SHUTDOWN);
        }
        wiiu_mem2_free(s_staging_base);
        s_staging_base = NULL;
    }
    s_staging_cap          = 0u;
    s_staging_head         = 0u;
    s_staging_tail         = 0u;
    s_staging_pending_live = 0u;
    s_staging_ret_head     = 0u;
    s_staging_ret_tail     = 0u;
    s_staging_ret_count    = 0u;
    s_staging_frame_id     = ~0ull;
    s_staging_frame_bytes  = 0u;
}

GX2Texture *gx2_get_fallback_texture(Gx2FallbackTexKind kind) {
    if ((uint32_t)kind >= (uint32_t)GX2_FB_COUNT) kind = GX2_FB_GRAY;
    if (!s_fb_tex_init) init_fallback_textures();
    if (!s_fb_tex_init) return NULL;
    if (kind == GX2_FB_GRAY) {
        bool strict = gx2_telem_strict_dev();
        if (__builtin_expect(strict != s_fb_tex_strict_dev, 0)) {
            s_fb_tex_strict_dev = strict;
            uint32_t sz = s_fb_tex[GX2_FB_GRAY].surface.imageSize
                        ? s_fb_tex[GX2_FB_GRAY].surface.imageSize : 256u;
            fb_tex_fill_gray_pixel((uint8_t *)s_fb_tex[GX2_FB_GRAY].surface.image, sz, strict);
        }
    }
    return &s_fb_tex[kind];
}

GX2Texture *gx2_default_texture(void) {
    return gx2_get_fallback_texture(GX2_FB_BLACK);
}

bool gx2_tex_has_pending_uploads(void) {
    return s_pending_count > 0u;
}

GX2SurfaceDim gx2_dim_from_nvn(uint32_t target) {
    switch (target) {
    case 0:  return GX2_SURFACE_DIM_TEXTURE_1D;
    case 2:  return GX2_SURFACE_DIM_TEXTURE_3D;
    case 3:  return GX2_SURFACE_DIM_TEXTURE_1D_ARRAY;
    case 4:  return GX2_SURFACE_DIM_TEXTURE_2D_ARRAY;
    case 8:  return GX2_SURFACE_DIM_TEXTURE_CUBE;
    case 9:  return GX2_SURFACE_DIM_TEXTURE_CUBE;
    default: return GX2_SURFACE_DIM_TEXTURE_2D;
    }
}

uint32_t gx2_comp_map_for_view(const NvnTexture *t, const NvnTextureView *view, bool alpha_one) {
    static const uint8_t s_sel[6] = {
        GX2_SQ_SEL_0, GX2_SQ_SEL_1, GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A
    };
    const uint8_t *swz = (view && (view->setmask & 8u)) ? view->swizzle : t->swizzle;
    uint32_t fmt = (view && (view->setmask & 4u)) ? view->format : t->format;
    bool is_bgra = (fmt >= 0x98u && fmt <= 0x9Bu);
    uint8_t c[4];
    for (int i = 0; i < 4; i++) {
        uint8_t sw = swz[i];
        uint8_t sel = (sw < 6u) ? s_sel[sw] : (uint8_t)i;
        if (is_bgra) {
            if (sel == GX2_SQ_SEL_R)      sel = GX2_SQ_SEL_B;
            else if (sel == GX2_SQ_SEL_B) sel = GX2_SQ_SEL_R;
        }
        c[i] = sel;
    }
    if (alpha_one) c[3] = GX2_SQ_SEL_1;
    return GX2_COMP_MAP(c[0], c[1], c[2], c[3]);
}

static uint32_t comp_map_from_nvn(const NvnTexture *t, bool alpha_one) {
    return gx2_comp_map_for_view(t, NULL, alpha_one);
}

// Compute linear staging row stride in bytes deterministically using the 1-time boot probe
// ([gx2/pitch-probe]): applies uniformly across ALL mip levels (0..mips-1) so small BCn mips
// padded by heightAlign never mis-detect texel pitch as block pitch (4x stride corruption!).
static inline uint32_t lin_surface_row_bytes(const GX2Surface *lin, uint32_t bw,
                                             uint32_t wb, uint32_t hb, uint32_t bpb) {
    if (__builtin_expect(!s_bcn_lin_pitch_probed, 0)) probe_bcn_linear_pitch_units();
    uint32_t src_row_bytes = wb * bpb;
    uint32_t pitch_blocks  = (bw > 1u && s_bcn_lin_pitch_in_texels)
                           ? ((lin->pitch + bw - 1u) / bw)
                           : lin->pitch;
    uint32_t dst_row_bytes = pitch_blocks * bpb;
    if (dst_row_bytes < src_row_bytes) dst_row_bytes = src_row_bytes;
    if (hb > 0u && (uint64_t)dst_row_bytes * (uint64_t)hb > (uint64_t)lin->imageSize) {
        dst_row_bytes = lin->imageSize / hb;
    }
    return dst_row_bytes;
}

static inline bool gx2_fmt_uses_cpu_be_swap(GX2SurfaceFormat fmt) {
    return fmt == GX2_SURFACE_FORMAT_UINT_R16_G16_B16_A16 ||
           fmt == GX2_SURFACE_FORMAT_SINT_R16_G16_B16_A16 ||
           fmt == GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32 ||
           fmt == GX2_SURFACE_FORMAT_SINT_R32_G32_B32_A32;
}

// Swap ONLY the two integer formats that Cemu 2.6 unconditionally byte-swaps (paired with
// SQ_TEX_RESOURCE_WORD4.ENDIAN_SWAP via gx2_init_texture_regs_cpu_be() for real Latte HW).
// Every other 16-bit and 32-bit texture format (FLOAT_R16*, UNORM_R16*, FLOAT_R32*, R5G6B5,
// R4G4B4A4, R11G11B10F, R10G10B10A2, UINT_R16/R32/R32G32) is read as Little-Endian on BOTH
// real Wii U Latte HW (ENDIAN_SWAP=0) AND Cemu 2.6 (swapEndian=false), so keep raw guest LE!
static void swap_tex_staging_le_to_be(uint8_t *buf, uint32_t row_bytes,
                                      uint32_t dst_row_bytes, uint32_t rows,
                                      GX2SurfaceFormat fmt) {
#ifdef __WIIU__
    uint32_t elem_sz = 0u;
    switch (fmt) {
    case GX2_SURFACE_FORMAT_UINT_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_SINT_R16_G16_B16_A16:
        elem_sz = 2u;
        break;
    case GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32:
    case GX2_SURFACE_FORMAT_SINT_R32_G32_B32_A32:
        elem_sz = 4u;
        break;
    default:
        return;
    }
    if (elem_sz == 2u) {
        uint32_t count = row_bytes >> 1;
        for (uint32_t y = 0; y < rows; y++) {
            uint16_t *p = (uint16_t *)(buf + (size_t)y * dst_row_bytes);
            for (uint32_t i = 0; i < count; i++) p[i] = __builtin_bswap16(p[i]);
        }
    } else if (elem_sz == 4u) {
        uint32_t count = row_bytes >> 2;
        for (uint32_t y = 0; y < rows; y++) {
            uint32_t *p = (uint32_t *)(buf + (size_t)y * dst_row_bytes);
            for (uint32_t i = 0; i < count; i++) p[i] = __builtin_bswap32(p[i]);
        }
    }
#else
    (void)buf; (void)row_bytes; (void)dst_row_bytes; (void)rows; (void)fmt;
#endif
}

static inline void tex_staging_reset_when_idle(void) {
    if (g_gx2_is_real_wiiu) {
        s_staging_head = 0u;
        s_staging_tail = 0u;
        return;
    }
    if (g_gx2.frame_count != s_staging_frame_id) {
        s_staging_frame_id    = g_gx2.frame_count;
        s_staging_frame_bytes = 0u;
        s_staging_head        = 0u;
        s_staging_tail        = 0u;
    } else if (s_staging_frame_bytes == 0u) {
        s_staging_head        = 0u;
        s_staging_tail        = 0u;
    } else {
        // Cemu 2.6 (!g_gx2_is_real_wiiu): LatteTC_HasTextureChanged() refuses to re-hash
        // a cached LatteTexture more than once in the same frame. Never reset head to 0
        // mid-frame; keep advancing monotonically to fresh staging addresses.
        s_staging_tail = s_staging_head;
    }
}

static void tex_staging_reap_now(OSTime retired) {
    while (s_staging_ret_count > 0u) {
        const StagingRetire *e = &s_staging_ret[s_staging_ret_head];
        if (g_gx2.initialized && retired < e->retire_ts) break;
        s_staging_tail     = e->end_off;
        s_staging_ret_head = (s_staging_ret_head + 1u) & (STAGING_RET_CAP - 1u);
        s_staging_ret_count--;
    }
    if (s_staging_ret_count == 0u && s_staging_pending_live == 0u) {
        tex_staging_reset_when_idle();
    }
}

static void tex_staging_reap(void) {
    if (s_staging_ret_count == 0u) {
        if (s_staging_pending_live == 0u) {
            tex_staging_reset_when_idle();
        }
        return;
    }
    OSTime retired = g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0;
    tex_staging_reap_now(retired);
}

static void tex_staging_push_retire(uint32_t end_off, OSTime retire_ts) {
    if (s_staging_ret_count == 0u) {
        if (!g_gx2.initialized || GX2GetRetiredTimeStamp() >= retire_ts) {
            s_staging_tail = end_off;
            if (s_staging_pending_live == 0u) {
                tex_staging_reset_when_idle();
            }
            return;
        }
    } else {
        // Coalesce consecutive entries retiring at or before the newest FIFO entry
        // (e.g., all staging slices flushed in one gx2_tex_flush_pending_uploads batch).
        uint32_t last_idx = (s_staging_ret_tail + STAGING_RET_CAP - 1u) & (STAGING_RET_CAP - 1u);
        if (retire_ts <= s_staging_ret[last_idx].retire_ts) {
            s_staging_ret[last_idx].end_off = end_off;
            return;
        }
    }

    if (s_staging_ret_count >= STAGING_RET_CAP) {
        tex_staging_reap();
        if (s_staging_ret_count >= STAGING_RET_CAP) {
            OSTime oldest = s_staging_ret[s_staging_ret_head].retire_ts;
            if (g_gx2.initialized) {
                if (oldest > GX2GetLastSubmittedTimeStamp()) {
                    gx2_replay_flush_staged_cpu_to_gpu();
                    GX2Flush();
                }
                (void)gx2_wait_timestamp_bounded((uint64_t)oldest, GX2_WAIT_TS_DEFAULT_NS,
                                                 GX2_WAIT_SITE_STAGING_RET_CAP);
            }
            tex_staging_reap();
            if (s_staging_ret_count >= STAGING_RET_CAP) {
                s_staging_tail     = s_staging_ret[s_staging_ret_head].end_off;
                s_staging_ret_head = (s_staging_ret_head + 1u) & (STAGING_RET_CAP - 1u);
                s_staging_ret_count--;
            }
        }
    }

    StagingRetire *slot = &s_staging_ret[s_staging_ret_tail];
    slot->end_off       = end_off;
    slot->retire_ts     = retire_ts;
    s_staging_ret_tail  = (s_staging_ret_tail + 1u) & (STAGING_RET_CAP - 1u);
    s_staging_ret_count++;
}

static void tex_staging_rollback(uint32_t prev_head) {
    s_staging_head = prev_head;
    if (s_staging_pending_live > 0u) s_staging_pending_live--;
    if (s_staging_ret_count == 0u && s_staging_pending_live == 0u) {
        tex_staging_reset_when_idle();
    }
}

static bool tex_staging_try_alloc(uint32_t size, uint32_t align,
                                  uint8_t **out_ptr, uint32_t *out_end, uint32_t *out_prev_head) {
    const uintptr_t base_addr = (uintptr_t)s_staging_base;
    const uintptr_t mask      = (uintptr_t)(align - 1u);
    const bool      has_live  = (s_staging_ret_count > 0u) || (s_staging_pending_live > 0u);

    if (!g_gx2_is_real_wiiu && g_gx2.frame_count != s_staging_frame_id) {
        s_staging_frame_id    = g_gx2.frame_count;
        s_staging_frame_bytes = 0u;
    }

    if (!has_live) {
        if (g_gx2_is_real_wiiu || s_staging_frame_bytes == 0u) {
            s_staging_head = 0u;
            s_staging_tail = 0u;
            uintptr_t aligned = (base_addr + mask) & ~mask;
            uint64_t  off     = (uint64_t)(aligned - base_addr);
            if (off + (uint64_t)size <= (uint64_t)s_staging_cap) {
                uint32_t end_off = (uint32_t)(off + (uint64_t)size);
                if (!g_gx2_is_real_wiiu) {
                    if ((uint64_t)s_staging_frame_bytes + (uint64_t)end_off > (uint64_t)s_staging_cap) {
                        return false;
                    }
                    s_staging_frame_bytes += end_off;
                }
                *out_prev_head = 0u;
                *out_end       = end_off;
                *out_ptr       = s_staging_base + (uint32_t)off;
                s_staging_head = end_off;
                s_staging_pending_live++;
                return true;
            }
            return false;
        }
        // Cemu 2.6 same-frame idle: keep s_staging_head advancing monotonically instead of
        // resetting to 0. Try forward in [s_staging_head, cap), then wrap to 0 ONLY if the
        // total clockwise bytes (including padding + tail gap) fit within s_staging_cap.
        s_staging_tail = s_staging_head;
        uintptr_t cur     = base_addr + (uintptr_t)s_staging_head;
        uintptr_t aligned = (cur + mask) & ~mask;
        uint64_t  off     = (uint64_t)(aligned - base_addr);
        if (off + (uint64_t)size <= (uint64_t)s_staging_cap) {
            uint32_t end_off = (uint32_t)(off + (uint64_t)size);
            uint64_t advance = (uint64_t)(end_off - s_staging_head);
            if ((uint64_t)s_staging_frame_bytes + advance > (uint64_t)s_staging_cap) {
                return false;
            }
            s_staging_frame_bytes += (uint32_t)advance;
            *out_prev_head = s_staging_head;
            *out_end       = end_off;
            *out_ptr       = s_staging_base + (uint32_t)off;
            s_staging_head = end_off;
            s_staging_pending_live++;
            return true;
        }
        uintptr_t aligned0 = (base_addr + mask) & ~mask;
        uint64_t  off0     = (uint64_t)(aligned0 - base_addr);
        if (off0 + (uint64_t)size <= (uint64_t)s_staging_cap) {
            uint32_t end_off = (uint32_t)(off0 + (uint64_t)size);
            uint64_t advance = (uint64_t)(s_staging_cap - s_staging_head) + (uint64_t)end_off;
            if ((uint64_t)s_staging_frame_bytes + advance > (uint64_t)s_staging_cap) {
                return false;
            }
            s_staging_frame_bytes += (uint32_t)advance;
            *out_prev_head = s_staging_head;
            *out_end       = end_off;
            *out_ptr       = s_staging_base + (uint32_t)off0;
            s_staging_tail = 0u;
            s_staging_head = end_off;
            s_staging_pending_live++;
            return true;
        }
        return false;
    }

    if (s_staging_head > s_staging_tail) {
        // Live region is [s_staging_tail, s_staging_head); try forward in [s_staging_head, cap)
        uintptr_t cur     = base_addr + (uintptr_t)s_staging_head;
        uintptr_t aligned = (cur + mask) & ~mask;
        uint64_t  off     = (uint64_t)(aligned - base_addr);
        if (off + (uint64_t)size <= (uint64_t)s_staging_cap) {
            uint32_t end_off = (uint32_t)(off + (uint64_t)size);
            if (!g_gx2_is_real_wiiu) {
                uint64_t advance = (uint64_t)(end_off - s_staging_head);
                if ((uint64_t)s_staging_frame_bytes + advance > (uint64_t)s_staging_cap) {
                    return false;
                }
                s_staging_frame_bytes += (uint32_t)advance;
            }
            *out_prev_head = s_staging_head;
            *out_end       = end_off;
            *out_ptr       = s_staging_base + (uint32_t)off;
            s_staging_head = end_off;
            s_staging_pending_live++;
            return true;
        }
        // Otherwise wrap to offset 0 if [0, size) fits strictly before s_staging_tail
        uintptr_t aligned0 = (base_addr + mask) & ~mask;
        uint64_t  off0     = (uint64_t)(aligned0 - base_addr);
        if (off0 + (uint64_t)size <= (uint64_t)s_staging_tail) {
            uint32_t end_off = (uint32_t)(off0 + (uint64_t)size);
            if (!g_gx2_is_real_wiiu) {
                uint64_t advance = (uint64_t)(s_staging_cap - s_staging_head) + (uint64_t)end_off;
                if ((uint64_t)s_staging_frame_bytes + advance > (uint64_t)s_staging_cap) {
                    return false;
                }
                s_staging_frame_bytes += (uint32_t)advance;
            }
            *out_prev_head = s_staging_head;
            *out_end       = end_off;
            *out_ptr       = s_staging_base + (uint32_t)off0;
            s_staging_head = end_off;
            s_staging_pending_live++;
            return true;
        }
        return false;
    }

    // s_staging_head <= s_staging_tail (head == tail with has_live => full): free region is [head, tail)
    uintptr_t cur     = base_addr + (uintptr_t)s_staging_head;
    uintptr_t aligned = (cur + mask) & ~mask;
    uint64_t  off     = (uint64_t)(aligned - base_addr);
    if (off + (uint64_t)size <= (uint64_t)s_staging_tail) {
        uint32_t end_off = (uint32_t)(off + (uint64_t)size);
        if (!g_gx2_is_real_wiiu) {
            uint64_t advance = (uint64_t)(end_off - s_staging_head);
            if ((uint64_t)s_staging_frame_bytes + advance > (uint64_t)s_staging_cap) {
                return false;
            }
            s_staging_frame_bytes += (uint32_t)advance;
        }
        *out_prev_head = s_staging_head;
        *out_end       = end_off;
        *out_ptr       = s_staging_base + (uint32_t)off;
        s_staging_head = end_off;
        s_staging_pending_live++;
        return true;
    }
    return false;
}

static uint8_t *tex_staging_alloc_ex(uint32_t size, uint32_t align,
                                     bool *out_from_ring, uint32_t *out_ring_end,
                                     uint32_t *out_prev_head, bool allow_reclaim) {
    if (out_from_ring) *out_from_ring = false;
    if (out_ring_end)  *out_ring_end  = 0u;
    if (out_prev_head) *out_prev_head = 0u;
    if (size == 0u) return NULL;

    if (align < 256u) align = 256u;
    if ((align & (align - 1u)) != 0u) {
        uint32_t p = 256u;
        while (p < align && p < 0x80000000u) p <<= 1u;
        align = p;
    }

    if (!s_staging_base || size > s_staging_cap || align > s_staging_cap) {
        uint8_t *fb = (uint8_t *)tex_alloc_evictable_mem2(size, align);
        if (!fb && allow_reclaim) {
            gx2_tex_reclaim_mem2_for_alloc(size);
            fb = (uint8_t *)tex_alloc_evictable_mem2(size, align);
        }
        if (!fb && wiiu_mem2_movie_is_draining()) {
            fb = (uint8_t *)wiiu_mem2_rt_alloc(size, align);
        }
        return fb;
    }

    uint8_t *ptr       = NULL;
    uint32_t ring_end  = 0u;
    uint32_t prev_head = 0u;

    if (tex_staging_try_alloc(size, align, &ptr, &ring_end, &prev_head)) {
        if (out_from_ring) *out_from_ring = true;
        if (out_ring_end)  *out_ring_end  = ring_end;
        if (out_prev_head) *out_prev_head = prev_head;
        return ptr;
    }

    // 1. Reap already-retired GPU staging slices (zero stall)
    tex_staging_reap();
    if (tex_staging_try_alloc(size, align, &ptr, &ring_end, &prev_head)) {
        if (out_from_ring) *out_from_ring = true;
        if (out_ring_end)  *out_ring_end  = ring_end;
        if (out_prev_head) *out_prev_head = prev_head;
        return ptr;
    }

    // On Cemu 2.6, if the current frame's monotonic ring budget cannot fit `size` even after
    // draining in-flight slices, skip stalling steps 2-3 and spill directly to fallback MEM2.
    bool cemu_frame_ring_exhausted = (!g_gx2_is_real_wiiu &&
                                      g_gx2.frame_count == s_staging_frame_id &&
                                      (uint64_t)s_staging_frame_bytes + (uint64_t)size > (uint64_t)s_staging_cap);

    // 2. Outside an active render pass, flush queued copies so their staging slices move to s_staging_ret
    if (!cemu_frame_ring_exhausted && !g_gx2.in_render_pass && s_pending_count > 0u) {
        gx2_tex_flush_pending_uploads();
        tex_staging_reap();
        if (tex_staging_try_alloc(size, align, &ptr, &ring_end, &prev_head)) {
            if (out_from_ring) *out_from_ring = true;
            if (out_ring_end)  *out_ring_end  = ring_end;
            if (out_prev_head) *out_prev_head = prev_head;
            return ptr;
        }
    }

    // 3. Outside an active render pass, wait for oldest in-flight GPU copies to retire
    // until sufficient ring space frees up (never GX2Flush/GX2WaitTimeStamp mid-pass!).
    if (!cemu_frame_ring_exhausted && !g_gx2.in_render_pass) {
        while (s_staging_ret_count > 0u) {
            OSTime oldest = s_staging_ret[s_staging_ret_head].retire_ts;
            if (g_gx2.initialized) {
                if (oldest > GX2GetLastSubmittedTimeStamp()) {
                    gx2_replay_flush_staged_cpu_to_gpu();
                    GX2Flush();
                }
                if (!gx2_wait_timestamp_bounded((uint64_t)oldest, GX2_WAIT_TS_DEFAULT_NS,
                                                GX2_WAIT_SITE_STAGING_ALLOC)) {
                    break;
                }
            }
            uint32_t before = s_staging_ret_count;
            tex_staging_reap();
            if (tex_staging_try_alloc(size, align, &ptr, &ring_end, &prev_head)) {
                if (out_from_ring) *out_from_ring = true;
                if (out_ring_end)  *out_ring_end  = ring_end;
                if (out_prev_head) *out_prev_head = prev_head;
                return ptr;
            }
            if (s_staging_ret_count == before) break;
        }
    }

    // 4. Fallback (e.g., huge upload burst inside active render pass): never fail or corrupt memory
    uint8_t *fb = (uint8_t *)tex_alloc_evictable_mem2(size, align);
    if (!fb && allow_reclaim) {
        gx2_tex_reclaim_mem2_for_alloc(size);
        fb = (uint8_t *)tex_alloc_evictable_mem2(size, align);
    }
    return fb;
}

static uint8_t *tex_staging_alloc(uint32_t size, uint32_t align,
                                  bool *out_from_ring, uint32_t *out_ring_end,
                                  uint32_t *out_prev_head) {
    return tex_staging_alloc_ex(size, align, out_from_ring, out_ring_end, out_prev_head, true);
}

static bool enqueue_copy(const PendingCopy *pc) {
    if (s_pending_count >= MAX_PENDING_COPIES) {
        // Never silently drop copies: if mid-pass, cleanly end/suspend the active render pass,
        // execute all pending surface copies outside the pass (which marks ctx_dirty and
        // invalidates replay shadow state so the next draw restores context/RTs cleanly),
        // and record the overflow flush anomaly.
        bool     was_in_pass = g_gx2.in_render_pass;
        uint32_t flushed_cnt = s_pending_count;
        if (was_in_pass) {
            gx2_replay_end_active_pass();
        }
        gx2_tex_flush_pending_uploads();
        if (was_in_pass) {
            gx2_replay_after_copy_surface(NULL);
        }
        gx2_telem_anom_add(ANOM_GPU_PENDING_FLUSH, 1u);
        gx2_telem_fdr_record(FDR_GPU_PENDING_COPY_FLUSH, FDR_SEV_WARN,
                             was_in_pass ? 1u : 0u, flushed_cnt, g_gx2.frame_count);
        if (s_pending_count >= MAX_PENDING_COPIES) {
            if (pc->staging_from_ring) {
                tex_staging_rollback(pc->staging_ring_prev_head);
            } else if (pc->staging_ptr) {
                gx2_tex_free_mem(pc->staging_ptr, false);
            }
            return false;
        }
    }
    s_pending[s_pending_count++] = *pc;
    return true;
}

void gx2_tex_flush_pending_uploads(void) {
    if (s_pending_count == 0) return;
    // Strictly outside active render passes!
    if (g_gx2.in_render_pass) return;

    if (g_gx2.initialized) {
        gx2_replay_flush_staged_cpu_to_gpu();
    }
    bool        any_staging   = false;
    bool        any_copy      = false;
    const void *first_dst_img = NULL;
    bool        multi_dst     = false;
    for (uint32_t i = 0; i < s_pending_count; i++) {
        PendingCopy *pc = &s_pending[i];
        if (pc->skipped) continue;
        if (pc->staging_ptr && pc->staging_size) {
            any_staging = true;
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, pc->staging_ptr, pc->staging_size);
        }
        if (pc->dst_surf && pc->dst_surf->image) {
            if (!any_copy) {
                first_dst_img = pc->dst_surf->image;
            } else if (pc->dst_surf->image != first_dst_img) {
                multi_dst = true;
            }
            any_copy = true;
            if (pc->has_rect) {
                GX2CopySurfaceEx(&pc->src_surf, pc->src_mip, pc->src_slice,
                                 pc->dst_surf, pc->dst_mip, pc->dst_slice,
                                 1u, &pc->src_rect, &pc->dst_point);
            } else {
                GX2CopySurface(&pc->src_surf, pc->src_mip, pc->src_slice,
                               pc->dst_surf, pc->dst_mip, pc->dst_slice);
            }
        }
        if (pc->mark_ready) {
            pc->mark_ready->ready              = true;
            pc->mark_ready->dirty_upload       = false;
            pc->mark_ready->cb_inval_dirty     = false;
            pc->mark_ready->cb_inval_mip_dirty = false;
            pc->mark_ready->db_inval_dirty     = false;
            gx2_tex_sync_fast_flags(pc->mark_ready);
            GX2InvalidateMode imode = pc->mark_ready->is_depth
                ? (GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE)
                : (GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE);
            // Emit CB/DB->TEX cache-coherency barrier BEFORE GX2Flush() so the GPU flushes
            // newly copied tiles and invalidates TC lines inside the same PM4 submission!
            if (pc->mark_ready->tex.surface.image && pc->mark_ready->tex.surface.imageSize) {
                GX2Invalidate(imode,
                              pc->mark_ready->tex.surface.image,
                              pc->mark_ready->tex.surface.imageSize);
            }
            if (pc->mark_ready->tex.surface.mipmaps && pc->mark_ready->tex.surface.mipmapSize) {
                GX2Invalidate(imode,
                              pc->mark_ready->tex.surface.mipmaps,
                              pc->mark_ready->tex.surface.mipmapSize);
            }
        }
    }

    // Never stall on GX2DrawDone(): GPU->GPU copies have no staging_ptr, ring-staged
    // buffers retire in strict FIFO order via s_staging_ret, and fallback heap staging
    // buffers retire via the zero-stall deferred-free ring. When staging copies were
    // issued, flush and record the exact GX2GetLastSubmittedTimeStamp() (never guess + 1).
    OSTime copy_ts = 0;
    if (any_staging && g_gx2.initialized) {
        gx2_replay_flush_staged_cpu_to_gpu();
        GX2Flush();
        copy_ts = GX2GetLastSubmittedTimeStamp();
    }
    for (uint32_t i = 0; i < s_pending_count; i++) {
        PendingCopy *pc = &s_pending[i];
        if (pc->staging_from_ring) {
            if (s_staging_pending_live > 0u) s_staging_pending_live--;
            tex_staging_push_retire(pc->staging_ring_end, pc->skipped ? 0 : copy_ts);
        } else if (pc->staging_ptr) {
            uint64_t min_frame = (!g_gx2_is_real_wiiu && !pc->skipped)
                ? (g_gx2.frame_count + 1ull) : 0ull;
            defer_free_ptr_ex(pc->staging_ptr, false, copy_ts, min_frame);
        }
    }
    s_pending_count = 0;
    if (any_copy) {
        // GX2CopySurface / GX2CopySurfaceEx detaches GX2ContextState and resets shader mode on
        // real HW: surgical gx2_replay_after_copy_surface() marks ctx_dirty + targets/vp/scissor/
        // FS/VS/PS and clears only copied dst texture slots while preserving UBO/VBO/SMP/FF caches!
        gx2_replay_after_copy_surface(multi_dst ? NULL : first_dst_img);
        g_gx2_upload_flush_gen++;
    }
}

void gx2_tex_queue_upload(NvnTexture *t, Gx2TexBackend *b) {
    if (!t || !b || !t->addr || !b->tex.surface.image) return;
    if (t->addr < GUEST_LO || t->addr >= GUEST_HI) {
        // Virtual GPU-only memory pool (e.g. DynamicTextureAllocator render target):
        // never CPU-backed; lives exclusively in Latte MEM1/MEM2 surfaces.
        // Return BEFORE clearing needs_initial_clear or bumping frame_tex_uploads so an
        // uninitialized GPU-only RT sampled before first render still clears cleanly!
        tex_promote_gpu_owned(t, b);
        b->ready        = true;
        b->dirty_upload = false;
        gx2_tex_sync_fast_flags(b);
        return;
    }
    b->needs_initial_clear = false;
    gx2_tex_sync_fast_flags(b);
    if (ptr_in_guest_arena(b->tex.surface.image)) {
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, b->tex.surface.image, b->tex.surface.imageSize);
        b->ready        = true;
        b->dirty_upload = false;
        gx2_tex_sync_fast_flags(b);
        return;
    }
    g_gx2.frame_tex_uploads++;
    const uint8_t *guest_src = (const uint8_t *)g_cptr(t->addr);

    // Check for offline pre-transcoded Wii U native tiled surface ('WGTX' header)
    if (le_ld32(guest_src) == WGTX_MAGIC) {
        uint32_t payload_off  = le_ld32(guest_src + 4);
        uint32_t payload_size = le_ld32(guest_src + 8);
        if (payload_size <= b->tex.surface.imageSize) {
            memcpy(b->tex.surface.image, guest_src + payload_off, payload_size);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, b->tex.surface.image, payload_size);
            b->ready        = true;
            b->dirty_upload = false;
            gx2_tex_sync_fast_flags(b);
            return;
        }
    }

    // Fallback: deswizzle Tegra block-linear (or copy pitch-linear) into LINEAR_ALIGNED staging
    // and enqueue GX2CopySurface -> tiled destination outside render pass!
    const FormatInfo *fi = t->layout.fmt ? t->layout.fmt : nvn_format_info(t->format);
    uint32_t bw  = fi->bw ? fi->bw : 1u;
    uint32_t bh  = fi->bh ? fi->bh : 1u;
    uint32_t bpb = fi->bpb ? fi->bpb : 4u;

    uint32_t layers = t->layout.layers ? t->layout.layers : 1u;
    uint32_t levels = b->levels ? b->levels : 1u;
    bool is_lin = NVN_TEX_LINEAR(t->flags);
    bool preconv_linear = is_lin && (t->packaged_layout || levels > 1u || layers > 1u || nvn_format_is_compressed(t->format) || t->stride == 0u);
    uint64_t layer_stride = tegra_layer_size(&t->layout);

    // Precompute linear mip/layer layout for pre-converted BNTX linear surfaces:
    // each mip is 64-byte aligned linearly, and multi-layer arrays are padded to 512 bytes.
    uint64_t lin_mip_off[16];
    uint64_t lin_layer_stride = 0;
    if (preconv_linear) {
        uint64_t cur = 0;
        for (uint32_t mip = 0; mip < levels && mip < 16u; mip++) {
            cur = (cur + 63ull) & ~63ull;
            lin_mip_off[mip] = cur;
            LevelLayout ll = tegra_level(&t->layout, mip);
            cur += (uint64_t)ll.wb * (uint64_t)ll.hb * (uint64_t)(ll.d ? ll.d : 1u) * (uint64_t)bpb;
        }
        lin_layer_stride = (layers > 1u) ? ((cur + 511ull) & ~511ull) : cur;
    }

    // If a non-RT UINT/SINT 16x4 or 32x4 texture was previously flipped to native LE
    // (e.g. by gx2_tex_upload_linear_region) and later dirtied via nvnTextureWriteTexels,
    // restore cpu_be WORD4.ENDIAN_SWAP before re-uploading BE staging bytes on real Wii U.
    if (g_gx2_is_real_wiiu && !b->is_rt && gx2_fmt_uses_cpu_be_swap(b->gx2_fmt) &&
        (((b->tex.regs[2] >> 12) & 3u) == 0u)) {
        gx2_init_texture_regs_exact(&b->tex, true);
        b->surf_gen = next_surf_gen();
    }

    bool is_3d      = (t->target == 2u);
    bool any_failed = false;

    // Precompute per-mip LevelLayout & LINEAR_ALIGNED GX2Surface once outside the layer loop
    // (cuts 6x-64x redundant GX2CalcSurfaceSizeAndAlignment calls on cubemaps & 2D texture arrays).
    LevelLayout ll_mips[16];
    GX2Surface  lin_mips[16];
    uint32_t precomp_levels = (levels < 16u) ? levels : 16u;
    for (uint32_t mip = 0u; mip < precomp_levels; mip++) {
        ll_mips[mip] = tegra_level(&t->layout, mip);
        memset(&lin_mips[mip], 0, sizeof lin_mips[mip]);
        lin_mips[mip].dim       = GX2_SURFACE_DIM_TEXTURE_2D;
        lin_mips[mip].width     = ll_mips[mip].w;
        lin_mips[mip].height    = ll_mips[mip].h;
        lin_mips[mip].depth     = 1;
        lin_mips[mip].mipLevels = 1;
        lin_mips[mip].format    = b->gx2_fmt;
        lin_mips[mip].aa        = GX2_AA_MODE1X;
        lin_mips[mip].use       = GX2_SURFACE_USE_TEXTURE;
        lin_mips[mip].tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
        GX2CalcSurfaceSizeAndAlignment(&lin_mips[mip]);
    }

    for (uint32_t layer = 0; layer < layers; layer++) {
        for (uint32_t mip = 0; mip < levels; mip++) {
            LevelLayout ll;
            GX2Surface  lin;
            if (mip < precomp_levels) {
                ll  = ll_mips[mip];
                lin = lin_mips[mip];
            } else {
                ll = tegra_level(&t->layout, mip);
                memset(&lin, 0, sizeof lin);
                lin.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
                lin.width     = ll.w;
                lin.height    = ll.h;
                lin.depth     = 1;
                lin.mipLevels = 1;
                lin.format    = b->gx2_fmt;
                lin.aa        = GX2_AA_MODE1X;
                lin.use       = GX2_SURFACE_USE_TEXTURE;
                lin.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
                GX2CalcSurfaceSizeAndAlignment(&lin);
            }
            uint32_t z_slices = (is_3d && ll.d > 1u) ? ll.d : 1u;

            uint32_t src_row_bytes = ll.wb * bpb;
            uint32_t dst_row_bytes = lin_surface_row_bytes(&lin, bw, ll.wb, ll.hb, bpb);
            uint32_t copy_bytes    = (src_row_bytes <= dst_row_bytes) ? src_row_bytes : dst_row_bytes;

            const uint8_t *mip_src = preconv_linear
                ? (guest_src + (uint64_t)layer * lin_layer_stride + (mip < 16u ? lin_mip_off[mip] : 0ull))
                : (guest_src + (uint64_t)layer * layer_stride + ll.offset);

            uint32_t stg_al = lin.alignment ? lin.alignment : 256u;
            if (stg_al < 256u) stg_al = 256u;

            for (uint32_t z = 0; z < z_slices; z++) {
                bool     staging_from_ring = false;
                uint32_t staging_ring_end  = 0u;
                uint32_t staging_prev_head = 0u;
                bool can_strip_no_reclaim = (g_gx2_is_real_wiiu && !is_3d && z_slices == 1u &&
                                             bw == 1u && bh == 1u && ll.hb > 64u &&
                                             lin.imageSize > (512u << 10));
                uint8_t *staging = tex_staging_alloc_ex(lin.imageSize,
                                                        stg_al,
                                                        &staging_from_ring,
                                                        &staging_ring_end,
                                                        &staging_prev_head,
                                                        !can_strip_no_reclaim);
                if (!staging) {
                    staging = (uint8_t *)wiiu_mem2_rt_alloc(lin.imageSize, stg_al);
                    staging_from_ring = false;
                }
                if (!staging) {
                    staging = (uint8_t *)wiiu_mem2_movie_alloc(lin.imageSize, stg_al);
                    staging_from_ring = false;
                }
                if (!staging) {
                    // Real Wii U ONLY (NEVER Cemu!): Cemu 2.6 has broken partial GX2CopySurfaceEx
                    // (matches :3680 and :4446). Stream 64-row strips on real HW if full staging missed.
                    if (g_gx2_is_real_wiiu && !is_3d && z_slices == 1u && bw == 1u && bh == 1u && ll.hb > 0u) {
                        const uint32_t strip_h = 64u;
                        for (uint32_t sy = 0u; sy < ll.hb; sy += strip_h) {
                            uint32_t sh = (ll.hb - sy < strip_h) ? (ll.hb - sy) : strip_h;
                            GX2Surface strip;
                            memset(&strip, 0, sizeof strip);
                            strip.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
                            strip.width     = ll.w;
                            strip.height    = sh;
                            strip.depth     = 1u;
                            strip.mipLevels = 1u;
                            strip.format    = b->gx2_fmt;
                            strip.aa        = GX2_AA_MODE1X;
                            strip.use       = GX2_SURFACE_USE_TEXTURE;
                            strip.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
                            GX2CalcSurfaceSizeAndAlignment(&strip);
                            uint32_t strip_al = strip.alignment ? strip.alignment : 256u;
                            if (strip_al < 256u) strip_al = 256u;

                            bool     s_from_ring = false;
                            uint32_t s_ring_end  = 0u;
                            uint32_t s_prev_head = 0u;
                            uint8_t *strip_buf   = NULL;
                            for (int attempt = 0; attempt < 2 && !strip_buf; attempt++) {
                                if (attempt == 1) {
                                    if (g_gx2.in_render_pass || s_pending_count == 0u) break;
                                    gx2_tex_flush_pending_uploads();
                                    if (g_gx2.initialized) {
                                        OSTime ts = GX2GetLastSubmittedTimeStamp();
                                        (void)gx2_wait_timestamp_bounded((uint64_t)ts, GX2_WAIT_TS_DEFAULT_NS,
                                                                         GX2_WAIT_SITE_STAGING_ALLOC);
                                    }
                                    gx2_tex_reap_deferred();
                                    tex_staging_reap();
                                }
                                strip_buf = tex_staging_alloc(strip.imageSize, strip_al,
                                                              &s_from_ring, &s_ring_end, &s_prev_head);
                                if (!strip_buf) {
                                    strip_buf = (uint8_t *)wiiu_mem2_rt_alloc(strip.imageSize, strip_al);
                                    s_from_ring = false;
                                }
                                if (!strip_buf) {
                                    strip_buf = (uint8_t *)wiiu_mem2_movie_alloc(strip.imageSize, strip_al);
                                    s_from_ring = false;
                                }
                                if (!strip_buf) {
                                    strip_buf = (uint8_t *)wiiu_mem2_alloc(strip.imageSize, strip_al);
                                    s_from_ring = false;
                                }
                            }
                            if (!strip_buf) {
                                any_failed = true;
                                break;
                            }
                            uint32_t s_dst_row    = lin_surface_row_bytes(&strip, 1u, ll.wb, sh, bpb);
                            uint32_t s_copy_bytes = (src_row_bytes <= s_dst_row) ? src_row_bytes : s_dst_row;
                            size_t   s_written    = (size_t)s_dst_row * (size_t)sh;
                            if (s_copy_bytes < s_dst_row) {
                                memset(strip_buf, 0, strip.imageSize);
                            } else if (s_written < (size_t)strip.imageSize) {
                                memset(strip_buf + s_written, 0, (size_t)strip.imageSize - s_written);
                            }
                            if (is_lin) {
                                uint32_t linear_stride = (!preconv_linear && mip == 0 && t->stride)
                                                       ? (uint32_t)t->stride : src_row_bytes;
                                for (uint32_t row = 0u; row < sh; row++) {
                                    memcpy(strip_buf + (size_t)row * s_dst_row,
                                           mip_src + (size_t)(sy + row) * linear_stride,
                                           s_copy_bytes);
                                }
                            } else {
                                tegra_deswizzle_region(mip_src, strip_buf, ll.wb, ll.hb, bpb,
                                                       ll.block_height_log2, ll.block_depth_log2,
                                                       0u, sy, 0u, ll.wb, sh, 1u, s_dst_row);
                            }
                            if (!g_gx2_is_real_wiiu || !b->is_rt) {
                                swap_tex_staging_le_to_be(strip_buf, s_copy_bytes, s_dst_row, sh, b->gx2_fmt);
                            }
                            strip.image = strip_buf;
                            PendingCopy pc;
                            memset(&pc, 0, sizeof pc);
                            pc.src_surf               = strip;
                            pc.staging_ptr            = strip_buf;
                            pc.staging_size           = strip.imageSize;
                            pc.staging_from_ring      = s_from_ring;
                            pc.staging_ring_end       = s_ring_end;
                            pc.staging_ring_prev_head = s_prev_head;
                            pc.dst_surf               = &b->tex.surface;
                            pc.src_mip                = 0u;
                            pc.src_slice              = 0u;
                            pc.dst_mip                = mip;
                            pc.dst_slice              = layer;
                            pc.has_rect               = true;
                            pc.src_rect.left          = 0;
                            pc.src_rect.top           = 0;
                            pc.src_rect.right         = (int32_t)ll.w;
                            pc.src_rect.bottom        = (int32_t)sh;
                            pc.dst_point.x            = 0;
                            pc.dst_point.y            = (int32_t)sy;
                            bool is_last_strip = (sy + sh >= ll.hb);
                            bool is_last = (layer + 1u == layers && mip + 1u == levels && is_last_strip);
                            pc.mark_ready = (!any_failed && is_last) ? b : NULL;
                            if (!enqueue_copy(&pc)) {
                                any_failed = true;
                                break;
                            }
                        }
                        continue;
                    }
                    any_failed = true;
                    continue;
                }
                bool full_row_overwrite = (copy_bytes == dst_row_bytes);
                size_t written_bytes = (size_t)dst_row_bytes * (size_t)ll.hb;
                if (!full_row_overwrite) {
                    memset(staging, 0, lin.imageSize);
                } else if (written_bytes < (size_t)lin.imageSize) {
                    memset(staging + written_bytes, 0, (size_t)lin.imageSize - written_bytes);
                }
                lin.image = staging;

                if (is_lin) {
                    uint32_t linear_stride = (!preconv_linear && mip == 0 && t->stride)
                                           ? (uint32_t)t->stride : src_row_bytes;
                    const uint8_t *zsrc = mip_src + (size_t)z * (size_t)ll.hb * (size_t)linear_stride;
                    for (uint32_t y = 0; y < ll.hb; y++) {
                        memcpy(staging + (size_t)y * dst_row_bytes,
                               zsrc + (size_t)y * linear_stride, copy_bytes);
                    }
                } else if (z_slices > 1u) {
                    tegra_deswizzle_region(mip_src, staging, ll.wb, ll.hb, bpb,
                                           ll.block_height_log2, ll.block_depth_log2,
                                           0u, 0u, z, ll.wb, ll.hb, 1u, dst_row_bytes);
                } else {
                    tegra_deswizzle_strided(mip_src, staging, ll.wb, ll.hb, 1u, bpb,
                                            ll.block_height_log2, ll.block_depth_log2,
                                            dst_row_bytes, (size_t)dst_row_bytes * (size_t)ll.hb);
                }

                if (!g_gx2_is_real_wiiu || !b->is_rt) {
                    swap_tex_staging_le_to_be(staging, copy_bytes, dst_row_bytes, ll.hb, b->gx2_fmt);
                }

                PendingCopy pc;
                memset(&pc, 0, sizeof pc);
                pc.src_surf               = lin;
                pc.staging_ptr            = staging;
                pc.staging_size           = lin.imageSize;
                pc.staging_from_ring      = staging_from_ring;
                pc.staging_ring_end       = staging_ring_end;
                pc.staging_ring_prev_head = staging_prev_head;
                pc.dst_surf               = &b->tex.surface;
                pc.src_mip                = 0;
                pc.src_slice              = 0;
                pc.dst_mip                = mip;
                pc.dst_slice              = is_3d ? z : layer;
                bool is_last = (layer + 1u == layers && mip + 1u == levels && z + 1u == z_slices);
                pc.mark_ready = (!any_failed && is_last) ? b : NULL;
                if (!enqueue_copy(&pc)) {
                    any_failed = true;
                }
            }
        }
    }
    if (any_failed) {
        b->dirty_upload = true;
        gx2_tex_sync_fast_flags(b);
        retry_upload_record(t, b);
        static uint32_t s_upload_fail_logs = 0u;
        if (s_upload_fail_logs < 32u || (s_upload_fail_logs % 64u) == 0u) {
            LOG("[gx2/tex] upload incomplete for %ux%u fmt=0x%x mips=%u layers=%u (in_pass=%d pending=%u mem2_free=%zu KiB) — will retry\n",
                b->width, b->height, t->format, levels, layers,
                g_gx2.in_render_pass ? 1 : 0, (unsigned)s_pending_count,
                wiiu_mem2_free_bytes() >> 10);
        }
        s_upload_fail_logs++;
    } else {
        retry_upload_forget_tex(t);
    }
    // Batch consecutive initial BFRES/BNTX uploads into a single GX2Flush() when outside a render pass:
    // execute_draw(), handle_set_render_targets(), handle_dispatch(), gx2_present(), and sync_on_owner()
    // all flush g_gx2_pending_uploads before GPU consumption; flush early only near s_pending[] capacity.
    if (!g_gx2.in_render_pass && s_pending_count >= (MAX_PENDING_COPIES - 2u)) {
        gx2_tex_flush_pending_uploads();
    }
}

static inline void tex_flush_lazy_rt_inval(Gx2TexBackend *b) {
    if (!b) return;
    if (b->cb_inval_dirty) {
        if (b->tex.surface.image && b->tex.surface.imageSize) {
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          b->tex.surface.image, b->tex.surface.imageSize);
        }
        if (b->cb_inval_mip_dirty && b->tex.surface.mipmaps && b->tex.surface.mipmapSize) {
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          b->tex.surface.mipmaps, b->tex.surface.mipmapSize);
        }
        b->cb_inval_dirty     = false;
        b->cb_inval_mip_dirty = false;
        gx2_tex_sync_fast_flags(b);
    }
    if (b->db_inval_dirty) {
        if (b->tex.surface.image && b->tex.surface.imageSize) {
            GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          b->tex.surface.image, b->tex.surface.imageSize);
        }
        if (b->tex.surface.mipmaps && b->tex.surface.mipmapSize) {
            GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          b->tex.surface.mipmaps, b->tex.surface.mipmapSize);
        }
        b->db_inval_dirty = false;
        gx2_tex_sync_fast_flags(b);
    }
}

void gx2_tex_upload_linear_region(NvnTexture *dst_tex, const uint8_t *src_bytes,
                                  uint32_t src_row_pitch, uint32_t x, uint32_t y,
                                  uint32_t w, uint32_t h, uint32_t mip, uint32_t slice) {
    if (!dst_tex || !src_bytes || w == 0 || h == 0) return;
    Gx2TexBackend *b = gx2_tex_get_or_create(dst_tex, false);
    if (!b || !b->tex.surface.image) return;
    const FormatInfo *fi = dst_tex->layout.fmt ? dst_tex->layout.fmt : nvn_format_info(dst_tex->format);
    uint32_t bw     = fi->bw ? fi->bw : 1u;
    uint32_t bh     = fi->bh ? fi->bh : 1u;
    uint32_t bpb    = fi->bpb ? fi->bpb : 4u;
    uint32_t raw_wb = (w + bw - 1u) / bw;
    if (src_row_pitch == 0) src_row_pitch = raw_wb * bpb;

    uint32_t mip_w = b->width  >> mip; if (!mip_w) mip_w = 1u;
    uint32_t mip_h = b->height >> mip; if (!mip_h) mip_h = 1u;
    uint32_t cw = (x < mip_w) ? ((w > mip_w - x) ? (mip_w - x) : w) : 0u;
    uint32_t ch = (y < mip_h) ? ((h > mip_h - y) ? (mip_h - y) : h) : 0u;
    if (cw == 0u || ch == 0u) return;
    bool is_partial = (x != 0u || y != 0u || cw < mip_w || ch < mip_h);
    uint32_t wb = (cw + bw - 1u) / bw;
    uint32_t hb = (ch + bh - 1u) / bh;

    // Zero-copy guest-arena linear texture: write directly into guest backing & flush CPU->TEX!
    if (ptr_in_guest_arena(b->tex.surface.image) && mip == 0u && slice == 0u) {
        uint32_t dst_stride = dst_tex->stride ? (uint32_t)dst_tex->stride : (b->width * bpb);
        uint64_t end_off = (dst_tex->addr - GUEST_LO) + (uint64_t)(y + ch) * (uint64_t)dst_stride;
        if (end_off <= (uint64_t)g_guest_arena_size) {
            uint8_t *dst_base = (uint8_t *)g_ptr(dst_tex->addr);
            uint32_t copy_w   = cw * bpb;
            for (uint32_t row = 0; row < ch; row++) {
                memcpy(dst_base + (size_t)(y + row) * dst_stride + (size_t)x * bpb,
                       src_bytes + (size_t)row * src_row_pitch, copy_w);
            }
            // CMD_COPY_BUFFER_TO_TEXTURE runs strictly outside any render pass: flush full
            // zero-copy linear surface immediately so Cemu Vulkan / Latte sees every new glyph!
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE,
                          b->tex.surface.image, b->tex.surface.imageSize);
            {
                bool coh = false;
                uint64_t gsz = b->guest_size ? b->guest_size : (uint64_t)b->tex.surface.imageSize;
                b->last_pool_gen = (uint64_t)gx2_guest_dirty_gen_at(dst_tex->addr, gsz, &coh);
            }
            if (is_font_atlas_surface(b) &&
                __atomic_load_n(&s_font_atlas_hook_active, __ATOMIC_ACQUIRE) != 0u) {
                linear_hash_check_and_update(dst_tex, b, 1ull, true);
            } else {
                linear_hash_check_and_update(dst_tex, b, hash_guest_linear_tex(dst_tex, b), true);
            }
            b->last_hash_frame = g_gx2.frame_count + 1ull;
            b->dirty_upload = false;
            b->ready        = true;
            gx2_tex_sync_fast_flags(b);
            __atomic_add_fetch(&g_gx2_tex_mut_gen, 1u, __ATOMIC_RELEASE);
            return;
        }
    }

    // Work around Cemu 2.6's broken partial GX2CopySurfaceEx: for linear CPU-backed mip 0 slice 0,
    // patch the sub-rect directly into guest backing and enqueue a full-mip GX2CopySurface upload!
    if (is_partial && NVN_TEX_LINEAR(dst_tex->flags) &&
        dst_tex->addr >= GUEST_LO && dst_tex->addr < GUEST_HI &&
        mip == 0u && slice == 0u) {
        uint32_t xb  = x / bw;
        uint32_t yb  = y / bh;
        uint32_t cwb = (cw + bw - 1u) / bw;
        uint32_t chb = (ch + bh - 1u) / bh;
        uint32_t full_wb    = (b->width + bw - 1u) / bw;
        uint32_t dst_stride = (!dst_tex->packaged_layout && dst_tex->stride) ? (uint32_t)dst_tex->stride : (full_wb * bpb);
        uint64_t end_off    = (dst_tex->addr - GUEST_LO) + (uint64_t)(yb + chb) * (uint64_t)dst_stride;
        if (end_off <= (uint64_t)g_guest_arena_size) {
            uint8_t *dst_base = (uint8_t *)g_ptr(dst_tex->addr);
            uint32_t copy_w   = cwb * bpb;
            for (uint32_t row = 0; row < chb; row++) {
                memcpy(dst_base + (size_t)(yb + row) * dst_stride + (size_t)xb * bpb,
                       src_bytes + (size_t)row * src_row_pitch, copy_w);
            }
            {
                bool coh = false;
                uint64_t gsz = b->guest_size ? b->guest_size : (uint64_t)b->tex.surface.imageSize;
                b->last_pool_gen = (uint64_t)gx2_guest_dirty_gen_at(dst_tex->addr, gsz, &coh);
            }
            linear_hash_check_and_update(dst_tex, b, hash_guest_linear_tex(dst_tex, b), true);
            b->last_hash_frame = g_gx2.frame_count + 1ull;
            gx2_tex_queue_upload(dst_tex, b);
            if (!g_gx2.in_render_pass) gx2_tex_flush_pending_uploads();
            return;
        }
    }

    // Flush any lazy initial clear / CB/DB caches before a partial GX2CopySurfaceEx overwrites a sub-rect
    // so surrounding texels written by prior GPU draws are visible in DRAM.
    if (!is_partial && mip == 0u && slice == 0u &&
        b->levels <= 1u && b->layers <= 1u && b->depth <= 1u) {
        b->needs_initial_clear = false;
        gx2_tex_sync_fast_flags(b);
    } else if (b->needs_initial_clear) {
        gx2_tex_ensure_initial_clear(b);
    }
    tex_flush_lazy_rt_inval(b);
    // FG2 Trap #1: Relocate out of Foreground Bucket BEFORE staging/upload promotes b->gpu_owned = true
    // so GPU-written textures (Passport photos, UI captures, dynamic atlases) never live in FG!
    // Promotion via tex_promote_gpu_owned() below subtracts the moved MEM2 bytes cleanly so
    // s_tracked_nonrt_mem2_bytes never drifts while early OOM returns remain accurately accounted.
    if (tex_be_any_fg(b)) {
        relocate_fg_backend_to_mem2_ex(b, false, dst_tex->tracked);
    }

    GX2Surface lin;
    memset(&lin, 0, sizeof lin);
    lin.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    lin.width     = cw;
    lin.height    = ch;
    lin.depth     = 1;
    lin.mipLevels = 1;
    lin.format    = b->gx2_fmt;
    lin.aa        = GX2_AA_MODE1X;
    lin.use       = GX2_SURFACE_USE_TEXTURE;
    lin.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&lin);

    // Zero-copy fast path for full-mip aligned linear uploads (e.g. MovieMgr 1280x720 Y /
    // 640x360 UV CMD_COPY_BUFFER_TO_TEXTURE from guest RAM): 0 KiB staging, 0 memcpy,
    // whole-surface GX2CopySurface compatible with both real Wii U and Cemu 2.6!
    if (!is_partial && mip == 0u && slice == 0u &&
        cw == b->width && ch == b->height &&
        !b->is_compressed && !b->is_depth && !gx2_fmt_uses_cpu_be_swap(b->gx2_fmt) &&
        !ptr_in_guest_arena(b->tex.surface.image) &&
        bpb > 0u && (uint64_t)lin.pitch * (uint64_t)bpb == (uint64_t)src_row_pitch &&
        lin.imageSize > 0u) {
        uint32_t lin_align = lin.alignment ? lin.alignment : 256u;
        bool aligned = (((uintptr_t)src_bytes & (uintptr_t)(lin_align - 1u)) == 0u);
        bool in_guest = ptr_in_guest_arena(src_bytes);
        bool bounds_ok = !in_guest ||
                         ((uintptr_t)src_bytes + (size_t)lin.imageSize <=
                          (uintptr_t)g_guest_arena + g_guest_arena_size);
        if (aligned && bounds_ok) {
            (void)gx2_tex_upload_linear_zerocopy(dst_tex, src_bytes, (size_t)lin.imageSize,
                                                 src_row_pitch, cw, ch);
            return;
        }
    }

    bool     staging_from_ring = false;
    uint32_t staging_ring_end  = 0u;
    uint32_t staging_prev_head = 0u;
    uint32_t stg_al = lin.alignment ? lin.alignment : 256u;
    if (stg_al < 256u) stg_al = 256u;
    uint8_t *staging = tex_staging_alloc(lin.imageSize,
                                         stg_al,
                                         &staging_from_ring,
                                         &staging_ring_end,
                                         &staging_prev_head);
    if (!staging) {
        // Coalescing mem2_rt transient fallback (e.g. during movie playback when s_staging_base
        // is temporarily released and general MEM2 is fragmented; defer_free_ptr routes rt_owns!).
        staging = (uint8_t *)wiiu_mem2_rt_alloc(lin.imageSize, stg_al);
        staging_from_ring = false;
    }
    if (!staging) {
        // Real Wii U ONLY (NEVER Cemu!): if full-surface staging failed, stream in 128-row
        // (~160 KiB) strips via GX2CopySurfaceEx so linear uploads can never fail on real HW.
        if (g_gx2_is_real_wiiu && !b->is_compressed && bw == 1u && bh == 1u && ch > 0u) {
            uint32_t strip_h = (ch > 128u) ? 128u : ch;
            GX2Surface strip;
            memset(&strip, 0, sizeof strip);
            strip.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
            strip.width     = cw;
            strip.height    = strip_h;
            strip.depth     = 1u;
            strip.mipLevels = 1u;
            strip.format    = b->gx2_fmt;
            strip.aa        = GX2_AA_MODE1X;
            strip.use       = GX2_SURFACE_USE_TEXTURE;
            strip.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
            GX2CalcSurfaceSizeAndAlignment(&strip);
            uint32_t strip_al = strip.alignment ? strip.alignment : 256u;
            if (strip_al < 256u) strip_al = 256u;
            uint8_t *strip_buf = (uint8_t *)wiiu_mem2_rt_alloc(strip.imageSize, strip_al);
            if (!strip_buf) {
                strip_buf = (uint8_t *)wiiu_mem2_movie_alloc(strip.imageSize, strip_al);
            }
            if (!strip_buf) {
                strip_buf = (uint8_t *)wiiu_mem2_alloc(strip.imageSize, strip_al);
            }
            if (strip_buf) {
                if (g_gx2.in_render_pass) {
                    gx2_replay_end_active_pass();
                }
                if (s_pending_count > 0u) {
                    gx2_tex_flush_pending_uploads();
                }
                tex_promote_gpu_owned(dst_tex, b);
                if (!b->is_rt && gx2_fmt_uses_cpu_be_swap(b->gx2_fmt) &&
                    (((b->tex.regs[2] >> 12) & 3u) != 0u)) {
                    gx2_init_texture_regs_exact(&b->tex, false);
                    b->surf_gen = next_surf_gen();
                }
                uint32_t s_dst_row = lin_surface_row_bytes(&strip, 1u, cw, strip_h, bpb);
                uint32_t s_copy_w  = cw * bpb;
                if (s_copy_w > s_dst_row) s_copy_w = s_dst_row;
                strip.image = strip_buf;
                for (uint32_t sy = 0u; sy < ch; sy += strip_h) {
                    uint32_t sh = (ch - sy < strip_h) ? (ch - sy) : strip_h;
                    if (sy > 0u) {
                        gx2_replay_flush_staged_cpu_to_gpu();
                        GX2Flush();
                        OSTime prev_ts = GX2GetLastSubmittedTimeStamp();
                        (void)gx2_wait_timestamp_bounded((uint64_t)prev_ts, GX2_WAIT_TS_DEFAULT_NS,
                                                         GX2_WAIT_SITE_STAGING_RET_CAP);
                    }
                    if (s_copy_w < s_dst_row || sh < strip_h) {
                        memset(strip_buf, 0, strip.imageSize);
                    }
                    for (uint32_t row = 0u; row < sh; row++) {
                        memcpy(strip_buf + (size_t)row * s_dst_row,
                               src_bytes + (size_t)(sy + row) * src_row_pitch,
                               s_copy_w);
                    }
                    GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, strip_buf, strip.imageSize);
                    GX2Rect  srect = { 0, 0, (int32_t)cw, (int32_t)sh };
                    GX2Point dpt   = { (int32_t)x, (int32_t)(y + sy) };
                    GX2CopySurfaceEx(&strip, 0u, 0u, &b->tex.surface, mip, slice, 1u, &srect, &dpt);
                }
                GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                              b->tex.surface.image, b->tex.surface.imageSize);
                b->ready              = true;
                b->is_zc_linear       = false;
                b->dirty_upload       = false;
                b->cb_inval_dirty     = false;
                b->cb_inval_mip_dirty = false;
                b->db_inval_dirty     = false;
                gx2_tex_sync_fast_flags(b);
                b->last_used_frame    = g_gx2.frame_count;
                gx2_replay_after_copy_surface(b->tex.surface.image);
                g_gx2.frame_tex_uploads++;
                g_gx2_upload_flush_gen++;
                gx2_replay_flush_staged_cpu_to_gpu();
                GX2Flush();
                OSTime final_ts = GX2GetLastSubmittedTimeStamp();
                b->last_used_ts = final_ts;
                defer_free_ptr(strip_buf, false, final_ts);
                return;
            }
        }
        static uint32_t s_linreg_oom_logs = 0u;
        if (s_linreg_oom_logs < 16u || (s_linreg_oom_logs % 64u) == 0u) {
            LOG("[gx2/tex] OOM staging linear_region %ux%u (sz=%u KiB) into %ux%u fmt=0x%x (mem2_free=%zu KiB)\n",
                w, h, (unsigned)(lin.imageSize >> 10), b->width, b->height, dst_tex->format,
                wiiu_mem2_free_bytes() >> 10);
        }
        s_linreg_oom_logs++;
        return;
    }
    lin.image = staging;
    uint32_t dst_row = lin_surface_row_bytes(&lin, bw, wb, hb, bpb);
    uint32_t copy_w  = wb * bpb;
    if (copy_w > dst_row) copy_w = dst_row;
    size_t written_bytes = (size_t)dst_row * (size_t)hb;
    if (copy_w < dst_row) {
        memset(staging, 0, lin.imageSize);
    } else if (written_bytes < (size_t)lin.imageSize) {
        memset(staging + written_bytes, 0, (size_t)lin.imageSize - written_bytes);
    }
    for (uint32_t row = 0; row < hb; row++) {
        memcpy(staging + (size_t)row * dst_row, src_bytes + (size_t)row * src_row_pitch, copy_w);
    }

    // Data was NOT mirrored into guest RAM (dst_tex->addr), so mark b->gpu_owned = true
    // unconditionally to prevent stale guest RAM from overwriting this upload on later binds.
    // Keep UINT16x4/UINT32x4 endianness consistent between staging bytes, b->tex, and views
    // (gx2_replay.c uses cpu_be = !tb->is_rt && !tb->gpu_owned): on real Wii U, keep native LE
    // (no BE swap) and clear ENDIAN_SWAP on b->tex; on Cemu 2.6, always BE-swap staging.
    tex_promote_gpu_owned(dst_tex, b);
    if (b->is_zc_linear) {
        b->is_zc_linear = false;
        gx2_tex_sync_fast_flags(b);
    }
    if (!g_gx2_is_real_wiiu) {
        swap_tex_staging_le_to_be(staging, copy_w, dst_row, hb, b->gx2_fmt);
    } else if (!b->is_rt && gx2_fmt_uses_cpu_be_swap(b->gx2_fmt) &&
               (((b->tex.regs[2] >> 12) & 3u) != 0u)) {
        gx2_init_texture_regs_exact(&b->tex, false);
        b->surf_gen = next_surf_gen();
    }

    PendingCopy pc;
    memset(&pc, 0, sizeof pc);
    pc.src_surf               = lin;
    pc.staging_ptr            = staging;
    pc.staging_size           = lin.imageSize;
    pc.staging_from_ring      = staging_from_ring;
    pc.staging_ring_end       = staging_ring_end;
    pc.staging_ring_prev_head = staging_prev_head;
    pc.dst_surf               = &b->tex.surface;
    pc.dst_mip                = mip;
    pc.dst_slice              = slice;
    if (is_partial) {
        pc.has_rect        = true;
        pc.src_rect.left   = 0;
        pc.src_rect.top    = 0;
        pc.src_rect.right  = (int32_t)cw;
        pc.src_rect.bottom = (int32_t)ch;
        pc.dst_point.x     = (int32_t)x;
        pc.dst_point.y     = (int32_t)y;
    }
    pc.mark_ready = b;
    if (!enqueue_copy(&pc)) {
        static uint32_t s_linreg_drop_logs = 0u;
        if (s_linreg_drop_logs < 16u || (s_linreg_drop_logs % 64u) == 0u) {
            LOG("[gx2/tex] dropped linear_region %ux%u into %ux%u fmt=0x%x (in_pass=%d pending=%u)\n",
                w, h, b->width, b->height, dst_tex->format,
                g_gx2.in_render_pass ? 1 : 0, (unsigned)s_pending_count);
        }
        s_linreg_drop_logs++;
    }
    if (!g_gx2.in_render_pass) gx2_tex_flush_pending_uploads();
}

uint64_t gx2_tex_upload_linear_zerocopy(NvnTexture *dst_tex, const void *src_bytes,
                                        size_t src_avail_bytes, uint32_t src_row_pitch,
                                        uint32_t w, uint32_t h) {
    if (!dst_tex || !src_bytes || w == 0u || h == 0u) return 0ull;
    Gx2TexBackend *b = gx2_tex_get_or_create(dst_tex, false);
    if (!b || !b->tex.surface.image) return 0ull;

    const FormatInfo *fi = dst_tex->layout.fmt ? dst_tex->layout.fmt : nvn_format_info(dst_tex->format);
    uint32_t bpb = (fi && fi->bpb) ? fi->bpb : 0u;

    GX2Surface lin;
    memset(&lin, 0, sizeof lin);
    lin.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    lin.width     = w;
    lin.height    = h;
    lin.depth     = 1u;
    lin.mipLevels = 1u;
    lin.format    = b->gx2_fmt;
    lin.aa        = GX2_AA_MODE1X;
    lin.use       = GX2_SURFACE_USE_TEXTURE;
    lin.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&lin);

    uint32_t lin_align = lin.alignment ? lin.alignment : 256u;
    bool align_ok = (((uintptr_t)src_bytes & (uintptr_t)(lin_align - 1u)) == 0u);
    bool pitch_ok = (bpb > 0u && (uint64_t)lin.pitch * (uint64_t)bpb == (uint64_t)src_row_pitch);
    bool size_ok  = (lin.imageSize > 0u && src_avail_bytes >= (size_t)lin.imageSize);
    bool fmt_ok   = (!b->is_compressed && !b->is_depth && !gx2_fmt_uses_cpu_be_swap(b->gx2_fmt));
    bool dim_ok   = (w == b->width && h == b->height && !ptr_in_guest_arena(b->tex.surface.image));

    if (!align_ok || !pitch_ok || !size_ok || !fmt_ok || !dim_ok) {
        static uint32_t s_zc_fb_logs = 0u;
        if (s_zc_fb_logs < 8u) {
            s_zc_fb_logs++;
            LOG("[gx2/tex] zero-copy linear fallback %ux%u fmt=0x%x (al=%d/%u pitch=%d/%u*%u!=%u sz=%d/%zu<%u fmt=%d dim=%d)\n",
                (unsigned)w, (unsigned)h, (unsigned)dst_tex->format,
                align_ok ? 1 : 0, (unsigned)lin_align,
                pitch_ok ? 1 : 0, (unsigned)lin.pitch, (unsigned)bpb, (unsigned)src_row_pitch,
                size_ok ? 1 : 0, src_avail_bytes, (unsigned)lin.imageSize,
                fmt_ok ? 1 : 0, dim_ok ? 1 : 0);
        }
        gx2_tex_upload_linear_region(dst_tex, (const uint8_t *)src_bytes, src_row_pitch,
                                     0u, 0u, w, h, 0u, 0u);
        return g_gx2.initialized ? (uint64_t)GX2GetLastSubmittedTimeStamp() : 0ull;
    }

    if (g_gx2.in_render_pass) {
        gx2_replay_end_active_pass();
    }
    if (s_pending_count > 0u) {
        gx2_tex_flush_pending_uploads();
    }
    b->needs_initial_clear = false;
    gx2_tex_sync_fast_flags(b);
    tex_flush_lazy_rt_inval(b);
    tex_promote_gpu_owned(dst_tex, b);

    if (g_gx2.initialized) {
        gx2_replay_flush_staged_cpu_to_gpu();
    }
    lin.image = (void *)(uintptr_t)src_bytes;
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, lin.image, lin.imageSize);
    GX2CopySurface(&lin, 0u, 0u, &b->tex.surface, 0u, 0u);
    GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                  b->tex.surface.image, b->tex.surface.imageSize);

    b->gpu_owned          = true;
    b->is_zc_linear       = false;
    b->ready              = true;
    b->dirty_upload       = false;
    b->cb_inval_dirty     = false;
    b->cb_inval_mip_dirty = false;
    b->db_inval_dirty     = false;
    gx2_tex_sync_fast_flags(b);
    b->last_used_frame    = g_gx2.frame_count;
    gx2_replay_after_copy_surface(b->tex.surface.image);
    g_gx2.frame_tex_uploads++;
    g_gx2_upload_flush_gen++;
    gx2_replay_flush_staged_cpu_to_gpu();
    GX2Flush();
    OSTime ts = GX2GetLastSubmittedTimeStamp();
    b->last_used_ts = ts;
    return (uint64_t)ts;
}

static inline uint32_t readback_gx2_fmt_bpb(GX2SurfaceFormat fmt, uint32_t fallback_bpb) {
    switch (fmt) {
    case GX2_SURFACE_FORMAT_UNORM_R8:
    case GX2_SURFACE_FORMAT_SNORM_R8:
    case GX2_SURFACE_FORMAT_UINT_R8:
    case GX2_SURFACE_FORMAT_SINT_R8:
        return 1u;
    case GX2_SURFACE_FORMAT_FLOAT_R16:
    case GX2_SURFACE_FORMAT_UNORM_R16:
    case GX2_SURFACE_FORMAT_SNORM_R16:
    case GX2_SURFACE_FORMAT_UINT_R16:
    case GX2_SURFACE_FORMAT_SINT_R16:
    case GX2_SURFACE_FORMAT_UNORM_R8_G8:
    case GX2_SURFACE_FORMAT_SNORM_R8_G8:
    case GX2_SURFACE_FORMAT_UINT_R8_G8:
    case GX2_SURFACE_FORMAT_SINT_R8_G8:
    case GX2_SURFACE_FORMAT_UNORM_R4_G4_B4_A4:
    case GX2_SURFACE_FORMAT_UNORM_R5_G6_B5:
    case GX2_SURFACE_FORMAT_UNORM_R5_G5_B5_A1:
    case GX2_SURFACE_FORMAT_UNORM_A1_B5_G5_R5:
        return 2u;
    case GX2_SURFACE_FORMAT_FLOAT_R32:
    case GX2_SURFACE_FORMAT_UINT_R32:
    case GX2_SURFACE_FORMAT_SINT_R32:
    case GX2_SURFACE_FORMAT_FLOAT_R16_G16:
    case GX2_SURFACE_FORMAT_UNORM_R16_G16:
    case GX2_SURFACE_FORMAT_SNORM_R16_G16:
    case GX2_SURFACE_FORMAT_UINT_R16_G16:
    case GX2_SURFACE_FORMAT_SINT_R16_G16:
    case GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_SNORM_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_UINT_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_SINT_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_UNORM_R10_G10_B10_A2:
    case GX2_SURFACE_FORMAT_UINT_R10_G10_B10_A2:
    case GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10:
    case GX2_SURFACE_FORMAT_UNORM_R24_X8:
    case GX2_SURFACE_FORMAT_FLOAT_D24_S8:
        return 4u;
    case GX2_SURFACE_FORMAT_FLOAT_R32_G32:
    case GX2_SURFACE_FORMAT_UINT_R32_G32:
    case GX2_SURFACE_FORMAT_SINT_R32_G32:
    case GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_UNORM_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_SNORM_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_UINT_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_SINT_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_UNORM_BC1:
    case GX2_SURFACE_FORMAT_SRGB_BC1:
    case GX2_SURFACE_FORMAT_UNORM_BC4:
    case GX2_SURFACE_FORMAT_SNORM_BC4:
        return 8u;
    case GX2_SURFACE_FORMAT_FLOAT_R32_G32_B32_A32:
    case GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32:
    case GX2_SURFACE_FORMAT_SINT_R32_G32_B32_A32:
    case GX2_SURFACE_FORMAT_UNORM_BC2:
    case GX2_SURFACE_FORMAT_SRGB_BC2:
    case GX2_SURFACE_FORMAT_UNORM_BC3:
    case GX2_SURFACE_FORMAT_SRGB_BC3:
    case GX2_SURFACE_FORMAT_UNORM_BC5:
    case GX2_SURFACE_FORMAT_SNORM_BC5:
        return 16u;
    default:
        return fallback_bpb;
    }
}

static inline uint32_t readback_f16_to_f32_bits(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        if (mant == 0u) return sign;
        int32_t e = 127 - 15 + 1;
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            e--;
        }
        mant &= 0x03FFu;
        return sign | ((uint32_t)e << 23) | (mant << 13);
    }
    if (exp == 31u) {
        return sign | 0x7F800000u | (mant << 13);
    }
    return sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
}

static inline void readback_zero_dst(uint8_t *dst_bytes, uint32_t dst_row_pitch,
                                     uint32_t hb, uint32_t copy_bytes) {
    for (uint32_t row = 0u; row < hb; row++) {
        memset(dst_bytes + (size_t)row * dst_row_pitch, 0, copy_bytes);
    }
}

static void readback_convert_row_1to1(uint8_t *drow, const uint8_t *srow,
                                      uint32_t wb, uint32_t copy_bytes,
                                      uint32_t nvn_bpb, uint32_t gx2_bpb,
                                      GX2SurfaceFormat gx2_fmt,
                                      bool need_be_to_le_swap, bool swap_rb,
                                      bool alpha_one, bool is_f16_rt_downgrade) {
    if (gx2_bpb == nvn_bpb) {
        memcpy(drow, srow, copy_bytes);
        if (need_be_to_le_swap) {
            swap_tex_staging_le_to_be(drow, copy_bytes, copy_bytes, 1u, gx2_fmt);
        }
        if (nvn_bpb == 4u && (swap_rb || alpha_one)) {
            uint32_t npx = copy_bytes >> 2;
            for (uint32_t px = 0u; px < npx; px++) {
                uint8_t *p = drow + (size_t)px * 4u;
                if (swap_rb) {
                    uint8_t t0 = p[0];
                    p[0] = p[2];
                    p[2] = t0;
                }
                if (alpha_one) {
                    p[3] = 0xFFu;
                }
            }
        } else if (nvn_bpb == 8u && alpha_one) {
            uint32_t npx = copy_bytes >> 3;
            for (uint32_t px = 0u; px < npx; px++) {
                uint8_t *p = drow + (size_t)px * 8u;
                p[6] = 0x00u;
                p[7] = 0x3Cu; // 1.0f in IEEE-754 LE half-float
            }
        }
        return;
    }
    if (nvn_bpb == 3u && gx2_bpb == 4u) {
        uint32_t npx = copy_bytes / 3u;
        if (npx > wb) npx = wb;
        for (uint32_t px = 0u; px < npx; px++) {
            const uint8_t *sp = srow + (size_t)px * 4u;
            uint8_t       *dp = drow + (size_t)px * 3u;
            dp[0] = swap_rb ? sp[2] : sp[0];
            dp[1] = sp[1];
            dp[2] = swap_rb ? sp[0] : sp[2];
        }
        return;
    }
    if (is_f16_rt_downgrade && gx2_bpb * 2u == nvn_bpb && (gx2_bpb & 1u) == 0u) {
        uint32_t nch = gx2_bpb >> 1;
        uint32_t npx = copy_bytes / nvn_bpb;
        if (npx > wb) npx = wb;
        for (uint32_t px = 0u; px < npx; px++) {
            const uint8_t *sp = srow + (size_t)px * gx2_bpb;
            uint8_t       *dp = drow + (size_t)px * nvn_bpb;
            for (uint32_t ch = 0u; ch < nch; ch++) {
                uint32_t f32;
                if (alpha_one && ch == 3u) {
                    f32 = 0x3F800000u;
                } else {
                    uint16_t h16 = (uint16_t)sp[ch * 2u] | ((uint16_t)sp[ch * 2u + 1u] << 8);
                    f32 = readback_f16_to_f32_bits(h16);
                }
                dp[ch * 4u + 0u] = (uint8_t)(f32 & 0xFFu);
                dp[ch * 4u + 1u] = (uint8_t)((f32 >> 8) & 0xFFu);
                dp[ch * 4u + 2u] = (uint8_t)((f32 >> 16) & 0xFFu);
                dp[ch * 4u + 3u] = (uint8_t)((f32 >> 24) & 0xFFu);
            }
        }
        return;
    }
    uint32_t npx  = copy_bytes / nvn_bpb;
    if (npx > wb) npx = wb;
    uint32_t minb = (gx2_bpb < nvn_bpb) ? gx2_bpb : nvn_bpb;
    for (uint32_t px = 0u; px < npx; px++) {
        uint8_t *dp = drow + (size_t)px * nvn_bpb;
        memcpy(dp, srow + (size_t)px * gx2_bpb, minb);
        if (minb < nvn_bpb) memset(dp + minb, 0, nvn_bpb - minb);
    }
}

static void readback_resample_strip(const uint8_t *buf, uint32_t src_row_stride,
                                    uint32_t sw, uint32_t sh,
                                    uint32_t strip_y0, uint32_t strip_sh,
                                    uint8_t *dst_bytes, uint32_t dst_row_pitch,
                                    uint32_t cw, uint32_t ch, uint32_t copy_bytes,
                                    uint32_t nvn_bpb, uint32_t gx2_bpb,
                                    GX2SurfaceFormat gx2_fmt,
                                    bool need_be_to_le_swap, bool swap_rb,
                                    bool alpha_one, bool is_f16_rt_downgrade,
                                    uint32_t *io_next_dy) {
    bool is_rgba8_bilerp = (gx2_fmt == GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8 ||
                            gx2_fmt == GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8) &&
                           gx2_bpb == 4u && (nvn_bpb == 4u || nvn_bpb == 3u);
    uint32_t max_dx = copy_bytes / nvn_bpb;
    if (max_dx > cw) max_dx = cw;
    int64_t max_fy = (int64_t)(sh - 1u) * 256;
    int64_t max_fx = (int64_t)(sw - 1u) * 256;

    uint32_t dy = *io_next_dy;
    for (; dy < ch; dy++) {
        int64_t fy256 = (int64_t)(((uint64_t)(2u * dy + 1u) * (uint64_t)sh * 256ull) /
                                  (uint64_t)(2u * ch)) - 128;
        if (fy256 < 0) fy256 = 0;
        if (fy256 > max_fy) fy256 = max_fy;
        uint32_t sy_i = (uint32_t)(fy256 >> 8);
        if (sy_i >= strip_y0 + strip_sh) break;
        if (sy_i < strip_y0) continue;

        uint32_t ly0 = sy_i - strip_y0;
        uint8_t *drow = dst_bytes + (size_t)dy * dst_row_pitch;

        if (is_rgba8_bilerp) {
            uint32_t ly1 = (ly0 + 1u < strip_sh) ? (ly0 + 1u) : ly0;
            uint32_t wy  = (uint32_t)(fy256 & 255);
            uint32_t iwy = 256u - wy;
            const uint8_t *r0 = buf + (size_t)ly0 * src_row_stride;
            const uint8_t *r1 = buf + (size_t)ly1 * src_row_stride;
            for (uint32_t dx = 0u; dx < max_dx; dx++) {
                int64_t fx256 = (int64_t)(((uint64_t)(2u * dx + 1u) * (uint64_t)sw * 256ull) /
                                          (uint64_t)(2u * cw)) - 128;
                if (fx256 < 0) fx256 = 0;
                if (fx256 > max_fx) fx256 = max_fx;
                uint32_t lx0 = (uint32_t)(fx256 >> 8);
                uint32_t lx1 = (lx0 + 1u < sw) ? (lx0 + 1u) : lx0;
                uint32_t wx  = (uint32_t)(fx256 & 255);
                uint32_t iwx = 256u - wx;
                const uint8_t *p00 = r0 + (size_t)lx0 * 4u;
                const uint8_t *p10 = r0 + (size_t)lx1 * 4u;
                const uint8_t *p01 = r1 + (size_t)lx0 * 4u;
                const uint8_t *p11 = r1 + (size_t)lx1 * 4u;
                uint8_t c[4];
                for (uint32_t k = 0u; k < 4u; k++) {
                    uint32_t top = (uint32_t)p00[k] * iwx + (uint32_t)p10[k] * wx;
                    uint32_t bot = (uint32_t)p01[k] * iwx + (uint32_t)p11[k] * wx;
                    c[k] = (uint8_t)((top * iwy + bot * wy + 32768u) >> 16);
                }
                if (swap_rb) {
                    uint8_t t0 = c[0];
                    c[0] = c[2];
                    c[2] = t0;
                }
                if (alpha_one) c[3] = 0xFFu;
                if (nvn_bpb == 4u) {
                    memcpy(drow + (size_t)dx * 4u, c, 4u);
                } else {
                    uint8_t *dp = drow + (size_t)dx * 3u;
                    dp[0] = c[0];
                    dp[1] = c[1];
                    dp[2] = c[2];
                }
            }
        } else {
            const uint8_t *srow = buf + (size_t)ly0 * src_row_stride;
            for (uint32_t dx = 0u; dx < max_dx; dx++) {
                uint32_t lx0 = (uint32_t)(((uint64_t)dx * (uint64_t)sw) / (uint64_t)cw);
                if (lx0 >= sw) lx0 = sw - 1u;
                readback_convert_row_1to1(drow + (size_t)dx * nvn_bpb,
                                          srow + (size_t)lx0 * gx2_bpb,
                                          1u, nvn_bpb, nvn_bpb, gx2_bpb, gx2_fmt,
                                          need_be_to_le_swap, swap_rb, alpha_one,
                                          is_f16_rt_downgrade);
            }
        }
    }
    *io_next_dy = dy;
}

typedef struct TexReadbackReq {
    NvnTexture *src_tex;
    uint8_t    *dst_bytes;
    uint32_t    dst_row_pitch;
    uint32_t    x, y, w, h, mip, slice;
} TexReadbackReq;

static void gx2_tex_readback_linear_region_on_owner(void *arg) {
    const TexReadbackReq *req = (const TexReadbackReq *)arg;
    NvnTexture *src_tex       = req->src_tex;
    uint8_t    *dst_bytes     = req->dst_bytes;
    uint32_t    dst_row_pitch = req->dst_row_pitch;
    uint32_t    x             = req->x;
    uint32_t    y             = req->y;
    uint32_t    w             = req->w;
    uint32_t    h             = req->h;
    uint32_t    mip           = req->mip;
    uint32_t    slice         = req->slice;

    if (!src_tex || !dst_bytes || w == 0u || h == 0u) return;

    const FormatInfo *fi = src_tex->layout.fmt ? src_tex->layout.fmt : nvn_format_info(src_tex->format);
    uint32_t bw      = (fi && fi->bw)  ? fi->bw  : 1u;
    uint32_t bh      = (fi && fi->bh)  ? fi->bh  : 1u;
    uint32_t nvn_bpb = (fi && fi->bpb) ? fi->bpb : 4u;

    uint32_t lmip_w = src_tex->width  >> mip; if (!lmip_w) lmip_w = 1u;
    uint32_t lmip_h = src_tex->height >> mip; if (!lmip_h) lmip_h = 1u;
    uint32_t cw = (x < lmip_w) ? ((w > lmip_w - x) ? (lmip_w - x) : w) : 0u;
    uint32_t ch = (y < lmip_h) ? ((h > lmip_h - y) ? (lmip_h - y) : h) : 0u;
    if (cw == 0u || ch == 0u) return;

    uint32_t wb         = (cw + bw - 1u) / bw;
    uint32_t hb         = (ch + bh - 1u) / bh;
    uint32_t row_bytes  = wb * nvn_bpb;
    if (dst_row_pitch == 0u) dst_row_pitch = row_bytes;
    uint32_t copy_bytes = (row_bytes <= dst_row_pitch) ? row_bytes : dst_row_pitch;

    // 1. CPU-backed fast path: zero GPU stall when guest RAM is authoritative!
    // Never treat an unmaterialized RT-flagged/compressible texture or live s_color_rt_hash alias
    // as CPU-backed (forces GPU readback through gx2_tex_get_or_create -> alias resolution).
    Gx2TexBackend *existing_sb = (Gx2TexBackend *)src_tex->backend;
    bool maybe_gpu_alias = false;
    if (!existing_sb) {
        if ((src_tex->flags & (0x01u | 0x08u | 0x40u | 0x200u | NVN_TEX_HOST_WINDOW)) != 0u ||
            (!nvn_format_is_compressed(src_tex->format) && (src_tex->pool_flags & 0x80u) != 0u)) {
            maybe_gpu_alias = true;
        } else if (src_tex->addr >= GUEST_LO && src_tex->addr < GUEST_HI &&
                   !nvn_format_is_depth(src_tex->format) && !nvn_format_is_compressed(src_tex->format)) {
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            if (s_color_rt_hash_overflow == 0u && s_color_rt_hash_count <= COLOR_RT_HASH_MAX_LOAD) {
                uint32_t slot = color_rt_hash_slot(src_tex->addr);
                for (uint32_t p = 0u; p < COLOR_RT_HASH_CAP; p++) {
                    NvnTexture *st = s_color_rt_hash[(slot + p) & COLOR_RT_HASH_MASK];
                    if (!st) break;
                    if (st != src_tex && st->addr == src_tex->addr && st->backend) {
                        Gx2TexBackend *stb = (Gx2TexBackend *)st->backend;
                        if (stb->gpu_owned && stb->ready && stb->tex.surface.image) {
                            maybe_gpu_alias = true;
                            break;
                        }
                    }
                }
            } else {
                for (uint32_t i = s_tracked_tex_count; i > 0u; i--) {
                    NvnTexture *st = s_tracked_tex[i - 1u];
                    if (st && st != src_tex && st->addr == src_tex->addr && st->backend) {
                        Gx2TexBackend *stb = (Gx2TexBackend *)st->backend;
                        if (stb->gpu_owned && stb->ready && stb->tex.surface.image) {
                            maybe_gpu_alias = true;
                            break;
                        }
                    }
                }
            }
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        }
    }
    bool cpu_backed = ((!existing_sb && !maybe_gpu_alias) ||
                       (existing_sb && !existing_sb->is_rt && !existing_sb->gpu_owned)) &&
                      (src_tex->addr >= GUEST_LO && src_tex->addr < GUEST_HI);
    if (cpu_backed) {
        uint32_t max_levels = src_tex->layout.levels ? src_tex->layout.levels : 1u;
        uint32_t max_layers = src_tex->layout.layers ? src_tex->layout.layers : 1u;
        bool     is_3d      = (src_tex->target == 2u);
        if (mip >= max_levels) {
            readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
            return;
        }
        LevelLayout ll = tegra_level(&src_tex->layout, mip);
        uint32_t x0 = x / bw;
        uint32_t y0 = y / bh;
        if (x0 >= ll.wb || y0 >= ll.hb ||
            (is_3d ? (slice >= (ll.d ? ll.d : 1u)) : (slice >= max_layers))) {
            readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
            return;
        }
        uint32_t rwb = (wb > ll.wb - x0) ? (ll.wb - x0) : wb;
        uint32_t rhb = (hb > ll.hb - y0) ? (ll.hb - y0) : hb;
        uint32_t rcb = rwb * nvn_bpb;
        if (rcb > dst_row_pitch) rcb = dst_row_pitch;
        uint64_t base_off = src_tex->addr - GUEST_LO;
        const uint8_t *guest_base = (const uint8_t *)g_cptr(src_tex->addr);

        if (NVN_TEX_LINEAR(src_tex->flags)) {
            bool preconv_linear = (src_tex->packaged_layout || max_levels > 1u || max_layers > 1u ||
                                   nvn_format_is_compressed(src_tex->format) || src_tex->stride == 0ull);
            uint32_t src_row_pitch = (!preconv_linear && mip == 0u && src_tex->stride)
                                   ? (uint32_t)src_tex->stride : (ll.wb * nvn_bpb);
            uint64_t mip_off = 0ull;
            uint64_t layer_stride = (uint64_t)src_row_pitch * (uint64_t)ll.hb * (uint64_t)(ll.d ? ll.d : 1u);
            if (preconv_linear) {
                uint64_t cur = 0ull;
                for (uint32_t m = 0u; m < max_levels; m++) {
                    cur = (cur + 63ull) & ~63ull;
                    if (m == mip) mip_off = cur;
                    LevelLayout lm = tegra_level(&src_tex->layout, m);
                    cur += (uint64_t)lm.wb * (uint64_t)lm.hb * (uint64_t)(lm.d ? lm.d : 1u) * (uint64_t)nvn_bpb;
                }
                layer_stride = (max_layers > 1u) ? ((cur + 511ull) & ~511ull) : cur;
            }
            uint64_t zoff = is_3d
                ? (mip_off + (uint64_t)slice * (uint64_t)ll.hb * (uint64_t)src_row_pitch)
                : ((uint64_t)slice * layer_stride + mip_off);
            uint64_t last_end = base_off + zoff +
                                (uint64_t)(y0 + rhb - 1u) * (uint64_t)src_row_pitch +
                                (uint64_t)x0 * (uint64_t)nvn_bpb + (uint64_t)rcb;
            if (last_end <= (uint64_t)g_guest_arena_size) {
                const uint8_t *zsrc = guest_base + zoff;
                for (uint32_t row = 0u; row < rhb; row++) {
                    memcpy(dst_bytes + (size_t)row * dst_row_pitch,
                           zsrc + (size_t)(y0 + row) * src_row_pitch + (size_t)x0 * nvn_bpb,
                           rcb);
                }
            } else {
                readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
            }
        } else {
            uint64_t layer_stride = tegra_layer_size(&src_tex->layout);
            uint64_t mip_off      = is_3d ? ll.offset : ((uint64_t)slice * layer_stride + ll.offset);
            uint32_t gob_rows     = 8u << ll.block_height_log2;
            uint32_t gob_depth    = 1u << ll.block_depth_log2;
            uint64_t width_gobs   = ((uint64_t)ll.wb * (uint64_t)nvn_bpb + 63ull) / 64ull;
            uint32_t d_cnt        = is_3d ? (ll.d ? ll.d : 1u) : 1u;
            uint64_t level_bytes  = width_gobs * 512ull * (1ull << ll.block_height_log2) *
                                    (1ull << ll.block_depth_log2) *
                                    (((uint64_t)ll.hb + gob_rows - 1ull) / gob_rows) *
                                    (((uint64_t)d_cnt + gob_depth - 1ull) / gob_depth);
            if (base_off + mip_off + level_bytes <= (uint64_t)g_guest_arena_size) {
                tegra_deswizzle_region(guest_base + mip_off, dst_bytes, ll.wb, ll.hb, nvn_bpb,
                                       ll.block_height_log2, ll.block_depth_log2,
                                       x0, y0, is_3d ? slice : 0u, rwb, rhb, 1u, dst_row_pitch);
            } else {
                readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
            }
        }
        return;
    }

    // 2. GPU surface readback path
    if (!g_gx2.initialized) {
        readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
        return;
    }
    if (g_gx2.in_render_pass) {
        gx2_replay_end_active_pass();
    }
    if (s_pending_count > 0u) {
        gx2_tex_flush_pending_uploads();
    }
    Gx2TexBackend *sb = gx2_tex_get_or_create(src_tex, false);
    if (!sb || !sb->tex.surface.image) {
        readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
        return;
    }
    if (s_pending_count > 0u) {
        gx2_tex_flush_pending_uploads();
    }
    if (sb->needs_initial_clear) {
        readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
        return;
    }
    uint32_t sb_levels = sb->levels ? sb->levels : 1u;
    uint32_t sb_slices = (sb->tex.surface.dim == GX2_SURFACE_DIM_TEXTURE_3D)
                       ? ((sb->depth >> mip) ? (sb->depth >> mip) : 1u)
                       : (sb->layers ? sb->layers : 1u);
    if (mip >= sb_levels || slice >= sb_slices || (mip > 0u && !sb->tex.surface.mipmaps)) {
        readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
        return;
    }

    if (sb->is_depth && sb->db.hiZPtr && sb->db_needs_expand) {
        GX2ExpandDepthBuffer(&sb->db);
        sb->db_needs_expand = false;
        gx2_tex_sync_fast_flags(sb);
        gx2_replay_after_copy_surface(NULL);
    }
    tex_flush_lazy_rt_inval(sb);

    // Compute physical source sub-rect accounting for DRS and physical RT downscale (e.g. 1024x576 backing 1280x720)
    uint32_t pmip_w = sb->width  >> mip; if (!pmip_w) pmip_w = 1u;
    uint32_t pmip_h = sb->height >> mip; if (!pmip_h) pmip_h = 1u;
    bool drs_scaled  = (mip == 0u && drs_is_scaled(sb->drs_x, sb->drs_y));
    bool phys_scaled = (pmip_w != lmip_w || pmip_h != lmip_h);
    uint32_t sx = x, sy = y, sw = cw, sh = ch;
    if (drs_scaled || phys_scaled) {
        float scale_x = ((float)pmip_w / (float)lmip_w) * (drs_scaled ? sb->drs_x : 1.0f);
        float scale_y = ((float)pmip_h / (float)lmip_h) * (drs_scaled ? sb->drs_y : 1.0f);
        uint32_t sx0 = (uint32_t)((float)x * scale_x + 0.5f);
        uint32_t sy0 = (uint32_t)((float)y * scale_y + 0.5f);
        uint32_t sx1 = (uint32_t)((float)(x + cw) * scale_x + 0.5f);
        uint32_t sy1 = (uint32_t)((float)(y + ch) * scale_y + 0.5f);
        if (sx0 >= pmip_w) sx0 = pmip_w - 1u;
        if (sy0 >= pmip_h) sy0 = pmip_h - 1u;
        if (sx1 <= sx0) sx1 = sx0 + 1u;
        if (sy1 <= sy0) sy1 = sy0 + 1u;
        if (sx1 > pmip_w) sx1 = pmip_w;
        if (sy1 > pmip_h) sy1 = pmip_h;
        sx = sx0;
        sy = sy0;
        sw = sx1 - sx0;
        sh = sy1 - sy0;
    } else {
        if (sx >= pmip_w || sy >= pmip_h) {
            readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
            return;
        }
        if (sx + sw > pmip_w) sw = pmip_w - sx;
        if (sy + sh > pmip_h) sh = pmip_h - sy;
    }
    if (sw == 0u || sh == 0u) {
        readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
        return;
    }

    bool alpha_one = false;
    (void)gx2_format_from_nvn(src_tex->format, sb->is_rt, &alpha_one);
    bool     is_bgra            = (src_tex->format >= 0x98u && src_tex->format <= 0x9Bu);
    bool     swap_rb            = is_bgra && sb->is_rt;
    uint32_t gx2_bpb            = readback_gx2_fmt_bpb(sb->gx2_fmt, nvn_bpb);
    bool     is_f16_rt_downgrade = sb->is_rt &&
                                   (src_tex->format == 0x0Au || src_tex->format == 0x16u ||
                                    src_tex->format == 0x2Eu || src_tex->format == 0x76u);
    bool need_be_to_le_swap = false;
    if (gx2_fmt_uses_cpu_be_swap(sb->gx2_fmt)) {
        need_be_to_le_swap = (!g_gx2_is_real_wiiu)
                           ? true
                           : (((sb->tex.regs[2] >> 12) & 3u) != 0u);
    }

    GX2SurfaceUse lin_use = GX2_SURFACE_USE_TEXTURE | GX2_SURFACE_USE_COLOR_BUFFER;
    if (sb->is_depth && (sb->gx2_fmt == GX2_SURFACE_FORMAT_UNORM_R24_X8 ||
                         sb->gx2_fmt == GX2_SURFACE_FORMAT_FLOAT_D24_S8)) {
        lin_use = GX2_SURFACE_USE_TEXTURE | GX2_SURFACE_USE_DEPTH_BUFFER;
    }

    // Prefer full-mip GX2CopySurface on Cemu 2.6 (avoids Cemu's partial GX2CopySurfaceEx bugs)
    // and whenever reading the full 1:1 mip on real Wii U.
    bool full_1to1     = (sx == 0u && sy == 0u && sw == pmip_w && sh == pmip_h);
    bool use_full_copy = full_1to1 || !g_gx2_is_real_wiiu;
    uint32_t lin_w     = use_full_copy ? pmip_w : sw;
    uint32_t lin_h     = use_full_copy ? pmip_h : sh;
    uint32_t src_x_off = use_full_copy ? (sx / bw) : 0u;
    uint32_t src_y_off = use_full_copy ? (sy / bh) : 0u;

    GX2Surface lin;
    memset(&lin, 0, sizeof lin);
    lin.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    lin.width     = lin_w;
    lin.height    = lin_h;
    lin.depth     = 1u;
    lin.mipLevels = 1u;
    lin.format    = sb->gx2_fmt;
    lin.aa        = GX2_AA_MODE1X;
    lin.use       = lin_use;
    lin.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&lin);

    bool     staging_from_ring = false;
    uint32_t staging_ring_end  = 0u;
    uint32_t staging_prev_head = 0u;
    uint32_t stg_al = lin.alignment ? lin.alignment : 256u;
    if (stg_al < 256u) stg_al = 256u;
    uint8_t *staging = tex_staging_alloc(lin.imageSize, stg_al,
                                         &staging_from_ring,
                                         &staging_ring_end,
                                         &staging_prev_head);
    if (!staging) {
        staging = (uint8_t *)wiiu_mem2_rt_alloc(lin.imageSize, stg_al);
        staging_from_ring = false;
    }
    if (!staging) {
        staging = (uint8_t *)wiiu_mem2_movie_alloc(lin.imageSize, stg_al);
        staging_from_ring = false;
    }
    if (!staging) {
        staging = (uint8_t *)wiiu_mem2_alloc(lin.imageSize, stg_al);
        staging_from_ring = false;
    }

    // Real Wii U 64-row strip-streaming fallback if full-surface staging failed (e.g. 1280x720 = 3.6 MiB)
    bool     strip_mode = false;
    uint32_t strip_h    = sh;
    if (!staging && g_gx2_is_real_wiiu && !sb->is_compressed && bw == 1u && bh == 1u && sh > 0u) {
        strip_mode    = true;
        use_full_copy = false;
        src_x_off     = 0u;
        src_y_off     = 0u;
        strip_h       = (sh > 64u) ? 64u : sh;
        memset(&lin, 0, sizeof lin);
        lin.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
        lin.width     = sw;
        lin.height    = strip_h;
        lin.depth     = 1u;
        lin.mipLevels = 1u;
        lin.format    = sb->gx2_fmt;
        lin.aa        = GX2_AA_MODE1X;
        lin.use       = lin_use;
        lin.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
        GX2CalcSurfaceSizeAndAlignment(&lin);
        stg_al = lin.alignment ? lin.alignment : 256u;
        if (stg_al < 256u) stg_al = 256u;
        staging = tex_staging_alloc(lin.imageSize, stg_al,
                                    &staging_from_ring,
                                    &staging_ring_end,
                                    &staging_prev_head);
        if (!staging) {
            staging = (uint8_t *)wiiu_mem2_rt_alloc(lin.imageSize, stg_al);
            staging_from_ring = false;
        }
        if (!staging) {
            staging = (uint8_t *)wiiu_mem2_movie_alloc(lin.imageSize, stg_al);
            staging_from_ring = false;
        }
        if (!staging) {
            staging = (uint8_t *)wiiu_mem2_alloc(lin.imageSize, stg_al);
            staging_from_ring = false;
        }
    }

    if (!staging) {
        static uint32_t s_rb_oom_logs = 0u;
        if (s_rb_oom_logs < 16u || (s_rb_oom_logs % 64u) == 0u) {
            LOG("[gx2/tex] readback OOM %ux%u (sz=%u KiB) fmt=0x%x (mem2_free=%zu KiB)\n",
                (unsigned)sw, (unsigned)sh, (unsigned)(lin.imageSize >> 10),
                (unsigned)src_tex->format, wiiu_mem2_free_bytes() >> 10);
        }
        s_rb_oom_logs++;
        readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
        return;
    }

    lin.image = staging;
    uint32_t lin_wb = (lin.width + bw - 1u) / bw;
    uint32_t lin_hb = (lin.height + bh - 1u) / bh;
    uint32_t src_row_stride = lin_surface_row_bytes(&lin, bw, lin_wb, lin_hb, gx2_bpb);
    GX2InvalidateMode dst_inval = sb->is_depth
        ? (GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER)
        : GX2_INVALIDATE_MODE_COLOR_BUFFER;

    bool     need_resample = (bw == 1u && bh == 1u && (sw != cw || sh != ch));
    uint32_t next_dy       = 0u;
    OSTime   last_ts       = 0;
    bool     readback_ok   = true;

    for (uint32_t strip_y0 = 0u; strip_y0 < sh; strip_y0 += strip_h) {
        uint32_t cur_sh = (sh - strip_y0 < strip_h) ? (sh - strip_y0) : strip_h;

        // 1) Invalidate CPU + CB/DB caches on staging destination BEFORE GPU copy writes it
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU | dst_inval, staging, lin.imageSize);

        // 2) Copy GPU tiled surface -> linear staging
        if (use_full_copy) {
            GX2CopySurface(&sb->tex.surface, mip, slice, &lin, 0u, 0u);
        } else {
            GX2Rect  srect = { (int32_t)sx, (int32_t)(sy + strip_y0),
                               (int32_t)(sx + sw), (int32_t)(sy + strip_y0 + cur_sh) };
            GX2Point dpt   = { 0, 0 };
            GX2CopySurfaceEx(&sb->tex.surface, mip, slice, &lin, 0u, 0u, 1u, &srect, &dpt);
        }

        // 3) Flush GPU CB/DB write cache on staging into DRAM
        GX2Invalidate(dst_inval, staging, lin.imageSize);

        // 4) Restore GX2 replay shadow state, flush staged CPU->GPU, and kick PM4 ring
        gx2_replay_after_copy_surface(NULL);
        gx2_replay_flush_staged_cpu_to_gpu();
        GX2Flush();

        // 5) Wait bounded for GPU copy retirement
        last_ts = GX2GetLastSubmittedTimeStamp();
        if (!gx2_wait_timestamp_bounded((uint64_t)last_ts, GX2_WAIT_TS_DEFAULT_NS,
                                        GX2_WAIT_SITE_STAGING_ALLOC)) {
            readback_ok = false;
            break;
        }

        // 6) Invalidate Espresso PPC750CL L1/L2 D-cache so CPU reads fresh GPU-written DRAM!
#ifdef __WIIU__
        DCInvalidateRange(staging, lin.imageSize);
#endif

        // 7) Convert/copy (or resample for DRS/576p RT scale) into caller's dst_bytes
        const uint8_t *src_origin = staging + (size_t)src_y_off * src_row_stride +
                                    (size_t)src_x_off * gx2_bpb;
        if (need_resample) {
            readback_resample_strip(src_origin, src_row_stride, sw, sh,
                                    strip_y0, cur_sh,
                                    dst_bytes, dst_row_pitch,
                                    cw, ch, copy_bytes,
                                    nvn_bpb, gx2_bpb, sb->gx2_fmt,
                                    need_be_to_le_swap, swap_rb, alpha_one,
                                    is_f16_rt_downgrade, &next_dy);
        } else {
            uint32_t cur_hb = (cur_sh + bh - 1u) / bh;
            uint32_t dst_y0 = strip_y0 / bh;
            if (dst_y0 + cur_hb > hb) cur_hb = (dst_y0 < hb) ? (hb - dst_y0) : 0u;
            for (uint32_t row = 0u; row < cur_hb; row++) {
                readback_convert_row_1to1(dst_bytes + (size_t)(dst_y0 + row) * dst_row_pitch,
                                          src_origin + (size_t)row * src_row_stride,
                                          wb, copy_bytes, nvn_bpb, gx2_bpb, sb->gx2_fmt,
                                          need_be_to_le_swap, swap_rb, alpha_one,
                                          is_f16_rt_downgrade);
            }
        }
        if (!strip_mode) break;
    }

    // 8) Retire/free staging cleanly
    if (staging_from_ring) {
        if (s_staging_pending_live > 0u) s_staging_pending_live--;
        tex_staging_push_retire(staging_ring_end, last_ts);
    } else {
        uint64_t min_frame = (!g_gx2_is_real_wiiu) ? (g_gx2.frame_count + 1ull) : 0ull;
        defer_free_ptr_ex(staging, false, last_ts, min_frame);
    }
    if (!readback_ok) {
        readback_zero_dst(dst_bytes, dst_row_pitch, hb, copy_bytes);
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
}

void gx2_tex_readback_linear_region(NvnTexture *src_tex, uint8_t *dst_bytes,
                                    uint32_t dst_row_pitch, uint32_t x, uint32_t y,
                                    uint32_t w, uint32_t h, uint32_t mip, uint32_t slice) {
    if (!src_tex || !dst_bytes || w == 0u || h == 0u) return;
    TexReadbackReq req = {
        .src_tex       = src_tex,
        .dst_bytes     = dst_bytes,
        .dst_row_pitch = dst_row_pitch,
        .x             = x,
        .y             = y,
        .w             = w,
        .h             = h,
        .mip           = mip,
        .slice         = slice,
    };
    if (g_gx2.initialized && g_gx2.owner_thread && OSGetCurrentThread() != g_gx2.owner_thread) {
        if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) return;
        gx2_exec_on_owner(gx2_tex_readback_linear_region_on_owner, &req);
        return;
    }
    gx2_tex_readback_linear_region_on_owner(&req);
}

void gx2_tex_copy_surface_queued(NvnTexture *src_tex, uint32_t src_mip, uint32_t src_slice,
                                 NvnTexture *dst_tex, uint32_t dst_mip, uint32_t dst_slice) {
    if (!src_tex || !dst_tex) return;
    Gx2TexBackend *sb = gx2_tex_get_or_create(src_tex, false);
    Gx2TexBackend *db = gx2_tex_get_or_create(dst_tex, false);
    if (!sb || !db || !sb->tex.surface.image || !db->tex.surface.image) return;
    if (sb->needs_initial_clear) {
        gx2_tex_ensure_initial_clear(sb);
    }
    tex_flush_lazy_rt_inval(sb);

    bool full_single_mip = (src_mip == 0u && dst_mip == 0u &&
                            db->levels <= 1u &&
                            sb->width == db->width && sb->height == db->height);
    if (full_single_mip && dst_slice == 0u && db->layers <= 1u && db->depth <= 1u) {
        db->needs_initial_clear = false;
        gx2_tex_sync_fast_flags(db);
    } else if (db->needs_initial_clear) {
        gx2_tex_ensure_initial_clear(db);
    }
    tex_promote_gpu_owned(dst_tex, db);
    if (db->is_zc_linear) {
        linear_hash_forget(db);
        db->is_zc_linear = false;
        gx2_tex_sync_fast_flags(db);
    }

    PendingCopy pc;
    memset(&pc, 0, sizeof pc);
    pc.src_surf   = sb->tex.surface;
    pc.dst_surf   = &db->tex.surface;
    pc.src_mip    = src_mip;
    pc.src_slice  = src_slice;
    pc.dst_mip    = dst_mip;
    pc.dst_slice  = dst_slice;
    pc.mark_ready = db;
    if (full_single_mip) {
        gx2_tex_set_drs(db, sb->drs_x, sb->drs_y);
    } else {
        gx2_tex_set_drs(db, 1.0f, 1.0f);
    }
    enqueue_copy(&pc);
    if (!g_gx2.in_render_pass) gx2_tex_flush_pending_uploads();
}

void gx2_tex_copy_surface_region_queued(NvnTexture *src_tex, uint32_t src_mip, uint32_t src_slice,
                                        int32_t sx, int32_t sy, int32_t sw, int32_t sh,
                                        NvnTexture *dst_tex, uint32_t dst_mip, uint32_t dst_slice,
                                        int32_t dx, int32_t dy) {
    if (!src_tex || !dst_tex || sw <= 0 || sh <= 0) return;
    Gx2TexBackend *sb = gx2_tex_get_or_create(src_tex, false);
    Gx2TexBackend *db = gx2_tex_get_or_create(dst_tex, false);
    if (!sb || !db || !sb->tex.surface.image || !db->tex.surface.image) return;
    if (sb->needs_initial_clear) {
        gx2_tex_ensure_initial_clear(sb);
    }
    tex_flush_lazy_rt_inval(sb);
    tex_flush_lazy_rt_inval(db);

    uint32_t smip_w = sb->width  >> src_mip; if (!smip_w) smip_w = 1u;
    uint32_t smip_h = sb->height >> src_mip; if (!smip_h) smip_h = 1u;
    uint32_t dmip_w = db->width  >> dst_mip; if (!dmip_w) dmip_w = 1u;
    uint32_t dmip_h = db->height >> dst_mip; if (!dmip_h) dmip_h = 1u;

    if (sx < 0) { sw += sx; dx -= sx; sx = 0; }
    if (sy < 0) { sh += sy; dy -= sy; sy = 0; }
    if (dx < 0) { sw += dx; sx -= dx; dx = 0; }
    if (dy < 0) { sh += dy; sy -= dy; dy = 0; }
    if (sx + sw > (int32_t)smip_w) sw = (int32_t)smip_w - sx;
    if (sy + sh > (int32_t)smip_h) sh = (int32_t)smip_h - sy;
    if (dx + sw > (int32_t)dmip_w) sw = (int32_t)dmip_w - dx;
    if (dy + sh > (int32_t)dmip_h) sh = (int32_t)dmip_h - dy;
    if (sw <= 0 || sh <= 0) return;

    bool full_copy = (sx == 0 && sy == 0 && dx == 0 && dy == 0 &&
                      (uint32_t)sw == smip_w && (uint32_t)sh == smip_h &&
                      smip_w == dmip_w && smip_h == dmip_h);

    // When copying from a DRS-scaled mip 0 RT, scale source coordinates & dimensions into
    // the active rendered sub-rect so CopyTex never reads unrendered border pixels!
    if (src_mip == 0u && drs_is_scaled(sb->drs_x, sb->drs_y)) {
        int32_t sx0 = (int32_t)((float)sx * sb->drs_x + 0.5f);
        int32_t sy0 = (int32_t)((float)sy * sb->drs_y + 0.5f);
        int32_t sx1 = (int32_t)((float)(sx + sw) * sb->drs_x + 0.5f);
        int32_t sy1 = (int32_t)((float)(sy + sh) * sb->drs_y + 0.5f);
        sx = sx0;
        sy = sy0;
        sw = sx1 - sx0;
        sh = sy1 - sy0;
        if (sw <= 0) sw = 1;
        if (sh <= 0) sh = 1;
        if (sx + sw > (int32_t)smip_w) sw = (int32_t)smip_w - sx;
        if (sy + sh > (int32_t)smip_h) sh = (int32_t)smip_h - sy;
        if (dx + sw > (int32_t)dmip_w) sw = (int32_t)dmip_w - dx;
        if (dy + sh > (int32_t)dmip_h) sh = (int32_t)dmip_h - dy;
        if (sw <= 0 || sh <= 0) return;
    }
    tex_promote_gpu_owned(dst_tex, db);
    if (db->is_zc_linear) {
        linear_hash_forget(db);
        db->is_zc_linear = false;
        gx2_tex_sync_fast_flags(db);
    }

    PendingCopy pc;
    memset(&pc, 0, sizeof pc);
    pc.src_surf   = sb->tex.surface;
    pc.dst_surf   = &db->tex.surface;
    pc.src_mip    = src_mip;
    pc.src_slice  = src_slice;
    pc.dst_mip    = dst_mip;
    pc.dst_slice  = dst_slice;
    if (sx != 0 || sy != 0 || dx != 0 || dy != 0 ||
        (uint32_t)sw < smip_w || (uint32_t)sh < smip_h ||
        (uint32_t)sw < dmip_w || (uint32_t)sh < dmip_h) {
        pc.has_rect        = true;
        pc.src_rect.left   = sx;
        pc.src_rect.top    = sy;
        pc.src_rect.right  = sx + sw;
        pc.src_rect.bottom = sy + sh;
        pc.dst_point.x     = dx;
        pc.dst_point.y     = dy;
    }
    if (full_copy && !pc.has_rect && dst_mip == 0u && dst_slice == 0u &&
        db->levels <= 1u && db->layers <= 1u && db->depth <= 1u) {
        db->needs_initial_clear = false;
        gx2_tex_sync_fast_flags(db);
    } else if (db->needs_initial_clear) {
        gx2_tex_ensure_initial_clear(db);
    }
    if (full_copy && src_mip == 0u && dst_mip == 0u && db->levels <= 1u) {
        gx2_tex_set_drs(db, sb->drs_x, sb->drs_y);
    } else if (dst_mip == 0u) {
        gx2_tex_set_drs(db, 1.0f, 1.0f);
    }
    pc.mark_ready = db;
    enqueue_copy(&pc);
    if (!g_gx2.in_render_pass) gx2_tex_flush_pending_uploads();
}

// ================================================================== Texture & RT creation
static void try_repin_slot3_depth_on_owner(NvnTexture *t, Gx2TexBackend *b);

// Allocate a guest-backed non-RT texture surface from the Foreground Bucket (MEM_BASE_HEAP_FG)
// with dynamic 55% budget (capped at 16 MiB), 2 MiB free headroom, 2-zone head/tail packing,
// zero-stall FG LRU eviction, and epoch stamping. Returns NULL cleanly to fall back to MEM2.
static void *tex_alloc_fg_nonrt(size_t sz, size_t align, size_t extra_pending_fg, uint32_t *out_epoch) {
    if (out_epoch) *out_epoch = 0u;
    size_t budget = gx2_tex_fg_budget_bytes();
    if (budget == 0u || sz == 0u || extra_pending_fg > budget || sz > (budget - extra_pending_fg)) {
        return NULL;
    }
    size_t need_free = sz + (2u << 20);
    size_t cur_fg    = __atomic_load_n(&s_tracked_nonrt_fg_bytes, __ATOMIC_RELAXED);
    if (cur_fg + extra_pending_fg + sz > budget || wiiu_fg_free_bytes() < need_free) {
        if (g_gx2.initialized && s_deferred_free_count > 0u) {
            reap_deferred_ring_now(GX2GetRetiredTimeStamp(), false);
        }
        cur_fg = __atomic_load_n(&s_tracked_nonrt_fg_bytes, __ATOMIC_RELAXED);
        size_t target_fg = budget - extra_pending_fg - sz;
        if (cur_fg > target_fg || wiiu_fg_free_bytes() < need_free) {
            gx2_tex_evict_fg_lru_on_owner(target_fg, need_free);
        }
    }
    cur_fg = __atomic_load_n(&s_tracked_nonrt_fg_bytes, __ATOMIC_RELAXED);
    if (cur_fg + extra_pending_fg + sz > budget || wiiu_fg_free_bytes() < need_free) {
        return NULL;
    }
    uint32_t ep = wiiu_fg_epoch();
    void *p = tex_fg_raw_alloc(sz, align);
    if (!p && cur_fg > 0u) {
        // Fragmentation miss despite free >= need_free: evict oldest retired FG textures and retry once.
        size_t shrink = (sz > (512u << 10)) ? sz : (512u << 10);
        size_t target = (cur_fg > shrink) ? (cur_fg - shrink) : 0u;
        gx2_tex_evict_fg_lru_on_owner(target, need_free + shrink);
        cur_fg = __atomic_load_n(&s_tracked_nonrt_fg_bytes, __ATOMIC_RELAXED);
        if (cur_fg + extra_pending_fg + sz <= budget && wiiu_fg_free_bytes() >= need_free) {
            ep = wiiu_fg_epoch();
            p  = tex_fg_raw_alloc(sz, align);
        }
    }
    if (p) {
        uint32_t ep_after = wiiu_fg_epoch();
        if (ep_after != ep) {
            wiiu_fg_free_epoch(p, ep_after);
            return NULL;
        }
        if (out_epoch) *out_epoch = ep;
    }
    return p;
}

uint32_t gx2_guest_flush_cur_sub(void) {
    return __atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
}

Gx2TexBackend *gx2_tex_get_or_create(NvnTexture *t, bool for_rt) {
    if (!t) return NULL;
    Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
    if (b) {
        if (__builtin_expect(s_pinned_depth[3] == NULL && b->is_depth && !b->is_pinned_shadow &&
                             t->format == 0x34u && b->width == 1024u && b->height == 576u &&
                             !wiiu_mem2_movie_is_draining(), 0)) {
            try_repin_slot3_depth_on_owner(t, b);
        }
        bool new_frame     = (b->last_used_frame != g_gx2.frame_count);
        if (new_frame) {
            b->last_used_frame = g_gx2.frame_count;
            b->last_used_ts    = g_gx2.submit_ts_cache;
        }
        if (__builtin_expect(b->is_rt && b->ready && !b->dirty_upload, 1)) {
            return b;
        }
        uint32_t cur_sub = __atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
        uint64_t cur_hf  = g_gx2.frame_count + 1ull;
        if (!b->gpu_owned && ptr_in_guest_arena(b->tex.surface.image)) {
            uint32_t fgen       = __atomic_load_n(&s_font_atlas_write_gen, __ATOMIC_ACQUIRE);
            bool hook_active    = (__atomic_load_n(&s_font_atlas_hook_active, __ATOMIC_ACQUIRE) != 0u);
            bool is_font_atlas  = is_font_atlas_surface(b);
            bool is_hooked_font = (hook_active && is_font_atlas);
            bool need_flush = b->dirty_upload;
            if (!need_flush && g_gx2.frame_count <= 2ull &&
                (new_frame || b->last_zc_flush_sub != cur_sub)) {
                need_flush = true;
            } else if (is_hooked_font) {
                if (b->last_font_gen != fgen) {
                    need_flush = true;
                }
            } else if (!need_flush && b->last_hash_frame != cur_hf &&
                       t->addr >= GUEST_LO && t->addr < GUEST_HI) {
                bool coh = false;
                uint64_t gsz = b->guest_size ? b->guest_size : (uint64_t)b->tex.surface.imageSize;
                uint32_t dgen = gx2_guest_dirty_gen_at(t->addr, gsz, &coh);
                if (!coh && !is_font_atlas && b->last_hash_frame != 0ull &&
                    b->last_pool_gen == (uint64_t)dgen) {
                    b->last_hash_frame = cur_hf;
                } else {
                    uint64_t h = hash_guest_linear_tex(t, b);
                    b->last_pool_gen   = (uint64_t)dgen;
                    b->last_hash_frame = cur_hf;
                    if (linear_hash_check_and_update(t, b, h, false)) {
                        need_flush = true;
                    }
                }
            }
            if (need_flush) {
                bool font_gen_advanced = (is_hooked_font && b->last_font_gen != fgen);
                if (g_gx2.in_render_pass) {
                    gx2_replay_end_active_pass();
                }
                if (is_font_atlas) {
                    font_atlas_cemu_bump_nonce(b);
                }
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, b->tex.surface.image, b->tex.surface.imageSize);
                if (t->addr >= GUEST_LO && t->addr < GUEST_HI) {
                    bool coh = false;
                    uint64_t gsz = b->guest_size ? b->guest_size : (uint64_t)b->tex.surface.imageSize;
                    uint32_t dgen = gx2_guest_dirty_gen_at(t->addr, gsz, &coh);
                    b->last_pool_gen = (uint64_t)dgen;
                    if (!is_hooked_font && b->dirty_upload && b->last_hash_frame != cur_hf) {
                        linear_hash_check_and_update(t, b, hash_guest_linear_tex(t, b), true);
                        b->last_hash_frame = cur_hf;
                    }
                }
                if (font_gen_advanced) {
                    // Frame F invalidated here -> arm 1 remaining tail invalidation for frame F+1!
                    linear_hash_arm_font_tail(b, 1u, g_gx2.frame_count);
                }
                b->last_font_gen = fgen;
                b->dirty_upload  = false;
                gx2_tex_sync_fast_flags(b);
            }
            b->last_zc_flush_sub = cur_sub;
            return b;
        }
        if ((new_frame || b->last_zc_flush_sub != cur_sub) &&
            !for_rt && !b->is_rt && !b->gpu_owned && NVN_TEX_LINEAR(t->flags) &&
            t->addr >= GUEST_LO && t->addr < GUEST_HI) {
            b->last_zc_flush_sub = cur_sub;
            if (b->is_zc_linear && b->last_hash_frame != cur_hf) {
                bool coh = false;
                uint64_t gsz = b->guest_size ? b->guest_size : (uint64_t)b->tex.surface.imageSize;
                uint32_t dgen = gx2_guest_dirty_gen_at(t->addr, gsz, &coh);
                if (!coh && !is_font_atlas_surface(b) && b->last_hash_frame != 0ull &&
                    b->last_pool_gen == (uint64_t)dgen) {
                    b->last_hash_frame = cur_hf;
                } else {
                    uint64_t h = hash_guest_linear_tex(t, b);
                    b->last_pool_gen   = (uint64_t)dgen;
                    b->last_hash_frame = cur_hf;
                    if (linear_hash_check_and_update(t, b, h, false)) {
                        b->dirty_upload = true;
                        gx2_tex_sync_fast_flags(b);
                    }
                }
            }
        }
        if (b->dirty_upload && !b->gpu_owned && !for_rt) {
            if (!retry_upload_should_skip(t, g_gx2.frame_count, g_gx2.in_render_pass)) {
                gx2_tex_queue_upload(t, b);
            }
        }
        return b;
    }

    // Skip retrying textures in 30-frame OOM backoff so failed RTs never drain every frame
    if (oom_backoff_active(t, g_gx2.frame_count)) {
        return NULL;
    }

    // Reuse persistent MEM1 depth surfaces (slots 0..2: 512x512/768x768 D16 shadows;
    // slot 3: 1024x576 D32F main scene) across transient churn — ALWAYS
    // enforcing single-owner exclusivity so distinct depth maps never alias!
    uint32_t pslot_first = 0u, pslot_cnt = 0u;
    if (pinned_depth_slot_range(t, &pslot_first, &pslot_cnt)) {
        int  pslot_reuse = -1;
        bool was_unowned = false;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        for (uint32_t k = 0u; k < pslot_cnt; k++) {
            uint32_t ps = pslot_first + k;
            if (!s_pinned_depth[ps]) continue;
            if (s_pinned_depth[ps]->width != t->width || s_pinned_depth[ps]->height != t->height) continue;
            if (s_pinned_depth_owner[ps] == t || s_pinned_depth_owner[ps] == NULL) {
                was_unowned = (s_pinned_depth_owner[ps] == NULL);
                s_pinned_depth_owner[ps] = t;
                pslot_reuse = (int)ps;
                break;
            }
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (pslot_reuse >= 0) {
            Gx2TexBackend *pb = s_pinned_depth[pslot_reuse];
            if (pb->db_inval_dirty) {
                tex_flush_lazy_rt_inval(pb);
            }
            pb->last_used_frame = g_gx2.frame_count;
            pb->last_used_ts    = g_gx2.submit_ts_cache;
            gx2_tex_set_drs(pb, 1.0f, 1.0f);
            pb->cb_inval_dirty     = false;
            pb->cb_inval_mip_dirty = false;
            pb->db_inval_dirty     = false;
            pb->db_needs_expand    = false;
            if (was_unowned && pb->db.hiZPtr != NULL) {
                // New owner claiming a pinned HiZ depth buffer MUST clear HTILE via
                // GX2ClearDepthStencilEx before its first draw/sample!
                pb->needs_initial_clear = true;
            }
            gx2_tex_sync_fast_flags(pb);
            uint32_t want_cm = comp_map_from_nvn(t, false);
            if (pb->tex.compMap != want_cm) {
                pb->tex.compMap = want_cm;
                gx2_init_texture_regs_exact(&pb->tex, false);
                pb->surf_gen = next_surf_gen();
            }
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            t->backend       = pb;
            t->was_gpu_owned = true;
            t->was_rt        = true;
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
            return pb;
        }
    }

    uint32_t want_w      = t->width         ? t->width         : 1u;
    uint32_t want_h      = t->height        ? t->height        : 1u;
    uint32_t want_depth  = t->layout.depth  ? t->layout.depth  : 1u;
    uint32_t want_layers = t->layout.layers ? t->layout.layers : 1u;
    uint32_t want_levels = t->levels        ? t->levels        : 1u;
    if (want_levels > 13u) want_levels = 13u;

    // Detect guest-VA COLOR RT aliasing (e.g. eui::DynamicCapturePane::draw renders LCharaMakeCheekBtn
    // into T1, then agl::TextureData::setCompSel(R,G,B,ONE) calls nvnTextureInitialize creating
    // T2 at the exact same guest VA with backend==NULL and new swizzle). Strictly exclude depth,
    // compressed, and linear surfaces (real Latte GX2CopySurface cannot copy depth surfaces and hangs!),
    // and re-validate alias_src_t under s_tracked_lock AFTER allocation so reclaim cannot UAF src_b.
    NvnTexture    *alias_src_t   = NULL;
    Gx2TexBackend *alias_src_b   = NULL;
    void          *alias_src_img = NULL;
    bool           alias_is_rt   = false;
    float          alias_drs_x   = 1.0f;
    float          alias_drs_y   = 1.0f;
    if (t->addr != 0ull && !for_rt && !nvn_format_is_depth(t->format) && !nvn_format_is_compressed(t->format)) {
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        if (s_color_rt_hash_overflow == 0u && s_color_rt_hash_count <= COLOR_RT_HASH_MAX_LOAD) {
            if (s_color_rt_hash_count > 0u) {
                uint32_t slot     = color_rt_hash_slot(t->addr);
                int32_t  best_idx = -1;
                for (uint32_t p = 0u; p < COLOR_RT_HASH_CAP; p++) {
                    uint32_t idx = (slot + p) & COLOR_RT_HASH_MASK;
                    NvnTexture *src_t = s_color_rt_hash[idx];
                    if (src_t == NULL) break;
                    if (src_t == t || src_t->addr != t->addr) continue;
                    Gx2TexBackend *src_b = (Gx2TexBackend *)src_t->backend;
                    if (!src_b || !src_b->gpu_owned || !src_b->ready || !src_b->tex.surface.image) continue;
                    if (src_b->is_depth || src_b->is_compressed) continue;
                    if ((src_b->tex.surface.use & GX2_SURFACE_USE_COLOR_BUFFER) == 0u) continue;
                    if (src_b->tex.surface.tileMode == GX2_TILE_MODE_LINEAR_ALIGNED) continue;
                    if (want_levels > 1u && !src_b->tex.surface.mipmaps) continue;
                    if (src_b->width == want_w && src_b->height == want_h &&
                        src_b->depth == want_depth && src_b->nvn_fmt == t->format &&
                        src_b->levels == want_levels && src_b->layers == want_layers &&
                        src_t->target == t->target) {
                        if (src_t->tracked_idx >= best_idx) {
                            best_idx      = src_t->tracked_idx;
                            alias_src_t   = src_t;
                            alias_src_b   = src_b;
                            alias_src_img = src_b->tex.surface.image;
                            alias_is_rt   = src_b->is_rt;
                            alias_drs_x   = src_b->drs_x;
                            alias_drs_y   = src_b->drs_y;
                        }
                    }
                }
            }
        } else {
            for (uint32_t i = s_tracked_tex_count; i > 0u; i--) {
                NvnTexture *src_t = s_tracked_tex[i - 1u];
                if (!src_t || src_t == t || src_t->addr != t->addr) continue;
                Gx2TexBackend *src_b = (Gx2TexBackend *)src_t->backend;
                if (!src_b || !src_b->gpu_owned || !src_b->ready || !src_b->tex.surface.image) continue;
                if (src_b->is_depth || src_b->is_compressed) continue;
                if ((src_b->tex.surface.use & GX2_SURFACE_USE_COLOR_BUFFER) == 0u) continue;
                if (src_b->tex.surface.tileMode == GX2_TILE_MODE_LINEAR_ALIGNED) continue;
                if (want_levels > 1u && !src_b->tex.surface.mipmaps) continue;
                if (src_b->width == want_w && src_b->height == want_h &&
                    src_b->depth == want_depth && src_b->nvn_fmt == t->format &&
                    src_b->levels == want_levels && src_b->layers == want_layers &&
                    src_t->target == t->target) {
                    alias_src_t   = src_t;
                    alias_src_b   = src_b;
                    alias_src_img = src_b->tex.surface.image;
                    alias_is_rt   = src_b->is_rt;
                    alias_drs_x   = src_b->drs_x;
                    alias_drs_y   = src_b->drs_y;
                    break;
                }
            }
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
    }

    Gx2TexBackendAlloc *ba = (Gx2TexBackendAlloc *)calloc(1, sizeof *ba);
    b = ba ? &ba->base : NULL;
    if (!b) return NULL;
    b->fast_flags    = GX2_TEX_FF_NOT_READY;
    bool alpha_one = false;
    b->drs_x         = 1.0f;
    b->drs_y         = 1.0f;
    b->is_depth      = nvn_format_is_depth(t->format);
    b->is_compressed = nvn_format_is_compressed(t->format);
    // agl::TextureData::initialize sets 0x40 (LINEAR_RENDER_TARGET_BIT) on ALL AGL linear
    // textures (including MyDesign 32x32 slots in CPU_CACHED|GPU_CACHED pool_flags=0x24).
    // Do NOT promote CPU-writable 0x40 linear textures to RT when !for_rt (so they track
    // live CPU edits via is_zc_linear and avoid churning scarce RT pools; if later bound
    // as a real color RT, gx2_tex_ensure_color_target() upgrades them cleanly).
    bool skip_lin_rt_flag = false;
    if (!alias_src_b && !for_rt && !b->is_depth && !b->is_compressed && !t->was_rt &&
        ((t->flags & 0x40u) != 0u) &&
        ((t->flags & (0x01u | 0x08u | 0x200u | NVN_TEX_HOST_WINDOW)) == 0u) &&
        ((t->pool_flags & 0x80u) == 0u)) {
        int pf = (t->addr >= GUEST_LO && t->addr < GUEST_HI)
               ? nvn_pool_flags_at(t->addr) : (int)t->pool_flags;
        if (pf >= 0 && ((uint32_t)pf & 0x06u) != 0u) {
            skip_lin_rt_flag = true;
        }
    }
    uint32_t rt_flag_mask = skip_lin_rt_flag
                          ? (0x01u | 0x08u | 0x200u | NVN_TEX_HOST_WINDOW)
                          : (0x01u | 0x08u | 0x40u | 0x200u | NVN_TEX_HOST_WINDOW);
    b->is_rt         = alias_src_b
                     ? alias_is_rt
                     : (for_rt || t->was_rt || ((t->flags & rt_flag_mask) != 0u) ||
                        (!b->is_compressed && (t->pool_flags & 0x80u) != 0u) || b->is_depth);
    if (b->is_rt) {
        t->was_rt = true;
    }
    if (alias_src_b || t->was_gpu_owned) {
        b->gpu_owned = true;
    }
    b->nvn_fmt       = t->format;
    b->gx2_fmt       = gx2_format_from_nvn(t->format, b->is_rt && !b->is_depth, &alpha_one);
    b->width         = want_w;
    b->height        = want_h;
    b->depth         = want_depth;
    b->layers        = want_layers;
    b->levels        = want_levels;
    b->guest_size    = tegra_total_size(&t->layout);
    if (NVN_TEX_LINEAR(t->flags) && !t->packaged_layout && t->stride) {
        uint64_t lsz = t->stride * (uint64_t)b->height;
        if (lsz > b->guest_size) b->guest_size = lsz;
    }

    // Zero-copy GX2_TILE_MODE_LINEAR_ALIGNED backing for dynamic CPU-writable linear textures
    // (e.g. ACNH's 1024x2048 R8 font glyph atlas in CPU_UNCACHED 0x02 or CPU_CACHED 0x04 pool):
    // enabled when no LE->BE swap is needed, 256B-aligned, linear pitch matches, and fits in guest arena.
    bool zero_copy_linear      = false;
    bool font_atlas_registered = false;
    uint32_t init_font_gen = 0u;
    bool is_cpu_writable_lin   = false;
    int  lin_pf              = -1;
    if (!alias_src_b && !b->is_rt && !b->gpu_owned && !b->is_depth && !b->is_compressed &&
        NVN_TEX_LINEAR(t->flags) && t->addr >= GUEST_LO && t->addr < GUEST_HI) {
        lin_pf = nvn_pool_flags_at(t->addr);
        is_cpu_writable_lin = (lin_pf >= 0 && ((uint32_t)lin_pf & 0x06u) != 0u);
    }

    GX2Surface *s = &b->tex.surface;
    uint32_t dbg_src_stride = 0u, dbg_lin_pitch = 0u;
    if (is_cpu_writable_lin && b->levels == 1u && b->layers == 1u && t->target == 1u) {
        const FormatInfo *fi = t->layout.fmt ? t->layout.fmt : nvn_format_info(t->format);
        uint32_t gx2_bpb = gx2_fmt_8bit_noswap_bpb(b->gx2_fmt);
        if (gx2_bpb != 0u && fi && gx2_bpb == fi->bpb) {
            GX2Surface lin;
            memset(&lin, 0, sizeof lin);
            lin.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
            lin.width     = b->width;
            lin.height    = b->height;
            lin.depth     = 1u;
            lin.mipLevels = 1u;
            lin.format    = b->gx2_fmt;
            lin.aa        = GX2_AA_MODE1X;
            lin.use       = GX2_SURFACE_USE_TEXTURE;
            lin.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
            GX2CalcSurfaceSizeAndAlignment(&lin);
            uint32_t lin_align = (lin.alignment >= 256u) ? lin.alignment : 256u;
            uint32_t src_linear_stride = (!t->packaged_layout && t->stride) ? (uint32_t)t->stride : (b->width * fi->bpb);
            uint32_t lin_pitch_bytes   = lin.pitch * gx2_bpb;
            dbg_src_stride = src_linear_stride;
            dbg_lin_pitch  = lin_pitch_bytes;
            if (((uintptr_t)g_cptr(t->addr) & (lin_align - 1u)) == 0u &&
                lin_pitch_bytes == src_linear_stride &&
                lin.mipmapSize == 0u &&
                (uint64_t)lin.imageSize <= (uint64_t)src_linear_stride * (uint64_t)b->height &&
                (t->addr - GUEST_LO) + (uint64_t)lin.imageSize <= (uint64_t)g_guest_arena_size) {
                *s            = lin;
                s->image      = (void *)g_ptr(t->addr);
                s->mipmaps    = NULL;
                b->image_mem1 = false;
                b->mip_mem1   = false;
                b->ready             = true;
                b->dirty_upload      = false;
                gx2_tex_sync_fast_flags(b);
                b->last_zc_flush_sub = __atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
                zero_copy_linear     = true;
                if (is_font_atlas_surface(b)) {
                    font_atlas_registered = font_atlas_track_register(s->image, s->imageSize);
                    init_font_gen = __atomic_load_n(&s_font_atlas_write_gen, __ATOMIC_ACQUIRE);
                }
                if (font_atlas_registered) {
                    // Writeback CPU D-cache before GX2Invalidate so glyphs rasterized at boot
                    // before s_font_atlas_ptr was first registered are immediately visible
                    // to the GPU on the very first draw (DCStoreRange keeps Core-2 cache warm)!
#ifdef __WIIU__
                    DCStoreRange(s->image, s->imageSize);
                    wiiu_twin_note_dcstore(s->imageSize);
#endif
                    __atomic_store_n(&s_linear_tex_explicit_dirty, 1u, __ATOMIC_RELEASE);
                }
                if (g_gx2.in_render_pass) {
                    gx2_replay_end_active_pass();
                }
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, s->image, s->imageSize);
            }
        }
    }
    if (NVN_TEX_LINEAR(t->flags) && (is_cpu_writable_lin || (b->width >= 256u && b->height >= 256u))) {
        static uint32_t s_lin_log_cnt = 0u;
        if (s_lin_log_cnt < 48u) {
            s_lin_log_cnt++;
            uint32_t align_off = (t->addr >= GUEST_LO && t->addr < GUEST_HI)
                               ? (uint32_t)((uintptr_t)g_cptr(t->addr) & 255u) : 0xFFFFu;
            LOG("[gx2/tex] linear_tex %ux%u fmt=0x%x(gx2=0x%x) flags=0x%x pf=0x%x stride=%u(pitch=%u) aoff=%u zc=%d\n",
                b->width, b->height, t->format, (unsigned)b->gx2_fmt, t->flags,
                (unsigned)(lin_pf >= 0 ? lin_pf : 0), dbg_src_stride, dbg_lin_pitch,
                align_off, zero_copy_linear ? 1 : 0);
        }
        uint64_t lin_gsz = b->guest_size ? b->guest_size : (uint64_t)s->imageSize;
        if (lin_pf >= 0 && ((uint32_t)lin_pf & 0x02u) != 0u &&
            lin_gsz >= 262144ull && !is_font_atlas_surface(b)) {
            static uint32_t s_coh_lin_big_log_cnt = 0u;
            if (s_coh_lin_big_log_cnt < 48u) {
                s_coh_lin_big_log_cnt++;
                LOG("[gx2/tex] big_coh_linear %ux%u fmt=0x%x sz=%u KiB pf=0x%x zc=%d\n",
                    b->width, b->height, t->format, (unsigned)(lin_gsz >> 10),
                    (unsigned)lin_pf, zero_copy_linear ? 1 : 0);
            }
        }
    }

    if (!zero_copy_linear) {
        s->dim       = gx2_dim_from_nvn(t->target);
        s->width     = b->width;
        s->height    = b->height;
        s->depth     = (s->dim == GX2_SURFACE_DIM_TEXTURE_3D) ? b->depth : b->layers;
        s->mipLevels = b->levels;
        s->format    = b->gx2_fmt;
        s->aa        = GX2_AA_MODE1X;
        s->tileMode  = GX2_TILE_MODE_DEFAULT;
        s->use       = GX2_SURFACE_USE_TEXTURE;
        if (b->is_rt) {
            s->use |= b->is_depth ? GX2_SURFACE_USE_DEPTH_BUFFER : GX2_SURFACE_USE_COLOR_BUFFER;
        }
        GX2CalcSurfaceSizeAndAlignment(s);

        // 2-zone MEM1 eDRAM RT placement (head >= 1536 KiB, tail < 1536 KiB via wiiu_mem1_alloc):
        // - Tier 1 (mandatory, drain-reclaimable): 1024x576 3D scene color/depth + pinned 512/768 D16 shadow.
        // - Tier 2 (half-res 512x288 / 512x512 / 384x384, 256 KiB <= size < 1536 KiB): MEM1 tail
        //   iff rt_tier2_primary_ready() && mem1_free >= size + 2.0 MiB (admits 512x288 0x0a/0x11/0x3f).
        // - Tier 3 & < 256 KiB & MEM1_RT_NONE: coalescing mem2_rt first; emergency MEM1 fallback
        //   permitted for any <= 2560 KiB RT when mem2_rt/movie_slab/general MEM2 all fail,
        //   strictly guarded by rt_tier2_primary_ready(), !wiiu_mem2_movie_is_draining(),
        //   and >= 2.0 MiB MEM1 headroom (non-draining MEM1 recycle coalesce if fragmented).
        uint32_t al = s->alignment ? s->alignment : 256u;
        Mem1RtTier rt_tier = MEM1_RT_NONE;
        if (b->is_rt) {
            rt_tier = classify_mem1_rt_tier(t, b);
            bool is_primary = (rt_tier == MEM1_RT_TIER1);
            if (rt_recycle_take(s, b, rt_tier)) {
                if (is_primary && b->image_mem1) s_primary_rt_mem1_count++;
            } else {
                bool rt_drained = false;
                bool allow_mem1 = rt_tier_allow_mem1(rt_tier, s->imageSize, al, &rt_drained);
                if (allow_mem1) {
                    s->image = gx2_tex_rt_alloc_prefer_mem1_ex(s->imageSize, al, is_primary,
                                                               &b->image_mem1, &rt_drained);
                    if (is_primary && b->image_mem1) s_primary_rt_mem1_count++;
                } else {
                    b->image_mem1 = false;
                    s->image = gx2_tex_rt_alloc_mem2_or_mem1_tail(
                        s->imageSize, al, is_primary, &rt_drained,
                        (rt_tier != MEM1_RT_NONE) ? &b->image_mem1 : NULL);
                    if (is_primary && b->image_mem1) s_primary_rt_mem1_count++;
                    if (!s->image && s->imageSize <= (5120u << 10) &&
                        !wiiu_mem2_movie_is_draining()) {
                        size_t reserve = (s->imageSize <= (2560u << 10)) ? (2048u << 10) : (512u << 10);
                        bool tier_ok = (s->imageSize > (2560u << 10)) || rt_tier2_primary_ready();
                        if (tier_ok) {
                            if (wiiu_mem1_max_alloc_bytes(al) < (size_t)s->imageSize ||
                                wiiu_mem1_free_bytes() < (size_t)s->imageSize + reserve) {
                                gx2_tex_reclaim_mem1_for_alloc(s->imageSize,
                                                               (size_t)s->imageSize + reserve,
                                                               al, false, &rt_drained);
                            }
                            if (s->imageSize > (2560u << 10) &&
                                (wiiu_mem1_max_alloc_bytes(al) < (size_t)s->imageSize ||
                                 wiiu_mem1_free_bytes() < (size_t)s->imageSize + reserve)) {
                                OSTime ret_ts = rt_drained ? (OSTime)INT64_MAX
                                              : (g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0);
                                gx2_tex_evict_idle_mem1_rts_ex_on_owner(ret_ts, 1u,
                                                                        s->imageSize,
                                                                        (size_t)s->imageSize + reserve,
                                                                        al);
                                // Last-resort OOM rescue: if ALL MEM2 pools failed AND non-draining
                                // MEM1 eviction still left MEM1 fragmented (e.g., 20 MiB free but
                                // max_alloc < 4608 KiB due to 1-frame-old in-flight RTs during
                                // CharaMake/Swkbd transitions), drain once to coalesce MEM1 cleanly.
                                if (wiiu_mem1_max_alloc_bytes(al) < (size_t)s->imageSize ||
                                    wiiu_mem1_free_bytes() < (size_t)s->imageSize + reserve) {
                                    gx2_tex_reclaim_mem1_for_alloc(s->imageSize,
                                                                   (size_t)s->imageSize + reserve,
                                                                   al, true, &rt_drained);
                                    if (!rt_drained && g_gx2.initialized &&
                                        (wiiu_mem1_max_alloc_bytes(al) < (size_t)s->imageSize ||
                                         wiiu_mem1_free_bytes() < (size_t)s->imageSize + reserve)) {
                                        if (gx2_drain_completed()) {
                                            rt_drained = true;
                                            reap_deferred_ring_now((OSTime)INT64_MAX, true);
                                        }
                                    }
                                    if (rt_drained &&
                                        (wiiu_mem1_max_alloc_bytes(al) < (size_t)s->imageSize ||
                                         wiiu_mem1_free_bytes() < (size_t)s->imageSize + reserve)) {
                                        gx2_tex_evict_idle_mem1_rts_ex_on_owner((OSTime)INT64_MAX, 1u,
                                                                                s->imageSize,
                                                                                (size_t)s->imageSize + reserve,
                                                                                al);
                                    }
                                }
                            }
                            if (wiiu_mem1_max_alloc_bytes(al) >= (size_t)s->imageSize &&
                                wiiu_mem1_free_bytes() >= (size_t)s->imageSize + reserve) {
                                s->image = wiiu_mem1_alloc(s->imageSize, al);
                                if (s->image) {
                                    b->image_mem1 = true;
                                    g_gx2.mem1_rt_allocs++;
                                }
                            } else if (s->imageSize <= (2560u << 10)) {
                                // Last-resort OOM rescue for <=2.5 MiB RTs when ALL MEM2 pools failed
                                // (e.g. CharaMake 560 KiB UI RT while 4x800 KiB FieldUnitUIMap RTs stay
                                // pinned in mem2_rt): drop reserve from 2048 -> 512 KiB (matching >2.5 MiB
                                // rescue floor) and try non-draining idle MEM1 eviction before failing OOM.
                                const size_t oom_reserve = 512u << 10;
                                if (wiiu_mem1_max_alloc_bytes(al) < (size_t)s->imageSize ||
                                    wiiu_mem1_free_bytes() < (size_t)s->imageSize + oom_reserve) {
                                    OSTime ret_ts = rt_drained ? (OSTime)INT64_MAX
                                                  : (g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0);
                                    gx2_tex_evict_idle_mem1_rts_ex_on_owner(ret_ts, 8u,
                                                                            s->imageSize,
                                                                            (size_t)s->imageSize + oom_reserve,
                                                                            al);
                                }
                                if (wiiu_mem1_max_alloc_bytes(al) >= (size_t)s->imageSize &&
                                    wiiu_mem1_free_bytes() >= (size_t)s->imageSize + oom_reserve) {
                                    s->image = wiiu_mem1_alloc(s->imageSize, al);
                                    if (s->image) {
                                        b->image_mem1 = true;
                                        g_gx2.mem1_rt_allocs++;
                                    }
                                }
                            }
                        }
                    }
                    if (!s->image) {
                        bool rescue_allow_mem1 = !wiiu_mem2_movie_is_draining() &&
                                                 s->imageSize <= (5120u << 10) &&
                                                 (s->imageSize > (2560u << 10) || rt_tier2_primary_ready());
                        s->image = gx2_tex_rt_oom_rescue(s->imageSize, al, is_primary,
                                                         rescue_allow_mem1, &rt_drained, &b->image_mem1);
                        if (is_primary && b->image_mem1) s_primary_rt_mem1_count++;
                    }
                    if (!b->image_mem1) g_gx2.mem2_rt_gated++;
                }
                if (!s->image && allow_mem1) {
                    s->image = gx2_tex_rt_oom_rescue(s->imageSize, al, is_primary,
                                                     !wiiu_mem2_movie_is_draining(), &rt_drained, &b->image_mem1);
                    if (is_primary && b->image_mem1) s_primary_rt_mem1_count++;
                }
                if (s->image && s->mipmapSize > 0) {
                    b->mip_mem1 = false;
                    s->mipmaps = gx2_tex_rt_alloc_mem2_or_mem1_tail(
                        s->mipmapSize, al, false, &rt_drained,
                        (rt_tier != MEM1_RT_NONE) ? &b->mip_mem1 : NULL);
                    if (!s->mipmaps) {
                        size_t mem1_reserve = b->image_mem1 ? (512u << 10) : (1024u << 10);
                        if (wiiu_mem1_max_alloc_bytes(al) >= (size_t)s->mipmapSize &&
                            wiiu_mem1_free_bytes() >= (size_t)s->mipmapSize + mem1_reserve) {
                            s->mipmaps = wiiu_mem1_alloc(s->mipmapSize, al);
                            if (s->mipmaps) {
                                b->mip_mem1 = true;
                                g_gx2.mem1_rt_allocs++;
                            }
                        }
                    }
                    if (!s->mipmaps) {
                        bool mip_allow_mem1 = !wiiu_mem2_movie_is_draining() &&
                                              s->mipmapSize <= (5120u << 10) &&
                                              (b->image_mem1 || rt_tier2_primary_ready());
                        s->mipmaps = gx2_tex_rt_oom_rescue(s->mipmapSize, al, false,
                                                           mip_allow_mem1, &rt_drained, &b->mip_mem1);
                    }
                }
                if (s->image && (s->mipmapSize == 0u || s->mipmaps != NULL)) {
                    // For large (> 256 KiB) single-mip/single-slice RTs, defer zero-init to the
                    // GPU via needs_initial_clear (exact same path as rt_recycle_take!) after
                    // flushing any stale ExpHeap CPU header lines (~0.05 ms vs ~6-10 ms CPU memset!).
                    if (g_gx2.initialized && s->imageSize > 262144u &&
                        s->mipLevels <= 1u && s->depth <= 1u && s->mipmapSize == 0u) {
                        GX2Invalidate(GX2_INVALIDATE_MODE_CPU |
                                      (b->is_depth ? GX2_INVALIDATE_MODE_DEPTH_BUFFER : GX2_INVALIDATE_MODE_COLOR_BUFFER) |
                                      GX2_INVALIDATE_MODE_TEXTURE,
                                      s->image, s->imageSize);
                        b->needs_initial_clear = true;
                        gx2_tex_sync_fast_flags(b);
                    } else {
                        memset(s->image, 0, s->imageSize);
                        GX2Invalidate(GX2_INVALIDATE_MODE_CPU |
                                      (b->is_depth ? GX2_INVALIDATE_MODE_DEPTH_BUFFER : GX2_INVALIDATE_MODE_COLOR_BUFFER) |
                                      GX2_INVALIDATE_MODE_TEXTURE,
                                      s->image, s->imageSize);
                        if (s->mipmaps && s->mipmapSize > 0) {
                            memset(s->mipmaps, 0, s->mipmapSize);
                            GX2Invalidate(GX2_INVALIDATE_MODE_CPU |
                                          (b->is_depth ? GX2_INVALIDATE_MODE_DEPTH_BUFFER : GX2_INVALIDATE_MODE_COLOR_BUFFER) |
                                          GX2_INVALIDATE_MODE_TEXTURE,
                                          s->mipmaps, s->mipmapSize);
                        }
                    }
                }
            }
        } else {
            bool tex_drained = false;
            // Route BOTH guest-backed (evictable) and GPU-VPool (>= GUEST_HI, e.g. compressed
            // dyn_tex_pool0) non-RT textures through movie_slab first so 5-star texture upload
            // storms use the unfragmented 23 MiB slab instead of draining general MEM2!
            bool evictable = (t->addr >= GUEST_LO);
            // FG1: STRICT eligibility filter — ONLY guest-backed non-RT, non-depth, non-gpu_owned
            // textures (NEVER dyn_tex_pool0 >= GUEST_HI, NEVER RT/depth/gpu_owned!).
            bool fg_eligible = !b->is_rt && !b->is_depth && !b->gpu_owned &&
                               (t->addr >= GUEST_LO && t->addr < GUEST_HI) &&
                               (__atomic_load_n(&s_tracked_tex_count, __ATOMIC_RELAXED) < MAX_TRACKED_TEX);
            bool used_img_fb = false;
            bool movie_draining = wiiu_mem2_movie_is_draining();
            b->image_mem1 = false;
            ba->image_fg  = false;
            ba->mip_fg    = false;
            ba->fg_epoch  = 0u;
            // During Opening Movie playback, route <= 2 MiB NV12 / transient textures into idle
            // MEM1 eDRAM first (preserving >= 4 MiB MEM1 headroom) to save ~2.88 MiB general MEM2!
            if (movie_draining && s->imageSize <= (2u << 20) &&
                wiiu_mem1_max_alloc_bytes(al) >= s->imageSize &&
                wiiu_mem1_free_bytes() >= (size_t)s->imageSize + (4u << 20)) {
                s->image = wiiu_mem1_alloc(s->imageSize, al);
                if (s->image) b->image_mem1 = true;
            }
            if (!s->image && fg_eligible) {
                uint32_t img_fg_ep = 0u;
                s->image = tex_alloc_fg_nonrt(s->imageSize, al, 0u, &img_fg_ep);
                if (s->image) {
                    ba->image_fg = true;
                    ba->fg_epoch = img_fg_ep;
                }
            }
            if (!s->image) {
                s->image = evictable ? tex_alloc_evictable_mem2(s->imageSize, al)
                                     : wiiu_mem2_alloc(s->imageSize, al);
                if (!s->image) {
                    gx2_tex_reclaim_mem2_for_alloc_ex(s->imageSize, al, false, false, &tex_drained);
                    s->image = evictable ? tex_alloc_evictable_mem2(s->imageSize, al)
                                         : wiiu_mem2_alloc(s->imageSize, al);
                }
            }
            bool allow_movie_fb = movie_draining ||
                                  (s->width == 1280u && s->height == 720u) ||
                                  (s->width == 640u && s->height == 360u);
            bool allow_small_tex_rt_fb =
                (s->imageSize <= (256u << 10) &&
                 wiiu_mem2_rt_free_bytes() >= (size_t)s->imageSize + (512u << 10) &&
                 wiiu_mem2_movie_free_bytes() < (1u << 20));
            bool allow_small_tex_mem1_fb =
                (!movie_draining && s->imageSize <= (256u << 10) &&
                 wiiu_mem1_max_alloc_bytes(al) >= s->imageSize &&
                 wiiu_mem1_free_bytes() >= (size_t)s->imageSize + (1536u << 10));
            if (!s->image && ((s->imageSize <= (2u << 20) && allow_movie_fb) || allow_small_tex_rt_fb || allow_small_tex_mem1_fb)) {
                // During movie playback (or when movie_slab < 1 MiB on dense 5-star islands),
                // spill into coalescing mem2_rt (if >= 6 MiB free) or idle MEM1 eDRAM (keeping >= 6 MiB MEM1 free).
                if (allow_movie_fb || allow_small_tex_rt_fb) {
                    s->image = wiiu_mem2_rt_alloc(s->imageSize, al);
                }
                if (!s->image && (allow_movie_fb || allow_small_tex_mem1_fb)) {
                    s->image = wiiu_mem1_alloc(s->imageSize, al);
                    if (s->image) b->image_mem1 = true;
                }
                if (s->image) {
                    used_img_fb = true;
                    static uint32_t s_movie_tex_fb_logs = 0u;
                    if (s_movie_tex_fb_logs < 16u) {
                        s_movie_tex_fb_logs++;
                        LOG("[gx2/tex] %s fallback TEX %ux%u fmt=0x%x (%u KiB) -> %s\n",
                            allow_movie_fb ? "movie" : "small-bc",
                            b->width, b->height, t->format, (unsigned)(s->imageSize >> 10),
                            b->image_mem1 ? "MEM1" : "mem2_rt");
                    }
                }
            }
            if (s->image) {
                if (used_img_fb || b->image_mem1) {
                    // Constant-byte BT.709 black init on any non-RT fallback or MEM1 texture
                    // (R8 Y=0x10, RG8 UV=0x80, else 0x00) BEFORE GX2Invalidate.
                    memset(s->image, (t->format == 0x01u) ? 0x10 : (t->format == 0x0Du ? 0x80 : 0x00),
                           s->imageSize);
                }
                // R3: Unconditionally flush Espresso D-cache AND Latte CB/DB/TC caches on every
                // newly-allocated non-RT surface (MEM2, movie_slab, mem2_rt, MEM1, FG) so stale
                // CB/DB writeback lines or TC lines from recycled blocks can NEVER corrupt texels!
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU |
                              GX2_INVALIDATE_MODE_COLOR_BUFFER |
                              GX2_INVALIDATE_MODE_DEPTH_BUFFER |
                              GX2_INVALIDATE_MODE_TEXTURE,
                              s->image, s->imageSize);
            }
            if (s->image && s->mipmapSize > 0) {
                bool used_mip_fb = false;
                b->mip_mem1 = false;
                if (movie_draining && s->mipmapSize <= (2u << 20) &&
                    wiiu_mem1_max_alloc_bytes(al) >= s->mipmapSize &&
                    wiiu_mem1_free_bytes() >= (size_t)s->mipmapSize + (4u << 20)) {
                    s->mipmaps = wiiu_mem1_alloc(s->mipmapSize, al);
                    if (s->mipmaps) b->mip_mem1 = true;
                }
                if (!s->mipmaps && fg_eligible) {
                    uint32_t mip_fg_ep = 0u;
                    size_t pending_fg  = ba->image_fg ? (size_t)s->imageSize : 0u;
                    s->mipmaps = tex_alloc_fg_nonrt(s->mipmapSize, al, pending_fg, &mip_fg_ep);
                    if (s->mipmaps) {
                        if (ba->image_fg && mip_fg_ep != ba->fg_epoch) {
                            wiiu_fg_free_epoch(s->mipmaps, mip_fg_ep);
                            s->mipmaps = NULL;
                        } else {
                            ba->mip_fg   = true;
                            ba->fg_epoch = mip_fg_ep;
                        }
                    }
                }
                if (!s->mipmaps) {
                    s->mipmaps = evictable ? tex_alloc_evictable_mem2(s->mipmapSize, al)
                                           : wiiu_mem2_alloc(s->mipmapSize, al);
                    if (!s->mipmaps) {
                        gx2_tex_reclaim_mem2_for_alloc_ex(s->mipmapSize, al, false, false, &tex_drained);
                        s->mipmaps = evictable ? tex_alloc_evictable_mem2(s->mipmapSize, al)
                                               : wiiu_mem2_alloc(s->mipmapSize, al);
                    }
                }
                bool allow_small_mip_rt_fb =
                    (s->mipmapSize <= (256u << 10) &&
                     wiiu_mem2_rt_free_bytes() >= (size_t)s->mipmapSize + (512u << 10) &&
                     wiiu_mem2_movie_free_bytes() < (1u << 20));
                bool allow_small_mip_mem1_fb =
                    (!movie_draining && s->mipmapSize <= (256u << 10) &&
                     wiiu_mem1_max_alloc_bytes(al) >= s->mipmapSize &&
                     wiiu_mem1_free_bytes() >= (size_t)s->mipmapSize + (1536u << 10) &&
                     wiiu_mem2_movie_free_bytes() < (1u << 20));
                if (!s->mipmaps && ((s->mipmapSize <= (2u << 20) && allow_movie_fb) || allow_small_mip_rt_fb || allow_small_mip_mem1_fb)) {
                    if (allow_movie_fb || allow_small_mip_rt_fb) {
                        s->mipmaps = wiiu_mem2_rt_alloc(s->mipmapSize, al);
                    }
                    if (!s->mipmaps && (allow_movie_fb || allow_small_mip_mem1_fb)) {
                        s->mipmaps = wiiu_mem1_alloc(s->mipmapSize, al);
                        if (s->mipmaps) b->mip_mem1 = true;
                    }
                    if (s->mipmaps) used_mip_fb = true;
                }
                if (s->mipmaps) {
                    if (used_mip_fb || b->mip_mem1) {
                        memset(s->mipmaps, (t->format == 0x01u) ? 0x10 : (t->format == 0x0Du ? 0x80 : 0x00),
                               s->mipmapSize);
                    }
                    // R3: Unconditionally flush Espresso D-cache AND Latte CB/DB/TC caches!
                    GX2Invalidate(GX2_INVALIDATE_MODE_CPU |
                                  GX2_INVALIDATE_MODE_COLOR_BUFFER |
                                  GX2_INVALIDATE_MODE_DEPTH_BUFFER |
                                  GX2_INVALIDATE_MODE_TEXTURE,
                                  s->mipmaps, s->mipmapSize);
                }
            }
        }
    }
    if (!s->image || (s->mipmapSize > 0u && !s->mipmaps)) {
        bool is_pri_or_depth = b->is_depth || (b->is_rt && is_primary_tier1_backend(b));
        oom_backoff_record_fail(t, b->is_rt, is_pri_or_depth);
        static uint32_t s_rt_oom_logs  = 0u;
        static uint32_t s_tex_oom_logs = 0u;
        uint32_t *oom_cnt = b->is_rt ? &s_rt_oom_logs : &s_tex_oom_logs;
        if (*oom_cnt < 32u || (*oom_cnt % 64u) == 0u) {
            uint32_t oom_al = s->alignment ? s->alignment : 256u;
            if (oom_al < 256u) oom_al = 256u;
            LOG("[gx2/tex] OOM allocating %s %ux%ux%u mips=%u fmt=0x%x (img=%u KiB ok=%d, mip=%u KiB ok=%d, mem1_free=%zu KiB, mem1_max=%zu KiB, rt_free=%zu KiB, rt_max=%zu KiB, movie_free=%zu KiB, movie_max=%zu KiB, mem2_free=%zu KiB, mem2_max=%zu KiB)\n",
                b->is_rt ? "RT" : "TEX",
                b->width, b->height, s->depth, s->mipLevels, t->format,
                (unsigned)(s->imageSize >> 10), s->image ? 1 : 0,
                (unsigned)(s->mipmapSize >> 10), s->mipmaps ? 1 : 0,
                wiiu_mem1_free_bytes() >> 10, wiiu_mem1_max_alloc_bytes(oom_al) >> 10,
                wiiu_mem2_rt_free_bytes() >> 10, wiiu_mem2_rt_max_alloc_bytes(oom_al) >> 10,
                wiiu_mem2_movie_free_bytes() >> 10, wiiu_mem2_movie_max_alloc_bytes(oom_al) >> 10,
                wiiu_mem2_free_bytes() >> 10, tex_mem2_max_alloc_bytes(oom_al) >> 10);
        }
        (*oom_cnt)++;
        if (s->image && b->image_mem1 && is_primary_tier1_backend(b) && s_primary_rt_mem1_count > 0u) {
            s_primary_rt_mem1_count--;
        }
        if (s->image && !ptr_in_guest_arena(s->image)) {
            gx2_tex_free_mem_ex(s->image, b->image_mem1, tex_be_image_fg(b), tex_be_fg_epoch(b));
        }
        if (s->mipmaps) {
            gx2_tex_free_mem_ex(s->mipmaps, b->mip_mem1, tex_be_mip_fg(b), tex_be_fg_epoch(b));
        }
        if (b->db.hiZPtr) gx2_tex_free_mem(b->db.hiZPtr, b->hiz_mem1);
        free(b);
        return NULL;
    }
    oom_backoff_forget(t);
    b->last_used_frame = g_gx2.frame_count;
    b->last_used_ts    = g_gx2.submit_ts_cache;
    b->surf_gen        = next_surf_gen();

    b->tex.viewFirstMip   = 0;
    b->tex.viewNumMips    = s->mipLevels;
    b->tex.viewFirstSlice = 0;
    b->tex.viewNumSlices  = s->depth;
    b->tex.compMap        = comp_map_from_nvn(t, alpha_one);
    gx2_init_texture_regs_exact(&b->tex, !(b->is_rt || b->gpu_owned || alias_src_b != NULL));

    // NEVER permanently pin a MEM2-spilled (b->image_mem1 == false) depth surface,
    // and never re-pin while movie_slab is draining/leased!
    if (pslot_cnt > 0u && b->image_mem1 && !wiiu_mem2_movie_owns(s->image) &&
        !wiiu_mem2_movie_is_draining()) {
        int pslot_pin = -1;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        for (uint32_t k = 0u; k < pslot_cnt; k++) {
            uint32_t ps = pslot_first + k;
            if (!s_pinned_depth[ps]) {
                b->is_pinned_shadow      = true;
                b->gpu_owned             = true;
                b->ready                 = true;
                gx2_tex_sync_fast_flags(b);
                s_pinned_depth[ps]       = b;
                s_pinned_depth_owner[ps] = t;
                t->backend               = b;
                t->was_gpu_owned         = true;
                t->was_rt                = true;
                pslot_pin                = (int)ps;
                break;
            }
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (pslot_pin >= 0) {
            LOG("[gx2/tex] pinned persistent %ux%u fmt=0x%x depth surface (slot=%d, MEM1=%d, size=%u KiB)\n",
                b->width, b->height, t->format, pslot_pin, b->image_mem1 ? 1 : 0, (unsigned)(s->imageSize >> 10));
            return b;
        }
    }

    if (t->addr >= GUEST_LO && t->addr < GUEST_HI && b->guest_size == 0ull) {
        b->guest_size = s->imageSize ? (uint64_t)s->imageSize : 1ull;
    }

    bool tracked_inserted = false;
    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    t->backend = b;
    if (s_tracked_tex_count < MAX_TRACKED_TEX) {
        uint32_t idx = s_tracked_tex_count++;
        s_tracked_tex[idx] = t;
        t->tracked_idx = (int32_t)idx;
        t->tracked = true;
        tracked_inserted = true;
        if (color_rt_hash_eligible(t, b)) {
            color_rt_hash_insert(t);
        }
        size_t add_sz = tex_nonrt_mem2_size(b);
        if (add_sz > 0u) {
            s_tracked_nonrt_mem2_bytes += add_sz;
        }
        size_t add_fg = tex_fg_surface_bytes(b);
        if (add_fg > 0u) {
            s_tracked_nonrt_fg_bytes += add_fg;
        }
        if (t->addr >= GUEST_LO && t->addr < GUEST_HI && b->guest_size > 0ull) {
            if (t->addr < s_tracked_min_ga) s_tracked_min_ga = t->addr;
            if (t->addr + b->guest_size > s_tracked_max_ga) s_tracked_max_ga = t->addr + b->guest_size;
            uint32_t tp0, tp1;
            if (guest_page_range(t->addr, b->guest_size, &tp0, &tp1)) {
                for (uint32_t tp = tp0; tp <= tp1; tp++) {
                    if (s_tracked_tex_page_cnt[tp]++ == 0u) {
                        ppc_atomic_or_u32(&s_tracked_tex_pages[tp >> 5], 1u << (tp & 31u));
                    }
                }
            }
        }
    }
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
    if (!tracked_inserted && tex_be_any_fg(b)) {
        // Untracked texture must NEVER remain in FG (unreachable by gx2_textures_release_fg_on_owner).
        relocate_fg_backend_to_mem2_ex(b, false, false);
    }

    if (zero_copy_linear) {
        b->is_zc_linear = true;
        b->ready        = true;
        b->dirty_upload = false;
        gx2_tex_sync_fast_flags(b);
        b->last_zc_flush_sub = __atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
        {
            bool coh = false;
            uint64_t gsz = b->guest_size ? b->guest_size : (uint64_t)b->tex.surface.imageSize;
            b->last_pool_gen = (uint64_t)gx2_guest_dirty_gen_at(t->addr, gsz, &coh);
        }
        b->last_hash_frame   = g_gx2.frame_count + 1ull;
        bool is_font_surf = (font_atlas_registered || is_font_atlas_surface(b));
        if (is_font_surf &&
            __atomic_load_n(&s_font_atlas_hook_active, __ATOMIC_ACQUIRE) != 0u) {
            linear_hash_check_and_update(t, b, 1ull, true);
        } else {
            linear_hash_check_and_update(t, b, hash_guest_linear_tex(t, b), true);
        }
        if (is_font_surf) {
            // Creation already ran DCFlushRange (on new registration) + GX2Invalidate after
            // snapshotting init_font_gen; syncing last_font_gen prevents the next sync pass
            // from treating creation as a new glyph batch and clobbering the Cemu 1-frame tail.
            b->last_font_gen = init_font_gen;
        }
        if (font_atlas_registered) {
            // Arm out-of-pass invalidation tail for newly registered font atlases
            // (covers boot batches rasterized before first texture bind).
            // On Cemu (!g_gx2_is_real_wiiu), initial flush+inval already ran at creation above,
            // so a 1-frame tail halves back-to-back 8 MiB Vulkan uploads while preserving
            // the 2-frame tail on subsequent glyph updates.
            uint8_t init_tail = g_gx2_is_real_wiiu ? 2u : 1u;
            linear_hash_arm_font_tail(b, init_tail, ~0ull);
        }
        // Initial GX2Invalidate already performed when setting up zero_copy_linear above
    } else if (alias_src_b != NULL) {
        // Re-validate alias_src_t under s_tracked_lock AFTER allocation/reclaim and snapshot its
        // GX2Surface by value so a concurrent destroy/reclaim can never cause UAF or format mismatch!
        GX2Surface alias_src_surf;
        memset(&alias_src_surf, 0, sizeof alias_src_surf);
        bool alias_valid = false;
        bool alias_need_inval = false;
        bool alias_need_mip_inval = false;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        if (alias_src_t && alias_src_t->tracked && alias_src_t->backend == alias_src_b &&
            alias_src_b->gpu_owned && alias_src_b->ready &&
            !alias_src_b->is_depth && !alias_src_b->is_compressed &&
            alias_src_b->tex.surface.image == alias_src_img &&
            alias_src_b->tex.surface.image != NULL &&
            alias_src_b->tex.surface.format == b->tex.surface.format &&
            alias_src_b->tex.surface.use == b->tex.surface.use &&
            alias_src_b->tex.surface.tileMode != GX2_TILE_MODE_LINEAR_ALIGNED &&
            (b->levels <= 1u || alias_src_b->tex.surface.mipmaps != NULL)) {
            alias_src_surf       = alias_src_b->tex.surface;
            alias_drs_x          = alias_src_b->drs_x;
            alias_drs_y          = alias_src_b->drs_y;
            alias_need_inval     = alias_src_b->cb_inval_dirty;
            alias_need_mip_inval = alias_src_b->cb_inval_mip_dirty;
            if (alias_need_inval) {
                alias_src_b->cb_inval_dirty     = false;
                alias_src_b->cb_inval_mip_dirty = false;
                gx2_tex_sync_fast_flags(alias_src_b);
            }
            alias_valid = true;
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);

        if (alias_valid) {
            b->gpu_owned           = true;
            t->was_gpu_owned       = true;
            if (b->is_rt) t->was_rt = true;
            b->dirty_upload        = false;
            b->ready               = false;
            b->needs_initial_clear = false;
            gx2_tex_sync_fast_flags(b);
            gx2_tex_set_drs(b, alias_drs_x, alias_drs_y);
            if (alias_need_inval) {
                if (alias_src_surf.image && alias_src_surf.imageSize) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  alias_src_surf.image, alias_src_surf.imageSize);
                }
                if (alias_need_mip_inval && alias_src_surf.mipmaps && alias_src_surf.mipmapSize) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  alias_src_surf.mipmaps, alias_src_surf.mipmapSize);
                }
            }
            bool is_3d = (b->tex.surface.dim == GX2_SURFACE_DIM_TEXTURE_3D);
            for (uint32_t lv = 0u; lv < b->levels; lv++) {
                uint32_t sl_cnt = is_3d ? ((b->depth >> lv) ? (b->depth >> lv) : 1u) : b->layers;
                for (uint32_t sl = 0u; sl < sl_cnt; sl++) {
                    bool is_last = (lv + 1u == b->levels && sl + 1u == sl_cnt);
                    PendingCopy pc;
                    memset(&pc, 0, sizeof pc);
                    pc.src_surf   = alias_src_surf;
                    pc.dst_surf   = &b->tex.surface;
                    pc.src_mip    = lv;
                    pc.src_slice  = sl;
                    pc.dst_mip    = lv;
                    pc.dst_slice  = sl;
                    pc.mark_ready = is_last ? b : NULL;
                    enqueue_copy(&pc);
                }
            }
            // Do NOT flush mid-resolve here; callers (execute_draw_flush_uploads_cold /
            // handle_set_render_targets / handle_copy_texture) flush g_gx2_pending_uploads safely!
        } else if (t->was_gpu_owned) {
            b->ready     = true;
            b->gpu_owned = true;
            b->is_rt    |= t->was_rt;
            if (!b->is_rt) {
                b->needs_initial_clear = true;
            }
            gx2_tex_sync_fast_flags(b);
        } else {
            b->gpu_owned    = false;
            b->ready        = false;
            b->dirty_upload = true;
            gx2_tex_sync_fast_flags(b);
            gx2_tex_queue_upload(t, b);
        }
    } else if (!for_rt && t->addr >= GUEST_LO && t->addr < GUEST_HI && !b->is_depth &&
               !t->was_gpu_owned &&
               !(b->is_rt && (t->pool_flags & 0x81u) == 0x81u)) {
        if (is_cpu_writable_lin) {
            // Mark is_zc_linear=true so pretouch_handle/bind_texture_handle re-check once per frame
            // (ptr_in_guest_arena distinguishes true zero-copy from tiled-copy hash fallback!).
            b->is_zc_linear      = true;
            b->last_zc_flush_sub = __atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
            {
                bool coh = false;
                uint64_t gsz = b->guest_size ? b->guest_size : (uint64_t)b->tex.surface.imageSize;
                b->last_pool_gen = (uint64_t)gx2_guest_dirty_gen_at(t->addr, gsz, &coh);
            }
            b->last_hash_frame   = g_gx2.frame_count + 1ull;
            linear_hash_check_and_update(t, b, hash_guest_linear_tex(t, b), true);
        }
        b->dirty_upload = true;
        gx2_tex_sync_fast_flags(b);
        gx2_tex_queue_upload(t, b);
    } else {
        b->ready     = true;
        b->gpu_owned = for_rt || (t->addr >= GUEST_HI) || t->was_gpu_owned;
        if (b->gpu_owned) {
            t->was_gpu_owned = true;
        }
        if (t->was_gpu_owned) {
            b->is_rt |= t->was_rt;
            if (!b->is_rt) {
                b->needs_initial_clear = true;
            }
        }
        if (b->gpu_owned && tex_be_any_fg(b)) {
            relocate_fg_backend_to_mem2_ex(b, false, tracked_inserted);
        }
        gx2_tex_sync_fast_flags(b);
    }
    return b;
}

void gx2_tex_set_font_atlas_hook_active(void) {
    __atomic_store_n(&s_font_atlas_hook_active, 1u, __ATOMIC_RELEASE);
}

void gx2_tex_mark_font_atlas_dirty_noflush(void) {
    ppc_atomic_inc_u32(&s_font_atlas_write_gen);
    __atomic_store_n(&s_linear_tex_explicit_dirty, 1u, __ATOMIC_RELEASE);
}

void gx2_tex_notify_font_atlas_updated(void) {
#ifdef __WIIU__
    // Writeback Core 2's CPU D-cache (DCStoreRange, keeping lines warm in L1/L2) on every tracked
    // zero-copy linear font atlas BEFORE bumping s_font_atlas_write_gen so Core 1's
    // GX2Invalidate(CPU_TEXTURE) sees every newly plotted glyph!
    // Read (ptr, sz) consistently under the even/odd seqlock s_font_atlas_track_seq so a
    // concurrent register/unregister on Core 0 can never pair an old sz with a new ptr.
    for (uint32_t k = 0u; k < FONT_ATLAS_TRACK_MAX; k++) {
        uintptr_t p     = 0u;
        uint32_t  sz    = 0u;
        bool      valid = false;
        for (uint32_t tries = 0u; tries < 64u; tries++) {
            uint32_t seq0 = __atomic_load_n(&s_font_atlas_track_seq, __ATOMIC_ACQUIRE);
            if ((seq0 & 1u) != 0u) {
                wiiu_thread_yield();
                continue;
            }
            p  = __atomic_load_n(&s_font_atlas_ptr[k], __ATOMIC_RELAXED);
            sz = __atomic_load_n(&s_font_atlas_sz[k],  __ATOMIC_RELAXED);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            uint32_t seq1 = __atomic_load_n(&s_font_atlas_track_seq, __ATOMIC_RELAXED);
            if (seq0 == seq1) {
                valid = true;
                break;
            }
        }
        if (!valid || !sz) continue;
        if (p && g_guest_arena && g_guest_arena_size > 0u) {
            uintptr_t base = (uintptr_t)g_guest_arena;
            uintptr_t end  = base + (uintptr_t)g_guest_arena_size;
            if (p >= base && p < end && (uintptr_t)sz <= (end - p)) {
                DCStoreRange((void *)p, sz);
                wiiu_twin_note_dcstore(sz);
            }
        }
    }
#endif
    gx2_tex_mark_font_atlas_dirty_noflush();
}

void gx2_tex_notify_font_atlas_range(const void *atlas_ptr, uint32_t off, uint32_t len) {
#ifdef __WIIU__
    if (!atlas_ptr || len == 0u) {
        gx2_tex_notify_font_atlas_updated();
        return;
    }
    uintptr_t target     = (uintptr_t)atlas_ptr;
    uintptr_t matched_p  = 0u;
    uint32_t  matched_sz = 0u;
    for (uint32_t k = 0u; k < FONT_ATLAS_TRACK_MAX; k++) {
        uintptr_t p     = 0u;
        uint32_t  sz    = 0u;
        bool      valid = false;
        for (uint32_t tries = 0u; tries < 64u; tries++) {
            uint32_t seq0 = __atomic_load_n(&s_font_atlas_track_seq, __ATOMIC_ACQUIRE);
            if ((seq0 & 1u) != 0u) {
                wiiu_thread_yield();
                continue;
            }
            p  = __atomic_load_n(&s_font_atlas_ptr[k], __ATOMIC_RELAXED);
            sz = __atomic_load_n(&s_font_atlas_sz[k],  __ATOMIC_RELAXED);
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            uint32_t seq1 = __atomic_load_n(&s_font_atlas_track_seq, __ATOMIC_RELAXED);
            if (seq0 == seq1) {
                valid = true;
                break;
            }
        }
        if (valid && sz != 0u && p == target) {
            matched_p  = p;
            matched_sz = sz;
            break;
        }
    }
    if (!matched_p || !matched_sz || !g_guest_arena || g_guest_arena_size == 0u) {
        gx2_tex_notify_font_atlas_updated();
        return;
    }
    uintptr_t arena_base = (uintptr_t)g_guest_arena;
    uintptr_t arena_end  = arena_base + (uintptr_t)g_guest_arena_size;
    if (matched_p < arena_base || matched_p >= arena_end ||
        (uintptr_t)matched_sz > (arena_end - matched_p) ||
        off >= matched_sz) {
        gx2_tex_notify_font_atlas_updated();
        return;
    }
    uint32_t rem         = matched_sz - off;
    uint32_t clamped_len = (len > rem) ? rem : len;
    uint32_t end_off     = off + clamped_len;
    uint32_t a_off       = off & ~31u;
    uint32_t a_end       = (end_off + 31u) & ~31u;
    if (a_end < end_off || a_end > matched_sz) {
        a_end = matched_sz;
    }
    uint32_t a_len = (a_end > a_off) ? (a_end - a_off) : 0u;
    if (a_len == 0u) {
        gx2_tex_notify_font_atlas_updated();
        return;
    }
    DCStoreRange((uint8_t *)matched_p + a_off, a_len);
    wiiu_twin_note_dcstore(a_len);
    gx2_tex_mark_font_atlas_dirty_noflush();
#else
    (void)atlas_ptr;
    (void)off;
    (void)len;
    gx2_tex_mark_font_atlas_dirty_noflush();
#endif
}

static void gx2_tex_retry_failed_uploads_outside_pass(void) {
    if (s_retry_upload_count == 0u || g_gx2.in_render_pass) return;
    bool any_retried = false;
    for (uint32_t i = 0u; i < RETRY_UPLOAD_CAP; i++) {
        NvnTexture    *t = s_retry_upload_tex[i].tex;
        Gx2TexBackend *b = s_retry_upload_tex[i].be;
        if (!t) continue;
        if (!b || t->backend != b || !b->dirty_upload || b->gpu_owned) {
            memset(&s_retry_upload_tex[i], 0, sizeof s_retry_upload_tex[i]);
            if (s_retry_upload_count > 0u) s_retry_upload_count--;
            continue;
        }
        if (!s_retry_upload_tex[i].failed_in_pass &&
            s_retry_upload_tex[i].last_try_frame == g_gx2.frame_count) {
            continue;
        }
        gx2_tex_queue_upload(t, b);
        any_retried = true;
    }
    if (any_retried && s_pending_count > 0u && !g_gx2.in_render_pass) {
        gx2_tex_flush_pending_uploads();
    }
}

// Pre-pass font-atlas sync: gated to run at most ONCE per frame (unless a tracked linear texture
// was explicitly dirtied by backend_pool_written / gx2_tex_mark_dirty / mid-pass flush),
// eliminating 6-8x/frame redundant 2 MiB font atlas hashes on real Wii U!
void gx2_tex_sync_dirty_linear_outside_pass(void) {
    if (__builtin_expect(s_retry_upload_count > 0u && !g_gx2.in_render_pass, 0)) {
        gx2_tex_retry_failed_uploads_outside_pass();
    }
    uint32_t exp_dirty = __atomic_exchange_n(&s_linear_tex_explicit_dirty, 0u, __ATOMIC_SEQ_CST);
    uint32_t fgen      = __atomic_load_n(&s_font_atlas_write_gen, __ATOMIC_ACQUIRE);
    if (s_last_linear_sync_frame == g_gx2.frame_count && !exp_dirty && fgen == s_last_seen_font_gen) {
        return;
    }
    s_last_linear_sync_frame = g_gx2.frame_count;
    s_last_seen_font_gen     = fgen;
    if (s_linear_hash_live == 0u) return;
    bool     hook_active = (__atomic_load_n(&s_font_atlas_hook_active, __ATOMIC_ACQUIRE) != 0u);
    uint32_t cur_sub = __atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
    uint64_t cur_hf  = g_gx2.frame_count + 1ull;
    bool any_queued  = false;
    for (uint32_t i = 0; i < LINEAR_HASH_CAP; i++) {
        Gx2TexBackend *b = s_linear_hashes[i].key;
        NvnTexture    *t = s_linear_hashes[i].tex;
        if (!b || !t || t->backend != b) continue;
        if (b->is_rt || b->gpu_owned || !b->is_zc_linear) continue;
        if (b->gx2_fmt != GX2_SURFACE_FORMAT_UNORM_R8 &&
            b->gx2_fmt != GX2_SURFACE_FORMAT_UNORM_R8_G8) continue;
        if (t->addr < GUEST_LO || t->addr >= GUEST_HI) continue;
        b->last_zc_flush_sub = cur_sub;
        bool was_dirty = b->dirty_upload;
        // Event-driven 0.00ms fast path once TextureCache::{Update,Complete}TextureCache hook fires:
        // zero per-frame 2-8 MiB hashing on static frames, and a 2-frame invalidation tail (F & F+1)
        // after any single-glyph plot so late Core 2 commits can NEVER leave a glyph blank!
        // Gated on power-of-two font atlas surfaces so 1280x720 movie Y-planes never match here.
        if (hook_active && ptr_in_guest_arena(b->tex.surface.image) && is_font_atlas_surface(b)) {
            bool new_gen = (b->last_font_gen != fgen);
            if (new_gen) {
                b->last_font_gen = fgen;
                s_linear_hashes[i].font_inval_tail = 2u;
            } else if (was_dirty && s_linear_hashes[i].font_inval_tail == 0u) {
                s_linear_hashes[i].font_inval_tail = 1u;
            }
            if (s_linear_hashes[i].font_inval_tail == 0u) continue;
            if (!new_gen && !was_dirty &&
                s_linear_hashes[i].font_inval_frame == g_gx2.frame_count) continue;
            s_linear_hashes[i].font_inval_tail--;
            s_linear_hashes[i].font_inval_frame = g_gx2.frame_count;
            if (g_gx2.in_render_pass) {
                gx2_replay_end_active_pass();
            }
            font_atlas_cemu_bump_nonce(b);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE,
                          b->tex.surface.image, b->tex.surface.imageSize);
            b->dirty_upload = false;
            gx2_tex_sync_fast_flags(b);
            continue;
        }
        // Fallback hash path for non-zero-copy linear textures or pre-hook/non-POT (movie) textures.
        // NEVER clear an explicit was_dirty without emitting GX2Invalidate(CPU_TEXTURE), even if
        // the hash matches (prevents stale green UV frames during movie playback!).
        if (!was_dirty && b->last_used_frame + 2ull < g_gx2.frame_count) continue;
        if (!was_dirty && b->last_hash_frame == cur_hf) continue;
        bool coh = false;
        uint64_t gsz = b->guest_size ? b->guest_size : (uint64_t)b->tex.surface.imageSize;
        uint32_t dgen = gx2_guest_dirty_gen_at(t->addr, gsz, &coh);
        if (!was_dirty && !coh && !is_font_atlas_surface(b) &&
            b->last_hash_frame != 0ull && b->last_pool_gen == (uint64_t)dgen) {
            b->last_hash_frame = cur_hf;
            continue;
        }
        uint64_t h = hash_guest_linear_tex(t, b);
        b->last_pool_gen   = (uint64_t)dgen;
        b->last_hash_frame = cur_hf;
        Gx2TexBackendAlloc *ba = tex_be_alloc(b);
        bool changed = ba->linear_hash_valid ? (ba->linear_hash != h) : (s_linear_hashes[i].hash != h);
        ba->linear_hash         = h;
        ba->linear_hash_valid   = true;
        s_linear_hashes[i].hash = h;
        if (changed) {
            b->dirty_upload = true;
            gx2_tex_sync_fast_flags(b);
        }
        if (b->dirty_upload) {
            if (g_gx2.in_render_pass) {
                gx2_replay_end_active_pass();
            }
            if (ptr_in_guest_arena(b->tex.surface.image)) {
                if (is_font_atlas_surface(b)) {
                    font_atlas_cemu_bump_nonce(b);
                }
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE,
                              b->tex.surface.image, b->tex.surface.imageSize);
                b->last_font_gen = fgen;
                b->dirty_upload  = false;
                gx2_tex_sync_fast_flags(b);
            } else {
                gx2_tex_queue_upload(t, b);
                any_queued = true;
            }
        }
    }
    if (any_queued) {
        gx2_tex_flush_pending_uploads();
    }
}

static inline OSTime tex_compute_retire_ts(const Gx2TexBackend *b) {
    if (!g_gx2.initialized) return 0;
    if (!b || b->last_used_frame == 0ull) return 0;
    // If this surface was last touched on a PREVIOUS frame (< g_gx2.frame_count), NEVER trust
    // b->last_used_ts alone (it caches pre-flush submit_ts_cache, so mid-frame staging/pacing
    // flushes can retire past last_used_ts while later draws of that frame are STILL in flight!).
    // Instead use the exact post-present frame_end_ts[last_used_frame] recorded at present!
    if (b->last_used_frame < g_gx2.frame_count) {
        uint32_t slot = (uint32_t)(b->last_used_frame & 7ull);
        if (g_gx2.frame_end_id[slot] == b->last_used_frame && g_gx2.frame_end_ts[slot] > 0) {
            return g_gx2.frame_end_ts[slot];
        }
        if ((g_gx2.frame_count - b->last_used_frame) >= 8ull) {
            OSTime retired = GX2GetRetiredTimeStamp();
            if (b->last_used_ts > 0 && b->last_used_ts < retired) {
                return b->last_used_ts;
            }
            // Monotonicity check against any newer retired frame_end_ts[] entry:
            // accurately retires early-boot RTs whose last_used_ts was 0 before the first flush.
            for (uint32_t k = 0u; k < 8u; k++) {
                if (g_gx2.frame_end_id[k] > b->last_used_frame &&
                    g_gx2.frame_end_id[k] < g_gx2.frame_count &&
                    g_gx2.frame_end_ts[k] > 0 &&
                    g_gx2.frame_end_ts[k] <= retired) {
                    return g_gx2.frame_end_ts[k];
                }
            }
        }
        return GX2GetLastSubmittedTimeStamp();
    }
    return GX2GetLastSubmittedTimeStamp() + 1;
}

#define GX2_RT_VIEW_CACHE_CAP 8u

typedef struct Gx2CbViewCache {
    uint8_t        count;
    uint8_t        rr;
    void          *surface_image;
    void          *surface_mipmaps;
    GX2ColorBuffer views[GX2_RT_VIEW_CACHE_CAP];
} Gx2CbViewCache;

typedef struct Gx2DbViewCache {
    uint8_t        count;
    uint8_t        rr;
    void          *surface_image;
    void          *surface_mipmaps;
    GX2DepthBuffer views[GX2_RT_VIEW_CACHE_CAP];
} Gx2DbViewCache;

static inline GX2ColorBuffer *cb_view_cache_find(Gx2TexBackend *b, uint32_t mip, uint32_t slice,
                                                 uint32_t nsl, GX2SurfaceFormat cb_fmt) {
    Gx2CbViewCache *c = b->cb_view_cache;
    if (!c || c->surface_image != b->tex.surface.image || c->surface_mipmaps != b->tex.surface.mipmaps) {
        return NULL;
    }
    for (uint8_t i = 0u; i < c->count; i++) {
        GX2ColorBuffer *v = &c->views[i];
        if (v->viewMip == mip && v->viewFirstSlice == slice &&
            v->viewNumSlices == nsl && v->surface.format == cb_fmt) {
            return v;
        }
    }
    return NULL;
}

static inline GX2DepthBuffer *db_view_cache_find(Gx2TexBackend *b, uint32_t mip, uint32_t slice, uint32_t nsl) {
    Gx2DbViewCache *c = b->db_view_cache;
    if (!c || c->surface_image != b->tex.surface.image || c->surface_mipmaps != b->tex.surface.mipmaps) {
        return NULL;
    }
    for (uint8_t i = 0u; i < c->count; i++) {
        GX2DepthBuffer *v = &c->views[i];
        if (v->viewMip == mip && v->viewFirstSlice == slice && v->viewNumSlices == nsl) {
            return v;
        }
    }
    return NULL;
}

GX2ColorBuffer *gx2_tex_ensure_color_target(NvnTexture *t, const NvnTextureView *view) {
    if (__builtin_expect(t != NULL && t->backend != NULL, 1)) {
        Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
        if (__builtin_expect(b->has_cb && !b->is_depth && b->is_rt && b->ready && !b->dirty_upload &&
                             (b->tex.surface.use & GX2_SURFACE_USE_COLOR_BUFFER) != 0u, 1)) {
            uint32_t mip   = (view && (view->setmask & 1u)) ? view->base_level : 0u;
            uint32_t slice = (view && (view->setmask & 2u)) ? view->min_layer  : 0u;
            uint32_t nsl   = (view && (view->setmask & 2u) && view->num_layers) ? view->num_layers : 1u;
            GX2SurfaceFormat cb_fmt = b->tex.surface.format;
            if (__builtin_expect(view != NULL && (view->setmask & 4u) != 0u, 0)) {
                cb_fmt = gx2_format_from_nvn(view->format, true, NULL);
            }
            GX2ColorBuffer *hit = NULL;
            if (b->cb.viewMip == mip && b->cb.viewFirstSlice == slice &&
                b->cb.viewNumSlices == nsl && b->cb.surface.format == cb_fmt) {
                hit = &b->cb;
            } else if (b->cb_view_cache) {
                hit = cb_view_cache_find(b, mip, slice, nsl, cb_fmt);
            }
            if (__builtin_expect(hit != NULL, 1)) {
                if (b->last_used_frame != g_gx2.frame_count) {
                    b->last_used_frame = g_gx2.frame_count;
                    b->last_used_ts    = g_gx2.submit_ts_cache;
                }
                b->gpu_owned     = true;
                t->was_gpu_owned = true;
                t->was_rt        = true;
                return hit;
            }
        }
    }
    Gx2TexBackend *b = gx2_tex_get_or_create(t, true);
    if (!b || b->is_depth) return NULL;
    // If texture was first created as texture-only (without COLOR_BUFFER flag), upgrade its surface
    // so tileMode, pitch, alignment, and use match identically between b->tex and b->cb!
    if (!(b->tex.surface.use & GX2_SURFACE_USE_COLOR_BUFFER) && !b->is_compressed) {
        if (oom_backoff_active(t, g_gx2.frame_count)) {
            return NULL;
        }
        gx2_tex_flush_pending_uploads();
        GX2Surface ns = b->tex.surface;
        ns.image      = NULL;
        ns.mipmaps    = NULL;
        ns.tileMode   = GX2_TILE_MODE_DEFAULT;
        ns.swizzle    = 0;
        ns.use        = GX2_SURFACE_USE_TEXTURE | GX2_SURFACE_USE_COLOR_BUFFER;
        bool alpha_one = false;
        GX2SurfaceFormat target_fmt = gx2_format_from_nvn(t->format, true, &alpha_one);
        ns.format     = target_fmt;
        GX2CalcSurfaceSizeAndAlignment(&ns);
        uint32_t al = ns.alignment ? ns.alignment : 256u;
        bool was_rt = b->is_rt;
        b->is_rt = true;
        Mem1RtTier tier = classify_mem1_rt_tier(t, b);
        b->is_rt = was_rt;
        bool new_img_mem1  = false;
        bool new_mip_mem1  = false;
        bool from_recycle  = false;
        void *new_img = NULL;
        void *new_mip = NULL;
        Gx2TexBackendAlloc recycle_tmp_alloc;
        memset(&recycle_tmp_alloc, 0, sizeof recycle_tmp_alloc);
        Gx2TexBackend *recycle_tmp = &recycle_tmp_alloc.base;
        recycle_tmp->tex.surface = ns;
        recycle_tmp->is_depth    = false;
        recycle_tmp->is_rt       = true;
        recycle_tmp->nvn_fmt     = b->nvn_fmt;
        if (rt_recycle_take(&ns, recycle_tmp, tier)) {
            new_img      = recycle_tmp->tex.surface.image;
            new_mip      = recycle_tmp->tex.surface.mipmaps;
            new_img_mem1 = recycle_tmp->image_mem1;
            new_mip_mem1 = recycle_tmp->mip_mem1;
            from_recycle = true;
            if (tier == MEM1_RT_TIER1 && new_img_mem1) s_primary_rt_mem1_count++;
        } else {
            bool rt_drained = false;
            bool is_primary = (tier == MEM1_RT_TIER1);
            bool allow_mem1 = rt_tier_allow_mem1(tier, ns.imageSize, al, &rt_drained);
            if (allow_mem1) {
                new_img = gx2_tex_rt_alloc_prefer_mem1_ex(ns.imageSize, al, is_primary,
                                                          &new_img_mem1, &rt_drained);
                if (is_primary && new_img_mem1) s_primary_rt_mem1_count++;
            } else {
                new_img_mem1 = false;
                new_img = gx2_tex_rt_alloc_mem2_or_mem1_tail(
                    ns.imageSize, al, is_primary, &rt_drained,
                    (tier != MEM1_RT_NONE) ? &new_img_mem1 : NULL);
                if (is_primary && new_img_mem1) s_primary_rt_mem1_count++;
                if (!new_img && ns.imageSize <= (5120u << 10) &&
                    !wiiu_mem2_movie_is_draining()) {
                    size_t reserve = (ns.imageSize <= (2560u << 10)) ? (2048u << 10) : (512u << 10);
                    bool tier_ok = (ns.imageSize > (2560u << 10)) || rt_tier2_primary_ready();
                    if (tier_ok) {
                        if (wiiu_mem1_max_alloc_bytes(al) < (size_t)ns.imageSize ||
                            wiiu_mem1_free_bytes() < (size_t)ns.imageSize + reserve) {
                            gx2_tex_reclaim_mem1_for_alloc(ns.imageSize,
                                                           (size_t)ns.imageSize + reserve,
                                                           al, false, &rt_drained);
                        }
                        if (ns.imageSize > (2560u << 10) &&
                            (wiiu_mem1_max_alloc_bytes(al) < (size_t)ns.imageSize ||
                             wiiu_mem1_free_bytes() < (size_t)ns.imageSize + reserve)) {
                            OSTime ret_ts = rt_drained ? (OSTime)INT64_MAX
                                          : (g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0);
                            gx2_tex_evict_idle_mem1_rts_ex_on_owner(ret_ts, 1u,
                                                                    ns.imageSize,
                                                                    (size_t)ns.imageSize + reserve,
                                                                    al);
                        }
                        if (wiiu_mem1_max_alloc_bytes(al) >= (size_t)ns.imageSize &&
                            wiiu_mem1_free_bytes() >= (size_t)ns.imageSize + reserve) {
                            new_img = wiiu_mem1_alloc(ns.imageSize, al);
                            if (new_img) {
                                new_img_mem1 = true;
                                g_gx2.mem1_rt_allocs++;
                            }
                        }
                    }
                }
                if (!new_img) {
                    bool rescue_allow_mem1 = !wiiu_mem2_movie_is_draining() &&
                                             ns.imageSize <= (5120u << 10) &&
                                             (ns.imageSize > (2560u << 10) || rt_tier2_primary_ready());
                    new_img = gx2_tex_rt_oom_rescue(ns.imageSize, al, is_primary,
                                                    rescue_allow_mem1, &rt_drained, &new_img_mem1);
                    if (is_primary && new_img_mem1) s_primary_rt_mem1_count++;
                }
                if (!new_img_mem1) g_gx2.mem2_rt_gated++;
            }
            if (!new_img && allow_mem1) {
                new_img = gx2_tex_rt_oom_rescue(ns.imageSize, al, is_primary,
                                                !wiiu_mem2_movie_is_draining(), &rt_drained, &new_img_mem1);
                if (is_primary && new_img_mem1) s_primary_rt_mem1_count++;
            }
            if (new_img && ns.mipmapSize > 0) {
                new_mip_mem1 = false;
                new_mip = gx2_tex_rt_alloc_mem2_or_mem1_tail(
                    ns.mipmapSize, al, false, &rt_drained,
                    (tier != MEM1_RT_NONE) ? &new_mip_mem1 : NULL);
                if (!new_mip) {
                    size_t mem1_reserve = new_img_mem1 ? (512u << 10) : (1024u << 10);
                    if (wiiu_mem1_max_alloc_bytes(al) >= (size_t)ns.mipmapSize &&
                        wiiu_mem1_free_bytes() >= (size_t)ns.mipmapSize + mem1_reserve) {
                        new_mip = wiiu_mem1_alloc(ns.mipmapSize, al);
                        if (new_mip) {
                            new_mip_mem1 = true;
                            g_gx2.mem1_rt_allocs++;
                        }
                    }
                }
                if (!new_mip) {
                    bool mip_allow_mem1 = !wiiu_mem2_movie_is_draining() &&
                                          ns.mipmapSize <= (5120u << 10) &&
                                          (new_img_mem1 || rt_tier2_primary_ready());
                    new_mip = gx2_tex_rt_oom_rescue(ns.mipmapSize, al, false,
                                                    mip_allow_mem1, &rt_drained, &new_mip_mem1);
                }
            }
        }
        if (new_img && (ns.mipmapSize == 0u || new_mip != NULL)) {
            oom_backoff_forget(t);
            bool defer_initial_clear = from_recycle;
            if (!from_recycle) {
                if (g_gx2.initialized && ns.imageSize > 262144u &&
                    ns.mipLevels <= 1u && ns.depth <= 1u && ns.mipmapSize == 0u) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  new_img, ns.imageSize);
                    defer_initial_clear = true;
                } else {
                    memset(new_img, 0, ns.imageSize);
                    GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  new_img, ns.imageSize);
                    if (new_mip && ns.mipmapSize > 0) {
                        memset(new_mip, 0, ns.mipmapSize);
                        GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                      new_mip, ns.mipmapSize);
                    }
                }
            }
            size_t   old_nonrt  = tex_nonrt_mem2_size(b);
            size_t   old_fg     = tex_fg_surface_bytes(b);
            bool     old_img_fg = tex_be_image_fg(b);
            bool     old_mip_fg = tex_be_mip_fg(b);
            uint32_t old_fg_ep  = tex_be_fg_epoch(b);
            bool flushed_rt_inval = false;
            if (b->is_rt && (b->cb_inval_dirty || b->db_inval_dirty) &&
                g_gx2.initialized && !g_gx2.in_render_pass) {
                tex_flush_lazy_rt_inval(b);
                flushed_rt_inval = true;
            }
            OSTime retire_ts = tex_compute_retire_ts(b);
            if (flushed_rt_inval && g_gx2.initialized) {
                OSTime inval_ts = GX2GetLastSubmittedTimeStamp() + 1;
                if (inval_ts > retire_ts) retire_ts = inval_ts;
            }
            if (b->is_zc_linear) {
                linear_hash_forget(b);
            }
            defer_free_ptr_fg(b->tex.surface.image,   b->image_mem1, old_img_fg, old_fg_ep, retire_ts);
            defer_free_ptr_fg(b->tex.surface.mipmaps, b->mip_mem1,   old_mip_fg, old_fg_ep, retire_ts);
            ns.image                  = new_img;
            ns.mipmaps                = new_mip;
            b->gx2_fmt                = target_fmt;
            b->tex.surface            = ns;
            b->image_mem1             = new_img_mem1;
            b->mip_mem1               = new_mip_mem1;
            tex_be_alloc(b)->image_fg = false;
            tex_be_alloc(b)->mip_fg   = false;
            tex_be_alloc(b)->fg_epoch = 0u;
            b->is_rt               = true;
            t->was_rt              = true;
            b->is_zc_linear        = false;
            b->has_cb              = false;
            if (b->cb_view_cache) {
                b->cb_view_cache->count = 0u;
                b->cb_view_cache->rr    = 0u;
            }
            b->ready               = true;
            b->dirty_upload        = false;
            b->cb_inval_dirty      = false;
            b->cb_inval_mip_dirty  = false;
            b->db_inval_dirty      = false;
            b->needs_initial_clear = defer_initial_clear;
            gx2_tex_sync_fast_flags(b);
            gx2_tex_set_drs(b, 1.0f, 1.0f);
            b->surf_gen       = next_surf_gen();
            b->tex.compMap    = comp_map_from_nvn(t, alpha_one);
            gx2_init_texture_regs_exact(&b->tex, false);
            gx2_replay_forget_tex(&b->tex);
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            if (old_nonrt > 0u) {
                s_tracked_nonrt_mem2_bytes = (s_tracked_nonrt_mem2_bytes > old_nonrt)
                    ? (s_tracked_nonrt_mem2_bytes - old_nonrt) : 0u;
            }
            if (old_fg > 0u) {
                s_tracked_nonrt_fg_bytes = (s_tracked_nonrt_fg_bytes > old_fg)
                    ? (s_tracked_nonrt_fg_bytes - old_fg) : 0u;
            }
            if (t->tracked && color_rt_hash_eligible(t, b)) {
                color_rt_hash_insert(t);
            }
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        } else {
            oom_backoff_record_fail(t, true, tier == MEM1_RT_TIER1);
            static uint32_t s_cb_upgrade_oom_logs = 0u;
            if (s_cb_upgrade_oom_logs < 32u || (s_cb_upgrade_oom_logs % 64u) == 0u) {
                uint32_t oom_al = (al >= 256u) ? al : 256u;
                LOG("[gx2/tex] OOM upgrading color target %ux%u mips=%u fmt=0x%x (img=%u KiB ok=%d, mip=%u KiB ok=%d, mem1_free=%zu KiB, mem1_max=%zu KiB, rt_free=%zu KiB, rt_max=%zu KiB, movie_free=%zu KiB, movie_max=%zu KiB, mem2_free=%zu KiB, mem2_max=%zu KiB)\n",
                    b->width, b->height, ns.mipLevels, t->format,
                    (unsigned)(ns.imageSize >> 10), new_img ? 1 : 0,
                    (unsigned)(ns.mipmapSize >> 10), new_mip ? 1 : 0,
                    wiiu_mem1_free_bytes() >> 10, wiiu_mem1_max_alloc_bytes(oom_al) >> 10,
                    wiiu_mem2_rt_free_bytes() >> 10, wiiu_mem2_rt_max_alloc_bytes(oom_al) >> 10,
                    wiiu_mem2_movie_free_bytes() >> 10, wiiu_mem2_movie_max_alloc_bytes(oom_al) >> 10,
                    wiiu_mem2_free_bytes() >> 10, tex_mem2_max_alloc_bytes(oom_al) >> 10);
            }
            s_cb_upgrade_oom_logs++;
            if (new_img && new_img_mem1 && tier == MEM1_RT_TIER1 && s_primary_rt_mem1_count > 0u) {
                s_primary_rt_mem1_count--;
            }
            if (new_img) gx2_tex_free_mem(new_img, new_img_mem1);
            if (new_mip) gx2_tex_free_mem(new_mip, new_mip_mem1);
            return NULL;
        }
    }
    t->was_rt = true;
    tex_promote_gpu_owned(t, b);
    uint32_t mip   = (view && (view->setmask & 1u)) ? view->base_level : 0u;
    uint32_t slice = (view && (view->setmask & 2u)) ? view->min_layer  : 0u;
    uint32_t nsl   = (view && (view->setmask & 2u) && view->num_layers) ? view->num_layers : 1u;
    GX2SurfaceFormat cb_fmt = b->tex.surface.format;
    if (view && (view->setmask & 4u)) {
        cb_fmt = gx2_format_from_nvn(view->format, true, NULL);
    }

    if (!b->has_cb) {
        memset(&b->cb, 0, sizeof b->cb);
        b->cb.surface        = b->tex.surface;
        b->cb.surface.format = cb_fmt;
        b->cb.surface.use   |= GX2_SURFACE_USE_COLOR_BUFFER;
        b->cb.viewMip        = mip;
        b->cb.viewFirstSlice = slice;
        b->cb.viewNumSlices  = nsl;
        GX2InitColorBufferRegs(&b->cb);
        b->has_cb = true;
        return &b->cb;
    }
    if (b->cb.viewMip == mip && b->cb.viewFirstSlice == slice &&
        b->cb.viewNumSlices == nsl && b->cb.surface.format == cb_fmt) {
        return &b->cb;
    }
    // Multi-view RT (Bloom/DOF mip chain, 8-MRT LUT slices, format view): cache up to 8
    // secondary GX2ColorBuffer views lazily so GX2InitColorBufferRegs() runs once per view.
    Gx2CbViewCache *c = b->cb_view_cache;
    if (!c) {
        c = (Gx2CbViewCache *)calloc(1, sizeof *c);
        b->cb_view_cache = c;
    }
    if (c) {
        if (c->surface_image != b->tex.surface.image || c->surface_mipmaps != b->tex.surface.mipmaps) {
            c->count           = 0u;
            c->rr              = 0u;
            c->surface_image   = b->tex.surface.image;
            c->surface_mipmaps = b->tex.surface.mipmaps;
        }
        GX2ColorBuffer *hit = cb_view_cache_find(b, mip, slice, nsl, cb_fmt);
        if (hit) return hit;
        uint8_t slot;
        if (c->count < GX2_RT_VIEW_CACHE_CAP) {
            slot = c->count++;
        } else {
            slot  = c->rr;
            c->rr = (uint8_t)((c->rr + 1u) & (GX2_RT_VIEW_CACHE_CAP - 1u));
        }
        GX2ColorBuffer *v = &c->views[slot];
        memset(v, 0, sizeof *v);
        v->surface        = b->tex.surface;
        v->surface.format = cb_fmt;
        v->surface.use   |= GX2_SURFACE_USE_COLOR_BUFFER;
        v->viewMip        = mip;
        v->viewFirstSlice = slice;
        v->viewNumSlices  = nsl;
        GX2InitColorBufferRegs(v);
        return v;
    }
    // OOM fallback: reuse primary b->cb slot
    memset(&b->cb, 0, sizeof b->cb);
    b->cb.surface        = b->tex.surface;
    b->cb.surface.format = cb_fmt;
    b->cb.surface.use   |= GX2_SURFACE_USE_COLOR_BUFFER;
    b->cb.viewMip        = mip;
    b->cb.viewFirstSlice = slice;
    b->cb.viewNumSlices  = nsl;
    GX2InitColorBufferRegs(&b->cb);
    b->has_cb = true;
    return &b->cb;
}

GX2DepthBuffer *gx2_tex_ensure_depth_target(NvnTexture *t, const NvnTextureView *view) {
    if (__builtin_expect(t != NULL && t->backend != NULL, 1)) {
        Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
        if (__builtin_expect(b->has_db && b->is_rt && b->ready && !b->dirty_upload, 1)) {
            uint32_t mip   = (view && (view->setmask & 1u)) ? view->base_level : 0u;
            uint32_t slice = (view && (view->setmask & 2u)) ? view->min_layer  : 0u;
            uint32_t nsl   = (view && (view->setmask & 2u) && view->num_layers) ? view->num_layers : 1u;
            GX2DepthBuffer *hit = NULL;
            if (b->db.viewMip == mip && b->db.viewFirstSlice == slice && b->db.viewNumSlices == nsl) {
                hit = &b->db;
            } else if (b->db_view_cache) {
                hit = db_view_cache_find(b, mip, slice, nsl);
            }
            if (__builtin_expect(hit != NULL, 1)) {
                if (b->last_used_frame != g_gx2.frame_count) {
                    b->last_used_frame = g_gx2.frame_count;
                    b->last_used_ts    = g_gx2.submit_ts_cache;
                }
                b->gpu_owned     = true;
                t->was_gpu_owned = true;
                t->was_rt        = true;
                return hit;
            }
        }
    }
    Gx2TexBackend *b = gx2_tex_get_or_create(t, true);
    if (!b) return NULL;
    t->was_rt = true;
    tex_promote_gpu_owned(t, b);
    uint32_t mip   = (view && (view->setmask & 1u)) ? view->base_level : 0u;
    uint32_t slice = (view && (view->setmask & 2u)) ? view->min_layer  : 0u;
    uint32_t nsl   = (view && (view->setmask & 2u) && view->num_layers) ? view->num_layers : 1u;

    if (!b->has_db) {
        if (b->db.hiZPtr) {
            OSTime retire_ts = tex_compute_retire_ts(b);
            defer_free_ptr(b->db.hiZPtr, b->hiz_mem1, retire_ts);
        }

        memset(&b->db, 0, sizeof b->db);
        b->db.surface        = b->tex.surface;
        b->db.surface.use   |= GX2_SURFACE_USE_DEPTH_BUFFER;
        b->db.viewMip        = mip;
        b->db.viewFirstSlice = slice;
        b->db.viewNumSlices  = nsl;
        b->db.depthClear     = 1.0f;
        b->db.stencilClear   = 0;

        // Hardware HTILE/HiZ strictly on the 3 pinned persistent MEM1 depth buffers
        // (s_pinned_depth[0], [1], [3]) on Real Wii U only (Cemu 2.6 stubs GX2CalcDepthBufferHiZInfo).
        // Always initialized via GX2ClearDepthStencilEx (never memset-zeroed) and expanded via
        // GX2ExpandDepthBuffer(&b->db) before any texture read/copy.
        b->db.hiZPtr       = NULL;
        b->db.hiZSize      = 0u;
        b->hiz_mem1        = false;
        b->db_needs_expand = false;
        if (is_pinned_hiz_eligible(b) && mip == 0u && slice == 0u && nsl == 1u) {
            uint32_t hiz_sz = 0u, hiz_al = 0u;
            GX2CalcDepthBufferHiZInfo(&b->db, &hiz_sz, &hiz_al);
            if (hiz_al < 256u) hiz_al = 256u;
            if (hiz_sz > 0u && hiz_sz <= (128u << 10)) {
                void *hiz = wiiu_mem1_alloc(hiz_sz, hiz_al);
                if (hiz) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_DEPTH_BUFFER,
                                  hiz, hiz_sz);
                    b->db.hiZPtr           = hiz;
                    b->db.hiZSize          = hiz_sz;
                    b->hiz_mem1            = true;
                    b->needs_initial_clear = true;
                    LOG("[gx2/tex] enabled MEM1 HiZ/HTILE on pinned depth %ux%u fmt=0x%x (hiz=%u KiB align=%u)\n",
                        b->width, b->height, b->nvn_fmt, (unsigned)(hiz_sz >> 10), (unsigned)hiz_al);
                }
            }
        }
        GX2InitDepthBufferRegs(&b->db);
        GX2InitDepthBufferHiZEnable(&b->db, b->db.hiZPtr ? GX2_ENABLE : GX2_DISABLE);
        b->has_db = true;
        gx2_tex_sync_fast_flags(b);
        return &b->db;
    }
    if (b->db.viewMip == mip && b->db.viewFirstSlice == slice && b->db.viewNumSlices == nsl) {
        return &b->db;
    }
    Gx2DbViewCache *c = b->db_view_cache;
    if (!c) {
        c = (Gx2DbViewCache *)calloc(1, sizeof *c);
        b->db_view_cache = c;
    }
    if (c) {
        if (c->surface_image != b->tex.surface.image || c->surface_mipmaps != b->tex.surface.mipmaps) {
            c->count           = 0u;
            c->rr              = 0u;
            c->surface_image   = b->tex.surface.image;
            c->surface_mipmaps = b->tex.surface.mipmaps;
        }
        GX2DepthBuffer *hit = db_view_cache_find(b, mip, slice, nsl);
        if (hit) return hit;
        uint8_t slot;
        if (c->count < GX2_RT_VIEW_CACHE_CAP) {
            slot = c->count++;
        } else {
            slot  = c->rr;
            c->rr = (uint8_t)((c->rr + 1u) & (GX2_RT_VIEW_CACHE_CAP - 1u));
        }
        GX2DepthBuffer *v = &c->views[slot];
        memset(v, 0, sizeof *v);
        v->surface        = b->tex.surface;
        v->surface.use   |= GX2_SURFACE_USE_DEPTH_BUFFER;
        v->viewMip        = mip;
        v->viewFirstSlice = slice;
        v->viewNumSlices  = nsl;
        v->depthClear     = 1.0f;
        v->stencilClear   = 0;
        v->hiZPtr         = NULL;
        v->hiZSize        = 0u;
        GX2InitDepthBufferRegs(v);
        GX2InitDepthBufferHiZEnable(v, GX2_DISABLE);
        return v;
    }
    if (b->db.hiZPtr) {
        OSTime retire_ts = tex_compute_retire_ts(b);
        defer_free_ptr(b->db.hiZPtr, b->hiz_mem1, retire_ts);
    }
    memset(&b->db, 0, sizeof b->db);
    b->db.surface        = b->tex.surface;
    b->db.surface.use   |= GX2_SURFACE_USE_DEPTH_BUFFER;
    b->db.viewMip        = mip;
    b->db.viewFirstSlice = slice;
    b->db.viewNumSlices  = nsl;
    b->db.depthClear     = 1.0f;
    b->db.stencilClear   = 0;
    b->db.hiZPtr         = NULL;
    b->db.hiZSize        = 0u;
    b->hiz_mem1          = false;
    b->db_needs_expand   = false;
    gx2_tex_sync_fast_flags(b);
    GX2InitDepthBufferRegs(&b->db);
    GX2InitDepthBufferHiZEnable(&b->db, GX2_DISABLE);
    b->has_db = true;
    return &b->db;
}

void gx2_tex_mark_dirty(NvnTexture *t) {
    if (!t) return;
    t->was_gpu_owned = false;
    if (!t->backend) return;
    Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
    b->dirty_upload = true;
    b->gpu_owned    = false;
    gx2_tex_sync_fast_flags(b);
    __atomic_add_fetch(&g_gx2_tex_mut_gen, 1u, __ATOMIC_RELEASE);
    if (b->is_zc_linear) {
        __atomic_store_n(&s_linear_tex_explicit_dirty, 1u, __ATOMIC_RELEASE);
    }
}

static void scrub_pending_for_backend(const Gx2TexBackend *b, OSTime retire_ts) {
    if (!b || s_pending_count == 0u) return;
    uint32_t dst = 0u;
    for (uint32_t i = 0; i < s_pending_count; i++) {
        PendingCopy *pc = &s_pending[i];
        if (pc->skipped) {
            if (dst != i) s_pending[dst] = *pc;
            dst++;
            continue;
        }
        bool match = (pc->dst_surf == &b->tex.surface) ||
                     (pc->mark_ready == b) ||
                     (b->tex.surface.image && pc->src_surf.image == b->tex.surface.image);
        if (match) {
            if (pc->mark_ready && pc->mark_ready != b) {
                // Never strand an aliased destination texture at ready=false when its source is destroyed!
                pc->mark_ready->ready = true;
                gx2_tex_sync_fast_flags(pc->mark_ready);
            }
            if (pc->staging_from_ring) {
                // Keep tombstone in s_pending[] so gx2_tex_flush_pending_uploads() retires
                // staging_ring_end in strict FIFO allocation order without issuing GX2CopySurface.
                pc->skipped        = true;
                pc->dst_surf       = NULL;
                pc->mark_ready     = NULL;
                pc->src_surf.image = NULL;
                pc->staging_ptr    = NULL;
                pc->staging_size   = 0u;
                if (dst != i) s_pending[dst] = *pc;
                dst++;
            } else if (pc->staging_ptr) {
                defer_free_ptr(pc->staging_ptr, false, retire_ts);
            }
        } else {
            if (dst != i) s_pending[dst] = *pc;
            dst++;
        }
    }
    s_pending_count = dst;
}

void gx2_destroy_tex_backend_on_owner(Gx2TexBackend *b) {
    if (!b) return;
    retry_upload_forget_backend(b);
    if (b->is_pinned_shadow) {
        // Persistent MEM1 depth RT: keep surface + HiZ alive across transient NvnTexture churn!
        OSTime retire_ts = tex_compute_retire_ts(b);
        scrub_pending_for_backend(b, retire_ts);
        return;
    }
    // R3: Flush any deferred Latte CB/DB cache lines BEFORE parking in s_rt_recycle or freeing
    // back to movie_slab/mem2_rt/MEM1 so stale RT writebacks never corrupt reused texture blocks!
    bool flushed_rt_inval = false;
    if (b->is_rt && (b->cb_inval_dirty || b->db_inval_dirty) &&
        g_gx2.initialized && !g_gx2.in_render_pass) {
        tex_flush_lazy_rt_inval(b);
        flushed_rt_inval = true;
    }
    OSTime retire_ts = tex_compute_retire_ts(b);
    if (flushed_rt_inval && g_gx2.initialized) {
        OSTime inval_ts = GX2GetLastSubmittedTimeStamp() + 1;
        if (inval_ts > retire_ts) retire_ts = inval_ts;
    }
    // Scrub any queued s_pending[] copies referencing &b->tex.surface or b BEFORE freeing b!
    scrub_pending_for_backend(b, retire_ts);
    gx2_replay_forget_tex(&b->tex);
    linear_hash_forget(b);
    if (b->image_mem1 && is_primary_tier1_backend(b) && s_primary_rt_mem1_count > 0u) {
        s_primary_rt_mem1_count--;
    }
    // NEVER call gx2_drain_completed() here: park ALL non-guest-backed RTs in s_rt_recycle
    // during normal gameplay (so 1-frame ping-pong RTs spilled to movie_slab/general-MEM2
    // still recycle without churning alloc/free every frame), bypassing s_rt_recycle ONLY
    // while movie_slab is draining and any surface pointer lives in movie_slab.
    bool guest_backed  = ptr_in_guest_arena(b->tex.surface.image);
    bool block_movie   = wiiu_mem2_movie_is_draining() &&
                         (wiiu_mem2_movie_owns(b->tex.surface.image) ||
                          wiiu_mem2_movie_owns(b->tex.surface.mipmaps) ||
                          wiiu_mem2_movie_owns(b->db.hiZPtr));
    bool rt_recyclable = b->is_rt && b->tex.surface.image && !guest_backed && !block_movie;
    if (g_gx2.initialized && rt_recyclable) {
        rt_recycle_park(b, retire_ts, g_gx2.frame_count);
    } else {
        if (!guest_backed) {
            defer_free_ptr_fg(b->tex.surface.image, b->image_mem1,
                              tex_be_image_fg(b), tex_be_fg_epoch(b), retire_ts);
        }
        defer_free_ptr_fg(b->tex.surface.mipmaps, b->mip_mem1,
                          tex_be_mip_fg(b), tex_be_fg_epoch(b), retire_ts);
        defer_free_ptr(b->db.hiZPtr, b->hiz_mem1, retire_ts);
    }
    gx2_tex_set_drs(b, 1.0f, 1.0f);
    free(b->cb_view_cache);
    b->cb_view_cache = NULL;
    free(b->db_view_cache);
    b->db_view_cache = NULL;
    free(b);
}

void backend_texture_destroyed(NvnTexture *t) {
    if (!t) return;
    oom_backoff_forget(t);
    retry_upload_forget_tex(t);
    // Fast path: untouched/untracked texture requires ZERO lock and ZERO Core 0 RPC!
    if (!t->backend && !t->tracked) return;

    Gx2TexBackend *b = NULL;
    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    b = (Gx2TexBackend *)t->backend;
    if (t->tracked) {
        if (t->addr != 0ull && b && b->is_rt && !b->is_depth) {
            color_rt_hash_remove(t, (t->flags & NVN_TEX_HOST_WINDOW) == 0u);
        }
        size_t sub_sz = tex_nonrt_mem2_size(b);
        if (sub_sz > 0u) {
            s_tracked_nonrt_mem2_bytes = (s_tracked_nonrt_mem2_bytes > sub_sz)
                ? (s_tracked_nonrt_mem2_bytes - sub_sz) : 0u;
        }
        size_t sub_fg = tex_fg_surface_bytes(b);
        if (sub_fg > 0u) {
            s_tracked_nonrt_fg_bytes = (s_tracked_nonrt_fg_bytes > sub_fg)
                ? (s_tracked_nonrt_fg_bytes - sub_fg) : 0u;
        }
        uint64_t tsz = (b && b->guest_size) ? b->guest_size : tegra_total_size(&t->layout);
        if (t->addr >= GUEST_LO && t->addr < GUEST_HI && tsz > 0ull) {
            uint32_t tp0, tp1;
            if (guest_page_range(t->addr, tsz, &tp0, &tp1)) {
                for (uint32_t tp = tp0; tp <= tp1; tp++) {
                    if (s_tracked_tex_page_cnt[tp] > 0u && --s_tracked_tex_page_cnt[tp] == 0u) {
                        ppc_atomic_and_u32(&s_tracked_tex_pages[tp >> 5], ~(1u << (tp & 31u)));
                    }
                }
            }
        }
        int32_t ti = t->tracked_idx;
        if (ti >= 0 && (uint32_t)ti < s_tracked_tex_count && s_tracked_tex[ti] == t) {
            uint32_t last = s_tracked_tex_count - 1u;
            NvnTexture *moved = s_tracked_tex[last];
            s_tracked_tex[ti] = moved;
            if ((uint32_t)ti != last && moved) {
                moved->tracked_idx = ti;
            }
            s_tracked_tex[last] = NULL;
            s_tracked_tex_count = last;
            if (last == 0u) {
                s_tracked_min_ga = ~0ull;
                s_tracked_max_ga = 0ull;
                color_rt_hash_reset();
            }
        } else {
            for (uint32_t i = 0; i < s_tracked_tex_count; i++) {
                if (s_tracked_tex[i] == t) {
                    uint32_t last = s_tracked_tex_count - 1u;
                    NvnTexture *moved = s_tracked_tex[last];
                    s_tracked_tex[i] = moved;
                    if (i != last && moved) {
                        moved->tracked_idx = (int32_t)i;
                    }
                    s_tracked_tex[last] = NULL;
                    s_tracked_tex_count = last;
                    if (last == 0u) {
                        s_tracked_min_ga = ~0ull;
                        s_tracked_max_ga = 0ull;
                        color_rt_hash_reset();
                    }
                    break;
                }
            }
        }
        t->tracked_idx = -1;
        t->tracked     = false;
    }
    if (b && b->is_pinned_shadow) {
        for (uint32_t ps = 0u; ps < PINNED_DEPTH_SLOTS; ps++) {
            if (s_pinned_depth_owner[ps] == t) {
                s_pinned_depth_owner[ps] = NULL;
            }
        }
    }
    t->backend = NULL;
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);

    if (b && !b->is_pinned_shadow) {
        gx2_enqueue_destroy_tex(b);
    }
}

typedef struct TexEvictRangeReq {
    uint64_t base;
    uint64_t end;
} TexEvictRangeReq;

void gx2_tex_evict_guest_range_on_owner(uint64_t base, uint64_t end) {
    if (!g_gx2.initialized || end <= base) return;

    enum { EVICT_BATCH_MAX = 64u };
    NvnTexture    *batch_t[EVICT_BATCH_MAX];
    Gx2TexBackend *batch_b[EVICT_BATCH_MAX];
    uint32_t total_evicted = 0u;
    uint32_t total_rts     = 0u;

    for (;;) {
        uint32_t n = 0u;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        uint32_t i = 0u;
        while (i < s_tracked_tex_count && n < EVICT_BATCH_MAX) {
            NvnTexture *t = s_tracked_tex[i];
            Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
            if (!b || b->is_pinned_shadow || (t->flags & NVN_TEX_HOST_WINDOW) != 0u ||
                t->addr < base || t->addr >= end) {
                i++;
                continue;
            }
            if (t->tracked) {
                if (t->addr != 0ull && b->is_rt && !b->is_depth) {
                    color_rt_hash_remove(t, true);
                }
                size_t sub_sz = tex_nonrt_mem2_size(b);
                if (sub_sz > 0u) {
                    s_tracked_nonrt_mem2_bytes = (s_tracked_nonrt_mem2_bytes > sub_sz)
                        ? (s_tracked_nonrt_mem2_bytes - sub_sz) : 0u;
                }
                size_t sub_fg = tex_fg_surface_bytes(b);
                if (sub_fg > 0u) {
                    s_tracked_nonrt_fg_bytes = (s_tracked_nonrt_fg_bytes > sub_fg)
                        ? (s_tracked_nonrt_fg_bytes - sub_fg) : 0u;
                }
                uint64_t tsz = b->guest_size ? b->guest_size : tegra_total_size(&t->layout);
                if (t->addr >= GUEST_LO && t->addr < GUEST_HI && tsz > 0ull) {
                    uint32_t tp0, tp1;
                    if (guest_page_range(t->addr, tsz, &tp0, &tp1)) {
                        for (uint32_t tp = tp0; tp <= tp1; tp++) {
                            if (s_tracked_tex_page_cnt[tp] > 0u && --s_tracked_tex_page_cnt[tp] == 0u) {
                                ppc_atomic_and_u32(&s_tracked_tex_pages[tp >> 5], ~(1u << (tp & 31u)));
                            }
                        }
                    }
                }
                uint32_t last = s_tracked_tex_count - 1u;
                NvnTexture *moved = s_tracked_tex[last];
                s_tracked_tex[i] = moved;
                if (i != last && moved) {
                    moved->tracked_idx = (int32_t)i;
                }
                s_tracked_tex[last] = NULL;
                s_tracked_tex_count = last;
                if (last == 0u) {
                    s_tracked_min_ga = ~0ull;
                    s_tracked_max_ga = 0ull;
                    color_rt_hash_reset();
                }
                t->tracked_idx = -1;
                t->tracked     = false;
            } else {
                i++;
            }
            t->backend = NULL;
            batch_t[n] = t;
            batch_b[n] = b;
            n++;
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (n == 0u) break;

        for (uint32_t k = 0u; k < n; k++) {
            oom_backoff_forget(batch_t[k]);
            retry_upload_forget_tex(batch_t[k]);
            gx2_replay_forget_nvn_tex(batch_t[k]);
            if (batch_b[k]->is_rt) total_rts++;
            gx2_destroy_tex_backend_on_owner(batch_b[k]);
            total_evicted++;
        }
    }

    if (total_evicted > 0u) {
        wiiu_mem2_free_cache_invalidate();
        static uint32_t s_pool_evict_logs = 0u;
        if (total_rts > 0u || s_pool_evict_logs < 16u) {
            s_pool_evict_logs++;
            LOG("[gx2/tex] pool finalize evicted %u backends (rts=%u, range=0x%08llx+%zu KiB, rt_free=%zu KiB)\n",
                (unsigned)total_evicted, (unsigned)total_rts,
                (unsigned long long)base, (size_t)((end - base) >> 10),
                wiiu_mem2_rt_free_bytes() >> 10);
        }
    }
}

static void gx2_tex_evict_guest_range_sync_cb(void *arg) {
    const TexEvictRangeReq *req = (const TexEvictRangeReq *)arg;
    if (req) {
        gx2_tex_evict_guest_range_on_owner(req->base, req->end);
    }
}

void gx2_tex_evict_guest_range(uint64_t base, uint64_t size) {
    if (!size || !g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return;
    }
    uint64_t end = base + size;
    if (end < base) end = ~0ull;

    // Lock-free fast path for guest-RAM pools: check s_tracked_tex_pages 64 KiB occupancy bitmap
    // atomically before touching s_tracked_lock or Core 0's FIFO! (Virtual GPU-only pools outside
    // [GUEST_LO, GUEST_HI) are not tracked in s_tracked_tex_pages and fall through to s_tracked_lock.)
    uint32_t tp0 = 0u, tp1 = 0u;
    if (base >= GUEST_LO && end <= GUEST_HI && guest_page_range(base, size, &tp0, &tp1)) {
        bool any_bit = false;
        uint32_t w0 = tp0 >> 5;
        uint32_t w1 = tp1 >> 5;
        if (w0 == w1) {
            uint32_t lo_bit = tp0 & 31u;
            uint32_t hi_bit = tp1 & 31u;
            uint32_t mask = (~0u << lo_bit) & (~0u >> (31u - hi_bit));
            any_bit = (__atomic_load_n(&s_tracked_tex_pages[w0], __ATOMIC_ACQUIRE) & mask) != 0u;
        } else {
            uint32_t first_mask = (~0u << (tp0 & 31u));
            uint32_t last_mask  = (~0u >> (31u - (tp1 & 31u)));
            if ((__atomic_load_n(&s_tracked_tex_pages[w0], __ATOMIC_ACQUIRE) & first_mask) != 0u) {
                any_bit = true;
            } else {
                for (uint32_t w = w0 + 1u; w < w1; w++) {
                    if (__atomic_load_n(&s_tracked_tex_pages[w], __ATOMIC_ACQUIRE) != 0u) {
                        any_bit = true;
                        break;
                    }
                }
                if (!any_bit &&
                    (__atomic_load_n(&s_tracked_tex_pages[w1], __ATOMIC_ACQUIRE) & last_mask) != 0u) {
                    any_bit = true;
                }
            }
        }
        if (!any_bit) return;
    } else {
        // Non-guest-arena pool (e.g. NVN_VPOOL virtual RT pool): skip Core 0 FIFO if no tracked match.
        bool has_match = false;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
            NvnTexture *t = s_tracked_tex[i];
            Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
            if (b && !b->is_pinned_shadow && (t->flags & NVN_TEX_HOST_WINDOW) == 0u &&
                t->addr >= base && t->addr < end) {
                has_match = true;
                break;
            }
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (!has_match) return;
    }

    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_tex_evict_guest_range_on_owner(base, end);
        return;
    }
    if (gx2_enqueue_evict_tex_range(base, end)) {
        return;
    }
    if (__atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return;
    }
    TexEvictRangeReq req = { .base = base, .end = end };
    gx2_exec_on_owner(gx2_tex_evict_guest_range_sync_cb, &req);
}

void gx2_tex_reap_deferred(void) {
    if (!g_gx2.initialized) return;
    OSTime retired = GX2GetRetiredTimeStamp();
    reap_deferred_ring_now(retired, false);
    tex_staging_reap_now(retired);

    uint64_t cur_frame = g_gx2.frame_count;
    bool periodic_sweep = ((cur_frame % 60u) == 0u);
    if (periodic_sweep) {
        oom_backoff_prune_stale(cur_frame);
    }

    if (!s_rt_recycle) return;
    // Pressure-adaptive MEM2 RT recycle TTL: 8 frames when mem2_rt has >= 6 MiB free,
    // floored at 2 frames under pressure so 1 in-flight + 1 retired copy of ping-pong RTs
    // (e.g. 1026x308 EUI capture RTs) always hit s_rt_recycle instead of churning alloc/free!
    // Every 60 frames also proactively sweep any entry idle >= 120 frames.
    uint32_t mem2_ttl = (wiiu_mem2_rt_free_bytes() < (6u << 20)) ? 2u : 8u;
    for (uint32_t i = 0; i < RT_RECYCLE_CAP; i++) {
        RetiredRtSurface *r = &s_rt_recycle[i];
        if (!r->used) continue;
        // Shorter 2-frame TTL for MEM1 and movie_slab/general-MEM2 entries so 1-frame ping-pong
        // transient RTs hit s_rt_recycle 100% of the time while idle burst RTs free within 2 frames.
        bool is_mem1       = (r->image_mem1 || r->mip_mem1 || r->hiz_mem1);
        bool is_spill_mem2 = (!r->image_mem1 && !wiiu_mem2_rt_owns(r->image)) ||
                             (r->mipmaps && !r->mip_mem1 && !wiiu_mem2_rt_owns(r->mipmaps)) ||
                             (r->hiZPtr && !r->hiz_mem1 && !wiiu_mem2_rt_owns(r->hiZPtr));
        uint32_t ttl       = (is_mem1 || is_spill_mem2) ? 2u : mem2_ttl;
        bool idle_expired  = (cur_frame > r->retire_frame + ttl) ||
                             (periodic_sweep && cur_frame >= r->retire_frame + 120ull);
        if (idle_expired && retired >= r->retire_ts) {
            gx2_tex_free_mem(r->image,   r->image_mem1);
            gx2_tex_free_mem(r->mipmaps, r->mip_mem1);
            gx2_tex_free_mem(r->hiZPtr,  r->hiz_mem1);
            r->used = false;
        }
    }

    // Wave Q1: Low-overhead periodic (every 120f, min_idle=180f) + 2D<->3D transition +
    // large MEM1 drop idle MEM1 RT sweep (runs strictly once per presented frame out-of-pass).
    if (!g_gx2.in_render_pass &&
        g_gx2.frame_end_id[cur_frame & 7ull] == cur_frame &&
        cur_frame != s_last_mem1_check_frame) {
        s_last_mem1_check_frame = cur_frame;
        bool is_3d_frame = (g_gx2.frame_depth_draws >= 4u);
        bool transition_sweep = false;
        if (is_3d_frame) {
            if (s_mem1_2d_streak >= 15u) {
                transition_sweep = true;
            }
            s_mem1_2d_streak    = 0u;
            s_mem1_had_3d_scene = true;
        } else {
            if (s_mem1_2d_streak < 1000u) s_mem1_2d_streak++;
            if (s_mem1_had_3d_scene && s_mem1_2d_streak == 60u) {
                transition_sweep = true;
            }
        }
        size_t mem1_free = wiiu_mem1_free_bytes();
        bool large_drop = (mem1_free < (8u << 20)) &&
                          ((s_prev_mem1_free_bytes >= mem1_free + (4u << 20)) ||
                           (mem1_free < (4u << 20)));
        bool periodic_mem1 = (cur_frame >= s_last_mem1_idle_sweep_frame + 120ull);
        if (transition_sweep && cur_frame >= s_last_mem1_idle_sweep_frame + 30ull) {
            gx2_tex_evict_idle_mem1_rts_on_owner(30u);
            s_last_mem1_idle_sweep_frame = cur_frame;
            mem1_free = wiiu_mem1_free_bytes();
        } else if (large_drop && cur_frame >= s_last_mem1_idle_sweep_frame + 30ull) {
            gx2_tex_evict_idle_mem1_rts_on_owner(60u);
            s_last_mem1_idle_sweep_frame = cur_frame;
            mem1_free = wiiu_mem1_free_bytes();
        } else if (periodic_mem1) {
            gx2_tex_evict_idle_mem1_rts_on_owner(180u);
            s_last_mem1_idle_sweep_frame = cur_frame;
            mem1_free = wiiu_mem1_free_bytes();
        }
        s_prev_mem1_free_bytes = mem1_free;
        // Periodic (every 120f) non-draining idle RT sweep for movie_slab (min_idle=120f) and
        // mem2_rt (min_idle=300f) when either pool dips below 6 MiB free, strictly protecting
        // pinned shadows, persistent UI maps, GfxPauseMgr captures, 3D CLUTs, and swapchain RTs.
        if (cur_frame >= s_last_mem2_rt_idle_sweep_frame + 120ull) {
            bool rt_low    = (wiiu_mem2_rt_total_bytes() > 0u &&
                              wiiu_mem2_rt_free_bytes() < (6u << 20));
            bool movie_low = (wiiu_mem2_movie_total_bytes() > 0u &&
                              !wiiu_mem2_movie_is_draining() &&
                              wiiu_mem2_movie_free_bytes() < (6u << 20));
            if (rt_low || movie_low) {
                gx2_tex_sweep_idle_mem2_rts_on_owner(retired, 120ull, 300ull);
                s_last_mem2_rt_idle_sweep_frame = cur_frame;
            }
        }
    }
}

static void gx2_tex_sweep_scene_rts_on_owner(void *arg) {
    (void)arg;
    if (!g_gx2.initialized) {
        oom_backoff_clear_all();
        return;
    }
    OSTime retired = GX2GetRetiredTimeStamp();
    reap_deferred_ring_now(retired, false);
    tex_staging_reap_now(retired);
    uint32_t swept       = 0u;
    size_t   freed_bytes = 0u;
    if (s_rt_recycle) {
        for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
            RetiredRtSurface *r = &s_rt_recycle[i];
            if (!r->used) continue;
            if (retired >= r->retire_ts) {
                freed_bytes += rt_recycle_entry_bytes(r);
                gx2_tex_free_mem(r->image,   r->image_mem1);
                gx2_tex_free_mem(r->mipmaps, r->mip_mem1);
                gx2_tex_free_mem(r->hiZPtr,  r->hiz_mem1);
                r->used = false;
                swept++;
            }
        }
    }
    // Also evict retired idle (>= 30f) MEM1 RTs and idle movie_slab (>= 30f) / mem2_rt (>= 60f)
    // RTs from dead prior scenes (CharaMake/Airport/Title) so the new Scene starts clean,
    // plus trim dead prior-scene replay VBOs (>= 120f idle).
    size_t mem1_evicted_bytes    = gx2_tex_evict_idle_mem1_rts_on_owner(30u);
    size_t mem2_rt_evicted_bytes = gx2_tex_sweep_idle_mem2_rts_on_owner(retired, 30ull, 60ull);
#ifdef __WIIU__
    if (gx2_replay_trim_mem2) {
        gx2_replay_trim_mem2(0u, 120ull);
    }
#endif
    oom_backoff_clear_all();
    if (swept > 0u || mem1_evicted_bytes > 0u || mem2_rt_evicted_bytes > 0u) {
        LOG("[gx2/tex] scene sweep flushed %u retired RTs (%zu KiB, mem1_ev=%zu KiB, mem2_ev=%zu KiB, mem1_free=%zu KiB, rt_free=%zu KiB, mem2_free=%zu MiB)\n",
            (unsigned)swept, freed_bytes >> 10, mem1_evicted_bytes >> 10, mem2_rt_evicted_bytes >> 10,
            wiiu_mem1_free_bytes() >> 10, wiiu_mem2_rt_free_bytes() >> 10,
            wiiu_mem2_free_bytes() >> 20);
    }
}

void gx2_tex_sweep_scene_rts(void) {
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        oom_backoff_clear_all();
        return;
    }
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_tex_sweep_scene_rts_on_owner(NULL);
    } else {
        gx2_exec_on_owner(gx2_tex_sweep_scene_rts_on_owner, NULL);
    }
}

// Cap non-RT MEM2 texture surfaces at 12 MiB (or dynamic 10/7/5 MiB on retail <= 900 MiB MEM2
// based on live MEM2 free headroom) by evicting cold re-materializable textures (canonical texels
// stay in the guest arena t->addr, so re-binding transparently re-uploads).
// Must only be called out-of-pass (e.g. after GX2WaitForVsync in gx2_present).
size_t gx2_tex_mem2_budget_bytes(void) {
    if (!gx2_tex_is_retail_mem2()) {
        return 12u * 1024u * 1024u;
    }
    size_t mem2_free         = wiiu_mem2_free_bytes();
    size_t movie_free        = wiiu_mem2_movie_free_bytes();
    bool   movie_low         = (wiiu_mem2_movie_total_bytes() > 0u && !wiiu_mem2_movie_is_draining() &&
                                movie_free < (4u << 20));
    size_t avail_contig      = wiiu_mem2_movie_max_alloc_bytes(256u);
    size_t gen_max           = tex_mem2_max_alloc_bytes(256u);
    if (gen_max > avail_contig) avail_contig = gen_max;
    bool   mem2_starved      = (mem2_free < (6u << 20));
    bool   severe_low_contig = (avail_contig < (256u << 10));
    bool   low_contig_ready  = (severe_low_contig && g_gx2.frame_count >= s_tex_trim_low_contig_until);
    if (mem2_starved)                           return 5632u << 10; // 5.5 MiB true MEM2 starvation
    if (low_contig_ready)                       return 6656u << 10; // 6.5 MiB severe <256 KiB contig (cooldown-gated)
    if (mem2_free < (8u << 20))                 return 7168u << 10; // 7.0 MiB gentle low-MEM2 trim (6..8 MiB)
    if (mem2_free >= (16u << 20) && !movie_low) return 10u << 20;   // 10.0 MiB
    if (mem2_free >= (12u << 20))               return 8704u << 10; // 8.5 MiB (> 8.1 MiB Island set)
    return 8704u << 10;                                             // 8.5 MiB (8..12 MiB free; Wave Q12/T5 zero-thrash)
}

size_t gx2_tex_mem2_bytes(void) {
    return __atomic_load_n(&s_tracked_nonrt_mem2_bytes, __ATOMIC_RELAXED);
}

size_t gx2_tex_fg_bytes(void) {
    return __atomic_load_n(&s_tracked_nonrt_fg_bytes, __ATOMIC_RELAXED);
}

static void gx2_tex_trim_mem2_to_target(size_t budget, size_t target,
                                        uint64_t min_idle_frames,
                                        uint64_t small_comp_min_idle_frames,
                                        bool gpu_drained,
                                        uint32_t max_evict) {
    if (!g_gx2.initialized || g_gx2.in_render_pass) return;
    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    size_t mem2_bytes = 0;
    for (uint32_t i = 0; i < s_tracked_tex_count; i++) {
        NvnTexture *t = s_tracked_tex[i];
        if (!t || !t->backend) continue;
        Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
        if (b->is_rt || b->gpu_owned) continue;
        if (!b->image_mem1 && !tex_be_image_fg(b) && b->tex.surface.image && !ptr_in_guest_arena(b->tex.surface.image)) {
            mem2_bytes += b->tex.surface.imageSize;
        }
        if (!b->mip_mem1 && !tex_be_mip_fg(b) && b->tex.surface.mipmaps) mem2_bytes += b->tex.surface.mipmapSize;
    }
    s_tracked_nonrt_mem2_bytes = mem2_bytes;
    if (mem2_bytes <= budget) {
        s_tex_trim_noevict_until = 0ull;
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        return;
    }

    // Wave P: Single-pass O(N) bounded top-K LRU victim selection (eliminates O(64*N) nested scan
    // & 60-120 ms Core-0 eviction stutters during gameplay!). Routine trims evict at most K=10
    // cold textures per call; emergency/drained trims evict up to 64 per pass until <= target.
    OSTime retired     = gpu_drained ? (OSTime)INT64_MAX : GX2GetRetiredTimeStamp();
    uint64_t cur_frame = g_gx2.frame_count;
    uint32_t evicted   = 0u;
    uint32_t limit     = (max_evict == 0u || max_evict > 64u) ? 64u : max_evict;
    bool     hit_cap   = false;

    while (mem2_bytes > target && evicted < limit) {
        uint32_t want = limit - evicted;
        if (want > 16u) want = 16u;
        NvnTexture *cands[16];
        uint64_t    cand_age[16];
        uint32_t    ncands = 0u;

        for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
            NvnTexture *t = s_tracked_tex[i];
            if (!t || !t->backend || t->addr < GUEST_LO || t->addr >= GUEST_HI) continue;
            Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
            if (b->is_rt || b->gpu_owned || ptr_in_guest_arena(b->tex.surface.image)) continue;
            size_t bsz = (!b->image_mem1 && !tex_be_image_fg(b) && b->tex.surface.image ? b->tex.surface.imageSize : 0u) +
                         (!b->mip_mem1 && !tex_be_mip_fg(b) && b->tex.surface.mipmaps ? b->tex.surface.mipmapSize : 0u);
            if (bsz == 0u) continue;
            uint64_t eff_min_idle = min_idle_frames;
            if (b->is_compressed && bsz <= 65536u && small_comp_min_idle_frames > eff_min_idle) {
                eff_min_idle = small_comp_min_idle_frames;
            }
            if (cur_frame < b->last_used_frame + eff_min_idle) continue;
            if (!gpu_drained && retired <= b->last_used_ts) continue;

            uint64_t age = b->last_used_frame;
            if (ncands == want && age >= cand_age[ncands - 1u]) continue;
            uint32_t pos = ncands;
            if (pos < want) {
                ncands++;
            } else {
                pos = want - 1u;
            }
            while (pos > 0u && age < cand_age[pos - 1u]) {
                cands[pos]    = cands[pos - 1u];
                cand_age[pos] = cand_age[pos - 1u];
                pos--;
            }
            cands[pos]    = t;
            cand_age[pos] = age;
        }
        if (ncands == 0u) break;

        for (uint32_t ci = 0u; ci < ncands && mem2_bytes > target && evicted < limit; ci++) {
            NvnTexture *vt = cands[ci];
            if (!vt || !vt->backend || !vt->tracked || vt->tracked_idx < 0) continue;
            int victim = vt->tracked_idx;
            if ((uint32_t)victim >= s_tracked_tex_count || s_tracked_tex[victim] != vt) continue;
            Gx2TexBackend *vb = (Gx2TexBackend *)vt->backend;
            size_t vsz = (!vb->image_mem1 && !tex_be_image_fg(vb) && vb->tex.surface.image && !ptr_in_guest_arena(vb->tex.surface.image)
                          ? vb->tex.surface.imageSize : 0u) +
                         (!vb->mip_mem1 && !tex_be_mip_fg(vb) && vb->tex.surface.mipmaps ? vb->tex.surface.mipmapSize : 0u);
            size_t vfg = tex_fg_surface_bytes(vb);
            uint64_t vb_eff_min_idle = min_idle_frames;
            if (vb->is_compressed && vsz <= 65536u && small_comp_min_idle_frames > vb_eff_min_idle) {
                vb_eff_min_idle = small_comp_min_idle_frames;
            }
            OSTime ev_retire_ts;
            if (gpu_drained) {
                ev_retire_ts = 0;
            } else if (vb_eff_min_idle >= 4u && retired > vb->last_used_ts) {
                ev_retire_ts = retired;
            } else {
                ev_retire_ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
            }
            scrub_pending_for_backend(vb, ev_retire_ts);
            gx2_replay_forget_tex(&vb->tex);
            linear_hash_forget(vb);
            if (!ptr_in_guest_arena(vb->tex.surface.image)) {
                defer_free_ptr_fg(vb->tex.surface.image, vb->image_mem1,
                                  tex_be_image_fg(vb), tex_be_fg_epoch(vb), ev_retire_ts);
            }
            defer_free_ptr_fg(vb->tex.surface.mipmaps, vb->mip_mem1,
                              tex_be_mip_fg(vb), tex_be_fg_epoch(vb), ev_retire_ts);
            defer_free_ptr(vb->db.hiZPtr, vb->hiz_mem1, ev_retire_ts);
            if (vfg > 0u) {
                s_tracked_nonrt_fg_bytes = (s_tracked_nonrt_fg_bytes > vfg)
                    ? (s_tracked_nonrt_fg_bytes - vfg) : 0u;
            }
            if (vt->addr >= GUEST_LO && vt->addr < GUEST_HI && vb->guest_size > 0ull) {
                uint32_t tp0, tp1;
                if (guest_page_range(vt->addr, vb->guest_size, &tp0, &tp1)) {
                    for (uint32_t tp = tp0; tp <= tp1; tp++) {
                        if (s_tracked_tex_page_cnt[tp] > 0u && --s_tracked_tex_page_cnt[tp] == 0u) {
                            ppc_atomic_and_u32(&s_tracked_tex_pages[tp >> 5], ~(1u << (tp & 31u)));
                        }
                    }
                }
            }
            gx2_tex_set_drs(vb, 1.0f, 1.0f);
            free(vb);
            vt->backend     = NULL;
            vt->tracked     = false;
            vt->tracked_idx = -1;
            uint32_t last = s_tracked_tex_count - 1u;
            NvnTexture *moved = s_tracked_tex[last];
            s_tracked_tex[victim] = moved;
            if ((uint32_t)victim != last && moved) {
                moved->tracked_idx = victim;
            }
            s_tracked_tex[last] = NULL;
            s_tracked_tex_count = last;
            if (last == 0u) {
                s_tracked_min_ga = ~0ull;
                s_tracked_max_ga = 0ull;
            }
            mem2_bytes = (mem2_bytes > vsz) ? (mem2_bytes - vsz) : 0u;
            evicted++;
        }
        if (evicted >= limit && mem2_bytes > target) {
            hit_cap = true;
            break;
        }
    }
    s_tracked_nonrt_mem2_bytes = mem2_bytes;
    // Only apply 120-frame no-evict backoff when we exhausted all eligible victims (NOT when we
    // intentionally stopped at routine max_evict=10 to keep frame times stutter-free!).
    s_tex_trim_noevict_until = (mem2_bytes > target && !hit_cap)
        ? (g_gx2.frame_count + 120ull) : 0ull;
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
    if (evicted > 0u) {
#ifdef __WIIU__
        wiiu_twin_note_tex_evict(evicted);
#endif
        wiiu_mem2_free_cache_invalidate();
        LOG("[gx2] LRU evicted %u cold textures (non-RT MEM2 now %zu KiB, MEM2 free=%zu MiB)\n",
            evicted, mem2_bytes >> 10, wiiu_mem2_free_bytes() >> 20);
    }
}

void gx2_tex_trim_mem2_budget(void) {
    // Wave T5: Distinguish true MEM2 starvation (< 6 MiB) from benign 256..512 KiB contiguous
    // fragmentation when MEM2 free >= 8 MiB (prevents 447-eviction LRU thrash storms while keeping
    // on-demand OOM reclaim in gx2_tex_reclaim_mem2_on_owner 100% intact). Severe < 256 KiB
    // contiguous fragmentation uses a 180-frame cooldown and bounded cold-only batch (max 16).
    size_t mem2_free         = wiiu_mem2_free_bytes();
    size_t movie_free        = wiiu_mem2_movie_free_bytes();
    bool   movie_low         = (wiiu_mem2_movie_total_bytes() > 0u && !wiiu_mem2_movie_is_draining() &&
                                movie_free < (4u << 20));
    size_t avail_contig      = wiiu_mem2_movie_max_alloc_bytes(256u);
    size_t gen_max           = tex_mem2_max_alloc_bytes(256u);
    if (gen_max > avail_contig) avail_contig = gen_max;
    bool   mem2_starved      = (mem2_free < (6u << 20));
    bool   severe_low_contig = (avail_contig < (256u << 10));
    bool   low_contig_ready  = (severe_low_contig && g_gx2.frame_count >= s_tex_trim_low_contig_until);
    if (!mem2_starved && !low_contig_ready &&
        g_gx2.frame_count < s_tex_trim_noevict_until) {
        return;
    }
    if (gx2_tex_is_retail_mem2()) {
        // Retail Wii U: zero-thrash dynamic texture LRU tiers scaled to live MEM2 headroom,
        // movie_slab headroom, and cooldown-gated < 256 KiB contiguous starvation.
        size_t   budget, target;
        uint64_t min_idle, small_idle;
        uint32_t max_ev;
        if (mem2_starved) {
            budget     = 5632u << 10; // 5.5 MiB true MEM2 starvation (< 6 MiB free)
            target     = 4608u << 10; // 4.5 MiB
            min_idle   = (mem2_free < (4u << 20)) ? 1u : 8u;
            small_idle = 45u;
            max_ev     = 32u;
        } else if (low_contig_ready) {
            s_tex_trim_low_contig_until = g_gx2.frame_count + 180ull; // 6s cooldown at 30 FPS
            budget     = 6656u << 10; // 6.5 MiB bounded cold-only defrag trim
            target     = 5632u << 10; // 5.5 MiB
            min_idle   = 30u;
            small_idle = 120u;
            max_ev     = 16u;
        } else if (mem2_free < (8u << 20)) {
            budget     = 7168u << 10; // 7.0 MiB gentle low-MEM2 trim (6..8 MiB free)
            target     = 6144u << 10; // 6.0 MiB
            min_idle   = 60u;
            small_idle = 120u;
            max_ev     = 16u;
        } else if (mem2_free >= (16u << 20) && !movie_low) {
            budget     = 10u << 20;   // 10.0 MiB
            target     = 8704u << 10; // 8.5 MiB
            min_idle   = 60u;
            small_idle = 240u;
            max_ev     = 10u;
        } else if (mem2_free >= (12u << 20)) {
            budget     = 8704u << 10; // 8.5 MiB
            target     = 7680u << 10; // 7.5 MiB
            min_idle   = 45u;
            small_idle = 180u;
            max_ev     = 10u;
        } else {
            budget     = 8704u << 10; // 8.5 MiB (8..12 MiB free; > 8.1 MiB Day-1 working set)
            target     = 7936u << 10; // 7.75 MiB
            min_idle   = 20u;
            small_idle = 90u;
            max_ev     = 16u;
        }
        gx2_tex_trim_mem2_to_target(budget, target, min_idle, small_idle, false, max_ev);
    } else {
        const size_t budget = gx2_tex_mem2_budget_bytes();
        uint64_t min_idle = 180u;
        if (mem2_starved)                 min_idle = 4u;
        else if (mem2_free < (10u << 20)) min_idle = 15u;
        else if (mem2_free < (16u << 20)) min_idle = 30u;
        if (low_contig_ready && !mem2_starved) {
            s_tex_trim_low_contig_until = g_gx2.frame_count + 180ull;
        }
        uint32_t max_ev = (mem2_starved || low_contig_ready || mem2_free < (12u << 20)) ? 32u : 10u;
        gx2_tex_trim_mem2_to_target(budget, (budget * 3u) / 4u, min_idle, 180u, false, max_ev);
    }
}

typedef struct Mem2ReclaimReq {
    size_t need;
    size_t align;
    bool   is_rt;
    bool   is_primary_tier1;
    bool   already_drained;
    bool   ok;
} Mem2ReclaimReq;

static void evict_rt_recycle_mem2_oldest_first(OSTime retired_ts, bool rt_heap_active,
                                               size_t need, size_t align) {
    if (!s_rt_recycle) return;
    if (!rt_heap_active) {
        for (;;) {
            int best = -1;
            for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
                const RetiredRtSurface *r = &s_rt_recycle[i];
                if (!r->used) continue;
                bool has_mem2 = (r->image && !r->image_mem1) ||
                                (r->mipmaps && !r->mip_mem1) ||
                                (r->hiZPtr && !r->hiz_mem1);
                if (!has_mem2) continue;
                if (r->retire_ts > retired_ts) continue;
                if (best < 0 || r->retire_frame < s_rt_recycle[best].retire_frame) {
                    best = (int)i;
                }
            }
            if (best < 0) break;
            RetiredRtSurface *ev = &s_rt_recycle[best];
            gx2_tex_free_mem(ev->image,   ev->image_mem1);
            gx2_tex_free_mem(ev->mipmaps, ev->mip_mem1);
            gx2_tex_free_mem(ev->hiZPtr,  ev->hiz_mem1);
            ev->used = false;
        }
        return;
    }

    // 2-pass eviction when rt_heap_active:
    // Pass 1: evict stale entries (retire_frame + 1 < cur_frame) oldest-first.
    uint64_t cur_frame = g_gx2.frame_count;
    for (;;) {
        if (wiiu_mem2_rt_max_alloc_bytes(align) >= need) return;
        int best = -1;
        for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
            const RetiredRtSurface *r = &s_rt_recycle[i];
            if (!r->used) continue;
            if (!wiiu_mem2_rt_owns(r->image) &&
                !wiiu_mem2_rt_owns(r->mipmaps) &&
                !wiiu_mem2_rt_owns(r->hiZPtr) &&
                !wiiu_mem2_movie_owns(r->image) &&
                !wiiu_mem2_movie_owns(r->mipmaps) &&
                !wiiu_mem2_movie_owns(r->hiZPtr)) {
                continue;
            }
            if (r->retire_ts > retired_ts) continue;
            if (r->retire_frame + 1ull >= cur_frame) continue;
            if (best < 0 || r->retire_frame < s_rt_recycle[best].retire_frame) {
                best = (int)i;
            }
        }
        if (best < 0) break;
        RetiredRtSurface *ev = &s_rt_recycle[best];
        gx2_tex_free_mem(ev->image,   ev->image_mem1);
        gx2_tex_free_mem(ev->mipmaps, ev->mip_mem1);
        gx2_tex_free_mem(ev->hiZPtr,  ev->hiz_mem1);
        ev->used = false;
    }
    if (wiiu_mem2_rt_max_alloc_bytes(align) >= need) return;

    // Pass 2: ONLY evict fresh 1-frame-old entries if mem2_rt or movie_slab free + total
    // retired bytes in s_rt_recycle for that pool can plausibly satisfy need (so a fragmented
    // large RT miss never wipes live small ping-pong transient RTs out of s_rt_recycle every frame).
    size_t fresh_rt_bytes    = 0u;
    size_t fresh_movie_bytes = 0u;
    for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
        const RetiredRtSurface *r = &s_rt_recycle[i];
        if (!r->used || r->retire_ts > retired_ts) continue;
        if (wiiu_mem2_rt_owns(r->image))      fresh_rt_bytes    += (size_t)r->imageSize;
        if (wiiu_mem2_rt_owns(r->mipmaps))    fresh_rt_bytes    += (size_t)r->mipmapSize;
        if (wiiu_mem2_rt_owns(r->hiZPtr))     fresh_rt_bytes    += (size_t)r->hiZSize;
        if (wiiu_mem2_movie_owns(r->image))   fresh_movie_bytes += (size_t)r->imageSize;
        if (wiiu_mem2_movie_owns(r->mipmaps)) fresh_movie_bytes += (size_t)r->mipmapSize;
        if (wiiu_mem2_movie_owns(r->hiZPtr))  fresh_movie_bytes += (size_t)r->hiZSize;
    }
    bool can_rt    = (fresh_rt_bytes > 0u && wiiu_mem2_rt_free_bytes() + fresh_rt_bytes >= need);
    bool can_movie = (!wiiu_mem2_movie_is_draining() && fresh_movie_bytes > 0u &&
                      wiiu_mem2_movie_free_bytes() + fresh_movie_bytes >= need);
    if (!can_rt && !can_movie) {
        return;
    }
    for (;;) {
        if (wiiu_mem2_rt_max_alloc_bytes(align) >= need ||
            (!wiiu_mem2_movie_is_draining() && wiiu_mem2_movie_max_alloc_bytes(align) >= need)) {
            return;
        }
        int best = -1;
        for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
            const RetiredRtSurface *r = &s_rt_recycle[i];
            if (!r->used) continue;
            bool in_rt = wiiu_mem2_rt_owns(r->image) ||
                         wiiu_mem2_rt_owns(r->mipmaps) ||
                         wiiu_mem2_rt_owns(r->hiZPtr);
            bool in_movie = wiiu_mem2_movie_owns(r->image) ||
                            wiiu_mem2_movie_owns(r->mipmaps) ||
                            wiiu_mem2_movie_owns(r->hiZPtr);
            if (!((can_rt && in_rt) || (can_movie && in_movie))) {
                continue;
            }
            if (r->retire_ts > retired_ts) continue;
            if (best < 0 || r->retire_frame < s_rt_recycle[best].retire_frame) {
                best = (int)i;
            }
        }
        if (best < 0) break;
        RetiredRtSurface *ev = &s_rt_recycle[best];
        gx2_tex_free_mem(ev->image,   ev->image_mem1);
        gx2_tex_free_mem(ev->mipmaps, ev->mip_mem1);
        gx2_tex_free_mem(ev->hiZPtr,  ev->hiz_mem1);
        ev->used = false;
    }
}

static bool has_inflight_mem2_entries(bool rt_heap_active, OSTime retired_ts) {
    if (s_deferred_free) {
        for (uint32_t i = 0u; i < s_deferred_free_count; i++) {
            if (!s_deferred_free[i].in_mem1 && !s_deferred_free[i].is_fg &&
                (!rt_heap_active || wiiu_mem2_rt_owns(s_deferred_free[i].ptr))) {
                return true;
            }
        }
    }
    if (s_rt_recycle) {
        for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
            const RetiredRtSurface *r = &s_rt_recycle[i];
            if (!r->used) continue;
            if (r->retire_ts <= retired_ts) continue;
            bool has_mem2 = rt_heap_active
                ? (wiiu_mem2_rt_owns(r->image) || wiiu_mem2_rt_owns(r->mipmaps) || wiiu_mem2_rt_owns(r->hiZPtr))
                : ((r->image && !r->image_mem1) || (r->mipmaps && !r->mip_mem1) || (r->hiZPtr && !r->hiz_mem1));
            if (has_mem2) return true;
        }
    }
    return false;
}

static void unlink_tracked_backend_locked(NvnTexture *t, Gx2TexBackend *b);
static void destroy_unlinked_retired_backend_on_owner(NvnTexture *t, Gx2TexBackend *b);
static void evict_tracked_backend_drained_locked(NvnTexture *t, Gx2TexBackend *b);
static inline bool backend_has_pending_copy(const Gx2TexBackend *b);

static inline bool backend_in_rt_heap(const Gx2TexBackend *b) {
    if (!b) return false;
    return (!b->image_mem1 && wiiu_mem2_rt_owns(b->tex.surface.image)) ||
           (!b->mip_mem1   && wiiu_mem2_rt_owns(b->tex.surface.mipmaps)) ||
           (!b->hiz_mem1   && wiiu_mem2_rt_owns(b->db.hiZPtr));
}

static inline size_t backend_rt_heap_bytes(const Gx2TexBackend *b) {
    if (!b) return 0u;
    size_t sz = 0u;
    if (!b->image_mem1 && wiiu_mem2_rt_owns(b->tex.surface.image))   sz += b->tex.surface.imageSize;
    if (!b->mip_mem1   && wiiu_mem2_rt_owns(b->tex.surface.mipmaps)) sz += b->tex.surface.mipmapSize;
    if (!b->hiz_mem1   && wiiu_mem2_rt_owns(b->db.hiZPtr))           sz += b->db.hiZSize;
    return sz;
}

static inline bool backend_in_movie_slab(const Gx2TexBackend *b) {
    if (!b) return false;
    return (!b->image_mem1 && wiiu_mem2_movie_owns(b->tex.surface.image)) ||
           (!b->mip_mem1   && wiiu_mem2_movie_owns(b->tex.surface.mipmaps)) ||
           (!b->hiz_mem1   && wiiu_mem2_movie_owns(b->db.hiZPtr));
}

static inline size_t backend_movie_slab_bytes(const Gx2TexBackend *b) {
    if (!b) return 0u;
    size_t sz = 0u;
    if (!b->image_mem1 && wiiu_mem2_movie_owns(b->tex.surface.image))   sz += b->tex.surface.imageSize;
    if (!b->mip_mem1   && wiiu_mem2_movie_owns(b->tex.surface.mipmaps)) sz += b->tex.surface.mipmapSize;
    if (!b->hiz_mem1   && wiiu_mem2_movie_owns(b->db.hiZPtr))           sz += b->db.hiZSize;
    return sz;
}

// Protect once-rendered persistent FieldUnitUIMap island-selection preview RTs (RGBA16F
// 0x29, 320x320 / 360x360 / 640x640 / 720x720, 1 mip, 1 layer, 1 slice) from idle RT eviction
// while Timmy/Tommy dialogue runs in cDeparture. Still cleanly freed on nvnMemoryPoolFinalize
// via gx2_tex_evict_guest_range() when cDeparture exits before cOpeningMovie (zero leak).
static inline bool is_persistent_ui_map_rt(const Gx2TexBackend *b) {
    if (!b || !b->is_rt || b->is_depth) return false;
    if (b->nvn_fmt != 0x29u || b->levels > 1u || b->layers > 1u || b->depth > 1u) return false;
    return (b->width == 320u && b->height == 320u) ||
           (b->width == 360u && b->height == 360u) ||
           (b->width == 640u && b->height == 640u) ||
           (b->width == 720u && b->height == 720u);
}

// Protect GfxPauseMgr / GameCaptureBuffer's once-captured 1280x720 RGB10A2 (0x3D,
// agl 0x22 -> NVN 0x3D, 3600 KiB) / RGBA8 fullscreen RT from runtime idle eviction while
// UI menus (cMap/cMenuProfile) stay open. Still cleanly evicted during cOpeningMovie H264DEC
// drain (stop_need == 0 / prepare_for_movie).
static inline bool is_gfx_pause_rt(const Gx2TexBackend *b) {
    if (!b || !b->is_rt || b->is_depth) return false;
    return ((b->nvn_fmt == 0x3Du || b->nvn_fmt == 0x38u || b->nvn_fmt == 0x25u) &&
            b->width == 1280u && b->height == 720u &&
            b->levels <= 1u && b->layers <= 1u && b->depth <= 1u);
}

// Protect persistent ColorCorrection 3D LUT RTs (e.g. PhotoFilterMgr's 8x8x8 and
// ModelScene's 16x16x16 R11G11B10F 0x3F 3D LUTs, <=32 KiB) from ALL idle eviction:
// ACNH clears [cc+0x23f8] bit 1 after rendering once, so evicting them causes Layer 4
// GameCaptureBuffer::draw -> ColorCorrection::draw to sample an all-zero 3D LUT and wipe
// Layer 0 + Layer 3 (Passport) to pure RGB(0,0,0) black! Freed on nvnMemoryPoolFinalize.
static inline bool is_persistent_clut_3d_rt(const Gx2TexBackend *b) {
    if (!b || !b->is_rt || b->is_depth) return false;
    return (b->nvn_fmt == 0x3Fu && b->depth > 1u &&
            b->width <= 32u && b->height <= 32u && b->depth <= 32u &&
            b->levels <= 1u && b->layers <= 1u);
}

// Protect persistent OekakiDrawer / UI canvas RTs (512x320 bulletin/letter canvas and
// 1230x780 full UI canvas) from idle RT eviction and HOME foreground MEM1 eviction.
static inline bool is_persistent_oekaki_rt(const Gx2TexBackend *b) {
    if (!b || b->is_depth) return false;
    return (b->levels <= 1u && b->layers <= 1u && b->depth <= 1u &&
            ((b->width == 512u && b->height == 320u) ||
             (b->width == 1230u && b->height == 780u)));
}

// Evict GPU-retired, idle !is_window && !pinned RTs living in mem2_rt (and optionally movie_slab).
// When stop_need > 0, evicts oldest-first until mem2_rt (or movie_slab when include_movie_slab)
// can satisfy stop_need; when stop_need == 0 (e.g. prepare_for_movie), sweeps all matching idle RTs.
static size_t gx2_tex_evict_idle_rts_in_rt_heap_on_owner(OSTime retired, uint64_t min_idle_frames,
                                                         bool strict_gt, size_t stop_need, size_t align,
                                                         bool include_movie_slab) {
    if (align < 256u) align = 256u;
    uint32_t evicted     = 0u;
    size_t   freed       = 0u;
    bool     drained     = (retired == (OSTime)INT64_MAX);
    bool     was_in_pass = g_gx2.in_render_pass;
    uint64_t cur_frame   = g_gx2.frame_count;
    bool     movie_ok    = include_movie_slab && !wiiu_mem2_movie_is_draining();

    if (stop_need == 0u) {
        enum { RT_HEAP_EVICT_BATCH_MAX = 64u };
        NvnTexture    *ev_t[RT_HEAP_EVICT_BATCH_MAX];
        Gx2TexBackend *ev_b[RT_HEAP_EVICT_BATCH_MAX];
        for (;;) {
            uint32_t n = 0u;
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            uint32_t i = 0u;
            while (i < s_tracked_tex_count && n < RT_HEAP_EVICT_BATCH_MAX) {
                NvnTexture *t = s_tracked_tex[i];
                Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
                if (!b || !b->is_rt || b->is_pinned_shadow || is_persistent_ui_map_rt(b) ||
                    is_persistent_clut_3d_rt(b) || is_persistent_oekaki_rt(b) ||
                    (t->flags & NVN_TEX_HOST_WINDOW) != 0u ||
                    (!backend_in_rt_heap(b) && !(movie_ok && backend_in_movie_slab(b))) ||
                    backend_has_pending_copy(b)) {
                    i++;
                    continue;
                }
                bool idle_ok = (cur_frame > b->last_used_frame) &&
                               (strict_gt ? ((cur_frame - b->last_used_frame) > min_idle_frames)
                                          : ((cur_frame - b->last_used_frame) >= min_idle_frames));
                if (!idle_ok) {
                    i++;
                    continue;
                }
                if (!drained && tex_compute_retire_ts(b) > retired) {
                    i++;
                    continue;
                }
                freed += backend_rt_heap_bytes(b) + (movie_ok ? backend_movie_slab_bytes(b) : 0u);
                unlink_tracked_backend_locked(t, b);
                ev_t[n] = t;
                ev_b[n] = b;
                n++;
            }
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
            if (n == 0u) break;
            for (uint32_t k = 0u; k < n; k++) {
                destroy_unlinked_retired_backend_on_owner(ev_t[k], ev_b[k]);
                evicted++;
            }
            if (n < RT_HEAP_EVICT_BATCH_MAX) break;
        }
    } else {
        while (wiiu_mem2_rt_max_alloc_bytes(align) < stop_need &&
               (!movie_ok || wiiu_mem2_movie_max_alloc_bytes(align) < stop_need)) {
            NvnTexture    *vt = NULL;
            Gx2TexBackend *vb = NULL;
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            int victim = -1;
            uint64_t oldest = ~0ull;
            for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
                NvnTexture *t = s_tracked_tex[i];
                Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
                if (!b || !b->is_rt || b->is_pinned_shadow || is_persistent_ui_map_rt(b) ||
                    is_gfx_pause_rt(b) || is_persistent_clut_3d_rt(b) || is_persistent_oekaki_rt(b) ||
                    (t->flags & NVN_TEX_HOST_WINDOW) != 0u ||
                    (!backend_in_rt_heap(b) && !(movie_ok && backend_in_movie_slab(b))) ||
                    backend_has_pending_copy(b)) {
                    continue;
                }
                bool idle_ok = (cur_frame > b->last_used_frame) &&
                               (strict_gt ? ((cur_frame - b->last_used_frame) > min_idle_frames)
                                          : ((cur_frame - b->last_used_frame) >= min_idle_frames));
                if (!idle_ok) continue;
                if (!drained && tex_compute_retire_ts(b) > retired) continue;
                if (b->last_used_frame < oldest) {
                    oldest = b->last_used_frame;
                    victim = (int)i;
                }
            }
            if (victim >= 0) {
                vt = s_tracked_tex[victim];
                vb = (Gx2TexBackend *)vt->backend;
                freed += backend_rt_heap_bytes(vb) + (movie_ok ? backend_movie_slab_bytes(vb) : 0u);
                unlink_tracked_backend_locked(vt, vb);
            }
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
            if (!vt || !vb) break;
            destroy_unlinked_retired_backend_on_owner(vt, vb);
            evicted++;
        }
    }
    if (was_in_pass && !g_gx2.in_render_pass) {
        gx2_replay_invalidate_state_cache();
    }
    if (evicted > 0u) {
#ifdef __WIIU__
        wiiu_twin_note_tex_evict(evicted);
#endif
        wiiu_mem2_free_cache_invalidate();
        LOG("[gx2/tex] %s evicted %u idle RTs (min_idle=%llu, -%zu KiB, rt_free=%zu KiB, rt_max=%zu KiB, movie_free=%zu KiB, movie_max=%zu KiB)\n",
            movie_ok ? "mem2_rt+movie" : "mem2_rt",
            (unsigned)evicted, (unsigned long long)min_idle_frames,
            freed >> 10, wiiu_mem2_rt_free_bytes() >> 10,
            wiiu_mem2_rt_max_alloc_bytes(align) >> 10,
            wiiu_mem2_movie_free_bytes() >> 10,
            wiiu_mem2_movie_max_alloc_bytes(align) >> 10);
    }
    return freed;
}

// Evict GPU-retired, idle (>= min_idle_frames) non-window, non-pinned, non-UIMap RTs living in
// movie_slab oldest-first until movie_slab can satisfy stop_need (defense-in-depth for non-RT
// TEX allocations when movie_slab is fragmented by stale scene RTs; zero GPU drain).
static size_t gx2_tex_evict_idle_rts_in_movie_slab_on_owner(OSTime retired, uint64_t min_idle_frames,
                                                            size_t stop_need, size_t align) {
    if (wiiu_mem2_movie_is_draining() || stop_need == 0u) return 0u;
    if (align < 256u) align = 256u;
    uint32_t evicted     = 0u;
    size_t   freed       = 0u;
    bool     drained     = (retired == (OSTime)INT64_MAX);
    bool     was_in_pass = g_gx2.in_render_pass;
    uint64_t cur_frame   = g_gx2.frame_count;

    while (wiiu_mem2_movie_max_alloc_bytes(align) < stop_need) {
        NvnTexture    *vt = NULL;
        Gx2TexBackend *vb = NULL;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        int victim = -1;
        uint64_t oldest = ~0ull;
        for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
            NvnTexture *t = s_tracked_tex[i];
            Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
            if (!b || !b->is_rt || b->is_pinned_shadow || is_persistent_ui_map_rt(b) ||
                is_gfx_pause_rt(b) || is_persistent_clut_3d_rt(b) || is_persistent_oekaki_rt(b) ||
                (t->flags & NVN_TEX_HOST_WINDOW) != 0u || !backend_in_movie_slab(b) ||
                backend_has_pending_copy(b)) {
                continue;
            }
            if (cur_frame <= b->last_used_frame || (cur_frame - b->last_used_frame) < min_idle_frames) {
                continue;
            }
            if (!drained && tex_compute_retire_ts(b) > retired) continue;
            if (b->last_used_frame < oldest) {
                oldest = b->last_used_frame;
                victim = (int)i;
            }
        }
        if (victim >= 0) {
            vt = s_tracked_tex[victim];
            vb = (Gx2TexBackend *)vt->backend;
            freed += backend_movie_slab_bytes(vb);
            unlink_tracked_backend_locked(vt, vb);
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (!vt || !vb) break;
        destroy_unlinked_retired_backend_on_owner(vt, vb);
        evicted++;
    }
    if (was_in_pass && !g_gx2.in_render_pass) {
        gx2_replay_invalidate_state_cache();
    }
    if (evicted > 0u) {
#ifdef __WIIU__
        wiiu_twin_note_tex_evict(evicted);
#endif
        wiiu_mem2_free_cache_invalidate();
        LOG("[gx2/tex] movie_slab evicted %u idle RTs for TEX (min_idle=%llu, -%zu KiB, movie_free=%zu KiB, movie_max=%zu KiB)\n",
            (unsigned)evicted, (unsigned long long)min_idle_frames,
            freed >> 10, wiiu_mem2_movie_free_bytes() >> 10,
            wiiu_mem2_movie_max_alloc_bytes(align) >> 10);
    }
    return freed;
}

static inline bool backend_in_mem1(const Gx2TexBackend *b) {
    if (!b) return false;
    return (b->image_mem1 && b->tex.surface.image != NULL) ||
           (b->mip_mem1   && b->tex.surface.mipmaps != NULL) ||
           (b->hiz_mem1   && b->db.hiZPtr != NULL);
}

static inline size_t backend_mem1_bytes(const Gx2TexBackend *b) {
    if (!b) return 0u;
    size_t sz = 0u;
    if (b->image_mem1 && b->tex.surface.image)   sz += b->tex.surface.imageSize;
    if (b->mip_mem1   && b->tex.surface.mipmaps) sz += b->tex.surface.mipmapSize;
    if (b->hiz_mem1   && b->db.hiZPtr)           sz += b->db.hiZSize;
    return sz;
}

static inline bool backend_has_pending_copy(const Gx2TexBackend *b) {
    if (!b || s_pending_count == 0u) return false;
    for (uint32_t i = 0u; i < s_pending_count; i++) {
        const PendingCopy *pc = &s_pending[i];
        if (pc->skipped) continue;
        if (pc->dst_surf == &b->tex.surface ||
            pc->mark_ready == b ||
            (b->tex.surface.image && pc->src_surf.image == b->tex.surface.image)) {
            return true;
        }
    }
    return false;
}

// Safely evict GPU-retired, idle !is_window && !is_pinned_shadow RTs backed by 32 MiB eDRAM MEM1.
// Guarantees zero GPU UAF (enforces last_used_frame < cur_frame, idle >= eff_min_idle,
// !backend_has_pending_copy, and GPU timestamp retirement <= retired) and zero mutex deadlock
// (unlinks under s_tracked_lock, then runs replay forget + MEM1 free outside the lock).
// Evicted NvnTextures have t->backend = NULL and cleanly lazy-reallocate if ever re-bound.
static size_t gx2_tex_evict_idle_mem1_rts_ex_on_owner(OSTime retired, uint32_t min_idle_frames,
                                                      size_t stop_need_contig, size_t stop_need_total,
                                                      size_t align) {
    if (!g_gx2.initialized) return 0u;
    if (g_gx2.owner_thread && OSGetCurrentThread() != g_gx2.owner_thread) return 0u;
    if (align < 256u) align = 256u;
    if (stop_need_total < stop_need_contig) stop_need_total = stop_need_contig;

    uint64_t eff_min_idle = (min_idle_frames == 0u) ? 1ull : (uint64_t)min_idle_frames;
    uint64_t cur_frame    = g_gx2.frame_count;
    if (cur_frame < eff_min_idle) return 0u;

    bool     drained     = (retired == (OSTime)INT64_MAX);
    bool     was_in_pass = g_gx2.in_render_pass;
    uint32_t evicted     = 0u;
    size_t   freed       = 0u;

    if (stop_need_contig == 0u && stop_need_total == 0u) {
        enum { MEM1_EVICT_BATCH_MAX = 32u };
        NvnTexture    *batch_t[MEM1_EVICT_BATCH_MAX];
        Gx2TexBackend *batch_b[MEM1_EVICT_BATCH_MAX];
        for (;;) {
            uint32_t n = 0u;
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            uint32_t i = 0u;
            while (i < s_tracked_tex_count && n < MEM1_EVICT_BATCH_MAX) {
                NvnTexture *t = s_tracked_tex[i];
                Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
                if (!b || !b->is_rt || b->is_pinned_shadow || is_persistent_ui_map_rt(b) ||
                    is_gfx_pause_rt(b) || is_persistent_clut_3d_rt(b) || is_persistent_oekaki_rt(b) ||
                    (t->flags & NVN_TEX_HOST_WINDOW) != 0u ||
                    !backend_in_mem1(b) || backend_has_pending_copy(b) ||
                    b->last_used_frame >= cur_frame) {
                    i++;
                    continue;
                }
                uint64_t idle_frames = cur_frame - b->last_used_frame;
                if (idle_frames < eff_min_idle) {
                    i++;
                    continue;
                }
                if (!drained && tex_compute_retire_ts(b) > retired) {
                    i++;
                    continue;
                }
                freed += backend_mem1_bytes(b);
                unlink_tracked_backend_locked(t, b);
                batch_t[n] = t;
                batch_b[n] = b;
                n++;
            }
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
            if (n == 0u) break;
            for (uint32_t k = 0u; k < n; k++) {
                destroy_unlinked_retired_backend_on_owner(batch_t[k], batch_b[k]);
                evicted++;
            }
            if (n < MEM1_EVICT_BATCH_MAX) break;
        }
    } else {
        bool want_head = (stop_need_contig >= MEM1_TIER2_MAX_BYTES);
        while (!mem1_has_room(stop_need_contig, stop_need_total, align)) {
            NvnTexture    *vt = NULL;
            Gx2TexBackend *vb = NULL;
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            int      victim           = -1;
            bool     best_zone_match  = false;
            uint64_t best_last_frame  = ~0ull;
            size_t   best_mem1_sz     = 0u;
            for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
                NvnTexture *t = s_tracked_tex[i];
                Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
                if (!b || !b->is_rt || b->is_pinned_shadow || is_persistent_ui_map_rt(b) ||
                    is_gfx_pause_rt(b) || is_persistent_clut_3d_rt(b) || is_persistent_oekaki_rt(b) ||
                    (t->flags & NVN_TEX_HOST_WINDOW) != 0u ||
                    !backend_in_mem1(b) || backend_has_pending_copy(b) ||
                    b->last_used_frame >= cur_frame) {
                    continue;
                }
                uint64_t idle_frames = cur_frame - b->last_used_frame;
                if (idle_frames < eff_min_idle) continue;
                if (!drained && tex_compute_retire_ts(b) > retired) continue;
                bool   cur_head       = (b->image_mem1 && b->tex.surface.imageSize >= MEM1_TIER2_MAX_BYTES);
                bool   cur_zone_match = (cur_head == want_head);
                size_t cur_sz         = backend_mem1_bytes(b);
                bool   better         = false;
                if (victim < 0) {
                    better = true;
                } else if (cur_zone_match != best_zone_match) {
                    better = cur_zone_match;
                } else if (b->last_used_frame != best_last_frame) {
                    better = (b->last_used_frame < best_last_frame);
                } else if (cur_sz > best_mem1_sz) {
                    better = true;
                }
                if (better) {
                    victim          = (int)i;
                    best_zone_match = cur_zone_match;
                    best_last_frame = b->last_used_frame;
                    best_mem1_sz    = cur_sz;
                }
            }
            if (victim >= 0) {
                vt = s_tracked_tex[victim];
                vb = (Gx2TexBackend *)vt->backend;
                freed += backend_mem1_bytes(vb);
                unlink_tracked_backend_locked(vt, vb);
            }
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
            if (!vt || !vb) break;
            destroy_unlinked_retired_backend_on_owner(vt, vb);
            evicted++;
        }
    }

    if (was_in_pass && !g_gx2.in_render_pass) {
        gx2_replay_invalidate_state_cache();
    }
    if (evicted > 0u) {
#ifdef __WIIU__
        wiiu_twin_note_tex_evict(evicted);
#endif
        LOG("[gx2/tex] MEM1 evicted %u idle RTs (min_idle=%u, -%zu KiB, mem1_free=%zu KiB, mem1_max=%zu KiB)\n",
            (unsigned)evicted, (unsigned)eff_min_idle, freed >> 10,
            wiiu_mem1_free_bytes() >> 10, wiiu_mem1_max_alloc_bytes(align) >> 10);
    }
    return freed;
}

static size_t gx2_tex_evict_idle_mem1_rts_on_owner(uint32_t min_idle_frames) {
    OSTime retired = g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0;
    return gx2_tex_evict_idle_mem1_rts_ex_on_owner(retired, min_idle_frames, 0u, 0u, 256u);
}

// Non-draining periodic & scene-boundary idle RT sweep across movie_slab and mem2_rt.
// Strictly protects pinned shadows, persistent UI maps, GfxPauseMgr captures, persistent 3D CLUTs,
// and NVN_TEX_HOST_WINDOW swapchain RTs; unlinks under s_tracked_lock and frees outside the lock.
static size_t gx2_tex_sweep_idle_mem2_rts_on_owner(OSTime retired, uint64_t movie_min_idle, uint64_t rt_min_idle) {
    if (!g_gx2.initialized) return 0u;
    if (g_gx2.owner_thread && OSGetCurrentThread() != g_gx2.owner_thread) return 0u;
    bool movie_ok = (movie_min_idle > 0ull) && !wiiu_mem2_movie_is_draining() && (wiiu_mem2_movie_total_bytes() > 0u);
    bool rt_ok    = (rt_min_idle > 0ull)    && (wiiu_mem2_rt_total_bytes() > 0u);
    if (!movie_ok && !rt_ok) return 0u;

    uint64_t cur_frame   = g_gx2.frame_count;
    bool     drained     = (retired == (OSTime)INT64_MAX);
    bool     was_in_pass = g_gx2.in_render_pass;
    uint32_t evicted     = 0u;
    size_t   freed_movie = 0u;
    size_t   freed_rt    = 0u;

    enum { MEM2_RT_SWEEP_BATCH_MAX = 32u };
    NvnTexture    *batch_t[MEM2_RT_SWEEP_BATCH_MAX];
    Gx2TexBackend *batch_b[MEM2_RT_SWEEP_BATCH_MAX];
    for (;;) {
        uint32_t n = 0u;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        uint32_t i = 0u;
        while (i < s_tracked_tex_count && n < MEM2_RT_SWEEP_BATCH_MAX) {
            NvnTexture *t = s_tracked_tex[i];
            Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
            if (!b || !b->is_rt || b->is_pinned_shadow || is_persistent_ui_map_rt(b) ||
                is_gfx_pause_rt(b) || is_persistent_clut_3d_rt(b) || is_persistent_oekaki_rt(b) ||
                (t->flags & NVN_TEX_HOST_WINDOW) != 0u ||
                backend_has_pending_copy(b) || b->last_used_frame >= cur_frame) {
                i++;
                continue;
            }
            bool in_movie = movie_ok && backend_in_movie_slab(b);
            bool in_rt    = rt_ok && backend_in_rt_heap(b);
            if (!in_movie && !in_rt) {
                i++;
                continue;
            }
            uint64_t idle_frames = cur_frame - b->last_used_frame;
            bool idle_ok = (in_movie && idle_frames >= movie_min_idle) ||
                           (in_rt    && idle_frames >= rt_min_idle);
            if (!idle_ok) {
                i++;
                continue;
            }
            if (!drained && tex_compute_retire_ts(b) > retired) {
                i++;
                continue;
            }
            if (in_movie) freed_movie += backend_movie_slab_bytes(b);
            if (in_rt)    freed_rt    += backend_rt_heap_bytes(b);
            unlink_tracked_backend_locked(t, b);
            batch_t[n] = t;
            batch_b[n] = b;
            n++;
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (n == 0u) break;
        for (uint32_t k = 0u; k < n; k++) {
            destroy_unlinked_retired_backend_on_owner(batch_t[k], batch_b[k]);
            evicted++;
        }
        if (n < MEM2_RT_SWEEP_BATCH_MAX) break;
    }

    if (was_in_pass && !g_gx2.in_render_pass) {
        gx2_replay_invalidate_state_cache();
    }
    if (evicted > 0u) {
#ifdef __WIIU__
        wiiu_twin_note_tex_evict(evicted);
#endif
        wiiu_mem2_free_cache_invalidate();
        LOG("[gx2/tex] idle RT sweep evicted %u RTs (movie=-%zu KiB@%lluf, rt=-%zu KiB@%lluf, movie_free=%zu KiB, rt_free=%zu KiB)\n",
            (unsigned)evicted, freed_movie >> 10, (unsigned long long)movie_min_idle,
            freed_rt >> 10, (unsigned long long)rt_min_idle,
            wiiu_mem2_movie_free_bytes() >> 10, wiiu_mem2_rt_free_bytes() >> 10);
    }
    return freed_movie + freed_rt;
}

// Evict retired re-materializable non-RT textures whose image or mipmaps spilled into mem2_rt,
// defragmenting mem2_rt before RT OOM reclaim touches s_rt_recycle.
// Strictly preserves current-frame & pending-copy textures (even when drained == true) and
// unlinks under s_tracked_lock before destroying outside the lock to prevent mutex re-entrancy.
static size_t gx2_tex_evict_nonrt_in_rt_heap_on_owner(OSTime retired) {
    uint32_t evicted     = 0u;
    size_t   freed       = 0u;
    bool     drained     = (retired == (OSTime)INT64_MAX);
    bool     was_in_pass = g_gx2.in_render_pass;
    uint64_t cur_frame   = g_gx2.frame_count;
    enum { NONRT_RT_HEAP_EVICT_BATCH_MAX = 64u };
    NvnTexture    *ev_t[NONRT_RT_HEAP_EVICT_BATCH_MAX];
    Gx2TexBackend *ev_b[NONRT_RT_HEAP_EVICT_BATCH_MAX];
    for (;;) {
        uint32_t n = 0u;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        uint32_t i = 0u;
        while (i < s_tracked_tex_count && n < NONRT_RT_HEAP_EVICT_BATCH_MAX) {
            NvnTexture *t = s_tracked_tex[i];
            Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
            if (!b || b->is_rt || b->gpu_owned || t->addr < GUEST_LO || t->addr >= GUEST_HI ||
                ptr_in_guest_arena(b->tex.surface.image) || !backend_in_rt_heap(b)) {
                i++;
                continue;
            }
            if (b->last_used_frame >= cur_frame || backend_has_pending_copy(b)) {
                i++;
                continue;
            }
            if (!drained) {
                OSTime rts = tex_compute_retire_ts(b);
                if (rts > retired) {
                    i++;
                    continue;
                }
            }
            freed += tex_nonrt_mem2_size(b);
            unlink_tracked_backend_locked(t, b);
            ev_t[n] = t;
            ev_b[n] = b;
            n++;
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (n == 0u) break;
        for (uint32_t k = 0u; k < n; k++) {
            destroy_unlinked_retired_backend_on_owner(ev_t[k], ev_b[k]);
            evicted++;
        }
        if (n < NONRT_RT_HEAP_EVICT_BATCH_MAX) break;
    }
    if (was_in_pass && !g_gx2.in_render_pass) {
        gx2_replay_invalidate_state_cache();
    }
    if (evicted > 0u) {
#ifdef __WIIU__
        wiiu_twin_note_tex_evict(evicted);
#endif
        LOG("[gx2/tex] mem2_rt reclaimed %u spilled non-RT textures (-%zu KiB, rt_free=%zu KiB)\n",
            (unsigned)evicted, freed >> 10, wiiu_mem2_rt_free_bytes() >> 10);
    }
    return freed;
}

static void gx2_tex_reclaim_mem2_on_owner(void *arg) {
    Mem2ReclaimReq *req = (Mem2ReclaimReq *)arg;
    size_t need  = req->need;
    size_t align = (req->align >= 256u) ? req->align : 256u;
    bool rt_heap_active = (req->is_rt && wiiu_mem2_rt_total_bytes() > 0u);

    if (!g_gx2.initialized) {
        if (rt_heap_active) {
            req->ok = (wiiu_mem2_rt_max_alloc_bytes(align) >= need);
        } else {
#ifdef __WIIU__
            (void)nvn_cmdbuf_reclaim_mem2(1u << 20);
            fs_wiiu_reclaim_cache();
#endif
            req->ok = true;
        }
        return;
    }

    // 1. Reap all already-retired deferred frees & staging ring slices (zero stall).
    //    If GPU was already drained during this alloc, use INT64_MAX so newly-retired
    //    movie_slab/general-MEM2 entries are evicted immediately.
    OSTime retired = req->already_drained ? (OSTime)INT64_MAX : GX2GetRetiredTimeStamp();
    reap_deferred_ring_now(retired, req->already_drained);
    tex_staging_reap_now(retired);
    if (rt_heap_active && wiiu_mem2_rt_max_alloc_bytes(align) >= need) {
        req->ok = true;
        return;
    }

    bool was_in_pass_init = g_gx2.in_render_pass;
    // 1b. Evict retired non-RT textures spilled inside mem2_rt before touching s_rt_recycle.
    if (req->is_rt && rt_heap_active && wiiu_mem2_rt_max_alloc_bytes(align) < need) {
        gx2_tex_evict_nonrt_in_rt_heap_on_owner(retired);
        if (wiiu_mem2_rt_max_alloc_bytes(align) >= need) {
            if (was_in_pass_init && !g_gx2.in_render_pass) {
                gx2_replay_invalidate_state_cache();
            }
            req->ok = true;
            return;
        }
    }

    // 1c. Evict GPU-retired cold idle (>= 600 frames untouched) !is_window && !pinned RTs
    //     in mem2_rt (dead prior-scene RTs; lazy-recreated cleanly if ever bound again).
    //     If both mem2_rt AND movie_slab still cannot satisfy need, run a second strictly
    //     GPU-retired fallback pass (min_idle=120) across BOTH mem2_rt AND movie_slab
    //     BEFORE falling through to destructive Step-3 texture/shader/cmdbuf/LZ4 flushes.
    if (req->is_rt && rt_heap_active && wiiu_mem2_rt_max_alloc_bytes(align) < need) {
        gx2_tex_evict_idle_rts_in_rt_heap_on_owner(retired, 600ull, false, need, align, false);
        if (wiiu_mem2_rt_max_alloc_bytes(align) >= need) {
            if (was_in_pass_init && !g_gx2.in_render_pass) {
                gx2_replay_invalidate_state_cache();
            }
            req->ok = true;
            return;
        }
        if (wiiu_mem2_movie_max_alloc_bytes(align) < need) {
            gx2_tex_evict_idle_rts_in_rt_heap_on_owner(retired, 120ull, false, need, align, true);
            if (wiiu_mem2_rt_max_alloc_bytes(align) >= need ||
                (!wiiu_mem2_movie_is_draining() && wiiu_mem2_movie_max_alloc_bytes(align) >= need)) {
                if (was_in_pass_init && !g_gx2.in_render_pass) {
                    gx2_replay_invalidate_state_cache();
                }
                req->ok = true;
                return;
            }
            if (wiiu_mem2_rt_max_alloc_bytes(align) < need &&
                wiiu_mem2_movie_max_alloc_bytes(align) < need) {
                gx2_tex_evict_idle_rts_in_rt_heap_on_owner(retired, 30ull, false, need, align, true);
                if (wiiu_mem2_rt_max_alloc_bytes(align) >= need ||
                    (!wiiu_mem2_movie_is_draining() && wiiu_mem2_movie_max_alloc_bytes(align) >= need)) {
                    if (was_in_pass_init && !g_gx2.in_render_pass) {
                        gx2_replay_invalidate_state_cache();
                    }
                    req->ok = true;
                    return;
                }
            }
        }
    }

    // 2. Evict retired MEM2 entries from s_rt_recycle oldest-first, stopping as soon as
    //    the dedicated RT heap (for RT allocs) or movie_slab can satisfy need (instead of wiping all 64 slots!).
    //    CRITICAL: Never early-return on mem2_rt space for a non-RT TEX miss (!req->is_rt),
    //    otherwise TEX misses skip Step 2b & Step 3 while movie_slab stays at 0 KiB!
    evict_rt_recycle_mem2_oldest_first(retired, rt_heap_active, need, align);
    if ((req->is_rt && rt_heap_active && wiiu_mem2_rt_max_alloc_bytes(align) >= need) ||
        (!wiiu_mem2_movie_is_draining() && wiiu_mem2_movie_max_alloc_bytes(align) >= need)) {
        if (was_in_pass_init && !g_gx2.in_render_pass) {
            gx2_replay_invalidate_state_cache();
        }
        req->ok = true;
        return;
    }

    // 2b. For non-RT TEX/staging misses in movie_slab, immediately evict GPU-retired idle
    //     (>= 120f, then >= 8f fallback) RTs in movie_slab BEFORE the Step-3 cooldown gate —
    //     zero GPU drain, so 1024 KiB BC1 staging uploads (2048x1024 fmt=0x46) reclaim
    //     movie_slab immediately instead of retrying for 1-2 seconds. Never evict resident
    //     RomFS tables here; if movie_slab still < need, fall through into Step 3 to trim
    //     cold non-RT textures, VBOs, shaders, and lz4_cache first. If Step 2b satisfies need
    //     in movie_slab, return early so we never fall through into destructive Step 3!
    if (!req->is_rt && !wiiu_mem2_movie_is_draining() &&
        wiiu_mem2_movie_max_alloc_bytes(align) < need) {
        (void)gx2_tex_evict_idle_rts_in_movie_slab_on_owner(retired, 120ull, need, align);
        if (wiiu_mem2_movie_max_alloc_bytes(align) < need) {
            (void)gx2_tex_evict_idle_rts_in_movie_slab_on_owner(retired, 8ull, need, align);
        }
        if (wiiu_mem2_movie_max_alloc_bytes(align) >= need) {
            if (was_in_pass_init && !g_gx2.in_render_pass) {
                gx2_replay_invalidate_state_cache();
            }
            req->ok = true;
            return;
        }
    }

    // Anti-spiral Step 3 reclaim:
    // - critical_rt_oom is TRUE ONLY for MEM1_RT_TIER1 (primary 1024x576 3D color/depth & pinned shadow),
    //   NEVER for secondary 512x288 RTs or general non-RT textures!
    // - Rate-limit Step 3 to >= 30 frames (or 120 frames if last Step 3 freed < 256 KiB and !critical_rt_oom).
    // - Trim replay VBOs FIRST, then cold-only non-RT textures (min_idle=30, small_idle=120, target freeing
    //   max(need*2, 2 MiB)), and keep shader floor >= 2560 KiB (above Island's 1.65-1.95 MiB active set).
    // - NO synchronous GPU drain or nuclear trim(0,0,0,0,true) for general-MEM2 / secondary-RT misses!
    static uint64_t s_last_step3_frame = ~0ull;
    static size_t   s_last_step3_freed = (1u << 20);
    bool critical_rt_oom = req->is_primary_tier1;
    uint64_t step3_cooldown = (!critical_rt_oom && s_last_step3_freed < (256u << 10)) ? 120ull : 30ull;
    if (!req->is_rt && !wiiu_mem2_movie_is_draining() &&
        s_last_step3_freed >= (256u << 10) &&
        wiiu_mem2_movie_max_alloc_bytes(align) < need) {
        step3_cooldown = 8ull;
    }
    bool step3_ready = (critical_rt_oom || s_last_step3_frame == ~0ull || g_gx2.frame_count == 0ull ||
                        g_gx2.frame_count >= s_last_step3_frame + step3_cooldown);
    bool need_step3  = (!req->is_rt || !rt_heap_active) && step3_ready;
    bool can_drain   = critical_rt_oom && !req->already_drained &&
                       has_inflight_mem2_entries(rt_heap_active, retired);
    if (!need_step3 && !can_drain) {
        if (was_in_pass_init && !g_gx2.in_render_pass) {
            gx2_replay_invalidate_state_cache();
        }
        req->ok = rt_heap_active ? (wiiu_mem2_rt_max_alloc_bytes(align) >= need) : true;
        return;
    }

    bool was_in_pass = was_in_pass_init || g_gx2.in_render_pass;
    if (g_gx2.in_render_pass) {
        gx2_replay_end_active_pass();
    }

    // 3. Targeted cold-only reclaim for general MEM2 (NEVER evicts active-frame textures/shaders).
    if (need_step3) {
        s_last_step3_frame = g_gx2.frame_count;
        size_t sb0 = 0u, fb0 = 0u, ef0 = 0u;
        wiiu_mem2_free_breakdown(&sb0, &fb0, &ef0);
        size_t mem2_before  = sb0 + fb0 + ef0;
        size_t nonrt_before = s_tracked_nonrt_mem2_bytes;
        size_t freed_est    = 0u;

        // Trim idle replay VBO staging BEFORE touching textures or shaders.
        // Match gx2_replay.c's 5 MiB cap (gx2_replay_trim_mem2_on_owner clamps down to
        // raw_le_vbo_effective_cap_bytes() automatically when MEM2 headroom is tight).
#ifdef __WIIU__
        if (gx2_replay_trim_mem2) {
            gx2_replay_trim_mem2(5u << 20, 60u);
        }
#endif
        size_t free_want  = (need * 2u > (2u << 20)) ? (need * 2u) : (2u << 20);
        size_t tex_target = (nonrt_before > free_want) ? (nonrt_before - free_want) : 0u;
        gx2_tex_trim_mem2_to_target(tex_target, tex_target, 30u, 120u, req->already_drained, 64u);
        size_t nonrt_after = s_tracked_nonrt_mem2_bytes;
        if (nonrt_before > nonrt_after) {
            freed_est += (nonrt_before - nonrt_after);
        }
#ifdef __WIIU__
        freed_est += gx2_shader_trim_to(2560u << 10);
        freed_est += nvn_cmdbuf_reclaim_mem2(1u << 20);
        fs_wiiu_reclaim_cache();
#endif
        OSTime step3_ts = req->already_drained ? (OSTime)INT64_MAX : GX2GetRetiredTimeStamp();
        reap_deferred_ring_now(step3_ts, req->already_drained);
        if (!req->is_rt && !wiiu_mem2_movie_is_draining() &&
            wiiu_mem2_movie_max_alloc_bytes(align) < need &&
            tex_mem2_max_alloc_bytes(align) < need) {
            freed_est += gx2_tex_evict_idle_rts_in_movie_slab_on_owner(step3_ts, 120ull, need, align);
        }
#ifdef __WIIU__
        (void)malloc_trim(0);
#endif
        wiiu_mem2_free_cache_invalidate();
        size_t sb1 = 0u, fb1 = 0u, ef1 = 0u;
        wiiu_mem2_free_breakdown(&sb1, &fb1, &ef1);
        size_t mem2_after = sb1 + fb1 + ef1;
        size_t mem2_gain  = (mem2_after > mem2_before) ? (mem2_after - mem2_before) : 0u;
        s_last_step3_freed = (mem2_gain > freed_est) ? mem2_gain : freed_est;

        can_drain = critical_rt_oom && !req->already_drained &&
                    has_inflight_mem2_entries(false, step3_ts);
    }

    // 4. Last-resort GPU drain: ONLY for Tier-1 primary RT misses (NEVER secondary RTs or general TEX).
    if (can_drain) {
        gx2_tex_flush_pending_uploads();
        bool drained = gx2_drain_completed();
        if (drained) req->already_drained = true;
        OSTime reap_ts = drained ? (OSTime)INT64_MAX : GX2GetRetiredTimeStamp();
        reap_deferred_ring_now(reap_ts, drained);
        tex_staging_reap_now(reap_ts);
        if (req->is_rt && rt_heap_active && wiiu_mem2_rt_max_alloc_bytes(align) < need) {
            gx2_tex_evict_nonrt_in_rt_heap_on_owner(reap_ts);
        }
        if (req->is_rt && rt_heap_active && wiiu_mem2_rt_max_alloc_bytes(align) < need) {
            gx2_tex_evict_idle_rts_in_rt_heap_on_owner(reap_ts, 600ull, false, need, align, false);
            if (wiiu_mem2_rt_max_alloc_bytes(align) < need &&
                wiiu_mem2_movie_max_alloc_bytes(align) < need) {
                gx2_tex_evict_idle_rts_in_rt_heap_on_owner(reap_ts, 120ull, false, need, align, true);
            }
        }
        evict_rt_recycle_mem2_oldest_first(reap_ts, rt_heap_active, need, align);
#ifdef __WIIU__
        if (!rt_heap_active) {
            (void)malloc_trim(0);
        }
#endif
        wiiu_mem2_free_cache_invalidate();
    }
    if (was_in_pass) {
        gx2_replay_invalidate_state_cache();
    }

    if (rt_heap_active) {
        req->ok = (wiiu_mem2_rt_max_alloc_bytes(align) >= need);
    } else {
        req->ok = true;
    }
}

static bool gx2_tex_reclaim_mem2_for_alloc_ex(size_t need, size_t align, bool is_rt,
                                              bool is_primary_tier1, bool *io_drained) {
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        if (is_rt && wiiu_mem2_rt_total_bytes() > 0u) {
            return wiiu_mem2_rt_max_alloc_bytes(align ? align : 256u) >= need;
        }
        return wiiu_mem2_free_bytes() >= need;
    }
    Mem2ReclaimReq req = {
        .need             = need,
        .align            = align,
        .is_rt            = is_rt,
        .is_primary_tier1 = is_primary_tier1,
        .already_drained  = io_drained ? *io_drained : false,
        .ok               = false,
    };
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_tex_reclaim_mem2_on_owner(&req);
    } else {
        gx2_exec_on_owner(gx2_tex_reclaim_mem2_on_owner, &req);
    }
    if (io_drained) *io_drained = req.already_drained;
    return req.ok;
}

bool gx2_tex_reclaim_mem2_for_alloc(size_t need) {
    bool drained = false;
    return gx2_tex_reclaim_mem2_for_alloc_ex(need, 256u, false, false, &drained);
}

typedef struct RtOomRescueReq {
    size_t size;
    size_t align;
    bool   is_primary_tier1;
    bool   already_drained;
    bool   allow_mem1_fallback;
    void  *ptr;
    bool   in_mem1;
} RtOomRescueReq;

// Last-chance, zero-GPU-stall, strictly Core-0 (owner_thread) reclaim before returning an RT OOM
// ([gx2/fb-tex] fallback). Reaps deferred frees, trims idle replay VBO/IBO caches in movie_slab,
// evicts GPU-retired idle RTs in mem2_rt/movie_slab (min_idle 30 -> 4), trims cold non-RT textures
// to coalesce fragmented movie_slab holes, and finally evicts idle MEM1 RTs (min_idle=4).
// Never frees in-flight, bound, current-frame, pinned, window, or persistent UI-map RTs.
static void gx2_tex_rt_oom_rescue_on_owner(void *arg) {
    RtOomRescueReq *req = (RtOomRescueReq *)arg;
    if (!g_gx2.initialized) return;

    size_t sz             = req->size;
    size_t al             = (req->align >= 256u) ? req->align : 256u;
    const size_t min_pool_for_sz = (sz + (512u << 10) > (2u << 20)) ? (sz + (512u << 10)) : (2u << 20);
    bool   rt_heap        = (wiiu_mem2_rt_total_bytes() > 0u);
    bool   movie_draining = wiiu_mem2_movie_is_draining();
    bool   was_in_pass    = g_gx2.in_render_pass;
    void  *p              = NULL;
    bool   in_mem1        = false;

    if (g_gx2.in_render_pass) {
        gx2_replay_end_active_pass();
    }

    OSTime live_retired = GX2GetRetiredTimeStamp();
    OSTime retired      = req->already_drained ? (OSTime)INT64_MAX : live_retired;

    // 1. Reap retired deferred frees, staging slices, expired/retired RT recycle slots,
    //    and spilled non-RT textures inside mem2_rt (zero GPU stall).
    gx2_tex_reap_deferred();
    reap_deferred_ring_now(retired, req->already_drained);
    tex_staging_reap_now(retired);
    if (rt_heap) {
        gx2_tex_evict_nonrt_in_rt_heap_on_owner(live_retired);
    }
    evict_rt_recycle_mem2_oldest_first(retired, rt_heap, sz, al);
    wiiu_mem2_free_cache_invalidate();
    if (rt_heap) p = wiiu_mem2_rt_alloc(sz, al);
    if (!p && !movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
    if (p) goto done;

    // 2. Step-trim idle replay VBO/IBO caches from movie_slab (1536 KiB / 15f first so active
    //    island VBOs are preserved; only full 0u/4u wipe if RT alloc still misses).
#ifdef __WIIU__
    if (gx2_replay_trim_mem2) {
        gx2_replay_trim_mem2(1536u << 10, 15ull);
    }
#endif
    reap_deferred_ring_now(retired, req->already_drained);
    wiiu_mem2_free_cache_invalidate();
    if (!movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
    if (p) goto done;
#ifdef __WIIU__
    if (gx2_replay_trim_mem2) {
        gx2_replay_trim_mem2(0u, 4ull);
    }
#endif
    reap_deferred_ring_now(retired, req->already_drained);
    wiiu_mem2_free_cache_invalidate();
    if (!movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
    if (p) goto done;

    // 3. Evict GPU-retired idle RTs in mem2_rt + movie_slab oldest-first (min_idle 30 -> 4 -> 1).
    gx2_tex_evict_idle_rts_in_rt_heap_on_owner(retired, 30ull, false, sz, al, true);
    if (rt_heap) p = wiiu_mem2_rt_alloc(sz, al);
    if (!p && !movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
    if (p) goto done;

    gx2_tex_evict_idle_rts_in_rt_heap_on_owner(retired, 4ull, false, sz, al, true);
    if (rt_heap) p = wiiu_mem2_rt_alloc(sz, al);
    if (!p && !movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
    if (p) goto done;

    gx2_tex_evict_idle_rts_in_rt_heap_on_owner(retired, 1ull, false, sz, al, true);
    if (rt_heap) p = wiiu_mem2_rt_alloc(sz, al);
    if (!p && !movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
    if (p) goto done;

    // 4. Trim cold guest-backed non-RT textures (min_idle=15, small=30) + cold shaders/caches
    //    to defragment movie_slab/MEM2 (bypasses Step-3 cooldown right before RT OOM).
    {
        size_t nonrt_before = s_tracked_nonrt_mem2_bytes;
        size_t free_want    = (sz * 2u > (2u << 20)) ? (sz * 2u) : (2u << 20);
        size_t tex_target   = (nonrt_before > free_want) ? (nonrt_before - free_want) : 0u;
        gx2_tex_trim_mem2_to_target(tex_target, tex_target, 15u, 30u, req->already_drained, 64u);
    }
#ifdef __WIIU__
    (void)gx2_shader_trim_to(2560u << 10);
    (void)nvn_cmdbuf_reclaim_mem2(1u << 20);
    fs_wiiu_reclaim_cache();
    (void)malloc_trim(0);
#endif
    reap_deferred_ring_now(retired, req->already_drained);
    wiiu_mem2_free_cache_invalidate();
    if (rt_heap) p = wiiu_mem2_rt_alloc(sz, al);
    if (!p && !movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
    // Step 4b: If movie_slab has >= min_pool_for_sz free yet remains fragmented below sz
    // (e.g. 4608 KiB 1024x576 RGBA16F or 1152 KiB RG16F RT), trim retired >=4-frame non-RT
    // textures (reaped immediately) to coalesce.
    if (!p && !movie_draining && wiiu_mem2_movie_free_bytes() >= min_pool_for_sz &&
        wiiu_mem2_movie_max_alloc_bytes(al) < sz) {
        size_t nonrt_before = s_tracked_nonrt_mem2_bytes;
        size_t free_want    = (sz * 2u > (2u << 20)) ? (sz * 2u) : (2u << 20);
        size_t tex_target   = (nonrt_before > free_want) ? (nonrt_before - free_want) : 0u;
        gx2_tex_trim_mem2_to_target(tex_target, tex_target, 4u, 4u, req->already_drained, 64u);
        reap_deferred_ring_now(retired, req->already_drained);
        wiiu_mem2_free_cache_invalidate();
        p = wiiu_mem2_movie_alloc_rt(sz, al);
    }
    if (!p) {
        size_t mem2_free_uncached = wiiu_mem2_free_bytes_uncached();
        bool allow_gen = (!rt_heap || sz >= (4u << 20) || req->is_primary_tier1 ||
                          (mem2_free_uncached >= (4u << 20) &&
                           tex_mem2_max_alloc_bytes(al) >= sz + (256u << 10)));
        if (allow_gen) {
            p = wiiu_mem2_alloc(sz, al);
        }
    }
    if (p) goto done;

    // 5. Last-chance MEM1 idle RT eviction (min_idle=1 frame, GPU-retired only) before
    //    draining or evicting resident RomFS tables / returning [gx2/fb-tex] fallback.
    if (req->allow_mem1_fallback && !movie_draining && sz <= (5120u << 10)) {
        if (s_rt_recycle) {
            for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
                RetiredRtSurface *r = &s_rt_recycle[i];
                if (!r->used) continue;
                if (!r->image_mem1 && !r->mip_mem1 && !r->hiz_mem1) continue;
                if (r->retire_ts > retired) continue;
                gx2_tex_free_mem(r->image,   r->image_mem1);
                gx2_tex_free_mem(r->mipmaps, r->mip_mem1);
                gx2_tex_free_mem(r->hiZPtr,  r->hiz_mem1);
                r->used = false;
            }
        }
        const size_t oom_reserve = 512u << 10;
        if (!mem1_has_room(sz, sz + oom_reserve, al)) {
            gx2_tex_evict_idle_mem1_rts_ex_on_owner(retired, 1u, sz, sz + oom_reserve, al);
        }
        if (mem1_has_room(sz, sz + oom_reserve, al)) {
            p = wiiu_mem1_alloc(sz, al);
            if (p) {
                in_mem1 = true;
                g_gx2.mem1_rt_allocs++;
            }
        }
    }
    if (p) goto done;

    // 5b. Single bounded GPU drain right before RomFS eviction / OOM when a fragmented pool
    //     has enough total free bytes (mem1_free >= min_pool_for_sz, movie_free >= min_pool_for_sz,
    //     or rt_free >= sz) held back only by 1-frame-old in-flight RTs / deferred frees /
    //     1-frame-idle TEX2D_TIER_XS_EXT (e.g. 4608 KiB 0x29 or 1152 KiB 0x11).
    {
        bool mem1_can_coalesce  = (req->allow_mem1_fallback && !movie_draining && sz <= (5120u << 10) &&
                                   wiiu_mem1_free_bytes() >= min_pool_for_sz);
        bool movie_can_coalesce = (!movie_draining && wiiu_mem2_movie_free_bytes() >= min_pool_for_sz);
        bool rt_can_coalesce    = (rt_heap && wiiu_mem2_rt_free_bytes() >= sz);
        if (!req->already_drained && g_gx2.initialized &&
            (mem1_can_coalesce || movie_can_coalesce || rt_can_coalesce)) {
            gx2_tex_flush_pending_uploads();
            if (gx2_drain_completed()) {
                req->already_drained = true;
                retired              = (OSTime)INT64_MAX;
                reap_deferred_ring_now(retired, true);
                tex_staging_reap_now(retired);
#ifdef __WIIU__
                if (gx2_replay_trim_mem2) {
                    gx2_replay_trim_mem2(0u, 1ull);
                }
                reap_deferred_ring_now(retired, true);
#endif
                if (rt_heap) {
                    gx2_tex_evict_nonrt_in_rt_heap_on_owner(retired);
                }
                evict_rt_recycle_mem2_oldest_first(retired, rt_heap, sz, al);
                wiiu_mem2_free_cache_invalidate();
                if (rt_heap) p = wiiu_mem2_rt_alloc(sz, al);
                if (!p && !movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
                if (!p) {
                    gx2_tex_evict_idle_rts_in_rt_heap_on_owner(retired, 1ull, false, sz, al, true);
                    if (rt_heap) p = wiiu_mem2_rt_alloc(sz, al);
                    if (!p && !movie_draining) p = wiiu_mem2_movie_alloc_rt(sz, al);
                }
                if (!p && !movie_draining && wiiu_mem2_movie_free_bytes() >= min_pool_for_sz &&
                    wiiu_mem2_movie_max_alloc_bytes(al) < sz) {
                    size_t nonrt_before = s_tracked_nonrt_mem2_bytes;
                    size_t free_want    = (sz * 2u > (2u << 20)) ? (sz * 2u) : (2u << 20);
                    size_t tex_target   = (nonrt_before > free_want) ? (nonrt_before - free_want) : 0u;
                    gx2_tex_trim_mem2_to_target(tex_target, tex_target, 2u, 4u, true, 64u);
                    reap_deferred_ring_now(retired, true);
                    wiiu_mem2_free_cache_invalidate();
                    p = wiiu_mem2_movie_alloc_rt(sz, al);
                }
                if (!p && req->allow_mem1_fallback && !movie_draining && sz <= (5120u << 10)) {
                    if (s_rt_recycle) {
                        for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
                            RetiredRtSurface *r = &s_rt_recycle[i];
                            if (!r->used) continue;
                            if (!r->image_mem1 && !r->mip_mem1 && !r->hiz_mem1) continue;
                            gx2_tex_free_mem(r->image,   r->image_mem1);
                            gx2_tex_free_mem(r->mipmaps, r->mip_mem1);
                            gx2_tex_free_mem(r->hiZPtr,  r->hiz_mem1);
                            r->used = false;
                        }
                    }
                    const size_t oom_reserve = 512u << 10;
                    if (!mem1_has_room(sz, sz + oom_reserve, al)) {
                        gx2_tex_evict_idle_mem1_rts_ex_on_owner(retired, 1u, sz, sz + oom_reserve, al);
                    }
                    if (mem1_has_room(sz, sz + oom_reserve, al)) {
                        p = wiiu_mem1_alloc(sz, al);
                        if (p) {
                            in_mem1 = true;
                            g_gx2.mem1_rt_allocs++;
                        }
                    }
                }
            }
        }
    }
    if (p) goto done;

    // 6. Absolute last resort: evict resident RomFS tables ONLY if every pool (mem2_rt,
    //    movie_slab, general MEM2, AND MEM1) failed right before [gx2/fb-tex] fallback.
    if (!p && !movie_draining && wiiu_mem2_movie_max_alloc_bytes(al) < sz) {
        if (fs_wiiu_evict_rom_tables_for_rt_oom()) {
            wiiu_mem2_free_cache_invalidate();
            p = wiiu_mem2_movie_alloc_rt(sz, al);
            if (!p) p = wiiu_mem2_movie_alloc(sz, al);
        }
    }

done:
    if (was_in_pass) {
        gx2_replay_invalidate_state_cache();
    }
    req->ptr     = p;
    req->in_mem1 = in_mem1;
    if (p) {
        static uint32_t s_rt_oom_rescue_logs = 0u;
        if (s_rt_oom_rescue_logs < 32u || (s_rt_oom_rescue_logs % 64u) == 0u) {
            LOG("[gx2/tex] RT OOM rescue succeeded (%zu KiB -> %s, mem1_free=%zu KiB, rt_free=%zu KiB, movie_free=%zu KiB, movie_max=%zu KiB)\n",
                sz >> 10,
                in_mem1 ? "MEM1" : (wiiu_mem2_rt_owns(p) ? "mem2_rt" : (wiiu_mem2_movie_owns(p) ? "movie_slab" : "mem2")),
                wiiu_mem1_free_bytes() >> 10,
                wiiu_mem2_rt_free_bytes() >> 10,
                wiiu_mem2_movie_free_bytes() >> 10,
                wiiu_mem2_movie_max_alloc_bytes(al) >> 10);
        }
        s_rt_oom_rescue_logs++;
    }
}

static void *gx2_tex_rt_oom_rescue(size_t size, size_t align, bool is_primary_tier1,
                                   bool allow_mem1_fallback, bool *io_drained,
                                   bool *out_in_mem1) {
    if (out_in_mem1) *out_in_mem1 = false;
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return NULL;
    }
    RtOomRescueReq req = {
        .size                = size,
        .align               = (align >= 256u) ? align : 256u,
        .is_primary_tier1    = is_primary_tier1,
        .already_drained     = io_drained ? *io_drained : false,
        .allow_mem1_fallback = allow_mem1_fallback,
        .ptr                 = NULL,
        .in_mem1             = false,
    };
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_tex_rt_oom_rescue_on_owner(&req);
    } else {
        gx2_exec_on_owner(gx2_tex_rt_oom_rescue_on_owner, &req);
    }
    if (io_drained && req.already_drained) *io_drained = true;
    if (out_in_mem1) *out_in_mem1 = req.in_mem1;
    return req.ptr;
}

static void *alloc_out_of_movie_slab(size_t sz, size_t al, bool prefer_rt, bool allow_mem1, bool *out_is_mem1) {
    if (out_is_mem1) *out_is_mem1 = false;
    if (al < 256u) al = 256u;
    void *p = NULL;
    if (prefer_rt) {
        p = wiiu_mem2_rt_alloc(sz, al);
        if (p) return p;
        // Relax MEM1 headroom to 1 MiB during movie relocation (zero 3D RTs allocate during 2D video).
        if (allow_mem1 && wiiu_mem1_free_bytes() >= sz + (1u << 20)) {
            p = wiiu_mem1_alloc(sz, al);
            if (p) {
                if (out_is_mem1) *out_is_mem1 = true;
                return p;
            }
        }
        return wiiu_mem2_alloc(sz, al);
    }
    p = wiiu_mem2_alloc(sz, al);
    if (!p) {
        p = wiiu_mem2_rt_alloc(sz, al);
    }
    if (!p && allow_mem1 && wiiu_mem1_free_bytes() >= sz + (1u << 20)) {
        p = wiiu_mem1_alloc(sz, al);
        if (p && out_is_mem1) *out_is_mem1 = true;
    }
    return p;
}

static bool relocate_backend_out_of_movie(Gx2TexBackend *b, bool is_window, uint32_t *out_mem1_moves) {
    if (!b) return false;
    bool moved = false;
    uint32_t al = b->tex.surface.alignment ? b->tex.surface.alignment : 256u;
    bool prefer_rt  = b->is_rt;
    // Keep movie_slab relocation strictly in mem2_rt / general MEM2 (NEVER dump movie_slab surfaces into MEM1!).
    bool allow_mem1 = false;

    if (!b->image_mem1 && wiiu_mem2_movie_owns(b->tex.surface.image) && b->tex.surface.imageSize > 0u) {
        void *old_img = b->tex.surface.image;
        uint32_t sz   = b->tex.surface.imageSize;
        bool dst_mem1 = false;
        void *dst     = alloc_out_of_movie_slab(sz, al, prefer_rt, allow_mem1, &dst_mem1);
        if (dst) {
            wiiu_dcache_invalidate(old_img, sz);
            memcpy(dst, old_img, sz);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE |
                          GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER,
                          dst, sz);
            b->tex.surface.image = dst;
            b->image_mem1        = dst_mem1;
            if (dst_mem1) {
                g_gx2.mem1_rt_allocs++;
                if (is_primary_tier1_backend(b)) {
                    s_primary_rt_mem1_count++;
                }
                if (out_mem1_moves) (*out_mem1_moves)++;
            }
            wiiu_mem2_movie_free(old_img);
            moved = true;
        } else {
            LOG("[gx2/tex] movie_slab relocate FAIL (img): %ux%ux%u fmt=0x%02x is_rt=%u gpu_owned=%u "
                "is_window=%u sz=%u al=%u rt_free=%zu mem1_free=%zu mem1_max=%zu mem2_free=%zu\n",
                (unsigned)b->width, (unsigned)b->height, (unsigned)b->depth,
                (unsigned)b->nvn_fmt, (unsigned)b->is_rt, (unsigned)b->gpu_owned, (unsigned)is_window,
                (unsigned)sz, (unsigned)al,
                wiiu_mem2_rt_free_bytes(), wiiu_mem1_free_bytes(),
                wiiu_mem1_max_alloc_bytes(al), wiiu_mem2_free_bytes());
        }
    }
    if (!b->mip_mem1 && wiiu_mem2_movie_owns(b->tex.surface.mipmaps) && b->tex.surface.mipmapSize > 0u) {
        void *old_mip = b->tex.surface.mipmaps;
        uint32_t msz  = b->tex.surface.mipmapSize;
        bool dst_mem1 = false;
        void *dst     = alloc_out_of_movie_slab(msz, al, prefer_rt, allow_mem1, &dst_mem1);
        if (dst) {
            wiiu_dcache_invalidate(old_mip, msz);
            memcpy(dst, old_mip, msz);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE |
                          GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER,
                          dst, msz);
            b->tex.surface.mipmaps = dst;
            b->mip_mem1            = dst_mem1;
            if (dst_mem1 && out_mem1_moves) (*out_mem1_moves)++;
            wiiu_mem2_movie_free(old_mip);
            moved = true;
        } else {
            LOG("[gx2/tex] movie_slab relocate FAIL (mip): %ux%ux%u fmt=0x%02x is_rt=%u gpu_owned=%u "
                "is_window=%u sz=%u al=%u rt_free=%zu mem1_free=%zu mem1_max=%zu mem2_free=%zu\n",
                (unsigned)b->width, (unsigned)b->height, (unsigned)b->depth,
                (unsigned)b->nvn_fmt, (unsigned)b->is_rt, (unsigned)b->gpu_owned, (unsigned)is_window,
                (unsigned)msz, (unsigned)al,
                wiiu_mem2_rt_free_bytes(), wiiu_mem1_free_bytes(),
                wiiu_mem1_max_alloc_bytes(al), wiiu_mem2_free_bytes());
        }
    }
    if (!b->hiz_mem1 && wiiu_mem2_movie_owns(b->db.hiZPtr) && b->db.hiZSize > 0u) {
        void *old_hiz = b->db.hiZPtr;
        uint32_t hsz  = b->db.hiZSize;
        bool dst_mem1 = false;
        void *dst     = alloc_out_of_movie_slab(hsz, 256u, true, false, &dst_mem1);
        if (dst) {
            wiiu_dcache_invalidate(old_hiz, hsz);
            memcpy(dst, old_hiz, hsz);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_DEPTH_BUFFER, dst, hsz);
            b->db.hiZPtr = dst;
            b->hiz_mem1  = dst_mem1;
            if (dst_mem1 && out_mem1_moves) (*out_mem1_moves)++;
            wiiu_mem2_movie_free(old_hiz);
            moved = true;
        } else {
            LOG("[gx2/tex] movie_slab relocate FAIL (hiz): %ux%ux%u fmt=0x%02x is_rt=%u gpu_owned=%u "
                "is_window=%u sz=%u al=%u rt_free=%zu mem1_free=%zu mem1_max=%zu mem2_free=%zu\n",
                (unsigned)b->width, (unsigned)b->height, (unsigned)b->depth,
                (unsigned)b->nvn_fmt, (unsigned)b->is_rt, (unsigned)b->gpu_owned, (unsigned)is_window,
                (unsigned)hsz, 256u,
                wiiu_mem2_rt_free_bytes(), wiiu_mem1_free_bytes(),
                wiiu_mem1_max_alloc_bytes(256u), wiiu_mem2_free_bytes());
        }
    }
    if (moved) {
        gx2_init_texture_regs_exact(&b->tex, !b->is_rt && !b->gpu_owned);
        if (b->has_cb) {
            GX2SurfaceFormat cb_fmt = b->cb.surface.format;
            b->cb.surface           = b->tex.surface;
            b->cb.surface.format    = cb_fmt;
            b->cb.surface.use      |= GX2_SURFACE_USE_COLOR_BUFFER;
            GX2InitColorBufferRegs(&b->cb);
        }
        if (b->cb_view_cache) {
            b->cb_view_cache->count = 0u;
            b->cb_view_cache->rr    = 0u;
        }
        if (b->has_db) {
            b->db.surface      = b->tex.surface;
            b->db.surface.use |= GX2_SURFACE_USE_DEPTH_BUFFER;
            GX2InitDepthBufferRegs(&b->db);
            GX2InitDepthBufferHiZEnable(&b->db, b->db.hiZPtr ? GX2_ENABLE : GX2_DISABLE);
        }
        if (b->db_view_cache) {
            b->db_view_cache->count = 0u;
            b->db_view_cache->rr    = 0u;
        }
        b->surf_gen = next_surf_gen();
        gx2_replay_forget_tex(&b->tex);
    }
    return moved;
}

typedef struct MovieRelocCand {
    NvnTexture    *t;
    Gx2TexBackend *b;
    uint32_t       sort_size;
    bool           is_window;
} MovieRelocCand;

// Unlink a tracked NvnTexture from tracking tables while holding s_tracked_lock,
// leaving t->backend intact (for callers re-pinning an existing backend).
static void unlink_tracked_keep_backend_locked(NvnTexture *t, Gx2TexBackend *b) {
    if (!t || !b) return;
    if (t->tracked) {
        if (t->addr != 0ull && b->is_rt && !b->is_depth) {
            color_rt_hash_remove(t, (t->flags & NVN_TEX_HOST_WINDOW) == 0u);
        }
        size_t sub_sz = tex_nonrt_mem2_size(b);
        if (sub_sz > 0u) {
            s_tracked_nonrt_mem2_bytes = (s_tracked_nonrt_mem2_bytes > sub_sz)
                ? (s_tracked_nonrt_mem2_bytes - sub_sz) : 0u;
        }
        size_t sub_fg = tex_fg_surface_bytes(b);
        if (sub_fg > 0u) {
            s_tracked_nonrt_fg_bytes = (s_tracked_nonrt_fg_bytes > sub_fg)
                ? (s_tracked_nonrt_fg_bytes - sub_fg) : 0u;
        }
        uint64_t tsz = b->guest_size ? b->guest_size : tegra_total_size(&t->layout);
        if (t->addr >= GUEST_LO && t->addr < GUEST_HI && tsz > 0ull) {
            uint32_t tp0, tp1;
            if (guest_page_range(t->addr, tsz, &tp0, &tp1)) {
                for (uint32_t tp = tp0; tp <= tp1; tp++) {
                    if (s_tracked_tex_page_cnt[tp] > 0u && --s_tracked_tex_page_cnt[tp] == 0u) {
                        ppc_atomic_and_u32(&s_tracked_tex_pages[tp >> 5], ~(1u << (tp & 31u)));
                    }
                }
            }
        }
        int32_t ti = t->tracked_idx;
        if (ti >= 0 && (uint32_t)ti < s_tracked_tex_count && s_tracked_tex[ti] == t) {
            uint32_t last = s_tracked_tex_count - 1u;
            NvnTexture *moved = s_tracked_tex[last];
            s_tracked_tex[ti] = moved;
            if ((uint32_t)ti != last && moved) moved->tracked_idx = ti;
            s_tracked_tex[last] = NULL;
            s_tracked_tex_count = last;
            if (last == 0u) {
                s_tracked_min_ga = ~0ull;
                s_tracked_max_ga = 0ull;
                color_rt_hash_reset();
            }
        } else {
            for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
                if (s_tracked_tex[i] == t) {
                    uint32_t last = s_tracked_tex_count - 1u;
                    NvnTexture *moved = s_tracked_tex[last];
                    s_tracked_tex[i] = moved;
                    if (i != last && moved) moved->tracked_idx = (int32_t)i;
                    s_tracked_tex[last] = NULL;
                    s_tracked_tex_count = last;
                    if (last == 0u) {
                        s_tracked_min_ga = ~0ull;
                        s_tracked_max_ga = 0ull;
                        color_rt_hash_reset();
                    }
                    break;
                }
            }
        }
        t->tracked_idx = -1;
        t->tracked     = false;
    }
}

// Unlink a tracked NvnTexture from tracking tables while holding s_tracked_lock.
static void unlink_tracked_backend_locked(NvnTexture *t, Gx2TexBackend *b) {
    if (!t || !b) return;
    unlink_tracked_keep_backend_locked(t, b);
    t->backend = NULL;
}

// Forget replay references and free GPU surfaces + backend for an already-unlinked, GPU-retired texture.
static void destroy_unlinked_retired_backend_on_owner(NvnTexture *t, Gx2TexBackend *b) {
    if (!b) return;
    if (t) {
        oom_backoff_forget(t);
        retry_upload_forget_tex(t);
        gx2_replay_forget_nvn_tex(t);
    }
    retry_upload_forget_backend(b);
    // R3: Flush any deferred Latte CB/DB cache lines BEFORE freeing RT surfaces back to pools!
    // Skip during HOME foreground MEM1 release (gx2_device.c already flushed CB/DB & drained GPU).
    // Caller contract: backend is already GPU-retired, so free synchronously to keep
    // while (max_alloc < stop_need) OOM reclaim loops accurate without cascading over-eviction.
    if (!s_in_fg_mem1_release && b->is_rt && (b->cb_inval_dirty || b->db_inval_dirty) &&
        g_gx2.initialized && !g_gx2.in_render_pass) {
        tex_flush_lazy_rt_inval(b);
    }
    scrub_pending_for_backend(b, 0);
    gx2_replay_forget_tex(&b->tex);
    linear_hash_forget(b);
    if (b->image_mem1 && b->tex.surface.image && is_primary_tier1_backend(b) && s_primary_rt_mem1_count > 0u) {
        s_primary_rt_mem1_count--;
    }
    if (b->tex.surface.image && !ptr_in_guest_arena(b->tex.surface.image)) {
        gx2_tex_free_mem_ex(b->tex.surface.image, b->image_mem1,
                            tex_be_image_fg(b), tex_be_fg_epoch(b));
    }
    if (b->tex.surface.mipmaps) {
        gx2_tex_free_mem_ex(b->tex.surface.mipmaps, b->mip_mem1,
                            tex_be_mip_fg(b), tex_be_fg_epoch(b));
    }
    if (b->db.hiZPtr) {
        gx2_tex_free_mem(b->db.hiZPtr, b->hiz_mem1);
    }
    b->tex.surface.image      = NULL;
    b->tex.surface.mipmaps    = NULL;
    b->db.hiZPtr              = NULL;
    b->image_mem1             = false;
    b->mip_mem1               = false;
    b->hiz_mem1               = false;
    tex_be_alloc(b)->image_fg = false;
    tex_be_alloc(b)->mip_fg   = false;
    tex_be_alloc(b)->fg_epoch = 0u;
    gx2_tex_set_drs(b, 1.0f, 1.0f);
    free(b->cb_view_cache);
    b->cb_view_cache = NULL;
    free(b->db_view_cache);
    b->db_view_cache = NULL;
    free(b);
}

// Evict a single tracked NvnTexture backend while holding s_tracked_lock (GPU must already be drained!).
static void evict_tracked_backend_drained_locked(NvnTexture *t, Gx2TexBackend *b) {
    if (!t || !b) return;
    unlink_tracked_backend_locked(t, b);
    destroy_unlinked_retired_backend_on_owner(t, b);
}

// Evict ONLY non-RT textures whose storage lives inside movie_slab (preserving active UI textures
// in general MEM2 so prepare_for_movie never wipes general non-RT MEM2 down to 0 KiB!).
static void gx2_tex_evict_movie_slab_nonrt_on_owner(bool gpu_drained) {
    if (!gpu_drained) {
        gx2_tex_trim_mem2_to_target(1u << 20, 1u << 20, 2u, 2u, false, 64u);
        return;
    }
    uint32_t evicted = 0u;
    size_t   freed   = 0u;
    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    uint32_t i = 0u;
    while (i < s_tracked_tex_count) {
        NvnTexture *t = s_tracked_tex[i];
        Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
        if (!b || b->is_rt || b->gpu_owned || t->addr < GUEST_LO || t->addr >= GUEST_HI || !backend_in_movie_slab(b)) {
            i++;
            continue;
        }
        freed += tex_nonrt_mem2_size(b);
        evict_tracked_backend_drained_locked(t, b);
        evicted++;
    }
    size_t nonrt_now = s_tracked_nonrt_mem2_bytes;
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
    if (evicted > 0u) {
#ifdef __WIIU__
        wiiu_twin_note_tex_evict(evicted);
#endif
        LOG("[gx2/tex] movie_slab evicted %u non-RT textures (-%zu KiB, remaining_nonrt=%zu KiB, movie_live=%u)\n",
            (unsigned)evicted, freed >> 10, nonrt_now >> 10, (unsigned)wiiu_mem2_movie_live_allocs());
    }
    // Also trim cold general-MEM2 textures down to a 1 MiB active UI floor if general MEM2 is tight.
    if (wiiu_mem2_free_bytes() < (16u << 20)) {
        gx2_tex_trim_mem2_to_target(1u << 20, 1u << 20, 30u, 60u, true, 64u);
    }
}

static inline uint32_t backend_movie_slab_max_size(const Gx2TexBackend *b) {
    if (!b) return 0u;
    uint32_t sz = 0u;
    if (!b->image_mem1 && wiiu_mem2_movie_owns(b->tex.surface.image) && b->tex.surface.imageSize > sz) {
        sz = b->tex.surface.imageSize;
    }
    if (!b->mip_mem1 && wiiu_mem2_movie_owns(b->tex.surface.mipmaps) && b->tex.surface.mipmapSize > sz) {
        sz = b->tex.surface.mipmapSize;
    }
    if (!b->hiz_mem1 && wiiu_mem2_movie_owns(b->db.hiZPtr) && b->db.hiZSize > sz) {
        sz = b->db.hiZSize;
    }
    return sz;
}

static void relocate_movie_slab_surfaces_on_owner(void) {
    enum { MOVIE_RELOC_MAX = 256u };
    static MovieRelocCand s_cands[MOVIE_RELOC_MAX];
    uint32_t cand_cnt       = 0u;
    bool     overflowed     = false;
    uint32_t relocated      = 0u;
    uint32_t relocated_mem1 = 0u;
    uint32_t evicted_rt     = 0u;

    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
        NvnTexture *t = s_tracked_tex[i];
        if (!t || !t->backend) continue;
        Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
        uint32_t sz = backend_movie_slab_max_size(b);
        if (sz == 0u) continue;
        if (cand_cnt < MOVIE_RELOC_MAX) {
            s_cands[cand_cnt].t         = t;
            s_cands[cand_cnt].b         = b;
            s_cands[cand_cnt].sort_size = sz;
            s_cands[cand_cnt].is_window = ((t->flags & NVN_TEX_HOST_WINDOW) != 0u);
            cand_cnt++;
        } else {
            overflowed = true;
        }
    }
    for (uint32_t ps = 0u; ps < PINNED_DEPTH_SLOTS; ps++) {
        Gx2TexBackend *b = s_pinned_depth[ps];
        uint32_t sz = backend_movie_slab_max_size(b);
        if (sz == 0u) continue;
        bool dup = false;
        for (uint32_t k = 0u; k < cand_cnt; k++) {
            if (s_cands[k].b == b) { dup = true; break; }
        }
        if (dup) continue;
        if (cand_cnt < MOVIE_RELOC_MAX) {
            s_cands[cand_cnt].t         = s_pinned_depth_owner[ps];
            s_cands[cand_cnt].b         = b;
            s_cands[cand_cnt].sort_size = sz;
            s_cands[cand_cnt].is_window = false;
            cand_cnt++;
        } else {
            overflowed = true;
        }
    }

    // Sort descending by imageSize (LARGEST FIRST) so big surfaces get first dibs on
    // contiguous rt_heap / general MEM2 blocks!
    for (uint32_t i = 1u; i < cand_cnt; i++) {
        MovieRelocCand key = s_cands[i];
        uint32_t j = i;
        while (j > 0u && s_cands[j - 1u].sort_size < key.sort_size) {
            s_cands[j] = s_cands[j - 1u];
            j--;
        }
        s_cands[j] = key;
    }

    for (uint32_t i = 0u; i < cand_cnt; i++) {
        // Evict non-window 3D RTs living in movie_slab directly instead of relocating dead
        // Character Maker / prior-scene RTs into mem2_rt (lazy-recreated cleanly on next 3D frame),
        // but relocate persistent once-rendered FieldUnitUIMap RTs so island preview maps stay intact!
        if (!s_cands[i].is_window && s_cands[i].b->is_rt && !s_cands[i].b->is_pinned_shadow &&
            !is_persistent_ui_map_rt(s_cands[i].b) && !is_persistent_clut_3d_rt(s_cands[i].b) &&
            !is_persistent_oekaki_rt(s_cands[i].b) &&
            s_cands[i].t && s_cands[i].t->backend == s_cands[i].b) {
            uint32_t ew = s_cands[i].b->width, eh = s_cands[i].b->height;
            uint32_t ef = s_cands[i].b->nvn_fmt, esz = s_cands[i].b->tex.surface.imageSize;
            evict_tracked_backend_drained_locked(s_cands[i].t, s_cands[i].b);
            evicted_rt++;
            LOG("[gx2/tex] movie_slab evicted 3D RT %ux%u fmt=0x%02x (%u KiB) for H264DEC\n",
                (unsigned)ew, (unsigned)eh, (unsigned)ef, (unsigned)(esz >> 10));
            continue;
        }
        if (relocate_backend_out_of_movie(s_cands[i].b, s_cands[i].is_window, &relocated_mem1)) {
            relocated++;
        }
        if (!s_cands[i].is_window && s_cands[i].t && s_cands[i].t->backend == s_cands[i].b &&
            backend_movie_slab_max_size(s_cands[i].b) > 0u) {
            uint32_t ew = s_cands[i].b->width, eh = s_cands[i].b->height;
            uint32_t ef = s_cands[i].b->nvn_fmt, esz = s_cands[i].b->tex.surface.imageSize;
            evict_tracked_backend_drained_locked(s_cands[i].t, s_cands[i].b);
            evicted_rt++;
            LOG("[gx2/tex] movie_slab evicted un-relocatable surface %ux%u fmt=0x%02x (%u KiB) for H264DEC\n",
                (unsigned)ew, (unsigned)eh, (unsigned)ef, (unsigned)(esz >> 10));
        }
    }
    if (overflowed) {
        uint32_t i = 0u;
        while (i < s_tracked_tex_count) {
            NvnTexture *t = s_tracked_tex[i];
            if (!t || !t->backend) { i++; continue; }
            Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
            if (backend_movie_slab_max_size(b) == 0u) { i++; continue; }
            bool is_window = ((t->flags & NVN_TEX_HOST_WINDOW) != 0u);
            if (!is_window && b->is_rt && !b->is_pinned_shadow && !is_persistent_ui_map_rt(b) &&
                !is_persistent_clut_3d_rt(b) && !is_persistent_oekaki_rt(b)) {
                evict_tracked_backend_drained_locked(t, b);
                evicted_rt++;
                continue;
            }
            if (relocate_backend_out_of_movie(b, is_window, &relocated_mem1)) {
                relocated++;
            }
            if (!is_window && backend_movie_slab_max_size(b) > 0u) {
                evict_tracked_backend_drained_locked(t, b);
                evicted_rt++;
                continue;
            }
            i++;
        }
        for (uint32_t ps = 0u; ps < PINNED_DEPTH_SLOTS; ps++) {
            Gx2TexBackend *b = s_pinned_depth[ps];
            if (backend_movie_slab_max_size(b) == 0u) continue;
            if (relocate_backend_out_of_movie(b, false, &relocated_mem1)) {
                relocated++;
            }
        }
    }
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
    if (relocated > 0u || evicted_rt > 0u || wiiu_mem2_movie_live_allocs() > 0u) {
        LOG("[gx2/tex] relocated %u/%u live surfaces out of movie_slab (evicted_rt=%u, mem1=%u, movie_live=%u, mem1_free=%zu KiB)\n",
            (unsigned)relocated, (unsigned)cand_cnt, (unsigned)evicted_rt, (unsigned)relocated_mem1,
            (unsigned)wiiu_mem2_movie_live_allocs(), wiiu_mem1_free_bytes() >> 10);
    }
}

static void gx2_tex_release_pinned_depth_on_owner(void) {
    Gx2TexBackend *unpinned_b[PINNED_DEPTH_SLOTS];
    NvnTexture    *unpinned_owner[PINNED_DEPTH_SLOTS];
    uint32_t       unpinned_cnt = 0u;

    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    for (uint32_t ps = 0u; ps < PINNED_DEPTH_SLOTS; ps++) {
        Gx2TexBackend *pb    = s_pinned_depth[ps];
        NvnTexture    *owner = s_pinned_depth_owner[ps];
        if (pb) {
            if (owner && owner->backend == pb) {
                owner->backend = NULL;
            }
            unpinned_b[unpinned_cnt]     = pb;
            unpinned_owner[unpinned_cnt] = owner;
            unpinned_cnt++;
        }
        s_pinned_depth[ps]       = NULL;
        s_pinned_depth_owner[ps] = NULL;
    }
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);

    if (unpinned_cnt == 0u) return;
    size_t freed_mem1_bytes = 0u;
    for (uint32_t i = 0u; i < unpinned_cnt; i++) {
        Gx2TexBackend *pb    = unpinned_b[i];
        NvnTexture    *owner = unpinned_owner[i];
        if (owner) {
            gx2_replay_forget_nvn_tex(owner);
        }
        if (!s_in_fg_mem1_release && pb->is_rt && (pb->cb_inval_dirty || pb->db_inval_dirty) &&
            g_gx2.initialized && !g_gx2.in_render_pass) {
            tex_flush_lazy_rt_inval(pb);
        }
        scrub_pending_for_backend(pb, 0);
        gx2_replay_forget_tex(&pb->tex);
        linear_hash_forget(pb);
        if (pb->image_mem1 && pb->tex.surface.image) {
            freed_mem1_bytes += pb->tex.surface.imageSize;
            if (is_primary_tier1_backend(pb) && s_primary_rt_mem1_count > 0u) {
                s_primary_rt_mem1_count--;
            }
        }
        if (pb->mip_mem1 && pb->tex.surface.mipmaps) {
            freed_mem1_bytes += pb->tex.surface.mipmapSize;
        }
        if (pb->hiz_mem1 && pb->db.hiZPtr) {
            freed_mem1_bytes += pb->db.hiZSize;
        }
        if (pb->tex.surface.image && !ptr_in_guest_arena(pb->tex.surface.image)) {
            gx2_tex_free_mem(pb->tex.surface.image, pb->image_mem1);
        }
        gx2_tex_free_mem(pb->tex.surface.mipmaps, pb->mip_mem1);
        gx2_tex_free_mem(pb->db.hiZPtr,           pb->hiz_mem1);
        gx2_tex_set_drs(pb, 1.0f, 1.0f);
        free(pb->cb_view_cache);
        free(pb->db_view_cache);
        free(pb);
    }
    LOG("[gx2/tex] unpinned %u persistent depth surfaces for movie (-%zu KiB MEM1, mem1_free=%zu KiB, mem1_max=%zu KiB)\n",
        (unsigned)unpinned_cnt,
        freed_mem1_bytes >> 10,
        wiiu_mem1_free_bytes() >> 10,
        wiiu_mem1_max_alloc_bytes(4096u) >> 10);
}

static bool relocate_mem1_backend_to_mem2(Gx2TexBackend *b) {
    if (!b) return false;
    uint32_t al = b->tex.surface.alignment ? b->tex.surface.alignment : 256u;
    if (al < 256u) al = 256u;
    bool   moved    = false;
    size_t moved_sz = 0u;

    if (b->image_mem1 && b->tex.surface.image && b->tex.surface.imageSize > 0u) {
        void *old_img = b->tex.surface.image;
        uint32_t sz   = b->tex.surface.imageSize;
        void *dst = wiiu_mem2_rt_alloc(sz, al);
        if (!dst && !wiiu_mem2_movie_is_draining()) {
            // wiiu_mem2_free() dispatches movie_slab pointers via wiiu_mem2_movie_try_free()
            dst = wiiu_mem2_movie_alloc_rt(sz, al);
        }
        if (!dst) dst = wiiu_mem2_alloc(sz, al);
        if (!dst) return false;
        wiiu_dcache_invalidate(old_img, sz);
        memcpy(dst, old_img, sz);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE |
                      GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER,
                      dst, sz);
        b->tex.surface.image = dst;
        b->image_mem1        = false;
        if (is_primary_tier1_backend(b) && s_primary_rt_mem1_count > 0u) {
            s_primary_rt_mem1_count--;
        }
        wiiu_mem1_free(old_img);
        moved_sz += (size_t)sz;
        moved = true;
    }
    if (b->mip_mem1 && b->tex.surface.mipmaps && b->tex.surface.mipmapSize > 0u) {
        void *old_mip = b->tex.surface.mipmaps;
        uint32_t msz  = b->tex.surface.mipmapSize;
        void *dst = wiiu_mem2_rt_alloc(msz, al);
        if (!dst && !wiiu_mem2_movie_is_draining()) {
            dst = wiiu_mem2_movie_alloc_rt(msz, al);
        }
        if (!dst) dst = wiiu_mem2_alloc(msz, al);
        if (!dst) return false;
        wiiu_dcache_invalidate(old_mip, msz);
        memcpy(dst, old_mip, msz);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE |
                      GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER,
                      dst, msz);
        b->tex.surface.mipmaps = dst;
        b->mip_mem1            = false;
        wiiu_mem1_free(old_mip);
        moved_sz += (size_t)msz;
        moved = true;
    }
    if (b->hiz_mem1 && b->db.hiZPtr) {
        wiiu_mem1_free(b->db.hiZPtr);
        b->db.hiZPtr       = NULL;
        b->db.hiZSize      = 0u;
        b->hiz_mem1        = false;
        b->db_needs_expand = false;
        moved = true;
    }
    if (moved) {
        if (moved_sz > 0u && !b->is_rt && !b->gpu_owned) {
            s_tracked_nonrt_mem2_bytes += moved_sz;
        }
        b->cb_inval_dirty     = false;
        b->cb_inval_mip_dirty = false;
        b->db_inval_dirty     = false;
        gx2_tex_sync_fast_flags(b);
        gx2_init_texture_regs_exact(&b->tex, !b->is_rt && !b->gpu_owned);
        if (b->has_cb) {
            GX2SurfaceFormat cb_fmt = b->cb.surface.format;
            b->cb.surface           = b->tex.surface;
            b->cb.surface.format    = cb_fmt;
            b->cb.surface.use      |= GX2_SURFACE_USE_COLOR_BUFFER;
            GX2InitColorBufferRegs(&b->cb);
        }
        if (b->cb_view_cache) {
            b->cb_view_cache->count = 0u;
            b->cb_view_cache->rr    = 0u;
        }
        if (b->has_db) {
            b->db.surface      = b->tex.surface;
            b->db.surface.use |= GX2_SURFACE_USE_DEPTH_BUFFER;
            GX2InitDepthBufferRegs(&b->db);
            GX2InitDepthBufferHiZEnable(&b->db, GX2_DISABLE);
        }
        if (b->db_view_cache) {
            b->db_view_cache->count = 0u;
            b->db_view_cache->rr    = 0u;
        }
        b->surf_gen = next_surf_gen();
        gx2_replay_forget_tex(&b->tex);
    }
    return !b->image_mem1 && !b->mip_mem1 && !b->hiz_mem1;
}

// Release 100% of live MEM1 allocations on Core 0 before ProcUI foreground release.
// Caller MUST have already ended active render pass, flushed pending uploads, drained GPU,
// and disabled TV/DRC scanout. Every evicted NvnTexture has t->backend = NULL so resuming
// from Wii U HOME Menu transparently recreates its surfaces in fresh MEM1 with zero dangling ptrs.
void gx2_textures_release_mem1_on_owner(void) {
    uint32_t freed_recycle  = 0u;
    uint32_t freed_deferred = 0u;
    uint32_t evicted_live   = 0u;
    uint32_t relocated_maps = 0u;

    // 1. Free all MEM1 entries in s_rt_recycle
    if (s_rt_recycle) {
        for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
            RetiredRtSurface *r = &s_rt_recycle[i];
            if (!r->used) continue;
            if (!r->image_mem1 && !r->mip_mem1 && !r->hiz_mem1) continue;
            gx2_tex_free_mem(r->image,   r->image_mem1);
            gx2_tex_free_mem(r->mipmaps, r->mip_mem1);
            gx2_tex_free_mem(r->hiZPtr,  r->hiz_mem1);
            r->used = false;
            freed_recycle++;
        }
    }

    // 2. Free all MEM1 entries in s_deferred_free
    if (s_deferred_free) {
        uint32_t dst = 0u;
        for (uint32_t i = 0u; i < s_deferred_free_count; i++) {
            if (s_deferred_free[i].in_mem1) {
                gx2_tex_free_mem(s_deferred_free[i].ptr, true);
                freed_deferred++;
            } else {
                if (dst != i) s_deferred_free[dst] = s_deferred_free[i];
                dst++;
            }
        }
        s_deferred_free_count = dst;
    }

    // 3. Release all pinned MEM1 depth slots (transparently re-pin on next 3D frame after acquire).
    //    Guard with s_in_fg_mem1_release so evicted MEM1 surfaces never queue new CB/DB invalidate
    //    packets targeting MEM1 addresses right before Cafe OS reclaims MEM1!
    s_in_fg_mem1_release = true;
    gx2_tex_release_pinned_depth_on_owner();

    // 4. Relocate persistent UI/Pause/CLUT/Oekaki & <= 1536 KiB non-Tier1 color RTs (if not shutting down)
    //    and evict all remaining MEM1 tracked textures/RTs
    bool exiting = __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE);
    enum { FG_MEM1_EVICT_BATCH = 32u };
    NvnTexture    *batch_t[FG_MEM1_EVICT_BATCH];
    Gx2TexBackend *batch_b[FG_MEM1_EVICT_BATCH];
    for (;;) {
        uint32_t n = 0u;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        uint32_t i = 0u;
        while (i < s_tracked_tex_count && n < FG_MEM1_EVICT_BATCH) {
            NvnTexture *t = s_tracked_tex[i];
            Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
            if (!b || (!b->image_mem1 && !b->mip_mem1 && !b->hiz_mem1)) {
                i++;
                continue;
            }
            if (!exiting && !b->is_depth &&
                (is_persistent_ui_map_rt(b) || is_gfx_pause_rt(b) ||
                 is_persistent_clut_3d_rt(b) || is_persistent_oekaki_rt(b) ||
                 (b->is_rt && !is_primary_tier1_backend(b) &&
                  b->tex.surface.imageSize <= (1536u << 10)))) {
                if (relocate_mem1_backend_to_mem2(b)) {
                    relocated_maps++;
                    i++;
                    continue;
                }
            }
            unlink_tracked_backend_locked(t, b);
            batch_t[n] = t;
            batch_b[n] = b;
            n++;
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (n == 0u) break;
        for (uint32_t k = 0u; k < n; k++) {
            destroy_unlinked_retired_backend_on_owner(batch_t[k], batch_b[k]);
            evicted_live++;
        }
    }
    s_in_fg_mem1_release = false;

    s_primary_rt_mem1_count = 0u;
    oom_backoff_clear_all();
    gx2_replay_invalidate_state_cache();
    gx2_replay_mark_targets_dirty();

    LOG("[gx2/tex] foreground MEM1 release: recycle=%u deferred=%u live_evicted=%u maps_reloc=%u\n",
        (unsigned)freed_recycle, (unsigned)freed_deferred,
        (unsigned)evicted_live, (unsigned)relocated_maps);
}

// Zero-stall LRU eviction of GPU-retired guest-backed non-RT textures from Foreground Bucket.
static uint32_t gx2_tex_evict_fg_lru_on_owner(size_t target_fg_bytes, size_t need_fg_free) {
    if (!g_gx2.initialized) return 0u;
    if (g_gx2.owner_thread && OSGetCurrentThread() != g_gx2.owner_thread) return 0u;

    OSTime   retired   = GX2GetRetiredTimeStamp();
    uint64_t cur_frame = g_gx2.frame_count;
    uint32_t evicted   = 0u;
    size_t   freed     = 0u;
    enum { FG_LRU_BATCH = 16u, FG_LRU_MAX = 64u };

    while (evicted < FG_LRU_MAX) {
        NvnTexture    *cands[FG_LRU_BATCH];
        uint64_t       cand_age[FG_LRU_BATCH];
        uint32_t       ncands = 0u;
        NvnTexture    *batch_t[FG_LRU_BATCH];
        Gx2TexBackend *batch_b[FG_LRU_BATCH];
        uint32_t       nbatch = 0u;

        size_t cur_fg_free = wiiu_fg_free_bytes();
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        size_t fg_bytes = 0u;
        for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
            NvnTexture *t = s_tracked_tex[i];
            if (!t || !t->backend) continue;
            Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
            size_t fsz = tex_fg_surface_bytes(b);
            if (fsz == 0u) continue;
            fg_bytes += fsz;
            if (b->is_rt || b->is_depth || b->gpu_owned ||
                t->addr < GUEST_LO || t->addr >= GUEST_HI) {
                continue;
            }
            if (b->last_used_frame >= cur_frame) continue;
            if (backend_has_pending_copy(b)) continue;
            if (tex_compute_retire_ts(b) > retired) continue;

            uint64_t age  = b->last_used_frame;
            uint32_t want = FG_LRU_MAX - evicted;
            if (want > FG_LRU_BATCH) want = FG_LRU_BATCH;
            if (ncands == want && age >= cand_age[ncands - 1u]) continue;
            uint32_t pos = ncands;
            if (pos < want) {
                ncands++;
            } else {
                pos = want - 1u;
            }
            while (pos > 0u && age < cand_age[pos - 1u]) {
                cands[pos]    = cands[pos - 1u];
                cand_age[pos] = cand_age[pos - 1u];
                pos--;
            }
            cands[pos]    = t;
            cand_age[pos] = age;
        }
        s_tracked_nonrt_fg_bytes = fg_bytes;

        if ((fg_bytes <= target_fg_bytes && cur_fg_free >= need_fg_free) || ncands == 0u) {
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
            break;
        }

        size_t proj_bytes = fg_bytes;
        size_t proj_free  = cur_fg_free;
        for (uint32_t ci = 0u; ci < ncands; ci++) {
            if (proj_bytes <= target_fg_bytes && proj_free >= need_fg_free) break;
            NvnTexture *vt = cands[ci];
            if (!vt || !vt->backend || !vt->tracked) continue;
            Gx2TexBackend *vb = (Gx2TexBackend *)vt->backend;
            size_t vsz = tex_fg_surface_bytes(vb);
            if (vsz == 0u) continue;
            unlink_tracked_backend_locked(vt, vb);
            batch_t[nbatch] = vt;
            batch_b[nbatch] = vb;
            nbatch++;
            proj_bytes = (proj_bytes > vsz) ? (proj_bytes - vsz) : 0u;
            proj_free += vsz;
            freed     += vsz;
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);

        if (nbatch == 0u) break;
        for (uint32_t k = 0u; k < nbatch; k++) {
            destroy_unlinked_retired_backend_on_owner(batch_t[k], batch_b[k]);
            evicted++;
        }
        if (__atomic_load_n(&s_tracked_nonrt_fg_bytes, __ATOMIC_RELAXED) <= target_fg_bytes &&
            wiiu_fg_free_bytes() >= need_fg_free) {
            break;
        }
    }

    if (evicted > 0u) {
#ifdef __WIIU__
        wiiu_twin_note_tex_evict(evicted);
#endif
        static uint32_t s_fg_evict_logs = 0u;
        if (s_fg_evict_logs < 16u || (s_fg_evict_logs % 64u) == 0u) {
            LOG("[gx2/tex] FG LRU evicted %u cold textures (-%zu KiB, fg_tex=%zu KiB, fg_free=%zu KiB)\n",
                (unsigned)evicted, freed >> 10,
                __atomic_load_n(&s_tracked_nonrt_fg_bytes, __ATOMIC_RELAXED) >> 10,
                wiiu_fg_free_bytes() >> 10);
        }
        s_fg_evict_logs++;
    }
    return evicted;
}

// FG2: Relocate an FG-backed texture surface cleanly to MEM2 before gpu_owned promotion
// (or as belt-and-suspenders during foreground release). Must NOT be called while holding s_tracked_lock!
static void *relocate_fg_alloc_mem2(size_t sz, size_t al, bool gpu_or_rt) {
    // wiiu_mem2_free() dispatches movie_slab pointers cleanly via wiiu_mem2_movie_try_free()
    // for both RT and non-RT surfaces; isolate gpu_owned/RT promotions in mem2_rt/movie_slab HEAD.
    void *dst = NULL;
    if (gpu_or_rt) {
        dst = wiiu_mem2_rt_alloc(sz, al);
        if (!dst && !wiiu_mem2_movie_is_draining()) dst = wiiu_mem2_movie_alloc_rt(sz, al);
        if (!dst) dst = wiiu_mem2_alloc(sz, al);
    } else {
        dst = tex_alloc_evictable_mem2(sz, al);
        if (!dst && !wiiu_mem2_movie_is_draining()) dst = wiiu_mem2_movie_alloc_rt(sz, al);
        if (!dst) dst = wiiu_mem2_rt_alloc(sz, al);
        if (!dst) dst = wiiu_mem2_alloc(sz, al);
    }
    return dst;
}

static bool relocate_fg_backend_to_mem2_ex(Gx2TexBackend *b, bool gpu_idle, bool tracked) {
    if (!b) return false;
    Gx2TexBackendAlloc *ba = tex_be_alloc(b);
    if (!ba->image_fg && !ba->mip_fg) return true;
    uint32_t al = b->tex.surface.alignment ? b->tex.surface.alignment : 256u;
    if (al < 256u) al = 256u;

    bool   was_in_pass = false;
    bool   wait_ok     = gpu_idle;
    OSTime defer_ts    = 0;
    if (!gpu_idle && g_gx2.initialized) {
        was_in_pass = g_gx2.in_render_pass;
        if (was_in_pass) {
            gx2_replay_end_active_pass();
        }
        if (s_pending_count > 0u) {
            gx2_tex_flush_pending_uploads();
        }
        if (ba->image_fg && b->tex.surface.image && b->tex.surface.imageSize > 0u) {
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER,
                          b->tex.surface.image, b->tex.surface.imageSize);
        }
        if (ba->mip_fg && b->tex.surface.mipmaps && b->tex.surface.mipmapSize > 0u) {
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_DEPTH_BUFFER,
                          b->tex.surface.mipmaps, b->tex.surface.mipmapSize);
        }
        gx2_replay_flush_staged_cpu_to_gpu();
        GX2Flush();
        defer_ts = GX2GetLastSubmittedTimeStamp();
        wait_ok  = gx2_wait_timestamp_bounded((uint64_t)defer_ts, GX2_WAIT_TS_DEFAULT_NS,
                                              GX2_WAIT_SITE_STAGING_ALLOC);
    }

    uint32_t old_ep   = ba->fg_epoch;
    bool     moved    = false;
    size_t   moved_sz = 0u;
    bool     drained  = wait_ok;
    bool     gpu_or_rt = (b->is_rt || b->gpu_owned);

    if (ba->image_fg && b->tex.surface.image && b->tex.surface.imageSize > 0u) {
        void *old_img = b->tex.surface.image;
        uint32_t sz   = b->tex.surface.imageSize;
        void *dst     = relocate_fg_alloc_mem2(sz, al, gpu_or_rt);
        if (!dst) {
            gx2_tex_reclaim_mem2_for_alloc_ex(sz, al, b->is_rt, false, &drained);
            dst = relocate_fg_alloc_mem2(sz, al, gpu_or_rt);
        }
        if (dst) {
            wiiu_dcache_invalidate(old_img, sz);
            memcpy(dst, old_img, sz);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU |
                          GX2_INVALIDATE_MODE_COLOR_BUFFER |
                          GX2_INVALIDATE_MODE_DEPTH_BUFFER |
                          GX2_INVALIDATE_MODE_TEXTURE,
                          dst, sz);
            b->tex.surface.image = dst;
            ba->image_fg         = false;
            if (wait_ok) {
                wiiu_fg_free_epoch(old_img, old_ep);
            } else {
                defer_free_ptr_fg(old_img, false, true, old_ep, defer_ts);
            }
            moved_sz += (size_t)sz;
            moved = true;
        }
    }
    if (ba->mip_fg && b->tex.surface.mipmaps && b->tex.surface.mipmapSize > 0u) {
        void *old_mip = b->tex.surface.mipmaps;
        uint32_t msz  = b->tex.surface.mipmapSize;
        void *dst     = relocate_fg_alloc_mem2(msz, al, gpu_or_rt);
        if (!dst) {
            gx2_tex_reclaim_mem2_for_alloc_ex(msz, al, b->is_rt, false, &drained);
            dst = relocate_fg_alloc_mem2(msz, al, gpu_or_rt);
        }
        if (dst) {
            wiiu_dcache_invalidate(old_mip, msz);
            memcpy(dst, old_mip, msz);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU |
                          GX2_INVALIDATE_MODE_COLOR_BUFFER |
                          GX2_INVALIDATE_MODE_DEPTH_BUFFER |
                          GX2_INVALIDATE_MODE_TEXTURE,
                          dst, msz);
            b->tex.surface.mipmaps = dst;
            ba->mip_fg             = false;
            if (wait_ok) {
                wiiu_fg_free_epoch(old_mip, old_ep);
            } else {
                defer_free_ptr_fg(old_mip, false, true, old_ep, defer_ts);
            }
            moved_sz += (size_t)msz;
            moved = true;
        }
    }
    if (!ba->image_fg && !ba->mip_fg) {
        ba->fg_epoch = 0u;
    }
    if (moved) {
        if (tracked && moved_sz > 0u) {
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            s_tracked_nonrt_fg_bytes = (s_tracked_nonrt_fg_bytes > moved_sz)
                ? (s_tracked_nonrt_fg_bytes - moved_sz) : 0u;
            if (!b->is_rt && !b->gpu_owned) {
                s_tracked_nonrt_mem2_bytes += moved_sz;
            }
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        }
        gx2_tex_sync_fast_flags(b);
        gx2_init_texture_regs_exact(&b->tex, !b->is_rt && !b->gpu_owned);
        if (b->has_cb) {
            GX2SurfaceFormat cb_fmt = b->cb.surface.format;
            b->cb.surface           = b->tex.surface;
            b->cb.surface.format    = cb_fmt;
            b->cb.surface.use      |= GX2_SURFACE_USE_COLOR_BUFFER;
            GX2InitColorBufferRegs(&b->cb);
        }
        if (b->cb_view_cache) {
            b->cb_view_cache->count = 0u;
            b->cb_view_cache->rr    = 0u;
        }
        if (b->has_db) {
            b->db.surface      = b->tex.surface;
            b->db.surface.use |= GX2_SURFACE_USE_DEPTH_BUFFER;
            GX2InitDepthBufferRegs(&b->db);
            GX2InitDepthBufferHiZEnable(&b->db, b->db.hiZPtr ? GX2_ENABLE : GX2_DISABLE);
        }
        if (b->db_view_cache) {
            b->db_view_cache->count = 0u;
            b->db_view_cache->rr    = 0u;
        }
        b->surf_gen = next_surf_gen();
        gx2_replay_forget_tex(&b->tex);
    }
    if (was_in_pass) {
        gx2_replay_invalidate_state_cache();
    }
    return !ba->image_fg && !ba->mip_fg;
}

static bool relocate_fg_backend_to_mem2(Gx2TexBackend *b, bool gpu_idle) {
    return relocate_fg_backend_to_mem2_ex(b, gpu_idle, true);
}

// Strong export called by gx2_device.c on HOME/Power foreground release strictly AFTER GPU idle
// wait and BEFORE wiiu_fg_release_foreground() destroys the FG ExpHeap.
void gx2_textures_release_fg_on_owner(void) {
    uint32_t freed_deferred = 0u;
    uint32_t evicted_live   = 0u;
    uint32_t relocated_live = 0u;

    // 1. Flush/drop all FG-owned entries from s_deferred_free (GPU is already idle!)
    if (s_deferred_free) {
        uint32_t dst = 0u;
        for (uint32_t i = 0u; i < s_deferred_free_count; i++) {
            if (s_deferred_free[i].is_fg || wiiu_fg_owns(s_deferred_free[i].ptr)) {
                uint32_t ep = s_deferred_free[i].is_fg ? s_deferred_free[i].fg_epoch : wiiu_fg_epoch();
                wiiu_fg_free_epoch(s_deferred_free[i].ptr, ep);
                freed_deferred++;
            } else {
                if (dst != i) s_deferred_free[dst] = s_deferred_free[i];
                dst++;
            }
        }
        s_deferred_free_count = dst;
    }

    // 2. Walk s_tracked_tex: belt-and-suspenders relocate any gpu_owned/is_rt FG entry (unless
    //    exiting) and cleanly evict all guest-backed non-RT FG textures (re-materializable from guest RAM).
    bool exiting = __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE);
    enum { FG_EVICT_BATCH = 32u };
    NvnTexture    *batch_t[FG_EVICT_BATCH];
    Gx2TexBackend *batch_b[FG_EVICT_BATCH];
    bool           batch_reloc[FG_EVICT_BATCH];

    for (;;) {
        uint32_t n = 0u;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        uint32_t i = 0u;
        while (i < s_tracked_tex_count && n < FG_EVICT_BATCH) {
            NvnTexture *t = s_tracked_tex[i];
            Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
            if (!b || !tex_be_any_fg(b)) {
                i++;
                continue;
            }
            if (!exiting && (b->gpu_owned || b->is_rt)) {
                batch_t[n]     = t;
                batch_b[n]     = b;
                batch_reloc[n] = true;
                n++;
                i++;
                continue;
            }
            unlink_tracked_backend_locked(t, b);
            batch_t[n]     = t;
            batch_b[n]     = b;
            batch_reloc[n] = false;
            n++;
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (n == 0u) break;

        for (uint32_t k = 0u; k < n; k++) {
            if (batch_reloc[k]) {
                if (relocate_fg_backend_to_mem2(batch_b[k], true)) {
                    relocated_live++;
                } else {
                    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
                    if (batch_t[k] && batch_t[k]->backend == batch_b[k]) {
                        unlink_tracked_backend_locked(batch_t[k], batch_b[k]);
                    }
                    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
                    destroy_unlinked_retired_backend_on_owner(batch_t[k], batch_b[k]);
                    evicted_live++;
                }
            } else {
                destroy_unlinked_retired_backend_on_owner(batch_t[k], batch_b[k]);
                evicted_live++;
            }
        }
    }

    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    s_tracked_nonrt_fg_bytes = 0u;
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);

    if (evicted_live > 0u || relocated_live > 0u) {
        gx2_replay_invalidate_state_cache();
    }
    LOG("[gx2/tex] foreground FG release: deferred=%u live_evicted=%u reloc=%u\n",
        (unsigned)freed_deferred, (unsigned)evicted_live, (unsigned)relocated_live);
}

static void gx2_tex_prepare_for_movie_on_owner(void *arg) {
    (void)arg;
    if (!g_gx2.initialized) return;
    bool was_in_pass = g_gx2.in_render_pass;
    if (was_in_pass) {
        gx2_replay_end_active_pass();
    }
    gx2_tex_flush_pending_uploads();
    bool drained = gx2_drain_completed();
    OSTime reap_ts = drained ? (OSTime)INT64_MAX : GX2GetRetiredTimeStamp();
    reap_deferred_ring_now(reap_ts, drained);
    tex_staging_reap_now(reap_ts);
    if (s_rt_recycle) {
        for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
            RetiredRtSurface *r = &s_rt_recycle[i];
            if (!r->used) continue;
            if (reap_ts >= r->retire_ts) {
                gx2_tex_free_mem(r->image,   r->image_mem1);
                gx2_tex_free_mem(r->mipmaps, r->mip_mem1);
                gx2_tex_free_mem(r->hiZPtr,  r->hiz_mem1);
                r->used = false;
            }
        }
    }
    if (drained) {
        // Release persistent MEM1 pinned depth slots so MEM1 is clean during movie playback
        // (depth surfaces transparently re-pin on next 3D frame).
        gx2_tex_release_pinned_depth_on_owner();
    }
    // Sweep idle !is_window && !pinned RTs in both mem2_rt (>120f) and MEM1 (>=30f) so dead
    // Airport / Character Maker RTs are freed before Movie & Island start!
    gx2_tex_evict_idle_rts_in_rt_heap_on_owner(reap_ts, 120ull, true, 0u, 256u, false);
    gx2_tex_evict_idle_mem1_rts_ex_on_owner(reap_ts, 30u, 0u, 0u, 256u);
    // Evict 100% of non-RT textures backed by movie_slab without wiping active UI textures in general MEM2!
    gx2_tex_evict_movie_slab_nonrt_on_owner(drained);
    reap_deferred_ring_now(reap_ts, drained);
    // On retail MEM2 (or if s_staging_base lives in movie_slab), temporarily release the
    // linear upload staging ring during movie playback; keep it alive on non-retail Cemu!
    bool free_staging = (g_gx2_retail_mem_policy || g_gx2_is_real_wiiu ||
                         wiiu_mem2_movie_owns(s_staging_base));
    if (drained && free_staging && s_staging_base &&
        s_staging_ret_count == 0u && s_staging_pending_live == 0u) {
        wiiu_mem2_free(s_staging_base);
        s_staging_base        = NULL;
        s_staging_cap         = 0u;
        s_staging_head        = 0u;
        s_staging_tail        = 0u;
        s_staging_ret_head    = 0u;
        s_staging_ret_tail    = 0u;
        s_staging_ret_count   = 0u;
        s_staging_frame_id    = ~0ull;
        s_staging_frame_bytes = 0u;
    }
    // NOTE: Do NOT relocate live movie_slab surfaces here at prio 10; wait until prio 45
    // (gx2_tex_prepare_for_movie_reap_tail_on_owner) AFTER shaders/cmdbuf/fs reclaimers free MEM2!
    if (was_in_pass) {
        gx2_replay_invalidate_state_cache();
    }
}

static void gx2_tex_prepare_for_movie(void) {
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_tex_prepare_for_movie_on_owner(NULL);
    } else {
        gx2_exec_on_owner(gx2_tex_prepare_for_movie_on_owner, NULL);
    }
}

static void gx2_tex_prepare_for_movie_reap_tail_on_owner(void *arg) {
    (void)arg;
    if (!g_gx2.initialized || wiiu_mem2_movie_live_allocs() == 0u) return;
    bool was_in_pass = g_gx2.in_render_pass;
    if (was_in_pass) {
        gx2_replay_end_active_pass();
    }
    gx2_tex_flush_pending_uploads();
    bool drained = gx2_drain_completed();
    OSTime reap_ts = drained ? (OSTime)INT64_MAX : GX2GetRetiredTimeStamp();
    reap_deferred_ring_now(reap_ts, drained);
    tex_staging_reap_now(reap_ts);
    if (s_rt_recycle) {
        for (uint32_t i = 0u; i < RT_RECYCLE_CAP; i++) {
            RetiredRtSurface *r = &s_rt_recycle[i];
            if (!r->used) continue;
            if (reap_ts >= r->retire_ts &&
                (wiiu_mem2_movie_owns(r->image) || wiiu_mem2_movie_owns(r->mipmaps) ||
                 wiiu_mem2_movie_owns(r->hiZPtr))) {
                gx2_tex_free_mem(r->image,   r->image_mem1);
                gx2_tex_free_mem(r->mipmaps, r->mip_mem1);
                gx2_tex_free_mem(r->hiZPtr,  r->hiz_mem1);
                r->used = false;
            }
        }
    }
    if (drained && wiiu_mem2_movie_live_allocs() > 0u) {
        gx2_tex_evict_movie_slab_nonrt_on_owner(true);
        reap_deferred_ring_now(reap_ts, true);
    }
    if (drained && (g_gx2_retail_mem_policy || g_gx2_is_real_wiiu || wiiu_mem2_movie_owns(s_staging_base)) &&
        s_staging_base && s_staging_ret_count == 0u && s_staging_pending_live == 0u) {
        wiiu_mem2_free(s_staging_base);
        s_staging_base        = NULL;
        s_staging_cap         = 0u;
        s_staging_head        = 0u;
        s_staging_tail        = 0u;
        s_staging_ret_head    = 0u;
        s_staging_ret_tail    = 0u;
        s_staging_ret_count   = 0u;
        s_staging_frame_id    = ~0ull;
        s_staging_frame_bytes = 0u;
    }
    if (drained && wiiu_mem2_movie_live_allocs() > 0u) {
        gx2_tex_release_pinned_depth_on_owner();
#ifdef __WIIU__
        (void)malloc_trim(0);
#endif
        relocate_movie_slab_surfaces_on_owner();
        reap_deferred_ring_now(reap_ts, true);
    }
    if (was_in_pass) {
        gx2_replay_invalidate_state_cache();
    }
}

static void gx2_tex_prepare_for_movie_reap_tail(void) {
    if (wiiu_mem2_movie_live_allocs() == 0u) return;
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_tex_prepare_for_movie_reap_tail_on_owner(NULL);
    } else {
        gx2_exec_on_owner(gx2_tex_prepare_for_movie_reap_tail_on_owner, NULL);
    }
}

static void try_repin_slot3_depth_on_owner(NvnTexture *t, Gx2TexBackend *b) {
    if (!t || !b || b->is_pinned_shadow) return;
    if (s_pinned_depth[3] != NULL || wiiu_mem2_movie_is_draining()) return;
    uint32_t pf = 0u, pc = 0u;
    if (!pinned_depth_slot_range(t, &pf, &pc) || pf != 3u) return;

    if (!b->image_mem1 && b->tex.surface.imageSize > 0u) {
        uint32_t al = b->tex.surface.alignment ? b->tex.surface.alignment : 256u;
        if (al < 256u) al = 256u;
        bool drained = false;
        gx2_tex_reclaim_mem1_for_alloc(b->tex.surface.imageSize, b->tex.surface.imageSize, al, true, &drained);
        void *mem1_img = wiiu_mem1_alloc(b->tex.surface.imageSize, al);
        if (mem1_img) {
            bool was_in_pass = g_gx2.in_render_pass;
            if (was_in_pass) gx2_replay_end_active_pass();
            if (s_pending_count > 0u) gx2_tex_flush_pending_uploads();
            if (b->is_rt && (b->cb_inval_dirty || b->db_inval_dirty) &&
                g_gx2.initialized && !g_gx2.in_render_pass) {
                tex_flush_lazy_rt_inval(b);
            }
            void *old_img = b->tex.surface.image;
            OSTime retire_ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
            memset(mem1_img, 0, b->tex.surface.imageSize);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          mem1_img, b->tex.surface.imageSize);
            b->tex.surface.image   = mem1_img;
            b->image_mem1          = true;
            b->db_inval_dirty      = false;
            b->db_needs_expand     = false;
            b->needs_initial_clear = false;
            gx2_tex_sync_fast_flags(b);
            g_gx2.mem1_rt_allocs++;
            s_primary_rt_mem1_count++;
            gx2_init_texture_regs_exact(&b->tex, false);
            if (b->has_db) {
                b->db.surface      = b->tex.surface;
                b->db.surface.use |= GX2_SURFACE_USE_DEPTH_BUFFER;
                GX2InitDepthBufferRegs(&b->db);
                GX2InitDepthBufferHiZEnable(&b->db, b->db.hiZPtr ? GX2_ENABLE : GX2_DISABLE);
            }
            if (b->db_view_cache) {
                b->db_view_cache->count = 0u;
                b->db_view_cache->rr    = 0u;
            }
            b->surf_gen = next_surf_gen();
            gx2_replay_forget_tex(&b->tex);
            if (old_img && !ptr_in_guest_arena(old_img)) {
                defer_free_ptr(old_img, false, retire_ts);
            }
            if (was_in_pass) gx2_replay_invalidate_state_cache();
        }
    }

    if (!b->image_mem1 || wiiu_mem2_movie_owns(b->tex.surface.image)) return;

    bool pinned = false;
    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    if (s_pinned_depth[3] == NULL) {
        unlink_tracked_keep_backend_locked(t, b);
        b->is_pinned_shadow      = true;
        b->gpu_owned             = true;
        b->ready                 = true;
        t->was_gpu_owned         = true;
        t->was_rt                = true;
        gx2_tex_sync_fast_flags(b);
        s_pinned_depth[3]        = b;
        s_pinned_depth_owner[3]  = t;
        pinned = true;
    }
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
    if (pinned) {
        if (is_pinned_hiz_eligible(b) && !b->db.hiZPtr) {
            // Re-initialize b->db on next ensure_depth_target so MEM1 HiZ/HTILE attaches cleanly.
            b->has_db = false;
            if (b->db_view_cache) {
                b->db_view_cache->count = 0u;
                b->db_view_cache->rr    = 0u;
            }
        }
        LOG("[gx2/tex] re-pinned 1024x576 D32F depth surface (slot=3, MEM1=1, size=%u KiB)\n",
            (unsigned)(b->tex.surface.imageSize >> 10));
    }
}

static void gx2_tex_finish_movie_on_owner(void *arg) {
    (void)arg;
    if (!g_gx2.initialized) return;

    // Reclaim any non-RT textures placed in idle MEM1 during movie playback so MEM1 is
    // 100% free for post-movie Island 3D RTs (guest-backed textures transparently re-upload
    // into the freshly restored post-movie MEM2 coalescing slab on next bind).
    {
        bool has_mem1_nonrt = false;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
            NvnTexture *t = s_tracked_tex[i];
            Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
            if (b && !b->is_rt && !b->gpu_owned && (b->image_mem1 || b->mip_mem1)) {
                has_mem1_nonrt = true;
                break;
            }
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (has_mem1_nonrt) {
            gx2_tex_flush_pending_uploads();
            bool drained = gx2_drain_completed();
            OSTime rts = drained ? (OSTime)INT64_MAX : GX2GetRetiredTimeStamp();
            uint32_t evicted_m1 = 0u;
            if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
            uint32_t i = 0u;
            while (i < s_tracked_tex_count) {
                NvnTexture *t = s_tracked_tex[i];
                Gx2TexBackend *b = (t && t->backend) ? (Gx2TexBackend *)t->backend : NULL;
                if (!b || b->is_rt || b->gpu_owned || (!b->image_mem1 && !b->mip_mem1)) {
                    i++;
                    continue;
                }
                if (!drained && tex_compute_retire_ts(b) > rts) {
                    i++;
                    continue;
                }
                evict_tracked_backend_drained_locked(t, b);
                evicted_m1++;
            }
            if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
            if (evicted_m1 > 0u) {
                LOG("[gx2/tex] finish_movie reclaimed %u MEM1 movie textures (mem1_free=%zu KiB)\n",
                    (unsigned)evicted_m1, wiiu_mem1_free_bytes() >> 10);
            }
        }
    }

    // Sweep retired RTs & clear OOM backoff so MEM1 head is clean for post-movie 3D RTs.
    gx2_tex_sweep_scene_rts_on_owner(NULL);

    // Re-pin slot 3 (1024x576 D32F main depth) cleanly into MEM1 head if an existing live
    // surface survived movie playback unpinned.
    if (s_pinned_depth[3] == NULL && !wiiu_mem2_movie_is_draining()) {
        NvnTexture    *d32_t = NULL;
        Gx2TexBackend *d32_b = NULL;
        if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
        for (uint32_t i = 0u; i < s_tracked_tex_count; i++) {
            NvnTexture *t = s_tracked_tex[i];
            if (!t || !t->backend) continue;
            uint32_t pf = 0u, pc = 0u;
            if (pinned_depth_slot_range(t, &pf, &pc) && pf == 3u) {
                d32_t = t;
                d32_b = (Gx2TexBackend *)t->backend;
                break;
            }
        }
        if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
        if (d32_t && d32_b) {
            try_repin_slot3_depth_on_owner(d32_t, d32_b);
        }
    }

    if (s_staging_base) return;
    bool retail = gx2_tex_is_retail_mem2();
    uint32_t want_cap = retail ? (1024u << 10) : (8u * 1024u * 1024u);
    s_staging_base = retail
                   ? (uint8_t *)tex_alloc_evictable_mem2(want_cap, 4096u)
                   : (uint8_t *)wiiu_mem2_alloc(want_cap, 4096u);
    s_staging_cap  = s_staging_base ? want_cap : 0u;
    s_staging_head         = 0u;
    s_staging_tail         = 0u;
    s_staging_pending_live = 0u;
    s_staging_ret_head     = 0u;
    s_staging_ret_tail     = 0u;
    s_staging_ret_count    = 0u;
    s_staging_frame_id     = ~0ull;
    s_staging_frame_bytes  = 0u;
}

static void gx2_tex_finish_movie(void) {
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_tex_finish_movie_on_owner(NULL);
    } else {
        gx2_exec_on_owner(gx2_tex_finish_movie_on_owner, NULL);
    }
}

void backend_texture_written(NvnTexture *t) {
    if (!t) return;
    if (s_tracked_lock) wiiu_mutex_lock(s_tracked_lock);
    t->was_gpu_owned = false;
    if (t->backend) {
        gx2_tex_mark_dirty(t);
    }
    if (s_tracked_lock) wiiu_mutex_unlock(s_tracked_lock);
}

void backend_texture_view_format(NvnTexture *tex, uint32_t format) {
    if (tex) tex->format_views = (format != tex->format);
}

void backend_pool_written(uint64_t addr, uint64_t size) {
    if (!addr || !size || addr < GUEST_LO || addr >= GUEST_HI) return;
    void *hp = g_ptr(addr);
    // Flush dirty CPU D-cache lines to MEM2 BEFORE marking covered 64 KiB guest pages dirty so
    // Core 0 observing the bumped s_page_dirty_gen[p] is guaranteed to read committed bytes from RAM.
    // GX2Invalidate(CPU | ...) already flushes CPU D-cache internally; when called off the GX2 owner
    // thread, use DCStoreRange (keeps CPU cache warm while flushing dirty lines to MEM2 for Latte DMA).
    if (g_gx2.initialized && OSGetCurrentThread() == g_gx2.owner_thread) {
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER |
                      GX2_INVALIDATE_MODE_UNIFORM_BLOCK |
                      GX2_INVALIDATE_MODE_TEXTURE,
                      hp, (uint32_t)size);
    } else {
        DCStoreRange(hp, (uint32_t)size);
#ifdef __WIIU__
        wiiu_twin_note_dcstore((uint32_t)size);
#endif
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    gx2_guest_mark_dirty(addr, size);
    // Fast lock-free 64 KiB page bitmap check: skip s_tracked_lock + O(N) scan in ~3 cycles
    // whenever the flushed buffer range has ZERO overlapping tracked textures!
    bool maybe_tex = false;
    uint32_t tp0, tp1;
    if (guest_page_range(addr, size, &tp0, &tp1)) {
        if (__builtin_expect(tp0 == tp1, 1)) {
            maybe_tex = (__atomic_load_n(&s_tracked_tex_pages[tp0 >> 5], __ATOMIC_ACQUIRE) &
                         (1u << (tp0 & 31u))) != 0u;
        } else {
            for (uint32_t tp = tp0; tp <= tp1; tp++) {
                if (__atomic_load_n(&s_tracked_tex_pages[tp >> 5], __ATOMIC_ACQUIRE) &
                    (1u << (tp & 31u))) {
                    maybe_tex = true;
                    break;
                }
            }
        }
    }
    if (maybe_tex && s_tracked_lock) {
        wiiu_mutex_lock(s_tracked_lock);
        uint64_t end = addr + size;
        if (s_tracked_tex_count > 0u && addr < s_tracked_max_ga && end > s_tracked_min_ga) {
            for (uint32_t i = 0; i < s_tracked_tex_count; i++) {
                NvnTexture *t = s_tracked_tex[i];
                if (!t || !t->backend || !t->addr) continue;
                Gx2TexBackend *b = (Gx2TexBackend *)t->backend;
                uint64_t tsz = b->guest_size ? b->guest_size : tegra_total_size(&t->layout);
                if (t->addr < end && t->addr + tsz > addr) {
                    if (!b->gpu_owned) {
                        if (!b->is_rt) {
                            t->was_gpu_owned = false;
                        }
                        b->dirty_upload = true;
                        gx2_tex_sync_fast_flags(b);
                        __atomic_add_fetch(&g_gx2_tex_mut_gen, 1u, __ATOMIC_RELEASE);
                        if (b->is_zc_linear) {
                            __atomic_store_n(&s_linear_tex_explicit_dirty, 1u, __ATOMIC_RELEASE);
                        }
                    }
                }
            }
        }
        wiiu_mutex_unlock(s_tracked_lock);
    }
}

void gx2_flush_guest_buffer_noncoh(uint64_t guest_addr, uint64_t size) {
    // Specialized UNIFORM_BLOCK flush for caller-verified non-coherent ranges:
    // enforces Acquire ordering against producer Core 1/2 DCFlushRange + Release before reading RAM.
    if (!guest_addr || !size) return;
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    uint32_t sz = (size > 0x10000000ull) ? 0x10000000u : (uint32_t)size;
    uint32_t p0, p1;
    if (__builtin_expect(!guest_page_range(guest_addr, sz, &p0, &p1) ||
                         (guest_addr + (uint64_t)sz) > GUEST_HI, 0)) {
        gx2_flush_guest_buffer(guest_addr, size, GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
        return;
    }

    // Zero-per-submit-hash fast path for strictly CPU_NO_ACCESS UBO pages:
    // CPU cannot write CPU_NO_ACCESS memory without pool init/UpdateUniformBuffer/CopyBuffer
    // (all of which bump s_page_dirty_gen[p]), so track per-page g_gx2_noncoh_ubo_clean_gen[p]!
    bool all_cpu_no_access = true;
    if (__builtin_expect(p0 == p1, 1)) {
        all_cpu_no_access = guest_page_is_cpu_no_access(p0);
    } else {
        for (uint32_t p = p0; p <= p1; p++) {
            if (!guest_page_is_cpu_no_access(p)) {
                all_cpu_no_access = false;
                break;
            }
        }
    }
    if (__builtin_expect(all_cpu_no_access, 1)) {
        if (__builtin_expect(p0 == p1, 1)) {
            uint32_t dg = __atomic_load_n(&s_page_dirty_gen[p0], __ATOMIC_ACQUIRE);
            if (__builtin_expect(g_gx2_noncoh_ubo_clean_gen[p0] == dg && dg != 0u, 1)) {
                return;
            }
        }
        uint64_t arena_hi = g_guest_arena_size ? (GUEST_LO + (uint64_t)g_guest_arena_size) : GUEST_HI;
        if (arena_hi > GUEST_HI) arena_hi = GUEST_HI;
        uint64_t run_lo = 0ull;
        uint64_t run_hi = 0ull;
        for (uint32_t p = p0; p <= p1; p++) {
            uint32_t dg = __atomic_load_n(&s_page_dirty_gen[p], __ATOMIC_ACQUIRE);
            if (__builtin_expect(g_gx2_noncoh_ubo_clean_gen[p] == dg && dg != 0u, 1)) {
                continue;
            }
            g_gx2_noncoh_ubo_clean_gen[p] = dg;
            ppc_atomic_and_u32(&g_guest_dirty_pages[p >> 5], ~(1u << (p & 31u)));
            uint64_t r0 = GUEST_LO + ((uint64_t)p << GUEST_PAGE_SHIFT);
            uint64_t r1 = r0 + GUEST_PAGE_SIZE;
            if (r1 > arena_hi) r1 = arena_hi;
            if (r1 <= r0) continue;
            if (run_hi == 0ull) {
                run_lo = r0;
                run_hi = r1;
            } else if (r0 == run_hi) {
                run_hi = r1;
            } else {
                void *php    = g_ptr(run_lo);
                uint32_t rsz = (uint32_t)(run_hi - run_lo);
                if (g_gx2.initialized) {
                    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK),
                                  php, rsz);
                } else {
                    DCFlushRange(php, rsz);
#ifdef __WIIU__
                    wiiu_twin_note_dcflush(rsz);
#endif
                }
                run_lo = r0;
                run_hi = r1;
            }
        }
        if (run_hi > run_lo) {
            void *php    = g_ptr(run_lo);
            uint32_t rsz = (uint32_t)(run_hi - run_lo);
            if (g_gx2.initialized) {
                GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK),
                              php, rsz);
            } else {
                DCFlushRange(php, rsz);
#ifdef __WIIU__
                wiiu_twin_note_dcflush(rsz);
#endif
            }
        }
        return;
    }

    uint32_t dgen;
    if (__builtin_expect(p0 == p1, 1)) {
        dgen = __atomic_load_n(&s_page_dirty_gen[p0], __ATOMIC_ACQUIRE);
    } else {
        dgen = 0u;
        for (uint32_t p = p0; p <= p1; p++) {
            uint32_t g = __atomic_load_n(&s_page_dirty_gen[p], __ATOMIC_ACQUIRE);
            if (g > dgen) dgen = g;
        }
    }
    uint64_t cur_submit = (g_gx2.frame_count << 32) |
        (uint64_t)__atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
    uint32_t set = (uint32_t)(((guest_addr >> 6) ^ (guest_addr >> 15) ^ (uint64_t)(sz >> 4)) & (NONCOH_FLUSH_SETS - 1u));
    uint32_t base = set * NONCOH_FLUSH_WAYS;
    NoncohFlushEntry *hit = NULL;
    for (uint32_t w = 0u; w < NONCOH_FLUSH_WAYS; w++) {
        NoncohFlushEntry *e = &s_noncoh_flush_cache[base + w];
        if (e->addr == guest_addr && e->size == sz) {
            hit = e;
            break;
        }
    }
    const uint8_t *src = (const uint8_t *)g_cptr(guest_addr);
    const uint8_t req_modes = 2u; // GX2_INVALIDATE_MODE_UNIFORM_BLOCK
    NoncohFlushEntry *entry = hit;
    if (hit && hit->dirty_gen == dgen) {
        if (hit->checked_submit != cur_submit) {
            uint64_t h = noncoh_buf_content_hash(src, sz);
            if (h != hit->content_hash) {
                hit->content_hash  = h;
                hit->flushed_modes = 0u;
                // Content mutated in a non-coherent buffer without FlushMappedRange:
                // bump s_page_dirty_gen[] so dynamic non-coherent UBOs route to ubo_ring!
                for (uint32_t p = p0; p <= p1; p++) {
                    ppc_atomic_inc_u32(&s_page_dirty_gen[p]);
                }
            }
            hit->checked_submit = cur_submit;
        }
        if ((hit->flushed_modes & req_modes) == req_modes) return;
    } else {
        uint32_t pick = base + (s_noncoh_flush_rr[set]++ & (NONCOH_FLUSH_WAYS - 1u));
        for (uint32_t w = 0u; w < NONCOH_FLUSH_WAYS; w++) {
            if (s_noncoh_flush_cache[base + w].addr == 0ull) { pick = base + w; break; }
        }
        entry = hit ? hit : &s_noncoh_flush_cache[pick];
        entry->addr           = guest_addr;
        entry->size           = sz;
        entry->dirty_gen      = dgen;
        entry->content_hash   = noncoh_buf_content_hash(src, sz);
        entry->checked_submit = cur_submit;
        entry->flushed_modes  = 0u;
    }
    uint64_t a0 = guest_addr & ~63ull;
    if (a0 < GUEST_LO) a0 = GUEST_LO;
    uint64_t a1 = (guest_addr + (uint64_t)sz + 63ull) & ~63ull;
    if (a1 > GUEST_HI) a1 = GUEST_HI;
    uint32_t fsz = (uint32_t)(a1 - a0);
    void *hp = g_ptr(a0);
    if (g_gx2.initialized) {
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), hp, fsz);
    } else {
        DCFlushRange(hp, fsz);
#ifdef __WIIU__
        wiiu_twin_note_dcflush(fsz);
#endif
    }
    entry->flushed_modes |= req_modes;
}

static inline uint8_t flush_mode_bit(GX2InvalidateMode mode) {
    uint8_t bits = 0u;
    if (mode & GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER) bits |= 1u;
    if (mode & GX2_INVALIDATE_MODE_UNIFORM_BLOCK)    bits |= 2u;
    if (mode & GX2_INVALIDATE_MODE_TEXTURE)          bits |= 4u;
    return bits ? bits : 1u;
}

void gx2_flush_guest_buffer(uint64_t guest_addr, uint64_t size, GX2InvalidateMode mode) {
    if (!guest_addr || !size) return;
    uint32_t sz = (size > 0x10000000ull) ? 0x10000000u : (uint32_t)size;
    uint32_t p0, p1;
    if (!guest_page_range(guest_addr, sz, &p0, &p1)) {
        void *hp = g_ptr(guest_addr);
        if (g_gx2.initialized) {
            GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | mode), hp, sz);
        } else {
            DCFlushRange(hp, sz);
#ifdef __WIIU__
            wiiu_twin_note_dcflush(sz);
#endif
        }
        return;
    }

    // Check if the range lies completely in non-coherent memory (static/dynamic BFRES VBOs/IBOs/UBOs).
    bool is_coh = false;
    uint32_t dgen = gx2_guest_dirty_gen_at(guest_addr, sz, &is_coh);
    if (!is_coh && (guest_addr + (uint64_t)sz) <= GUEST_HI) {
        // Zero-per-draw-hash ATTRIBUTE_BUFFER fast path on non-coherent ranges:
        // compare s_page_dirty_gen[p] vs g_gx2_noncoh_attr_clean_gen[p], skip when all match,
        // and coalesce dirty contiguous 64 KiB pages into a single GX2Invalidate run!
        if (mode == GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER) {
            if (__builtin_expect(p0 == p1, 1)) {
                uint32_t dg = __atomic_load_n(&s_page_dirty_gen[p0], __ATOMIC_ACQUIRE);
                if (__builtin_expect(g_gx2_noncoh_attr_clean_gen[p0] == dg && dg != 0u, 1)) {
                    return;
                }
            }
            uint64_t arena_hi = g_guest_arena_size ? (GUEST_LO + (uint64_t)g_guest_arena_size) : GUEST_HI;
            if (arena_hi > GUEST_HI) arena_hi = GUEST_HI;
            uint64_t run_lo = 0ull;
            uint64_t run_hi = 0ull;
            for (uint32_t p = p0; p <= p1; p++) {
                uint32_t dg = __atomic_load_n(&s_page_dirty_gen[p], __ATOMIC_ACQUIRE);
                if (__builtin_expect(g_gx2_noncoh_attr_clean_gen[p] == dg && dg != 0u, 1)) {
                    continue;
                }
                g_gx2_noncoh_attr_clean_gen[p] = dg;
                ppc_atomic_and_u32(&g_guest_dirty_pages[p >> 5], ~(1u << (p & 31u)));
                uint64_t r0 = GUEST_LO + ((uint64_t)p << GUEST_PAGE_SHIFT);
                uint64_t r1 = r0 + GUEST_PAGE_SIZE;
                if (r1 > arena_hi) r1 = arena_hi;
                if (r1 <= r0) continue;
                if (run_hi == 0ull) {
                    run_lo = r0;
                    run_hi = r1;
                } else if (r0 == run_hi) {
                    run_hi = r1;
                } else {
                    void *php    = g_ptr(run_lo);
                    uint32_t rsz = (uint32_t)(run_hi - run_lo);
                    if (g_gx2.initialized) {
                        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER),
                                      php, rsz);
                    } else {
                        DCFlushRange(php, rsz);
#ifdef __WIIU__
                        wiiu_twin_note_dcflush(rsz);
#endif
                    }
                    run_lo = r0;
                    run_hi = r1;
                }
            }
            if (run_hi > run_lo) {
                void *php    = g_ptr(run_lo);
                uint32_t rsz = (uint32_t)(run_hi - run_lo);
                if (g_gx2.initialized) {
                    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER),
                                  php, rsz);
                } else {
                    DCFlushRange(php, rsz);
#ifdef __WIIU__
                    wiiu_twin_note_dcflush(rsz);
#endif
                }
            }
            return;
        }
        uint64_t cur_submit = (g_gx2.frame_count << 32) |
            (uint64_t)__atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
        uint32_t set = (uint32_t)(((guest_addr >> 6) ^ (guest_addr >> 15) ^ (uint64_t)(sz >> 4)) & (NONCOH_FLUSH_SETS - 1u));
        uint32_t base = set * NONCOH_FLUSH_WAYS;
        NoncohFlushEntry *hit = NULL;
        for (uint32_t w = 0; w < NONCOH_FLUSH_WAYS; w++) {
            NoncohFlushEntry *e = &s_noncoh_flush_cache[base + w];
            if (e->addr == guest_addr && e->size == sz) {
                hit = e;
                break;
            }
        }
        const uint8_t *src = (const uint8_t *)g_cptr(guest_addr);
        uint8_t req_modes = flush_mode_bit(mode);
        NoncohFlushEntry *entry = hit;
        if (hit && hit->dirty_gen == dgen) {
            if (hit->checked_submit != cur_submit) {
                uint64_t h = noncoh_buf_content_hash(src, sz);
                if (h != hit->content_hash) {
                    hit->content_hash = h;
                    hit->flushed_modes = 0u;
                }
                hit->checked_submit = cur_submit;
            }
            // A CPU writeback for one GPU cache domain does not invalidate the
            // others. Keep validating content once per submit, but flush every
            // newly requested domain even when that content is unchanged.
            if ((hit->flushed_modes & req_modes) == req_modes) return;
        } else {
            uint32_t pick = base + (s_noncoh_flush_rr[set]++ & (NONCOH_FLUSH_WAYS - 1u));
            for (uint32_t w = 0; w < NONCOH_FLUSH_WAYS; w++) {
                if (s_noncoh_flush_cache[base + w].addr == 0ull) { pick = base + w; break; }
            }
            entry = hit ? hit : &s_noncoh_flush_cache[pick];
            entry->addr           = guest_addr;
            entry->size           = sz;
            entry->dirty_gen      = dgen;
            entry->content_hash   = noncoh_buf_content_hash(src, sz);
            entry->checked_submit = cur_submit;
            entry->flushed_modes  = 0u;
        }
        // Flush exact 64B-aligned [guest_addr, guest_addr+sz) ONLY for the requested cache mode
        // (stops VBO/IBO flushes from nuking Latte's Texture Cache + Uniform Block cache!).
        uint64_t a0 = guest_addr & ~63ull;
        if (a0 < GUEST_LO) a0 = GUEST_LO;
        uint64_t a1 = (guest_addr + (uint64_t)sz + 63ull) & ~63ull;
        if (a1 > GUEST_HI) a1 = GUEST_HI;
        uint32_t fsz = (uint32_t)(a1 - a0);
        void *hp = g_ptr(a0);
        if (g_gx2.initialized) {
            GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | mode), hp, fsz);
        } else {
            DCFlushRange(hp, fsz);
#ifdef __WIIU__
            wiiu_twin_note_dcflush(fsz);
#endif
        }
        entry->flushed_modes |= req_modes;
        return;
    }

    // Coherent ATTRIBUTE_BUFFER pages: flush full 64 KiB pages (coalesced into contiguous runs)
    // AT MOST ONCE per submit! Eliminates per-draw 4 KiB sub-page GX2Invalidate churn on VBO/IBO rings.
    if (mode == GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER) {
        uint32_t cur_gen  = __atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
        uint64_t arena_hi = g_guest_arena_size ? (GUEST_LO + (uint64_t)g_guest_arena_size) : GUEST_HI;
        if (arena_hi > GUEST_HI) arena_hi = GUEST_HI;
        uint64_t run_lo   = 0ull;
        uint64_t run_hi   = 0ull;
        for (uint32_t p = p0; p <= p1; p++) {
            uint32_t pg_gen = __atomic_load_n(&s_sub_page_flushed_gen[p], __ATOMIC_ACQUIRE);
            if (pg_gen == cur_gen && s_sub_page_flushed_mask[p][0] == 0xFFFFu) continue;
            uint16_t m1 = (pg_gen == cur_gen) ? s_sub_page_flushed_mask[p][1] : 0u;
            uint16_t m2 = (pg_gen == cur_gen) ? s_sub_page_flushed_mask[p][2] : 0u;
            s_sub_page_flushed_mask[p][0] = 0xFFFFu;
            s_sub_page_flushed_mask[p][1] = m1;
            s_sub_page_flushed_mask[p][2] = m2;
            __atomic_store_n(&s_sub_page_flushed_gen[p], cur_gen, __ATOMIC_RELEASE);
            ppc_atomic_and_u32(&g_guest_dirty_pages[p >> 5], ~(1u << (p & 31u)));

            uint64_t r0 = GUEST_LO + ((uint64_t)p << GUEST_PAGE_SHIFT);
            uint64_t r1 = r0 + GUEST_PAGE_SIZE;
            if (r1 > arena_hi) r1 = arena_hi;
            if (r1 <= r0) continue;

            if (run_hi == 0ull) {
                run_lo = r0;
                run_hi = r1;
            } else if (r0 == run_hi) {
                run_hi = r1;
            } else {
                void *php    = g_ptr(run_lo);
                uint32_t rsz = (uint32_t)(run_hi - run_lo);
                if (g_gx2.initialized) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, php, rsz);
                } else {
                    DCFlushRange(php, rsz);
#ifdef __WIIU__
                    wiiu_twin_note_dcflush(rsz);
#endif
                }
                run_lo = r0;
                run_hi = r1;
            }
        }
        if (run_hi > run_lo) {
            void *php    = g_ptr(run_lo);
            uint32_t rsz = (uint32_t)(run_hi - run_lo);
            if (g_gx2.initialized) {
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, php, rsz);
            } else {
                DCFlushRange(php, rsz);
#ifdef __WIIU__
                wiiu_twin_note_dcflush(rsz);
#endif
            }
        }
        return;
    }

    // Coherent non-attribute pages: flush ONLY touched 4 KiB sub-pages (coalesced into contiguous 4 KiB runs)
    // AT MOST ONCE per submit per requested mode!
    uint32_t cur_gen  = __atomic_load_n(&s_sub_flush_gen, __ATOMIC_ACQUIRE);
    uint8_t  req_bits = flush_mode_bit(mode);
    uint64_t run_lo   = 0ull;
    uint64_t run_hi   = 0ull;
    for (uint32_t p = p0; p <= p1; p++) {
        uint16_t want = guest_page_submask_for_range(p, guest_addr, sz);
        if (!want) continue;
        uint32_t pg_gen = __atomic_load_n(&s_sub_page_flushed_gen[p], __ATOMIC_ACQUIRE);
        uint16_t m0 = (pg_gen == cur_gen) ? s_sub_page_flushed_mask[p][0] : 0u;
        uint16_t m1 = (pg_gen == cur_gen) ? s_sub_page_flushed_mask[p][1] : 0u;
        uint16_t m2 = (pg_gen == cur_gen) ? s_sub_page_flushed_mask[p][2] : 0u;
        uint16_t done = 0xFFFFu;
        if (req_bits & 1u) done &= m0;
        if (req_bits & 2u) done &= m1;
        if (req_bits & 4u) done &= m2;
        uint16_t need = (uint16_t)(want & ~done);
        if (!need) continue;

        if (req_bits & 1u) m0 = (uint16_t)(m0 | need);
        if (req_bits & 2u) m1 = (uint16_t)(m1 | need);
        if (req_bits & 4u) m2 = (uint16_t)(m2 | need);
        s_sub_page_flushed_mask[p][0] = m0;
        s_sub_page_flushed_mask[p][1] = m1;
        s_sub_page_flushed_mask[p][2] = m2;
        __atomic_store_n(&s_sub_page_flushed_gen[p], cur_gen, __ATOMIC_RELEASE);
        ppc_atomic_and_u32(&g_guest_dirty_pages[p >> 5], ~(1u << (p & 31u)));

        uint64_t p_ga = GUEST_LO + ((uint64_t)p << GUEST_PAGE_SHIFT);
        uint32_t rem  = (uint32_t)need;
        while (rem) {
            uint32_t s0      = (uint32_t)__builtin_ctz(rem);
            uint32_t shifted = rem >> s0;
            uint32_t run_len = (uint32_t)__builtin_ctz(~shifted);
            uint32_t s1      = s0 + run_len;
            rem &= ~(((1u << run_len) - 1u) << s0);

            uint64_t r0 = p_ga + ((uint64_t)s0 << GUEST_SUBPAGE_SHIFT);
            uint64_t r1 = p_ga + ((uint64_t)s1 << GUEST_SUBPAGE_SHIFT);
            if (r1 > GUEST_HI) r1 = GUEST_HI;
            if (r1 <= r0) continue;

            if (run_hi == 0ull) {
                run_lo = r0;
                run_hi = r1;
            } else if (r0 == run_hi) {
                run_hi = r1;
            } else {
                void *php    = g_ptr(run_lo);
                uint32_t rsz = (uint32_t)(run_hi - run_lo);
                if (g_gx2.initialized) {
                    GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | mode), php, rsz);
                } else {
                    DCFlushRange(php, rsz);
#ifdef __WIIU__
                    wiiu_twin_note_dcflush(rsz);
#endif
                }
                run_lo = r0;
                run_hi = r1;
            }
        }
    }
    if (run_hi > run_lo) {
        void *php    = g_ptr(run_lo);
        uint32_t rsz = (uint32_t)(run_hi - run_lo);
        if (g_gx2.initialized) {
            GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | mode), php, rsz);
        } else {
            DCFlushRange(php, rsz);
#ifdef __WIIU__
            wiiu_twin_note_dcflush(rsz);
#endif
        }
    }
}

// ================================================================== Samplers
static GX2TexClampMode gx2_clamp_from_nvn(uint32_t wrap) {
    switch (wrap) {
    case 0: case 7: return GX2_TEX_CLAMP_MODE_CLAMP;
    case 1:         return GX2_TEX_CLAMP_MODE_WRAP;
    case 2: case 3: return GX2_TEX_CLAMP_MODE_MIRROR_ONCE;
    case 4:         return GX2_TEX_CLAMP_MODE_MIRROR_ONCE_BORDER;
    case 5:         return GX2_TEX_CLAMP_MODE_CLAMP_BORDER;
    case 6:         return GX2_TEX_CLAMP_MODE_MIRROR;
    default:        return GX2_TEX_CLAMP_MODE_WRAP;
    }
}

static GX2CompareFunction gx2_compare_from_nvn(uint32_t f) {
    switch (f) {
    case 1:  return GX2_COMPARE_FUNC_NEVER;
    case 2:  return GX2_COMPARE_FUNC_LESS;
    case 3:  return GX2_COMPARE_FUNC_EQUAL;
    case 4:  return GX2_COMPARE_FUNC_LEQUAL;
    case 5:  return GX2_COMPARE_FUNC_GREATER;
    case 6:  return GX2_COMPARE_FUNC_NOT_EQUAL;
    case 7:  return GX2_COMPARE_FUNC_GEQUAL;
    default: return GX2_COMPARE_FUNC_ALWAYS;
    }
}

typedef struct Gx2SamplerBackend {
    GX2Sampler normal;
    GX2Sampler low_aniso; // 2x aniso variant used when snap_draws >= 250 or DRS <= step 4 (<= 87.5%)
    GX2Sampler point;
    bool       has_point;
    bool       has_low_aniso;
} Gx2SamplerBackend;

static void init_gx2_sampler_from_nvn(GX2Sampler *s, const NvnSamplerDesc *d, bool force_point, bool cap_aniso_2x) {
    GX2TexXYFilterMode mag = force_point ? GX2_TEX_XY_FILTER_MODE_POINT
                           : ((d->mag_filter == 1u) ? GX2_TEX_XY_FILTER_MODE_LINEAR : GX2_TEX_XY_FILTER_MODE_POINT);
    GX2TexXYFilterMode min = force_point ? GX2_TEX_XY_FILTER_MODE_POINT
                           : ((d->min_filter == 1u || d->min_filter == 3u || d->min_filter == 5u)
                              ? GX2_TEX_XY_FILTER_MODE_LINEAR : GX2_TEX_XY_FILTER_MODE_POINT);
    GX2TexMipFilterMode mip;
    if (force_point) {
        mip = GX2_TEX_MIP_FILTER_MODE_POINT;
    } else {
        mip = (d->min_filter == 4u || d->min_filter == 5u) ? GX2_TEX_MIP_FILTER_MODE_LINEAR
            : (d->min_filter == 2u || d->min_filter == 3u) ? GX2_TEX_MIP_FILTER_MODE_POINT
            : GX2_TEX_MIP_FILTER_MODE_NONE;
    }
    // Cap anisotropic filtering at 4x on Latte (drops to 2x automatically when DRS <= step 2)
    GX2TexAnisoRatio aniso = GX2_TEX_ANISO_RATIO_NONE;
    if (!force_point) {
        if      (d->max_aniso >= 4.0f) aniso = cap_aniso_2x ? GX2_TEX_ANISO_RATIO_2_TO_1 : GX2_TEX_ANISO_RATIO_4_TO_1;
        else if (d->max_aniso >= 2.0f) aniso = GX2_TEX_ANISO_RATIO_2_TO_1;
    }

    GX2InitSampler(s, gx2_clamp_from_nvn(d->wrap[0]), mag);
    GX2InitSamplerClamping(s, gx2_clamp_from_nvn(d->wrap[0]),
                           gx2_clamp_from_nvn(d->wrap[1]),
                           gx2_clamp_from_nvn(d->wrap[2]));
    GX2InitSamplerXYFilter(s, mag, min, aniso);
    // Always POINT Z-filter so TEXTURE_2D_ARRAY never blends across array slices on real R700.
    // (3D textures use dedicated gx2_sampler_get_3d_linear() with Z_FILTER_MODE_LINEAR.)
    GX2InitSamplerZMFilter(s, GX2_TEX_Z_FILTER_MODE_POINT, mip);
    // Clamp LOD range to valid Latte hardware bounds [0, 14] and bias to [-32, 31.98]
    // so negative NVN lod_min (-1000.0f) never wraps unsigned 10-bit MIN_LOD to mipLast (1x1)!
    float lod_min = d->lod_min;
    if (!(lod_min > 0.0f)) lod_min = 0.0f;
    else if (lod_min > 14.0f) lod_min = 14.0f;
    float lod_max = (d->min_filter <= 1u) ? lod_min : d->lod_max;
    if (!(lod_max > lod_min)) lod_max = lod_min;
    else if (lod_max > 14.0f) lod_max = 14.0f;
    float lod_bias = d->lod_bias;
    if (!(lod_bias == lod_bias)) lod_bias = 0.0f;
    else if (lod_bias < -32.0f) lod_bias = -32.0f;
    else if (lod_bias > 31.98f) lod_bias = 31.98f;
    GX2InitSamplerLOD(s, lod_min, lod_max, lod_bias);

    if (d->compare_mode) {
        GX2InitSamplerDepthCompare(s, gx2_compare_from_nvn(d->compare_func));
    }

    if (d->border[0] == 1.0f && d->border[1] == 1.0f && d->border[2] == 1.0f && d->border[3] == 1.0f) {
        GX2InitSamplerBorderType(s, GX2_TEX_BORDER_TYPE_WHITE);
    } else if (d->border[3] == 1.0f && d->border[0] == 0.0f && d->border[1] == 0.0f && d->border[2] == 0.0f) {
        GX2InitSamplerBorderType(s, GX2_TEX_BORDER_TYPE_BLACK);
    } else {
        GX2InitSamplerBorderType(s, GX2_TEX_BORDER_TYPE_TRANSPARENT_BLACK);
    }
}

static Gx2SamplerBackend *sampler_backend_get_or_create(NvnSamplerDesc *d) {
    if (!d) return NULL;
    Gx2SamplerBackend *cur = (Gx2SamplerBackend *)__atomic_load_n(&d->backend, __ATOMIC_ACQUIRE);
    if (cur) return cur;

    // Slow path (once per sampler slot): snapshot descriptor under even/odd seqlock
    // and publish under nvn_pool_lock() so concurrent nvnSamplerPoolRegisterSampler* can never race.
    NvnSamplerDesc snap;
    uint32_t g0 = 0u;
    bool snap_ok = false;
    for (int tries = 0; tries < 64; tries++) {
        g0 = __atomic_load_n(&d->gen, __ATOMIC_ACQUIRE);
        if (g0 & 1u) continue;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        memcpy(&snap, d, offsetof(NvnSamplerDesc, backend));
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (__atomic_load_n(&d->gen, __ATOMIC_ACQUIRE) == g0) {
            snap_ok = true;
            break;
        }
    }
    if (!snap_ok) return NULL;

    Gx2SamplerBackend *sb = (Gx2SamplerBackend *)wiiu_mem2_alloc(sizeof *sb, 16u);
    if (!sb) return NULL;
    memset(sb, 0, sizeof *sb);
    init_gx2_sampler_from_nvn(&sb->normal, &snap, false, false);
    if (snap.max_aniso >= 4.0f) {
        init_gx2_sampler_from_nvn(&sb->low_aniso, &snap, false, true);
        sb->has_low_aniso = true;
    }
    init_gx2_sampler_from_nvn(&sb->point,  &snap, true, false);
    sb->has_point = true;

    nvn_pool_lock();
    if (d->backend != NULL || d->gen != g0) {
        Gx2SamplerBackend *existing = (Gx2SamplerBackend *)d->backend;
        nvn_pool_unlock();
        wiiu_mem2_free(sb);
        return existing;
    }
    __atomic_store_n(&d->backend, sb, __ATOMIC_RELEASE);
    nvn_pool_unlock();
    return sb;
}

void gx2_destroy_sampler_backend_on_owner(void *arg) {
    Gx2SamplerBackend *sb = (Gx2SamplerBackend *)arg;
    if (!sb) return;
    gx2_replay_forget_sampler(&sb->normal);
    if (sb->has_low_aniso) gx2_replay_forget_sampler(&sb->low_aniso);
    gx2_replay_forget_sampler(&sb->point);
    OSTime retire_ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
    gx2_defer_free_mem2(sb, retire_ts);
}

void backend_sampler_destroyed(void *sampler_backend) {
    if (!sampler_backend) return;
    gx2_enqueue_destroy_sampler(sampler_backend);
}

GX2Sampler *gx2_sampler_get_or_create(NvnSamplerDesc *d) {
    Gx2SamplerBackend *sb = sampler_backend_get_or_create(d);
    if (!sb) return gx2_default_sampler(true);
    if (sb->has_low_aniso &&
        (g_gx2.last_frame_draws >= 250u ||
         g_gx2.frame_drs_scale < 0.999f ||
         (g_gx2.last_frame_draws >= 60u && g_gx2.last_gpu_busy_ms > 28.0f))) {
        return &sb->low_aniso;
    }
    return &sb->normal;
}

GX2Sampler *gx2_sampler_get_point(NvnSamplerDesc *d) {
    Gx2SamplerBackend *sb = sampler_backend_get_or_create(d);
    return sb ? &sb->point : gx2_default_sampler(false);
}

GX2Sampler *gx2_default_sampler(bool linear) {
    if (!s_default_samplers_init) gx2_textures_init();
    return &s_default_samplers[linear ? 1 : 0];
}

GX2Sampler *gx2_sampler_get_3d_linear(void) {
    if (!s_default_samplers_init) gx2_textures_init();
    return &s_sampler_3d_linear;
}
