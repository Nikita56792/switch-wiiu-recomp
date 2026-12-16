// Binary layout of wiiu_shaders.pak generated offline by tools/shaders/maxwell_to_latte.py
// and loaded at runtime by runtime/nvn/gx2_shaders.c.
//
// ALL multi-byte integers in this pack are stored in BIG-ENDIAN (PowerPC / Wii U Espresso native)
// order, matching the embedded GFD (.gsh) payloads.
#pragma once
#include <stdint.h>

#define SHADER_PAK_MAGIC     0x5753504Bu  /* 'WSPK' */
#define SHADER_PAK_VERSION   1u
#define SHADER_PAK_MAX_CBUFS 18u
#define SHADER_PAK_MAX_TEX   16u
#define SHADER_PAK_BIND_NONE 0xFFu
// Bit 7 in vs_cbuf_map/fs_cbuf_map/vs_gmem_bind indicates the buffer is bound as a
// GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32 2D texture (256x16 for cbufs, 256x256 for GMem)
// at texture slot (val & 0x7Fu) instead of a UBO, avoiding R700 VFETCH RID:128..159 hangs.
#define SHADER_PAK_BIND_TEX_FLAG 0x80u

// Entry flags
#define SHADER_PAK_FLAG_FLIP_Y          (1u << 0)
#define SHADER_PAK_FLAG_DEPTH_MINUS_ONE (1u << 1)
#define SHADER_PAK_FLAG_FLIP_X          (1u << 2)
#define SHADER_PAK_FLAG_HAS_RSCALE      (1u << 3)
#define SHADER_PAK_FLAG_HAS_GMEM        (1u << 4)
#define SHADER_PAK_FLAG_USES_DISCARD    (1u << 5)
#define SHADER_PAK_FLAG_WRITES_DEPTH    (1u << 6)
#define SHADER_PAK_FLAG_R600_PATCHED    (1u << 7)

// Fixed 32-byte file header at offset 0 (big-endian)
typedef struct ShaderPakHeader {
    uint32_t magic;         // SHADER_PAK_MAGIC ('WSPK')
    uint32_t version;       // SHADER_PAK_VERSION (1)
    uint32_t entry_count;   // Number of ShaderPakEntry records immediately following header
    uint32_t entry_size;    // sizeof(ShaderPakEntry) == 160
    uint32_t data_offset;   // Byte offset of 64-byte aligned GFD (.gsh) payload region
    uint32_t total_size;    // Total file size in bytes
    uint32_t reserved[2];   // Zero
} ShaderPakHeader;

// Fixed 160-byte reflection + GFD directory entry (big-endian), sorted by (vs_hash, fs_hash, key_flags).
typedef struct ShaderPakEntry {
    uint64_t vs_hash;       // FNV-1a 64-bit hash of NVN vertex shader blob (matches shader_code_hash)
    uint64_t fs_hash;       // FNV-1a 64-bit hash of NVN fragment shader blob (matches shader_code_hash)
    uint32_t gsh_offset;    // File byte offset to 64-byte aligned patched GFD (.gsh) blob
    uint32_t gsh_size;      // Byte length of GFD (.gsh) blob
    uint32_t key_flags;     // SHADER_PAK_FLAG_* (flip_y, depth_minus_one, flip_x, features)
    uint32_t vs_attr_mask;  // Bitmask of active vertex shader input locations (0..31)
    uint32_t vs_cbuf_mask;  // Bitmask of hardware Maxwell VS cbuf slots (0..17)
    uint32_t fs_cbuf_mask;  // Bitmask of hardware Maxwell FS cbuf slots (0..17)
    uint32_t fs_omap_target;// Fragment render target component write mask (4 bits per RT 0..7)
    uint8_t  vs_tex_count;  // Number of active VS samplers
    uint8_t  fs_tex_count;  // Number of active FS samplers
    uint8_t  vs_gmem_bind;  // Sequential GX2 UBO binding for VS GMem (0xFF if none)
    uint8_t  fs_rscale_bind;// Sequential GX2 UBO binding for FS RScale (0xFF if none)
    uint8_t  vs_gprs;       // Audited R700 VS GPR count
    uint8_t  vs_stack;      // Audited R700 VS CF stack depth
    uint8_t  ps_gprs;       // Audited R700 PS GPR count
    uint8_t  ps_stack;      // Audited R700 PS CF stack depth
    uint32_t vs_ssbo_read;  // Bitmask of Maxwell VS SSBO slots read
    // Maps Maxwell hardware cbuf slot k (0..17) -> sequential GX2 UBO binding (0..13, or 0xFF unused)
    uint8_t  vs_cbuf_map[SHADER_PAK_MAX_CBUFS];
    uint8_t  fs_cbuf_map[SHADER_PAK_MAX_CBUFS];
    // Maps Maxwell ShaderInfo.tex[i] (0..15) -> sequential GX2 sampler binding (0..15, or 0xFF unused)
    uint8_t  vs_tex_map[SHADER_PAK_MAX_TEX];
    uint8_t  fs_tex_map[SHADER_PAK_MAX_TEX];
    // Byte-packed VS RScale + VS NVN texture slot metadata (replaces 4-byte reserved pad,
    // 0-initialized = backward-compatible legacy identity / no VS RScale; max_vtex == 3 in ACNH):
    //   vs_rscale_bind_plus1: 0 = NONE (SHADER_PAK_BIND_NONE), 1..14 = GX2 VS UBO binding (val - 1)
    //   vs_tex_slot_plus1[i]: 0 = identity (slot i), 1..32 = NVN VS texture slot ((hoff - 0x20) >> 3) + 1
    uint8_t  vs_rscale_bind_plus1;
    uint8_t  vs_tex_slot_plus1[3];
    // Byte offsets of texture handles in NVN texture cbuf (FS slots 0..15)
    uint16_t fs_tex_handle_off[SHADER_PAK_MAX_TEX];
} ShaderPakEntry;

static inline uint8_t shader_pak_vs_rscale_bind(const ShaderPakEntry *e) {
    return (e && e->vs_rscale_bind_plus1 > 0u)
               ? (uint8_t)(e->vs_rscale_bind_plus1 - 1u)
               : (uint8_t)SHADER_PAK_BIND_NONE;
}

static inline uint32_t shader_pak_vs_tex_slot(const ShaderPakEntry *e, uint32_t i) {
    if (e && i < 3u && e->vs_tex_slot_plus1[i] > 0u) {
        return (uint32_t)(e->vs_tex_slot_plus1[i] - 1u);
    }
    return i;
}

#ifdef __cplusplus
static_assert(sizeof(ShaderPakHeader) == 32, "ShaderPakHeader must be 32 bytes");
static_assert(sizeof(ShaderPakEntry) == 160, "ShaderPakEntry must be 160 bytes");
#else
_Static_assert(sizeof(ShaderPakHeader) == 32, "ShaderPakHeader must be 32 bytes");
_Static_assert(sizeof(ShaderPakEntry) == 160, "ShaderPakEntry must be 160 bytes");
#endif
