// Canonical NVN Logical Frame Graph (AFG1) & Zero-Screenshot Diff Oracle (host-only).
// Pointer-free per-frame pass topology, shader histograms, sampled texture digests,
// UBO content/NaN/Inf/zero digests, and W=8 Period-2 (A-B-A-B) temporal flicker detection.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "nvn.h"

#define AFG_FILE_MAGIC        0x31474641u  // "AFG1" little-endian
#define AFG_FRAME_MAGIC       0x4D524641u  // "AFRM" little-endian
#define AFG_VERSION           1u
#define AFG_FLICKER_WINDOW    8u

#define AFG_FLICKER_TOPO      (1u << 0)    // topology_hash A-B-A-B Period-2
#define AFG_FLICKER_TEX       (1u << 1)    // tex_frame_hash A-B-A-B Period-2
#define AFG_FLICKER_UBO       (1u << 2)    // semantic_hash (UBO) A-B-A-B Period-2 (info)

#define AFG_CLEAR_DEPTH_BIT   (1u << 8)
#define AFG_CLEAR_STENCIL_BIT (1u << 9)

// Binary file header (32 bytes, little-endian)
typedef struct AfgFileHdr {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t header_size;
    uint32_t reserved[4];
} AfgFileHdr;
_Static_assert(sizeof(AfgFileHdr) == 32u, "AfgFileHdr must be 32 bytes");

// Per-attachment canonical RT descriptor (16 bytes, pointer-free)
typedef struct AfgRtAttach {
    uint16_t rt_logical_id; // 1-based canonical per-frame ordinal (0 = unbound)
    uint16_t width;
    uint16_t height;
    uint16_t slices;
    uint32_t nvn_fmt;
    uint8_t  mip;
    uint8_t  min_layer;
    uint16_t pad;
} AfgRtAttach;
_Static_assert(sizeof(AfgRtAttach) == 16u, "AfgRtAttach must be 16 bytes");

// Per-pass canonical record header (216 bytes, followed by shader_bucket_count * AfgShaderBucket)
typedef struct AfgPassRec {
    uint64_t    pass_rt_hash;
    uint64_t    shader_hist_hash;
    uint64_t    tex_digest;
    uint64_t    ubo_digest;
    uint64_t    total_verts;
    uint32_t    draw_count;
    uint32_t    clear_mask;
    uint32_t    barrier_count;
    uint32_t    dead_slot_draws;
    uint32_t    nan_ubo_draws;
    uint32_t    inf_ubo_draws;
    uint32_t    zero_ubo_draws;
    uint16_t    shader_bucket_count;
    uint8_t     rt_count;
    uint8_t     has_depth;
    AfgRtAttach color[8];
    AfgRtAttach depth;
} AfgPassRec;
_Static_assert(sizeof(AfgPassRec) == 216u, "AfgPassRec must be 216 bytes");

// Per-shader bucket inside a pass (32 bytes, sorted by (vs_hash, fs_hash))
typedef struct AfgShaderBucket {
    uint64_t vs_hash;
    uint64_t fs_hash;
    uint64_t verts;
    uint32_t draws;
    uint32_t prim_mask;
} AfgShaderBucket;
_Static_assert(sizeof(AfgShaderBucket) == 32u, "AfgShaderBucket must be 32 bytes");

// Per-frame canonical header (80 bytes, followed by pass_count * (AfgPassRec + buckets))
typedef struct AfgFrameHdr {
    uint32_t rec_magic;
    uint32_t rec_bytes;
    uint32_t frame_index;
    uint32_t pass_count;
    uint32_t total_draws;
    uint32_t dead_slot_draws;
    uint32_t nan_ubo_draws;
    uint32_t inf_ubo_draws;
    uint32_t zero_ubo_draws;
    uint32_t flicker_events;
    uint8_t  flicker_flags;
    uint8_t  flicker_p2_len;
    uint16_t present_rt_id;
    uint32_t present_fmt;
    uint16_t present_width;
    uint16_t present_height;
    uint32_t reserved;
    uint64_t topology_hash;
    uint64_t semantic_hash;
    uint64_t tex_frame_hash;
} AfgFrameHdr;
_Static_assert(sizeof(AfgFrameHdr) == 80u, "AfgFrameHdr must be 80 bytes");

extern uint32_t g_nvn_fg_active;

static inline bool nvn_frame_graph_active(void) {
    return __builtin_expect(g_nvn_fg_active != 0u, 0);
}

void nvn_frame_graph_init(void);
void nvn_frame_graph_exec_batch(const uint64_t *handles, int count);
void nvn_frame_graph_present(const NvnTexture *tex);
void nvn_frame_graph_shutdown(void);
void nvn_frame_graph_forget_tex(const NvnTexture *tex);
void nvn_frame_graph_forget_tex_pool(const NvnDescPool *pool);
