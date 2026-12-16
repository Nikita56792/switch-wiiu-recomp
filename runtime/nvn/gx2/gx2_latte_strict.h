// Real-Wii-U Latte (GX2) Hardware Contract Validator (ACNH_LATTE_STRICT — Stage 3).
// Portable C11 with ZERO WUT header dependencies: compiles cleanly with both
// host clang (-std=c11) and Wii U powerpc-eabi-gcc (-std=c11), taking plain
// integers/pointers/structs so it runs identically on macOS host tests, Cemu,
// and retail Wii U Latte hardware.
//
// Enforces 10 Real-Wii-U Latte Hardware Rules (L1-L10):
//   L1  LATTE_ERR_COMPMAP_REGS   SQ_TEX_RESOURCE_WORD4 DST_SEL_X/Y/Z/W matches compMap
//   L2  LATTE_ERR_ENDIAN_SWAP    SQ_TEX_RESOURCE_WORD4 ENDIAN_SWAP matches tex2d/CPU-BE/LE
//   L3  LATTE_ERR_A2M_1X_AA      AlphaToMask forbidden when any bound CB uses AA_MODE1X
//   L4  LATTE_ERR_CTX_CLOBBER    ctx_valid/shader_mode_ubo/half_z/rt_rebound across clear/copy
//   L5  LATTE_ERR_ALIGN          Hardware alignment & size bounds (UBO/VBO/IBO/Shader/Surf/Scanbuf)
//   L6  LATTE_ERR_MEM_BOUNDS     [ptr, ptr+size) strictly inside MEM1/MEM2/FG + is_mem1 accuracy
//   L7  LATTE_ERR_SHADER_LIMITS  VS+PS GPR<=248, stack<=256, r600_patched!=0, FLOAT_R32* point filter
//   L8  LATTE_ERR_PASS_ORDER     No GX2CopySurface/GX2ExpandDepthBuffer mid-pass; no unexpanded HiZ read
//   L9  LATTE_ERR_LIFETIME_TAINT Gx2TexTaint + 2-frame retire TS (premature free/reuse, uninit, RT feedback)
//   L10 LATTE_ERR_CACHE_COH      CohShadowEntry FNV-64 CPU->GPU hash + CB/DB->TEX gpu_inval_seq match
#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Portable GX2-equivalent hardware constants (matching WUT <gx2/enum.h> bit-for-bit)
#define LATTE_AA_MODE1X                         0u
#define LATTE_AA_MODE2X                         1u
#define LATTE_AA_MODE4X                         2u
#define LATTE_AA_MODE8X                         3u

#define LATTE_ENDIAN_SWAP_NONE                  0u
#define LATTE_ENDIAN_SWAP_8_IN_16               1u
#define LATTE_ENDIAN_SWAP_8_IN_32               2u
#define LATTE_ENDIAN_SWAP_DEFAULT               3u

#define LATTE_XY_FILTER_POINT                   0u
#define LATTE_XY_FILTER_LINEAR                  1u
#define LATTE_XY_FILTER_BICUBIC                 2u

#define LATTE_MIP_FILTER_NONE                   0u
#define LATTE_MIP_FILTER_POINT                  1u
#define LATTE_MIP_FILTER_LINEAR                 2u

#define LATTE_INVAL_NONE                        0u
#define LATTE_INVAL_ATTRIBUTE_BUFFER            (1u << 0)
#define LATTE_INVAL_TEXTURE                     (1u << 1)
#define LATTE_INVAL_UNIFORM_BLOCK               (1u << 2)
#define LATTE_INVAL_SHADER                      (1u << 3)
#define LATTE_INVAL_COLOR_BUFFER                (1u << 4)
#define LATTE_INVAL_DEPTH_BUFFER                (1u << 5)
#define LATTE_INVAL_CPU                         (1u << 6)
#define LATTE_INVAL_STREAM_OUT_BUFFER           (1u << 7)
#define LATTE_INVAL_EXPORT_BUFFER               (1u << 8)
#define LATTE_INVAL_CPU_ATTRIBUTE_BUFFER        (LATTE_INVAL_CPU | LATTE_INVAL_ATTRIBUTE_BUFFER)
#define LATTE_INVAL_CPU_TEXTURE                 (LATTE_INVAL_CPU | LATTE_INVAL_TEXTURE)
#define LATTE_INVAL_CPU_SHADER                  (LATTE_INVAL_CPU | LATTE_INVAL_SHADER)

// Key GX2SurfaceFormat values relevant to L1/L2/L7 (exact WUT values)
#define LATTE_FMT_UNORM_R8_G8_B8_A8             0x01Au
#define LATTE_FMT_UNORM_BC4                     0x034u
#define LATTE_FMT_SNORM_BC4                     0x234u
#define LATTE_FMT_UINT_R16_G16_B16_A16          0x11Fu
#define LATTE_FMT_SINT_R16_G16_B16_A16          0x31Fu
#define LATTE_FMT_UINT_R32_G32_B32_A32          0x122u
#define LATTE_FMT_SINT_R32_G32_B32_A32          0x322u
#define LATTE_FMT_FLOAT_R32                     0x80Eu
#define LATTE_FMT_FLOAT_D24_S8                  0x811u
#define LATTE_FMT_FLOAT_R32_G32                 0x81Eu
#define LATTE_FMT_FLOAT_R32_G32_B32_A32         0x823u

// Hardware resource limits & alignments
#define LATTE_MAX_TOTAL_GPRS                    248u
#define LATTE_MAX_TOTAL_STACK                   256u
#define LATTE_UBO_ALIGN                         256u
#define LATTE_UBO_MAX_SIZE                      65536u
#define LATTE_VBO_ALIGN                         64u
#define LATTE_SHADER_ALIGN                      256u
#define LATTE_SURF_MIN_ALIGN                    256u
#define LATTE_SCANBUF_ALIGN                     4096u

// Validator table capacities
#define LATTE_STRICT_MAX_REGIONS                16u
#define LATTE_STRICT_MAX_SURFACES               512u
#define LATTE_STRICT_MAX_COH                    512u
#define LATTE_STRICT_MAX_CB                     8u
#define LATTE_STRICT_MAX_STAGES                 2u
#define LATTE_STRICT_MAX_TEX_UNITS              16u

// ---- Fault codes (L1..L10)
typedef enum LatteStrictError {
    LATTE_ERR_NONE           = 0,
    LATTE_ERR_COMPMAP_REGS   = 1,  // L1
    LATTE_ERR_ENDIAN_SWAP    = 2,  // L2
    LATTE_ERR_A2M_1X_AA      = 3,  // L3
    LATTE_ERR_CTX_CLOBBER    = 4,  // L4
    LATTE_ERR_ALIGN          = 5,  // L5
    LATTE_ERR_MEM_BOUNDS     = 6,  // L6
    LATTE_ERR_SHADER_LIMITS  = 7,  // L7
    LATTE_ERR_PASS_ORDER     = 8,  // L8
    LATTE_ERR_LIFETIME_TAINT = 9,  // L9
    LATTE_ERR_CACHE_COH      = 10, // L10
    LATTE_ERR_COUNT          = 11
} LatteStrictError;

typedef enum LatteStrictMode {
    LATTE_MODE_RECORD_ONLY  = 0,
    LATTE_MODE_STRICT_ABORT = 1
} LatteStrictMode;

typedef enum LatteSurfEndianKind {
    LATTE_SURF_ENDIAN_LE     = 0,
    LATTE_SURF_ENDIAN_CPU_BE = 1,
    LATTE_SURF_ENDIAN_TEX2D  = 2
} LatteSurfEndianKind;

typedef enum LatteAlignKind {
    LATTE_ALIGN_UBO     = 0,
    LATTE_ALIGN_VBO     = 1,
    LATTE_ALIGN_IBO     = 2,
    LATTE_ALIGN_SHADER  = 3,
    LATTE_ALIGN_SURFACE = 4,
    LATTE_ALIGN_SCANBUF = 5
} LatteAlignKind;

typedef enum LatteMemRegionKind {
    LATTE_MEM_NONE = 0,
    LATTE_MEM_MEM1 = 1,
    LATTE_MEM_MEM2 = 2,
    LATTE_MEM_FG   = 3
} LatteMemRegionKind;

typedef enum LatteBufDomain {
    LATTE_BUF_UBO    = 0,
    LATTE_BUF_VBO    = 1,
    LATTE_BUF_IBO    = 2,
    LATTE_BUF_SHADER = 3
} LatteBufDomain;

// L9 surface lifecycle & data-validity taint state
typedef enum Gx2TexTaint {
    SURF_UNINIT       = 0,
    SURF_CPU_WRITTEN  = 1,
    SURF_GPU_CLEARED  = 2,
    SURF_GPU_DRAWN    = 3,
    SURF_GPU_READABLE = 4,
    SURF_FREED        = 5
} Gx2TexTaint;

// ---- Diagnostic & tracking structs
typedef struct LatteStrictFault {
    LatteStrictError code;
    uint32_t         subcode;
    uint64_t         seq;
    uint64_t         detail_a;
    uint64_t         detail_b;
    char             msg[192];
} LatteStrictFault;

typedef void (*LatteStrictFaultFn)(const LatteStrictFault *fault, void *user);
typedef void (*LatteStrictAbortFn)(const LatteStrictFault *fault, void *user);

typedef struct LatteMemRegion {
    bool               used;
    LatteMemRegionKind kind;
    uintptr_t          base;
    uintptr_t          end; // exclusive
} LatteMemRegion;

typedef struct LatteSurfaceEntry {
    bool        used;
    uint32_t    id;
    uintptr_t   image;
    size_t      image_size;
    uintptr_t   mipmaps;
    size_t      mip_size;
    uint32_t    align;
    uint32_t    gx2_fmt;
    uint32_t    aa_mode;
    bool        is_mem1;
    bool        is_depth;
    bool        has_hiz;
    bool        db_needs_expand;
    Gx2TexTaint taint;
    uint64_t    last_gpu_bind_ts;
    uint64_t    gpu_write_seq;
    uint64_t    gpu_inval_seq;
} LatteSurfaceEntry;

// L10 CPU->GPU coherency shadow entry
typedef struct CohShadowEntry {
    bool      used;
    uintptr_t base;
    size_t    size;
    uint32_t  domains;
    uint64_t  fnv64;
    uint64_t  seq;
} CohShadowEntry;

typedef struct LatteShaderDesc {
    const void *vs_code;
    size_t      vs_size;
    const void *ps_code;
    size_t      ps_size;
    uint32_t    vs_gpr;
    uint32_t    vs_stack;
    uint32_t    ps_gpr;
    uint32_t    ps_stack;
    uint32_t    r600_patched;
    const char *tag;
} LatteShaderDesc;

typedef struct LatteTexBindDesc {
    uint32_t            surf_id;     // 0 for stateless regs/filter-only check
    uint32_t            stage;       // 0 = VS, 1 = PS
    uint32_t            unit;        // 0..15
    uint32_t            regs2;       // GX2Texture.regs[2] (SQ_TEX_RESOURCE_WORD4)
    uint32_t            comp_map;    // GX2Texture.compMap
    uint32_t            gx2_fmt;     // GX2SurfaceFormat
    LatteSurfEndianKind endian_kind; // LE / CPU_BE / TEX2D
    uint32_t            mag_filter;  // LATTE_XY_FILTER_*
    uint32_t            min_filter;  // LATTE_XY_FILTER_*
    uint32_t            mip_filter;  // LATTE_MIP_FILTER_*
    bool                check_regs;  // when true, runs L1 & L2 on regs2
    const char         *tag;
} LatteTexBindDesc;

typedef struct LatteStrictValidator {
    // Configuration
    bool               is_real_wiiu;
    LatteStrictMode    mode;
    LatteStrictFaultFn on_fault;
    void              *on_fault_user;
    LatteStrictAbortFn abort_hook;
    void              *abort_hook_user;

    // Fault telemetry
    uint32_t           fault_counts[LATTE_ERR_COUNT];
    uint32_t           total_faults;
    uint64_t           fault_seq;
    LatteStrictFault   last_fault;

    // L3: AlphaToMask state
    bool               alpha_to_mask_enabled;

    // L4: Context clobber & shader mode state
    bool               ctx_valid;
    bool               shader_mode_ubo;
    bool               half_z;
    bool               rt_rebound;
    uint32_t           mode_vs_gpr;
    uint32_t           mode_vs_stack;
    uint32_t           mode_ps_gpr;
    uint32_t           mode_ps_stack;

    // L7: Currently bound shader
    bool               shader_bound;
    LatteShaderDesc    cur_shader;

    // L8: Render pass state & active targets
    bool               in_render_pass;
    uint32_t           cb_surf_id[LATTE_STRICT_MAX_CB]; // 0 = unbound
    uint32_t           cb_aa_mode[LATTE_STRICT_MAX_CB];
    uint32_t           db_surf_id;                      // 0 = unbound
    uint32_t           bound_tex_surf_id[LATTE_STRICT_MAX_STAGES][LATTE_STRICT_MAX_TEX_UNITS];

    // L9: Virtual 2-frame GPU retire timeline
    uint64_t           current_submit_ts;
    uint64_t           retired_ts;

    // L6: Registered memory regions (MEM1/MEM2/FG)
    uint32_t           region_count;
    LatteMemRegion     regions[LATTE_STRICT_MAX_REGIONS];

    // L8/L9/L10: Tracked surfaces
    LatteSurfaceEntry  surfaces[LATTE_STRICT_MAX_SURFACES];

    // L10: CPU->GPU coherency shadow table
    uint64_t           coh_seq;
    CohShadowEntry     coh[LATTE_STRICT_MAX_COH];
} LatteStrictValidator;

// ---- Pure inline hardware helpers
static inline uint32_t latte_expected_dst_sel(uint32_t comp_map) {
    return (((comp_map >> 24) & 7u) << 0)
         | (((comp_map >> 16) & 7u) << 3)
         | (((comp_map >>  8) & 7u) << 6)
         | (((comp_map >>  0) & 7u) << 9);
}

static inline uint32_t latte_expected_endian_swap(uint32_t gx2_fmt,
                                                  LatteSurfEndianKind kind,
                                                  bool is_real_wiiu) {
    if (kind == LATTE_SURF_ENDIAN_LE) {
        return LATTE_ENDIAN_SWAP_NONE;
    }
    if (kind == LATTE_SURF_ENDIAN_TEX2D && is_real_wiiu) {
        return LATTE_ENDIAN_SWAP_NONE;
    }
    // CPU_BE (or Cemu tex2d): matches gx2_init_texture_regs_cpu_be() in gx2_backend.h
    switch (gx2_fmt) {
    case LATTE_FMT_UINT_R32_G32_B32_A32:
    case LATTE_FMT_SINT_R32_G32_B32_A32:
        return LATTE_ENDIAN_SWAP_8_IN_32;
    case LATTE_FMT_UINT_R16_G16_B16_A16:
    case LATTE_FMT_SINT_R16_G16_B16_A16:
        return LATTE_ENDIAN_SWAP_8_IN_16;
    default:
        return LATTE_ENDIAN_SWAP_NONE;
    }
}

static inline bool latte_fmt_is_float_r32(uint32_t gx2_fmt) {
    return gx2_fmt == LATTE_FMT_FLOAT_R32
        || gx2_fmt == LATTE_FMT_FLOAT_R32_G32
        || gx2_fmt == LATTE_FMT_FLOAT_R32_G32_B32_A32
        || gx2_fmt == LATTE_FMT_FLOAT_D24_S8;
}

// ---- Lifecycle, configuration, and diagnostics
void     latte_strict_init(LatteStrictValidator *v, bool is_real_wiiu, LatteStrictMode mode);
void     latte_strict_reset_faults(LatteStrictValidator *v);
void     latte_strict_set_mode(LatteStrictValidator *v, LatteStrictMode mode);
void     latte_strict_set_fault_callback(LatteStrictValidator *v, LatteStrictFaultFn fn, void *user);
void     latte_strict_set_abort_hook(LatteStrictValidator *v, LatteStrictAbortFn fn, void *user);
const char *latte_strict_err_name(LatteStrictError err);
uint32_t latte_strict_fault_count(const LatteStrictValidator *v, LatteStrictError err);
uint32_t latte_strict_total_faults(const LatteStrictValidator *v);
const LatteStrictFault *latte_strict_last_fault(const LatteStrictValidator *v);
uint64_t latte_strict_fnv64(const void *ptr, size_t size);

// ---- L1 & L2: Texture register contracts
bool latte_strict_check_compmap(LatteStrictValidator *v,
                                uint32_t regs2,
                                uint32_t comp_map,
                                const char *tag);

bool latte_strict_check_endian_swap(LatteStrictValidator *v,
                                    uint32_t regs2,
                                    uint32_t gx2_fmt,
                                    LatteSurfEndianKind kind,
                                    const char *tag);

// ---- L3: AlphaToMask vs 1x AA CB
void latte_strict_on_set_alpha_to_mask(LatteStrictValidator *v, bool enabled);
bool latte_strict_check_a2m(LatteStrictValidator *v, const char *tag);

// ---- L4: Context clobber & restore tracking
void latte_strict_on_clear_or_copy(LatteStrictValidator *v, const char *op_name);
void latte_strict_on_restore_ctx(LatteStrictValidator *v);
void latte_strict_on_set_context_state(LatteStrictValidator *v, bool valid);
bool latte_strict_on_set_shader_mode(LatteStrictValidator *v,
                                     bool is_uniform_block,
                                     uint32_t vs_gpr,
                                     uint32_t vs_stack,
                                     uint32_t ps_gpr,
                                     uint32_t ps_stack,
                                     const char *tag);
void latte_strict_on_set_half_z(LatteStrictValidator *v, bool half_z);

// ---- L5 & L6: Alignment and MEM1/MEM2/FG bounds
bool latte_strict_register_mem_region(LatteStrictValidator *v,
                                      LatteMemRegionKind kind,
                                      const void *base,
                                      size_t size);
void latte_strict_clear_mem_regions(LatteStrictValidator *v);

bool latte_strict_check_align(LatteStrictValidator *v,
                              LatteAlignKind kind,
                              const void *ptr,
                              uint64_t size,
                              uint32_t extra,
                              const char *tag);

bool latte_strict_check_mem_bounds(LatteStrictValidator *v,
                                   const void *ptr,
                                   size_t size,
                                   bool expect_mem1,
                                   bool check_mem1_flag,
                                   const char *tag);

bool latte_strict_check_scanbuffer(LatteStrictValidator *v,
                                   const void *ptr,
                                   size_t size,
                                   const char *tag);

// ---- L7: Shader limits & FLOAT_R32* point filter
bool latte_strict_on_bind_shader(LatteStrictValidator *v, const LatteShaderDesc *desc);
bool latte_strict_check_tex_filter(LatteStrictValidator *v,
                                   uint32_t gx2_fmt,
                                   uint32_t mag_filter,
                                   uint32_t min_filter,
                                   uint32_t mip_filter,
                                   const char *tag);

// ---- L8/L9/L10: Surfaces, passes, invalidations, binds, draws, and timestamps
bool latte_strict_register_surface(LatteStrictValidator *v,
                                   uint32_t surf_id,
                                   const void *image,
                                   size_t image_size,
                                   uint32_t surf_align,
                                   uint32_t gx2_fmt,
                                   uint32_t aa_mode,
                                   bool is_mem1,
                                   bool is_depth,
                                   bool has_hiz,
                                   const char *tag);

bool latte_strict_set_surface_mipmaps(LatteStrictValidator *v,
                                      uint32_t surf_id,
                                      const void *mipmaps,
                                      size_t mip_size,
                                      uint32_t mip_align,
                                      bool mip_mem1,
                                      const char *tag);

bool latte_strict_on_cpu_write_surface(LatteStrictValidator *v, uint32_t surf_id);
bool latte_strict_on_free_surface(LatteStrictValidator *v, uint32_t surf_id, const char *tag);
bool latte_strict_on_reuse_surface(LatteStrictValidator *v, uint32_t surf_id, const char *tag);
Gx2TexTaint latte_strict_get_surface_taint(const LatteStrictValidator *v, uint32_t surf_id);

void latte_strict_on_begin_pass(LatteStrictValidator *v);
void latte_strict_on_end_pass(LatteStrictValidator *v);
bool latte_strict_on_set_color_buffer(LatteStrictValidator *v,
                                      uint32_t slot,
                                      uint32_t surf_id,
                                      const char *tag);
bool latte_strict_on_set_depth_buffer(LatteStrictValidator *v,
                                      uint32_t surf_id,
                                      const char *tag);
void latte_strict_on_clear_targets(LatteStrictValidator *v);

bool latte_strict_on_clear_color(LatteStrictValidator *v, uint32_t surf_id, const char *tag);
bool latte_strict_on_clear_depth(LatteStrictValidator *v, uint32_t surf_id, const char *tag);
bool latte_strict_on_copy_surface(LatteStrictValidator *v,
                                  uint32_t src_surf_id,
                                  uint32_t dst_surf_id,
                                  const char *tag);
bool latte_strict_on_expand_depth(LatteStrictValidator *v,
                                  uint32_t depth_surf_id,
                                  const char *tag);

void latte_strict_on_gx2_invalidate(LatteStrictValidator *v,
                                    uint32_t mode,
                                    const void *ptr,
                                    size_t size);

bool latte_strict_on_bind_buffer(LatteStrictValidator *v,
                                 LatteBufDomain domain,
                                 const void *ptr,
                                 size_t size,
                                 uint32_t elem_sz,
                                 const char *tag);

bool latte_strict_on_bind_tex(LatteStrictValidator *v, const LatteTexBindDesc *desc);
void latte_strict_on_unbind_tex(LatteStrictValidator *v, uint32_t stage, uint32_t unit);
void latte_strict_on_unbind_all_tex(LatteStrictValidator *v);

bool latte_strict_on_draw(LatteStrictValidator *v, bool writes_depth, const char *tag);
void latte_strict_on_frame_present(LatteStrictValidator *v);
void latte_strict_on_gpu_drain(LatteStrictValidator *v);
void latte_strict_set_timestamps(LatteStrictValidator *v,
                                 uint64_t current_submit_ts,
                                 uint64_t retired_ts);

#ifdef __cplusplus
}
#endif
