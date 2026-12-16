// Real-Wii-U Latte (GX2) Hardware Contract Validator (ACNH_LATTE_STRICT — Stage 3).
// Portable C11 implementation with zero WUT header dependency.
// Enforces L1-L10 plus L13 (FRONT_FACE_ENA=1 SPI 0x780 real-Latte contract)
// and L14 (VS fetch completeness — no unbound active VS input GPRs).
#include "gx2_latte_strict.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---- Internal helpers
static const char *safe_tag(const char *tag) {
    return (tag && tag[0] != '\0') ? tag : "<untagged>";
}

static bool emit_fault(LatteStrictValidator *v,
                       LatteStrictError code,
                       uint32_t subcode,
                       uint64_t detail_a,
                       uint64_t detail_b,
                       const char *fmt,
                       ...) {
    if (!v || code <= LATTE_ERR_NONE || code >= LATTE_ERR_COUNT) {
        return false;
    }

    v->fault_counts[code]++;
    v->total_faults++;
    v->fault_seq++;

    LatteStrictFault *f = &v->last_fault;
    f->code     = code;
    f->subcode  = subcode;
    f->seq      = v->fault_seq;
    f->detail_a = detail_a;
    f->detail_b = detail_b;

    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(f->msg, sizeof(f->msg), fmt, ap);
    va_end(ap);

    if (v->on_fault) {
        v->on_fault(f, v->on_fault_user);
    }

    if (v->mode == LATTE_MODE_STRICT_ABORT) {
        if (v->abort_hook) {
            v->abort_hook(f, v->abort_hook_user);
        } else {
            fprintf(stderr, "[ACNH_LATTE_STRICT] FATAL %s (sub=%u): %s\n",
                    latte_strict_err_name(code), (unsigned)subcode, f->msg);
            abort();
        }
    }
    return false;
}

static bool ranges_overlap(uintptr_t a_start, size_t a_size, uintptr_t b_start, size_t b_size) {
    if (a_size == 0u || b_size == 0u) return false;
    uintptr_t a_end = a_start + a_size;
    uintptr_t b_end = b_start + b_size;
    if (a_end < a_start || b_end < b_start) return false;
    return (a_start < b_end) && (b_start < a_end);
}

static LatteSurfaceEntry *find_surface(LatteStrictValidator *v, uint32_t surf_id) {
    if (!v || surf_id == 0u) return NULL;
    for (uint32_t i = 0u; i < LATTE_STRICT_MAX_SURFACES; i++) {
        if (v->surfaces[i].used && v->surfaces[i].id == surf_id) {
            return &v->surfaces[i];
        }
    }
    return NULL;
}

static const LatteSurfaceEntry *find_surface_const(const LatteStrictValidator *v, uint32_t surf_id) {
    if (!v || surf_id == 0u) return NULL;
    for (uint32_t i = 0u; i < LATTE_STRICT_MAX_SURFACES; i++) {
        if (v->surfaces[i].used && v->surfaces[i].id == surf_id) {
            return &v->surfaces[i];
        }
    }
    return NULL;
}

static bool surf_is_bound_as_rt(const LatteStrictValidator *v, uint32_t surf_id) {
    if (!v || surf_id == 0u) return false;
    if (v->db_surf_id == surf_id) return true;
    for (uint32_t i = 0u; i < LATTE_STRICT_MAX_CB; i++) {
        if (v->cb_surf_id[i] == surf_id) return true;
    }
    return false;
}

static bool check_cpu_coh(LatteStrictValidator *v,
                          const void *ptr,
                          size_t size,
                          uint32_t req_domain,
                          const char *tag) {
    if (!v) return false;
    if (!ptr || size == 0u) {
        return emit_fault(v, LATTE_ERR_CACHE_COH, 1u, 0u, (uint64_t)size,
                          "[%s] L10: null/empty CPU->GPU buffer/tex bind", safe_tag(tag));
    }

    uintptr_t start = (uintptr_t)ptr;
    uintptr_t end   = start + size;
    if (end < start) {
        return emit_fault(v, LATTE_ERR_CACHE_COH, 2u, (uint64_t)start, (uint64_t)size,
                          "[%s] L10: address wrap on coherency check", safe_tag(tag));
    }

    const CohShadowEntry *best = NULL;
    for (uint32_t i = 0u; i < LATTE_STRICT_MAX_COH; i++) {
        const CohShadowEntry *e = &v->coh[i];
        if (!e->used) continue;
        if ((e->domains & req_domain) == 0u) continue;
        uintptr_t e_end = e->base + e->size;
        if (e_end < e->base) continue;
        if (e->base <= start && e_end >= end) {
            if (!best || e->seq > best->seq) {
                best = e;
            }
        }
    }

    if (!best) {
        return emit_fault(v, LATTE_ERR_CACHE_COH, 3u, (uint64_t)start, (uint64_t)req_domain,
                          "[%s] L10: GPU read at 0x%llx (%llu B) without GX2Invalidate(CPU|0x%x)",
                          safe_tag(tag),
                          (unsigned long long)start,
                          (unsigned long long)size,
                          (unsigned)req_domain);
    }

    uint64_t cur_hash = latte_strict_fnv64((const void *)best->base, best->size);
    if (cur_hash != best->fnv64) {
        return emit_fault(v, LATTE_ERR_CACHE_COH, 4u, cur_hash, best->fnv64,
                          "[%s] L10: CPU mutated memory at 0x%llx (%llu B) after GX2Invalidate(CPU|0x%x) "
                          "(hash=0x%llx != 0x%llx)",
                          safe_tag(tag),
                          (unsigned long long)start,
                          (unsigned long long)size,
                          (unsigned)req_domain,
                          (unsigned long long)cur_hash,
                          (unsigned long long)best->fnv64);
    }

    return true;
}

// ---- Lifecycle, configuration, and diagnostics
void latte_strict_init(LatteStrictValidator *v, bool is_real_wiiu, LatteStrictMode mode) {
    if (!v) return;
    memset(v, 0, sizeof(*v));
    v->is_real_wiiu      = is_real_wiiu;
    v->mode              = mode;
    v->current_submit_ts = 1u;
    v->retired_ts        = 0u;
    // Default Latte SQ GPR/stack partition (0x30/0x40 VS, 0xC8/0xC0 PS)
    v->mode_vs_gpr       = 0x30u;
    v->mode_vs_stack     = 0x40u;
    v->mode_ps_gpr       = 0xC8u;
    v->mode_ps_stack     = 0xC0u;
}

void latte_strict_reset_faults(LatteStrictValidator *v) {
    if (!v) return;
    memset(v->fault_counts, 0, sizeof(v->fault_counts));
    v->total_faults = 0u;
    v->fault_seq    = 0u;
    memset(&v->last_fault, 0, sizeof(v->last_fault));
}

void latte_strict_set_mode(LatteStrictValidator *v, LatteStrictMode mode) {
    if (!v) return;
    v->mode = mode;
}

void latte_strict_set_fault_callback(LatteStrictValidator *v, LatteStrictFaultFn fn, void *user) {
    if (!v) return;
    v->on_fault      = fn;
    v->on_fault_user = user;
}

void latte_strict_set_abort_hook(LatteStrictValidator *v, LatteStrictAbortFn fn, void *user) {
    if (!v) return;
    v->abort_hook      = fn;
    v->abort_hook_user = user;
}

const char *latte_strict_err_name(LatteStrictError err) {
    switch (err) {
    case LATTE_ERR_NONE:           return "LATTE_ERR_NONE";
    case LATTE_ERR_COMPMAP_REGS:   return "LATTE_ERR_COMPMAP_REGS";
    case LATTE_ERR_ENDIAN_SWAP:    return "LATTE_ERR_ENDIAN_SWAP";
    case LATTE_ERR_A2M_1X_AA:      return "LATTE_ERR_A2M_1X_AA";
    case LATTE_ERR_CTX_CLOBBER:    return "LATTE_ERR_CTX_CLOBBER";
    case LATTE_ERR_ALIGN:          return "LATTE_ERR_ALIGN";
    case LATTE_ERR_MEM_BOUNDS:     return "LATTE_ERR_MEM_BOUNDS";
    case LATTE_ERR_SHADER_LIMITS:  return "LATTE_ERR_SHADER_LIMITS";
    case LATTE_ERR_PASS_ORDER:     return "LATTE_ERR_PASS_ORDER";
    case LATTE_ERR_LIFETIME_TAINT: return "LATTE_ERR_LIFETIME_TAINT";
    case LATTE_ERR_CACHE_COH:      return "LATTE_ERR_CACHE_COH";
    default:                       return "LATTE_ERR_UNKNOWN";
    }
}

uint32_t latte_strict_fault_count(const LatteStrictValidator *v, LatteStrictError err) {
    if (!v || err <= LATTE_ERR_NONE || err >= LATTE_ERR_COUNT) return 0u;
    return v->fault_counts[err];
}

uint32_t latte_strict_total_faults(const LatteStrictValidator *v) {
    return v ? v->total_faults : 0u;
}

const LatteStrictFault *latte_strict_last_fault(const LatteStrictValidator *v) {
    return v ? &v->last_fault : NULL;
}

uint64_t latte_strict_fnv64(const void *ptr, size_t size) {
    uint64_t h = 0xcbf29ce484222325ull;
    if (!ptr || size == 0u) return h;
    const uint8_t *p = (const uint8_t *)ptr;
    for (size_t i = 0u; i < size; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

// ---- L1: SQ_TEX_RESOURCE_WORD4 DST_SEL_X/Y/Z/W vs compMap
bool latte_strict_check_compmap(LatteStrictValidator *v,
                                uint32_t regs2,
                                uint32_t comp_map,
                                const char *tag) {
    if (!v) return false;
    uint32_t actual   = (regs2 >> 16) & 0xFFFu;
    uint32_t expected = latte_expected_dst_sel(comp_map);
    if (actual != expected) {
        return emit_fault(v, LATTE_ERR_COMPMAP_REGS, 1u, actual, expected,
                          "[%s] L1: regs[2] DST_SEL=0x%03x != expected 0x%03x for compMap=0x%08x",
                          safe_tag(tag),
                          (unsigned)actual,
                          (unsigned)expected,
                          (unsigned)comp_map);
    }
    return true;
}

// ---- L2: SQ_TEX_RESOURCE_WORD4 ENDIAN_SWAP vs tex2d / CPU-BE / LE
bool latte_strict_check_endian_swap(LatteStrictValidator *v,
                                    uint32_t regs2,
                                    uint32_t gx2_fmt,
                                    LatteSurfEndianKind kind,
                                    const char *tag) {
    if (!v) return false;
    uint32_t actual   = (regs2 >> 12) & 3u;
    uint32_t expected = latte_expected_endian_swap(gx2_fmt, kind, v->is_real_wiiu);
    if (actual != expected) {
        return emit_fault(v, LATTE_ERR_ENDIAN_SWAP, (uint32_t)kind, actual, expected,
                          "[%s] L2: regs[2] ENDIAN_SWAP=%u != expected %u (fmt=0x%x kind=%u real_wiiu=%u)",
                          safe_tag(tag),
                          (unsigned)actual,
                          (unsigned)expected,
                          (unsigned)gx2_fmt,
                          (unsigned)kind,
                          v->is_real_wiiu ? 1u : 0u);
    }
    return true;
}

// ---- L3: AlphaToMask forbidden on AA_MODE1X CB
void latte_strict_on_set_alpha_to_mask(LatteStrictValidator *v, bool enabled) {
    if (!v) return;
    v->alpha_to_mask_enabled = enabled;
}

bool latte_strict_check_a2m(LatteStrictValidator *v, const char *tag) {
    if (!v) return false;
    if (!v->alpha_to_mask_enabled) return true;
    for (uint32_t i = 0u; i < LATTE_STRICT_MAX_CB; i++) {
        if (v->cb_surf_id[i] != 0u && v->cb_aa_mode[i] == LATTE_AA_MODE1X) {
            return emit_fault(v, LATTE_ERR_A2M_1X_AA, i, v->cb_surf_id[i], v->cb_aa_mode[i],
                              "[%s] L3: AlphaToMask ENABLED while CB[%u] (surf=%u) uses AA_MODE1X",
                              safe_tag(tag),
                              (unsigned)i,
                              (unsigned)v->cb_surf_id[i]);
        }
    }
    return true;
}

// ---- L4: Context clobber & restore tracking
void latte_strict_on_clear_or_copy(LatteStrictValidator *v, const char *op_name) {
    (void)op_name;
    if (!v) return;
    v->ctx_valid       = false;
    v->shader_mode_ubo = false;
    v->half_z          = false;
    v->rt_rebound      = false;
}

void latte_strict_on_restore_ctx(LatteStrictValidator *v) {
    if (!v) return;
    v->ctx_valid       = true;
    v->shader_mode_ubo = true;
    v->half_z          = true;
    v->mode_vs_gpr     = 0x30u;
    v->mode_vs_stack   = 0x40u;
    v->mode_ps_gpr     = 0xC8u;
    v->mode_ps_stack   = 0xC0u;
}

void latte_strict_on_set_context_state(LatteStrictValidator *v, bool valid) {
    if (!v) return;
    v->ctx_valid = valid;
}

bool latte_strict_on_set_shader_mode(LatteStrictValidator *v,
                                     bool is_uniform_block,
                                     uint32_t vs_gpr,
                                     uint32_t vs_stack,
                                     uint32_t ps_gpr,
                                     uint32_t ps_stack,
                                     const char *tag) {
    if (!v) return false;
    v->shader_mode_ubo = is_uniform_block;
    v->mode_vs_gpr     = vs_gpr;
    v->mode_vs_stack   = vs_stack;
    v->mode_ps_gpr     = ps_gpr;
    v->mode_ps_stack   = ps_stack;

    bool ok = true;
    if (vs_gpr + ps_gpr > LATTE_MAX_TOTAL_GPRS) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 1u,
                        (uint64_t)(vs_gpr + ps_gpr), LATTE_MAX_TOTAL_GPRS,
                        "[%s] L7: shader mode vs_gpr(%u) + ps_gpr(%u) = %u > %u",
                        safe_tag(tag),
                        (unsigned)vs_gpr, (unsigned)ps_gpr,
                        (unsigned)(vs_gpr + ps_gpr), (unsigned)LATTE_MAX_TOTAL_GPRS);
    }
    if (vs_stack + ps_stack > LATTE_MAX_TOTAL_STACK) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 2u,
                        (uint64_t)(vs_stack + ps_stack), LATTE_MAX_TOTAL_STACK,
                        "[%s] L7: shader mode vs_stack(%u) + ps_stack(%u) = %u > %u",
                        safe_tag(tag),
                        (unsigned)vs_stack, (unsigned)ps_stack,
                        (unsigned)(vs_stack + ps_stack), (unsigned)LATTE_MAX_TOTAL_STACK);
    }
    return ok;
}

void latte_strict_on_set_half_z(LatteStrictValidator *v, bool half_z) {
    if (!v) return;
    v->half_z = half_z;
}

// ---- L5: Hardware alignments & sizes
bool latte_strict_check_align(LatteStrictValidator *v,
                              LatteAlignKind kind,
                              const void *ptr,
                              uint64_t size,
                              uint32_t extra,
                              const char *tag) {
    if (!v) return false;
    uintptr_t addr = (uintptr_t)ptr;
    if (!ptr) {
        return emit_fault(v, LATTE_ERR_ALIGN, (uint32_t)kind, 0u, size,
                          "[%s] L5: NULL pointer for align kind=%u",
                          safe_tag(tag), (unsigned)kind);
    }

    uint32_t req_align = 1u;
    switch (kind) {
    case LATTE_ALIGN_UBO:
        req_align = LATTE_UBO_ALIGN;
        if (size == 0u || size > LATTE_UBO_MAX_SIZE) {
            return emit_fault(v, LATTE_ERR_ALIGN, 10u, size, LATTE_UBO_MAX_SIZE,
                              "[%s] L5: UBO size %llu out of hardware range [1..%u]",
                              safe_tag(tag),
                              (unsigned long long)size,
                              (unsigned)LATTE_UBO_MAX_SIZE);
        }
        break;
    case LATTE_ALIGN_VBO:
        req_align = LATTE_VBO_ALIGN;
        if (size == 0u) {
            return emit_fault(v, LATTE_ERR_ALIGN, 11u, 0u, req_align,
                              "[%s] L5: VBO size must be non-zero", safe_tag(tag));
        }
        break;
    case LATTE_ALIGN_IBO:
        if (extra == 0u || (extra & (extra - 1u)) != 0u) {
            return emit_fault(v, LATTE_ERR_ALIGN, 12u, extra, 2u,
                              "[%s] L5: invalid IBO elem_sz=%u",
                              safe_tag(tag), (unsigned)extra);
        }
        req_align = extra;
        if (size == 0u || (size % (uint64_t)extra) != 0u) {
            return emit_fault(v, LATTE_ERR_ALIGN, 13u, size, extra,
                              "[%s] L5: IBO size %llu not a positive multiple of elem_sz=%u",
                              safe_tag(tag),
                              (unsigned long long)size,
                              (unsigned)extra);
        }
        break;
    case LATTE_ALIGN_SHADER:
        req_align = LATTE_SHADER_ALIGN;
        if (size == 0u) {
            return emit_fault(v, LATTE_ERR_ALIGN, 14u, 0u, req_align,
                              "[%s] L5: shader code size must be non-zero", safe_tag(tag));
        }
        break;
    case LATTE_ALIGN_SURFACE:
        req_align = (extra > LATTE_SURF_MIN_ALIGN) ? extra : LATTE_SURF_MIN_ALIGN;
        if ((req_align & (req_align - 1u)) != 0u) {
            return emit_fault(v, LATTE_ERR_ALIGN, 15u, req_align, LATTE_SURF_MIN_ALIGN,
                              "[%s] L5: surface align=%u is not power-of-two",
                              safe_tag(tag), (unsigned)req_align);
        }
        if (size == 0u) {
            return emit_fault(v, LATTE_ERR_ALIGN, 16u, 0u, req_align,
                              "[%s] L5: surface size must be non-zero", safe_tag(tag));
        }
        break;
    case LATTE_ALIGN_SCANBUF:
        req_align = LATTE_SCANBUF_ALIGN;
        if (size == 0u) {
            return emit_fault(v, LATTE_ERR_ALIGN, 17u, 0u, req_align,
                              "[%s] L5: scanbuffer size must be non-zero", safe_tag(tag));
        }
        break;
    default:
        return emit_fault(v, LATTE_ERR_ALIGN, 99u, (uint64_t)kind, 0u,
                          "[%s] L5: unknown align kind=%u", safe_tag(tag), (unsigned)kind);
    }

    if ((addr & (uintptr_t)(req_align - 1u)) != 0u) {
        return emit_fault(v, LATTE_ERR_ALIGN, (uint32_t)kind, (uint64_t)addr, req_align,
                          "[%s] L5: ptr 0x%llx misaligned for kind=%u (requires %u-byte alignment)",
                          safe_tag(tag),
                          (unsigned long long)addr,
                          (unsigned)kind,
                          (unsigned)req_align);
    }
    return true;
}

// ---- L6: Memory region bounds & is_mem1 accuracy
bool latte_strict_register_mem_region(LatteStrictValidator *v,
                                      LatteMemRegionKind kind,
                                      const void *base,
                                      size_t size) {
    if (!v || kind == LATTE_MEM_NONE || !base || size == 0u) return false;
    uintptr_t start = (uintptr_t)base;
    uintptr_t end   = start + size;
    if (end < start) return false;
    if (v->region_count >= LATTE_STRICT_MAX_REGIONS) return false;

    LatteMemRegion *r = &v->regions[v->region_count++];
    r->used = true;
    r->kind = kind;
    r->base = start;
    r->end  = end;
    return true;
}

void latte_strict_clear_mem_regions(LatteStrictValidator *v) {
    if (!v) return;
    memset(v->regions, 0, sizeof(v->regions));
    v->region_count = 0u;
}

bool latte_strict_check_mem_bounds(LatteStrictValidator *v,
                                   const void *ptr,
                                   size_t size,
                                   bool expect_mem1,
                                   bool check_mem1_flag,
                                   const char *tag) {
    if (!v) return false;
    uintptr_t start = (uintptr_t)ptr;
    uintptr_t end   = start + size;
    if (!ptr || size == 0u || end < start) {
        return emit_fault(v, LATTE_ERR_MEM_BOUNDS, 1u, (uint64_t)start, (uint64_t)size,
                          "[%s] L6: invalid pointer range [0x%llx, +%llu)",
                          safe_tag(tag),
                          (unsigned long long)start,
                          (unsigned long long)size);
    }

    LatteMemRegionKind matched = LATTE_MEM_NONE;
    for (uint32_t i = 0u; i < v->region_count; i++) {
        const LatteMemRegion *r = &v->regions[i];
        if (!r->used) continue;
        if (start >= r->base && end <= r->end) {
            matched = r->kind;
            break;
        }
    }

    if (matched == LATTE_MEM_NONE) {
        return emit_fault(v, LATTE_ERR_MEM_BOUNDS, 2u, (uint64_t)start, (uint64_t)size,
                          "[%s] L6: range [0x%llx, 0x%llx) outside all registered MEM1/MEM2/FG bounds",
                          safe_tag(tag),
                          (unsigned long long)start,
                          (unsigned long long)end);
    }

    if (check_mem1_flag) {
        bool actual_mem1 = (matched == LATTE_MEM_MEM1);
        if (actual_mem1 != expect_mem1) {
            return emit_fault(v, LATTE_ERR_MEM_BOUNDS, 3u,
                              actual_mem1 ? 1u : 0u, expect_mem1 ? 1u : 0u,
                              "[%s] L6: is_mem1 mismatch at 0x%llx (flag=%u, actual region=%u)",
                              safe_tag(tag),
                              (unsigned long long)start,
                              expect_mem1 ? 1u : 0u,
                              (unsigned)matched);
        }
    }
    return true;
}

bool latte_strict_check_scanbuffer(LatteStrictValidator *v,
                                   const void *ptr,
                                   size_t size,
                                   const char *tag) {
    if (!v) return false;
    bool ok = latte_strict_check_align(v, LATTE_ALIGN_SCANBUF, ptr, (uint64_t)size, 0u, tag);
    if (v->region_count > 0u) {
        // Scanbuffers live in FG bucket (or MEM2 fallback), never MEM1
        if (!latte_strict_check_mem_bounds(v, ptr, size, false, true, tag)) {
            ok = false;
        }
    }
    return ok;
}

// ---- L7: Shader GPR/stack/r600_patched limits & FLOAT_R32* point filter
bool latte_strict_on_bind_shader(LatteStrictValidator *v, const LatteShaderDesc *desc) {
    if (!v || !desc) return false;
    v->shader_bound = true;
    v->cur_shader   = *desc;

    bool ok = true;
    const char *tag = desc->tag;

    if (desc->vs_gpr + desc->ps_gpr > LATTE_MAX_TOTAL_GPRS) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 3u,
                        (uint64_t)(desc->vs_gpr + desc->ps_gpr), LATTE_MAX_TOTAL_GPRS,
                        "[%s] L7: shader vs_gpr(%u) + ps_gpr(%u) = %u > %u",
                        safe_tag(tag),
                        (unsigned)desc->vs_gpr, (unsigned)desc->ps_gpr,
                        (unsigned)(desc->vs_gpr + desc->ps_gpr), (unsigned)LATTE_MAX_TOTAL_GPRS);
    }
    if (desc->vs_stack + desc->ps_stack > LATTE_MAX_TOTAL_STACK) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 4u,
                        (uint64_t)(desc->vs_stack + desc->ps_stack), LATTE_MAX_TOTAL_STACK,
                        "[%s] L7: shader vs_stack(%u) + ps_stack(%u) = %u > %u",
                        safe_tag(tag),
                        (unsigned)desc->vs_stack, (unsigned)desc->ps_stack,
                        (unsigned)(desc->vs_stack + desc->ps_stack), (unsigned)LATTE_MAX_TOTAL_STACK);
    }
    if (desc->r600_patched == 0u) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 5u, 0u, 1u,
                        "[%s] L7: unpatched R600 shader bound (r600_patched == 0)",
                        safe_tag(tag));
    }
    if (desc->vs_code != NULL) {
        if (!latte_strict_check_align(v, LATTE_ALIGN_SHADER, desc->vs_code, (uint64_t)desc->vs_size, 0u, tag)) {
            ok = false;
        }
        if (v->region_count > 0u &&
            !latte_strict_check_mem_bounds(v, desc->vs_code, desc->vs_size, false, false, tag)) {
            ok = false;
        }
    }
    if (desc->ps_code != NULL) {
        if (!latte_strict_check_align(v, LATTE_ALIGN_SHADER, desc->ps_code, (uint64_t)desc->ps_size, 0u, tag)) {
            ok = false;
        }
        if (v->region_count > 0u &&
            !latte_strict_check_mem_bounds(v, desc->ps_code, desc->ps_size, false, false, tag)) {
            ok = false;
        }
    }
    return ok;
}

bool latte_strict_check_tex_filter(LatteStrictValidator *v,
                                   uint32_t gx2_fmt,
                                   uint32_t mag_filter,
                                   uint32_t min_filter,
                                   uint32_t mip_filter,
                                   const char *tag) {
    if (!v) return false;
    if (latte_fmt_is_float_r32(gx2_fmt)) {
        if (mag_filter != LATTE_XY_FILTER_POINT ||
            min_filter != LATTE_XY_FILTER_POINT ||
            mip_filter == LATTE_MIP_FILTER_LINEAR) {
            return emit_fault(v, LATTE_ERR_SHADER_LIMITS, 6u,
                              ((uint64_t)mag_filter << 16) | ((uint64_t)min_filter << 8) | mip_filter,
                              gx2_fmt,
                              "[%s] L7: FLOAT_R32* format 0x%x requires POINT filter "
                              "(got mag=%u min=%u mip=%u)",
                              safe_tag(tag),
                              (unsigned)gx2_fmt,
                              (unsigned)mag_filter,
                              (unsigned)min_filter,
                              (unsigned)mip_filter);
        }
    }
    return true;
}

// ---- L8 / L9 / L10: Surface registry & lifecycle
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
                                   const char *tag) {
    if (!v || surf_id == 0u) return false;

    bool ok = latte_strict_check_align(v, LATTE_ALIGN_SURFACE, image, (uint64_t)image_size, surf_align, tag);
    if (v->region_count > 0u) {
        if (!latte_strict_check_mem_bounds(v, image, image_size, is_mem1, true, tag)) {
            ok = false;
        }
    }

    LatteSurfaceEntry *slot = find_surface(v, surf_id);
    if (!slot) {
        for (uint32_t i = 0u; i < LATTE_STRICT_MAX_SURFACES; i++) {
            if (!v->surfaces[i].used) {
                slot = &v->surfaces[i];
                break;
            }
        }
        // Reclaim a SURF_FREED retired slot if table is full
        if (!slot) {
            for (uint32_t i = 0u; i < LATTE_STRICT_MAX_SURFACES; i++) {
                if (v->surfaces[i].taint == SURF_FREED &&
                    (v->surfaces[i].last_gpu_bind_ts == 0u ||
                     v->retired_ts > v->surfaces[i].last_gpu_bind_ts)) {
                    slot = &v->surfaces[i];
                    break;
                }
            }
        }
    }
    if (!slot) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 90u, surf_id, LATTE_STRICT_MAX_SURFACES,
                          "[%s] L9: surface registry exhausted (%u slots)",
                          safe_tag(tag), (unsigned)LATTE_STRICT_MAX_SURFACES);
    }

    memset(slot, 0, sizeof(*slot));
    slot->used            = true;
    slot->id              = surf_id;
    slot->image           = (uintptr_t)image;
    slot->image_size      = image_size;
    slot->align           = (surf_align > LATTE_SURF_MIN_ALIGN) ? surf_align : LATTE_SURF_MIN_ALIGN;
    slot->gx2_fmt         = gx2_fmt;
    slot->aa_mode         = aa_mode;
    slot->is_mem1         = is_mem1;
    slot->is_depth        = is_depth;
    slot->has_hiz         = has_hiz;
    slot->db_needs_expand = false;
    slot->taint           = SURF_UNINIT;
    slot->last_gpu_bind_ts = 0u;
    slot->gpu_write_seq   = 0u;
    slot->gpu_inval_seq   = 0u;
    return ok;
}

bool latte_strict_set_surface_mipmaps(LatteStrictValidator *v,
                                      uint32_t surf_id,
                                      const void *mipmaps,
                                      size_t mip_size,
                                      uint32_t mip_align,
                                      bool mip_mem1,
                                      const char *tag) {
    if (!v) return false;
    LatteSurfaceEntry *s = find_surface(v, surf_id);
    if (!s) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 91u, surf_id, 0u,
                          "[%s] L9: unknown surf_id=%u in set_surface_mipmaps",
                          safe_tag(tag), (unsigned)surf_id);
    }
    bool ok = latte_strict_check_align(v, LATTE_ALIGN_SURFACE, mipmaps, (uint64_t)mip_size, mip_align, tag);
    if (v->region_count > 0u) {
        if (!latte_strict_check_mem_bounds(v, mipmaps, mip_size, mip_mem1, true, tag)) {
            ok = false;
        }
    }
    s->mipmaps  = (uintptr_t)mipmaps;
    s->mip_size = mip_size;
    return ok;
}

bool latte_strict_on_cpu_write_surface(LatteStrictValidator *v, uint32_t surf_id) {
    if (!v) return false;
    LatteSurfaceEntry *s = find_surface(v, surf_id);
    if (!s) return false;
    if (s->taint == SURF_FREED) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 1u, surf_id, (uint64_t)SURF_FREED,
                          "L9: CPU write to freed surface surf_id=%u", (unsigned)surf_id);
    }
    s->taint         = SURF_CPU_WRITTEN;
    s->gpu_inval_seq = s->gpu_write_seq;
    return true;
}

bool latte_strict_on_free_surface(LatteStrictValidator *v, uint32_t surf_id, const char *tag) {
    if (!v) return false;
    LatteSurfaceEntry *s = find_surface(v, surf_id);
    if (!s) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 2u, surf_id, 0u,
                          "[%s] L9: free of unknown surface surf_id=%u",
                          safe_tag(tag), (unsigned)surf_id);
    }
    if (s->taint == SURF_FREED) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 3u, surf_id, (uint64_t)SURF_FREED,
                          "[%s] L9: double-free of surface surf_id=%u",
                          safe_tag(tag), (unsigned)surf_id);
    }
    if (s->last_gpu_bind_ts != 0u && v->retired_ts <= s->last_gpu_bind_ts) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 4u, v->retired_ts, s->last_gpu_bind_ts,
                          "[%s] L9: premature free of surf_id=%u while GPU in-flight "
                          "(retired_ts=%llu <= last_gpu_bind_ts=%llu)",
                          safe_tag(tag),
                          (unsigned)surf_id,
                          (unsigned long long)v->retired_ts,
                          (unsigned long long)s->last_gpu_bind_ts);
    }
    s->taint = SURF_FREED;
    return true;
}

bool latte_strict_on_reuse_surface(LatteStrictValidator *v, uint32_t surf_id, const char *tag) {
    if (!v) return false;
    LatteSurfaceEntry *s = find_surface(v, surf_id);
    if (!s) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 5u, surf_id, 0u,
                          "[%s] L9: reuse of unknown surface surf_id=%u",
                          safe_tag(tag), (unsigned)surf_id);
    }
    if (s->last_gpu_bind_ts != 0u && v->retired_ts <= s->last_gpu_bind_ts) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 6u, v->retired_ts, s->last_gpu_bind_ts,
                          "[%s] L9: premature reuse of surf_id=%u while GPU in-flight "
                          "(retired_ts=%llu <= last_gpu_bind_ts=%llu)",
                          safe_tag(tag),
                          (unsigned)surf_id,
                          (unsigned long long)v->retired_ts,
                          (unsigned long long)s->last_gpu_bind_ts);
    }
    s->taint            = SURF_UNINIT;
    s->db_needs_expand  = false;
    s->gpu_write_seq    = 0u;
    s->gpu_inval_seq    = 0u;
    s->last_gpu_bind_ts = 0u;
    return true;
}

Gx2TexTaint latte_strict_get_surface_taint(const LatteStrictValidator *v, uint32_t surf_id) {
    const LatteSurfaceEntry *s = find_surface_const(v, surf_id);
    return s ? s->taint : SURF_UNINIT;
}

// ---- Render pass & target bindings
void latte_strict_on_begin_pass(LatteStrictValidator *v) {
    if (!v) return;
    v->in_render_pass = true;
}

void latte_strict_on_end_pass(LatteStrictValidator *v) {
    if (!v) return;
    v->in_render_pass = false;
}

bool latte_strict_on_set_color_buffer(LatteStrictValidator *v,
                                      uint32_t slot,
                                      uint32_t surf_id,
                                      const char *tag) {
    if (!v || slot >= LATTE_STRICT_MAX_CB) return false;
    if (surf_id == 0u) {
        v->cb_surf_id[slot] = 0u;
        v->cb_aa_mode[slot] = LATTE_AA_MODE1X;
        return true;
    }
    LatteSurfaceEntry *s = find_surface(v, surf_id);
    if (!s) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 7u, surf_id, slot,
                          "[%s] L9: binding unknown CB surface surf_id=%u on slot=%u",
                          safe_tag(tag), (unsigned)surf_id, (unsigned)slot);
    }
    if (s->taint == SURF_FREED) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 8u, surf_id, slot,
                          "[%s] L9: binding freed CB surface surf_id=%u on slot=%u",
                          safe_tag(tag), (unsigned)surf_id, (unsigned)slot);
    }
    v->cb_surf_id[slot] = surf_id;
    v->cb_aa_mode[slot] = s->aa_mode;
    v->rt_rebound       = true;
    return true;
}

bool latte_strict_on_set_depth_buffer(LatteStrictValidator *v,
                                      uint32_t surf_id,
                                      const char *tag) {
    if (!v) return false;
    if (surf_id == 0u) {
        v->db_surf_id = 0u;
        return true;
    }
    LatteSurfaceEntry *s = find_surface(v, surf_id);
    if (!s) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 9u, surf_id, 0u,
                          "[%s] L9: binding unknown DB surface surf_id=%u",
                          safe_tag(tag), (unsigned)surf_id);
    }
    if (s->taint == SURF_FREED) {
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 10u, surf_id, 0u,
                          "[%s] L9: binding freed DB surface surf_id=%u",
                          safe_tag(tag), (unsigned)surf_id);
    }
    v->db_surf_id = surf_id;
    v->rt_rebound = true;
    return true;
}

void latte_strict_on_clear_targets(LatteStrictValidator *v) {
    if (!v) return;
    memset(v->cb_surf_id, 0, sizeof(v->cb_surf_id));
    memset(v->cb_aa_mode, 0, sizeof(v->cb_aa_mode));
    v->db_surf_id = 0u;
}

bool latte_strict_on_clear_color(LatteStrictValidator *v, uint32_t surf_id, const char *tag) {
    if (!v) return false;
    LatteSurfaceEntry *s = find_surface(v, surf_id);
    if (!s || s->taint == SURF_FREED) {
        latte_strict_on_clear_or_copy(v, tag ? tag : "GX2ClearColor");
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 11u, surf_id, 0u,
                          "[%s] L9: GX2ClearColor on unknown/freed surf_id=%u",
                          safe_tag(tag), (unsigned)surf_id);
    }
    s->taint            = SURF_GPU_CLEARED;
    s->gpu_write_seq++;
    s->last_gpu_bind_ts = v->current_submit_ts;
    latte_strict_on_clear_or_copy(v, tag ? tag : "GX2ClearColor");
    return true;
}

bool latte_strict_on_clear_depth(LatteStrictValidator *v, uint32_t surf_id, const char *tag) {
    if (!v) return false;
    LatteSurfaceEntry *s = find_surface(v, surf_id);
    if (!s || s->taint == SURF_FREED) {
        latte_strict_on_clear_or_copy(v, tag ? tag : "GX2ClearDepthStencilEx");
        return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 12u, surf_id, 0u,
                          "[%s] L9: GX2ClearDepthStencilEx on unknown/freed surf_id=%u",
                          safe_tag(tag), (unsigned)surf_id);
    }
    s->taint            = SURF_GPU_CLEARED;
    s->gpu_write_seq++;
    s->last_gpu_bind_ts = v->current_submit_ts;
    if (s->has_hiz) {
        s->db_needs_expand = true;
    }
    latte_strict_on_clear_or_copy(v, tag ? tag : "GX2ClearDepthStencilEx");
    return true;
}

bool latte_strict_on_copy_surface(LatteStrictValidator *v,
                                  uint32_t src_surf_id,
                                  uint32_t dst_surf_id,
                                  const char *tag) {
    if (!v) return false;
    bool ok = true;

    if (v->in_render_pass) {
        ok = emit_fault(v, LATTE_ERR_PASS_ORDER, 1u, src_surf_id, dst_surf_id,
                        "[%s] L8: GX2CopySurface forbidden while in_render_pass == true",
                        safe_tag(tag));
    }

    LatteSurfaceEntry *src = find_surface(v, src_surf_id);
    LatteSurfaceEntry *dst = find_surface(v, dst_surf_id);

    if (!src || src->taint == SURF_UNINIT || src->taint == SURF_FREED) {
        ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 13u,
                        src_surf_id, src ? (uint64_t)src->taint : 0xFFu,
                        "[%s] L9: GX2CopySurface source surf_id=%u is uninitialized/freed",
                        safe_tag(tag), (unsigned)src_surf_id);
    } else {
        if (src->has_hiz && src->db_needs_expand) {
            ok = emit_fault(v, LATTE_ERR_PASS_ORDER, 3u, src_surf_id, 1u,
                            "[%s] L8: GX2CopySurface reading unexpanded HiZ depth surf_id=%u",
                            safe_tag(tag), (unsigned)src_surf_id);
        }
        if (src->gpu_inval_seq != src->gpu_write_seq) {
            ok = emit_fault(v, LATTE_ERR_CACHE_COH, 5u, src->gpu_inval_seq, src->gpu_write_seq,
                            "[%s] L10: GX2CopySurface reading surf_id=%u without CB/DB->TEX GX2Invalidate "
                            "(inval_seq=%llu != write_seq=%llu)",
                            safe_tag(tag), (unsigned)src_surf_id,
                            (unsigned long long)src->gpu_inval_seq,
                            (unsigned long long)src->gpu_write_seq);
        } else if (src->taint == SURF_CPU_WRITTEN) {
            if (!check_cpu_coh(v, (const void *)src->image, src->image_size, LATTE_INVAL_TEXTURE, tag)) {
                ok = false;
            }
        }
        src->last_gpu_bind_ts = v->current_submit_ts;
    }

    if (!dst || dst->taint == SURF_FREED) {
        ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 14u, dst_surf_id, 0u,
                        "[%s] L9: GX2CopySurface dest surf_id=%u is unknown/freed",
                        safe_tag(tag), (unsigned)dst_surf_id);
    } else {
        dst->taint            = SURF_GPU_DRAWN;
        dst->gpu_write_seq++;
        dst->last_gpu_bind_ts = v->current_submit_ts;
        if (dst->is_depth && dst->has_hiz) {
            dst->db_needs_expand = false;
        }
    }

    latte_strict_on_clear_or_copy(v, tag ? tag : "GX2CopySurface");
    return ok;
}

bool latte_strict_on_expand_depth(LatteStrictValidator *v,
                                  uint32_t depth_surf_id,
                                  const char *tag) {
    if (!v) return false;
    bool ok = true;

    if (v->in_render_pass) {
        ok = emit_fault(v, LATTE_ERR_PASS_ORDER, 2u, depth_surf_id, 0u,
                        "[%s] L8: GX2ExpandDepthBuffer forbidden while in_render_pass == true",
                        safe_tag(tag));
    }

    LatteSurfaceEntry *s = find_surface(v, depth_surf_id);
    if (!s || s->taint == SURF_FREED) {
        ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 15u, depth_surf_id, 0u,
                        "[%s] L9: GX2ExpandDepthBuffer on unknown/freed surf_id=%u",
                        safe_tag(tag), (unsigned)depth_surf_id);
    } else {
        s->db_needs_expand  = false;
        s->last_gpu_bind_ts = v->current_submit_ts;
    }

    latte_strict_on_clear_or_copy(v, tag ? tag : "GX2ExpandDepthBuffer");
    return ok;
}

// ---- L10: GX2Invalidate tracking (CPU->GPU FNV-64 shadow + CB/DB->TEX seq)
void latte_strict_on_gx2_invalidate(LatteStrictValidator *v,
                                    uint32_t mode,
                                    const void *ptr,
                                    size_t size) {
    if (!v || !ptr || size == 0u) return;

    uintptr_t start = (uintptr_t)ptr;
    uintptr_t end   = start + size;
    if (end < start) return;

    // 1. CPU -> GPU domain invalidation: record FNV-64 in CohShadowEntry table
    if ((mode & LATTE_INVAL_CPU) != 0u) {
        uint32_t dom_bits = mode & ~LATTE_INVAL_CPU;
        uint64_t h        = latte_strict_fnv64(ptr, size);
        v->coh_seq++;

        CohShadowEntry *slot = NULL;
        CohShadowEntry *lru  = &v->coh[0];
        for (uint32_t i = 0u; i < LATTE_STRICT_MAX_COH; i++) {
            CohShadowEntry *e = &v->coh[i];
            if (e->used && e->base == start && e->size == size) {
                slot = e;
                break;
            }
            if (!e->used && !slot) {
                slot = e;
            }
            if (e->used && e->seq < lru->seq) {
                lru = e;
            }
        }
        if (!slot) {
            slot = lru;
        }

        if (slot->used && slot->base == start && slot->size == size && slot->fnv64 == h) {
            slot->domains |= dom_bits;
        } else {
            slot->used    = true;
            slot->base    = start;
            slot->size    = size;
            slot->domains = dom_bits;
            slot->fnv64   = h;
        }
        slot->seq = v->coh_seq;

        // If CPU|TEXTURE invalidated a tracked UNINIT surface, mark it CPU_WRITTEN
        if ((dom_bits & LATTE_INVAL_TEXTURE) != 0u) {
            for (uint32_t i = 0u; i < LATTE_STRICT_MAX_SURFACES; i++) {
                LatteSurfaceEntry *s = &v->surfaces[i];
                if (!s->used || s->taint == SURF_FREED) continue;
                if (ranges_overlap(start, size, s->image, s->image_size) &&
                    s->taint == SURF_UNINIT) {
                    s->taint = SURF_CPU_WRITTEN;
                }
            }
        }
    }

    // 2. GPU CB/DB -> TEX invalidation: advance gpu_inval_seq & transition taint to SURF_GPU_READABLE
    if ((mode & LATTE_INVAL_TEXTURE) != 0u &&
        (mode & (LATTE_INVAL_COLOR_BUFFER | LATTE_INVAL_DEPTH_BUFFER)) != 0u) {
        for (uint32_t i = 0u; i < LATTE_STRICT_MAX_SURFACES; i++) {
            LatteSurfaceEntry *s = &v->surfaces[i];
            if (!s->used || s->taint == SURF_FREED) continue;

            bool img_hit = ranges_overlap(start, size, s->image, s->image_size);
            bool mip_hit = (s->mipmaps != 0u && s->mip_size > 0u) &&
                           ranges_overlap(start, size, s->mipmaps, s->mip_size);
            if (!img_hit && !mip_hit) continue;

            bool dom_ok = (!s->is_depth && (mode & LATTE_INVAL_COLOR_BUFFER) != 0u) ||
                          ( s->is_depth && (mode & LATTE_INVAL_DEPTH_BUFFER) != 0u);
            if (!dom_ok) continue;

            s->gpu_inval_seq = s->gpu_write_seq;
            if (s->taint == SURF_GPU_CLEARED || s->taint == SURF_GPU_DRAWN) {
                s->taint = SURF_GPU_READABLE;
            }
        }
    }
}

// ---- Buffer bind (L5 + L6 + L10)
bool latte_strict_on_bind_buffer(LatteStrictValidator *v,
                                 LatteBufDomain domain,
                                 const void *ptr,
                                 size_t size,
                                 uint32_t elem_sz,
                                 const char *tag) {
    if (!v) return false;
    LatteAlignKind ak;
    uint32_t req_inval;
    uint32_t extra = 0u;

    switch (domain) {
    case LATTE_BUF_UBO:
        ak        = LATTE_ALIGN_UBO;
        req_inval = LATTE_INVAL_UNIFORM_BLOCK;
        break;
    case LATTE_BUF_VBO:
        ak        = LATTE_ALIGN_VBO;
        req_inval = LATTE_INVAL_ATTRIBUTE_BUFFER;
        break;
    case LATTE_BUF_IBO:
        ak        = LATTE_ALIGN_IBO;
        req_inval = LATTE_INVAL_ATTRIBUTE_BUFFER;
        extra     = elem_sz;
        break;
    case LATTE_BUF_SHADER:
        ak        = LATTE_ALIGN_SHADER;
        req_inval = LATTE_INVAL_SHADER;
        break;
    default:
        return emit_fault(v, LATTE_ERR_ALIGN, 98u, (uint64_t)domain, 0u,
                          "[%s] L5: unknown buffer domain=%u", safe_tag(tag), (unsigned)domain);
    }

    bool ok = latte_strict_check_align(v, ak, ptr, (uint64_t)size, extra, tag);
    if (v->region_count > 0u) {
        if (!latte_strict_check_mem_bounds(v, ptr, size, false, false, tag)) {
            ok = false;
        }
    }
    if (!check_cpu_coh(v, ptr, size, req_inval, tag)) {
        ok = false;
    }
    return ok;
}

// ---- Texture bind (L1 + L2 + L7 + L8 + L9 + L10)
bool latte_strict_on_bind_tex(LatteStrictValidator *v, const LatteTexBindDesc *desc) {
    if (!v || !desc) return false;
    bool ok = true;
    const char *tag = desc->tag;

    // L1 & L2
    if (desc->check_regs) {
        if (!latte_strict_check_compmap(v, desc->regs2, desc->comp_map, tag)) {
            ok = false;
        }
        if (!latte_strict_check_endian_swap(v, desc->regs2, desc->gx2_fmt, desc->endian_kind, tag)) {
            ok = false;
        }
    }

    // L7: FLOAT_R32* point filter requirement
    if (!latte_strict_check_tex_filter(v, desc->gx2_fmt,
                                       desc->mag_filter, desc->min_filter, desc->mip_filter, tag)) {
        ok = false;
    }

    if (desc->surf_id != 0u) {
        LatteSurfaceEntry *s = find_surface(v, desc->surf_id);
        if (!s) {
            return emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 16u, desc->surf_id, 0u,
                              "[%s] L9: binding unknown texture surf_id=%u",
                              safe_tag(tag), (unsigned)desc->surf_id);
        }

        // L9: Uninitialized / freed / RT feedback hazard
        if (s->taint == SURF_UNINIT) {
            ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 17u, desc->surf_id, (uint64_t)SURF_UNINIT,
                            "[%s] L9: reading uninitialized surface surf_id=%u as texture",
                            safe_tag(tag), (unsigned)desc->surf_id);
        } else if (s->taint == SURF_FREED) {
            ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 18u, desc->surf_id, (uint64_t)SURF_FREED,
                            "[%s] L9: reading freed surface surf_id=%u as texture",
                            safe_tag(tag), (unsigned)desc->surf_id);
        }

        if (surf_is_bound_as_rt(v, desc->surf_id)) {
            ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 19u, desc->surf_id, s->gpu_write_seq,
                            "[%s] L9: RT feedback hazard — surf_id=%u bound as active RT and texture",
                            safe_tag(tag), (unsigned)desc->surf_id);
        }

        // L8: Unexpanded HiZ depth surface
        if (s->has_hiz && s->db_needs_expand) {
            ok = emit_fault(v, LATTE_ERR_PASS_ORDER, 4u, desc->surf_id, 1u,
                            "[%s] L8: binding unexpanded HiZ depth surface surf_id=%u as texture "
                            "(db_needs_expand == true)",
                            safe_tag(tag), (unsigned)desc->surf_id);
        }

        // L10: CB/DB -> TEX gpu_inval_seq check OR CPU -> TEX FNV-64 hash check
        if (s->gpu_inval_seq != s->gpu_write_seq) {
            ok = emit_fault(v, LATTE_ERR_CACHE_COH, 6u, s->gpu_inval_seq, s->gpu_write_seq,
                            "[%s] L10: CB/DB->TEX transition on surf_id=%u missing GX2Invalidate "
                            "(gpu_inval_seq=%llu != gpu_write_seq=%llu)",
                            safe_tag(tag), (unsigned)desc->surf_id,
                            (unsigned long long)s->gpu_inval_seq,
                            (unsigned long long)s->gpu_write_seq);
        } else if (s->taint == SURF_CPU_WRITTEN) {
            if (!check_cpu_coh(v, (const void *)s->image, s->image_size, LATTE_INVAL_TEXTURE, tag)) {
                ok = false;
            }
        }

        s->last_gpu_bind_ts = v->current_submit_ts;
        if (desc->stage < LATTE_STRICT_MAX_STAGES && desc->unit < LATTE_STRICT_MAX_TEX_UNITS) {
            v->bound_tex_surf_id[desc->stage][desc->unit] = desc->surf_id;
        }
    }

    return ok;
}

void latte_strict_on_unbind_tex(LatteStrictValidator *v, uint32_t stage, uint32_t unit) {
    if (!v || stage >= LATTE_STRICT_MAX_STAGES || unit >= LATTE_STRICT_MAX_TEX_UNITS) return;
    v->bound_tex_surf_id[stage][unit] = 0u;
}

void latte_strict_on_unbind_all_tex(LatteStrictValidator *v) {
    if (!v) return;
    memset(v->bound_tex_surf_id, 0, sizeof(v->bound_tex_surf_id));
}

// ---- Draw validation (L3 + L4 + L7 + L8 + L9)
bool latte_strict_on_draw(LatteStrictValidator *v, bool writes_depth, const char *tag) {
    if (!v) return false;
    bool ok = true;

    // L4: Context state integrity after clear/copy
    if (!v->ctx_valid || !v->shader_mode_ubo || !v->half_z || !v->rt_rebound) {
        uint32_t missing_mask = (!v->ctx_valid       ? 1u : 0u)
                              | (!v->shader_mode_ubo ? 2u : 0u)
                              | (!v->half_z          ? 4u : 0u)
                              | (!v->rt_rebound      ? 8u : 0u);
        ok = emit_fault(v, LATTE_ERR_CTX_CLOBBER, missing_mask, missing_mask, 0u,
                        "[%s] L4: draw with clobbered GX2 context "
                        "(ctx_valid=%u shader_mode_ubo=%u half_z=%u rt_rebound=%u)",
                        safe_tag(tag),
                        v->ctx_valid ? 1u : 0u,
                        v->shader_mode_ubo ? 1u : 0u,
                        v->half_z ? 1u : 0u,
                        v->rt_rebound ? 1u : 0u);
    }

    // L3: AlphaToMask forbidden on 1x AA CB
    if (!latte_strict_check_a2m(v, tag)) {
        ok = false;
    }

    // L7: Active shader GPR/stack/r600_patched limits
    if (v->shader_bound) {
        const LatteShaderDesc *sh = &v->cur_shader;
        if (sh->vs_gpr + sh->ps_gpr > LATTE_MAX_TOTAL_GPRS) {
            ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 7u,
                            (uint64_t)(sh->vs_gpr + sh->ps_gpr), LATTE_MAX_TOTAL_GPRS,
                            "[%s] L7: draw shader GPRs %u+%u > %u",
                            safe_tag(tag),
                            (unsigned)sh->vs_gpr, (unsigned)sh->ps_gpr,
                            (unsigned)LATTE_MAX_TOTAL_GPRS);
        }
        if (sh->vs_stack + sh->ps_stack > LATTE_MAX_TOTAL_STACK) {
            ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 8u,
                            (uint64_t)(sh->vs_stack + sh->ps_stack), LATTE_MAX_TOTAL_STACK,
                            "[%s] L7: draw shader stack %u+%u > %u",
                            safe_tag(tag),
                            (unsigned)sh->vs_stack, (unsigned)sh->ps_stack,
                            (unsigned)LATTE_MAX_TOTAL_STACK);
        }
        if (sh->r600_patched == 0u) {
            ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 9u, 0u, 1u,
                            "[%s] L7: draw with unpatched R600 shader (r600_patched == 0)",
                            safe_tag(tag));
        }
        if ((v->mode_vs_gpr > 0u && sh->vs_gpr > v->mode_vs_gpr) ||
            (v->mode_ps_gpr > 0u && sh->ps_gpr > v->mode_ps_gpr)) {
            ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 10u,
                            ((uint64_t)sh->vs_gpr << 16) | sh->ps_gpr,
                            ((uint64_t)v->mode_vs_gpr << 16) | v->mode_ps_gpr,
                            "[%s] L7: shader GPRs (%u/%u) exceed SQ shader mode (%u/%u)",
                            safe_tag(tag),
                            (unsigned)sh->vs_gpr, (unsigned)sh->ps_gpr,
                            (unsigned)v->mode_vs_gpr, (unsigned)v->mode_ps_gpr);
        }
    }

    // L9: RT feedback hazard check against all currently bound texture slots
    for (uint32_t st = 0u; st < LATTE_STRICT_MAX_STAGES; st++) {
        for (uint32_t u = 0u; u < LATTE_STRICT_MAX_TEX_UNITS; u++) {
            uint32_t tid = v->bound_tex_surf_id[st][u];
            if (tid != 0u && surf_is_bound_as_rt(v, tid)) {
                ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 20u, tid, ((uint64_t)st << 8) | u,
                                "[%s] L9: RT feedback hazard on draw — surf_id=%u bound as both RT and tex[%u][%u]",
                                safe_tag(tag), (unsigned)tid, (unsigned)st, (unsigned)u);
            }
        }
    }

    // Enter render pass & taint all bound RTs
    v->in_render_pass = true;

    for (uint32_t i = 0u; i < LATTE_STRICT_MAX_CB; i++) {
        uint32_t cid = v->cb_surf_id[i];
        if (cid == 0u) continue;
        LatteSurfaceEntry *cb = find_surface(v, cid);
        if (!cb || cb->taint == SURF_FREED) {
            ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 21u, cid, i,
                            "[%s] L9: draw into unknown/freed CB[%u] surf_id=%u",
                            safe_tag(tag), (unsigned)i, (unsigned)cid);
        } else {
            cb->taint            = SURF_GPU_DRAWN;
            cb->gpu_write_seq++;
            cb->last_gpu_bind_ts = v->current_submit_ts;
        }
    }

    if (v->db_surf_id != 0u) {
        LatteSurfaceEntry *db = find_surface(v, v->db_surf_id);
        if (!db || db->taint == SURF_FREED) {
            ok = emit_fault(v, LATTE_ERR_LIFETIME_TAINT, 22u, v->db_surf_id, 0u,
                            "[%s] L9: draw with unknown/freed DB surf_id=%u",
                            safe_tag(tag), (unsigned)v->db_surf_id);
        } else {
            db->last_gpu_bind_ts = v->current_submit_ts;
            if (writes_depth) {
                db->taint = SURF_GPU_DRAWN;
                db->gpu_write_seq++;
                if (db->has_hiz) {
                    db->db_needs_expand = true;
                }
            }
        }
    }

    return ok;
}

// ---- Virtual 2-frame GPU retire timeline
void latte_strict_on_frame_present(LatteStrictValidator *v) {
    if (!v) return;
    // Strict 2-frame retire latency:
    //   Frame T binds surf -> last_gpu_bind_ts = T
    //   After 1 present -> current_submit_ts = T+1, retired_ts = T   (T <= T => STILL IN FLIGHT!)
    //   After 2 presents -> current_submit_ts = T+2, retired_ts = T+1 (T+1 > T => RETIRED!)
    v->current_submit_ts++;
    v->retired_ts = (v->current_submit_ts > 1u) ? (v->current_submit_ts - 1u) : 0u;
}

void latte_strict_on_gpu_drain(LatteStrictValidator *v) {
    if (!v) return;
    // GX2DrawDone(): retires all previously submitted work strictly before the new submit_ts
    v->current_submit_ts++;
    v->retired_ts = v->current_submit_ts;
}

void latte_strict_set_timestamps(LatteStrictValidator *v,
                                 uint64_t current_submit_ts,
                                 uint64_t retired_ts) {
    if (!v) return;
    v->current_submit_ts = current_submit_ts;
    v->retired_ts        = retired_ts;
}

// ---- L13: FRONT_FACE_ENA=1 SPI 0x780 contract when auditing real-Latte shaders
bool latte_strict_check_front_face_spi(LatteStrictValidator *v,
                                       uint32_t spi_ps_in_control_0,
                                       uint32_t spi_ps_in_control_1,
                                       uint32_t num_spi_ps_input_cntl,
                                       const uint32_t *spi_ps_input_cntls,
                                       uint32_t sq_pgm_resources_ps,
                                       const char *tag);

bool latte_strict_check_front_face_spi(LatteStrictValidator *v,
                                       uint32_t spi_ps_in_control_0,
                                       uint32_t spi_ps_in_control_1,
                                       uint32_t num_spi_ps_input_cntl,
                                       const uint32_t *spi_ps_input_cntls,
                                       uint32_t sq_pgm_resources_ps,
                                       const char *tag) {
    if (!v) return false;
    if ((spi_ps_in_control_1 & 0x100u) == 0u) {
        return true; // FRONT_FACE_ENA == 0
    }

    uint32_t ff_addr  = (spi_ps_in_control_1 >> 12) & 0x1Fu;
    uint32_t need_nin = ff_addr + 1u;
    uint32_t cur_nin  = spi_ps_in_control_0 & 0x3Fu;
    uint32_t ps_gprs  = sq_pgm_resources_ps & 0xFFu;
    bool ok = true;

    if (ps_gprs < need_nin) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 131u,
                        (uint64_t)ps_gprs, (uint64_t)need_nin,
                        "[%s] L13: FRONT_FACE_ENA=1 requires ps_gprs(%u) >= ff_addr+1(%u)",
                        safe_tag(tag), (unsigned)ps_gprs, (unsigned)need_nin);
    }

    if (!v->is_real_wiiu) {
        return ok;
    }

    if (cur_nin < need_nin) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 132u,
                        (uint64_t)cur_nin, (uint64_t)need_nin,
                        "[%s] L13: real Latte FRONT_FACE_ENA=1 requires SPI NUM_INTERP(%u) >= %u (ff_addr=%u)",
                        safe_tag(tag), (unsigned)cur_nin, (unsigned)need_nin, (unsigned)ff_addr);
    }
    if (num_spi_ps_input_cntl < need_nin) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 133u,
                        (uint64_t)num_spi_ps_input_cntl, (uint64_t)need_nin,
                        "[%s] L13: real Latte FRONT_FACE_ENA=1 requires num_spi_ps_input_cntl(%u) >= %u",
                        safe_tag(tag), (unsigned)num_spi_ps_input_cntl, (unsigned)need_nin);
    }
    if (!spi_ps_input_cntls || ff_addr >= num_spi_ps_input_cntl) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 134u,
                        (uint64_t)ff_addr, 0x780u,
                        "[%s] L13: real Latte FRONT_FACE_ENA=1 missing spi_ps_input_cntls[%u] (expected 0x780)",
                        safe_tag(tag), (unsigned)ff_addr);
    } else if (spi_ps_input_cntls[ff_addr] != 0x780u) {
        ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 135u,
                        (uint64_t)spi_ps_input_cntls[ff_addr], 0x780u,
                        "[%s] L13: real Latte FRONT_FACE_ENA=1 spi_ps_input_cntls[%u]=0x%x != 0x780",
                        safe_tag(tag), (unsigned)ff_addr, (unsigned)spi_ps_input_cntls[ff_addr]);
    }
    return ok;
}

// ---- L14: VS fetch completeness — no unbound active VS input GPRs
bool latte_strict_check_vs_fetch_complete(LatteStrictValidator *v,
                                          uint32_t vs_semantic_mask,
                                          uint32_t fetch_bound_mask,
                                          const char *tag);

bool latte_strict_check_vs_fetch_complete(LatteStrictValidator *v,
                                          uint32_t vs_semantic_mask,
                                          uint32_t fetch_bound_mask,
                                          const char *tag) {
    if (!v) return false;
    uint32_t missing = vs_semantic_mask & ~fetch_bound_mask;
    if (missing != 0u) {
        return emit_fault(v, LATTE_ERR_SHADER_LIMITS, 140u,
                          (uint64_t)missing, (uint64_t)vs_semantic_mask,
                          "[%s] L14: unbound active VS input GPRs (missing=0x%08x vs_mask=0x%08x fetch_mask=0x%08x)",
                          safe_tag(tag),
                          (unsigned)missing,
                          (unsigned)vs_semantic_mask,
                          (unsigned)fetch_bound_mask);
    }
    return true;
}

bool latte_strict_check_vs_semantic_table(LatteStrictValidator *v,
                                          uint32_t num_vtx_semantics,
                                          const uint32_t *sq_vtx_semantic,
                                          uint32_t fetch_bound_mask,
                                          const char *tag);

bool latte_strict_check_vs_semantic_table(LatteStrictValidator *v,
                                          uint32_t num_vtx_semantics,
                                          const uint32_t *sq_vtx_semantic,
                                          uint32_t fetch_bound_mask,
                                          const char *tag) {
    if (!v) return false;
    if (num_vtx_semantics == 0u) return true;
    if (!sq_vtx_semantic) {
        return emit_fault(v, LATTE_ERR_SHADER_LIMITS, 141u,
                          (uint64_t)num_vtx_semantics, 0u,
                          "[%s] L14: null sq_vtx_semantic table with count=%u",
                          safe_tag(tag), (unsigned)num_vtx_semantics);
    }
    uint32_t vs_mask = 0u;
    bool ok = true;
    uint32_t count = (num_vtx_semantics <= 32u) ? num_vtx_semantics : 32u;
    for (uint32_t i = 0u; i < count; i++) {
        uint32_t sem = sq_vtx_semantic[i] & 0xFFu;
        if (sem == 0xFFu) continue; // Unused GPR slot sentinel
        if (sem >= 32u) {
            ok = emit_fault(v, LATTE_ERR_SHADER_LIMITS, 142u,
                            (uint64_t)sem, (uint64_t)i,
                            "[%s] L14: VS semantic[%u]=0x%02x out of hardware range [0..31]",
                            safe_tag(tag), (unsigned)i, (unsigned)sem);
            continue;
        }
        vs_mask |= (1u << sem);
    }
    if (!latte_strict_check_vs_fetch_complete(v, vs_mask, fetch_bound_mask, tag)) {
        ok = false;
    }
    return ok;
}
