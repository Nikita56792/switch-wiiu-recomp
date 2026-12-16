// Native Wii U Latte GX2 command buffer replay engine.
// Replays host-endian CmdRec lists recorded by cmdbuf.c with zero-copy MEM2 buffers,
// hardware endian swap, strict out-of-pass texture uploads, and real-Wii-U depth clear re-assertion.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acnh_perf_hooks.h"
#include "acnh_render_trace.h"
#include "gx2/gx2_backend.h"
#include "gx2/gx2_internal.h"
#ifdef __WIIU__
#include "wiiu_twin.h"
#endif

void gx2_replay_flush_staged_cpu_to_gpu(void);
void gx2_replay_release_fg_on_owner(void);

#ifndef GX2_PROF
#define GX2_PROF         0
#endif
#ifndef GX2_PROF_SUBDRAW
#define GX2_PROF_SUBDRAW 0
#endif
#ifndef CMD_NOP
#define CMD_NOP          ((uint32_t)CMD_COUNT + 1u)
#endif
#if GX2_PROF
typedef struct ProfPass {
    uint32_t rt_count, w, h, fmt, depth_only, draws;
    uint64_t ns;
} ProfPass;

static struct {
    uint64_t replay_ns, draw_total_ns, shader_ns, pretouch_ns, vp_ns;
    uint64_t fetch_ns, ff_ns, ubo_tex_ns, vbo_ns, gx2_draw_ns, barrier_ns, rt_ns;
    uint64_t cb1_ns, tex2d_ns, bind_tex_ns, ubo_inval_ns, zc_guard_ns;
    uint64_t ubo_coh_ns, ubo_cpy_ns, ubo_set_ns, ubo_gmem_ns;
    uint64_t lin_sync_ns, upd_ubo_ns, clear_ns, copy_b2t_ns, copy_t2t_ns, copy_b2b_ns;
    uint32_t submits, draws, depth_only_draws, barriers, ubo_updates, ff_binds;
    uint32_t copy_b2t_cnt, copy_t2t_cnt, copy_b2b_cnt, clear_cnt;
    uint32_t tex2d_hits, tex2d_misses, tex_binds, cb1_lookups;
    uint32_t ubo_zc_hits, ubo_coh_zc_hits, ubo_cache_hits, ubo_ring_misses, ubo_inval_calls, same_sp_hits, same_sp_misses;
    uint32_t ubo_gx2_calls, gmem_hits, gmem_misses, ubo_wraps;
    uint32_t throttled_draws, throttled_env_passes, throttled_shadow_passes, throttle_aliased;
    uint32_t ring_bytes_frame, frames;
    ProfPass  passes[32];
    uint32_t  npasses;
    ProfPass *last_pass;
} s_prof;

static inline uint64_t prof_now(void) { return wiiu_time_ns(); }

static void prof_record_pass_n(uint32_t rt_count, uint32_t w, uint32_t h,
                               uint32_t fmt, uint32_t depth_only, uint32_t ndraws, uint64_t dt) {
    ProfPass *lp = s_prof.last_pass;
    if (__builtin_expect(lp != NULL &&
                         lp->rt_count == rt_count && lp->w == w && lp->h == h &&
                         lp->fmt == fmt && lp->depth_only == depth_only, 1)) {
        lp->draws += ndraws; lp->ns += dt; return;
    }
    for (uint32_t i = 0; i < s_prof.npasses; i++) {
        ProfPass *p = &s_prof.passes[i];
        if (p->rt_count == rt_count && p->w == w && p->h == h &&
            p->fmt == fmt && p->depth_only == depth_only) {
            p->draws += ndraws; p->ns += dt; s_prof.last_pass = p; return;
        }
    }
    if (s_prof.npasses < 32u) {
        ProfPass *p = &s_prof.passes[s_prof.npasses++];
        p->rt_count = rt_count; p->w = w; p->h = h;
        p->fmt = fmt; p->depth_only = depth_only; p->draws = ndraws; p->ns = dt;
        s_prof.last_pass = p;
    }
}

static inline void prof_record_pass(uint32_t rt_count, uint32_t w, uint32_t h,
                                    uint32_t fmt, uint32_t depth_only, uint64_t dt) {
    prof_record_pass_n(rt_count, w, h, fmt, depth_only, 1u, dt);
}

// Arch B C2: Exclusive timing helper preventing rt_ns <-> clear_ns nested double-counting.
static inline void prof_add_excl_rt_clr(uint64_t *dst, uint64_t t0, uint64_t rt0, uint64_t clr0) {
    uint64_t dt  = prof_now() - t0;
    uint64_t sub = (s_prof.rt_ns - rt0) + (s_prof.clear_ns - clr0);
    *dst += (dt > sub) ? (dt - sub) : 0ull;
}

static void prof_on_frame_end(uint64_t frame_count) {
    s_prof.frames++;
    if ((frame_count % 60u) != 0u || s_prof.frames == 0u) return;
    float inv = 1e-6f / (float)s_prof.frames;
    float f   = (float)s_prof.frames;
    LOG("[prof] replay=%.1fms (draw=%.1f: sh=%.1f pret=%.1f vp=%.1f fetch=%.1f ff=%.1f ubo+tex=%.1f[coh=%.1f cpy=%.1f set=%.1f uinv=%.1f gmem=%.1f tex2d=%.1f btex=%.1f] vbo=%.1f gx2draw=%.1f | rt=%.1f zcg=%.1f | lsync=%.1f upd=%.1f(%u) clr=%.1f(%u) b2t=%.1f(%u) t2t=%.1f(%u) b2b=%.1f(%u) bar=%.1f(%u) sub=%u)\n",
        s_prof.replay_ns * inv, s_prof.draw_total_ns * inv,
        s_prof.shader_ns * inv, s_prof.pretouch_ns * inv, s_prof.vp_ns * inv,
        s_prof.fetch_ns * inv, s_prof.ff_ns * inv, s_prof.ubo_tex_ns * inv,
        s_prof.ubo_coh_ns * inv, s_prof.ubo_cpy_ns * inv, s_prof.ubo_set_ns * inv,
        s_prof.ubo_inval_ns * inv, s_prof.ubo_gmem_ns * inv, s_prof.tex2d_ns * inv, s_prof.bind_tex_ns * inv,
        s_prof.vbo_ns * inv, s_prof.gx2_draw_ns * inv,
        s_prof.rt_ns * inv, s_prof.zc_guard_ns * inv,
        s_prof.lin_sync_ns * inv, s_prof.upd_ubo_ns * inv, s_prof.ubo_updates / s_prof.frames,
        s_prof.clear_ns * inv, s_prof.clear_cnt / s_prof.frames,
        s_prof.copy_b2t_ns * inv, s_prof.copy_b2t_cnt / s_prof.frames,
        s_prof.copy_t2t_ns * inv, s_prof.copy_t2t_cnt / s_prof.frames,
        s_prof.copy_b2b_ns * inv, s_prof.copy_b2b_cnt / s_prof.frames,
        s_prof.barrier_ns * inv, s_prof.barriers / s_prof.frames,
        s_prof.submits / s_prof.frames);
    LOG("[prof] cnts/f: draws=%.0f(dep=%.0f) skip=%.0f(env=%.1f shd=%.2f ali=%u) sp=%u/%u ubo(zc=%u czc=%u ch=%u miss=%u uinv=%u set=%u) tex2d=%u/%u gmem=%u/%u btex=%.0f ring=%uK wraps=%.2f drs=%u%%\n",
        s_prof.draws / f, s_prof.depth_only_draws / f,
        s_prof.throttled_draws / f, s_prof.throttled_env_passes / f,
        s_prof.throttled_shadow_passes / f, s_prof.throttle_aliased,
        s_prof.same_sp_hits / s_prof.frames, s_prof.same_sp_misses / s_prof.frames,
        s_prof.ubo_zc_hits / s_prof.frames, s_prof.ubo_coh_zc_hits / s_prof.frames,
        s_prof.ubo_cache_hits / s_prof.frames, s_prof.ubo_ring_misses / s_prof.frames,
        s_prof.ubo_inval_calls / s_prof.frames, s_prof.ubo_gx2_calls / s_prof.frames,
        s_prof.tex2d_hits / s_prof.frames, s_prof.tex2d_misses / s_prof.frames,
        s_prof.gmem_hits / s_prof.frames, s_prof.gmem_misses / s_prof.frames,
        s_prof.tex_binds / f, (s_prof.ring_bytes_frame / s_prof.frames) >> 10,
        s_prof.ubo_wraps / f,
        (unsigned)(g_gx2.frame_drs_scale * 100.0f + 0.5f));
    for (uint32_t i = 0; i < s_prof.npasses; i++) {
        ProfPass *p = &s_prof.passes[i];
        LOG("[prof/pass] rt=%u %ux%u fmt=0x%x dep=%u : draws=%.0f time=%.1fms\n",
            p->rt_count, p->w, p->h, p->fmt, p->depth_only, p->draws / f, p->ns * inv);
    }
    memset(&s_prof, 0, sizeof s_prof);
}
#endif

// ================================================================== Replay pipeline state
#define RSCALE_CACHE_CAP          64u
#define CLEAR_COLOR_UBO_CACHE_CAP 16u

typedef struct ClearColorUboSlot {
    bool     used;
    uint32_t bits[4];
    uint64_t last_frame;
} ClearColorUboSlot;

typedef struct RscaleUboSlot {
    bool     used;
    uint64_t key_hash;
    uint64_t last_frame;
    float    sx;
    float    sy;
    uint32_t tex_mask;
    float    tex_dx[SHADER_PAK_MAX_TEX];
    float    tex_dy[SHADER_PAK_MAX_TEX];
    uint32_t tex_w[SHADER_PAK_MAX_TEX];
    uint32_t tex_h[SHADER_PAK_MAX_TEX];
    float   *buf;
} RscaleUboSlot;

typedef struct LastTexSlot {
    uint64_t       handle;        // 0 = invalid/cleared
    Gx2TexBackend *tb;            // backing texture when handle != 0
    uint32_t       tex_pool_gen;  // even pool gen at bind time (or 0)
    uint32_t       smp_pool_gen;  // even pool gen at bind time (or 0)
    uint32_t       surf_gen;
    uint32_t       tex_mut_gen;   // Wave Q12: g_gx2_tex_mut_gen at bind time
    uint16_t       stamped_frame; // Wave Q12: low 16b of frame_count when tb->last_used_frame stamped
    uint8_t        guest_slot;    // Wave Q4 C4: NVN guest tex slot (0..31, 0xFF = unknown/aux)
    uint8_t        fast_ok;       // Wave Q12: 1 iff immutable non-RT/non-ZC-linear & fast_flags==0
} LastTexSlot;
#ifdef __WIIU__
_Static_assert(sizeof(LastTexSlot) == 32u, "LastTexSlot must fit in 1 Espresso 32B L1d cache line");
#endif

typedef struct LastTexSlotCold {
    uint32_t       view_gen;
    uint32_t       smp_gen;
} LastTexSlotCold;

typedef struct CleanAttrSlot {
    uint32_t page;
    uint32_t gen;
    uint32_t dgen;
    uint8_t  coh;
} CleanAttrSlot;

typedef struct ReplayState {
    NvnProgram    *program;
    uint32_t       bound_stages;

    NvnDescPool   *tex_pool;
    NvnDescPool   *smp_pool;

    // Render targets (value-snapshotted per slot so multi-slice MRTs on the same texture,
    // e.g. 8-MRT 3D ColorCorrection LUT / 6-MRT EnvMap / 2-MRT LightMap, never alias &b->cb!)
    NvnTexture     *rt_color[8];
    NvnTextureView  rt_cview[8];
    uint8_t         rt_has_cview[8];
    GX2ColorBuffer  bound_cb_val[8];
    GX2ColorBuffer *bound_cb[8];
    uint32_t        bound_cb_sgen[8];
    int             rt_count;

    NvnTexture     *rt_depth;
    NvnTextureView  rt_dview;
    uint8_t         rt_has_dview;
    GX2DepthBuffer  bound_db_val;
    GX2DepthBuffer *bound_db;
    uint32_t        bound_db_sgen;
    bool           pass_throttled;
    bool           has_any_rt;           // cached (bound_db != NULL || any bound_cb[i] != NULL)
    bool           pass_drew_any;        // skips empty-pass CB/DB->TEX invalidates in gx2_replay_end_active_pass()
    bool           pass_has_draw;        // set true on any draw; reset false on RT bind/clear for duplicate-clear elision
    uint8_t        pass_clr_cb_mask;     // bit i set if RT slot i was cleared with no intervening draw/copy/RT switch
    GX2ColorBuffer pass_clr_cb[8];
    uint32_t       pass_clr_cb_raw[8][4];
    uint8_t        pass_clr_cb_cmask[8];
    uint8_t        pass_clr_cb_type[8];
    float          pass_clr_cb_drs_x[8];
    float          pass_clr_cb_drs_y[8];
    // Lazy color-clear deferral (elided when first draw is a proven opaque fullscreen quad!)
    uint8_t        pending_clr_cb_mask;
    uint8_t        pending_clr_cb_is_win[8];
    uint32_t       pending_clr_cb_raw[8][4];
    float          pending_clr_cb_col[8][4];
    float          pending_clr_cb_drs_x[8];
    float          pending_clr_cb_drs_y[8];
    // Wave Q4 C1: Deferred depth/stencil clear (supports D32F, D24S8, and HiZ; fuses Color0+D/S when !hiZ!)
    bool           pending_clr_db;
    uint8_t        pending_clr_db_flags;
    uint8_t        pending_clr_db_st_val;
    uint8_t        pending_clr_db_st_mask;
    float          pending_clr_db_val;
    uint32_t       pending_clr_db_bits;
    float          pending_clr_db_drs_x;
    float          pending_clr_db_drs_y;
    bool           in_clear_pipeline;      // R2: skips 6 invariant GX2 calls on consecutive tri clears
    bool           clear_vbo15_bound;      // Wave Q8: VBO slot 15 bound to g_gx2.cas_vbo for clear_tri
    int8_t         last_clear_ubo_idx;     // R2: index in clear_color_ubo_cache[16] (-1 = invalid)
    uint32_t       last_clear_ubo_bits[4]; // R2: 1-slot fast-hit before scanning clear_color_ubo_cache[16]
    uint8_t       *last_clear_ubo_ptr;     // persistent clear_color_ubo_pool pointer only
    const void    *last_clear_bound_ubo;   // last UBO bound to PS slot 14 (survives across game draws!)
    uint32_t       last_clear_w;           // Wave J P3.2c: cached color-only tri-clear rect/cmask
    uint32_t       last_clear_h;
    uint32_t       last_clear_cmask;
    // R1: Lazy RT bind deferred from CMD_SET_RENDER_TARGETS until first clear or draw
    NvnRtRec       pending_rt_rec;
    int            pending_rt_count;
    const uint8_t *pending_rt_next_p;
    bool           pending_rt_bind;
    bool           pass_clr_db_valid;
    GX2DepthBuffer pass_clr_db;
    uint32_t       pass_clr_db_depth_bits;
    uint8_t        pass_clr_db_st_val;
    uint8_t        pass_clr_db_st_mask;
    uint8_t        pass_clr_db_flags;
    float          pass_clr_db_drs_x;
    float          pass_clr_db_drs_y;
    bool           pass_cb_marked_dirty; // skips redundant RT cb_inval_dirty loop on draws 2..N of a pass
    bool           pass_db_marked_dirty; // skips redundant DB db_inval_dirty/db_needs_expand on draws 2..N
    bool           pass_rt_dirty_done;   // single-byte fast-skip when both CB & DB dirty marks are complete
    bool           pass_is_win_rt;       // cached (rt_color[0] && (rt_color[0]->flags & NVN_TEX_HOST_WINDOW))
    bool           pass_counted;         // true once g_gx2.frame_passes++ has been counted for this pass
    bool           pass_drs_applied;     // skips redundant full-MRT apply_current_rt_drs() loops per pass
    bool           pass_need_init_clear; // true when any bound RT still has needs_initial_clear pending
    bool           targets_dirty;        // defers GX2SetColorBuffer/GX2SetDepthBuffer/viewport until first draw!
    uint32_t       draw_slow_flags;      // packed rare per-draw checks tested in draw dispatch
    bool           last_base_inst_nonzero; // tracks sticky SQ_VTX_START_INST_LOC for GX2DrawIndexedEx fast path
    uint32_t       cemu_staged_draws;    // coalesced Cemu GX2Invalidate draw counter within active pass

    // Viewport / scissor / depth range / active RT scale
    float          vp[4];
    int32_t        scissor[4];
    float          depth_range[2];
    bool           vp_valid;
    bool           scissor_valid;
    float          cur_rt_drs_x;     // DRS scale for current bound 3D scene RT (1.0 for UI/swapchain/shadow)
    float          cur_rt_drs_y;
    float          cur_rscale_x;
    float          cur_rscale_y;

    // Fixed-function state
    uint8_t        blend[8][8];
    uint32_t       channel_mask;
    uint32_t       cur_fs_omap_target;
    uint8_t        color_state[4];   // [0]=blendEnableMask [1]=logicOp [2]=alphaTest
    uint8_t        ds_state[8];
    uint8_t        poly_state[4];    // [0]=cull [1]=frontFace [2]=polyMode [3]=offsetEnables
    float          poly_offset[3];   // [0]=factor (slope) [1]=units (constant) [2]=clamp
    NvnMultisampleStateRec ms_state;
    float          blend_color[4];
    float          alpha_ref;
    uint8_t        stencil_ref[2], stencil_mask[2], stencil_val_mask[2];
    bool           prim_restart_en;
    uint32_t       prim_restart_idx;
    bool           render_enable;

    // Vertex input & bindings
    uint32_t              attribs[16];
    int                   nattrib;
    uint16_t              bound_attrib_mask;
    uint16_t              last_missing_attrib_mask;
    uint32_t              streams[16][2]; // [0]=stride, [1]=divisor
    int                   nstream;
    NvnBufRange           vbos[16];
    uint32_t              used_streams;
    uint32_t              eff_used_streams; // used_streams ? used_streams : 1u
    const StreamSwapInfo *cur_stream_swap;
    uint16_t              cur_swap_streams_mask;
    uint32_t              cur_stream_stride[16];
    uint64_t              cur_stream_swap_sig[16];

    // Stage resources (0=VS, 1=FS, 5=CS)
    NvnBufRange    ubos[6][SHADER_PAK_MAX_CBUFS];
    NvnBufRange    ssbos[6][16];
    uint16_t       ssbo_bound_mask[2];
    uint64_t       tex_handles[6][32];
    uint64_t       img_handles[6][8];

    // Copy strides
    uint64_t       copy_row_stride;
    uint64_t       copy_image_stride;

    // Triple-buffered UBO / cbuf-as-2D-texture staging ring (3 x 2 MiB = 6 MiB, 256-byte aligned;
    // shader UBO size clamping + persistent static tex2d cache + cross-submit gmem cache keep wraps at 0!)
    uint8_t       *ubo_ring;
    uint32_t       ubo_ring_half_cap;
    uint32_t       ubo_ring_half;
    uint32_t       ubo_ring_pos;
    uint32_t       ubo_ring_dirty_start;  // UINT32_MAX when clean; flushed ONCE before draw/wrap/flip
    uint32_t       ubo_ring_dirty_end;
    uint32_t       ubo_ring_dirty_modes;
    uint32_t       ubo_batch_start;       // Wave J P3.3b: coalesced ubo_ring_mark_dirty start pos
    bool           ubo_batch_defer_dirty; // Wave J P3.3b: defer per-UBO mark_dirty until batch end
    uint32_t       ubo_half_hwm[3];
    OSTime         ubo_half_ts[3];
    uint32_t       ubo_frame_used_mask;   // bitmask of ubo_ring halves written in the current frame

    // Persistent 256B-aligned GPU helper buffers
    uint8_t       *zero_ubo;           // 256B zeroed UBO for unbound / stripped cbufs
    uint8_t       *zero_cb0;           // 2 KiB static zeroed CB0 when no SSBOs are bound
    uint8_t       *zero_cbuf_tex_buf;  // backing buffer for zero_cbuf_tex
    GX2Texture     zero_cbuf_tex;      // 256x1 UINT_R32_G32_B32_A32 zeroed texture
    uint8_t       *clear_color_ubo_pool; // 16 x 256B = 4 KiB pre-allocated MEM2 clear-color UBO cache
    ClearColorUboSlot clear_color_ubo_cache[CLEAR_COLOR_UBO_CACHE_CAP];
    float         *rscale_step_ubo[8]; // 8 static pre-flushed MEM2 RScale UBOs for 56.25%..100% fast-path
    uint8_t       *rscale_slab;        // Lazy 64 x 1280B = 80 KiB persistent MEM2 slab (zero mid-frame allocs!)
    RscaleUboSlot  rscale_cache[RSCALE_CACHE_CAP]; // 64-slot static MEM2 cache for DRS composite/post-proc
    uint32_t       rscale_cache_rr;
    uint8_t       *dummy_vbo;          // 256B zeroed VBO for attribute-less / missing streams
    GX2Texture    *default_tex;        // cached gx2_default_texture() (B1)
    GX2Texture    *fb_black_tex;       // Wave Q8: cached gx2_get_fallback_texture(GX2_FB_BLACK) for h==0 dedup
    GX2Sampler    *default_smp_lin;    // cached gx2_default_sampler(true) (B1)
    GX2Sampler    *default_smp_pt;     // cached gx2_default_sampler(false) (B1)

    // Per-draw GX2 state/shader deduplication & static SQ GPR cache
    uint32_t         dirty_flags;
    uint8_t          dirty_blend_mask;     // per-RT bitmask of blend targets needing GX2SetBlendControl
    uint8_t          last_depth_slack;     // 0=none, 1=equal
    // HW-value dedup keys for bind_fixed_function_state() (B5; invalidated in gx2_replay_invalidate_state_cache)
    bool             last_hw_cmask_valid;
    uint32_t         last_hw_cmask;
    bool             last_hw_color_ctrl_valid;
    uint16_t         last_hw_color_ctrl;   // [8]=targetEnable, [7:0]=blend_mask
    bool             last_hw_bcolor_valid;
    float            last_hw_bcolor[4];
    bool             last_hw_atest_valid;
    uint8_t          last_hw_atest;        // 0=disabled, 1..7=NVN compare func
    float            last_hw_aref;
    bool             last_hw_ds_only_valid;
    uint32_t         last_hw_ds_only;      // packed (d_test | d_write<<1 | d_func<<2) when !s_test
    bool             last_hw_poly_valid;
    uint32_t         last_hw_poly;         // packed (ff | cull_front | cull_back | pm | po_en)
    bool             last_hw_po_valid;
    float            last_hw_po_units;
    float            last_hw_po_factor;
    float            last_hw_po_clamp;
    bool             last_hw_a2c_valid;
    uint8_t          last_hw_a2c;
    bool             last_hw_line_width_valid;
    float            last_hw_line_width;
    bool             last_hw_point_size_valid;
    float            last_hw_point_size;
    bool             last_hw_cb_valid[8];
    GX2ColorBuffer   last_hw_cb[8];
    bool             last_hw_db_valid;
    GX2DepthBuffer   last_hw_db;
    uint8_t          last_active_rt_mask;
    bool             last_has_depth;
    bool             last_has_stencil;
    uint32_t         last_rt_w;
    uint32_t         last_rt_h;
    float            last_rt_drs_x;
    float            last_rt_drs_y;
    GX2FetchShader  *last_fs;              // HW-bound fetch shader (cleared on clear/ctx_dirty)
    GX2FetchShader  *last_resolved_fs;     // Wave Q8: resolved game fetch shader (survives clears/ctx_dirty!)
    GX2VertexShader *last_vs;
    GX2PixelShader  *last_ps;
    int8_t           last_gpr_tier;        // 0=static(0x30/0xC8), 1=high-VS(0x50/0xA8, only if vs_gprs>48)
    uint32_t         last_win_origin;
    bool             vp_cached;
    float            last_vp[6];           // vx, vy, vw, vh, zn, zf
    struct {
        bool           valid;
        float          params[6];
        GX2ViewportReg reg;
    } vp_reg_cache[4];
    uint8_t          vp_reg_cache_rr;
    bool             scissor_cached;
    uint32_t         last_scissor[4];      // sx, sy, sw, sh
    bool             prim_restart_cached;
    uint32_t         last_prim_restart_idx;
    bool             line_width_cached;
    float            last_line_width;
    bool             point_size_cached;
    float            last_point_size;
    // Cached VS SSBO/GMem layout + hash across draws when SSBO bindings are unchanged
    bool             ssbo_dirty;
    bool             cached_gmem_is_tex;
    uint32_t         cached_gmem_ssbo_mask;
    uint32_t         cached_gmem_total;
    uint32_t         cached_vs_ssbo_off[16];
    uint32_t         cached_vs_ssbo_sz[16];
    uint64_t         cached_gmem_hash;
    struct {
        const void *ptr;
        uint32_t    size;
        const void *guest_src;
        uint32_t    guest_sz;
        uint32_t    guest_dgen;
        bool        guest_coh;
    } last_ubo[2][16];
    uint16_t         last_ubo_live_mask[2];   // bit sl set iff last_ubo[st][sl].guest_src != NULL
    uint16_t         last_ubo_noncoh_mask[2]; // bit sl set iff live && !last_ubo[st][sl].guest_coh
    struct {
        const void *ptr;
        uint32_t    size;
        uint32_t    stride;
        uint64_t    guest_addr;
        uint64_t    guest_size;
        uint64_t    swap_sig;
        uint32_t    dirty_gen;
        bool        is_coh;
    } last_vbo[16];
    uint16_t         last_vbo_live_mask;      // bit s set iff last_vbo[s].guest_addr != 0ull
    uint16_t         last_vbo_noncoh_mask;    // bit s set iff live && !last_vbo[s].is_coh
    const GX2Texture *last_tex[2][16];
    const GX2Sampler *last_smp[2][16];
    LastTexSlot       last_tex_slot[2][16] __attribute__((aligned(32))); // exact 32B/slot (1 Espresso cache line!)
    LastTexSlotCold   last_tex_slot_cold[2][16]; // cold view_gen/smp_gen (pool-gen change path only)
    uint32_t          rt_bound_tex_mask[2]; // bit u set when last_tex[st][u] aliases an RT/gpu_owned image
    uint32_t          cur_sub_gen;
    uint32_t          cur_tex_mut_gen;      // Wave Q12: cached g_gx2_tex_mut_gen per submit/mutation
    uint32_t          cur_tex_pool_gen;
    uint32_t          cur_smp_pool_gen;
    uint32_t          cur_tex_pool_gen_even; // cur_tex_pool_gen if non-zero even, else 0xFFFFFFFFu
    uint32_t          cur_smp_pool_gen_even; // cur_smp_pool_gen if non-zero even, else 0xFFFFFFFFu
    bool              tex_pool_quiescent;    // Wave J P3.3c: cached once per submit / CMD_SET_TEXTURE_POOL
    bool              smp_pool_quiescent;    // Wave J P3.3c: cached once per submit / CMD_SET_SAMPLER_POOL
    NvnProgram       *last_resolved_prog;
    Gx2ShaderProg    *last_resolved_sp;
    uint32_t          last_resolved_origin;
    uint32_t          last_resolved_dmode;
    bool              last_resolved_depth_only;
    struct {
        const uint8_t *src;
        uint64_t       size;
        uint32_t       sub_gen;
        uint32_t       pool_gen;
        uint32_t       tex_w;
        uint32_t       max_tex_h;
        bool           is_host_be;
    } last_tex2d[2][16];
    const Gx2ShaderProg *last_bound_sp;
    uint32_t             last_bind_ring_gen;
    uint32_t             last_bind_tex2d_gen;
    uint32_t             dirty_ubo_mask[2];
    uint32_t             dirty_tex_mask[2];
    uint32_t             dirty_vbo_mask;
    uint64_t             last_ibo_addr;
    uint64_t             last_ibo_bytes;
    uint32_t             last_ibo_sub;
    const void          *last_ibo_ptr;
    uint32_t             last_ibo_ring_gen;
    bool                 last_ibo_coh;
    // Per-frame mid-frame progressive GX2Flush() pacing counters (reset on frame flip)
    uint32_t             mid_flush_count;
    uint32_t             mid_flush_last_draws;
    uint32_t             mid_flush_last_passes;
    uint64_t             mid_flush_last_ns;
    CleanAttrSlot        clean_attr[128]; // 128-entry direct-mapped clean 64 KiB page cache (16B/slot = 1 cache line)
    bool                 dgen_epoch_settled; // R5: true on 2-submit-settled global dirty-gen epoch
    float                last_rscale_x;
    float                last_rscale_y;
    bool                 last_rscale_had_drs;
    bool                 last_vs_rscale_had_drs;
#if GX2_PROF
    uint32_t             pass_prof_draws;
    uint32_t             pass_prof_depth_draws;
    uint64_t             pass_prof_ns;
    uint64_t             pass_prof_depth_ns;
#endif
} ReplayState;

static ReplayState s_st;
#ifdef __WIIU__
// Wave Q12 + Q13: 128B low-32b handle table + 32B packed guest_slot table + 4B immutable-valid bitmask
// (6 Espresso L1d cache lines total) for 4-insn cross-shader texture dedup with ZERO LastTexSlot or
// Gx2TexBackend* MEM2 loads on clean immutable hits!
static uint32_t s_last_tex_handle[2][16] __attribute__((aligned(32)));
static uint8_t  s_last_tex_gslot[2][16]  __attribute__((aligned(32)));
static uint16_t s_tex_fast_valid_mask[2];
static uint16_t s_tex_fast_valid_frame;

static inline void tex_fast_l1_clear_all(void) {
    memset(s_last_tex_handle, 0, sizeof s_last_tex_handle);
    memset(s_last_tex_gslot, 0xFF, sizeof s_last_tex_gslot);
    s_tex_fast_valid_mask[0] = 0u;
    s_tex_fast_valid_mask[1] = 0u;
}

static inline void tex_fast_l1_clear_unit(int st, uint32_t u) {
    s_last_tex_handle[st][u]  = 0u;
    s_last_tex_gslot[st][u]   = 0xFFu;
    s_tex_fast_valid_mask[st] &= (uint16_t)~(1u << u);
}

static inline void tex_fast_l1_sync_unit(int st, uint32_t u, uint64_t h, const LastTexSlot *ts) {
    s_last_tex_handle[st][u] = (uint32_t)h;
    s_last_tex_gslot[st][u]  = ts->guest_slot;
    uint16_t cur_f16 = (uint16_t)g_gx2.frame_count;
    if ((h >> 32) == 0ull && h != 0ull && ts->fast_ok != 0u &&
        ts->tex_pool_gen == s_st.cur_tex_pool_gen_even &&
        ts->smp_pool_gen == s_st.cur_smp_pool_gen_even &&
        ts->tex_mut_gen == s_st.cur_tex_mut_gen &&
        ts->stamped_frame == cur_f16 &&
        s_tex_fast_valid_frame == cur_f16) {
        s_tex_fast_valid_mask[st] |= (uint16_t)(1u << u);
    } else {
        s_tex_fast_valid_mask[st] &= (uint16_t)~(1u << u);
    }
}

static inline void tex_fast_l1_set_gslot(int st, uint32_t u, uint8_t gsl) {
    if (__builtin_expect(s_last_tex_gslot[st][u] != gsl, 0)) {
        s_last_tex_gslot[st][u]              = gsl;
        s_st.last_tex_slot[st][u].guest_slot = gsl;
    }
}
#endif

#define DIRTY_FF_BLEND     (1u << 0)
#define DIRTY_FF_CMASK     (1u << 1)
#define DIRTY_FF_ATEST     (1u << 2)
#define DIRTY_FF_BCOLOR    (1u << 3)
#define DIRTY_FF_COLOR     (DIRTY_FF_BLEND | DIRTY_FF_CMASK | DIRTY_FF_ATEST | DIRTY_FF_BCOLOR)
#define DIRTY_FF_DS        (1u << 4)
#define DIRTY_FF_POLY      (1u << 5)
#define DIRTY_FF_MISC      (1u << 6)
#define DIRTY_FF_ALL       (DIRTY_FF_COLOR | DIRTY_FF_DS | DIRTY_FF_POLY | DIRTY_FF_MISC)
#define DIRTY_FETCH        (1u << 7)
#define DIRTY_VP_SCISSOR   (1u << 8)
#define DIRTY_SHADER_BIND  (1u << 9)
#define DIRTY_PRIM_RESTART (1u << 10)
#define UBO_RING_SLOTS     3u
#define UBO_RING_HALF_SIZE (1024u << 10)
#define UBO_RING_SIZE      (UBO_RING_SLOTS * UBO_RING_HALF_SIZE)

#define RSCALE_STEP_COUNT  8u
#define RSCALE_STEP_FULL   (RSCALE_STEP_COUNT - 1u)
static const float s_rscale_steps[RSCALE_STEP_COUNT] = { 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f, 1.0f };
_Static_assert(sizeof(s_st.rscale_step_ubo) / sizeof(s_st.rscale_step_ubo[0]) == RSCALE_STEP_COUNT,
               "rscale_step_ubo size must match RSCALE_STEP_COUNT");
static bool    s_drs_halfres_unsafe = false;

static inline void gx2_tb_set_drs(Gx2TexBackend *tb, float dx, float dy) {
    // Delegate to gx2_tex_set_drs() so tb->surf_gen ALWAYS bumps when DRS scale changes
    // (preventing tex_handle_dedup_fast from skipping RScale UBO refresh).
    gx2_tex_set_drs(tb, dx, dy);
}

typedef struct Gx2ViewCache {
    uint32_t       entry_gen;
    uint32_t       surf_gen;
    Gx2TexBackend *tb;
    GX2Texture     tex;
} Gx2ViewCache;

// ---- 64-bit FNV-1a helpers (PPC32-portable, no __uint128_t)
static inline uint64_t fnv64_init(void) { return 0xcbf29ce484222325ull; }
static inline uint64_t fnv64_u32(uint64_t h, uint32_t v) {
    return (h ^ (uint64_t)v) * 0x100000001B3ull;
}
static inline uint64_t fnv64_u64(uint64_t h, uint64_t v) {
    h = (h ^ (v & 0xFFFFFFFFull)) * 0x100000001B3ull;
    return (h ^ (v >> 32)) * 0x100000001B3ull;
}

// ================================================================== Per-half-ring, fixed-slot tex2d pools & static GPU caches
// 1. Per-half-ring generation-stamped caches (cleared on flip, wrap, CPU mutation, and compute dispatch)
static uint32_t s_ring_cache_gen = 1u;
static uint32_t s_tex2d_pool_gen = 1u;
static uint32_t s_tex2d_nonce    = 0u;
static uint32_t s_tex2d_dirty_pool_mask = 0u;
static uint32_t s_tex2d_wrap_count      = 0u;
static uint64_t s_ring_reuse_wait_ns    = 0ull;
static uint32_t s_ring_reuse_waits      = 0u;
#if GX2_PROF
static uint32_t s_ubo_frame_start_pos   = 0u;
#endif

// Dedicated fixed-slot, fixed-height, double-buffered MEM2 tex2d pools:
//   - Eliminates Cemu Vulkan 131,072 TextureSamplers descriptor exhaustion (bounded fixed addresses).
//   - Every dynamic slot has +1 extra sentinel row at y = data_rows filled with a monotonic per-upload
//     nonce (defeats Cemu v2.6 _quickStochasticHash() false cache hits; invisible to all integer
//     texelFetch() cb*_tex / gmem_tex shaders).
//   - Precomputes GX2Texture regs ONCE at init via gx2_init_texture_regs_cpu_be() (zero per-draw GX2InitTextureRegs).
//
// Eager MEM2 byte breakdown (width=256 UINT_R32_G32_B32_A32 LINEAR_ALIGNED -> 4,096 B/row):
//   Tier-XS (<=    4 KiB,  1 data row  + 1 sentinel = 256x2  ):     8 KiB (    8,192 B)
//   Tier-S  (<=   16 KiB,  4 data rows + 1 sentinel = 256x5  ):    20 KiB (   20,480 B)
//   Tier-M  (<=   64 KiB, 16 data rows + 1 sentinel = 256x17 ):    68 KiB (   69,632 B)
//   Tier-L  (<=  256 KiB, 64 data rows + 1 sentinel = 256x65 ):   260 KiB (  266,240 B; lazy GMem only)
//   Tier-XL (<= 1024 KiB,256 data rows + 1 sentinel = 256x257): 1,028 KiB (1,052,672 B; lazy GMem only)
//
// Stage-separated double-buffered pools (2 ping-pong halves each; W27 HWM-trimmed -6.0 MiB MEM2!):
//   Measured 3,600-frame full-island HWM: cb0=0/32, fs=8/48,0/16,1/8, vs=57/96,0/36,0/12, gmem=1/32,0/20,0/8
//   s_cb0_tex2d_pool : 2 * (  8*8K)                  =   128 KiB ->  16 fixed LatteTextureVk
//   s_fs_tex2d_pool  : 2 * ( 48*8K +  4*20K + 4*68K) = 1,472 KiB -> 112 fixed LatteTextureVk (4K/slot on real Wii U)
//   s_vs_tex2d_pool  : 2 * (128*8K +  8*20K + 4*68K) = 2,912 KiB -> 280 fixed LatteTextureVk (4K/slot on real Wii U)
//   s_gmem_tex2d_pool: 2 * ( 32*8K +  4*20K + 2*68K) =   944 KiB ->  76 eager LatteTextureVk
//                      + lazy 2*2*260K (1,040 KiB, 4 slots) / 2*2*1028K (4,112 KiB, 4 slots) if GMem > 64 KiB
//   TOTAL EAGER MEM2 = 5,456 KiB Cemu / ~3,600 KiB real Wii U (zero mid-frame wraps in CharaMake & cMapSelect!)
enum {
    TEX2D_TIER_XS     = 0u,
    TEX2D_TIER_S      = 1u,
    TEX2D_TIER_M      = 2u,
    TEX2D_TIER_L      = 3u,
    TEX2D_TIER_XL     = 4u,
    TEX2D_TIER_XS_EXT = 5u, // Lazy overflow for XS tier (VS 160..383; movie_slab-backed)
    TEX2D_TIER_COUNT  = 6u
};

static const uint32_t s_tex2d_tier_data_rows[TEX2D_TIER_COUNT] = { 1u, 4u, 16u, 64u, 256u, 1u };
static uint32_t s_tex2d_wrap_by_tier[4][TEX2D_TIER_COUNT];

typedef struct Tex2dPoolSlot {
    uint8_t   *buf;                // 256B-aligned fixed MEM2 address (never freed until shutdown)
    uint32_t   img_sz;             // surface.imageSize from GX2CalcSurfaceSizeAndAlignment
    uint32_t   dst_row;            // pitch * 16 (4096 B for width=256 LINEAR_ALIGNED)
    uint32_t   data_rows;          // 1, 4, 16, 64, 256
    uint32_t   tex_h;              // data_rows + 1 (includes sentinel nonce row)
    uint32_t   tex_bytes;          // used_sz = min(tex_h * dst_row, img_sz)
    uint32_t   prev_written_bytes; // high-water mark of non-zero data bytes in [0..data_rows*dst_row)
    GX2Texture tex;                // precomputed ONCE at pool init via gx2_init_texture_regs_cpu_be()
} Tex2dPoolSlot;

typedef struct Tex2dPoolTier {
    uint32_t       data_rows;
    uint32_t       tex_h;
    uint32_t       cap_per_half;
    uint32_t       stride;      // aligned slot stride in bytes
    bool           lazy;
    bool           allocated;
    uint8_t       *half_mem[2];
    Tex2dPoolSlot *half_slots[2];
    uint32_t       cursor[2];
    uint32_t       half_hwm[2]; // highest cursor written per half since last GPU TC invalidate
    uint32_t       peak_hwm;    // peak cursor per-half over the current telemetry window (A5)
    uint32_t       frame_allocs;      // unwrapped allocations in current frame (survives mid-frame wraps)
    uint32_t       peak_frame_allocs; // peak unwrapped per-frame allocations over current telemetry window
    uint32_t       dirty_start; // UINT32_MAX when clean
    uint32_t       dirty_end;
    uint64_t       last_used_frame;
    OSTime         last_used_ts;
} Tex2dPoolTier;

typedef struct Tex2dPool {
    const char    *name;
    Tex2dPoolTier  tiers[TEX2D_TIER_COUNT];
    uint32_t       cur_half;
    uint32_t       pool_bit;
    uint32_t       dirty_tier_mask;
    bool           half_touched[2];
    bool           half_needs_wait[2];
    OSTime         half_ts[2];
    uint32_t       cache_gen;
    uint32_t       wraps_frame;
    Tex2dPoolSlot *all_slots;
    uint32_t       all_slots_cnt;
} Tex2dPool;

// Wave P/P.2 + Wave T A4 + Wave W.4/W.5/W.6/W.7F-3/W.9: Right-sized to exact measured Swkbd +
// dense Island + Nook Miles peak HWMs with W.9 XS pool caps:
//   FS   XS cap  32 (eager  32, lazy   0)
//   VS   XS cap 384 (eager 160, lazy 224 in TEX2D_TIER_XS_EXT, movie_slab-backed)
//   GMEM XS cap  48 (eager  48, lazy   0)
#define CB0_POOL_XS_CAP    2u
#define FS_POOL_XS_CAP    32u
#define FS_POOL_XS_EAGER_CAP 32u
#define FS_POOL_XS_LAZY_CAP  (FS_POOL_XS_CAP - FS_POOL_XS_EAGER_CAP)
#define FS_POOL_S_CAP      1u
#define FS_POOL_M_CAP      2u
#define VS_POOL_XS_CAP   384u
#define VS_POOL_XS_EAGER_CAP 160u
#define VS_POOL_XS_LAZY_CAP  (VS_POOL_XS_CAP - VS_POOL_XS_EAGER_CAP)
#define VS_POOL_S_CAP      1u
#define VS_POOL_M_CAP      1u
#define GMEM_POOL_XS_CAP  48u
#define GMEM_POOL_XS_EAGER_CAP 48u
#define GMEM_POOL_XS_LAZY_CAP  (GMEM_POOL_XS_CAP - GMEM_POOL_XS_EAGER_CAP)
#define GMEM_POOL_S_CAP    6u
#define GMEM_POOL_M_CAP    1u
#define GMEM_POOL_L_CAP    2u
#define GMEM_POOL_XL_CAP   2u

#define CB0_POOL_TOTAL_SLOTS  (2u * CB0_POOL_XS_CAP)
#define FS_POOL_TOTAL_SLOTS   (2u * (FS_POOL_XS_CAP + FS_POOL_S_CAP + FS_POOL_M_CAP))
#define VS_POOL_TOTAL_SLOTS   (2u * (VS_POOL_XS_CAP + VS_POOL_S_CAP + VS_POOL_M_CAP))
#define GMEM_POOL_TOTAL_SLOTS (2u * (GMEM_POOL_XS_CAP + GMEM_POOL_S_CAP + GMEM_POOL_M_CAP + GMEM_POOL_L_CAP + GMEM_POOL_XL_CAP))

static Tex2dPoolSlot s_cb0_tex2d_slots[CB0_POOL_TOTAL_SLOTS];
static Tex2dPoolSlot s_fs_tex2d_slots[FS_POOL_TOTAL_SLOTS];
static Tex2dPoolSlot s_vs_tex2d_slots[VS_POOL_TOTAL_SLOTS];
static Tex2dPoolSlot s_gmem_tex2d_slots[GMEM_POOL_TOTAL_SLOTS];

static Tex2dPool s_cb0_tex2d_pool;
static Tex2dPool s_fs_tex2d_pool;
static Tex2dPool s_vs_tex2d_pool;
static Tex2dPool s_gmem_tex2d_pool;

// Wave Q10 G4: Boot-time MEM2 bounds of eager tex2d pools so adjacent dirty/recycled-half
// tier invalidations coalesce safely into minimal GX2Invalidate() calls without spanning game textures.
static uintptr_t s_tex2d_eager_mem_lo = UINTPTR_MAX;
static uintptr_t s_tex2d_eager_mem_hi = 0u;

static inline void tex2d_emit_coalesced_inval(uintptr_t *lo, uintptr_t *hi, uint32_t cnt,
                                              uint32_t mode, uint32_t max_gap, uint32_t max_span) {
    if (cnt == 0u) return;
    for (uint32_t i = 1u; i < cnt; i++) {
        uintptr_t klo = lo[i], khi = hi[i];
        uint32_t j = i;
        while (j > 0u && lo[j - 1u] > klo) {
            lo[j] = lo[j - 1u];
            hi[j] = hi[j - 1u];
            j--;
        }
        lo[j] = klo;
        hi[j] = khi;
    }
    uintptr_t cur_lo = lo[0], cur_hi = hi[0];
    bool cur_eager = (s_tex2d_eager_mem_hi > s_tex2d_eager_mem_lo &&
                      cur_lo >= s_tex2d_eager_mem_lo && cur_hi <= s_tex2d_eager_mem_hi);
    for (uint32_t i = 1u; i < cnt; i++) {
        bool next_eager = (s_tex2d_eager_mem_hi > s_tex2d_eager_mem_lo &&
                           lo[i] >= s_tex2d_eager_mem_lo && hi[i] <= s_tex2d_eager_mem_hi);
        uintptr_t merged_hi = (hi[i] > cur_hi) ? hi[i] : cur_hi;
        if (cur_eager && next_eager &&
            (lo[i] <= cur_hi || (lo[i] - cur_hi) <= (uintptr_t)max_gap) &&
            (merged_hi - cur_lo) <= (uintptr_t)max_span) {
            cur_hi = merged_hi;
        } else {
            GX2Invalidate(mode, (void *)cur_lo, (uint32_t)(cur_hi - cur_lo));
#if defined(GX2_PROF) && GX2_PROF
            s_prof.ubo_inval_calls++;
#endif
            cur_lo    = lo[i];
            cur_hi    = hi[i];
            cur_eager = next_eager;
        }
    }
    GX2Invalidate(mode, (void *)cur_lo, (uint32_t)(cur_hi - cur_lo));
#if defined(GX2_PROF) && GX2_PROF
    s_prof.ubo_inval_calls++;
#endif
}

static inline uint32_t tex2d_tier_for_size(uint32_t bytes) {
    if (bytes <= 4096u)   return TEX2D_TIER_XS;
    if (bytes <= 16384u)  return TEX2D_TIER_S;
    if (bytes <= 65536u)  return TEX2D_TIER_M;
    if (bytes <= 262144u) return TEX2D_TIER_L;
    return TEX2D_TIER_XL;
}

typedef struct RingTex2dCacheEntry {
    // Hot lookup fields packed into the first 32-byte Espresso cache line
    uint32_t       gen;
    const uint8_t *src;
    uint32_t       src_size;   // clamped <= tex_w * max_tex_h * 16 (<= 65536u for 256x16)
    Tex2dPoolSlot *slot;
    uint32_t       sub_gen;
    uint16_t       mut_gen;    // s_cur_mut_gen at insert/validation time
    uint16_t       tex_w;
    uint16_t       max_tex_h;
    bool           is_host_be;
    bool           is_coh;
    bool           is_guest;
    uint8_t        miss_streak; // consecutive cross-submit misses (skips hash/memcmp after >=4, re-probes every 16)
    // Cold validation fields
    uint32_t       p0;         // first 4 KiB guest page (0xFFFFFFFFu if non-guest)
    uint32_t       p1;         // last 4 KiB guest page
    uint32_t       dirty_gen;  // guest dirty_gen at staging time (for !is_coh fast path)
    uint64_t       quick_hash;
} RingTex2dCacheEntry;

#define RING_TEX2D_SETS       128u
#define RING_TEX2D_WAYS       4u
#define RING_TEX2D_CACHE_CAP  (RING_TEX2D_SETS * RING_TEX2D_WAYS)
static RingTex2dCacheEntry s_stage_tex2d_cache[2][RING_TEX2D_CACHE_CAP];
static uint8_t             s_stage_tex2d_rr[2][RING_TEX2D_SETS];
// Precomputed GX2Surface layouts for immutable CB1 & zero_cbuf_tex (tex_w=256, tex_h=1..16)
static GX2Surface          s_tex2d_256_surf[16];
static bool                s_tex2d_256_ready = false;

typedef struct GmemRingCacheEntry {
    uint32_t       gen;
    uint32_t       sub_gen;
    uint64_t       hash;
    uint32_t       gmem_total;
    bool           is_tex;
    uint8_t        ssbo_cnt;
    uint16_t       mut_gen;
    uint16_t       ssbo_coh_mask;
    uint64_t       ssbo_addr[16];
    uint32_t       ssbo_off[16];
    uint32_t       ssbo_sz[16];
    uint32_t       ssbo_p0[16];
    uint32_t       ssbo_p1[16];
    uint32_t       ssbo_dirty_gen[16];
    uint32_t       ubo_sz;
    uint8_t       *ubo_ptr;
    Tex2dPoolSlot *tex_slot;
} GmemRingCacheEntry;

#define GMEM_RING_SETS      16u
#define GMEM_RING_WAYS      4u
#define GMEM_RING_CACHE_CAP (GMEM_RING_SETS * GMEM_RING_WAYS)
static GmemRingCacheEntry s_gmem_ring_cache[GMEM_RING_CACHE_CAP];
static uint8_t            s_gmem_ring_rr[GMEM_RING_SETS];

typedef struct Cb0RingCacheEntry {
    uint32_t       ubo_gen;
    uint32_t       tex_gen;
    uint64_t       hash;
    uint8_t       *ubo_ptr;
    Tex2dPoolSlot *tex_slot;
} Cb0RingCacheEntry;

#define CB0_RING_SETS      8u
#define CB0_RING_WAYS      4u
#define CB0_RING_CACHE_CAP (CB0_RING_SETS * CB0_RING_WAYS)
static Cb0RingCacheEntry s_cb0_ring_cache[CB0_RING_CACHE_CAP];
static uint8_t           s_cb0_ring_rr[CB0_RING_SETS];
static uint8_t           s_cb0_scratch[0x800];

// R3b: Compact 24-byte hot RingUboCacheEntry (PPC32) + parallel 12-byte cold RingUboCacheCold.
// 2-way x 1,024 sets with 1-bit per-set LRU (ZERO 40B MRU struct moves on hit or insert!).
#define RING_UBO_SZ_MASK      0x01FFu
#define RING_UBO_FLAG_NONCOH  0x8000u
#define RING_UBO_PACK_SZ(sz, is_coh) ((uint16_t)(((sz) >> 8) | ((is_coh) ? 0u : RING_UBO_FLAG_NONCOH)))
#define RING_UBO_UNPACK_SZ(e)        (((uint32_t)((e)->sz_blocks & RING_UBO_SZ_MASK)) << 8)
#define RING_UBO_IS_COH(e)           (((e)->sz_blocks & RING_UBO_FLAG_NONCOH) == 0u)
#define RING_UBO_COLD_COH            0x01u
#define RING_UBO_COLD_GUEST          0x02u

typedef struct RingUboCacheEntry {
    const uint8_t *src;
    uint8_t       *dst;
    uint32_t       gen;
    uint32_t       sub_gen;
    uint32_t       src_size;   // clamped <= 65536u (exact GPU bind read range)
    uint16_t       sz_blocks;  // bits [8:0] = sz >> 8 (1..256), bit 15 = !is_coh
    uint16_t       mut_gen;    // s_cur_mut_gen at insert/validation time
} RingUboCacheEntry;

typedef struct RingUboCacheCold {
    uint32_t p0;               // first 4 KiB guest page (0xFFFFFFFFu if non-guest)
    uint32_t dgen;             // guest dirty_gen at staging time (for !is_coh fast path)
    uint16_t p1_delta;         // last 4 KiB guest page offset from p0 (<= 16 for <= 64 KiB)
    uint8_t  flags;            // RING_UBO_COLD_COH | RING_UBO_COLD_GUEST
    uint8_t  miss_streak;      // consecutive cross-submit misses (skips compare after >=2, re-probes every 16)
} RingUboCacheCold;

// Direct-mapped per-frame memoization cache for pass_all_shaders_have_rscale() (512x288 Post-FX DRS):
// avoids scanning up to 512 CmdRecs per Post-FX pass when repeated within a frame.
#define RSCALE_PASS_CACHE_CAP 32u
typedef struct RscalePassCacheEntry {
    const uint8_t    *next_p;
    uint64_t          rt_key;
    const NvnProgram *init_prog;
    uint32_t          gen;
    uint32_t          flags_key;   // depth_only | (bound_stages << 1) | (win_origin << 8) | (depth_mode << 10)
    uint32_t          first_op_sz; // (r->op << 16) | (r->size & 0xFFFFu)
    uint64_t          first_x0;
    bool              result;
} RscalePassCacheEntry;
static RscalePassCacheEntry s_rscale_pass_cache[RSCALE_PASS_CACHE_CAP];
static uint32_t             s_rscale_pass_cache_gen = 1u;

static inline void rscale_pass_cache_invalidate(void) {
    if (__builtin_expect(++s_rscale_pass_cache_gen == 0u, 0)) {
        memset(s_rscale_pass_cache, 0, sizeof s_rscale_pass_cache);
        s_rscale_pass_cache_gen = 1u;
    }
}

// Wave Q5 C6: 128-entry direct-mapped cache (handle -> SimpleBakedInfo) for inspect_simple_baked_dl(),
// invalidated on gx2_replay_forget_* / state invalidation / pool change / GPU sync / frame flip.
#define SIMPLE_BAKED_DL_CACHE_CAP 128u
typedef struct SimpleBakedInfo {
    uint64_t              handle;
    const CmdDrawElemRec *draw_rec;
    const CmdHdr         *end_hdr;
    uint32_t              gen;
    uint32_t              hdr0_op_sz;
    uint64_t              hdr0_word;
    uint64_t              draw_idx;
    uint32_t              draw_cnt;
    uint8_t               draw_flags;
} SimpleBakedInfo;
static SimpleBakedInfo s_simple_baked_dl_cache[SIMPLE_BAKED_DL_CACHE_CAP];
static uint32_t        s_simple_baked_dl_gen = 1u;

static inline void simple_baked_dl_cache_invalidate(void) {
    if (__builtin_expect(++s_simple_baked_dl_gen == 0u, 0)) {
        memset(s_simple_baked_dl_cache, 0, sizeof s_simple_baked_dl_cache);
        s_simple_baked_dl_gen = 1u;
    }
}

// Fingerprint the COMPLETE payload (100% full-content exact, 4x unrolled multiply-free inner loop
// for dual-ALU Espresso PPC750 throughput: zero 5-cycle mullw in the 16B/iter loop, with exact 4B/1B
// tails and full avalanche mix at the end).
static __attribute__((noinline)) uint64_t ubo_content_hash(const uint8_t *src, uint64_t sz, bool swapped) {
    uint32_t n  = (uint32_t)sz;
    uint32_t h0 = 2166136261u ^ n;
    uint32_t h1 = 0x9e3779b9u + n;
    uint32_t h2 = 0x85ebca6bu ^ (n * 33u);
    uint32_t h3 = 0xc2b2ae35u + (n ^ (n >> 16));
    uint32_t i  = 0u;
    if (!swapped) {
        for (; i + 16u <= n; i += 16u) {
            uint32_t v0, v1, v2, v3;
            memcpy(&v0, src + i +  0u, 4u);
            memcpy(&v1, src + i +  4u, 4u);
            memcpy(&v2, src + i +  8u, 4u);
            memcpy(&v3, src + i + 12u, 4u);
            h0 = (h0 * 33u) ^ v0;
            h1 = ((h1 << 5) | (h1 >> 27)) + v1;
            h2 = (h2 * 65u) ^ v2;
            h3 = ((h3 << 13) | (h3 >> 19)) + v3;
        }
        for (; i + 4u <= n; i += 4u) {
            uint32_t v;
            memcpy(&v, src + i, 4u);
            h0 = (h0 * 33u) ^ v;
            h1 = ((h1 << 5) | (h1 >> 27)) + v;
        }
    } else {
        for (; i + 16u <= n; i += 16u) {
            uint32_t v0, v1, v2, v3;
            memcpy(&v0, src + i +  0u, 4u);
            memcpy(&v1, src + i +  4u, 4u);
            memcpy(&v2, src + i +  8u, 4u);
            memcpy(&v3, src + i + 12u, 4u);
            v0 = __builtin_bswap32(v0);
            v1 = __builtin_bswap32(v1);
            v2 = __builtin_bswap32(v2);
            v3 = __builtin_bswap32(v3);
            h0 = (h0 * 33u) ^ v0;
            h1 = ((h1 << 5) | (h1 >> 27)) + v1;
            h2 = (h2 * 65u) ^ v2;
            h3 = ((h3 << 13) | (h3 >> 19)) + v3;
        }
        for (; i + 4u <= n; i += 4u) {
            uint32_t v;
            memcpy(&v, src + i, 4u);
            v = __builtin_bswap32(v);
            h0 = (h0 * 33u) ^ v;
            h1 = ((h1 << 5) | (h1 >> 27)) + v;
        }
    }
    // copy_le32_to_be32 leaves a partial trailing word unchanged.
    for (; i < n; i++) {
        uint32_t b = src[i];
        h2 = (h2 * 33u) ^ b;
        h3 = ((h3 << 7) | (h3 >> 25)) + b;
    }
    uint32_t a = (h0 ^ ((h2 << 13) | (h2 >> 19))) + h3;
    uint32_t b = (h1 ^ ((h3 << 17) | (h3 >> 15))) + h2;
    a = (a ^ (a >> 16)) * 0x85ebca6bu;
    b = (b ^ (b >> 16)) * 0xc2b2ae35u;
    a ^= b >> 13;
    b ^= a >> 11;
    uint64_t h = ((uint64_t)a << 32) | (uint64_t)b;
    return h ? h : 1ull;
}

static uint64_t ubo_quick_hash(const uint8_t *src, uint64_t sz) {
    return ubo_content_hash(src, sz, false);
}

static __attribute__((unused)) uint64_t ubo_quick_hash_bswap32(const uint8_t *src, uint64_t sz) {
    return ubo_content_hash(src, sz, true);
}

// Direct byte-exact compare between guest-LE src and BE-swapped dst (matching copy_le32_to_be32).
// Early-exits on the FIRST differing 32-bit word (or trailing byte) with ZERO hashing!
static inline bool buf_eq_bswap32(const uint8_t *le_src, const uint8_t *be_dst, uint32_t nbytes) {
    uint32_t nwords = nbytes >> 2;
    uint32_t i = 0u;
    for (; i + 4u <= nwords; i += 4u) {
        uint32_t s0, s1, s2, s3, d0, d1, d2, d3;
        memcpy(&s0, le_src + (i + 0u) * 4u, 4u);
        memcpy(&d0, be_dst + (i + 0u) * 4u, 4u);
        if (__builtin_bswap32(s0) != d0) return false;
        memcpy(&s1, le_src + (i + 1u) * 4u, 4u);
        memcpy(&d1, be_dst + (i + 1u) * 4u, 4u);
        if (__builtin_bswap32(s1) != d1) return false;
        memcpy(&s2, le_src + (i + 2u) * 4u, 4u);
        memcpy(&d2, be_dst + (i + 2u) * 4u, 4u);
        if (__builtin_bswap32(s2) != d2) return false;
        memcpy(&s3, le_src + (i + 3u) * 4u, 4u);
        memcpy(&d3, be_dst + (i + 3u) * 4u, 4u);
        if (__builtin_bswap32(s3) != d3) return false;
    }
    for (; i < nwords; i++) {
        uint32_t s, d;
        memcpy(&s, le_src + i * 4u, 4u);
        memcpy(&d, be_dst + i * 4u, 4u);
        if (__builtin_bswap32(s) != d) return false;
    }
    uint32_t done = nwords << 2;
    if (done < nbytes) {
        if (memcmp(le_src + done, be_dst + done, nbytes - done) != 0) return false;
    }
    return true;
}

#ifdef __WIIU__
// Wave Q12: Right-sized 4-way x 512-set UBO ring cache on Wii U (2,048 entries = 72 KiB total L2
// footprint instead of 144 KiB, cutting Core 0 512 KiB L2 pressure in half while keeping 4-way
// associativity & 512B tree-PLRU) + 256B scoped prev-UBO L1 fast-path for shared slots 0..3 only.
#define RING_UBO_SETS       512u
#define RING_UBO_WAYS       4u
#define RING_UBO_CACHE_CAP  (RING_UBO_SETS * RING_UBO_WAYS)
static RingUboCacheEntry s_ring_ubo_cache[RING_UBO_CACHE_CAP] __attribute__((aligned(32)));
static RingUboCacheCold  s_ring_ubo_cold[RING_UBO_CACHE_CAP];
static uint8_t           s_ring_ubo_plru[RING_UBO_SETS];

#define UBO_SLOT_PREV_SLOTS 4u
typedef struct UboSlotPrev {
    const uint8_t *src;
    const void    *dst;
    uint32_t       src_size;
    uint32_t       bind_sz;
    uint32_t       ring_gen;
    uint32_t       sub_gen;
    uint32_t       dgen;
    uint16_t       mut_gen;
    uint8_t        is_coh;
    uint8_t        pad;
} UboSlotPrev;
static UboSlotPrev       s_ubo_slot_prev[2][UBO_SLOT_PREV_SLOTS] __attribute__((aligned(32)));
#else
#define RING_UBO_SETS       1024u
#define RING_UBO_WAYS       2u
#define RING_UBO_CACHE_CAP  (RING_UBO_SETS * RING_UBO_WAYS)
static RingUboCacheEntry s_ring_ubo_cache[RING_UBO_CACHE_CAP] __attribute__((aligned(32)));
static RingUboCacheCold  s_ring_ubo_cold[RING_UBO_CACHE_CAP];
// 1-bit per-set MRU bitmap (128B L1d-resident): bit=0 -> way 0 is MRU (evict way 1); bit=1 -> way 1 is MRU (evict way 0).
static uint32_t          s_ring_ubo_lru[RING_UBO_SETS >> 5];
#endif

static inline void ring_ubo_lru_mark_mru(uint32_t set, uint32_t way) {
#if RING_UBO_WAYS == 4u
    // 3-bit binary-tree PLRU per set: bit0=root (0:left{0,1}, 1:right{2,3}), bit1=left, bit2=right.
    uint8_t b = s_ring_ubo_plru[set];
    if (way < 2u) {
        b = (uint8_t)((b & ~3u) | ((way & 1u) << 1));
    } else {
        b = (uint8_t)((b & ~5u) | 1u | ((way & 1u) << 2));
    }
    s_ring_ubo_plru[set] = b;
#else
    uint32_t word = s_ring_ubo_lru[set >> 5];
    uint32_t bit  = 1u << (set & 31u);
    uint32_t want = way ? (word | bit) : (word & ~bit);
    if (want != word) s_ring_ubo_lru[set >> 5] = want;
#endif
}

static inline uint32_t ring_ubo_lru_victim(uint32_t set) {
#if RING_UBO_WAYS == 4u
    uint8_t b = s_ring_ubo_plru[set];
    if ((b & 1u) == 0u) {
        return ((b & 4u) == 0u) ? 3u : 2u;
    }
    return ((b & 2u) == 0u) ? 1u : 0u;
#else
    return (((s_ring_ubo_lru[set >> 5] >> (set & 31u)) & 1u) ^ 1u);
#endif
}

// R3a: Strong definition in runtime/nvn/objects.c; weak 0u fallback keeps standalone tests linking cleanly.
__attribute__((weak)) volatile uint32_t g_nvn_has_no_access_pool = 0u;
// Wave Q12: Strong definition in runtime/nvn/gx2/gx2_textures.c; weak fallback keeps standalone tests linking cleanly.
__attribute__((weak)) volatile uint32_t g_gx2_tex_mut_gen = 1u;

static inline void refresh_tex_mut_gen(void) {
#ifdef __WIIU__
    uint32_t g = __atomic_load_n(&g_gx2_tex_mut_gen, __ATOMIC_ACQUIRE);
    if (__builtin_expect(g != s_st.cur_tex_mut_gen, 0)) {
        s_st.cur_tex_mut_gen     = g;
        s_tex_fast_valid_mask[0] = 0u;
        s_tex_fast_valid_mask[1] = 0u;
    }
#endif
}

// R1 + Wave Q6: 64-slot direct-mapped pass-RT cache (NvnTexture*, view_hash) -> (GX2ColorBuffer*/GX2DepthBuffer*, surf_gen).
#define PASS_RT_CACHE_CAP 64u
typedef struct PassRtCbCacheEntry {
    uint32_t          gen;
    const NvnTexture *tex;
    uint32_t          view_hash;
    uint8_t           has_view;
    NvnTextureView    view;
    uint32_t          surf_gen;
    GX2SurfaceFormat  cb_fmt;
    GX2ColorBuffer   *cb;
} PassRtCbCacheEntry;

typedef struct PassRtDbCacheEntry {
    uint32_t          gen;
    const NvnTexture *tex;
    uint32_t          view_hash;
    uint8_t           has_view;
    NvnTextureView    view;
    uint32_t          surf_gen;
    GX2DepthBuffer   *db;
} PassRtDbCacheEntry;

static PassRtCbCacheEntry s_pass_rt_cb_cache[PASS_RT_CACHE_CAP];
static PassRtDbCacheEntry s_pass_rt_db_cache[PASS_RT_CACHE_CAP];
static uint32_t           s_pass_rt_cache_gen = 1u;

static inline void pass_rt_cache_invalidate(void) {
    if (__builtin_expect(++s_pass_rt_cache_gen == 0u, 0)) {
        memset(s_pass_rt_cb_cache, 0, sizeof s_pass_rt_cb_cache);
        memset(s_pass_rt_db_cache, 0, sizeof s_pass_rt_db_cache);
        s_pass_rt_cache_gen = 1u;
    }
}

static inline uint32_t pass_rt_view_hash(uint8_t has_view, const NvnTextureView *v) {
    if (!has_view || !v) return 0u;
    uint32_t h = (uint32_t)v->setmask * 0x9e3779b1u;
    h ^= (uint32_t)v->base_level ^ ((uint32_t)v->min_layer << 8) ^ ((uint32_t)v->num_layers << 16);
    h ^= (v->format * 0x85ebca6bu);
    return h;
}

static inline uint32_t pass_rt_cache_slot(const NvnTexture *t, uint32_t vh) {
    uint32_t x = (uint32_t)((uintptr_t)t >> 5) ^ (uint32_t)((uintptr_t)t >> 11) ^ vh ^ (vh >> 4);
    return x & (PASS_RT_CACHE_CAP - 1u);
}

// R5: L1d-resident 1.7 KiB bitmap of verified clean non-coherent 64 KiB attribute pages during a settled epoch.
#define SETTLED_ATTR_WORDS ((GX2_DIRTY_PAGES + 31u) >> 5)
static uint32_t s_settled_clean_attr_bmp[SETTLED_ATTR_WORDS];
static bool     s_settled_clean_attr_any = false;

static inline void settled_clean_attr_invalidate(void) {
    s_st.dgen_epoch_settled = false;
    if (s_settled_clean_attr_any) {
        memset(s_settled_clean_attr_bmp, 0, sizeof s_settled_clean_attr_bmp);
        s_settled_clean_attr_any = false;
    }
}

// Wave H: Lightweight atomic u32 getter (replaces 500B per-submit acnh_perf_get_stats() copy).
// Weak fallback body keeps 0 undefined weak relocs if linked standalone without acnh_perf_hooks.o.
__attribute__((weak)) uint32_t acnh_perf_get_worldao_skips_u32(void) {
    return 0u;
}
static bool              s_sub_cpu_gates_worldao;

// Wave H + R1: Packed rare per-draw check bitmask in s_st.draw_slow_flags (zero on 95%+ steady draws).
#define DRAW_SLOW_THROTTLED       (1u << 0)  // s_st.pass_throttled
#define DRAW_SLOW_NO_RT           (1u << 1)  // !s_st.has_any_rt
#define DRAW_SLOW_UPD_UBO         (1u << 2)  // s_upd_dirty_pending
#define DRAW_SLOW_NEED_INIT_CLEAR (1u << 3)  // s_st.pass_need_init_clear
#define DRAW_SLOW_PENDING_CLR     (1u << 4)  // s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db
#define DRAW_SLOW_TARGETS_DIRTY   (1u << 5)  // !g_gx2.in_render_pass || s_st.targets_dirty || g_gx2.ctx_dirty
#define DRAW_SLOW_NEED_FIRST_DRAW (1u << 6)  // !s_st.pass_has_draw
#define DRAW_SLOW_RT_DIRTY_TODO   (1u << 7)  // !s_st.pass_rt_dirty_done
#define DRAW_SLOW_RENDER_TRACE    (1u << 8)  // g_acnh_render_trace_active != 0u
#define DRAW_SLOW_DIAG_SERIAL     (1u << 9)  // s_force_draw_serial
#define DRAW_SLOW_PENDING_RT      (1u << 10) // s_st.pending_rt_bind

static inline void clear_pipeline_leave(void) {
    s_st.in_clear_pipeline = false;
    s_st.last_clear_w      = 0u;
    s_st.last_clear_h      = 0u;
    s_st.last_clear_cmask  = 0u;
}

// Forward declaration (implemented after s_upd_dirty_pending & s_force_draw_serial definitions).
static inline void sync_draw_slow_flags(void);

// Wave H + Wave Q10 G1: Per-submit global dirty-gen epoch short-circuit trackers for non-coherent
// last_ubo/last_vbo and settled clean attribute bitmap; excludes Core 0's own non-attr UBO updates
// via exact per-submit delta matching (cur_global_dgen - s_dgen_epoch_ref_gd == s_sub_nonattr_upd_bumps).
static uint32_t s_last_sub_global_dgen       = 0u;
static uint32_t s_dgen_settled_epoch         = 0u;
static uint32_t s_dgen_epoch_ref_gd          = 0u;
static uint32_t s_sub_nonattr_upd_bumps      = 0u;
static bool     s_dgen_epoch_armed           = false;
static uint32_t s_local_noncoh_bump_gen      = 1u;
static uint32_t s_last_sub_local_noncoh_gen  = 0u;

// Aliasing-safe temporal pass throttling for expensive low-frequency offscreen passes:
//   - Pinned persistent 768x768 / 512x512 fmt=0x32 shadow map (s_shadow_persist in MEM1):
//     15 Hz normal (1/2 frames), 10 Hz static camera (1/3 frames), immediate on camera cut!
//   - Square RGBA16F (0x29) 256..512 ActorEnvMapField passes: cadence 16 (~2 Hz) with
//     per-face / per-subpass time-slicing across frames (ZERO 1,230-draw spikes, full warmup!).
typedef struct PassThrottleEntry {
    bool     used;
    uint64_t addr;
    uint64_t size;
    uint32_t debug_id;
    uint32_t w, h, fmt;
    uint8_t  is_depth;
    uint8_t  aliased;
    uint8_t  cadence;
    uint32_t warmup_renders;
    uint64_t last_drawn_frame;
    uint64_t seen_frame;
    uint32_t frame_sub_seq;
    uint32_t max_subs;
} PassThrottleEntry;

#define PASS_THROTTLE_CAP 64u
static PassThrottleEntry s_pass_throttle[PASS_THROTTLE_CAP];
static uint32_t          s_pass_throttle_rr           = 0u;
static uint32_t          s_pass_throttle_active_count = 0u;
static uint32_t          s_pass_throttle_max_used     = 0u;

typedef struct ColorLutThrottleState {
    bool     active;
    bool     aliased;
    uint64_t addr;
    uint64_t size;
    uint64_t debug_id;
    uint32_t w, h, depth;
    uint32_t warmup_renders;
    uint64_t last_drawn_frame;
    uint64_t last_eval_frame;
    bool     skip_this_frame;
    bool     has_prev_hash;
    uint64_t prev_ubo_hash;
} ColorLutThrottleState;

static ColorLutThrottleState s_clut_throttle;

static bool clut_peek_fs_ubo_hash(const uint8_t *next_p, uint64_t *out_hash) {
    uint64_t ubo_addr[2] = { 0ull, 0ull };
    uint64_t ubo_sz[2]   = { 0ull, 0ull };
    const uint8_t  *stk_p[2] = { next_p, NULL };
    const uint64_t *stk_call_sub = NULL;
    uint32_t        stk_sub_i = 0u, stk_sub_n = 0u;
    int             sp = 0;
    for (int step = 0; sp >= 0 && step < 128; step++) {
        const uint8_t *p = stk_p[sp];
        if (!p) { sp--; continue; }
        const CmdHdr *h = (const CmdHdr *)p;
        if (h->op == CMD_END) {
            if (sp == 1 && stk_call_sub && stk_sub_i < stk_sub_n) {
                stk_p[1] = (const uint8_t *)(uintptr_t)stk_call_sub[stk_sub_i++];
                continue;
            }
            sp--;
            continue;
        }
        if (h->op == CMD_SET_RENDER_TARGETS ||
            h->op == CMD_DRAW_ARRAYS || h->op == CMD_DRAW_ELEMENTS ||
            h->op == CMD_DRAW_ARRAYS_INDIRECT || h->op == CMD_DRAW_ELEMENTS_INDIRECT) {
            break;
        }
        if (h->op == CMD_JUMP) {
            if (h->size < sizeof(CmdRec1)) break;
            stk_p[sp] = (const uint8_t *)(uintptr_t)((const CmdRec1 *)p)->x[0];
            continue;
        }
        if (h->op == CMD_CALL) {
            if (h->size < sizeof(CmdRec1) || h->hdr_sz > h->size) break;
            stk_p[sp] = p + h->size;
            uint32_t n     = (uint32_t)((const CmdRec1 *)p)->x[0];
            uint32_t max_n = (h->size - h->hdr_sz) / (uint32_t)sizeof(uint64_t);
            if (n > max_n) n = max_n;
            if (sp == 0 && n > 0u) {
                const uint64_t *sub = (const uint64_t *)(p + h->hdr_sz);
                stk_call_sub = sub;
                stk_sub_i    = 1u;
                stk_sub_n    = n;
                stk_p[1]     = (const uint8_t *)(uintptr_t)sub[0];
                sp           = 1;
                continue;
            }
            break;
        }
        // FS CB3 = NVN UBO slot 0, FS CB4 = NVN UBO slot 1
        if (h->op == CMD_BIND_UNIFORM_BUFFERS && h->size >= sizeof(CmdBindRec) &&
            h->hdr_sz <= h->size && ((const CmdBindRec *)p)->a == 1u) {
            const CmdBindRec *rb = (const CmdBindRec *)p;
            uint32_t first = rb->b;
            uint32_t count = rb->c;
            uint32_t max_n = (h->size - h->hdr_sz) / (uint32_t)sizeof(NvnBufRange);
            if (count > max_n) count = max_n;
            const NvnBufRange *br = (const NvnBufRange *)(p + h->hdr_sz);
            for (uint32_t i = 0; i < count; i++) {
                uint32_t sl = first + i;
                if (sl < 2u && br[i].address >= GUEST_LO && br[i].size > 0ull &&
                    br[i].address < GUEST_HI) {
                    ubo_addr[sl] = br[i].address;
                    ubo_sz[sl]   = br[i].size;
                }
            }
            if (ubo_addr[0] && ubo_addr[1]) break;
        }
        if (h->size < sizeof(CmdHdr)) break;
        stk_p[sp] = p + h->size;
    }
    for (int sl = 0; sl < 2; sl++) {
        if (!ubo_addr[sl] && s_st.ubos[1][sl].address >= GUEST_LO &&
            s_st.ubos[1][sl].size > 0ull && s_st.ubos[1][sl].address < GUEST_HI) {
            ubo_addr[sl] = s_st.ubos[1][sl].address;
            ubo_sz[sl]   = s_st.ubos[1][sl].size;
        }
    }
    if (!ubo_addr[0] && !ubo_addr[1]) return false;
    uint64_t h = fnv64_init();
    for (int sl = 0; sl < 2; sl++) {
        if (!ubo_addr[sl]) { h = fnv64_u32(h, 0u); continue; }
        uint64_t avail = GUEST_HI - ubo_addr[sl];
        uint32_t len   = (ubo_sz[sl] < 2048ull) ? (uint32_t)ubo_sz[sl] : 2048u;
        if ((uint64_t)len > avail) len = (uint32_t)avail;
        const uint8_t *src = (const uint8_t *)g_cptr(ubo_addr[sl]);
        h = fnv64_u32(h, (uint32_t)ubo_sz[sl]);
        uint32_t i = 0u;
        for (; i + 4u <= len; i += 4u) {
            uint32_t v; memcpy(&v, src + i, 4);
            h = fnv64_u32(h, v);
        }
        for (; i < len; i++) h = (h ^ src[i]) * 0x100000001B3ull;
    }
    *out_hash = h ? h : 1ull;
    return true;
}

typedef struct ShadowThrottleState {
    uint32_t warmup_renders;
    uint64_t last_drawn_frame;
    uint64_t last_eval_frame;
    bool     skip_this_frame;
    uint8_t  prev_ubo_64[64];
    bool     has_prev_ubo;
} ShadowThrottleState;

static ShadowThrottleState s_shadow_throttle;

static inline bool is_pinned_shadow_rt(const NvnTexture *d0) {
    return d0 && d0->format == 0x32u &&
           ((d0->width == 768u && d0->height == 768u) ||
            (d0->width == 512u && d0->height == 512u)) &&
           d0->target == 1u && d0->levels <= 1u && d0->layout.layers <= 1u;
}

static __attribute__((unused)) bool shadow_peek_vs_ubo_64(const uint8_t *next_p, uint8_t out_64[64]) {
    uint64_t ubo_addr = 0ull;
    // Scan ahead up to 128 records (peeking 1 level into CMD_CALL) for first VS UBO slot 0/1 (>= 64B)
    const uint8_t  *stk_p[2] = { next_p, NULL };
    const uint64_t *stk_call_sub = NULL;
    uint32_t        stk_sub_i = 0u, stk_sub_n = 0u;
    int             sp = 0;
    for (int step = 0; sp >= 0 && step < 128; step++) {
        const uint8_t *p = stk_p[sp];
        if (!p) { sp--; continue; }
        const CmdHdr *h = (const CmdHdr *)p;
        if (h->op == CMD_END) {
            if (sp == 1 && stk_call_sub && stk_sub_i < stk_sub_n) {
                stk_p[1] = (const uint8_t *)(uintptr_t)stk_call_sub[stk_sub_i++];
                continue;
            }
            sp--;
            continue;
        }
        if (h->op == CMD_SET_RENDER_TARGETS ||
            h->op == CMD_DRAW_ARRAYS || h->op == CMD_DRAW_ELEMENTS ||
            h->op == CMD_DRAW_ARRAYS_INDIRECT || h->op == CMD_DRAW_ELEMENTS_INDIRECT) {
            break;
        }
        if (h->op == CMD_JUMP) {
            if (h->size < sizeof(CmdRec1)) break;
            stk_p[sp] = (const uint8_t *)(uintptr_t)((const CmdRec1 *)p)->x[0];
            continue;
        }
        if (h->op == CMD_CALL) {
            if (h->size < sizeof(CmdRec1) || h->hdr_sz > h->size) break;
            stk_p[sp] = p + h->size;
            uint32_t n     = (uint32_t)((const CmdRec1 *)p)->x[0];
            uint32_t max_n = (h->size - h->hdr_sz) / (uint32_t)sizeof(uint64_t);
            if (n > max_n) n = max_n;
            if (sp == 0 && n > 0u) {
                const uint64_t *sub = (const uint64_t *)(p + h->hdr_sz);
                stk_call_sub = sub;
                stk_sub_i    = 1u;
                stk_sub_n    = n;
                stk_p[1]     = (const uint8_t *)(uintptr_t)sub[0];
                sp           = 1;
                continue;
            }
            break;
        }
        if (h->op == CMD_BIND_UNIFORM_BUFFERS && h->size >= sizeof(CmdBindRec) &&
            h->hdr_sz <= h->size && ((const CmdBindRec *)p)->a == 0u) {
            const CmdBindRec *rb = (const CmdBindRec *)p;
            uint32_t first = rb->b;
            uint32_t count = rb->c;
            uint32_t max_n = (h->size - h->hdr_sz) / (uint32_t)sizeof(NvnBufRange);
            if (count > max_n) count = max_n;
            const NvnBufRange *br = (const NvnBufRange *)(p + h->hdr_sz);
            for (uint32_t i = 0; i < count; i++) {
                uint32_t sl = first + i;
                if (sl <= 1u && br[i].address >= GUEST_LO && br[i].size >= 64ull &&
                    br[i].address + 64ull <= GUEST_HI) {
                    ubo_addr = br[i].address;
                    if (sl == 0u) break;
                }
            }
            if (ubo_addr) break;
        }
        if (h->size < sizeof(CmdHdr)) break;
        stk_p[sp] = p + h->size;
    }
    if (!ubo_addr) {
        if (s_st.ubos[0][0].address >= GUEST_LO && s_st.ubos[0][0].size >= 64ull &&
            s_st.ubos[0][0].address + 64ull <= GUEST_HI) {
            ubo_addr = s_st.ubos[0][0].address;
        } else if (s_st.ubos[0][1].address >= GUEST_LO && s_st.ubos[0][1].size >= 64ull &&
                   s_st.ubos[0][1].address + 64ull <= GUEST_HI) {
            ubo_addr = s_st.ubos[0][1].address;
        }
    }
    if (!ubo_addr) return false;
    memcpy(out_64, g_cptr(ubo_addr), 64u);
    return true;
}

static __attribute__((unused)) float shadow_ubo_max_diff(const uint8_t a[64], const uint8_t b[64]) {
    if (memcmp(a, b, 64u) == 0) return 0.0f;
    float max_d = 0.0f;
    for (uint32_t i = 0; i < 16u; i++) {
        uint32_t ua = le_ld32(a + i * 4u);
        uint32_t ub = le_ld32(b + i * 4u);
        float fa, fb;
        memcpy(&fa, &ua, 4);
        memcpy(&fb, &ub, 4);
        if (!isfinite(fa) || !isfinite(fb)) continue;
        float d = fabsf(fa - fb);
        if (d > max_d) max_d = d;
    }
    return max_d > 0.0f ? max_d : 0.001f;
}

static inline uint64_t rt_approx_bytes(const NvnTexture *t, bool is_depth) {
    uint32_t bpb = (t->layout.fmt && t->layout.fmt->bpb) ? t->layout.fmt->bpb : (is_depth ? 2u : 4u);
    uint64_t sz  = (uint64_t)t->width * (uint64_t)t->height * (uint64_t)bpb;
    return sz ? sz : 4096ull;
}

static void pass_throttle_note_rt(const NvnTexture *t, bool is_depth) {
    bool clut_watch = (s_clut_throttle.active && !s_clut_throttle.aliased);
    if (__builtin_expect(s_pass_throttle_active_count == 0u && !clut_watch, 1)) return;
    if (!t || !t->addr) return;
    // Pinned 768x768 / 512x512 D16 shadow map has its own persistent MEM1 surface independent of guest pool aliasing
    if (is_depth && is_pinned_shadow_rt(t)) return;
    uint64_t t_end = t->addr + rt_approx_bytes(t, is_depth);
    if (clut_watch) {
        if (!(t->addr == s_clut_throttle.addr && t->width == s_clut_throttle.w &&
              t->height == s_clut_throttle.h && t->format == 0x3Fu && !is_depth)) {
            if (s_clut_throttle.addr < t_end &&
                (s_clut_throttle.addr + s_clut_throttle.size) > t->addr) {
                s_clut_throttle.aliased = true;
#if GX2_PROF
                s_prof.throttle_aliased++;
#endif
            }
        }
    }
    if (s_pass_throttle_active_count == 0u) return;
    for (uint32_t i = 0; i < s_pass_throttle_max_used; i++) {
        PassThrottleEntry *e = &s_pass_throttle[i];
        if (!e->used || e->aliased) continue;
        if (e->addr == t->addr && e->w == t->width && e->h == t->height &&
            e->fmt == t->format && e->is_depth == (uint8_t)is_depth) {
            continue;
        }
        uint64_t e_end = e->addr + e->size;
        if (e->addr < t_end && e_end > t->addr) {
            e->aliased = 1u;
            if (s_pass_throttle_active_count > 0u) s_pass_throttle_active_count--;
#if GX2_PROF
            s_prof.throttle_aliased++;
#endif
        }
    }
}

static bool pass_throttle_is_skipping_tex(const NvnTexture *t, bool is_depth, const NvnTextureView *view) {
    if (!t) return false;
    uint64_t fc = g_gx2.frame_count;
    if (fc == 0ull) return false;
    if (!is_depth && s_clut_throttle.active && !s_clut_throttle.aliased &&
        s_clut_throttle.warmup_renders >= 4u &&
        t->debug_id == s_clut_throttle.debug_id &&
        s_clut_throttle.last_eval_frame == fc) {
        return s_clut_throttle.skip_this_frame;
    }
    // Object shadows follow animated geometry every rendered frame. A static light/view
    // matrix says nothing about moving casters; never discard depth clears or draws here.
    if (is_depth) return false;
#ifdef ACNH_PERF_HAS_WORLDAO
    // D2: Narrow CPU WorldAoMap gating exclusion strictly to 386x386 WorldAoMap so secondary
    // 384x384 / 320x320 fmt=0x29 envmap passes retain cadence-16 GPU throttling!
    if (!is_depth && s_sub_cpu_gates_worldao && t->format == 0x29u &&
        t->width == 386u && t->height == 386u) {
        return false;
    }
#endif
    if (!t->addr || s_pass_throttle_active_count == 0u) return false;
    for (uint32_t i = 0; i < s_pass_throttle_max_used; i++) {
        const PassThrottleEntry *e = &s_pass_throttle[i];
        if (e->used && !e->aliased && e->warmup_renders >= 8u && e->cadence > 1u &&
            e->addr == t->addr && e->w == t->width && e->h == t->height &&
            e->fmt == t->format && e->is_depth == (uint8_t)is_depth &&
            e->debug_id == t->debug_id) {
            if (!is_depth && e->cadence >= 16u && t->layout.layers > 1u) {
                uint32_t total_subs = (t->layout.layers > 6u) ? 6u : t->layout.layers;
                uint32_t min_layer  = (view && (view->setmask & 2u)) ? view->min_layer : 0u;
                uint32_t sub = min_layer % total_subs;
                uint32_t slot_frame = (sub * 16u) / total_subs;
                return ((fc % 16ull) != (uint64_t)slot_frame);
            }
            return (e->last_drawn_frame < fc && (fc - e->last_drawn_frame) < (uint64_t)e->cadence);
        }
    }
    return false;
}

int gx2_clut_is_aliased(void) {
#ifdef __WIIU__
    return (*(const volatile bool *)&s_clut_throttle.active &&
            *(const volatile bool *)&s_clut_throttle.aliased) ? 1 : 0;
#else
    return (__atomic_load_n(&s_clut_throttle.active, __ATOMIC_RELAXED) &&
            __atomic_load_n(&s_clut_throttle.aliased, __ATOMIC_RELAXED)) ? 1 : 0;
#endif
}

static bool pass_throttle_evaluate(const NvnRtRec *rt, int n, const uint8_t *next_p) {
    // First record every bound RT so any DynamicTextureAllocator overlap immediately marks aliased=1
    for (int i = 0; i < n; i++) {
        if (rt->tex[i]) pass_throttle_note_rt(rt->tex[i], false);
    }
    if (rt->depth) pass_throttle_note_rt(rt->depth, true);

    uint64_t fc = g_gx2.frame_count;

    // If CPU-side pass gating in acnh_perf_hooks already skips shadow/WorldAoMap before NVN recording,
    // never double-skip the active frames that CPU explicitly chose to emit!
#ifdef ACNH_PERF_HAS_WORLDAO
    bool cpu_gates_worldao = s_sub_cpu_gates_worldao;
#else
    bool cpu_gates_worldao = false;
#endif

    // Preserve the dedicated shadow target, but do not decimate GPU depth passes.
    // CPU and GPU gates used different cadences and the GPU gate only inspected camera
    // matrices, so visible animated casters acquired stale, stepping shadows.
    if (n == 0 && rt->depth) {
        return false;
    }

    // 1b. 8-MRT ColorCorrection 3D LUT pass (n == 8 && rt->tex[0]->format == 0x3Fu):
    //     Verify non-aliased, warmup 4 frames, hash FS CB3/CB4 UBO (64B peek),
    //     skip when unchanged (cadence 8 safety refresh, instant refresh on UBO delta / scene change)!
    if (n == 8 && rt->tex[0] && rt->tex[0]->format == 0x3Fu &&
        !(rt->tex[0]->flags & NVN_TEX_HOST_WINDOW) && rt->tex[0]->addr &&
        g_gx2.last_frame_draws >= 60u) {
        const NvnTexture *c0 = rt->tex[0];
        uint32_t d_slices = (c0->depth > 1u) ? c0->depth : (c0->layout.layers > 1u ? c0->layout.layers : 1u);
        uint64_t lut_sz   = rt_approx_bytes(c0, false) * (uint64_t)d_slices;
        bool scene_reset  = (!s_clut_throttle.active ||
                             s_clut_throttle.debug_id != c0->debug_id ||
                             s_clut_throttle.addr     != c0->addr ||
                             s_clut_throttle.w        != c0->width ||
                             s_clut_throttle.h        != c0->height ||
                             s_clut_throttle.depth    != d_slices ||
                             (s_clut_throttle.last_eval_frame > 0ull && fc > s_clut_throttle.last_eval_frame + 2ull));
        if (scene_reset) {
            memset(&s_clut_throttle, 0, sizeof s_clut_throttle);
            s_clut_throttle.active   = true;
            s_clut_throttle.addr     = c0->addr;
            s_clut_throttle.size     = lut_sz;
            s_clut_throttle.debug_id = c0->debug_id;
            s_clut_throttle.w        = c0->width;
            s_clut_throttle.h        = c0->height;
            s_clut_throttle.depth    = d_slices;
        }
        if (s_clut_throttle.aliased) return false;
        // All 8-MRT slice batches of the 3D LUT in the same frame stay strictly atomic
        if (s_clut_throttle.last_eval_frame == fc) {
            return s_clut_throttle.skip_this_frame;
        }
        uint64_t cur_hash = 0ull;
        bool has_hash = clut_peek_fs_ubo_hash(next_p, &cur_hash);
        if (s_clut_throttle.warmup_renders < 4u || fc == 0ull) {
            s_clut_throttle.warmup_renders++;
            s_clut_throttle.last_drawn_frame = fc;
            s_clut_throttle.last_eval_frame  = fc;
            s_clut_throttle.skip_this_frame  = false;
            if (has_hash) {
                s_clut_throttle.prev_ubo_hash = cur_hash;
                s_clut_throttle.has_prev_hash = true;
            }
            return false;
        }
        bool ubo_changed = (has_hash && s_clut_throttle.has_prev_hash && cur_hash != s_clut_throttle.prev_ubo_hash);
        if (!ubo_changed && s_clut_throttle.last_drawn_frame < fc &&
            (fc - s_clut_throttle.last_drawn_frame) < 8ull) {
            s_clut_throttle.last_eval_frame = fc;
            s_clut_throttle.skip_this_frame = true;
            return true;
        }
        s_clut_throttle.last_drawn_frame = fc;
        s_clut_throttle.last_eval_frame  = fc;
        s_clut_throttle.skip_this_frame  = false;
        if (has_hash) {
            s_clut_throttle.prev_ubo_hash = cur_hash;
            s_clut_throttle.has_prev_hash = true;
        }
        return false;
    }

    const NvnTexture *target = NULL;
    uint32_t cadence = 0u;
    bool is_depth = false;
    bool is_envmap = false;

    if (n == 1 && rt->tex[0]) {
        const NvnTexture *c0 = rt->tex[0];
        // WorldAoMap (386x386 RGBA16F fmt=0x29) vs secondary 384x384 / 320x320 envmaps
        // and Wave Q9 256x256 multi-layer fmt=0x29 cubemap/array envmaps (strictly layers > 1,
        // never single-layer 256x256 UI/icon/shadow passes!):
        // D2: Narrow s_sub_cpu_gates_worldao exclusion strictly to 386x386 (WorldAoMap ONLY!)
        // so secondary 384x384/320x320/256x256-cubemap fmt=0x29 passes retain cadence-16 GPU throttling!
        // Require rt->depth == NULL and exclude 360x360 so halved FieldUnitUIMap[0..3]
        // (which always binds FieldUnitUIMapDepth) is NEVER false-matched!
        if (rt->depth == NULL &&
            c0->format == 0x29u && c0->width == c0->height &&
            (c0->width >= 300u && c0->width <= 512u && c0->width != 360u) &&
            !(cpu_gates_worldao && c0->width == 386u && c0->height == 386u) &&
            !(c0->flags & NVN_TEX_HOST_WINDOW)) {
            target    = c0;
            cadence   = 16u; // ~2 Hz GPU fallback for 386x386 WorldAoMap / time-sliced cubemap envmaps
            is_envmap = true;
        }
    }
    if (!target || cadence <= 1u || !target->addr) return false;

    uint64_t t_size = rt_approx_bytes(target, is_depth) *
                      (uint64_t)(target->layout.layers > 1u ? target->layout.layers : 1u);
    PassThrottleEntry *e = NULL;
    for (uint32_t i = 0; i < PASS_THROTTLE_CAP; i++) {
        if (s_pass_throttle[i].used &&
            s_pass_throttle[i].addr == target->addr &&
            s_pass_throttle[i].w == target->width &&
            s_pass_throttle[i].h == target->height &&
            s_pass_throttle[i].fmt == target->format &&
            s_pass_throttle[i].is_depth == (uint8_t)is_depth) {
            e = &s_pass_throttle[i];
            break;
        }
    }
    if (!e) {
        uint32_t pick = s_pass_throttle_rr++ & (PASS_THROTTLE_CAP - 1u);
        for (uint32_t i = 0; i < PASS_THROTTLE_CAP; i++) {
            if (!s_pass_throttle[i].used) { pick = i; break; }
        }
        e = &s_pass_throttle[pick];
        if (e->used && !e->aliased && s_pass_throttle_active_count > 0u) {
            s_pass_throttle_active_count--;
        }
        memset(e, 0, sizeof *e);
        e->used     = true;
        e->addr     = target->addr;
        e->size     = t_size;
        e->debug_id = target->debug_id;
        e->w        = target->width;
        e->h        = target->height;
        e->fmt      = target->format;
        e->is_depth = (uint8_t)is_depth;
        e->cadence  = (uint8_t)cadence;
        s_pass_throttle_active_count++;
        if (pick + 1u > s_pass_throttle_max_used) s_pass_throttle_max_used = pick + 1u;
    } else if (e->debug_id != target->debug_id) {
        // Newly created texture object at same address -> reset warmup for clean scene transition
        if (e->aliased) s_pass_throttle_active_count++;
        e->debug_id         = target->debug_id;
        e->size             = t_size;
        e->cadence          = (uint8_t)cadence;
        e->warmup_renders   = 0u;
        e->aliased          = 0u;
        e->last_drawn_frame = 0ull;
        e->seen_frame       = 0ull;
        e->frame_sub_seq    = 0u;
        e->max_subs         = 0u;
    }

    if (e->aliased) return false;

    // Track subpass index (cubemap min_layer or sequential per-frame subpasses 0..5)
    uint32_t sub = 0u;
    uint32_t total_subs = 1u;
    if (is_envmap) {
        if (target->layout.layers > 1u) {
            total_subs = (target->layout.layers > 6u) ? 6u : target->layout.layers;
            uint32_t min_layer = (rt->has_view[0] && (rt->views[0].setmask & 2u))
                               ? rt->views[0].min_layer : 0u;
            sub        = min_layer % total_subs;
        } else {
            if (e->seen_frame != fc) {
                e->seen_frame    = fc;
                e->frame_sub_seq = 0u;
            }
            sub = e->frame_sub_seq++;
            if (sub + 1u > e->max_subs && sub < 6u) e->max_subs = sub + 1u;
            total_subs = (e->max_subs > 1u) ? e->max_subs : 1u;
            if (sub >= total_subs) sub %= total_subs;
        }
    }

    // Initial warmup: render ALL faces/subpasses completely so reflections are never black!
    if (e->warmup_renders < 8u || fc == 0ull) {
        if (e->last_drawn_frame != fc) {
            e->warmup_renders++;
            e->last_drawn_frame = fc;
        }
        return false;
    }

    // Time-sliced envmap subpasses: spread total_subs (e.g. 6 faces) evenly across 16 frames
    // so at most 1 face (~200 draws) runs every ~2.7 frames instead of a 1,230-draw spike!
    if (is_envmap && total_subs > 1u) {
        uint32_t slot_frame = (sub * 16u) / total_subs;
        if ((fc % 16ull) != (uint64_t)slot_frame) {
#if GX2_PROF
            s_prof.throttled_env_passes++;
#endif
            return true;
        }
        e->last_drawn_frame = fc;
        return false;
    }

    // Only skip if we rendered this exact unaliased RT within the last (cadence - 1) frames
    if (e->last_drawn_frame < fc && (fc - e->last_drawn_frame) < (uint64_t)cadence) {
#if GX2_PROF
        if (is_depth) s_prof.throttled_shadow_passes++;
        else          s_prof.throttled_env_passes++;
#endif
        return true;
    }
    e->last_drawn_frame = fc;
    return false;
}

static inline void dirty_all_res_masks(void) {
    s_st.last_bound_sp          = NULL;
    s_st.last_rscale_had_drs    = true;
    s_st.last_vs_rscale_had_drs = true;
    s_st.dirty_ubo_mask[0]      = 0xFFFFFFFFu;
    s_st.dirty_ubo_mask[1]      = 0xFFFFFFFFu;
    s_st.dirty_tex_mask[0]      = 0xFFFFFFFFu;
    s_st.dirty_tex_mask[1]      = 0xFFFFFFFFu;
}

// Zero-copy MEM2 UBO occupancy bitmap (4 KiB guest pages, ~26.8 KiB):
// - s_zc_ubo_pages: pages bound zero-copy since last GPU drain
// Per-page CPU mutation generation (4 KiB guest pages, ~419 KiB):
// - s_page_mut_gen / s_cur_mut_gen: O(1) zero-scan invalidation for s_ring_ubo_cache & s_ring_tex2d_cache
#define ZC_PAGE_SHIFT     12u
#define ZC_PAGE_SIZE      (1u << ZC_PAGE_SHIFT)
#define ZC_MAX_PAGES      ((uint32_t)((GUEST_SIZE + ZC_PAGE_SIZE - 1ull) >> ZC_PAGE_SHIFT))
#define ZC_PAGE_WORDS     ((ZC_MAX_PAGES + 31u) >> 5)

static uint32_t s_zc_ubo_pages[ZC_PAGE_WORDS];
static uint16_t s_page_mut_gen[ZC_MAX_PAGES];
static uint16_t s_cur_mut_gen    = 1u;
static uint32_t s_attr_cache_gen = 1u;
static bool     s_force_guest_ubo_snapshot;

// Wave Q6 + Q10 G1: Compact 4 KiB page occupancy bitmaps (~26.6 KiB BSS each) for live
// s_ring_ubo_cache, s_stage_tex2d_cache/s_gmem_ring_cache, and cached/settled VBO/IBO attr pages.
// Cleared in O(dirty_words) so unrelated CMD_UPDATE_UNIFORM_BUFFER mutations skip ++s_cur_mut_gen,
// cold cache array scans, and settled_clean_attr_invalidate() in O(1)!
#define RING_UBO_OCC_DIRTY_CAP 512u
_Static_assert(ZC_PAGE_WORDS <= 65535u, "ZC_PAGE_WORDS must fit uint16_t dirty-word index");
static uint32_t s_ring_ubo_occ_4k[ZC_PAGE_WORDS];
static uint16_t s_ring_ubo_occ_dirty[RING_UBO_OCC_DIRTY_CAP];
static uint32_t s_ring_ubo_occ_dirty_cnt = 0u;
static bool     s_ring_ubo_occ_overflow  = false;
static uint32_t s_aux_occ_4k[ZC_PAGE_WORDS]             __attribute__((unused));
static uint16_t s_aux_occ_dirty[RING_UBO_OCC_DIRTY_CAP] __attribute__((unused));
static uint32_t s_aux_occ_dirty_cnt                     __attribute__((unused)) = 0u;
static bool     s_aux_occ_overflow                      __attribute__((unused)) = false;
static uint32_t s_attr_occ_4k[ZC_PAGE_WORDS]            __attribute__((unused));
static uint32_t s_stage_tex2d_min_p[2]   = { UINT32_MAX, UINT32_MAX };
static uint32_t s_stage_tex2d_max_p[2]   = { 0u, 0u };
static uint32_t s_gmem_ring_min_p        __attribute__((unused)) = UINT32_MAX;
static uint32_t s_gmem_ring_max_p        __attribute__((unused)) = 0u;
static uint32_t s_static_tex2d_min_p     __attribute__((unused)) = UINT32_MAX;
static uint32_t s_static_tex2d_max_p     __attribute__((unused)) = 0u;
static bool     s_gmem_ring_has_entries  = false;
static bool     s_sub_had_attr_mut       __attribute__((unused)) = false;

static inline __attribute__((unused)) void aux_occ_mark_page(uint32_t p) {
    if (__builtin_expect(p >= ZC_MAX_PAGES, 0)) return;
    uint32_t w   = p >> 5;
    uint32_t bit = 1u << (p & 31u);
    uint32_t old = s_aux_occ_4k[w];
    if (__builtin_expect((old & bit) == 0u, 0)) {
        if (old == 0u) {
            if (__builtin_expect(s_aux_occ_dirty_cnt < RING_UBO_OCC_DIRTY_CAP, 1)) {
                s_aux_occ_dirty[s_aux_occ_dirty_cnt++] = (uint16_t)w;
            } else {
                s_aux_occ_overflow = true;
            }
        }
        s_aux_occ_4k[w] = old | bit;
    }
}

static inline __attribute__((unused)) void aux_occ_mark_range(uint32_t p0, uint32_t p1) {
    if (__builtin_expect(p0 == 0xFFFFFFFFu, 0)) return;
    if (__builtin_expect(p0 == p1, 1)) {
        aux_occ_mark_page(p0);
        return;
    }
    if (p1 >= ZC_MAX_PAGES) p1 = ZC_MAX_PAGES - 1u;
    for (uint32_t p = p0; p <= p1; p++) {
        aux_occ_mark_page(p);
    }
}

static inline __attribute__((unused)) void aux_occ_clear(void) {
    if (__builtin_expect(s_aux_occ_overflow, 0)) {
        memset(s_aux_occ_4k, 0, sizeof s_aux_occ_4k);
        s_aux_occ_overflow  = false;
        s_aux_occ_dirty_cnt = 0u;
        return;
    }
    uint32_t n = s_aux_occ_dirty_cnt;
    for (uint32_t i = 0u; i < n; i++) {
        s_aux_occ_4k[s_aux_occ_dirty[i]] = 0u;
    }
    s_aux_occ_dirty_cnt = 0u;
}

static inline __attribute__((unused)) void attr_occ_mark_64k(uint32_t gp) {
    uint32_t w = gp >> 1;
    if (__builtin_expect(w < ZC_PAGE_WORDS, 1)) {
        s_attr_occ_4k[w] |= (gp & 1u) ? 0xFFFF0000u : 0x0000FFFFu;
    }
}

static inline __attribute__((unused)) bool attr_occ_overlaps_4k(uint32_t p0, uint32_t p1) {
    if (__builtin_expect(p0 == p1, 1)) {
        return p0 < ZC_MAX_PAGES && (s_attr_occ_4k[p0 >> 5] & (1u << (p0 & 31u))) != 0u;
    }
    if (p1 >= ZC_MAX_PAGES) p1 = ZC_MAX_PAGES - 1u;
    for (uint32_t p = p0; p <= p1; p++) {
        if ((s_attr_occ_4k[p >> 5] & (1u << (p & 31u))) != 0u) return true;
    }
    return false;
}

static inline void ring_ubo_occ_mark_page(uint32_t p) {
    if (__builtin_expect(p >= ZC_MAX_PAGES, 0)) return;
    uint32_t w   = p >> 5;
    uint32_t bit = 1u << (p & 31u);
    uint32_t old = s_ring_ubo_occ_4k[w];
    if (__builtin_expect((old & bit) == 0u, 0)) {
        if (old == 0u) {
            if (__builtin_expect(s_ring_ubo_occ_dirty_cnt < RING_UBO_OCC_DIRTY_CAP, 1)) {
                s_ring_ubo_occ_dirty[s_ring_ubo_occ_dirty_cnt++] = (uint16_t)w;
            } else {
                s_ring_ubo_occ_overflow = true;
            }
        }
        s_ring_ubo_occ_4k[w] = old | bit;
    }
}

static inline void ring_ubo_occ_mark_range(uint32_t p0, uint32_t p1) {
    if (__builtin_expect(p0 == 0xFFFFFFFFu, 0)) return;
    if (__builtin_expect(p0 == p1, 1)) {
        ring_ubo_occ_mark_page(p0);
        return;
    }
    if (p1 >= ZC_MAX_PAGES) p1 = ZC_MAX_PAGES - 1u;
    for (uint32_t p = p0; p <= p1; p++) {
        ring_ubo_occ_mark_page(p);
    }
}

static inline void ring_ubo_occ_clear(void) {
    if (__builtin_expect(s_ring_ubo_occ_overflow, 0)) {
        memset(s_ring_ubo_occ_4k, 0, sizeof s_ring_ubo_occ_4k);
        s_ring_ubo_occ_overflow  = false;
        s_ring_ubo_occ_dirty_cnt = 0u;
        return;
    }
    uint32_t n = s_ring_ubo_occ_dirty_cnt;
    for (uint32_t i = 0u; i < n; i++) {
        s_ring_ubo_occ_4k[s_ring_ubo_occ_dirty[i]] = 0u;
    }
    s_ring_ubo_occ_dirty_cnt = 0u;
}

static inline bool zc_page_range(uint64_t ga, uint64_t size, uint32_t *out_p0, uint32_t *out_p1) {
    if (!size || ga < GUEST_LO || ga >= GUEST_HI) return false;
    uint64_t end = ga + size;
    if (end > GUEST_HI) end = GUEST_HI;
    if (end <= ga) return false;
    uint32_t p0 = (uint32_t)((ga - GUEST_LO) >> ZC_PAGE_SHIFT);
    uint32_t p1 = (uint32_t)(((end - 1ull) - GUEST_LO) >> ZC_PAGE_SHIFT);
    if (p1 >= ZC_MAX_PAGES) p1 = ZC_MAX_PAGES - 1u;
    *out_p0 = p0;
    *out_p1 = p1;
    return true;
}

static inline void attr_occ_mark_range(uint64_t ga, uint64_t size) {
    uint32_t p0, p1;
    if (__builtin_expect(zc_page_range(ga, size, &p0, &p1), 1)) {
        if (__builtin_expect(p0 == p1, 1)) {
            s_attr_occ_4k[p0 >> 5] |= (1u << (p0 & 31u));
            return;
        }
        for (uint32_t p = p0; p <= p1; p++) {
            s_attr_occ_4k[p >> 5] |= (1u << (p & 31u));
        }
    }
}

static inline bool zc_pages_any(const uint32_t *bm, uint64_t ga, uint64_t size) {
    uint32_t p0, p1;
    if (!zc_page_range(ga, size, &p0, &p1)) return false;
    if (__builtin_expect(p0 == p1, 1)) {
        return (bm[p0 >> 5] & (1u << (p0 & 31u))) != 0u;
    }
    for (uint32_t p = p0; p <= p1; p++) {
        if ((bm[p >> 5] & (1u << (p & 31u))) != 0u) return true;
    }
    return false;
}

static inline void zc_pages_set(uint32_t *bm, uint64_t ga, uint64_t size) {
    uint32_t p0, p1;
    if (!zc_page_range(ga, size, &p0, &p1)) return;
    if (__builtin_expect(p0 == p1, 1)) {
        bm[p0 >> 5] |= (1u << (p0 & 31u));
        return;
    }
    for (uint32_t p = p0; p <= p1; p++) {
        bm[p >> 5] |= (1u << (p & 31u));
    }
}

// Wave Q4 C1 + Q6 + Q13: Bounded registry of currently-clean Gx2TexBackend RTs for 0-draw pass clear elision
// with parallel 16-bit s_clean_rt_mip_mask[] (+ per-slice s_clean_rt_slice[] on Wii U so 6-face cubemaps &
// multi-mip PostFX/Bloom/LinearDepth chains stay clean across all slices without evicting sibling faces!).
// All clean_kind != 0 backends stay registered here so image-aliased copies, uploads, evictions,
// and computes invalidate them in O(clean_cnt) without touching gx2_backend.h or gx2_textures.c!
#ifdef __WIIU__
#define RT_CLEAN_TRACK_CAP 64u
#else
#define RT_CLEAN_TRACK_CAP 32u
#endif
static Gx2TexBackend *s_clean_rts[RT_CLEAN_TRACK_CAP];
static uint16_t       s_clean_rt_mip_mask[RT_CLEAN_TRACK_CAP];
#ifdef __WIIU__
static uint16_t       s_clean_rt_slice[RT_CLEAN_TRACK_CAP];
#endif
static uint32_t       s_clean_rt_cnt = 0u;
static uint32_t       s_clean_rt_rr  = 0u;

static inline void rt_clean_invalidate_all(void) {
    uint32_t n = s_clean_rt_cnt;
    for (uint32_t i = 0u; i < n; i++) {
        if (s_clean_rts[i]) s_clean_rts[i]->clean_kind = 0u;
        s_clean_rts[i]         = NULL;
        s_clean_rt_mip_mask[i] = 0u;
#ifdef __WIIU__
        s_clean_rt_slice[i]    = 0u;
#endif
    }
    s_clean_rt_cnt = 0u;
}

static inline void rt_clean_invalidate_img(const void *img) {
    if (!img || s_clean_rt_cnt == 0u) return;
    for (uint32_t i = 0u; i < s_clean_rt_cnt; ) {
        Gx2TexBackend *e = s_clean_rts[i];
        if (!e || e->clean_kind == 0u || e->clean_image == img || e->tex.surface.image == img) {
            if (e) e->clean_kind = 0u;
            s_clean_rt_cnt--;
            s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
            s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
            s_clean_rts[s_clean_rt_cnt]         = NULL;
            s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
#ifdef __WIIU__
            s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
            s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
#endif
        } else {
            i++;
        }
    }
}

static inline void rt_clean_invalidate_be(Gx2TexBackend *be) {
    if (!be) return;
    const void *img = be->clean_image ? be->clean_image : be->tex.surface.image;
    be->clean_kind = 0u;
    if (s_clean_rt_cnt == 0u) return;
    for (uint32_t i = 0u; i < s_clean_rt_cnt; ) {
        Gx2TexBackend *e = s_clean_rts[i];
        if (!e || e == be || e->clean_kind == 0u ||
            (img != NULL && (e->clean_image == img || e->tex.surface.image == img))) {
            if (e) e->clean_kind = 0u;
            s_clean_rt_cnt--;
            s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
            s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
            s_clean_rts[s_clean_rt_cnt]         = NULL;
            s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
#ifdef __WIIU__
            s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
            s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
#endif
        } else {
            i++;
        }
    }
}

#ifdef __WIIU__
// Wave Q13: Surgical per-(mip, slice) invalidation on Wii U so writing 1 cubemap face or 1 mip
// preserves clean state on sibling faces/mips while still invalidating image-aliased sibling backends!
static inline void rt_clean_invalidate_be_mip_slice(Gx2TexBackend *be, uint32_t mip, uint32_t slice) {
    if (!be) return;
    if (mip >= 16u || slice > 0xFFFFu) {
        rt_clean_invalidate_be(be);
        return;
    }
    const void *img = be->clean_image ? be->clean_image : be->tex.surface.image;
    uint16_t clear_bit = (uint16_t)(1u << mip);
    if (s_clean_rt_cnt == 0u) {
        be->clean_kind = 0u;
        return;
    }
    bool any_be_left = false;
    for (uint32_t i = 0u; i < s_clean_rt_cnt; ) {
        Gx2TexBackend *e = s_clean_rts[i];
        if (!e || e->clean_kind == 0u) {
            if (e) e->clean_kind = 0u;
            s_clean_rt_cnt--;
            s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
            s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
            s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
            s_clean_rts[s_clean_rt_cnt]         = NULL;
            s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
            s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
        } else if (e == be) {
            if (s_clean_rt_slice[i] == (uint16_t)slice) {
                uint16_t rem = (uint16_t)(s_clean_rt_mip_mask[i] & (uint16_t)~clear_bit);
                if (rem == 0u) {
                    s_clean_rt_cnt--;
                    s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
                    s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
                    s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
                    s_clean_rts[s_clean_rt_cnt]         = NULL;
                    s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
                    s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
                } else {
                    s_clean_rt_mip_mask[i] = rem;
                    any_be_left = true;
                    i++;
                }
            } else {
                any_be_left = true;
                i++;
            }
        } else if (img != NULL && (e->clean_image == img || e->tex.surface.image == img)) {
            e->clean_kind = 0u;
            s_clean_rt_cnt--;
            s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
            s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
            s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
            s_clean_rts[s_clean_rt_cnt]         = NULL;
            s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
            s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
        } else {
            i++;
        }
    }
    if (!any_be_left) {
        be->clean_kind = 0u;
    }
}
#endif

// Wave Q6: Surgical single-mip invalidation on draw so untouched clean mips in multi-mip chains
// (Bloom/LinearDepth/EnvMap) stay clean while still invalidating any aliased sibling backends!
static inline void rt_clean_invalidate_be_mip(Gx2TexBackend *be, uint32_t mip) {
    if (!be) return;
    if (mip >= 16u) {
        rt_clean_invalidate_be(be);
        return;
    }
    const void *img = be->clean_image ? be->clean_image : be->tex.surface.image;
    uint16_t clear_bit = (uint16_t)(1u << mip);
    if (s_clean_rt_cnt == 0u) {
        be->clean_kind = 0u;
        return;
    }
    bool found_be = false;
    for (uint32_t i = 0u; i < s_clean_rt_cnt; ) {
        Gx2TexBackend *e = s_clean_rts[i];
        if (!e || e->clean_kind == 0u) {
            if (e) e->clean_kind = 0u;
            s_clean_rt_cnt--;
            s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
            s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
            s_clean_rts[s_clean_rt_cnt]         = NULL;
            s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
#ifdef __WIIU__
            s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
            s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
#endif
        } else if (e == be) {
            uint16_t rem = (uint16_t)(s_clean_rt_mip_mask[i] & (uint16_t)~clear_bit);
            if (rem == 0u) {
                s_clean_rt_cnt--;
                s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
                s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
                s_clean_rts[s_clean_rt_cnt]         = NULL;
                s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
#ifdef __WIIU__
                s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
                s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
#endif
            } else {
                found_be = true;
                s_clean_rt_mip_mask[i] = rem;
                i++;
            }
        } else if (img != NULL && (e->clean_image == img || e->tex.surface.image == img)) {
            e->clean_kind = 0u;
            s_clean_rt_cnt--;
            s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
            s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
            s_clean_rts[s_clean_rt_cnt]         = NULL;
            s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
#ifdef __WIIU__
            s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
            s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
#endif
        } else {
            i++;
        }
    }
    if (!found_be) {
        be->clean_kind = 0u;
    }
}

static inline void rt_clean_forget_tex(const GX2Texture *tex) {
    if (!tex || s_clean_rt_cnt == 0u) return;
    const void *img = tex->surface.image;
    for (uint32_t i = 0u; i < s_clean_rt_cnt; ) {
        Gx2TexBackend *e = s_clean_rts[i];
        if (!e || &e->tex == tex || e->clean_kind == 0u ||
            (img != NULL && (e->clean_image == img || e->tex.surface.image == img))) {
            if (e) e->clean_kind = 0u;
            s_clean_rt_cnt--;
            s_clean_rts[i]                      = s_clean_rts[s_clean_rt_cnt];
            s_clean_rt_mip_mask[i]              = s_clean_rt_mip_mask[s_clean_rt_cnt];
            s_clean_rts[s_clean_rt_cnt]         = NULL;
            s_clean_rt_mip_mask[s_clean_rt_cnt] = 0u;
#ifdef __WIIU__
            s_clean_rt_slice[i]                 = s_clean_rt_slice[s_clean_rt_cnt];
            s_clean_rt_slice[s_clean_rt_cnt]    = 0u;
#endif
        } else {
            i++;
        }
    }
}

static inline uint16_t rt_clean_get_mip_mask(const Gx2TexBackend *be) {
    if (!be) return 0u;
    uint32_t n = s_clean_rt_cnt;
    for (uint32_t i = 0u; i < n; i++) {
        if (s_clean_rts[i] == be) {
            return s_clean_rt_mip_mask[i];
        }
    }
    return 0u;
}

static inline uint32_t rt_clean_track_add(Gx2TexBackend *be, uint16_t mip_mask) {
    if (!be) return RT_CLEAN_TRACK_CAP;
    for (uint32_t i = 0u; i < s_clean_rt_cnt; i++) {
        if (s_clean_rts[i] == be) {
            s_clean_rt_mip_mask[i] = mip_mask;
            return i;
        }
    }
    if (s_clean_rt_cnt < RT_CLEAN_TRACK_CAP) {
        uint32_t idx = s_clean_rt_cnt++;
        s_clean_rts[idx]         = be;
        s_clean_rt_mip_mask[idx] = mip_mask;
        return idx;
    } else {
        uint32_t vic = s_clean_rt_rr++ & (RT_CLEAN_TRACK_CAP - 1u);
        if (s_clean_rts[vic]) s_clean_rts[vic]->clean_kind = 0u;
        s_clean_rts[vic]         = be;
        s_clean_rt_mip_mask[vic] = mip_mask;
        return vic;
    }
}

#ifdef __WIIU__
static inline uint16_t rt_clean_get_mip_mask_slice(const Gx2TexBackend *be, uint16_t slice) {
    if (!be) return 0u;
    uint32_t n = s_clean_rt_cnt;
    for (uint32_t i = 0u; i < n; i++) {
        if (s_clean_rts[i] == be && s_clean_rt_slice[i] == slice) {
            return s_clean_rt_mip_mask[i];
        }
    }
    return 0u;
}

static inline uint32_t rt_clean_track_add_slice(Gx2TexBackend *be, uint16_t slice, uint16_t mip_mask) {
    if (!be) return RT_CLEAN_TRACK_CAP;
    for (uint32_t i = 0u; i < s_clean_rt_cnt; i++) {
        if (s_clean_rts[i] == be && s_clean_rt_slice[i] == slice) {
            s_clean_rt_mip_mask[i] = mip_mask;
            return i;
        }
    }
    if (s_clean_rt_cnt < RT_CLEAN_TRACK_CAP) {
        uint32_t idx = s_clean_rt_cnt++;
        s_clean_rts[idx]         = be;
        s_clean_rt_mip_mask[idx] = mip_mask;
        s_clean_rt_slice[idx]    = slice;
        return idx;
    } else {
        uint32_t vic = s_clean_rt_rr++ & (RT_CLEAN_TRACK_CAP - 1u);
        Gx2TexBackend *ev = s_clean_rts[vic];
        s_clean_rts[vic]         = be;
        s_clean_rt_mip_mask[vic] = mip_mask;
        s_clean_rt_slice[vic]    = slice;
        if (ev && ev != be) {
            bool still_tracked = false;
            for (uint32_t j = 0u; j < s_clean_rt_cnt; j++) {
                if (s_clean_rts[j] == ev) {
                    still_tracked = true;
                    break;
                }
            }
            if (!still_tracked) ev->clean_kind = 0u;
        }
        return vic;
    }
}
#endif

static inline bool rt_clean_matches_color(const Gx2TexBackend *be,
                                          const void *image, uint32_t mip, uint32_t slice,
                                          uint32_t num_slices, uint32_t aa,
                                          const uint32_t raw[4], float drs_x, float drs_y) {
    if (!be || !image || be->clean_kind != 1u) return false;
    if ((be->fast_flags & (GX2_TEX_FF_NOT_READY | GX2_TEX_FF_DIRTY_UPLOAD | GX2_TEX_FF_NEEDS_CLEAR)) != 0u) {
        return false;
    }
    if (aa != (uint32_t)GX2_AA_MODE1X || num_slices > 1u || mip >= 16u) return false;
    if (be->clean_image == NULL || be->clean_image != image || be->clean_surf_gen != be->surf_gen) {
        return false;
    }
#ifndef __WIIU__
    if (be->clean_slice != (uint16_t)slice) {
        return false;
    }
#else
    if (slice > 0xFFFFu) return false;
#endif
    if (be->clean_drs_x != drs_x || be->clean_drs_y != drs_y) return false;
    if (be->clean_raw[0] != raw[0] || be->clean_raw[1] != raw[1] ||
        be->clean_raw[2] != raw[2] || be->clean_raw[3] != raw[3]) {
        return false;
    }
#ifdef __WIIU__
    return (rt_clean_get_mip_mask_slice(be, (uint16_t)slice) & (uint16_t)(1u << mip)) != 0u;
#else
    return (rt_clean_get_mip_mask(be) & (uint16_t)(1u << mip)) != 0u;
#endif
}

static inline void rt_clean_mark_color(Gx2TexBackend *be, const GX2ColorBuffer *cb,
                                       const uint32_t raw[4], float drs_x, float drs_y) {
    if (!be || !cb) return;
    if (cb->surface.aa != GX2_AA_MODE1X || cb->viewNumSlices > 1u ||
        cb->viewMip >= 16u || cb->viewFirstSlice > 0xFFFFu || !cb->surface.image) {
        rt_clean_invalidate_be(be);
        return;
    }
    uint16_t mbit = (uint16_t)(1u << cb->viewMip);
    // Multi-mip (+ multi-slice on Wii U) chain preservation: if this RT is already clean with
    // identical color/DRS/gen, accumulate the new (mip, slice) bit without wiping sibling faces/mips!
    if (be->clean_kind == 1u &&
        be->clean_image == cb->surface.image &&
        be->clean_surf_gen == be->surf_gen &&
#ifndef __WIIU__
        be->clean_slice == (uint16_t)cb->viewFirstSlice &&
#endif
        be->clean_drs_x == drs_x && be->clean_drs_y == drs_y &&
        be->clean_raw[0] == raw[0] && be->clean_raw[1] == raw[1] &&
        be->clean_raw[2] == raw[2] && be->clean_raw[3] == raw[3]) {
#ifdef __WIIU__
        uint16_t cur_mask = rt_clean_get_mip_mask_slice(be, (uint16_t)cb->viewFirstSlice);
        be->clean_mip   = (uint8_t)cb->viewMip;
        be->clean_slice = (uint16_t)cb->viewFirstSlice;
        rt_clean_track_add_slice(be, (uint16_t)cb->viewFirstSlice, (uint16_t)(cur_mask | mbit));
        return;
#else
        uint16_t cur_mask = rt_clean_get_mip_mask(be);
        if (cur_mask != 0u) {
            be->clean_mip = (uint8_t)cb->viewMip;
            rt_clean_track_add(be, (uint16_t)(cur_mask | mbit));
            return;
        }
#endif
    }
    rt_clean_invalidate_be(be);
    be->clean_kind     = 1u;
    be->clean_st_val   = 0u;
    be->clean_st_mask  = 0u;
    be->clean_mip      = (uint8_t)cb->viewMip;
    be->clean_slice    = (uint16_t)cb->viewFirstSlice;
    be->clean_raw[0]   = raw[0];
    be->clean_raw[1]   = raw[1];
    be->clean_raw[2]   = raw[2];
    be->clean_raw[3]   = raw[3];
    be->clean_drs_x    = drs_x;
    be->clean_drs_y    = drs_y;
    be->clean_surf_gen = be->surf_gen;
    be->clean_image    = cb->surface.image;
#ifdef __WIIU__
    rt_clean_track_add_slice(be, (uint16_t)cb->viewFirstSlice, mbit);
#else
    rt_clean_track_add(be, mbit);
#endif
}

static inline bool rt_clean_matches_depth(const Gx2TexBackend *be,
                                          const void *image, uint32_t mip, uint32_t slice,
                                          uint32_t num_slices, uint32_t aa,
                                          uint8_t flags, uint32_t depth_bits,
                                          uint8_t st_val, uint8_t st_mask,
                                          float drs_x, float drs_y) {
    if (!be || !image || be->clean_kind != 2u) return false;
    if ((be->fast_flags & (GX2_TEX_FF_NOT_READY | GX2_TEX_FF_DIRTY_UPLOAD | GX2_TEX_FF_NEEDS_CLEAR)) != 0u) {
        return false;
    }
    if (aa != (uint32_t)GX2_AA_MODE1X || num_slices > 1u || mip >= 16u) return false;
    if (be->clean_image == NULL || be->clean_image != image || be->clean_surf_gen != be->surf_gen) {
        return false;
    }
#ifndef __WIIU__
    if (be->clean_slice != (uint16_t)slice) {
        return false;
    }
#else
    if (slice > 0xFFFFu) return false;
#endif
    if (be->clean_drs_x != drs_x || be->clean_drs_y != drs_y) return false;
    uint8_t cflags = (uint8_t)be->clean_raw[1];
    if ((cflags & flags) != flags) return false;
    if ((flags & (uint8_t)GX2_CLEAR_FLAGS_DEPTH) != 0u && be->clean_raw[0] != depth_bits) return false;
    if ((flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) != 0u &&
        (be->clean_st_val != st_val || (be->clean_st_mask & st_mask) != st_mask)) return false;
#ifdef __WIIU__
    return (rt_clean_get_mip_mask_slice(be, (uint16_t)slice) & (uint16_t)(1u << mip)) != 0u;
#else
    return (rt_clean_get_mip_mask(be) & (uint16_t)(1u << mip)) != 0u;
#endif
}

static inline void rt_clean_mark_depth(Gx2TexBackend *be, const GX2DepthBuffer *db,
                                       uint8_t flags, uint32_t depth_bits,
                                       uint8_t st_val, uint8_t st_mask,
                                       float drs_x, float drs_y) {
    if (!be || !db) return;
    if (db->surface.aa != GX2_AA_MODE1X || db->viewNumSlices > 1u ||
        db->viewMip >= 16u || db->viewFirstSlice > 0xFFFFu || !db->surface.image || flags == 0u) {
        rt_clean_invalidate_be(be);
        return;
    }
    uint16_t mbit    = (uint16_t)(1u << db->viewMip);
    uint8_t  eff_sv  = (flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) ? st_val  : 0u;
    uint8_t  eff_sm  = (flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) ? st_mask : 0u;
    uint32_t eff_db  = (flags & (uint8_t)GX2_CLEAR_FLAGS_DEPTH)   ? depth_bits : 0u;
    if (be->clean_kind == 2u &&
        be->clean_image == db->surface.image &&
        be->clean_surf_gen == be->surf_gen &&
#ifndef __WIIU__
        be->clean_slice == (uint16_t)db->viewFirstSlice &&
#endif
        be->clean_drs_x == drs_x && be->clean_drs_y == drs_y &&
        be->clean_raw[0] == eff_db && be->clean_raw[1] == (uint32_t)flags &&
        be->clean_st_val == eff_sv && be->clean_st_mask == eff_sm) {
#ifdef __WIIU__
        uint16_t cur_mask = rt_clean_get_mip_mask_slice(be, (uint16_t)db->viewFirstSlice);
        be->clean_mip   = (uint8_t)db->viewMip;
        be->clean_slice = (uint16_t)db->viewFirstSlice;
        rt_clean_track_add_slice(be, (uint16_t)db->viewFirstSlice, (uint16_t)(cur_mask | mbit));
        return;
#else
        uint16_t cur_mask = rt_clean_get_mip_mask(be);
        if (cur_mask != 0u) {
            be->clean_mip = (uint8_t)db->viewMip;
            rt_clean_track_add(be, (uint16_t)(cur_mask | mbit));
            return;
        }
#endif
    }
    rt_clean_invalidate_be(be);
    be->clean_kind     = 2u;
    be->clean_st_val   = eff_sv;
    be->clean_st_mask  = eff_sm;
    be->clean_mip      = (uint8_t)db->viewMip;
    be->clean_slice    = (uint16_t)db->viewFirstSlice;
    be->clean_raw[0]   = eff_db;
    be->clean_raw[1]   = (uint32_t)flags;
    be->clean_raw[2]   = 0u;
    be->clean_raw[3]   = 0u;
    be->clean_drs_x    = drs_x;
    be->clean_drs_y    = drs_y;
    be->clean_surf_gen = be->surf_gen;
    be->clean_image    = db->surface.image;
#ifdef __WIIU__
    rt_clean_track_add_slice(be, (uint16_t)db->viewFirstSlice, mbit);
#else
    rt_clean_track_add(be, mbit);
#endif
}

static inline void clean_attr_cache_invalidate(void) {
    if (__builtin_expect(++s_attr_cache_gen == 0u, 0)) {
        memset(s_st.clean_attr, 0, sizeof s_st.clean_attr);
        s_attr_cache_gen = 1u;
    }
}

// Coalesced pending dirty range for consecutive CMD_UPDATE_UNIFORM_BUFFER records
static uint64_t s_upd_dirty_lo      = 0ull;
static uint64_t s_upd_dirty_hi      = 0ull;
static bool     s_upd_dirty_pending = false;

static __attribute__((noinline)) void upd_ubo_flush_dirty_slow(void) {
    s_upd_dirty_pending = false;
    s_st.draw_slow_flags &= ~DRAW_SLOW_UPD_UBO;
    uint64_t lo = s_upd_dirty_lo;
    uint64_t hi = s_upd_dirty_hi;
    s_upd_dirty_lo = 0ull;
    s_upd_dirty_hi = 0ull;
    if (hi > lo) {
        void *hp = g_ptr(lo);
        uint32_t fsz = (uint32_t)(hi - lo);
        if (g_gx2.initialized) {
            GX2InvalidateMode mode = (GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU |
                                                         GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
            bool attr_overlap = (s_st.last_ibo_addr &&
                                 s_st.last_ibo_addr < hi &&
                                 s_st.last_ibo_addr + s_st.last_ibo_bytes > lo);
            if (!attr_overlap) {
                for (int s = 0; s < 16; s++) {
                    if ((s_st.vbos[s].address && s_st.vbos[s].size &&
                         s_st.vbos[s].address < hi &&
                         s_st.vbos[s].address + s_st.vbos[s].size > lo) ||
                        (s_st.last_vbo[s].guest_addr &&
                         s_st.last_vbo[s].guest_addr < hi &&
                         s_st.last_vbo[s].guest_addr + s_st.last_vbo[s].guest_size > lo)) {
                        attr_overlap = true;
                        break;
                    }
                }
            }
            if (attr_overlap) {
                mode = (GX2InvalidateMode)(mode | GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
            }
            // Wave Q4 C3: Core 0 writes and reads guest UBO RAM on the same core while GPU reads ubo_ring;
            // skip GX2Invalidate unless !snapshot, VBO/IBO overlap, or zero-copy UBO pages overlap!
            if (!s_force_guest_ubo_snapshot || attr_overlap || zc_pages_any(s_zc_ubo_pages, lo, hi - lo)) {
                GX2Invalidate(mode, hp, fsz);
            }
        } else {
            DCFlushRange(hp, fsz);
#ifdef __WIIU__
            wiiu_twin_note_dcflush(fsz);
#endif
        }
    }
}

static inline void upd_ubo_flush_dirty(void) {
    if (__builtin_expect(!s_upd_dirty_pending, 1)) return;
    upd_ubo_flush_dirty_slow();
}

static void tex2d_pool_bump_gen(Tex2dPool *pool) {
    pool->cache_gen++;
    if (__builtin_expect(pool->cache_gen == 0u, 0)) {
        if (pool == &s_vs_tex2d_pool) {
            memset(s_stage_tex2d_cache[0], 0, sizeof s_stage_tex2d_cache[0]);
        } else if (pool == &s_fs_tex2d_pool) {
            memset(s_stage_tex2d_cache[1], 0, sizeof s_stage_tex2d_cache[1]);
        } else if (pool == &s_cb0_tex2d_pool) {
            for (uint32_t i = 0u; i < CB0_RING_CACHE_CAP; i++) {
                s_cb0_ring_cache[i].tex_gen  = 0u;
                s_cb0_ring_cache[i].tex_slot = NULL;
            }
        } else if (pool == &s_gmem_tex2d_pool) {
            for (uint32_t i = 0u; i < GMEM_RING_CACHE_CAP; i++) {
                if (s_gmem_ring_cache[i].is_tex) {
                    s_gmem_ring_cache[i].gen      = 0u;
                    s_gmem_ring_cache[i].tex_slot = NULL;
                }
            }
        }
        pool->cache_gen = 1u;
    }
}

static inline void tex2d_pools_invalidate_caches(void) {
    tex2d_pool_bump_gen(&s_cb0_tex2d_pool);
    tex2d_pool_bump_gen(&s_fs_tex2d_pool);
    tex2d_pool_bump_gen(&s_vs_tex2d_pool);
    tex2d_pool_bump_gen(&s_gmem_tex2d_pool);
    s_stage_tex2d_min_p[0] = UINT32_MAX;
    s_stage_tex2d_min_p[1] = UINT32_MAX;
    s_stage_tex2d_max_p[0] = 0u;
    s_stage_tex2d_max_p[1] = 0u;
    s_tex2d_pool_gen++;
    if (__builtin_expect(s_tex2d_pool_gen == 0u, 0)) s_tex2d_pool_gen = 1u;
}

// Per-ring-half 4-way set-associative dedup cache (with (base, end) containment reuse) for
// real-Wii-U coherent VBO/IBO snapshots in ubo_ring. Preserved across mid-frame submits via
// sub_gen + memcmp verification; invalidated on ubo_ring wrap/flip/sync or surgically cleared
// on overlapping zc_guard_cpu_mutation().
typedef struct CohSnapEntry {
    uint64_t guest_addr;
    uint32_t size;
    uint32_t alloc_sz;
    uint32_t snap_gen;
    uint32_t sub_gen;
    uint8_t *ptr;
} CohSnapEntry;

#define COH_SNAP_SETS      64u
#define COH_SNAP_WAYS      4u
#define COH_SNAP_CACHE_CAP (COH_SNAP_SETS * COH_SNAP_WAYS)
#define COH_SNAP_BIG_CAP   8u
static CohSnapEntry s_coh_snap_cache[COH_SNAP_CACHE_CAP];
static uint8_t      s_coh_snap_rr[COH_SNAP_SETS];
static uint32_t     s_coh_snap_set_mask[2] = { 0u, 0u };
static uint16_t     s_coh_snap_big_idx[COH_SNAP_BIG_CAP];
static uint8_t      s_coh_snap_big_cnt     = 0u;
static uint8_t      s_coh_snap_big_rr      = 0u;
static uint64_t     s_coh_snap_min_addr    = UINT64_MAX;
static uint64_t     s_coh_snap_max_end     = 0ull;
static uint32_t     s_coh_snap_gen = 1u;
static bool         s_coh_snap_has_entries = false;

static inline void coh_snap_cache_invalidate(void) {
    s_coh_snap_has_entries = false;
    s_coh_snap_set_mask[0] = 0u;
    s_coh_snap_set_mask[1] = 0u;
    s_coh_snap_big_cnt     = 0u;
    s_coh_snap_big_rr      = 0u;
    s_coh_snap_min_addr    = UINT64_MAX;
    s_coh_snap_max_end     = 0ull;
    if (__builtin_expect(++s_coh_snap_gen == 0u, 0)) {
        memset(s_coh_snap_cache, 0, sizeof s_coh_snap_cache);
        s_coh_snap_gen = 1u;
    }
}

static __attribute__((noinline)) void materialize_pending_clears(uint8_t cb_mask, bool flush_db);

static inline void reset_pass_clear_tracking(void) {
    s_st.pass_clr_cb_mask  = 0u;
    s_st.pass_clr_db_valid = false;
}

static inline void ubo_ring_caches_invalidate(void) {
    coh_snap_cache_invalidate();
    ring_ubo_occ_clear();
    s_ring_cache_gen++;
    if (s_ring_cache_gen == 0u) {
        for (uint32_t i = 0u; i < GMEM_RING_CACHE_CAP; i++) {
            if (!s_gmem_ring_cache[i].is_tex) {
                s_gmem_ring_cache[i].gen     = 0u;
                s_gmem_ring_cache[i].ubo_ptr = NULL;
            }
        }
        for (uint32_t i = 0u; i < CB0_RING_CACHE_CAP; i++) {
            s_cb0_ring_cache[i].ubo_gen = 0u;
            s_cb0_ring_cache[i].ubo_ptr = NULL;
        }
        memset(s_ring_ubo_cache, 0, sizeof s_ring_ubo_cache);
        memset(s_ring_ubo_cold,  0, sizeof s_ring_ubo_cold);
#if RING_UBO_WAYS == 4u
        memset(s_ring_ubo_plru,  0, sizeof s_ring_ubo_plru);
#else
        memset(s_ring_ubo_lru,   0, sizeof s_ring_ubo_lru);
#endif
#ifdef __WIIU__
        memset(s_ubo_slot_prev,  0, sizeof s_ubo_slot_prev);
#endif
        s_ring_cache_gen = 1u;
    }
    s_st.dirty_vbo_mask = 0xFFFFu;
    s_st.ssbo_dirty     = true;
    dirty_all_res_masks();
}

static inline void ring_caches_invalidate(void) {
    ubo_ring_caches_invalidate();
    tex2d_pools_invalidate_caches();
    aux_occ_clear();
    s_gmem_ring_min_p       = UINT32_MAX;
    s_gmem_ring_max_p       = 0u;
    s_gmem_ring_has_entries = false;
    // Bump s_cur_mut_gen to O(1)-invalidate s_nc_ubo_cache entries on sync/wrap
    if (__builtin_expect(++s_cur_mut_gen == 0u, 0)) {
        memset(s_page_mut_gen, 0, sizeof s_page_mut_gen);
        s_cur_mut_gen = 1u;
    }
}

// 2. Static immutable CB1 (k=1) TEX_FLAG cache in MEM2 (160 entries; covers all 112 CB1 TEX_FLAG shaders with zero eviction)
typedef struct Cb1TexCacheEntry {
    bool           used;
    const uint8_t *src;
    uint32_t       src_size;
    void          *mem2_buf;
    GX2Texture     tex;
} Cb1TexCacheEntry;

#define CB1_TEX_CACHE_CAP 160u
static Cb1TexCacheEntry s_cb1_tex_cache[CB1_TEX_CACHE_CAP];

// 2b. Compact persistent static TEX_FLAG cbuf cache in MEM2 (fixed quantized slots):
//     Strictly promotes NON-COHERENT guest TEX_FLAG cbufs verified unchanged across 2 frames (dirty_gen),
//     keeping static lookup/bone tables out of dynamic pools with zero copy_le32_to_be32!
//     Backing MEM2 slots + GX2Texture regs are allocated at most ONCE per slot and reused across
//     evictions (with a +1 sentinel nonce row) so Cemu never leaks fresh LatteTextureVk addresses.
typedef struct StaticTex2dEntry {
    bool           used;
    bool           is_host_be;
    const uint8_t *src;
    uint64_t       guest_addr;
    uint32_t       src_size;
    uint32_t       tex_w;
    uint32_t       max_tex_h;
    uint32_t       p0;
    uint32_t       p1;
    uint16_t       mut_gen;
    uint32_t       dirty_gen;
    uint32_t       sub_gen;
    uint64_t       last_used_frame;
    uint32_t       tier;
    uint32_t       data_rows;
    uint32_t       dst_row;
    uint32_t       img_sz;
    uint32_t       tex_bytes;
    void          *mem2_buf;
    GX2Texture     tex;
} StaticTex2dEntry;

typedef struct StaticTex2dCand {
    const uint8_t *src;
    uint32_t       eff_sz;
    uint32_t       tex_w;
    uint32_t       max_tex_h;
    bool           is_host_be;
    uint32_t       dirty_gen;
    uint64_t       last_frame;
    uint8_t        stable_frames;
} StaticTex2dCand;

#define STATIC_TEX2D_XS_CAP    96u
#define STATIC_TEX2D_S_CAP     16u
#define STATIC_TEX2D_M_CAP      8u
#define STATIC_TEX2D_TIERS      3u
#define STATIC_TEX2D_CAP       (STATIC_TEX2D_XS_CAP + STATIC_TEX2D_S_CAP + STATIC_TEX2D_M_CAP)
#define STATIC_TEX2D_HT_CAP   256u
#define STATIC_TEX2D_CAND_CAP 128u
static const uint32_t s_static_tex2d_tier_base[STATIC_TEX2D_TIERS] = {
    0u,
    STATIC_TEX2D_XS_CAP,
    STATIC_TEX2D_XS_CAP + STATIC_TEX2D_S_CAP,
};
static const uint32_t s_static_tex2d_tier_cap[STATIC_TEX2D_TIERS] = {
    STATIC_TEX2D_XS_CAP,
    STATIC_TEX2D_S_CAP,
    STATIC_TEX2D_M_CAP,
};
static StaticTex2dEntry s_static_tex2d_cache[STATIC_TEX2D_CAP];
static int16_t          s_static_tex2d_ht[STATIC_TEX2D_HT_CAP]; // -1 = empty, 0..119 = slot index
static StaticTex2dCand  s_tex2d_cand[STATIC_TEX2D_CAND_CAP];
static uint32_t         s_static_tex2d_bytes = 0u;
static uint32_t         s_static_tex2d_count = 0u;

static inline uint32_t static_tex2d_ht_hash(const uint8_t *src) {
    uintptr_t v = (uintptr_t)src;
    return (uint32_t)(((v >> 6) ^ (v >> 13)) & (STATIC_TEX2D_HT_CAP - 1u));
}

static inline void static_tex2d_ht_insert(const uint8_t *src, uint32_t slot) {
    uint32_t mask = STATIC_TEX2D_HT_CAP - 1u;
    uint32_t h    = static_tex2d_ht_hash(src);
    for (uint32_t probe = 0u; probe < STATIC_TEX2D_HT_CAP; probe++) {
        uint32_t pos = (h + probe) & mask;
        if (s_static_tex2d_ht[pos] < 0) {
            s_static_tex2d_ht[pos] = (int16_t)slot;
            return;
        }
    }
}

static void static_tex2d_ht_rebuild(void) {
    memset(s_static_tex2d_ht, -1, sizeof s_static_tex2d_ht);
    for (uint32_t i = 0u; i < STATIC_TEX2D_CAP; i++) {
        if (s_static_tex2d_cache[i].used && s_static_tex2d_cache[i].src) {
            static_tex2d_ht_insert(s_static_tex2d_cache[i].src, i);
        }
    }
}

// Wave Q1 + Wave W.3: Real-Wii-U persistent raw-LE VBO/IBO cache caps (dynamic up to
// 5.0 MiB VBO matching Cemu when MEM2 headroom >= 13 MiB, smoothly stepping down under
// MEM2 pressure to 1.0 MiB and 512 KiB during movie_slab drain so OOM is impossible)
// plus dynamic-churn ban ring so per-frame streaming VBOs stay in ubo_ring.
#define RAW_LE_VBO_CACHE_MAX_BYTES   (5u * 1024u * 1024u)
#define RAW_LE_VBO_CACHE_LOW_BYTES   (2u * 1024u * 1024u)
#define RAW_LE_VBO_CACHE_FLOOR_BYTES (1u * 1024u * 1024u)
#define RAW_LE_VBO_CACHE_MOVIE_BYTES (512u * 1024u)
#define RAW_LE_IBO_CACHE_MAX_BYTES   (512u * 1024u)
#define RAW_LE_VBO_MIN_CACHE_BYTES   1024u
#define RAW_LE_IBO_MIN_CACHE_BYTES   1024u
#define RAW_LE_DYN_CAP               128u

typedef struct RawLeDynEntry {
    uint64_t addr;
    uint32_t size;
    uint64_t expire_frame;
} RawLeDynEntry;

static RawLeDynEntry s_raw_le_dyn[RAW_LE_DYN_CAP];
static uint32_t      s_raw_le_dyn_rr = 0u;

// 3. Static & coherent BE-swapped / Raw-LE VBO O(1) LRU cache (FG-first up to 1/3 FG [<=10 MiB],
//    MEM2 fallback up to 5 MiB; 3584 slots sized for ~9.8 MiB @ ~2.8 KiB/VBO, 4096-bucket hash index)
typedef struct SwappedVboEntry {
    bool     used;
    bool     is_coh;
    bool     in_fg;
    int16_t  lru_prev;
    int16_t  lru_next;
    uint16_t bucket;
    int16_t  next;
    uint32_t fg_epoch;
    uint64_t addr;
    uint64_t size;
    uint32_t stride;
    uint32_t dirty_gen;
    uint64_t swap_sig;
    uint64_t coh_hash;
    uint64_t checked_submit;
    uint64_t last_used_frame;
    uint32_t max_end;
    uint32_t alloc_sz;
    uint32_t lru_tick;
    uint8_t *buf;
} SwappedVboEntry;

#define VBO_CACHE_CAP        3584u
#define VBO_CACHE_HT_BUCKETS 4096u
#define VBO_CACHE_MAX_BYTES  (5u * 1024u * 1024u)
#define VBO_CACHE_MAX_SINGLE (4u * 1024u * 1024u)
static SwappedVboEntry s_vbo_cache[VBO_CACHE_CAP];
static int16_t         s_vbo_ht[VBO_CACHE_HT_BUCKETS];
static uint32_t        s_vbo_mem2_bytes  = 0u;
static uint32_t        s_vbo_fg_bytes    = 0u;
static uint32_t        s_vbo_cache_bytes = 0u; // Mirror of s_vbo_mem2_bytes + s_vbo_fg_bytes

static inline __attribute__((unused)) void vbo_cache_bytes_add(bool in_fg, uint32_t sz) {
    if (in_fg) s_vbo_fg_bytes   += sz;
    else       s_vbo_mem2_bytes += sz;
    s_vbo_cache_bytes = s_vbo_mem2_bytes + s_vbo_fg_bytes;
}

static inline __attribute__((unused)) void vbo_cache_bytes_sub(bool in_fg, uint32_t sz) {
    if (in_fg) {
        if (s_vbo_fg_bytes >= sz) s_vbo_fg_bytes -= sz;
        else                      s_vbo_fg_bytes  = 0u;
    } else {
        if (s_vbo_mem2_bytes >= sz) s_vbo_mem2_bytes -= sz;
        else                        s_vbo_mem2_bytes  = 0u;
    }
    s_vbo_cache_bytes = s_vbo_mem2_bytes + s_vbo_fg_bytes;
}
static uint32_t        s_vbo_lru_clock   = 0u;
static int16_t         s_vbo_lru_head    = -1; // MRU head
static int16_t         s_vbo_lru_tail    = -1; // LRU tail (O(1) eviction victim)
static int16_t         s_vbo_free_head   = -1; // O(1) recycled slot freelist (reuses next when !used)
static uint16_t        s_vbo_hwm         = 0u; // High-water mark of never-allocated slots
static uint16_t        s_vbo_used_count  = 0u;
static uint32_t        s_vbo_hits        = 0u;
static uint32_t        s_vbo_misses      = 0u;
static uint32_t        s_vbo_evicts      = 0u;
static uint32_t        s_last_swapped_vbo_dgen = 0u;
static bool            s_last_swapped_vbo_coh  = false;

static inline __attribute__((unused)) void vbo_cache_lru_link_head(int idx) {
    SwappedVboEntry *e = &s_vbo_cache[idx];
    int16_t old_head = s_vbo_lru_head;
    e->lru_prev = -1;
    e->lru_next = old_head;
    if (old_head >= 0) {
        s_vbo_cache[old_head].lru_prev = (int16_t)idx;
    } else {
        s_vbo_lru_tail = (int16_t)idx;
    }
    s_vbo_lru_head = (int16_t)idx;
}

static inline __attribute__((unused)) void vbo_cache_lru_unlink(int idx) {
    SwappedVboEntry *e = &s_vbo_cache[idx];
    int16_t prev = e->lru_prev;
    int16_t next = e->lru_next;
    if (prev >= 0) {
        s_vbo_cache[prev].lru_next = next;
    } else if (s_vbo_lru_head == (int16_t)idx) {
        s_vbo_lru_head = next;
    }
    if (next >= 0) {
        s_vbo_cache[next].lru_prev = prev;
    } else if (s_vbo_lru_tail == (int16_t)idx) {
        s_vbo_lru_tail = prev;
    }
    e->lru_prev = -1;
    e->lru_next = -1;
}

static inline __attribute__((unused)) void vbo_cache_lru_move_head(int idx) {
    if (__builtin_expect(s_vbo_lru_head == (int16_t)idx, 0)) return;
    vbo_cache_lru_unlink(idx);
    vbo_cache_lru_link_head(idx);
}

static inline __attribute__((unused)) int vbo_cache_alloc_slot(void) {
    if (s_vbo_free_head >= 0) {
        int slot = (int)s_vbo_free_head;
        s_vbo_free_head = s_vbo_cache[slot].next;
        s_vbo_cache[slot].next = -1;
        return slot;
    }
    if (s_vbo_hwm < VBO_CACHE_CAP) {
        int slot = (int)s_vbo_hwm++;
        s_vbo_cache[slot].next = -1;
        return slot;
    }
    return -1;
}

static inline __attribute__((unused)) void vbo_cache_free_slot_push(int idx) {
    s_vbo_cache[idx].next = s_vbo_free_head;
    s_vbo_free_head = (int16_t)idx;
}

static inline __attribute__((unused)) void vbo_cache_reset_lists(void) {
    for (uint32_t i = 0u; i < VBO_CACHE_HT_BUCKETS; i++) s_vbo_ht[i] = -1;
    for (uint32_t i = 0u; i < VBO_CACHE_CAP; i++) {
        s_vbo_cache[i].next     = -1;
        s_vbo_cache[i].lru_prev = -1;
        s_vbo_cache[i].lru_next = -1;
    }
    s_vbo_lru_head    = -1;
    s_vbo_lru_tail    = -1;
    s_vbo_free_head   = -1;
    s_vbo_hwm         = 0u;
    s_vbo_used_count  = 0u;
    s_vbo_mem2_bytes  = 0u;
    s_vbo_fg_bytes    = 0u;
    s_vbo_cache_bytes = 0u;
    s_vbo_lru_clock   = 0u;
}

// Wave Q8 Cut 5 + Wave Q10 G2: 512-entry (256 sets x 2-way, 1-bit LRU) L1-friendly swapped-VBO
// cache (32B/entry on PPC32 = 16 KiB BSS) ahead of noinline resolve_swapped_vbo (176 KiB table),
// supporting both single-page and multi-64K-page VBOs (p1 - p0 <= 3, up to 256 KiB)!
#define VBO_L1_SETS 256u
#define VBO_L1_WAYS 2u
#define VBO_L1_CAP  (VBO_L1_SETS * VBO_L1_WAYS)
typedef struct SwappedVboL1Entry {
    uint64_t    swap_sig;
    uint32_t    addr_off;   // vb.address - GUEST_LO; first 64K page p0 = addr_off >> 16
    uint32_t    size;       // vb.size <= VBO_CACHE_MAX_SINGLE
    const void *buf;        // MEM2 backing pointer owned by s_vbo_cache
    uint32_t    dirty_gen;  // g_gx2_page_dirty_gen[p0] (pd==0) or sum(p0..p0+pd) (pd>0)
    uint32_t    alloc_max;  // [16:0]=alloc_sz>>6, [18:17]=p_delta(0..3), [31:19]=max_end(<=8191)
    uint16_t    stride;
    uint16_t    gen;        // s_vbo_l1_gen (0 = invalid)
} SwappedVboL1Entry;
static SwappedVboL1Entry s_vbo_l1[VBO_L1_CAP];
static uint32_t          s_vbo_l1_lru[VBO_L1_SETS >> 5];
static uint16_t          s_vbo_l1_gen    = 1u;
static bool              s_vbo_l1_active = false;

static inline __attribute__((unused)) void vbo_l1_invalidate(void) {
    s_vbo_l1_active = false;
    if (__builtin_expect(++s_vbo_l1_gen == 0u, 0)) {
        memset(s_vbo_l1,     0, sizeof s_vbo_l1);
        memset(s_vbo_l1_lru, 0, sizeof s_vbo_l1_lru);
        s_vbo_l1_gen = 1u;
    }
}

static inline __attribute__((unused)) uint32_t vbo_l1_set(uint32_t addr_off, uint32_t size, uint32_t stride, uint64_t swap_sig) {
    uint32_t h = (addr_off >> 4) ^ (addr_off >> 12) ^ (size >> 4) ^ (stride * 31u) ^
                 (uint32_t)swap_sig ^ (uint32_t)(swap_sig >> 32);
    return ((h * 0x9e3779b1u) >> 24) & (VBO_L1_SETS - 1u);
}

static inline __attribute__((unused)) bool vbo_l1_evict_entry(const SwappedVboEntry *e) {
    if (__builtin_expect(!s_vbo_l1_active || !e || !e->buf || e->is_coh, 1)) {
        return false;
    }
    if (e->size > 0ull && e->size <= VBO_CACHE_MAX_SINGLE &&
        e->addr >= GUEST_LO && e->addr < GUEST_HI &&
        e->size <= (GUEST_HI - e->addr) && e->stride <= 0xFFFFu) {
        uint32_t aoff = (uint32_t)(e->addr - GUEST_LO);
        uint32_t sz32 = (uint32_t)e->size;
        uint32_t set  = vbo_l1_set(aoff, sz32, e->stride, e->swap_sig);
        uint32_t base = set * VBO_L1_WAYS;
        bool found = false;
        for (uint32_t w = 0u; w < VBO_L1_WAYS; w++) {
            SwappedVboL1Entry *l1 = &s_vbo_l1[base + w];
            if (l1->gen == s_vbo_l1_gen && l1->buf == e->buf) {
                l1->gen = 0u;
                l1->buf = NULL;
                found   = true;
            }
        }
        return found;
    }
    return false;
}

static inline __attribute__((unused)) void vbo_l1_mark_mru(uint32_t set, uint32_t way) {
    uint32_t bit = 1u << (set & 31u);
    uint32_t old = s_vbo_l1_lru[set >> 5];
    uint32_t nw  = (way == 0u) ? (old & ~bit) : (old | bit);
    if (nw != old) s_vbo_l1_lru[set >> 5] = nw;
}

static inline __attribute__((unused)) uint32_t vbo_l1_lru_victim(uint32_t set) {
    return (((s_vbo_l1_lru[set >> 5] >> (set & 31u)) & 1u) ^ 1u);
}

static inline __attribute__((unused)) void vbo_l1_record(uint64_t addr, uint64_t size, uint32_t stride, uint64_t swap_sig,
                                 const void *buf, uint32_t alloc_sz, uint32_t max_end, uint32_t dgen) {
    if (__builtin_expect(buf != NULL && dgen != 0u &&
                         size > 0ull && size <= VBO_CACHE_MAX_SINGLE &&
                         addr >= GUEST_LO && addr < GUEST_HI && size <= (GUEST_HI - addr) &&
                         stride <= 0xFFFFu && max_end <= 0x1FFFu &&
                         (alloc_sz & 63u) == 0u && (alloc_sz >> 6) <= 0x1FFFFu, 1)) {
        uint32_t aoff = (uint32_t)(addr - GUEST_LO);
        uint32_t p0   = aoff >> 16;
        uint32_t p1   = (uint32_t)(((addr + size - 1ull) - GUEST_LO) >> 16);
        if (__builtin_expect(p1 >= p0 && (p1 - p0) <= 3u && p1 < GX2_DIRTY_PAGES, 1)) {
            uint32_t pd      = p1 - p0;
            uint32_t rec_gen = dgen;
            if (__builtin_expect(pd != 0u, 0)) {
                uint32_t sum_g = 0u;
                for (uint32_t p = p0; p <= p1; p++) {
                    uint32_t pg = __atomic_load_n(&g_gx2_page_dirty_gen[p], __ATOMIC_RELAXED);
                    if (__builtin_expect(pg == 0u, 0)) return;
                    sum_g += pg;
                }
                rec_gen = sum_g;
            }
            uint32_t sz32 = (uint32_t)size;
            uint32_t set  = vbo_l1_set(aoff, sz32, stride, swap_sig);
            uint32_t base = set * VBO_L1_WAYS;
            int      hit_w  = -1;
            int      free_w = -1;
            for (uint32_t w = 0u; w < VBO_L1_WAYS; w++) {
                const SwappedVboL1Entry *cand = &s_vbo_l1[base + w];
                if (cand->gen != s_vbo_l1_gen) {
                    if (free_w < 0) free_w = (int)w;
                    continue;
                }
                if (cand->addr_off == aoff && cand->size == sz32 &&
                    cand->stride == (uint16_t)stride && cand->swap_sig == swap_sig) {
                    hit_w = (int)w;
                    break;
                }
            }
            uint32_t pick_w = (hit_w >= 0) ? (uint32_t)hit_w
                            : ((free_w >= 0) ? (uint32_t)free_w : vbo_l1_lru_victim(set));
            SwappedVboL1Entry *l1 = &s_vbo_l1[base + pick_w];
            l1->swap_sig  = swap_sig;
            l1->addr_off  = aoff;
            l1->size      = sz32;
            l1->buf       = buf;
            l1->dirty_gen = rec_gen;
            l1->alloc_max = ((alloc_sz >> 6) & 0x1FFFFu) | ((pd & 3u) << 17) | ((max_end & 0x1FFFu) << 19);
            l1->stride    = (uint16_t)stride;
            l1->gen       = s_vbo_l1_gen;
            s_vbo_l1_active = true;
            vbo_l1_mark_mru(set, pick_w);
        }
    }
}

// Wave W.4 (Eng W4.13) + E4: 64-entry direct-mapped L1 hit cache sitting ahead of noinline
// try_hit_raw_le_vbo_hw on Real Wii U (~2.5 KiB BSS on PPC32, hot in Espresso L1D).
#define RAW_LE_VBO_L1_CAP 64u
typedef struct RawLeVboL1Entry {
    uint64_t    addr;
    uint32_t    size;
    uint32_t    alloc_sz;
    uint32_t    dgen0;
    uint32_t    dgen1;
    uint32_t    gen;
    uint64_t    checked_submit;
    const void *buf;
    uint16_t    slot;
    uint8_t     is_coh;
    uint8_t     valid;      // 0 = invalid, 1 = single-page (p0==p1), 2 = two-page (p1==p0+1)
} RawLeVboL1Entry;
static RawLeVboL1Entry s_raw_le_vbo_l1[RAW_LE_VBO_L1_CAP];
static uint32_t        s_raw_le_vbo_l1_gen    = 1u;
static bool            s_raw_le_vbo_l1_active = false;

static inline __attribute__((unused)) void raw_le_vbo_l1_invalidate(void) {
    s_raw_le_vbo_l1_active = false;
    if (__builtin_expect(++s_raw_le_vbo_l1_gen == 0u, 0)) {
        memset(s_raw_le_vbo_l1, 0, sizeof s_raw_le_vbo_l1);
        s_raw_le_vbo_l1_gen = 1u;
    }
}

static inline __attribute__((unused)) uint32_t raw_le_vbo_l1_idx(uint64_t guest_addr, uint32_t copy_sz) {
    uint32_t a = (uint32_t)guest_addr;
    return ((a >> 5) ^ (a >> 10) ^ (a >> 15) ^ (copy_sz >> 4)) & (RAW_LE_VBO_L1_CAP - 1u);
}

static inline __attribute__((unused)) bool raw_le_vbo_l1_evict_entry(const SwappedVboEntry *e, int slot) {
    if (__builtin_expect(!s_raw_le_vbo_l1_active || !e || e->stride != 0u || e->swap_sig != 0ull, 0)) {
        return false;
    }
    uint32_t idx = raw_le_vbo_l1_idx(e->addr, (uint32_t)e->size);
    RawLeVboL1Entry *l1 = &s_raw_le_vbo_l1[idx];
    if (l1->valid != 0u && l1->gen == s_raw_le_vbo_l1_gen &&
        (l1->slot == (uint16_t)slot || l1->buf == e->buf)) {
        l1->valid = 0u;
        l1->buf   = NULL;
        return true;
    }
    return false;
}

static inline __attribute__((unused)) void raw_le_vbo_l1_record(
    uint64_t guest_addr, uint32_t copy_sz, uint32_t alloc_sz,
    uint32_t dgen0, uint32_t dgen1,
    uint64_t checked_submit, const void *buf, int slot, bool is_coh) {
    if (__builtin_expect(buf == NULL || dgen0 == 0u || copy_sz == 0u ||
                         slot < 0 || slot >= (int)VBO_CACHE_CAP ||
                         guest_addr < GUEST_LO || guest_addr >= GUEST_HI ||
                         (uint64_t)copy_sz > (GUEST_HI - guest_addr), 0)) {
        return;
    }
    uint32_t p0 = (uint32_t)((guest_addr - GUEST_LO) >> 16);
    uint32_t p1 = (uint32_t)(((guest_addr + (uint64_t)copy_sz - 1ull) - GUEST_LO) >> 16);
    uint8_t valid_kind;
    if (__builtin_expect(p0 == p1 && p0 < GX2_DIRTY_PAGES, 1)) {
        valid_kind = 1u;
        dgen1      = 0u;
    } else if (p1 < GX2_DIRTY_PAGES && p1 == p0 + 1u) {
        if (__builtin_expect(dgen1 == 0u, 0)) return;
        valid_kind = 2u;
    } else {
        return;
    }
    uint32_t idx = raw_le_vbo_l1_idx(guest_addr, copy_sz);
    RawLeVboL1Entry *l1 = &s_raw_le_vbo_l1[idx];
    l1->addr           = guest_addr;
    l1->size           = copy_sz;
    l1->alloc_sz       = alloc_sz;
    l1->dgen0          = dgen0;
    l1->dgen1          = dgen1;
    l1->gen            = s_raw_le_vbo_l1_gen;
    l1->checked_submit = checked_submit;
    l1->buf            = buf;
    l1->slot           = (uint16_t)slot;
    l1->is_coh         = is_coh ? 1u : 0u;
    l1->valid          = valid_kind;
    s_raw_le_vbo_l1_active = true;
}

// 4. Static U32 / Raw-LE Index Buffer LRU cache (FG-first + MEM2 fallback, 64 slots, 1 MiB cap)
typedef struct SwappedIboEntry {
    bool      used;
    bool      is_coh;
    bool      in_fg;
    uint32_t  fg_epoch;
    uint64_t  addr;
    uint32_t  count;
    uint32_t  dirty_gen;
    uint64_t  coh_hash;
    uint64_t  checked_submit;
    uint64_t  last_used_frame;
    uint32_t  alloc_sz;
    uint32_t  lru_tick;
    uint32_t *buf;
} SwappedIboEntry;

#define IBO_CACHE_CAP       64u
#define IBO_CACHE_MAX_BYTES (1024u * 1024u)
static SwappedIboEntry s_ibo_cache[IBO_CACHE_CAP];
static uint32_t        s_ibo_mem2_bytes  = 0u;
static uint32_t        s_ibo_fg_bytes    = 0u;
static uint32_t        s_ibo_cache_bytes = 0u; // Mirror of s_ibo_mem2_bytes + s_ibo_fg_bytes
static uint32_t        s_ibo_lru_clock   = 0u;

static inline __attribute__((unused)) void ibo_cache_bytes_add(bool in_fg, uint32_t sz) {
    if (in_fg) s_ibo_fg_bytes   += sz;
    else       s_ibo_mem2_bytes += sz;
    s_ibo_cache_bytes = s_ibo_mem2_bytes + s_ibo_fg_bytes;
}

static inline __attribute__((unused)) void ibo_cache_bytes_sub(bool in_fg, uint32_t sz) {
    if (in_fg) {
        if (s_ibo_fg_bytes >= sz) s_ibo_fg_bytes -= sz;
        else                      s_ibo_fg_bytes  = 0u;
    } else {
        if (s_ibo_mem2_bytes >= sz) s_ibo_mem2_bytes -= sz;
        else                        s_ibo_mem2_bytes  = 0u;
    }
    s_ibo_cache_bytes = s_ibo_mem2_bytes + s_ibo_fg_bytes;
}

// 4b. Epoch-safe Foreground Bucket (MEM_BASE_HEAP_FG) VBO/IBO deferred-free queue & helpers.
// Keep >= 1 MiB free in FG so non-RT textures aren't starved; snapshot wiiu_fg_epoch() before
// every wiiu_fg_alloc_tail() so stale pointers are NEVER freed into a recreated g_fg_exp.
#define VBO_FG_RESERVE_FREE_BYTES (1u << 20)
#define REPLAY_FG_DEFER_CAP       512u

typedef struct VboDeferredFreeEntry {
    void    *ptr;
    bool     in_fg;
    uint32_t fg_epoch;
    OSTime   retire_ts;
} VboDeferredFreeEntry;

static VboDeferredFreeEntry s_replay_fg_defer[REPLAY_FG_DEFER_CAP];
static uint32_t             s_replay_fg_defer_count = 0u;

static inline __attribute__((unused)) size_t vbo_cache_fg_cap_bytes(void) {
#if defined(__WIIU__) || defined(GX2_TEST_FG_VBO)
    size_t fg_tot = wiiu_fg_total_bytes();
    size_t vbo_fg_cap = (fg_tot >= (6u << 20)) ? (fg_tot / 3u) : 0u;
    if (vbo_fg_cap > (10u << 20)) vbo_fg_cap = (10u << 20);
    return vbo_fg_cap;
#else
    return 0u;
#endif
}

static inline __attribute__((unused)) void vbo_cache_free_mem2(void *ptr) {
    if (ptr) wiiu_mem2_free(ptr);
}

static inline __attribute__((unused)) void vbo_cache_free_buf(void *ptr, bool in_fg, uint32_t fg_epoch) {
    if (!ptr) return;
    if (in_fg) {
#if defined(__WIIU__) || defined(GX2_TEST_FG_VBO)
        wiiu_fg_free_epoch(ptr, fg_epoch);
#else
        (void)fg_epoch;
#endif
    } else {
        vbo_cache_free_mem2(ptr);
    }
}

static inline __attribute__((unused)) void replay_fg_defer_reap_now(OSTime retired, bool force_all) {
    if (__builtin_expect(s_replay_fg_defer_count == 0u, 1)) return;
#if defined(__WIIU__) || defined(GX2_TEST_FG_VBO)
    uint32_t cur_epoch = wiiu_fg_epoch();
#endif
    uint32_t dst = 0u;
    for (uint32_t i = 0u; i < s_replay_fg_defer_count; i++) {
        VboDeferredFreeEntry *de = &s_replay_fg_defer[i];
        bool expired = force_all || (retired >= de->retire_ts);
#if defined(__WIIU__) || defined(GX2_TEST_FG_VBO)
        if (de->in_fg && de->fg_epoch != cur_epoch) expired = true;
#endif
        if (expired) {
            vbo_cache_free_buf(de->ptr, de->in_fg, de->fg_epoch);
        } else {
            if (dst != i) s_replay_fg_defer[dst] = *de;
            dst++;
        }
    }
    s_replay_fg_defer_count = dst;
}

static inline __attribute__((unused)) void replay_defer_free_buf(
    void *ptr, bool in_fg, uint32_t fg_epoch, OSTime retire_ts) {
    if (!ptr) return;
    if (!in_fg) {
        gx2_defer_free_mem2(ptr, retire_ts);
        return;
    }
#if defined(__WIIU__) || defined(GX2_TEST_FG_VBO)
    if (!g_gx2.initialized) {
        wiiu_fg_free_epoch(ptr, fg_epoch);
        return;
    }
    OSTime retired = GX2GetRetiredTimeStamp();
    if (retired >= retire_ts || fg_epoch != wiiu_fg_epoch()) {
        wiiu_fg_free_epoch(ptr, fg_epoch);
        return;
    }
    if (s_replay_fg_defer_count >= REPLAY_FG_DEFER_CAP) {
        replay_fg_defer_reap_now(retired, false);
        if (s_replay_fg_defer_count >= REPLAY_FG_DEFER_CAP) {
            OSTime oldest = s_replay_fg_defer[0].retire_ts;
            for (uint32_t i = 1u; i < s_replay_fg_defer_count; i++) {
                if (s_replay_fg_defer[i].retire_ts < oldest) {
                    oldest = s_replay_fg_defer[i].retire_ts;
                }
            }
            if (oldest > GX2GetLastSubmittedTimeStamp()) {
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
                gx2_replay_flush_staged_cpu_to_gpu();
#endif
                GX2Flush();
            }
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
            (void)gx2_wait_timestamp_bounded((uint64_t)oldest, GX2_WAIT_TS_DEFAULT_NS,
                                             GX2_WAIT_SITE_DEFER_FREE_CAP);
#else
            GX2WaitTimeStamp(oldest);
#endif
            replay_fg_defer_reap_now(GX2GetRetiredTimeStamp(), false);
        }
    }
    if (s_replay_fg_defer_count < REPLAY_FG_DEFER_CAP) {
        VboDeferredFreeEntry *de = &s_replay_fg_defer[s_replay_fg_defer_count++];
        de->ptr       = ptr;
        de->in_fg     = true;
        de->fg_epoch  = fg_epoch;
        de->retire_ts = retire_ts;
    } else {
        if (retire_ts > GX2GetLastSubmittedTimeStamp()) {
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
            gx2_replay_flush_staged_cpu_to_gpu();
#endif
            GX2Flush();
        }
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
        if (gx2_wait_timestamp_bounded((uint64_t)retire_ts, GX2_WAIT_TS_DEFAULT_NS,
                                       GX2_WAIT_SITE_DEFER_FREE_FULL)) {
            wiiu_fg_free_epoch(ptr, fg_epoch);
        }
#else
        GX2WaitTimeStamp(retire_ts);
        wiiu_fg_free_epoch(ptr, fg_epoch);
#endif
    }
#else
    (void)fg_epoch;
    (void)retire_ts;
#endif
}

static inline __attribute__((unused)) int vbo_cache_find_lru_pool(bool want_fg) {
    for (int16_t cur = s_vbo_lru_tail; cur >= 0; cur = s_vbo_cache[cur].lru_prev) {
        if (s_vbo_cache[cur].used && s_vbo_cache[cur].in_fg == want_fg) {
            return (int)cur;
        }
    }
    return -1;
}

static inline __attribute__((unused)) int ibo_cache_find_lru_pool(bool want_fg) {
    int best = -1;
    for (int i = 0; i < (int)IBO_CACHE_CAP; i++) {
        if (!s_ibo_cache[i].used || s_ibo_cache[i].in_fg != want_fg) continue;
        if (best < 0 || (int32_t)(s_ibo_cache[i].lru_tick - s_ibo_cache[best].lru_tick) < 0) {
            best = i;
        }
    }
    return best;
}

static inline __attribute__((unused)) size_t vbo_cache_evict_slot_idle(int idx) {
    SwappedVboEntry *e = &s_vbo_cache[idx];
    if (!e->used) return 0u;
    int16_t *pp = &s_vbo_ht[e->bucket];
    while (*pp >= 0) {
        if (*pp == (int16_t)idx) {
            *pp = e->next;
            break;
        }
        pp = &s_vbo_cache[*pp].next;
    }
    vbo_cache_lru_unlink(idx);
    size_t sz = e->alloc_sz;
    if (e->buf) {
        vbo_cache_free_buf(e->buf, e->in_fg, e->fg_epoch);
    }
    vbo_cache_bytes_sub(e->in_fg, e->alloc_sz);
    if (s_vbo_used_count > 0u) s_vbo_used_count--;
    e->used     = false;
    e->in_fg    = false;
    e->fg_epoch = 0u;
    e->buf      = NULL;
    vbo_cache_free_slot_push(idx);
    return sz;
}

static inline __attribute__((unused)) void vbo_cache_evict_fg_vbo_slot(int idx) {
    SwappedVboEntry *e = &s_vbo_cache[idx];
    if (!e->used) return;
    int16_t *pp = &s_vbo_ht[e->bucket];
    while (*pp >= 0) {
        if (*pp == (int16_t)idx) {
            *pp = e->next;
            break;
        }
        pp = &s_vbo_cache[*pp].next;
    }
    vbo_cache_lru_unlink(idx);
    bool in_l1 = vbo_l1_evict_entry(e);
    if (raw_le_vbo_l1_evict_entry(e, idx)) in_l1 = true;
    if (e->buf) {
        bool was_bound = false;
        for (int s = 0; s < 16; s++) {
            if (s_st.last_vbo[s].ptr == e->buf) {
                s_st.last_vbo[s].ptr = NULL;
                s_st.dirty_vbo_mask |= (1u << s);
                was_bound = true;
            }
        }
        uint64_t cur_frame = g_gx2.frame_count;
        uint64_t idle      = (cur_frame >= e->last_used_frame) ? (cur_frame - e->last_used_frame) : 0ull;
        if (g_gx2.initialized && !in_l1 && !was_bound && idle >= 4ull) {
            vbo_cache_free_buf(e->buf, e->in_fg, e->fg_epoch);
        } else {
            OSTime ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
            replay_defer_free_buf(e->buf, e->in_fg, e->fg_epoch, ts);
        }
    }
    vbo_cache_bytes_sub(e->in_fg, e->alloc_sz);
    if (s_vbo_used_count > 0u) s_vbo_used_count--;
    e->used     = false;
    e->in_fg    = false;
    e->fg_epoch = 0u;
    e->buf      = NULL;
    vbo_cache_free_slot_push(idx);
}

static inline __attribute__((unused)) void vbo_cache_evict_fg_ibo_slot(int idx) {
    SwappedIboEntry *e = &s_ibo_cache[idx];
    if (!e->used) return;
    if (e->buf) {
        if (s_st.last_ibo_ptr == e->buf) {
            s_st.last_ibo_ptr  = NULL;
            s_st.last_ibo_addr = 0ull;
        }
        OSTime ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
        replay_defer_free_buf(e->buf, e->in_fg, e->fg_epoch, ts);
    }
    ibo_cache_bytes_sub(e->in_fg, e->alloc_sz);
    e->used     = false;
    e->in_fg    = false;
    e->fg_epoch = 0u;
    e->buf      = NULL;
}

static inline __attribute__((unused)) void vbo_cache_evict_fg_to_cap(
    size_t fg_cap, uint32_t alloc_sz, bool is_ibo) {
    uint32_t evicted = 0u;
    while ((size_t)s_vbo_fg_bytes + (size_t)s_ibo_fg_bytes + (size_t)alloc_sz > fg_cap) {
        int lru = vbo_cache_find_lru_pool(true);
        if (lru < 0) break;
        s_vbo_evicts++;
        vbo_cache_evict_fg_vbo_slot(lru);
        evicted++;
    }
    if (evicted > 0u) {
        size_t low_water = (fg_cap * 19u) / 20u;
        uint64_t cur_frame = g_gx2.frame_count;
        for (uint32_t batch = 0u;
             batch < 32u && (size_t)s_vbo_fg_bytes + (size_t)s_ibo_fg_bytes + (size_t)alloc_sz > low_water;
             batch++) {
            int lru = vbo_cache_find_lru_pool(true);
            if (lru < 0) break;
            const SwappedVboEntry *e = &s_vbo_cache[lru];
            if (!e->used) break;
            uint64_t idle = (cur_frame >= e->last_used_frame) ? (cur_frame - e->last_used_frame) : 0ull;
            if (idle < 4ull) break;
            s_vbo_evicts++;
            vbo_cache_evict_fg_vbo_slot(lru);
            evicted++;
        }
#ifdef __WIIU__
        wiiu_twin_note_vbo_evict(evicted);
#endif
    }
    if (is_ibo) {
        while ((size_t)s_vbo_fg_bytes + (size_t)s_ibo_fg_bytes + (size_t)alloc_sz > fg_cap) {
            int lru = ibo_cache_find_lru_pool(true);
            if (lru < 0) break;
            vbo_cache_evict_fg_ibo_slot(lru);
        }
    }
}

static inline __attribute__((unused)) void *vbo_cache_try_alloc_fg(
    uint32_t alloc_sz, size_t align, bool is_ibo, uint32_t *out_fg_epoch) {
    *out_fg_epoch = 0u;
#if defined(__WIIU__) || defined(GX2_TEST_FG_VBO)
    size_t fg_cap = vbo_cache_fg_cap_bytes();
    if (fg_cap == 0u || (size_t)alloc_sz > fg_cap) return NULL;

    if (__builtin_expect(s_replay_fg_defer_count != 0u, 0)) {
        OSTime retired = g_gx2.initialized ? GX2GetRetiredTimeStamp() : (OSTime)INT64_MAX;
        replay_fg_defer_reap_now(retired, false);
    }

    // Preserve >= 1 MiB free in FG so non-RT textures aren't starved.
    // Reclaim only cold GPU-retired (idle >= 4f) FG VBOs if headroom is tight; never thrash hot VBOs.
    const size_t min_free = (size_t)VBO_FG_RESERVE_FREE_BYTES + (size_t)alloc_sz;
    size_t fg_free = wiiu_fg_free_bytes();
    if (fg_free < min_free) {
        uint64_t cur_frame = g_gx2.frame_count;
        uint32_t cold_ev = 0u;
        for (uint32_t tries = 0u; tries < 16u && fg_free < min_free; tries++) {
            int lru = vbo_cache_find_lru_pool(true);
            if (lru < 0) break;
            const SwappedVboEntry *e = &s_vbo_cache[lru];
            if (!e->used) break;
            uint64_t idle = (cur_frame >= e->last_used_frame) ? (cur_frame - e->last_used_frame) : 0ull;
            if (idle < 4ull) break;
            s_vbo_evicts++;
            vbo_cache_evict_fg_vbo_slot(lru);
            cold_ev++;
            fg_free = wiiu_fg_free_bytes();
        }
#ifdef __WIIU__
        if (cold_ev > 0u) wiiu_twin_note_vbo_evict(cold_ev);
#else
        (void)cold_ev;
#endif
        if (fg_free < min_free) {
            return NULL;
        }
    }

    // Enforce dynamic vbo_fg_cap by evicting oldest FG-backed entries first.
    if ((size_t)s_vbo_fg_bytes + (size_t)s_ibo_fg_bytes + (size_t)alloc_sz > fg_cap) {
        vbo_cache_evict_fg_to_cap(fg_cap, alloc_sz, is_ibo);
        if ((size_t)s_vbo_fg_bytes + (size_t)s_ibo_fg_bytes + (size_t)alloc_sz > fg_cap) {
            return NULL;
        }
        if (wiiu_fg_free_bytes() < min_free) {
            return NULL;
        }
    }

    // Snapshot FG epoch strictly BEFORE tail allocation (2-zone tail packing).
    uint32_t ep = wiiu_fg_epoch();
    void *p = wiiu_fg_alloc_tail(alloc_sz, align);
    if (!p && s_replay_fg_defer_count != 0u) {
        OSTime retired = g_gx2.initialized ? GX2GetRetiredTimeStamp() : (OSTime)INT64_MAX;
        replay_fg_defer_reap_now(retired, false);
        if (wiiu_fg_free_bytes() >= min_free) {
            ep = wiiu_fg_epoch();
            p  = wiiu_fg_alloc_tail(alloc_sz, align);
        }
    }
    if (p) {
        *out_fg_epoch = ep;
    }
    return p;
#else
    (void)alloc_sz;
    (void)align;
    (void)is_ibo;
    return NULL;
#endif
}

// Hardware-fenced Zero-Copy Coherent UBO tracker (4 KiB packed state pages + 64 KiB aligned slab flush):
// Safely unlocks zero-copy direct binding for multi-buffered guest UBO rings (e.g. gsys 24 MiB ring)
// while keeping single-buffered/frame-reused UI rings (e.g. nw::lyt) permanently in ubo_ring!
// Packed uint32_t s_coh_zc_entry[COH_MAX_PAGES]: [state:3 | last_frame:29] (1 cacheline instead of 2)
// State per 4 KiB page: 0=unknown, 1=observed1 (probing), 2=verified_safe_zc,
//   3=banned (low bit 1 = known coherent pool; low bit 0 = generic/mutated ban),
//   4/5=strikes, 6=verified_noncoh (GPU-only CPU_NO_ACCESS)
// Per-slab 64 KiB s_coh_zc_flushed_slab[] avoids 256 KiB over-flushing while coalescing nearby UBO invalidates!
#define COH_PAGE_SHIFT         12u
#define COH_PAGE_SIZE          (1u << COH_PAGE_SHIFT)
#define COH_FLUSH_SHIFT        16u
#define COH_FLUSH_SIZE         (1u << COH_FLUSH_SHIFT)
#define COH_MAX_PAGES          ((uint32_t)((GUEST_SIZE + COH_PAGE_SIZE - 1ull) >> COH_PAGE_SHIFT))
#define COH_MAX_SLABS          ((uint32_t)((GUEST_SIZE + COH_FLUSH_SIZE - 1ull) >> COH_FLUSH_SHIFT))
#define COH_ENT_STATE(e)       ((e) >> 29)
#define COH_ENT_FRAME(e)       ((e) & 0x1FFFFFFFu)
#define COH_ENT_PACK(st, fr)   (((uint32_t)(st) << 29) | ((uint32_t)(fr) & 0x1FFFFFFFu))

static uint32_t s_coh_zc_entry[COH_MAX_PAGES];
static uint32_t s_coh_zc_flushed_slab[COH_MAX_SLABS];
static uint32_t s_coh_ban_min_p = 0xFFFFFFFFu;
static uint32_t s_coh_ban_max_p = 0u;
static uint32_t s_coh_sub_gen = 1u;
static uint32_t s_last_pool_change_gen = 0u;
static OSTime   s_frame_end_ts[4];
static OSTime   s_retired_ts_cache = 0;

// Per-submit 2,048-entry (1024x2-way) verified clean non-coherent UBO cache:
// repeat binds of static non-coherent (ga, sz) within the current submit skip
// gx2_guest_dirty_gen_at() + gx2_flush_guest_buffer_noncoh() completely (0 external calls, 0 lwsyncs).
#define NC_UBO_CACHE_SETS 1024u
#define NC_UBO_CACHE_WAYS 2u
typedef struct NcUboCacheEntry {
    uint64_t ga;
    uint32_t sz;
    uint32_t dgen;
    uint32_t sub_gen;
    uint16_t mut_gen;
} NcUboCacheEntry;
static NcUboCacheEntry s_nc_ubo_cache[NC_UBO_CACHE_SETS * NC_UBO_CACHE_WAYS];
static uint8_t         s_nc_ubo_rr[NC_UBO_CACHE_SETS];

static inline uint32_t nc_ubo_cache_set(uint64_t ga) {
    // src is 256-byte aligned; 32-bit Fibonacci hash of (ga >> 8) -> [0, 1023]
    return (((uint32_t)(ga >> 8)) * 0x9e3779b1u) >> 22;
}

// L1d-resident coarse 64 KiB-page UBO fast-reject bitmap (~1.68 KiB = 26 Espresso cache lines):
// bit gp == 1 iff 64 KiB page gp is verified NOT CPU_NO_ACCESS (i.e. coherent CPU_CACHED /
// CPU_UNCACHED or unmapped, where gx2_guest_dirty_gen_at returns is_coh == true) under
// s_last_pool_change_gen. Rejects 99.9% of non-same-slot UBO binds in 1 L1d hit BEFORE touching
// the 858 KiB 4 KiB-granularity s_coh_zc_entry[] array or calling gx2_guest_dirty_gen_at()!
#define UBO_COH_64K_WORDS ((GX2_DIRTY_PAGES + 31u) >> 5)
static uint32_t s_ubo_coh_64k_pages[UBO_COH_64K_WORDS];

static inline bool ubo_page_64k_is_known_coh(uint32_t gp) {
    return gp < GX2_DIRTY_PAGES &&
           ((s_ubo_coh_64k_pages[gp >> 5] >> (gp & 31u)) & 1u) != 0u;
}

static inline void ubo_page_64k_mark_coh(uint32_t gp) {
    if (gp < GX2_DIRTY_PAGES) {
        s_ubo_coh_64k_pages[gp >> 5] |= (1u << (gp & 31u));
    }
}

static inline void coh_zc_mark_banned_page(uint32_t p) {
    s_coh_zc_entry[p] = COH_ENT_PACK(3u, 0u);
    if (p < s_coh_ban_min_p) s_coh_ban_min_p = p;
    if (p > s_coh_ban_max_p) s_coh_ban_max_p = p;
}

static inline void coh_zc_mark_coh_banned_page(uint32_t p) {
    s_coh_zc_entry[p] = COH_ENT_PACK(3u, 1u);
    if (p < s_coh_ban_min_p) s_coh_ban_min_p = p;
    if (p > s_coh_ban_max_p) s_coh_ban_max_p = p;
}

static __attribute__((noinline)) void coh_zc_reset_bans(void) {
    memset(s_ubo_coh_64k_pages, 0, sizeof s_ubo_coh_64k_pages);
    if (s_coh_ban_min_p > s_coh_ban_max_p || s_coh_ban_min_p >= COH_MAX_PAGES) return;
    uint32_t end = s_coh_ban_max_p;
    if (end >= COH_MAX_PAGES) end = COH_MAX_PAGES - 1u;
    for (uint32_t p = s_coh_ban_min_p; p <= end; p++) {
        uint32_t st = COH_ENT_STATE(s_coh_zc_entry[p]);
        if (st == 3u) {
            s_coh_zc_entry[p] = 0u;
        }
    }
    s_coh_ban_min_p = 0xFFFFFFFFu;
    s_coh_ban_max_p = 0u;
}

static inline uint32_t coh_cur_frame(void) {
    uint32_t f = (uint32_t)((g_gx2.frame_count + 1ull) & 0x1FFFFFFFu);
    return f ? f : 1u;
}

static inline bool coh_page_range(uint64_t ga, uint64_t size, uint32_t *out_p0, uint32_t *out_p1) {
    if (!size || ga < GUEST_LO || ga >= GUEST_HI) return false;
    uint64_t end = ga + size;
    if (end > GUEST_HI) end = GUEST_HI;
    if (end <= ga) return false;
    uint32_t p0 = (uint32_t)((ga - GUEST_LO) >> COH_PAGE_SHIFT);
    uint32_t p1 = (uint32_t)(((end - 1ull) - GUEST_LO) >> COH_PAGE_SHIFT);
    if (p1 >= COH_MAX_PAGES) p1 = COH_MAX_PAGES - 1u;
    *out_p0 = p0;
    *out_p1 = p1;
    return true;
}

static inline void coh_zc_ban_range(uint64_t ga, uint64_t size) {
    uint32_t p0, p1;
    if (!coh_page_range(ga, size, &p0, &p1)) return;
    for (uint32_t p = p0; p <= p1; p++) {
        coh_zc_mark_banned_page(p);
    }
}

static inline bool mut_gen_pages_clean(uint32_t p0, uint32_t p1, uint16_t mut_gen) {
    if (__builtin_expect(s_cur_mut_gen == mut_gen || p0 == 0xFFFFFFFFu, 1)) {
        return true;
    }
    if (__builtin_expect(p0 == p1, 1)) {
        return s_page_mut_gen[p0] <= mut_gen;
    }
    for (uint32_t p = p0; p <= p1; p++) {
        if (s_page_mut_gen[p] > mut_gen) return false;
    }
    return true;
}

// Wave Q6: Persistent Cross-Frame Static-UBO MEM2 Cache (256 sets x 2 ways = 512 slots x 512 B = 256 KiB).
// Promotes small (8..512 B) non-coherent UBOs verified unchanged across 2 consecutive frames into
// immutable MEM2 backing (lazy wiiu_mem2_alloc on __WIIU__, static fallback on host), surviving
// gx2_replay_flip_ubo_ring() with 0 ring alloc, 0 memcpy/dcbst, 0 ring flush, and pointer-equal last_ubo!
#define STATIC_UBO_SETS       256u
#define STATIC_UBO_WAYS       2u
#define STATIC_UBO_CAP        (STATIC_UBO_SETS * STATIC_UBO_WAYS)
#define STATIC_UBO_SLOT_BYTES 512u
#define STATIC_UBO_MAX_BYTES  512u

typedef struct StaticUboEntry {
    const uint8_t *src;
    uint8_t       *dst;
    uint32_t       dgen;
    uint32_t       valid_gen;
    uint64_t       first_u64;
    uint64_t       last_u64;
    uint64_t       last_used_fstamp; // 1-based (g_gx2.frame_count + 1ull); 0ull == never used / GPU-idle
    uint32_t       p0;
    uint16_t       raw_copy_sz;
    uint16_t       bind_sz;
    uint16_t       p1_delta;
    uint16_t       mut_gen;
    uint32_t       gp0;
    uint32_t       gp1;
} StaticUboEntry;

typedef struct StaticUboCand {
    const uint8_t *src;
    uint32_t       dgen;
    uint32_t       valid_gen;
    uint64_t       first_u64;
    uint64_t       last_u64;
    uint64_t       last_frame;
    uint16_t       raw_copy_sz;
} StaticUboCand;

static StaticUboEntry s_static_ubo_cache[STATIC_UBO_CAP];
static uint32_t       s_static_ubo_lru[STATIC_UBO_SETS >> 5];
static StaticUboCand  s_static_ubo_cand[STATIC_UBO_CAP];
static uint32_t       s_static_ubo_cand_rr      = 0u;
static uint32_t       s_static_ubo_valid_gen    = 1u;
static uint32_t       s_static_ubo_live_cnt     = 0u;
static uint64_t       s_static_ubo_min_addr     = UINT64_MAX;
static uint64_t       s_static_ubo_max_end      = 0ull;
static uint8_t       *s_static_ubo_mem          = NULL;
static bool           s_static_ubo_alloc_failed = false;
#ifndef __WIIU__
static _Alignas(256) uint8_t s_static_ubo_host_backing[STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES];
#endif

static inline uint32_t static_ubo_set(const uint8_t *src) {
    return (uint32_t)((((uintptr_t)src >> 8) ^ ((uintptr_t)src >> 16)) & (STATIC_UBO_SETS - 1u));
}

// Wave Q8 Cut 1: 3-point early-reject (first, last, mid u32) + 64-bit XOR scan.
static inline bool ring_ubo_bytes_equal(const uint8_t *ea, const uint8_t *eb, uint32_t hsz) {
    if (__builtin_expect(hsz >= 4u, 1)) {
        uint32_t a0, b0;
        memcpy(&a0, ea, 4u);
        memcpy(&b0, eb, 4u);
        if (a0 != b0) return false;
        if (hsz >= 8u) {
            uint32_t al, bl;
            memcpy(&al, ea + hsz - 4u, 4u);
            memcpy(&bl, eb + hsz - 4u, 4u);
            if (al != bl) return false;
            if (hsz >= 16u) {
                uint32_t mid = (hsz >> 1) & ~3u;
                uint32_t am, bm;
                memcpy(&am, ea + mid, 4u);
                memcpy(&bm, eb + mid, 4u);
                if (am != bm) return false;
            }
        }
    }
    uint32_t ei = 0u;
    for (; ei + 16u <= hsz; ei += 16u) {
        uint64_t a0, a1, b0, b1;
        memcpy(&a0, ea + ei + 0u, 8u);
        memcpy(&b0, eb + ei + 0u, 8u);
        memcpy(&a1, ea + ei + 8u, 8u);
        memcpy(&b1, eb + ei + 8u, 8u);
        if (((a0 ^ b0) | (a1 ^ b1)) != 0ull) return false;
    }
    if (ei + 8u <= hsz) {
        uint64_t a0, b0;
        memcpy(&a0, ea + ei, 8u);
        memcpy(&b0, eb + ei, 8u);
        if (a0 != b0) return false;
        ei += 8u;
    }
    if (ei + 4u <= hsz) {
        uint32_t a0, b0;
        memcpy(&a0, ea + ei, 4u);
        memcpy(&b0, eb + ei, 4u);
        if (a0 != b0) return false;
        ei += 4u;
    }
    for (; ei < hsz; ei++) {
        if (ea[ei] != eb[ei]) return false;
    }
    return true;
}

static inline void static_ubo_lru_mark_mru(uint32_t set, uint32_t way) {
    uint32_t word = s_static_ubo_lru[set >> 5];
    uint32_t bit  = 1u << (set & 31u);
    uint32_t want = way ? (word | bit) : (word & ~bit);
    if (want != word) s_static_ubo_lru[set >> 5] = want;
}

static inline uint32_t static_ubo_lru_victim(uint32_t set) {
    return (((s_static_ubo_lru[set >> 5] >> (set & 31u)) & 1u) ^ 1u);
}

static inline bool ptr_in_static_ubo_mem(const void *p) {
    if (!p || !s_static_ubo_mem) return false;
    uintptr_t u  = (uintptr_t)p;
    uintptr_t lo = (uintptr_t)s_static_ubo_mem;
    uintptr_t hi = lo + (uintptr_t)(STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES);
    return u >= lo && u < hi;
}

static inline void static_ubo_clear_last_ubo_ptr(const void *dst) {
    if (!dst) return;
    for (int st = 0; st < 2; st++) {
        for (int sl = 0; sl < 16; sl++) {
            if (s_st.last_ubo[st][sl].ptr == dst) {
                s_st.last_ubo[st][sl].ptr        = NULL;
                s_st.last_ubo[st][sl].size       = 0u;
                s_st.last_ubo[st][sl].guest_src  = NULL;
                s_st.last_ubo[st][sl].guest_sz   = 0u;
                s_st.last_ubo[st][sl].guest_dgen = 0u;
                s_st.last_ubo[st][sl].guest_coh  = false;
                s_st.last_ubo_live_mask[st]     &= (uint16_t)~(1u << sl);
                s_st.last_ubo_noncoh_mask[st]   &= (uint16_t)~(1u << sl);
            }
#ifdef __WIIU__
            if (sl < (int)UBO_SLOT_PREV_SLOTS && s_ubo_slot_prev[st][sl].dst == dst) {
                s_ubo_slot_prev[st][sl].src = NULL;
                s_ubo_slot_prev[st][sl].dst = NULL;
            }
#endif
        }
    }
}

static inline void static_ubo_clear_ring_alias(const uint8_t *src, const void *dst) {
    if (!src || !dst) return;
    uint32_t rset  = (uint32_t)((((uintptr_t)src >> 8) ^ ((uintptr_t)src >> 14)) & (RING_UBO_SETS - 1u));
    uint32_t rbase = rset * RING_UBO_WAYS;
    for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
        if (s_ring_ubo_cache[rbase + w].dst == dst) {
            s_ring_ubo_cache[rbase + w].gen = 0u;
        }
    }
}

static void static_ubo_invalidate_all(bool gpu_idle) {
    if (s_static_ubo_mem) {
        for (int st = 0; st < 2; st++) {
            for (int sl = 0; sl < 16; sl++) {
                if (ptr_in_static_ubo_mem(s_st.last_ubo[st][sl].ptr)) {
                    s_st.last_ubo[st][sl].ptr        = NULL;
                    s_st.last_ubo[st][sl].size       = 0u;
                    s_st.last_ubo[st][sl].guest_src  = NULL;
                    s_st.last_ubo[st][sl].guest_sz   = 0u;
                    s_st.last_ubo[st][sl].guest_dgen = 0u;
                    s_st.last_ubo[st][sl].guest_coh  = false;
                    s_st.last_ubo_live_mask[st]     &= (uint16_t)~(1u << sl);
                    s_st.last_ubo_noncoh_mask[st]   &= (uint16_t)~(1u << sl);
                }
#ifdef __WIIU__
                if (sl < (int)UBO_SLOT_PREV_SLOTS && ptr_in_static_ubo_mem(s_ubo_slot_prev[st][sl].dst)) {
                    s_ubo_slot_prev[st][sl].src = NULL;
                    s_ubo_slot_prev[st][sl].dst = NULL;
                }
#endif
            }
        }
    }
    s_static_ubo_live_cnt = 0u;
    s_static_ubo_min_addr = UINT64_MAX;
    s_static_ubo_max_end  = 0ull;
    if (++s_static_ubo_valid_gen == 0u) {
        for (uint32_t i = 0u; i < STATIC_UBO_CAP; i++) {
            s_static_ubo_cache[i].valid_gen = 0u;
            s_static_ubo_cand[i].valid_gen  = 0u;
        }
        s_static_ubo_valid_gen = 1u;
    }
    if (gpu_idle) {
        for (uint32_t i = 0u; i < STATIC_UBO_CAP; i++) {
            s_static_ubo_cache[i].last_used_fstamp = 0ull;
        }
    }
}

static void static_ubo_invalidate_range(uint64_t ga, uint64_t size) {
    if (__builtin_expect(!size || s_static_ubo_max_end == 0ull, 1)) return;
    uint64_t g_end = ga + size;
    if (g_end <= ga || ga >= s_static_ubo_max_end || g_end <= s_static_ubo_min_addr) {
        return;
    }
    uintptr_t lo = (uintptr_t)g_cptr(ga);
    uintptr_t hi = lo + (uintptr_t)size;
    uint32_t vgen = s_static_ubo_valid_gen;
    if (s_static_ubo_live_cnt > 0u) {
        for (uint32_t i = 0u; i < STATIC_UBO_CAP; i++) {
            StaticUboEntry *e = &s_static_ubo_cache[i];
            if (e->valid_gen != vgen) continue;
            uintptr_t elo = (uintptr_t)e->src;
            uintptr_t ehi = elo + (uintptr_t)e->raw_copy_sz;
            if (elo < hi && ehi > lo) {
                e->valid_gen = 0u;
                if (s_static_ubo_live_cnt > 0u) s_static_ubo_live_cnt--;
                static_ubo_clear_last_ubo_ptr(e->dst);
                static_ubo_clear_ring_alias(e->src, e->dst);
            }
        }
    }
    for (uint32_t i = 0u; i < STATIC_UBO_CAP; i++) {
        StaticUboCand *c = &s_static_ubo_cand[i];
        if (c->valid_gen != vgen) continue;
        uintptr_t elo = (uintptr_t)c->src;
        uintptr_t ehi = elo + (uintptr_t)c->raw_copy_sz;
        if (elo < hi && ehi > lo) {
            c->valid_gen = 0u;
        }
    }
}

static __attribute__((noinline)) void static_ubo_invalidate_stale_dgen(void) {
    if (s_static_ubo_live_cnt == 0u) return;
    uint32_t vgen = s_static_ubo_valid_gen;
    for (uint32_t i = 0u; i < STATIC_UBO_CAP; i++) {
        StaticUboEntry *e = &s_static_ubo_cache[i];
        if (e->valid_gen != vgen) continue;
        bool ok = false;
        if (e->gp0 == e->gp1 && e->gp0 < GX2_DIRTY_PAGES) {
            ok = (__atomic_load_n(&g_gx2_page_dirty_gen[e->gp0], __ATOMIC_RELAXED) == e->dgen);
        } else {
            bool coh = true;
            uint32_t dgen = gx2_guest_dirty_gen_at(g_to_guest(e->src), (uint64_t)e->raw_copy_sz, &coh);
            ok = (!coh && dgen == e->dgen);
        }
        if (!ok) {
            e->valid_gen = 0u;
            if (s_static_ubo_live_cnt > 0u) s_static_ubo_live_cnt--;
            static_ubo_clear_last_ubo_ptr(e->dst);
            static_ubo_clear_ring_alias(e->src, e->dst);
        }
    }
}

static inline void static_ubo_on_barrier(void) {
    if (__builtin_expect(s_static_ubo_live_cnt != 0u, 0)) {
        uint32_t cur_gd = gx2_guest_dirty_gen_at(0ull, 0ull, NULL);
        if (__builtin_expect(cur_gd != s_last_sub_global_dgen, 0)) {
            s_last_sub_global_dgen = cur_gd;
            static_ubo_invalidate_stale_dgen();
        }
    }
}

static inline StaticUboEntry *static_ubo_lookup(const uint8_t *src, uint32_t eff_sz) {
    if (__builtin_expect(s_static_ubo_live_cnt == 0u ||
                         eff_sz < 8u || eff_sz > STATIC_UBO_MAX_BYTES, 0)) {
        return NULL;
    }
    uint32_t vgen = s_static_ubo_valid_gen;
    uint32_t set  = static_ubo_set(src);
    uint32_t base = set * STATIC_UBO_WAYS;
    for (uint32_t w = 0u; w < STATIC_UBO_WAYS; w++) {
        StaticUboEntry *e = &s_static_ubo_cache[base + w];
        if (e->valid_gen == vgen && e->src == src && e->raw_copy_sz == (uint16_t)eff_sz) {
            uint32_t ep1 = (e->p0 != 0xFFFFFFFFu) ? (e->p0 + (uint32_t)e->p1_delta) : 0u;
            if (__builtin_expect(!mut_gen_pages_clean(e->p0, ep1, e->mut_gen), 0)) {
                e->valid_gen = 0u;
                if (s_static_ubo_live_cnt > 0u) s_static_ubo_live_cnt--;
                static_ubo_clear_last_ubo_ptr(e->dst);
                static_ubo_clear_ring_alias(e->src, e->dst);
                return NULL;
            }
            bool dgen_ok = false;
            if (__builtin_expect(e->gp0 == e->gp1 && e->gp0 < GX2_DIRTY_PAGES, 1)) {
                dgen_ok = (__atomic_load_n(&g_gx2_page_dirty_gen[e->gp0], __ATOMIC_RELAXED) == e->dgen);
            } else {
                bool coh = true;
                uint32_t cur_dgen = gx2_guest_dirty_gen_at(g_to_guest(src), (uint64_t)eff_sz, &coh);
                dgen_ok = (!coh && cur_dgen == e->dgen);
            }
            if (__builtin_expect(!dgen_ok ||
                                 le_ld64(src) != e->first_u64 ||
                                 le_ld64(src + eff_sz - 8u) != e->last_u64, 0)) {
                e->valid_gen = 0u;
                if (s_static_ubo_live_cnt > 0u) s_static_ubo_live_cnt--;
                static_ubo_clear_last_ubo_ptr(e->dst);
                static_ubo_clear_ring_alias(e->src, e->dst);
                return NULL;
            }
            e->mut_gen          = s_cur_mut_gen;
            e->last_used_fstamp = g_gx2.frame_count + 1ull;
            static_ubo_lru_mark_mru(set, w);
            return e;
        }
    }
    return NULL;
}

static inline __attribute__((unused)) bool src_is_known_coh_64k(const uint8_t *src, uint32_t eff_sz) {
    if (__builtin_expect(!g_guest_arena || eff_sz == 0u, 0)) return true;
    uintptr_t off = (uintptr_t)src - (uintptr_t)g_guest_arena;
    if (__builtin_expect(off >= g_guest_arena_size || (size_t)eff_sz > g_guest_arena_size - off, 0)) return true;
    uint32_t gp0 = (uint32_t)(off >> 16);
    uint32_t gp1 = (uint32_t)((off + (uintptr_t)eff_sz - 1u) >> 16);
    return (gp0 == gp1 && ubo_page_64k_is_known_coh(gp0));
}

static __attribute__((noinline)) StaticUboEntry *static_ubo_maybe_promote(const uint8_t *src,
                                                                          uint32_t eff_sz,
                                                                          uint32_t sz) {
    if (eff_sz < 8u || eff_sz > STATIC_UBO_MAX_BYTES || sz > STATIC_UBO_SLOT_BYTES || !g_guest_arena) {
        return NULL;
    }
    uintptr_t off = (uintptr_t)src - (uintptr_t)g_guest_arena;
    if (__builtin_expect(off >= g_guest_arena_size || (size_t)eff_sz > g_guest_arena_size - off, 0)) {
        return NULL;
    }
    uint32_t gp0 = (uint32_t)(off >> 16);
    uint32_t gp1 = (uint32_t)((off + (uintptr_t)eff_sz - 1u) >> 16);
    if (__builtin_expect(gp0 == gp1 && ubo_page_64k_is_known_coh(gp0), 1)) {
        return NULL;
    }
    uint64_t ga   = g_to_guest(src);
    bool     coh  = true;
    uint32_t dgen = gx2_guest_dirty_gen_at(ga, (uint64_t)eff_sz, &coh);
    if (coh) {
        if (gp0 == gp1 &&
            __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == s_last_pool_change_gen) {
            ubo_page_64k_mark_coh(gp0);
        }
        return NULL;
    }

    uint64_t fp0    = le_ld64(src);
    uint64_t fp1    = le_ld64(src + eff_sz - 8u);
    uint64_t fc     = g_gx2.frame_count;
    uint64_t fstamp = fc + 1ull;
    uint32_t vgen   = s_static_ubo_valid_gen;
    uint32_t set    = static_ubo_set(src);
    uint32_t base   = set * STATIC_UBO_WAYS;

    StaticUboCand *cand = NULL;
    int free_w = -1;
    for (uint32_t w = 0u; w < STATIC_UBO_WAYS; w++) {
        StaticUboCand *c = &s_static_ubo_cand[base + w];
        if (c->valid_gen == vgen && c->src == src && c->raw_copy_sz == (uint16_t)eff_sz) {
            cand = c;
            break;
        }
        if (free_w < 0 && (c->valid_gen != vgen || c->last_frame + 1ull < fc)) {
            free_w = (int)w;
        }
    }
    if (!cand) {
        uint32_t pick_w = (free_w >= 0) ? (uint32_t)free_w : (s_static_ubo_cand_rr++ & 1u);
        cand = &s_static_ubo_cand[base + pick_w];
        cand->src         = src;
        cand->raw_copy_sz = (uint16_t)eff_sz;
        cand->dgen        = dgen;
        cand->first_u64   = fp0;
        cand->last_u64    = fp1;
        cand->last_frame  = fc;
        cand->valid_gen   = vgen;
        uint64_t g_end = ga + (uint64_t)eff_sz;
        if (ga    < s_static_ubo_min_addr) s_static_ubo_min_addr = ga;
        if (g_end > s_static_ubo_max_end)  s_static_ubo_max_end  = g_end;
        return NULL;
    }

    if (cand->dgen != dgen || cand->first_u64 != fp0 || cand->last_u64 != fp1) {
        cand->dgen       = dgen;
        cand->first_u64  = fp0;
        cand->last_u64   = fp1;
        cand->last_frame = fc;
        return NULL;
    }
    if (cand->last_frame == fc) {
        return NULL;
    }
    if (cand->last_frame + 1ull != fc) {
        cand->last_frame = fc;
        return NULL;
    }
    cand->last_frame = fc;

    // Verified unchanged across 2 consecutive frames -> allocate MEM2 backing lazily & promote!
    if (!s_static_ubo_mem) {
        if (s_static_ubo_alloc_failed) return NULL;
#ifdef __WIIU__
        s_static_ubo_mem = (uint8_t *)wiiu_mem2_alloc(
            STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES, GX2_UNIFORM_BLOCK_ALIGNMENT);
        if (!s_static_ubo_mem) {
            s_static_ubo_alloc_failed = true;
            return NULL;
        }
        memset(s_static_ubo_mem, 0, STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES);
        DCStoreRange(s_static_ubo_mem, STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES);
        wiiu_twin_note_dcstore(STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES);
        __asm__ volatile("sync" ::: "memory");
        if (g_gx2.initialized) {
            GX2Invalidate(GX2_INVALIDATE_MODE_UNIFORM_BLOCK,
                          s_static_ubo_mem, STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES);
        }
#else
        s_static_ubo_mem = s_static_ubo_host_backing;
#endif
    }

    // Pick a GPU-retired slot in this 2-way set (NEVER overwrite a slot used within the last 2 frames!)
    int pick_w = -1;
    for (uint32_t w = 0u; w < STATIC_UBO_WAYS; w++) {
        StaticUboEntry *e = &s_static_ubo_cache[base + w];
        if (e->valid_gen != vgen &&
            (e->last_used_fstamp == 0ull || fstamp >= e->last_used_fstamp + 3ull)) {
            pick_w = (int)w;
            break;
        }
    }
    if (pick_w < 0) {
        uint32_t vic = static_ubo_lru_victim(set);
        StaticUboEntry *ev = &s_static_ubo_cache[base + vic];
        if (ev->last_used_fstamp == 0ull || fstamp >= ev->last_used_fstamp + 3ull) {
            pick_w = (int)vic;
        } else {
            uint32_t alt = vic ^ 1u;
            StaticUboEntry *ea = &s_static_ubo_cache[base + alt];
            if (ea->last_used_fstamp == 0ull || fstamp >= ea->last_used_fstamp + 3ull) {
                pick_w = (int)alt;
            }
        }
    }
    if (pick_w < 0) {
        return NULL;
    }

    uint32_t slot_idx = base + (uint32_t)pick_w;
    StaticUboEntry *e = &s_static_ubo_cache[slot_idx];
    if (e->valid_gen == vgen) {
        static_ubo_clear_last_ubo_ptr(e->dst);
        static_ubo_clear_ring_alias(e->src, e->dst);
        if (s_static_ubo_live_cnt > 0u) s_static_ubo_live_cnt--;
    }

    uint8_t *dst = s_static_ubo_mem + (size_t)slot_idx * STATIC_UBO_SLOT_BYTES;
    memcpy(dst, src, eff_sz);
    if (eff_sz < sz) {
        memset(dst + eff_sz, 0, sz - eff_sz);
    }
#ifdef __WIIU__
    if (g_gx2_is_real_wiiu) {
        DCStoreRange(dst, sz);
        wiiu_twin_note_dcstore(sz);
        __asm__ volatile("sync" ::: "memory");
        if (g_gx2.initialized) {
            GX2Invalidate(GX2_INVALIDATE_MODE_UNIFORM_BLOCK, dst, sz);
        }
    } else if (g_gx2.initialized) {
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), dst, sz);
    }
#endif

    uint32_t p0 = 0xFFFFFFFFu, p1 = 0u;
    if (!coh_page_range(ga, (uint64_t)eff_sz, &p0, &p1)) {
        p0 = 0xFFFFFFFFu;
    }

    e->src              = src;
    e->dst              = dst;
    e->dgen             = dgen;
    e->valid_gen        = vgen;
    e->first_u64        = fp0;
    e->last_u64         = fp1;
    e->last_used_fstamp = fstamp;
    e->p0               = p0;
    e->raw_copy_sz      = (uint16_t)eff_sz;
    e->bind_sz          = (uint16_t)sz;
    e->p1_delta         = (p0 != 0xFFFFFFFFu && p1 >= p0) ? (uint16_t)(p1 - p0) : 0u;
    e->mut_gen          = s_cur_mut_gen;
    e->gp0              = gp0;
    e->gp1              = gp1;
    s_static_ubo_live_cnt++;
    static_ubo_lru_mark_mru(set, (uint32_t)pick_w);

    uint64_t g_end = ga + (uint64_t)eff_sz;
    if (ga    < s_static_ubo_min_addr) s_static_ubo_min_addr = ga;
    if (g_end > s_static_ubo_max_end)  s_static_ubo_max_end  = g_end;

    cand->valid_gen = 0u;
    return e;
}

static inline void static_ubo_insert_ring_alias(const uint8_t *src, uint32_t set,
                                                uint32_t way_to_evict,
                                                const StaticUboEntry *se) {
    uint32_t base    = set * RING_UBO_WAYS;
    uint32_t cur_gen = s_ring_cache_gen;
    uint32_t pick_way = RING_UBO_WAYS;
    uint32_t empty_way = RING_UBO_WAYS;
    for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
        uint32_t eg = s_ring_ubo_cache[base + w].gen;
        if (eg == cur_gen && s_ring_ubo_cache[base + w].src == src) {
            pick_way = w;
            break;
        }
        if (empty_way == RING_UBO_WAYS && eg != cur_gen) {
            empty_way = w;
        }
    }
    if (pick_way == RING_UBO_WAYS) {
        pick_way = (empty_way < RING_UBO_WAYS) ? empty_way : (way_to_evict & (RING_UBO_WAYS - 1u));
    }
    uint32_t pick = base + pick_way;
    RingUboCacheEntry *e = &s_ring_ubo_cache[pick];
    RingUboCacheCold  *c = &s_ring_ubo_cold[pick];
    e->src         = src;
    e->dst         = se->dst;
    e->gen         = cur_gen;
    e->sub_gen     = s_coh_sub_gen;
    e->src_size    = se->raw_copy_sz;
    e->sz_blocks   = RING_UBO_PACK_SZ((uint32_t)se->bind_sz, false);
    e->mut_gen     = s_cur_mut_gen;
    c->p0          = se->p0;
    c->dgen        = se->dgen;
    c->p1_delta    = se->p1_delta;
    c->flags       = RING_UBO_COLD_GUEST;
    c->miss_streak = 0u;
    if (se->p0 != 0xFFFFFFFFu) {
        ring_ubo_occ_mark_range(se->p0, se->p0 + (uint32_t)se->p1_delta);
    }
    ring_ubo_lru_mark_mru(set, pick_way);
}

static inline void static_ubo_bind_and_cache(int stage, uint32_t gx2_slot,
                                             const uint8_t *src, uint32_t set,
                                             uint32_t way_to_evict,
                                             const StaticUboEntry *se) {
#if GX2_PROF
    s_prof.ubo_cache_hits++;
#endif
    static_ubo_insert_ring_alias(src, set, way_to_evict, se);
    const void *bind_ptr = se->dst;
    uint32_t    bind_sz  = (uint32_t)se->bind_sz;
    if (__builtin_expect((uint32_t)stage < 2u && gx2_slot < 16u, 1)) {
        if (s_st.last_ubo[stage][gx2_slot].ptr != bind_ptr ||
            s_st.last_ubo[stage][gx2_slot].size < bind_sz) {
            s_st.last_ubo[stage][gx2_slot].ptr  = bind_ptr;
            s_st.last_ubo[stage][gx2_slot].size = bind_sz;
#if GX2_PROF
            s_prof.ubo_gx2_calls++;
#if GX2_PROF_SUBDRAW
            uint64_t _ts0 = prof_now();
#endif
#endif
            if (stage == 0) GX2SetVertexUniformBlock(gx2_slot, bind_sz, (void *)bind_ptr);
            else            GX2SetPixelUniformBlock(gx2_slot, bind_sz, (void *)bind_ptr);
#if GX2_PROF && GX2_PROF_SUBDRAW
            s_prof.ubo_set_ns += prof_now() - _ts0;
#endif
        }
        s_st.last_ubo[stage][gx2_slot].guest_src  = src;
        s_st.last_ubo[stage][gx2_slot].guest_sz   = se->raw_copy_sz;
        s_st.last_ubo[stage][gx2_slot].guest_coh  = false;
        s_st.last_ubo[stage][gx2_slot].guest_dgen = se->dgen;
        uint16_t slot_bit = (uint16_t)(1u << gx2_slot);
        s_st.last_ubo_live_mask[stage]   |= slot_bit;
        s_st.last_ubo_noncoh_mask[stage] |= slot_bit;
    }
}

static bool try_bind_cpu_no_access_ubo(int stage, uint32_t gx2_slot,
                                       const uint8_t *src, uint32_t eff_sz, uint32_t sz);

static __attribute__((noinline)) bool coh_zc_try_bind(uint64_t ga, uint32_t sz, bool flush_now) {
    uint32_t p0, p1;
    if (!coh_page_range(ga, sz, &p0, &p1)) return false;
    uint32_t cur_f = coh_cur_frame();
    bool refreshed_retired_ts = false;
    bool all_safe = true;
    for (uint32_t p = p0; p <= p1; p++) {
        uint32_t ent = s_coh_zc_entry[p];
        uint32_t st  = COH_ENT_STATE(ent);
        if (st == 3u) { all_safe = false; continue; }
        uint32_t lf  = COH_ENT_FRAME(ent);
        if (lf != cur_f) {
            if (lf == 0u) {
                s_coh_zc_entry[p] = COH_ENT_PACK(1u, cur_f);
                all_safe = false;
            } else {
                uint32_t gap = (cur_f - lf) & 0x1FFFFFFFu;
                // Exact retirement condition: gap >= 3 OR (gap >= 2 AND Latte retired frame lf).
                // Uses per-submit s_retired_ts_cache, refreshing GX2GetRetiredTimeStamp() only on miss.
                bool retired = (gap >= 3u);
                if (!retired && gap >= 2u) {
                    OSTime need_ts = s_frame_end_ts[lf & 3u];
                    if (need_ts > 0) {
                        if (s_retired_ts_cache >= need_ts) {
                            retired = true;
                        } else if (!refreshed_retired_ts) {
                            s_retired_ts_cache = g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0;
                            refreshed_retired_ts = true;
                            retired = (s_retired_ts_cache >= need_ts);
                        }
                    }
                }
                if (!retired) {
                    uint32_t next_st;
                    if (gap <= 1u) {
                        // 3-strike consecutive gap<=1 rule (4 -> 5 -> 3 permanently banned in 3 frames)
                        next_st = (st < 4u) ? 4u : ((st == 4u) ? 5u : 3u);
                    } else {
                        // gap >= 2 && !retired: fall back to ubo_ring for THIS frame WITHOUT banning!
                        next_st = 1u;
                    }
                    if (next_st == 3u) {
                        coh_zc_mark_banned_page(p);
                    } else {
                        s_coh_zc_entry[p] = COH_ENT_PACK(next_st, cur_f);
                    }
                    all_safe = false;
                } else {
                    s_coh_zc_entry[p] = COH_ENT_PACK(2u, cur_f); // Verified multi-buffered & hardware-retired!
                }
            }
        } else if (st != 2u) {
            all_safe = false;
        }
    }
    if (!all_safe) return false;
    if (flush_now && g_guest_arena && g_guest_arena_size) {
        // 64 KiB aligned slab flush clamped to [GUEST_LO, GUEST_LO + g_guest_arena_size):
        // emits ONE GX2Invalidate(CPU | UNIFORM_BLOCK) per 64 KiB slab per submit!
        uint64_t arena_hi = GUEST_LO + (uint64_t)g_guest_arena_size;
        if (arena_hi > GUEST_HI) arena_hi = GUEST_HI;
        uint64_t r_end = ga + (uint64_t)sz;
        if (r_end > arena_hi) r_end = arena_hi;
        if (r_end > ga) {
            uint32_t sl0 = (uint32_t)((ga - GUEST_LO) >> COH_FLUSH_SHIFT);
            uint32_t sl1 = (uint32_t)(((r_end - 1ull) - GUEST_LO) >> COH_FLUSH_SHIFT);
            if (sl1 >= COH_MAX_SLABS) sl1 = COH_MAX_SLABS - 1u;
            uint64_t flush_lo = ~0ull;
            uint64_t flush_hi = 0ull;
            for (uint32_t sl = sl0; sl <= sl1; sl++) {
                if (s_coh_zc_flushed_slab[sl] != s_coh_sub_gen) {
                    s_coh_zc_flushed_slab[sl] = s_coh_sub_gen;
                    uint64_t s_lo = GUEST_LO + ((uint64_t)sl << COH_FLUSH_SHIFT);
                    uint64_t s_hi = s_lo + COH_FLUSH_SIZE;
                    if (s_lo < GUEST_LO) s_lo = GUEST_LO;
                    if (s_hi > arena_hi) s_hi = arena_hi;
                    if (s_hi > s_lo) {
                        if (s_lo < flush_lo) flush_lo = s_lo;
                        if (s_hi > flush_hi) flush_hi = s_hi;
                    }
                }
            }
            if (flush_hi > flush_lo) {
#if GX2_PROF && GX2_PROF_SUBDRAW
                uint64_t _tui0 = prof_now();
#endif
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK,
                              g_ptr(flush_lo), (uint32_t)(flush_hi - flush_lo));
#if GX2_PROF
                s_prof.ubo_inval_calls++;
#if GX2_PROF_SUBDRAW
                s_prof.ubo_inval_ns += prof_now() - _tui0;
#endif
#endif
            }
        }
    }
    return true;
}

#ifdef __WIIU__
static bool s_ring_dirty_sync = false;

// Wave Q1: Espresso PPC750CL zero-RFO streaming copy + inline dcbst per 32B cache line
// (uses only safe dcbz/dcbst/lfd/stfd/lwz/stw; a single `sync` before draw/flush drains all
// written UBO/VBO/IBO/tex2d lines to DDR3 without per-draw DCStoreRange cross-RPL overhead).
static inline void ppc_copy_zero_dcbst(uint8_t *dst, const uint8_t *src,
                                       uint32_t copy_sz, uint32_t total_sz) {
    if (__builtin_expect(((uintptr_t)dst & 31u) == 0u &&
                         ((uintptr_t)src & 3u) == 0u &&
                         copy_sz >= 32u, 1)) {
        uint8_t       *d   = dst;
        const uint8_t *s   = src;
        uint32_t       rem = copy_sz;
        if (__builtin_expect(((uintptr_t)src & 7u) == 0u, 1)) {
            while (rem >= 32u) {
                double v0, v1, v2, v3;
                __asm__ volatile(
                    "dcbz  0, %5\n\t"
                    "lfd   %0,  0(%4)\n\t"
                    "lfd   %1,  8(%4)\n\t"
                    "lfd   %2, 16(%4)\n\t"
                    "lfd   %3, 24(%4)\n\t"
                    "stfd  %0,  0(%5)\n\t"
                    "stfd  %1,  8(%5)\n\t"
                    "stfd  %2, 16(%5)\n\t"
                    "stfd  %3, 24(%5)\n\t"
                    "dcbst 0, %5"
                    : "=&f"(v0), "=&f"(v1), "=&f"(v2), "=&f"(v3)
                    : "b"(s), "b"(d)
                    : "memory");
                s   += 32u;
                d   += 32u;
                rem -= 32u;
            }
        } else {
            while (rem >= 32u) {
                uint32_t w0, w1, w2, w3;
                __asm__ volatile(
                    "dcbz  0, %5\n\t"
                    "lwz   %0,  0(%4)\n\t"
                    "lwz   %1,  4(%4)\n\t"
                    "lwz   %2,  8(%4)\n\t"
                    "lwz   %3, 12(%4)\n\t"
                    "stw   %0,  0(%5)\n\t"
                    "stw   %1,  4(%5)\n\t"
                    "stw   %2,  8(%5)\n\t"
                    "stw   %3, 12(%5)\n\t"
                    "lwz   %0, 16(%4)\n\t"
                    "lwz   %1, 20(%4)\n\t"
                    "lwz   %2, 24(%4)\n\t"
                    "lwz   %3, 28(%4)\n\t"
                    "stw   %0, 16(%5)\n\t"
                    "stw   %1, 20(%5)\n\t"
                    "stw   %2, 24(%5)\n\t"
                    "stw   %3, 28(%5)\n\t"
                    "dcbst 0, %5"
                    : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3)
                    : "b"(s), "b"(d)
                    : "memory");
                s   += 32u;
                d   += 32u;
                rem -= 32u;
            }
        }
        uint8_t *tail_line = d;
        uint32_t tail_copy = rem;
        if (__builtin_expect(rem != 0u, 0)) {
            memcpy(d, s, rem);
        }
        if (copy_sz < total_sz) {
            uint8_t *zp   = dst + copy_sz;
            uint32_t zrem = total_sz - copy_sz;
            if (tail_copy != 0u) {
                uint32_t head = 32u - tail_copy;
                if (head > zrem) head = zrem;
                memset(zp, 0, head);
                __asm__ volatile("dcbst 0, %0" : : "r"(tail_line) : "memory");
                zp   += head;
                zrem -= head;
            }
            while (zrem >= 32u) {
                __asm__ volatile(
                    "dcbz  0, %0\n\t"
                    "dcbst 0, %0"
                    : : "r"(zp) : "memory");
                zp   += 32u;
                zrem -= 32u;
            }
            if (__builtin_expect(zrem != 0u, 0)) {
                memset(zp, 0, zrem);
                __asm__ volatile("dcbst 0, %0" : : "r"(zp) : "memory");
            }
        } else if (tail_copy != 0u) {
            __asm__ volatile("dcbst 0, %0" : : "r"(tail_line) : "memory");
        }
        return;
    }
    if (copy_sz) memcpy(dst, src, copy_sz);
    if (copy_sz < total_sz) memset(dst + copy_sz, 0, total_sz - copy_sz);
    if (total_sz) {
        uintptr_t p   = (uintptr_t)dst & ~(uintptr_t)31u;
        uintptr_t end = ((uintptr_t)dst + (uintptr_t)total_sz + 31u) & ~(uintptr_t)31u;
        for (; p < end; p += 32u) {
            __asm__ volatile("dcbst 0, %0" : : "r"(p) : "memory");
        }
    }
}

static inline void ppc_dcbst_range(const void *ptr, size_t nbytes) {
    if (!nbytes) return;
    uintptr_t p   = (uintptr_t)ptr & ~(uintptr_t)31u;
    uintptr_t end = ((uintptr_t)ptr + (uintptr_t)nbytes + 31u) & ~(uintptr_t)31u;
    for (; p < end; p += 32u) {
        __asm__ volatile("dcbst 0, %0" : : "r"(p) : "memory");
    }
}
#endif

static inline void ubo_ring_mark_dirty_now(const uint8_t *dst, uint32_t sz, GX2InvalidateMode mode) {
    if (!s_st.ubo_ring || !dst || sz == 0u) return;
    const uint8_t *base = s_st.ubo_ring + (size_t)s_st.ubo_ring_half * s_st.ubo_ring_half_cap;
    if (dst < base || dst >= base + s_st.ubo_ring_half_cap) return;
    uint32_t off = (uint32_t)(dst - base);
    uint32_t end = off + sz;
    if (end > s_st.ubo_ring_half_cap) end = s_st.ubo_ring_half_cap;
    if (end > s_st.ubo_half_hwm[s_st.ubo_ring_half]) {
        s_st.ubo_half_hwm[s_st.ubo_ring_half] = end;
    }
    if (s_st.ubo_ring_dirty_start == 0xFFFFFFFFu) {
        s_st.ubo_ring_dirty_start = off;
        s_st.ubo_ring_dirty_end   = end;
    } else {
        if (off < s_st.ubo_ring_dirty_start) s_st.ubo_ring_dirty_start = off;
        if (end > s_st.ubo_ring_dirty_end)   s_st.ubo_ring_dirty_end   = end;
    }
    s_st.ubo_ring_dirty_modes |= (uint32_t)mode;
}

static inline void ubo_ring_mark_dirty(const uint8_t *dst, uint32_t sz, GX2InvalidateMode mode) {
    // Wave J P3.3b: Coalesced once per bind_stage_ubos_and_textures()/bind_stage_ubos_full() batch!
    if (mode == GX2_INVALIDATE_MODE_UNIFORM_BLOCK &&
        __builtin_expect(s_st.ubo_batch_defer_dirty, 0)) {
        return;
    }
    ubo_ring_mark_dirty_now(dst, sz, mode);
}

static inline void ubo_ring_flush_dirty(void) {
    if (s_st.ubo_ring_dirty_start == 0xFFFFFFFFu || !s_st.ubo_ring) return;
    uint32_t start = s_st.ubo_ring_dirty_start;
    uint32_t end   = s_st.ubo_ring_dirty_end;
    uint32_t modes = s_st.ubo_ring_dirty_modes;
    s_st.ubo_ring_dirty_start = 0xFFFFFFFFu;
    s_st.ubo_ring_dirty_end   = 0u;
    s_st.ubo_ring_dirty_modes = 0u;
    if (end > start && modes) {
        uint8_t *base = s_st.ubo_ring + (size_t)s_st.ubo_ring_half * s_st.ubo_ring_half_cap;
#if GX2_PROF && GX2_PROF_SUBDRAW
        uint64_t _tui0 = prof_now();
#endif
        if (g_gx2_is_real_wiiu) {
            // Real Wii U: ubo_ring is strictly append-only within a half and Latte KCache/VC
            // is invalidated ONCE at half-start (init/flip/wrap). Write back dirty Espresso
            // L1/L2 lines to DDR3 via DCStoreRange (~0.5-1.5 us, no L1/L2 eviction, zero
            // gx2.rpl overhead) immediately before GX2Draw*!
            DCStoreRange(base + start, end - start);
#ifdef __WIIU__
            wiiu_twin_note_dcstore(end - start);
            s_ring_dirty_sync = false;
#endif
        } else {
            // Cemu 2.6 (!g_gx2_is_real_wiiu): keep CPU | modes so Cemu tracks dirty UBO/VBO ranges.
            GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | modes), base + start, end - start);
        }
#if GX2_PROF
        s_prof.ubo_inval_calls++;
#if GX2_PROF_SUBDRAW
        s_prof.ubo_inval_ns += prof_now() - _tui0;
#endif
#endif
    }
}

static __attribute__((noinline)) void ubo_ring_flush_dirty_slow(void) {
    ubo_ring_flush_dirty();
}

static inline void ubo_ring_flush_dirty_fast(void) {
    if (__builtin_expect(s_st.ubo_ring_dirty_start == 0xFFFFFFFFu, 1)) return;
    ubo_ring_flush_dirty_slow();
}

static inline void zc_repopulate_live_ubo_pages(void) {
    if (!g_guest_arena || !g_guest_arena_size) return;
    const uintptr_t arena_lo = (uintptr_t)g_guest_arena;
    const uintptr_t arena_hi = arena_lo + (uintptr_t)g_guest_arena_size;
    for (int st = 0; st < 2; st++) {
        for (int sl = 0; sl < 16; sl++) {
            const void *ptr = s_st.last_ubo[st][sl].ptr;
            uint32_t    sz  = s_st.last_ubo[st][sl].size;
            if (ptr && sz && (uintptr_t)ptr >= arena_lo && (uintptr_t)ptr < arena_hi) {
                zc_pages_set(s_zc_ubo_pages, g_to_guest(ptr), sz);
            }
        }
    }
}

static __attribute__((noinline)) void invalidate_last_tex_ptr(const GX2Texture *tex) {
    if (!tex) return;
    for (int st = 0; st < 2; st++) {
        for (int u = 0; u < 16; u++) {
            if (s_st.last_tex[st][u] == tex ||
                (s_st.last_tex_slot[st][u].tb && &s_st.last_tex_slot[st][u].tb->tex == tex)) {
                s_st.last_tex[st][u]                 = NULL;
                s_st.last_tex_slot[st][u].handle     = 0ull;
                s_st.last_tex_slot[st][u].tb         = NULL;
                s_st.last_tex_slot[st][u].guest_slot = 0xFFu;
                s_st.last_tex_slot[st][u].fast_ok    = 0u;
#ifdef __WIIU__
                tex_fast_l1_clear_unit(st, (uint32_t)u);
#endif
                s_st.last_tex2d[st][u].src           = NULL;
                s_st.rt_bound_tex_mask[st]          &= ~(1u << u);
            }
        }
    }
}

static void static_tex2d_evict_slot(uint32_t idx) {
    StaticTex2dEntry *e = &s_static_tex2d_cache[idx];
    if (!e->used) return;
    invalidate_last_tex_ptr(&e->tex);
    // Keep fixed quantized MEM2 backing + precomputed GX2Texture regs intact for reuse
    // (freed only in gx2_replay_shutdown()) so Cemu never leaks fresh LatteTextureVk addresses!
    if (s_static_tex2d_count > 0u) s_static_tex2d_count--;
    e->used = false;
    e->src  = NULL;
    static_tex2d_ht_rebuild();
}

static void static_tex2d_evict_all(void) {
    if (s_static_tex2d_count > 0u) {
        for (uint32_t i = 0u; i < STATIC_TEX2D_CAP; i++) {
            StaticTex2dEntry *e = &s_static_tex2d_cache[i];
            if (e->used) {
                invalidate_last_tex_ptr(&e->tex);
                e->used = false;
                e->src  = NULL;
            }
        }
        s_static_tex2d_count = 0u;
    }
    memset(s_static_tex2d_ht, -1, sizeof s_static_tex2d_ht);
    memset(s_tex2d_cand, 0, sizeof s_tex2d_cand);
    s_static_tex2d_min_p = UINT32_MAX;
    s_static_tex2d_max_p = 0u;
}

// Cross-frame 2-way set-associative cache for resolved texture pool IDs (256 sets x 2 ways = 512 entries,
// ~18 KiB on PPC32 — fits Espresso 32 KiB L1d while killing direct-mapped conflict misses!)
// and direct-mapped sampler pool ID cache (128 entries).
#define TEX_ID_CACHE_SETS     512u
#define TEX_ID_CACHE_WAYS     2u
#define TEX_ID_CACHE_CAP      (TEX_ID_CACHE_SETS * TEX_ID_CACHE_WAYS)
#define SMP_RESOLVE_CACHE_CAP 256u

typedef struct TexIdCacheEntry {
    uint32_t           gen;
    uint32_t           pool_gen;
    const NvnDescPool *pool;
    uint32_t           tex_id;
    uint32_t           vgen;
    uint32_t           surf_gen;
    const GX2Texture  *gtex;
    Gx2TexBackend     *tb;
    bool               is_r32f;
    bool               is_3d;
} TexIdCacheEntry;

typedef struct SmpResolveCacheEntry {
    uint32_t           gen;
    uint32_t           pool_gen;
    const NvnDescPool *pool;
    uint32_t           smp_id;
    uint32_t           sgen;
    GX2Sampler        *gs;
    GX2Sampler        *gs_point;
    bool               is_linear;
} SmpResolveCacheEntry;

static TexIdCacheEntry      s_tex_id_cache[TEX_ID_CACHE_CAP];
static uint32_t             s_tex_id_cache_lru[TEX_ID_CACHE_SETS >> 5];
static uint32_t             s_tex_id_cache_gen = 1u;
static SmpResolveCacheEntry s_smp_resolve_cache[SMP_RESOLVE_CACHE_CAP];
static uint32_t             s_smp_cache_gen = 1u;
static bool                 s_last_smp_low_aniso = false;

static inline uint32_t tex_id_cache_set(uint32_t tex_id) {
    return (tex_id ^ (tex_id >> 9)) & (TEX_ID_CACHE_SETS - 1u);
}

static inline void tex_id_cache_mark_mru(uint32_t set, uint32_t way) {
    uint32_t bit = 1u << (set & 31u);
    uint32_t old = s_tex_id_cache_lru[set >> 5];
    uint32_t nw  = (way == 0u) ? (old & ~bit) : (old | bit);
    if (nw != old) s_tex_id_cache_lru[set >> 5] = nw;
}

static inline uint32_t tex_id_cache_lru_victim(uint32_t set) {
    return (((s_tex_id_cache_lru[set >> 5] >> (set & 31u)) & 1u) ^ 1u);
}

// Wave Q8 Cut 5: 4-entry inline fetch-shader MRU cache (~600B BSS) ahead of cross-TU gx2_fetch_shader_get_ex().
#define FETCH_MRU_CAP 4u
typedef struct FetchMruEntry {
    uint32_t              attribs[16];
    uint32_t              divisors[16];
    GX2FetchShader       *fs;
    const StreamSwapInfo *swap;
    uint32_t              used_streams;
    uint16_t              missing_mask;
    uint16_t              swap_mask;
    uint16_t              div_nz_mask;
    uint8_t               nattrib;
    uint8_t               valid;
} FetchMruEntry;
static FetchMruEntry s_fetch_mru[FETCH_MRU_CAP];

static inline void tex_id_cache_invalidate(void) {
    if (__builtin_expect(++s_tex_id_cache_gen == 0u, 0)) {
        memset(s_tex_id_cache,     0, sizeof s_tex_id_cache);
        memset(s_tex_id_cache_lru, 0, sizeof s_tex_id_cache_lru);
        s_tex_id_cache_gen = 1u;
    }
}

static inline void smp_resolve_cache_invalidate(void) {
    if (__builtin_expect(++s_smp_cache_gen == 0u, 0)) {
        memset(s_smp_resolve_cache, 0, sizeof s_smp_resolve_cache);
        s_smp_cache_gen = 1u;
    }
}

void gx2_replay_forget_tex(const GX2Texture *tex) {
    tex_id_cache_invalidate();
    pass_rt_cache_invalidate();
    simple_baked_dl_cache_invalidate();
    rt_clean_forget_tex(tex);
    invalidate_last_tex_ptr(tex);
    if (tex && tex->surface.image) {
        const void *img = tex->surface.image;
        bool scrub_bound = false;
        for (int i = 0; i < 8; i++) {
            if (s_st.last_hw_cb_valid[i] && s_st.last_hw_cb[i].surface.image == img) {
                s_st.last_hw_cb_valid[i] = false;
            }
            if (s_st.bound_cb[i] && s_st.bound_cb[i]->surface.image == img) {
                scrub_bound = true;
            }
        }
        if (s_st.last_hw_db_valid && s_st.last_hw_db.surface.image == img) {
            s_st.last_hw_db_valid = false;
        }
        if (s_st.bound_db && s_st.bound_db->surface.image == img) {
            scrub_bound = true;
        }
        if (scrub_bound) {
            if (g_gx2.in_render_pass || s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db) {
                gx2_replay_end_active_pass();
            }
            for (int i = 0; i < 8; i++) {
                if (s_st.bound_cb[i] && s_st.bound_cb[i]->surface.image == img) {
                    s_st.bound_cb[i]      = NULL;
                    s_st.bound_cb_sgen[i] = 0u;
                }
            }
            if (s_st.bound_db && s_st.bound_db->surface.image == img) {
                s_st.bound_db      = NULL;
                s_st.bound_db_sgen = 0u;
            }
            bool any = (s_st.bound_db != NULL);
            for (int i = 0; i < s_st.rt_count && !any; i++) {
                if (s_st.bound_cb[i]) any = true;
            }
            s_st.has_any_rt    = any;
            s_st.targets_dirty = true;
            sync_draw_slow_flags();
        }
    }
    dirty_all_res_masks();
}

void gx2_replay_forget_nvn_tex(const NvnTexture *tex) {
    if (!tex) return;
    pass_rt_cache_invalidate();
    simple_baked_dl_cache_invalidate();
    if (tex->backend) {
        rt_clean_invalidate_be((Gx2TexBackend *)tex->backend);
    }
    if (s_st.pending_rt_bind) {
        for (int i = 0; i < s_st.pending_rt_count && i < 8; i++) {
            if (s_st.pending_rt_rec.tex[i] == tex) {
                s_st.pending_rt_rec.tex[i]      = NULL;
                s_st.pending_rt_rec.has_view[i] = 0u;
                s_st.pending_clr_cb_mask       &= (uint8_t)~(1u << i);
            }
        }
        if (s_st.pending_rt_rec.depth == tex) {
            s_st.pending_rt_rec.depth     = NULL;
            s_st.pending_rt_rec.has_dview = 0u;
            s_st.pending_clr_db           = false;
            s_st.pending_clr_db_flags     = 0u;
        }
        sync_draw_slow_flags();
    }
    bool matched_rt = (s_st.rt_depth == tex);
    for (int i = 0; i < 8 && !matched_rt; i++) {
        if (s_st.rt_color[i] == tex) matched_rt = true;
    }
    if (!matched_rt) return;
    if (g_gx2.in_render_pass || s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db) {
        gx2_replay_end_active_pass();
    }
    for (int i = 0; i < 8; i++) {
        if (s_st.rt_color[i] == tex) {
            s_st.rt_color[i]      = NULL;
            s_st.bound_cb[i]      = NULL;
            s_st.bound_cb_sgen[i] = 0u;
            s_st.rt_has_cview[i]  = 0u;
        }
    }
    if (s_st.rt_depth == tex) {
        s_st.rt_depth      = NULL;
        s_st.bound_db      = NULL;
        s_st.bound_db_sgen = 0u;
        s_st.rt_has_dview  = 0u;
    }
    bool any = (s_st.bound_db != NULL);
    for (int i = 0; i < s_st.rt_count && !any; i++) {
        if (s_st.bound_cb[i]) any = true;
    }
    s_st.has_any_rt    = any;
    s_st.targets_dirty = true;
    sync_draw_slow_flags();
}

void gx2_replay_forget_tex_pool(const NvnDescPool *pool) {
    tex_id_cache_invalidate();
    if (pool && s_st.tex_pool == pool) {
        s_st.tex_pool = NULL;
    }
    memset(s_st.last_tex, 0, sizeof s_st.last_tex);
    memset(s_st.last_tex_slot, 0, sizeof s_st.last_tex_slot);
#ifdef __WIIU__
    tex_fast_l1_clear_all();
#endif
    memset(s_st.last_tex2d, 0, sizeof s_st.last_tex2d);
    s_st.rt_bound_tex_mask[0] = 0u;
    s_st.rt_bound_tex_mask[1] = 0u;
    dirty_all_res_masks();
}

void gx2_replay_forget_smp_pool(const NvnDescPool *pool) {
    smp_resolve_cache_invalidate();
    if (pool && s_st.smp_pool == pool) {
        s_st.smp_pool = NULL;
    }
    memset(s_st.last_smp, 0, sizeof s_st.last_smp);
    memset(s_st.last_tex_slot, 0, sizeof s_st.last_tex_slot);
#ifdef __WIIU__
    tex_fast_l1_clear_all();
#endif
    dirty_all_res_masks();
}

void backend_forget_nvn_tex(const NvnTexture *tex) {
    gx2_replay_forget_nvn_tex(tex);
}

void backend_forget_tex_pool(const NvnDescPool *pool) {
    gx2_replay_forget_tex_pool(pool);
}

void backend_forget_smp_pool(const NvnDescPool *pool) {
    gx2_replay_forget_smp_pool(pool);
}

void gx2_replay_forget_sampler(const GX2Sampler *smp) {
    smp_resolve_cache_invalidate();
    if (!smp) return;
    for (int st = 0; st < 2; st++) {
        for (int u = 0; u < 16; u++) {
            if (s_st.last_smp[st][u] == smp) {
                s_st.last_smp[st][u]              = NULL;
                s_st.last_tex_slot[st][u].handle  = 0ull;
                s_st.last_tex_slot[st][u].fast_ok = 0u;
#ifdef __WIIU__
                tex_fast_l1_clear_unit(st, (uint32_t)u);
#endif
            }
        }
    }
    dirty_all_res_masks();
}

void gx2_replay_forget_program(const NvnProgram *prog) {
    if (!prog) return;
    rscale_pass_cache_invalidate();
    simple_baked_dl_cache_invalidate();
    if (s_st.program == prog) {
        s_st.program      = NULL;
        s_st.bound_stages = 0u;
    }
    if (s_st.last_resolved_prog == prog) {
        s_st.last_resolved_prog = NULL;
        s_st.last_resolved_sp   = NULL;
    }
}

void gx2_replay_forget_shader_prog(const Gx2ShaderProg *sp) {
    if (!sp) return;
    rscale_pass_cache_invalidate();
    simple_baked_dl_cache_invalidate();
    if (s_st.last_bound_sp == sp) {
        s_st.last_bound_sp = NULL;
        s_st.dirty_flags  |= DIRTY_SHADER_BIND;
        dirty_all_res_masks();
    }
    if (s_st.last_resolved_sp == sp) {
        s_st.last_resolved_prog = NULL;
        s_st.last_resolved_sp   = NULL;
    }
    if (sp->vs && s_st.last_vs == sp->vs) { s_st.last_vs = NULL; s_st.dirty_flags |= DIRTY_SHADER_BIND; }
    if (sp->ps && s_st.last_ps == sp->ps) { s_st.last_ps = NULL; s_st.dirty_flags |= DIRTY_SHADER_BIND; }
}

void gx2_replay_mark_targets_dirty(void) {
    s_st.targets_dirty    = true;
    s_st.draw_slow_flags |= DRAW_SLOW_TARGETS_DIRTY;
}

// O(1) zero-scan surgical range invalidation for CMD_UPDATE_UNIFORM_BUFFER / CLEAR_BUFFER / COPY_BUFFER:
// stamps per-4KiB-page s_page_mut_gen[p], gates ++s_cur_mut_gen on s_ring_ubo_occ_4k[], gates
// settled_clean_attr_invalidate() on s_attr_occ_4k[] + active VBO/IBO overlap, and gates cold
// s_stage_tex2d_cache / s_gmem_ring_cache / s_static_tex2d_cache scans on s_aux_occ_4k[] + tight bounds!
static __attribute__((noinline)) void zc_guard_cpu_mutation(uint64_t ga, uint64_t size) {
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _tz0 = prof_now();
#endif
    bool need_drain = false;
    uint32_t p0, p1;
    if (__builtin_expect(coh_page_range(ga, size, &p0, &p1), 1)) {
        // 1. Check 4 KiB occupancy bitmaps BEFORE bumping s_cur_mut_gen or scanning cold caches!
        bool hit_ring_occ = false;
        bool hit_aux_occ  = false;
        bool hit_attr_occ = false;
        for (uint32_t p = p0; p <= p1; p++) {
            uint32_t w   = p >> 5;
            uint32_t bit = 1u << (p & 31u);
            if ((s_ring_ubo_occ_4k[w] & bit) != 0u) hit_ring_occ = true;
            if ((s_aux_occ_4k[w]      & bit) != 0u) hit_aux_occ  = true;
            if ((s_attr_occ_4k[w]     & bit) != 0u) hit_attr_occ = true;
            if (hit_ring_occ && hit_aux_occ && hit_attr_occ) break;
        }
        if (__builtin_expect(hit_attr_occ, 0)) {
            settled_clean_attr_invalidate();
            s_sub_had_attr_mut = true;
        }
        if (hit_ring_occ) {
            if (__builtin_expect(++s_cur_mut_gen == 0u, 0)) {
                memset(s_page_mut_gen, 0, sizeof s_page_mut_gen);
                ring_caches_invalidate();
                simple_baked_dl_cache_invalidate();
                static_tex2d_evict_all();
                static_ubo_invalidate_all(false);
                memset(s_st.last_ubo,   0, sizeof s_st.last_ubo);
                s_st.last_ubo_live_mask[0]   = 0u;
                s_st.last_ubo_live_mask[1]   = 0u;
                s_st.last_ubo_noncoh_mask[0] = 0u;
                s_st.last_ubo_noncoh_mask[1] = 0u;
                memset(s_st.last_tex2d, 0, sizeof s_st.last_tex2d);
                s_cur_mut_gen = 1u;
            }
        }
        uint16_t mut_gen = s_cur_mut_gen;
        uint32_t cur_f   = coh_cur_frame();
        uint32_t prev_f  = (cur_f > 1u) ? (cur_f - 1u) : 0x1FFFFFFFu;
        for (uint32_t p = p0; p <= p1; p++) {
            s_page_mut_gen[p] = mut_gen;
            if (!need_drain) {
                if ((s_zc_ubo_pages[p >> 5] & (1u << (p & 31u))) != 0u) {
                    need_drain = true;
                } else {
                    uint32_t ent = s_coh_zc_entry[p];
                    if (COH_ENT_STATE(ent) == 2u) {
                        uint32_t lf = COH_ENT_FRAME(ent);
                        if (lf == cur_f || lf == prev_f) {
                            need_drain = true;
                        }
                    }
                }
            }
            coh_zc_mark_banned_page(p);
        }

        // Always invalidate overlapping Persistent Static-UBO entries & candidates!
        static_ubo_invalidate_range(ga, size);

        uint64_t g_end = ga + size;

        // When !hit_ring_occ (s_cur_mut_gen not bumped), surgically invalidate any overlapping
        // non-ring-UBO caches only when their 4 KiB occupancy bitmap / page bounds actually overlap!
        if (!hit_ring_occ) {
            if (__builtin_expect(s_static_tex2d_count > 0u &&
                                 s_static_tex2d_min_p <= p1 && s_static_tex2d_max_p >= p0, 0)) {
                for (uint32_t i = 0u; i < STATIC_TEX2D_CAP; i++) {
                    StaticTex2dEntry *se = &s_static_tex2d_cache[i];
                    if (se->used && se->p0 != 0xFFFFFFFFu && se->p0 <= p1 && se->p1 >= p0) {
                        static_tex2d_evict_slot(i);
                    }
                }
            }
            if (__builtin_expect(hit_aux_occ, 0)) {
                for (uint32_t st = 0u; st < 2u; st++) {
                    if (s_stage_tex2d_min_p[st] <= p1 && s_stage_tex2d_max_p[st] >= p0) {
                        uint32_t want_gen = (st == 0u) ? s_vs_tex2d_pool.cache_gen : s_fs_tex2d_pool.cache_gen;
                        RingTex2dCacheEntry *tbl = s_stage_tex2d_cache[st];
                        for (uint32_t i = 0u; i < RING_TEX2D_CACHE_CAP; i++) {
                            RingTex2dCacheEntry *te = &tbl[i];
                            if (te->gen == want_gen && te->p0 != 0xFFFFFFFFu && te->p0 <= p1 && te->p1 >= p0) {
                                if (te->slot) invalidate_last_tex_ptr(&te->slot->tex);
                                te->gen = 0u;
                            }
                        }
                    }
                }
                if (s_gmem_ring_has_entries && s_gmem_ring_min_p <= p1 && s_gmem_ring_max_p >= p0) {
                    for (uint32_t gi = 0u; gi < GMEM_RING_CACHE_CAP; gi++) {
                        GmemRingCacheEntry *ge = &s_gmem_ring_cache[gi];
                        uint32_t want_gen = ge->is_tex ? s_gmem_tex2d_pool.cache_gen : s_ring_cache_gen;
                        if (ge->gen != want_gen) continue;
                        for (uint32_t k = 0u; k < ge->ssbo_cnt; k++) {
#ifdef __WIIU__
                            if (ge->ssbo_addr[k] < g_end && (ge->ssbo_addr[k] + (uint64_t)ge->ssbo_sz[k]) > ga)
#else
                            if (ge->ssbo_p0[k] != 0xFFFFFFFFu && ge->ssbo_p0[k] <= p1 && ge->ssbo_p1[k] >= p0)
#endif
                            {
                                if (ge->is_tex && ge->tex_slot) {
                                    invalidate_last_tex_ptr(&ge->tex_slot->tex);
                                }
                                ge->gen = 0u;
                                break;
                            }
                        }
                    }
                }
            }
        }

        bool need_full_res_dirty = false;

        // 2. Active UBO / tex2d dedup & surgical dirty_ubo_mask (runs ~28x/frame -> tiny scan!)
        {
            uintptr_t lo = (uintptr_t)g_cptr(ga);
            uintptr_t hi = lo + (uintptr_t)size;
            for (int st = 0; st < 2; st++) {
                for (int sl = 0; sl < 16; sl++) {
                    if (s_st.last_ubo[st][sl].guest_src) {
                        uintptr_t elo = (uintptr_t)s_st.last_ubo[st][sl].guest_src;
                        uintptr_t ehi = elo + (uintptr_t)s_st.last_ubo[st][sl].size;
                        if (elo < hi && ehi > lo) {
                            s_st.last_ubo[st][sl].ptr       = NULL;
                            s_st.last_ubo[st][sl].guest_src = NULL;
                            s_st.last_ubo[st][sl].guest_sz  = 0u;
                            s_st.last_ubo_live_mask[st]    &= (uint16_t)~(1u << sl);
                            s_st.last_ubo_noncoh_mask[st]  &= (uint16_t)~(1u << sl);
                        }
                    }
                    if (s_st.last_tex2d[st][sl].src) {
                        uintptr_t elo = (uintptr_t)s_st.last_tex2d[st][sl].src;
                        uint64_t  tsz = s_st.last_tex2d[st][sl].size;
                        if (tsz > 65536ull) tsz = 65536ull;
                        uintptr_t ehi = elo + (uintptr_t)tsz;
                        if (elo < hi && ehi > lo) {
                            s_st.last_tex2d[st][sl].src = NULL;
                            s_st.last_tex[st][sl]       = NULL;
                            need_full_res_dirty         = true;
                        }
                    }
                }
                uint32_t dirty_u = 0u;
                for (uint32_t u = 0u; u < SHADER_PAK_MAX_CBUFS; u++) {
                    NvnBufRange br = s_st.ubos[st][u];
                    if (br.address && br.size) {
                        uint64_t usz = (br.size > 65536ull) ? 65536ull : br.size;
                        if (br.address < g_end && br.address + usz > ga) {
                            dirty_u |= (1u << u);
                        }
                    }
                }
                if (dirty_u) s_st.dirty_ubo_mask[st] |= dirty_u;
            }
        }

        // 3. Active SSBOs (zero iterations when ssbo_bound_mask[st] == 0)
        if ((s_st.ssbo_bound_mask[0] | s_st.ssbo_bound_mask[1]) != 0u) {
            for (int st = 0; st < 2; st++) {
                uint32_t sm = s_st.ssbo_bound_mask[st];
                while (sm) {
                    int sb = __builtin_ctz(sm);
                    sm &= sm - 1u;
                    NvnBufRange br = s_st.ssbos[st][sb];
                    if (br.address && br.size && br.address < g_end && br.address + br.size > ga) {
                        need_full_res_dirty = true;
                        s_st.ssbo_dirty     = true;
                        if (hit_aux_occ && s_gmem_ring_has_entries &&
                            s_gmem_ring_min_p <= p1 && s_gmem_ring_max_p >= p0) {
                            for (uint32_t gi = 0; gi < GMEM_RING_CACHE_CAP; gi++) {
                                GmemRingCacheEntry *ge = &s_gmem_ring_cache[gi];
                                uint32_t want_gen = ge->is_tex ? s_gmem_tex2d_pool.cache_gen : s_ring_cache_gen;
                                if (ge->gen != want_gen) continue;
                                for (uint32_t k = 0u; k < ge->ssbo_cnt; k++) {
#ifdef __WIIU__
                                    if (ge->ssbo_addr[k] < g_end && (ge->ssbo_addr[k] + (uint64_t)ge->ssbo_sz[k]) > ga)
#else
                                    if (ge->ssbo_p0[k] != 0xFFFFFFFFu && ge->ssbo_p0[k] <= p1 && ge->ssbo_p1[k] >= p0)
#endif
                                    {
                                        if (ge->is_tex && ge->tex_slot) {
                                            invalidate_last_tex_ptr(&ge->tex_slot->tex);
                                        }
                                        ge->gen = 0u;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (need_full_res_dirty) dirty_all_res_masks();

        // 4. Active VBOs (runs ~28x/frame -> tiny 16-slot scan!)
        bool hit_active_attr = false;
        for (int s = 0; s < 16; s++) {
            if ((s_st.last_vbo[s].guest_addr &&
                 s_st.last_vbo[s].guest_addr < g_end &&
                 s_st.last_vbo[s].guest_addr + s_st.last_vbo[s].guest_size > ga) ||
                (s_st.vbos[s].address && s_st.vbos[s].size &&
                 s_st.vbos[s].address < g_end &&
                 s_st.vbos[s].address + s_st.vbos[s].size > ga)) {
                s_st.last_vbo[s].ptr        = NULL;
                s_st.last_vbo[s].guest_addr = 0ull;
                s_st.last_vbo_live_mask    &= (uint16_t)~(1u << s);
                s_st.last_vbo_noncoh_mask  &= (uint16_t)~(1u << s);
                s_st.dirty_vbo_mask        |= (1u << s);
                hit_active_attr             = true;
            }
        }

        // 5. Last bound IBO
        if (s_st.last_ibo_addr &&
            s_st.last_ibo_addr < g_end &&
            s_st.last_ibo_addr + s_st.last_ibo_bytes > ga) {
            s_st.last_ibo_addr = 0ull;
            hit_active_attr    = true;
        }
        if (__builtin_expect(hit_active_attr, 0)) {
            settled_clean_attr_invalidate();
            s_sub_had_attr_mut = true;
        }

        // 6. Real-Wii-U coherent VBO/IBO ubo_ring snapshot dedup cache (surgical overlap clear)
        if (__builtin_expect(s_coh_snap_has_entries &&
                             ga < s_coh_snap_max_end &&
                             g_end > s_coh_snap_min_addr, 0)) {
            uint32_t cur_gen = s_coh_snap_gen;
            for (uint32_t wi = 0u; wi < 2u; wi++) {
                uint32_t m = s_coh_snap_set_mask[wi];
                while (m) {
                    uint32_t bit = (uint32_t)__builtin_ctz(m);
                    m &= m - 1u;
                    uint32_t cbase = ((wi << 5) | bit) * COH_SNAP_WAYS;
                    bool any_live = false;
                    for (uint32_t cw = 0u; cw < COH_SNAP_WAYS; cw++) {
                        CohSnapEntry *ce = &s_coh_snap_cache[cbase + cw];
                        if (ce->snap_gen != cur_gen) continue;
                        if (ce->guest_addr < g_end &&
                            (ce->guest_addr + (uint64_t)ce->size) > ga) {
                            ce->snap_gen = 0u;
                        } else {
                            any_live = true;
                        }
                    }
                    if (!any_live) {
                        s_coh_snap_set_mask[wi] &= ~(1u << bit);
                    }
                }
            }
            if ((s_coh_snap_set_mask[0] | s_coh_snap_set_mask[1]) == 0u) {
                s_coh_snap_has_entries = false;
            }
        }
    } else {
        settled_clean_attr_invalidate();
        s_sub_had_attr_mut = true;
        ring_caches_invalidate();
        static_ubo_invalidate_all(false);
        memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
        s_st.last_ubo_live_mask[0]   = 0u;
        s_st.last_ubo_live_mask[1]   = 0u;
        s_st.last_ubo_noncoh_mask[0] = 0u;
        s_st.last_ubo_noncoh_mask[1] = 0u;
        memset(s_st.last_vbo, 0, sizeof s_st.last_vbo);
        s_st.last_vbo_live_mask      = 0u;
        s_st.last_vbo_noncoh_mask    = 0u;
        memset(s_st.last_tex, 0, sizeof s_st.last_tex);
        memset(s_st.last_smp, 0, sizeof s_st.last_smp);
        memset(s_st.last_tex_slot, 0, sizeof s_st.last_tex_slot);
#ifdef __WIIU__
        tex_fast_l1_clear_all();
#endif
        s_st.rt_bound_tex_mask[0] = 0u;
        s_st.rt_bound_tex_mask[1] = 0u;
        memset(s_st.last_tex2d, 0, sizeof s_st.last_tex2d);
        s_st.dirty_vbo_mask = 0xFFFFu;
        s_st.last_ibo_addr  = 0ull;
    }
    if (need_drain) {
        gx2_replay_flush_staged_cpu_to_gpu();
        gx2_drain_completed();
        memset(s_nc_ubo_cache, 0, sizeof s_nc_ubo_cache);
        memset(s_zc_ubo_pages, 0, sizeof s_zc_ubo_pages);
        zc_repopulate_live_ubo_pages();
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    s_prof.zc_guard_ns += prof_now() - _tz0;
#endif
}

void gx2_replay_invalidate_state_cache(void) {
    simple_baked_dl_cache_invalidate();
    s_st.dirty_flags              = DIRTY_FF_ALL | DIRTY_FETCH | DIRTY_VP_SCISSOR | DIRTY_SHADER_BIND | DIRTY_PRIM_RESTART;
    s_st.dirty_blend_mask         = 0xFFu;
    s_st.last_hw_cmask_valid      = false;
    s_st.last_hw_color_ctrl_valid = false;
    s_st.last_hw_bcolor_valid     = false;
    s_st.last_hw_atest_valid      = false;
    s_st.last_hw_ds_only_valid    = false;
    s_st.last_hw_poly_valid       = false;
    s_st.last_hw_po_valid         = false;
    s_st.last_hw_a2c_valid        = false;
    s_st.last_hw_line_width_valid = false;
    s_st.last_hw_point_size_valid = false;
    memset(s_st.last_hw_cb_valid, 0, sizeof s_st.last_hw_cb_valid);
    s_st.last_hw_db_valid         = false;
    s_st.last_fs                  = NULL;
    s_st.last_resolved_fs         = NULL;
    s_st.last_missing_attrib_mask = 0xFFFFu;
    s_st.last_vs                  = NULL;
    s_st.last_ps                  = NULL;
    s_st.clear_vbo15_bound        = false;
    s_st.last_clear_bound_ubo     = NULL;
    clear_pipeline_leave();
    // Preserve static tier-0 SQ GPR mode when hardware context was NOT clobbered,
    // avoiding redundant GX2SetShaderModeEx() SQ pipeline drains after non-clobbering cache invalidations.
    if (g_gx2.ctx_dirty || s_st.last_gpr_tier != 0) {
        s_st.last_gpr_tier   = -1;
    }
    s_st.vp_cached           = false;
    s_st.scissor_cached      = false;
    s_st.prim_restart_cached = false;
    s_st.line_width_cached   = false;
    s_st.point_size_cached   = false;
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    s_st.last_ubo_live_mask[0]   = 0u;
    s_st.last_ubo_live_mask[1]   = 0u;
    s_st.last_ubo_noncoh_mask[0] = 0u;
    s_st.last_ubo_noncoh_mask[1] = 0u;
    memset(s_st.last_vbo, 0, sizeof s_st.last_vbo);
    s_st.last_vbo_live_mask      = 0u;
    s_st.last_vbo_noncoh_mask    = 0u;
    s_st.last_ibo_ptr            = NULL;
    s_st.last_ibo_addr           = 0ull;
    s_st.last_ibo_bytes          = 0ull;
    s_st.last_ibo_sub            = 0u;
    s_st.last_ibo_ring_gen       = 0u;
    s_st.last_ibo_coh            = false;
    memset(s_st.last_tex, 0, sizeof s_st.last_tex);
    memset(s_st.last_smp, 0, sizeof s_st.last_smp);
    memset(s_st.last_tex_slot, 0, sizeof s_st.last_tex_slot);
#ifdef __WIIU__
    tex_fast_l1_clear_all();
    memset(s_ubo_slot_prev, 0, sizeof s_ubo_slot_prev);
#endif
    s_st.rt_bound_tex_mask[0] = 0u;
    s_st.rt_bound_tex_mask[1] = 0u;
    memset(s_st.last_tex2d, 0, sizeof s_st.last_tex2d);
    s_st.last_resolved_prog     = NULL;
    s_st.last_resolved_sp       = NULL;
    s_st.last_rscale_had_drs    = true;
    s_st.last_vs_rscale_had_drs = true;
    s_st.dirty_vbo_mask = 0xFFFFu;
    reset_pass_clear_tracking();
    dirty_all_res_masks();
    sync_draw_slow_flags();
}

void gx2_replay_forget_mem_range(uint64_t ga, uint64_t size) {
    if (!size) return;
    settled_clean_attr_invalidate();
    s_sub_had_attr_mut = true;
    static_ubo_invalidate_range(ga, size);
    zc_guard_cpu_mutation(ga, size);
}

void gx2_replay_invalidate_all(void) {
    static_ubo_invalidate_all(false);
    ring_caches_invalidate();
    static_tex2d_evict_all();
    gx2_replay_invalidate_state_cache();
}

// Full post-GX2CopySurface invalidation: GX2CopySurface detaches GX2ContextState and resets
// shader mode to UNIFORM_REGISTER on real Wii U Latte silicon, and GX2SetShaderModeEx() inside
// gx2_restore_context_state() resets SQ/FF state. Invalidate all shadow caches (FF, UBO, VBO,
// TEX, SMP, last_bound_sp) so subsequent draws (including clr==0 movie frames) cleanly re-emit
// all Latte state. Zero cost on steady-state 3D Island (up == 0).
void gx2_replay_after_copy_surface(const void *dst_img) {
    if (dst_img) {
        rt_clean_invalidate_img(dst_img);
    } else {
        rt_clean_invalidate_all();
    }
    g_gx2.ctx_dirty    = true;
    s_st.targets_dirty = true;
    gx2_replay_invalidate_state_cache();
    refresh_tex_mut_gen();
}

// Full post-direct-HW-scanout invalidation for gx2_present() when GX2CopyColorBufferToScanBuffer
// scans out directly without running CAS: matches the CAS present path so real Wii U Latte SQ/FF
// state cannot desync on the next frame (e.g. clr==0 cOpeningMovie frames). Runs at most 1x/frame.
void gx2_replay_after_direct_scanout(void) {
    g_gx2.ctx_dirty    = true;
    s_st.targets_dirty = true;
    gx2_replay_invalidate_state_cache();
}

// Immutable guest UBO snapshot default ON (eliminates coherent/non-coherent zero-copy
// races between Core 1 writes and asynchronous Latte / Cemu GPU reads, e.g. Airport light
// flicker and Broadcast/Outdoor far-background DOF black-tree flicker, at 0 extra MEM2).
// An optional /vol/external01/acnh_gfx_snapshot.txt ('0' or '1') overrides for A/B tests.
static bool s_force_guest_ubo_snapshot = true;
static bool s_force_guest_ubo_snapshot_cfg = true;
static bool s_safe_mode_snapshot_active = false;
static bool s_coalesce_staged_dcstore = true;
static bool s_force_draw_serial;
static bool s_gfx_snapshot_config_read;
static void read_gfx_snapshot_config(void) {
    if (s_gfx_snapshot_config_read) return;
    s_gfx_snapshot_config_read = true;
    FILE *serial = fopen("/vol/external01/acnh_gfx_draw_serial.txt", "rb");
    if (serial) { s_force_draw_serial = fgetc(serial) == '1'; fclose(serial); }
    LOG("[gx2/diag] serial_gpu_draw=%u\n", (unsigned)s_force_draw_serial);
    FILE *f = fopen("/vol/external01/acnh_gfx_snapshot.txt", "rb");
    if (f) {
        s_force_guest_ubo_snapshot = (fgetc(f) == '1');
        fclose(f);
    }
    s_force_guest_ubo_snapshot_cfg = s_force_guest_ubo_snapshot;
    FILE *cf = fopen("/vol/external01/acnh_gfx_coalesce_dcstore.txt", "rb");
    if (cf) {
        s_coalesce_staged_dcstore = (fgetc(cf) != '0');
        fclose(cf);
    }
    LOG("[gx2/diag] guest_ubo_snapshot=%u coalesce_dcstore=%u (SD overrides)\n",
        (unsigned)s_force_guest_ubo_snapshot, (unsigned)s_coalesce_staged_dcstore);
}

static __attribute__((noinline)) void diag_wait_after_draw_slow(void) {
    gx2_replay_flush_staged_cpu_to_gpu();
    GX2Flush();
    gx2_drain_completed();
    OSTime ts = GX2GetLastSubmittedTimeStamp();
    if (GX2GetRetiredTimeStamp() < ts) {
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
        (void)gx2_wait_timestamp_bounded((uint64_t)ts, GX2_WAIT_TS_DEFAULT_NS,
                                         GX2_WAIT_SITE_DIAG_DRAW);
#else
        GX2WaitTimeStamp(ts);
#endif
    }
}

static inline void diag_wait_after_draw(void) {
    if (__builtin_expect(s_force_draw_serial, 0)) {
        diag_wait_after_draw_slow();
    }
}

static inline void sync_draw_slow_flags(void) {
    uint32_t f = 0u;
    if (s_st.pass_throttled)                                            f |= DRAW_SLOW_THROTTLED;
    if (s_st.pending_rt_bind)                                           f |= DRAW_SLOW_PENDING_RT;
    if (!s_st.has_any_rt)                                               f |= DRAW_SLOW_NO_RT;
    if (__builtin_expect(s_upd_dirty_pending, 0))                       f |= DRAW_SLOW_UPD_UBO;
    if (s_st.pass_need_init_clear)                                      f |= DRAW_SLOW_NEED_INIT_CLEAR;
    if (s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db)          f |= DRAW_SLOW_PENDING_CLR;
    if (!g_gx2.in_render_pass || s_st.targets_dirty || g_gx2.ctx_dirty) f |= DRAW_SLOW_TARGETS_DIRTY;
    if (!s_st.pass_has_draw)                                            f |= DRAW_SLOW_NEED_FIRST_DRAW;
    if (!s_st.pass_rt_dirty_done)                                       f |= DRAW_SLOW_RT_DIRTY_TODO;
    if (__builtin_expect(g_acnh_render_trace_active != 0u, 0))          f |= DRAW_SLOW_RENDER_TRACE;
    if (__builtin_expect(s_force_draw_serial, 0))                       f |= DRAW_SLOW_DIAG_SERIAL;
    s_st.draw_slow_flags = f;
}

static bool tex2d_pool_init_tier(Tex2dPool *pool, uint32_t tier_idx) {
    Tex2dPoolTier *t = &pool->tiers[tier_idx];
    if (t->allocated) return true;
    if (t->cap_per_half == 0u) return false;

    GX2Surface surf;
    memset(&surf, 0, sizeof surf);
    surf.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
    surf.width     = 256u;
    surf.height    = t->tex_h;
    surf.depth     = 1u;
    surf.mipLevels = 1u;
    surf.format    = GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32;
    surf.aa        = GX2_AA_MODE1X;
    surf.use       = GX2_SURFACE_USE_TEXTURE;
    surf.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
    GX2CalcSurfaceSizeAndAlignment(&surf);

    uint32_t img_sz  = surf.imageSize;
    uint32_t align   = surf.alignment ? surf.alignment : 256u;
    if (align < 256u) align = 256u;
    uint32_t stride  = (img_sz + align - 1u) & ~(align - 1u);
    uint32_t dst_row = (surf.pitch >= 256u ? surf.pitch : 256u) << 4;
    uint32_t used_sz = t->tex_h * dst_row;
    if (used_sz > img_sz) used_sz = img_sz;
    t->stride = stride;

    uint32_t half_bytes = stride * t->cap_per_half;
    for (uint32_t h = 0u; h < 2u; h++) {
        uint8_t *mem = NULL;
#if defined(__WIIU__) || defined(ACNH_TEX2D_LAZY_USE_MOVIE_ALLOC)
        if (t->lazy) {
            // Mid-draw lazy tier init (e.g. TEX2D_TIER_XS_EXT inside bind_stage_ubos_full)
            // MUST NEVER fall back to wiiu_mem2_alloc (which triggers emergency reclaim ->
            // gx2_shader_trim_to(0) -> UAF/DSI on active sp). wiiu_mem2_movie_alloc is
            // strictly non-reclaiming (movie_slab -> default heap only); on NULL, cleanly
            // return false so the caller wraps instead.
            mem = (uint8_t *)wiiu_mem2_movie_alloc(half_bytes, align);
        } else {
            mem = (uint8_t *)wiiu_mem2_alloc(half_bytes, align);
        }
#else
        mem = (uint8_t *)wiiu_mem2_alloc(half_bytes, align);
#endif
        if (!mem) {
            if (h == 1u) {
                wiiu_mem2_free(t->half_mem[0]);
                t->half_mem[0] = NULL;
                if (t->half_slots[0] && t->cap_per_half > 0u) {
                    memset(t->half_slots[0], 0, sizeof(Tex2dPoolSlot) * t->cap_per_half);
                }
            }
            return false;
        }
        memset(mem, 0, half_bytes);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, mem, half_bytes);
        t->half_mem[h] = mem;
        if (!t->lazy) {
            uintptr_t mlo = (uintptr_t)mem;
            uintptr_t mhi = mlo + (uintptr_t)half_bytes;
            if (mlo < s_tex2d_eager_mem_lo) s_tex2d_eager_mem_lo = mlo;
            if (mhi > s_tex2d_eager_mem_hi) s_tex2d_eager_mem_hi = mhi;
        }
        for (uint32_t i = 0u; i < t->cap_per_half; i++) {
            Tex2dPoolSlot *slot = &t->half_slots[h][i];
            memset(slot, 0, sizeof *slot);
            slot->buf                = mem + (size_t)i * stride;
            slot->img_sz             = img_sz;
            slot->dst_row            = dst_row;
            slot->data_rows          = t->data_rows;
            slot->tex_h              = t->tex_h;
            slot->tex_bytes          = used_sz;
            slot->tex.surface        = surf;
            slot->tex.surface.image  = slot->buf;
            slot->tex.viewFirstMip   = 0u;
            slot->tex.viewNumMips    = 1u;
            slot->tex.viewFirstSlice = 0u;
            slot->tex.viewNumSlices  = 1u;
            slot->tex.compMap        = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A);
            gx2_init_texture_regs_tex2d(&slot->tex);
        }
        t->cursor[h]   = 0u;
        t->half_hwm[h] = 0u;
    }
    t->frame_allocs    = 0u;
    t->dirty_start     = 0xFFFFFFFFu;
    t->dirty_end       = 0u;
    t->last_used_frame = g_gx2.frame_count;
    t->last_used_ts    = (OSTime)0;
    t->allocated       = true;
    return true;
}

static void tex2d_pool_setup(Tex2dPool *pool, const char *name,
                             Tex2dPoolSlot *slot_storage, uint32_t total_slots,
                             const uint32_t caps[TEX2D_TIER_COUNT],
                             const bool lazy[TEX2D_TIER_COUNT]) {
    memset(pool, 0, sizeof *pool);
    memset(slot_storage, 0, sizeof(Tex2dPoolSlot) * total_slots);
    pool->name            = name;
    pool->cur_half        = 0u;
    pool->pool_bit        = (pool == &s_cb0_tex2d_pool) ? (1u << 0)
                          : (pool == &s_fs_tex2d_pool)  ? (1u << 1)
                          : (pool == &s_vs_tex2d_pool)  ? (1u << 2)
                                                        : (1u << 3);
    pool->dirty_tier_mask = 0u;
    pool->cache_gen       = 1u;
    pool->all_slots       = slot_storage;
    pool->all_slots_cnt   = total_slots;

    uint32_t off = 0u;
    for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
        Tex2dPoolTier *t = &pool->tiers[ti];
        t->data_rows    = s_tex2d_tier_data_rows[ti];
        t->tex_h        = g_gx2_is_real_wiiu ? t->data_rows : (t->data_rows + 1u);
        t->cap_per_half = caps[ti];
        t->lazy         = lazy[ti];
        t->dirty_start  = 0xFFFFFFFFu;
        t->dirty_end    = 0u;
        if (caps[ti] > 0u) {
            t->half_slots[0] = &slot_storage[off];
            off += caps[ti];
            t->half_slots[1] = &slot_storage[off];
            off += caps[ti];
            if (!t->lazy) {
                tex2d_pool_init_tier(pool, ti);
            }
        }
    }
}

static void tex2d_pools_init(void) {
    static const uint32_t cb0_caps[TEX2D_TIER_COUNT]  = { CB0_POOL_XS_CAP, 0u, 0u, 0u, 0u, 0u };
    static const bool     cb0_lazy[TEX2D_TIER_COUNT]  = { true, false, false, false, false, false };
    static const uint32_t fs_caps[TEX2D_TIER_COUNT]   = { FS_POOL_XS_EAGER_CAP, FS_POOL_S_CAP, FS_POOL_M_CAP, 0u, 0u, FS_POOL_XS_LAZY_CAP };
    static const bool     fs_lazy[TEX2D_TIER_COUNT]   = { false, true, false, false, false, false };
    static const uint32_t vs_caps[TEX2D_TIER_COUNT]   = { VS_POOL_XS_EAGER_CAP, VS_POOL_S_CAP, VS_POOL_M_CAP, 0u, 0u, VS_POOL_XS_LAZY_CAP };
    static const bool     vs_lazy[TEX2D_TIER_COUNT]   = { false, true, true, false, false, true };
    static const uint32_t gmem_caps[TEX2D_TIER_COUNT] = { GMEM_POOL_XS_EAGER_CAP, GMEM_POOL_S_CAP, GMEM_POOL_M_CAP, GMEM_POOL_L_CAP, GMEM_POOL_XL_CAP, GMEM_POOL_XS_LAZY_CAP };
    static const bool     gmem_lazy[TEX2D_TIER_COUNT] = { false, false, false, true, true, false };

    s_tex2d_pool_gen        = 1u;
    s_tex2d_dirty_pool_mask = 0u;
    s_tex2d_wrap_count      = 0u;
    s_tex2d_eager_mem_lo    = UINTPTR_MAX;
    s_tex2d_eager_mem_hi    = 0u;
    memset(s_tex2d_wrap_by_tier, 0, sizeof s_tex2d_wrap_by_tier);
    tex2d_pool_setup(&s_cb0_tex2d_pool,  "cb0",  s_cb0_tex2d_slots,  CB0_POOL_TOTAL_SLOTS,  cb0_caps,  cb0_lazy);
    tex2d_pool_setup(&s_fs_tex2d_pool,   "fs",   s_fs_tex2d_slots,   FS_POOL_TOTAL_SLOTS,   fs_caps,   fs_lazy);
    tex2d_pool_setup(&s_vs_tex2d_pool,   "vs",   s_vs_tex2d_slots,   VS_POOL_TOTAL_SLOTS,   vs_caps,   vs_lazy);
    tex2d_pool_setup(&s_gmem_tex2d_pool, "gmem", s_gmem_tex2d_slots, GMEM_POOL_TOTAL_SLOTS, gmem_caps, gmem_lazy);
}

static void tex2d_pools_shutdown(void) {
    Tex2dPool *pools[4] = {
        &s_cb0_tex2d_pool, &s_fs_tex2d_pool, &s_vs_tex2d_pool, &s_gmem_tex2d_pool
    };
    for (uint32_t pi = 0u; pi < 4u; pi++) {
        Tex2dPool *p = pools[pi];
        for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
            wiiu_mem2_free(p->tiers[ti].half_mem[0]);
            wiiu_mem2_free(p->tiers[ti].half_mem[1]);
        }
        memset(p, 0, sizeof *p);
    }
    s_tex2d_dirty_pool_mask = 0u;
    s_tex2d_eager_mem_lo    = UINTPTR_MAX;
    s_tex2d_eager_mem_hi    = 0u;
}

static inline void tex2d_pool_mark_dirty(Tex2dPool *pool, uint32_t tier_idx, const Tex2dPoolSlot *slot) {
    if (!pool || !slot || tier_idx >= TEX2D_TIER_COUNT) return;
    Tex2dPoolTier *t = &pool->tiers[tier_idx];
    uint8_t *base = t->half_mem[pool->cur_half];
    uintptr_t p = (uintptr_t)slot->buf;
    uintptr_t b = (uintptr_t)base;
    size_t span = (size_t)t->stride * (size_t)t->cap_per_half;
    if (__builtin_expect(!base || p < b || (p - b) >= span, 0)) {
        if (tier_idx == TEX2D_TIER_XS) {
            Tex2dPoolTier *ext = &pool->tiers[TEX2D_TIER_XS_EXT];
            uint8_t *ebase = ext->allocated ? ext->half_mem[pool->cur_half] : NULL;
            uintptr_t eb = (uintptr_t)ebase;
            size_t espan = (size_t)ext->stride * (size_t)ext->cap_per_half;
            if (!ebase || p < eb || (p - eb) >= espan) return;
            tier_idx = TEX2D_TIER_XS_EXT;
            t        = ext;
            b        = eb;
        } else {
            return;
        }
    }
    uint32_t off = (uint32_t)(p - b);
    uint32_t end = off + slot->tex_bytes;
    if (t->dirty_start == 0xFFFFFFFFu) {
        t->dirty_start = off;
        t->dirty_end   = end;
    } else {
        if (off < t->dirty_start) t->dirty_start = off;
        if (end > t->dirty_end)   t->dirty_end   = end;
    }
    pool->dirty_tier_mask   |= (1u << tier_idx);
    s_tex2d_dirty_pool_mask |= pool->pool_bit;
}

static __attribute__((noinline)) void tex2d_pool_flush_dirty(Tex2dPool *pool) {
    uint32_t mask = pool->dirty_tier_mask;
    if (!mask) return;
    pool->dirty_tier_mask    = 0u;
    s_tex2d_dirty_pool_mask &= ~pool->pool_bit;
    uint32_t h = pool->cur_half;
    if (g_gx2_is_real_wiiu) {
        while (mask) {
            uint32_t ti = (uint32_t)__builtin_ctz(mask);
            mask &= mask - 1u;
            Tex2dPoolTier *t = &pool->tiers[ti];
            uint32_t start = t->dirty_start;
            uint32_t end   = t->dirty_end;
            t->dirty_start = 0xFFFFFFFFu;
            t->dirty_end   = 0u;
            if (start != 0xFFFFFFFFu && end > start && t->half_mem[h]) {
                // Real Wii U: tex2d_pool is strictly append-only within a half and Latte TC
                // is invalidated ONCE at half-start (init/wrap/end-frame). Write back dirty
                // Espresso L1/L2 lines to DDR3 via DCStoreRange (~0.5-1.5 us, no L1/L2 eviction,
                // zero gx2.rpl overhead) immediately before GX2Draw*!
                DCStoreRange(t->half_mem[h] + start, end - start);
#ifdef __WIIU__
                wiiu_twin_note_dcstore(end - start);
                s_ring_dirty_sync = false;
#endif
#if defined(GX2_PROF) && GX2_PROF
                s_prof.ubo_inval_calls++;
#endif
            }
        }
        return;
    }
    uintptr_t slo[TEX2D_TIER_COUNT];
    uintptr_t shi[TEX2D_TIER_COUNT];
    uint32_t  cnt = 0u;
    while (mask) {
        uint32_t ti = (uint32_t)__builtin_ctz(mask);
        mask &= mask - 1u;
        Tex2dPoolTier *t = &pool->tiers[ti];
        uint32_t start = t->dirty_start;
        uint32_t end   = t->dirty_end;
        t->dirty_start = 0xFFFFFFFFu;
        t->dirty_end   = 0u;
        if (start != 0xFFFFFFFFu && end > start && t->half_mem[h]) {
            slo[cnt] = (uintptr_t)(t->half_mem[h] + start);
            shi[cnt] = (uintptr_t)(t->half_mem[h] + end);
            cnt++;
        }
    }
    tex2d_emit_coalesced_inval(slo, shi, cnt, GX2_INVALIDATE_MODE_CPU_TEXTURE,
                               512u << 10, 2u << 20);
}

static __attribute__((noinline)) void tex2d_pools_flush_dirty_slow(void) {
    uint32_t pm = s_tex2d_dirty_pool_mask;
    if (!pm) return;
    if (!g_gx2_is_real_wiiu && (pm & (pm - 1u)) != 0u) {
        // Wave Q10 G4: Coalesce dirty tier invalidations across all dirty tex2d pools on Cemu
        // (strictly bounded to boot-time eager tex2d pools so unrelated game textures are untouched).
        Tex2dPool *pools[4] = {
            &s_cb0_tex2d_pool, &s_fs_tex2d_pool, &s_vs_tex2d_pool, &s_gmem_tex2d_pool
        };
        uintptr_t slo[4u * TEX2D_TIER_COUNT];
        uintptr_t shi[4u * TEX2D_TIER_COUNT];
        uint32_t  cnt = 0u;
        s_tex2d_dirty_pool_mask = 0u;
        for (uint32_t pi = 0u; pi < 4u; pi++) {
            if ((pm & (1u << pi)) == 0u) continue;
            Tex2dPool *pool = pools[pi];
            uint32_t mask = pool->dirty_tier_mask;
            pool->dirty_tier_mask = 0u;
            uint32_t h = pool->cur_half;
            while (mask) {
                uint32_t ti = (uint32_t)__builtin_ctz(mask);
                mask &= mask - 1u;
                Tex2dPoolTier *t = &pool->tiers[ti];
                uint32_t start = t->dirty_start;
                uint32_t end   = t->dirty_end;
                t->dirty_start = 0xFFFFFFFFu;
                t->dirty_end   = 0u;
                if (start != 0xFFFFFFFFu && end > start && t->half_mem[h] &&
                    cnt < 4u * TEX2D_TIER_COUNT) {
                    slo[cnt] = (uintptr_t)(t->half_mem[h] + start);
                    shi[cnt] = (uintptr_t)(t->half_mem[h] + end);
                    cnt++;
                }
            }
        }
        tex2d_emit_coalesced_inval(slo, shi, cnt, GX2_INVALIDATE_MODE_CPU_TEXTURE,
                                   512u << 10, 2u << 20);
        return;
    }
    if (pm & (1u << 0)) tex2d_pool_flush_dirty(&s_cb0_tex2d_pool);
    if (pm & (1u << 1)) tex2d_pool_flush_dirty(&s_fs_tex2d_pool);
    if (pm & (1u << 2)) tex2d_pool_flush_dirty(&s_vs_tex2d_pool);
    if (pm & (1u << 3)) tex2d_pool_flush_dirty(&s_gmem_tex2d_pool);
}

static inline void tex2d_pools_flush_dirty(void) {
    if (__builtin_expect(s_tex2d_dirty_pool_mask == 0u, 1)) return;
    tex2d_pools_flush_dirty_slow();
}

void gx2_replay_flush_staged_cpu_to_gpu(void) {
    s_st.cemu_staged_draws = 0u;
    if (s_st.ubo_ring_dirty_start != 0xFFFFFFFFu) {
        ubo_ring_flush_dirty();
    }
    if (s_tex2d_dirty_pool_mask != 0u) {
        tex2d_pools_flush_dirty_slow();
    }
#ifdef __WIIU__
    if (__builtin_expect(s_ring_dirty_sync, 0)) {
        __asm__ volatile("sync" ::: "memory");
        s_ring_dirty_sync = false;
    }
#endif
}

// Per-draw staged buffer flush:
// - Real Wii U (g_gx2_is_real_wiiu && s_coalesce_staged_dcstore): hot writers (ubo_copy_to_ring,
//   coh_snap_get_or_alloc, fill_tex2d_rows, gmem/rscale ring uploads) already emit inline dcbst per
//   32B line and set s_ring_dirty_sync (0 cross-RPL DCStoreRange calls). Issue ONE coalesced PPC
//   `sync` here before GX2Draw* whenever s_ring_dirty_sync is set so Espresso's dcbst castout queue
//   drains to DDR3 BEFORE any mid-segment gx2.rpl PM4 auto-flush lets Latte fetch the draw (closes
//   stale-cacheline reads on s_vs_tex2d_pool CB3 e.g. "Пн"/WipeCircle & ubo_ring). Still drain any
//   rare non-dcbst dirty ranges immediately.
// - Cemu 2.6 (!g_gx2_is_real_wiiu && s_coalesce_staged_dcstore): host RAM is hardware-coherent,
//   recycled halves are invalidated ONCE at half-start (frame-flip & wrap), active halves are
//   strictly append-only (+ sentinel nonce rows on tex2d_pools), and dirty ranges coalesce until
//   >= 256 KiB or pass/submit/wrap/sync/flip boundaries (low-draw scenes like cOpeningMovie flush
//   immediately before EVERY draw via gx2_replay_flush_staged_for_draw()).
// - Rollback (!s_coalesce_staged_dcstore): flushes + issues per-draw `sync` on Real Wii U & Cemu.
static inline void gx2_replay_flush_staged_before_draw(void) {
#ifdef __WIIU__
    if (__builtin_expect(g_gx2_is_real_wiiu && s_coalesce_staged_dcstore, 1)) {
        ubo_ring_flush_dirty_fast();
        tex2d_pools_flush_dirty();
        if (__builtin_expect(s_ring_dirty_sync, 0)) {
            __asm__ volatile("sync" ::: "memory");
            s_ring_dirty_sync = false;
        }
        return;
    }
#endif
    if (__builtin_expect(g_gx2_is_real_wiiu || !s_coalesce_staged_dcstore, 0)) {
        s_st.cemu_staged_draws = 0u;
        ubo_ring_flush_dirty_fast();
        tex2d_pools_flush_dirty();
#ifdef __WIIU__
        if (__builtin_expect(s_ring_dirty_sync, 0)) {
            __asm__ volatile("sync" ::: "memory");
            s_ring_dirty_sync = false;
        }
#endif
        return;
    }
    // R1: On Cemu (hardware-coherent host RAM), flush mid-pass on steady 3D scenes when dirty
    // ubo_ring >= 256 KiB (pass-boundary flush in gx2_replay_end_active_pass() and low-draw
    // pre-draw flush in gx2_replay_flush_staged_for_draw() handle small/movie frames!).
    uint32_t u_start = s_st.ubo_ring_dirty_start;
    if (__builtin_expect(u_start == 0xFFFFFFFFu, 1)) {
        return;
    }
    uint32_t dirty_bytes = (s_st.ubo_ring_dirty_end > u_start)
                         ? (s_st.ubo_ring_dirty_end - u_start) : 0u;
    if (__builtin_expect(dirty_bytes >= (256u << 10), 0)) {
        ubo_ring_flush_dirty_fast();
        tex2d_pools_flush_dirty();
    }
}

// Wave T: Per-draw wrapper around gx2_replay_flush_staged_before_draw() fixing the v9->v10
// cOpeningMovie blackout (d=3 p=3 clr=0 up=2): on low-draw scenes (last_frame_draws < 64) and
// the first draws of any frame/transition, flush any staged UBO/tex2d writes (GX2Invalidate on
// Cemu; DCStoreRange + `sync` on Real Wii U) BEFORE GX2Draw*, while preserving zero hot-path
// overhead on steady 900-draw Island frames!
static inline void gx2_replay_flush_staged_for_draw(void) {
    if (__builtin_expect(g_gx2.last_frame_draws < 64u ||
                         g_gx2.frame_draws <= (g_gx2_is_real_wiiu ? 4u : 16u), 0)) {
        if (!g_gx2_is_real_wiiu) {
            if (s_st.ubo_ring_dirty_start != 0xFFFFFFFFu || s_tex2d_dirty_pool_mask != 0u) {
                gx2_replay_flush_staged_cpu_to_gpu();
            }
            return;
        }
#ifdef __WIIU__
        if (s_st.ubo_ring_dirty_start != 0xFFFFFFFFu || s_tex2d_dirty_pool_mask != 0u || s_ring_dirty_sync) {
            gx2_replay_flush_staged_cpu_to_gpu();
        }
        return;
#endif
    }
    gx2_replay_flush_staged_before_draw();
}

static void tex2d_pool_inval_recycled_half(Tex2dPool *pool, uint32_t next_h) {
    if (!g_gx2.initialized) return;
    uintptr_t slo[TEX2D_TIER_COUNT];
    uintptr_t shi[TEX2D_TIER_COUNT];
    uint32_t  cnt = 0u;
    for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
        Tex2dPoolTier *t = &pool->tiers[ti];
        if (!t->allocated || !t->half_mem[next_h]) continue;
        uint32_t hwm = t->half_hwm[next_h];
        if (hwm > 0u && t->stride > 0u) {
            uint32_t inval_sz = hwm * t->stride;
            slo[cnt] = (uintptr_t)t->half_mem[next_h];
            shi[cnt] = slo[cnt] + (uintptr_t)inval_sz;
            cnt++;
            t->half_hwm[next_h] = 0u;
        }
    }
    tex2d_emit_coalesced_inval(slo, shi, cnt,
                               g_gx2_is_real_wiiu ? GX2_INVALIDATE_MODE_TEXTURE
                                                  : GX2_INVALIDATE_MODE_CPU_TEXTURE,
                               1024u << 10, 4u << 20);
}

static __attribute__((noinline)) void tex2d_pool_clear_last_tex(const Tex2dPool *pool) {
    if (!pool || !pool->all_slots || pool->all_slots_cnt == 0u) return;
    const uintptr_t lo = (uintptr_t)pool->all_slots;
    const uintptr_t hi = lo + (uintptr_t)pool->all_slots_cnt * sizeof(Tex2dPoolSlot);
    for (int st = 0; st < 2; st++) {
        for (int u = 0; u < 16; u++) {
            const GX2Texture *lt = s_st.last_tex[st][u];
            if (lt) {
                uintptr_t p = (uintptr_t)lt;
                if (p >= lo && p < hi) {
                    s_st.last_tex[st][u]              = NULL;
                    s_st.last_tex_slot[st][u].handle  = 0ull;
                    s_st.last_tex_slot[st][u].tb      = NULL;
                    s_st.last_tex_slot[st][u].fast_ok = 0u;
#ifdef __WIIU__
                    tex_fast_l1_clear_unit(st, (uint32_t)u);
#endif
                    s_st.last_tex2d[st][u].src        = NULL;
                }
            } else {
                s_st.last_tex2d[st][u].src = NULL;
            }
        }
    }
}

static void tex2d_pool_wait_half(Tex2dPool *pool, uint32_t half) {
    if (!pool->half_needs_wait[half]) return;
    OSTime target_ts = pool->half_ts[half];
    if (target_ts > 0 && g_gx2.initialized && GX2GetRetiredTimeStamp() < target_ts) {
        uint64_t tw0 = wiiu_time_ns();
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
        (void)gx2_wait_timestamp_bounded((uint64_t)target_ts, GX2_WAIT_TS_DEFAULT_NS,
                                         GX2_WAIT_SITE_TEX2D_POOL);
#else
        GX2WaitTimeStamp(target_ts);
#endif
        uint64_t dt = wiiu_time_ns() - tw0;
        g_gx2.flip_wait_ns   += dt;
        s_ring_reuse_wait_ns += dt;
        s_ring_reuse_waits++;
    }
    pool->half_needs_wait[half] = false;
}

static __attribute__((noinline)) void tex2d_pool_wrap(Tex2dPool *pool, uint32_t tier_idx) {
    gx2_replay_flush_staged_cpu_to_gpu();
    uint32_t old_h  = pool->cur_half;
    uint32_t next_h = old_h ^ 1u;
    if (g_gx2.initialized) {
        GX2Flush();
        OSTime ts = GX2GetLastSubmittedTimeStamp();
        pool->half_ts[old_h]         = ts;
        pool->half_needs_wait[old_h] = true;
    } else {
        pool->half_needs_wait[old_h] = false;
    }
    tex2d_pool_wait_half(pool, next_h);
    pool->cur_half = next_h;
    tex2d_pool_inval_recycled_half(pool, next_h);
    for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
        pool->tiers[ti].cursor[next_h] = 0u;
    }
    pool->half_touched[next_h] = false;
    pool->wraps_frame++;
    s_tex2d_wrap_count++;
    uint32_t pidx = (pool == &s_cb0_tex2d_pool) ? 0u
                  : (pool == &s_fs_tex2d_pool)  ? 1u
                  : (pool == &s_vs_tex2d_pool)  ? 2u : 3u;
    if (tier_idx < TEX2D_TIER_COUNT) s_tex2d_wrap_by_tier[pidx][tier_idx]++;
    tex2d_pool_bump_gen(pool);
    s_tex2d_pool_gen++;
    if (__builtin_expect(s_tex2d_pool_gen == 0u, 0)) s_tex2d_pool_gen = 1u;
    tex2d_pool_clear_last_tex(pool);
    dirty_all_res_masks();
    if (pool == &s_gmem_tex2d_pool) {
        s_st.ssbo_dirty = true;
    }
}

static __attribute__((noinline)) Tex2dPoolSlot *tex2d_pool_alloc(Tex2dPool *pool, uint32_t tier_idx) {
    if (!pool || tier_idx >= TEX2D_TIER_COUNT) return NULL;
    Tex2dPoolTier *t = &pool->tiers[tier_idx];
    if (t->cap_per_half == 0u) return NULL;
    if (__builtin_expect(!t->allocated, 0)) {
        if (!t->lazy || !tex2d_pool_init_tier(pool, tier_idx)) return NULL;
    }
    uint32_t h = pool->cur_half;
    if (__builtin_expect(pool->half_needs_wait[h], 0)) {
        tex2d_pool_wait_half(pool, h);
    }
    if (__builtin_expect(t->cursor[h] >= t->cap_per_half, 0)) {
        if (tier_idx == TEX2D_TIER_XS) {
            Tex2dPoolTier *ext = &pool->tiers[TEX2D_TIER_XS_EXT];
            if (ext->cap_per_half > 0u) {
                bool ext_ready = ext->allocated;
                if (__builtin_expect(!ext_ready && ext->lazy, 0)) {
#ifdef __WIIU__
                    if (!wiiu_mem2_movie_is_draining()) {
                        ext_ready = tex2d_pool_init_tier(pool, TEX2D_TIER_XS_EXT);
                    }
#else
                    ext_ready = tex2d_pool_init_tier(pool, TEX2D_TIER_XS_EXT);
#endif
                }
                if (ext_ready && ext->cursor[h] < ext->cap_per_half) {
                    uint32_t ecur = ext->cursor[h];
                    Tex2dPoolSlot *slot = &ext->half_slots[h][ecur];
                    ecur++;
                    ext->cursor[h] = ecur;
                    if (ecur > ext->half_hwm[h]) ext->half_hwm[h] = ecur;
                    if (ecur > ext->peak_hwm) ext->peak_hwm = ecur;
                    uint32_t efa = ++ext->frame_allocs;
                    if (efa > ext->peak_frame_allocs) ext->peak_frame_allocs = efa;
                    ext->last_used_frame = g_gx2.frame_count;
                    uint32_t tot_hwm = t->cap_per_half + ecur;
                    if (tot_hwm > t->peak_hwm) t->peak_hwm = tot_hwm;
                    uint32_t fa = ++t->frame_allocs;
                    if (fa > t->peak_frame_allocs) t->peak_frame_allocs = fa;
                    pool->half_touched[h] = true;
                    return slot;
                }
            }
        }
        tex2d_pool_wrap(pool, tier_idx);
        h = pool->cur_half;
    }
    uint32_t cur = t->cursor[h];
    Tex2dPoolSlot *slot = &t->half_slots[h][cur];
    cur++;
    t->cursor[h] = cur;
    if (cur > t->half_hwm[h]) t->half_hwm[h] = cur;
    if (cur > t->peak_hwm) t->peak_hwm = cur;
    uint32_t fa = ++t->frame_allocs;
    if (fa > t->peak_frame_allocs) t->peak_frame_allocs = fa;
    pool->half_touched[h] = true;
    return slot;
}

static void tex2d_pools_end_frame(OSTime finished_ts) {
    gx2_replay_flush_staged_cpu_to_gpu();
    Tex2dPool *pools[4] = {
        &s_cb0_tex2d_pool, &s_fs_tex2d_pool, &s_vs_tex2d_pool, &s_gmem_tex2d_pool
    };
    bool any_flipped = false;
    uintptr_t rec_lo[4u * TEX2D_TIER_COUNT];
    uintptr_t rec_hi[4u * TEX2D_TIER_COUNT];
    uint32_t  rec_cnt = 0u;
    for (uint32_t pi = 0u; pi < 4u; pi++) {
        Tex2dPool *p = pools[pi];
        uint32_t cur_h = p->cur_half;
        if (p->half_touched[cur_h] || p->wraps_frame != 0u) {
            for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
                Tex2dPoolTier *t = &p->tiers[ti];
                if (t->allocated && (t->cursor[cur_h] > 0u || t->frame_allocs > 0u)) {
                    t->last_used_frame = g_gx2.frame_count;
                    t->last_used_ts    = finished_ts;
                }
            }
            // Wave Q8.1: Clean double-buffer flip every touched frame eliminates all 74 mid-frame
            // tex2d_pool wraps (t2w=0); persistent coherent TEX_FLAG buffers already live permanently
            // in s_static_tex2d_cache across flips without wrap stalls!
            if (p->wraps_frame != 0u) {
                p->half_ts[0] = p->half_ts[1] = finished_ts;
                p->half_needs_wait[0] = p->half_needs_wait[1] = true;
            } else {
                p->half_ts[cur_h]         = finished_ts;
                p->half_needs_wait[cur_h] = true;
            }
            uint32_t next_h = cur_h ^ 1u;
            p->cur_half = next_h;
            if (g_gx2.initialized) {
                for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
                    Tex2dPoolTier *t = &p->tiers[ti];
                    if (!t->allocated || !t->half_mem[next_h]) continue;
                    uint32_t hwm = t->half_hwm[next_h];
                    if (hwm > 0u && t->stride > 0u) {
                        if (rec_cnt < 4u * TEX2D_TIER_COUNT) {
                            rec_lo[rec_cnt] = (uintptr_t)t->half_mem[next_h];
                            rec_hi[rec_cnt] = rec_lo[rec_cnt] + (uintptr_t)(hwm * t->stride);
                            rec_cnt++;
                        }
                        t->half_hwm[next_h] = 0u;
                    }
                }
            }
            for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
                p->tiers[ti].cursor[next_h] = 0u;
                p->tiers[ti].frame_allocs   = 0u;
            }
            p->half_touched[next_h] = false;
            p->wraps_frame          = 0u;
            tex2d_pool_clear_last_tex(p);
            tex2d_pool_bump_gen(p);
            any_flipped = true;
        }
    }
    if (rec_cnt > 0u) {
        tex2d_emit_coalesced_inval(rec_lo, rec_hi, rec_cnt,
                                   g_gx2_is_real_wiiu ? GX2_INVALIDATE_MODE_TEXTURE
                                                      : GX2_INVALIDATE_MODE_CPU_TEXTURE,
                                   1024u << 10, 4u << 20);
    }
    if (any_flipped) {
        s_tex2d_pool_gen++;
        if (__builtin_expect(s_tex2d_pool_gen == 0u, 0)) s_tex2d_pool_gen = 1u;
    }
}

static void gx2_replay_reclaim_on_owner(void *arg) {
    (void)arg;
    gx2_replay_end_active_pass();
    gx2_replay_flush_staged_cpu_to_gpu();
    gx2_drain_completed();

    size_t freed_bytes = 0u;

    // 1. Free persistent static tex2d & static UBO cache backing MEM2 buffers
    for (uint32_t i = 0u; i < STATIC_TEX2D_CAP; i++) {
        if (s_static_tex2d_cache[i].mem2_buf) {
            invalidate_last_tex_ptr(&s_static_tex2d_cache[i].tex);
            freed_bytes += s_static_tex2d_cache[i].img_sz;
            wiiu_mem2_free(s_static_tex2d_cache[i].mem2_buf);
        }
    }
    memset(s_static_tex2d_cache, 0, sizeof s_static_tex2d_cache);
    memset(s_static_tex2d_ht,   -1, sizeof s_static_tex2d_ht);
    memset(s_tex2d_cand,         0, sizeof s_tex2d_cand);
    s_static_tex2d_bytes = 0u;
    s_static_tex2d_count = 0u;
    s_static_tex2d_min_p = UINT32_MAX;
    s_static_tex2d_max_p = 0u;

    static_ubo_invalidate_all(true);
#ifdef __WIIU__
    if (s_static_ubo_mem) {
        freed_bytes += STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES;
        wiiu_mem2_free(s_static_ubo_mem);
        s_static_ubo_mem = NULL;
    }
#else
    s_static_ubo_mem = NULL;
#endif
    s_static_ubo_alloc_failed = false;

    // 2. Clear cached Gx2ShaderProg->cb1_tex[] pointers and free CB1 tex2d cache buffers
    gx2_shaders_clear_cb1_tex_ptrs();
    for (uint32_t i = 0u; i < CB1_TEX_CACHE_CAP; i++) {
        if (s_cb1_tex_cache[i].used && s_cb1_tex_cache[i].mem2_buf) {
            invalidate_last_tex_ptr(&s_cb1_tex_cache[i].tex);
            freed_bytes += s_cb1_tex_cache[i].tex.surface.imageSize;
            wiiu_mem2_free(s_cb1_tex_cache[i].mem2_buf);
        }
    }
    memset(s_cb1_tex_cache, 0, sizeof s_cb1_tex_cache);

    // 3. Free all lazy tex2d_pool tiers (re-allocated lazily on demand after movie)
    Tex2dPool *pools[4] = {
        &s_cb0_tex2d_pool, &s_fs_tex2d_pool, &s_vs_tex2d_pool, &s_gmem_tex2d_pool
    };
    for (uint32_t pi = 0u; pi < 4u; pi++) {
        Tex2dPool *p = pools[pi];
        bool freed_any = false;
        for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
            Tex2dPoolTier *t = &p->tiers[ti];
            if (!t->lazy || !t->allocated) continue;
            for (uint32_t h = 0u; h < 2u; h++) {
                if (t->half_mem[h]) {
                    if (t->half_slots[h] && t->cap_per_half > 0u) {
                        uint32_t img_sz = t->half_slots[h][0].img_sz;
                        uint32_t align  = t->half_slots[h][0].tex.surface.alignment;
                        if (align < 256u) align = 256u;
                        uint32_t stride = (img_sz + align - 1u) & ~(align - 1u);
                        freed_bytes += (size_t)stride * t->cap_per_half;
                    }
                    wiiu_mem2_free(t->half_mem[h]);
                    t->half_mem[h] = NULL;
                }
                if (t->half_slots[h] && t->cap_per_half > 0u) {
                    memset(t->half_slots[h], 0, sizeof(Tex2dPoolSlot) * t->cap_per_half);
                }
                t->cursor[h]   = 0u;
                t->half_hwm[h] = 0u;
            }
            t->frame_allocs    = 0u;
            t->last_used_frame = 0ull;
            t->last_used_ts    = (OSTime)0;
            t->dirty_start     = 0xFFFFFFFFu;
            t->dirty_end       = 0u;
            t->allocated       = false;
            p->dirty_tier_mask &= ~(1u << ti);
            freed_any = true;
        }
        if (freed_any) {
            tex2d_pool_clear_last_tex(p);
            tex2d_pool_bump_gen(p);
            s_tex2d_pool_gen++;
            if (__builtin_expect(s_tex2d_pool_gen == 0u, 0)) s_tex2d_pool_gen = 1u;
            if (p == &s_gmem_tex2d_pool) s_st.ssbo_dirty = true;
        }
    }

    // 4. Free ONLY MEM2-backed swapped/raw-LE VBO & IBO LRU cache entries
    //    (FG-backed entries free 0 B of MEM2, so keep them intact across movie reclaim!).
    for (uint32_t i = 0u; i < VBO_CACHE_CAP; i++) {
        if (s_vbo_cache[i].used && !s_vbo_cache[i].in_fg) {
            freed_bytes += vbo_cache_evict_slot_idle((int)i);
        }
    }
    s_vbo_mem2_bytes  = 0u;
    s_vbo_cache_bytes = s_vbo_fg_bytes;
    vbo_l1_invalidate();
    raw_le_vbo_l1_invalidate();

    for (uint32_t i = 0u; i < IBO_CACHE_CAP; i++) {
        SwappedIboEntry *e = &s_ibo_cache[i];
        if (e->used && !e->in_fg) {
            if (e->buf) {
                if (s_st.last_ibo_ptr == e->buf) {
                    s_st.last_ibo_ptr  = NULL;
                    s_st.last_ibo_addr = 0ull;
                }
                freed_bytes += e->alloc_sz;
                vbo_cache_free_mem2(e->buf);
            }
            ibo_cache_bytes_sub(false, e->alloc_sz);
            e->used     = false;
            e->in_fg    = false;
            e->fg_epoch = 0u;
            e->buf      = NULL;
        }
    }
    s_ibo_mem2_bytes  = 0u;
    s_ibo_cache_bytes = s_ibo_fg_bytes;
    // GPU is already drained above: reap any already-evicted deferred FG frees.
    replay_fg_defer_reap_now((OSTime)INT64_MAX, true);
    memset(s_raw_le_dyn, 0, sizeof s_raw_le_dyn);
    s_raw_le_dyn_rr   = 0u;

    // 5. Free lazy 80 KiB RScale UBO slab when draining for movie or owned by movie_slab
    //    (prevents pinning ~82 KiB inside movie_slab; lazily re-allocs on next 3D DRS draw)
    if (s_st.rscale_slab &&
        (wiiu_mem2_movie_is_draining() || wiiu_mem2_movie_owns(s_st.rscale_slab))) {
        freed_bytes += (size_t)RSCALE_CACHE_CAP * 1280u;
        wiiu_mem2_free(s_st.rscale_slab);
        s_st.rscale_slab = NULL;
        memset(s_st.rscale_cache, 0, sizeof s_st.rscale_cache);
        s_st.rscale_cache_rr = 0u;
        s_st.last_rscale_x = -1.0f;
        s_st.last_rscale_y = -1.0f;
    }

    gx2_replay_on_gpu_sync();
    gx2_replay_invalidate_state_cache();

    if (freed_bytes > 0u) {
        LOG("[gx2/replay] movie reclaim freed %zu KiB\n", freed_bytes >> 10);
    }
}

static void gx2_replay_reclaim_cb(void) {
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return;
    }
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_replay_reclaim_on_owner(NULL);
    } else {
        gx2_exec_on_owner(gx2_replay_reclaim_on_owner, NULL);
    }
}

// Strong export called from gx2_device.c on HOME/Power foreground release
// AFTER GPU idle drain and strictly BEFORE wiiu_fg_release_foreground().
// Evicts & frees (via wiiu_fg_free_epoch) 100% of FG-backed VBO/IBO cache entries
// and deferred FG frees, preserving MEM2-backed entries and leaving ZERO dangling FG pointers.
void gx2_replay_release_fg_on_owner(void) {
    uint32_t freed_vbo_cnt = 0u;
    size_t   freed_vbo_sz  = 0u;
    uint32_t freed_ibo_cnt = 0u;
    size_t   freed_ibo_sz  = 0u;
    uint32_t freed_def_cnt = s_replay_fg_defer_count;

    // 1. Evict & immediately free 100% of FG-backed VBO entries (GPU is already idle).
    for (uint32_t i = 0u; i < VBO_CACHE_CAP; i++) {
        if (s_vbo_cache[i].used && s_vbo_cache[i].in_fg) {
            freed_vbo_sz += vbo_cache_evict_slot_idle((int)i);
            freed_vbo_cnt++;
        }
    }
    s_vbo_fg_bytes    = 0u;
    s_vbo_cache_bytes = s_vbo_mem2_bytes;

    // 2. Evict & immediately free 100% of FG-backed IBO entries.
    for (uint32_t i = 0u; i < IBO_CACHE_CAP; i++) {
        SwappedIboEntry *e = &s_ibo_cache[i];
        if (!e->used || !e->in_fg) continue;
        if (e->buf) {
            vbo_cache_free_buf(e->buf, true, e->fg_epoch);
        }
        freed_ibo_sz += e->alloc_sz;
        freed_ibo_cnt++;
        ibo_cache_bytes_sub(true, e->alloc_sz);
        e->used     = false;
        e->in_fg    = false;
        e->fg_epoch = 0u;
        e->buf      = NULL;
    }
    s_ibo_fg_bytes    = 0u;
    s_ibo_cache_bytes = s_ibo_mem2_bytes;

    // 3. Purge 100% of FG-backed entries from the deferred-free queue (GPU is already idle).
    replay_fg_defer_reap_now((OSTime)INT64_MAX, true);

    // 4. Invalidate BOTH VBO L1 lookup caches (s_vbo_l1_gen++ & s_raw_le_vbo_l1_gen++)
    //    and clear all bound VBO/IBO shadow state (s_st.last_vbo[], s_st.last_ibo_ptr, etc.).
    vbo_l1_invalidate();
    raw_le_vbo_l1_invalidate();
    s_st.last_ibo_ptr      = NULL;
    s_st.last_ibo_addr     = 0ull;
    s_st.last_ibo_bytes    = 0ull;
    s_st.last_ibo_sub      = 0u;
    s_st.last_ibo_ring_gen = 0u;
    s_st.last_ibo_coh      = false;
    gx2_replay_invalidate_state_cache();

    if (freed_vbo_cnt > 0u || freed_ibo_cnt > 0u || freed_def_cnt > 0u) {
        LOG("[gx2/replay] foreground FG release: vbo=%zu KiB (%u) ibo=%zu KiB (%u) deferred=%u rem_mem2_vbo=%u KiB\n",
            freed_vbo_sz >> 10, freed_vbo_cnt,
            freed_ibo_sz >> 10, freed_ibo_cnt,
            freed_def_cnt,
            (unsigned)(s_vbo_mem2_bytes >> 10));
    }
}

static inline __attribute__((unused)) uint32_t raw_le_vbo_cap_from_mem2(
    size_t mem2_free, size_t cache_bytes, bool movie_draining) {
    // Single-threaded GX2 owner hysteresis state: remember previous cap so 100-300 KiB
    // mem2_free oscillations around a tier boundary never ping-pong and thrash the VBO LRU.
    static uint32_t s_prev_vbo_cap = 0u;
    if (__builtin_expect(movie_draining, 0)) {
        s_prev_vbo_cap = 0u;
        return RAW_LE_VBO_CACHE_MOVIE_BYTES;
    }
    // Use invariant total headroom H = mem2_free + cache_bytes (since wiiu_mem2_free_bytes()
    // sums general MEM2 + movie_slab free) so VBO growth/eviction cannot self-oscillate across
    // thresholds, while smoothing the 2560->1024 KiB cliff into 512 KiB steps (2048/1536/1024 KiB)
    // so dense MainField segments avoid VBO thrash AND texture LRU churn.
    static const struct {
        size_t   min_h;
        uint32_t cap;
    } k_tiers[] = {
        { 14848u << 10, RAW_LE_VBO_CACHE_MAX_BYTES   }, // 5.0 MiB (H >= 14.5M, leaves >=  9.5 MiB)
        { 13824u << 10, 4608u * 1024u                }, // 4.5 MiB (H >= 13.5M, leaves >=  9.0 MiB)
        { 12u << 20,    4u * 1024u * 1024u           }, // 4.0 MiB (H >= 12.0M, leaves >=  8.0 MiB)
        { 11u << 20,    3584u * 1024u                }, // 3.5 MiB (H >= 11.0M, leaves >=  7.5 MiB)
        { 9728u << 10,  3u * 1024u * 1024u           }, // 3.0 MiB (H >=  9.5M, leaves >=  6.5 MiB)
        { 8704u << 10,  2560u * 1024u                }, // 2.5 MiB (H >=  8.5M, leaves >=  6.0 MiB)
        { 7680u << 10,  RAW_LE_VBO_CACHE_LOW_BYTES   }, // 2.0 MiB (H >=  7.5M, leaves >=  5.5 MiB)
        { 6656u << 10,  1536u * 1024u                }, // 1.5 MiB (H >=  6.5M, leaves >=  5.0 MiB)
        { 0u,           RAW_LE_VBO_CACHE_FLOOR_BYTES }, // 1.0 MiB (H <   6.5M)
    };
    const size_t h = mem2_free + cache_bytes;
    uint32_t cap = RAW_LE_VBO_CACHE_FLOOR_BYTES;
    if (s_prev_vbo_cap == 0u) {
        for (uint32_t i = 0u; i < (uint32_t)(sizeof(k_tiers) / sizeof(k_tiers[0])); i++) {
            if (h >= k_tiers[i].min_h) { cap = k_tiers[i].cap; break; }
        }
    } else {
        // 512 KiB symmetric hysteresis band (+/- 256 KiB around each tier boundary):
        // upgrade requires h >= min_h + 256 KiB; downgrade requires h < min_h - 256 KiB.
        const size_t h_up   = (h > (256u << 10)) ? (h - (256u << 10)) : 0u;
        const size_t h_down = h + (256u << 10);
        uint32_t cap_up   = RAW_LE_VBO_CACHE_FLOOR_BYTES;
        uint32_t cap_down = RAW_LE_VBO_CACHE_FLOOR_BYTES;
        for (uint32_t i = 0u; i < (uint32_t)(sizeof(k_tiers) / sizeof(k_tiers[0])); i++) {
            if (h_up >= k_tiers[i].min_h) { cap_up = k_tiers[i].cap; break; }
        }
        for (uint32_t i = 0u; i < (uint32_t)(sizeof(k_tiers) / sizeof(k_tiers[0])); i++) {
            if (h_down >= k_tiers[i].min_h) { cap_down = k_tiers[i].cap; break; }
        }
        if      (cap_up > s_prev_vbo_cap)   cap = cap_up;
        else if (cap_down < s_prev_vbo_cap) cap = cap_down;
        else                                cap = s_prev_vbo_cap;
    }

    // Softened hard raw-free safety clamps protect against 100 ms wiiu_mem2_free_bytes() TTL lag
    // without slamming MainField's 2.5-3.5 MiB active VBO set straight to 1024 KiB at 6 MiB free.
    if (mem2_free < (4096u << 10)) {
        if (cap > RAW_LE_VBO_CACHE_FLOOR_BYTES) cap = RAW_LE_VBO_CACHE_FLOOR_BYTES;
    } else if (mem2_free < (5120u << 10)) {
        if (cap > (1536u * 1024u))              cap = (1536u * 1024u);
    }
    s_prev_vbo_cap = cap;
    return cap;
}

static inline uint32_t raw_le_vbo_effective_cap_bytes(void) {
#ifdef __WIIU__
    return raw_le_vbo_cap_from_mem2(wiiu_mem2_free_bytes(),
                                    (size_t)s_vbo_mem2_bytes,
                                    wiiu_mem2_movie_is_draining());
#else
    return RAW_LE_VBO_CACHE_MAX_BYTES;
#endif
}

typedef struct ReplayTrimReq {
    size_t   target_vbo_bytes;
    uint64_t min_idle_frames;
} ReplayTrimReq;

static void gx2_replay_trim_mem2_on_owner(void *arg) {
    const ReplayTrimReq *req = (const ReplayTrimReq *)arg;
    size_t   target_vbo = req->target_vbo_bytes;
    uint64_t min_idle   = req->min_idle_frames;
    uint64_t cur_frame  = g_gx2.frame_count;
#ifdef __WIIU__
    if (g_gx2_is_real_wiiu) {
        size_t dyn_cap = (size_t)raw_le_vbo_effective_cap_bytes();
        if (target_vbo > dyn_cap) {
            target_vbo = dyn_cap;
        }
        if (wiiu_mem2_free_bytes() < (6u << 20) && min_idle > 4ull) {
            min_idle = 4ull;
        } else if (dyn_cap <= (size_t)(2560u * 1024u) && min_idle > 30ull) {
            min_idle = 30ull;
        }
    }
#endif
    size_t   target_ibo = (target_vbo == 0u) ? 0u
                        : ((target_vbo < (2u << 20)) ? (target_vbo / 4u) : (512u << 10));
    OSTime   retired_ts = g_gx2.initialized ? GX2GetRetiredTimeStamp() : (OSTime)INT64_MAX;
    size_t   freed_vbo  = 0u;
    size_t   freed_ibo  = 0u;
    uint32_t ev_vbo     = 0u;
    uint32_t ev_ibo     = 0u;

    // 1. Evict coldest idle MEM2-backed VBO cache entries from LRU tail once GPU-retired,
    //    down to target_vbo_bytes (NEVER evicts FG-backed entries because FG frees 0 B of MEM2!).
    int16_t scan = s_vbo_lru_tail;
    while ((size_t)s_vbo_mem2_bytes > target_vbo && scan >= 0) {
        int best = (int)scan;
        SwappedVboEntry *e = &s_vbo_cache[best];
        int16_t prev_lru = e->lru_prev;
        if (!e->used) break;
        if (e->in_fg) {
            scan = prev_lru;
            continue;
        }
        uint64_t lf   = e->last_used_frame;
        uint64_t idle = (cur_frame >= lf) ? (cur_frame - lf) : 0ull;
        if (idle < min_idle) break;
        bool gpu_retired = (!g_gx2.initialized) || (idle >= 4ull) ||
                           (idle >= 2ull &&
                            g_gx2.frame_end_id[lf & 7ull] == lf &&
                            g_gx2.frame_end_ts[lf & 7ull] > 0 &&
                            retired_ts >= g_gx2.frame_end_ts[lf & 7ull]);
        if (!gpu_retired) break;
        int16_t *pp = &s_vbo_ht[e->bucket];
        while (*pp >= 0) {
            if (*pp == (int16_t)best) { *pp = e->next; break; }
            pp = &s_vbo_cache[*pp].next;
        }
        vbo_cache_lru_unlink(best);
        bool in_l1 = vbo_l1_evict_entry(e);
        if (raw_le_vbo_l1_evict_entry(e, best)) in_l1 = true;
        if (e->buf) {
            bool was_bound = false;
            for (int s = 0; s < 16; s++) {
                if (s_st.last_vbo[s].ptr == e->buf) {
                    s_st.last_vbo[s].ptr = NULL;
                    s_st.dirty_vbo_mask |= (1u << s);
                    was_bound = true;
                }
            }
            if (in_l1 || was_bound) {
                OSTime ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
                gx2_defer_free_mem2(e->buf, ts);
            } else {
                vbo_cache_free_mem2(e->buf);
            }
        }
        freed_vbo += e->alloc_sz;
        vbo_cache_bytes_sub(false, e->alloc_sz);
        if (s_vbo_used_count > 0u) s_vbo_used_count--;
        e->used     = false;
        e->in_fg    = false;
        e->fg_epoch = 0u;
        e->buf      = NULL;
        vbo_cache_free_slot_push(best);
        s_vbo_evicts++;
        ev_vbo++;
        scan = prev_lru;
    }

    // 2. Evict coldest idle MEM2-backed IBO cache entries once GPU-retired, down to target_ibo
    //    (NEVER evicts FG-backed entries!).
    while ((size_t)s_ibo_mem2_bytes > target_ibo) {
        int best = -1;
        for (int i = 0; i < (int)IBO_CACHE_CAP; i++) {
            const SwappedIboEntry *e = &s_ibo_cache[i];
            if (!e->used || e->in_fg) continue;
            uint64_t idle = (cur_frame >= e->last_used_frame) ? (cur_frame - e->last_used_frame) : 0ull;
            if (idle < min_idle) continue;
            if (best < 0 ||
                e->last_used_frame < s_ibo_cache[best].last_used_frame ||
                (e->last_used_frame == s_ibo_cache[best].last_used_frame &&
                 (int32_t)(e->lru_tick - s_ibo_cache[best].lru_tick) < 0)) {
                best = i;
            }
        }
        if (best < 0) break;
        SwappedIboEntry *e = &s_ibo_cache[best];
        uint64_t lf   = e->last_used_frame;
        uint64_t idle = (cur_frame >= lf) ? (cur_frame - lf) : 0ull;
        bool gpu_retired = (!g_gx2.initialized) || (idle >= 4ull) ||
                           (idle >= 2ull &&
                            g_gx2.frame_end_id[lf & 7ull] == lf &&
                            g_gx2.frame_end_ts[lf & 7ull] > 0 &&
                            retired_ts >= g_gx2.frame_end_ts[lf & 7ull]);
        if (!gpu_retired) break;
        if (e->buf) {
            if (s_st.last_ibo_ptr == e->buf) {
                s_st.last_ibo_ptr  = NULL;
                s_st.last_ibo_addr = 0ull;
            }
            vbo_cache_free_mem2(e->buf);
        }
        freed_ibo += e->alloc_sz;
        ibo_cache_bytes_sub(false, e->alloc_sz);
        e->used     = false;
        e->in_fg    = false;
        e->fg_epoch = 0u;
        e->buf      = NULL;
        ev_ibo++;
    }

#ifdef __WIIU__
    if (ev_vbo > 0u) {
        wiiu_twin_note_vbo_evict(ev_vbo);
    }
#endif
    if (freed_vbo > 0u || freed_ibo > 0u) {
        LOG("[gx2/replay] trim_mem2 freed vbo=%zu KiB (%u) ibo=%zu KiB (%u) rem_vbo=%u KiB rem_ibo=%u KiB fg_vbo=%u KiB\n",
            freed_vbo >> 10, ev_vbo, freed_ibo >> 10, ev_ibo,
            (unsigned)(s_vbo_mem2_bytes >> 10), (unsigned)(s_ibo_mem2_bytes >> 10),
            (unsigned)(s_vbo_fg_bytes >> 10));
    }
}

void gx2_replay_trim_mem2(size_t target_vbo_bytes, uint64_t min_idle_frames) {
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return;
    }
    ReplayTrimReq req = { target_vbo_bytes, min_idle_frames };
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        gx2_replay_trim_mem2_on_owner(&req);
    } else {
        gx2_exec_on_owner(gx2_replay_trim_mem2_on_owner, &req);
    }
}

void gx2_replay_init(void) {
    read_gfx_snapshot_config();
    memset(&s_st, 0, sizeof s_st);
    memset(s_clean_rts,         0, sizeof s_clean_rts);
    memset(s_clean_rt_mip_mask, 0, sizeof s_clean_rt_mip_mask);
    s_clean_rt_cnt               = 0u;
    s_clean_rt_rr                = 0u;
    s_sub_cpu_gates_worldao      = false;
    s_last_sub_global_dgen       = 0u;
    s_dgen_settled_epoch         = 0u;
    s_dgen_epoch_ref_gd          = 0u;
    s_sub_nonattr_upd_bumps      = 0u;
    s_sub_had_attr_mut           = false;
    s_dgen_epoch_armed           = false;
    s_last_sub_local_noncoh_gen  = 0u;
    memset(s_pass_throttle, 0, sizeof s_pass_throttle);
    memset(&s_shadow_throttle, 0, sizeof s_shadow_throttle);
    memset(&s_clut_throttle, 0, sizeof s_clut_throttle);
    s_pass_throttle_rr           = 0u;
    s_pass_throttle_active_count = 0u;
    s_pass_throttle_max_used     = 0u;
    s_st.cur_rt_drs_x        = 1.0f;
    s_st.cur_rt_drs_y        = 1.0f;
    s_st.cur_rscale_x           = 1.0f;
    s_st.cur_rscale_y           = 1.0f;
    s_st.last_rscale_had_drs    = true;
    s_st.last_vs_rscale_had_drs = true;
    s_st.channel_mask        = 0xFFFFFFFFu;
    s_st.cur_fs_omap_target  = 0xFFFFFFFFu;
    s_st.color_state[1]      = 3u;   // COPY
    s_st.color_state[2]      = 8u;   // ALWAYS
    s_st.ds_state[1]         = 1u;   // depth write
    s_st.ds_state[2]         = 2u;   // LESS
    s_st.ds_state[4]         = 0x88; // ALWAYS
    s_st.ds_state[5]         = 0x11;
    s_st.ds_state[6]         = 0x11;
    s_st.ds_state[7]         = 0x11;
    s_st.poly_state[1]       = 1u;   // CCW
    s_st.poly_state[2]       = 2u;   // FILL
    s_st.depth_range[0]      = 0.0f;
    s_st.depth_range[1]      = 1.0f;
    s_st.stencil_mask[0]     = s_st.stencil_mask[1]     = 0xFFu;
    s_st.stencil_val_mask[0] = s_st.stencil_val_mask[1] = 0xFFu;
    s_st.render_enable       = true;
    for (int i = 0; i < 8; i++) {
        s_st.blend[i][1] = 2; s_st.blend[i][2] = 1;
        s_st.blend[i][3] = 2; s_st.blend[i][4] = 1;
        s_st.blend[i][5] = 1; s_st.blend[i][6] = 1;
    }
    // Real Wii U uses 1.25 MiB/slot (3.75 MiB total, +768 KiB MEM2 saved vs 1.5 MiB/slot; 0 wraps);
    // Cemu stays at UBO_RING_HALF_SIZE (1 MiB/slot, 3 MiB total) to preserve Aroma-844M budget.
    uint32_t ring_half_sz = g_gx2_is_real_wiiu ? (1280u << 10) : UBO_RING_HALF_SIZE;
    uint32_t ring_tot_sz  = UBO_RING_SLOTS * ring_half_sz;
    s_st.ubo_ring         = (uint8_t *)wiiu_mem2_alloc(ring_tot_sz, GX2_UNIFORM_BLOCK_ALIGNMENT);
    if (!s_st.ubo_ring && ring_half_sz != UBO_RING_HALF_SIZE) {
        ring_half_sz  = UBO_RING_HALF_SIZE;
        ring_tot_sz   = UBO_RING_SIZE;
        s_st.ubo_ring = (uint8_t *)wiiu_mem2_alloc(ring_tot_sz, GX2_UNIFORM_BLOCK_ALIGNMENT);
    }
    s_st.ubo_ring_half_cap    = s_st.ubo_ring ? ring_half_sz : 0u;
    s_st.ubo_ring_half        = 0u;
    s_st.ubo_ring_pos         = 0u;
    s_st.ubo_ring_dirty_start = 0xFFFFFFFFu;
    s_st.ubo_ring_dirty_end   = 0u;
    s_st.ubo_ring_dirty_modes = 0u;
    s_st.ubo_frame_used_mask  = 0u;
    for (uint32_t i = 0; i < UBO_RING_SLOTS; i++) {
        s_st.ubo_half_ts[i]  = 0;
        s_st.ubo_half_hwm[i] = 0u;
    }
    if (s_st.ubo_ring) {
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU |
                      GX2_INVALIDATE_MODE_UNIFORM_BLOCK |
                      GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER,
                      s_st.ubo_ring, ring_tot_sz);
    }

    // Persistent 256B zeroed UBO
    s_st.zero_ubo = (uint8_t *)wiiu_mem2_alloc(256u, GX2_UNIFORM_BLOCK_ALIGNMENT);
    if (s_st.zero_ubo) {
        memset(s_st.zero_ubo, 0, 256u);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK, s_st.zero_ubo, 256u);
    }

    // Persistent 16 x 256B (4 KiB) clear-color UBO cache (eliminates per-clear ubo_ring_alloc + GX2Invalidate)
    s_st.clear_color_ubo_pool = (uint8_t *)wiiu_mem2_alloc(
        CLEAR_COLOR_UBO_CACHE_CAP * 256u, GX2_UNIFORM_BLOCK_ALIGNMENT);
    if (s_st.clear_color_ubo_pool) {
        memset(s_st.clear_color_ubo_pool, 0, CLEAR_COLOR_UBO_CACHE_CAP * 256u);
    }

    // Persistent 2 KiB zeroed CB0 for draws with no bound SSBOs (avoids per-draw ubo_ring alloc)
    s_st.zero_cb0 = (uint8_t *)wiiu_mem2_alloc(0x800u, GX2_UNIFORM_BLOCK_ALIGNMENT);
    if (s_st.zero_cb0) {
        memset(s_st.zero_cb0, 0, 0x800u);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK, s_st.zero_cb0, 0x800u);
    }

    // Persistent 256x1 UINT_R32_G32_B32_A32 zeroed texture for unbound TEX_FLAG cbufs / GMem
    // Plus precomputed GX2Surface layouts for tex_w=256, tex_h=1..16
    for (uint32_t th = 1u; th <= 16u; th++) {
        GX2Surface *sf = &s_tex2d_256_surf[th - 1u];
        memset(sf, 0, sizeof *sf);
        sf->dim       = GX2_SURFACE_DIM_TEXTURE_2D;
        sf->width     = 256u;
        sf->height    = th;
        sf->depth     = 1u;
        sf->mipLevels = 1u;
        sf->format    = GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32;
        sf->aa        = GX2_AA_MODE1X;
        sf->use       = GX2_SURFACE_USE_TEXTURE;
        sf->tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
        GX2CalcSurfaceSizeAndAlignment(sf);
    }
    s_tex2d_256_ready = true;

    memset(&s_st.zero_cbuf_tex, 0, sizeof s_st.zero_cbuf_tex);
    s_st.zero_cbuf_tex.surface = s_tex2d_256_surf[0];
    s_st.zero_cbuf_tex_buf = (uint8_t *)wiiu_mem2_alloc(
        s_st.zero_cbuf_tex.surface.imageSize,
        s_st.zero_cbuf_tex.surface.alignment ? s_st.zero_cbuf_tex.surface.alignment : 256u);
    if (s_st.zero_cbuf_tex_buf) {
        memset(s_st.zero_cbuf_tex_buf, 0, s_st.zero_cbuf_tex.surface.imageSize);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_TEXTURE,
                      s_st.zero_cbuf_tex_buf, s_st.zero_cbuf_tex.surface.imageSize);
        s_st.zero_cbuf_tex.surface.image  = s_st.zero_cbuf_tex_buf;
        s_st.zero_cbuf_tex.viewFirstMip   = 0u;
        s_st.zero_cbuf_tex.viewNumMips    = 1u;
        s_st.zero_cbuf_tex.viewFirstSlice = 0u;
        s_st.zero_cbuf_tex.viewNumSlices  = 1u;
        s_st.zero_cbuf_tex.compMap        = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A);
        gx2_init_texture_regs_tex2d(&s_st.zero_cbuf_tex);
    }

    // 8 static pre-flushed 1280B Little-Endian RScale UBOs for the 8 quantized DRS steps (56.25%..100%).
    // [0]={step,step,0,0}, [1..64]={1,1,1e6,1e6}, [65]={0,0,0,0}: covers 95% of draws with ZERO CPU writes/flushes!
    // Setting s.zw=(1e6,1e6) guarantees uvs_rt never clamps tiled/wrapped UVs > 1.0 at 100% DRS!
    const uint32_t one_f32 = 0x3F800000u;
    const float    big_clamp_f = 1e6f;
    uint32_t       big_f32;
    memcpy(&big_f32, &big_clamp_f, 4);
    for (uint32_t st = 0; st < RSCALE_STEP_COUNT; st++) {
        float *rbuf = (float *)wiiu_mem2_alloc(1280u, GX2_UNIFORM_BLOCK_ALIGNMENT);
        s_st.rscale_step_ubo[st] = rbuf;
        if (rbuf) {
            memset(rbuf, 0, 1280u);
            uint8_t *rb = (uint8_t *)rbuf;
            uint32_t s_bits;
            float sv = s_rscale_steps[st];
            memcpy(&s_bits, &sv, 4);
            le_st32(rb + 0, s_bits);
            le_st32(rb + 4, s_bits);
            for (uint32_t j = 1u; j <= 64u; j++) {
                uint8_t *row = rb + j * 16u;
                le_st32(row +  0, one_f32);
                le_st32(row +  4, one_f32);
                le_st32(row +  8, big_f32);
                le_st32(row + 12, big_f32);
            }
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK, rbuf, 1280u);
        }
    }

    // Persistent 256B zeroed dummy VBO + cached default texture & samplers (B1)
    s_st.dummy_vbo = (uint8_t *)wiiu_mem2_alloc(256u, GX2_VERTEX_BUFFER_ALIGNMENT);
    if (s_st.dummy_vbo) {
        memset(s_st.dummy_vbo, 0, 256u);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, s_st.dummy_vbo, 256u);
    }
    s_st.default_tex     = gx2_default_texture();
    s_st.fb_black_tex    = gx2_get_fallback_texture(GX2_FB_BLACK);
    s_st.default_smp_lin = gx2_default_sampler(true);
    s_st.default_smp_pt  = gx2_default_sampler(false);

    // Fixed-slot double-buffered MEM2 tex2d pools (CB0/FS/VS/GMem, precomputed GX2Texture regs)
    tex2d_pools_init();

    // Reset all caches
    s_ring_cache_gen = 1u;
    memset(s_stage_tex2d_cache, 0, sizeof s_stage_tex2d_cache);
    memset(s_stage_tex2d_rr,    0, sizeof s_stage_tex2d_rr);
    memset(s_gmem_ring_cache,   0, sizeof s_gmem_ring_cache);
    memset(s_gmem_ring_rr,      0, sizeof s_gmem_ring_rr);
    memset(s_cb0_ring_cache,    0, sizeof s_cb0_ring_cache);
    memset(s_cb0_ring_rr,       0, sizeof s_cb0_ring_rr);
    memset(s_tex_id_cache,      0, sizeof s_tex_id_cache);
    memset(s_tex_id_cache_lru,  0, sizeof s_tex_id_cache_lru);
    s_tex_id_cache_gen          = 1u;
    memset(s_smp_resolve_cache, 0, sizeof s_smp_resolve_cache);
    s_smp_cache_gen             = 1u;
    memset(s_pass_rt_cb_cache,  0, sizeof s_pass_rt_cb_cache);
    memset(s_pass_rt_db_cache,  0, sizeof s_pass_rt_db_cache);
    s_pass_rt_cache_gen         = 1u;
    memset(s_simple_baked_dl_cache, 0, sizeof s_simple_baked_dl_cache);
    s_simple_baked_dl_gen       = 1u;
    s_last_smp_low_aniso        = false;
    memset(s_cb1_tex_cache,      0, sizeof s_cb1_tex_cache);
    memset(s_static_tex2d_cache, 0, sizeof s_static_tex2d_cache);
    memset(s_static_tex2d_ht,   -1, sizeof s_static_tex2d_ht);
    memset(s_tex2d_cand,         0, sizeof s_tex2d_cand);
    s_static_tex2d_bytes         = 0u;
    s_static_tex2d_count         = 0u;
    memset(s_vbo_cache,          0, sizeof s_vbo_cache);
    vbo_cache_reset_lists();
    memset(s_vbo_l1,             0, sizeof s_vbo_l1);
    memset(s_vbo_l1_lru,         0, sizeof s_vbo_l1_lru);
    s_vbo_l1_gen      = 1u;
    s_vbo_l1_active   = false;
    memset(s_raw_le_vbo_l1,      0, sizeof s_raw_le_vbo_l1);
    s_raw_le_vbo_l1_gen    = 1u;
    s_raw_le_vbo_l1_active = false;
    memset(s_fetch_mru,          0, sizeof s_fetch_mru);
    memset(s_ibo_cache,        0, sizeof s_ibo_cache);
    s_ibo_mem2_bytes        = 0u;
    s_ibo_fg_bytes          = 0u;
    s_ibo_cache_bytes       = 0u;
    s_ibo_lru_clock         = 0u;
    memset(s_replay_fg_defer, 0, sizeof s_replay_fg_defer);
    s_replay_fg_defer_count = 0u;

    memset(s_zc_ubo_pages,        0, sizeof s_zc_ubo_pages);
    memset(s_page_mut_gen,        0, sizeof s_page_mut_gen);
    memset(s_ring_ubo_occ_4k,     0, sizeof s_ring_ubo_occ_4k);
    s_ring_ubo_occ_dirty_cnt     = 0u;
    s_ring_ubo_occ_overflow      = false;
    memset(s_aux_occ_4k,          0, sizeof s_aux_occ_4k);
    s_aux_occ_dirty_cnt          = 0u;
    s_aux_occ_overflow           = false;
    memset(s_attr_occ_4k,         0, sizeof s_attr_occ_4k);
    s_stage_tex2d_min_p[0]       = UINT32_MAX;
    s_stage_tex2d_min_p[1]       = UINT32_MAX;
    s_stage_tex2d_max_p[0]       = 0u;
    s_stage_tex2d_max_p[1]       = 0u;
    s_gmem_ring_min_p            = UINT32_MAX;
    s_gmem_ring_max_p            = 0u;
    s_static_tex2d_min_p         = UINT32_MAX;
    s_static_tex2d_max_p         = 0u;
    s_gmem_ring_has_entries      = false;
    memset(s_static_ubo_cache,    0, sizeof s_static_ubo_cache);
    memset(s_static_ubo_lru,      0, sizeof s_static_ubo_lru);
    memset(s_static_ubo_cand,     0, sizeof s_static_ubo_cand);
    s_static_ubo_cand_rr         = 0u;
    s_static_ubo_valid_gen       = 1u;
    s_static_ubo_live_cnt        = 0u;
    s_static_ubo_min_addr        = UINT64_MAX;
    s_static_ubo_max_end         = 0ull;
    s_static_ubo_mem             = NULL;
    s_static_ubo_alloc_failed    = false;
    s_cur_mut_gen                = 1u;
    s_attr_cache_gen             = 1u;
    s_upd_dirty_lo               = 0ull;
    s_upd_dirty_hi               = 0ull;
    s_upd_dirty_pending          = false;
    memset(s_coh_zc_entry,        0, sizeof s_coh_zc_entry);
    memset(s_coh_zc_flushed_slab, 0, sizeof s_coh_zc_flushed_slab);
    memset(s_ubo_coh_64k_pages,   0, sizeof s_ubo_coh_64k_pages);
    memset(s_nc_ubo_cache,        0, sizeof s_nc_ubo_cache);
    memset(s_nc_ubo_rr,           0, sizeof s_nc_ubo_rr);
    memset(s_ring_ubo_cache,      0, sizeof s_ring_ubo_cache);
    memset(s_ring_ubo_cold,       0, sizeof s_ring_ubo_cold);
#if RING_UBO_WAYS == 4u
    memset(s_ring_ubo_plru,       0, sizeof s_ring_ubo_plru);
#else
    memset(s_ring_ubo_lru,        0, sizeof s_ring_ubo_lru);
#endif
#ifdef __WIIU__
    memset(s_ubo_slot_prev,       0, sizeof s_ubo_slot_prev);
#endif
    memset(s_settled_clean_attr_bmp, 0, sizeof s_settled_clean_attr_bmp);
    s_settled_clean_attr_any     = false;
    s_st.dgen_epoch_settled      = false;
    s_st.last_clear_ubo_idx      = -1;
    s_st.last_clear_ubo_ptr      = NULL;
    s_st.clear_vbo15_bound       = false;
    s_st.last_clear_bound_ubo    = NULL;
    clear_pipeline_leave();
    s_st.ubo_batch_start         = 0u;
    s_st.ubo_batch_defer_dirty   = false;
    s_safe_mode_snapshot_active  = false;
    s_coh_ban_min_p              = 0xFFFFFFFFu;
    s_coh_ban_max_p              = 0u;
    memset(s_frame_end_ts,        0, sizeof s_frame_end_ts);
    s_retired_ts_cache           = 0;
    s_coh_sub_gen                = 1u;
    memset(s_coh_snap_cache, 0, sizeof s_coh_snap_cache);
    memset(s_coh_snap_rr, 0, sizeof s_coh_snap_rr);
    s_coh_snap_set_mask[0]       = 0u;
    s_coh_snap_set_mask[1]       = 0u;
    s_coh_snap_big_cnt           = 0u;
    s_coh_snap_big_rr            = 0u;
    s_coh_snap_min_addr          = UINT64_MAX;
    s_coh_snap_max_end           = 0ull;
    s_coh_snap_gen               = 1u;
    s_coh_snap_has_entries       = false;
    memset(s_raw_le_dyn, 0, sizeof s_raw_le_dyn);
    s_raw_le_dyn_rr              = 0u;
#ifdef __WIIU__
    s_ring_dirty_sync            = false;
#endif
    s_last_pool_change_gen       = __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE);
    s_drs_halfres_unsafe         = false;
    memset(s_rscale_pass_cache, 0, sizeof s_rscale_pass_cache);
    s_rscale_pass_cache_gen      = 1u;
    s_st.cur_tex_pool_gen_even   = 0xFFFFFFFFu;
    s_st.cur_smp_pool_gen_even   = 0xFFFFFFFFu;
    s_st.tex_pool_quiescent      = false;
    s_st.smp_pool_quiescent      = false;
    refresh_tex_mut_gen();
    s_st.eff_used_streams        = 1u;
    s_st.last_win_origin         = g_nvn_window_origin;
    s_st.ssbo_dirty              = true;
    gx2_replay_invalidate_state_cache();
    s_st.last_gpr_tier           = 0; // Matches static 0x30/0xC8 set once in gx2_device_init_on_owner()
    wiiu_register_mem2_reclaim_cb(15, gx2_replay_reclaim_cb);
    {
        static bool s_wave_q_logged = false;
        if (!s_wave_q_logged) {
            s_wave_q_logged = true;
            LOG("[gx2/hw] wave_q_features: raw_le_cache=1 early_flush=1\n");
        }
    }
}

void gx2_replay_shutdown(void) {
    wiiu_mem2_free(s_st.rscale_slab);
    for (uint32_t i = 0; i < RSCALE_STEP_COUNT; i++) {
        wiiu_mem2_free(s_st.rscale_step_ubo[i]);
    }
    for (uint32_t i = 0; i < CB1_TEX_CACHE_CAP; i++) {
        if (s_cb1_tex_cache[i].used) {
            wiiu_mem2_free(s_cb1_tex_cache[i].mem2_buf);
        }
    }
    memset(s_cb1_tex_cache, 0, sizeof s_cb1_tex_cache);
    for (uint32_t i = 0; i < STATIC_TEX2D_CAP; i++) {
        if (s_static_tex2d_cache[i].mem2_buf) {
            wiiu_mem2_free(s_static_tex2d_cache[i].mem2_buf);
        }
    }
    memset(s_static_tex2d_cache, 0, sizeof s_static_tex2d_cache);
    memset(s_static_tex2d_ht,   -1, sizeof s_static_tex2d_ht);
    memset(s_tex2d_cand,         0, sizeof s_tex2d_cand);
    s_static_tex2d_bytes = 0u;
    s_static_tex2d_count = 0u;
    s_static_tex2d_min_p = UINT32_MAX;
    s_static_tex2d_max_p = 0u;
    memset(s_tex_id_cache,      0, sizeof s_tex_id_cache);
    memset(s_tex_id_cache_lru,  0, sizeof s_tex_id_cache_lru);
    s_tex_id_cache_gen          = 1u;
    memset(s_smp_resolve_cache, 0, sizeof s_smp_resolve_cache);
    s_smp_cache_gen             = 1u;
    memset(s_pass_rt_cb_cache,  0, sizeof s_pass_rt_cb_cache);
    memset(s_pass_rt_db_cache,  0, sizeof s_pass_rt_db_cache);
    s_pass_rt_cache_gen         = 1u;
    memset(s_simple_baked_dl_cache, 0, sizeof s_simple_baked_dl_cache);
    s_simple_baked_dl_gen       = 1u;
    s_last_smp_low_aniso        = false;
    tex2d_pools_shutdown();
    for (uint32_t i = 0; i < VBO_CACHE_CAP; i++) {
        if (s_vbo_cache[i].used) {
            vbo_cache_free_buf(s_vbo_cache[i].buf, s_vbo_cache[i].in_fg, s_vbo_cache[i].fg_epoch);
        }
    }
    memset(s_vbo_cache,  0, sizeof s_vbo_cache);
    vbo_cache_reset_lists();
    memset(s_vbo_l1,     0, sizeof s_vbo_l1);
    memset(s_vbo_l1_lru, 0, sizeof s_vbo_l1_lru);
    s_vbo_l1_gen    = 1u;
    s_vbo_l1_active = false;
    memset(s_raw_le_vbo_l1, 0, sizeof s_raw_le_vbo_l1);
    s_raw_le_vbo_l1_gen    = 1u;
    s_raw_le_vbo_l1_active = false;
    memset(s_fetch_mru, 0, sizeof s_fetch_mru);
    for (uint32_t i = 0; i < IBO_CACHE_CAP; i++) {
        if (s_ibo_cache[i].used) {
            vbo_cache_free_buf(s_ibo_cache[i].buf, s_ibo_cache[i].in_fg, s_ibo_cache[i].fg_epoch);
        }
    }
    memset(s_ibo_cache, 0, sizeof s_ibo_cache);
    s_ibo_mem2_bytes  = 0u;
    s_ibo_fg_bytes    = 0u;
    s_ibo_cache_bytes = 0u;
    s_ibo_lru_clock   = 0u;
    replay_fg_defer_reap_now((OSTime)INT64_MAX, true);
    memset(s_raw_le_dyn, 0, sizeof s_raw_le_dyn);
    s_raw_le_dyn_rr   = 0u;
#ifdef __WIIU__
    s_ring_dirty_sync = false;
#endif

    wiiu_mem2_free(s_st.ubo_ring);
    wiiu_mem2_free(s_st.zero_ubo);
    wiiu_mem2_free(s_st.clear_color_ubo_pool);
    wiiu_mem2_free(s_st.zero_cb0);
    wiiu_mem2_free(s_st.zero_cbuf_tex_buf);
    wiiu_mem2_free(s_st.dummy_vbo);
    static_ubo_invalidate_all(true);
#ifdef __WIIU__
    wiiu_mem2_free(s_static_ubo_mem);
#endif
    s_static_ubo_mem          = NULL;
    s_static_ubo_alloc_failed = false;
    memset(s_static_ubo_cache,    0, sizeof s_static_ubo_cache);
    memset(s_static_ubo_lru,      0, sizeof s_static_ubo_lru);
    memset(s_static_ubo_cand,     0, sizeof s_static_ubo_cand);
    ring_ubo_occ_clear();
    memset(s_clean_rts,           0, sizeof s_clean_rts);
    memset(s_clean_rt_mip_mask,   0, sizeof s_clean_rt_mip_mask);
    s_clean_rt_cnt = 0u;
    s_clean_rt_rr  = 0u;
    simple_baked_dl_cache_invalidate();
    memset(&s_st, 0, sizeof s_st);
}

void gx2_replay_on_gpu_sync(void) {
    if (__builtin_expect(s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db, 0)) {
        materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    }
    gx2_replay_flush_staged_cpu_to_gpu();
    if (__builtin_expect(s_replay_fg_defer_count != 0u, 0)) {
        replay_fg_defer_reap_now(g_gx2.initialized ? GX2GetRetiredTimeStamp() : (OSTime)INT64_MAX, false);
    }
    ring_caches_invalidate();
    static_ubo_invalidate_all(true);
    simple_baked_dl_cache_invalidate();
    settled_clean_attr_invalidate();
    clear_pipeline_leave();
    memset(s_nc_ubo_cache, 0, sizeof s_nc_ubo_cache);
    memset(s_st.last_ubo, 0, sizeof s_st.last_ubo);
    s_st.last_ubo_live_mask[0]   = 0u;
    s_st.last_ubo_live_mask[1]   = 0u;
    s_st.last_ubo_noncoh_mask[0] = 0u;
    s_st.last_ubo_noncoh_mask[1] = 0u;
    memset(s_st.last_vbo, 0, sizeof s_st.last_vbo);
    s_st.last_vbo_live_mask      = 0u;
    s_st.last_vbo_noncoh_mask    = 0u;
    s_last_sub_global_dgen       = 0u;
    s_dgen_settled_epoch         = 0u;
    s_dgen_epoch_ref_gd          = 0u;
    s_sub_nonattr_upd_bumps      = 0u;
    s_sub_had_attr_mut           = false;
    s_dgen_epoch_armed           = false;
    s_last_sub_local_noncoh_gen  = 0u;
    memset(s_st.last_tex, 0, sizeof s_st.last_tex);
    memset(s_st.last_smp, 0, sizeof s_st.last_smp);
    memset(s_st.last_tex_slot, 0, sizeof s_st.last_tex_slot);
#ifdef __WIIU__
    tex_fast_l1_clear_all();
    memset(s_ubo_slot_prev, 0, sizeof s_ubo_slot_prev);
#endif
    s_st.rt_bound_tex_mask[0] = 0u;
    s_st.rt_bound_tex_mask[1] = 0u;
    memset(s_st.last_tex2d, 0, sizeof s_st.last_tex2d);
    s_st.last_ibo_ptr  = NULL;
    s_st.last_ibo_addr = 0ull;
    reset_pass_clear_tracking();
    clean_attr_cache_invalidate();
    memset(s_zc_ubo_pages, 0, sizeof s_zc_ubo_pages);
    zc_repopulate_live_ubo_pages();
    sync_draw_slow_flags();
}

// A draw can retain bindings from any half written earlier in the SAME frame.
// Fence ONLY halves actually touched in this frame (ubo_frame_used_mask | (1<<cur_half)):
// this protects late reads of earlier halves in the same frame WITHOUT clobbering next_half's
// 2-frames-old timestamp when next_half was not yet used this frame (eliminates 2x synchronous
// GX2DrawDone drains on every wrap!).
static OSTime ubo_ring_record_fence(bool cross_half_reads) {
    gx2_replay_flush_staged_cpu_to_gpu();
    GX2Flush();
    OSTime ts = GX2GetLastSubmittedTimeStamp();
    uint32_t cur_bit = 1u << s_st.ubo_ring_half;
    uint32_t mask = cross_half_reads ? (s_st.ubo_frame_used_mask | cur_bit) : cur_bit;
    for (uint32_t i = 0u; i < UBO_RING_SLOTS; i++) {
        if (mask & (1u << i)) s_st.ubo_half_ts[i] = ts;
    }
    return ts;
}

static void ubo_ring_wait_reuse(uint32_t next_half) {
    OSTime target_ts = s_st.ubo_half_ts[next_half];
    // A never-written half has no GPU readers and needs no retirement wait.
    if (s_st.ubo_half_hwm[next_half] > 0u && target_ts > 0 &&
        GX2GetRetiredTimeStamp() < target_ts) {
        uint64_t tw0 = wiiu_time_ns();
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
        (void)gx2_wait_timestamp_bounded((uint64_t)target_ts, GX2_WAIT_TS_DEFAULT_NS,
                                         GX2_WAIT_SITE_UBO_RING);
#else
        GX2WaitTimeStamp(target_ts);
#endif
        uint64_t dt = wiiu_time_ns() - tw0;
        g_gx2.flip_wait_ns += dt;
        s_ring_reuse_wait_ns += dt;
        s_ring_reuse_waits++;
    }
}

void gx2_replay_flip_ubo_ring(void) {
    if (__builtin_expect(s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db, 0)) {
        materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    }
    clear_pipeline_leave();
    if (!s_st.ubo_ring || !s_st.ubo_ring_half_cap) return;
    gx2_replay_flush_staged_cpu_to_gpu();
    uint32_t cur_half = s_st.ubo_ring_half;
    if (s_st.ubo_ring_pos > s_st.ubo_half_hwm[cur_half]) {
        s_st.ubo_half_hwm[cur_half] = s_st.ubo_ring_pos;
    }
    // Frame boundaries clear all ring bindings on slot flip; fence all halves touched this frame
    // when wraps occurred, or just cur_half otherwise, so reuse waits safely without extra stalls.
    OSTime finished_ts = ubo_ring_record_fence(g_gx2.frame_ubo_wraps != 0u);
    uint64_t cur_fc = g_gx2.frame_count;
    g_gx2.frame_end_id[cur_fc & 7ull] = cur_fc;
    g_gx2.frame_end_ts[cur_fc & 7ull] = finished_ts;
    uint32_t cur_fid = (uint32_t)(cur_fc + 1ull);
    s_frame_end_ts[cur_fid & 3u] = finished_ts;
    uint32_t next_half = (cur_half + 1u) % UBO_RING_SLOTS;
    ubo_ring_wait_reuse(next_half);
    s_st.ubo_ring_half = next_half;
    s_st.ubo_frame_used_mask = 0u;
    uint32_t prev_hwm = s_st.ubo_half_hwm[next_half];
    if (prev_hwm > 0u) {
        uint32_t inval_sz = (prev_hwm + 255u) & ~255u;
        if (inval_sz > s_st.ubo_ring_half_cap) inval_sz = s_st.ubo_ring_half_cap;
        uint8_t *next_base = s_st.ubo_ring + (size_t)next_half * s_st.ubo_ring_half_cap;
#if GX2_PROF && GX2_PROF_SUBDRAW
        uint64_t _tui0 = prof_now();
#endif
        // Once-per-recycled-half GPU invalidate (NO CPU flush on real Wii U; paired with DCStoreRange
        // in ubo_ring_flush_dirty_fast(). On Cemu, invalidate recycled half range in Vulkan buffer cache).
        GX2Invalidate(g_gx2_is_real_wiiu
                      ? (GX2InvalidateMode)(GX2_INVALIDATE_MODE_UNIFORM_BLOCK |
                                            GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER)
                      : (GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU |
                                            GX2_INVALIDATE_MODE_UNIFORM_BLOCK |
                                            GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER),
                      next_base, inval_sz);
#if GX2_PROF
        s_prof.ubo_inval_calls++;
#if GX2_PROF_SUBDRAW
        s_prof.ubo_inval_ns += prof_now() - _tui0;
#endif
#endif
    }
    s_st.ubo_half_hwm[next_half] = 0u;
    s_st.mid_flush_count         = 0u;
    s_st.mid_flush_last_draws    = 0u;
    s_st.mid_flush_last_passes   = 0u;
    s_st.mid_flush_last_ns       = 0ull;
#if GX2_PROF
    if (s_st.ubo_ring_pos >= s_ubo_frame_start_pos) {
        s_prof.ring_bytes_frame += (s_st.ubo_ring_pos - s_ubo_frame_start_pos);
    } else {
        s_prof.ring_bytes_frame += s_st.ubo_ring_pos;
    }
    prof_on_frame_end(g_gx2.frame_count);
    s_ubo_frame_start_pos     = 0u;
#endif
    s_st.ubo_ring_pos         = 0u;
    s_st.ubo_ring_dirty_start = 0xFFFFFFFFu;
    s_st.ubo_ring_dirty_end   = 0u;
    s_st.ubo_ring_dirty_modes = 0u;
    s_st.ubo_frame_used_mask  = 0u;
    tex2d_pools_end_frame(finished_ts);
    if (__builtin_expect(s_replay_fg_defer_count != 0u, 0)) {
        replay_fg_defer_reap_now(GX2GetRetiredTimeStamp(), false);
    }
    ubo_ring_caches_invalidate();
    rscale_pass_cache_invalidate();
    simple_baked_dl_cache_invalidate();
    // Surgical frame-flip invalidation: clear ubo_ring-backed and non-static guest-backed slots;
    // preserve immutable static MEM2 UBO bindings (zero_ubo, zero_cb0, cb1_raw, rscale_step_ubo)
    // AND preserve Persistent Static-UBO MEM2 ptr/size across frames (clearing guest_src so the new
    // frame always re-validates dgen/mut_gen/fp before pointer-equal GX2Set*UniformBlock elision!).
    const uintptr_t ring_lo   = (uintptr_t)s_st.ubo_ring;
    const uintptr_t ring_hi   = ring_lo + (uintptr_t)UBO_RING_SLOTS * (uintptr_t)s_st.ubo_ring_half_cap;
    const uintptr_t static_lo = (uintptr_t)s_static_ubo_mem;
    const uintptr_t static_hi = s_static_ubo_mem
                              ? (static_lo + (uintptr_t)(STATIC_UBO_CAP * STATIC_UBO_SLOT_BYTES))
                              : 0u;
    for (int st = 0; st < 2; st++) {
        for (int sl = 0; sl < 16; sl++) {
            uintptr_t up = (uintptr_t)s_st.last_ubo[st][sl].ptr;
            if (s_static_ubo_mem && up >= static_lo && up < static_hi) {
                s_st.last_ubo[st][sl].guest_src  = NULL;
                s_st.last_ubo[st][sl].guest_sz   = 0u;
                s_st.last_ubo[st][sl].guest_dgen = 0u;
                s_st.last_ubo[st][sl].guest_coh  = false;
                s_st.last_ubo_live_mask[st]     &= (uint16_t)~(1u << sl);
                s_st.last_ubo_noncoh_mask[st]   &= (uint16_t)~(1u << sl);
            } else if (s_st.last_ubo[st][sl].guest_src != NULL || (up >= ring_lo && up < ring_hi)) {
                s_st.last_ubo[st][sl].ptr        = NULL;
                s_st.last_ubo[st][sl].size       = 0u;
                s_st.last_ubo[st][sl].guest_src  = NULL;
                s_st.last_ubo[st][sl].guest_sz   = 0u;
                s_st.last_ubo[st][sl].guest_dgen = 0u;
                s_st.last_ubo[st][sl].guest_coh  = false;
                s_st.last_ubo_live_mask[st]     &= (uint16_t)~(1u << sl);
                s_st.last_ubo_noncoh_mask[st]   &= (uint16_t)~(1u << sl);
            }
        }
    }
    for (int s = 0; s < 16; s++) {
        uintptr_t vp = (uintptr_t)s_st.last_vbo[s].ptr;
        if ((vp >= ring_lo && vp < ring_hi) || s_st.last_vbo[s].is_coh) {
            s_st.last_vbo[s].ptr        = NULL;
            s_st.last_vbo[s].size       = 0u;
            s_st.last_vbo[s].stride     = 0u;
            s_st.last_vbo[s].guest_addr = 0ull;
            s_st.last_vbo[s].guest_size = 0ull;
            s_st.last_vbo[s].swap_sig   = 0ull;
            s_st.last_vbo[s].dirty_gen  = 0u;
            s_st.last_vbo[s].is_coh     = false;
            s_st.last_vbo_live_mask    &= (uint16_t)~(1u << s);
            s_st.last_vbo_noncoh_mask  &= (uint16_t)~(1u << s);
        }
    }
    s_st.last_ibo_addr = 0ull;
    // Wave Q11 1A + Q12: Force fresh per-unit handle re-validation once per frame (zero stale textures
    // across frame boundaries) while keeping last_tex[]/last_smp[]/last_tex_slot[].tb intact so
    // hardware GX2Set*Texture/Sampler calls still elide when the resolved texture/sampler matches!
    for (int st = 0; st < 2; st++) {
        for (int u = 0; u < 16; u++) {
            s_st.last_tex_slot[st][u].handle  = 0ull;
            s_st.last_tex_slot[st][u].fast_ok = 0u;
        }
    }
#ifdef __WIIU__
    tex_fast_l1_clear_all();
#endif
    reset_pass_clear_tracking();
    clean_attr_cache_invalidate();
    // Reset 4 KiB COH_ENT_PACK(3u, 0u) page bans on scene transition (low-draw loading streak -> 3D scene)
    // so recycled static/multi-buffered UBO pages regain zero-copy across scene changes!
    {
        static uint32_t s_low_draw_streak = 0u;
        if (g_gx2.frame_draws < 48u) {
            if (s_low_draw_streak < 16u) s_low_draw_streak++;
        } else if (g_gx2.frame_draws >= 100u) {
            if (s_low_draw_streak >= 8u) {
                coh_zc_reset_bans();
                // Trim dead prior-scene VBOs (>= 120f idle) so Title/loading VBOs don't squat across scenes.
                ReplayTrimReq sc_trim = { 0u, 120ull };
                gx2_replay_trim_mem2_on_owner(&sc_trim);
            }
            s_low_draw_streak = 0u;
        }
    }
    if (GX2GetRetiredTimeStamp() >= finished_ts) {
        memset(s_nc_ubo_cache, 0, sizeof s_nc_ubo_cache);
        memset(s_zc_ubo_pages, 0, sizeof s_zc_ubo_pages);
        zc_repopulate_live_ubo_pages();
    }
    static uint32_t ring_diag_logs;
    if (g_gx2.frame_ubo_wraps != 0u &&
        (ring_diag_logs < 8u || (g_gx2.frame_count % 120u) == 0u)) {
        ring_diag_logs++;
        LOG("[gx2/ring] frame=%llu wraps=%u reuse_waits=%u wait_us=%llu\n",
            (unsigned long long)g_gx2.frame_count, g_gx2.frame_ubo_wraps,
            s_ring_reuse_waits, (unsigned long long)(s_ring_reuse_wait_ns / 1000ull));
    }
    s_ring_reuse_wait_ns = 0u;
    s_ring_reuse_waits = 0u;
    if ((g_gx2.frame_count % 60u) == 0u && (s_vbo_hits + s_vbo_misses) > 0u) {
        uint32_t mem2_cap_kb = (g_gx2_is_real_wiiu ? raw_le_vbo_effective_cap_bytes() : VBO_CACHE_MAX_BYTES) >> 10;
        uint32_t fg_cap_kb   = (uint32_t)(vbo_cache_fg_cap_bytes() >> 10);
        uint32_t total_kb    = (uint32_t)((s_vbo_mem2_bytes + s_vbo_fg_bytes) >> 10);
        uint32_t cap_kb      = (fg_cap_kb > 0u) ? fg_cap_kb : mem2_cap_kb;
        LOG("[gx2/vbo] cache=%u KiB hits=%u misses=%u evicts=%u cap=%u KiB fg=%uK/%uK mem2=%uK\n",
            (unsigned)total_kb, s_vbo_hits, s_vbo_misses, s_vbo_evicts, (unsigned)cap_kb,
            (unsigned)(s_vbo_fg_bytes >> 10), (unsigned)fg_cap_kb,
            (unsigned)(s_vbo_mem2_bytes >> 10));
        s_vbo_hits = s_vbo_misses = s_vbo_evicts = 0u;
    }
    static uint32_t s_tex2d_wrap_diag_logs;
    if (s_tex2d_wrap_count != 0u || (g_gx2.frame_count % 60u) == 0u) {
        bool is_60f = ((g_gx2.frame_count % 60u) == 0u);
        if (is_60f || s_tex2d_wrap_diag_logs < 8u) {
            if (s_tex2d_wrap_count != 0u) {
                s_tex2d_wrap_diag_logs++;
                static const char *const k_pool_names[4] = { "cb0", "fs", "vs", "gmem" };
                static const char *const k_tier_names[TEX2D_TIER_COUNT] = { "xs", "s", "m", "l", "xl", "xs_ext" };
                Tex2dPool *pools_diag[4] = {
                    &s_cb0_tex2d_pool, &s_fs_tex2d_pool, &s_vs_tex2d_pool, &s_gmem_tex2d_pool
                };
                char detail[200];
                int pos = 0;
                detail[0] = '\0';
                for (uint32_t pi = 0u; pi < 4u; pi++) {
                    for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
                        uint32_t cnt = s_tex2d_wrap_by_tier[pi][ti];
                        if (cnt != 0u && pos < (int)(sizeof detail) - 32) {
                            uint32_t pk = pools_diag[pi]->tiers[ti].peak_frame_allocs;
                            int n = snprintf(detail + pos, sizeof detail - (size_t)pos,
                                             "%s%s:%s=%u(pk=%u)", pos ? " " : "",
                                             k_pool_names[pi], k_tier_names[ti], cnt, pk);
                            if (n > 0) {
                                if ((size_t)pos + (size_t)n < sizeof detail) pos += n;
                                else pos = (int)(sizeof detail) - 1;
                            }
                        }
                    }
                }
                LOG("[gx2/tex2d] frame=%llu t2w=%u (%s) hwm(cb0=%u/%u fs=%u/%u,%u/%u,%u/%u vs=%u/%u,%u/%u,%u/%u gmem=%u/%u,%u/%u,%u/%u,%u/%u,%u/%u)\n",
                    (unsigned long long)g_gx2.frame_count, s_tex2d_wrap_count, detail,
                    s_cb0_tex2d_pool.tiers[0].peak_frame_allocs,  CB0_POOL_XS_CAP,
                    s_fs_tex2d_pool.tiers[0].peak_frame_allocs,   FS_POOL_XS_CAP,
                    s_fs_tex2d_pool.tiers[1].peak_frame_allocs,   FS_POOL_S_CAP,
                    s_fs_tex2d_pool.tiers[2].peak_frame_allocs,   FS_POOL_M_CAP,
                    s_vs_tex2d_pool.tiers[0].peak_frame_allocs,   VS_POOL_XS_CAP,
                    s_vs_tex2d_pool.tiers[1].peak_frame_allocs,   VS_POOL_S_CAP,
                    s_vs_tex2d_pool.tiers[2].peak_frame_allocs,   VS_POOL_M_CAP,
                    s_gmem_tex2d_pool.tiers[0].peak_frame_allocs, GMEM_POOL_XS_CAP,
                    s_gmem_tex2d_pool.tiers[1].peak_frame_allocs, GMEM_POOL_S_CAP,
                    s_gmem_tex2d_pool.tiers[2].peak_frame_allocs, GMEM_POOL_M_CAP,
                    s_gmem_tex2d_pool.tiers[3].peak_frame_allocs, GMEM_POOL_L_CAP,
                    s_gmem_tex2d_pool.tiers[4].peak_frame_allocs, GMEM_POOL_XL_CAP);
                memset(s_tex2d_wrap_by_tier, 0, sizeof s_tex2d_wrap_by_tier);
            } else {
                LOG("[gx2/tex2d] frame=%llu t2w=0 hwm(cb0=%u/%u fs=%u/%u,%u/%u,%u/%u vs=%u/%u,%u/%u,%u/%u gmem=%u/%u,%u/%u,%u/%u,%u/%u,%u/%u)\n",
                    (unsigned long long)g_gx2.frame_count,
                    s_cb0_tex2d_pool.tiers[0].peak_frame_allocs,  CB0_POOL_XS_CAP,
                    s_fs_tex2d_pool.tiers[0].peak_frame_allocs,   FS_POOL_XS_CAP,
                    s_fs_tex2d_pool.tiers[1].peak_frame_allocs,   FS_POOL_S_CAP,
                    s_fs_tex2d_pool.tiers[2].peak_frame_allocs,   FS_POOL_M_CAP,
                    s_vs_tex2d_pool.tiers[0].peak_frame_allocs,   VS_POOL_XS_CAP,
                    s_vs_tex2d_pool.tiers[1].peak_frame_allocs,   VS_POOL_S_CAP,
                    s_vs_tex2d_pool.tiers[2].peak_frame_allocs,   VS_POOL_M_CAP,
                    s_gmem_tex2d_pool.tiers[0].peak_frame_allocs, GMEM_POOL_XS_CAP,
                    s_gmem_tex2d_pool.tiers[1].peak_frame_allocs, GMEM_POOL_S_CAP,
                    s_gmem_tex2d_pool.tiers[2].peak_frame_allocs, GMEM_POOL_M_CAP,
                    s_gmem_tex2d_pool.tiers[3].peak_frame_allocs, GMEM_POOL_L_CAP,
                    s_gmem_tex2d_pool.tiers[4].peak_frame_allocs, GMEM_POOL_XL_CAP);
            }
            s_tex2d_wrap_count = 0u;
            if (is_60f) {
                Tex2dPool *pools_hwm[4] = {
                    &s_cb0_tex2d_pool, &s_fs_tex2d_pool, &s_vs_tex2d_pool, &s_gmem_tex2d_pool
                };
                for (uint32_t pi = 0u; pi < 4u; pi++) {
                    for (uint32_t ti = 0u; ti < TEX2D_TIER_COUNT; ti++) {
                        pools_hwm[pi]->tiers[ti].peak_hwm = 0u;
                        pools_hwm[pi]->tiers[ti].peak_frame_allocs = 0u;
                    }
                }
            }
        }
    }
}

static inline bool is_image_bound_in_last_tex(const void *img) {
    if (!img) return false;
    uint32_t m0 = s_st.rt_bound_tex_mask[0];
    uint32_t m1 = s_st.rt_bound_tex_mask[1];
    if (__builtin_expect((m0 | m1) == 0u, 1)) return false;
    uint32_t masks[2] = { m0, m1 };
    for (int st = 0; st < 2; st++) {
        uint32_t m = masks[st];
        while (m) {
            int u = __builtin_ctz(m);
            m &= m - 1u;
            if (s_st.last_tex[st][u] && s_st.last_tex[st][u]->surface.image == img) {
                return true;
            }
        }
    }
    return false;
}

static inline void invalidate_last_tex_for_image(const void *img) {
    if (!img) return;
    uint32_t m0 = s_st.rt_bound_tex_mask[0];
    uint32_t m1 = s_st.rt_bound_tex_mask[1];
    if (__builtin_expect((m0 | m1) == 0u, 1)) return;
    uint32_t masks[2] = { m0, m1 };
    for (int st = 0; st < 2; st++) {
        uint32_t m = masks[st];
        while (m) {
            int u = __builtin_ctz(m);
            m &= m - 1u;
            if (s_st.last_tex[st][u] && s_st.last_tex[st][u]->surface.image == img) {
                uint8_t gsl = s_st.last_tex_slot[st][u].guest_slot;
                s_st.last_tex[st][u]                 = NULL;
                s_st.last_tex_slot[st][u].handle     = 0ull;
                s_st.last_tex_slot[st][u].tb         = NULL;
                s_st.last_tex_slot[st][u].guest_slot = 0xFFu;
#ifdef __WIIU__
                s_st.last_tex_slot[st][u].fast_ok    = 0u;
                tex_fast_l1_clear_unit(st, (uint32_t)u);
#endif
                s_st.last_tex2d[st][u].src           = NULL;
                s_st.rt_bound_tex_mask[st]          &= ~(1u << u);
                if (gsl < 32u) {
                    s_st.dirty_tex_mask[st] |= (1u << gsl);
                } else {
                    s_st.dirty_tex_mask[st]  = 0xFFFFFFFFu;
                }
            }
        }
    }
}

void gx2_replay_end_active_pass(void) {
    // Materialize any deferred color/depth clears BEFORE leaving the pass (covers clear-only passes
    // and mid-pass transitions into copy/upload/expand/dispatch/present).
    if (__builtin_expect(s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db, 0)) {
        materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    }
    // Wave T2: Preserve s_st.pending_rt_bind across gx2_replay_end_active_pass()!
    // Pre-draw / mid-pass ops (e.g. CMD_COPY_BUFFER_TO_TEXTURE in MovieMgr::draw uploading NV12
    // Y/UV planes before the clr==0 draw in cOpeningMovie, CMD_COPY_TEXTURE_TO_TEXTURE, etc.) end
    // any active HW pass WITHOUT changing NVN's bound render targets. Wiping pending_rt_bind here
    // dropped RT_Movie before ensure_pending_rt_bound_cold() ever bound it! Only clear
    // pending_rt_next_p so it never dangles across a command buffer; handle_set_render_targets()
    // explicitly clears pending_rt_bind before unpacking a new RT record.
    // Also preserve s_st.targets_dirty so any pending HW target reassertion (e.g. MRT tri-clear
    // inside materialize_pending_clears() or ensure_pending_rt_bound_cold()) is never lost;
    // handle_set_render_targets() resets targets_dirty for the incoming pass.
    s_st.pending_rt_next_p = NULL;
    // Lazy CB/DB->TEX invalidation + cross-pass FF/VP preservation:
    // - Do NOT emit eager GX2Invalidate(CB/DB|TEXTURE) here (cuts 30-40 GPU SURFACE_SYNC packets/frame!);
    //   instead cb_inval_dirty / db_inval_dirty flush lazily on first sample, copy, or present!
    // - Only invalidate last_tex slots that alias a just-written RT image, and preserve DIRTY_FF_* /
    //   vp_cached / scissor_cached across passes when !g_gx2.ctx_dirty!
    s_st.pass_drs_applied = false;
    if (!g_gx2.in_render_pass) {
#if GX2_PROF
        s_st.pass_prof_draws       = 0u;
        s_st.pass_prof_depth_draws = 0u;
        s_st.pass_prof_ns          = 0ull;
        s_st.pass_prof_depth_ns    = 0ull;
#endif
        s_st.pass_drew_any        = false;
        s_st.pass_cb_marked_dirty = false;
        s_st.pass_db_marked_dirty = false;
        s_st.pass_rt_dirty_done   = false;
        sync_draw_slow_flags();
        return;
    }
#if GX2_PROF
    if (s_st.pass_prof_draws != 0u || s_st.pass_prof_depth_draws != 0u) {
        uint32_t pw = 0u, ph = 0u, pfmt = 0u;
        if (s_st.rt_count > 0 && s_st.bound_cb[0]) {
            pw = s_st.bound_cb[0]->surface.width  >> s_st.bound_cb[0]->viewMip;
            ph = s_st.bound_cb[0]->surface.height >> s_st.bound_cb[0]->viewMip;
            pfmt = s_st.rt_color[0] ? s_st.rt_color[0]->format : 0u;
        } else if (s_st.bound_db) {
            pw = s_st.bound_db->surface.width  >> s_st.bound_db->viewMip;
            ph = s_st.bound_db->surface.height >> s_st.bound_db->viewMip;
            pfmt = s_st.rt_depth ? s_st.rt_depth->format : 0u;
        }
        if (s_st.pass_prof_draws != 0u) {
            prof_record_pass_n((uint32_t)s_st.rt_count, pw, ph, pfmt, 0u,
                               s_st.pass_prof_draws, s_st.pass_prof_ns);
            s_st.pass_prof_draws = 0u;
            s_st.pass_prof_ns    = 0ull;
        }
        if (s_st.pass_prof_depth_draws != 0u) {
            prof_record_pass_n((uint32_t)s_st.rt_count, pw, ph, pfmt, 1u,
                               s_st.pass_prof_depth_draws, s_st.pass_prof_depth_ns);
            s_st.pass_prof_depth_draws = 0u;
            s_st.pass_prof_depth_ns    = 0ull;
        }
    }
#endif
    if (s_st.pass_drew_any) {
        for (int i = 0; i < s_st.rt_count; i++) {
            if (s_st.bound_cb[i] && s_st.bound_cb[i]->surface.image) {
                Gx2TexBackend *cb_be = (s_st.rt_color[i] && s_st.rt_color[i]->backend)
                                     ? (Gx2TexBackend *)s_st.rt_color[i]->backend : NULL;
                if (!cb_be) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  s_st.bound_cb[i]->surface.image, s_st.bound_cb[i]->surface.imageSize);
                }
                invalidate_last_tex_for_image(s_st.bound_cb[i]->surface.image);
            }
        }
        if (s_st.bound_db && s_st.bound_db->surface.image) {
            Gx2TexBackend *db_be = (s_st.rt_depth && s_st.rt_depth->backend)
                                 ? (Gx2TexBackend *)s_st.rt_depth->backend : NULL;
            if (!db_be) {
                GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                              s_st.bound_db->surface.image, s_st.bound_db->surface.imageSize);
            }
            invalidate_last_tex_for_image(s_st.bound_db->surface.image);
        }
        // Wave T: Pass-boundary safety flush:
        // - Cemu (!g_gx2_is_real_wiiu): flush any pending dirty ubo_ring or tex2d_pools at pass
        //   boundaries (restores v9 parity so consecutive passes never sample stale UBOs/tex2d;
        //   skipped automatically when gx2_replay_flush_staged_before_draw() already flushed).
        // - Real Wii U (g_gx2_is_real_wiiu): flush only when dirty ubo_ring >= 256 KiB (0 overhead on Island).
        if (s_coalesce_staged_dcstore) {
            bool ubo_dirty = (s_st.ubo_ring_dirty_start != 0xFFFFFFFFu &&
                              s_st.ubo_ring_dirty_end > s_st.ubo_ring_dirty_start);
            if ((!g_gx2_is_real_wiiu && (ubo_dirty || s_tex2d_dirty_pool_mask != 0u)) ||
                (ubo_dirty && (s_st.ubo_ring_dirty_end - s_st.ubo_ring_dirty_start) >= (256u << 10))) {
                gx2_replay_flush_staged_cpu_to_gpu();
            }
        }
        // Safe-mode L3: flush GPU pipeline cleanly at pass boundaries (zero overhead at L0..L2).
        if (__builtin_expect(gx2_safe_mode_level() >= GPU_SAFE_L3_SERIAL_DRAW, 0)) {
            gx2_replay_flush_staged_cpu_to_gpu();
            GX2Flush();
        }
    }
    s_st.pass_drew_any        = false;
    s_st.pass_cb_marked_dirty = false;
    s_st.pass_db_marked_dirty = false;
    s_st.pass_rt_dirty_done   = false;
    g_gx2.in_render_pass      = false;
    sync_draw_slow_flags();
}

// ================================================================== NVN -> GX2 enum helpers
static GX2BlendMode map_blend_factor(uint8_t f) {
    switch (f) {
    case 1:    return GX2_BLEND_MODE_ZERO;
    case 2:    return GX2_BLEND_MODE_ONE;
    case 3:    return GX2_BLEND_MODE_SRC_COLOR;
    case 4:    return GX2_BLEND_MODE_INV_SRC_COLOR;
    case 5:    return GX2_BLEND_MODE_SRC_ALPHA;
    case 6:    return GX2_BLEND_MODE_INV_SRC_ALPHA;
    case 7:    return GX2_BLEND_MODE_DST_ALPHA;
    case 8:    return GX2_BLEND_MODE_INV_DST_ALPHA;
    case 9:    return GX2_BLEND_MODE_DST_COLOR;
    case 10:   return GX2_BLEND_MODE_INV_DST_COLOR;
    case 11:   return GX2_BLEND_MODE_SRC_ALPHA_SAT;
    case 0x10: return GX2_BLEND_MODE_SRC1_COLOR;
    case 0x11: return GX2_BLEND_MODE_INV_SRC1_COLOR;
    case 0x12: return GX2_BLEND_MODE_SRC1_ALPHA;
    case 0x13: return GX2_BLEND_MODE_INV_SRC1_ALPHA;
    case 0x61: return GX2_BLEND_MODE_BLEND_FACTOR;
    case 0x62: return GX2_BLEND_MODE_INV_BLEND_FACTOR;
    case 0x63: return GX2_BLEND_MODE_CONSTANT_ALPHA;
    case 0x64: return GX2_BLEND_MODE_INV_CONSTANT_ALPHA;
    default:   return GX2_BLEND_MODE_ONE;
    }
}

static GX2BlendCombineMode map_blend_op(uint8_t e) {
    switch (e) {
    case 2:  return GX2_BLEND_COMBINE_MODE_SUB;
    case 3:  return GX2_BLEND_COMBINE_MODE_REV_SUB;
    case 4:  return GX2_BLEND_COMBINE_MODE_MIN;
    case 5:  return GX2_BLEND_COMBINE_MODE_MAX;
    default: return GX2_BLEND_COMBINE_MODE_ADD;
    }
}

static GX2CompareFunction map_compare(uint8_t f) {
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

static GX2StencilFunction map_stencil(uint8_t o) {
    switch (o) {
    case 2:  return GX2_STENCIL_FUNCTION_ZERO;
    case 3:  return GX2_STENCIL_FUNCTION_REPLACE;
    case 4:  return GX2_STENCIL_FUNCTION_INCR_CLAMP;
    case 5:  return GX2_STENCIL_FUNCTION_DECR_CLAMP;
    case 6:  return GX2_STENCIL_FUNCTION_INV;
    case 7:  return GX2_STENCIL_FUNCTION_INCR_WRAP;
    case 8:  return GX2_STENCIL_FUNCTION_DECR_WRAP;
    default: return GX2_STENCIL_FUNCTION_KEEP;
    }
}

static inline GX2PrimitiveMode map_primitive(uint32_t mode) {
    static const GX2PrimitiveMode s_prim_lut[9] = {
        GX2_PRIMITIVE_MODE_POINTS,
        GX2_PRIMITIVE_MODE_LINES,
        GX2_PRIMITIVE_MODE_LINE_LOOP,
        GX2_PRIMITIVE_MODE_LINE_STRIP,
        GX2_PRIMITIVE_MODE_TRIANGLES,
        GX2_PRIMITIVE_MODE_TRIANGLE_STRIP,
        GX2_PRIMITIVE_MODE_TRIANGLE_FAN,
        GX2_PRIMITIVE_MODE_QUADS,
        GX2_PRIMITIVE_MODE_QUAD_STRIP,
    };
    return __builtin_expect(mode < 9u, 1) ? s_prim_lut[mode] : GX2_PRIMITIVE_MODE_TRIANGLES;
}

// ================================================================== Render target & viewport re-assertion
// Fast cached shader lookup (zero disk I/O): returns already-materialized Gx2ShaderProg* or NULL.
static inline Gx2ShaderProg *shader_peek_cached(const NvnProgram *prog, bool depth_only) {
    if (!prog) return NULL;
    uint32_t key_flags = 0u;
    if (g_nvn_window_origin == 0u) key_flags |= SHADER_PAK_FLAG_FLIP_Y;
    if (g_nvn_depth_mode == 0u)    key_flags |= SHADER_PAK_FLAG_DEPTH_MINUS_ONE;
    uintptr_t want_tag = (uintptr_t)(key_flags | 0x80000000u);
    Gx2ShaderProg *sp = NULL;
    if (!depth_only) {
        if (prog->backend && (uintptr_t)prog->stages[0].backend == want_tag) {
            sp = (Gx2ShaderProg *)prog->backend;
        }
    } else {
        if (prog->stages[1].backend && (uintptr_t)prog->stages[2].backend == want_tag) {
            sp = (Gx2ShaderProg *)prog->stages[1].backend;
        }
    }
    return (sp && sp->vs != NULL) ? sp : NULL;
}

// Safely verify at CMD_SET_RENDER_TARGETS time that EVERY texture-sampling draw in a 512x288 Post-FX
// pass binds a shader with fs_rscale_bind != 0xFF (textureless shaders with fs_tex_count == 0 are safe).
// Memoized in a 32-entry direct-mapped per-frame cache keyed by (next_p, rt_key, state, first_cmd).
static bool pass_all_shaders_have_rscale(const uint8_t *next_p, bool depth_only, uint64_t rt_key) {
    if (!next_p || s_drs_halfres_unsafe) return false;
    NvnProgram *cur_prog   = s_st.program;
    uint32_t    cur_stages = s_st.bound_stages;
    uint32_t    flags_key  = (depth_only ? 1u : 0u)
                           | ((cur_stages & 0x3Fu) << 1)
                           | ((g_nvn_window_origin & 3u) << 8)
                           | ((g_nvn_depth_mode & 3u) << 10);
    const CmdHdr *h0       = (const CmdHdr *)next_p;
    uint32_t first_op_sz   = ((uint32_t)h0->op << 16) | ((uint32_t)h0->size & 0xFFFFu);
    uint64_t first_x0      = 0ull;
    if (h0->size >= 16u) {
        memcpy(&first_x0, next_p + 8u, 8u);
    }
    uint32_t cidx          = (uint32_t)((((uintptr_t)next_p >> 4) ^ (uintptr_t)(rt_key >> 4) ^
                                         (uintptr_t)(depth_only ? 17u : 0u)) & (RSCALE_PASS_CACHE_CAP - 1u));
    RscalePassCacheEntry *ce = &s_rscale_pass_cache[cidx];
    if (__builtin_expect(ce->gen == s_rscale_pass_cache_gen &&
                         ce->next_p == next_p &&
                         ce->rt_key == rt_key &&
                         ce->init_prog == cur_prog &&
                         ce->flags_key == flags_key &&
                         ce->first_op_sz == first_op_sz &&
                         ce->first_x0 == first_x0, 1)) {
        return ce->result;
    }

    const NvnProgram *init_prog  = cur_prog;
    const NvnProgram *last_ok_p  = NULL;
    bool              last_ok_d  = false;
    bool              saw_draw   = false;
    bool              result     = false;
    bool              cacheable  = true;
    const uint8_t  *stk_p[2]     = { next_p, NULL };
    const uint64_t *stk_call_sub = NULL;
    uint32_t        stk_sub_i = 0u, stk_sub_n = 0u;
    int             sp = 0;

    for (int step = 0; sp >= 0 && step < 512; step++) {
        const uint8_t *p = stk_p[sp];
        if (!p) { sp--; continue; }
        const CmdHdr *h = (const CmdHdr *)p;
        if (h->op == CMD_END) {
            if (sp == 1 && stk_call_sub && stk_sub_i < stk_sub_n) {
                stk_p[1] = (const uint8_t *)(uintptr_t)stk_call_sub[stk_sub_i++];
                continue;
            }
            sp--;
            continue;
        }
        if (h->op == CMD_SET_RENDER_TARGETS) break;
        if (h->op == CMD_JUMP) {
            if (h->size < sizeof(CmdRec1)) break;
            stk_p[sp] = (const uint8_t *)(uintptr_t)((const CmdRec1 *)p)->x[0];
            continue;
        }
        if (h->op == CMD_CALL) {
            if (h->size < sizeof(CmdRec1) || h->hdr_sz > h->size) break;
            stk_p[sp] = p + h->size;
            uint32_t n     = (uint32_t)((const CmdRec1 *)p)->x[0];
            uint32_t max_n = (h->size - h->hdr_sz) / (uint32_t)sizeof(uint64_t);
            if (n > max_n) n = max_n;
            if (sp == 0 && n > 0u) {
                const uint64_t *sub = (const uint64_t *)(p + h->hdr_sz);
                stk_call_sub = sub;
                stk_sub_i    = 1u;
                stk_sub_n    = n;
                stk_p[1]     = (const uint8_t *)(uintptr_t)sub[0];
                sp           = 1;
                continue;
            }
            // nested call > depth 1 -> be conservative (and cache false)
            goto done_scan;
        }
        if (h->op == CMD_BIND_PROGRAM && h->size >= sizeof(CmdRec2)) {
            const CmdRec2 *rp = (const CmdRec2 *)p;
            cur_prog = nvn_bind_program(cur_prog, &cur_stages,
                                        (NvnProgram *)(uintptr_t)rp->x[0], (uint32_t)rp->x[1]);
        } else if (h->op == CMD_DRAW_ARRAYS || h->op == CMD_DRAW_ELEMENTS ||
                   h->op == CMD_DRAW_ARRAYS_INDIRECT || h->op == CMD_DRAW_ELEMENTS_INDIRECT) {
            bool draw_depth = depth_only || !(cur_stages & 2u);
            if (!(cur_prog && cur_prog == last_ok_p && draw_depth == last_ok_d)) {
                Gx2ShaderProg *prog = shader_peek_cached(cur_prog, draw_depth);
                if (!prog) {
                    // Unmaterialized shader: don't poison cache for later passes after materialize.
                    cacheable = false;
                    goto done_scan;
                }
                if (!prog->has_pak_meta || prog->is_fallback ||
                    (prog->pak.fs_tex_count > 0u && prog->pak.fs_rscale_bind == SHADER_PAK_BIND_NONE)) {
                    goto done_scan;
                }
                last_ok_p = cur_prog;
                last_ok_d = draw_depth;
            }
            saw_draw = true;
        }
        if (h->size < sizeof(CmdHdr)) break;
        stk_p[sp] = p + h->size;
    }
    result = saw_draw;
done_scan:
    if (cacheable) {
        ce->next_p      = next_p;
        ce->rt_key      = rt_key;
        ce->init_prog   = init_prog;
        ce->gen         = s_rscale_pass_cache_gen;
        ce->flags_key   = flags_key;
        ce->first_op_sz = first_op_sz;
        ce->first_x0    = first_x0;
        ce->result      = result;
    }
    return result;
}

// Strict DRS 3D scene RT whitelist:
// - 1024x576 3D scene RTs (HDR fmt=0x3f, linear depth/NLD fmt=0x0a/0x05/0x11/0x16/0x29/0x40,
//   and paired 1024x576 depth/stencil prepass).
// - 512x288 half-res Post-FX RTs ({0x01, 0x3F, 0x11, 0x0A, 0x05, 0x29} + 512x288 depth-only)
//   ONLY when verified that every texture-sampling shader in the pass has fs_rscale_bind != 0xFF!
// NEVER scales 1280x720 fmt=0x3d UI, 1024x576 fmt=0x25/0x38 swapchain, shadow/envmap, or <=256x144 bloom!
static bool rt_is_drs_3d_scene(const NvnRtRec *rt, int n, const uint8_t *next_p) {
    if (!g_gx2.drs_enabled || g_gx2.frame_drs_scale >= 0.999f) return false;
    if (n > 0 && rt->tex[0]) {
        const NvnTexture *c0 = rt->tex[0];
        if (c0->flags & NVN_TEX_HOST_WINDOW) return false;
        // Reject mipmapped RTs (e.g. agl::pfx::DepthOfField 512x288 mip chain), arrays, and non-2D targets:
        // mip 0 DRS scaling breaks mip 0 -> mip 1/2 blur downsamples because drs_x/y is per-texture, not per-mip!
        if (c0->levels > 1u || c0->target != 1u || c0->depth > 1u) return false;
        if (rt->has_view[0] && (rt->views[0].setmask & 1u) && rt->views[0].base_level != 0u) return false;
        // Validate every bound MRT & depth attachment matches dimensions and is non-mipmapped
        for (int i = 1; i < n; i++) {
            const NvnTexture *ci = rt->tex[i];
            if (!ci) continue;
            if ((ci->flags & NVN_TEX_HOST_WINDOW) || ci->levels > 1u || ci->target != 1u ||
                ci->depth > 1u || ci->width != c0->width || ci->height != c0->height) return false;
            if (rt->has_view[i] && (rt->views[i].setmask & 1u) && rt->views[i].base_level != 0u) return false;
        }
        if (rt->depth) {
            if (rt->depth->levels > 1u || rt->depth->width != c0->width || rt->depth->height != c0->height) return false;
            if (rt->has_dview && (rt->dview.setmask & 1u) && rt->dview.base_level != 0u) return false;
        }
        uint32_t fmt = c0->format;
        if (c0->width == 1024u && c0->height == 576u) {
            if (fmt == 0x3Fu || fmt == 0x0Au || fmt == 0x05u ||
                fmt == 0x11u || fmt == 0x16u || fmt == 0x29u || fmt == 0x40u) {
                return true;
            }
            return false;
        }
        if (c0->width == 512u && c0->height == 288u &&
            (fmt == 0x01u || fmt == 0x3Fu || fmt == 0x11u ||
             fmt == 0x0Au || fmt == 0x05u || fmt == 0x29u)) {
            uint64_t rt_key = (uint64_t)(uintptr_t)c0 ^ (((uint64_t)(uintptr_t)rt->depth) << 1) ^ (uint64_t)n;
            return pass_all_shaders_have_rscale(next_p, false, rt_key);
        }
        return false;
    }
    if (n == 0 && rt->depth) {
        const NvnTexture *d0 = rt->depth;
        if (d0->levels > 1u || d0->target != 1u || d0->depth > 1u) return false;
        if (rt->has_dview && (rt->dview.setmask & 1u) && rt->dview.base_level != 0u) return false;
        if (d0->width == 1024u && d0->height == 576u &&
            d0->format >= 0x32u && d0->format <= 0x36u) {
            return true;
        }
        if (d0->width == 512u && d0->height == 288u &&
            d0->format >= 0x32u && d0->format <= 0x36u) {
            uint64_t rt_key = (uint64_t)(uintptr_t)d0;
            return pass_all_shaders_have_rscale(next_p, true, rt_key);
        }
    }
    return false;
}

// Returns false if effective viewport or scissor is empty (0x0 -> caller should skip draw).
static inline void emit_halfz_viewport_cached(float vx, float vy, float vw, float vh, float zn, float zf) {
    if (!s_st.vp_cached ||
        s_st.last_vp[0] != vx || s_st.last_vp[1] != vy ||
        s_st.last_vp[2] != vw || s_st.last_vp[3] != vh ||
        s_st.last_vp[4] != zn || s_st.last_vp[5] != zf) {
        const GX2ViewportReg *hit_reg = NULL;
        for (uint32_t vi = 0u; vi < 4u; vi++) {
            if (s_st.vp_reg_cache[vi].valid &&
                s_st.vp_reg_cache[vi].params[0] == vx &&
                s_st.vp_reg_cache[vi].params[1] == vy &&
                s_st.vp_reg_cache[vi].params[2] == vw &&
                s_st.vp_reg_cache[vi].params[3] == vh &&
                s_st.vp_reg_cache[vi].params[4] == zn &&
                s_st.vp_reg_cache[vi].params[5] == zf) {
                hit_reg = &s_st.vp_reg_cache[vi].reg;
                break;
            }
        }
        if (hit_reg) {
            GX2SetViewportReg(hit_reg);
        } else {
            uint32_t slot = s_st.vp_reg_cache_rr++ & 3u;
            GX2ViewportReg *vreg = &s_st.vp_reg_cache[slot].reg;
            memset(vreg, 0, sizeof *vreg);
            GX2InitViewportReg(vreg, vx, vy, vw, vh, zn, zf);
            float zscale  = zf - zn;
            float zoffset = zn;
            memcpy(&vreg->pa_cl_vport_zscale,  &zscale,  4);
            memcpy(&vreg->pa_cl_vport_zoffset, &zoffset, 4);
            s_st.vp_reg_cache[slot].params[0] = vx;
            s_st.vp_reg_cache[slot].params[1] = vy;
            s_st.vp_reg_cache[slot].params[2] = vw;
            s_st.vp_reg_cache[slot].params[3] = vh;
            s_st.vp_reg_cache[slot].params[4] = zn;
            s_st.vp_reg_cache[slot].params[5] = zf;
            s_st.vp_reg_cache[slot].valid     = true;
            GX2SetViewportReg(vreg);
        }
        s_st.last_vp[0] = vx; s_st.last_vp[1] = vy;
        s_st.last_vp[2] = vw; s_st.last_vp[3] = vh;
        s_st.last_vp[4] = zn; s_st.last_vp[5] = zf;
        s_st.vp_cached = true;
    }
}

static __attribute__((noinline)) bool apply_viewport_scissor(void) {
    uint32_t rtw = GX2_TV_WIDTH, rth = GX2_TV_HEIGHT;
    uint32_t log_w = GX2_TV_WIDTH, log_h = GX2_TV_HEIGHT;
    GX2ColorBuffer *first_cb = NULL;
    int first_cb_idx = -1;
    for (int i = 0; i < s_st.rt_count && i < 8; i++) {
        if (s_st.bound_cb[i]) { first_cb = s_st.bound_cb[i]; first_cb_idx = i; break; }
    }
    if (first_cb) {
        rtw = first_cb->surface.width  >> first_cb->viewMip;
        rth = first_cb->surface.height >> first_cb->viewMip;
        if (!rtw) rtw = 1u;
        if (!rth) rth = 1u;
        if (first_cb_idx >= 0 && s_st.rt_color[first_cb_idx]) {
            log_w = s_st.rt_color[first_cb_idx]->width  >> first_cb->viewMip;
            log_h = s_st.rt_color[first_cb_idx]->height >> first_cb->viewMip;
            if (!log_w) log_w = 1u;
            if (!log_h) log_h = 1u;
        } else {
            log_w = rtw;
            log_h = rth;
        }
    } else if (s_st.bound_db) {
        rtw = s_st.bound_db->surface.width  >> s_st.bound_db->viewMip;
        rth = s_st.bound_db->surface.height >> s_st.bound_db->viewMip;
        if (!rtw) rtw = 1u;
        if (!rth) rth = 1u;
        if (s_st.rt_depth) {
            log_w = s_st.rt_depth->width  >> s_st.bound_db->viewMip;
            log_h = s_st.rt_depth->height >> s_st.bound_db->viewMip;
            if (!log_w) log_w = 1u;
            if (!log_h) log_h = 1u;
        } else {
            log_w = rtw;
            log_h = rth;
        }
    }

    bool flip_y = (g_nvn_window_origin == 0u); // NVN_WINDOW_ORIGIN_MODE_LOWER_LEFT

    // Proportionally scale logical Switch viewports to fit [0..rtw, 0..rth], then apply
    // cur_rt_drs (75%..100% ONLY on whitelisted 1024x576/512x288 3D scene RTs; always 1.0 on UI/swapchain!).
    // Active DRS sub-rect is anchored at top-left [0..eff_w, 0..eff_h] so shader uvs() matches 100%!
    // NEVER shrink map_sx/map_sy from positive vp[0]/vp[1] offsets (which clips horizontally-offset
    // scrolling UI panels such as Character Creator color swatches!).
    float map_sx = (log_w > rtw) ? ((float)rtw / (float)log_w) : 1.0f;
    float map_sy = (log_h > rth) ? ((float)rth / (float)log_h) : 1.0f;
    if (s_st.vp_valid) {
        float eff_vp_w = s_st.vp[2] * map_sx;
        float eff_vp_h = s_st.vp[3] * map_sy;
        if (eff_vp_w > (float)rtw + 0.5f || eff_vp_h > (float)rth + 0.5f) {
            float rx = (eff_vp_w > (float)rtw + 0.5f) ? ((float)rtw / eff_vp_w) : 1.0f;
            float ry = (eff_vp_h > (float)rth + 0.5f) ? ((float)rth / eff_vp_h) : 1.0f;
            float u_scale = (rx < ry) ? rx : ry;
            if (u_scale < 1.0f) {
                map_sx *= u_scale;
                map_sy *= u_scale;
            }
        }
    }
    float rt_drs_x = s_st.cur_rt_drs_x;
    float rt_drs_y = s_st.cur_rt_drs_y;
    map_sx *= rt_drs_x;
    map_sy *= rt_drs_y;
    s_st.cur_rscale_x = map_sx;
    s_st.cur_rscale_y = map_sy;

    float eff_w = (float)rtw * rt_drs_x;
    float eff_h = (float)rth * rt_drs_y;
    int64_t eff_iw = (int64_t)(eff_w + 0.5f);
    int64_t eff_ih = (int64_t)(eff_h + 0.5f);
    if (eff_iw < 1) eff_iw = 1;
    if (eff_ih < 1) eff_ih = 1;
    if (eff_iw > (int64_t)rtw) eff_iw = (int64_t)rtw;
    if (eff_ih > (int64_t)rth) eff_ih = (int64_t)rth;

    float vx = 0.0f, vy = 0.0f, vw = eff_w, vh = eff_h;
    if (s_st.vp_valid) {
        vx = s_st.vp[0] * map_sx;
        vw = s_st.vp[2] * map_sx;
        vh = s_st.vp[3] * map_sy;
        float vy_raw = s_st.vp[1] * map_sy;
        vy = flip_y ? (eff_h - (vy_raw + vh)) : vy_raw;
        if (vw <= 0.0f || vh <= 0.0f) return false;
    }

    int64_t sx = 0, sy = 0, sw = eff_iw, sh = eff_ih;
    if (s_st.scissor_valid) {
        sx = (int64_t)(s_st.scissor[0] * map_sx);
        sw = (int64_t)(s_st.scissor[2] * map_sx + 0.5f);
        sh = (int64_t)(s_st.scissor[3] * map_sy + 0.5f);
        int64_t sy_raw = (int64_t)(s_st.scissor[1] * map_sy);
        sy = flip_y ? (eff_ih - (sy_raw + sh)) : sy_raw;
        if (sx < 0) { sw += sx; sx = 0; }
        if (sy < 0) { sh += sy; sy = 0; }
        if (sx >= eff_iw || sy >= eff_ih || sw <= 0 || sh <= 0) return false;
        if (sx + sw > eff_iw) sw = eff_iw - sx;
        if (sy + sh > eff_ih) sh = eff_ih - sy;
        if (sw <= 0 || sh <= 0) return false;
    }

    float zn = s_st.depth_range[0];
    float zf = s_st.depth_range[1];
    if (zn < 0.0f) zn = 0.0f; else if (zn > 1.0f) zn = 1.0f;
    if (zf < 0.0f) zf = 0.0f; else if (zf > 1.0f) zf = 1.0f;

    emit_halfz_viewport_cached(vx, vy, vw, vh, zn, zf);

    uint32_t usx = (uint32_t)sx, usy = (uint32_t)sy, usw = (uint32_t)sw, ush = (uint32_t)sh;
    if (!s_st.scissor_cached ||
        s_st.last_scissor[0] != usx || s_st.last_scissor[1] != usy ||
        s_st.last_scissor[2] != usw || s_st.last_scissor[3] != ush) {
        GX2SetScissor(usx, usy, usw, ush);
        s_st.last_scissor[0] = usx; s_st.last_scissor[1] = usy;
        s_st.last_scissor[2] = usw; s_st.last_scissor[3] = ush;
        s_st.scissor_cached = true;
    }
    return true;
}

// Propagate active pass DRS scale metadata onto bound RT backends once a pass actually draws/clears.
static inline void apply_current_rt_drs(void) {
    for (int i = 0; i < s_st.rt_count && i < 8; i++) {
        if (s_st.bound_cb[i] && s_st.bound_cb[i]->viewMip == 0u &&
            s_st.rt_color[i] && s_st.rt_color[i]->backend) {
            Gx2TexBackend *ctb = (Gx2TexBackend *)s_st.rt_color[i]->backend;
            gx2_tb_set_drs(ctb, s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
        }
    }
    if (s_st.bound_db && s_st.bound_db->viewMip == 0u &&
        s_st.rt_depth && s_st.rt_depth->backend &&
        s_st.ds_state[0] && s_st.ds_state[1]) {
        Gx2TexBackend *dtb = (Gx2TexBackend *)s_st.rt_depth->backend;
        gx2_tb_set_drs(dtb, s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
    }
}

static inline bool gx2_cb_same(const GX2ColorBuffer *a, const GX2ColorBuffer *b) {
    return a->surface.image    == b->surface.image &&
           a->surface.mipmaps  == b->surface.mipmaps &&
           a->surface.width    == b->surface.width &&
           a->surface.height   == b->surface.height &&
           a->surface.format   == b->surface.format &&
           a->surface.tileMode == b->surface.tileMode &&
           a->viewMip          == b->viewMip &&
           a->viewFirstSlice   == b->viewFirstSlice &&
           a->viewNumSlices    == b->viewNumSlices;
}

static inline bool gx2_db_same(const GX2DepthBuffer *a, const GX2DepthBuffer *b) {
    return a->surface.image    == b->surface.image &&
           a->surface.width    == b->surface.width &&
           a->surface.height   == b->surface.height &&
           a->surface.format   == b->surface.format &&
           a->surface.tileMode == b->surface.tileMode &&
           a->hiZPtr           == b->hiZPtr &&
           a->depthClear       == b->depthClear &&
           a->stencilClear     == b->stencilClear &&
           a->viewMip          == b->viewMip &&
           a->viewFirstSlice   == b->viewFirstSlice &&
           a->viewNumSlices    == b->viewNumSlices;
}

// Proven WHB/GX2 real-hardware requirement: restore GX2ContextState + UNIFORM_BLOCK shader mode
// FIRST when clobbered by GX2Clear*/GX2CopySurface*/GX2CopyColorBufferToScanBuffer, then bind
// deduplicated color + depth targets before draw.
static __attribute__((noinline)) void reassert_render_targets_and_viewport(void) {
    if (g_gx2.ctx_dirty) {
        gx2_restore_context_state();
        s_st.last_gpr_tier            = 0;
        memset(s_st.last_hw_cb_valid, 0, sizeof s_st.last_hw_cb_valid);
        s_st.last_hw_db_valid         = false;
        s_st.last_hw_cmask_valid      = false;
        s_st.last_hw_color_ctrl_valid = false;
        s_st.last_hw_bcolor_valid     = false;
        s_st.last_hw_atest_valid      = false;
        s_st.last_hw_ds_only_valid    = false;
        s_st.last_hw_poly_valid       = false;
        s_st.last_hw_po_valid         = false;
        s_st.last_hw_a2c_valid        = false;
        s_st.last_hw_line_width_valid = false;
        s_st.last_hw_point_size_valid = false;
        s_st.vp_cached                = false;
        s_st.scissor_cached           = false;
        s_st.prim_restart_cached      = false;
        s_st.line_width_cached        = false;
        s_st.point_size_cached        = false;
        s_st.last_fs                  = NULL;
        s_st.last_vs                  = NULL;
        s_st.last_ps                  = NULL;
        s_st.clear_vbo15_bound        = false;
        s_st.last_clear_bound_ubo     = NULL;
        clear_pipeline_leave();
        s_st.dirty_blend_mask         = 0xFFu;
        s_st.dirty_flags             |= DIRTY_FF_ALL | DIRTY_FETCH | DIRTY_VP_SCISSOR | DIRTY_SHADER_BIND | DIRTY_PRIM_RESTART;
    }
    for (int i = 0; i < s_st.rt_count && i < 8; i++) {
        if (s_st.bound_cb[i]) {
            if (!s_st.last_hw_cb_valid[i] || !gx2_cb_same(&s_st.last_hw_cb[i], s_st.bound_cb[i])) {
                GX2SetColorBuffer(s_st.bound_cb[i], (GX2RenderTarget)i);
                s_st.last_hw_cb[i]       = *s_st.bound_cb[i];
                s_st.last_hw_cb_valid[i] = true;
            }
        }
    }
    GX2DepthBuffer *want_db = s_st.bound_db ? s_st.bound_db : &g_gx2.tv_db;
    if (!s_st.last_hw_db_valid || !gx2_db_same(&s_st.last_hw_db, want_db)) {
        GX2SetDepthBuffer(want_db);
        s_st.last_hw_db       = *want_db;
        s_st.last_hw_db_valid = true;
    }
}

static __attribute__((noinline)) void bind_fixed_function_state(uint32_t ff_mask) {
    // 1. Fine-grained Color / ChannelMask / Blend / BlendColor / AlphaTest (with HW-value dedup)
    if (ff_mask & (DIRTY_FF_CMASK | DIRTY_FF_BLEND)) {
        uint8_t active_rt_mask = 0u;
        for (int i = 0; i < s_st.rt_count && i < 8; i++) {
            if (s_st.bound_cb[i]) active_rt_mask |= (uint8_t)(1u << i);
        }
        if (ff_mask & DIRTY_FF_CMASK) {
            uint32_t hw_cmask = 0u;
            if (active_rt_mask != 0u) {
                for (int i = 0; i < 8; i++) {
                    uint32_t ps_mask = (s_st.cur_fs_omap_target >> (i * 4)) & 0xFu;
                    if (((active_rt_mask >> i) & 1u) && ps_mask) {
                        hw_cmask |= ((s_st.channel_mask >> (i * 4)) & 0xFu) << (i * 4);
                    }
                }
            }
            if (!s_st.last_hw_cmask_valid || s_st.last_hw_cmask != hw_cmask) {
                GX2SetTargetChannelMasks(
                    (GX2ChannelMask)((hw_cmask >>  0) & 0xFu),
                    (GX2ChannelMask)((hw_cmask >>  4) & 0xFu),
                    (GX2ChannelMask)((hw_cmask >>  8) & 0xFu),
                    (GX2ChannelMask)((hw_cmask >> 12) & 0xFu),
                    (GX2ChannelMask)((hw_cmask >> 16) & 0xFu),
                    (GX2ChannelMask)((hw_cmask >> 20) & 0xFu),
                    (GX2ChannelMask)((hw_cmask >> 24) & 0xFu),
                    (GX2ChannelMask)((hw_cmask >> 28) & 0xFu));
                s_st.last_hw_cmask       = hw_cmask;
                s_st.last_hw_cmask_valid = true;
            }
        }
        if (ff_mask & DIRTY_FF_BLEND) {
            if (active_rt_mask == 0u) {
                uint16_t cc = 0u;
                if (!s_st.last_hw_color_ctrl_valid || s_st.last_hw_color_ctrl != cc) {
                    GX2SetColorControl(GX2_LOGIC_OP_COPY, 0, GX2_DISABLE, GX2_DISABLE);
                    s_st.last_hw_color_ctrl       = cc;
                    s_st.last_hw_color_ctrl_valid = true;
                }
            } else {
                uint8_t blend_mask = s_st.color_state[0] & active_rt_mask;
                uint16_t cc = (uint16_t)(0x100u | blend_mask);
                if (!s_st.last_hw_color_ctrl_valid || s_st.last_hw_color_ctrl != cc) {
                    GX2SetColorControl(GX2_LOGIC_OP_COPY, blend_mask, GX2_DISABLE, GX2_ENABLE);
                    s_st.last_hw_color_ctrl       = cc;
                    s_st.last_hw_color_ctrl_valid = true;
                }
                uint8_t emit_mask = blend_mask & s_st.dirty_blend_mask;
                if (emit_mask) {
                    for (int i = 0; i < s_st.rt_count && i < 8; i++) {
                        if ((emit_mask >> i) & 1u) {
                            const uint8_t *b = s_st.blend[i];
                            GX2SetBlendControl((GX2RenderTarget)i,
                                               map_blend_factor(b[1]), map_blend_factor(b[2]), map_blend_op(b[5]),
                                               GX2_ENABLE,
                                               map_blend_factor(b[3]), map_blend_factor(b[4]), map_blend_op(b[6]));
                        }
                    }
                    s_st.dirty_blend_mask &= (uint8_t)~emit_mask;
                }
            }
        }
    }
    if (ff_mask & DIRTY_FF_BCOLOR) {
        if (!s_st.last_hw_bcolor_valid ||
            memcmp(s_st.last_hw_bcolor, s_st.blend_color, 16) != 0) {
            GX2SetBlendConstantColor(s_st.blend_color[0], s_st.blend_color[1],
                                     s_st.blend_color[2], s_st.blend_color[3]);
            memcpy(s_st.last_hw_bcolor, s_st.blend_color, 16);
            s_st.last_hw_bcolor_valid = true;
        }
    }
    if (ff_mask & DIRTY_FF_ATEST) {
        uint8_t atest = s_st.color_state[2];
        uint8_t hw_at = (atest != 0u && atest != 8u) ? atest : 0u;
        float   hw_ar = hw_at ? s_st.alpha_ref : 0.0f;
        if (!s_st.last_hw_atest_valid || s_st.last_hw_atest != hw_at ||
            (hw_at && s_st.last_hw_aref != hw_ar)) {
            if (hw_at) {
                GX2SetAlphaTest(GX2_ENABLE, map_compare(hw_at), hw_ar);
            } else {
                GX2SetAlphaTest(GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
            }
            s_st.last_hw_atest       = hw_at;
            s_st.last_hw_aref        = hw_ar;
            s_st.last_hw_atest_valid = true;
        }
    }

    // 2. Depth & stencil
    bool has_depth    = (s_st.bound_db != NULL);
    BOOL d_test       = (has_depth && s_st.ds_state[0]) ? GX2_ENABLE : GX2_DISABLE;
    BOOL d_write      = (d_test && s_st.ds_state[1]) ? GX2_ENABLE : GX2_DISABLE;
    bool equal_slack  = (d_test && !d_write && s_st.ds_state[2] == 3u);
    uint8_t depth_slack = equal_slack ? 1u : 0u;
    if (ff_mask & DIRTY_FF_DS) {
        bool has_stencil = has_depth && s_st.rt_depth && nvn_format_has_stencil(s_st.rt_depth->format);
        GX2CompareFunction d_func = d_test
                                  ? (equal_slack ? GX2_COMPARE_FUNC_LEQUAL : map_compare(s_st.ds_state[2]))
                                  : GX2_COMPARE_FUNC_ALWAYS;
        BOOL s_test  = (has_stencil && s_st.ds_state[3]) ? GX2_ENABLE : GX2_DISABLE;
        if (s_test) {
            s_st.last_hw_ds_only_valid = false;
            uint32_t ops = (uint32_t)s_st.ds_state[5]
                         | ((uint32_t)s_st.ds_state[6] << 8)
                         | ((uint32_t)s_st.ds_state[7] << 16);
            GX2SetDepthStencilControl(d_test, d_write, d_func, GX2_ENABLE, GX2_ENABLE,
                                      map_compare(s_st.ds_state[4] & 0xFu),
                                      map_stencil((uint8_t)((ops >> 8) & 0xFu)),
                                      map_stencil((uint8_t)((ops >> 4) & 0xFu)),
                                      map_stencil((uint8_t)(ops & 0xFu)),
                                      map_compare((uint8_t)(s_st.ds_state[4] >> 4)),
                                      map_stencil((uint8_t)((ops >> 20) & 0xFu)),
                                      map_stencil((uint8_t)((ops >> 16) & 0xFu)),
                                      map_stencil((uint8_t)((ops >> 12) & 0xFu)));
            GX2SetStencilMask(s_st.stencil_val_mask[0], s_st.stencil_mask[0], s_st.stencil_ref[0],
                              s_st.stencil_val_mask[1], s_st.stencil_mask[1], s_st.stencil_ref[1]);
        } else {
            uint32_t ds_key = ((uint32_t)(d_test != 0) << 0)
                            | ((uint32_t)(d_write != 0) << 1)
                            | ((uint32_t)d_func << 2);
            if (!s_st.last_hw_ds_only_valid || s_st.last_hw_ds_only != ds_key) {
                GX2SetDepthOnlyControl(d_test, d_write, d_func);
                s_st.last_hw_ds_only       = ds_key;
                s_st.last_hw_ds_only_valid = true;
            }
        }
        if (depth_slack != s_st.last_depth_slack) {
            s_st.last_depth_slack = depth_slack;
            ff_mask |= DIRTY_FF_POLY;
        }
    }

    // 3. Polygon, cull & offset state
    if (ff_mask & DIRTY_FF_POLY) {
        s_st.last_depth_slack = depth_slack;
        bool flip_y    = (g_nvn_window_origin == 0u);
        bool front_ccw = (s_st.poly_state[1] != 0u) != flip_y;
        GX2FrontFace ff = front_ccw ? GX2_FRONT_FACE_CCW : GX2_FRONT_FACE_CW;
        BOOL cull_front = (s_st.poly_state[0] == 1u || s_st.poly_state[0] == 3u) ? GX2_ENABLE : GX2_DISABLE;
        BOOL cull_back  = (s_st.poly_state[0] == 2u || s_st.poly_state[0] == 3u) ? GX2_ENABLE : GX2_DISABLE;
        GX2PolygonMode pm = (s_st.poly_state[2] == 0u) ? GX2_POLYGON_MODE_POINT
                          : (s_st.poly_state[2] == 1u) ? GX2_POLYGON_MODE_LINE
                          : GX2_POLYGON_MODE_TRIANGLE;
        uint8_t offset_bit = (s_st.poly_state[2] <= 2u) ? (uint8_t)(1u << s_st.poly_state[2]) : 4u;
        bool game_po = (s_st.poly_state[3] & offset_bit) != 0u;
        BOOL po_en   = (game_po || equal_slack) ? GX2_ENABLE : GX2_DISABLE;
        uint32_t poly_key = ((uint32_t)ff & 1u)
                          | ((uint32_t)(cull_front != 0) << 1)
                          | ((uint32_t)(cull_back  != 0) << 2)
                          | ((uint32_t)pm << 3)
                          | ((uint32_t)(po_en != 0) << 6);
        if (!s_st.last_hw_poly_valid || s_st.last_hw_poly != poly_key) {
            GX2SetPolygonControl(ff, cull_front, cull_back,
                                 pm != GX2_POLYGON_MODE_TRIANGLE ? GX2_ENABLE : GX2_DISABLE,
                                 pm, pm, po_en, po_en, GX2_DISABLE);
            s_st.last_hw_poly       = poly_key;
            s_st.last_hw_poly_valid = true;
        }
        if (po_en) {
            float factor = game_po ? s_st.poly_offset[0] : 0.0f;
            float units  = game_po ? s_st.poly_offset[1] : 0.0f;
            float clamp  = game_po ? s_st.poly_offset[2] : 0.0f;
            if (equal_slack) {
                if (g_gx2_is_real_wiiu) {
                    units  -= 16.0f; // constant ULP bias only (factor=0 matches Cemu; slope bias pulls back geometry through shirts/decals)
                } else {
                    units  -= 8.0f;  // covers 0..4 ULP Metal fastMath tolerance after R123 OP3 T-slot shader fix
                }
                clamp  = 0.0f;
            }
            if (!s_st.last_hw_po_valid ||
                s_st.last_hw_po_units  != units ||
                s_st.last_hw_po_factor != factor ||
                s_st.last_hw_po_clamp  != clamp) {
                if (g_gx2_poly_offset_arg0_is_scale) {
                    GX2SetPolygonOffset(factor, units, factor, units, clamp);
                } else {
                    GX2SetPolygonOffset(units, factor, units, factor, clamp);
                }
                s_st.last_hw_po_units  = units;
                s_st.last_hw_po_factor = factor;
                s_st.last_hw_po_clamp  = clamp;
                s_st.last_hw_po_valid  = true;
            }
        }
    }

    // 4. Misc (alpha-to-coverage + split line width / point size HW dedup)
    if (ff_mask & DIRTY_FF_MISC) {
        // All RTs in acnh-wiiu are GX2_AA_MODE1X (non-MSAA). On real Latte R700 hardware
        // (unlike Cemu which stubs GX2SetAlphaToMask), enabling GX2_ALPHA_TO_MASK_MODE_DITHER_0
        // on 1x surfaces creates harsh 2x2 binary screen-door dither dots on foliage/grass/particles.
        uint8_t hw_a2c = 0u;
        if (!s_st.last_hw_a2c_valid || s_st.last_hw_a2c != hw_a2c) {
            GX2SetAlphaToMask(GX2_DISABLE, GX2_ALPHA_TO_MASK_MODE_NON_DITHERED);
            s_st.last_hw_a2c       = hw_a2c;
            s_st.last_hw_a2c_valid = true;
        }
        if (s_st.line_width_cached &&
            (!s_st.last_hw_line_width_valid || s_st.last_hw_line_width != s_st.last_line_width)) {
            GX2SetLineWidth(s_st.last_line_width);
            s_st.last_hw_line_width       = s_st.last_line_width;
            s_st.last_hw_line_width_valid = true;
        }
        if (s_st.point_size_cached &&
            (!s_st.last_hw_point_size_valid || s_st.last_hw_point_size != s_st.last_point_size)) {
            GX2SetPointSize(s_st.last_point_size, s_st.last_point_size);
            s_st.last_hw_point_size       = s_st.last_point_size;
            s_st.last_hw_point_size_valid = true;
        }
    }
}

static inline void copy_le32_to_be32(uint8_t *dst, const uint8_t *src, size_t nbytes) {
    size_t nwords = nbytes >> 2;
    uint32_t *dw = (uint32_t *)dst;
    size_t i = 0;
#ifdef __WIIU__
    const uint8_t *p = src;
    size_t n8 = nwords >> 3;
    if (n8) {
        uint32_t o4 = 4u, o8 = 8u, o12 = 12u;
        uint32_t *d = dw;
        for (size_t k = 0; k < n8; k++) {
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            const uint8_t *p1 = p + 16u;
            __asm__(
                "lwbrx %0, 0, %8\n\t"
                "lwbrx %1, %10, %8\n\t"
                "lwbrx %2, %11, %8\n\t"
                "lwbrx %3, %12, %8\n\t"
                "lwbrx %4, 0, %9\n\t"
                "lwbrx %5, %10, %9\n\t"
                "lwbrx %6, %11, %9\n\t"
                "lwbrx %7, %12, %9"
                : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3),
                  "=&r"(w4), "=&r"(w5), "=&r"(w6), "=&r"(w7)
                : "r"(p), "r"(p1), "b"(o4), "b"(o8), "b"(o12),
                  "m"(*(const char (*)[32])p));
            d[0] = w0; d[1] = w1; d[2] = w2; d[3] = w3;
            d[4] = w4; d[5] = w5; d[6] = w6; d[7] = w7;
            p += 32u;
            d += 8u;
        }
        i = n8 << 3;
    }
    for (; i < nwords; i++) {
        uint32_t w;
        __asm__("lwbrx %0, 0, %1" : "=r"(w) : "r"(p), "m"(*(const char (*)[4])p));
        dw[i] = w;
        p += 4u;
    }
#else
    const uint32_t *sw = (const uint32_t *)src;
    for (; i + 4u <= nwords; i += 4u) {
        uint32_t w0 = __builtin_bswap32(sw[i + 0u]);
        uint32_t w1 = __builtin_bswap32(sw[i + 1u]);
        uint32_t w2 = __builtin_bswap32(sw[i + 2u]);
        uint32_t w3 = __builtin_bswap32(sw[i + 3u]);
        dw[i + 0u] = w0;
        dw[i + 1u] = w1;
        dw[i + 2u] = w2;
        dw[i + 3u] = w3;
    }
    for (; i < nwords; i++) {
        dw[i] = __builtin_bswap32(sw[i]);
    }
#endif
    size_t tail = nbytes & 3u;
    if (tail) memcpy(dst + (nwords << 2), src + (nwords << 2), tail);
}

static inline void set_stage_ubo_dedup(int stage, uint32_t slot, uint32_t size, const void *ptr) {
    if (!ptr || (uint32_t)stage >= 2u || slot >= 16u) return;
    if (s_st.last_ubo[stage][slot].ptr == ptr && s_st.last_ubo[stage][slot].size >= size) {
        return;
    }
    s_st.last_ubo[stage][slot].ptr       = ptr;
    s_st.last_ubo[stage][slot].size      = size;
    s_st.last_ubo[stage][slot].guest_src = NULL;
    s_st.last_ubo[stage][slot].guest_sz  = 0ull;
    s_st.last_ubo_live_mask[stage]      &= (uint16_t)~(1u << slot);
    s_st.last_ubo_noncoh_mask[stage]    &= (uint16_t)~(1u << slot);
#if GX2_PROF
    s_prof.ubo_gx2_calls++;
#if GX2_PROF_SUBDRAW
    uint64_t _ts0 = prof_now();
#endif
#endif
    if (stage == 0) GX2SetVertexUniformBlock(slot, size, (void *)ptr);
    else            GX2SetPixelUniformBlock(slot, size, (void *)ptr);
#if GX2_PROF && GX2_PROF_SUBDRAW
    s_prof.ubo_set_ns += prof_now() - _ts0;
#endif
}

static inline void set_stage_tex_smp_dedup(int stage, uint32_t unit, const GX2Texture *tex, const GX2Sampler *smp) {
    if (stage >= 2 || unit >= 16u) return;
    if (tex && s_st.last_tex[stage][unit] != tex) {
        s_st.last_tex[stage][unit]       = tex;
        s_st.last_tex2d[stage][unit].src = NULL;
        if (stage == 0) GX2SetVertexTexture((GX2Texture *)tex, unit);
        else            GX2SetPixelTexture((GX2Texture *)tex, unit);
    }
    if (smp && s_st.last_smp[stage][unit] != smp) {
        s_st.last_smp[stage][unit] = smp;
        if (stage == 0) GX2SetVertexSampler((GX2Sampler *)smp, unit);
        else            GX2SetPixelSampler((GX2Sampler *)smp, unit);
    }
}

static inline void set_stage_aux_tex_smp_dedup(int stage, uint32_t unit, const GX2Texture *tex, const GX2Sampler *smp) {
    if (stage < 2 && unit < 16u) {
        s_st.last_tex_slot[stage][unit].handle     = 0ull;
        s_st.last_tex_slot[stage][unit].tb         = NULL;
        s_st.last_tex_slot[stage][unit].guest_slot = 0xFFu;
        s_st.last_tex_slot[stage][unit].fast_ok    = 0u;
#ifdef __WIIU__
        tex_fast_l1_clear_unit(stage, unit);
#endif
        s_st.rt_bound_tex_mask[stage]             &= ~(1u << unit);
    }
    set_stage_tex_smp_dedup(stage, unit, tex, smp);
}

static inline void set_attrib_buf_dedup(uint32_t slot, uint32_t size, uint32_t stride, const void *ptr) {
    if (!ptr) return;
    if (slot < 16u) {
        if (s_st.last_vbo[slot].ptr == ptr &&
            s_st.last_vbo[slot].size == size &&
            s_st.last_vbo[slot].stride == stride) {
            return;
        }
        s_st.last_vbo[slot].ptr        = ptr;
        s_st.last_vbo[slot].size       = size;
        s_st.last_vbo[slot].stride     = stride;
        s_st.last_vbo[slot].guest_addr = 0ull;
        s_st.last_vbo_live_mask       &= (uint16_t)~(1u << slot);
        s_st.last_vbo_noncoh_mask     &= (uint16_t)~(1u << slot);
    }
    GX2SetAttribBuffer(slot, size, stride, (void *)ptr);
}

static __attribute__((noinline)) float *get_rscale_ubo_for_prog(const Gx2ShaderProg *sp, int stage, float sx, float sy,
                                                                bool *out_has_tex_drs) {
    if (out_has_tex_drs) *out_has_tex_drs = false;
    // Fast path when no live RT in the entire system has active DRS < 1.0:
    // skip the per-texture DRS scan completely!
    if (__builtin_expect(g_gx2_drs_rt_live_count == 0u, 1)) {
        if (__builtin_expect(sx == 1.0f && sy == 1.0f && s_st.rscale_step_ubo[RSCALE_STEP_FULL], 1)) {
            return s_st.rscale_step_ubo[RSCALE_STEP_FULL];
        }
        if (sx == sy) {
            for (uint32_t st = 0; st < RSCALE_STEP_COUNT; st++) {
                if (sx == s_rscale_steps[st] && s_st.rscale_step_ubo[st]) {
                    return s_st.rscale_step_ubo[st];
                }
            }
        }
    }

    // Check if any bound VS (stage 0) or FS (stage 1) texture for this program is a DRS-scaled RT (tb->drs_x/y < 1.0)
    uint32_t tex_mask = 0u;
    float    tex_dx[SHADER_PAK_MAX_TEX];
    float    tex_dy[SHADER_PAK_MAX_TEX];
    uint32_t tex_w[SHADER_PAK_MAX_TEX];
    uint32_t tex_h[SHADER_PAK_MAX_TEX];
    if (g_gx2_drs_rt_live_count != 0u && sp && (uint32_t)stage < 2u) {
        uint32_t tcnt = sp->tex_cnt[stage];
        for (uint32_t i = 0; i < tcnt; i++) {
            uint8_t unit  = sp->tex_unit[stage][i];
            uint8_t tslot = sp->tex_tslot[stage][i];
            if (unit >= 16u || tslot >= SHADER_PAK_MAX_TEX) continue;
            Gx2TexBackend *tb = s_st.last_tex_slot[stage][unit].tb;
            if (tb && (tb->drs_x < 0.999f || tb->drs_y < 0.999f)) {
                tex_mask      |= (1u << tslot);
                tex_dx[tslot]  = tb->drs_x;
                tex_dy[tslot]  = tb->drs_y;
                tex_w[tslot]   = tb->width;
                tex_h[tslot]   = tb->height;
            }
        }
    }

    // 95% fast path: no sampled DRS RTs -> pick one of the 8 static pre-flushed MEM2 step UBOs!
    if (tex_mask == 0u && sx == sy) {
        for (uint32_t st = 0; st < RSCALE_STEP_COUNT; st++) {
            if (sx == s_rscale_steps[st] && s_st.rscale_step_ubo[st]) {
                return s_st.rscale_step_ubo[st];
            }
        }
    }

    // Build hash key for 16-slot static MEM2 composite/post-process cache
    uint32_t sx_bits, sy_bits;
    memcpy(&sx_bits, &sx, 4);
    memcpy(&sy_bits, &sy, 4);
    uint64_t kh = fnv64_init();
    kh = fnv64_u32(kh, sx_bits);
    kh = fnv64_u32(kh, sy_bits);
    kh = fnv64_u32(kh, tex_mask);
    uint32_t m = tex_mask;
    while (m) {
        uint32_t ts = (uint32_t)__builtin_ctz(m);
        m &= m - 1u;
        uint32_t dxb, dyb;
        memcpy(&dxb, &tex_dx[ts], 4);
        memcpy(&dyb, &tex_dy[ts], 4);
        kh = fnv64_u32(kh, dxb);
        kh = fnv64_u32(kh, dyb);
        kh = fnv64_u32(kh, tex_w[ts]);
        kh = fnv64_u32(kh, tex_h[ts]);
    }

    for (uint32_t i = 0; i < RSCALE_CACHE_CAP; i++) {
        RscaleUboSlot *e = &s_st.rscale_cache[i];
        if (!e->used || e->key_hash != kh || e->sx != sx || e->sy != sy || e->tex_mask != tex_mask) {
            continue;
        }
        bool match = true;
        uint32_t cm = tex_mask;
        while (cm) {
            uint32_t ts = (uint32_t)__builtin_ctz(cm);
            cm &= cm - 1u;
            if (e->tex_dx[ts] != tex_dx[ts] || e->tex_dy[ts] != tex_dy[ts] ||
                e->tex_w[ts] != tex_w[ts] || e->tex_h[ts] != tex_h[ts]) {
                match = false;
                break;
            }
        }
        if (match) {
            e->last_frame = g_gx2.frame_count;
            if (out_has_tex_drs) *out_has_tex_drs = (tex_mask != 0u);
            return e->buf;
        }
    }

    if (!s_st.rscale_slab) {
        s_st.rscale_slab = (uint8_t *)wiiu_mem2_alloc(
            RSCALE_CACHE_CAP * 1280u, GX2_UNIFORM_BLOCK_ALIGNMENT);
    }

    uint32_t slot = RSCALE_CACHE_CAP;
    uint32_t oldest_slot = RSCALE_CACHE_CAP;
    uint64_t oldest_frame = UINT64_MAX;
    uint64_t cur_fc = g_gx2.frame_count;
    for (uint32_t i = 0; i < RSCALE_CACHE_CAP; i++) {
        if (!s_st.rscale_cache[i].used) {
            slot = i;
            break;
        }
        if (cur_fc >= s_st.rscale_cache[i].last_frame + 3ull &&
            s_st.rscale_cache[i].last_frame < oldest_frame) {
            oldest_frame = s_st.rscale_cache[i].last_frame;
            oldest_slot  = i;
        }
    }
    if (slot >= RSCALE_CACHE_CAP) {
        slot = oldest_slot;
    }

    float *buf = NULL;
    bool   used_slab = false;
    bool   used_ring = false;
    if (s_st.rscale_slab && slot < RSCALE_CACHE_CAP) {
        buf = (float *)(s_st.rscale_slab + (size_t)slot * 1280u);
        used_slab = true;
    } else if (s_st.ubo_ring && s_st.ubo_ring_half_cap >= 1280u) {
        // Rare spike fallback (>64 unique DRS layouts within 2 frames):
        // stage in active ubo_ring half ONLY if it fits without wrapping mid-draw!
        uint32_t pos = (s_st.ubo_ring_pos + (GX2_UNIFORM_BLOCK_ALIGNMENT - 1u)) &
                       ~(GX2_UNIFORM_BLOCK_ALIGNMENT - 1u);
        if (pos + 1280u <= s_st.ubo_ring_half_cap) {
            uint8_t *dst = s_st.ubo_ring + (size_t)s_st.ubo_ring_half * s_st.ubo_ring_half_cap + pos;
            s_st.ubo_frame_used_mask |= (1u << s_st.ubo_ring_half);
            s_st.ubo_ring_pos = pos + 1280u;
            if (s_st.ubo_ring_pos > s_st.ubo_half_hwm[s_st.ubo_ring_half]) {
                s_st.ubo_half_hwm[s_st.ubo_ring_half] = s_st.ubo_ring_pos;
            }
            buf = (float *)dst;
            used_ring = true;
        }
    }
    if (!buf) return s_st.rscale_step_ubo[RSCALE_STEP_FULL];
    if (s_st.rscale_step_ubo[RSCALE_STEP_FULL]) {
        memcpy(buf, s_st.rscale_step_ubo[RSCALE_STEP_FULL], 1280u);
    } else {
        memset(buf, 0, 1280u);
        uint8_t *rb = (uint8_t *)buf;
        const uint32_t one_f32 = 0x3F800000u;
        const float    big_clamp_f = 1e6f;
        uint32_t       big_f32;
        memcpy(&big_f32, &big_clamp_f, 4);
        for (uint32_t j = 1u; j <= 64u; j++) {
            uint8_t *row = rb + j * 16u;
            le_st32(row +  0, one_f32);
            le_st32(row +  4, one_f32);
            le_st32(row +  8, big_f32);
            le_st32(row + 12, big_f32);
        }
    }
    uint8_t *rb = (uint8_t *)buf;
    le_st32(rb +  0, sx_bits);
    le_st32(rb +  4, sy_bits);
    le_st32(rb +  8, 0u);
    le_st32(rb + 12, 0u);

    // Populate rscale[tslot + 1] = (drs_x, drs_y, drs_x - 0.5/w, drs_y - 0.5/h) half-texel bilinear clamp!
    // When drs_x/y >= 0.999f, set s.zw = 1e6f so uvs_rt never clamps tiled/wrapped UVs > 1.0!
    uint32_t pm = tex_mask;
    while (pm) {
        uint32_t ts = (uint32_t)__builtin_ctz(pm);
        pm &= pm - 1u;
        float dx = tex_dx[ts];
        float dy = tex_dy[ts];
        float cx = (dx < 0.999f)
                 ? ((tex_w[ts] > 0u) ? (dx - 0.5f / (float)tex_w[ts]) : dx)
                 : 1e6f;
        float cy = (dy < 0.999f)
                 ? ((tex_h[ts] > 0u) ? (dy - 0.5f / (float)tex_h[ts]) : dy)
                 : 1e6f;
        if (cx < 0.0f) cx = 0.0f;
        if (cy < 0.0f) cy = 0.0f;
        uint32_t b0, b1, b2, b3;
        memcpy(&b0, &dx, 4);
        memcpy(&b1, &dy, 4);
        memcpy(&b2, &cx, 4);
        memcpy(&b3, &cy, 4);
        uint8_t *row = rb + (ts + 1u) * 16u;
        le_st32(row +  0, b0);
        le_st32(row +  4, b1);
        le_st32(row +  8, b2);
        le_st32(row + 12, b3);
    }

    if (used_ring) {
#ifdef __WIIU__
        if (g_gx2_is_real_wiiu) {
            ppc_dcbst_range(rb, 1280u);
            s_ring_dirty_sync = true;
        } else
#endif
        ubo_ring_mark_dirty(rb, 1280u, GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    } else if (g_gx2_is_real_wiiu) {
        DCStoreRange(buf, 1280u);
#ifdef __WIIU__
        wiiu_twin_note_dcstore(1280u);
#endif
        GX2Invalidate(GX2_INVALIDATE_MODE_UNIFORM_BLOCK, buf, 1280u);
    } else {
        GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK), buf, 1280u);
    }
    if (used_slab) {
        RscaleUboSlot *dst_slot = &s_st.rscale_cache[slot];
        dst_slot->used       = true;
        dst_slot->key_hash   = kh;
        dst_slot->last_frame = cur_fc;
        dst_slot->sx         = sx;
        dst_slot->sy         = sy;
        dst_slot->tex_mask   = tex_mask;
        uint32_t sm = tex_mask;
        while (sm) {
            uint32_t ts = (uint32_t)__builtin_ctz(sm);
            sm &= sm - 1u;
            dst_slot->tex_dx[ts] = tex_dx[ts];
            dst_slot->tex_dy[ts] = tex_dy[ts];
            dst_slot->tex_w[ts]  = tex_w[ts];
            dst_slot->tex_h[ts]  = tex_h[ts];
        }
        dst_slot->buf = buf;
    }
    if (out_has_tex_drs) *out_has_tex_drs = (tex_mask != 0u);
    return buf;
}

static __attribute__((noinline)) uint8_t *ubo_ring_alloc(uint32_t size, uint32_t align) {
    if (!s_st.ubo_ring || size == 0u || size > s_st.ubo_ring_half_cap) return NULL;
    if (align < 256u) align = 256u;
    uint32_t pos = (s_st.ubo_ring_pos + (align - 1u)) & ~(align - 1u);
    if (__builtin_expect(pos + size > s_st.ubo_ring_half_cap, 0)) {
        // Wave J P3.3b: Commit any deferred batch writes in the current half BEFORE flushing & flipping!
#ifdef __WIIU__
        if (!g_gx2_is_real_wiiu)
#endif
        if (s_st.ubo_batch_defer_dirty && s_st.ubo_ring_pos > s_st.ubo_batch_start) {
            uint8_t *old_base = s_st.ubo_ring + (size_t)s_st.ubo_ring_half * s_st.ubo_ring_half_cap;
            ubo_ring_mark_dirty_now(old_base + s_st.ubo_batch_start,
                                    s_st.ubo_ring_pos - s_st.ubo_batch_start,
                                    GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
        }
        // Flush any dirty writes in the current half BEFORE GX2Flush() + ring flip!
        gx2_replay_flush_staged_cpu_to_gpu();
#if GX2_PROF
        s_prof.ring_bytes_frame += s_st.ubo_ring_pos;
        s_prof.ubo_wraps++;
#endif
        uint32_t cur_half = s_st.ubo_ring_half;
        if (s_st.ubo_ring_pos > s_st.ubo_half_hwm[cur_half]) {
            s_st.ubo_half_hwm[cur_half] = s_st.ubo_ring_pos;
        }
        ubo_ring_record_fence(true);
        uint32_t next_half = (cur_half + 1u) % UBO_RING_SLOTS;
#if UBO_RING_SLOTS >= 3u
        // Wave Q1: The slot written 2 wraps ago was just fenced through this wrap point above,
        // and all its ring caches/bindings were cleared on the previous wrap — drop its bit from
        // ubo_frame_used_mask so a subsequent frame flip (wraps == 2) preserves its earlier mid-frame
        // fence instead of over-fencing next_half with finished_ts (eliminates synchronous self-stall!).
        {
            uint32_t retired_slot = (next_half + 1u) % UBO_RING_SLOTS;
            s_st.ubo_frame_used_mask &= ~(1u << retired_slot);
        }
#endif
        ubo_ring_wait_reuse(next_half);
        s_st.ubo_ring_half = next_half;
        uint32_t prev_hwm = s_st.ubo_half_hwm[next_half];
        if (prev_hwm > 0u) {
            uint32_t inval_sz = (prev_hwm + 255u) & ~255u;
            if (inval_sz > s_st.ubo_ring_half_cap) inval_sz = s_st.ubo_ring_half_cap;
            uint8_t *next_base = s_st.ubo_ring + (size_t)next_half * s_st.ubo_ring_half_cap;
#if GX2_PROF && GX2_PROF_SUBDRAW
            uint64_t _tui0 = prof_now();
#endif
            GX2Invalidate(g_gx2_is_real_wiiu
                          ? (GX2InvalidateMode)(GX2_INVALIDATE_MODE_UNIFORM_BLOCK |
                                                GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER)
                          : (GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU |
                                                GX2_INVALIDATE_MODE_UNIFORM_BLOCK |
                                                GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER),
                          next_base, inval_sz);
#if GX2_PROF
            s_prof.ubo_inval_calls++;
#if GX2_PROF_SUBDRAW
            s_prof.ubo_inval_ns += prof_now() - _tui0;
#endif
#endif
            s_st.ubo_half_hwm[next_half] = 0u;
        }
        g_gx2.frame_ubo_wraps++;
        ubo_ring_caches_invalidate();
        // Surgical wrap invalidation: only clear last_ubo/last_vbo slots backed by ubo_ring;
        // dynamic tex2d textures live in dedicated fixed-slot MEM2 pools and stay intact!
        const uintptr_t ring_lo = (uintptr_t)s_st.ubo_ring;
        const uintptr_t ring_hi = ring_lo + (uintptr_t)UBO_RING_SLOTS * (uintptr_t)s_st.ubo_ring_half_cap;
        for (int st = 0; st < 2; st++) {
            for (int sl = 0; sl < 16; sl++) {
                uintptr_t up = (uintptr_t)s_st.last_ubo[st][sl].ptr;
                if (up >= ring_lo && up < ring_hi) {
                    s_st.last_ubo[st][sl].ptr       = NULL;
                    s_st.last_ubo[st][sl].size      = 0u;
                    s_st.last_ubo[st][sl].guest_src = NULL;
                    s_st.last_ubo[st][sl].guest_sz  = 0ull;
                    s_st.last_ubo_live_mask[st]    &= (uint16_t)~(1u << sl);
                    s_st.last_ubo_noncoh_mask[st]  &= (uint16_t)~(1u << sl);
                }
            }
        }
        for (int s = 0; s < 16; s++) {
            uintptr_t vp = (uintptr_t)s_st.last_vbo[s].ptr;
            if (vp >= ring_lo && vp < ring_hi) {
                s_st.last_vbo[s].ptr        = NULL;
                s_st.last_vbo[s].size       = 0u;
                s_st.last_vbo[s].stride     = 0u;
                s_st.last_vbo[s].guest_addr = 0ull;
                s_st.last_vbo[s].guest_size = 0ull;
                s_st.last_vbo[s].swap_sig   = 0ull;
                s_st.last_vbo_live_mask    &= (uint16_t)~(1u << s);
                s_st.last_vbo_noncoh_mask  &= (uint16_t)~(1u << s);
                s_st.dirty_vbo_mask        |= (1u << s);
            }
        }
        pos = 0u;
#if GX2_PROF
        s_ubo_frame_start_pos = 0u;
#endif
        s_st.ubo_batch_start = 0u;
    }
    uint8_t *dst = s_st.ubo_ring + (size_t)s_st.ubo_ring_half * s_st.ubo_ring_half_cap + pos;
    s_st.ubo_frame_used_mask |= (1u << s_st.ubo_ring_half);
    uint32_t new_pos = pos + size;
    s_st.ubo_ring_pos = new_pos;
    if (new_pos > s_st.ubo_half_hwm[s_st.ubo_ring_half]) {
        s_st.ubo_half_hwm[s_st.ubo_ring_half] = new_pos;
    }
    return dst;
}

// Wave Q5 C6: always_inline fast bump-pointer path + noinline wrap cold path (ubo_ring_alloc).
#define UBO_RING_ALLOC_FAST_AVAIL 1
static inline __attribute__((always_inline)) uint8_t *ubo_ring_alloc_fast(uint32_t size, uint32_t align) {
    if (__builtin_expect(align < 256u, 0)) align = 256u;
    uint32_t pos = (s_st.ubo_ring_pos + (align - 1u)) & ~(align - 1u);
    uint32_t cap = s_st.ubo_ring_half_cap;
    if (__builtin_expect(s_st.ubo_ring != NULL && size > 0u && size <= cap && pos <= cap - size, 1)) {
        uint32_t half = s_st.ubo_ring_half;
        uint8_t *dst  = s_st.ubo_ring + (size_t)half * cap + pos;
        s_st.ubo_frame_used_mask |= (1u << half);
        uint32_t new_pos = pos + size;
        s_st.ubo_ring_pos = new_pos;
        if (new_pos > s_st.ubo_half_hwm[half]) {
            s_st.ubo_half_hwm[half] = new_pos;
        }
        return dst;
    }
    return ubo_ring_alloc(size, align);
}

static inline void ubo_batch_begin(void) {
    s_st.ubo_batch_start       = s_st.ubo_ring_pos;
    s_st.ubo_batch_defer_dirty = true;
}

static inline void ubo_batch_end(void) {
    s_st.ubo_batch_defer_dirty = false;
#ifdef __WIIU__
    if (g_gx2_is_real_wiiu) return;
#endif
    uint32_t end_pos = s_st.ubo_ring_pos;
    if (end_pos > s_st.ubo_batch_start && s_st.ubo_ring) {
        uint8_t *rbase = s_st.ubo_ring + (size_t)s_st.ubo_ring_half * s_st.ubo_ring_half_cap;
        ubo_ring_mark_dirty_now(rbase + s_st.ubo_batch_start,
                                end_pos - s_st.ubo_batch_start,
                                GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    }
}

static __attribute__((noinline)) void bind_zero_cbuf(int stage, uint8_t bind) {
    if (bind & SHADER_PAK_BIND_TEX_FLAG) {
        uint32_t tex_slot = (uint32_t)(bind & 0x7Fu);
        if (tex_slot >= 16u || !s_st.zero_cbuf_tex_buf) return;
        GX2Sampler *pt = s_st.default_smp_pt ? s_st.default_smp_pt : gx2_default_sampler(false);
        set_stage_aux_tex_smp_dedup(stage, tex_slot, &s_st.zero_cbuf_tex, pt);
    } else {
        if (!s_st.zero_ubo) return;
        set_stage_ubo_dedup(stage, (uint32_t)bind, 256u, s_st.zero_ubo);
    }
}

static inline void ubo_copy_to_ring(uint8_t *dst, const uint8_t *src, uint32_t copy_sz, uint32_t sz) {
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _tm0 = prof_now();
#endif
#ifdef __WIIU__
    // Wave Q1 + R3d: Real Wii U uses Espresso PPC750CL dcbz + 64-bit lfd/stfd (or 32-bit lwz/stw)
    // with inline dcbst per 32B line (zero RFO, zero per-draw DCStoreRange; one sync drains all writes);
    // Cemu (!g_gx2_is_real_wiiu) falls straight into host-SIMD HLE memcpy(dst, src, copy_sz)!
    if (__builtin_expect(g_gx2_is_real_wiiu && sz > 0u, 1)) {
        ppc_copy_zero_dcbst(dst, src, copy_sz, sz);
        s_ring_dirty_sync = true;
    } else {
        memcpy(dst, src, copy_sz);
        if (__builtin_expect(copy_sz < sz, 0)) memset(dst + copy_sz, 0, sz - copy_sz);
    }
#else
    memcpy(dst, src, copy_sz);
    if (__builtin_expect(copy_sz < sz, 0)) memset(dst + copy_sz, 0, sz - copy_sz);
#endif
#if GX2_PROF && GX2_PROF_SUBDRAW
    s_prof.ubo_cpy_ns += prof_now() - _tm0;
#endif
}

// Stage a single UBO into ubo_ring + 2-way s_ring_ubo_cache/s_ring_ubo_cold in-place (ZERO MRU moves!).
// Wave J P3.3b: compile-time `force_snap` streamlines the default s_force_guest_ubo_snapshot==true
// fresh-miss path (keeping s_force_guest_ubo_snapshot=true 100% intact for Wii U GPU coherence!) and
// skips per-UBO ubo_ring_mark_dirty() when coalesced by ubo_batch_begin()/ubo_batch_end().
static inline uint8_t *stage_ubo_into_ring_entry(const uint8_t *src, uint32_t eff_sz, uint32_t sz,
                                                 uint32_t set, uint32_t pick_way, uint8_t prev_miss,
                                                 bool force_snap, bool *out_is_coh, uint32_t *out_dgen) {
#ifdef UBO_RING_ALLOC_FAST_AVAIL
    uint8_t *dst = ubo_ring_alloc_fast(sz, GX2_UNIFORM_BLOCK_ALIGNMENT);
#else
    uint8_t *dst = ubo_ring_alloc(sz, GX2_UNIFORM_BLOCK_ALIGNMENT);
#endif
    if (!dst) return NULL;
    uint32_t copy_sz = (eff_sz < sz) ? eff_sz : sz;
    ubo_copy_to_ring(dst, src, copy_sz, sz);
#if GX2_PROF
    s_prof.ubo_ring_misses++;
#endif
#ifdef __WIIU__
    if (!g_gx2_is_real_wiiu)
#endif
    ubo_ring_mark_dirty(dst, sz, GX2_INVALIDATE_MODE_UNIFORM_BLOCK);

    uint32_t pick = set * RING_UBO_WAYS + (pick_way & (RING_UBO_WAYS - 1u));
    uint32_t p0 = 0xFFFFFFFFu, p1 = 0u;
    bool is_guest = false;
    bool is_coh   = true;
    uint32_t dgen = 0u;
    if (__builtin_expect(g_guest_arena != NULL, 1)) {
        uintptr_t off = (uintptr_t)src - (uintptr_t)g_guest_arena;
        if (__builtin_expect(off < g_guest_arena_size, 1)) {
            is_guest = true;
            uint32_t cp0 = (uint32_t)(off >> COH_PAGE_SHIFT);
            uint32_t cp1 = (copy_sz > 0u) ? (uint32_t)((off + (uintptr_t)copy_sz - 1u) >> COH_PAGE_SHIFT) : cp0;
            if (force_snap || __builtin_expect(s_force_guest_ubo_snapshot, 1)) {
                if (__builtin_expect(cp0 < COH_MAX_PAGES, 1)) {
                    p0 = cp0;
                    p1 = (cp1 < COH_MAX_PAGES) ? cp1 : (COH_MAX_PAGES - 1u);
                }
                is_coh = true;
                dgen   = 0u;
            } else if (__builtin_expect(cp0 == cp1 && cp0 < COH_MAX_PAGES &&
                                        s_coh_zc_entry[cp0] == COH_ENT_PACK(3u, 1u) &&
                                        __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_RELAXED) == s_last_pool_change_gen, 1)) {
                p0     = cp0;
                p1     = cp0;
                is_coh = true;
                dgen   = 0u;
            } else {
                uint64_t ga = g_to_guest(src);
                dgen = gx2_guest_dirty_gen_at(ga, (uint64_t)copy_sz, &is_coh);
                if (!coh_page_range(ga, (uint64_t)copy_sz, &p0, &p1)) {
                    p0 = 0xFFFFFFFFu;
                }
            }
        }
    }
    RingUboCacheEntry *e = &s_ring_ubo_cache[pick];
    RingUboCacheCold  *c = &s_ring_ubo_cold[pick];
    e->src       = src;
    e->dst       = dst;
    e->gen       = s_ring_cache_gen;
    e->sub_gen   = s_coh_sub_gen;
    e->src_size  = eff_sz;
    e->sz_blocks = RING_UBO_PACK_SZ(sz, is_coh);
    e->mut_gen   = s_cur_mut_gen;
    c->p0        = p0;
    c->dgen      = dgen;
    c->p1_delta  = (p0 != 0xFFFFFFFFu && p1 >= p0) ? (uint16_t)(p1 - p0) : 0u;
    c->flags     = (uint8_t)((is_coh ? RING_UBO_COLD_COH : 0u) | (is_guest ? RING_UBO_COLD_GUEST : 0u));
    c->miss_streak = prev_miss;
    if (p0 != 0xFFFFFFFFu) {
        ring_ubo_occ_mark_range(p0, p1);
    }
    ring_ubo_lru_mark_mru(set, pick_way);
    if (out_is_coh) *out_is_coh = is_coh;
    if (out_dgen)   *out_dgen   = dgen;
    return dst;
}

static inline RingUboCacheEntry *ring_ubo_cache_lookup(const uint8_t *src, uint32_t eff_sz,
                                                       uint32_t set, int *out_reuse_way) {
    int reuse = -1;
    uint32_t base    = set * RING_UBO_WAYS;
    uint32_t cur_gen = s_ring_cache_gen;
    for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
        uint32_t idx = base + w;
        RingUboCacheEntry *e = &s_ring_ubo_cache[idx];
        if (e->src == src && e->gen == cur_gen && e->dst) {
            if (e->src_size < eff_sz) {
                if (reuse < 0) reuse = (int)w;
                continue;
            }
            RingUboCacheCold *c = &s_ring_ubo_cold[idx];
            uint32_t ep1 = (c->p0 != 0xFFFFFFFFu) ? (c->p0 + (uint32_t)c->p1_delta) : 0u;
            if (!mut_gen_pages_clean(c->p0, ep1, e->mut_gen)) {
                e->gen = 0u;
                if (reuse < 0) reuse = (int)w;
                continue;
            }
            bool matched = false;
            if (__builtin_expect(e->sub_gen == s_coh_sub_gen, 1)) {
                e->mut_gen = s_cur_mut_gen;
                matched = true;
            } else if ((c->flags & (RING_UBO_COLD_GUEST | RING_UBO_COLD_COH)) == RING_UBO_COLD_GUEST) {
                // Non-coherent (CPU_NO_ACCESS, !is_coh) guest UBOs: O(1) dirty_gen check skips compare!
                bool coh = false;
                uint32_t dgen = gx2_guest_dirty_gen_at(g_to_guest(src), (uint64_t)e->src_size, &coh);
                if (!coh && dgen == c->dgen) {
                    e->sub_gen     = s_coh_sub_gen;
                    e->mut_gen     = s_cur_mut_gen;
                    c->miss_streak = 0u;
                    matched = true;
                } else {
                    e->gen = 0u;
                    if (reuse < 0) reuse = (int)w;
                    continue;
                }
            } else {
                // High-miss dynamic coherent UBO fast-skip: after 2 consecutive cross-submit misses
                // on the same (src, eff_sz), skip wasted compare for 15 binds and re-probe on bind 16.
                if (c->miss_streak >= 2u && c->miss_streak < 17u) {
                    c->miss_streak = (uint8_t)(c->miss_streak + 1u);
                    e->gen = 0u;
                    if (reuse < 0) reuse = (int)w;
                    continue;
                }
                uint32_t esz = RING_UBO_UNPACK_SZ(e);
                uint32_t hsz = (e->src_size < esz) ? e->src_size : esz;
                const uint8_t *ea = src;
                const uint8_t *eb = e->dst;
                uint32_t ei = 0u;
                bool eq = true;
                for (; ei + 16u <= hsz; ei += 16u) {
                    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                    memcpy(&a0, ea + ei +  0u, 4u); memcpy(&b0, eb + ei +  0u, 4u);
                    memcpy(&a1, ea + ei +  4u, 4u); memcpy(&b1, eb + ei +  4u, 4u);
                    memcpy(&a2, ea + ei +  8u, 4u); memcpy(&b2, eb + ei +  8u, 4u);
                    memcpy(&a3, ea + ei + 12u, 4u); memcpy(&b3, eb + ei + 12u, 4u);
                    if (((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) != 0u) { eq = false; break; }
                }
                if (eq) {
                    for (; ei + 4u <= hsz; ei += 4u) {
                        uint32_t a0, b0;
                        memcpy(&a0, ea + ei, 4u); memcpy(&b0, eb + ei, 4u);
                        if (a0 != b0) { eq = false; break; }
                    }
                    for (; eq && ei < hsz; ei++) {
                        if (ea[ei] != eb[ei]) eq = false;
                    }
                }
                if (eq) {
                    e->sub_gen     = s_coh_sub_gen;
                    e->mut_gen     = s_cur_mut_gen;
                    c->miss_streak = 0u;
                    matched = true;
                } else {
                    c->miss_streak = (c->miss_streak < 17u) ? (uint8_t)(c->miss_streak + 1u) : 2u;
                    e->gen = 0u;
                    if (reuse < 0) reuse = (int)w;
                    continue;
                }
            }
            if (matched) {
                ring_ubo_lru_mark_mru(set, w);
                return e;
            }
        }
    }
    if (out_reuse_way) *out_reuse_way = reuse;
    return NULL;
}

// Fill the extra sentinel row at y = data_rows (4,096 B) with a monotonic per-upload nonce
// at 16-byte stride (256 stores vs 1,024): touches every 16-byte chunk read by Cemu v2.6's
// _quickStochasticHash() with 4x fewer stores while staying 100% invisible to texelFetch().
static inline void fill_tex2d_sentinel_row(uint8_t *row_dst, uint32_t row_bytes) {
    uint32_t n = ++s_tex2d_nonce;
    if (__builtin_expect(n == 0u, 0)) n = ++s_tex2d_nonce;
    uint32_t *w      = (uint32_t *)row_dst;
    uint32_t  nwords = row_bytes >> 2;
    uint32_t  c      = 0u;
    const uint32_t k = 0x9e3779b9u;
    for (uint32_t i = 0u; i < nwords; i += 4u) {
        w[i] = n ^ c;
        c += k;
    }
}

static __attribute__((noinline)) void fill_tex2d_rows(uint8_t *dst, uint32_t img_sz, uint32_t dst_row,
                            const uint8_t *src, uint64_t src_size, bool is_host_be,
                            uint32_t row_bytes, uint32_t data_rows, bool write_sentinel,
                            uint32_t *io_prev_written) {
    size_t data_bytes = (size_t)data_rows * (size_t)dst_row;
    if (data_bytes > (size_t)img_sz) data_bytes = (size_t)img_sz;
    // On real Wii U (SQ_ENDIAN_NONE = 0), tex2d buffers store native LE words:
    //   LE src (!is_host_be) -> memcpy; BE src (is_host_be) -> bswap32.
    // On Cemu 2.6 (!g_gx2_is_real_wiiu), tex2d buffers store BE words:
    //   LE src (!is_host_be) -> bswap32; BE src (is_host_be) -> memcpy.
    const bool need_bswap = (is_host_be == g_gx2_is_real_wiiu);
    if (dst_row == row_bytes) {
        size_t copy_sz = (src_size < (uint64_t)data_bytes) ? (size_t)src_size : data_bytes;
        size_t zero_end = copy_sz;
        if (io_prev_written) {
            size_t prev_sz = (size_t)(*io_prev_written);
            if (prev_sz > data_bytes) prev_sz = data_bytes;
            if (copy_sz < prev_sz) zero_end = prev_sz;
            *io_prev_written = (uint32_t)copy_sz;
        } else if (copy_sz < data_bytes) {
            zero_end = data_bytes;
        }
#ifdef __WIIU__
        if (__builtin_expect(g_gx2_is_real_wiiu, 1)) {
            if (__builtin_expect(!need_bswap, 1)) {
                ppc_copy_zero_dcbst(dst, src, (uint32_t)copy_sz, (uint32_t)zero_end);
            } else {
                copy_le32_to_be32(dst, src, copy_sz);
                if (copy_sz < zero_end) memset(dst + copy_sz, 0, zero_end - copy_sz);
                ppc_dcbst_range(dst, zero_end);
            }
            s_ring_dirty_sync = true;
        } else
#endif
        {
            if (need_bswap) copy_le32_to_be32(dst, src, copy_sz);
            else            memcpy(dst, src, copy_sz);
            if (copy_sz < zero_end) memset(dst + copy_sz, 0, zero_end - copy_sz);
        }
    } else {
        uint64_t rem = src_size;
        const uint8_t *sp = src;
        uint32_t y = 0u;
        for (; y < data_rows && rem > 0; y++) {
            uint32_t chunk = (rem < row_bytes) ? (uint32_t)rem : row_bytes;
            uint8_t *row_dst = dst + (size_t)y * dst_row;
            if (need_bswap) copy_le32_to_be32(row_dst, sp, chunk);
            else            memcpy(row_dst, sp, chunk);
            if (chunk < dst_row) memset(row_dst + chunk, 0, dst_row - chunk);
            sp  += chunk;
            rem -= chunk;
        }
        size_t written = (size_t)y * dst_row;
        size_t flush_end = written;
        if (io_prev_written) {
            size_t prev_sz = (size_t)(*io_prev_written);
            if (prev_sz > data_bytes) prev_sz = data_bytes;
            if (written < prev_sz) {
                memset(dst + written, 0, prev_sz - written);
                flush_end = prev_sz;
            }
            *io_prev_written = (uint32_t)written;
        } else if (written < data_bytes) {
            memset(dst + written, 0, data_bytes - written);
            flush_end = data_bytes;
        }
#ifdef __WIIU__
        if (g_gx2_is_real_wiiu) {
            ppc_dcbst_range(dst, flush_end);
            s_ring_dirty_sync = true;
        }
#else
        (void)flush_end;
#endif
    }
    if (!g_gx2_is_real_wiiu && write_sentinel && data_bytes + (size_t)dst_row <= (size_t)img_sz) {
        fill_tex2d_sentinel_row(dst + data_bytes, dst_row);
    }
}

// Fast multiplicative-hash lookup into stage-separated s_stage_tex2d_cache[stage] (128x4 = 512 entries/stage)
// with O(1) s_page_mut_gen validation and single-cacheline hot hits.
// Cross-submit validation: O(1) dirty_gen hit for !coh guest buffers; early-exit bswap32/memcmp compare for coh!
static inline RingTex2dCacheEntry *ring_tex2d_lookup(int stage, const uint8_t *src, uint32_t eff_sz,
                                                     bool is_host_be, uint32_t tex_w, uint32_t max_tex_h,
                                                     uint32_t *out_set, uint32_t *out_base) {
    uint32_t st_idx = (stage == 0) ? 0u : 1u;
    Tex2dPool *pool = (stage == 0) ? &s_vs_tex2d_pool : &s_fs_tex2d_pool;
    uint32_t kh = (((uint32_t)(uintptr_t)src >> 4) ^ (eff_sz >> 4) ^ (is_host_be ? 1u : 0u)) * 0x9e3779b1u;
    uint32_t set  = (kh >> 25) & (RING_TEX2D_SETS - 1u);
    uint32_t base = set * RING_TEX2D_WAYS;
    if (out_set)  *out_set  = set;
    if (out_base) *out_base = base;
    RingTex2dCacheEntry *tbl = s_stage_tex2d_cache[st_idx];
    uint32_t want_gen = pool->cache_gen;
    for (uint32_t w = 0; w < RING_TEX2D_WAYS; w++) {
        RingTex2dCacheEntry *e = &tbl[base + w];
        if (e->src == src &&
            e->gen == want_gen &&
            e->src_size == eff_sz &&
            e->slot != NULL &&
            e->tex_w == (uint16_t)tex_w &&
            e->max_tex_h == (uint16_t)max_tex_h &&
            e->is_host_be == is_host_be) {
            if (!mut_gen_pages_clean(e->p0, e->p1, e->mut_gen)) {
                invalidate_last_tex_ptr(&e->slot->tex);
                e->gen = 0u;
                return NULL;
            }
            if (e->sub_gen == s_coh_sub_gen) {
                e->mut_gen = s_cur_mut_gen;
                return e;
            }
            if (e->is_guest && !e->is_coh) {
                bool coh = false;
                uint32_t dgen = gx2_guest_dirty_gen_at(g_to_guest(src), (uint64_t)eff_sz, &coh);
                if (!coh && dgen == e->dirty_gen) {
                    e->sub_gen = s_coh_sub_gen;
                    e->mut_gen = s_cur_mut_gen;
                    return e;
                }
                invalidate_last_tex_ptr(&e->slot->tex);
                e->gen = 0u;
                return NULL;
            }
            if (e->miss_streak >= 2u && e->miss_streak < 17u) {
                e->miss_streak = (uint8_t)(e->miss_streak + 1u);
                invalidate_last_tex_ptr(&e->slot->tex);
                e->gen = 0u;
                return NULL;
            }
            bool match;
            if (e->quick_hash == 0ull) {
                const uint8_t *img = e->slot->buf;
                const bool need_bswap = (e->is_host_be == g_gx2_is_real_wiiu);
                if (need_bswap) {
                    match = buf_eq_bswap32(src, img, eff_sz);
                } else {
                    uint32_t ei = 0u;
                    match = true;
                    for (; ei + 16u <= eff_sz; ei += 16u) {
                        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                        memcpy(&a0, src + ei +  0u, 4u); memcpy(&b0, img + ei +  0u, 4u);
                        memcpy(&a1, src + ei +  4u, 4u); memcpy(&b1, img + ei +  4u, 4u);
                        memcpy(&a2, src + ei +  8u, 4u); memcpy(&b2, img + ei +  8u, 4u);
                        memcpy(&a3, src + ei + 12u, 4u); memcpy(&b3, img + ei + 12u, 4u);
                        if (((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) != 0u) { match = false; break; }
                    }
                    if (match) {
                        for (; ei + 4u <= eff_sz; ei += 4u) {
                            uint32_t a0, b0;
                            memcpy(&a0, src + ei, 4u); memcpy(&b0, img + ei, 4u);
                            if (a0 != b0) { match = false; break; }
                        }
                        for (; match && ei < eff_sz; ei++) {
                            if (src[ei] != img[ei]) match = false;
                        }
                    }
                }
            } else {
                match = (ubo_quick_hash(src, (uint64_t)eff_sz) == e->quick_hash);
            }
            if (match) {
                e->sub_gen     = s_coh_sub_gen;
                e->mut_gen     = s_cur_mut_gen;
                e->miss_streak = 0u;
                return e;
            }
            // Coherent UI/font UBO overwritten across mid-frame submits: invalidate stale tex2d entry!
            e->miss_streak = (e->miss_streak < 17u) ? (uint8_t)(e->miss_streak + 1u) : 2u;
            invalidate_last_tex_ptr(&e->slot->tex);
            e->gen = 0u;
            return NULL;
        }
    }
    return NULL;
}

static __attribute__((noinline)) RingTex2dCacheEntry *ring_tex2d_stage(int stage, const uint8_t *src, uint32_t eff_sz,
                                                                       bool is_host_be, uint32_t tex_w, uint32_t max_tex_h,
                                                                       uint32_t set, uint32_t base,
                                                                       uint32_t *out_img_sz) {
    uint32_t   st_idx = (stage == 0) ? 0u : 1u;
    Tex2dPool *pool   = (stage == 0) ? &s_vs_tex2d_pool : &s_fs_tex2d_pool;
    uint32_t   tier   = tex2d_tier_for_size(eff_sz);
    if (tier > TEX2D_TIER_M) tier = TEX2D_TIER_M;

    Tex2dPoolSlot *slot = tex2d_pool_alloc(pool, tier);
    if (!slot) return NULL;
    if (out_img_sz) *out_img_sz = slot->img_sz;

    uint32_t row_bytes = tex_w << 4;
    fill_tex2d_rows(slot->buf, slot->img_sz, slot->dst_row, src, (uint64_t)eff_sz,
                    is_host_be, row_bytes, slot->data_rows, true, &slot->prev_written_bytes);
#ifdef __WIIU__
    if (!g_gx2_is_real_wiiu)
#endif
    tex2d_pool_mark_dirty(pool, tier, slot);

    // Pick cache slot AFTER tex2d_pool_alloc (in case it wrapped and bumped pool->cache_gen)
    uint32_t cur_gen = pool->cache_gen;
    RingTex2dCacheEntry *tbl = s_stage_tex2d_cache[st_idx];
    uint32_t pick = base + (s_stage_tex2d_rr[st_idx][set]++ & (RING_TEX2D_WAYS - 1u));
    for (uint32_t w = 0; w < RING_TEX2D_WAYS; w++) {
        if (tbl[base + w].src == src && tbl[base + w].src_size == eff_sz && tbl[base + w].gen != cur_gen) {
            pick = base + w;
            break;
        }
        if (tbl[base + w].gen != cur_gen) {
            pick = base + w;
        }
    }
    RingTex2dCacheEntry *ce = &tbl[pick];
    uint8_t prev_miss = (ce->src == src && ce->src_size == eff_sz) ? ce->miss_streak : 0u;
    ce->gen         = cur_gen;
    ce->sub_gen     = s_coh_sub_gen;
    ce->src         = src;
    ce->src_size    = eff_sz;
    ce->miss_streak = prev_miss;
    // Direct compare against slot->buf[0..eff_sz) when contiguous; fallback hash only for non-contiguous layouts
    uint32_t data_bytes = slot->data_rows * slot->dst_row;
    ce->quick_hash = (slot->dst_row == row_bytes && (uint64_t)eff_sz <= (uint64_t)data_bytes)
                   ? 0ull : ubo_quick_hash(src, (uint64_t)eff_sz);
    ce->tex_w      = (uint16_t)tex_w;
    ce->max_tex_h  = (uint16_t)max_tex_h;
    ce->is_host_be = is_host_be;
    ce->mut_gen    = s_cur_mut_gen;
    uint32_t p0 = 0xFFFFFFFFu, p1 = 0u;
    bool is_guest = false;
    bool is_coh   = true;
    uint32_t dgen = 0u;
    if (g_guest_arena && src >= g_guest_arena && src < g_guest_arena + g_guest_arena_size) {
        uintptr_t off = (uintptr_t)src - (uintptr_t)g_guest_arena;
        uint32_t  gp0 = (uint32_t)(off >> 16);
        uint32_t  gp1 = (eff_sz > 0u) ? (uint32_t)((off + (uintptr_t)eff_sz - 1u) >> 16) : gp0;
        is_guest = true;
        if (__builtin_expect(gp0 == gp1 && ubo_page_64k_is_known_coh(gp0), 1)) {
            uint32_t cp0 = (uint32_t)(off >> COH_PAGE_SHIFT);
            uint32_t cp1 = (eff_sz > 0u) ? (uint32_t)((off + (uintptr_t)eff_sz - 1u) >> COH_PAGE_SHIFT) : cp0;
            if (__builtin_expect(cp0 < COH_MAX_PAGES, 1)) {
                p0 = cp0;
                p1 = (cp1 < COH_MAX_PAGES) ? cp1 : (COH_MAX_PAGES - 1u);
            }
            is_coh = true;
            dgen   = 0u;
        } else {
            uint64_t ga = g_to_guest(src);
            dgen = gx2_guest_dirty_gen_at(ga, (uint64_t)eff_sz, &is_coh);
            if (is_coh && gp0 == gp1 &&
                __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == s_last_pool_change_gen) {
                ubo_page_64k_mark_coh(gp0);
            }
            if (!coh_page_range(ga, (uint64_t)eff_sz, &p0, &p1)) {
                p0 = 0xFFFFFFFFu;
            }
        }
    }
    ce->p0        = p0;
    ce->p1        = p1;
    if (p0 != 0xFFFFFFFFu) {
        aux_occ_mark_range(p0, p1);
        if (p0 < s_stage_tex2d_min_p[st_idx]) s_stage_tex2d_min_p[st_idx] = p0;
        if (p1 > s_stage_tex2d_max_p[st_idx]) s_stage_tex2d_max_p[st_idx] = p1;
    }
    ce->is_guest  = is_guest;
    ce->is_coh    = is_coh;
    ce->dirty_gen = dgen;
    ce->slot      = slot;
    return ce;
}

static __attribute__((noinline)) void bind_raw_ubo_block(int stage, uint32_t gx2_slot,
                                                         const uint8_t *src, uint64_t src_size,
                                                         uint32_t max_sz) {
    if (!src || !src_size) {
        if (s_st.zero_ubo) {
            set_stage_ubo_dedup(stage, gx2_slot, 256u, s_st.zero_ubo);
        }
        return;
    }
    uint32_t clamp_sz = (max_sz && max_sz <= 65536u) ? max_sz : 65536u;
    uint32_t eff_sz   = (src_size > (uint64_t)clamp_sz) ? clamp_sz : (uint32_t)src_size;
    uint32_t sz       = (eff_sz + 255u) & ~255u;
    // Ultra-fast per-slot superset dedup BEFORE page table / flush / ring copy!
    if (stage < 2 && gx2_slot < 16u &&
        s_st.last_ubo[stage][gx2_slot].guest_src == src &&
        s_st.last_ubo[stage][gx2_slot].size >= sz &&
        s_st.last_ubo[stage][gx2_slot].guest_sz >= (uint64_t)eff_sz) {
        return;
    }

    // Zero-copy MEM2 UBO fast path (allows src_size > clamp_sz clamped to sz):
    // 1. Check packed 4 KiB s_coh_zc_entry[cp0] FIRST:
    //    - state == 3 (banned UI ring / CPU-mutated): jump straight to ring-cache fallback!
    //    - COH_ENT_FRAME(ent0) == cur_f && st0 != 2u (already probed/failed this frame): fast-skip
    //      gx2_guest_range_is_coherent() + coh_zc_try_bind() straight to ring-cache fallback!
    //    - ent == PACK(2, cur_f) && slab(s) flushed: straight to set_stage_ubo_dedup (0 lwsyncs, 0 external calls)!
    // 2. Static non-coherent pools not mutated mid-replay
    // 3. Multi-buffered coherent pools (e.g. gsys 24 MiB ring) verified retired across frames by coh_zc_try_bind()
    //    with 64 KiB slab flushing (single-buffered/reused UI rings like nw::lyt stay in ubo_ring!)
    if (!s_force_guest_ubo_snapshot && g_guest_arena &&
        src >= g_guest_arena &&
        src < g_guest_arena + g_guest_arena_size &&
        ((uintptr_t)src & 255u) == 0u &&
        (size_t)(src - g_guest_arena) + (size_t)sz <= g_guest_arena_size) {
        uint64_t ga   = g_to_guest(src);
        uint32_t cp0  = (uint32_t)((ga - GUEST_LO) >> COH_PAGE_SHIFT);
        uint32_t cp1  = (uint32_t)(((ga + (uint64_t)sz - 1ull) - GUEST_LO) >> COH_PAGE_SHIFT);
        uint32_t ent0 = (cp0 < COH_MAX_PAGES) ? s_coh_zc_entry[cp0] : COH_ENT_PACK(3u, 0u);
        uint32_t st0  = COH_ENT_STATE(ent0);
        if (__builtin_expect(st0 != 3u, 1)) {
            const bool have_noncoh_state6 = (COH_ENT_STATE(COH_ENT_PACK(6u, 0u)) == 6u);
            bool nc_mutated_to_ring = false;
            if (have_noncoh_state6 && cp0 == cp1 && st0 == 6u) {
                // State 6 packs the observed 64 KiB page dirty_gen (low 29 bits) when this
                // non-coherent page was first bound. Truly static BFRES UBOs never change dgen
                // and stay zero-copy; dynamic CPU_CACHED UBOs flushed every frame on Core 1
                // (e.g. FieldUnitModelMgr tree/weed env UBO) bump dirty_gen and are immediately
                // banned to ubo_ring so Core 1 never overwrites in-flight GPU UBO data!
                uint32_t gp0 = (uint32_t)((ga - GUEST_LO) >> 16);
                if (__builtin_expect(gp0 < GX2_DIRTY_PAGES &&
                                     __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == s_last_pool_change_gen, 1)) {
                    uint32_t dgen = __atomic_load_n(&g_gx2_page_dirty_gen[gp0], __ATOMIC_ACQUIRE);
                    if (__builtin_expect((dgen & 0x1FFFFFFFu) != COH_ENT_FRAME(ent0), 0)) {
                        coh_zc_mark_banned_page(cp0);
                        nc_mutated_to_ring = true;
                    } else {
                        uint32_t nc_set  = nc_ubo_cache_set(ga);
                        uint32_t nc_base = nc_set * NC_UBO_CACHE_WAYS;
                        for (uint32_t w = 0u; w < NC_UBO_CACHE_WAYS; w++) {
                            NcUboCacheEntry *nce = &s_nc_ubo_cache[nc_base + w];
                            if (nce->ga == ga && nce->sz >= sz &&
                                nce->sub_gen == s_coh_sub_gen && nce->mut_gen == s_cur_mut_gen) {
#if GX2_PROF
                                s_prof.ubo_zc_hits++;
#endif
                                zc_pages_set(s_zc_ubo_pages, ga, sz);
                                set_stage_ubo_dedup(stage, gx2_slot, sz, src);
                                if (stage < 2 && gx2_slot < 16u) {
                                    if (s_st.last_ubo[stage][gx2_slot].guest_src != src ||
                                        s_st.last_ubo[stage][gx2_slot].guest_sz < (uint64_t)eff_sz) {
                                        s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                                        s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
                                        s_st.last_ubo[stage][gx2_slot].guest_coh  = false;
                                        s_st.last_ubo[stage][gx2_slot].guest_dgen = nce->dgen;
                                        s_st.last_ubo_live_mask[stage]   |= (uint16_t)(1u << gx2_slot);
                                        s_st.last_ubo_noncoh_mask[stage] |= (uint16_t)(1u << gx2_slot);
                                    }
                                }
                                return;
                            }
                        }
                        gx2_flush_guest_buffer_noncoh(ga, sz);
                        s_local_noncoh_bump_gen++;
                        uint32_t dgen_after = __atomic_load_n(&g_gx2_page_dirty_gen[gp0], __ATOMIC_ACQUIRE);
                        if (__builtin_expect((dgen_after & 0x1FFFFFFFu) != COH_ENT_FRAME(ent0), 0)) {
                            coh_zc_mark_banned_page(cp0);
                            nc_mutated_to_ring = true;
                        } else {
#if GX2_PROF
                            s_prof.ubo_zc_hits++;
#endif
                            zc_pages_set(s_zc_ubo_pages, ga, sz);
                            uint32_t pick = nc_base + (s_nc_ubo_rr[nc_set]++ & 1u);
                            for (uint32_t w = 0u; w < NC_UBO_CACHE_WAYS; w++) {
                                if (s_nc_ubo_cache[nc_base + w].ga == ga ||
                                    s_nc_ubo_cache[nc_base + w].sub_gen != s_coh_sub_gen) {
                                    pick = nc_base + w;
                                    break;
                                }
                            }
                            s_nc_ubo_cache[pick].ga      = ga;
                            s_nc_ubo_cache[pick].sz      = sz;
                            s_nc_ubo_cache[pick].dgen    = dgen;
                            s_nc_ubo_cache[pick].sub_gen = s_coh_sub_gen;
                            s_nc_ubo_cache[pick].mut_gen = s_cur_mut_gen;
                            set_stage_ubo_dedup(stage, gx2_slot, sz, src);
                            if (stage < 2 && gx2_slot < 16u) {
                                if (s_st.last_ubo[stage][gx2_slot].guest_src != src ||
                                    s_st.last_ubo[stage][gx2_slot].guest_sz < (uint64_t)eff_sz) {
                                    s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                                    s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
                                    s_st.last_ubo[stage][gx2_slot].guest_coh  = false;
                                    s_st.last_ubo[stage][gx2_slot].guest_dgen = dgen;
                                    s_st.last_ubo_live_mask[stage]   |= (uint16_t)(1u << gx2_slot);
                                    s_st.last_ubo_noncoh_mask[stage] |= (uint16_t)(1u << gx2_slot);
                                }
                            }
                            return;
                        }
                    }
                }
            }

            uint32_t cur_f    = coh_cur_frame();
            uint32_t want_ent = COH_ENT_PACK(2u, cur_f);
            if (__builtin_expect(!nc_mutated_to_ring && ent0 == want_ent, 1)) {
                uint32_t sl0 = cp0 >> (COH_FLUSH_SHIFT - COH_PAGE_SHIFT);
                if (__builtin_expect(cp0 == cp1, 1)) {
                    if (__builtin_expect(s_coh_zc_flushed_slab[sl0] == s_coh_sub_gen, 1)) {
#if GX2_PROF
                        s_prof.ubo_coh_zc_hits++;
#endif
                        set_stage_ubo_dedup(stage, gx2_slot, sz, src);
                        if (stage < 2 && gx2_slot < 16u) {
                            if (s_st.last_ubo[stage][gx2_slot].guest_src != src ||
                                s_st.last_ubo[stage][gx2_slot].guest_sz < (uint64_t)eff_sz) {
                                s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                                s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
                                s_st.last_ubo[stage][gx2_slot].guest_coh  = true;
                                s_st.last_ubo[stage][gx2_slot].guest_dgen = 0u;
                                s_st.last_ubo_live_mask[stage]   |= (uint16_t)(1u << gx2_slot);
                                s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~(1u << gx2_slot);
                            }
                        }
                        return;
                    }
                } else if (cp1 < COH_MAX_PAGES) {
                    uint32_t sl1 = cp1 >> (COH_FLUSH_SHIFT - COH_PAGE_SHIFT);
                    if (s_coh_zc_flushed_slab[sl0] == s_coh_sub_gen &&
                        (sl1 == sl0 || s_coh_zc_flushed_slab[sl1] == s_coh_sub_gen)) {
                        bool all_hit = true;
                        for (uint32_t p = cp0 + 1u; p <= cp1; p++) {
                            if (s_coh_zc_entry[p] != want_ent) { all_hit = false; break; }
                        }
                        if (all_hit) {
#if GX2_PROF
                            s_prof.ubo_coh_zc_hits++;
#endif
                            set_stage_ubo_dedup(stage, gx2_slot, sz, src);
                            if (stage < 2 && gx2_slot < 16u) {
                                if (s_st.last_ubo[stage][gx2_slot].guest_src != src ||
                                    s_st.last_ubo[stage][gx2_slot].guest_sz < (uint64_t)eff_sz) {
                                    s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                                    s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
                                    s_st.last_ubo[stage][gx2_slot].guest_coh  = true;
                                    s_st.last_ubo[stage][gx2_slot].guest_dgen = 0u;
                                }
                            }
                            return;
                        }
                    }
                }
            }
            // Fast-skip gx2_guest_dirty_gen_at() + coh_zc_try_bind() when page cp0 was
            // already probed/rejected for zero-copy on this frame (st0 != 2u && st0 != 6u)!
            if (__builtin_expect(!nc_mutated_to_ring && !(COH_ENT_FRAME(ent0) == cur_f && st0 != 2u && st0 != 6u), 1)) {
                bool banned = false;
                if (cp1 > cp0) {
                    uint32_t end_p = (cp1 < COH_MAX_PAGES) ? cp1 : (COH_MAX_PAGES - 1u);
                    for (uint32_t p = cp0 + 1u; p <= end_p; p++) {
                        if (COH_ENT_STATE(s_coh_zc_entry[p]) == 3u) { banned = true; break; }
                    }
                }
                if (!banned) {
#if GX2_PROF && GX2_PROF_SUBDRAW
                    uint64_t _tc0 = prof_now();
#endif
                    // Combine coherency + dirty_gen into ONE call (1 lwsync instead of 4!).
                    // Skip gx2_guest_dirty_gen_at() completely when page cp0 is already in a
                    // coherent-tracked state (1, 2, 4, 5) and no pool changed since submit start!
                    (void)gx2_guest_range_is_coherent;
                    bool is_coh = false;
                    uint32_t dgen = 0u;
                    if (__builtin_expect(cp0 == cp1 &&
                                         (st0 == 2u || st0 == 1u ||
                                          (have_noncoh_state6 && (st0 == 4u || st0 == 5u))) &&
                                         __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_RELAXED) == s_last_pool_change_gen, 1)) {
                        is_coh = true;
                    } else {
                        dgen = gx2_guest_dirty_gen_at(ga, (uint64_t)sz, &is_coh);
                    }
#if GX2_PROF && GX2_PROF_SUBDRAW
                    s_prof.ubo_coh_ns += prof_now() - _tc0;
#endif
                    if (!is_coh) {
                        uint32_t end_p = (cp1 < COH_MAX_PAGES) ? cp1 : (COH_MAX_PAGES - 1u);
                        bool nc_dyn = false;
                        if (have_noncoh_state6) {
                            for (uint32_t p = cp0; p <= end_p; p++) {
                                uint32_t pe = s_coh_zc_entry[p];
                                uint32_t gp = p >> (16u - COH_PAGE_SHIFT);
                                if (COH_ENT_STATE(pe) == 6u && gp < GX2_DIRTY_PAGES) {
                                    uint32_t pd = __atomic_load_n(&g_gx2_page_dirty_gen[gp], __ATOMIC_RELAXED);
                                    if ((pd & 0x1FFFFFFFu) != COH_ENT_FRAME(pe)) {
                                        nc_dyn = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!nc_dyn) {
                            gx2_flush_guest_buffer_noncoh(ga, sz);
                            s_local_noncoh_bump_gen++;
                            if (have_noncoh_state6) {
                                for (uint32_t p = cp0; p <= end_p; p++) {
                                    uint32_t pe = s_coh_zc_entry[p];
                                    uint32_t gp = p >> (16u - COH_PAGE_SHIFT);
                                    if (COH_ENT_STATE(pe) == 6u && gp < GX2_DIRTY_PAGES) {
                                        uint32_t pd = __atomic_load_n(&g_gx2_page_dirty_gen[gp], __ATOMIC_RELAXED);
                                        if ((pd & 0x1FFFFFFFu) != COH_ENT_FRAME(pe)) {
                                            nc_dyn = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (nc_dyn) {
                            for (uint32_t p = cp0; p <= end_p; p++) {
                                coh_zc_mark_banned_page(p);
                            }
                        } else {
#if GX2_PROF
                            s_prof.ubo_zc_hits++;
#endif
                            zc_pages_set(s_zc_ubo_pages, ga, sz);
                            if (have_noncoh_state6) {
                                for (uint32_t p = cp0; p <= end_p; p++) {
                                    uint32_t gp = p >> (16u - COH_PAGE_SHIFT);
                                    uint32_t pd = (gp < GX2_DIRTY_PAGES)
                                                ? __atomic_load_n(&g_gx2_page_dirty_gen[gp], __ATOMIC_RELAXED)
                                                : dgen;
                                    s_coh_zc_entry[p] = COH_ENT_PACK(6u, pd & 0x1FFFFFFFu);
                                }
                                if (cp0 == cp1 && cp0 < COH_MAX_PAGES) {
                                    uint32_t nc_set  = nc_ubo_cache_set(ga);
                                    uint32_t nc_base = nc_set * NC_UBO_CACHE_WAYS;
                                    uint32_t pick = nc_base + (s_nc_ubo_rr[nc_set]++ & 1u);
                                    for (uint32_t w = 0u; w < NC_UBO_CACHE_WAYS; w++) {
                                        if (s_nc_ubo_cache[nc_base + w].ga == ga ||
                                            s_nc_ubo_cache[nc_base + w].sub_gen != s_coh_sub_gen) {
                                            pick = nc_base + w;
                                            break;
                                        }
                                    }
                                    s_nc_ubo_cache[pick].ga      = ga;
                                    s_nc_ubo_cache[pick].sz      = sz;
                                    s_nc_ubo_cache[pick].dgen    = dgen;
                                    s_nc_ubo_cache[pick].sub_gen = s_coh_sub_gen;
                                    s_nc_ubo_cache[pick].mut_gen = s_cur_mut_gen;
                                }
                            }
                            set_stage_ubo_dedup(stage, gx2_slot, sz, src);
                            if (stage < 2 && gx2_slot < 16u) {
                                if (s_st.last_ubo[stage][gx2_slot].guest_src != src ||
                                    s_st.last_ubo[stage][gx2_slot].guest_sz < (uint64_t)eff_sz) {
                                    s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                                    s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
                                    s_st.last_ubo[stage][gx2_slot].guest_coh  = false;
                                    s_st.last_ubo[stage][gx2_slot].guest_dgen = dgen;
                                    s_st.last_ubo_live_mask[stage]   |= (uint16_t)(1u << gx2_slot);
                                    s_st.last_ubo_noncoh_mask[stage] |= (uint16_t)(1u << gx2_slot);
                                }
                            }
                            return;
                        }
                    } else if (coh_zc_try_bind(ga, sz, true)) {
#if GX2_PROF
                        s_prof.ubo_coh_zc_hits++;
#endif
                        zc_pages_set(s_zc_ubo_pages, ga, sz);
                        set_stage_ubo_dedup(stage, gx2_slot, sz, src);
                        if (stage < 2 && gx2_slot < 16u) {
                            if (s_st.last_ubo[stage][gx2_slot].guest_src != src ||
                                s_st.last_ubo[stage][gx2_slot].guest_sz < (uint64_t)eff_sz) {
                                s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                                s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
                                s_st.last_ubo[stage][gx2_slot].guest_coh  = true;
                                s_st.last_ubo[stage][gx2_slot].guest_dgen = 0u;
                                s_st.last_ubo_live_mask[stage]   |= (uint16_t)(1u << gx2_slot);
                                s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~(1u << gx2_slot);
                            }
                        }
                        return;
                    }
                }
            }
        }
    }

    // Per-half-ring UBO copy cache keyed on src alone (2-way x 1,024 sets, 1-bit LRU, zero MRU moves!)
    uint32_t set = (uint32_t)((((uintptr_t)src >> 8) ^ ((uintptr_t)src >> 14)) & (RING_UBO_SETS - 1u));
    int reuse_way = -1;
    RingUboCacheEntry *e = ring_ubo_cache_lookup(src, eff_sz, set, &reuse_way);
    if (e) {
#if GX2_PROF
        s_prof.ubo_cache_hits++;
#endif
        uint32_t idx    = (uint32_t)(e - s_ring_ubo_cache);
        bool     e_coh  = RING_UBO_IS_COH(e);
        uint32_t e_dgen = e_coh ? 0u : s_ring_ubo_cold[idx].dgen;
        set_stage_ubo_dedup(stage, gx2_slot, RING_UBO_UNPACK_SZ(e), e->dst);
        if (stage < 2 && gx2_slot < 16u) {
            s_st.last_ubo[stage][gx2_slot].guest_src  = src;
            s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)e->src_size;
            s_st.last_ubo[stage][gx2_slot].guest_coh  = e_coh;
            s_st.last_ubo[stage][gx2_slot].guest_dgen = e_dgen;
            s_st.last_ubo_live_mask[stage] |= (uint16_t)(1u << gx2_slot);
            if (!e_coh) s_st.last_ubo_noncoh_mask[stage] |= (uint16_t)(1u << gx2_slot);
            else        s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~(1u << gx2_slot);
        }
        return;
    }

    uint32_t base = set * RING_UBO_WAYS;
    uint32_t pick_way;
    if (reuse_way >= 0) {
        pick_way = (uint32_t)reuse_way;
    } else {
        pick_way = RING_UBO_WAYS;
        for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
            if (s_ring_ubo_cache[base + w].gen != s_ring_cache_gen) {
                pick_way = w;
                break;
            }
        }
        if (pick_way == RING_UBO_WAYS) {
            pick_way = ring_ubo_lru_victim(set);
        }
    }
    uint32_t pick_idx  = base + pick_way;
    uint8_t  prev_miss = (s_ring_ubo_cache[pick_idx].src == src && s_ring_ubo_cache[pick_idx].src_size == eff_sz)
                       ? s_ring_ubo_cold[pick_idx].miss_streak : 0u;
    bool     staged_coh  = true;
    uint32_t staged_dgen = 0u;
    uint8_t *dst = stage_ubo_into_ring_entry(src, eff_sz, sz, set, pick_way, prev_miss,
                                             false, &staged_coh, &staged_dgen);
    if (!dst) return;
    set_stage_ubo_dedup(stage, gx2_slot, sz, dst);
    if (stage < 2 && gx2_slot < 16u) {
        s_st.last_ubo[stage][gx2_slot].guest_src  = src;
        s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
        s_st.last_ubo[stage][gx2_slot].guest_coh  = staged_coh;
        s_st.last_ubo[stage][gx2_slot].guest_dgen = staged_dgen;
        s_st.last_ubo_live_mask[stage] |= (uint16_t)(1u << gx2_slot);
        if (!staged_coh) s_st.last_ubo_noncoh_mask[stage] |= (uint16_t)(1u << gx2_slot);
        else             s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~(1u << gx2_slot);
    }
}

// R3b + Wave J P3.3a/b: Single merged ring-UBO miss handler called directly from bind_ubo_block_fast()
// with precomputed (set, way_to_evict, same_src_mask): when same_src_mask == 0u (>90% of fresh per-frame
// misses!), skips the 78-line re-scan loop completely and jumps straight to streamlined snap staging!
static __attribute__((noinline)) void stage_and_bind_ring_ubo_miss(int stage, uint32_t gx2_slot,
                                                                   const uint8_t *src, uint32_t eff_sz,
                                                                   uint32_t sz, uint32_t set,
                                                                   uint32_t way_to_evict,
                                                                   uint32_t same_src_mask) {
    // Wave Q8 Cut 4: Off inline bind_ubo_block_fast() hot path — probe CPU_NO_ACCESS zero-copy only on ring miss!
    if (__builtin_expect(__atomic_load_n(&g_nvn_has_no_access_pool, __ATOMIC_RELAXED) != 0u, 0)) {
        if (__builtin_expect(try_bind_cpu_no_access_ubo(stage, gx2_slot, src, eff_sz, sz), 0)) {
            return;
        }
    }
    uint32_t base    = set * RING_UBO_WAYS;
    uint32_t cur_gen = s_ring_cache_gen;
    if (__builtin_expect(s_static_ubo_live_cnt != 0u &&
                         eff_sz >= 8u && eff_sz <= STATIC_UBO_MAX_BYTES, 0)) {
        StaticUboEntry *se = static_ubo_lookup(src, eff_sz);
        if (se != NULL) {
            static_ubo_bind_and_cache(stage, gx2_slot, src, set, way_to_evict, se);
            return;
        }
    }
    if (__builtin_expect(same_src_mask == 0u, 1)) {
        if (__builtin_expect(eff_sz >= 8u && eff_sz <= STATIC_UBO_MAX_BYTES &&
                             sz <= STATIC_UBO_SLOT_BYTES &&
                             !src_is_known_coh_64k(src, eff_sz), 0)) {
            StaticUboEntry *se = static_ubo_maybe_promote(src, eff_sz, sz);
            if (se != NULL) {
                static_ubo_bind_and_cache(stage, gx2_slot, src, set, way_to_evict, se);
                return;
            }
        }
        uint32_t pick_way = RING_UBO_WAYS;
        for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
            if (s_ring_ubo_cache[base + w].gen != cur_gen) {
                pick_way = w;
                break;
            }
        }
        if (pick_way == RING_UBO_WAYS) {
            pick_way = way_to_evict & (RING_UBO_WAYS - 1u);
        }
        uint32_t pick_idx  = base + pick_way;
        uint8_t  prev_miss = (s_ring_ubo_cache[pick_idx].src == src && s_ring_ubo_cache[pick_idx].src_size == eff_sz)
                           ? s_ring_ubo_cold[pick_idx].miss_streak : 0u;
        uint8_t *dst = stage_ubo_into_ring_entry(src, eff_sz, sz, set, pick_way, prev_miss,
                                                 true, NULL, NULL);
        if (!dst) return;
        if (__builtin_expect((uint32_t)stage < 2u && gx2_slot < 16u, 1)) {
#ifdef __WIIU__
            if (gx2_slot < UBO_SLOT_PREV_SLOTS) {
                const uint8_t *prev_src = s_st.last_ubo[stage][gx2_slot].guest_src;
                const void    *prev_ptr = s_st.last_ubo[stage][gx2_slot].ptr;
                if (prev_src != NULL && prev_src != src && prev_ptr != NULL && prev_ptr != (const void *)prev_src) {
                    UboSlotPrev *spv = &s_ubo_slot_prev[stage][gx2_slot];
                    spv->src      = prev_src;
                    spv->dst      = prev_ptr;
                    spv->src_size = (uint32_t)s_st.last_ubo[stage][gx2_slot].guest_sz;
                    spv->bind_sz  = s_st.last_ubo[stage][gx2_slot].size;
                    spv->ring_gen = s_ring_cache_gen;
                    spv->sub_gen  = s_coh_sub_gen;
                    spv->dgen     = s_st.last_ubo[stage][gx2_slot].guest_dgen;
                    spv->mut_gen  = s_cur_mut_gen;
                    spv->is_coh   = s_st.last_ubo[stage][gx2_slot].guest_coh ? 1u : 0u;
                }
            }
#endif
            if (s_st.last_ubo[stage][gx2_slot].ptr != dst ||
                s_st.last_ubo[stage][gx2_slot].size < sz) {
                s_st.last_ubo[stage][gx2_slot].ptr  = dst;
                s_st.last_ubo[stage][gx2_slot].size = sz;
#if GX2_PROF
                s_prof.ubo_gx2_calls++;
#if GX2_PROF_SUBDRAW
                uint64_t _ts0 = prof_now();
#endif
#endif
                if (stage == 0) GX2SetVertexUniformBlock(gx2_slot, sz, (void *)dst);
                else            GX2SetPixelUniformBlock(gx2_slot, sz, (void *)dst);
#if GX2_PROF && GX2_PROF_SUBDRAW
                s_prof.ubo_set_ns += prof_now() - _ts0;
#endif
            }
            s_st.last_ubo[stage][gx2_slot].guest_src  = src;
            s_st.last_ubo[stage][gx2_slot].guest_sz   = eff_sz;
            s_st.last_ubo[stage][gx2_slot].guest_coh  = true;
            s_st.last_ubo[stage][gx2_slot].guest_dgen = 0u;
            uint16_t slot_bit = (uint16_t)(1u << gx2_slot);
            s_st.last_ubo_live_mask[stage]   |= slot_bit;
            s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~slot_bit;
        }
        return;
    }

    int      reuse_way = -1;
    RingUboCacheEntry *hit = NULL;
    // Only validate ways flagged in same_src_mask — handles cross-submit & mut_gen-changed hits!
    for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
        if (!((same_src_mask >> w) & 1u)) continue;
        uint32_t idx = base + w;
        RingUboCacheEntry *e = &s_ring_ubo_cache[idx];
        if (e->src == src && e->gen == cur_gen && e->dst != NULL) {
            if (e->src_size < eff_sz) {
                reuse_way = (int)w;
                continue;
            }
            RingUboCacheCold *c = &s_ring_ubo_cold[idx];
            uint32_t ep1 = (c->p0 != 0xFFFFFFFFu) ? (c->p0 + (uint32_t)c->p1_delta) : 0u;
            if (!mut_gen_pages_clean(c->p0, ep1, e->mut_gen)) {
                e->gen = 0u;
                reuse_way = (int)w;
                continue;
            }
            if (__builtin_expect(e->sub_gen == s_coh_sub_gen, 1)) {
                e->mut_gen = s_cur_mut_gen;
                ring_ubo_lru_mark_mru(set, w);
                hit = e;
                break;
            }
            if ((c->flags & (RING_UBO_COLD_GUEST | RING_UBO_COLD_COH)) == RING_UBO_COLD_GUEST) {
                bool coh = false;
                uint32_t dgen = gx2_guest_dirty_gen_at(g_to_guest(src), (uint64_t)e->src_size, &coh);
                if (!coh && dgen == c->dgen) {
                    e->sub_gen     = s_coh_sub_gen;
                    e->mut_gen     = s_cur_mut_gen;
                    c->miss_streak = 0u;
                    ring_ubo_lru_mark_mru(set, w);
                    hit = e;
                    break;
                }
                e->gen = 0u;
                reuse_way = (int)w;
                continue;
            }
            if (c->miss_streak >= 2u && c->miss_streak < 17u) {
                c->miss_streak = (uint8_t)(c->miss_streak + 1u);
                e->gen = 0u;
                reuse_way = (int)w;
                continue;
            }
            uint32_t esz = RING_UBO_UNPACK_SZ(e);
            uint32_t hsz = (e->src_size < esz) ? e->src_size : esz;
            if (ring_ubo_bytes_equal(src, e->dst, hsz)) {
                e->sub_gen     = s_coh_sub_gen;
                e->mut_gen     = s_cur_mut_gen;
                c->miss_streak = 0u;
                ring_ubo_lru_mark_mru(set, w);
                hit = e;
                break;
            }
            c->miss_streak = (c->miss_streak < 17u) ? (uint8_t)(c->miss_streak + 1u) : 2u;
            e->gen = 0u;
            reuse_way = (int)w;
        }
    }

    const void *bind_ptr;
    uint32_t    bind_sz;
    uint32_t    guest_sz;
    bool        guest_coh  = true;
    uint32_t    guest_dgen = 0u;
    if (__builtin_expect(hit != NULL, 0)) {
#if GX2_PROF
        s_prof.ubo_cache_hits++;
#endif
        bind_ptr   = hit->dst;
        bind_sz    = RING_UBO_UNPACK_SZ(hit);
        guest_sz   = hit->src_size;
        guest_coh  = RING_UBO_IS_COH(hit);
        guest_dgen = guest_coh ? 0u : s_ring_ubo_cold[hit - s_ring_ubo_cache].dgen;
    } else {
        uint32_t pick_way;
        if (reuse_way >= 0) {
            pick_way = (uint32_t)reuse_way;
        } else {
            pick_way = RING_UBO_WAYS;
            for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
                if (s_ring_ubo_cache[base + w].gen != cur_gen) {
                    pick_way = w;
                    break;
                }
            }
            if (pick_way == RING_UBO_WAYS) {
                pick_way = way_to_evict & (RING_UBO_WAYS - 1u);
            }
        }
        uint32_t pick_idx  = base + pick_way;
        uint8_t  prev_miss = (s_ring_ubo_cache[pick_idx].src == src && s_ring_ubo_cache[pick_idx].src_size == eff_sz)
                           ? s_ring_ubo_cold[pick_idx].miss_streak : 0u;
        uint8_t *dst = stage_ubo_into_ring_entry(src, eff_sz, sz, set, pick_way, prev_miss,
                                                 true, &guest_coh, &guest_dgen);
        if (!dst) return;
        bind_ptr = dst;
        bind_sz  = sz;
        guest_sz = eff_sz;
    }
    if (__builtin_expect((uint32_t)stage < 2u && gx2_slot < 16u, 1)) {
#ifdef __WIIU__
        if (gx2_slot < UBO_SLOT_PREV_SLOTS) {
            const uint8_t *prev_src = s_st.last_ubo[stage][gx2_slot].guest_src;
            const void    *prev_ptr = s_st.last_ubo[stage][gx2_slot].ptr;
            if (prev_src != NULL && prev_src != src && prev_ptr != NULL && prev_ptr != (const void *)prev_src) {
                UboSlotPrev *spv = &s_ubo_slot_prev[stage][gx2_slot];
                spv->src      = prev_src;
                spv->dst      = prev_ptr;
                spv->src_size = (uint32_t)s_st.last_ubo[stage][gx2_slot].guest_sz;
                spv->bind_sz  = s_st.last_ubo[stage][gx2_slot].size;
                spv->ring_gen = s_ring_cache_gen;
                spv->sub_gen  = s_coh_sub_gen;
                spv->dgen     = s_st.last_ubo[stage][gx2_slot].guest_dgen;
                spv->mut_gen  = s_cur_mut_gen;
                spv->is_coh   = s_st.last_ubo[stage][gx2_slot].guest_coh ? 1u : 0u;
            }
        }
#endif
        if (s_st.last_ubo[stage][gx2_slot].ptr != bind_ptr ||
            s_st.last_ubo[stage][gx2_slot].size < bind_sz) {
            s_st.last_ubo[stage][gx2_slot].ptr  = bind_ptr;
            s_st.last_ubo[stage][gx2_slot].size = bind_sz;
#if GX2_PROF
            s_prof.ubo_gx2_calls++;
#if GX2_PROF_SUBDRAW
            uint64_t _ts0 = prof_now();
#endif
#endif
            if (stage == 0) GX2SetVertexUniformBlock(gx2_slot, bind_sz, (void *)bind_ptr);
            else            GX2SetPixelUniformBlock(gx2_slot, bind_sz, (void *)bind_ptr);
#if GX2_PROF && GX2_PROF_SUBDRAW
            s_prof.ubo_set_ns += prof_now() - _ts0;
#endif
        }
        s_st.last_ubo[stage][gx2_slot].guest_src  = src;
        s_st.last_ubo[stage][gx2_slot].guest_sz   = guest_sz;
        s_st.last_ubo[stage][gx2_slot].guest_coh  = guest_coh;
        s_st.last_ubo[stage][gx2_slot].guest_dgen = guest_dgen;
        s_st.last_ubo_live_mask[stage] |= (uint16_t)(1u << gx2_slot);
        if (!guest_coh) s_st.last_ubo_noncoh_mask[stage] |= (uint16_t)(1u << gx2_slot);
        else            s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~(1u << gx2_slot);
    }
}

// Safe zero-copy UBO bind under s_force_guest_ubo_snapshot = true:
//   1. ONLY GPU-only CPU_NO_ACCESS (flags & 0x01, !(flags & 0x06), !is_coh) guest pools promote
//      to state 6, with immediate ban + bind_ring_ubo_block fallback on ANY dirty-gen change!
//   2. Coherent CPU_UNCACHED (0x02) and CPU_CACHED (0x04) pools are immediately banned to (3, 1)
//      AND recorded in L1d-resident 1.68 KiB s_ubo_coh_64k_pages[] so all future binds in that
//      64 KiB page fast-reject in 1 L1d hit without ever touching the 858 KiB s_coh_zc_entry[]!
static __attribute__((noinline)) bool try_bind_cpu_no_access_ubo_cold(int stage, uint32_t gx2_slot,
                                                                      const uint8_t *src, uint32_t eff_sz, uint32_t sz,
                                                                      uintptr_t off) {
    uint32_t cp0 = (uint32_t)(off >> COH_PAGE_SHIFT);
    uint32_t cp1 = (uint32_t)((off + (uintptr_t)sz - 1u) >> COH_PAGE_SHIFT);
    if (__builtin_expect(cp1 >= COH_MAX_PAGES ||
                         __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) != s_last_pool_change_gen, 0)) {
        return false;
    }
    uint32_t ent0 = s_coh_zc_entry[cp0];
    uint32_t st0  = COH_ENT_STATE(ent0);
    if (__builtin_expect(st0 == 3u, 1)) return false;

    // Fast path for already-promoted single-4KiB-page CPU_NO_ACCESS (state 6) UBOs
    if (st0 == 6u && cp0 == cp1) {
        uint32_t gp0 = cp0 >> (16u - COH_PAGE_SHIFT);
        if (__builtin_expect(gp0 >= GX2_DIRTY_PAGES, 0)) return false;
        uint32_t dgen = __atomic_load_n(&g_gx2_page_dirty_gen[gp0], __ATOMIC_ACQUIRE);
        if (__builtin_expect((dgen & 0x1FFFFFFFu) != COH_ENT_FRAME(ent0), 0)) {
            coh_zc_mark_banned_page(cp0);
            return false;
        }
        uint64_t ga      = g_to_guest(src);
        uint32_t nc_set  = nc_ubo_cache_set(ga);
        uint32_t nc_base = nc_set * NC_UBO_CACHE_WAYS;
        for (uint32_t w = 0u; w < NC_UBO_CACHE_WAYS; w++) {
            NcUboCacheEntry *nce = &s_nc_ubo_cache[nc_base + w];
            if (nce->ga == ga && nce->sz >= sz &&
                nce->sub_gen == s_coh_sub_gen && nce->mut_gen == s_cur_mut_gen) {
#if GX2_PROF
                s_prof.ubo_zc_hits++;
#endif
                zc_pages_set(s_zc_ubo_pages, ga, sz);
                set_stage_ubo_dedup(stage, gx2_slot, sz, src);
                s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
                s_st.last_ubo[stage][gx2_slot].guest_coh  = false;
                s_st.last_ubo[stage][gx2_slot].guest_dgen = nce->dgen;
                s_st.last_ubo_live_mask[stage]   |= (uint16_t)(1u << gx2_slot);
                s_st.last_ubo_noncoh_mask[stage] |= (uint16_t)(1u << gx2_slot);
                return true;
            }
        }
    }

    for (uint32_t p = cp0 + 1u; p <= cp1; p++) {
        if (COH_ENT_STATE(s_coh_zc_entry[p]) == 3u) return false;
    }
    if (st0 != 0u && st0 != 6u) return false;

    uint64_t ga   = g_to_guest(src);
    uint32_t dgen = 0u;
    uint32_t gp0  = cp0 >> (16u - COH_PAGE_SHIFT);
    uint32_t gp1  = cp1 >> (16u - COH_PAGE_SHIFT);
    if (st0 != 6u || cp1 > cp0) {
        bool is_coh = true;
        dgen = gx2_guest_dirty_gen_at(ga, (uint64_t)sz, &is_coh);
        if (is_coh) {
            for (uint32_t p = cp0; p <= cp1; p++) coh_zc_mark_coh_banned_page(p);
            if (__atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == s_last_pool_change_gen) {
                if (gp0 == gp1) {
                    ubo_page_64k_mark_coh(gp0);
                } else {
                    for (uint32_t gp = gp0; gp <= gp1 && gp < GX2_DIRTY_PAGES; gp++) {
                        if (gx2_guest_range_is_coherent(GUEST_LO + ((uint64_t)gp << 16), 65536ull)) {
                            ubo_page_64k_mark_coh(gp);
                        }
                    }
                }
            }
            return false;
        }
        int pf0 = nvn_pool_flags_at(ga);
        int pf1 = (cp1 > cp0) ? nvn_pool_flags_at(ga + (uint64_t)sz - 1ull) : pf0;
        bool is_no_access = (pf0 >= 0 && (pf0 & 0x01) != 0 && (pf0 & 0x06) == 0 &&
                             pf1 >= 0 && (pf1 & 0x01) != 0 && (pf1 & 0x06) == 0);
        if (!is_no_access) {
            for (uint32_t p = cp0; p <= cp1; p++) coh_zc_mark_coh_banned_page(p);
            return false;
        }
    } else {
        dgen = (gp0 < GX2_DIRTY_PAGES) ? __atomic_load_n(&g_gx2_page_dirty_gen[gp0], __ATOMIC_ACQUIRE) : 0u;
    }

    for (uint32_t p = cp0; p <= cp1; p++) {
        uint32_t pe = s_coh_zc_entry[p];
        uint32_t gp = p >> (16u - COH_PAGE_SHIFT);
        if (COH_ENT_STATE(pe) == 6u && gp < GX2_DIRTY_PAGES) {
            uint32_t pd = __atomic_load_n(&g_gx2_page_dirty_gen[gp], __ATOMIC_ACQUIRE);
            if ((pd & 0x1FFFFFFFu) != COH_ENT_FRAME(pe)) {
                for (uint32_t bp = cp0; bp <= cp1; bp++) coh_zc_mark_banned_page(bp);
                return false;
            }
        }
    }

    {
        bool ubo_clean = (gp1 < GX2_DIRTY_PAGES);
        if (ubo_clean) {
            for (uint32_t gp = gp0; gp <= gp1; gp++) {
                uint32_t pg = __atomic_load_n(&g_gx2_page_dirty_gen[gp], __ATOMIC_ACQUIRE);
                if (pg == 0u || g_gx2_noncoh_ubo_clean_gen[gp] != pg) {
                    ubo_clean = false;
                    break;
                }
            }
        }
        if (!ubo_clean) {
            gx2_flush_guest_buffer_noncoh(ga, sz);
            s_local_noncoh_bump_gen++;
        }
    }

    for (uint32_t p = cp0; p <= cp1; p++) {
        uint32_t pe = s_coh_zc_entry[p];
        uint32_t gp = p >> (16u - COH_PAGE_SHIFT);
        if (gp < GX2_DIRTY_PAGES) {
            uint32_t pd = __atomic_load_n(&g_gx2_page_dirty_gen[gp], __ATOMIC_ACQUIRE);
            if (COH_ENT_STATE(pe) == 6u) {
                if ((pd & 0x1FFFFFFFu) != COH_ENT_FRAME(pe)) {
                    for (uint32_t bp = cp0; bp <= cp1; bp++) coh_zc_mark_banned_page(bp);
                    return false;
                }
            } else if (st0 != 6u && gp0 == gp1 && pd != dgen) {
                // Mid-frame dirty-gen bump during initial promotion flush -> ban immediately!
                for (uint32_t bp = cp0; bp <= cp1; bp++) coh_zc_mark_banned_page(bp);
                return false;
            }
        }
    }

#if GX2_PROF
    s_prof.ubo_zc_hits++;
#endif
    zc_pages_set(s_zc_ubo_pages, ga, sz);
    for (uint32_t p = cp0; p <= cp1; p++) {
        uint32_t gp = p >> (16u - COH_PAGE_SHIFT);
        uint32_t pd = (gp < GX2_DIRTY_PAGES)
                    ? __atomic_load_n(&g_gx2_page_dirty_gen[gp], __ATOMIC_ACQUIRE)
                    : dgen;
        s_coh_zc_entry[p] = COH_ENT_PACK(6u, pd & 0x1FFFFFFFu);
    }
    if (cp0 == cp1) {
        uint32_t nc_set  = nc_ubo_cache_set(ga);
        uint32_t nc_base = nc_set * NC_UBO_CACHE_WAYS;
        uint32_t pick    = nc_base + (s_nc_ubo_rr[nc_set]++ & 1u);
        for (uint32_t w = 0u; w < NC_UBO_CACHE_WAYS; w++) {
            if (s_nc_ubo_cache[nc_base + w].ga == ga ||
                s_nc_ubo_cache[nc_base + w].sub_gen != s_coh_sub_gen) {
                pick = nc_base + w;
                break;
            }
        }
        s_nc_ubo_cache[pick].ga      = ga;
        s_nc_ubo_cache[pick].sz      = sz;
        s_nc_ubo_cache[pick].dgen    = dgen;
        s_nc_ubo_cache[pick].sub_gen = s_coh_sub_gen;
        s_nc_ubo_cache[pick].mut_gen = s_cur_mut_gen;
    }
    set_stage_ubo_dedup(stage, gx2_slot, sz, src);
    if ((uint32_t)stage < 2u && gx2_slot < 16u) {
        s_st.last_ubo[stage][gx2_slot].guest_src  = src;
        s_st.last_ubo[stage][gx2_slot].guest_sz   = (uint64_t)eff_sz;
        s_st.last_ubo[stage][gx2_slot].guest_coh  = false;
        s_st.last_ubo[stage][gx2_slot].guest_dgen = dgen;
        s_st.last_ubo_live_mask[stage]   |= (uint16_t)(1u << gx2_slot);
        s_st.last_ubo_noncoh_mask[stage] |= (uint16_t)(1u << gx2_slot);
    }
    return true;
}

static inline bool try_bind_cpu_no_access_ubo(int stage, uint32_t gx2_slot,
                                              const uint8_t *src, uint32_t eff_sz, uint32_t sz) {
    if (__builtin_expect(!g_guest_arena, 0)) return false;
    uintptr_t off = (uintptr_t)src - (uintptr_t)g_guest_arena;
    if (__builtin_expect(off >= g_guest_arena_size, 0)) return false;
    uint32_t gp0 = (uint32_t)(off >> 16);
    if (__builtin_expect(ubo_page_64k_is_known_coh(gp0), 1)) {
        return false; // L1d-resident 1.68 KiB coarse fast-reject (0 touch of 858 KiB s_coh_zc_entry!)
    }
    if (__builtin_expect((((uintptr_t)src & 255u) != 0u) ||
                         (size_t)sz > g_guest_arena_size - off, 0)) {
        return false;
    }
    return try_bind_cpu_no_access_ubo_cold(stage, gx2_slot, src, eff_sz, sz, off);
}

static inline void bind_ubo_block_fast(int stage, uint32_t gx2_slot, NvnBufRange br, uint32_t max_sz) {
    if (__builtin_expect(!br.address || !br.size, 0)) {
        bind_raw_ubo_block(stage, gx2_slot, NULL, 0ull, max_sz);
        return;
    }
    const uint8_t *src = (const uint8_t *)g_cptr(br.address);
    uint32_t clamp_sz = (max_sz && max_sz <= 65536u) ? max_sz : 65536u;
    // Wave Q8 Cut 4: Avoid 256B -> 512B UBO ring cache thrash when a small <= 512B UBO is shared
    // between Shader A (max_sz=256) and Shader B (max_sz=512).
    if (clamp_sz < 512u && br.size <= 512ull) {
        clamp_sz = (uint32_t)br.size;
    }
    uint32_t eff_sz   = (br.size > (uint64_t)clamp_sz) ? clamp_sz : (uint32_t)br.size;
    uint32_t sz       = (eff_sz + 255u) & ~255u;
    if (__builtin_expect((uint32_t)stage < 2u && gx2_slot < 16u, 1)) {
        if (__builtin_expect(s_st.last_ubo[stage][gx2_slot].guest_src == src &&
                             s_st.last_ubo[stage][gx2_slot].size >= sz &&
                             s_st.last_ubo[stage][gx2_slot].guest_sz >= eff_sz, 1)) {
            return;
        }
        // Fast-route immutable UBO snapshots (default production path):
        //   Wave Q11 1B: 1 KiB L1d-resident per-slot prev-UBO check BEFORE hashing src, then
        //   4-way x 1,024-set (Wii U) / 2-way (host) compact 24B s_ring_ubo_cache probe;
        //   misses go directly to merged stage_and_bind_ring_ubo_miss(set, way_to_evict).
        if (__builtin_expect(s_force_guest_ubo_snapshot, 1)) {
            uint32_t cur_gen = s_ring_cache_gen;
            uint32_t cur_sub = s_coh_sub_gen;
            uint16_t cur_mut = s_cur_mut_gen;
#ifdef __WIIU__
            if (gx2_slot < UBO_SLOT_PREV_SLOTS) {
                UboSlotPrev *spv = &s_ubo_slot_prev[stage][gx2_slot];
                if (__builtin_expect(spv->src == src &&
                                     spv->ring_gen == cur_gen &&
                                     spv->sub_gen == cur_sub &&
                                     spv->mut_gen == cur_mut &&
                                     spv->src_size >= eff_sz &&
                                     spv->dst != NULL, 0)) {
#if GX2_PROF
                    s_prof.ubo_cache_hits++;
#endif
                    const void *bind_ptr   = spv->dst;
                    uint32_t    bind_sz    = spv->bind_sz;
                    uint32_t    prev_gsz   = spv->src_size;
                    bool        prev_coh   = (spv->is_coh != 0u);
                    uint32_t    prev_dgen  = spv->dgen;
                    const uint8_t *out_src = s_st.last_ubo[stage][gx2_slot].guest_src;
                    const void    *out_ptr = s_st.last_ubo[stage][gx2_slot].ptr;
                    if (out_src != NULL && out_ptr != NULL && out_ptr != (const void *)out_src) {
                        spv->src      = out_src;
                        spv->dst      = out_ptr;
                        spv->src_size = (uint32_t)s_st.last_ubo[stage][gx2_slot].guest_sz;
                        spv->bind_sz  = s_st.last_ubo[stage][gx2_slot].size;
                        spv->ring_gen = cur_gen;
                        spv->sub_gen  = cur_sub;
                        spv->dgen     = s_st.last_ubo[stage][gx2_slot].guest_dgen;
                        spv->mut_gen  = cur_mut;
                        spv->is_coh   = s_st.last_ubo[stage][gx2_slot].guest_coh ? 1u : 0u;
                    }
                    if (s_st.last_ubo[stage][gx2_slot].ptr != bind_ptr ||
                        s_st.last_ubo[stage][gx2_slot].size < bind_sz) {
                        s_st.last_ubo[stage][gx2_slot].ptr  = bind_ptr;
                        s_st.last_ubo[stage][gx2_slot].size = bind_sz;
#if GX2_PROF
                        s_prof.ubo_gx2_calls++;
#if GX2_PROF_SUBDRAW
                        uint64_t _ts0 = prof_now();
#endif
#endif
                        if (stage == 0) GX2SetVertexUniformBlock(gx2_slot, bind_sz, (void *)bind_ptr);
                        else            GX2SetPixelUniformBlock(gx2_slot, bind_sz, (void *)bind_ptr);
#if GX2_PROF && GX2_PROF_SUBDRAW
                        s_prof.ubo_set_ns += prof_now() - _ts0;
#endif
                    }
                    s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                    s_st.last_ubo[stage][gx2_slot].guest_sz   = prev_gsz;
                    s_st.last_ubo[stage][gx2_slot].guest_coh  = prev_coh;
                    s_st.last_ubo[stage][gx2_slot].guest_dgen = prev_dgen;
                    uint16_t slot_bit = (uint16_t)(1u << gx2_slot);
                    s_st.last_ubo_live_mask[stage] |= slot_bit;
                    if (__builtin_expect(prev_coh, 1)) s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~slot_bit;
                    else                               s_st.last_ubo_noncoh_mask[stage] |= slot_bit;
                    return;
                }
            }
#endif
            uint32_t set     = (uint32_t)((((uintptr_t)src >> 8) ^ ((uintptr_t)src >> 14)) & (RING_UBO_SETS - 1u));
            uint32_t base    = set * RING_UBO_WAYS;
            RingUboCacheEntry *re = NULL;
            uint32_t hit_way = 0u;
            uint32_t same_src_mask = 0u;
            bool hit = false;
            for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
                RingUboCacheEntry *cand = &s_ring_ubo_cache[base + w];
                if (cand->src == src && cand->gen == cur_gen && cand->dst != NULL) {
                    same_src_mask |= (1u << w);
                    if (cand->sub_gen == cur_sub &&
                        cand->mut_gen == cur_mut &&
                        cand->src_size >= eff_sz) {
                        re      = cand;
                        hit_way = w;
                        hit     = true;
                        break;
                    }
                }
            }
            if (__builtin_expect(hit, 1)) {
#if GX2_PROF
                s_prof.ubo_cache_hits++;
#endif
                ring_ubo_lru_mark_mru(set, hit_way);
                const void *bind_ptr = re->dst;
                uint32_t    bind_sz  = RING_UBO_UNPACK_SZ(re);
#ifdef __WIIU__
                if (gx2_slot < UBO_SLOT_PREV_SLOTS) {
                    const uint8_t *out_src = s_st.last_ubo[stage][gx2_slot].guest_src;
                    const void    *out_ptr = s_st.last_ubo[stage][gx2_slot].ptr;
                    if (out_src != NULL && out_src != src && out_ptr != NULL && out_ptr != (const void *)out_src) {
                        UboSlotPrev *spv = &s_ubo_slot_prev[stage][gx2_slot];
                        spv->src      = out_src;
                        spv->dst      = out_ptr;
                        spv->src_size = (uint32_t)s_st.last_ubo[stage][gx2_slot].guest_sz;
                        spv->bind_sz  = s_st.last_ubo[stage][gx2_slot].size;
                        spv->ring_gen = cur_gen;
                        spv->sub_gen  = cur_sub;
                        spv->dgen     = s_st.last_ubo[stage][gx2_slot].guest_dgen;
                        spv->mut_gen  = cur_mut;
                        spv->is_coh   = s_st.last_ubo[stage][gx2_slot].guest_coh ? 1u : 0u;
                    }
                }
#endif
                if (s_st.last_ubo[stage][gx2_slot].ptr != bind_ptr ||
                    s_st.last_ubo[stage][gx2_slot].size < bind_sz) {
                    s_st.last_ubo[stage][gx2_slot].ptr  = bind_ptr;
                    s_st.last_ubo[stage][gx2_slot].size = bind_sz;
#if GX2_PROF
                    s_prof.ubo_gx2_calls++;
#if GX2_PROF_SUBDRAW
                    uint64_t _ts0 = prof_now();
#endif
#endif
                    if (stage == 0) GX2SetVertexUniformBlock(gx2_slot, bind_sz, (void *)bind_ptr);
                    else            GX2SetPixelUniformBlock(gx2_slot, bind_sz, (void *)bind_ptr);
#if GX2_PROF && GX2_PROF_SUBDRAW
                    s_prof.ubo_set_ns += prof_now() - _ts0;
#endif
                }
                bool is_coh = RING_UBO_IS_COH(re);
                s_st.last_ubo[stage][gx2_slot].guest_src  = src;
                s_st.last_ubo[stage][gx2_slot].guest_sz   = re->src_size;
                s_st.last_ubo[stage][gx2_slot].guest_coh  = is_coh;
                s_st.last_ubo[stage][gx2_slot].guest_dgen = is_coh ? 0u : s_ring_ubo_cold[base + hit_way].dgen;
                uint16_t slot_bit = (uint16_t)(1u << gx2_slot);
                s_st.last_ubo_live_mask[stage] |= slot_bit;
                if (__builtin_expect(is_coh, 1)) s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~slot_bit;
                else                             s_st.last_ubo_noncoh_mask[stage] |= slot_bit;
                return;
            }
            stage_and_bind_ring_ubo_miss(stage, gx2_slot, src, eff_sz, sz, set,
                                         ring_ubo_lru_victim(set), same_src_mask);
            return;
        }
    }
    bind_raw_ubo_block(stage, gx2_slot, src, br.size, max_sz);
}

static inline void bind_ubo_block(int stage, uint32_t gx2_slot, NvnBufRange br, uint32_t max_sz) {
    bind_ubo_block_fast(stage, gx2_slot, br, max_sz);
}

// Wave Q5 C6: 4-entry per-draw stack cache across VS & FS loops to skip the 2nd s_ring_ubo_cache
// probe on shared VS+FS UBOs (100% ring-wrap and size-clamp safe!).
#define DRAW_UBO_STAGE_CACHE_CAP 4u
typedef struct DrawUboStageCache {
    uint64_t    addr;
    const void *dst;
    uint32_t    bind_sz;
    uint32_t    guest_sz;
    uint32_t    guest_dgen;
    bool        guest_coh;
} DrawUboStageCache;

static inline bool draw_ubo_stage_cache_try_bind(int stage, uint32_t gx2_slot, NvnBufRange br,
                                                 uint32_t max_sz, const DrawUboStageCache *sc,
                                                 uint32_t sc_cnt, uint32_t sc_ring_gen) {
    if (sc_cnt == 0u || s_ring_cache_gen != sc_ring_gen ||
        (uint32_t)stage >= 2u || gx2_slot >= 16u || !br.address || !br.size) {
        return false;
    }
    const uint8_t *src = (const uint8_t *)g_cptr(br.address);
    uint32_t clamp_sz = (max_sz && max_sz <= 65536u) ? max_sz : 65536u;
    if (clamp_sz < 512u && br.size <= 512ull) {
        clamp_sz = (uint32_t)br.size;
    }
    uint32_t eff_sz   = (br.size > (uint64_t)clamp_sz) ? clamp_sz : (uint32_t)br.size;
    uint32_t sz       = (eff_sz + 255u) & ~255u;
    if (stage != 0 &&
        __builtin_expect(s_st.last_ubo[stage][gx2_slot].guest_src == src &&
                         s_st.last_ubo[stage][gx2_slot].size >= sz &&
                         s_st.last_ubo[stage][gx2_slot].guest_sz >= eff_sz, 0)) {
        return true;
    }
    for (uint32_t i = 0u; i < sc_cnt; i++) {
        if (sc[i].addr == br.address && sc[i].guest_sz >= eff_sz && sc[i].bind_sz >= sz) {
#if GX2_PROF
            s_prof.ubo_cache_hits++;
#endif
            set_stage_ubo_dedup(stage, gx2_slot, sc[i].bind_sz, sc[i].dst);
            s_st.last_ubo[stage][gx2_slot].guest_src  = src;
            s_st.last_ubo[stage][gx2_slot].guest_sz   = sc[i].guest_sz;
            s_st.last_ubo[stage][gx2_slot].guest_coh  = sc[i].guest_coh;
            s_st.last_ubo[stage][gx2_slot].guest_dgen = sc[i].guest_dgen;
            uint16_t slot_bit = (uint16_t)(1u << gx2_slot);
            s_st.last_ubo_live_mask[stage] |= slot_bit;
            if (__builtin_expect(sc[i].guest_coh, 1)) s_st.last_ubo_noncoh_mask[stage] &= (uint16_t)~slot_bit;
            else                                      s_st.last_ubo_noncoh_mask[stage] |= slot_bit;
            return true;
        }
    }
    return false;
}

static inline void draw_ubo_stage_cache_record(int stage, uint32_t gx2_slot, uint64_t addr,
                                               DrawUboStageCache *sc, uint32_t *io_cnt,
                                               uint32_t *io_ring_gen) {
    uint32_t cur_rg = s_ring_cache_gen;
    if (__builtin_expect(cur_rg != *io_ring_gen, 0)) {
        *io_cnt      = 0u;
        *io_ring_gen = cur_rg;
    }
    if ((uint32_t)stage < 2u && gx2_slot < 16u && addr != 0ull && *io_cnt < DRAW_UBO_STAGE_CACHE_CAP) {
        const void *ptr = s_st.last_ubo[stage][gx2_slot].ptr;
        if (ptr != NULL && s_st.last_ubo[stage][gx2_slot].guest_src == g_cptr(addr)) {
            DrawUboStageCache *dst_e = &sc[(*io_cnt)++];
            dst_e->addr       = addr;
            dst_e->dst        = ptr;
            dst_e->bind_sz    = s_st.last_ubo[stage][gx2_slot].size;
            dst_e->guest_sz   = s_st.last_ubo[stage][gx2_slot].guest_sz;
            dst_e->guest_dgen = s_st.last_ubo[stage][gx2_slot].guest_dgen;
            dst_e->guest_coh  = s_st.last_ubo[stage][gx2_slot].guest_coh;
        }
    }
}

static inline void bind_tex2d_point(int stage, uint32_t tex_slot, GX2Texture *tex) {
    GX2Sampler *pt = s_st.default_smp_pt ? s_st.default_smp_pt : gx2_default_sampler(false);
    set_stage_aux_tex_smp_dedup(stage, tex_slot, tex, pt);
}

static inline GX2Texture *static_tex2d_lookup(const uint8_t *src, uint32_t eff_sz,
                                              bool is_host_be, uint32_t tex_w, uint32_t max_tex_h) {
    if (__builtin_expect(s_static_tex2d_count == 0u, 0)) return NULL;
    uint32_t mask = STATIC_TEX2D_HT_CAP - 1u;
    uint32_t h    = static_tex2d_ht_hash(src);
    for (uint32_t probe = 0u; probe < STATIC_TEX2D_HT_CAP; probe++) {
        int16_t idx = s_static_tex2d_ht[(h + probe) & mask];
        if (__builtin_expect(idx < 0, 1)) return NULL;
        StaticTex2dEntry *e = &s_static_tex2d_cache[(uint32_t)idx];
        if (e->src != src || e->src_size != eff_sz ||
            e->tex_w != tex_w || e->max_tex_h != max_tex_h || e->is_host_be != is_host_be) {
            continue;
        }
        if (!mut_gen_pages_clean(e->p0, e->p1, e->mut_gen)) {
            static_tex2d_evict_slot((uint32_t)idx);
            return NULL;
        }
        if (e->sub_gen == s_coh_sub_gen) {
            e->mut_gen         = s_cur_mut_gen;
            e->last_used_frame = g_gx2.frame_count;
            return &e->tex;
        }
        bool coh = true;
        uint32_t dgen = gx2_guest_dirty_gen_at(e->guest_addr, (uint64_t)eff_sz, &coh);
        if (coh || dgen != e->dirty_gen) {
            static_tex2d_evict_slot((uint32_t)idx);
            return NULL;
        }
        e->sub_gen         = s_coh_sub_gen;
        e->mut_gen         = s_cur_mut_gen;
        e->last_used_frame = g_gx2.frame_count;
        return &e->tex;
    }
    return NULL;
}

static __attribute__((noinline)) GX2Texture *static_tex2d_maybe_promote(const uint8_t *src, uint32_t eff_sz,
                                                                        bool is_host_be, uint32_t tex_w, uint32_t max_tex_h) {
    if (tex_w != 256u || !g_guest_arena || src < g_guest_arena || src >= g_guest_arena + g_guest_arena_size) {
        return NULL;
    }
    uint32_t tier = tex2d_tier_for_size(eff_sz);
    if (tier >= STATIC_TEX2D_TIERS) return NULL;
    uintptr_t off = (uintptr_t)src - (uintptr_t)g_guest_arena;
    uint32_t  gp0 = (uint32_t)(off >> 16);
    uint32_t  gp1 = (eff_sz > 0u) ? (uint32_t)((off + (uintptr_t)eff_sz - 1u) >> 16) : gp0;
    if (__builtin_expect(gp0 == gp1 && ubo_page_64k_is_known_coh(gp0), 1)) {
        return NULL;
    }
    uint64_t  ga  = g_to_guest(src);
    bool      coh = true;
    uint32_t  dgen = gx2_guest_dirty_gen_at(ga, (uint64_t)eff_sz, &coh);
    if (coh) {
        if (gp0 == gp1 &&
            __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE) == s_last_pool_change_gen) {
            ubo_page_64k_mark_coh(gp0);
        }
        return NULL;
    }
    uint64_t fc = g_gx2.frame_count;

    // Wave Q9: O(1) direct-mapped hash slot (replaces 3x128 linear candidate scans)
    uint32_t cslot = (uint32_t)((((uintptr_t)src >> 6) ^ ((uintptr_t)src >> 13)) & (STATIC_TEX2D_CAND_CAP - 1u));
    StaticTex2dCand *cand = &s_tex2d_cand[cslot];
    if (cand->src != src || cand->eff_sz != eff_sz ||
        cand->tex_w != tex_w || cand->max_tex_h != max_tex_h || cand->is_host_be != is_host_be) {
        cand->src           = src;
        cand->eff_sz        = eff_sz;
        cand->tex_w         = tex_w;
        cand->max_tex_h     = max_tex_h;
        cand->is_host_be    = is_host_be;
        cand->dirty_gen     = dgen;
        cand->last_frame    = fc;
        cand->stable_frames = 0u;
        return NULL;
    }

    if (cand->dirty_gen != dgen) {
        cand->dirty_gen     = dgen;
        cand->last_frame    = fc;
        cand->stable_frames = 0u;
        return NULL;
    }
    if (cand->last_frame != fc) {
        if (cand->last_frame + 1ull == fc) {
            if (cand->stable_frames < 255u) cand->stable_frames++;
        } else {
            cand->stable_frames = 0u;
        }
        cand->last_frame = fc;
    }
    if (cand->stable_frames < 2u) {
        return NULL;
    }

    // Verified unchanged across 2 frames: promote into fixed quantized s_static_tex2d_cache slot
    // (96 XS + 16 S + 8 M = 120 fixed backing slots, each with +1 sentinel nonce row on Cemu;
    // backing MEM2 + GX2Texture regs are allocated once and reused across evictions!).
    uint32_t t_base = s_static_tex2d_tier_base[tier];
    uint32_t t_end  = t_base + s_static_tex2d_tier_cap[tier];

    int slot = -1;
    // 1. Prefer a free, already-retired (or never-allocated) slot in this tier
    for (uint32_t i = t_base; i < t_end; i++) {
        StaticTex2dEntry *e = &s_static_tex2d_cache[i];
        if (!e->used && (!e->mem2_buf || e->last_used_frame + 2ull < fc)) {
            slot = (int)i;
            break;
        }
    }
    // 2. Otherwise evict the coldest LRU slot in this tier (> 4 frames unused -> guaranteed GPU-retired)
    if (slot < 0) {
        for (uint32_t i = t_base; i < t_end; i++) {
            StaticTex2dEntry *e = &s_static_tex2d_cache[i];
            if (!e->used) continue;
            if (e->last_used_frame + 4ull >= fc) continue;
            if (slot < 0 || e->last_used_frame < s_static_tex2d_cache[slot].last_used_frame) {
                slot = (int)i;
            }
        }
        if (slot < 0) return NULL;
        static_tex2d_evict_slot((uint32_t)slot);
    }

    StaticTex2dEntry *se = &s_static_tex2d_cache[slot];
    if (!se->mem2_buf) {
        uint32_t data_rows = s_tex2d_tier_data_rows[tier];
        uint32_t tex_h     = g_gx2_is_real_wiiu ? data_rows : (data_rows + 1u);
        GX2Texture tmp;
        memset(&tmp, 0, sizeof tmp);
        tmp.surface.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
        tmp.surface.width     = 256u;
        tmp.surface.height    = tex_h;
        tmp.surface.depth     = 1u;
        tmp.surface.mipLevels = 1u;
        tmp.surface.format    = GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32;
        tmp.surface.aa        = GX2_AA_MODE1X;
        tmp.surface.use       = GX2_SURFACE_USE_TEXTURE;
        tmp.surface.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
        GX2CalcSurfaceSizeAndAlignment(&tmp.surface);

        uint32_t img_sz = tmp.surface.imageSize;
        uint32_t align  = tmp.surface.alignment ? tmp.surface.alignment : 256u;
        if (align < 256u) align = 256u;
        uint8_t *dst    = NULL;
#ifdef __WIIU__
        if (img_sz >= (64u << 10)) {
            dst = (uint8_t *)wiiu_mem2_movie_alloc(img_sz, align);
        }
#endif
        if (!dst) dst = (uint8_t *)wiiu_mem2_alloc(img_sz, align);
        if (!dst) return NULL;

        uint32_t dst_row = (tmp.surface.pitch >= 256u ? tmp.surface.pitch : 256u) << 4;
        uint32_t used_sz = tex_h * dst_row;
        if (used_sz > img_sz) used_sz = img_sz;

        tmp.surface.image  = dst;
        tmp.viewFirstMip   = 0u;
        tmp.viewNumMips    = 1u;
        tmp.viewFirstSlice = 0u;
        tmp.viewNumSlices  = 1u;
        tmp.compMap        = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A);
        gx2_init_texture_regs_tex2d(&tmp);

        se->tier      = tier;
        se->data_rows = data_rows;
        se->dst_row   = dst_row;
        se->img_sz    = img_sz;
        se->tex_bytes = used_sz;
        se->mem2_buf  = dst;
        se->tex       = tmp;
        s_static_tex2d_bytes += img_sz;
    }

    uint32_t row_bytes = tex_w << 4;
    fill_tex2d_rows((uint8_t *)se->mem2_buf, se->img_sz, se->dst_row, src, (uint64_t)eff_sz,
                    is_host_be, row_bytes, se->data_rows, true, NULL);
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, se->mem2_buf, se->tex_bytes);

    uint32_t p0 = 0xFFFFFFFFu, p1 = 0u;
    if (!coh_page_range(ga, (uint64_t)eff_sz, &p0, &p1)) {
        p0 = 0xFFFFFFFFu;
    }

    se->used            = true;
    se->is_host_be      = is_host_be;
    se->src             = src;
    se->guest_addr      = ga;
    se->src_size        = eff_sz;
    se->tex_w           = tex_w;
    se->max_tex_h       = max_tex_h;
    se->p0              = p0;
    se->p1              = p1;
    if (p0 != 0xFFFFFFFFu) {
        if (p0 < s_static_tex2d_min_p) s_static_tex2d_min_p = p0;
        if (p1 > s_static_tex2d_max_p) s_static_tex2d_max_p = p1;
    }
    se->mut_gen         = s_cur_mut_gen;
    se->dirty_gen       = dgen;
    se->sub_gen         = s_coh_sub_gen;
    se->last_used_frame = fc;
    s_static_tex2d_count++;
    static_tex2d_ht_insert(src, (uint32_t)slot);
    // Clear candidate slot now that it is promoted
    cand->src           = NULL;
    cand->stable_frames = 0u;
    return &se->tex;
}

// Bind a host-BE or guest-LE buffer as a fixed-tier 2D UINT_R32_G32_B32_A32 texture
// when SHADER_PAK_BIND_TEX_FLAG (0x80) is set in vs_cbuf_map / fs_cbuf_map / vs_gmem_bind.
// Avoids R700 VFETCH RID:128..159 hangs on Latte hardware!
// Uses O(1) s_page_mut_gen + fixed-slot s_static_tex2d_cache + stage-separated fixed-slot MEM2 pools.
static __attribute__((noinline)) void bind_raw_as_tex2d(int stage, uint32_t tex_slot, const uint8_t *src, uint64_t src_size,
                                                        bool is_host_be, uint32_t tex_w, uint32_t max_tex_h) {
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _pt0 = prof_now();
#endif
    if (!src || !src_size || tex_slot >= 16u) {
        bind_zero_cbuf(stage, (uint8_t)(SHADER_PAK_BIND_TEX_FLAG | (tex_slot & 0x7Fu)));
        return;
    }
    uint64_t   max_bytes = (uint64_t)tex_w * (uint64_t)max_tex_h * 16ull;
    uint32_t   eff_sz    = (src_size > max_bytes) ? (uint32_t)max_bytes : (uint32_t)src_size;
    Tex2dPool *pool      = (stage == 0) ? &s_vs_tex2d_pool : &s_fs_tex2d_pool;

    // Per-slot TEX_FLAG cbuf fast-dedup BEFORE static/pool lookup!
    if (stage < 2 &&
        s_st.last_tex2d[stage][tex_slot].src == src &&
        s_st.last_tex2d[stage][tex_slot].size == (uint64_t)eff_sz &&
        s_st.last_tex2d[stage][tex_slot].sub_gen == s_coh_sub_gen &&
        s_st.last_tex2d[stage][tex_slot].pool_gen == pool->cache_gen &&
        s_st.last_tex2d[stage][tex_slot].tex_w == tex_w &&
        s_st.last_tex2d[stage][tex_slot].max_tex_h == max_tex_h &&
        s_st.last_tex2d[stage][tex_slot].is_host_be == is_host_be &&
        s_st.last_tex[stage][tex_slot] != NULL) {
#if GX2_PROF
        s_prof.tex2d_hits++;
#if GX2_PROF_SUBDRAW
        s_prof.tex2d_ns += prof_now() - _pt0;
#endif
#endif
        return;
    }

    // Check persistent static tex2d cache (0 pool slots, 0 per-frame copy_le32_to_be32!)
    GX2Texture *stex = static_tex2d_lookup(src, eff_sz, is_host_be, tex_w, max_tex_h);
    if (stex) {
        bind_tex2d_point(stage, tex_slot, stex);
        if (stage < 2) {
            s_st.last_tex2d[stage][tex_slot].src        = src;
            s_st.last_tex2d[stage][tex_slot].size       = (uint64_t)eff_sz;
            s_st.last_tex2d[stage][tex_slot].sub_gen    = s_coh_sub_gen;
            s_st.last_tex2d[stage][tex_slot].pool_gen   = pool->cache_gen;
            s_st.last_tex2d[stage][tex_slot].tex_w      = tex_w;
            s_st.last_tex2d[stage][tex_slot].max_tex_h  = max_tex_h;
            s_st.last_tex2d[stage][tex_slot].is_host_be = is_host_be;
        }
#if GX2_PROF
        s_prof.tex2d_hits++;
#if GX2_PROF_SUBDRAW
        s_prof.tex2d_ns += prof_now() - _pt0;
#endif
#endif
        return;
    }

    uint32_t set = 0u, base = 0u;
    RingTex2dCacheEntry *hit = ring_tex2d_lookup(stage, src, eff_sz, is_host_be, tex_w, max_tex_h,
                                                 &set, &base);
    if (hit) {
        bind_tex2d_point(stage, tex_slot, &hit->slot->tex);
        if (stage < 2) {
            s_st.last_tex2d[stage][tex_slot].src        = src;
            s_st.last_tex2d[stage][tex_slot].size       = (uint64_t)eff_sz;
            s_st.last_tex2d[stage][tex_slot].sub_gen    = s_coh_sub_gen;
            s_st.last_tex2d[stage][tex_slot].pool_gen   = pool->cache_gen;
            s_st.last_tex2d[stage][tex_slot].tex_w      = tex_w;
            s_st.last_tex2d[stage][tex_slot].max_tex_h  = max_tex_h;
            s_st.last_tex2d[stage][tex_slot].is_host_be = is_host_be;
        }
#if GX2_PROF
        s_prof.tex2d_hits++;
#if GX2_PROF_SUBDRAW
        s_prof.tex2d_ns += prof_now() - _pt0;
#endif
#endif
        return;
    }
#if GX2_PROF
    s_prof.tex2d_misses++;
#endif

    // Promote non-coherent guest TEX_FLAG cbuf verified unchanged across 2 frames into persistent MEM2 cache!
    if (__builtin_expect(tex_w == 256u && !src_is_known_coh_64k(src, eff_sz), 0)) {
        GX2Texture *ptex = static_tex2d_maybe_promote(src, eff_sz, is_host_be, tex_w, max_tex_h);
        if (ptex) {
            bind_tex2d_point(stage, tex_slot, ptex);
            if (stage < 2) {
                s_st.last_tex2d[stage][tex_slot].src        = src;
                s_st.last_tex2d[stage][tex_slot].size       = (uint64_t)eff_sz;
                s_st.last_tex2d[stage][tex_slot].sub_gen    = s_coh_sub_gen;
                s_st.last_tex2d[stage][tex_slot].pool_gen   = pool->cache_gen;
                s_st.last_tex2d[stage][tex_slot].tex_w      = tex_w;
                s_st.last_tex2d[stage][tex_slot].max_tex_h  = max_tex_h;
                s_st.last_tex2d[stage][tex_slot].is_host_be = is_host_be;
            }
#if GX2_PROF && GX2_PROF_SUBDRAW
            s_prof.tex2d_ns += prof_now() - _pt0;
#endif
            return;
        }
    }

    RingTex2dCacheEntry *ce = ring_tex2d_stage(stage, src, eff_sz, is_host_be, tex_w, max_tex_h,
                                               set, base, NULL);
    if (!ce) {
        bind_zero_cbuf(stage, (uint8_t)(SHADER_PAK_BIND_TEX_FLAG | (tex_slot & 0x7Fu)));
        return;
    }
    bind_tex2d_point(stage, tex_slot, &ce->slot->tex);
    if (stage < 2) {
        s_st.last_tex2d[stage][tex_slot].src        = src;
        s_st.last_tex2d[stage][tex_slot].size       = (uint64_t)eff_sz;
        s_st.last_tex2d[stage][tex_slot].sub_gen    = s_coh_sub_gen;
        s_st.last_tex2d[stage][tex_slot].pool_gen   = pool->cache_gen;
        s_st.last_tex2d[stage][tex_slot].tex_w      = tex_w;
        s_st.last_tex2d[stage][tex_slot].max_tex_h  = max_tex_h;
        s_st.last_tex2d[stage][tex_slot].is_host_be = is_host_be;
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    s_prof.tex2d_ns += prof_now() - _pt0;
#endif
}

// Static immutable CB1 (k=1) TEX_FLAG cache in MEM2 (160 entries; never touches dynamic pools!).
// Returns stable GX2Texture* cached in s_cb1_tex_cache (so caller caches it on Gx2ShaderProg->cb1_tex[stage]),
// or NULL if cache was full and it fell back to the stage dynamic tex2d pool.
static __attribute__((noinline)) GX2Texture *bind_cb1_as_tex2d(int stage, uint32_t tex_slot,
                                                               const uint8_t *cb1_raw, uint32_t cb1_sz) {
    if (!cb1_raw || !cb1_sz || tex_slot >= 16u) {
        bind_zero_cbuf(stage, (uint8_t)(SHADER_PAK_BIND_TEX_FLAG | (tex_slot & 0x7Fu)));
        return NULL;
    }
    int free_slot = -1;
    for (uint32_t i = 0; i < CB1_TEX_CACHE_CAP; i++) {
        if (s_cb1_tex_cache[i].used) {
            if (s_cb1_tex_cache[i].src == cb1_raw && s_cb1_tex_cache[i].src_size == cb1_sz) {
                bind_tex2d_point(stage, tex_slot, &s_cb1_tex_cache[i].tex);
                return &s_cb1_tex_cache[i].tex;
            }
        } else if (free_slot < 0) {
            free_slot = (int)i;
        }
    }
    if (free_slot >= 0) {
        const uint32_t tex_w     = 256u;
        const uint32_t max_tex_h = 16u;
        uint32_t row_bytes = tex_w * 16u;
        uint32_t tex_h = (cb1_sz + row_bytes - 1u) / row_bytes;
        if (tex_h < 1u) tex_h = 1u;
        if (tex_h > max_tex_h) tex_h = max_tex_h;

        Cb1TexCacheEntry *e = &s_cb1_tex_cache[free_slot];
        memset(&e->tex, 0, sizeof e->tex);
        if (s_tex2d_256_ready && tex_h <= 16u) {
            e->tex.surface = s_tex2d_256_surf[tex_h - 1u];
        } else {
            e->tex.surface.dim       = GX2_SURFACE_DIM_TEXTURE_2D;
            e->tex.surface.width     = tex_w;
            e->tex.surface.height    = tex_h;
            e->tex.surface.depth     = 1u;
            e->tex.surface.mipLevels = 1u;
            e->tex.surface.format    = GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32;
            e->tex.surface.aa        = GX2_AA_MODE1X;
            e->tex.surface.use       = GX2_SURFACE_USE_TEXTURE;
            e->tex.surface.tileMode  = GX2_TILE_MODE_LINEAR_ALIGNED;
            GX2CalcSurfaceSizeAndAlignment(&e->tex.surface);
        }

        uint32_t img_sz = e->tex.surface.imageSize;
        uint32_t align  = e->tex.surface.alignment ? e->tex.surface.alignment : 256u;
        uint8_t *dst    = NULL;
#ifdef __WIIU__
        if (img_sz >= (64u << 10)) {
            dst = (uint8_t *)wiiu_mem2_movie_alloc(img_sz, align);
        }
#endif
        if (!dst) dst = (uint8_t *)wiiu_mem2_alloc(img_sz, align);
        if (dst) {
            uint32_t dst_row = (e->tex.surface.pitch >= tex_w ? e->tex.surface.pitch : tex_w) * 16u;
            uint32_t used_sz = tex_h * dst_row;
            if (used_sz > img_sz) used_sz = img_sz;
            fill_tex2d_rows(dst, img_sz, dst_row, cb1_raw, cb1_sz, false, row_bytes, tex_h, false, NULL);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE, dst, used_sz);
            e->tex.surface.image  = dst;
            e->tex.viewFirstMip   = 0u;
            e->tex.viewNumMips    = 1u;
            e->tex.viewFirstSlice = 0u;
            e->tex.viewNumSlices  = 1u;
            e->tex.compMap        = GX2_COMP_MAP(GX2_SQ_SEL_R, GX2_SQ_SEL_G, GX2_SQ_SEL_B, GX2_SQ_SEL_A);
            gx2_init_texture_regs_tex2d(&e->tex);
            e->used     = true;
            e->src      = cb1_raw;
            e->src_size = cb1_sz;
            e->mem2_buf = dst;
            bind_tex2d_point(stage, tex_slot, &e->tex);
            return &e->tex;
        }
    }
    bind_raw_as_tex2d(stage, tex_slot, cb1_raw, cb1_sz, false, 256u, 16u);
    return NULL;
}

static inline void bind_buf_as_tex2d(int stage, uint32_t tex_slot, NvnBufRange br,
                                     uint32_t tex_w, uint32_t max_tex_h) {
    if (__builtin_expect(!br.address || !br.size || tex_slot >= 16u, 0)) {
        bind_zero_cbuf(stage, (uint8_t)(SHADER_PAK_BIND_TEX_FLAG | (tex_slot & 0x7Fu)));
        return;
    }
    const uint8_t *src = (const uint8_t *)g_cptr(br.address);
    if (__builtin_expect((uint32_t)stage < 2u &&
                         s_st.last_tex2d[stage][tex_slot].src == src &&
                         s_st.last_tex[stage][tex_slot] != NULL, 1)) {
        uint64_t   max_bytes = (uint64_t)tex_w * (uint64_t)max_tex_h * 16ull;
        uint32_t   eff_sz    = (br.size > max_bytes) ? (uint32_t)max_bytes : (uint32_t)br.size;
        Tex2dPool *pool      = (stage == 0) ? &s_vs_tex2d_pool : &s_fs_tex2d_pool;
        if (__builtin_expect(s_st.last_tex2d[stage][tex_slot].size == (uint64_t)eff_sz &&
                             s_st.last_tex2d[stage][tex_slot].sub_gen == s_coh_sub_gen &&
                             s_st.last_tex2d[stage][tex_slot].pool_gen == pool->cache_gen &&
                             s_st.last_tex2d[stage][tex_slot].tex_w == tex_w &&
                             s_st.last_tex2d[stage][tex_slot].max_tex_h == max_tex_h &&
                             !s_st.last_tex2d[stage][tex_slot].is_host_be, 1)) {
#if GX2_PROF
            s_prof.tex2d_hits++;
#endif
            return;
        }
    }
    bind_raw_as_tex2d(stage, tex_slot, src, br.size, false, tex_w, max_tex_h);
}

typedef struct TexEntrySnap {
    NvnTexture    *tex;
    NvnTextureView view;
    bool           has_view;
    uint32_t       dead_format;
    uint32_t       view_gen;
} TexEntrySnap;

static inline void snapshot_tex_entry(const NvnTexEntry *te, TexEntrySnap *out) {
    for (int tries = 0; tries < 64; tries++) {
        uint32_t g1 = __atomic_load_n(&te->view_gen, __ATOMIC_ACQUIRE);
        if (g1 & 1u) continue;
        out->tex         = te->tex;
        out->has_view    = te->has_view;
        if (out->has_view) out->view = te->view;
        out->dead_format = te->dead_format;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t g2 = __atomic_load_n(&te->view_gen, __ATOMIC_RELAXED);
        if (g1 == g2) {
            out->view_gen = g1;
            return;
        }
    }
    memset(out, 0, sizeof *out);
}

static uint32_t s_depth_expand_gen = 0u;

static inline void expand_depth_if_needed(Gx2TexBackend *b) {
    if (!b || !b->is_depth || !b->has_db || !b->db.hiZPtr || !b->db_needs_expand) return;
    if (g_gx2.in_render_pass) {
        gx2_replay_end_active_pass();
    }
    gx2_replay_flush_staged_cpu_to_gpu();
    GX2ExpandDepthBuffer(&b->db);
    GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                  b->db.surface.image, b->db.surface.imageSize);
    invalidate_last_tex_for_image(b->db.surface.image);
    g_gx2.ctx_dirty    = true;
    gx2_replay_invalidate_state_cache();
    s_st.last_bound_sp = NULL;
    s_st.targets_dirty = true;
    s_st.draw_slow_flags |= DRAW_SLOW_TARGETS_DIRTY;
    b->db_needs_expand = false;
    b->db_inval_dirty  = false;
    gx2_tex_sync_fast_flags(b);
    s_depth_expand_gen++;
}

// Lazy CB/DB->TEX coherency flush: emitted ONLY on first GPU sample/copy after render/clear!
static inline void ensure_tex_gpu_readable(Gx2TexBackend *b) {
    if (!b) return;
    if (__builtin_expect((b->fast_flags & GX2_TEX_FF_INVAL_MASK) == 0u, 1)) return;
    if (__builtin_expect(b->needs_initial_clear, 0)) {
        if (g_gx2.in_render_pass) {
            gx2_replay_end_active_pass();
        }
        rt_clean_invalidate_be(b);
        gx2_tex_ensure_initial_clear(b);
        s_depth_expand_gen++;
    }
    if (__builtin_expect(b->db_needs_expand, 0)) {
        expand_depth_if_needed(b);
    }
    if (__builtin_expect(b->cb_inval_dirty, 0)) {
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
    }
    if (__builtin_expect(b->db_inval_dirty, 0)) {
        if (b->tex.surface.image && b->tex.surface.imageSize) {
            GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          b->tex.surface.image, b->tex.surface.imageSize);
        }
        b->db_inval_dirty = false;
    }
    gx2_tex_sync_fast_flags(b);
}

typedef struct ResolvedTex {
    const GX2Texture *gtex;
    const GX2Sampler *gsmp;
    Gx2TexBackend    *tb;
    uint64_t          handle;
    uint32_t          vgen;
    uint32_t          sgen;
    uint32_t          fb_nvn_fmt;
    uint8_t           unit;
    uint8_t           skip;
    uint8_t           fb_kind;
    uint8_t           is_fb_miss;
    uint8_t           guest_slot;
} ResolvedTex;

// Ultra-fast inline texture handle dedup (128B L1d handle reject + 32B single-line LastTexSlot):
// succeeds when the descriptor pool hasn't been written since the last bind on (stage, unit)
// and the backing texture surface is clean & ready (0 Gx2TexBackend* MEM2 derefs for immutable non-RT!).
static inline bool tex_handle_dedup_fast(int stage, uint32_t unit, uint64_t h, uint32_t cur_sub) {
    if (__builtin_expect(!h, 0)) {
        // Wave Q8 Cut 5: Deduplicate h==0 optional/unbound slots directly when fb_black_tex + default_smp_lin are bound!
        return (s_st.fb_black_tex != NULL &&
                s_st.last_tex[stage][unit] == s_st.fb_black_tex &&
                s_st.last_smp[stage][unit] == s_st.default_smp_lin);
    }
#ifdef __WIIU__
    if (__builtin_expect(s_last_tex_handle[stage][unit] != (uint32_t)h, 0)) {
        return false;
    }
    // Wave Q13: 4-instruction L1d-only immutable fast-skip (ZERO LastTexSlot or Gx2TexBackend* loads!).
    if (__builtin_expect(((s_tex_fast_valid_mask[stage] >> unit) & 1u) != 0u &&
                         (h >> 32) == 0ull, 1)) {
        return true;
    }
#endif
    LastTexSlot *ts = &s_st.last_tex_slot[stage][unit];
    if (__builtin_expect(ts->handle != h ||
                         ts->tex_pool_gen != s_st.cur_tex_pool_gen_even ||
                         ts->smp_pool_gen != s_st.cur_smp_pool_gen_even, 0)) {
        return false;
    }
    uint16_t cur_f16 = (uint16_t)g_gx2.frame_count;
#ifdef __WIIU__
    // Wave Q12: L1d-only fast-skip for clean immutable non-RT textures (LUTs, env/material maps, UI):
    // skips cold Gx2TexBackend* MEM2 loads & last_used_frame checks completely!
    if (__builtin_expect(ts->fast_ok != 0u &&
                         ts->tex_mut_gen == s_st.cur_tex_mut_gen &&
                         ts->stamped_frame == cur_f16, 1)) {
        tex_fast_l1_sync_unit(stage, unit, h, ts);
        return true;
    }
#endif
    Gx2TexBackend *tb = ts->tb;
    // R4: Single 1-byte load replaces 7 separate bool loads & branches!
    uint8_t ff = tb->fast_flags;
    if (__builtin_expect((ff == 0u ||
                          (ff == GX2_TEX_FF_ZC_LINEAR && tb->last_zc_flush_sub == cur_sub)) &&
                         tb->surf_gen == ts->surf_gen, 1)) {
        if (__builtin_expect(ts->stamped_frame != cur_f16, 0)) {
            if (tb->last_used_frame != g_gx2.frame_count) {
                tb->last_used_frame = g_gx2.frame_count;
                tb->last_used_ts    = g_gx2.submit_ts_cache;
            }
            ts->stamped_frame = cur_f16;
        }
#ifdef __WIIU__
        if (ff == 0u && !tb->is_rt && !tb->gpu_owned) {
            ts->tex_mut_gen = s_st.cur_tex_mut_gen;
            ts->fast_ok     = 1u;
            tex_fast_l1_sync_unit(stage, unit, h, ts);
        }
#endif
        return true;
    }
    return false;
}

static Gx2FallbackTexKind choose_fallback_tex_kind(uint32_t nvn_fmt) {
    if (nvn_fmt == 0u) return GX2_FB_BLACK;
    if (nvn_format_is_depth(nvn_fmt)) return GX2_FB_DEPTH;
    switch (nvn_fmt) {
    case 0x0Eu: // RG8_SNORM
    case 0x13u: // RG16_SNORM
    case 0x4Cu: // BC5_SNORM
        return GX2_FB_NORMAL;
    case 0x01u: case 0x02u: case 0x03u: case 0x04u: // R8 masks
    case 0x11u:                                     // RG16F (motion/post-FX/lighting)
    case 0x25u: case 0x38u:                         // RGBA8 / SRGB8_A8 (UI/bubbles/decals)
    case 0x3Fu:                                     // R11G11B10F (post-FX/HDR lighting)
    case 0x44u: case 0x48u:                         // BC3 / BC3_SRGB (alpha decals/footsteps/cutouts)
    case 0x49u: case 0x4Au:                         // BC4 masks
    case 0x4Bu:                                     // BC5_UNORM (Park_Static VFX alpha masks)
        return GX2_FB_BLACK;
    default:
        return GX2_FB_GRAY;
    }
}

// Outlined cold texture/sampler resolve path (pool-gen change, view_cache rebuild, or cache miss):
// keeps resolve_one_texture() < 512 bytes in Espresso L1i!
static __attribute__((noinline)) bool resolve_one_texture_cold(int stage, uint32_t unit, uint64_t h, uint32_t cur_sub,
                                                               bool tex_pool_quiescent, bool smp_pool_quiescent,
                                                               ResolvedTex *out) {
    if (stage < 2 && unit < 16u && h &&
        s_st.last_tex_slot[stage][unit].handle == h &&
        s_st.tex_pool && s_st.last_tex[stage][unit] != NULL) {
        LastTexSlot *ts = &s_st.last_tex_slot[stage][unit];
        const LastTexSlotCold *tsc = &s_st.last_tex_slot_cold[stage][unit];
        uint32_t tid = (uint32_t)(h & 0xFFFFFull);
        uint32_t sid = (uint32_t)((h >> 20) & 0xFFFull);
        if ((int)tid < s_st.tex_pool->count) {
            bool tex_gen_ok;
            uint32_t cur_tpg = s_st.cur_tex_pool_gen;
            if (__builtin_expect((cur_tpg & 1u) == 0u && cur_tpg != 0u &&
                                 ts->tex_pool_gen == cur_tpg, 1)) {
                tex_gen_ok = true;
            } else {
                const NvnTexEntry *te = &((const NvnTexEntry *)s_st.tex_pool->entries)[tid];
                uint32_t vgen = __atomic_load_n(&te->view_gen, __ATOMIC_ACQUIRE);
                tex_gen_ok = (!(vgen & 1u) && vgen == tsc->view_gen);
                if (tex_gen_ok && (cur_tpg & 1u) == 0u && cur_tpg != 0u) {
                    ts->tex_pool_gen = cur_tpg;
                }
            }
            if (tex_gen_ok) {
                Gx2TexBackend *tb = ts->tb;
                bool smp_ok = true;
                if (s_st.smp_pool && (int)sid < s_st.smp_pool->count) {
                    uint32_t cur_spg = s_st.cur_smp_pool_gen;
                    if (__builtin_expect((cur_spg & 1u) != 0u || cur_spg == 0u ||
                                         ts->smp_pool_gen != cur_spg, 0)) {
                        const NvnSamplerDesc *sd = &((const NvnSamplerDesc *)s_st.smp_pool->entries)[sid];
                        uint32_t sgen = __atomic_load_n(&sd->gen, __ATOMIC_ACQUIRE);
                        if ((sgen & 1u) || sgen != tsc->smp_gen) smp_ok = false;
                        else if ((cur_spg & 1u) == 0u && cur_spg != 0u) {
                            ts->smp_pool_gen = cur_spg;
                        }
                    }
                }
                if (smp_ok && tb && tb->ready && !tb->dirty_upload &&
                    !tb->needs_initial_clear &&
                    !tb->db_needs_expand && !tb->cb_inval_dirty && !tb->db_inval_dirty &&
                    tb->surf_gen == ts->surf_gen &&
                    (!tb->is_zc_linear || tb->last_zc_flush_sub == cur_sub)) {
                    gx2_tex_sync_fast_flags(tb);
                    if (tb->last_used_frame != g_gx2.frame_count) {
                        tb->last_used_frame = g_gx2.frame_count;
                        tb->last_used_ts    = g_gx2.submit_ts_cache;
                    }
                    ts->stamped_frame = (uint16_t)g_gx2.frame_count;
                    if (tb->fast_flags == 0u && !tb->is_rt && !tb->gpu_owned) {
                        ts->tex_mut_gen = s_st.cur_tex_mut_gen;
                        ts->fast_ok     = 1u;
                    }
#ifdef __WIIU__
                    tex_fast_l1_sync_unit(stage, unit, h, ts);
#endif
                    return false;
                }
            }
        }
    }

    GX2Texture     *gtex = NULL;
    GX2Sampler     *gs   = NULL;
    NvnSamplerDesc *sd   = NULL;
    Gx2TexBackend  *bound_tb = NULL;
    uint32_t        bound_vgen = 0u;
    uint32_t        bound_sgen = 0u;
    uint32_t        miss_nvn_fmt = 0u;
    bool            tex_is_r32f = false;
    bool            tex_is_3d   = false;
    bool            pending_upload = false;
    uint8_t         out_fb_kind    = 0u;
    uint8_t         out_is_fb_miss = 0u;

    if (h) {
        uint32_t tex_id = (uint32_t)(h & 0xFFFFFull);
        uint32_t smp_id = (uint32_t)((h >> 20) & 0xFFFull);
        if (s_st.tex_pool && (int)tex_id < s_st.tex_pool->count) {
            uint32_t cur_tpg = s_st.cur_tex_pool_gen;
            bool tex_cache_hit = false;
            uint32_t tset  = tex_id_cache_set(tex_id);
            uint32_t tbase = tset * TEX_ID_CACHE_WAYS;
            int t_reuse_w  = -1;
            int t_free_w   = -1;
            for (uint32_t tw = 0u; tw < TEX_ID_CACHE_WAYS; tw++) {
                TexIdCacheEntry *tce = &s_tex_id_cache[tbase + tw];
                if (tce->gen != s_tex_id_cache_gen) {
                    if (t_free_w < 0) t_free_w = (int)tw;
                    continue;
                }
                if (tce->tex_id == tex_id &&
                    tce->pool == s_st.tex_pool &&
                    tce->pool_gen == cur_tpg) {
                    t_reuse_w = (int)tw;
                    if (__builtin_expect(tex_pool_quiescent && stage < 2, 1)) {
                        Gx2TexBackend *tb = tce->tb;
                        if (__builtin_expect(tb && tb->ready && !tb->dirty_upload &&
                                             !tb->needs_initial_clear &&
                                             !tb->db_needs_expand && !tb->cb_inval_dirty && !tb->db_inval_dirty &&
                                             tb->surf_gen == tce->surf_gen &&
                                             (!tb->is_zc_linear || tb->last_zc_flush_sub == cur_sub), 1)) {
                            if (tb->last_used_frame != g_gx2.frame_count) {
                                tb->last_used_frame = g_gx2.frame_count;
                                tb->last_used_ts    = g_gx2.submit_ts_cache;
                            }
                            gtex          = (GX2Texture *)tce->gtex;
                            bound_tb      = tb;
                            bound_vgen    = tce->vgen;
                            tex_is_r32f   = tce->is_r32f;
                            tex_is_3d     = tce->is_3d;
                            tex_cache_hit = true;
                            tex_id_cache_mark_mru(tset, tw);
                        }
                    }
                    break;
                }
            }
            if (!tex_cache_hit) {
                NvnTexEntry *te = &((NvnTexEntry *)s_st.tex_pool->entries)[tex_id];
                TexEntrySnap snap;
                snapshot_tex_entry(te, &snap);
                bound_vgen = snap.view_gen;
                if (snap.tex) {
                    miss_nvn_fmt = (snap.has_view && (snap.view.setmask & 4u))
                                 ? snap.view.format : snap.tex->format;
                    Gx2TexBackend *tb = (Gx2TexBackend *)snap.tex->backend;
                    if (__builtin_expect(tb && tb->ready && !tb->dirty_upload &&
                                         (tb->is_rt || (!tb->is_zc_linear && !NVN_TEX_LINEAR(snap.tex->flags))), 1)) {
                        if (tb->last_used_frame != g_gx2.frame_count) {
                            tb->last_used_frame = g_gx2.frame_count;
                            tb->last_used_ts    = g_gx2.submit_ts_cache;
                        }
                    } else if (!tb || !tb->ready || tb->dirty_upload || tb->last_used_frame != g_gx2.frame_count ||
                               (tb->is_zc_linear && tb->last_zc_flush_sub != cur_sub)) {
                        tb = gx2_tex_get_or_create(snap.tex, false);
                        refresh_tex_mut_gen();
                    }
                    if (tb) {
                        ensure_tex_gpu_readable(tb);
                        if (!tb->ready && g_gx2_pending_uploads > 0u) {
                            pending_upload = true;
                        }
                    }
                    if (tb && tb->ready) {
                        bound_tb = tb;
                        bool stencil_mode = (snap.has_view && (snap.view.setmask & 16u))
                                          ? (snap.view.ds_mode == 1u)
                                          : (snap.tex->ds_mode == 1u);
                        uint32_t eff_fmt = (snap.has_view && (snap.view.setmask & 4u))
                                         ? snap.view.format : snap.tex->format;
                        bool is_stencil_view = stencil_mode && (eff_fmt == 0x35u || eff_fmt == 0x36u);
                        if (((snap.has_view && snap.view.setmask != 0u) || is_stencil_view) && stage < 2) {
                            Gx2ViewCache *vc = (Gx2ViewCache *)te->view_cache;
                            if (!vc) {
                                vc = (Gx2ViewCache *)calloc(1, sizeof *vc);
                                te->view_cache = vc;
                            }
                            if (vc) {
                                uint32_t cur_vgen = snap.view_gen;
                                if (vc->tb != tb || vc->entry_gen != cur_vgen || vc->surf_gen != tb->surf_gen) {
                                    tex_id_cache_invalidate();
                                    invalidate_last_tex_ptr(&vc->tex);
                                    const NvnTextureView *v = snap.has_view ? &snap.view : NULL;
                                    GX2Texture *vt = &vc->tex;
                                    *vt = tb->tex;
                                    bool alpha_one = false;
                                    if (v && (v->setmask & 1u)) {
                                        uint32_t fm = v->base_level;
                                        uint32_t nm = v->num_levels ? v->num_levels : 1u;
                                        if (fm >= tb->levels) fm = tb->levels ? (tb->levels - 1u) : 0u;
                                        if (fm + nm > tb->levels) nm = tb->levels - fm;
                                        vt->viewFirstMip = fm;
                                        vt->viewNumMips  = nm ? nm : 1u;
                                    }
                                    if (v && (v->setmask & 2u)) {
                                        uint32_t max_sl = vt->surface.depth ? vt->surface.depth : 1u;
                                        uint32_t fs = v->min_layer;
                                        uint32_t ns = v->num_layers ? v->num_layers : 1u;
                                        if (fs >= max_sl) fs = max_sl - 1u;
                                        if (fs + ns > max_sl) ns = max_sl - fs;
                                        vt->viewFirstSlice = fs;
                                        vt->viewNumSlices  = ns ? ns : 1u;
                                    }
                                    if (v && (v->setmask & 4u)) {
                                        GX2SurfaceFormat vf = gx2_format_from_nvn(v->format, tb->is_rt && !tb->is_depth, &alpha_one);
                                        vt->surface.format = vf;
                                    } else {
                                        (void)gx2_format_from_nvn(snap.tex->format, tb->is_rt && !tb->is_depth, &alpha_one);
                                    }
                                    if (v && (v->setmask & 32u)) {
                                        vt->surface.dim = gx2_dim_from_nvn(v->target);
                                    }
                                    if (v && (v->setmask & (4u | 8u))) {
                                        vt->compMap = gx2_comp_map_for_view(snap.tex, v, alpha_one);
                                    }
                                    if (is_stencil_view) {
                                        vt->surface.format = GX2_SURFACE_FORMAT_UINT_X24_G8;
                                        vt->compMap = GX2_COMP_MAP(GX2_SQ_SEL_G, GX2_SQ_SEL_0, GX2_SQ_SEL_0, GX2_SQ_SEL_1);
                                    }
                                    // Real Latte HW ignores viewFirstSlice on DIM_TEXTURE_2D (always samples slice 0):
                                    // offset surface.image directly by viewFirstSlice * slice_sz when properly aligned!
                                    if (vt->surface.dim == GX2_SURFACE_DIM_TEXTURE_2D &&
                                        vt->viewFirstSlice > 0u &&
                                        vt->viewFirstMip == 0u &&
                                        vt->viewNumMips == 1u &&
                                        vt->surface.image != NULL &&
                                        vt->surface.depth > 1u &&
                                        vt->surface.imageSize > 0u &&
                                        (vt->surface.imageSize % vt->surface.depth) == 0u) {
                                        uint32_t slice_sz = vt->surface.imageSize / vt->surface.depth;
                                        uint32_t align    = vt->surface.alignment ? vt->surface.alignment : 256u;
                                        uint32_t off      = vt->viewFirstSlice * slice_sz;
                                        if (slice_sz > 0u &&
                                            off + slice_sz <= vt->surface.imageSize &&
                                            (off % align) == 0u) {
                                            vt->surface.image      = (uint8_t *)vt->surface.image + off;
                                            vt->surface.imageSize  = slice_sz;
                                            vt->surface.depth      = 1u;
                                            vt->surface.mipLevels  = 1u;
                                            vt->surface.mipmaps    = NULL;
                                            vt->surface.mipmapSize = 0u;
                                            vt->viewFirstSlice     = 0u;
                                            vt->viewNumSlices      = 1u;
                                        }
                                    }
                                    gx2_init_texture_regs_exact(vt, !tb->is_rt && !tb->gpu_owned);
                                    vc->tb        = tb;
                                    vc->entry_gen = cur_vgen;
                                    vc->surf_gen  = tb->surf_gen;
                                }
                                gtex = &vc->tex;
                            } else {
                                gtex = &tb->tex;
                            }
                        } else {
                            gtex = &tb->tex;
                        }
                    }
                } else if (snap.dead_format) {
                    miss_nvn_fmt = snap.dead_format;
                    nvn_dead_slot_sampled(te, tex_id);
                }
                if (gtex) {
                    GX2SurfaceFormat fmt = gtex->surface.format;
                    tex_is_r32f = (fmt == GX2_SURFACE_FORMAT_FLOAT_R32 ||
                                   fmt == GX2_SURFACE_FORMAT_FLOAT_R32_G32 ||
                                   fmt == GX2_SURFACE_FORMAT_FLOAT_R32_G32_B32_A32 ||
                                   fmt == GX2_SURFACE_FORMAT_FLOAT_D24_S8);
                    tex_is_3d   = (gtex->surface.dim == GX2_SURFACE_DIM_TEXTURE_3D);
                }
                if (tex_pool_quiescent && stage < 2 && bound_tb && bound_tb->ready && gtex &&
                    !(bound_vgen & 1u) && bound_tb->last_used_frame == g_gx2.frame_count &&
                    __atomic_load_n(&g_nvn_tex_pool_write_gen, __ATOMIC_RELAXED) == cur_tpg) {
                    uint32_t pick_w = (t_reuse_w >= 0) ? (uint32_t)t_reuse_w
                                    : ((t_free_w >= 0) ? (uint32_t)t_free_w : tex_id_cache_lru_victim(tset));
                    TexIdCacheEntry *tce = &s_tex_id_cache[tbase + pick_w];
                    tce->gen      = s_tex_id_cache_gen;
                    tce->pool_gen = cur_tpg;
                    tce->pool     = s_st.tex_pool;
                    tce->tex_id   = tex_id;
                    tce->vgen     = bound_vgen;
                    tce->surf_gen = bound_tb->surf_gen;
                    tce->gtex     = gtex;
                    tce->tb       = bound_tb;
                    tce->is_r32f  = tex_is_r32f;
                    tce->is_3d    = tex_is_3d;
                    tex_id_cache_mark_mru(tset, pick_w);
                }
            }
        }
        if (s_st.smp_pool && (int)smp_id < s_st.smp_pool->count) {
            uint32_t cur_spg = s_st.cur_smp_pool_gen;
            SmpResolveCacheEntry *sce = &s_smp_resolve_cache[smp_id & (SMP_RESOLVE_CACHE_CAP - 1u)];
            if (__builtin_expect(smp_pool_quiescent &&
                                 sce->gen == s_smp_cache_gen &&
                                 sce->smp_id == smp_id &&
                                 sce->pool == s_st.smp_pool &&
                                 sce->pool_gen == cur_spg, 1)) {
                bound_sgen = sce->sgen;
                if (__builtin_expect(tex_is_r32f, 0)) {
                    if (!sce->gs_point) {
                        sd = &((NvnSamplerDesc *)s_st.smp_pool->entries)[smp_id];
                        sce->gs_point = gx2_sampler_get_point(sd);
                    }
                    gs = sce->gs_point;
                } else if (__builtin_expect(tex_is_3d && sce->is_linear, 0)) {
                    gs = gx2_sampler_get_3d_linear();
                    if (!gs) gs = sce->gs;
                } else {
                    gs = sce->gs;
                }
            } else {
                sd = &((NvnSamplerDesc *)s_st.smp_pool->entries)[smp_id];
                bound_sgen = __atomic_load_n(&sd->gen, __ATOMIC_ACQUIRE);
                bool smp_linear = (sd->mag_filter == 1u || sd->min_filter == 1u ||
                                   sd->min_filter == 3u || sd->min_filter == 5u);
                GX2Sampler *gs_norm = gx2_sampler_get_or_create(sd);
                GX2Sampler *gs_pt   = NULL;
                if (__builtin_expect(tex_is_r32f, 0)) {
                    gs_pt = gx2_sampler_get_point(sd);
                    gs    = gs_pt;
                } else if (__builtin_expect(tex_is_3d && smp_linear, 0)) {
                    gs = gx2_sampler_get_3d_linear();
                    if (!gs) gs = gs_norm;
                } else {
                    gs = gs_norm;
                }
                if (smp_pool_quiescent && !(bound_sgen & 1u) && gs_norm &&
                    __atomic_load_n(&g_nvn_smp_pool_write_gen, __ATOMIC_RELAXED) == cur_spg) {
                    sce->gen       = s_smp_cache_gen;
                    sce->pool_gen  = cur_spg;
                    sce->pool      = s_st.smp_pool;
                    sce->smp_id    = smp_id;
                    sce->sgen      = bound_sgen;
                    sce->gs        = gs_norm;
                    sce->gs_point  = gs_pt;
                    sce->is_linear = smp_linear;
                }
            }
        } else if (__builtin_expect(tex_is_r32f, 0)) {
            gs = s_st.default_smp_pt;
        } else if (__builtin_expect(tex_is_3d, 0)) {
            gs = gx2_sampler_get_3d_linear();
        }
    }
    if (__builtin_expect(!gtex, 0)) {
        if (h != 0ull && miss_nvn_fmt != 0u) {
            Gx2FallbackTexKind fb_kind = choose_fallback_tex_kind(miss_nvn_fmt);
            gtex = gx2_get_fallback_texture(fb_kind);
            if (fb_kind == GX2_FB_DEPTH) {
                tex_is_r32f = true;
                // Re-select point sampler for R32F depth fallback if a linear sampler was resolved
                if (sd) {
                    GX2Sampler *gs_pt = gx2_sampler_get_point(sd);
                    if (gs_pt) gs = gs_pt;
                } else {
                    gs = s_st.default_smp_pt;
                }
            }
            if (!pending_upload) {
                out_fb_kind    = (uint8_t)fb_kind;
                out_is_fb_miss = 1u;
            }
        } else {
            // Empty/unregistered optional NVN pool slot (miss_nvn_fmt == 0) or handle == 0:
            // Switch hardware samples transparent black (0,0,0,0), NOT opaque gray.
            gtex = gx2_get_fallback_texture(GX2_FB_BLACK);
        }
        if (!gtex) gtex = s_st.default_tex ? s_st.default_tex : gx2_default_texture();
    }
    if (__builtin_expect(!gs, 0))   gs   = tex_is_r32f
        ? (s_st.default_smp_pt  ? s_st.default_smp_pt  : gx2_default_sampler(false))
        : (s_st.default_smp_lin ? s_st.default_smp_lin : gx2_default_sampler(true));
    out->unit       = (uint8_t)unit;
    out->skip       = 0u;
    out->handle     = h;
    out->gtex       = gtex;
    out->gsmp       = gs;
    out->tb         = bound_tb;
    out->vgen       = bound_vgen;
    out->sgen       = bound_sgen;
    out->fb_nvn_fmt = miss_nvn_fmt;
    out->fb_kind    = out_fb_kind;
    out->is_fb_miss = out_is_fb_miss;
    return true;
}

// R4: Inlined hot texture resolve after tex_handle_dedup_fast() missed (ZERO duplicate dedup,
// 1-byte tb->fast_flags check, tex_id_cache + smp_resolve_cache direct hit!).
static inline bool resolve_one_texture_miss(int stage, uint32_t unit, uint64_t h, uint32_t cur_sub,
                                            bool tex_pool_quiescent, bool smp_pool_quiescent,
                                            ResolvedTex *out) {
    if (__builtin_expect(stage < 2 && unit < 16u &&
                         h != 0ull && tex_pool_quiescent && smp_pool_quiescent &&
                         s_st.tex_pool != NULL && s_st.smp_pool != NULL, 1)) {
        uint32_t tex_id = (uint32_t)(h & 0xFFFFFull);
        uint32_t smp_id = (uint32_t)((h >> 20) & 0xFFFull);
        if (__builtin_expect((int)tex_id < s_st.tex_pool->count &&
                             (int)smp_id < s_st.smp_pool->count, 1)) {
            TexIdCacheEntry *tce = NULL;
#ifdef TEX_ID_CACHE_WAYS
            uint32_t tset  = tex_id_cache_set(tex_id);
            uint32_t tbase = tset * TEX_ID_CACHE_WAYS;
            uint32_t hit_tw = 0u;
            for (uint32_t tw = 0u; tw < TEX_ID_CACHE_WAYS; tw++) {
                TexIdCacheEntry *cand = &s_tex_id_cache[tbase + tw];
                if (cand->gen == s_tex_id_cache_gen &&
                    cand->tex_id == tex_id &&
                    cand->pool == s_st.tex_pool &&
                    cand->pool_gen == s_st.cur_tex_pool_gen) {
                    tce    = cand;
                    hit_tw = tw;
                    break;
                }
            }
            if (__builtin_expect(tce != NULL, 1)) {
                tex_id_cache_mark_mru(tset, hit_tw);
            }
#else
            TexIdCacheEntry *cand = &s_tex_id_cache[(tex_id ^ (tex_id >> 9)) & (TEX_ID_CACHE_CAP - 1u)];
            if (__builtin_expect(cand->gen == s_tex_id_cache_gen &&
                                 cand->tex_id == tex_id &&
                                 cand->pool == s_st.tex_pool &&
                                 cand->pool_gen == s_st.cur_tex_pool_gen, 1)) {
                tce = cand;
            }
#endif
            if (__builtin_expect(tce != NULL, 1)) {
                Gx2TexBackend *tb = tce->tb;
                if (__builtin_expect(tb != NULL && tb->surf_gen == tce->surf_gen, 1)) {
                    uint8_t ff = tb->fast_flags;
                    uint8_t bad_ff = (uint8_t)(ff & (uint8_t)~(GX2_TEX_FF_CB_INVAL | GX2_TEX_FF_DB_INVAL));
                    if (__builtin_expect(bad_ff == 0u ||
                                         (bad_ff == GX2_TEX_FF_ZC_LINEAR && tb->last_zc_flush_sub == cur_sub), 1)) {
                        if (__builtin_expect((ff & (GX2_TEX_FF_CB_INVAL | GX2_TEX_FF_DB_INVAL)) != 0u, 0)) {
                            ensure_tex_gpu_readable(tb);
                        }
                        SmpResolveCacheEntry *sce = &s_smp_resolve_cache[smp_id & (SMP_RESOLVE_CACHE_CAP - 1u)];
                        if (__builtin_expect(sce->gen == s_smp_cache_gen &&
                                             sce->smp_id == smp_id &&
                                             sce->pool == s_st.smp_pool &&
                                             sce->pool_gen == s_st.cur_smp_pool_gen, 1)) {
                            const GX2Sampler *gs = __builtin_expect(tce->is_r32f, 0)
                                ? sce->gs_point
                                : (__builtin_expect(tce->is_3d && sce->is_linear, 0)
                                   ? gx2_sampler_get_3d_linear()
                                   : sce->gs);
                            if (__builtin_expect(gs != NULL && tce->gtex != NULL, 1)) {
                                if (__builtin_expect(tb->last_used_frame != g_gx2.frame_count, 0)) {
                                    tb->last_used_frame = g_gx2.frame_count;
                                    tb->last_used_ts    = g_gx2.submit_ts_cache;
                                }
#ifdef __WIIU__
                                // Wave Q8 Cut 5: Early-out when different smp_id aliases the same GX2Sampler*
                                // and GX2Texture* + tb already bound on (stage, unit) — updates last_tex_slot
                                // in place and skips 48B ResolvedTex + apply_resolved_tex_commit()!
                                if (__builtin_expect(tce->gtex == s_st.last_tex[stage][unit] &&
                                                     gs == s_st.last_smp[stage][unit] &&
                                                     tb == s_st.last_tex_slot[stage][unit].tb &&
                                                     (stage != 0 || g_gx2_drs_rt_live_count == 0u ||
                                                      (tb->drs_x >= 0.999f && tb->drs_y >= 0.999f)), 0)) {
                                    LastTexSlot *ts = &s_st.last_tex_slot[stage][unit];
                                    LastTexSlotCold *tsc = &s_st.last_tex_slot_cold[stage][unit];
                                    if (__builtin_expect(!(sce->sgen & 1u), 1)) {
                                        ts->handle        = h;
                                        tsc->view_gen     = tce->vgen;
                                        ts->surf_gen      = tb->surf_gen;
                                        tsc->smp_gen      = sce->sgen;
                                        ts->tex_pool_gen  = ((s_st.cur_tex_pool_gen & 1u) == 0u) ? s_st.cur_tex_pool_gen : 0u;
                                        ts->smp_pool_gen  = ((s_st.cur_smp_pool_gen & 1u) == 0u) ? s_st.cur_smp_pool_gen : 0u;
                                        ts->stamped_frame = (uint16_t)g_gx2.frame_count;
                                        ts->tex_mut_gen   = s_st.cur_tex_mut_gen;
                                        ts->fast_ok       = (!tb->is_rt && !tb->gpu_owned && tb->fast_flags == 0u) ? 1u : 0u;
                                        tex_fast_l1_sync_unit(stage, unit, h, ts);
                                    }
                                    return false;
                                }
#endif
                                out->unit       = (uint8_t)unit;
                                out->skip       = 0u;
                                out->handle     = h;
                                out->gtex       = tce->gtex;
                                out->gsmp       = gs;
                                out->tb         = tb;
                                out->vgen       = tce->vgen;
                                out->sgen       = sce->sgen;
                                out->fb_nvn_fmt = 0u;
                                out->fb_kind    = 0u;
                                out->is_fb_miss = 0u;
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    return resolve_one_texture_cold(stage, unit, h, cur_sub, tex_pool_quiescent, smp_pool_quiescent, out);
}

// Exempt textureSize(t0,0)-only VS (zero texel fetches; subtracts 0.01f / tex_size; paired PS scales UVs via RScale).
#define DRS_EXEMPT_TEXSIZE_VS_HASH 0x7012085db565a9bcULL

static __attribute__((noinline)) void drs_disable_for_unsafe_consumer_cold(const Gx2TexBackend *tb,
                                                                           const char *reason,
                                                                           uint64_t sh_hash) {
    if (!tb) return;
    if (!s_drs_halfres_unsafe && tb->width == 512u && tb->height == 288u) {
        s_drs_halfres_unsafe = true;
        LOG("[gx2/drs] half-res 512x288 Post-FX DRS disabled (%s=%016llx)\n",
            reason, (unsigned long long)sh_hash);
    } else if (g_gx2.drs_enabled && (tb->width != 512u || tb->height != 288u)) {
        g_gx2.drs_enabled     = false;
        g_gx2.drs_step_idx    = RSCALE_STEP_FULL;
        g_gx2.frame_drs_scale = 1.0f;
        g_gx2.drs_scale_x     = 1.0f;
        g_gx2.drs_scale_y     = 1.0f;
        LOG("[gx2/drs] full-res %ux%u DRS disabled (%s=%016llx)\n",
            tb->width, tb->height, reason, (unsigned long long)sh_hash);
    }
}

static __attribute__((noinline)) void check_fs_no_rscale_drs_cold(const Gx2ShaderProg *sp) {
    uint32_t tcnt = sp->tex_cnt[1];
    const uint8_t *units = sp->tex_unit[1];
    for (uint32_t i = 0; i < tcnt; i++) {
        uint8_t u = units[i];
        Gx2TexBackend *tb = (u < 16u) ? s_st.last_tex_slot[1][u].tb : NULL;
        if (tb && (tb->drs_x < 0.999f || tb->drs_y < 0.999f)) {
            drs_disable_for_unsafe_consumer_cold(tb, "consumer fs no-rscale", sp->fs_hash);
        }
    }
}

static __attribute__((noinline)) void check_vs_no_rscale_drs_cold(const Gx2ShaderProg *sp) {
    if (sp->vs_hash == DRS_EXEMPT_TEXSIZE_VS_HASH) return;
    uint32_t vtcnt = sp->tex_cnt[0];
    const uint8_t *vunits = sp->tex_unit[0];
    for (uint32_t i = 0; i < vtcnt; i++) {
        uint8_t u = vunits[i];
        Gx2TexBackend *tb = (u < 16u) ? s_st.last_tex_slot[0][u].tb : NULL;
        if (tb && (tb->drs_x < 0.999f || tb->drs_y < 0.999f)) {
            drs_disable_for_unsafe_consumer_cold(tb, "consumer vs samples DRS RT", sp->vs_hash);
        }
    }
}

static __attribute__((noinline)) void apply_resolved_tex_fb_miss_cold(int stage, const ResolvedTex *rt) {
    static uint32_t s_fb_tex_miss_cnt = 0u;
    s_fb_tex_miss_cnt++;
    gx2_telem_anom_add(ANOM_GPU_FALLBACK_TEX, 1u);
    if (s_fb_tex_miss_cnt <= 16u) {
        LOG("[gx2/fb-tex] #%u stage=%d unit=%u nvn_fmt=0x%02x fb_kind=%u in_pass=%u t2w=%u h=0x%016llx\n",
            s_fb_tex_miss_cnt, stage, (unsigned)rt->unit, rt->fb_nvn_fmt, (unsigned)rt->fb_kind,
            g_gx2.in_render_pass ? 1u : 0u, s_tex2d_wrap_count, (unsigned long long)rt->handle);
    }
    if (s_fb_tex_miss_cnt <= 16u ||
        (s_fb_tex_miss_cnt & (s_fb_tex_miss_cnt - 1u)) == 0u ||
        (s_fb_tex_miss_cnt & 255u) == 0u) {
        gx2_telem_fdr_record(FDR_GPU_FALLBACK_TEX, FDR_SEV_WARN,
                             ((uint32_t)stage << 16) | ((uint32_t)rt->unit & 0xFFFFu),
                             (uint32_t)rt->fb_kind, rt->handle);
    }
}

// R4: Inlined texture commit (cold fallback-miss logging outlined above!).
static inline void apply_resolved_tex_commit(int stage, const ResolvedTex *rt, bool vs_has_rscale) {
    uint32_t unit = rt->unit;
    if (__builtin_expect(unit >= 16u, 0)) return;
#if GX2_PROF
    s_prof.tex_binds++;
#if GX2_PROF_SUBDRAW
    uint64_t _tbt0 = prof_now();
#endif
#endif
    if (__builtin_expect(rt->is_fb_miss != 0u, 0)) {
        apply_resolved_tex_fb_miss_cold(stage, rt);
    }
    if (__builtin_expect(rt->gtex != NULL, 1)) {
        set_stage_tex_smp_dedup(stage, unit, rt->gtex, rt->gsmp);
    } else if (rt->gsmp) {
        GX2Texture *fb = gx2_get_fallback_texture(GX2_FB_BLACK);
        set_stage_tex_smp_dedup(stage, unit, fb, rt->gsmp);
    }
    if (__builtin_expect(stage < 2, 1)) {
        LastTexSlot *ts = &s_st.last_tex_slot[stage][unit];
        ts->tb         = rt->tb;
        ts->guest_slot = rt->guest_slot;
        if (rt->tb && (rt->tb->is_rt || rt->tb->gpu_owned)) {
            s_st.rt_bound_tex_mask[stage] |= (1u << unit);
            // Cleanly disable DRS if any VS without an RScale UBO binds a DRS-scaled RT
            // (exempt textureSize-only VS 0x7012085db565a9bc whose paired PS scales UVs via RScale).
            if (__builtin_expect(stage == 0 && !vs_has_rscale && g_gx2_drs_rt_live_count != 0u &&
                                 g_gx2.last_vs_hash != DRS_EXEMPT_TEXSIZE_VS_HASH &&
                                 (rt->tb->drs_x < 0.999f || rt->tb->drs_y < 0.999f), 0)) {
                drs_disable_for_unsafe_consumer_cold(rt->tb, "consumer vs samples DRS RT", g_gx2.last_vs_hash);
            }
        } else {
            s_st.rt_bound_tex_mask[stage] &= ~(1u << unit);
        }
        if (__builtin_expect(rt->handle != 0ull && rt->tb != NULL && !(rt->sgen & 1u), 1)) {
            LastTexSlotCold *tsc = &s_st.last_tex_slot_cold[stage][unit];
            ts->handle        = rt->handle;
            tsc->view_gen     = rt->vgen;
            ts->surf_gen      = rt->tb->surf_gen;
            tsc->smp_gen      = rt->sgen;
            ts->tex_pool_gen  = ((s_st.cur_tex_pool_gen & 1u) == 0u) ? s_st.cur_tex_pool_gen : 0u;
            ts->smp_pool_gen  = ((s_st.cur_smp_pool_gen & 1u) == 0u) ? s_st.cur_smp_pool_gen : 0u;
            ts->stamped_frame = (uint16_t)g_gx2.frame_count;
            ts->tex_mut_gen   = s_st.cur_tex_mut_gen;
            ts->fast_ok       = (!rt->tb->is_rt && !rt->tb->gpu_owned && rt->tb->fast_flags == 0u) ? 1u : 0u;
#ifdef __WIIU__
            tex_fast_l1_sync_unit(stage, unit, rt->handle, ts);
#endif
        } else {
            ts->handle       = 0ull;
            ts->tex_pool_gen = 0u;
            ts->smp_pool_gen = 0u;
            ts->fast_ok      = 0u;
#ifdef __WIIU__
            tex_fast_l1_clear_unit(stage, unit);
#endif
        }
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    s_prof.bind_tex_ns += prof_now() - _tbt0;
#endif
}

static inline void apply_resolved_tex(int stage, const ResolvedTex *rt, bool vs_has_rscale) {
    apply_resolved_tex_commit(stage, rt, vs_has_rscale);
}

static ResolvedTex s_resolved_tex[2][16];

// R4: Single-pass texture resolve — accepts remaining (miss0, miss1) bitmasks when the draw path
// already ran inline tex_handle_dedup_fast(), eliminating 2nd & 3rd duplicate dedup calls!
static __attribute__((noinline)) void resolve_stage_textures(const Gx2ShaderProg *sp, bool same_sp,
                                                             bool dedup_done, uint32_t miss0, uint32_t miss1,
                                                             ResolvedTex resolved[2][16], uint8_t resolved_cnt[2]) {
    resolved_cnt[0] = 0u;
    resolved_cnt[1] = 0u;
    if (!sp) return;
    uint32_t cur_sub = s_st.cur_sub_gen;
    if (sp->has_pak_meta && !sp->is_fallback) {
        if (!dedup_done && same_sp &&
            ((s_st.dirty_tex_mask[0] & sp->used_tex_mask[0]) |
             (s_st.dirty_tex_mask[1] & sp->used_tex_mask[1])) == 0u) {
            return;
        }
        bool tex_pool_quiescent = s_st.tex_pool_quiescent;
        bool smp_pool_quiescent = s_st.smp_pool_quiescent;
        uint32_t pre_miss[2] = { miss0, miss1 };
        for (int stage = 0; stage < 2; stage++) {
            uint32_t cnt = sp->tex_cnt[stage];
            if (cnt == 0u) continue;
            uint32_t dmask = dedup_done
                           ? pre_miss[stage]
                           : (same_sp ? (s_st.dirty_tex_mask[stage] & sp->used_tex_mask[stage]) : 0xFFFFFFFFu);
            if (!dmask) continue;
            uint8_t n = 0u;
            if (__builtin_expect((same_sp || dedup_done) && sp->tex_slot_unique[stage], 1)) {
                const uint8_t *s2u = sp->tex_slot_to_unit[stage];
                while (dmask && n < 16u) {
                    uint32_t sl = (uint32_t)__builtin_ctz(dmask);
                    dmask &= dmask - 1u;
                    uint8_t unit = s2u[sl];
                    if (unit < 16u) {
                        uint64_t h = s_st.tex_handles[stage][sl];
                        if (!dedup_done &&
                            __builtin_expect(tex_handle_dedup_fast(stage, (uint32_t)unit, h, cur_sub), 1)) {
#ifdef __WIIU__
                            tex_fast_l1_set_gslot(stage, (uint32_t)unit, (uint8_t)sl);
#else
                            if (__builtin_expect(s_st.last_tex_slot[stage][unit].guest_slot != (uint8_t)sl, 0)) {
                                s_st.last_tex_slot[stage][unit].guest_slot = (uint8_t)sl;
                            }
#endif
                            continue;
                        }
                        if (resolve_one_texture_miss(stage, (uint32_t)unit, h, cur_sub,
                                                     tex_pool_quiescent, smp_pool_quiescent, &resolved[stage][n])) {
                            resolved[stage][n].guest_slot = (uint8_t)sl;
                            n++;
                        } else {
#ifdef __WIIU__
                            tex_fast_l1_set_gslot(stage, (uint32_t)unit, (uint8_t)sl);
#else
                            if (__builtin_expect(s_st.last_tex_slot[stage][unit].guest_slot != (uint8_t)sl, 0)) {
                                s_st.last_tex_slot[stage][unit].guest_slot = (uint8_t)sl;
                            }
#endif
                        }
                    }
                }
            } else {
                const uint8_t *slots = sp->tex_slot[stage];
                const uint8_t *units = sp->tex_unit[stage];
                for (uint32_t i = 0; i < cnt && n < 16u; i++) {
                    uint8_t sl = slots[i];
                    if (sl < 32u && !((dmask >> sl) & 1u)) continue;
                    uint8_t unit = units[i];
                    uint64_t h = (sl < 32u) ? s_st.tex_handles[stage][sl] : 0ull;
                    uint8_t gsl = (sl < 32u) ? sl : 0xFFu;
                    if (__builtin_expect(unit < 16u && tex_handle_dedup_fast(stage, (uint32_t)unit, h, cur_sub), 1)) {
#ifdef __WIIU__
                        tex_fast_l1_set_gslot(stage, (uint32_t)unit, gsl);
#else
                        if (__builtin_expect(s_st.last_tex_slot[stage][unit].guest_slot != gsl, 0)) {
                            s_st.last_tex_slot[stage][unit].guest_slot = gsl;
                        }
#endif
                        continue;
                    }
                    if (resolve_one_texture_miss(stage, (uint32_t)unit, h, cur_sub,
                                                 tex_pool_quiescent, smp_pool_quiescent, &resolved[stage][n])) {
                        resolved[stage][n].guest_slot = gsl;
                        n++;
                    } else if (unit < 16u) {
#ifdef __WIIU__
                        tex_fast_l1_set_gslot(stage, (uint32_t)unit, gsl);
#else
                        if (s_st.last_tex_slot[stage][unit].guest_slot != gsl) {
                            s_st.last_tex_slot[stage][unit].guest_slot = gsl;
                        }
#endif
                    }
                }
            }
            resolved_cnt[stage] = n;
        }
    } else {
        if (same_sp && ((s_st.dirty_tex_mask[0] | s_st.dirty_tex_mask[1]) & 0xFu) == 0u) return;
        bool tex_pool_quiescent = s_st.tex_pool_quiescent;
        bool smp_pool_quiescent = s_st.smp_pool_quiescent;
        for (int stage = 0; stage < 2; stage++) {
            uint32_t dmask = same_sp ? (s_st.dirty_tex_mask[stage] & 0xFu) : 0xFu;
            if (!dmask) continue;
            uint8_t n = 0u;
            for (uint32_t unit = 0; unit < 4u; unit++) {
                if (!((dmask >> unit) & 1u)) continue;
                uint64_t h = s_st.tex_handles[stage][unit];
                if (__builtin_expect(tex_handle_dedup_fast(stage, unit, h, cur_sub), 1)) {
                    if (__builtin_expect(s_st.last_tex_slot[stage][unit].guest_slot != (uint8_t)unit, 0)) {
                        s_st.last_tex_slot[stage][unit].guest_slot = (uint8_t)unit;
                    }
                    continue;
                }
                if (resolve_one_texture_miss(stage, unit, h, cur_sub,
                                             tex_pool_quiescent, smp_pool_quiescent, &resolved[stage][n])) {
                    resolved[stage][n].guest_slot = (uint8_t)unit;
                    n++;
                } else if (s_st.last_tex_slot[stage][unit].guest_slot != (uint8_t)unit) {
                    s_st.last_tex_slot[stage][unit].guest_slot = (uint8_t)unit;
                }
            }
            resolved_cnt[stage] = n;
        }
    }
}

static __attribute__((noinline)) void bind_texture_handle(int stage, uint32_t unit, uint64_t h,
                                                        uint8_t guest_slot, bool vs_has_rscale) {
    uint32_t cur_sub = s_st.cur_sub_gen;
    if (__builtin_expect(stage < 2 && unit < 16u && tex_handle_dedup_fast(stage, unit, h, cur_sub), 1)) {
        if (__builtin_expect(s_st.last_tex_slot[stage][unit].guest_slot != guest_slot, 0)) {
            s_st.last_tex_slot[stage][unit].guest_slot = guest_slot;
        }
        return;
    }
    ResolvedTex rt;
    if (resolve_one_texture_miss(stage, unit, h, cur_sub,
                                 s_st.tex_pool_quiescent, s_st.smp_pool_quiescent, &rt)) {
        rt.guest_slot = guest_slot;
        apply_resolved_tex_commit(stage, &rt, vs_has_rscale);
    } else if (stage < 2 && unit < 16u && s_st.last_tex_slot[stage][unit].guest_slot != guest_slot) {
        s_st.last_tex_slot[stage][unit].guest_slot = guest_slot;
    }
}

// Outlined cold VS GMem/SSBO binding helper (runs only for shaders with vs_gmem_bind != NONE)
static __attribute__((noinline)) void bind_vs_gmem_buffer(const ShaderPakEntry *pak,
                                                          uint32_t gmem_total,
                                                          const uint32_t vs_ssbo_off[16],
                                                          const uint32_t vs_ssbo_sz[16],
                                                          bool gmem_hash_cached,
                                                          uint64_t cached_gh) {
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _tg0 = prof_now();
#endif
    if (gmem_total > 0u) {
        bool is_tex = (pak->vs_gmem_bind & SHADER_PAK_BIND_TEX_FLAG) != 0u;
        uint64_t gh;
        if (gmem_hash_cached) {
            gh = cached_gh;
        } else {
            // Wave Q10 G3: Hash ONLY active read SSBOs (vs_ssbo_sz[i] > 0) and exclude volatile
            // 64K-page dirty_gen so identical bone SSBOs reused between DepthShadow and Main pass
            // hash identically even when unrelated UBOs share a 64K page or extra SSBOs are bound!
            gh = fnv64_init();
            gh = fnv64_u32(gh, is_tex ? 1u : 0u);
            gh = fnv64_u32(gh, gmem_total);
            uint32_t sm = s_st.ssbo_bound_mask[0];
            uint32_t active_mask = 0u;
            while (sm) {
                uint32_t i = (uint32_t)__builtin_ctz(sm);
                sm &= sm - 1u;
                if (vs_ssbo_sz[i] > 0u) {
                    active_mask |= (1u << i);
                    gh = fnv64_u32(gh, (i << 24) ^ vs_ssbo_off[i]);
                    gh = fnv64_u32(gh, vs_ssbo_sz[i]);
                    gh = fnv64_u64(gh, s_st.ssbos[0][i].address);
                    gh = fnv64_u64(gh, s_st.ssbos[0][i].size);
                }
            }
            gh = fnv64_u32(gh, active_mask);
            s_st.ssbo_dirty            = false;
            s_st.cached_gmem_is_tex    = is_tex;
            s_st.cached_gmem_ssbo_mask = pak->vs_ssbo_read;
            s_st.cached_gmem_total     = gmem_total;
            s_st.cached_gmem_hash      = gh;
            memcpy(s_st.cached_vs_ssbo_off, vs_ssbo_off, sizeof s_st.cached_vs_ssbo_off);
            memcpy(s_st.cached_vs_ssbo_sz,  vs_ssbo_sz,  sizeof s_st.cached_vs_ssbo_sz);
        }

        uint32_t gset  = (uint32_t)((gh ^ (gh >> 32)) * 0x9e3779b1u >> 28) & (GMEM_RING_SETS - 1u);
        uint32_t gbase = gset * GMEM_RING_WAYS;
        GmemRingCacheEntry *ghit = NULL;
        uint32_t want_gen = is_tex ? s_gmem_tex2d_pool.cache_gen : s_ring_cache_gen;
        for (uint32_t gw = 0u; gw < GMEM_RING_WAYS; gw++) {
            GmemRingCacheEntry *ge = &s_gmem_ring_cache[gbase + gw];
            if (ge->gen == want_gen &&
                ge->hash == gh &&
                ge->gmem_total == gmem_total &&
                ge->is_tex == is_tex &&
                (!is_tex || ge->tex_slot != NULL)) {
                bool mut_dirty = false;
                if (__builtin_expect(s_cur_mut_gen != ge->mut_gen, 0)) {
                    for (uint32_t k = 0u; k < ge->ssbo_cnt; k++) {
                        if (!mut_gen_pages_clean(ge->ssbo_p0[k], ge->ssbo_p1[k], ge->mut_gen)) {
                            mut_dirty = true;
                            break;
                        }
                    }
                }
                if (mut_dirty || ge->sub_gen != s_coh_sub_gen) {
                    const uint8_t *base_ptr = ge->is_tex ? ge->tex_slot->buf : ge->ubo_ptr;
                    bool same = true;
                    for (uint32_t k = 0u; k < ge->ssbo_cnt; k++) {
                        bool coh = false;
                        uint32_t dgen = gx2_guest_dirty_gen_at(ge->ssbo_addr[k], (uint64_t)ge->ssbo_sz[k], &coh);
                        if (!mut_dirty && !coh && !((ge->ssbo_coh_mask >> k) & 1u) && dgen == ge->ssbo_dirty_gen[k]) {
                            continue;
                        }
                        const uint8_t *src_k = (const uint8_t *)g_cptr(ge->ssbo_addr[k]);
                        const uint8_t *dst_k = base_ptr + ge->ssbo_off[k];
                        bool eq = (ge->is_tex && !g_gx2_is_real_wiiu)
                            ? buf_eq_bswap32(src_k, dst_k, ge->ssbo_sz[k])
                            : (memcmp(src_k, dst_k, (size_t)ge->ssbo_sz[k]) == 0);
                        if (!eq) {
                            same = false;
                            break;
                        }
                        ge->ssbo_dirty_gen[k] = dgen;
                        if (coh) ge->ssbo_coh_mask |=  (uint16_t)(1u << k);
                        else     ge->ssbo_coh_mask &= (uint16_t)~(1u << k);
                    }
                    if (!same) {
                        if (ge->is_tex && ge->tex_slot) invalidate_last_tex_ptr(&ge->tex_slot->tex);
                        ge->gen = 0u;
                        continue;
                    }
                    ge->sub_gen = s_coh_sub_gen;
                }
                ge->mut_gen = s_cur_mut_gen;
                ghit = ge;
                break;
            }
        }

        if (ghit) {
#if GX2_PROF
            s_prof.gmem_hits++;
#endif
            if (is_tex) {
                uint32_t tex_slot = (uint32_t)(pak->vs_gmem_bind & 0x7Fu);
                bind_tex2d_point(0, tex_slot, &ghit->tex_slot->tex);
            } else {
                set_stage_ubo_dedup(0, (uint32_t)pak->vs_gmem_bind, ghit->ubo_sz, ghit->ubo_ptr);
            }
        } else if (is_tex) {
#if GX2_PROF
            s_prof.gmem_misses++;
#endif
            uint32_t tex_slot = (uint32_t)(pak->vs_gmem_bind & 0x7Fu);
            uint32_t tier     = tex2d_tier_for_size(gmem_total);
            Tex2dPoolSlot *slot = tex2d_pool_alloc(&s_gmem_tex2d_pool, tier);
            if (slot) {
                uint8_t *dst        = slot->buf;
                uint32_t data_bytes = slot->data_rows * slot->dst_row;
                if (data_bytes > slot->img_sz) data_bytes = slot->img_sz;

                uint32_t written_end = 0u;
                uint8_t  rec_cnt = 0u;
                uint64_t rec_addr[16];
                uint32_t rec_off[16];
                uint32_t rec_sz[16];
                for (uint32_t i = 0; i < 16u; i++) {
                    if (vs_ssbo_sz[i] == 0u || vs_ssbo_off[i] >= data_bytes) continue;
                    if (vs_ssbo_off[i] > written_end) {
                        memset(dst + written_end, 0, vs_ssbo_off[i] - written_end);
                    }
                    uint32_t csz = vs_ssbo_sz[i];
                    if (vs_ssbo_off[i] + csz > data_bytes) csz = data_bytes - vs_ssbo_off[i];
                    if (g_gx2_is_real_wiiu) {
                        memcpy(dst + vs_ssbo_off[i],
                               (const uint8_t *)g_cptr(s_st.ssbos[0][i].address), csz);
                    } else {
                        copy_le32_to_be32(dst + vs_ssbo_off[i],
                                          (const uint8_t *)g_cptr(s_st.ssbos[0][i].address), csz);
                    }
                    rec_addr[rec_cnt] = s_st.ssbos[0][i].address;
                    rec_off[rec_cnt]  = vs_ssbo_off[i];
                    rec_sz[rec_cnt]   = csz;
                    rec_cnt++;
                    written_end = vs_ssbo_off[i] + csz;
                }
                uint32_t flush_end = written_end;
                if (written_end < slot->prev_written_bytes) {
                    uint32_t zend = (slot->prev_written_bytes < data_bytes) ? slot->prev_written_bytes : data_bytes;
                    if (written_end < zend) {
                        memset(dst + written_end, 0, zend - written_end);
                        flush_end = zend;
                    }
                }
                slot->prev_written_bytes = written_end;
                if (!g_gx2_is_real_wiiu && data_bytes + slot->dst_row <= slot->img_sz) {
                    fill_tex2d_sentinel_row(dst + data_bytes, slot->dst_row);
                }
#ifdef __WIIU__
                if (g_gx2_is_real_wiiu) {
                    ppc_dcbst_range(dst, flush_end);
                    s_ring_dirty_sync = true;
                } else
#else
                (void)flush_end;
#endif
                tex2d_pool_mark_dirty(&s_gmem_tex2d_pool, tier, slot);

                uint32_t cur_gen = s_gmem_tex2d_pool.cache_gen;
                uint32_t pick = gbase + (s_gmem_ring_rr[gset]++ & (GMEM_RING_WAYS - 1u));
                for (uint32_t gw = 0u; gw < GMEM_RING_WAYS; gw++) {
                    uint32_t gi = gbase + gw;
                    uint32_t eg = s_gmem_ring_cache[gi].is_tex ? cur_gen : s_ring_cache_gen;
                    if (s_gmem_ring_cache[gi].gen != eg) { pick = gi; break; }
                }
                GmemRingCacheEntry *ge = &s_gmem_ring_cache[pick];
                ge->gen           = cur_gen;
                ge->sub_gen       = s_coh_sub_gen;
                ge->hash          = gh;
                ge->gmem_total    = gmem_total;
                ge->is_tex        = true;
                ge->ssbo_cnt      = rec_cnt;
                ge->mut_gen       = s_cur_mut_gen;
                ge->ssbo_coh_mask = 0u;
                for (uint32_t k = 0u; k < rec_cnt; k++) {
                    ge->ssbo_addr[k] = rec_addr[k];
                    ge->ssbo_off[k]  = rec_off[k];
                    ge->ssbo_sz[k]   = rec_sz[k];
                    uint32_t p0 = 0xFFFFFFFFu, p1 = 0u;
                    if (!coh_page_range(rec_addr[k], (uint64_t)rec_sz[k], &p0, &p1)) p0 = 0xFFFFFFFFu;
                    ge->ssbo_p0[k]   = p0;
                    ge->ssbo_p1[k]   = p1;
                    if (p0 != 0xFFFFFFFFu) {
                        aux_occ_mark_range(p0, p1);
                        if (p0 < s_gmem_ring_min_p) s_gmem_ring_min_p = p0;
                        if (p1 > s_gmem_ring_max_p) s_gmem_ring_max_p = p1;
                    }
                    bool scoh = false;
                    ge->ssbo_dirty_gen[k] = gx2_guest_dirty_gen_at(rec_addr[k], (uint64_t)rec_sz[k], &scoh);
                    if (scoh) ge->ssbo_coh_mask |= (uint16_t)(1u << k);
                }
                ge->ubo_sz     = 0u;
                ge->ubo_ptr    = NULL;
                ge->tex_slot   = slot;
                s_gmem_ring_has_entries = true;
                bind_tex2d_point(0, tex_slot, &slot->tex);
            } else {
                bind_zero_cbuf(0, pak->vs_gmem_bind);
            }
        } else {
#if GX2_PROF
            s_prof.gmem_misses++;
#endif
            uint32_t sz = (gmem_total + 255u) & ~255u;
            if (sz > 65536u) sz = 65536u;
            uint8_t *dst = ubo_ring_alloc_fast(sz, GX2_UNIFORM_BLOCK_ALIGNMENT);
            if (dst) {
                uint32_t written_end = 0u;
                uint8_t  rec_cnt = 0u;
                uint64_t rec_addr[16];
                uint32_t rec_off[16];
                uint32_t rec_sz[16];
                for (uint32_t i = 0; i < 16u; i++) {
                    if (vs_ssbo_sz[i] == 0u || vs_ssbo_off[i] >= sz) continue;
                    if (vs_ssbo_off[i] > written_end) {
                        memset(dst + written_end, 0, vs_ssbo_off[i] - written_end);
                    }
                    uint32_t csz = vs_ssbo_sz[i];
                    if (vs_ssbo_off[i] + csz > sz) csz = sz - vs_ssbo_off[i];
                    memcpy(dst + vs_ssbo_off[i],
                           (const uint8_t *)g_cptr(s_st.ssbos[0][i].address), csz);
                    rec_addr[rec_cnt] = s_st.ssbos[0][i].address;
                    rec_off[rec_cnt]  = vs_ssbo_off[i];
                    rec_sz[rec_cnt]   = csz;
                    rec_cnt++;
                    written_end = vs_ssbo_off[i] + csz;
                }
                if (written_end < sz) {
                    memset(dst + written_end, 0, sz - written_end);
                }
#ifdef __WIIU__
                if (g_gx2_is_real_wiiu) {
                    ppc_dcbst_range(dst, sz);
                    s_ring_dirty_sync = true;
                } else
#endif
                ubo_ring_mark_dirty(dst, sz, GX2_INVALIDATE_MODE_UNIFORM_BLOCK);

                uint32_t pick = gbase + (s_gmem_ring_rr[gset]++ & (GMEM_RING_WAYS - 1u));
                for (uint32_t gw = 0u; gw < GMEM_RING_WAYS; gw++) {
                    uint32_t gi = gbase + gw;
                    uint32_t eg = s_gmem_ring_cache[gi].is_tex ? s_gmem_tex2d_pool.cache_gen : s_ring_cache_gen;
                    if (s_gmem_ring_cache[gi].gen != eg) { pick = gi; break; }
                }
                GmemRingCacheEntry *ge = &s_gmem_ring_cache[pick];
                ge->gen           = s_ring_cache_gen;
                ge->sub_gen       = s_coh_sub_gen;
                ge->hash          = gh;
                ge->gmem_total    = gmem_total;
                ge->is_tex        = false;
                ge->ssbo_cnt      = rec_cnt;
                ge->mut_gen       = s_cur_mut_gen;
                ge->ssbo_coh_mask = 0u;
                for (uint32_t k = 0u; k < rec_cnt; k++) {
                    ge->ssbo_addr[k] = rec_addr[k];
                    ge->ssbo_off[k]  = rec_off[k];
                    ge->ssbo_sz[k]   = rec_sz[k];
                    uint32_t p0 = 0xFFFFFFFFu, p1 = 0u;
                    if (!coh_page_range(rec_addr[k], (uint64_t)rec_sz[k], &p0, &p1)) p0 = 0xFFFFFFFFu;
                    ge->ssbo_p0[k]   = p0;
                    ge->ssbo_p1[k]   = p1;
                    if (p0 != 0xFFFFFFFFu) {
                        aux_occ_mark_range(p0, p1);
                        if (p0 < s_gmem_ring_min_p) s_gmem_ring_min_p = p0;
                        if (p1 > s_gmem_ring_max_p) s_gmem_ring_max_p = p1;
                    }
                    bool scoh = false;
                    ge->ssbo_dirty_gen[k] = gx2_guest_dirty_gen_at(rec_addr[k], (uint64_t)rec_sz[k], &scoh);
                    if (scoh) ge->ssbo_coh_mask |= (uint16_t)(1u << k);
                }
                ge->ubo_sz     = sz;
                ge->ubo_ptr    = dst;
                ge->tex_slot   = NULL;
                s_gmem_ring_has_entries = true;
                set_stage_ubo_dedup(0, (uint32_t)pak->vs_gmem_bind, sz, dst);
            } else {
                bind_zero_cbuf(0, pak->vs_gmem_bind);
            }
        }
    } else {
        bind_zero_cbuf(0, pak->vs_gmem_bind);
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    s_prof.ubo_gmem_ns += prof_now() - _tg0;
#endif
}

// Cold full resource bind path (shader switch, ring/pool wrap, or fallback shader): outlined noinline
// so bind_stage_ubos_and_textures() keeps the 90%+ same_sp fast path in < 2 KiB of Espresso L1i!
static __attribute__((noinline)) void bind_stage_ubos_full(Gx2ShaderProg *sp,
                                                           const ResolvedTex resolved[2][16],
                                                           const uint8_t resolved_cnt[2],
                                                           bool have_resolved,
                                                           uint32_t gen_start,
                                                           uint32_t t2d_start) {
    if (sp->has_pak_meta && !sp->is_fallback) {
        const ShaderPakEntry *pak = &sp->pak;
#if GX2_PROF
        s_prof.same_sp_misses++;
#endif
        const Gx2ShaderProg *prev_sp = s_st.last_bound_sp;
        bool can_diff_prev = (prev_sp != NULL && prev_sp != sp &&
                              prev_sp->has_pak_meta && !prev_sp->is_fallback &&
                              s_st.last_bind_ring_gen == gen_start &&
                              s_st.last_bind_tex2d_gen == t2d_start);
        uint32_t shared_clean_ubo[2] = { 0u, 0u };
        if (can_diff_prev) {
            uint32_t diff0 = (sp->used_ubo_mask[0] ^ prev_sp->used_ubo_mask[0]) | s_st.dirty_ubo_mask[0];
            uint32_t diff1 = (sp->used_ubo_mask[1] ^ prev_sp->used_ubo_mask[1]) | s_st.dirty_ubo_mask[1];
            shared_clean_ubo[0] = sp->used_ubo_mask[0] & ~diff0;
            shared_clean_ubo[1] = sp->used_ubo_mask[1] & ~diff1;
        }

        // Bounded 4-iteration retry: if any ubo_ring or tex2d pool wraps on slot k of a draw,
        // re-bind slots 0..k-1 cleanly from the fresh half BEFORE submitting GX2Draw*!
        for (int attempt = 0; attempt < 4; attempt++) {
            // 0. Plan packed VS SSBO layout inside gmem_tex (16-byte aligned offsets, capped at 1 MiB)
            // Skip memset(vs_ssbo_off/sz) completely when vs_gmem_bind == NONE or no VS SSBOs bound!
            uint32_t vs_ssbo_off[16];
            uint32_t vs_ssbo_sz[16];
            uint32_t gmem_total = 0u;
            bool     gmem_hash_cached = false;
            uint64_t cached_gh = 0ull;
            if (pak->vs_gmem_bind != SHADER_PAK_BIND_NONE && s_st.ssbo_bound_mask[0] != 0u) {
                bool is_tex_gmem = (pak->vs_gmem_bind & SHADER_PAK_BIND_TEX_FLAG) != 0u;
                if (!s_st.ssbo_dirty &&
                    s_st.cached_gmem_ssbo_mask == pak->vs_ssbo_read &&
                    s_st.cached_gmem_is_tex == is_tex_gmem) {
                    memcpy(vs_ssbo_off, s_st.cached_vs_ssbo_off, sizeof vs_ssbo_off);
                    memcpy(vs_ssbo_sz,  s_st.cached_vs_ssbo_sz,  sizeof vs_ssbo_sz);
                    gmem_total       = s_st.cached_gmem_total;
                    cached_gh        = s_st.cached_gmem_hash;
                    gmem_hash_cached = true;
                } else {
                    memset(vs_ssbo_off, 0, sizeof vs_ssbo_off);
                    memset(vs_ssbo_sz,  0, sizeof vs_ssbo_sz);
                    for (int pass = 0; pass < 2 && gmem_total == 0u; pass++) {
                        uint32_t sm = s_st.ssbo_bound_mask[0];
                        if (pass == 0 && pak->vs_ssbo_read) sm &= pak->vs_ssbo_read;
                        while (sm) {
                            uint32_t i = (uint32_t)__builtin_ctz(sm);
                            sm &= sm - 1u;
                            NvnBufRange sb = s_st.ssbos[0][i];
                            if (!sb.address || !sb.size) continue;
                            uint32_t cur = (gmem_total + 15u) & ~15u;
                            if (cur >= 1024u * 1024u) break;
                            uint32_t avail = (1024u * 1024u) - cur;
                            uint32_t sz    = (sb.size > avail) ? avail : (uint32_t)sb.size;
                            vs_ssbo_off[i] = cur;
                            vs_ssbo_sz[i]  = sz;
                            gmem_total     = cur + sz;
                        }
                    }
                }
            }

            bool vs_uses_ssbo = (pak->vs_gmem_bind != SHADER_PAK_BIND_NONE || pak->vs_ssbo_read != 0u);
            bool has_vs_ssbo  = (gmem_total > 0u) || (vs_uses_ssbo && s_st.ssbo_bound_mask[0] != 0u);
            bool has_fs_ssbo  = (pak->fs_cbuf_map[0] != SHADER_PAK_BIND_NONE) && (s_st.ssbo_bound_mask[1] != 0u);
            bool cb0_hash_ready = false;
            uint64_t cb0_hash   = 0ull;

            // 1. Bind VS and FS cbufs using precomputed compact binding lists (zero empty-slot scans):
            DrawUboStageCache ubo_sc[DRAW_UBO_STAGE_CACHE_CAP];
            uint32_t ubo_sc_cnt = 0u;
            uint32_t ubo_sc_rg  = s_ring_cache_gen;
            ubo_batch_begin();
            for (int stage = 0; stage < 2; stage++) {
                uint32_t ccnt = sp->cbuf_cnt[stage];
                const uint8_t *ck    = sp->cbuf_k[stage];
                const uint8_t *cbind = sp->cbuf_bind[stage];
                for (uint32_t ci_idx = 0; ci_idx < ccnt; ci_idx++) {
                    uint32_t k    = ck[ci_idx];
                    uint8_t  bind = cbind[ci_idx];

                    if (k == 0u) {
                        bool stage_any_ssbo = (stage == 0)
                            ? (vs_uses_ssbo && has_vs_ssbo)
                            : (has_fs_ssbo || (vs_uses_ssbo && has_vs_ssbo));
                        if (!stage_any_ssbo) {
                            if (bind & SHADER_PAK_BIND_TEX_FLAG) {
                                bind_zero_cbuf(stage, bind);
                            } else if (s_st.zero_cb0) {
                                set_stage_ubo_dedup(stage, (uint32_t)bind, 0x800u, s_st.zero_cb0);
                            } else {
                                bind_zero_cbuf(stage, bind);
                            }
                            continue;
                        }
                        if (!cb0_hash_ready) {
                            uint64_t ch = fnv64_init();
                            uint32_t vsm = (gmem_total > 0u || vs_uses_ssbo) ? s_st.ssbo_bound_mask[0] : 0u;
                            uint32_t fsm = has_fs_ssbo ? s_st.ssbo_bound_mask[1] : 0u;
                            ch = fnv64_u32(ch, (vsm << 16) | fsm);
                            while (vsm) {
                                uint32_t i = (uint32_t)__builtin_ctz(vsm);
                                vsm &= vsm - 1u;
                                if (gmem_total > 0u && vs_ssbo_sz[i] > 0u) {
                                    ch = fnv64_u32(ch, ((1u << 28) | (i << 24)) ^ vs_ssbo_off[i]);
                                    ch = fnv64_u32(ch, (uint32_t)s_st.ssbos[0][i].size);
                                } else if (vs_uses_ssbo && s_st.ssbos[0][i].address && s_st.ssbos[0][i].size) {
                                    ch = fnv64_u32(ch, (2u << 28) | i);
                                    ch = fnv64_u64(ch, s_st.ssbos[0][i].address);
                                    ch = fnv64_u32(ch, (uint32_t)s_st.ssbos[0][i].size);
                                }
                            }
                            while (fsm) {
                                uint32_t i = (uint32_t)__builtin_ctz(fsm);
                                fsm &= fsm - 1u;
                                if (s_st.ssbos[1][i].address && s_st.ssbos[1][i].size) {
                                    ch = fnv64_u32(ch, (3u << 28) | i);
                                    ch = fnv64_u64(ch, s_st.ssbos[1][i].address);
                                    ch = fnv64_u32(ch, (uint32_t)s_st.ssbos[1][i].size);
                                }
                            }
                            cb0_hash       = ch;
                            cb0_hash_ready = true;
                        }

                        bool is_tex = (bind & SHADER_PAK_BIND_TEX_FLAG) != 0u;
                        uint32_t cb0_tgen = s_cb0_tex2d_pool.cache_gen;
                        uint32_t cset  = (uint32_t)((cb0_hash ^ (cb0_hash >> 32)) * 0x9e3779b1u >> 29) & (CB0_RING_SETS - 1u);
                        uint32_t cbase = cset * CB0_RING_WAYS;
                        Cb0RingCacheEntry *hit = NULL;
                        for (uint32_t cw = 0u; cw < CB0_RING_WAYS; cw++) {
                            Cb0RingCacheEntry *cand_ce = &s_cb0_ring_cache[cbase + cw];
                            if (cand_ce->hash != cb0_hash) continue;
                            if (is_tex && cand_ce->tex_gen == cb0_tgen && cand_ce->tex_slot != NULL) {
                                hit = cand_ce;
                                break;
                            }
                            if (!is_tex && cand_ce->ubo_gen == s_ring_cache_gen && cand_ce->ubo_ptr != NULL) {
                                hit = cand_ce;
                                break;
                            }
                        }
                        if (hit) {
                            if (is_tex) {
                                bind_tex2d_point(stage, (uint32_t)(bind & 0x7Fu), &hit->tex_slot->tex);
                            } else {
                                set_stage_ubo_dedup(stage, (uint32_t)bind, 0x800u, hit->ubo_ptr);
                            }
                            continue;
                        }

                        // Populate VS/FS SSBO descriptors at 0x110+16*i / 0x510+16*i in Little-Endian
                        memset(s_cb0_scratch, 0, 0x800u);
                        for (uint32_t i = 0; i < 16u; i++) {
                            if (gmem_total > 0u && vs_ssbo_sz[i] > 0u) {
                                uint8_t *w = s_cb0_scratch + 0x110u + 16u * i;
                                le_st32(w +  0, vs_ssbo_off[i]);
                                le_st32(w +  4, 1u);
                                le_st32(w +  8, (uint32_t)s_st.ssbos[0][i].size);
                                le_st32(w + 12, 0u);
                            } else if (vs_uses_ssbo && s_st.ssbos[0][i].address && s_st.ssbos[0][i].size) {
                                uint8_t *w = s_cb0_scratch + 0x110u + 16u * i;
                                le_st32(w +  0, (uint32_t)(s_st.ssbos[0][i].address & 0xFFFFFFFFull));
                                le_st32(w +  4, (uint32_t)(s_st.ssbos[0][i].address >> 32));
                                le_st32(w +  8, (uint32_t)s_st.ssbos[0][i].size);
                                le_st32(w + 12, 0u);
                            }
                            if (has_fs_ssbo && s_st.ssbos[1][i].address && s_st.ssbos[1][i].size) {
                                uint8_t *w = s_cb0_scratch + 0x510u + 16u * i;
                                le_st32(w +  0, (uint32_t)(s_st.ssbos[1][i].address & 0xFFFFFFFFull));
                                le_st32(w +  4, (uint32_t)(s_st.ssbos[1][i].address >> 32));
                                le_st32(w +  8, (uint32_t)s_st.ssbos[1][i].size);
                                le_st32(w + 12, 0u);
                            }
                        }

                        if (is_tex) {
                            uint32_t tex_slot = (uint32_t)(bind & 0x7Fu);
                            Tex2dPoolSlot *slot = tex2d_pool_alloc(&s_cb0_tex2d_pool, TEX2D_TIER_XS);
                            if (!slot) {
                                bind_zero_cbuf(stage, bind);
                                continue;
                            }
                            fill_tex2d_rows(slot->buf, slot->img_sz, slot->dst_row, s_cb0_scratch,
                                            0x800u, false, 256u * 16u, slot->data_rows, true,
                                            &slot->prev_written_bytes);
#ifdef __WIIU__
                            if (!g_gx2_is_real_wiiu)
#endif
                            tex2d_pool_mark_dirty(&s_cb0_tex2d_pool, TEX2D_TIER_XS, slot);

                            uint32_t cur_tgen = s_cb0_tex2d_pool.cache_gen;
                            Cb0RingCacheEntry *ce = NULL;
                            for (uint32_t cw = 0u; cw < CB0_RING_WAYS; cw++) {
                                uint32_t ci = cbase + cw;
                                if (s_cb0_ring_cache[ci].hash == cb0_hash &&
                                    (s_cb0_ring_cache[ci].ubo_gen == s_ring_cache_gen ||
                                     s_cb0_ring_cache[ci].tex_gen == cur_tgen)) {
                                    ce = &s_cb0_ring_cache[ci];
                                    break;
                                }
                            }
                            if (!ce) {
                                uint32_t pick = cbase + (s_cb0_ring_rr[cset]++ & (CB0_RING_WAYS - 1u));
                                for (uint32_t cw = 0u; cw < CB0_RING_WAYS; cw++) {
                                    uint32_t ci = cbase + cw;
                                    if (s_cb0_ring_cache[ci].ubo_gen != s_ring_cache_gen &&
                                        s_cb0_ring_cache[ci].tex_gen != cur_tgen) {
                                        pick = ci;
                                        break;
                                    }
                                }
                                ce = &s_cb0_ring_cache[pick];
                                ce->hash    = cb0_hash;
                                ce->ubo_gen = 0u;
                                ce->ubo_ptr = NULL;
                            }
                            ce->tex_gen  = cur_tgen;
                            ce->tex_slot = slot;
                            bind_tex2d_point(stage, tex_slot, &slot->tex);
                        } else {
                            uint8_t *cb0 = ubo_ring_alloc_fast(0x800u, GX2_UNIFORM_BLOCK_ALIGNMENT);
                            if (!cb0) {
                                bind_zero_cbuf(stage, bind);
                                continue;
                            }
                            ubo_copy_to_ring(cb0, s_cb0_scratch, 0x800u, 0x800u);
#ifdef __WIIU__
                            if (!g_gx2_is_real_wiiu)
#endif
                            ubo_ring_mark_dirty(cb0, 0x800u, GX2_INVALIDATE_MODE_UNIFORM_BLOCK);

                            uint32_t cur_tgen = s_cb0_tex2d_pool.cache_gen;
                            Cb0RingCacheEntry *ce = NULL;
                            for (uint32_t cw = 0u; cw < CB0_RING_WAYS; cw++) {
                                uint32_t ci = cbase + cw;
                                if (s_cb0_ring_cache[ci].hash == cb0_hash &&
                                    (s_cb0_ring_cache[ci].ubo_gen == s_ring_cache_gen ||
                                     s_cb0_ring_cache[ci].tex_gen == cur_tgen)) {
                                    ce = &s_cb0_ring_cache[ci];
                                    break;
                                }
                            }
                            if (!ce) {
                                uint32_t pick = cbase + (s_cb0_ring_rr[cset]++ & (CB0_RING_WAYS - 1u));
                                for (uint32_t cw = 0u; cw < CB0_RING_WAYS; cw++) {
                                    uint32_t ci = cbase + cw;
                                    if (s_cb0_ring_cache[ci].ubo_gen != s_ring_cache_gen &&
                                        s_cb0_ring_cache[ci].tex_gen != cur_tgen) {
                                        pick = ci;
                                        break;
                                    }
                                }
                                ce = &s_cb0_ring_cache[pick];
                                ce->hash     = cb0_hash;
                                ce->tex_gen  = 0u;
                                ce->tex_slot = NULL;
                            }
                            ce->ubo_gen = s_ring_cache_gen;
                            ce->ubo_ptr = cb0;
                            set_stage_ubo_dedup(stage, (uint32_t)bind, 0x800u, cb0);
                        }
                        continue;
                    }

                    NvnBufRange br = { 0, 0 };
                    if (k == 1u) {
                        // Fast path: pre-resolved CB1 sidecar pointer + cached GX2Texture* on Gx2ShaderProg
                        const uint8_t *cb1_raw = sp->cb1_ptr[stage];
                        uint32_t       cb1_sz  = sp->cb1_sz[stage];
                        if (!cb1_raw && s_st.program) {
                            const NvnShaderStage *ss = &s_st.program->stages[stage];
                            if (ss->code_addr && ss->const_offset && ss->const_size) {
                                const uint8_t *code = (const uint8_t *)g_cptr(ss->code_addr);
                                bool is_wush = (le_ld32(code + 0x04) == 0x57555348u &&
                                                le_ld32(code + 0x18) == 0x48535557u);
                                if (!is_wush) {
                                    br.address = ss->code_addr + (uint64_t)ss->const_offset;
                                    br.size    = (uint64_t)ss->const_size;
                                }
                            }
                        }
                        if (cb1_raw && cb1_sz) {
                            if (bind & SHADER_PAK_BIND_TEX_FLAG) {
                                uint32_t tex_slot = (uint32_t)(bind & 0x7Fu);
                                GX2Texture *ctex = sp->cb1_tex[stage];
                                if (__builtin_expect(ctex != NULL, 1)) {
                                    bind_tex2d_point(stage, tex_slot, ctex);
                                } else {
                                    ctex = bind_cb1_as_tex2d(stage, tex_slot, cb1_raw, cb1_sz);
                                    if (ctex) sp->cb1_tex[stage] = ctex;
                                }
                            } else {
                                // CB1 sidecar entries are pre-aligned/padded to 256B & cache-flushed once at load
                                uint32_t max_sz  = ((uint32_t)bind < 16u && sp->ubo_max_sz[stage][bind])
                                                 ? (uint32_t)sp->ubo_max_sz[stage][bind] : 65536u;
                                uint32_t bind_sz = (cb1_sz > max_sz) ? max_sz : cb1_sz;
                                set_stage_ubo_dedup(stage, (uint32_t)bind, bind_sz, cb1_raw);
                            }
                            continue;
                        }
                    } else if (k >= 3u) {
                        uint32_t ubo_idx = k - 3u;
                        // Shader-switch UBO bitmask diff: skip re-validating shared clean scene/camera/shadow
                        // UBOs already cleanly bound at the exact same GX2 slot with >= required size!
                        if (__builtin_expect(attempt == 0 && can_diff_prev &&
                                             (bind & SHADER_PAK_BIND_TEX_FLAG) == 0u &&
                                             bind < 16u && ubo_idx < 32u &&
                                             ((shared_clean_ubo[stage] >> ubo_idx) & 1u) != 0u &&
                                             prev_sp->ubo_to_bind[stage][ubo_idx] == bind &&
                                             s_st.last_ubo[stage][bind].ptr != NULL, 0)) {
                            uint32_t cur_max  = sp->ubo_max_sz[stage][bind]      ? (uint32_t)sp->ubo_max_sz[stage][bind]      : 65536u;
                            uint32_t prev_max = prev_sp->ubo_max_sz[stage][bind] ? (uint32_t)prev_sp->ubo_max_sz[stage][bind] : 65536u;
                            if (cur_max <= prev_max) {
                                if (stage == 0 && ubo_idx < SHADER_PAK_MAX_CBUFS) {
                                    draw_ubo_stage_cache_record(0, (uint32_t)bind, s_st.ubos[0][ubo_idx].address,
                                                                ubo_sc, &ubo_sc_cnt, &ubo_sc_rg);
                                }
                                continue;
                            }
                        }
                        br = (ubo_idx < SHADER_PAK_MAX_CBUFS) ? s_st.ubos[stage][ubo_idx] : (NvnBufRange){ 0, 0 };
                    }

                    if (!br.address || !br.size) {
                        bind_zero_cbuf(stage, bind);
                    } else if (bind & SHADER_PAK_BIND_TEX_FLAG) {
                        bind_buf_as_tex2d(stage, (uint32_t)(bind & 0x7Fu), br, 256u, 16u);
                    } else {
                        uint32_t max_sz = ((uint32_t)bind < 16u) ? (uint32_t)sp->ubo_max_sz[stage][bind] : 0u;
                        if (!draw_ubo_stage_cache_try_bind(stage, (uint32_t)bind, br, max_sz,
                                                           ubo_sc, ubo_sc_cnt, ubo_sc_rg)) {
                            bind_ubo_block(stage, (uint32_t)bind, br, max_sz);
                            if (stage == 0) {
                                draw_ubo_stage_cache_record(0, (uint32_t)bind, br.address,
                                                            ubo_sc, &ubo_sc_cnt, &ubo_sc_rg);
                            }
                        }
                    }
                }
            }
            ubo_batch_end();

            // 2. Bind packed VS GMem buffer if shader accesses SSBO/GMem (32-entry cross-submit cache)
            if (pak->vs_gmem_bind != SHADER_PAK_BIND_NONE) {
                bind_vs_gmem_buffer(pak, gmem_total, vs_ssbo_off, vs_ssbo_sz, gmem_hash_cached, cached_gh);
            }

            if (__builtin_expect((s_ring_cache_gen != gen_start || s_tex2d_pool_gen != t2d_start) &&
                                 attempt < 3, 0)) {
                // Keep have_resolved intact: s_resolved_tex holds regular tex_pool textures independent
                // of UBO/GMem tex2d pools; re-applying them avoids mid-pass bind_texture_handle().
                gen_start = s_ring_cache_gen;
                t2d_start = s_tex2d_pool_gen;
                continue;
            }
            break;
        }

        // 3. Bind VS and FS sampled textures BEFORE RScale so DRS-scaled RTs feed rscale[tslot + 1]!
        uint8_t vs_rb = shader_pak_vs_rscale_bind(pak);
        bool vs_has_rscale = (vs_rb < 16u);
        if (have_resolved) {
            for (int stage = 0; stage < 2; stage++) {
                uint8_t n = resolved_cnt[stage];
                for (uint8_t i = 0; i < n; i++) {
                    apply_resolved_tex(stage, &resolved[stage][i], vs_has_rscale);
                }
            }
        } else {
            for (int stage = 0; stage < 2; stage++) {
                uint32_t tcnt = sp->tex_cnt[stage];
                const uint8_t *slots = sp->tex_slot[stage];
                const uint8_t *units = sp->tex_unit[stage];
                for (uint32_t i = 0; i < tcnt; i++) {
                    uint8_t sl = slots[i];
                    uint64_t h = (sl < 32u) ? s_st.tex_handles[stage][sl] : 0ull;
                    bind_texture_handle(stage, (uint32_t)units[i], h, (sl < 32u) ? sl : 0xFFu, vs_has_rscale);
                }
            }
        }
        if (__builtin_expect(g_gx2_drs_rt_live_count != 0u &&
                             (!s_drs_halfres_unsafe || g_gx2.drs_enabled), 0)) {
            if (pak->fs_rscale_bind == SHADER_PAK_BIND_NONE) {
                check_fs_no_rscale_drs_cold(sp);
            }
            // Disable DRS if any VS without an RScale UBO samples a DRS-scaled RT
            // (covers already-bound VS texture slots kept across shader switches; exempt textureSize-only VS).
            if (!vs_has_rscale && sp->vs_hash != DRS_EXEMPT_TEXSIZE_VS_HASH) {
                check_vs_no_rscale_drs_cold(sp);
            }
        }

        // 4. Bind RScale UBO for VS (stage 0) and FS (stage 1)
        if (vs_has_rscale) {
            bool had_vs_drs = false;
            float *vs_rsubo = get_rscale_ubo_for_prog(sp, 0, 1.0f, 1.0f, &had_vs_drs);
            if (vs_rsubo) {
                set_stage_ubo_dedup(0, (uint32_t)vs_rb, 1280u, vs_rsubo);
                s_st.last_vs_rscale_had_drs = had_vs_drs;
            }
        } else {
            s_st.last_vs_rscale_had_drs = false;
        }
        if (pak->fs_rscale_bind != SHADER_PAK_BIND_NONE) {
            bool had_tex_drs = false;
            float *rsubo = get_rscale_ubo_for_prog(sp, 1, s_st.cur_rscale_x, s_st.cur_rscale_y, &had_tex_drs);
            if (rsubo) {
                set_stage_ubo_dedup(1, (uint32_t)pak->fs_rscale_bind, 1280u, rsubo);
                s_st.last_rscale_had_drs = had_tex_drs;
            }
        }
        if (s_ring_cache_gen == gen_start && s_tex2d_pool_gen == t2d_start) {
            s_st.last_bound_sp       = sp;
            s_st.last_bind_ring_gen  = gen_start;
            s_st.last_bind_tex2d_gen = t2d_start;
            s_st.last_rscale_x       = s_st.cur_rscale_x;
            s_st.last_rscale_y       = s_st.cur_rscale_y;
            s_st.dirty_ubo_mask[0]   = 0u;
            s_st.dirty_ubo_mask[1]   = 0u;
            s_st.dirty_tex_mask[0]   = 0u;
            s_st.dirty_tex_mask[1]   = 0u;
        } else {
            dirty_all_res_masks();
        }
        return;
    }

    // Fallback bring-up path (no WSPK reflection metadata)
    for (int stage = 0; stage < 2; stage++) {
        for (uint32_t slot = 0; slot < 8u; slot++) {
            bind_ubo_block(stage, slot, s_st.ubos[stage][slot], 0u);
        }
        if (have_resolved) {
            uint8_t n = resolved_cnt[stage];
            for (uint8_t i = 0; i < n; i++) {
                apply_resolved_tex(stage, &resolved[stage][i], false);
            }
        } else {
            for (uint32_t unit = 0; unit < 4u; unit++) {
                bind_texture_handle(stage, unit, s_st.tex_handles[stage][unit], (uint8_t)unit, false);
            }
        }
    }
}

// Ultra-compact (< 2 KiB L1i) 90%+ same_sp fast path; cold shader switches tail-call bind_stage_ubos_full().
static __attribute__((noinline)) void bind_stage_ubos_and_textures(Gx2ShaderProg *sp,
                                                                   const ResolvedTex resolved[2][16],
                                                                   const uint8_t resolved_cnt[2]) {
    uint32_t gen_start = s_ring_cache_gen;
    uint32_t t2d_start = s_tex2d_pool_gen;
    bool have_resolved = (resolved != NULL);
    if (__builtin_expect(sp == s_st.last_bound_sp &&
                         s_st.last_bind_ring_gen == gen_start &&
                         s_st.last_bind_tex2d_gen == t2d_start &&
                         sp->has_pak_meta && !sp->is_fallback, 1)) {
        const ShaderPakEntry *pak = &sp->pak;
#if GX2_PROF
        s_prof.same_sp_hits++;
#endif
        uint32_t dm_u0 = s_st.dirty_ubo_mask[0];
        uint32_t dm_u1 = s_st.dirty_ubo_mask[1];
        if ((dm_u0 | dm_u1) != 0u) {
            uint32_t u0 = dm_u0 & sp->used_ubo_mask[0];
            uint32_t u1 = dm_u1 & sp->used_ubo_mask[1];
            if ((u0 | u1) != 0u) {
                uint32_t umasks[2] = { u0, u1 };
                DrawUboStageCache ubo_sc[DRAW_UBO_STAGE_CACHE_CAP];
                uint32_t ubo_sc_cnt = 0u;
                uint32_t ubo_sc_rg  = gen_start;
                ubo_batch_begin();
                for (int stage = 0; stage < 2; stage++) {
                    uint32_t m = umasks[stage];
                    while (m) {
                        uint32_t ubo_idx = (uint32_t)__builtin_ctz(m);
                        m &= m - 1u;
                        uint8_t bind = sp->ubo_to_bind[stage][ubo_idx];
                        NvnBufRange br = s_st.ubos[stage][ubo_idx];
                        if (__builtin_expect((bind & SHADER_PAK_BIND_TEX_FLAG) == 0u &&
                                             br.address != 0ull && br.size != 0ull, 1)) {
                            uint32_t max_sz = ((uint32_t)bind < 16u) ? (uint32_t)sp->ubo_max_sz[stage][bind] : 0u;
                            if (!draw_ubo_stage_cache_try_bind(stage, (uint32_t)bind, br, max_sz,
                                                               ubo_sc, ubo_sc_cnt, ubo_sc_rg)) {
                                bind_ubo_block_fast(stage, (uint32_t)bind, br, max_sz);
                                if (stage == 0 && u1 != 0u) {
                                    draw_ubo_stage_cache_record(0, (uint32_t)bind, br.address,
                                                                ubo_sc, &ubo_sc_cnt, &ubo_sc_rg);
                                }
                            }
                        } else if (!br.address || !br.size) {
                            bind_zero_cbuf(stage, bind);
                        } else {
                            bind_buf_as_tex2d(stage, (uint32_t)(bind & 0x7Fu), br, 256u, 16u);
                        }
                    }
                }
                ubo_batch_end();
            }
        }
        bool vs_tex_changed = ((s_st.dirty_tex_mask[0] & sp->used_tex_mask[0]) != 0u);
        bool fs_tex_changed = ((s_st.dirty_tex_mask[1] & sp->used_tex_mask[1]) != 0u);
        uint8_t vs_rb = shader_pak_vs_rscale_bind(pak);
        bool vs_has_rscale = (vs_rb < 16u);
        if (__builtin_expect(s_ring_cache_gen == gen_start && s_tex2d_pool_gen == t2d_start, 1)) {
            if (__builtin_expect(have_resolved, 1)) {
                if (__builtin_expect((resolved_cnt[0] | resolved_cnt[1]) != 0u, 0)) {
                    for (int stage = 0; stage < 2; stage++) {
                        uint8_t n = resolved_cnt[stage];
                        for (uint8_t i = 0; i < n; i++) {
                            apply_resolved_tex_commit(stage, &resolved[stage][i], vs_has_rscale);
                        }
                    }
                }
            } else if (vs_tex_changed || fs_tex_changed) {
                for (int stage = 0; stage < 2; stage++) {
                    uint32_t dmask = s_st.dirty_tex_mask[stage] & sp->used_tex_mask[stage];
                    if (!dmask) continue;
                    if (__builtin_expect(sp->tex_slot_unique[stage], 1)) {
                        const uint8_t *s2u = sp->tex_slot_to_unit[stage];
                        while (dmask) {
                            uint32_t sl = (uint32_t)__builtin_ctz(dmask);
                            dmask &= dmask - 1u;
                            uint8_t unit = s2u[sl];
                            if (unit < 16u) {
                                bind_texture_handle(stage, (uint32_t)unit, s_st.tex_handles[stage][sl],
                                                    (uint8_t)sl, vs_has_rscale);
                            }
                        }
                    } else {
                        uint32_t tcnt = sp->tex_cnt[stage];
                        const uint8_t *slots = sp->tex_slot[stage];
                        const uint8_t *units = sp->tex_unit[stage];
                        for (uint32_t i = 0; i < tcnt; i++) {
                            uint8_t sl = slots[i];
                            if (sl < 32u && !((dmask >> sl) & 1u)) continue;
                            uint64_t h = (sl < 32u) ? s_st.tex_handles[stage][sl] : 0ull;
                            bind_texture_handle(stage, (uint32_t)units[i], h,
                                                (sl < 32u) ? sl : 0xFFu, vs_has_rscale);
                        }
                    }
                }
            }
            // Bind VS RScale AFTER textures so any newly bound DRS-scaled RT updates rscale[tslot + 1]
            if (__builtin_expect(vs_has_rscale &&
                                 (((g_gx2_drs_rt_live_count != 0u || s_st.last_vs_rscale_had_drs) && vs_tex_changed) ||
                                  (s_st.last_vs_rscale_had_drs && g_gx2_drs_rt_live_count == 0u)), 0)) {
                bool had_vs_drs = false;
                float *vs_rsubo = get_rscale_ubo_for_prog(sp, 0, 1.0f, 1.0f, &had_vs_drs);
                if (vs_rsubo) {
                    set_stage_ubo_dedup(0, (uint32_t)vs_rb, 1280u, vs_rsubo);
                    s_st.last_vs_rscale_had_drs = had_vs_drs;
                }
            } else if (__builtin_expect(!vs_has_rscale && vs_tex_changed &&
                                        g_gx2_drs_rt_live_count != 0u &&
                                        sp->vs_hash != DRS_EXEMPT_TEXSIZE_VS_HASH &&
                                        (!s_drs_halfres_unsafe || g_gx2.drs_enabled), 0)) {
                check_vs_no_rscale_drs_cold(sp);
            }
            // Bind FS RScale AFTER textures so any newly bound DRS-scaled RT updates rscale[tslot + 1]
            // (also refresh when last_rscale_had_drs is true so identity (1,1) is restored if
            // g_gx2_drs_rt_live_count just dropped to 0 or FS switched to a non-DRS UI texture!).
            if (__builtin_expect(pak->fs_rscale_bind != SHADER_PAK_BIND_NONE &&
                                 (((g_gx2_drs_rt_live_count != 0u || s_st.last_rscale_had_drs) && fs_tex_changed) ||
                                  (s_st.last_rscale_had_drs && g_gx2_drs_rt_live_count == 0u) ||
                                  s_st.cur_rscale_x != s_st.last_rscale_x ||
                                  s_st.cur_rscale_y != s_st.last_rscale_y), 0)) {
                bool had_tex_drs = false;
                float *rsubo = get_rscale_ubo_for_prog(sp, 1, s_st.cur_rscale_x, s_st.cur_rscale_y, &had_tex_drs);
                if (rsubo) {
                    set_stage_ubo_dedup(1, (uint32_t)pak->fs_rscale_bind, 1280u, rsubo);
                    s_st.last_rscale_had_drs = had_tex_drs;
                }
                s_st.last_rscale_x = s_st.cur_rscale_x;
                s_st.last_rscale_y = s_st.cur_rscale_y;
            } else if (__builtin_expect(pak->fs_rscale_bind == SHADER_PAK_BIND_NONE && fs_tex_changed &&
                                        g_gx2_drs_rt_live_count != 0u &&
                                        (!s_drs_halfres_unsafe || g_gx2.drs_enabled), 0)) {
                check_fs_no_rscale_drs_cold(sp);
            }
            s_st.dirty_ubo_mask[0] = 0u;
            s_st.dirty_ubo_mask[1] = 0u;
            s_st.dirty_tex_mask[0] = 0u;
            s_st.dirty_tex_mask[1] = 0u;
            return;
        }
        // Ring or tex2d pool wrapped mid-update: fall through to full bind on the fresh half!
        // Keep have_resolved intact: s_resolved_tex holds regular tex_pool textures independent of tex2d/UBO pools.
        gen_start = s_ring_cache_gen;
        t2d_start = s_tex2d_pool_gen;
    }
    bind_stage_ubos_full(sp, resolved, resolved_cnt, have_resolved, gen_start, t2d_start);
}

// ================================================================== Selective BE-Swapped VBO & U32 IBO LRU caches
// The frame extends the 32-bit replay submit generation across its wrap.
// Coherent guest writes need validation once per submit, including mid-frame submits.
static inline uint64_t swapped_buffer_submit_stamp(void) {
    return (g_gx2.frame_count << 32) | (uint64_t)s_coh_sub_gen;
}

static void vbo_swap_fields(uint8_t *dst, const uint8_t *src, uint64_t vb_size, uint32_t alloc_sz,
                            const StreamSwapInfo *si, uint32_t stride, uint32_t nverts) {
    uint32_t nf = si->num_fields;
    // Fast path for ACNH's dedicated non-interleaved BFRES streams (_n0: 4B 8_IN_32, _u0: 4B 8_IN_16)
    if (nf == 1u && si->fields[0].off == 0u && stride == si->fields[0].nbytes && stride > 0u) {
        if (si->fields[0].swap == (uint8_t)GX2_ENDIAN_SWAP_8_IN_32 && (stride & 3u) == 0u) {
            uint32_t nwords = (uint32_t)(vb_size >> 2);
            uint32_t *dw = (uint32_t *)dst;
            const uint32_t *sw = (const uint32_t *)src;
            for (uint32_t i = 0; i < nwords; i++) dw[i] = __builtin_bswap32(sw[i]);
            uint64_t done = (uint64_t)nwords << 2;
            if (done < vb_size) memcpy(dst + done, src + done, (size_t)(vb_size - done));
            if ((uint64_t)alloc_sz > vb_size) memset(dst + vb_size, 0, (size_t)((uint64_t)alloc_sz - vb_size));
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, dst, alloc_sz);
            return;
        }
        if (si->fields[0].swap == (uint8_t)GX2_ENDIAN_SWAP_8_IN_16 && (stride & 1u) == 0u) {
            uint32_t nhalves = (uint32_t)(vb_size >> 1);
            uint16_t *dh = (uint16_t *)dst;
            const uint16_t *sh = (const uint16_t *)src;
            for (uint32_t i = 0; i < nhalves; i++) dh[i] = __builtin_bswap16(sh[i]);
            uint64_t done = (uint64_t)nhalves << 1;
            if (done < vb_size) memcpy(dst + done, src + done, (size_t)(vb_size - done));
            if ((uint64_t)alloc_sz > vb_size) memset(dst + vb_size, 0, (size_t)((uint64_t)alloc_sz - vb_size));
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, dst, alloc_sz);
            return;
        }
    }

    memcpy(dst, src, (size_t)vb_size);
    if ((uint64_t)alloc_sz > vb_size) {
        memset(dst + vb_size, 0, (size_t)((uint64_t)alloc_sz - vb_size));
    }
    for (uint32_t v = 0; v < nverts; v++) {
        uint64_t base = stride ? ((uint64_t)v * (uint64_t)stride) : 0ull;
        for (uint32_t fi = 0; fi < nf; fi++) {
            uint64_t v_off  = base + (uint64_t)si->fields[fi].off;
            uint32_t nbytes = si->fields[fi].nbytes;
            if (v_off + (uint64_t)nbytes > vb_size) continue;
            uint8_t *p = dst + v_off;
            if (si->fields[fi].swap == (uint8_t)GX2_ENDIAN_SWAP_8_IN_16) {
                for (uint32_t b = 0; b + 2u <= nbytes; b += 2u) {
                    uint16_t val;
                    memcpy(&val, p + b, 2);
                    val = __builtin_bswap16(val);
                    memcpy(p + b, &val, 2);
                }
            } else {
                for (uint32_t b = 0; b + 4u <= nbytes; b += 4u) {
                    uint32_t val;
                    memcpy(&val, p + b, 4);
                    val = __builtin_bswap32(val);
                    memcpy(p + b, &val, 4);
                }
            }
        }
    }
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, dst, alloc_sz);
}

static inline uint32_t vbo_cache_bucket(uint64_t addr, uint64_t size, uint32_t stride, uint64_t swap_sig) {
    uint32_t k = (uint32_t)addr ^ (uint32_t)(addr >> 32) ^
                 (uint32_t)size ^ (stride << 16) ^
                 (uint32_t)swap_sig ^ (uint32_t)(swap_sig >> 32);
    return ((k * 0x9e3779b1u) >> 20) & (VBO_CACHE_HT_BUCKETS - 1u);
}

static inline uint64_t stream_swap_sig_mix(uint64_t base_sig, uint32_t stride) {
    uint64_t sig = base_sig ^ ((uint64_t)(stride * 0x9e3779b1u) << 32) ^ (uint64_t)stride;
    return sig ? sig : 1ull;
}

static void vbo_cache_evict_slot(int idx) {
    SwappedVboEntry *e = &s_vbo_cache[idx];
    if (!e->used) return;
    int16_t *pp = &s_vbo_ht[e->bucket];
    while (*pp >= 0) {
        if (*pp == (int16_t)idx) {
            *pp = e->next;
            break;
        }
        pp = &s_vbo_cache[*pp].next;
    }
    vbo_cache_lru_unlink(idx);
    bool in_l1 = vbo_l1_evict_entry(e);
    if (raw_le_vbo_l1_evict_entry(e, idx)) in_l1 = true;
    if (e->buf) {
        bool was_bound = false;
        for (int s = 0; s < 16; s++) {
            if (s_st.last_vbo[s].ptr == e->buf) {
                s_st.last_vbo[s].ptr = NULL;
                s_st.dirty_vbo_mask |= (1u << s);
                was_bound = true;
            }
        }
        uint64_t cur_frame = g_gx2.frame_count;
        uint64_t idle      = (cur_frame >= e->last_used_frame) ? (cur_frame - e->last_used_frame) : 0ull;
        if (g_gx2.initialized && !in_l1 && !was_bound && idle >= 4ull) {
            vbo_cache_free_buf(e->buf, e->in_fg, e->fg_epoch);
        } else {
            OSTime ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
            replay_defer_free_buf(e->buf, e->in_fg, e->fg_epoch, ts);
        }
    }
    vbo_cache_bytes_sub(e->in_fg, e->alloc_sz);
    if (s_vbo_used_count > 0u) s_vbo_used_count--;
    e->used     = false;
    e->in_fg    = false;
    e->fg_epoch = 0u;
    e->buf      = NULL;
    vbo_cache_free_slot_push(idx);
}

static int vbo_cache_find_lru(void) {
    return (int)s_vbo_lru_tail;
}

static void vbo_cache_evict_to_cap(uint32_t cap_bytes, uint32_t alloc_sz) {
    uint32_t evicted = 0u;
    while (s_vbo_mem2_bytes + alloc_sz > cap_bytes) {
        int lru = vbo_cache_find_lru_pool(false);
        if (lru < 0) break;
        s_vbo_evicts++;
        vbo_cache_evict_slot(lru);
        evicted++;
    }
    // Low-water mark (95% of cap): once eviction fires, opportunistically reclaim up to 32
    // cold GPU-retired (idle >= 4f) MEM2 entries at the LRU tail without wiping >500 KiB of active
    // staggered/outdoor VBOs on a small overflow (never touching idle < 4f or FG entries).
    if (evicted > 0u) {
        uint32_t low_water = (uint32_t)(((uint64_t)cap_bytes * 19ull) / 20ull);
        uint64_t cur_frame = g_gx2.frame_count;
        for (uint32_t batch = 0u; batch < 32u && s_vbo_mem2_bytes + alloc_sz > low_water; batch++) {
            int lru = vbo_cache_find_lru_pool(false);
            if (lru < 0) break;
            const SwappedVboEntry *e = &s_vbo_cache[lru];
            if (!e->used) break;
            uint64_t idle = (cur_frame >= e->last_used_frame) ? (cur_frame - e->last_used_frame) : 0ull;
            if (idle < 4ull) break;
            s_vbo_evicts++;
            vbo_cache_evict_slot(lru);
            evicted++;
        }
#ifdef __WIIU__
        wiiu_twin_note_vbo_evict(evicted);
#endif
    }
}

static inline __attribute__((unused)) void *vbo_cache_alloc_mem2(
    size_t sz, size_t align, bool allow_last_resort) {
    // Wave W.5.5 (reverts W4.3b < 64 KiB general-MEM2 drain): pack ALL VBO/IBO cache
    // allocations into coalescing movie_slab TAIL first when not draining, preserving
    // >= 4 MiB sacred general newlib MEM2 headroom for malloc/shaders/Passport uploads.
    void *p = NULL;
#ifdef __WIIU__
    bool draining = wiiu_mem2_movie_is_draining();
    if (!draining) {
        p = wiiu_mem2_movie_alloc_strict(sz, align);
    }
    if (!p) {
        if (allow_last_resort) {
            p = wiiu_mem2_alloc(sz, align);
        } else {
            size_t total_free = wiiu_mem2_free_bytes_uncached();
            size_t movie_free = draining ? 0u : wiiu_mem2_movie_free_bytes();
            size_t gen_free   = (total_free > movie_free) ? (total_free - movie_free) : 0u;
            if (gen_free >= (4u << 20) + sz) {
                p = wiiu_mem2_alloc(sz, align);
            }
        }
    }
#else
    (void)allow_last_resort;
    p = wiiu_mem2_alloc(sz, align);
#endif
    return p;
}

static __attribute__((noinline)) const void *resolve_swapped_vbo(NvnBufRange vb, const StreamSwapInfo *si,
                                                                 uint32_t stride, uint64_t swap_sig, uint32_t *out_size) {
    // Fast path: probe 4096-bucket hash table BEFORE external gx2_guest_dirty_gen_at() (lwsync)
    // and expensive PPC32 (vb32 + stride - 1) / stride division!
    uint32_t b = 0u;
    int16_t found_slot = -1;
    if (__builtin_expect(vb.size <= VBO_CACHE_MAX_SINGLE, 1)) {
        b = vbo_cache_bucket(vb.address, vb.size, stride, swap_sig);
        int16_t cur = s_vbo_ht[b];
        while (cur >= 0) {
            SwappedVboEntry *e = &s_vbo_cache[cur];
            if (e->used &&
                e->addr == vb.address &&
                e->size == vb.size &&
                e->stride == stride &&
                e->swap_sig == swap_sig) {
                found_slot = cur;
#ifdef GX2_DIRTY_PAGES
                // Single-page relaxed dirty_gen fast path (0 external calls, 0 lwsync):
                // Both gx2_guest_mark_dirty() and gx2_guest_pool_changed() advance g_gx2_page_dirty_gen[p0],
                // so neither page contents (non-coherent) nor coherency can change without bumping it.
                if (__builtin_expect(e->buf != NULL && e->max_end >= si->max_end &&
                                     (!e->is_coh || e->checked_submit == swapped_buffer_submit_stamp()) &&
                                     vb.size > 0ull && vb.address >= GUEST_LO && vb.address < GUEST_HI &&
                                     vb.size <= (GUEST_HI - vb.address), 1)) {
                    uint32_t p0 = (uint32_t)((vb.address - GUEST_LO) >> 16);
                    uint32_t p1 = (uint32_t)(((vb.address + vb.size - 1ull) - GUEST_LO) >> 16);
                    if (__builtin_expect(p0 == p1 && p0 < GX2_DIRTY_PAGES, 1)) {
                        uint32_t pg_gen = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
                        if (__builtin_expect(pg_gen != 0u && e->dirty_gen == pg_gen, 1)) {
                            s_last_swapped_vbo_dgen = pg_gen;
                            s_last_swapped_vbo_coh  = e->is_coh;
#ifdef __WIIU__
                            {
                                uint64_t cur_frame = g_gx2.frame_count;
                                if (__builtin_expect(!s_st.dgen_epoch_settled || e->last_used_frame != cur_frame, 0)) {
                                    e->lru_tick        = ++s_vbo_lru_clock;
                                    e->last_used_frame = cur_frame;
                                    vbo_cache_lru_move_head(cur);
                                }
                            }
#else
                            e->lru_tick        = ++s_vbo_lru_clock;
                            e->last_used_frame = g_gx2.frame_count;
                            vbo_cache_lru_move_head(cur);
#endif
                            if (!e->is_coh) {
                                vbo_l1_record(vb.address, vb.size, stride, swap_sig, e->buf, e->alloc_sz, e->max_end, pg_gen);
                            }
                            s_vbo_hits++;
                            *out_size = e->alloc_sz;
                            return e->buf;
                        }
                    } else if (!e->is_coh && p1 < GX2_DIRTY_PAGES && (p1 - p0) < 16u) {
                        uint32_t max_g = 0u;
                        bool all_nz = true;
                        for (uint32_t p = p0; p <= p1; p++) {
                            uint32_t pg = __atomic_load_n(&g_gx2_page_dirty_gen[p], __ATOMIC_RELAXED);
                            if (__builtin_expect(pg == 0u, 0)) { all_nz = false; break; }
                            if (pg > max_g) max_g = pg;
                        }
                        if (__builtin_expect(all_nz && max_g == e->dirty_gen, 1)) {
                            s_last_swapped_vbo_dgen = max_g;
                            s_last_swapped_vbo_coh  = false;
#ifdef __WIIU__
                            {
                                uint64_t cur_frame = g_gx2.frame_count;
                                if (__builtin_expect(!s_st.dgen_epoch_settled || e->last_used_frame != cur_frame, 0)) {
                                    e->lru_tick        = ++s_vbo_lru_clock;
                                    e->last_used_frame = cur_frame;
                                    vbo_cache_lru_move_head(cur);
                                }
                            }
#else
                            e->lru_tick        = ++s_vbo_lru_clock;
                            e->last_used_frame = g_gx2.frame_count;
                            vbo_cache_lru_move_head(cur);
#endif
                            vbo_l1_record(vb.address, vb.size, stride, swap_sig, e->buf, e->alloc_sz, e->max_end, max_g);
                            s_vbo_hits++;
                            *out_size = e->alloc_sz;
                            return e->buf;
                        }
                    }
                }
#endif
                break;
            }
            cur = e->next;
        }
    }

    bool coh = false;
    uint32_t dgen = gx2_guest_dirty_gen_at(vb.address, vb.size, &coh);
    s_last_swapped_vbo_dgen = dgen;
    s_last_swapped_vbo_coh  = coh;
    const uint8_t *src = (const uint8_t *)g_cptr(vb.address);

    if (found_slot >= 0) {
        SwappedVboEntry *e = &s_vbo_cache[found_slot];
        bool valid = (e->max_end >= si->max_end && e->buf != NULL && e->is_coh == coh);
        if (valid) {
            if (e->dirty_gen != dgen) {
                valid = false;
            } else if (coh && e->checked_submit != swapped_buffer_submit_stamp()) {
                uint64_t ch = ubo_quick_hash(src, vb.size);
                valid = (ch == e->coh_hash);
                if (valid) e->checked_submit = swapped_buffer_submit_stamp();
            }
        }
        if (valid) {
#ifdef __WIIU__
            {
                uint64_t cur_frame = g_gx2.frame_count;
                if (__builtin_expect(!s_st.dgen_epoch_settled || e->last_used_frame != cur_frame, 0)) {
                    e->lru_tick        = ++s_vbo_lru_clock;
                    e->last_used_frame = cur_frame;
                    vbo_cache_lru_move_head(found_slot);
                }
            }
#else
            e->lru_tick        = ++s_vbo_lru_clock;
            e->last_used_frame = g_gx2.frame_count;
            vbo_cache_lru_move_head(found_slot);
#endif
            if (!e->is_coh) {
                vbo_l1_record(vb.address, vb.size, stride, swap_sig, e->buf, e->alloc_sz, e->max_end, dgen);
            }
            s_vbo_hits++;
            *out_size = e->alloc_sz;
            return e->buf;
        }
        s_vbo_evicts++;
        vbo_cache_evict_slot(found_slot);
    }

    // Cache miss: now compute nverts & padded alloc_sz
    uint32_t vb32   = (vb.size > 0x7FFFFFFFull) ? 0x7FFFFFFFu : (uint32_t)vb.size;
    uint32_t nverts = stride ? ((vb32 + stride - 1u) / stride) : 1u;
    if (nverts == 0u) nverts = 1u;
    uint64_t last_end = stride
        ? ((uint64_t)(nverts - 1u) * (uint64_t)stride + (uint64_t)si->max_end)
        : (uint64_t)si->max_end;
    uint64_t needed = (vb.size > last_end) ? vb.size : last_end;
    uint32_t alloc_sz = (uint32_t)((needed + 63ull) & ~63ull);
    if (alloc_sz < 64u) alloc_sz = 64u;
    *out_size = alloc_sz;

    // Static AND coherent VBOs <= 4 MiB: O(1) FG-first / MEM2-fallback LRU cache
    if (alloc_sz <= VBO_CACHE_MAX_SINGLE) {
        if (vb.size > VBO_CACHE_MAX_SINGLE) {
            b = vbo_cache_bucket(vb.address, vb.size, stride, swap_sig);
        }
        s_vbo_misses++;

        bool     in_fg    = false;
        uint32_t fg_epoch = 0u;
        uint8_t *buf      = (uint8_t *)vbo_cache_try_alloc_fg(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT, false, &fg_epoch);
        if (buf) {
            in_fg = true;
            if (s_vbo_used_count >= VBO_CACHE_CAP) {
                int lru = vbo_cache_find_lru();
                if (lru >= 0) { s_vbo_evicts++; vbo_cache_evict_slot(lru); }
            }
        } else {
            vbo_cache_evict_to_cap(VBO_CACHE_MAX_BYTES, alloc_sz);
            if (s_vbo_used_count >= VBO_CACHE_CAP) {
                int lru = vbo_cache_find_lru();
                if (lru >= 0) { s_vbo_evicts++; vbo_cache_evict_slot(lru); }
            }
            if (s_vbo_used_count < VBO_CACHE_CAP) {
                buf = (uint8_t *)vbo_cache_alloc_mem2(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT, false);
                while (!buf) {
                    int lru = vbo_cache_find_lru_pool(false);
                    if (lru < 0) break;
                    if (g_gx2.initialized) {
                        uint64_t cf   = g_gx2.frame_count;
                        uint64_t idle = (cf >= s_vbo_cache[lru].last_used_frame)
                                      ? (cf - s_vbo_cache[lru].last_used_frame) : 0ull;
                        if (idle < 4ull) break;
                    }
                    s_vbo_evicts++;
                    vbo_cache_evict_slot(lru);
                    buf = (uint8_t *)vbo_cache_alloc_mem2(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT, false);
                }
            }
        }
        if (buf) {
            int slot = vbo_cache_alloc_slot();
            if (__builtin_expect(slot < 0, 0)) {
                vbo_cache_free_buf(buf, in_fg, fg_epoch);
            } else {
                vbo_swap_fields(buf, src, vb.size, alloc_sz, si, stride, nverts);
                SwappedVboEntry *e = &s_vbo_cache[slot];
                e->used            = true;
                e->is_coh          = coh;
                e->in_fg           = in_fg;
                e->fg_epoch        = fg_epoch;
                e->addr            = vb.address;
                e->size            = vb.size;
                e->stride          = stride;
                e->swap_sig        = swap_sig;
                e->dirty_gen       = dgen;
                e->coh_hash        = coh ? ubo_quick_hash(src, vb.size) : 0ull;
                e->checked_submit  = swapped_buffer_submit_stamp();
                e->last_used_frame = g_gx2.frame_count;
                e->max_end         = si->max_end;
                e->alloc_sz        = alloc_sz;
                e->lru_tick        = ++s_vbo_lru_clock;
                e->bucket          = (uint16_t)b;
                e->next            = s_vbo_ht[b];
                e->buf             = buf;
                s_vbo_ht[b]        = (int16_t)slot;
                vbo_cache_lru_link_head(slot);
                s_vbo_used_count++;
                vbo_cache_bytes_add(in_fg, alloc_sz);
#ifdef __WIIU__
                attr_occ_mark_range(vb.address, vb.size);
#endif
                if (!coh) {
                    vbo_l1_record(vb.address, vb.size, stride, swap_sig, buf, alloc_sz, si->max_end, dgen);
                }
                return buf;
            }
        }
    }

    // Coherent, > 4 MiB, or cache fallback: stage in ubo_ring (or temp MEM2 + deferred free)
    if (alloc_sz <= s_st.ubo_ring_half_cap) {
#ifdef UBO_RING_ALLOC_FAST_AVAIL
        uint8_t *dst = ubo_ring_alloc_fast(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT);
#else
        uint8_t *dst = ubo_ring_alloc(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT);
#endif
        if (dst) {
            vbo_swap_fields(dst, src, vb.size, alloc_sz, si, stride, nverts);
            return dst;
        }
    }
    uint8_t *tmp = (uint8_t *)vbo_cache_alloc_mem2(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT, true);
    if (tmp) {
        vbo_swap_fields(tmp, src, vb.size, alloc_sz, si, stride, nverts);
        OSTime ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
        gx2_defer_free_mem2(tmp, ts);
        return tmp;
    }

    // Safe VBO miss: NEVER bind a raw unswapped little-endian guest VBO on Espresso
    // (explodes vertices across screen). Record anomaly and return NULL so caller skips draw cleanly.
    *out_size = 0u;
#ifdef GX2_WAIT_TS_BOUNDED_AVAIL
    {
        static uint32_t s_vbo_miss_cnt = 0u;
        s_vbo_miss_cnt++;
        gx2_telem_anom_add(ANOM_GPU_VBO_MISS, 1u);
        if (s_vbo_miss_cnt <= 16u || (s_vbo_miss_cnt & (s_vbo_miss_cnt - 1u)) == 0u) {
            gx2_telem_fdr_record(FDR_GPU_VBO_MISS, FDR_SEV_WARN,
                                 (uint32_t)(vb.address & 0xFFFFFFFFu),
                                 alloc_sz, vb.size);
        }
    }
#else
    (void)gx2_flush_guest_buffer;
#endif
    return NULL;
}

static void ibo_cache_evict_slot(int idx) {
    SwappedIboEntry *e = &s_ibo_cache[idx];
    if (!e->used) return;
    if (e->buf) {
        if (s_st.last_ibo_ptr == e->buf) {
            s_st.last_ibo_ptr  = NULL;
            s_st.last_ibo_addr = 0ull;
        }
        OSTime ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
        replay_defer_free_buf(e->buf, e->in_fg, e->fg_epoch, ts);
    }
    ibo_cache_bytes_sub(e->in_fg, e->alloc_sz);
    e->used     = false;
    e->in_fg    = false;
    e->fg_epoch = 0u;
    e->buf      = NULL;
}

static int ibo_cache_find_lru(void) {
    int best = -1;
    for (int i = 0; i < (int)IBO_CACHE_CAP; i++) {
        if (!s_ibo_cache[i].used) continue;
        if (best < 0 || (int32_t)(s_ibo_cache[i].lru_tick - s_ibo_cache[best].lru_tick) < 0) {
            best = i;
        }
    }
    return best;
}

static __attribute__((noinline)) uint32_t *resolve_swapped_u32_ibo(uint64_t idx_addr, uint32_t count) {
    uint64_t raw_bytes = (uint64_t)count * 4ull;
    uint32_t bytes     = (uint32_t)((raw_bytes + 31ull) & ~31ull);
    bool coh = false;
    uint32_t dgen = gx2_guest_dirty_gen_at(idx_addr, raw_bytes, &coh);
    const uint8_t *src = (const uint8_t *)g_cptr(idx_addr);

    if (bytes <= IBO_CACHE_MAX_BYTES) {
        for (int i = 0; i < (int)IBO_CACHE_CAP; i++) {
            SwappedIboEntry *e = &s_ibo_cache[i];
            if (e->used && e->addr == idx_addr && e->count == count) {
                bool valid = (e->buf != NULL && e->dirty_gen == dgen && e->is_coh == coh);
                if (valid && coh && e->checked_submit != swapped_buffer_submit_stamp()) {
                    uint64_t ch = ubo_quick_hash(src, raw_bytes);
                    valid = (ch == e->coh_hash);
                    if (valid) e->checked_submit = swapped_buffer_submit_stamp();
                }
                if (valid) {
                    e->lru_tick        = ++s_ibo_lru_clock;
                    e->last_used_frame = g_gx2.frame_count;
                    return e->buf;
                }
                ibo_cache_evict_slot(i);
                break;
            }
        }
        bool      in_fg    = false;
        uint32_t  fg_epoch = 0u;
        uint32_t *wbuf     = NULL;
        size_t    fg_cap   = vbo_cache_fg_cap_bytes();
        if (fg_cap >= (size_t)bytes) {
            while (s_ibo_fg_bytes + bytes > IBO_CACHE_MAX_BYTES) {
                int lru = ibo_cache_find_lru_pool(true);
                if (lru < 0) break;
                ibo_cache_evict_slot(lru);
            }
            if (s_ibo_fg_bytes + bytes <= IBO_CACHE_MAX_BYTES) {
                wbuf = (uint32_t *)vbo_cache_try_alloc_fg(bytes, GX2_INDEX_BUFFER_ALIGNMENT, true, &fg_epoch);
            }
        }
        if (wbuf) {
            in_fg = true;
        } else {
            while (s_ibo_mem2_bytes + bytes > IBO_CACHE_MAX_BYTES) {
                int lru = ibo_cache_find_lru_pool(false);
                if (lru < 0) break;
                ibo_cache_evict_slot(lru);
            }
            wbuf = (uint32_t *)vbo_cache_alloc_mem2(bytes, GX2_INDEX_BUFFER_ALIGNMENT, false);
        }
        if (wbuf) {
            int slot = -1;
            for (int i = 0; i < (int)IBO_CACHE_CAP; i++) {
                if (!s_ibo_cache[i].used) { slot = i; break; }
            }
            if (slot < 0) {
                slot = ibo_cache_find_lru();
                if (slot >= 0) ibo_cache_evict_slot(slot);
            }
            if (slot < 0) {
                vbo_cache_free_buf(wbuf, in_fg, fg_epoch);
            } else {
                for (uint32_t i = 0; i < count; i++) {
                    wbuf[i] = le_ld32(src + (size_t)i * 4u);
                }
                if (bytes > (uint32_t)raw_bytes) {
                    memset((uint8_t *)wbuf + raw_bytes, 0, bytes - (uint32_t)raw_bytes);
                }
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, wbuf, bytes);
                SwappedIboEntry *e = &s_ibo_cache[slot];
                e->used            = true;
                e->is_coh          = coh;
                e->in_fg           = in_fg;
                e->fg_epoch        = fg_epoch;
                e->addr            = idx_addr;
                e->count           = count;
                e->dirty_gen       = dgen;
                e->coh_hash        = coh ? ubo_quick_hash(src, raw_bytes) : 0ull;
                e->checked_submit  = swapped_buffer_submit_stamp();
                e->last_used_frame = g_gx2.frame_count;
                e->alloc_sz        = bytes;
                e->lru_tick        = ++s_ibo_lru_clock;
                e->buf             = wbuf;
                ibo_cache_bytes_add(in_fg, bytes);
#ifdef __WIIU__
                attr_occ_mark_range(idx_addr, raw_bytes);
#endif
                return wbuf;
            }
        }
    }

    uint32_t *wbuf = NULL;
    bool temp_mem2 = false;
    if (bytes <= s_st.ubo_ring_half_cap) {
#ifdef UBO_RING_ALLOC_FAST_AVAIL
        wbuf = (uint32_t *)ubo_ring_alloc_fast(bytes, GX2_INDEX_BUFFER_ALIGNMENT);
#else
        wbuf = (uint32_t *)ubo_ring_alloc(bytes, GX2_INDEX_BUFFER_ALIGNMENT);
#endif
    }
    if (!wbuf) {
        wbuf = (uint32_t *)vbo_cache_alloc_mem2(bytes, GX2_INDEX_BUFFER_ALIGNMENT, true);
        temp_mem2 = (wbuf != NULL);
    }
    if (!wbuf) return NULL;
    for (uint32_t i = 0; i < count; i++) {
        wbuf[i] = le_ld32(src + (size_t)i * 4u);
    }
    if (bytes > (uint32_t)raw_bytes) {
        memset((uint8_t *)wbuf + raw_bytes, 0, bytes - (uint32_t)raw_bytes);
    }
    if (temp_mem2) {
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, wbuf, bytes);
        OSTime ts = g_gx2.initialized ? (GX2GetLastSubmittedTimeStamp() + 1) : 0;
        gx2_defer_free_mem2(wbuf, ts);
    } else {
        ubo_ring_mark_dirty((const uint8_t *)wbuf, bytes, GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    }
    return wbuf;
}

// ================================================================== Wave Q1 + W.3: Real-Wii-U Persistent Raw-LE VBO/IBO Cache
// Reuses s_vbo_cache (dynamic <= 5.0 MiB, shrinking cleanly under MEM2/movie pressure) and
// s_ibo_cache (<= 0.5 MiB) on Real Wii U to store unchanged coherent or sub-4B-aligned VBOs/IBOs
// in native LE (ZERO byte-swap, ZERO ubo_ring traffic, validated once per submit with ubo_quick_hash()).
// Rapidly mutating <= 32 KiB (or <= 16 KiB on small rings) buffers are routed to s_raw_le_dyn[] ->
// ubo_ring coh_snap to prevent MEM2 alloc/free churn.
static inline uint32_t raw_le_dyn_max_bytes(void) {
    return (s_st.ubo_ring_half_cap >= (512u << 10)) ? 32768u : 16384u;
}

static inline bool raw_le_dyn_is_banned(uint64_t addr, uint32_t size) {
    uint64_t cf = g_gx2.frame_count;
    for (uint32_t i = 0u; i < RAW_LE_DYN_CAP; i++) {
        if (s_raw_le_dyn[i].addr == addr && s_raw_le_dyn[i].size == size) {
            return cf < s_raw_le_dyn[i].expire_frame;
        }
    }
    return false;
}

static inline void raw_le_dyn_ban(uint64_t addr, uint32_t size) {
    uint64_t exp = g_gx2.frame_count + 300ull;
    for (uint32_t i = 0u; i < RAW_LE_DYN_CAP; i++) {
        if (s_raw_le_dyn[i].addr == addr && s_raw_le_dyn[i].size == size) {
            s_raw_le_dyn[i].expire_frame = exp;
            return;
        }
    }
    uint32_t slot = s_raw_le_dyn_rr++ & (RAW_LE_DYN_CAP - 1u);
    s_raw_le_dyn[slot].addr         = addr;
    s_raw_le_dyn[slot].size         = size;
    s_raw_le_dyn[slot].expire_frame = exp;
}

static inline __attribute__((unused)) const void *try_hit_raw_le_vbo_l1_hw(
    uint64_t guest_addr, uint32_t copy_sz, uint32_t min_alloc_sz,
    uint32_t *out_alloc_sz, uint32_t *out_dgen, bool *out_coh) {
    uint32_t idx = raw_le_vbo_l1_idx(guest_addr, copy_sz);
    RawLeVboL1Entry *e = &s_raw_le_vbo_l1[idx];
    if (__builtin_expect(e->valid != 0u &&
                         e->gen == s_raw_le_vbo_l1_gen &&
                         e->addr == guest_addr &&
                         e->size == copy_sz &&
                         e->alloc_sz >= min_alloc_sz, 1)) {
        uint64_t stamp = swapped_buffer_submit_stamp();
        if (__builtin_expect(!e->is_coh || e->checked_submit == stamp, 1)) {
            uint32_t p0 = (uint32_t)((guest_addr - GUEST_LO) >> 16);
            uint32_t g0 = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
            uint32_t g1 = 0u;
            bool page_ok = (g0 != 0u && g0 == e->dgen0);
            if (__builtin_expect(page_ok && e->valid != 1u, 0)) {
                g1      = __atomic_load_n(&g_gx2_page_dirty_gen[p0 + 1u], __ATOMIC_RELAXED);
                page_ok = (g1 != 0u && g1 == e->dgen1);
            }
            if (__builtin_expect(page_ok, 1)) {
                if (__builtin_expect(!e->is_coh && e->checked_submit != stamp, 0)) {
                    uint64_t cur_frame = g_gx2.frame_count;
                    SwappedVboEntry *ve = &s_vbo_cache[e->slot];
                    if (ve->last_used_frame != cur_frame) {
                        ve->lru_tick        = ++s_vbo_lru_clock;
                        ve->last_used_frame = cur_frame;
                        vbo_cache_lru_move_head((int)e->slot);
                    }
                    e->checked_submit = stamp;
                }
                s_vbo_hits++;
                *out_alloc_sz = e->alloc_sz;
                *out_dgen     = g0 + g1;
                *out_coh      = (e->is_coh != 0u);
                return e->buf;
            }
            e->valid = 0u;
            e->buf   = NULL;
        }
    }
    return NULL;
}

static __attribute__((noinline)) const void *try_hit_raw_le_vbo_hw(
    uint64_t guest_addr, const uint8_t *src, uint32_t copy_sz, uint32_t min_alloc_sz,
    uint32_t *out_alloc_sz, uint32_t *out_dgen, bool *out_coh,
    bool *out_skip_cache, uint64_t *out_hash, bool *out_have_hash) {
    *out_skip_cache = false;
    *out_have_hash  = false;
    uint32_t b = vbo_cache_bucket(guest_addr, (uint64_t)copy_sz, 0u, 0ull);
    int16_t cur = s_vbo_ht[b];
    while (cur >= 0) {
        SwappedVboEntry *e = &s_vbo_cache[cur];
        if (e->used &&
            e->addr == guest_addr &&
            e->size == (uint64_t)copy_sz &&
            e->stride == 0u &&
            e->swap_sig == 0ull) {
            if (__builtin_expect(e->buf == NULL || e->alloc_sz < min_alloc_sz, 0)) {
                s_vbo_evicts++;
                vbo_cache_evict_slot(cur);
                return NULL;
            }
            uint32_t g0 = 0u, g1 = 0u, sum_g = 0u;
            bool page_ok = false;
            if (__builtin_expect(copy_sz > 0u && guest_addr >= GUEST_LO && guest_addr < GUEST_HI &&
                                 (uint64_t)copy_sz <= (GUEST_HI - guest_addr), 1)) {
                uint32_t p0 = (uint32_t)((guest_addr - GUEST_LO) >> 16);
                uint32_t p1 = (uint32_t)(((guest_addr + (uint64_t)copy_sz - 1ull) - GUEST_LO) >> 16);
                if (__builtin_expect(p0 == p1 && p0 < GX2_DIRTY_PAGES, 1)) {
                    g0      = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
                    sum_g   = g0;
                    page_ok = (g0 != 0u && g0 == e->dirty_gen);
                } else if (p1 < GX2_DIRTY_PAGES && p1 == p0 + 1u) {
                    g0      = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
                    g1      = __atomic_load_n(&g_gx2_page_dirty_gen[p1], __ATOMIC_RELAXED);
                    sum_g   = g0 + g1;
                    page_ok = (g0 != 0u && g1 != 0u && e->dirty_gen != 0u && sum_g == e->dirty_gen);
                }
            }
            if (__builtin_expect(page_ok, 1)) {
                uint64_t stamp = swapped_buffer_submit_stamp();
                uint64_t cur_frame = g_gx2.frame_count;
                if (__builtin_expect(!e->is_coh || e->checked_submit == stamp, 1)) {
#ifdef __WIIU__
                    if (__builtin_expect(!s_st.dgen_epoch_settled || e->last_used_frame != cur_frame, 0))
#endif
                    {
                        e->lru_tick        = ++s_vbo_lru_clock;
                        e->last_used_frame = cur_frame;
                        vbo_cache_lru_move_head(cur);
                    }
                    s_vbo_hits++;
                    *out_alloc_sz = e->alloc_sz;
                    *out_dgen     = sum_g;
                    *out_coh      = e->is_coh;
                    raw_le_vbo_l1_record(guest_addr, copy_sz, e->alloc_sz, g0, g1,
                                         stamp, e->buf, cur, e->is_coh);
                    return e->buf;
                }
                // Cross-submit coherent validation: validate ONCE per submit with ubo_quick_hash()!
                uint64_t ch = ubo_quick_hash(src, (uint64_t)copy_sz);
                if (__builtin_expect(ch == e->coh_hash, 1)) {
                    e->checked_submit  = stamp;
#ifdef __WIIU__
                    if (__builtin_expect(!s_st.dgen_epoch_settled || e->last_used_frame != cur_frame, 0))
#endif
                    {
                        e->lru_tick        = ++s_vbo_lru_clock;
                        e->last_used_frame = cur_frame;
                        vbo_cache_lru_move_head(cur);
                    }
                    s_vbo_hits++;
                    *out_alloc_sz = e->alloc_sz;
                    *out_dgen     = sum_g;
                    *out_coh      = true;
                    raw_le_vbo_l1_record(guest_addr, copy_sz, e->alloc_sz, g0, g1,
                                         stamp, e->buf, cur, true);
                    return e->buf;
                }
                uint64_t lf = e->last_used_frame;
                s_vbo_evicts++;
                vbo_cache_evict_slot(cur);
                if (copy_sz <= raw_le_dyn_max_bytes() && g_gx2.frame_count <= lf + 4ull) {
                    raw_le_dyn_ban(guest_addr, copy_sz);
                    *out_skip_cache = true;
                } else {
                    *out_hash      = ch;
                    *out_have_hash = true;
                }
                return NULL;
            }
            // Page dirty_gen advanced (or pool changed): evict stale entry and let caller re-query dgen
            s_vbo_evicts++;
            vbo_cache_evict_slot(cur);
            return NULL;
        }
        cur = e->next;
    }
    return NULL;
}

static __attribute__((noinline)) const void *alloc_raw_le_vbo_hw(
    uint64_t guest_addr, const uint8_t *src, uint32_t copy_sz, uint32_t alloc_sz,
    uint32_t dgen, bool is_coh, uint64_t pre_hash, bool have_hash, uint32_t *out_alloc_sz) {
    uint32_t eff_cap = raw_le_vbo_effective_cap_bytes();
    size_t   fg_cap  = vbo_cache_fg_cap_bytes();
    if (alloc_sz > VBO_CACHE_MAX_SINGLE || (alloc_sz > eff_cap && (size_t)alloc_sz > fg_cap)) return NULL;
    if (is_coh && copy_sz <= raw_le_dyn_max_bytes() && raw_le_dyn_is_banned(guest_addr, copy_sz)) return NULL;

    s_vbo_misses++;

    // FG-first (wiiu_fg_alloc_tail 2-zone packing up to vbo_fg_cap, keeping >= 1 MiB FG free),
    // falling back cleanly to Wave W.5.5 movie_slab-tail / guarded MEM2 via vbo_cache_alloc_mem2().
    bool     in_fg    = false;
    uint32_t fg_epoch = 0u;
    uint8_t *buf      = (uint8_t *)vbo_cache_try_alloc_fg(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT, false, &fg_epoch);
    if (buf) {
        in_fg = true;
        if (s_vbo_used_count >= VBO_CACHE_CAP) {
            int lru = vbo_cache_find_lru();
            if (lru >= 0) { s_vbo_evicts++; vbo_cache_evict_slot(lru); }
        }
    } else if (alloc_sz <= eff_cap) {
        vbo_cache_evict_to_cap(eff_cap, alloc_sz);
        if (s_vbo_used_count >= VBO_CACHE_CAP) {
            int lru = vbo_cache_find_lru();
            if (lru >= 0) { s_vbo_evicts++; vbo_cache_evict_slot(lru); }
        }
        if (s_vbo_used_count < VBO_CACHE_CAP) {
            buf = (uint8_t *)vbo_cache_alloc_mem2(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT, false);
            while (!buf) {
                int lru = vbo_cache_find_lru_pool(false);
                if (lru < 0) break;
                if (g_gx2.initialized) {
                    uint64_t cf   = g_gx2.frame_count;
                    uint64_t idle = (cf >= s_vbo_cache[lru].last_used_frame)
                                  ? (cf - s_vbo_cache[lru].last_used_frame) : 0ull;
                    if (idle < 4ull) break;
                }
                s_vbo_evicts++;
                vbo_cache_evict_slot(lru);
                buf = (uint8_t *)vbo_cache_alloc_mem2(alloc_sz, GX2_VERTEX_BUFFER_ALIGNMENT, false);
            }
        }
    }
    if (!buf) return NULL;
    int slot = vbo_cache_alloc_slot();
    if (__builtin_expect(slot < 0, 0)) {
        vbo_cache_free_buf(buf, in_fg, fg_epoch);
        return NULL;
    }

    // Snapshot per-page dirty_gen BEFORE copying so 2-page VBOs store exact monotonic sum
    // (g0 + g1) in e->dirty_gen and exact (dgen0, dgen1) in s_raw_le_vbo_l1 (zero max-masking
    // stale-VBO bug and zero TOCTOU race against concurrent Core 1 guest writes!).
    uint32_t rec_dgen = dgen;
    uint32_t dgen0 = 0u, dgen1 = 0u;
    if (__builtin_expect(copy_sz > 0u && guest_addr >= GUEST_LO && guest_addr < GUEST_HI &&
                         (uint64_t)copy_sz <= (GUEST_HI - guest_addr), 1)) {
        uint32_t p0 = (uint32_t)((guest_addr - GUEST_LO) >> 16);
        uint32_t p1 = (uint32_t)(((guest_addr + (uint64_t)copy_sz - 1ull) - GUEST_LO) >> 16);
        if (__builtin_expect(p0 == p1 && p0 < GX2_DIRTY_PAGES, 1)) {
            dgen0 = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_ACQUIRE);
            if (dgen0 != 0u) rec_dgen = dgen0;
        } else if (p1 < GX2_DIRTY_PAGES && p1 == p0 + 1u) {
            dgen0 = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_ACQUIRE);
            dgen1 = __atomic_load_n(&g_gx2_page_dirty_gen[p1], __ATOMIC_ACQUIRE);
            rec_dgen = (dgen0 != 0u && dgen1 != 0u) ? (dgen0 + dgen1) : 0u;
        }
    }

    // Raw LE copy (ZERO byte-swap!) + flush to DDR3 + Latte VC invalidate ONCE on cache miss
#ifdef __WIIU__
    ppc_copy_zero_dcbst(buf, src, copy_sz, alloc_sz);
    __asm__ volatile("sync" ::: "memory");
    GX2Invalidate(GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER, buf, alloc_sz);
#else
    memcpy(buf, src, copy_sz);
    if (alloc_sz > copy_sz) memset(buf + copy_sz, 0, alloc_sz - copy_sz);
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, buf, alloc_sz);
#endif

    uint32_t b = vbo_cache_bucket(guest_addr, (uint64_t)copy_sz, 0u, 0ull);
    SwappedVboEntry *e = &s_vbo_cache[slot];
    e->used            = true;
    e->is_coh          = is_coh;
    e->in_fg           = in_fg;
    e->fg_epoch        = fg_epoch;
    e->addr            = guest_addr;
    e->size            = (uint64_t)copy_sz;
    e->stride          = 0u;
    e->swap_sig        = 0ull;
    e->dirty_gen       = rec_dgen;
    e->coh_hash        = is_coh ? (have_hash ? pre_hash : ubo_quick_hash(src, (uint64_t)copy_sz)) : 0ull;
    e->checked_submit  = swapped_buffer_submit_stamp();
    e->last_used_frame = g_gx2.frame_count;
    e->max_end         = alloc_sz;
    e->alloc_sz        = alloc_sz;
    e->lru_tick        = ++s_vbo_lru_clock;
    e->bucket          = (uint16_t)b;
    e->next            = s_vbo_ht[b];
    e->buf             = buf;
    s_vbo_ht[b]        = (int16_t)slot;
    vbo_cache_lru_link_head(slot);
    s_vbo_used_count++;
    vbo_cache_bytes_add(in_fg, alloc_sz);
#ifdef __WIIU__
    attr_occ_mark_range(guest_addr, (uint64_t)copy_sz);
#endif
    raw_le_vbo_l1_record(guest_addr, copy_sz, alloc_sz, dgen0, dgen1,
                         e->checked_submit, buf, slot, is_coh);
    *out_alloc_sz      = alloc_sz;
    return buf;
}

static inline void raw_le_ibo_evict_slot_hw(int idx) {
    if (s_ibo_cache[idx].used && s_ibo_cache[idx].buf && s_st.last_ibo_ptr == s_ibo_cache[idx].buf) {
        s_st.last_ibo_ptr  = NULL;
        s_st.last_ibo_addr = 0ull;
    }
    ibo_cache_evict_slot(idx);
}

static __attribute__((noinline)) const void *resolve_raw_le_ibo_hw(
    uint64_t idx_addr, const uint8_t *src, uint32_t raw_bytes, uint32_t alloc_sz,
    uint32_t dgen, bool is_coh) {
    if (alloc_sz > RAW_LE_IBO_CACHE_MAX_BYTES) return NULL;
    uint32_t raw_tag   = raw_bytes | 0x80000000u;
    uint64_t stamp     = swapped_buffer_submit_stamp();
    bool     have_hash = false;
    uint64_t ch        = 0ull;

    if (s_ibo_cache_bytes != 0u) {
        for (int i = 0; i < (int)IBO_CACHE_CAP; i++) {
            SwappedIboEntry *e = &s_ibo_cache[i];
            if (e->used && e->addr == idx_addr && e->count == raw_tag) {
                bool valid = (e->buf != NULL && e->alloc_sz >= alloc_sz &&
                              e->dirty_gen == dgen && e->is_coh == is_coh);
                if (valid && is_coh && e->checked_submit != stamp) {
                    ch        = ubo_quick_hash(src, (uint64_t)raw_bytes);
                    have_hash = true;
                    valid     = (ch == e->coh_hash);
                    if (valid) e->checked_submit = stamp;
                }
                if (valid) {
                    e->lru_tick        = ++s_ibo_lru_clock;
                    e->last_used_frame = g_gx2.frame_count;
                    return e->buf;
                }
                uint64_t lf = e->last_used_frame;
                raw_le_ibo_evict_slot_hw(i);
                if (have_hash && raw_bytes <= 16384u && g_gx2.frame_count <= lf + 4ull) {
                    raw_le_dyn_ban(idx_addr, raw_bytes);
                    return NULL;
                }
                break;
            }
        }
    }
    if (is_coh && raw_bytes <= 16384u && raw_le_dyn_is_banned(idx_addr, raw_bytes)) return NULL;

    bool     in_fg    = false;
    uint32_t fg_epoch = 0u;
    uint8_t *buf      = NULL;
    size_t   fg_cap   = vbo_cache_fg_cap_bytes();
    if (fg_cap >= (size_t)alloc_sz) {
        while (s_ibo_fg_bytes + alloc_sz > IBO_CACHE_MAX_BYTES) {
            int lru = ibo_cache_find_lru_pool(true);
            if (lru < 0) break;
            raw_le_ibo_evict_slot_hw(lru);
        }
        if (s_ibo_fg_bytes + alloc_sz <= IBO_CACHE_MAX_BYTES) {
            buf = (uint8_t *)vbo_cache_try_alloc_fg(alloc_sz, GX2_INDEX_BUFFER_ALIGNMENT, true, &fg_epoch);
        }
    }
    if (buf) {
        in_fg = true;
    } else {
        while (s_ibo_mem2_bytes + alloc_sz > RAW_LE_IBO_CACHE_MAX_BYTES) {
            int lru = ibo_cache_find_lru_pool(false);
            if (lru < 0) break;
            raw_le_ibo_evict_slot_hw(lru);
        }
        buf = (uint8_t *)vbo_cache_alloc_mem2(alloc_sz, GX2_INDEX_BUFFER_ALIGNMENT, false);
    }
    if (!buf) return NULL;

    int slot = -1;
    for (int i = 0; i < (int)IBO_CACHE_CAP; i++) {
        if (!s_ibo_cache[i].used) { slot = i; break; }
    }
    if (slot < 0) {
        slot = ibo_cache_find_lru();
        if (slot >= 0) raw_le_ibo_evict_slot_hw(slot);
    }
    if (slot < 0) {
        vbo_cache_free_buf(buf, in_fg, fg_epoch);
        return NULL;
    }

#ifdef __WIIU__
    ppc_copy_zero_dcbst(buf, src, raw_bytes, alloc_sz);
    __asm__ volatile("sync" ::: "memory");
    GX2Invalidate(GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER, buf, alloc_sz);
#else
    memcpy(buf, src, raw_bytes);
    if (alloc_sz > raw_bytes) memset(buf + raw_bytes, 0, alloc_sz - raw_bytes);
    GX2Invalidate(GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER, buf, alloc_sz);
#endif

    SwappedIboEntry *e = &s_ibo_cache[slot];
    e->used            = true;
    e->is_coh          = is_coh;
    e->in_fg           = in_fg;
    e->fg_epoch        = fg_epoch;
    e->addr            = idx_addr;
    e->count           = raw_tag;
    e->dirty_gen       = dgen;
    e->coh_hash        = is_coh ? (have_hash ? ch : ubo_quick_hash(src, (uint64_t)raw_bytes)) : 0ull;
    e->checked_submit  = stamp;
    e->last_used_frame = g_gx2.frame_count;
    e->alloc_sz        = alloc_sz;
    e->lru_tick        = ++s_ibo_lru_clock;
    e->buf             = (uint32_t *)buf;
    ibo_cache_bytes_add(in_fg, alloc_sz);
#ifdef __WIIU__
    attr_occ_mark_range(idx_addr, (uint64_t)raw_bytes);
#endif
    return buf;
}

static inline bool guest_attr_is_clean_noncoh_fast(uint64_t ga, uint64_t size, uint32_t *out_dgen) {
    if (__builtin_expect(size > 0ull && ga >= GUEST_LO && ga < GUEST_HI && size <= (GUEST_HI - ga), 1)) {
        uint32_t p0 = (uint32_t)((ga - GUEST_LO) >> 16);
        uint32_t p1 = (uint32_t)(((ga + size - 1ull) - GUEST_LO) >> 16);
        if (__builtin_expect(p0 == p1 && p0 < GX2_DIRTY_PAGES, 1)) {
            // R5: Settled-epoch L1d bitmap fast-hit skips g_gx2_page_dirty_gen[p0] & lwsync completely!
            if (__builtin_expect(s_st.dgen_epoch_settled &&
                                 (s_settled_clean_attr_bmp[p0 >> 5] & (1u << (p0 & 31u))) != 0u, 1)) {
                *out_dgen = g_gx2_noncoh_attr_clean_gen[p0];
                return true;
            }
            uint32_t pg_gen = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
            if (__builtin_expect(pg_gen != 0u && g_gx2_noncoh_attr_clean_gen[p0] == pg_gen, 1)) {
                if (s_st.dgen_epoch_settled) {
                    s_settled_clean_attr_bmp[p0 >> 5] |= (1u << (p0 & 31u));
                    s_settled_clean_attr_any = true;
                    attr_occ_mark_64k(p0);
                }
                *out_dgen = pg_gen;
                return true;
            }
        }
    }
    return false;
}

static inline void flush_guest_attr_cached(uint64_t ga, uint64_t size) {
    if (__builtin_expect(size > 0ull && ga >= GUEST_LO && ga < GUEST_HI && size <= (GUEST_HI - ga), 1)) {
        uint32_t p0 = (uint32_t)((ga - GUEST_LO) >> 16);
        uint32_t p1 = (uint32_t)(((ga + size - 1ull) - GUEST_LO) >> 16);
        if (__builtin_expect(p0 == p1 && p0 < GX2_DIRTY_PAGES, 1)) {
            // R5: Settled-epoch L1d bitmap fast-hit + RELAXED load (submit-entry Acquire orders Espresso!)
            if (__builtin_expect(s_st.dgen_epoch_settled &&
                                 (s_settled_clean_attr_bmp[p0 >> 5] & (1u << (p0 & 31u))) != 0u, 1)) {
                return;
            }
            uint32_t pg_gen = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
            // Zero-hash inline fast path for clean non-coherent pages (0 hashes, 0 external calls!)
            if (__builtin_expect(pg_gen != 0u && g_gx2_noncoh_attr_clean_gen[p0] == pg_gen, 1)) {
                if (s_st.dgen_epoch_settled) {
                    s_settled_clean_attr_bmp[p0 >> 5] |= (1u << (p0 & 31u));
                    s_settled_clean_attr_any = true;
                    attr_occ_mark_64k(p0);
                }
                return;
            }
            uint32_t slot = (p0 ^ (p0 >> 7)) & 127u;
            CleanAttrSlot *ca = &s_st.clean_attr[slot];
            if (__builtin_expect(ca->gen == s_attr_cache_gen && ca->page == p0 &&
                                 pg_gen != 0u && ca->dgen == pg_gen && ca->coh == 2u, 1)) {
                return;
            }
            gx2_flush_guest_buffer(ga, size, GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
            bool coh = false;
            uint32_t dgen = gx2_guest_dirty_gen_at(ga, size, &coh);
            if (coh) {
                ca->page = p0;
                ca->gen  = s_attr_cache_gen;
                ca->dgen = dgen;
                ca->coh  = 2u;
            }
            return;
        }
        if (p1 < GX2_DIRTY_PAGES && (p1 - p0) < 16u) {
            bool all_clean = true;
            for (uint32_t p = p0; p <= p1; p++) {
                uint32_t pg = __atomic_load_n(&g_gx2_page_dirty_gen[p], __ATOMIC_RELAXED);
                if (pg == 0u || g_gx2_noncoh_attr_clean_gen[p] != pg) {
                    all_clean = false;
                    break;
                }
            }
            if (__builtin_expect(all_clean, 1)) {
                return;
            }
        }
    }
    gx2_flush_guest_buffer(ga, size, GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
}

static inline void flush_guest_attr_cached_ex(uint64_t ga, uint64_t size,
                                              uint32_t *out_dgen, bool *out_coh) {
    if (__builtin_expect(size > 0ull && ga >= GUEST_LO && ga < GUEST_HI && size <= (GUEST_HI - ga), 1)) {
        uint32_t p0 = (uint32_t)((ga - GUEST_LO) >> 16);
        uint32_t p1 = (uint32_t)(((ga + size - 1ull) - GUEST_LO) >> 16);
        if (__builtin_expect(p0 == p1 && p0 < GX2_DIRTY_PAGES, 1)) {
            if (__builtin_expect(s_st.dgen_epoch_settled &&
                                 (s_settled_clean_attr_bmp[p0 >> 5] & (1u << (p0 & 31u))) != 0u, 1)) {
                *out_dgen = g_gx2_noncoh_attr_clean_gen[p0];
                *out_coh  = false;
                return;
            }
            uint32_t pg_gen = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
            // Zero-hash inline fast path for clean non-coherent pages (0 hashes, 0 external calls!)
            if (__builtin_expect(pg_gen != 0u && g_gx2_noncoh_attr_clean_gen[p0] == pg_gen, 1)) {
                if (s_st.dgen_epoch_settled) {
                    s_settled_clean_attr_bmp[p0 >> 5] |= (1u << (p0 & 31u));
                    s_settled_clean_attr_any = true;
                    attr_occ_mark_64k(p0);
                }
                *out_dgen = pg_gen;
                *out_coh  = false;
                return;
            }
            uint32_t slot = (p0 ^ (p0 >> 7)) & 127u;
            CleanAttrSlot *ca = &s_st.clean_attr[slot];
            if (__builtin_expect(ca->gen == s_attr_cache_gen && ca->page == p0 &&
                                 pg_gen != 0u && ca->dgen == pg_gen && ca->coh == 2u, 1)) {
                *out_dgen = ca->dgen;
                *out_coh  = true;
                return;
            }
            gx2_flush_guest_buffer(ga, size, GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
            bool coh = false;
            uint32_t dgen = gx2_guest_dirty_gen_at(ga, size, &coh);
            if (coh) {
                // Only populate CleanAttrSlot for coherent pages (eliminating Bug A1 on non-coherent sub-buffers)
                ca->page = p0;
                ca->gen  = s_attr_cache_gen;
                ca->dgen = dgen;
                ca->coh  = 2u;
            }
            *out_dgen = dgen;
            *out_coh  = coh;
            return;
        }
        if (p1 < GX2_DIRTY_PAGES && (p1 - p0) < 16u) {
            bool all_clean = true;
            uint32_t max_gen = 0u;
            for (uint32_t p = p0; p <= p1; p++) {
                uint32_t pg = __atomic_load_n(&g_gx2_page_dirty_gen[p], __ATOMIC_RELAXED);
                if (pg == 0u || g_gx2_noncoh_attr_clean_gen[p] != pg) {
                    all_clean = false;
                    break;
                }
                if (pg > max_gen) max_gen = pg;
            }
            if (__builtin_expect(all_clean, 1)) {
                *out_dgen = max_gen;
                *out_coh  = false;
                return;
            }
            gx2_flush_guest_buffer(ga, size, GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
            bool coh = false;
            uint32_t dgen = gx2_guest_dirty_gen_at(ga, size, &coh);
            *out_dgen = dgen;
            *out_coh  = coh;
            return;
        }
    }
    gx2_flush_guest_buffer(ga, size, GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    *out_dgen = 0u;
    *out_coh  = true;
}

static __attribute__((noinline)) void execute_draw_trace_cold(const CmdHdr *h, const Gx2ShaderProg *sp, bool indexed) {
    uint32_t frame = (uint32_t)g_gx2.frame_count, draw = g_gx2.frame_draws;
    uint64_t shaders[2] = {sp->vs_hash, sp->fs_hash};
    uint64_t trace_x[7] = { 0 };
    if (indexed) {
        const CmdDrawElemRec *de = (const CmdDrawElemRec *)h;
        trace_x[0] = (uint64_t)(de->flags & 0xFu);
        trace_x[1] = (uint64_t)((de->flags >> 4) & 3u);
        trace_x[2] = (uint64_t)de->count;
        trace_x[3] = de->idx_addr;
        trace_x[4] = (uint64_t)de->base_vtx;
        trace_x[5] = (uint64_t)de->base_inst;
        trace_x[6] = (uint64_t)de->inst_cnt;
    } else {
        const CmdDrawArraysRec *da = (const CmdDrawArraysRec *)h;
        trace_x[0] = (uint64_t)(da->flags & 0xFu);
        trace_x[1] = (uint64_t)da->first;
        trace_x[2] = (uint64_t)da->count;
        trace_x[3] = (uint64_t)da->base_inst;
        trace_x[4] = (uint64_t)da->inst_cnt;
    }
    acnh_render_trace_emit(7u, frame, draw, s_st.cur_sub_gen, 0u, trace_x, sizeof trace_x);
    acnh_render_trace_emit(8u, frame, draw, indexed, 0u, shaders, sizeof shaders);
    for (unsigned st = 0; st < 2u; st++) for (unsigned sl = 0; sl < 16u; sl++) {
        uint32_t slot = (st << 16) | sl;
        NvnBufRange br = s_st.ubos[st][sl];
        if ((sp->used_ubo_mask[st] & (1u << sl)) && br.address >= GUEST_LO && br.address < GUEST_HI && br.size) {
            uint32_t n = br.size > 4096u ? 4096u : (uint32_t)br.size;
            if (n <= GUEST_HI - br.address)
                acnh_render_trace_emit(9u, frame, draw, slot, (uint32_t)br.address, g_cptr(br.address), n);
        }
        if (s_st.last_ubo[st][sl].ptr && s_st.last_ubo[st][sl].size)
            acnh_render_trace_emit(10u, frame, draw, slot, (uint32_t)(uintptr_t)s_st.last_ubo[st][sl].ptr,
                s_st.last_ubo[st][sl].ptr, s_st.last_ubo[st][sl].size);
        if (s_st.last_tex2d[st][sl].src && s_st.last_tex2d[st][sl].size)
            acnh_render_trace_emit(13u, frame, draw, slot, (uint32_t)(uintptr_t)s_st.last_tex2d[st][sl].src,
                s_st.last_tex2d[st][sl].src, (uint32_t)s_st.last_tex2d[st][sl].size);
        const GX2Texture *tex = s_st.last_tex[st][sl];
        if (tex) {
            uint64_t handle = s_st.last_tex_slot[st][sl].handle;
            uint32_t sid = (uint32_t)((handle >> 20) & 0xfffu);
            const NvnSamplerDesc *sd = (s_st.smp_pool && (int)sid < s_st.smp_pool->count)
                ? &((const NvnSamplerDesc *)s_st.smp_pool->entries)[sid] : NULL;
            uint32_t desc[10] = {tex->surface.format, tex->surface.width, tex->surface.height,
                tex->surface.tileMode, tex->surface.pitch, tex->viewFirstMip, tex->viewNumMips,
                sd ? sd->min_filter : 0xffffffffu, sd ? sd->mag_filter : 0xffffffffu, sid};
            acnh_render_trace_emit(19u, frame, draw, slot, (uint32_t)(uintptr_t)tex->surface.image, desc, sizeof desc);
            uint32_t tid=(uint32_t)(handle & 0xfffffu);
            if (s_st.tex_pool && (int)tid < s_st.tex_pool->count && handle) {
                TexEntrySnap snap;
                snapshot_tex_entry(&((NvnTexEntry *)s_st.tex_pool->entries)[tid], &snap);
                if (snap.tex) {
                    const NvnTexture *nt=snap.tex;
                    uint32_t alias[10]={(uint32_t)(uintptr_t)nt,(uint32_t)(nt->addr>>32),(uint32_t)nt->addr,
                        nt->debug_id,nt->format,nt->width,nt->height,nt->flags,
                        snap.has_view ? snap.view.base_level : 0u,snap.has_view ? snap.view.min_layer : 0u};
                    acnh_render_trace_emit(26u,frame,draw,slot,(uint32_t)(uintptr_t)tex->surface.image,alias,sizeof alias);
                }
            }
        }
        if (st == 0u && tex && tex->surface.image && tex->surface.imageSize)
            acnh_render_trace_emit(14u, frame, draw, slot, (uint32_t)(uintptr_t)tex->surface.image,
                tex->surface.image, tex->surface.imageSize);
    }
    uint32_t rtmeta[8] = {(uint32_t)s_st.rt_count, s_st.bound_cb[0] ? s_st.bound_cb[0]->surface.width : 0u,
        s_st.bound_cb[0] ? s_st.bound_cb[0]->surface.height : 0u,
        s_st.bound_cb[0] ? (uint32_t)(uintptr_t)s_st.bound_cb[0]->surface.image : 0u,
        sp->used_ubo_mask[0], sp->used_ubo_mask[1], sp->pak.vs_gmem_bind, sp->pak.vs_ssbo_read};
    acnh_render_trace_emit(16u, frame, draw, 0u, 0u, rtmeta, sizeof rtmeta);
    for (unsigned ri=0;ri<(unsigned)s_st.rt_count && ri<8u;ri++) {
        const NvnTexture *nt=s_st.rt_color[ri];
        if (nt && s_st.bound_cb[ri]) {
            uint32_t alias[10]={(uint32_t)(uintptr_t)nt,(uint32_t)(nt->addr>>32),(uint32_t)nt->addr,
                nt->debug_id,nt->format,nt->width,nt->height,nt->flags,
                s_st.bound_cb[ri]->viewMip,s_st.bound_cb[ri]->viewFirstSlice};
            acnh_render_trace_emit(28u,frame,draw,ri,(uint32_t)(uintptr_t)s_st.bound_cb[ri]->surface.image,alias,sizeof alias);
        }
    }
    acnh_render_trace_emit(17u, frame, draw, 0u, 0u, s_st.vp, sizeof s_st.vp);
    for (unsigned sl = 0; sl < 16u; sl++) {
        NvnBufRange br = s_st.ssbos[0][sl];
        if ((sp->pak.vs_ssbo_read & (1u << sl)) && br.address >= GUEST_LO && br.address < GUEST_HI && br.size) {
            uint32_t n = br.size > 4096u ? 4096u : (uint32_t)br.size;
            if (n <= GUEST_HI - br.address)
                acnh_render_trace_emit(15u, frame, draw, sl, (uint32_t)br.address, g_cptr(br.address), n);
        }
        br = s_st.vbos[sl];
        if (br.address >= GUEST_LO && br.address < GUEST_HI && br.size) {
            uint32_t n = br.size > 4096u ? 4096u : (uint32_t)br.size;
            if (n <= GUEST_HI - br.address)
                acnh_render_trace_emit(11u, frame, draw, sl, (uint32_t)br.address, g_cptr(br.address), n);
        }
        if (s_st.last_vbo[sl].ptr && s_st.last_vbo[sl].size)
            acnh_render_trace_emit(12u, frame, draw, sl, (uint32_t)(uintptr_t)s_st.last_vbo[sl].ptr,
                s_st.last_vbo[sl].ptr, s_st.last_vbo[sl].size);
    }
}

static __attribute__((noinline)) void execute_draw_flush_uploads_cold(const Gx2ShaderProg *sp, uint8_t resolved_cnt[2]) {
    gx2_replay_end_active_pass();
    gx2_replay_flush_staged_cpu_to_gpu();
    gx2_tex_flush_pending_uploads();
    refresh_tex_mut_gen();
    resolve_stage_textures(sp, false, false, 0u, 0u, s_resolved_tex, resolved_cnt);
    sync_draw_slow_flags();
}

static __attribute__((noinline)) void execute_draw_ensure_rt_init_clear_cold(void) {
    s_st.pass_need_init_clear = false;
    for (int i = 0; i < s_st.rt_count && i < 8; i++) {
        if (s_st.bound_cb[i] && s_st.rt_color[i] && s_st.rt_color[i]->backend) {
            Gx2TexBackend *cb_be = (Gx2TexBackend *)s_st.rt_color[i]->backend;
            if (cb_be->needs_initial_clear) {
                if (g_gx2.in_render_pass) gx2_replay_end_active_pass();
                rt_clean_invalidate_be(cb_be);
                gx2_tex_ensure_initial_clear(cb_be);
                s_st.targets_dirty = true;
            }
        }
    }
    if (s_st.bound_db && s_st.rt_depth && s_st.rt_depth->backend) {
        Gx2TexBackend *db_be = (Gx2TexBackend *)s_st.rt_depth->backend;
        if (db_be->needs_initial_clear) {
            if (g_gx2.in_render_pass) gx2_replay_end_active_pass();
            rt_clean_invalidate_be(db_be);
            gx2_tex_ensure_initial_clear(db_be);
            GX2DepthBuffer *db = gx2_tex_ensure_depth_target(
                s_st.rt_depth, s_st.rt_has_dview ? &s_st.rt_dview : NULL);
            if (db) {
                s_st.bound_db      = db;
                s_st.bound_db_sgen = db_be->surf_gen;
            }
            s_st.targets_dirty = true;
        }
    }
    sync_draw_slow_flags();
}

static __attribute__((noinline)) void execute_draw_enter_pass_cold(void) {
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _tep0 = prof_now();
#endif
    if (!s_st.pass_counted) {
        g_gx2.frame_passes++;
        s_st.pass_counted = true;
    }
    if (!s_st.pass_drs_applied) {
        apply_current_rt_drs();
        s_st.pass_drs_applied = true;
    }
    if (s_st.targets_dirty || g_gx2.ctx_dirty) {
        reassert_render_targets_and_viewport();
        s_st.targets_dirty = false;
    }
    g_gx2.in_render_pass = true;
    sync_draw_slow_flags();
#if GX2_PROF && GX2_PROF_SUBDRAW
    s_prof.rt_ns += prof_now() - _tep0;
#endif
}

static __attribute__((noinline)) void bind_fetch_shader_slow(const Gx2ShaderProg *sp) {
    const StreamSwapInfo *cached_swap = NULL;
    uint32_t cached_used = 0u;
    uint16_t cached_swap_mask = 0u;
    uint16_t missing_mask = (uint16_t)(sp->vs_attrib_mask & (uint16_t)~s_st.bound_attrib_mask);
    int      na = s_st.nattrib;
    int      ns = s_st.nstream;
    if (na < 0) na = 0; else if (na > 16) na = 16;
    if (ns < 0) ns = 0; else if (ns > 16) ns = 16;
    uint16_t div_nz_mask = 0u;
    for (int s = 0; s < ns; s++) {
        if (s_st.streams[s][1] != 0u) div_nz_mask |= (uint16_t)(1u << s);
    }

    // Wave Q8 Cut 5: 4-entry inline fetch-shader MRU cache ahead of cross-TU gx2_fetch_shader_get_ex().
    GX2FetchShader *fs = NULL;
    for (uint32_t i = 0u; i < FETCH_MRU_CAP; i++) {
        FetchMruEntry *me = &s_fetch_mru[i];
        if (!me->valid || me->nattrib != (uint8_t)na ||
            me->missing_mask != missing_mask || me->div_nz_mask != div_nz_mask) {
            continue;
        }
        if (na > 0 && memcmp(me->attribs, s_st.attribs, (size_t)na * 4u) != 0) {
            continue;
        }
        if (__builtin_expect(div_nz_mask != 0u, 0)) {
            bool divs_ok = true;
            uint32_t dm = div_nz_mask;
            while (dm) {
                int s = __builtin_ctz(dm);
                dm &= dm - 1u;
                if (me->divisors[s] != s_st.streams[s][1]) { divs_ok = false; break; }
            }
            if (!divs_ok) continue;
        }
        fs               = me->fs;
        cached_swap      = me->swap;
        cached_used      = me->used_streams;
        cached_swap_mask = me->swap_mask;
        if (i != 0u) {
            FetchMruEntry tmp = *me;
            for (uint32_t j = i; j > 0u; j--) s_fetch_mru[j] = s_fetch_mru[j - 1u];
            s_fetch_mru[0] = tmp;
        }
        break;
    }
    if (!fs) {
        fs = gx2_fetch_shader_get_ex(sp->vs_attrib_mask, s_st.attribs, na,
                                     s_st.streams, ns,
                                     &cached_swap, &cached_used, &cached_swap_mask);
        if (fs && cached_swap) {
            for (uint32_t j = FETCH_MRU_CAP - 1u; j > 0u; j--) s_fetch_mru[j] = s_fetch_mru[j - 1u];
            FetchMruEntry *m0 = &s_fetch_mru[0];
            if (na > 0) memcpy(m0->attribs, s_st.attribs, (size_t)na * 4u);
            if (div_nz_mask != 0u) {
                memset(m0->divisors, 0, sizeof m0->divisors);
                uint32_t dm = div_nz_mask;
                while (dm) {
                    int s = __builtin_ctz(dm);
                    dm &= dm - 1u;
                    m0->divisors[s] = s_st.streams[s][1];
                }
            }
            m0->fs           = fs;
            m0->swap         = cached_swap;
            m0->used_streams = cached_used;
            m0->missing_mask = missing_mask;
            m0->swap_mask    = cached_swap_mask;
            m0->div_nz_mask  = div_nz_mask;
            m0->nattrib      = (uint8_t)na;
            m0->valid        = 1u;
        }
    }
    s_st.last_resolved_fs = fs;
    if (fs && fs != s_st.last_fs) {
        GX2SetFetchShader(fs);
        s_st.last_fs = fs;
    }
    s_st.last_missing_attrib_mask = missing_mask;
    uint32_t old_used = s_st.used_streams;
    // Wave O (Arch 1 Item 6): Real Wii U Latte R700 fetches Switch LE VBOs natively via
    // GX2_ENDIAN_SWAP_NONE (gx2_textures.c); keep Cemu swapped-VBO staging 100% untouched.
    if (g_gx2_is_real_wiiu) cached_swap_mask = 0u;
    s_st.cur_stream_swap       = cached_swap;
    s_st.cur_swap_streams_mask = cached_swap_mask;
    s_st.used_streams          = cached_used;
    s_st.eff_used_streams      = cached_used ? cached_used : 1u;
    uint32_t check_s = cached_used | old_used | (uint32_t)cached_swap_mask |
                       ((s_st.nstream >= 16) ? 0xFFFFu : ((1u << s_st.nstream) - 1u));
    while (check_s) {
        int s = __builtin_ctz(check_s);
        check_s &= check_s - 1u;
        uint32_t new_stride = (s < s_st.nstream) ? s_st.streams[s][0] : 0u;
        uint64_t new_sig    = 0ull;
        if (cached_swap && ((cached_swap_mask >> s) & 1u)) {
            new_sig = stream_swap_sig_mix(cached_swap[s].swap_sig, new_stride);
        }
        if (s_st.cur_stream_swap_sig[s] != new_sig ||
            s_st.cur_stream_stride[s]   != new_stride ||
            (((cached_used ^ old_used) >> s) & 1u)) {
            s_st.cur_stream_stride[s]   = new_stride;
            s_st.cur_stream_swap_sig[s] = new_sig;
            s_st.dirty_vbo_mask        |= (1u << s);
        }
    }
    if (s_st.last_fs && s_st.cur_stream_swap) {
        s_st.dirty_flags &= ~DIRTY_FETCH;
    }
}

static __attribute__((noinline)) bool execute_draw_state_slow(const Gx2ShaderProg *sp, uint32_t cur_origin,
                                                              bool same_sp_bind) {
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _ts0 = prof_now();
#endif
    clear_pipeline_leave();
    if (__builtin_expect(cur_origin != s_st.last_win_origin, 0)) {
        s_st.last_win_origin = cur_origin;
        s_st.dirty_flags    |= DIRTY_FF_POLY | DIRTY_VP_SCISSOR;
    }
    if ((s_st.dirty_flags & DIRTY_VP_SCISSOR) || !s_st.vp_cached || !s_st.scissor_cached) {
        if (!apply_viewport_scissor()) return false;
        s_st.dirty_flags &= ~DIRTY_VP_SCISSOR;
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _ts1 = prof_now();
    s_prof.vp_ns += _ts1 - _ts0;
#endif
    uint16_t cur_missing = (uint16_t)(sp->vs_attrib_mask & (uint16_t)~s_st.bound_attrib_mask);
    if ((s_st.dirty_flags & DIRTY_FETCH) || !s_st.last_resolved_fs || !s_st.cur_stream_swap ||
        cur_missing != s_st.last_missing_attrib_mask) {
        bind_fetch_shader_slow(sp);
    } else if (s_st.last_fs != s_st.last_resolved_fs) {
        // Wave Q8 Cut 3: Re-emit resolved fetch shader directly after tri-clear / ctx_dirty
        // with ZERO gx2_fetch_shader_get_ex() lookup and ZERO stream rescan!
        GX2SetFetchShader(s_st.last_resolved_fs);
        s_st.last_fs = s_st.last_resolved_fs;
    }
    if (!same_sp_bind || (s_st.dirty_flags & DIRTY_SHADER_BIND)) {
        if (sp->vs != s_st.last_vs) {
            GX2SetVertexShader(sp->vs);
            s_st.last_vs = sp->vs;
        }
        // Always bind PS regardless of depth_only (Latte HW requires a valid PS paired with VS)
        if (sp->ps && sp->ps != s_st.last_ps) {
            GX2SetPixelShader(sp->ps);
            s_st.last_ps = sp->ps;
        }
        // Static SQ GPR partition 0x30/0xC8 (tier 0) set once at init; only switch if a rare VS exceeds 48 GPRs!
        int8_t gpr_tier = sp->gpr_tier;
        if (gpr_tier != s_st.last_gpr_tier) {
            if (gpr_tier == 0) gx2_set_default_shader_mode();
            else               gx2_set_high_vs_shader_mode();
            s_st.last_gpr_tier = gpr_tier;
        }
        uint32_t fs_omap = (sp->has_pak_meta && !sp->is_fallback) ? sp->pak.fs_omap_target : 0xFFFFFFFFu;
        if (fs_omap != s_st.cur_fs_omap_target) {
            s_st.cur_fs_omap_target = fs_omap;
            s_st.dirty_flags |= DIRTY_FF_CMASK;
        }
        s_st.dirty_flags &= ~DIRTY_SHADER_BIND;
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _ts2 = prof_now();
    s_prof.fetch_ns += _ts2 - _ts1;
#endif
    uint32_t ff_mask = s_st.dirty_flags & DIRTY_FF_ALL;
    if (ff_mask) {
        bind_fixed_function_state(ff_mask);
        s_st.dirty_flags &= ~DIRTY_FF_ALL;
#if GX2_PROF
        s_prof.ff_binds++;
#endif
    }
    if (s_st.dirty_flags & DIRTY_PRIM_RESTART) {
        uint32_t pr_idx = s_st.prim_restart_en ? s_st.prim_restart_idx : 0xFFFFFFFFu;
        if (!s_st.prim_restart_cached || s_st.last_prim_restart_idx != pr_idx) {
            GX2SetPrimitiveRestartIndex(pr_idx);
            s_st.last_prim_restart_idx = pr_idx;
            s_st.prim_restart_cached   = true;
        }
        s_st.dirty_flags &= ~DIRTY_PRIM_RESTART;
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    s_prof.ff_ns += prof_now() - _ts2;
#endif
    return true;
}

static inline uint32_t coh_snap_set(uint64_t guest_addr) {
    uint32_t h = (uint32_t)(guest_addr >> 4) ^ (uint32_t)(guest_addr >> 12);
    return h & (COH_SNAP_SETS - 1u);
}

static inline uint8_t *coh_snap_get_or_alloc(uint64_t guest_addr, const void *src,
                                             uint32_t size, uint32_t alloc_sz, uint32_t align) {
    uint32_t set        = coh_snap_set(guest_addr);
    uint32_t base       = set * COH_SNAP_WAYS;
    uint32_t cur_gen    = s_coh_snap_gen;
    uint64_t req_end    = guest_addr + (uint64_t)size;
    uint32_t g_lsb      = (uint32_t)guest_addr | 16u;
    uint32_t align_mask = (g_lsb & (0u - g_lsb)) - 1u;

    uint32_t victim_idx    = COH_SNAP_CACHE_CAP;
    uint32_t same_base_idx = COH_SNAP_CACHE_CAP;
    if ((s_coh_snap_set_mask[set >> 5] & (1u << (set & 31u))) != 0u) {
        for (uint32_t w = 0u; w < COH_SNAP_WAYS; w++) {
            CohSnapEntry *e = &s_coh_snap_cache[base + w];
            if (e->snap_gen != cur_gen || e->ptr == NULL) {
                if (victim_idx == COH_SNAP_CACHE_CAP) victim_idx = base + w;
                continue;
            }
            if (e->guest_addr <= guest_addr &&
                req_end <= e->guest_addr + (uint64_t)e->size) {
                uint32_t off = (uint32_t)(guest_addr - e->guest_addr);
                if (off + alloc_sz <= e->alloc_sz && ((off & align_mask) == 0u)) {
                    if (__builtin_expect(e->sub_gen == s_coh_sub_gen, 1)) {
                        return e->ptr + off;
                    }
                    // Cross-submit reuse within the same ubo_ring half: verify bit-for-bit before reusing!
                    if (memcmp(e->ptr + off, src, (size_t)size) == 0) {
                        if (off == 0u && size == e->size) {
                            e->sub_gen = s_coh_sub_gen;
                        }
                        return e->ptr + off;
                    }
                    // Stale across submits: invalidate & prefer as victim
                    e->snap_gen = 0u;
                    if (victim_idx == COH_SNAP_CACHE_CAP) victim_idx = base + w;
                    continue;
                }
            }
            if (e->guest_addr == guest_addr && (e->size < size || e->alloc_sz < alloc_sz) &&
                same_base_idx == COH_SNAP_CACHE_CAP) {
                same_base_idx = base + w;
            }
        }
    } else {
        victim_idx = base;
    }

    // Wave Q1: O(1) (base, end) containment dedup across recent large (>=512B) snapshots (<=8 checks vs O(256) scan!)
    if (__builtin_expect(s_coh_snap_big_cnt != 0u &&
                         guest_addr >= s_coh_snap_min_addr &&
                         req_end <= s_coh_snap_max_end, 0)) {
        uint32_t big_n = s_coh_snap_big_cnt;
        for (uint32_t bi = 0u; bi < big_n; bi++) {
            CohSnapEntry *e = &s_coh_snap_cache[s_coh_snap_big_idx[bi]];
            if (e->snap_gen != cur_gen || e->ptr == NULL) continue;
            if (e->guest_addr <= guest_addr &&
                req_end <= e->guest_addr + (uint64_t)e->size) {
                uint32_t off = (uint32_t)(guest_addr - e->guest_addr);
                if (off + alloc_sz <= e->alloc_sz && ((off & align_mask) == 0u)) {
                    bool ok = (e->sub_gen == s_coh_sub_gen) ||
                              (memcmp(e->ptr + off, src, (size_t)size) == 0);
                    if (ok) {
                        uint8_t *hit = e->ptr + off;
                        // Alias into an empty/stale way of `set` for O(1) repeat hits (0 extra ring bytes)
                        if (victim_idx < COH_SNAP_CACHE_CAP) {
                            CohSnapEntry *al = &s_coh_snap_cache[victim_idx];
                            al->guest_addr = guest_addr;
                            al->size       = size;
                            al->alloc_sz   = alloc_sz;
                            al->snap_gen   = cur_gen;
                            al->sub_gen    = s_coh_sub_gen;
                            al->ptr        = hit;
                            s_coh_snap_set_mask[set >> 5] |= (1u << (set & 31u));
                        }
                        return hit;
                    }
                    e->snap_gen = 0u;
                }
            }
        }
    }

    if (victim_idx >= COH_SNAP_CACHE_CAP) {
        if (same_base_idx < COH_SNAP_CACHE_CAP) {
            victim_idx = same_base_idx;
        } else {
            uint32_t w = s_coh_snap_rr[set] & (COH_SNAP_WAYS - 1u);
            s_coh_snap_rr[set] = (uint8_t)(w + 1u);
            victim_idx = base + w;
        }
    }
#ifdef UBO_RING_ALLOC_FAST_AVAIL
    uint8_t *snap = ubo_ring_alloc_fast(alloc_sz, align);
#else
    uint8_t *snap = ubo_ring_alloc(alloc_sz, align);
#endif
    if (!snap) return NULL;
#ifdef __WIIU__
    if (__builtin_expect(g_gx2_is_real_wiiu, 1)) {
        ppc_copy_zero_dcbst(snap, (const uint8_t *)src, size, alloc_sz);
        s_ring_dirty_sync = true;
    } else
#endif
    {
        memcpy(snap, src, (size_t)size);
        if (alloc_sz > size) {
            memset(snap + size, 0, (size_t)(alloc_sz - size));
        }
        ubo_ring_mark_dirty(snap, alloc_sz, GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    }
    CohSnapEntry *dst_e = &s_coh_snap_cache[victim_idx];
    dst_e->guest_addr = guest_addr;
    dst_e->size       = size;
    dst_e->alloc_sz   = alloc_sz;
    dst_e->snap_gen   = s_coh_snap_gen;
    dst_e->sub_gen    = s_coh_sub_gen;
    dst_e->ptr        = snap;
    s_coh_snap_set_mask[set >> 5] |= (1u << (set & 31u));
    if (size >= 512u) {
        bool already = false;
        uint32_t big_n = s_coh_snap_big_cnt;
        for (uint32_t bi = 0u; bi < big_n; bi++) {
            if (s_coh_snap_big_idx[bi] == (uint16_t)victim_idx) { already = true; break; }
        }
        if (!already) {
            if (big_n < COH_SNAP_BIG_CAP) {
                s_coh_snap_big_idx[big_n] = (uint16_t)victim_idx;
                s_coh_snap_big_cnt = (uint8_t)(big_n + 1u);
            } else {
                uint32_t pos = s_coh_snap_big_rr & (COH_SNAP_BIG_CAP - 1u);
                s_coh_snap_big_rr = (uint8_t)(pos + 1u);
                s_coh_snap_big_idx[pos] = (uint16_t)victim_idx;
            }
        }
    }
    if (!s_coh_snap_has_entries) {
        s_coh_snap_min_addr = guest_addr;
        s_coh_snap_max_end  = req_end;
    } else {
        if (guest_addr < s_coh_snap_min_addr) s_coh_snap_min_addr = guest_addr;
        if (req_end > s_coh_snap_max_end)     s_coh_snap_max_end  = req_end;
    }
    s_coh_snap_has_entries = true;
#ifdef __WIIU__
    attr_occ_mark_range(guest_addr, (uint64_t)size);
#endif
    return snap;
}

static __attribute__((noinline)) bool bind_vertex_buffers_slow(bool indexed, uint32_t first_vtx,
                                                               uint32_t vtx_count, uint32_t base_inst,
                                                               uint32_t inst_count) {
    if (__builtin_expect(s_st.nattrib == 0 || s_st.bound_attrib_mask == 0u, 0)) {
        if (s_st.dummy_vbo) {
            set_attrib_buf_dedup(0u, 256u, 0u, s_st.dummy_vbo);
            // Slot 0 now holds dummy_vbo -> must rebind stream 0 on the next active-attrib draw!
            s_st.dirty_vbo_mask |= 1u;
        }
        return true;
    }
    uint32_t check_mask = s_st.dirty_vbo_mask & s_st.eff_used_streams & 0xFFFFu;
    if (!check_mask) return true;
    // Only clear dirty bits for streams we actually process; preserve dirty bits for currently unused streams!
    s_st.dirty_vbo_mask &= ~check_mask;
    uint16_t swap_mask = s_st.cur_swap_streams_mask;
    const StreamSwapInfo *cs = s_st.cur_stream_swap;
    while (check_mask) {
        int s = __builtin_ctz(check_mask);
        check_mask &= check_mask - 1u;
        NvnBufRange vb = s_st.vbos[s];
        if (__builtin_expect(vb.address >= GUEST_LO && vb.address < GUEST_HI && vb.size != 0ull, 1)) {
            uint32_t stride   = s_st.cur_stream_stride[s];
            uint64_t swap_sig = s_st.cur_stream_swap_sig[s];
            uint32_t need_pad = 8u;
            if (cs && cs[s].max_end > need_pad) need_pad = cs[s].max_end;
            if (stride > need_pad) need_pad = stride;
            // For non-indexed DrawArrays on real Wii U, compute the exact drawn vertex/instance
            // byte span [0 .. end_bytes) so coherent <= 64 KiB ring VBOs only snapshot what is drawn!
            uint64_t want_copy_sz = vb.size;
            if (!indexed && g_gx2_is_real_wiiu && vtx_count > 0u && vb.size <= 65536ull) {
                uint32_t divisor = (s < s_st.nstream) ? s_st.streams[s][1] : 0u;
                uint64_t end_bytes;
                if (divisor == 0u) {
                    uint64_t last_vtx = (uint64_t)first_vtx + (uint64_t)(vtx_count - 1u);
                    end_bytes = last_vtx * (uint64_t)stride + (uint64_t)need_pad;
                } else {
                    uint64_t last_inst = ((uint64_t)base_inst + (uint64_t)(inst_count - 1u)) / (uint64_t)divisor;
                    end_bytes = last_inst * (uint64_t)stride + (uint64_t)need_pad;
                }
                if (end_bytes < want_copy_sz) {
                    want_copy_sz = end_bytes;
                }
            }
            // Ultra-fast per-slot guest VBO dedup BEFORE flush or swapped-VBO lookup!
            // On real Wii U, require previously bound guest_size >= want_copy_sz AND size >= want_copy_sz + need_pad
            // so partial DrawArrays snapshots never under-serve a subsequent larger or indexed draw.
            if (s_st.last_vbo[s].guest_addr == vb.address &&
                s_st.last_vbo[s].guest_size >= want_copy_sz &&
                s_st.last_vbo[s].stride     == stride &&
                s_st.last_vbo[s].swap_sig   == swap_sig &&
                s_st.last_vbo[s].ptr        != NULL &&
                (!g_gx2_is_real_wiiu || swap_sig != 0ull ||
                 (uint64_t)s_st.last_vbo[s].size >= want_copy_sz + (uint64_t)need_pad)) {
                if (s_st.last_vbo[s].guest_size < vb.size) {
                    s_st.dirty_vbo_mask |= (1u << s);
                }
                continue;
            }
            bool vbo_coh = false;
            uint32_t vbo_dgen = 0u;
            uint64_t bound_guest_sz = vb.size;
            if (__builtin_expect(g_gx2_is_real_wiiu || ((swap_mask >> s) & 1u) == 0u || !cs, 1)) {
                uint32_t pad = need_pad;
                const void *snap = NULL;
                uint32_t snap_alloc = 0u;
                const void *raw_ptr = g_cptr(vb.address);
                bool unaligned_hw = g_gx2_is_real_wiiu && ((((uintptr_t)raw_ptr) & 3u) != 0u);
                if (g_gx2_is_real_wiiu && vb.size <= 65536ull) {
                    if (!unaligned_hw && guest_attr_is_clean_noncoh_fast(vb.address, vb.size, &vbo_dgen)) {
                        vbo_coh = false;
                    } else {
                        uint64_t copy_sz = want_copy_sz;
                        snap_alloc = (uint32_t)((copy_sz + (uint64_t)pad + 63ull) & ~63ull);
                        if (snap_alloc < 64u) snap_alloc = 64u;
                        bool try_raw_cache = (copy_sz > RAW_LE_VBO_MIN_CACHE_BYTES || unaligned_hw);
                        bool skip_raw_cache = false;
                        uint64_t pre_hash = 0ull;
                        bool have_hash = false;
                        if (try_raw_cache) {
                            snap = try_hit_raw_le_vbo_l1_hw(vb.address, (uint32_t)copy_sz,
                                                            snap_alloc, &snap_alloc,
                                                            &vbo_dgen, &vbo_coh);
                            if (__builtin_expect(!snap, 0)) {
                                snap = try_hit_raw_le_vbo_hw(vb.address, (const uint8_t *)raw_ptr,
                                                             (uint32_t)copy_sz, snap_alloc,
                                                             &snap_alloc, &vbo_dgen, &vbo_coh,
                                                             &skip_raw_cache, &pre_hash, &have_hash);
                            }
                        }
                        if (snap) {
                            bound_guest_sz = copy_sz;
                        } else {
                            // Query (dgen, coh) ONCE — zero duplicate gx2_guest_range_is_coherent() calls!
                            bool range_coh = false;
                            uint32_t range_dgen = gx2_guest_dirty_gen_at(vb.address, copy_sz, &range_coh);
                            if (unaligned_hw || range_coh) {
                                vbo_coh  = range_coh;
                                vbo_dgen = range_dgen;
                                if (try_raw_cache && !skip_raw_cache) {
                                    snap = alloc_raw_le_vbo_hw(vb.address, (const uint8_t *)raw_ptr,
                                                               (uint32_t)copy_sz, snap_alloc,
                                                               range_dgen, range_coh,
                                                               pre_hash, have_hash, &snap_alloc);
                                    if (snap && copy_sz > 0ull &&
                                        vb.address >= GUEST_LO && vb.address < GUEST_HI &&
                                        copy_sz <= (GUEST_HI - vb.address)) {
                                        uint32_t vp0 = (uint32_t)((vb.address - GUEST_LO) >> 16);
                                        uint32_t vp1 = (uint32_t)(((vb.address + copy_sz - 1ull) - GUEST_LO) >> 16);
                                        if (vp1 < GX2_DIRTY_PAGES && vp1 == vp0 + 1u) {
                                            vbo_dgen = __atomic_load_n(&g_gx2_page_dirty_gen[vp0], __ATOMIC_RELAXED) +
                                                       __atomic_load_n(&g_gx2_page_dirty_gen[vp1], __ATOMIC_RELAXED);
                                        }
                                    }
                                }
                                if (!snap) {
                                    snap = coh_snap_get_or_alloc(vb.address, raw_ptr,
                                                                 (uint32_t)copy_sz, snap_alloc,
                                                                 GX2_VERTEX_BUFFER_ALIGNMENT);
                                }
                                if (snap) {
                                    bound_guest_sz = copy_sz;
                                } else {
                                    flush_guest_attr_cached_ex(vb.address, vb.size, &vbo_dgen, &vbo_coh);
                                }
                            } else {
                                flush_guest_attr_cached_ex(vb.address, vb.size, &vbo_dgen, &vbo_coh);
                            }
                        }
                    }
                } else {
                    flush_guest_attr_cached_ex(vb.address, vb.size, &vbo_dgen, &vbo_coh);
                }
                if (snap) {
                    set_attrib_buf_dedup((uint32_t)s, snap_alloc, stride, snap);
                } else {
                    // Pad zero-copy VBO size on real Wii U so MEGA_FETCH=1 never OOBs the final
                    // vertex of widened formats (RGB16F/RGB8/R16F)!
                    uint64_t bind_sz64 = vb.size;
                    if (g_gx2_is_real_wiiu && vb.address >= GUEST_LO && vb.address < GUEST_HI) {
                        uint64_t avail  = GUEST_HI - vb.address;
                        uint64_t padded = vb.size + (uint64_t)pad;
                        bind_sz64 = (padded <= avail) ? padded : avail;
                    }
                    set_attrib_buf_dedup((uint32_t)s, (uint32_t)bind_sz64, stride, raw_ptr);
                }
            } else {
                uint32_t bind_sz = 0u;
                const void *ptr  = NULL;
                // Wave Q8 Cut 5 + Wave Q10 G2: Inline 512-entry (256x2-way) L1 swapped-VBO cache
                // ahead of noinline resolve_swapped_vbo(), supporting single- and multi-64K-page VBOs (pd <= 3)!
                if (__builtin_expect(s_vbo_mem2_bytes < (VBO_CACHE_MAX_BYTES >> 1) &&
                                     (s_vbo_fg_bytes == 0u || (size_t)s_vbo_fg_bytes < (vbo_cache_fg_cap_bytes() >> 1)) &&
                                     vb.address >= GUEST_LO && vb.address < GUEST_HI &&
                                     vb.size > 0ull && vb.size <= VBO_CACHE_MAX_SINGLE &&
                                     vb.size <= (GUEST_HI - vb.address) && stride <= 0xFFFFu, 1)) {
                    uint32_t aoff = (uint32_t)(vb.address - GUEST_LO);
                    uint32_t sz32 = (uint32_t)vb.size;
                    uint32_t set  = vbo_l1_set(aoff, sz32, stride, swap_sig);
                    uint32_t base = set * VBO_L1_WAYS;
                    for (uint32_t w = 0u; w < VBO_L1_WAYS; w++) {
                        SwappedVboL1Entry *l1 = &s_vbo_l1[base + w];
                        if (l1->gen == s_vbo_l1_gen &&
                            l1->addr_off == aoff &&
                            l1->size == sz32 &&
                            l1->stride == (uint16_t)stride &&
                            l1->swap_sig == swap_sig &&
                            (l1->alloc_max >> 19) >= cs[s].max_end) {
                            uint32_t p0 = aoff >> 16;
                            uint32_t pd = (l1->alloc_max >> 17) & 3u;
                            uint32_t max_g = 0u;
                            bool pages_ok = false;
                            if (__builtin_expect(pd == 0u, 1)) {
                                max_g    = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
                                pages_ok = (max_g != 0u && max_g == l1->dirty_gen);
                            } else {
                                uint32_t sum_g = 0u;
                                bool all_nz = true;
                                for (uint32_t dp = 0u; dp <= pd; dp++) {
                                    uint32_t pg = __atomic_load_n(&g_gx2_page_dirty_gen[p0 + dp], __ATOMIC_RELAXED);
                                    if (__builtin_expect(pg == 0u, 0)) { all_nz = false; break; }
                                    sum_g += pg;
                                    if (pg > max_g) max_g = pg;
                                }
                                pages_ok = (all_nz && sum_g == l1->dirty_gen);
                            }
                            if (__builtin_expect(pages_ok, 1)) {
                                ptr      = l1->buf;
                                bind_sz  = (l1->alloc_max & 0x1FFFFu) << 6;
                                vbo_dgen = max_g;
                                vbo_coh  = false;
                                vbo_l1_mark_mru(set, w);
                                s_vbo_hits++;
                            }
                            break;
                        }
                    }
                }
                if (__builtin_expect(!ptr, 0)) {
                    ptr = resolve_swapped_vbo(vb, &cs[s], stride, swap_sig, &bind_sz);
                    if (__builtin_expect(!ptr, 0)) {
                        // Preserve dirty bits for this and remaining streams so next draw retries cleanly.
                        s_st.dirty_vbo_mask |= (1u << s) | check_mask;
                        return false;
                    }
                    vbo_dgen = s_last_swapped_vbo_dgen;
                    vbo_coh  = s_last_swapped_vbo_coh;
                }
                set_attrib_buf_dedup((uint32_t)s, bind_sz, stride, ptr);
            }
            s_st.last_vbo[s].guest_addr = vb.address;
            s_st.last_vbo[s].guest_size = bound_guest_sz;
            s_st.last_vbo[s].swap_sig   = swap_sig;
            s_st.last_vbo[s].dirty_gen  = vbo_dgen;
            s_st.last_vbo[s].is_coh     = vbo_coh;
            if (vb.address != 0ull) {
                s_st.last_vbo_live_mask |= (uint16_t)(1u << s);
                if (!vbo_coh) s_st.last_vbo_noncoh_mask |=  (uint16_t)(1u << s);
                else          s_st.last_vbo_noncoh_mask &= (uint16_t)~(1u << s);
            } else {
                s_st.last_vbo_live_mask   &= (uint16_t)~(1u << s);
                s_st.last_vbo_noncoh_mask &= (uint16_t)~(1u << s);
            }
            if (bound_guest_sz < vb.size) {
                s_st.dirty_vbo_mask |= (1u << s);
            }
        } else if (s_st.dummy_vbo) {
            set_attrib_buf_dedup((uint32_t)s, 256u, 0u, s_st.dummy_vbo);
            s_st.last_vbo[s].guest_addr = 0ull;
            s_st.last_vbo_live_mask    &= (uint16_t)~(1u << s);
            s_st.last_vbo_noncoh_mask  &= (uint16_t)~(1u << s);
        }
    }
    return true;
}

static __attribute__((noinline)) void execute_draw_mark_rt_dirty_cold(void) {
    if (!s_st.pass_cb_marked_dirty) {
        s_st.pass_cb_marked_dirty = true;
        for (int i = 0; i < s_st.rt_count && i < 8; i++) {
            if (s_st.bound_cb[i] && s_st.rt_color[i] && s_st.rt_color[i]->backend) {
                Gx2TexBackend *cb_be = (Gx2TexBackend *)s_st.rt_color[i]->backend;
#ifdef __WIIU__
                if (s_st.bound_cb[i]->viewNumSlices <= 1u) {
                    rt_clean_invalidate_be_mip_slice(cb_be, s_st.bound_cb[i]->viewMip,
                                                     s_st.bound_cb[i]->viewFirstSlice);
                } else {
                    rt_clean_invalidate_be(cb_be);
                }
#else
                rt_clean_invalidate_be_mip(cb_be, s_st.bound_cb[i]->viewMip);
#endif
                cb_be->cb_inval_dirty = true;
                if (s_st.bound_cb[i]->viewMip > 0u) cb_be->cb_inval_mip_dirty = true;
                gx2_tex_sync_fast_flags(cb_be);
            }
        }
    }
    if (!s_st.pass_db_marked_dirty && s_st.bound_db && s_st.rt_depth && s_st.rt_depth->backend) {
        bool writes_depth   = (s_st.ds_state[0] && s_st.ds_state[1]);
        bool writes_stencil = (s_st.ds_state[3] && nvn_format_has_stencil(s_st.rt_depth->format));
        if (writes_depth || writes_stencil) {
            Gx2TexBackend *db_be = (Gx2TexBackend *)s_st.rt_depth->backend;
#ifdef __WIIU__
            if (s_st.bound_db->viewNumSlices <= 1u) {
                rt_clean_invalidate_be_mip_slice(db_be, s_st.bound_db->viewMip,
                                                 s_st.bound_db->viewFirstSlice);
            } else {
                rt_clean_invalidate_be(db_be);
            }
#else
            rt_clean_invalidate_be_mip(db_be, s_st.bound_db->viewMip);
#endif
            if (writes_depth) {
                if (db_be->db.hiZPtr) db_be->db_needs_expand = true;
                if (s_st.bound_db->viewMip == 0u) {
                    gx2_tb_set_drs(db_be, s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
                }
            }
            db_be->db_inval_dirty = true;
            gx2_tex_sync_fast_flags(db_be);
            if (writes_depth ||
                (!db_be->db.hiZPtr &&
                 (s_st.bound_db->viewMip != 0u ||
                  (db_be->drs_x == s_st.cur_rt_drs_x && db_be->drs_y == s_st.cur_rt_drs_y)))) {
                s_st.pass_db_marked_dirty = true;
            }
        }
    }
    if (s_st.pass_cb_marked_dirty && (s_st.pass_db_marked_dirty || !s_st.bound_db)) {
        s_st.pass_rt_dirty_done = true;
        s_st.draw_slow_flags   &= ~DRAW_SLOW_RT_DIRTY_TODO;
    }
}

// Non-instanced GX2DrawIndexedEx / GX2DrawEx fast path (~95% of draws):
// Tracks sticky baseInstance so GX2DrawIndexedEx2 is emitted once to reset SQ_VTX_START_INST_LOC
// back to 0 after any base_inst != 0 draw, then all subsequent non-instanced draws use the lighter Ex entry.
static inline void emit_gx2_draw_indexed(GX2PrimitiveMode prim, uint32_t count, GX2IndexType itype,
                                         const void *indices, uint32_t base_vtx,
                                         uint32_t inst_count, uint32_t base_inst) {
    if (__builtin_expect((inst_count == 1u) & (base_inst == 0u) & !s_st.last_base_inst_nonzero, 1)) {
        GX2DrawIndexedEx(prim, count, itype, indices, base_vtx, 1u);
    } else {
        s_st.last_base_inst_nonzero = (base_inst != 0u);
        GX2DrawIndexedEx2(prim, count, itype, indices, base_vtx, inst_count, base_inst);
    }
}

static inline void emit_gx2_draw_arrays(GX2PrimitiveMode prim, uint32_t count, uint32_t first,
                                        uint32_t inst_count, uint32_t base_inst) {
    if (__builtin_expect((inst_count == 1u) & (base_inst == 0u) & !s_st.last_base_inst_nonzero, 1)) {
        GX2DrawEx(prim, count, first, 1u);
    } else {
        s_st.last_base_inst_nonzero = (base_inst != 0u);
        GX2DrawEx2(prim, count, first, inst_count, base_inst);
    }
}

// Cold guard when IBO staging/coh_snap wraps ubo_ring mid-draw after UBOs/VBOs were bound:
// re-bind stage UBOs + VBOs cleanly in the fresh ring half before emitting GX2DrawIndexed*!
static __attribute__((noinline)) bool rebind_after_ibo_ring_wrap_cold(Gx2ShaderProg *sp,
                                                                      const uint8_t resolved_cnt[2]) {
    for (int attempt = 0; attempt < 2; attempt++) {
        uint32_t rg = s_ring_cache_gen;
        bind_stage_ubos_and_textures(sp, s_resolved_tex, resolved_cnt);
        if ((s_st.dirty_vbo_mask & s_st.eff_used_streams) != 0u) {
            if (!bind_vertex_buffers_slow(true, 0u, 0u, 0u, 1u)) return false;
        }
        if (s_ring_cache_gen == rg && s_st.last_bind_ring_gen == rg) {
            return true;
        }
    }
    return true;
}

static __attribute__((noinline)) void execute_draw_u8_cold(Gx2ShaderProg *sp, const uint8_t resolved_cnt[2],
                                                           GX2PrimitiveMode prim, uint32_t count, uint64_t idx_addr,
                                                           uint32_t base_vtx, uint32_t inst_count, uint32_t base_inst) {
    // NVN_INDEX_TYPE_UNSIGNED_BYTE: widen 8-bit indices to 16-bit host-BE in ring buffer
    uint32_t bytes = (count * 2u + 31u) & ~31u;
    uint32_t ibo_rg = s_ring_cache_gen;
    uint16_t *wbuf = (uint16_t *)ubo_ring_alloc_fast(bytes, GX2_INDEX_BUFFER_ALIGNMENT);
    if (!wbuf) return;
    if (__builtin_expect(s_ring_cache_gen != ibo_rg, 0)) {
        uint32_t rg2 = s_ring_cache_gen;
        if (!rebind_after_ibo_ring_wrap_cold(sp, resolved_cnt)) return;
        if (__builtin_expect(s_ring_cache_gen != rg2, 0)) {
            wbuf = (uint16_t *)ubo_ring_alloc_fast(bytes, GX2_INDEX_BUFFER_ALIGNMENT);
            if (!wbuf) return;
        }
    }
    const uint8_t *src = (const uint8_t *)g_cptr(idx_addr);
    for (uint32_t i = 0; i < count; i++) {
        wbuf[i] = (s_st.prim_restart_en && src[i] == (uint8_t)s_st.prim_restart_idx)
                ? 0xFFFFu : (uint16_t)src[i];
    }
    if (s_st.prim_restart_en && (!s_st.prim_restart_cached || s_st.last_prim_restart_idx != 0xFFFFu)) {
        GX2SetPrimitiveRestartIndex(0xFFFFu);
        s_st.last_prim_restart_idx = 0xFFFFu;
        s_st.prim_restart_cached   = true;
        s_st.dirty_flags          |= DIRTY_PRIM_RESTART;
    }
    ubo_ring_mark_dirty((const uint8_t *)wbuf, bytes, GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    gx2_replay_flush_staged_for_draw();
    emit_gx2_draw_indexed(prim, count, GX2_INDEX_TYPE_U16, wbuf, base_vtx, inst_count, base_inst);
}

static __attribute__((noinline)) void execute_draw_u32_cold(Gx2ShaderProg *sp, const uint8_t resolved_cnt[2],
                                                            GX2PrimitiveMode prim, uint32_t count, uint64_t idx_addr,
                                                            uint32_t base_vtx, uint32_t inst_count, uint32_t base_inst) {
    uint64_t idx_bytes = (uint64_t)count * 4ull;
    const void *idx_ptr = (idx_addr >= GUEST_LO && idx_addr < GUEST_HI &&
                           idx_bytes <= (GUEST_HI - idx_addr))
                        ? g_cptr(idx_addr) : NULL;
    if (g_gx2_is_real_wiiu && idx_ptr && (((uintptr_t)idx_ptr & 3u) == 0u)) {
        // Real Wii U Latte HW: zero-copy 32-bit LE index fetch for static/non-coherent buffers,
        // and immutable ubo_ring snapshot for dynamic coherent IBOs <= 64 KiB!
        const void *draw_ptr = idx_ptr;
        if (s_st.last_ibo_addr == idx_addr &&
            s_st.last_ibo_bytes >= idx_bytes &&
            s_st.last_ibo_sub == s_st.cur_sub_gen &&
            s_st.last_ibo_ptr != NULL &&
            (!s_st.last_ibo_coh || s_st.last_ibo_ring_gen == s_ring_cache_gen)) {
            draw_ptr = s_st.last_ibo_ptr;
        } else {
            uint32_t ibo_dgen = 0u;
            bool     ibo_coh  = false;
            if (idx_bytes <= 65536ull && guest_attr_is_clean_noncoh_fast(idx_addr, idx_bytes, &ibo_dgen)) {
                ibo_coh = false;
            } else if (idx_bytes <= 65536ull) {
                ibo_dgen = gx2_guest_dirty_gen_at(idx_addr, idx_bytes, &ibo_coh);
                if (ibo_coh) {
                    uint32_t alloc_sz = (uint32_t)((idx_bytes + 31ull) & ~31ull);
                    if (alloc_sz < 32u) alloc_sz = 32u;
                    const void *snap = NULL;
                    if (idx_bytes > RAW_LE_IBO_MIN_CACHE_BYTES) {
                        snap = resolve_raw_le_ibo_hw(idx_addr, (const uint8_t *)idx_ptr,
                                                     (uint32_t)idx_bytes, alloc_sz, ibo_dgen, true);
                    }
                    if (!snap) {
                        uint32_t ibo_rg = s_ring_cache_gen;
                        snap = coh_snap_get_or_alloc(idx_addr, idx_ptr,
                                                     (uint32_t)idx_bytes, alloc_sz,
                                                     GX2_INDEX_BUFFER_ALIGNMENT);
                        if (__builtin_expect(s_ring_cache_gen != ibo_rg, 0)) {
                            uint32_t rg2 = s_ring_cache_gen;
                            if (!rebind_after_ibo_ring_wrap_cold(sp, resolved_cnt)) return;
                            if (__builtin_expect(s_ring_cache_gen != rg2, 0)) {
                                snap = coh_snap_get_or_alloc(idx_addr, idx_ptr,
                                                             (uint32_t)idx_bytes, alloc_sz,
                                                             GX2_INDEX_BUFFER_ALIGNMENT);
                            }
                        }
                    }
                    if (snap) {
                        draw_ptr = snap;
                    } else {
                        flush_guest_attr_cached_ex(idx_addr, idx_bytes, &ibo_dgen, &ibo_coh);
                    }
                } else {
                    flush_guest_attr_cached_ex(idx_addr, idx_bytes, &ibo_dgen, &ibo_coh);
                }
            } else {
                flush_guest_attr_cached_ex(idx_addr, idx_bytes, &ibo_dgen, &ibo_coh);
            }
            s_st.last_ibo_addr     = idx_addr;
            s_st.last_ibo_bytes    = idx_bytes;
            s_st.last_ibo_sub      = s_st.cur_sub_gen;
            s_st.last_ibo_ptr      = draw_ptr;
            s_st.last_ibo_ring_gen = s_ring_cache_gen;
            s_st.last_ibo_coh      = ibo_coh;
        }
        gx2_replay_flush_staged_for_draw();
        emit_gx2_draw_indexed(prim, count, GX2_INDEX_TYPE_U32_LE, draw_ptr, base_vtx, inst_count, base_inst);
    } else {
        // Cemu 2.6 (or unaligned fallback): byte-swap 32-bit LE indices to host-BE GX2_INDEX_TYPE_U32
        // using the 64-slot 4 MiB static LRU cache (or ubo_ring for coherent buffers).
        uint32_t ibo_rg = s_ring_cache_gen;
        uint32_t *wbuf = resolve_swapped_u32_ibo(idx_addr, count);
        if (!wbuf) return;
        if (__builtin_expect(s_ring_cache_gen != ibo_rg, 0)) {
            uint32_t rg2 = s_ring_cache_gen;
            if (!rebind_after_ibo_ring_wrap_cold(sp, resolved_cnt)) return;
            if (__builtin_expect(s_ring_cache_gen != rg2, 0)) {
                wbuf = resolve_swapped_u32_ibo(idx_addr, count);
                if (!wbuf) return;
            }
        }
        gx2_replay_flush_staged_for_draw();
        emit_gx2_draw_indexed(prim, count, GX2_INDEX_TYPE_U32, wbuf, base_vtx, inst_count, base_inst);
    }
}

static inline float read_guest_le_f32(uint64_t ga) {
    uint32_t bits = g_ld32(ga);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline bool tri_contains_pt(float x0, float y0, float x1, float y1, float x2, float y2,
                                   float px, float py) {
    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (area == 0.0f) return false;
    float sgn = (area > 0.0f) ? 1.0f : -1.0f;
    const float eps = -1e-4f;
    if (((x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)) * sgn < eps) return false;
    if (((x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)) * sgn < eps) return false;
    if (((x0 - x2) * (py - y2) - (y0 - y2) * (px - x2)) * sgn < eps) return false;
    return true;
}

static inline bool tri_covers_ndc_square(float x0, float y0, float x1, float y1, float x2, float y2) {
    return tri_contains_pt(x0, y0, x1, y1, x2, y2, -1.0f, -1.0f) &&
           tri_contains_pt(x0, y0, x1, y1, x2, y2,  1.0f, -1.0f) &&
           tri_contains_pt(x0, y0, x1, y1, x2, y2,  1.0f,  1.0f) &&
           tri_contains_pt(x0, y0, x1, y1, x2, y2, -1.0f,  1.0f);
}

static inline bool strip_quad_covers_ndc_square(const float vx[4], const float vy[4]) {
    // Two triangles T1=(v0,v1,v2) and T2=(v1,v2,v3) sharing edge (v1,v2):
    // Union is convex iff v0 and v3 lie on strictly opposite sides of (v1,v2), and the 4 perimeter
    // edges v0->v1->v3->v2 all turn consistently. When convex, covering all 4 unit-square corners
    // guarantees 100% coverage of [-1, +1]^2.
    float ex = vx[2] - vx[1], ey = vy[2] - vy[1];
    float s0 = ex * (vy[0] - vy[1]) - ey * (vx[0] - vx[1]);
    float s3 = ex * (vy[3] - vy[1]) - ey * (vx[3] - vx[1]);
    if (s0 == 0.0f || s3 == 0.0f || (s0 > 0.0f) == (s3 > 0.0f)) return false;
    // Perimeter cycle P = (v0, v1, v3, v2) must be strictly convex (same cross-product sign)
    const int cyc[4] = { 0, 1, 3, 2 };
    int turn_sign = 0;
    for (int i = 0; i < 4; i++) {
        int a = cyc[i], b = cyc[(i + 1) & 3], c = cyc[(i + 2) & 3];
        float cr = (vx[b] - vx[a]) * (vy[c] - vy[b]) - (vy[b] - vy[a]) * (vx[c] - vx[b]);
        if (cr == 0.0f) return false;
        int cs = (cr > 0.0f) ? 1 : -1;
        if (turn_sign == 0) turn_sign = cs;
        else if (cs != turn_sign) return false;
    }
    static const float corners[4][2] = {
        { -1.0f, -1.0f }, { 1.0f, -1.0f }, { 1.0f, 1.0f }, { -1.0f, 1.0f }
    };
    for (int c = 0; c < 4; c++) {
        float px = corners[c][0], py = corners[c][1];
        if (!tri_contains_pt(vx[0], vy[0], vx[1], vy[1], vx[2], vy[2], px, py) &&
            !tri_contains_pt(vx[1], vy[1], vx[2], vy[2], vx[3], vy[3], px, py)) {
            return false;
        }
    }
    return true;
}

static inline bool pt_near(float x0, float y0, float x1, float y1) {
    float dx = x0 - x1;
    float dy = y0 - y1;
    return (dx >= -1e-5f && dx <= 1e-5f && dy >= -1e-5f && dy <= 1e-5f);
}

static inline bool two_tris_cover_ndc_square(const float vx[6], const float vy[6]) {
    if (tri_covers_ndc_square(vx[0], vy[0], vx[1], vy[1], vx[2], vy[2]) ||
        tri_covers_ndc_square(vx[3], vy[3], vx[4], vy[4], vx[5], vy[5])) {
        return true;
    }
    // Verify T1=(0,1,2) and T2=(3,4,5) share an exact diagonal edge (2 matching distinct vertices)
    // and form a strictly convex quad covering all 4 NDC corners [-1, +1]^2.
    uint8_t used_j = 0u;
    int s1[2] = { 0, 0 }, s2[2] = { 0, 0 }, nshared = 0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            if ((used_j & (1u << j)) != 0u) continue;
            if (pt_near(vx[i], vy[i], vx[3 + j], vy[3 + j])) {
                used_j |= (uint8_t)(1u << j);
                if (nshared < 2) {
                    s1[nshared] = i;
                    s2[nshared] = j;
                }
                nshared++;
                break;
            }
        }
    }
    if (nshared != 2) return false;
    int opp1 = 3 - s1[0] - s1[1];
    int opp2 = 3 - s2[0] - s2[1];
    float qx[4] = { vx[opp1], vx[s1[0]], vx[s1[1]], vx[3 + opp2] };
    float qy[4] = { vy[opp1], vy[s1[0]], vy[s1[1]], vy[3 + opp2] };
    return strip_quad_covers_ndc_square(qx, qy);
}

static inline uint32_t cb_format_required_cmask(GX2SurfaceFormat fmt) {
    switch (fmt) {
    case GX2_SURFACE_FORMAT_UNORM_R8:
    case GX2_SURFACE_FORMAT_UNORM_R16:
    case GX2_SURFACE_FORMAT_FLOAT_R16:
    case GX2_SURFACE_FORMAT_FLOAT_R32:
        return 0x1u;
    case GX2_SURFACE_FORMAT_UNORM_R8_G8:
    case GX2_SURFACE_FORMAT_UNORM_R16_G16:
    case GX2_SURFACE_FORMAT_FLOAT_R16_G16:
    case GX2_SURFACE_FORMAT_FLOAT_R32_G32:
        return 0x3u;
    case GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10:
        return 0x7u;
    default:
        return 0xFu;
    }
}

static bool draw_geom_covers_full_ndc(const CmdHdr *h, bool indexed, const Gx2ShaderProg *sp) {
    // Only consider pass-through VS with ZERO dynamic UBOs, ZERO SSBOs, and ZERO VS textures
    // so raw attribute-0 clip coordinates cannot be transformed by a per-object MVP or UI pane matrix.
    if (!sp->has_pak_meta || sp->is_fallback) return false;
    if (sp->used_ubo_mask[0] != 0u || sp->pak.vs_ssbo_read != 0u || sp->pak.vs_tex_count != 0u) return false;
    if (s_st.nattrib <= 0 || !(sp->vs_attrib_mask & 1u)) return false;
    uint32_t a0     = s_st.attribs[0];
    uint32_t fmt    = a0 & 0xFFu;
    uint32_t stream = (a0 >> 8) & 0x1Fu;
    uint32_t off    = a0 >> 13;
    if (fmt != 0x16u && fmt != 0x22u && fmt != 0x2Eu) return false; // FLOAT_32_{32,32_32,32_32_32}
    if (stream >= 16u || (int)stream >= s_st.nstream) return false;
    if (s_st.streams[stream][1] != 0u) return false; // per-instance divisor forbidden
    uint32_t elem_bytes = (fmt == 0x2Eu) ? 16u : ((fmt == 0x22u) ? 12u : 8u);
    uint32_t stride = s_st.streams[stream][0];
    if (stride < elem_bytes) return false;
    NvnBufRange vb = s_st.vbos[stream];
    if (vb.address < GUEST_LO || vb.address >= GUEST_HI || vb.size < (uint64_t)off + (uint64_t)elem_bytes) return false;
    if (vb.size > (GUEST_HI - vb.address)) return false;

    uint32_t nvn_prim = (uint32_t)(h->flags & 0xFu);
    // Wave Q5 C5: NVN prim: 4 = TRIANGLES (3 or 6), 5 = TRIANGLE_STRIP (4), 6 = TRIANGLE_FAN (4), 7 = QUADS (4)
    if (nvn_prim != 4u && nvn_prim != 5u && nvn_prim != 6u && nvn_prim != 7u) return false;

    uint32_t vis[6];
    uint32_t count = 0u;
    if (!indexed) {
        const CmdDrawArraysRec *da = (const CmdDrawArraysRec *)h;
        uint32_t inst = da->inst_cnt ? da->inst_cnt : 1u;
        if (inst != 1u) return false;
        count = da->count;
        if (!((nvn_prim == 4u && (count == 3u || count == 6u)) ||
              (nvn_prim != 4u && count == 4u))) {
            return false;
        }
        for (uint32_t i = 0u; i < count; i++) vis[i] = da->first + i;
    } else {
        const CmdDrawElemRec *de = (const CmdDrawElemRec *)h;
        uint32_t inst = de->inst_cnt ? de->inst_cnt : 1u;
        if (inst != 1u) return false;
        count = de->count;
        if (!((nvn_prim == 4u && (count == 3u || count == 6u)) ||
              (nvn_prim != 4u && count == 4u))) {
            return false;
        }
        uint32_t idx_nvn = (uint32_t)((de->flags >> 4) & 3u);
        uint64_t elem_sz = (idx_nvn == 2u) ? 4ull : ((idx_nvn == 1u) ? 2ull : 1ull);
        uint64_t ib_bytes = (uint64_t)count * elem_sz;
        if (de->idx_addr < GUEST_LO || de->idx_addr >= GUEST_HI || ib_bytes > (GUEST_HI - de->idx_addr)) {
            return false;
        }
        for (uint32_t i = 0u; i < count; i++) {
            uint32_t raw_i;
            if (idx_nvn == 1u)      raw_i = (uint32_t)g_ld16(de->idx_addr + (uint64_t)i * 2ull);
            else if (idx_nvn == 2u) raw_i = g_ld32(de->idx_addr + (uint64_t)i * 4ull);
            else                    raw_i = (uint32_t)((const uint8_t *)g_cptr(de->idx_addr))[i];
            if (s_st.prim_restart_en && raw_i == s_st.prim_restart_idx) return false;
            vis[i] = de->base_vtx + raw_i;
        }
    }

    float vx[6], vy[6];
    for (uint32_t i = 0u; i < count; i++) {
        uint64_t byte_off = (uint64_t)off + (uint64_t)vis[i] * (uint64_t)stride;
        if (byte_off + (uint64_t)elem_bytes > vb.size) return false;
        uint64_t ga = vb.address + byte_off;
        if (ga < GUEST_LO || ga + (uint64_t)elem_bytes > GUEST_HI) return false;
        float x = read_guest_le_f32(ga);
        float y = read_guest_le_f32(ga + 4ull);
        if (fmt == 0x22u || fmt == 0x2Eu) {
            float z = read_guest_le_f32(ga + 8ull);
            float z_min = (g_nvn_depth_mode == 0u) ? -1.0f : 0.0f;
            if (fmt == 0x2Eu) {
                float w = read_guest_le_f32(ga + 12ull);
                if (!(w > 1e-6f && w <= 1e9f)) return false;
                x /= w;
                y /= w;
                z /= w;
            }
            if (!(z >= z_min && z <= 1.0f)) return false;
        }
        if (!(x >= -1e6f && x <= 1e6f && y >= -1e6f && y <= 1e6f)) return false;
        vx[i] = x;
        vy[i] = y;
    }
    if (nvn_prim == 4u) {
        if (count == 3u) return tri_covers_ndc_square(vx[0], vy[0], vx[1], vy[1], vx[2], vy[2]);
        return two_tris_cover_ndc_square(vx, vy);
    }
    if (nvn_prim == 5u) {
        return strip_quad_covers_ndc_square(vx, vy);
    }
    // TRIANGLE_FAN (6) / QUADS (7): T1=(v0,v1,v2), T2=(v0,v2,v3) share diagonal (v0,v2)
    float fx[4] = { vx[1], vx[0], vx[2], vx[3] };
    float fy[4] = { vy[1], vy[0], vy[2], vy[3] };
    return strip_quad_covers_ndc_square(fx, fy);
}

static __attribute__((noinline)) void ensure_pending_rt_bound_cold(void);

// Conservative lazy color-clear resolution before first draw: elides a pending CMD_CLEAR_COLOR on
// RT slot i ONLY when this draw is 100% proven to be an opaque, unclipped, non-discard fullscreen
// triangle/quad overwriting all active channels of RT slot i (without sampling RT slot i). Never
// elides pending_clr_db; any remaining pending color + depth clears materialize together (fused when eligible!).
static __attribute__((noinline)) void resolve_pending_color_clears_before_draw(
    const CmdHdr *h, bool indexed, const Gx2ShaderProg *sp,
    const ResolvedTex resolved[2][16], const uint8_t resolved_cnt[2]) {
    uint8_t pend = s_st.pending_clr_cb_mask;
    if (pend == 0u && !s_st.pending_clr_db) return;

    bool full_opaque_state = false;
    uint32_t base_rtw = 0u, base_rth = 0u;
    // R2: Test sp->used_ubo_mask[0] == 0u FIRST to reject 99% of 3D/UI passes in 1 load!
    if (pend != 0u && sp &&
        sp->used_ubo_mask[0] == 0u && sp->pak.vs_ssbo_read == 0u && sp->pak.vs_tex_count == 0u &&
        sp->ps && sp->has_pak_meta && !sp->is_fallback &&
        (sp->pak.key_flags & SHADER_PAK_FLAG_USES_DISCARD) == 0u &&
        (sp->ps->regs.db_shader_control & (1u << 6)) == 0u &&
        s_st.color_state[1] == 3u &&                                   // COPY logic op
        (s_st.color_state[2] == 0u || s_st.color_state[2] == 8u) &&    // alpha test OFF/ALWAYS
        !s_st.ms_state.a2c &&                                          // alpha-to-coverage OFF
        (!s_st.bound_db || !s_st.ds_state[0] || s_st.ds_state[2] == 8u) && // depth test OFF/ALWAYS
        (!s_st.bound_db || !s_st.ds_state[3] ||
         !(s_st.rt_depth && nvn_format_has_stencil(s_st.rt_depth->format))) && // stencil test OFF
        s_st.poly_state[2] == 2u &&                                    // FILL
        s_st.poly_state[0] == 0u &&                                    // cull NONE
        draw_geom_covers_full_ndc(h, indexed, sp)) {
        // Verify active viewport & scissor cover 100% of the bound RT's effective DRS area
        uint32_t rtw = 0u, rth = 0u, log_w = 0u, log_h = 0u;
        for (int i = 0; i < s_st.rt_count && i < 8; i++) {
            if (s_st.bound_cb[i]) {
                uint32_t m = s_st.bound_cb[i]->viewMip;
                rtw   = (m < 32u) ? (s_st.bound_cb[i]->surface.width  >> m) : 1u;
                rth   = (m < 32u) ? (s_st.bound_cb[i]->surface.height >> m) : 1u;
                log_w = (s_st.rt_color[i] && m < 32u) ? (s_st.rt_color[i]->width  >> m) : rtw;
                log_h = (s_st.rt_color[i] && m < 32u) ? (s_st.rt_color[i]->height >> m) : rth;
                break;
            }
        }
        base_rtw = rtw;
        base_rth = rth;
        if (rtw > 0u && rth > 0u) {
            if (!log_w) log_w = rtw;
            if (!log_h) log_h = rth;
            float map_sx = (log_w > rtw) ? ((float)rtw / (float)log_w) : 1.0f;
            float map_sy = (log_h > rth) ? ((float)rth / (float)log_h) : 1.0f;
            if (s_st.vp_valid) {
                float eff_vp_w = s_st.vp[2] * map_sx;
                float eff_vp_h = s_st.vp[3] * map_sy;
                if (eff_vp_w > (float)rtw + 0.5f || eff_vp_h > (float)rth + 0.5f) {
                    float rx = (eff_vp_w > (float)rtw + 0.5f) ? ((float)rtw / eff_vp_w) : 1.0f;
                    float ry = (eff_vp_h > (float)rth + 0.5f) ? ((float)rth / eff_vp_h) : 1.0f;
                    float u_scale = (rx < ry) ? rx : ry;
                    if (u_scale < 1.0f) { map_sx *= u_scale; map_sy *= u_scale; }
                }
            }
            float rt_drs_x = s_st.cur_rt_drs_x;
            float rt_drs_y = s_st.cur_rt_drs_y;
            map_sx *= rt_drs_x;
            map_sy *= rt_drs_y;
            float eff_w = (float)rtw * rt_drs_x;
            float eff_h = (float)rth * rt_drs_y;
            int64_t eff_iw = (int64_t)(eff_w + 0.5f);
            int64_t eff_ih = (int64_t)(eff_h + 0.5f);
            if (eff_iw < 1) eff_iw = 1;
            if (eff_ih < 1) eff_ih = 1;
            if (eff_iw > (int64_t)rtw) eff_iw = (int64_t)rtw;
            if (eff_ih > (int64_t)rth) eff_ih = (int64_t)rth;
            bool vp_full = true;
            if (s_st.vp_valid) {
                float vx = s_st.vp[0] * map_sx;
                float vw = s_st.vp[2] * map_sx;
                float vh = s_st.vp[3] * map_sy;
                float vy_raw = s_st.vp[1] * map_sy;
                bool flip_y = (g_nvn_window_origin == 0u);
                float vy = flip_y ? (eff_h - (vy_raw + vh)) : vy_raw;
                vp_full = (vx <= 0.5f && vy <= 0.5f &&
                           vx + vw >= eff_w - 0.5f && vy + vh >= eff_h - 0.5f);
            }
            bool sc_full = true;
            if (s_st.scissor_valid) {
                int64_t sx = (int64_t)(s_st.scissor[0] * map_sx);
                int64_t sw = (int64_t)(s_st.scissor[2] * map_sx + 0.5f);
                int64_t sh = (int64_t)(s_st.scissor[3] * map_sy + 0.5f);
                int64_t sy_raw = (int64_t)(s_st.scissor[1] * map_sy);
                bool flip_y = (g_nvn_window_origin == 0u);
                int64_t sy = flip_y ? (eff_ih - (sy_raw + sh)) : sy_raw;
                if (sx < 0) { sw += sx; sx = 0; }
                if (sy < 0) { sh += sy; sy = 0; }
                sc_full = (sx == 0 && sy == 0 && sw >= eff_iw && sh >= eff_ih);
            }
            full_opaque_state = vp_full && sc_full;
        }
    }

    if (full_opaque_state) {
        uint8_t elided = 0u;
        for (int i = 0; i < s_st.rt_count && i < 8; i++) {
            uint8_t bit = (uint8_t)(1u << i);
            if (!(pend & bit) || !s_st.bound_cb[i]) continue;
            uint32_t sm = s_st.bound_cb[i]->viewMip;
            uint32_t sw = (sm < 32u) ? (s_st.bound_cb[i]->surface.width  >> sm) : 1u;
            uint32_t sh = (sm < 32u) ? (s_st.bound_cb[i]->surface.height >> sm) : 1u;
            if (sw != base_rtw || sh != base_rth) continue;
            // Require blend OFF, full format channel mask, full PS output mask, and RT not sampled!
            if ((s_st.color_state[0] & bit) != 0u) continue;
            uint32_t req_mask = cb_format_required_cmask(s_st.bound_cb[i]->surface.format);
            if (((s_st.channel_mask >> (i * 4)) & req_mask) != req_mask) continue;
            if (((sp->ps->regs.cb_shader_mask >> (i * 4)) & req_mask) != req_mask) continue;
            if (((sp->pak.fs_omap_target >> (i * 4)) & req_mask) != req_mask) continue;
            const void *cb_img = s_st.bound_cb[i]->surface.image;
            bool sampled = (cb_img && is_image_bound_in_last_tex(cb_img));
            if (!sampled && cb_img) {
                for (int st = 0; st < 2 && !sampled; st++) {
                    for (uint8_t ri = 0u; ri < resolved_cnt[st]; ri++) {
                        if (resolved[st][ri].tb && resolved[st][ri].tb->tex.surface.image == cb_img) {
                            sampled = true;
                            break;
                        }
                    }
                }
            }
            if (!sampled) {
                elided |= bit;
            }
        }
        s_st.pending_clr_cb_mask &= (uint8_t)~elided;
    }

    if (s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db) {
        uint8_t mat_cb = s_st.pending_clr_cb_mask;
        bool    mat_db = s_st.pending_clr_db;
        materialize_pending_clears(mat_cb, mat_db);
        // Feedback-loop safety: if this draw samples an RT whose deferred clear just materialized,
        // flush CB/DB->TEX coherency before the draw reads it!
        if ((resolved_cnt[0] | resolved_cnt[1]) != 0u) {
            for (int st = 0; st < 2; st++) {
                for (uint8_t ri = 0u; ri < resolved_cnt[st]; ri++) {
                    Gx2TexBackend *rtb = resolved[st][ri].tb;
                    if (rtb && (rtb->fast_flags & (GX2_TEX_FF_CB_INVAL | GX2_TEX_FF_DB_INVAL | GX2_TEX_FF_DB_EXPAND)) != 0u) {
                        ensure_tex_gpu_readable(rtb);
                    }
                }
            }
        }
    } else {
        s_st.draw_slow_flags &= ~DRAW_SLOW_PENDING_CLR;
    }
}

static __attribute__((noinline)) const void *resolve_ibo_u16_slow(uint64_t idx_addr, uint64_t idx_bytes,
                                                                  const void *idx_ptr) {
    const void *draw_ptr = idx_ptr;
    if (g_gx2_is_real_wiiu) {
        uint32_t ibo_dgen = 0u;
        bool     ibo_coh  = false;
        if (idx_bytes <= 65536ull && guest_attr_is_clean_noncoh_fast(idx_addr, idx_bytes, &ibo_dgen)) {
            ibo_coh = false;
        } else if (idx_bytes <= 65536ull && idx_ptr != NULL &&
                   idx_addr >= GUEST_LO && idx_addr < GUEST_HI &&
                   idx_bytes <= (GUEST_HI - idx_addr)) {
            ibo_dgen = gx2_guest_dirty_gen_at(idx_addr, idx_bytes, &ibo_coh);
            if (ibo_coh) {
                uint32_t alloc_sz = (uint32_t)((idx_bytes + 31ull) & ~31ull);
                if (alloc_sz < 32u) alloc_sz = 32u;
                const void *snap = NULL;
                if (idx_bytes > RAW_LE_IBO_MIN_CACHE_BYTES) {
                    snap = resolve_raw_le_ibo_hw(idx_addr, (const uint8_t *)idx_ptr,
                                                 (uint32_t)idx_bytes, alloc_sz, ibo_dgen, true);
                }
                if (!snap) {
                    snap = coh_snap_get_or_alloc(idx_addr, idx_ptr,
                                                 (uint32_t)idx_bytes, alloc_sz,
                                                 GX2_INDEX_BUFFER_ALIGNMENT);
                }
                if (snap) {
                    draw_ptr = snap;
                } else {
                    flush_guest_attr_cached_ex(idx_addr, idx_bytes, &ibo_dgen, &ibo_coh);
                }
            } else {
                flush_guest_attr_cached_ex(idx_addr, idx_bytes, &ibo_dgen, &ibo_coh);
            }
        } else {
            flush_guest_attr_cached_ex(idx_addr, idx_bytes, &ibo_dgen, &ibo_coh);
        }
        s_st.last_ibo_addr     = idx_addr;
        s_st.last_ibo_bytes    = idx_bytes;
        s_st.last_ibo_sub      = s_st.cur_sub_gen;
        s_st.last_ibo_ptr      = draw_ptr;
        s_st.last_ibo_ring_gen = s_ring_cache_gen;
        s_st.last_ibo_coh      = ibo_coh;
    } else {
        flush_guest_attr_cached(idx_addr, idx_bytes);
        s_st.last_ibo_addr     = idx_addr;
        s_st.last_ibo_bytes    = idx_bytes;
        s_st.last_ibo_sub      = s_st.cur_sub_gen;
        s_st.last_ibo_ptr      = idx_ptr;
        s_st.last_ibo_ring_gen = s_ring_cache_gen;
        s_st.last_ibo_coh      = false;
    }
    return draw_ptr;
}

static __attribute__((noinline)) void execute_draw(const CmdHdr *h, bool indexed) {
    if (__builtin_expect(!g_gx2.initialized || !s_st.render_enable || !s_st.program, 0)) return;
    // Elide 0-vertex/0-index draws BEFORE lazy RT bind or pass entry so empty draws never bind targets!
    if (__builtin_expect(indexed
                         ? (((const CmdDrawElemRec *)h)->count == 0u || ((const CmdDrawElemRec *)h)->idx_addr == 0ull)
                         : (((const CmdDrawArraysRec *)h)->count == 0u), 0)) {
        return;
    }
    // Compact single-word fast-path flag mask replaces 10 scattered per-draw branch loads!
    uint32_t slow = s_st.draw_slow_flags;
    if (__builtin_expect((slow & (DRAW_SLOW_THROTTLED | DRAW_SLOW_PENDING_RT | DRAW_SLOW_NO_RT |
                                  DRAW_SLOW_UPD_UBO | DRAW_SLOW_NEED_INIT_CLEAR)) != 0u, 0)) {
        if (slow & DRAW_SLOW_THROTTLED) {
#if GX2_PROF
            s_prof.throttled_draws++;
#endif
            return;
        }
        if (slow & DRAW_SLOW_PENDING_RT) {
            ensure_pending_rt_bound_cold();
            slow = s_st.draw_slow_flags;
        }
        if (slow & DRAW_SLOW_NO_RT) return;
        if (slow & DRAW_SLOW_UPD_UBO) upd_ubo_flush_dirty();
        if (slow & DRAW_SLOW_NEED_INIT_CLEAR) execute_draw_ensure_rt_init_clear_cold();
        slow = s_st.draw_slow_flags;
    }

#if GX2_PROF
#if GX2_PROF_SUBDRAW
    uint64_t _td0 = prof_now();
#endif
    s_prof.draws++;
#endif
    bool depth_only = (s_st.rt_count == 0) || !(s_st.bound_stages & 2u);
#if GX2_PROF
    if (depth_only) s_prof.depth_only_draws++;
#endif
    uint32_t cur_origin = g_nvn_window_origin;
    uint32_t cur_dmode  = g_nvn_depth_mode;
    Gx2ShaderProg *sp;
    if (__builtin_expect(s_st.last_resolved_prog == s_st.program &&
                         s_st.last_resolved_depth_only == depth_only &&
                         s_st.last_resolved_origin == cur_origin &&
                         s_st.last_resolved_dmode == cur_dmode &&
                         s_st.last_resolved_sp != NULL, 1)) {
        sp = s_st.last_resolved_sp;
    } else {
        // R5: Inline gx2_shader_resolve() tag-hit (avoids cross-TU call on 99.9% of shader switches!)
        NvnProgram *prog = s_st.program;
        uint32_t key_flags = (cur_origin == 0u ? SHADER_PAK_FLAG_FLIP_Y : 0u) |
                             (cur_dmode  == 0u ? SHADER_PAK_FLAG_DEPTH_MINUS_ONE : 0u);
        uintptr_t want_tag = (uintptr_t)(key_flags | 0x80000000u);
        Gx2ShaderProg *cached = NULL;
        if (!depth_only) {
            if (__builtin_expect((uintptr_t)prog->stages[0].backend == want_tag, 1)) {
                cached = (Gx2ShaderProg *)prog->backend;
            }
        } else {
            if (__builtin_expect((uintptr_t)prog->stages[2].backend == want_tag, 1)) {
                cached = (Gx2ShaderProg *)prog->stages[1].backend;
            }
        }
        if (__builtin_expect(cached != NULL && cached->vs != NULL, 1)) {
            if (__builtin_expect(cached->last_used_frame != g_gx2.frame_count, 0)) {
                cached->lru_tick        = ++g_gx2_shader_lru_clock;
                cached->last_used_frame = g_gx2.frame_count;
                cached->last_used_ts    = g_gx2.submit_ts_cache;
            }
            sp = cached;
        } else {
            sp = gx2_shader_resolve(prog, depth_only);
        }
        s_st.last_resolved_prog       = prog;
        s_st.last_resolved_depth_only = depth_only;
        s_st.last_resolved_origin     = cur_origin;
        s_st.last_resolved_dmode      = cur_dmode;
        s_st.last_resolved_sp         = sp;
    }
    if (__builtin_expect(!sp || !sp->vs, 0)) return;
    g_gx2.last_vs_hash = sp->vs_hash;
    g_gx2.last_fs_hash = sp->fs_hash;
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _td1      = prof_now();
    uint64_t _pret_rt0 = s_prof.rt_ns;
    uint64_t _pret_cl0 = s_prof.clear_ns;
    s_prof.shader_ns  += _td1 - _td0;
#endif

    // R4: Single-pass texture resolve into static s_resolved_tex:
    // passes remaining (miss0, miss1) directly into resolve_stage_textures(), eliminating 2nd/3rd dedup!
    uint8_t resolved_cnt[2];
    bool same_sp_bind = (sp == s_st.last_bound_sp);
    bool same_sp_tex  = (same_sp_bind &&
                         s_st.last_bind_ring_gen == s_ring_cache_gen &&
                         s_st.last_bind_tex2d_gen == s_tex2d_pool_gen);
    bool     tex_resolved_skip = false;
    bool     tex_dedup_done    = false;
    uint32_t tex_miss0         = 0u;
    uint32_t tex_miss1         = 0u;
    if (__builtin_expect(same_sp_tex, 1)) {
        uint32_t raw_d0 = s_st.dirty_tex_mask[0];
        uint32_t raw_d1 = s_st.dirty_tex_mask[1];
        if (__builtin_expect((raw_d0 | raw_d1) == 0u, 1)) {
            tex_resolved_skip = true;
        } else if (__builtin_expect(sp->has_pak_meta && !sp->is_fallback, 1)) {
            uint32_t d0 = raw_d0 & sp->used_tex_mask[0];
            uint32_t d1 = raw_d1 & sp->used_tex_mask[1];
            if (__builtin_expect((d0 | d1) == 0u, 1)) {
                tex_resolved_skip = true;
            } else {
                uint32_t cur_sub = s_st.cur_sub_gen;
                uint32_t miss0 = d0;
                bool dedup0 = (d0 == 0u);
                if (__builtin_expect(d0 != 0u, 0)) {
                    if (__builtin_expect(sp->tex_slot_unique[0], 1)) {
                        const uint8_t *s2u0 = sp->tex_slot_to_unit[0];
                        uint32_t m = d0;
                        while (m) {
                            uint32_t sl = (uint32_t)__builtin_ctz(m);
                            m &= m - 1u;
                            uint8_t unit = s2u0[sl];
                            if (unit < 16u &&
                                tex_handle_dedup_fast(0, (uint32_t)unit, s_st.tex_handles[0][sl], cur_sub)) {
#ifdef __WIIU__
                                tex_fast_l1_set_gslot(0, (uint32_t)unit, (uint8_t)sl);
#else
                                if (__builtin_expect(s_st.last_tex_slot[0][unit].guest_slot != (uint8_t)sl, 0)) {
                                    s_st.last_tex_slot[0][unit].guest_slot = (uint8_t)sl;
                                }
#endif
                                miss0 &= ~(1u << sl);
                            }
                        }
                        if (miss0 != d0) s_st.dirty_tex_mask[0] = (raw_d0 & ~d0) | miss0;
                    } else {
                        // Wave J P3.3d: Clean multi-unit dedup clears dirty slots whose mapped units all hit.
                        uint32_t hit_sl = 0u, miss_sl = 0u;
                        uint32_t tcnt0 = sp->tex_cnt[0];
                        const uint8_t *sl0 = sp->tex_slot[0];
                        const uint8_t *un0 = sp->tex_unit[0];
                        for (uint32_t i = 0u; i < tcnt0; i++) {
                            uint8_t sl = sl0[i];
                            if (sl >= 32u || !((d0 >> sl) & 1u)) continue;
                            uint8_t unit = un0[i];
                            if (unit < 16u &&
                                tex_handle_dedup_fast(0, (uint32_t)unit, s_st.tex_handles[0][sl], cur_sub)) {
#ifdef __WIIU__
                                tex_fast_l1_set_gslot(0, (uint32_t)unit, sl);
#else
                                if (__builtin_expect(s_st.last_tex_slot[0][unit].guest_slot != sl, 0)) {
                                    s_st.last_tex_slot[0][unit].guest_slot = sl;
                                }
#endif
                                hit_sl |= (1u << sl);
                            } else {
                                miss_sl |= (1u << sl);
                            }
                        }
                        uint32_t clr0 = hit_sl & ~miss_sl;
                        if (clr0 != 0u) {
                            miss0 &= ~clr0;
                            s_st.dirty_tex_mask[0] = (raw_d0 & ~d0) | miss0;
                        }
                    }
                    dedup0 = true;
                }
                uint32_t miss1 = d1;
                bool dedup1 = (d1 == 0u);
                if (__builtin_expect(d1 != 0u, 1)) {
                    if (__builtin_expect(sp->tex_slot_unique[1], 1)) {
                        const uint8_t *s2u1 = sp->tex_slot_to_unit[1];
                        uint32_t m = d1;
                        while (m) {
                            uint32_t sl = (uint32_t)__builtin_ctz(m);
                            m &= m - 1u;
                            uint8_t unit = s2u1[sl];
                            if (unit < 16u &&
                                tex_handle_dedup_fast(1, (uint32_t)unit, s_st.tex_handles[1][sl], cur_sub)) {
#ifdef __WIIU__
                                tex_fast_l1_set_gslot(1, (uint32_t)unit, (uint8_t)sl);
#else
                                if (__builtin_expect(s_st.last_tex_slot[1][unit].guest_slot != (uint8_t)sl, 0)) {
                                    s_st.last_tex_slot[1][unit].guest_slot = (uint8_t)sl;
                                }
#endif
                                miss1 &= ~(1u << sl);
                            }
                        }
                        if (miss1 != d1) s_st.dirty_tex_mask[1] = (raw_d1 & ~d1) | miss1;
                    } else {
                        // Wave J P3.3d: Clean multi-unit dedup clears dirty slots whose mapped units all hit.
                        uint32_t hit_sl = 0u, miss_sl = 0u;
                        uint32_t tcnt1 = sp->tex_cnt[1];
                        const uint8_t *sl1 = sp->tex_slot[1];
                        const uint8_t *un1 = sp->tex_unit[1];
                        for (uint32_t i = 0u; i < tcnt1; i++) {
                            uint8_t sl = sl1[i];
                            if (sl >= 32u || !((d1 >> sl) & 1u)) continue;
                            uint8_t unit = un1[i];
                            if (unit < 16u &&
                                tex_handle_dedup_fast(1, (uint32_t)unit, s_st.tex_handles[1][sl], cur_sub)) {
#ifdef __WIIU__
                                tex_fast_l1_set_gslot(1, (uint32_t)unit, sl);
#else
                                if (__builtin_expect(s_st.last_tex_slot[1][unit].guest_slot != sl, 0)) {
                                    s_st.last_tex_slot[1][unit].guest_slot = sl;
                                }
#endif
                                hit_sl |= (1u << sl);
                            } else {
                                miss_sl |= (1u << sl);
                            }
                        }
                        uint32_t clr1 = hit_sl & ~miss_sl;
                        if (clr1 != 0u) {
                            miss1 &= ~clr1;
                            s_st.dirty_tex_mask[1] = (raw_d1 & ~d1) | miss1;
                        }
                    }
                    dedup1 = true;
                }
                if ((miss0 | miss1) == 0u) {
                    tex_resolved_skip = true;
                } else if (dedup0 && dedup1) {
                    tex_dedup_done = true;
                    tex_miss0      = miss0;
                    tex_miss1      = miss1;
                }
            }
        } else if (((raw_d0 | raw_d1) & 0xFu) == 0u) {
            tex_resolved_skip = true;
        }
    } else if (__builtin_expect(sp->has_pak_meta && !sp->is_fallback, 1)) {
        // Wave Q11 1A + Q12 + Q13: Decouple per-unit handle dedup from same_sp_bind with 4-insn L1d
        // fast-skip & miss-only bitmask dispatch to resolve_stage_textures() across shader switches!
        uint32_t u0 = sp->used_tex_mask[0];
        uint32_t u1 = sp->used_tex_mask[1];
        if (__builtin_expect((sp->tex_cnt[0] | sp->tex_cnt[1]) == 0u, 0)) {
            tex_resolved_skip = true;
        } else {
            uint32_t cur_sub = s_st.cur_sub_gen;
            uint32_t miss0   = u0;
            uint32_t miss1   = u1;
            bool force_full  = false;
            if (__builtin_expect(sp->tex_cnt[0] != 0u, 0)) {
                if (__builtin_expect(sp->tex_slot_unique[0], 1)) {
                    const uint8_t *s2u0 = sp->tex_slot_to_unit[0];
                    uint32_t m = u0;
                    while (m) {
                        uint32_t sl = (uint32_t)__builtin_ctz(m);
                        m &= m - 1u;
                        uint8_t unit = s2u0[sl];
                        if (unit < 16u &&
                            tex_handle_dedup_fast(0, (uint32_t)unit, s_st.tex_handles[0][sl], cur_sub)) {
#ifdef __WIIU__
                            tex_fast_l1_set_gslot(0, (uint32_t)unit, (uint8_t)sl);
#else
                            if (__builtin_expect(s_st.last_tex_slot[0][unit].guest_slot != (uint8_t)sl, 0)) {
                                s_st.last_tex_slot[0][unit].guest_slot = (uint8_t)sl;
                            }
#endif
                            miss0 &= ~(1u << sl);
                        }
                    }
                } else {
                    uint32_t hit_sl = 0u, miss_sl = 0u;
                    uint32_t tcnt0 = sp->tex_cnt[0];
                    const uint8_t *sl0 = sp->tex_slot[0];
                    const uint8_t *un0 = sp->tex_unit[0];
                    for (uint32_t i = 0u; i < tcnt0; i++) {
                        uint8_t sl   = sl0[i];
                        uint8_t unit = un0[i];
                        uint64_t hh  = (sl < 32u) ? s_st.tex_handles[0][sl] : 0ull;
                        if (unit < 16u && tex_handle_dedup_fast(0, (uint32_t)unit, hh, cur_sub)) {
                            uint8_t gsl = (sl < 32u) ? sl : 0xFFu;
#ifdef __WIIU__
                            tex_fast_l1_set_gslot(0, (uint32_t)unit, gsl);
#else
                            if (__builtin_expect(s_st.last_tex_slot[0][unit].guest_slot != gsl, 0)) {
                                s_st.last_tex_slot[0][unit].guest_slot = gsl;
                            }
#endif
                            if (sl < 32u) hit_sl |= (1u << sl);
                        } else if (sl < 32u) {
                            miss_sl |= (1u << sl);
                        } else {
                            force_full = true;
                        }
                    }
                    miss0 &= ~(hit_sl & ~miss_sl);
                }
            }
            if (__builtin_expect(sp->tex_cnt[1] != 0u, 1)) {
                if (__builtin_expect(sp->tex_slot_unique[1], 1)) {
                    const uint8_t *s2u1 = sp->tex_slot_to_unit[1];
                    uint32_t m = u1;
                    while (m) {
                        uint32_t sl = (uint32_t)__builtin_ctz(m);
                        m &= m - 1u;
                        uint8_t unit = s2u1[sl];
                        if (unit < 16u &&
                            tex_handle_dedup_fast(1, (uint32_t)unit, s_st.tex_handles[1][sl], cur_sub)) {
#ifdef __WIIU__
                            tex_fast_l1_set_gslot(1, (uint32_t)unit, (uint8_t)sl);
#else
                            if (__builtin_expect(s_st.last_tex_slot[1][unit].guest_slot != (uint8_t)sl, 0)) {
                                s_st.last_tex_slot[1][unit].guest_slot = (uint8_t)sl;
                            }
#endif
                            miss1 &= ~(1u << sl);
                        }
                    }
                } else {
                    uint32_t hit_sl = 0u, miss_sl = 0u;
                    uint32_t tcnt1 = sp->tex_cnt[1];
                    const uint8_t *sl1 = sp->tex_slot[1];
                    const uint8_t *un1 = sp->tex_unit[1];
                    for (uint32_t i = 0u; i < tcnt1; i++) {
                        uint8_t sl   = sl1[i];
                        uint8_t unit = un1[i];
                        uint64_t hh  = (sl < 32u) ? s_st.tex_handles[1][sl] : 0ull;
                        if (unit < 16u && tex_handle_dedup_fast(1, (uint32_t)unit, hh, cur_sub)) {
                            uint8_t gsl = (sl < 32u) ? sl : 0xFFu;
#ifdef __WIIU__
                            tex_fast_l1_set_gslot(1, (uint32_t)unit, gsl);
#else
                            if (__builtin_expect(s_st.last_tex_slot[1][unit].guest_slot != gsl, 0)) {
                                s_st.last_tex_slot[1][unit].guest_slot = gsl;
                            }
#endif
                            if (sl < 32u) hit_sl |= (1u << sl);
                        } else if (sl < 32u) {
                            miss_sl |= (1u << sl);
                        } else {
                            force_full = true;
                        }
                    }
                    miss1 &= ~(hit_sl & ~miss_sl);
                }
            }
            if (!force_full) {
                if ((miss0 | miss1) == 0u) {
                    tex_resolved_skip = true;
                } else {
                    tex_dedup_done = true;
                    tex_miss0      = miss0;
                    tex_miss1      = miss1;
                }
            }
        }
    }
    if (__builtin_expect(tex_resolved_skip, 1)) {
        resolved_cnt[0] = 0u;
        resolved_cnt[1] = 0u;
    } else {
        uint32_t expand_gen_before = s_depth_expand_gen;
        uint32_t flush_gen_before  = g_gx2_upload_flush_gen;
        resolve_stage_textures(sp, same_sp_tex, tex_dedup_done, tex_miss0, tex_miss1, s_resolved_tex, resolved_cnt);
        if (__builtin_expect(g_gx2_pending_uploads != 0u, 0)) {
            execute_draw_flush_uploads_cold(sp, resolved_cnt);
            same_sp_bind = false;
        } else if (__builtin_expect(s_depth_expand_gen != expand_gen_before ||
                                    g_gx2_upload_flush_gen != flush_gen_before, 0)) {
            same_sp_bind = false;
            resolve_stage_textures(sp, false, false, 0u, 0u, s_resolved_tex, resolved_cnt);
        }
        if (__builtin_expect(!g_gx2.in_render_pass || s_st.targets_dirty || g_gx2.ctx_dirty, 0)) {
            s_st.draw_slow_flags |= DRAW_SLOW_TARGETS_DIRTY;
        }
        slow = s_st.draw_slow_flags;
    }
    if (__builtin_expect((slow & (DRAW_SLOW_PENDING_CLR | DRAW_SLOW_TARGETS_DIRTY)) != 0u, 0)) {
        if (slow & DRAW_SLOW_PENDING_CLR) {
            bool ctx_dirty_before = g_gx2.ctx_dirty;
            resolve_pending_color_clears_before_draw(h, indexed, sp, s_resolved_tex, resolved_cnt);
            if (__builtin_expect(!ctx_dirty_before && g_gx2.ctx_dirty, 0)) {
                same_sp_bind      = false;
                tex_resolved_skip = false;
                resolve_stage_textures(sp, false, false, 0u, 0u, s_resolved_tex, resolved_cnt);
                if (__builtin_expect(g_gx2_pending_uploads != 0u, 0)) {
                    execute_draw_flush_uploads_cold(sp, resolved_cnt);
                }
            }
            slow = s_st.draw_slow_flags;
        }
        if (slow & DRAW_SLOW_TARGETS_DIRTY) {
            execute_draw_enter_pass_cold();
            slow = s_st.draw_slow_flags;
        }
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    prof_add_excl_rt_clr(&s_prof.pretouch_ns, _td1, _pret_rt0, _pret_cl0);
#endif

    // Single predicted-not-taken branch skips ALL of vp, scissor, fetch, vs/ps/gpr, fs_omap, ff, and prim_restart!
    if (__builtin_expect((s_st.dirty_flags != 0u) | (cur_origin != s_st.last_win_origin) | !same_sp_bind, 0)) {
        if (!execute_draw_state_slow(sp, cur_origin, same_sp_bind)) return;
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _td5 = prof_now();
#endif
    uint32_t ring_gen_before = s_ring_cache_gen;
    // R3c: Mask dirty_ubo_mask against sp->used_ubo_mask[] (tex_resolved_skip already verified used_tex_mask!),
    // preventing unused dirty slot bits from defeating the bind_stage_ubos_and_textures() fast skip!
    if (__builtin_expect(!(same_sp_bind && tex_resolved_skip &&
                           sp->has_pak_meta && !sp->is_fallback &&
                           s_st.last_bind_ring_gen == ring_gen_before &&
                           s_st.last_bind_tex2d_gen == s_tex2d_pool_gen &&
                           ((s_st.dirty_ubo_mask[0] & sp->used_ubo_mask[0]) |
                            (s_st.dirty_ubo_mask[1] & sp->used_ubo_mask[1])) == 0u &&
                           s_st.cur_rscale_x == s_st.last_rscale_x &&
                           s_st.cur_rscale_y == s_st.last_rscale_y &&
                           !s_st.last_rscale_had_drs &&
                           !s_st.last_vs_rscale_had_drs), 1)) {
        bind_stage_ubos_and_textures(sp, s_resolved_tex, resolved_cnt);
    }
#if GX2_PROF
    else {
        s_prof.same_sp_hits++;
    }
#endif
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _td6 = prof_now();
    s_prof.ubo_tex_ns += _td6 - _td5;
#endif

    // R6: Single combined VBO check (bound_attrib_mask != 0 implies nattrib > 0!)
    if (__builtin_expect(((s_st.dirty_vbo_mask & s_st.eff_used_streams) != 0u) | (s_st.bound_attrib_mask == 0u), 0)) {
        uint32_t da_first = 0u, da_count = 0u, da_base_inst = 0u, da_inst_cnt = 1u;
        if (!indexed) {
            const CmdDrawArraysRec *da = (const CmdDrawArraysRec *)h;
            da_first     = da->first;
            da_count     = da->count;
            da_base_inst = da->base_inst;
            da_inst_cnt  = da->inst_cnt ? da->inst_cnt : 1u;
        }
        if (__builtin_expect(!bind_vertex_buffers_slow(indexed, da_first, da_count,
                                                       da_base_inst, da_inst_cnt), 0)) return;
        // If VBO coh_snap wrapped ubo_ring mid-draw, re-bind stage UBOs + VBOs once so this draw
        // never executes with UBOs/VBOs split across two ring halves!
        if (__builtin_expect(s_ring_cache_gen != ring_gen_before, 0)) {
            bind_stage_ubos_and_textures(sp, s_resolved_tex, resolved_cnt);
            if ((s_st.dirty_vbo_mask & s_st.eff_used_streams) != 0u) {
                if (!bind_vertex_buffers_slow(indexed, da_first, da_count,
                                              da_base_inst, da_inst_cnt)) return;
            }
        }
    }
#if GX2_PROF && GX2_PROF_SUBDRAW
    uint64_t _td7 = prof_now();
    s_prof.vbo_ns += _td7 - _td6;
#endif

    GX2PrimitiveMode prim = map_primitive((uint32_t)(h->flags & 0xFu));
    g_gx2.frame_draws++;
    s_st.pass_drew_any = true;
    if (__builtin_expect((slow & (DRAW_SLOW_RENDER_TRACE | DRAW_SLOW_NEED_FIRST_DRAW |
                                  DRAW_SLOW_RT_DIRTY_TODO)) != 0u, 0)) {
        if (slow & DRAW_SLOW_RENDER_TRACE) {
            execute_draw_trace_cold(h, sp, indexed);
        }
        if (slow & DRAW_SLOW_NEED_FIRST_DRAW) {
            s_st.pass_has_draw = true;
            reset_pass_clear_tracking();
            s_st.draw_slow_flags &= ~DRAW_SLOW_NEED_FIRST_DRAW;
        }
        if (slow & DRAW_SLOW_RT_DIRTY_TODO) {
            execute_draw_mark_rt_dirty_cold();
        }
        slow = s_st.draw_slow_flags;
    }
    if (__builtin_expect(s_st.pass_is_win_rt, 0)) {
        g_gx2.frame_win_draws++;
    } else if (__builtin_expect(s_st.rt_count == 0 && s_st.rt_depth != NULL, 0)) {
        g_gx2.frame_depth_draws++;
    }
    if (__builtin_expect(indexed, 1)) {
        const CmdDrawElemRec *de = (const CmdDrawElemRec *)h;
        uint32_t idx_nvn    = (uint32_t)((de->flags >> 4) & 3u);
        uint32_t count      = de->count;
        uint64_t idx_addr   = de->idx_addr;
        uint32_t base_vtx   = de->base_vtx;
        uint32_t base_inst  = de->base_inst;
        uint32_t inst_count = de->inst_cnt ? de->inst_cnt : 1u;
        if (__builtin_expect(count == 0u || !idx_addr, 0)) return;

        if (__builtin_expect(idx_nvn == 1u, 1)) {
            // 95%+ hot path: zero-copy 16-bit LE index fetch via hardware GX2_INDEX_TYPE_U16_LE
            // (with immutable ubo_ring snapshot for dynamic coherent IBOs <= 64 KiB on real Wii U)!
            uint64_t idx_bytes  = (uint64_t)count * 2ull;
            const void *idx_ptr = g_cptr(idx_addr);
            const void *draw_ptr;
            if (__builtin_expect(s_st.last_ibo_addr == idx_addr &&
                                 s_st.last_ibo_bytes >= idx_bytes &&
                                 s_st.last_ibo_sub == s_st.cur_sub_gen &&
                                 s_st.last_ibo_ptr != NULL &&
                                 (!s_st.last_ibo_coh || s_st.last_ibo_ring_gen == s_ring_cache_gen), 1)) {
                draw_ptr = s_st.last_ibo_ptr;
            } else {
                // R5: Inline clean single-page U16_LE IBO fast path (skips noinline resolve_ibo_u16_slow!)
                bool ibo_clean = false;
                if (__builtin_expect(idx_addr >= GUEST_LO && idx_addr < GUEST_HI &&
                                     idx_bytes <= (GUEST_HI - idx_addr), 1)) {
                    uint32_t p0 = (uint32_t)((idx_addr - GUEST_LO) >> 16);
                    uint32_t p1 = (uint32_t)(((idx_addr + idx_bytes - 1ull) - GUEST_LO) >> 16);
                    if (__builtin_expect(p0 == p1 && p0 < GX2_DIRTY_PAGES, 1)) {
                        if (__builtin_expect(s_st.dgen_epoch_settled &&
                                             (s_settled_clean_attr_bmp[p0 >> 5] & (1u << (p0 & 31u))) != 0u, 1)) {
                            ibo_clean = true;
                        } else {
                            uint32_t pg_gen = __atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED);
                            if (__builtin_expect(pg_gen != 0u && g_gx2_noncoh_attr_clean_gen[p0] == pg_gen, 1)) {
                                if (s_st.dgen_epoch_settled) {
                                    s_settled_clean_attr_bmp[p0 >> 5] |= (1u << (p0 & 31u));
                                    s_settled_clean_attr_any = true;
                                    attr_occ_mark_64k(p0);
                                }
                                ibo_clean = true;
                            }
                        }
                    }
                }
                if (__builtin_expect(ibo_clean, 1)) {
                    draw_ptr               = idx_ptr;
                    s_st.last_ibo_addr     = idx_addr;
                    s_st.last_ibo_bytes    = idx_bytes;
                    s_st.last_ibo_sub      = s_st.cur_sub_gen;
                    s_st.last_ibo_ptr      = idx_ptr;
                    s_st.last_ibo_ring_gen = s_ring_cache_gen;
                    s_st.last_ibo_coh      = false;
                } else {
                    uint32_t ibo_rg = s_ring_cache_gen;
                    draw_ptr = resolve_ibo_u16_slow(idx_addr, idx_bytes, idx_ptr);
                    if (__builtin_expect(s_ring_cache_gen != ibo_rg, 0)) {
                        uint32_t rg2 = s_ring_cache_gen;
                        if (!rebind_after_ibo_ring_wrap_cold(sp, resolved_cnt)) return;
                        if (__builtin_expect(s_ring_cache_gen != rg2, 0)) {
                            draw_ptr = resolve_ibo_u16_slow(idx_addr, idx_bytes, idx_ptr);
                        }
                    }
                }
            }
            gx2_replay_flush_staged_for_draw();
            emit_gx2_draw_indexed(prim, count, GX2_INDEX_TYPE_U16_LE, draw_ptr, base_vtx, inst_count, base_inst);
        } else if (idx_nvn == 2u) {
            execute_draw_u32_cold(sp, resolved_cnt, prim, count, idx_addr, base_vtx, inst_count, base_inst);
        } else {
            execute_draw_u8_cold(sp, resolved_cnt, prim, count, idx_addr, base_vtx, inst_count, base_inst);
        }
    } else {
        const CmdDrawArraysRec *da = (const CmdDrawArraysRec *)h;
        uint32_t first      = da->first;
        uint32_t count      = da->count;
        uint32_t base_inst  = da->base_inst;
        uint32_t inst_count = da->inst_cnt ? da->inst_cnt : 1u;
        if (count > 0u) {
            gx2_replay_flush_staged_for_draw();
            emit_gx2_draw_arrays(prim, count, first, inst_count, base_inst);
        }
    }
    // Diagnostic only: ensure no input/RT from this draw remains in flight
    // before replay can bind or modify resources for the next draw.
    if (__builtin_expect((slow & DRAW_SLOW_DIAG_SERIAL) != 0u, 0)) {
        diag_wait_after_draw();
    }
#if GX2_PROF
    uint64_t _dt_pass = 0ull;
#if GX2_PROF_SUBDRAW
    uint64_t _td8 = prof_now();
    s_prof.gx2_draw_ns   += _td8 - _td7;
    s_prof.draw_total_ns += _td8 - _td0;
    _dt_pass = _td8 - _td0;
#endif
    if (depth_only) {
        s_st.pass_prof_depth_draws++;
        s_st.pass_prof_depth_ns += _dt_pass;
    } else {
        s_st.pass_prof_draws++;
        s_st.pass_prof_ns += _dt_pass;
    }
#endif
}

// ================================================================== Inline alignment-safe state compare helpers
static inline bool eq4_u32(const void *a, const void *b) {
    return *(const acnh_u32u *)a == *(const acnh_u32u *)b;
}
static inline bool eq8_u32(const void *a, const void *b) {
    const acnh_u32u *pa = (const acnh_u32u *)a;
    const acnh_u32u *pb = (const acnh_u32u *)b;
    return ((pa[0] ^ pb[0]) | (pa[1] ^ pb[1])) == 0u;
}
static inline bool eq16_u32(const void *a, const void *b) {
    const acnh_u32u *pa = (const acnh_u32u *)a;
    const acnh_u32u *pb = (const acnh_u32u *)b;
    return ((pa[0] ^ pb[0]) | (pa[1] ^ pb[1]) | (pa[2] ^ pb[2]) | (pa[3] ^ pb[3])) == 0u;
}
static inline bool eq_u32n(const void *a, const void *b, uint32_t nwords) {
    const acnh_u32u *pa = (const acnh_u32u *)a;
    const acnh_u32u *pb = (const acnh_u32u *)b;
    for (uint32_t i = 0u; i < nwords; i++) {
        if (pa[i] != pb[i]) return false;
    }
    return true;
}

// ================================================================== Outlined cold replay_list handlers
static __attribute__((noinline)) void handle_bind_vertex_stream(const CmdRec1 *r) {
    int n = (int)r->x[0];
    if (n < 0)  n = 0;
    if (n > 16) n = 16;
    const uint8_t *extra = (const uint8_t *)r + sizeof(CmdRec1);
    if (n == s_st.nstream && (n == 0 || eq_u32n(s_st.streams, extra, (uint32_t)n * 2u))) {
        return;
    }
    int old_n = s_st.nstream;
    int max_n = (n > old_n) ? n : old_n;
    const uint32_t (*ns)[2] = (const uint32_t (*)[2])extra;
    bool div_changed = false;
    uint32_t stride_changed_mask = 0u;
    for (int s = 0; s < max_n; s++) {
        uint32_t new_stride = (s < n)     ? ns[s][0] : 0u;
        uint32_t new_div    = (s < n)     ? ns[s][1] : 0u;
        uint32_t old_stride = (s < old_n) ? s_st.streams[s][0] : 0u;
        uint32_t old_div    = (s < old_n) ? s_st.streams[s][1] : 0u;
        if (new_div != old_div) div_changed = true;
        if (new_stride != old_stride || s >= old_n || s >= n) {
            stride_changed_mask |= (1u << s);
        }
    }
    s_st.nstream = n;
    if (n > 0) memcpy(s_st.streams, extra, (size_t)n * 8u);
    if (div_changed) {
        s_st.dirty_flags |= DIRTY_FETCH;
    } else if (stride_changed_mask) {
        // Only strides changed (divisors unchanged): update stride + swap_sig without DIRTY_FETCH!
        const StreamSwapInfo *cs = s_st.cur_stream_swap;
        uint16_t swap_mask = s_st.cur_swap_streams_mask;
        uint32_t m = stride_changed_mask;
        while (m) {
            int s = __builtin_ctz(m);
            m &= m - 1u;
            uint32_t new_stride = (s < n) ? s_st.streams[s][0] : 0u;
            uint64_t new_sig    = 0ull;
            if (!g_gx2_is_real_wiiu && cs && ((swap_mask >> s) & 1u)) {
                new_sig = stream_swap_sig_mix(cs[s].swap_sig, new_stride);
            }
            if (s_st.cur_stream_stride[s] != new_stride ||
                s_st.cur_stream_swap_sig[s] != new_sig) {
                s_st.cur_stream_stride[s]   = new_stride;
                s_st.cur_stream_swap_sig[s] = new_sig;
                s_st.dirty_vbo_mask        |= (1u << s);
            }
        }
    }
}

// Wave Q1/Q4 C4: Early mid-frame progressive GX2Flush() pacing (NEVER GX2DrawDone!):
// kicks Latte early (p_delta>=12 && d_delta>=20, or p_delta>=8 && d_delta>=16 && dt>=4ms,
// or first-flush d_delta>=64 / subsequent d_delta>=256, max 3/frame) so Airport (~90 draws)
// and Island overlap Latte with Core 0 from ~3-4 ms into the frame while throttling clock reads!
static inline void maybe_emit_mid_frame_flush(void) {
    if (__builtin_expect(s_st.mid_flush_count >= 3u, 0)) return;
    uint32_t d_delta = g_gx2.frame_draws  - s_st.mid_flush_last_draws;
    uint32_t p_delta = g_gx2.frame_passes - s_st.mid_flush_last_passes;
    bool trigger = (d_delta >= 256u ||
                    (p_delta >= 12u && d_delta >= 20u) ||
                    (s_st.mid_flush_count == 0u && d_delta >= 64u));
    uint64_t now = 0ull;
    if (!trigger && p_delta >= 8u && d_delta >= 16u) {
        now = wiiu_time_ns();
        if (s_st.mid_flush_last_ns == 0ull) {
            s_st.mid_flush_last_ns = now;
        } else if (now >= s_st.mid_flush_last_ns &&
                   (now - s_st.mid_flush_last_ns) >= 4000000ull) {
            trigger = true;
        }
    }
    if (__builtin_expect(trigger, 0)) {
        gx2_replay_flush_staged_cpu_to_gpu();
        GX2Flush();
        if (now == 0ull) now = wiiu_time_ns();
        if (g_gx2.t_first_flush_ns == 0ull) {
            g_gx2.t_first_flush_ns = now;
        }
        g_gx2.frame_flushes++;
        g_gx2.total_flushes++;
        s_st.mid_flush_count++;
        s_st.mid_flush_last_draws  = g_gx2.frame_draws;
        s_st.mid_flush_last_passes = g_gx2.frame_passes;
        s_st.mid_flush_last_ns     = now;
    }
}

// Wave Q9 + Wave Q10 G4: On scenes < 350 draws/f (Airport ~80d / CharaMake ~120d / Interior / light Plaza),
// keep the 1st early Latte kick (mid_flush_count == 0) while capping mid-frame GX2Flush() to 1/frame
// so we overlap Latte early without fragmenting uinv to 15-17/f!
static inline void maybe_emit_mid_frame_flush_paced(void) {
    if (__builtin_expect(g_gx2.last_frame_draws > 0u &&
                         g_gx2.last_frame_draws < 350u &&
                         g_gx2.frame_draws < 350u &&
                         s_st.mid_flush_count >= 1u, 0)) {
        return;
    }
    maybe_emit_mid_frame_flush();
}

// Wave J P3.2a: Shared 16-slot direct-mapped Pass-RT CB/DB resolver (used by both
// ensure_pending_rt_bound_cold() and handle_clear_texture() to avoid cross-TU gx2_tex_ensure_* calls).
static inline GX2ColorBuffer *pass_rt_resolve_color_cached(NvnTexture *t, uint8_t has_v,
                                                           const NvnTextureView *view,
                                                           Gx2TexBackend **out_be) {
    GX2ColorBuffer *cb = NULL;
    uint32_t vh   = pass_rt_view_hash(has_v, has_v ? view : NULL);
    uint32_t slot = pass_rt_cache_slot(t, vh);
    PassRtCbCacheEntry *ce = &s_pass_rt_cb_cache[slot];
    Gx2TexBackend *cb_b = (Gx2TexBackend *)t->backend;
    if (__builtin_expect(cb_b != NULL &&
                         ce->gen == s_pass_rt_cache_gen && ce->tex == t &&
                         ce->has_view == has_v && ce->view_hash == vh &&
                         ce->surf_gen == cb_b->surf_gen &&
                         cb_b->has_cb && !cb_b->is_depth && cb_b->is_rt &&
                         (cb_b->fast_flags & (GX2_TEX_FF_NOT_READY | GX2_TEX_FF_DIRTY_UPLOAD)) == 0u &&
                         (cb_b->tex.surface.use & GX2_SURFACE_USE_COLOR_BUFFER) != 0u &&
                         ce->cb != NULL && ce->cb->surface.image == cb_b->tex.surface.image &&
                         (!has_v || memcmp(&ce->view, view, sizeof(NvnTextureView)) == 0), 1)) {
        uint32_t mip   = (has_v && (view->setmask & 1u)) ? view->base_level : 0u;
        uint32_t slice = (has_v && (view->setmask & 2u)) ? view->min_layer  : 0u;
        uint32_t nsl   = (has_v && (view->setmask & 2u) && view->num_layers) ? view->num_layers : 1u;
        if (__builtin_expect(ce->cb->viewMip == mip && ce->cb->viewFirstSlice == slice &&
                             ce->cb->viewNumSlices == nsl && ce->cb->surface.format == ce->cb_fmt, 1)) {
            cb = ce->cb;
            if (__builtin_expect(cb_b->last_used_frame != g_gx2.frame_count, 0)) {
                cb_b->last_used_frame = g_gx2.frame_count;
                cb_b->last_used_ts    = g_gx2.submit_ts_cache;
            }
            cb_b->gpu_owned = true;
        }
    }
    if (!cb) {
        cb   = gx2_tex_ensure_color_target(t, has_v ? view : NULL);
        cb_b = (Gx2TexBackend *)t->backend;
        if (cb && cb_b) {
            ce->gen       = s_pass_rt_cache_gen;
            ce->tex       = t;
            ce->view_hash = vh;
            ce->has_view  = has_v;
            if (has_v) ce->view = *view;
            ce->surf_gen  = cb_b->surf_gen;
            ce->cb_fmt    = cb->surface.format;
            ce->cb        = cb;
        }
    }
    if (out_be) *out_be = cb_b;
    return cb;
}

static inline GX2DepthBuffer *pass_rt_resolve_depth_cached(NvnTexture *dt, uint8_t has_dv,
                                                           const NvnTextureView *dview,
                                                           Gx2TexBackend **out_be) {
    GX2DepthBuffer *db = NULL;
    Gx2TexBackend *db_b = (Gx2TexBackend *)dt->backend;
    uint32_t vh   = pass_rt_view_hash(has_dv, has_dv ? dview : NULL);
    uint32_t slot = pass_rt_cache_slot(dt, vh);
    PassRtDbCacheEntry *de = &s_pass_rt_db_cache[slot];
    if (__builtin_expect(db_b != NULL &&
                         de->gen == s_pass_rt_cache_gen && de->tex == dt &&
                         de->has_view == has_dv && de->view_hash == vh &&
                         de->surf_gen == db_b->surf_gen &&
                         db_b->has_db && db_b->is_rt &&
                         (db_b->fast_flags & (GX2_TEX_FF_NOT_READY | GX2_TEX_FF_DIRTY_UPLOAD)) == 0u &&
                         de->db != NULL && de->db->surface.image == db_b->tex.surface.image &&
                         (!has_dv || memcmp(&de->view, dview, sizeof(NvnTextureView)) == 0), 1)) {
        uint32_t mip   = (has_dv && (dview->setmask & 1u)) ? dview->base_level : 0u;
        uint32_t slice = (has_dv && (dview->setmask & 2u)) ? dview->min_layer  : 0u;
        uint32_t nsl   = (has_dv && (dview->setmask & 2u) && dview->num_layers) ? dview->num_layers : 1u;
        if (__builtin_expect(de->db->viewMip == mip && de->db->viewFirstSlice == slice &&
                             de->db->viewNumSlices == nsl, 1)) {
            db = de->db;
            if (__builtin_expect(db_b->last_used_frame != g_gx2.frame_count, 0)) {
                db_b->last_used_frame = g_gx2.frame_count;
                db_b->last_used_ts    = g_gx2.submit_ts_cache;
            }
            db_b->gpu_owned = true;
        }
    }
    if (!db) {
        db   = gx2_tex_ensure_depth_target(dt, has_dv ? dview : NULL);
        db_b = (Gx2TexBackend *)dt->backend;
        if (db && db_b) {
            de->gen       = s_pass_rt_cache_gen;
            de->tex       = dt;
            de->view_hash = vh;
            de->has_view  = has_dv;
            if (has_dv) de->view = *dview;
            de->surf_gen  = db_b->surf_gen;
            de->db        = db;
        }
    }
    if (out_be) *out_be = db_b;
    return db;
}

// R1: Lazy RT resolution (deferred from CMD_SET_RENDER_TARGETS until first clear or draw of the pass,
// completely skipping zero-draw passes!) + 16-slot direct-mapped Pass-RT cache bypassing cross-TU calls
// & avoiding 168B/184B struct copies when surf_gen matches and !dirty_upload!
static __attribute__((noinline)) void ensure_pending_rt_bound_cold(void) {
    if (!s_st.pending_rt_bind) return;
#if GX2_PROF
    uint64_t _tr0 = prof_now();
#endif
    s_st.pending_rt_bind = false;
    const NvnRtRec *rt     = &s_st.pending_rt_rec;
    int             n      = s_st.pending_rt_count;
    const uint8_t  *next_p = s_st.pending_rt_next_p;
    s_st.pending_rt_next_p = NULL;

    // Wave Q11 1C: Defer DynamicTextureAllocator alias tracking until a pass actually clears or draws
    // (empty draws==0 passes never write to their RTs and skip pass_throttle_note_rt completely!).
    if (__builtin_expect(s_pass_throttle_active_count != 0u ||
                         (s_clut_throttle.active && !s_clut_throttle.aliased), 0)) {
        for (int i = 0; i < n && i < 8; i++) {
            if (rt->tex[i]) pass_throttle_note_rt(rt->tex[i], false);
        }
        if (rt->depth) pass_throttle_note_rt(rt->depth, true);
    }

    float rt_drs = (!s_st.pass_throttled && rt_is_drs_3d_scene(rt, n, next_p))
                 ? g_gx2.frame_drs_scale : 1.0f;
    s_st.cur_rt_drs_x = rt_drs;
    s_st.cur_rt_drs_y = rt_drs;
    // Wave J P3.2b: Patch DRS scale on any color/depth clears deferred before RT bind resolved!
    if (__builtin_expect(s_st.pending_clr_cb_mask != 0u, 0)) {
        for (int i = 0; i < n && i < 8; i++) {
            if (s_st.pending_clr_cb_mask & (uint8_t)(1u << i)) {
                s_st.pending_clr_cb_drs_x[i] = rt_drs;
                s_st.pending_clr_cb_drs_y[i] = rt_drs;
            }
        }
    }
    if (__builtin_expect(s_st.pending_clr_db, 0)) {
        s_st.pending_clr_db_drs_x = rt_drs;
        s_st.pending_clr_db_drs_y = rt_drs;
    }

    int prev_rt_count = s_st.rt_count;
    s_st.rt_count = n;
    bool any_rt = false;
    bool hw_match = !g_gx2.ctx_dirty;
    uint8_t new_rt_mask = 0u;
    GX2ColorBuffer *first_cb = NULL;
    for (int i = 0; i < n; i++) {
        NvnTexture *t   = rt->tex[i];
        uint8_t has_v   = rt->has_view[i];
        s_st.rt_color[i]     = t;
        s_st.rt_has_cview[i] = has_v;
        if (has_v) s_st.rt_cview[i] = rt->views[i];
        if (!t) {
            s_st.bound_cb[i]      = NULL;
            s_st.bound_cb_sgen[i] = 0u;
            continue;
        }
        Gx2TexBackend *cb_b = NULL;
        GX2ColorBuffer *cb = pass_rt_resolve_color_cached(t, has_v, has_v ? &rt->views[i] : NULL, &cb_b);
        if (cb) {
            // Avoid 168B struct copy unless OOM view fallback aliased an earlier MRT slot!
            bool aliased = false;
            for (int j = 0; j < i; j++) {
                if (s_st.bound_cb[j] == cb) { aliased = true; break; }
            }
            GX2ColorBuffer *bound_i;
            if (__builtin_expect(aliased, 0)) {
                s_st.bound_cb_val[i] = *cb;
                bound_i              = &s_st.bound_cb_val[i];
            } else {
                bound_i              = cb;
            }
            s_st.bound_cb[i]      = bound_i;
            s_st.bound_cb_sgen[i] = cb_b ? cb_b->surf_gen : 0u;
            any_rt = true;
            new_rt_mask |= (uint8_t)(1u << i);
            if (!first_cb) first_cb = bound_i;
            if (hw_match && (!s_st.last_hw_cb_valid[i] || !gx2_cb_same(&s_st.last_hw_cb[i], bound_i))) {
                hw_match = false;
            }
            if (cb_b && cb_b->needs_initial_clear) {
                s_st.pass_need_init_clear = true;
            }
        } else {
            s_st.bound_cb[i]      = NULL;
            s_st.bound_cb_sgen[i] = 0u;
        }
    }
    for (int i = n; i < prev_rt_count && i < 8; i++) {
        s_st.rt_color[i]      = NULL;
        s_st.rt_has_cview[i]  = 0;
        s_st.bound_cb[i]      = NULL;
        s_st.bound_cb_sgen[i] = 0u;
    }
    {
        NvnTexture *dt = rt->depth;
        uint8_t has_dv = rt->has_dview;
        s_st.rt_depth     = dt;
        s_st.rt_has_dview = has_dv;
        if (has_dv) s_st.rt_dview = rt->dview;
        GX2DepthBuffer *db = NULL;
        Gx2TexBackend *db_b = NULL;
        if (dt) {
            db = pass_rt_resolve_depth_cached(dt, has_dv, has_dv ? &rt->dview : NULL, &db_b);
        }
        if (db) {
            // Direct pointer bind avoids 184B GX2DepthBuffer copy on every pass!
            s_st.bound_db      = db;
            s_st.bound_db_sgen = db_b ? db_b->surf_gen : 0u;
            any_rt = true;
            if (db_b && db_b->needs_initial_clear) {
                s_st.pass_need_init_clear = true;
            }
        } else {
            s_st.bound_db      = NULL;
            s_st.bound_db_sgen = 0u;
        }
    }
    s_st.has_any_rt = any_rt;
    if (s_st.pass_clr_cb_mask != 0u) {
        if (n < 8) {
            s_st.pass_clr_cb_mask &= (uint8_t)((1u << n) - 1u);
        }
        for (int i = 0; i < n; i++) {
            uint8_t bit = (uint8_t)(1u << i);
            if ((s_st.pass_clr_cb_mask & bit) != 0u) {
                if (!s_st.bound_cb[i] ||
                    s_st.pass_clr_cb_drs_x[i] != rt_drs ||
                    s_st.pass_clr_cb_drs_y[i] != rt_drs ||
                    !gx2_cb_same(&s_st.pass_clr_cb[i], s_st.bound_cb[i])) {
                    s_st.pass_clr_cb_mask &= (uint8_t)~bit;
                }
            }
        }
    }
    if (s_st.pass_clr_db_valid) {
        if (!s_st.bound_db ||
            s_st.pass_clr_db_drs_x != rt_drs ||
            s_st.pass_clr_db_drs_y != rt_drs ||
            !gx2_db_same(&s_st.pass_clr_db, s_st.bound_db)) {
            s_st.pass_clr_db_valid = false;
        }
    }
    s_st.pass_db_marked_dirty = (s_st.bound_db == NULL);
    s_st.pass_is_win_rt       = (s_st.rt_color[0] && (s_st.rt_color[0]->flags & NVN_TEX_HOST_WINDOW) != 0u);
    if (any_rt) {
        // Wave Q8 Cut 6 + Q11 1C: Fused CB hw_match + DB hw_match skips targets_dirty when HW already matches!
        if (hw_match) {
            GX2DepthBuffer *want_db = s_st.bound_db ? s_st.bound_db : &g_gx2.tv_db;
            if (!s_st.last_hw_db_valid || !gx2_db_same(&s_st.last_hw_db, want_db)) {
                hw_match = false;
            }
        }
        if (!hw_match) {
            s_st.targets_dirty = true;
        }
        bool new_has_depth   = (s_st.bound_db != NULL);
        bool new_has_stencil = (new_has_depth && s_st.rt_depth && nvn_format_has_stencil(s_st.rt_depth->format));
        uint32_t new_rt_w = GX2_TV_WIDTH, new_rt_h = GX2_TV_HEIGHT;
        if (first_cb) {
            new_rt_w = first_cb->surface.width  >> first_cb->viewMip;
            new_rt_h = first_cb->surface.height >> first_cb->viewMip;
        } else if (s_st.bound_db) {
            new_rt_w = s_st.bound_db->surface.width  >> s_st.bound_db->viewMip;
            new_rt_h = s_st.bound_db->surface.height >> s_st.bound_db->viewMip;
        }
        if (!new_rt_w) new_rt_w = 1u;
        if (!new_rt_h) new_rt_h = 1u;

        if (new_rt_mask != s_st.last_active_rt_mask) {
            s_st.dirty_flags     |= DIRTY_FF_CMASK | DIRTY_FF_BLEND;
            s_st.dirty_blend_mask = 0xFFu;
        }
        if (new_has_depth != s_st.last_has_depth || new_has_stencil != s_st.last_has_stencil) {
            s_st.dirty_flags |= DIRTY_FF_DS;
        }
        if (new_rt_w != s_st.last_rt_w || new_rt_h != s_st.last_rt_h ||
            rt_drs != s_st.last_rt_drs_x || rt_drs != s_st.last_rt_drs_y) {
            s_st.dirty_flags |= DIRTY_VP_SCISSOR;
        }
        s_st.last_active_rt_mask = new_rt_mask;
        s_st.last_has_depth      = new_has_depth;
        s_st.last_has_stencil    = new_has_stencil;
        s_st.last_rt_w           = new_rt_w;
        s_st.last_rt_h           = new_rt_h;
        s_st.last_rt_drs_x       = rt_drs;
        s_st.last_rt_drs_y       = rt_drs;
    }
    refresh_tex_mut_gen();
    sync_draw_slow_flags();
#if GX2_PROF
    s_prof.rt_ns += prof_now() - _tr0;
#endif
}

// Wave Q5 C4: Zero-stack exact comparison of an incoming CMD_SET_RENDER_TARGETS record against
// the currently-pending RT state (or empty RT state) to coalesce consecutive identical RT binds
// with no intervening draw, sample, or clear.
static inline bool rt_cmd_matches_pending(const uint8_t *rec, uint32_t rec_size, bool check_pending) {
    if (rec_size < (uint32_t)sizeof(CmdRtRec)) return false;
    const CmdRtRec *rh = (const CmdRtRec *)rec;
    uint32_t n = rh->n_color;
    if (n > 8u) n = 8u;
    uint32_t has_d = rh->has_depth ? 1u : 0u;
    if (!check_pending) {
        return (n == 0u && has_d == 0u);
    }
    if ((int)n != s_st.pending_rt_count) return false;
    if (n == 8u) return false; // preserve ColorCorrection 3D LUT pass_throttle_evaluate next_p peek
    uint16_t vmask     = rh->view_mask;
    uint32_t n_ptrs    = n + has_d;
    uint32_t ptr_bytes = n_ptrs * (uint32_t)sizeof(NvnTexture *);
    uint32_t views_off = (ptr_bytes + 3u) & ~3u;
    uint32_t n_views   = 0u;
    if (vmask != 0u) {
        uint32_t cm = (uint32_t)vmask & ((1u << n) - 1u);
        n_views = (uint32_t)__builtin_popcount(cm);
        if (has_d && (vmask & (1u << 8))) n_views++;
    }
    uint32_t need = (uint32_t)sizeof(CmdRtRec) + views_off + n_views * (uint32_t)sizeof(NvnTextureView);
    if (need > rec_size) return false;
    const uint8_t *payload = rec + sizeof(CmdRtRec);
    for (uint32_t i = 0u; i < n; i++) {
        NvnTexture *t;
        memcpy(&t, payload + i * sizeof(NvnTexture *), sizeof(NvnTexture *));
        if (t != s_st.pending_rt_rec.tex[i]) return false;
        uint8_t hv = (vmask & (1u << i)) ? 1u : 0u;
        if (hv != s_st.pending_rt_rec.has_view[i]) return false;
    }
    NvnTexture *dt = NULL;
    if (has_d) {
        memcpy(&dt, payload + n * sizeof(NvnTexture *), sizeof(NvnTexture *));
    }
    if (dt != s_st.pending_rt_rec.depth) return false;
    uint8_t hdv = (has_d && (vmask & (1u << 8))) ? 1u : 0u;
    if (hdv != s_st.pending_rt_rec.has_dview) return false;
    if (vmask != 0u) {
        const uint8_t *vp = payload + views_off;
        uint32_t vi = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            if (vmask & (1u << i)) {
                if (memcmp(&s_st.pending_rt_rec.views[i], vp + vi * sizeof(NvnTextureView),
                           sizeof(NvnTextureView)) != 0) {
                    return false;
                }
                vi++;
            }
        }
        if (has_d && (vmask & (1u << 8))) {
            if (memcmp(&s_st.pending_rt_rec.dview, vp + vi * sizeof(NvnTextureView),
                       sizeof(NvnTextureView)) != 0) {
                return false;
            }
        }
    }
    return true;
}

#ifdef __WIIU__
static __attribute__((noinline)) bool flush_pending_clear_only_pass_before_rt_switch(void);
#endif

static __attribute__((noinline)) void handle_set_render_targets(const CmdHdr *h, const uint8_t *p) {
#if GX2_PROF
    uint64_t _tr0      = prof_now();
    uint64_t _sub_rt0  = s_prof.rt_ns;
    uint64_t _sub_clr0 = s_prof.clear_ns;
#endif
    // Wave Q5 C4: Coalesce consecutive CMD_SET_RENDER_TARGETS binding identical CB/DB views
    // with no intervening draw, sample, clear, or pending texture upload.
    if (__builtin_expect(!s_st.pass_has_draw && !s_st.pass_drew_any && !s_st.pass_throttled &&
                         s_st.pending_clr_cb_mask == 0u && !s_st.pending_clr_db &&
                         s_st.pass_clr_cb_mask == 0u && !s_st.pass_clr_db_valid &&
                         g_gx2_pending_uploads == 0u &&
                         (s_st.pending_rt_bind || (!s_st.has_any_rt && !g_gx2.in_render_pass)) &&
                         rt_cmd_matches_pending(p, h->size, s_st.pending_rt_bind), 0)) {
        if (s_st.pending_rt_bind) {
            s_st.pending_rt_next_p = (h->size >= sizeof(CmdRtRec)) ? (p + h->size) : NULL;
        }
#if GX2_PROF
        prof_add_excl_rt_clr(&s_prof.rt_ns, _tr0, _sub_rt0, _sub_clr0);
#endif
        return;
    }

    // Wave Q11 1C + Q13: Skip gx2_replay_end_active_pass() completely on zero-draw empty passes,
    // and directly elide/flush zero-draw clear-only passes WITHOUT binding full MRT/depth state via
    // ensure_pending_rt_bound_cold() (prevents 8 zero-draw mip/PostFX passes from paying rt+clr tax!).
    bool prev_in_pass = g_gx2.in_render_pass;
    if (__builtin_expect(prev_in_pass || s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db, 1)) {
#ifdef __WIIU__
        bool handled_clr_only = false;
        if (!prev_in_pass && s_st.pending_rt_bind && !s_st.pass_has_draw &&
            (s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db)) {
            handled_clr_only = flush_pending_clear_only_pass_before_rt_switch();
        }
        if (!handled_clr_only)
#endif
        {
            gx2_replay_end_active_pass();
            if (prev_in_pass) {
                maybe_emit_mid_frame_flush_paced();
            }
        }
    } else {
        s_st.pending_rt_bind   = false;
        s_st.pending_rt_next_p = NULL;
        s_st.targets_dirty     = false;
        s_st.pass_drs_applied  = false;
    }
    if (__builtin_expect(g_gx2_pending_uploads != 0u, 0)) {
        upd_ubo_flush_dirty();
        gx2_replay_flush_staged_cpu_to_gpu();
        gx2_tex_flush_pending_uploads();
    }

    // Wave T2: Always clear any prior pending RT bind before replacing pending_rt_rec so a
    // failed unpack or clean-elided materialize_pending_clears() never leaks an old pending RT.
    s_st.pending_rt_bind   = false;
    s_st.pending_rt_next_p = NULL;
    int n = 0;
    if (!nvn_rt_unpack(p, h->size, &s_st.pending_rt_rec, &n)) {
        sync_draw_slow_flags();
#if GX2_PROF
        prof_add_excl_rt_clr(&s_prof.rt_ns, _tr0, _sub_rt0, _sub_clr0);
#endif
        return;
    }
    const NvnRtRec *rt = &s_st.pending_rt_rec;
    const uint8_t *next_p = (h->size >= sizeof(CmdRtRec)) ? (p + h->size) : NULL;
    // R1 + Wave Q11 1C: Fast-gate pass_throttle_evaluate() strictly to throttled RT candidates
    // (8-MRT CLUT fmt=0x3f or square 300..512 fmt=0x29 envmaps); alias tracking for all other passes
    // runs lazily inside ensure_pending_rt_bound_cold() so empty draws==0 passes pay ZERO throttle cost!
    bool may_throttle = (n == 8 && rt->tex[0] && rt->tex[0]->format == 0x3Fu) ||
                        (n == 1 && rt->depth == NULL && rt->tex[0] &&
                         rt->tex[0]->format == 0x29u &&
                         rt->tex[0]->width == rt->tex[0]->height &&
                         rt->tex[0]->width >= 300u && rt->tex[0]->width <= 512u &&
                         rt->tex[0]->width != 360u);
    s_st.pass_throttled = __builtin_expect(may_throttle, 0) ? pass_throttle_evaluate(rt, n, next_p) : false;
    if (s_st.pass_has_draw || s_st.pass_throttled) {
        reset_pass_clear_tracking();
    }
    s_st.pass_has_draw        = false;
    s_st.pass_drew_any        = false;
    s_st.pass_cb_marked_dirty = false;
    s_st.pass_db_marked_dirty = false;
    s_st.pass_rt_dirty_done   = false;
    s_st.pass_is_win_rt       = false;
    s_st.pass_counted         = false;
    s_st.pass_drs_applied     = false;
    s_st.pass_need_init_clear = false;
    s_st.targets_dirty        = false;
    bool has_any_cand = (!s_st.pass_throttled && (n > 0 || s_st.pending_rt_rec.depth != NULL));
    if (has_any_cand) {
        s_st.pending_rt_count  = n;
        s_st.pending_rt_next_p = next_p;
        s_st.pending_rt_bind   = true;
        s_st.has_any_rt        = true;
    } else {
        int prev_rt_count = s_st.rt_count;
        s_st.rt_count = n;
        for (int i = 0; i < prev_rt_count && i < 8; i++) {
            s_st.rt_color[i]      = NULL;
            s_st.rt_has_cview[i]  = 0;
            s_st.bound_cb[i]      = NULL;
            s_st.bound_cb_sgen[i] = 0u;
        }
        s_st.rt_depth          = NULL;
        s_st.rt_has_dview      = 0;
        s_st.bound_db          = NULL;
        s_st.bound_db_sgen     = 0u;
        s_st.pending_rt_bind   = false;
        s_st.pending_rt_next_p = NULL;
        s_st.has_any_rt        = false;
    }
    sync_draw_slow_flags();
#if GX2_PROF
    prof_add_excl_rt_clr(&s_prof.rt_ns, _tr0, _sub_rt0, _sub_clr0);
#endif
}

static inline bool clear_cb_format_supported(GX2SurfaceFormat fmt) {
    switch (fmt) {
    case GX2_SURFACE_FORMAT_UNORM_R8:
    case GX2_SURFACE_FORMAT_UNORM_R8_G8:
    case GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8:
    case GX2_SURFACE_FORMAT_UNORM_R10_G10_B10_A2:
    case GX2_SURFACE_FORMAT_UNORM_R16:
    case GX2_SURFACE_FORMAT_UNORM_R16_G16:
    case GX2_SURFACE_FORMAT_UNORM_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10:
    case GX2_SURFACE_FORMAT_FLOAT_R16:
    case GX2_SURFACE_FORMAT_FLOAT_R16_G16:
    case GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16:
    case GX2_SURFACE_FORMAT_FLOAT_R32:
    case GX2_SURFACE_FORMAT_FLOAT_R32_G32:
    case GX2_SURFACE_FORMAT_FLOAT_R32_G32_B32_A32:
        return true;
    default:
        return false;
    }
}

static inline bool clear_db_format_supported(GX2SurfaceFormat fmt) {
    switch (fmt) {
    case GX2_SURFACE_FORMAT_UNORM_R16:
    case GX2_SURFACE_FORMAT_UNORM_R24_X8:
    case GX2_SURFACE_FORMAT_FLOAT_R32:
    case GX2_SURFACE_FORMAT_FLOAT_D24_S8:
    case GX2_SURFACE_FORMAT_FLOAT_X8_X24:
        return true;
    default:
        return false;
    }
}

static inline void clear_compute_eff_rect(uint32_t w, uint32_t h, uint32_t mip, bool apply_drs,
                                          float drs_x, float drs_y, uint32_t *out_w, uint32_t *out_h) {
    uint32_t rtw = (mip < 32u) ? (w >> mip) : 1u;
    uint32_t rth = (mip < 32u) ? (h >> mip) : 1u;
    if (!rtw) rtw = 1u;
    if (!rth) rth = 1u;
    uint32_t clw = rtw;
    uint32_t clh = rth;
    if (apply_drs && mip == 0u && (drs_x < 0.999f || drs_y < 0.999f)) {
        if (drs_x < 0.999f) {
            float fw = ceilf((float)rtw * (drs_x > 0.0f ? drs_x : 0.0f));
            clw = (fw < 1.0f) ? 1u : ((fw >= (float)rtw) ? rtw : (uint32_t)fw);
        }
        if (drs_y < 0.999f) {
            float fh = ceilf((float)rth * (drs_y > 0.0f ? drs_y : 0.0f));
            clh = (fh < 1.0f) ? 1u : ((fh >= (float)rth) ? rth : (uint32_t)fh);
        }
    }
    *out_w = clw;
    *out_h = clh;
}

// R2: 1-slot last_clear_ubo fast-hit before scanning clear_color_ubo_cache[16].
static inline uint8_t *clear_color_ubo_get(const uint32_t cbits[4], bool *out_used_ring) {
    *out_used_ring = false;
    if (__builtin_expect(s_st.last_clear_ubo_ptr != NULL &&
                         s_st.last_clear_ubo_bits[0] == cbits[0] &&
                         s_st.last_clear_ubo_bits[1] == cbits[1] &&
                         s_st.last_clear_ubo_bits[2] == cbits[2] &&
                         s_st.last_clear_ubo_bits[3] == cbits[3], 1)) {
        if (s_st.last_clear_ubo_idx >= 0 && (uint32_t)s_st.last_clear_ubo_idx < CLEAR_COLOR_UBO_CACHE_CAP) {
            s_st.clear_color_ubo_cache[s_st.last_clear_ubo_idx].last_frame = g_gx2.frame_count;
        }
        return s_st.last_clear_ubo_ptr;
    }
    uint8_t *ubo = NULL;
    if (s_st.clear_color_ubo_pool) {
        int free_slot  = -1;
        int evict_slot = -1;
        for (uint32_t i = 0u; i < CLEAR_COLOR_UBO_CACHE_CAP; i++) {
            ClearColorUboSlot *cs = &s_st.clear_color_ubo_cache[i];
            if (cs->used) {
                if (cs->bits[0] == cbits[0] && cs->bits[1] == cbits[1] &&
                    cs->bits[2] == cbits[2] && cs->bits[3] == cbits[3]) {
                    cs->last_frame = g_gx2.frame_count;
                    ubo = s_st.clear_color_ubo_pool + (size_t)i * 256u;
                    s_st.last_clear_ubo_idx     = (int8_t)i;
                    s_st.last_clear_ubo_ptr     = ubo;
                    memcpy(s_st.last_clear_ubo_bits, cbits, 16u);
                    break;
                }
                if (evict_slot < 0 && g_gx2.frame_count >= cs->last_frame + 3ull) {
                    evict_slot = (int)i;
                }
            } else if (free_slot < 0) {
                free_slot = (int)i;
            }
        }
        if (!ubo) {
            int pick = (free_slot >= 0) ? free_slot : evict_slot;
            if (pick >= 0) {
                ubo = s_st.clear_color_ubo_pool + (size_t)pick * 256u;
                if (s_st.last_clear_bound_ubo == ubo) {
                    s_st.last_clear_bound_ubo = NULL;
                }
                for (int k = 0; k < 4; k++) {
                    le_st32(ubo + k * 4, cbits[k]);
                }
                GX2Invalidate((GX2InvalidateMode)(GX2_INVALIDATE_MODE_CPU |
                                                  GX2_INVALIDATE_MODE_UNIFORM_BLOCK),
                              ubo, 256u);
                ClearColorUboSlot *cs = &s_st.clear_color_ubo_cache[pick];
                cs->used       = true;
                cs->bits[0]    = cbits[0];
                cs->bits[1]    = cbits[1];
                cs->bits[2]    = cbits[2];
                cs->bits[3]    = cbits[3];
                cs->last_frame = g_gx2.frame_count;
                s_st.last_clear_ubo_idx = (int8_t)pick;
                s_st.last_clear_ubo_ptr = ubo;
                memcpy(s_st.last_clear_ubo_bits, cbits, 16u);
            }
        }
    }
    if (!ubo) {
        ubo = ubo_ring_alloc_fast(256u, GX2_UNIFORM_BLOCK_ALIGNMENT);
        if (!ubo) return NULL;
        for (int k = 0; k < 4; k++) {
            le_st32(ubo + k * 4, cbits[k]);
        }
        ubo_ring_mark_dirty(ubo, 256u, GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
        *out_used_ring = true;
    }
    return ubo;
}

// R2 + Wave Q8 Cut 3 + Wave Q9: Skip invariant GX2 calls on consecutive fullscreen-tri clears;
// bind ClearUbo on PS bank 14 and cas_vbo on VBO slot 15 so clears NEVER clobber
// game UBO slot 0 or game VBO slot 0, preserve last_clear_bound_ubo across game draws,
// and return ONLY the FF dirty bits actually mutated!
static inline uint32_t clear_pipeline_emit_invariant(const Gx2ShaderProg *csp, const void *ubo, bool used_ring) {
    uint32_t mutated_ff = 0u;
    if (!s_st.in_clear_pipeline) {
#ifdef __WIIU__
        // Wave Q10 G4: Fullscreen clear triangle has cull=NONE, mode=TRIANGLE, offset=OFF, and
        // does not read gl_FrontFacing; skip GX2SetPolygonControl when HW already matches
        // (cull_front=0, cull_back=0, pm=TRIANGLE, po_en=0), preserving HW front-face untouched!
        uint32_t clr_poly_nom = ((uint32_t)GX2_POLYGON_MODE_TRIANGLE << 3);
        if (!s_st.last_hw_poly_valid || (s_st.last_hw_poly & ~1u) != clr_poly_nom) {
            uint32_t clr_poly = ((uint32_t)GX2_FRONT_FACE_CCW & 1u) | clr_poly_nom;
            GX2SetPolygonControl(GX2_FRONT_FACE_CCW, GX2_DISABLE, GX2_DISABLE, GX2_DISABLE,
                                 GX2_POLYGON_MODE_TRIANGLE, GX2_POLYGON_MODE_TRIANGLE,
                                 GX2_DISABLE, GX2_DISABLE, GX2_DISABLE);
            s_st.last_hw_poly       = clr_poly;
            s_st.last_hw_poly_valid = true;
            mutated_ff |= DIRTY_FF_POLY;
        }
        if (!s_st.last_hw_atest_valid || s_st.last_hw_atest != 0u) {
            GX2SetAlphaTest(GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
            s_st.last_hw_atest       = 0u;
            s_st.last_hw_aref        = 0.0f;
            s_st.last_hw_atest_valid = true;
            mutated_ff |= DIRTY_FF_ATEST;
        }
        GX2SetFetchShader(gx2_fetch_shader_get_clear_tri());
        if (!s_st.clear_vbo15_bound || s_st.last_vbo[15].ptr != NULL) {
            GX2SetAttribBuffer(15u, 12u * sizeof(float), 4u * sizeof(float), g_gx2.cas_vbo);
            s_st.clear_vbo15_bound = true;
        }
#else
        GX2SetPolygonControl(GX2_FRONT_FACE_CCW, GX2_DISABLE, GX2_DISABLE, GX2_DISABLE,
                             GX2_POLYGON_MODE_TRIANGLE, GX2_POLYGON_MODE_TRIANGLE,
                             GX2_DISABLE, GX2_DISABLE, GX2_DISABLE);
        mutated_ff |= DIRTY_FF_POLY;
        GX2SetAlphaTest(GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
        mutated_ff |= DIRTY_FF_ATEST;
        GX2SetFetchShader(gx2_fetch_shader_get_fs_tri());
        GX2SetAttribBuffer(15u, 12u * sizeof(float), 4u * sizeof(float), g_gx2.cas_vbo);
#endif
        GX2SetVertexShader(csp->vs);
        GX2SetPixelShader(csp->ps);
        s_st.in_clear_pipeline = true;
    }
    if (used_ring || s_st.last_clear_bound_ubo != ubo || s_st.last_ubo[1][14].ptr != NULL) {
        GX2SetPixelUniformBlock(14u, 256u, (void *)ubo);
        s_st.last_clear_bound_ubo = used_ring ? NULL : ubo;
    }
    return mutated_ff;
}

static inline void clear_tri_mark_dirty_post(uint32_t mutated_ff) {
    // Wave Q8 Cut 3 + Wave Q10 G4: Mark ONLY the GX2 pipeline & FF registers actually mutated;
    // g_gx2.ctx_dirty stays FALSE! Clear shaders use PS UBO bank 14 and VBO slot 15 (leaving
    // game UBO slot 0, VBO slot 0, last_resolved_fs, and exact FF/VP/scissor shadow caches intact!).
    // Every GX2Set* in try_fast_tri_clear_* / clear_pipeline_emit_invariant updates its exact HW
    // shadow cache and sets its corresponding DIRTY_FF_* bit in mutated_ff (including DIRTY_FF_POLY
    // whenever GX2SetPolygonControl ran so FRONT_FACE_ENA=0x780 & culling are 100% preserved!).
#ifndef __WIIU__
    s_st.vp_cached                = false;
    s_st.scissor_cached           = false;
    s_st.last_hw_ds_only_valid    = false;
    s_st.last_hw_atest_valid      = false;
    s_st.last_hw_color_ctrl_valid = false;
    s_st.last_hw_cmask_valid      = false;
    s_st.last_hw_poly_valid       = false;
#endif
    s_st.last_fs                  = NULL;
    s_st.last_vs                  = NULL;
    s_st.last_ps                  = NULL;
    s_st.last_vbo[15].ptr         = NULL;
    s_st.last_vbo[15].guest_addr  = 0ull;
    s_st.last_vbo_live_mask      &= (uint16_t)~(1u << 15);
    s_st.last_vbo_noncoh_mask    &= (uint16_t)~(1u << 15);
    s_st.dirty_vbo_mask          |= (1u << 15);
    s_st.last_ubo[1][14].ptr       = NULL;
    s_st.last_ubo[1][14].size      = 0u;
    s_st.last_ubo[1][14].guest_src = NULL;
    s_st.last_ubo[1][14].guest_sz  = 0u;
    s_st.last_ubo_live_mask[1]    &= (uint16_t)~(1u << 14);
    s_st.last_ubo_noncoh_mask[1]  &= (uint16_t)~(1u << 14);
    // Preserve s_st.last_bound_sp so same_sp fast-path survives across clears!
    const Gx2ShaderProg *lsp = s_st.last_bound_sp;
    if (lsp && lsp->has_pak_meta && !lsp->is_fallback) {
        bool clobbered_cb01 = false;
        uint32_t ccnt = lsp->cbuf_cnt[1];
        for (uint32_t ci = 0u; ci < ccnt; ci++) {
            if (lsp->cbuf_bind[1][ci] == 14u) {
                uint8_t ck = lsp->cbuf_k[1][ci];
                if (ck >= 3u) {
                    uint32_t ubo_idx = (uint32_t)(ck - 3u);
                    if (ubo_idx < 32u) s_st.dirty_ubo_mask[1] |= (1u << ubo_idx);
                } else {
                    clobbered_cb01 = true;
                }
            }
        }
        if (lsp->pak.fs_rscale_bind == 14u) {
            s_st.last_rscale_x = -1.0f;
        }
        if (clobbered_cb01) {
            s_st.last_bound_sp = NULL;
        }
    }
    s_st.dirty_flags |= DIRTY_VP_SCISSOR | DIRTY_SHADER_BIND | mutated_ff;
}

// Fullscreen-triangle clear shader replacing GX2ClearColor for single-slice non-integer
// color formats (including mip > 0 and single-slice window RTs): eliminates Latte SQ pipeline
// drains + 41.2 KiB GX2SetContextState restores!
static __attribute__((noinline)) bool try_fast_tri_clear_color(GX2ColorBuffer *cb, int rt_idx,
                                                               const float col[4], uint32_t cmask,
                                                               bool is_window_rt,
                                                               float drs_x, float drs_y) {
    if (!cb || !g_gx2.cas_vbo) return false;
    if (cb->surface.aa != GX2_AA_MODE1X ||
        cb->viewFirstSlice != 0u || cb->viewNumSlices > 1u ||
        (cb->viewMip > 0u && !cb->surface.mipmaps)) {
        return false;
    }
    if (!clear_cb_format_supported(cb->surface.format)) return false;
    Gx2ShaderProg *csp = gx2_shader_get_clear_color();
    if (!csp || !csp->vs || !csp->ps) return false;

    uint32_t cbits[4];
    memcpy(cbits, col, 16u);
    bool used_ring = false;
    uint8_t *ubo = clear_color_ubo_get(cbits, &used_ring);
    if (!ubo) return false;

    if (g_gx2.ctx_dirty) {
        gx2_restore_context_state();
        s_st.last_gpr_tier            = 0;
        clear_pipeline_leave();
        memset(s_st.last_hw_cb_valid, 0, sizeof s_st.last_hw_cb_valid);
        s_st.last_hw_db_valid         = false;
        s_st.vp_cached                = false;
        s_st.scissor_cached           = false;
        s_st.last_hw_ds_only_valid    = false;
        s_st.last_hw_poly_valid       = false;
        s_st.last_hw_atest_valid      = false;
        s_st.last_hw_color_ctrl_valid = false;
        s_st.last_hw_cmask_valid      = false;
#ifdef __WIIU__
        s_st.clear_vbo15_bound        = false;
#endif
        s_st.last_clear_bound_ubo     = NULL;
        if (s_st.rt_count > 1) s_st.targets_dirty = true;
    } else if (s_st.last_gpr_tier != 0) {
        gx2_set_default_shader_mode();
        s_st.last_gpr_tier        = 0;
        clear_pipeline_leave();
    }

    if (!s_st.last_hw_cb_valid[0] || !gx2_cb_same(&s_st.last_hw_cb[0], cb)) {
        GX2SetColorBuffer(cb, GX2_RENDER_TARGET_0);
        s_st.last_hw_cb[0]       = *cb;
        s_st.last_hw_cb_valid[0] = true;
    }
    GX2DepthBuffer *want_db = (rt_idx >= 0 && s_st.bound_db) ? s_st.bound_db : &g_gx2.tv_db;
    if (!s_st.last_hw_db_valid || !gx2_db_same(&s_st.last_hw_db, want_db)) {
        GX2SetDepthBuffer(want_db);
        s_st.last_hw_db       = *want_db;
        s_st.last_hw_db_valid = true;
    }

    uint32_t clw = 1u, clh = 1u;
    clear_compute_eff_rect(cb->surface.width, cb->surface.height, cb->viewMip,
                           (!is_window_rt && rt_idx >= 0), drs_x, drs_y, &clw, &clh);

    // Wave J P3.2c + Q8 Cut 3 + Q9: Deduplicate viewport/scissor/depth/color/cmask across BOTH
    // consecutive clears AND adjacent game draws using exact HalfZ & HW shadow caches, and track
    // ONLY mutated FF bits for clear_tri_mark_dirty_post()!
    uint32_t eff_cmask  = cmask & 0xFu;
    uint32_t mutated_ff = 0u;
    if (!s_st.in_clear_pipeline ||
        s_st.last_clear_w != clw ||
        s_st.last_clear_h != clh ||
        s_st.last_clear_cmask != eff_cmask) {
        if (!s_st.in_clear_pipeline || s_st.last_clear_w != clw || s_st.last_clear_h != clh) {
#ifdef __WIIU__
            emit_halfz_viewport_cached(0.0f, 0.0f, (float)clw, (float)clh, 0.0f, 1.0f);
            if (!s_st.scissor_cached ||
                s_st.last_scissor[0] != 0u || s_st.last_scissor[1] != 0u ||
                s_st.last_scissor[2] != clw || s_st.last_scissor[3] != clh) {
                GX2SetScissor(0u, 0u, clw, clh);
                s_st.last_scissor[0] = 0u;  s_st.last_scissor[1] = 0u;
                s_st.last_scissor[2] = clw; s_st.last_scissor[3] = clh;
                s_st.scissor_cached  = true;
            }
#else
            GX2SetViewport(0.0f, 0.0f, (float)clw, (float)clh, 0.0f, 1.0f);
            GX2SetScissor(0u, 0u, clw, clh);
#endif
        }
        if (!s_st.in_clear_pipeline || s_st.last_clear_w == 0u) {
#ifdef __WIIU__
            uint32_t clr_ds = ((uint32_t)GX2_COMPARE_FUNC_ALWAYS << 2);
            if (!s_st.last_hw_ds_only_valid || s_st.last_hw_ds_only != clr_ds) {
                GX2SetDepthOnlyControl(GX2_DISABLE, GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS);
                s_st.last_hw_ds_only       = clr_ds;
                s_st.last_hw_ds_only_valid = true;
                mutated_ff |= DIRTY_FF_DS;
            }
            if (!s_st.last_hw_color_ctrl_valid || s_st.last_hw_color_ctrl != 0x100u) {
                GX2SetColorControl(GX2_LOGIC_OP_COPY, 0u, GX2_DISABLE, GX2_ENABLE);
                s_st.last_hw_color_ctrl       = 0x100u;
                s_st.last_hw_color_ctrl_valid = true;
                mutated_ff |= DIRTY_FF_BLEND;
            }
#else
            GX2SetDepthOnlyControl(GX2_DISABLE, GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS);
            GX2SetColorControl(GX2_LOGIC_OP_COPY, 0u, GX2_DISABLE, GX2_ENABLE);
            mutated_ff |= DIRTY_FF_DS | DIRTY_FF_BLEND;
#endif
        }
        if (!s_st.in_clear_pipeline || s_st.last_clear_w == 0u || s_st.last_clear_cmask != eff_cmask) {
#ifdef __WIIU__
            if (!s_st.last_hw_cmask_valid || s_st.last_hw_cmask != eff_cmask) {
                GX2SetTargetChannelMasks((GX2ChannelMask)eff_cmask, (GX2ChannelMask)0,
                                         (GX2ChannelMask)0, (GX2ChannelMask)0,
                                         (GX2ChannelMask)0, (GX2ChannelMask)0,
                                         (GX2ChannelMask)0, (GX2ChannelMask)0);
                s_st.last_hw_cmask       = eff_cmask;
                s_st.last_hw_cmask_valid = true;
                mutated_ff |= DIRTY_FF_CMASK;
            }
#else
            GX2SetTargetChannelMasks((GX2ChannelMask)eff_cmask, (GX2ChannelMask)0,
                                     (GX2ChannelMask)0, (GX2ChannelMask)0,
                                     (GX2ChannelMask)0, (GX2ChannelMask)0,
                                     (GX2ChannelMask)0, (GX2ChannelMask)0);
            mutated_ff |= DIRTY_FF_CMASK;
#endif
        }
        s_st.last_clear_w     = clw;
        s_st.last_clear_h     = clh;
        s_st.last_clear_cmask = eff_cmask;
    }
    mutated_ff |= clear_pipeline_emit_invariant(csp, ubo, used_ring);
    if (__builtin_expect(used_ring, 0)) {
        ubo_ring_flush_dirty_fast();
    }
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 3u, 0u, 1u);

    // Wave J P3.2a: Preserve s_st.last_hw_cb_valid[0] == true (s_st.last_hw_cb[0] accurately reflects *cb
    // currently bound to HW RT0!). Only mark targets_dirty so an active pass with a different bound_cb[0]
    // rebinds its RT0 cleanly while a follow-up pass binding *cb skips redundant GX2SetColorBuffer().
    if (rt_idx != 0) {
        s_st.targets_dirty = true;
    }
    clear_tri_mark_dirty_post(mutated_ff);
    return true;
}

// Wave Q4 C1 / R2: Fused Color0 + Depth/Stencil fullscreen-triangle clear in ONE GX2DrawEx(TRIANGLES, 3)!
// Strictly requires db->hiZPtr == NULL and matching (clw, clh) rects; supports D32F and D24S8 (depth, stencil, or both).
static __attribute__((noinline)) bool try_fast_tri_clear_color_depth(GX2ColorBuffer *cb, GX2DepthBuffer *db,
                                                                     const float col[4], uint32_t cmask,
                                                                     bool is_window_rt,
                                                                     float cb_drs_x, float cb_drs_y,
                                                                     float depth_val, bool clear_depth,
                                                                     uint8_t st_val, uint8_t st_mask,
                                                                     bool clear_stencil,
                                                                     float db_drs_x, float db_drs_y) {
    if (!cb || !db || !g_gx2.cas_vbo) return false;
    if (db->hiZPtr != NULL) return false;
    if (clear_stencil && st_mask == 0u) clear_stencil = false;
    if (!clear_depth && !clear_stencil) return false;
    if (cb->surface.aa != GX2_AA_MODE1X ||
        cb->viewFirstSlice != 0u || cb->viewNumSlices > 1u ||
        (cb->viewMip > 0u && !cb->surface.mipmaps)) {
        return false;
    }
    if (db->surface.aa != GX2_AA_MODE1X ||
        db->viewFirstSlice != 0u || db->viewNumSlices > 1u ||
        (db->viewMip > 0u && !db->surface.mipmaps)) {
        return false;
    }
    if (!clear_cb_format_supported(cb->surface.format) ||
        !clear_db_format_supported(db->surface.format)) {
        return false;
    }
    uint32_t cb_w = 1u, cb_h = 1u, db_w = 1u, db_h = 1u;
    clear_compute_eff_rect(cb->surface.width, cb->surface.height, cb->viewMip,
                           !is_window_rt, cb_drs_x, cb_drs_y, &cb_w, &cb_h);
    clear_compute_eff_rect(db->surface.width, db->surface.height, db->viewMip,
                           true, db_drs_x, db_drs_y, &db_w, &db_h);
    if (cb_w != db_w || cb_h != db_h) return false;

    Gx2ShaderProg *csp = gx2_shader_get_clear_color();
    if (!csp || !csp->vs || !csp->ps) return false;

    uint32_t cbits[4];
    memcpy(cbits, col, 16u);
    bool used_ring = false;
    uint8_t *ubo = clear_color_ubo_get(cbits, &used_ring);
    if (!ubo) return false;

    if (g_gx2.ctx_dirty) {
        gx2_restore_context_state();
        s_st.last_gpr_tier            = 0;
        clear_pipeline_leave();
        memset(s_st.last_hw_cb_valid, 0, sizeof s_st.last_hw_cb_valid);
        s_st.last_hw_db_valid         = false;
        s_st.vp_cached                = false;
        s_st.scissor_cached           = false;
        s_st.last_hw_ds_only_valid    = false;
        s_st.last_hw_poly_valid       = false;
        s_st.last_hw_atest_valid      = false;
        s_st.last_hw_color_ctrl_valid = false;
        s_st.last_hw_cmask_valid      = false;
#ifdef __WIIU__
        s_st.clear_vbo15_bound        = false;
#endif
        s_st.last_clear_bound_ubo     = NULL;
        if (s_st.rt_count > 1) s_st.targets_dirty = true;
    } else if (s_st.last_gpr_tier != 0) {
        gx2_set_default_shader_mode();
        s_st.last_gpr_tier        = 0;
        clear_pipeline_leave();
    }

    if (!s_st.last_hw_cb_valid[0] || !gx2_cb_same(&s_st.last_hw_cb[0], cb)) {
        GX2SetColorBuffer(cb, GX2_RENDER_TARGET_0);
        s_st.last_hw_cb[0]       = *cb;
        s_st.last_hw_cb_valid[0] = true;
    }
    if (!s_st.last_hw_db_valid || !gx2_db_same(&s_st.last_hw_db, db)) {
        GX2SetDepthBuffer(db);
        s_st.last_hw_db       = *db;
        s_st.last_hw_db_valid = true;
    }

    float z_clear = depth_val;
    if (z_clear < 0.0f) z_clear = 0.0f;
    else if (z_clear > 1.0f) z_clear = 1.0f;
    if (clear_depth)   db->depthClear   = z_clear;
    if (clear_stencil) db->stencilClear = st_val;

    // Color+depth/stencil fused clear changes viewport z=[z_clear,z_clear] and enables depth/stencil writes:
    // invalidate color-only tri-clear cache so a following try_fast_tri_clear_color re-emits them!
    s_st.last_clear_w     = 0u;
    s_st.last_clear_h     = 0u;
    s_st.last_clear_cmask = 0u;
#ifdef __WIIU__
    emit_halfz_viewport_cached(0.0f, 0.0f, (float)cb_w, (float)cb_h,
                               clear_depth ? z_clear : 0.0f, clear_depth ? z_clear : 1.0f);
    if (!s_st.scissor_cached ||
        s_st.last_scissor[0] != 0u || s_st.last_scissor[1] != 0u ||
        s_st.last_scissor[2] != cb_w || s_st.last_scissor[3] != cb_h) {
        GX2SetScissor(0u, 0u, cb_w, cb_h);
        s_st.last_scissor[0] = 0u;   s_st.last_scissor[1] = 0u;
        s_st.last_scissor[2] = cb_w; s_st.last_scissor[3] = cb_h;
        s_st.scissor_cached  = true;
    }
#else
    GX2SetViewport(0.0f, 0.0f, (float)cb_w, (float)cb_h,
                   clear_depth ? z_clear : 0.0f, clear_depth ? z_clear : 1.0f);
    GX2SetScissor(0u, 0u, cb_w, cb_h);
#endif
    uint32_t mutated_ff = 0u;
    if (clear_stencil) {
        GX2SetDepthStencilControl(clear_depth ? GX2_ENABLE : GX2_DISABLE,
                                  clear_depth ? GX2_ENABLE : GX2_DISABLE,
                                  GX2_COMPARE_FUNC_ALWAYS,
                                  GX2_ENABLE, GX2_ENABLE,
                                  GX2_COMPARE_FUNC_ALWAYS,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_COMPARE_FUNC_ALWAYS,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_STENCIL_FUNCTION_REPLACE);
        GX2SetStencilMask(0xFFu, st_mask, st_val, 0xFFu, st_mask, st_val);
        s_st.last_hw_ds_only_valid = false;
        mutated_ff |= DIRTY_FF_DS;
    } else {
#ifdef __WIIU__
        uint32_t clr_ds = 3u | ((uint32_t)GX2_COMPARE_FUNC_ALWAYS << 2);
        if (!s_st.last_hw_ds_only_valid || s_st.last_hw_ds_only != clr_ds) {
            GX2SetDepthOnlyControl(GX2_ENABLE, GX2_ENABLE, GX2_COMPARE_FUNC_ALWAYS);
            s_st.last_hw_ds_only       = clr_ds;
            s_st.last_hw_ds_only_valid = true;
            mutated_ff |= DIRTY_FF_DS;
        }
#else
        GX2SetDepthOnlyControl(GX2_ENABLE, GX2_ENABLE, GX2_COMPARE_FUNC_ALWAYS);
        mutated_ff |= DIRTY_FF_DS;
#endif
    }
#ifdef __WIIU__
    if (!s_st.last_hw_color_ctrl_valid || s_st.last_hw_color_ctrl != 0x100u) {
        GX2SetColorControl(GX2_LOGIC_OP_COPY, 0u, GX2_DISABLE, GX2_ENABLE);
        s_st.last_hw_color_ctrl       = 0x100u;
        s_st.last_hw_color_ctrl_valid = true;
        mutated_ff |= DIRTY_FF_BLEND;
    }
    uint32_t eff_cmask = cmask & 0xFu;
    if (!s_st.last_hw_cmask_valid || s_st.last_hw_cmask != eff_cmask) {
        GX2SetTargetChannelMasks((GX2ChannelMask)eff_cmask, (GX2ChannelMask)0,
                                 (GX2ChannelMask)0, (GX2ChannelMask)0,
                                 (GX2ChannelMask)0, (GX2ChannelMask)0,
                                 (GX2ChannelMask)0, (GX2ChannelMask)0);
        s_st.last_hw_cmask       = eff_cmask;
        s_st.last_hw_cmask_valid = true;
        mutated_ff |= DIRTY_FF_CMASK;
    }
#else
    GX2SetColorControl(GX2_LOGIC_OP_COPY, 0u, GX2_DISABLE, GX2_ENABLE);
    GX2SetTargetChannelMasks((GX2ChannelMask)(cmask & 0xFu), (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0);
    mutated_ff |= DIRTY_FF_BLEND | DIRTY_FF_CMASK;
#endif
    mutated_ff |= clear_pipeline_emit_invariant(csp, ubo, used_ring);
    if (__builtin_expect(used_ring, 0)) {
        ubo_ring_flush_dirty_fast();
    }
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 3u, 0u, 1u);

    clear_tri_mark_dirty_post(mutated_ff);
    return true;
}

// Fullscreen-triangle depth/stencil clear reusing the proven s_clear_vs + s_clear_ps shaders
// (ZERO new R700 shaders, ZERO GX2ClearDepthStencilEx context-state clobbers!):
// s_clear_vs exports POS0.z = 0.0, so viewport(..., z_clear, z_clear) sets zscale=0.0
// and zoffset=z_clear, writing z_clear identically under both HalfZ=TRUE and HalfZ=FALSE.
static __attribute__((noinline)) bool try_fast_tri_clear_depth_stencil(GX2DepthBuffer *db, bool in_pass,
                                                                       float depth_val, bool clear_depth,
                                                                       uint8_t st_val, uint8_t st_mask,
                                                                       bool clear_stencil,
                                                                       float drs_x, float drs_y,
                                                                       const uint32_t *opt_rect) {
    if (!db || !g_gx2.cas_vbo || !s_st.zero_ubo) return false;
    if (db->hiZPtr != NULL) return false;
    if (db->surface.aa != GX2_AA_MODE1X ||
        db->viewFirstSlice != 0u || db->viewNumSlices > 1u ||
        (db->viewMip > 0u && !db->surface.mipmaps)) {
        return false;
    }
    if (clear_stencil && st_mask == 0u) clear_stencil = false;
    if (!clear_depth && !clear_stencil) return true;
    if (!clear_db_format_supported(db->surface.format)) return false;
    Gx2ShaderProg *csp = gx2_shader_get_clear_color();
    if (!csp || !csp->vs || !csp->ps) return false;

    if (g_gx2.ctx_dirty) {
        gx2_restore_context_state();
        s_st.last_gpr_tier            = 0;
        clear_pipeline_leave();
        memset(s_st.last_hw_cb_valid, 0, sizeof s_st.last_hw_cb_valid);
        s_st.last_hw_db_valid         = false;
        s_st.vp_cached                = false;
        s_st.scissor_cached           = false;
        s_st.last_hw_ds_only_valid    = false;
        s_st.last_hw_poly_valid       = false;
        s_st.last_hw_atest_valid      = false;
        s_st.last_hw_color_ctrl_valid = false;
        s_st.last_hw_cmask_valid      = false;
#ifdef __WIIU__
        s_st.clear_vbo15_bound        = false;
#endif
        s_st.last_clear_bound_ubo     = NULL;
        if (s_st.rt_count > 0) s_st.targets_dirty = true;
    } else if (s_st.last_gpr_tier != 0) {
        gx2_set_default_shader_mode();
        s_st.last_gpr_tier        = 0;
        clear_pipeline_leave();
    }

    if (!s_st.last_hw_db_valid || !gx2_db_same(&s_st.last_hw_db, db)) {
        GX2SetDepthBuffer(db);
        s_st.last_hw_db       = *db;
        s_st.last_hw_db_valid = true;
    }

    uint32_t clw = 1u, clh = 1u;
    clear_compute_eff_rect(db->surface.width, db->surface.height, db->viewMip,
                           in_pass, drs_x, drs_y, &clw, &clh);
    uint32_t scx = 0u, scy = 0u, scw = clw, sch = clh;
    if (opt_rect && opt_rect[2] > 0u && opt_rect[3] > 0u) {
        scx = (opt_rect[0] < clw) ? opt_rect[0] : clw;
        scy = (opt_rect[1] < clh) ? opt_rect[1] : clh;
        uint32_t max_w = clw - scx;
        uint32_t max_h = clh - scy;
        scw = (opt_rect[2] < max_w) ? opt_rect[2] : max_w;
        sch = (opt_rect[3] < max_h) ? opt_rect[3] : max_h;
        if (scw == 0u || sch == 0u) return true;
    }

    float z_clear = depth_val;
    if (z_clear < 0.0f) z_clear = 0.0f;
    else if (z_clear > 1.0f) z_clear = 1.0f;
    if (clear_depth)   db->depthClear   = z_clear;
    if (clear_stencil) db->stencilClear = st_val;

    // Depth/stencil clear changes viewport z=[z_clear,z_clear], depth/stencil, color/cmask:
    // invalidate color-only tri-clear cache so a following try_fast_tri_clear_color re-emits them!
    s_st.last_clear_w     = 0u;
    s_st.last_clear_h     = 0u;
    s_st.last_clear_cmask = 0u;
#ifdef __WIIU__
    emit_halfz_viewport_cached(0.0f, 0.0f, (float)clw, (float)clh, z_clear, z_clear);
    if (!s_st.scissor_cached ||
        s_st.last_scissor[0] != scx || s_st.last_scissor[1] != scy ||
        s_st.last_scissor[2] != scw || s_st.last_scissor[3] != sch) {
        GX2SetScissor(scx, scy, scw, sch);
        s_st.last_scissor[0] = scx; s_st.last_scissor[1] = scy;
        s_st.last_scissor[2] = scw; s_st.last_scissor[3] = sch;
        s_st.scissor_cached  = true;
    }
#else
    GX2SetViewport(0.0f, 0.0f, (float)clw, (float)clh, z_clear, z_clear);
    GX2SetScissor(scx, scy, scw, sch);
#endif
    uint32_t mutated_ff = 0u;
    if (clear_stencil) {
        GX2SetDepthStencilControl(clear_depth ? GX2_ENABLE : GX2_DISABLE,
                                  clear_depth ? GX2_ENABLE : GX2_DISABLE,
                                  GX2_COMPARE_FUNC_ALWAYS,
                                  GX2_ENABLE, GX2_ENABLE,
                                  GX2_COMPARE_FUNC_ALWAYS,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_COMPARE_FUNC_ALWAYS,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_STENCIL_FUNCTION_REPLACE,
                                  GX2_STENCIL_FUNCTION_REPLACE);
        GX2SetStencilMask(0xFFu, st_mask, st_val, 0xFFu, st_mask, st_val);
        s_st.last_hw_ds_only_valid = false;
        mutated_ff |= DIRTY_FF_DS;
    } else {
#ifdef __WIIU__
        uint32_t clr_ds = 3u | ((uint32_t)GX2_COMPARE_FUNC_ALWAYS << 2);
        if (!s_st.last_hw_ds_only_valid || s_st.last_hw_ds_only != clr_ds) {
            GX2SetDepthOnlyControl(GX2_ENABLE, GX2_ENABLE, GX2_COMPARE_FUNC_ALWAYS);
            s_st.last_hw_ds_only       = clr_ds;
            s_st.last_hw_ds_only_valid = true;
            mutated_ff |= DIRTY_FF_DS;
        }
#else
        GX2SetDepthOnlyControl(GX2_ENABLE, GX2_ENABLE, GX2_COMPARE_FUNC_ALWAYS);
        mutated_ff |= DIRTY_FF_DS;
#endif
    }
#ifdef __WIIU__
    if (!s_st.last_hw_color_ctrl_valid || s_st.last_hw_color_ctrl != 0u) {
        GX2SetColorControl(GX2_LOGIC_OP_COPY, 0u, GX2_DISABLE, GX2_DISABLE);
        s_st.last_hw_color_ctrl       = 0u;
        s_st.last_hw_color_ctrl_valid = true;
        mutated_ff |= DIRTY_FF_BLEND;
    }
    if (!s_st.last_hw_cmask_valid || s_st.last_hw_cmask != 0u) {
        GX2SetTargetChannelMasks((GX2ChannelMask)0, (GX2ChannelMask)0,
                                 (GX2ChannelMask)0, (GX2ChannelMask)0,
                                 (GX2ChannelMask)0, (GX2ChannelMask)0,
                                 (GX2ChannelMask)0, (GX2ChannelMask)0);
        s_st.last_hw_cmask       = 0u;
        s_st.last_hw_cmask_valid = true;
        mutated_ff |= DIRTY_FF_CMASK;
    }
#else
    GX2SetColorControl(GX2_LOGIC_OP_COPY, 0u, GX2_DISABLE, GX2_DISABLE);
    GX2SetTargetChannelMasks((GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0,
                             (GX2ChannelMask)0, (GX2ChannelMask)0);
    mutated_ff |= DIRTY_FF_BLEND | DIRTY_FF_CMASK;
#endif
    mutated_ff |= clear_pipeline_emit_invariant(csp, s_st.zero_ubo, false);
    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 3u, 0u, 1u);

    if (!in_pass) {
        if (g_gx2.in_render_pass) s_st.targets_dirty = true;
    }
    clear_tri_mark_dirty_post(mutated_ff);
    return true;
}

static inline void refresh_pass_need_init_clear(void) {
    bool need = false;
    for (int i = 0; i < s_st.rt_count && i < 8; i++) {
        if (s_st.bound_cb[i] && s_st.rt_color[i] && s_st.rt_color[i]->backend &&
            ((Gx2TexBackend *)s_st.rt_color[i]->backend)->needs_initial_clear) {
            need = true;
            break;
        }
    }
    if (!need && s_st.bound_db && s_st.rt_depth && s_st.rt_depth->backend &&
        ((Gx2TexBackend *)s_st.rt_depth->backend)->needs_initial_clear) {
        need = true;
    }
    s_st.pass_need_init_clear = need;
    if (need) s_st.draw_slow_flags |=  DRAW_SLOW_NEED_INIT_CLEAR;
    else      s_st.draw_slow_flags &= ~DRAW_SLOW_NEED_INIT_CLEAR;
}

static inline bool pending_db_can_merge(uint8_t new_flags, uint8_t new_st_val, uint8_t new_st_mask) {
    if (!s_st.pending_clr_db) return true;
    if ((s_st.pending_clr_db_flags & new_flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) != 0u) {
        if (new_st_mask != 0xFFu && new_st_val != s_st.pending_clr_db_st_val) {
            return false;
        }
    }
    return true;
}

static inline void pending_db_store_or_merge(uint8_t new_flags, float depth_val, uint32_t depth_bits,
                                             uint8_t st_val, uint8_t st_mask,
                                             float drs_x, float drs_y) {
    if (!s_st.pending_clr_db) {
        s_st.pending_clr_db         = true;
        s_st.pending_clr_db_flags   = new_flags;
        s_st.pending_clr_db_val     = (new_flags & (uint8_t)GX2_CLEAR_FLAGS_DEPTH)   ? depth_val  : 1.0f;
        s_st.pending_clr_db_bits    = (new_flags & (uint8_t)GX2_CLEAR_FLAGS_DEPTH)   ? depth_bits : 0u;
        s_st.pending_clr_db_st_val  = (new_flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) ? st_val     : 0u;
        s_st.pending_clr_db_st_mask = (new_flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) ? st_mask    : 0u;
        s_st.pending_clr_db_drs_x   = drs_x;
        s_st.pending_clr_db_drs_y   = drs_y;
    } else {
        if (new_flags & (uint8_t)GX2_CLEAR_FLAGS_DEPTH) {
            s_st.pending_clr_db_val  = depth_val;
            s_st.pending_clr_db_bits = depth_bits;
        }
        if (new_flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) {
            if ((s_st.pending_clr_db_flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) != 0u &&
                st_mask != 0xFFu) {
                s_st.pending_clr_db_st_mask = (uint8_t)(s_st.pending_clr_db_st_mask | st_mask);
            } else {
                s_st.pending_clr_db_st_mask = st_mask;
            }
            s_st.pending_clr_db_st_val = st_val;
        }
        s_st.pending_clr_db_flags |= new_flags;
        s_st.pending_clr_db_drs_x  = drs_x;
        s_st.pending_clr_db_drs_y  = drs_y;
    }
    s_st.pass_clr_db_valid = false;
    s_st.draw_slow_flags  |= DRAW_SLOW_PENDING_CLR;
}

static __attribute__((noinline)) void materialize_pending_clears(uint8_t cb_mask, bool flush_db) {
    uint8_t todo_cb = cb_mask & s_st.pending_clr_cb_mask;
    bool    todo_db = flush_db && s_st.pending_clr_db;
    if (todo_cb == 0u && !todo_db) return;
#if GX2_PROF
    uint64_t _tmc0     = prof_now();
    uint64_t _sub_rt0  = s_prof.rt_ns;
    uint64_t _sub_clr0 = s_prof.clear_ns;
#endif
    // Wave Q5 C4: Probe rt_clean_matches_* on pending_rt_rec BEFORE ensure_pending_rt_bound_cold()
    // so 0-draw already-clean passes elide BOTH RT bind AND clear!
    if (__builtin_expect(s_st.pending_rt_bind, 0)) {
        if (s_clean_rt_cnt != 0u) {
            float exp_drs = 1.0f;
            if (__builtin_expect(g_gx2.drs_enabled && g_gx2.frame_drs_scale < 0.999f, 0)) {
                exp_drs = (!s_st.pass_throttled &&
                           rt_is_drs_3d_scene(&s_st.pending_rt_rec, s_st.pending_rt_count, s_st.pending_rt_next_p))
                        ? g_gx2.frame_drs_scale : 1.0f;
            }
            if (todo_cb != 0u) {
                for (int idx = 0; idx < s_st.pending_rt_count && idx < 8; idx++) {
                    uint8_t slot_bit = (uint8_t)(1u << idx);
                    if (!(todo_cb & slot_bit)) continue;
                    NvnTexture *pt = s_st.pending_rt_rec.tex[idx];
                    Gx2TexBackend *cb_be = (pt && pt->backend) ? (Gx2TexBackend *)pt->backend : NULL;
                    if (!cb_be || !cb_be->has_cb || cb_be->is_depth || !cb_be->is_rt) continue;
                    uint8_t has_v = s_st.pending_rt_rec.has_view[idx];
                    const NvnTextureView *vw = has_v ? &s_st.pending_rt_rec.views[idx] : NULL;
                    if (has_v && (vw->setmask & 4u) && vw->format != pt->format) {
#ifdef __WIIU__
                        // UNORM8/sRGB8 view aliases share identical encoded bits for exact 0.0 / 1.0 clears.
                        const uint32_t *cr = s_st.pending_clr_cb_raw[idx];
                        bool unorm_srgb_pair = (pt->format == 0x25u && vw->format == 0x38u) ||
                                               (pt->format == 0x38u && vw->format == 0x25u);
                        bool pure_01 = unorm_srgb_pair &&
                            (cr[0] == 0x00000000u || cr[0] == 0x80000000u || cr[0] == 0x3F800000u) &&
                            (cr[1] == 0x00000000u || cr[1] == 0x80000000u || cr[1] == 0x3F800000u) &&
                            (cr[2] == 0x00000000u || cr[2] == 0x80000000u || cr[2] == 0x3F800000u) &&
                            (cr[3] == 0x00000000u || cr[3] == 0x80000000u || cr[3] == 0x3F800000u);
                        if (!pure_01) continue;
#else
                        continue;
#endif
                    }
                    uint32_t mip   = (has_v && (vw->setmask & 1u)) ? vw->base_level : 0u;
                    uint32_t slice = (has_v && (vw->setmask & 2u)) ? vw->min_layer  : 0u;
                    uint32_t nsl   = (has_v && (vw->setmask & 2u) && vw->num_layers) ? vw->num_layers : 1u;
                    if (nsl <= 1u && mip < 16u &&
                        (mip == 0u || cb_be->cb.surface.mipmaps != NULL) &&
                        cb_be->cb.surface.aa == GX2_AA_MODE1X) {
                        if (rt_clean_matches_color(cb_be, cb_be->cb.surface.image, mip, slice,
                                                   nsl, cb_be->cb.surface.aa,
                                                   s_st.pending_clr_cb_raw[idx], exp_drs, exp_drs)) {
                            s_st.pending_clr_cb_mask &= (uint8_t)~slot_bit;
                            todo_cb                  &= (uint8_t)~slot_bit;
                        }
                    }
                }
            }
            if (todo_db && s_st.pending_clr_db_flags != 0u) {
                NvnTexture *pdt = s_st.pending_rt_rec.depth;
                Gx2TexBackend *db_be = (pdt && pdt->backend) ? (Gx2TexBackend *)pdt->backend : NULL;
                if (db_be && db_be->has_db && db_be->is_rt) {
                    uint8_t has_dv = s_st.pending_rt_rec.has_dview;
                    const NvnTextureView *dvw = has_dv ? &s_st.pending_rt_rec.dview : NULL;
                    if (!(has_dv && (dvw->setmask & 4u) && dvw->format != pdt->format)) {
                        uint32_t mip   = (has_dv && (dvw->setmask & 1u)) ? dvw->base_level : 0u;
                        uint32_t slice = (has_dv && (dvw->setmask & 2u)) ? dvw->min_layer  : 0u;
                        uint32_t nsl   = (has_dv && (dvw->setmask & 2u) && dvw->num_layers) ? dvw->num_layers : 1u;
                        if (nsl <= 1u && mip < 16u &&
                            (mip == 0u || db_be->db.surface.mipmaps != NULL) &&
                            db_be->db.surface.aa == GX2_AA_MODE1X) {
                            if (rt_clean_matches_depth(db_be, db_be->db.surface.image, mip, slice,
                                                       nsl, db_be->db.surface.aa,
                                                       s_st.pending_clr_db_flags, s_st.pending_clr_db_bits,
                                                       s_st.pending_clr_db_st_val, s_st.pending_clr_db_st_mask,
                                                       exp_drs, exp_drs)) {
                                s_st.pending_clr_db       = false;
                                s_st.pending_clr_db_flags = 0u;
                                todo_db                   = false;
                            }
                        }
                    }
                }
            }
            if (todo_cb == 0u && !todo_db) {
                sync_draw_slow_flags();
#if GX2_PROF
                prof_add_excl_rt_clr(&s_prof.clear_ns, _tmc0, _sub_rt0, _sub_clr0);
#endif
                return;
            }
        }
        // Wave J P3.2b: Resolve pending RT bind (and patch pending_clr_* DRS scale!) before materializing.
        ensure_pending_rt_bound_cold();
    }
    s_st.pending_clr_cb_mask &= (uint8_t)~todo_cb;
    uint8_t  db_flags   = s_st.pending_clr_db_flags;
    float    db_val     = s_st.pending_clr_db_val;
    uint32_t db_bits    = s_st.pending_clr_db_bits;
    uint8_t  db_st_val  = s_st.pending_clr_db_st_val;
    uint8_t  db_st_mask = s_st.pending_clr_db_st_mask;
    float    db_dx      = s_st.pending_clr_db_drs_x;
    float    db_dy      = s_st.pending_clr_db_drs_y;
    if (todo_db) {
        s_st.pending_clr_db       = false;
        s_st.pending_clr_db_flags = 0u;
    }
    if (todo_db && db_flags == 0u) todo_db = false;
    bool clr_d = (db_flags & (uint8_t)GX2_CLEAR_FLAGS_DEPTH)   != 0u;
    bool clr_s = (db_flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) != 0u;

    // Wave Q4 C1: Skip GPU clears for RTs already proven clean with identical (kind, raw/depth/stencil, mip, slice, drs)!
    if (todo_cb != 0u) {
        for (int idx = 0; idx < s_st.rt_count && idx < 8; idx++) {
            uint8_t slot_bit = (uint8_t)(1u << idx);
            if (!(todo_cb & slot_bit) || !s_st.bound_cb[idx]) continue;
            Gx2TexBackend *cb_be = (s_st.rt_color[idx] && s_st.rt_color[idx]->backend)
                                 ? (Gx2TexBackend *)s_st.rt_color[idx]->backend : NULL;
            const GX2ColorBuffer *bcb = s_st.bound_cb[idx];
            if (rt_clean_matches_color(cb_be, bcb->surface.image, bcb->viewMip,
                                       bcb->viewFirstSlice, bcb->viewNumSlices, bcb->surface.aa,
                                       s_st.pending_clr_cb_raw[idx],
                                       s_st.pending_clr_cb_drs_x[idx], s_st.pending_clr_cb_drs_y[idx])) {
                s_st.pass_has_draw          = false;
                s_st.pass_clr_cb_mask      |= slot_bit;
                s_st.pass_clr_cb[idx]       = *s_st.bound_cb[idx];
                memcpy(s_st.pass_clr_cb_raw[idx], s_st.pending_clr_cb_raw[idx], 16u);
                s_st.pass_clr_cb_cmask[idx] = 0xFu;
                s_st.pass_clr_cb_type[idx]  = 0u;
                s_st.pass_clr_cb_drs_x[idx] = s_st.pending_clr_cb_drs_x[idx];
                s_st.pass_clr_cb_drs_y[idx] = s_st.pending_clr_cb_drs_y[idx];
                todo_cb &= (uint8_t)~slot_bit;
            }
        }
    }
    if (todo_db && s_st.bound_db) {
        Gx2TexBackend *db_be = (s_st.rt_depth && s_st.rt_depth->backend)
                             ? (Gx2TexBackend *)s_st.rt_depth->backend : NULL;
        const GX2DepthBuffer *bdb = s_st.bound_db;
        if (rt_clean_matches_depth(db_be, bdb->surface.image, bdb->viewMip,
                                   bdb->viewFirstSlice, bdb->viewNumSlices, bdb->surface.aa,
                                   db_flags, db_bits,
                                   db_st_val, db_st_mask, db_dx, db_dy)) {
            s_st.pass_has_draw          = false;
            s_st.pass_clr_db            = *s_st.bound_db;
            s_st.pass_clr_db_flags      = db_flags;
            s_st.pass_clr_db_depth_bits = db_bits;
            s_st.pass_clr_db_st_val     = clr_s ? db_st_val  : 0u;
            s_st.pass_clr_db_st_mask    = clr_s ? db_st_mask : 0u;
            s_st.pass_clr_db_drs_x      = db_dx;
            s_st.pass_clr_db_drs_y      = db_dy;
            s_st.pass_clr_db_valid      = true;
            todo_db = false;
        }
    }
    if (todo_cb == 0u && !todo_db) {
        sync_draw_slow_flags();
#if GX2_PROF
        prof_add_excl_rt_clr(&s_prof.clear_ns, _tmc0, _sub_rt0, _sub_clr0);
#endif
        return;
    }

    // Wave Q4 C1 / R2: Fuse Color0 + Depth/Stencil clear into ONE GX2DrawEx(TRIANGLES, 3) when both are pending!
    if ((todo_cb & 1u) != 0u && todo_db && s_st.rt_count >= 1 && s_st.bound_cb[0] && s_st.bound_db) {
        float col[4];
        memcpy(col, s_st.pending_clr_cb_col[0], 16u);
        bool  is_win  = (s_st.pending_clr_cb_is_win[0] != 0u);
        float cb_dx   = s_st.pending_clr_cb_drs_x[0];
        float cb_dy   = s_st.pending_clr_cb_drs_y[0];
        if (try_fast_tri_clear_color_depth(s_st.bound_cb[0], s_st.bound_db,
                                           col, 0xFu, is_win, cb_dx, cb_dy,
                                           db_val, clr_d, db_st_val, db_st_mask, clr_s,
                                           db_dx, db_dy)) {
            Gx2TexBackend *cb_be = (s_st.rt_color[0] && s_st.rt_color[0]->backend)
                                 ? (Gx2TexBackend *)s_st.rt_color[0]->backend : NULL;
            if (cb_be) {
                cb_be->cb_inval_dirty = true;
                if (s_st.bound_cb[0]->viewMip > 0u) {
                    cb_be->cb_inval_mip_dirty = true;
                } else {
                    gx2_tb_set_drs(cb_be, cb_dx, cb_dy);
                }
                gx2_tex_sync_fast_flags(cb_be);
                rt_clean_mark_color(cb_be, s_st.bound_cb[0], s_st.pending_clr_cb_raw[0], cb_dx, cb_dy);
            }
            Gx2TexBackend *db_be = (s_st.rt_depth && s_st.rt_depth->backend)
                                 ? (Gx2TexBackend *)s_st.rt_depth->backend : NULL;
            if (db_be) {
                if (db_be->has_db && &db_be->db != s_st.bound_db) db_be->db = *s_st.bound_db;
                db_be->db_inval_dirty = true;
                if (clr_d && s_st.bound_db->viewMip == 0u) {
                    gx2_tb_set_drs(db_be, db_dx, db_dy);
                }
                gx2_tex_sync_fast_flags(db_be);
                rt_clean_mark_depth(db_be, s_st.bound_db, db_flags, db_bits,
                                    clr_s ? db_st_val : 0u, clr_s ? db_st_mask : 0u, db_dx, db_dy);
            }
            s_st.pass_cb_marked_dirty   = false;
            s_st.pass_db_marked_dirty   = false;
            s_st.pass_rt_dirty_done     = false;
            s_st.pass_has_draw          = false;
            s_st.pass_clr_cb_mask      |= 1u;
            s_st.pass_clr_cb[0]         = *s_st.bound_cb[0];
            memcpy(s_st.pass_clr_cb_raw[0], s_st.pending_clr_cb_raw[0], 16u);
            s_st.pass_clr_cb_cmask[0]   = 0xFu;
            s_st.pass_clr_cb_type[0]    = 0u;
            s_st.pass_clr_cb_drs_x[0]   = cb_dx;
            s_st.pass_clr_cb_drs_y[0]   = cb_dy;
            s_st.pass_clr_db            = *s_st.bound_db;
            s_st.pass_clr_db_flags      = db_flags;
            s_st.pass_clr_db_depth_bits = db_bits;
            s_st.pass_clr_db_st_val     = clr_s ? db_st_val  : 0u;
            s_st.pass_clr_db_st_mask    = clr_s ? db_st_mask : 0u;
            s_st.pass_clr_db_drs_x      = db_dx;
            s_st.pass_clr_db_drs_y      = db_dy;
            s_st.pass_clr_db_valid      = true;
            g_gx2.frame_clears         += 2u;
            if (!s_st.pass_counted) {
                g_gx2.frame_passes++;
                s_st.pass_counted = true;
            }
            g_gx2.in_render_pass = true;
            s_st.pass_drew_any   = true;
            // R2: Hoist targets_dirty=false & pass_drs_applied=true on rt_count == 1 passes!
            if (s_st.rt_count == 1) {
                apply_current_rt_drs();
                s_st.pass_drs_applied = true;
                s_st.targets_dirty    = false;
            }
            todo_cb &= (uint8_t)~1u;
            todo_db  = false;
        }
    }

    for (int idx = 0; idx < s_st.rt_count && idx < 8; idx++) {
        uint8_t slot_bit = (uint8_t)(1u << idx);
        if (!(todo_cb & slot_bit) || !s_st.bound_cb[idx]) continue;
        Gx2TexBackend *cb_be = (s_st.rt_color[idx] && s_st.rt_color[idx]->backend)
                             ? (Gx2TexBackend *)s_st.rt_color[idx]->backend : NULL;
        float col[4];
        memcpy(col, s_st.pending_clr_cb_col[idx], 16u);
        bool  is_win = (s_st.pending_clr_cb_is_win[idx] != 0u);
        float drs_x  = s_st.pending_clr_cb_drs_x[idx];
        float drs_y  = s_st.pending_clr_cb_drs_y[idx];
        bool used_tri = try_fast_tri_clear_color(s_st.bound_cb[idx], idx, col, 0xFu, is_win, drs_x, drs_y);
        if (!used_tri) {
            GX2ClearColor(s_st.bound_cb[idx], col[0], col[1], col[2], col[3]);
            g_gx2.ctx_dirty           = true;
            s_st.targets_dirty        = true;
            gx2_replay_invalidate_state_cache();
        } else if (idx == 0 && s_st.rt_count == 1) {
            // R2: Hoist targets_dirty=false & pass_drs_applied=true so execute_draw_enter_pass_cold is skipped!
            apply_current_rt_drs();
            s_st.pass_drs_applied = true;
            s_st.targets_dirty    = false;
        }
        if (cb_be) {
            cb_be->cb_inval_dirty = true;
            if (s_st.bound_cb[idx]->viewMip > 0u) {
                cb_be->cb_inval_mip_dirty = true;
            } else {
                gx2_tb_set_drs(cb_be, drs_x, drs_y);
            }
            gx2_tex_sync_fast_flags(cb_be);
            rt_clean_mark_color(cb_be, s_st.bound_cb[idx], s_st.pending_clr_cb_raw[idx], drs_x, drs_y);
        }
        s_st.pass_cb_marked_dirty   = false;
        s_st.pass_rt_dirty_done     = false;
        s_st.pass_has_draw          = false;
        s_st.pass_clr_cb_mask      |= slot_bit;
        s_st.pass_clr_cb[idx]       = *s_st.bound_cb[idx];
        memcpy(s_st.pass_clr_cb_raw[idx], s_st.pending_clr_cb_raw[idx], 16u);
        s_st.pass_clr_cb_cmask[idx] = 0xFu;
        s_st.pass_clr_cb_type[idx]  = 0u;
        s_st.pass_clr_cb_drs_x[idx] = drs_x;
        s_st.pass_clr_cb_drs_y[idx] = drs_y;
        g_gx2.frame_clears++;
        if (!s_st.pass_counted) {
            g_gx2.frame_passes++;
            s_st.pass_counted = true;
        }
        g_gx2.in_render_pass = true;
        s_st.pass_drew_any   = true;
    }

    if (todo_db && s_st.bound_db) {
        Gx2TexBackend *db_be = (s_st.rt_depth && s_st.rt_depth->backend)
                             ? (Gx2TexBackend *)s_st.rt_depth->backend : NULL;
        bool used_tri = try_fast_tri_clear_depth_stencil(
            s_st.bound_db, true, db_val, clr_d,
            db_st_val, db_st_mask, clr_s, db_dx, db_dy, NULL);
        if (!used_tri) {
            GX2ClearDepthStencilEx(s_st.bound_db, db_val, db_st_val, (GX2ClearFlags)db_flags);
            g_gx2.ctx_dirty           = true;
            s_st.targets_dirty        = true;
            gx2_replay_invalidate_state_cache();
        } else if (s_st.rt_count == 0) {
            s_st.pass_drs_applied = true;
            s_st.targets_dirty    = false;
        }
        if (db_be) {
            if (db_be->has_db && &db_be->db != s_st.bound_db) db_be->db = *s_st.bound_db;
            if (clr_d && db_be->db.hiZPtr) db_be->db_needs_expand = true;
            db_be->db_inval_dirty = true;
            if (clr_d && s_st.bound_db->viewMip == 0u) {
                gx2_tb_set_drs(db_be, db_dx, db_dy);
            }
            gx2_tex_sync_fast_flags(db_be);
            rt_clean_mark_depth(db_be, s_st.bound_db, db_flags, db_bits,
                                clr_s ? db_st_val : 0u,
                                clr_s ? (used_tri ? db_st_mask : 0xFFu) : 0u,
                                db_dx, db_dy);
        }
        s_st.pass_db_marked_dirty   = false;
        s_st.pass_rt_dirty_done     = false;
        s_st.pass_has_draw          = false;
        s_st.pass_clr_db            = *s_st.bound_db;
        s_st.pass_clr_db_flags      = db_flags;
        s_st.pass_clr_db_depth_bits = db_bits;
        s_st.pass_clr_db_st_val     = clr_s ? db_st_val  : 0u;
        s_st.pass_clr_db_st_mask    = clr_s ? db_st_mask : 0u;
        s_st.pass_clr_db_drs_x      = db_dx;
        s_st.pass_clr_db_drs_y      = db_dy;
        s_st.pass_clr_db_valid      = true;
        g_gx2.frame_clears++;
        if (!s_st.pass_counted) {
            g_gx2.frame_passes++;
            s_st.pass_counted = true;
        }
        g_gx2.in_render_pass = true;
        s_st.pass_drew_any   = true;
    }
    sync_draw_slow_flags();
#if GX2_PROF
    prof_add_excl_rt_clr(&s_prof.clear_ns, _tmc0, _sub_rt0, _sub_clr0);
#endif
}

#ifdef __WIIU__
// Wave Q13: Direct zero-draw clear-only pass handler called ONLY from handle_set_render_targets()
// right before pending_rt_rec is replaced by the next pass.
//   1. Pre-bind checks rt_clean_matches_color/depth (with per-slice + UNORM/sRGB pure-0/1 support):
//      if all cleared slots are already clean in VRAM (0 writes since last identical clear), elides
//      BOTH RT resolution AND GPU clear in ~30 ns!
//   2. If any slot is genuinely dirty (main/shadow/reflection/UI/first-frame/previously-drawn),
//      resolves ONLY the dirty cleared slot(s) and flushes their clear directly without calling
//      ensure_pending_rt_bound_cold() or clobbering unbound MRT/depth state!
//   NEVER drops a genuinely dirty clear on any RT!
static __attribute__((noinline)) bool flush_pending_clear_only_pass_before_rt_switch(void) {
    uint8_t todo_cb = s_st.pending_clr_cb_mask;
    bool    todo_db = s_st.pending_clr_db && s_st.pending_clr_db_flags != 0u;
    if (todo_cb == 0u && !todo_db) {
        s_st.pending_clr_cb_mask  = 0u;
        s_st.pending_clr_db       = false;
        s_st.pending_clr_db_flags = 0u;
        s_st.pending_rt_bind      = false;
        s_st.pending_rt_next_p    = NULL;
        s_st.targets_dirty        = false;
        s_st.pass_drs_applied     = false;
        sync_draw_slow_flags();
        return true;
    }
#if GX2_PROF
    uint64_t _tfc0     = prof_now();
    uint64_t _sub_rt0  = s_prof.rt_ns;
    uint64_t _sub_clr0 = s_prof.clear_ns;
#endif
    const NvnRtRec *rt = &s_st.pending_rt_rec;
    int n = s_st.pending_rt_count;
    float exp_drs = 1.0f;
    if (__builtin_expect(g_gx2.drs_enabled && g_gx2.frame_drs_scale < 0.999f, 0)) {
        exp_drs = (!s_st.pass_throttled && rt_is_drs_3d_scene(rt, n, s_st.pending_rt_next_p))
                ? g_gx2.frame_drs_scale : 1.0f;
    }

    // Fast pre-bind clean match (zero GX2 surface resolution when already clean!)
    if (s_clean_rt_cnt != 0u) {
        if (todo_cb != 0u) {
            for (int idx = 0; idx < n && idx < 8; idx++) {
                uint8_t slot_bit = (uint8_t)(1u << idx);
                if (!(todo_cb & slot_bit)) continue;
                NvnTexture *pt = rt->tex[idx];
                Gx2TexBackend *cb_be = (pt && pt->backend) ? (Gx2TexBackend *)pt->backend : NULL;
                if (!cb_be || !cb_be->has_cb || cb_be->is_depth || !cb_be->is_rt) continue;
                uint8_t has_v = rt->has_view[idx];
                const NvnTextureView *vw = has_v ? &rt->views[idx] : NULL;
                if (has_v && (vw->setmask & 4u) && vw->format != pt->format) {
                    const uint32_t *cr = s_st.pending_clr_cb_raw[idx];
                    bool unorm_srgb_pair = (pt->format == 0x25u && vw->format == 0x38u) ||
                                           (pt->format == 0x38u && vw->format == 0x25u);
                    bool pure_01 = unorm_srgb_pair &&
                        (cr[0] == 0x00000000u || cr[0] == 0x80000000u || cr[0] == 0x3F800000u) &&
                        (cr[1] == 0x00000000u || cr[1] == 0x80000000u || cr[1] == 0x3F800000u) &&
                        (cr[2] == 0x00000000u || cr[2] == 0x80000000u || cr[2] == 0x3F800000u) &&
                        (cr[3] == 0x00000000u || cr[3] == 0x80000000u || cr[3] == 0x3F800000u);
                    if (!pure_01) continue;
                }
                uint32_t mip   = (has_v && (vw->setmask & 1u)) ? vw->base_level : 0u;
                uint32_t slice = (has_v && (vw->setmask & 2u)) ? vw->min_layer  : 0u;
                uint32_t nsl   = (has_v && (vw->setmask & 2u) && vw->num_layers) ? vw->num_layers : 1u;
                if (nsl <= 1u && mip < 16u &&
                    (mip == 0u || cb_be->cb.surface.mipmaps != NULL) &&
                    cb_be->cb.surface.aa == GX2_AA_MODE1X &&
                    rt_clean_matches_color(cb_be, cb_be->cb.surface.image, mip, slice,
                                           nsl, cb_be->cb.surface.aa,
                                           s_st.pending_clr_cb_raw[idx], exp_drs, exp_drs)) {
                    s_st.pending_clr_cb_mask &= (uint8_t)~slot_bit;
                    todo_cb                  &= (uint8_t)~slot_bit;
                }
            }
        }
        if (todo_db) {
            NvnTexture *pdt = rt->depth;
            Gx2TexBackend *db_be = (pdt && pdt->backend) ? (Gx2TexBackend *)pdt->backend : NULL;
            if (db_be && db_be->has_db && db_be->is_rt) {
                uint8_t has_dv = rt->has_dview;
                const NvnTextureView *dvw = has_dv ? &rt->dview : NULL;
                if (!(has_dv && (dvw->setmask & 4u) && dvw->format != pdt->format)) {
                    uint32_t mip   = (has_dv && (dvw->setmask & 1u)) ? dvw->base_level : 0u;
                    uint32_t slice = (has_dv && (dvw->setmask & 2u)) ? dvw->min_layer  : 0u;
                    uint32_t nsl   = (has_dv && (dvw->setmask & 2u) && dvw->num_layers) ? dvw->num_layers : 1u;
                    if (nsl <= 1u && mip < 16u &&
                        (mip == 0u || db_be->db.surface.mipmaps != NULL) &&
                        db_be->db.surface.aa == GX2_AA_MODE1X &&
                        rt_clean_matches_depth(db_be, db_be->db.surface.image, mip, slice,
                                               nsl, db_be->db.surface.aa,
                                               s_st.pending_clr_db_flags, s_st.pending_clr_db_bits,
                                               s_st.pending_clr_db_st_val, s_st.pending_clr_db_st_mask,
                                               exp_drs, exp_drs)) {
                        s_st.pending_clr_db       = false;
                        s_st.pending_clr_db_flags = 0u;
                        todo_db                   = false;
                    }
                }
            }
        }
    }

    if (todo_cb == 0u && !todo_db) {
        s_st.pending_clr_cb_mask  = 0u;
        s_st.pending_clr_db       = false;
        s_st.pending_clr_db_flags = 0u;
        s_st.pending_rt_bind      = false;
        s_st.pending_rt_next_p    = NULL;
        s_st.targets_dirty        = false;
        s_st.pass_drs_applied     = false;
        sync_draw_slow_flags();
#if GX2_PROF
        prof_add_excl_rt_clr(&s_prof.clear_ns, _tfc0, _sub_rt0, _sub_clr0);
#endif
        return true;
    }

    // Dirty clear-only pass: fall back to full path if uploads are staged or DRS scaling applies.
    if (__builtin_expect(g_gx2_pending_uploads != 0u || exp_drs < 0.999f, 0)) {
        return false;
    }

    GX2ColorBuffer *cbs[8]   = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };
    Gx2TexBackend  *cb_bs[8] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };
    GX2DepthBuffer *db       = NULL;
    Gx2TexBackend  *db_be    = NULL;

    for (int idx = 0; idx < n && idx < 8; idx++) {
        uint8_t slot_bit = (uint8_t)(1u << idx);
        if (!(todo_cb & slot_bit)) continue;
        NvnTexture *t = rt->tex[idx];
        if (!t) {
            todo_cb &= (uint8_t)~slot_bit;
            continue;
        }
        uint8_t has_v = rt->has_view[idx];
        cbs[idx] = pass_rt_resolve_color_cached(t, has_v, has_v ? &rt->views[idx] : NULL, &cb_bs[idx]);
        if (cb_bs[idx] && cb_bs[idx]->needs_initial_clear) {
            return false;
        }
        if (!cbs[idx]) {
            todo_cb &= (uint8_t)~slot_bit;
        } else if (rt_clean_matches_color(cb_bs[idx], cbs[idx]->surface.image, cbs[idx]->viewMip,
                                          cbs[idx]->viewFirstSlice, cbs[idx]->viewNumSlices,
                                          cbs[idx]->surface.aa, s_st.pending_clr_cb_raw[idx],
                                          exp_drs, exp_drs)) {
            todo_cb &= (uint8_t)~slot_bit;
        }
    }
    if (todo_db) {
        NvnTexture *dt = rt->depth;
        if (!dt) {
            todo_db = false;
        } else {
            uint8_t has_dv = rt->has_dview;
            db = pass_rt_resolve_depth_cached(dt, has_dv, has_dv ? &rt->dview : NULL, &db_be);
            if (db_be && db_be->needs_initial_clear) {
                return false;
            }
            if (!db) {
                todo_db = false;
            } else if (rt_clean_matches_depth(db_be, db->surface.image, db->viewMip,
                                              db->viewFirstSlice, db->viewNumSlices, db->surface.aa,
                                              s_st.pending_clr_db_flags, s_st.pending_clr_db_bits,
                                              s_st.pending_clr_db_st_val, s_st.pending_clr_db_st_mask,
                                              exp_drs, exp_drs)) {
                todo_db = false;
            }
        }
    }

    if (todo_cb == 0u && !todo_db) {
        s_st.pending_clr_cb_mask  = 0u;
        s_st.pending_clr_db       = false;
        s_st.pending_clr_db_flags = 0u;
        s_st.pending_rt_bind      = false;
        s_st.pending_rt_next_p    = NULL;
        s_st.targets_dirty        = false;
        s_st.pass_drs_applied     = false;
        sync_draw_slow_flags();
#if GX2_PROF
        prof_add_excl_rt_clr(&s_prof.clear_ns, _tfc0, _sub_rt0, _sub_clr0);
#endif
        return true;
    }

    // Preserve DynamicTextureAllocator alias tracking for cleared RTs.
    if (__builtin_expect(s_pass_throttle_active_count != 0u ||
                         (s_clut_throttle.active && !s_clut_throttle.aliased), 0)) {
        for (int idx = 0; idx < n && idx < 8; idx++) {
            if ((todo_cb & (uint8_t)(1u << idx)) && rt->tex[idx]) {
                pass_throttle_note_rt(rt->tex[idx], false);
            }
        }
        if (todo_db && rt->depth) {
            pass_throttle_note_rt(rt->depth, true);
        }
    }

    uint8_t  db_flags   = s_st.pending_clr_db_flags;
    float    db_val     = s_st.pending_clr_db_val;
    uint32_t db_bits    = s_st.pending_clr_db_bits;
    uint8_t  db_st_val  = s_st.pending_clr_db_st_val;
    uint8_t  db_st_mask = s_st.pending_clr_db_st_mask;
    bool     clr_d      = (db_flags & (uint8_t)GX2_CLEAR_FLAGS_DEPTH)   != 0u;
    bool     clr_s      = (db_flags & (uint8_t)GX2_CLEAR_FLAGS_STENCIL) != 0u;
    bool     any_emitted = false;

    if ((todo_cb & 1u) != 0u && todo_db && cbs[0] && db) {
        float col[4];
        memcpy(col, s_st.pending_clr_cb_col[0], 16u);
        bool is_win = (s_st.pending_clr_cb_is_win[0] != 0u);
        if (try_fast_tri_clear_color_depth(cbs[0], db, col, 0xFu, is_win, exp_drs, exp_drs,
                                           db_val, clr_d, db_st_val, db_st_mask, clr_s,
                                           exp_drs, exp_drs)) {
            if (cb_bs[0]) {
                cb_bs[0]->cb_inval_dirty = true;
                if (cbs[0]->viewMip > 0u) cb_bs[0]->cb_inval_mip_dirty = true;
                else gx2_tb_set_drs(cb_bs[0], exp_drs, exp_drs);
                gx2_tex_sync_fast_flags(cb_bs[0]);
                rt_clean_mark_color(cb_bs[0], cbs[0], s_st.pending_clr_cb_raw[0], exp_drs, exp_drs);
            } else if (cbs[0]->surface.image) {
                GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                              cbs[0]->surface.image, cbs[0]->surface.imageSize);
            }
            if (cbs[0]->surface.image) invalidate_last_tex_for_image(cbs[0]->surface.image);
            if (db_be) {
                if (db_be->has_db && &db_be->db != db) db_be->db = *db;
                db_be->db_inval_dirty = true;
                if (clr_d && db->viewMip == 0u) gx2_tb_set_drs(db_be, exp_drs, exp_drs);
                gx2_tex_sync_fast_flags(db_be);
                rt_clean_mark_depth(db_be, db, db_flags, db_bits,
                                    clr_s ? db_st_val : 0u, clr_s ? db_st_mask : 0u, exp_drs, exp_drs);
            } else if (db->surface.image) {
                GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                              db->surface.image, db->surface.imageSize);
            }
            if (db->surface.image) invalidate_last_tex_for_image(db->surface.image);
            g_gx2.frame_clears += 2u;
            any_emitted = true;
            todo_cb &= (uint8_t)~1u;
            todo_db  = false;
        }
    }

    for (int idx = 0; idx < n && idx < 8; idx++) {
        uint8_t slot_bit = (uint8_t)(1u << idx);
        if (!(todo_cb & slot_bit) || !cbs[idx]) continue;
        float col[4];
        memcpy(col, s_st.pending_clr_cb_col[idx], 16u);
        bool is_win = (s_st.pending_clr_cb_is_win[idx] != 0u);
        // Pass rt_idx = -1 so try_fast_tri_clear_color uses &g_gx2.tv_db (never a stale s_st.bound_db!).
        bool used_tri = try_fast_tri_clear_color(cbs[idx], -1, col, 0xFu, is_win, exp_drs, exp_drs);
        if (!used_tri) {
            GX2ClearColor(cbs[idx], col[0], col[1], col[2], col[3]);
            g_gx2.ctx_dirty = true;
            gx2_replay_invalidate_state_cache();
        }
        if (cb_bs[idx]) {
            cb_bs[idx]->cb_inval_dirty = true;
            if (cbs[idx]->viewMip > 0u) cb_bs[idx]->cb_inval_mip_dirty = true;
            else gx2_tb_set_drs(cb_bs[idx], exp_drs, exp_drs);
            gx2_tex_sync_fast_flags(cb_bs[idx]);
            rt_clean_mark_color(cb_bs[idx], cbs[idx], s_st.pending_clr_cb_raw[idx], exp_drs, exp_drs);
        } else if (cbs[idx]->surface.image) {
            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          cbs[idx]->surface.image, cbs[idx]->surface.imageSize);
        }
        if (cbs[idx]->surface.image) invalidate_last_tex_for_image(cbs[idx]->surface.image);
        g_gx2.frame_clears++;
        any_emitted = true;
    }

    if (todo_db && db) {
        bool used_tri = try_fast_tri_clear_depth_stencil(
            db, true, db_val, clr_d, db_st_val, db_st_mask, clr_s, exp_drs, exp_drs, NULL);
        if (!used_tri) {
            GX2ClearDepthStencilEx(db, db_val, db_st_val, (GX2ClearFlags)db_flags);
            g_gx2.ctx_dirty = true;
            gx2_replay_invalidate_state_cache();
        }
        if (db_be) {
            if (db_be->has_db && &db_be->db != db) db_be->db = *db;
            if (clr_d && db_be->db.hiZPtr) db_be->db_needs_expand = true;
            db_be->db_inval_dirty = true;
            if (clr_d && db->viewMip == 0u) gx2_tb_set_drs(db_be, exp_drs, exp_drs);
            gx2_tex_sync_fast_flags(db_be);
            rt_clean_mark_depth(db_be, db, db_flags, db_bits,
                                clr_s ? db_st_val : 0u,
                                clr_s ? (used_tri ? db_st_mask : 0xFFu) : 0u,
                                exp_drs, exp_drs);
        } else if (db->surface.image) {
            GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                          db->surface.image, db->surface.imageSize);
        }
        if (db->surface.image) invalidate_last_tex_for_image(db->surface.image);
        g_gx2.frame_clears++;
        any_emitted = true;
    }

    if (any_emitted) {
        g_gx2.frame_passes++;
    }
    s_st.pending_clr_cb_mask  = 0u;
    s_st.pending_clr_db       = false;
    s_st.pending_clr_db_flags = 0u;
    s_st.pending_rt_bind      = false;
    s_st.pending_rt_next_p    = NULL;
    s_st.targets_dirty        = false;
    s_st.pass_drs_applied     = false;
    s_st.pass_drew_any        = false;
    s_st.pass_cb_marked_dirty = false;
    s_st.pass_db_marked_dirty = false;
    s_st.pass_rt_dirty_done   = false;
    sync_draw_slow_flags();
#if GX2_PROF
    prof_add_excl_rt_clr(&s_prof.clear_ns, _tfc0, _sub_rt0, _sub_clr0);
#endif
    return true;
}
#endif

static __attribute__((noinline)) void handle_clear_color(const CmdRec *r) {
    if (acnh_render_trace_active()) {
        acnh_render_trace_emit(27u,(uint32_t)g_gx2.frame_count,g_gx2.frame_draws,(uint32_t)r->x[0],0u,r->x,sizeof r->x);
    }
#if GX2_PROF
    uint64_t _tcl0     = prof_now();
    uint64_t _sub_rt0  = s_prof.rt_ns;
    uint64_t _sub_clr0 = s_prof.clear_ns;
    s_prof.clear_cnt++;
#endif
    if (!s_st.render_enable || s_st.pass_throttled) return;
    int idx = (int)r->x[0];
    uint32_t cmask = (uint32_t)r->x[2] & 0xFu;
    if (cmask == 0u) return;
    // Wave Q4 C1 / Wave J P3.2b: Defer full RGBA float clears (including swapchain!) using pending RT
    // descriptor BEFORE ensure_pending_rt_bound_cold() without stale scissor gating!
    if (__builtin_expect(s_st.pending_rt_bind, 0)) {
        if (idx < 0 || idx >= s_st.pending_rt_count || idx >= 8 || !s_st.pending_rt_rec.tex[idx]) {
            return;
        }
        uint8_t ctype    = (uint8_t)r->x[5];
        uint8_t slot_bit = (uint8_t)(1u << idx);
        NvnTexture *pt   = s_st.pending_rt_rec.tex[idx];
        Gx2TexBackend *pbe = (Gx2TexBackend *)pt->backend;
        // Wave Q11 1C + Q13: Never block deferral on stale pass_clr_cb_mask left over from a prior
        // clear-only pass; allow full-channel clears for <4-ch formats (fmt=0x3f RGB, RG16F, R8/R16F)!
        bool full_ch = (cmask == 0xFu);
#ifdef __WIIU__
        if (!full_ch && pbe != NULL && pbe->has_cb) {
            uint8_t has_v = s_st.pending_rt_rec.has_view[idx];
            const NvnTextureView *vw = has_v ? &s_st.pending_rt_rec.views[idx] : NULL;
            if (!(has_v && (vw->setmask & 4u) && vw->format != pt->format)) {
                uint32_t req = cb_format_required_cmask(pbe->cb.surface.format);
                full_ch = ((cmask & req) == req);
            }
        }
#endif
        if (!s_st.pass_has_draw && ctype == 0u && full_ch &&
            pbe != NULL && !pbe->needs_initial_clear && pbe->has_cb && !pbe->is_depth) {
            bool is_win = ((pt->flags & NVN_TEX_HOST_WINDOW) != 0u);
            s_st.pending_clr_cb_mask        |= slot_bit;
            s_st.pending_clr_cb_is_win[idx]  = is_win ? 1u : 0u;
            memcpy(s_st.pending_clr_cb_raw[idx], r->extra, 16);
            memcpy(s_st.pending_clr_cb_col[idx], r->extra, 16);
            s_st.pending_clr_cb_drs_x[idx]   = 1.0f; // Patched by ensure_pending_rt_bound_cold()
            s_st.pending_clr_cb_drs_y[idx]   = 1.0f;
            s_st.pass_clr_cb_mask           &= (uint8_t)~slot_bit;
            s_st.draw_slow_flags            |= DRAW_SLOW_PENDING_CLR;
#if GX2_PROF
            prof_add_excl_rt_clr(&s_prof.clear_ns, _tcl0, _sub_rt0, _sub_clr0);
#endif
            return;
        }
        ensure_pending_rt_bound_cold();
    }
    if (idx >= 0 && idx < s_st.rt_count && idx < 8 && s_st.bound_cb[idx]) {
        Gx2TexBackend *cb_be = (s_st.rt_color[idx] && s_st.rt_color[idx]->backend)
                             ? (Gx2TexBackend *)s_st.rt_color[idx]->backend : NULL;
        uint32_t raw_col[4];
        memcpy(raw_col, r->extra, 16);
        uint8_t ctype = (uint8_t)r->x[5];
        uint8_t slot_bit = (uint8_t)(1u << idx);
        bool same_prev_cb = !s_st.pass_has_draw &&
            !(cb_be && cb_be->needs_initial_clear) &&
            (s_st.pending_clr_cb_mask & slot_bit) == 0u &&
            (s_st.pass_clr_cb_mask & slot_bit) != 0u &&
            s_st.pass_clr_cb_type[idx] == ctype &&
            memcmp(s_st.pass_clr_cb_raw[idx], raw_col, 16) == 0 &&
            s_st.pass_clr_cb_drs_x[idx] == s_st.cur_rt_drs_x &&
            s_st.pass_clr_cb_drs_y[idx] == s_st.cur_rt_drs_y &&
            gx2_cb_same(&s_st.pass_clr_cb[idx], s_st.bound_cb[idx]);
        if (same_prev_cb && (s_st.pass_clr_cb_cmask[idx] & (uint8_t)cmask) == (uint8_t)cmask) {
#if GX2_PROF
            prof_add_excl_rt_clr(&s_prof.clear_ns, _tcl0, _sub_rt0, _sub_clr0);
#endif
            return;
        }
        if (cb_be && cb_be->needs_initial_clear) {
            // Wave Q5 C3: Full-RT color clears (try_fast_tri_clear_color / GX2ClearColor) always clear
            // full (0, 0, clw, clh) ignoring s_st.scissor — NEVER gate full_clear on stale scissor!
            bool full_clear = (cmask == 0xFu &&
                               s_st.bound_cb[idx]->viewMip == 0u &&
                               s_st.bound_cb[idx]->viewFirstSlice == 0u &&
                               cb_be->levels <= 1u &&
                               cb_be->layers <= 1u &&
                               s_st.cur_rt_drs_x >= 0.999f &&
                               s_st.cur_rt_drs_y >= 0.999f);
            rt_clean_invalidate_be(cb_be);
            if (full_clear) {
                cb_be->needs_initial_clear = false;
                gx2_tex_sync_fast_flags(cb_be);
            } else {
                if (g_gx2.in_render_pass || s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db) gx2_replay_end_active_pass();
                gx2_tex_ensure_initial_clear(cb_be);
                s_st.targets_dirty    = true;
                s_st.draw_slow_flags |= DRAW_SLOW_TARGETS_DIRTY;
            }
            if (s_st.pass_need_init_clear) refresh_pass_need_init_clear();
        }
        float col[4];
        if (r->x[5] == 0) {
            memcpy(col, raw_col, 16);
        } else if (r->x[5] == 1) {
            const int32_t *iv = (const int32_t *)r->extra;
            for (int k = 0; k < 4; k++) col[k] = (float)iv[k];
        } else {
            const uint32_t *uv = (const uint32_t *)r->extra;
            for (int k = 0; k < 4; k++) col[k] = (float)uv[k];
        }
        bool is_win = (s_st.rt_color[idx] && (s_st.rt_color[idx]->flags & NVN_TEX_HOST_WINDOW) != 0u);
        bool full_ch_bound = (cmask == 0xFu);
#ifdef __WIIU__
        if (!full_ch_bound) {
            uint32_t req = cb_format_required_cmask(s_st.bound_cb[idx]->surface.format);
            full_ch_bound = ((cmask & req) == req);
        }
#endif
        // Wave Q4 C1 + Q13: Defer ALL full-channel float clears before first draw (including swapchain and
        // <4-ch formats like fmt=0x3f) so pre-clears coalesce or elide on clean/opaque-overwrite passes!
        if (!s_st.pass_has_draw && ctype == 0u && full_ch_bound) {
            s_st.pending_clr_cb_mask        |= slot_bit;
            s_st.pending_clr_cb_is_win[idx]  = is_win ? 1u : 0u;
            memcpy(s_st.pending_clr_cb_raw[idx], raw_col, 16);
            memcpy(s_st.pending_clr_cb_col[idx], col, 16);
            s_st.pending_clr_cb_drs_x[idx]   = s_st.cur_rt_drs_x;
            s_st.pending_clr_cb_drs_y[idx]   = s_st.cur_rt_drs_y;
            s_st.pass_clr_cb_mask           &= (uint8_t)~slot_bit;
            s_st.draw_slow_flags            |= DRAW_SLOW_PENDING_CLR;
#if GX2_PROF
            prof_add_excl_rt_clr(&s_prof.clear_ns, _tcl0, _sub_rt0, _sub_clr0);
#endif
            return;
        }
        if ((s_st.pending_clr_cb_mask & slot_bit) != 0u) {
            materialize_pending_clears(slot_bit, false);
        }
        bool used_tri = (r->x[5] == 0) &&
            try_fast_tri_clear_color(s_st.bound_cb[idx], idx, col, cmask, is_win,
                                     s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
        if (!used_tri) {
            GX2ClearColor(s_st.bound_cb[idx], col[0], col[1], col[2], col[3]);
            g_gx2.ctx_dirty           = true;
            s_st.targets_dirty        = true;
            gx2_replay_invalidate_state_cache();
        } else if (idx == 0 && s_st.rt_count == 1) {
            apply_current_rt_drs();
            s_st.pass_drs_applied = true;
            s_st.targets_dirty    = false;
        }
        if (cb_be) {
            cb_be->cb_inval_dirty = true;
            if (s_st.bound_cb[idx]->viewMip > 0u) {
                cb_be->cb_inval_mip_dirty = true;
            } else {
                gx2_tb_set_drs(cb_be, s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
            }
            gx2_tex_sync_fast_flags(cb_be);
            if (ctype == 0u && full_ch_bound) {
                rt_clean_mark_color(cb_be, s_st.bound_cb[idx], raw_col, s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
                s_st.pass_cb_marked_dirty = false;
                s_st.pass_rt_dirty_done   = false;
            } else {
                rt_clean_invalidate_be(cb_be);
            }
        }
        s_st.pass_has_draw          = false;
        s_st.pass_clr_cb_mask      |= slot_bit;
        s_st.pass_clr_cb[idx]       = *s_st.bound_cb[idx];
        memcpy(s_st.pass_clr_cb_raw[idx], raw_col, 16);
        s_st.pass_clr_cb_cmask[idx] = same_prev_cb
            ? (uint8_t)(s_st.pass_clr_cb_cmask[idx] | (uint8_t)cmask)
            : (uint8_t)cmask;
        s_st.pass_clr_cb_type[idx]  = ctype;
        s_st.pass_clr_cb_drs_x[idx] = s_st.cur_rt_drs_x;
        s_st.pass_clr_cb_drs_y[idx] = s_st.cur_rt_drs_y;
        g_gx2.frame_clears++;
        if (!s_st.pass_counted) {
            g_gx2.frame_passes++;
            s_st.pass_counted = true;
        }
        g_gx2.in_render_pass = true;
        s_st.pass_drew_any   = true;
        sync_draw_slow_flags();
    }
#if GX2_PROF
    prof_add_excl_rt_clr(&s_prof.clear_ns, _tcl0, _sub_rt0, _sub_clr0);
#endif
}

static __attribute__((noinline)) void handle_clear_depth_stencil(const CmdRec *r) {
#if GX2_PROF
    uint64_t _tcd0     = prof_now();
    uint64_t _sub_rt0  = s_prof.rt_ns;
    uint64_t _sub_clr0 = s_prof.clear_ns;
    s_prof.clear_cnt++;
#endif
    if (!s_st.render_enable || s_st.pass_throttled) return;
    float depth_val = r->f[0];
    bool  clr_d     = (r->x[0] != 0);
    uint8_t st_val  = (uint8_t)r->x[1];
    uint8_t st_mask = (uint8_t)r->x[2];
    // Wave Q4 C1: Defer D32F, D24S8 (DEPTH/STENCIL/BOTH), AND HiZ depth/stencil clears using pending
    // RT descriptor BEFORE ensure_pending_rt_bound_cold() without stale scissor gating!
    if (__builtin_expect(s_st.pending_rt_bind, 0)) {
        NvnTexture *pdt = s_st.pending_rt_rec.depth;
        if (!pdt) return;
        GX2ClearFlags pflags = (GX2ClearFlags)0;
        if (clr_d) pflags = (GX2ClearFlags)(pflags | GX2_CLEAR_FLAGS_DEPTH);
        if (st_mask && nvn_format_has_stencil(pdt->format)) {
            pflags = (GX2ClearFlags)(pflags | GX2_CLEAR_FLAGS_STENCIL);
        }
        if (!pflags) return;
        Gx2TexBackend *pdbe = (Gx2TexBackend *)pdt->backend;
        // Wave Q11 1C: Never block deferral on stale pass_clr_db_valid from a prior clear-only pass!
        if (!s_st.pass_has_draw &&
            pdbe != NULL && !pdbe->needs_initial_clear && pdbe->has_db &&
            pending_db_can_merge((uint8_t)pflags, st_val, st_mask)) {
            uint32_t depth_bits = 0u;
            memcpy(&depth_bits, &depth_val, 4);
            pending_db_store_or_merge((uint8_t)pflags, depth_val, depth_bits,
                                      st_val, st_mask, 1.0f, 1.0f); // DRS patched by ensure_pending_rt_bound_cold()
#if GX2_PROF
            prof_add_excl_rt_clr(&s_prof.clear_ns, _tcd0, _sub_rt0, _sub_clr0);
#endif
            return;
        }
        ensure_pending_rt_bound_cold();
    }
    if (!s_st.bound_db) {
#if GX2_PROF
        prof_add_excl_rt_clr(&s_prof.clear_ns, _tcd0, _sub_rt0, _sub_clr0);
#endif
        return;
    }
    GX2ClearFlags flags = (GX2ClearFlags)0;
    if (clr_d) flags = (GX2ClearFlags)(flags | GX2_CLEAR_FLAGS_DEPTH);
    if (st_mask && s_st.rt_depth && nvn_format_has_stencil(s_st.rt_depth->format)) {
        flags = (GX2ClearFlags)(flags | GX2_CLEAR_FLAGS_STENCIL);
    }
    if (flags) {
        Gx2TexBackend *db_be = (s_st.rt_depth && s_st.rt_depth->backend)
                             ? (Gx2TexBackend *)s_st.rt_depth->backend : NULL;
        uint32_t depth_bits = 0u;
        memcpy(&depth_bits, &depth_val, 4);
        bool same_prev_db = !s_st.pass_has_draw &&
            !s_st.pending_clr_db &&
            !(db_be && db_be->needs_initial_clear) &&
            s_st.pass_clr_db_valid &&
            s_st.pass_clr_db_drs_x == s_st.cur_rt_drs_x &&
            s_st.pass_clr_db_drs_y == s_st.cur_rt_drs_y &&
            gx2_db_same(&s_st.pass_clr_db, s_st.bound_db);
        if (same_prev_db &&
            (s_st.pass_clr_db_flags & (uint8_t)flags) == (uint8_t)flags &&
            (!(flags & GX2_CLEAR_FLAGS_DEPTH)   || s_st.pass_clr_db_depth_bits == depth_bits) &&
            (!(flags & GX2_CLEAR_FLAGS_STENCIL) ||
             (s_st.pass_clr_db_st_val == st_val &&
              (s_st.pass_clr_db_st_mask & st_mask) == st_mask))) {
#if GX2_PROF
            prof_add_excl_rt_clr(&s_prof.clear_ns, _tcd0, _sub_rt0, _sub_clr0);
#endif
            return;
        }
        if (db_be && db_be->needs_initial_clear) {
            // Wave Q5 C3: Full-RT depth/stencil clears always clear full (0, 0, clw, clh)
            // ignoring s_st.scissor — NEVER gate full_clear on stale scissor!
            bool has_stencil = (s_st.rt_depth && nvn_format_has_stencil(s_st.rt_depth->format));
            bool clears_all_planes = ((flags & GX2_CLEAR_FLAGS_DEPTH) != 0) &&
                                     (!has_stencil ||
                                      (((flags & GX2_CLEAR_FLAGS_STENCIL) != 0) && st_mask == 0xFFu));
            bool full_clear = (clears_all_planes &&
                               s_st.bound_db->viewMip == 0u &&
                               s_st.bound_db->viewFirstSlice == 0u &&
                               db_be->levels <= 1u &&
                               db_be->layers <= 1u &&
                               (s_st.bound_db->hiZPtr != NULL ||
                                (s_st.cur_rt_drs_x >= 0.999f &&
                                 s_st.cur_rt_drs_y >= 0.999f)));
            rt_clean_invalidate_be(db_be);
            if (full_clear) {
                db_be->needs_initial_clear = false;
                gx2_tex_sync_fast_flags(db_be);
            } else {
                if (g_gx2.in_render_pass || s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db) gx2_replay_end_active_pass();
                gx2_tex_ensure_initial_clear(db_be);
                GX2DepthBuffer *db = gx2_tex_ensure_depth_target(
                    s_st.rt_depth, s_st.rt_has_dview ? &s_st.rt_dview : NULL);
                if (db) {
                    s_st.bound_db      = db;
                    s_st.bound_db_sgen = db_be->surf_gen;
                }
                s_st.targets_dirty = true;
            }
            if (s_st.pass_need_init_clear) refresh_pass_need_init_clear();
        }
        // Wave Q4 C1: Defer ALL depth/stencil clears before first draw (including D24S8 & HiZ,
        // without stale scissor gating) so duplicate clears coalesce/overwrite in place and
        // non-HiZ Color0 + Depth/Stencil fuse into ONE GX2DrawEx(TRIANGLES, 3)!
        if (!s_st.pass_has_draw) {
            if (!pending_db_can_merge((uint8_t)flags, st_val, st_mask)) {
                materialize_pending_clears(0u, true);
            }
            pending_db_store_or_merge((uint8_t)flags, depth_val, depth_bits,
                                      st_val, st_mask, s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
#if GX2_PROF
            prof_add_excl_rt_clr(&s_prof.clear_ns, _tcd0, _sub_rt0, _sub_clr0);
#endif
            return;
        }
        if (s_st.pending_clr_db) {
            materialize_pending_clears(0u, true);
        }
        bool used_tri = try_fast_tri_clear_depth_stencil(
            s_st.bound_db, true, depth_val,
            (flags & GX2_CLEAR_FLAGS_DEPTH) != 0,
            st_val, st_mask,
            (flags & GX2_CLEAR_FLAGS_STENCIL) != 0,
            s_st.cur_rt_drs_x, s_st.cur_rt_drs_y, NULL);
        if (!used_tri) {
            GX2ClearDepthStencilEx(s_st.bound_db, depth_val, st_val, flags);
            g_gx2.ctx_dirty           = true;
            s_st.targets_dirty        = true;
            gx2_replay_invalidate_state_cache();
        } else if (s_st.rt_count == 0) {
            s_st.pass_drs_applied = true;
            s_st.targets_dirty    = false;
        }
        if (db_be) {
            if (db_be->has_db && &db_be->db != s_st.bound_db) db_be->db = *s_st.bound_db;
            if (clr_d && db_be->db.hiZPtr) db_be->db_needs_expand = true;
            db_be->db_inval_dirty = true;
            if (clr_d && s_st.bound_db->viewMip == 0u) {
                gx2_tb_set_drs(db_be, s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
            }
            gx2_tex_sync_fast_flags(db_be);
            bool clr_s = (flags & GX2_CLEAR_FLAGS_STENCIL) != 0;
            rt_clean_mark_depth(db_be, s_st.bound_db, (uint8_t)flags, depth_bits,
                                clr_s ? st_val : 0u,
                                clr_s ? (used_tri ? st_mask : 0xFFu) : 0u,
                                s_st.cur_rt_drs_x, s_st.cur_rt_drs_y);
            s_st.pass_db_marked_dirty = false;
            s_st.pass_rt_dirty_done   = false;
        }
        s_st.pass_has_draw = false;
        if (!same_prev_db) {
            s_st.pass_clr_db            = *s_st.bound_db;
            s_st.pass_clr_db_flags      = (uint8_t)flags;
            s_st.pass_clr_db_depth_bits = depth_bits;
            s_st.pass_clr_db_st_val     = st_val;
            s_st.pass_clr_db_st_mask    = (flags & GX2_CLEAR_FLAGS_STENCIL) ? st_mask : 0u;
            s_st.pass_clr_db_drs_x      = s_st.cur_rt_drs_x;
            s_st.pass_clr_db_drs_y      = s_st.cur_rt_drs_y;
        } else {
            if (flags & GX2_CLEAR_FLAGS_DEPTH)   s_st.pass_clr_db_depth_bits = depth_bits;
            if (flags & GX2_CLEAR_FLAGS_STENCIL) {
                s_st.pass_clr_db_st_mask = (s_st.pass_clr_db_st_val == st_val)
                    ? (uint8_t)(s_st.pass_clr_db_st_mask | st_mask) : st_mask;
                s_st.pass_clr_db_st_val  = st_val;
            }
            s_st.pass_clr_db_flags |= (uint8_t)flags;
        }
        s_st.pass_clr_db_valid = true;
        if (!s_st.pass_counted) {
            g_gx2.frame_passes++;
            s_st.pass_counted = true;
        }
        g_gx2.in_render_pass = true;
        s_st.pass_drew_any   = true;
        sync_draw_slow_flags();
    }
#if GX2_PROF
    prof_add_excl_rt_clr(&s_prof.clear_ns, _tcd0, _sub_rt0, _sub_clr0);
#endif
}

static __attribute__((noinline)) void handle_clear_texture(const CmdRec *r) {
#if GX2_PROF
    uint64_t _tct0     = prof_now();
    uint64_t _sub_rt0  = s_prof.rt_ns;
    uint64_t _sub_clr0 = s_prof.clear_ns;
    s_prof.clear_cnt++;
#endif
    if (__builtin_expect(s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db, 0)) {
        materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    }
    reset_pass_clear_tracking();
    const NvnClearTexRec *ct = (const NvnClearTexRec *)r->extra;
    if (ct->tex && !nvn_format_is_depth(ct->tex->format)) {
        if (pass_throttle_is_skipping_tex(ct->tex, false, ct->has_view ? &ct->view : NULL)) {
#if GX2_PROF
            prof_add_excl_rt_clr(&s_prof.clear_ns, _tct0, _sub_rt0, _sub_clr0);
#endif
            return;
        }
        Gx2TexBackend *cb_be = NULL;
        GX2ColorBuffer *cb = pass_rt_resolve_color_cached(
            ct->tex, ct->has_view ? 1u : 0u, ct->has_view ? &ct->view : NULL, &cb_be);
        if (cb) {
            bool is_full_rect = true;
            if (ct->region[3] > 0 && ct->region[4] > 0) {
                uint32_t mip = cb->viewMip;
                uint32_t log_w = (mip < 32u) ? (ct->tex->width  >> mip) : 1u;
                uint32_t log_h = (mip < 32u) ? (ct->tex->height >> mip) : 1u;
                if (!log_w) log_w = 1u;
                if (!log_h) log_h = 1u;
                uint32_t rx = (ct->region[0] > 0) ? (uint32_t)ct->region[0] : 0u;
                uint32_t ry = (ct->region[1] > 0) ? (uint32_t)ct->region[1] : 0u;
                uint32_t rw = (uint32_t)ct->region[3];
                uint32_t rh = (uint32_t)ct->region[4];
                if (rx > 0u || ry > 0u || rw < log_w || rh < log_h) {
                    is_full_rect = false;
                }
            }
            // Wave Q6: Elide redundant full-rect color clears when target mip/slice is already clean!
            if (r->x[6] == 0 && is_full_rect && cb_be &&
                rt_clean_matches_color(cb_be, cb->surface.image, cb->viewMip,
                                       cb->viewFirstSlice, cb->viewNumSlices, cb->surface.aa,
                                       ct->color_u32, 1.0f, 1.0f)) {
                sync_draw_slow_flags();
#if GX2_PROF
                prof_add_excl_rt_clr(&s_prof.clear_ns, _tct0, _sub_rt0, _sub_clr0);
#endif
                return;
            }
            if (cb_be && cb_be->needs_initial_clear) {
                bool full_clear = (is_full_rect &&
                                   cb->viewMip == 0u &&
                                   cb->viewFirstSlice == 0u &&
                                   cb_be->levels <= 1u &&
                                   cb_be->layers <= 1u);
                rt_clean_invalidate_be(cb_be);
                if (full_clear) {
                    cb_be->needs_initial_clear = false;
                    gx2_tex_sync_fast_flags(cb_be);
                } else {
                    if (g_gx2.in_render_pass) gx2_replay_end_active_pass();
                    gx2_tex_ensure_initial_clear(cb_be);
                    cb = gx2_tex_ensure_color_target(ct->tex, ct->has_view ? &ct->view : NULL);
                    if (!cb) {
#if GX2_PROF
                        prof_add_excl_rt_clr(&s_prof.clear_ns, _tct0, _sub_rt0, _sub_clr0);
#endif
                        return;
                    }
                }
                if (s_st.pass_need_init_clear) refresh_pass_need_init_clear();
            }
            float col[4];
            if (r->x[6] == 0) {
                memcpy(col, ct->color_u32, 16);
            } else if (r->x[6] == 1) {
                for (int k = 0; k < 4; k++) col[k] = (float)(int32_t)ct->color_u32[k];
            } else {
                for (int k = 0; k < 4; k++) col[k] = (float)ct->color_u32[k];
            }
            bool is_win   = (ct->tex->flags & NVN_TEX_HOST_WINDOW) != 0u;
            bool used_tri = (r->x[6] == 0) &&
                try_fast_tri_clear_color(cb, -1, col, 0xFu, is_win, 1.0f, 1.0f);
            if (!used_tri) {
                GX2ClearColor(cb, col[0], col[1], col[2], col[3]);
                g_gx2.ctx_dirty = true;
                if (g_gx2.in_render_pass) s_st.targets_dirty = true;
                gx2_replay_invalidate_state_cache();
            }
            // Wave J P3.2a: Lazy CB->TEX invalidation (flushed on first sample/copy/present via
            // ensure_tex_gpu_readable() inside resolve_one_texture_miss() / copy / present!).
            if (cb_be) {
                cb_be->cb_inval_dirty = true;
                if (cb->viewMip > 0u) {
                    cb_be->cb_inval_mip_dirty = true;
                } else {
                    gx2_tb_set_drs(cb_be, 1.0f, 1.0f);
                }
                gx2_tex_sync_fast_flags(cb_be);
                if (r->x[6] == 0 && is_full_rect) {
                    rt_clean_mark_color(cb_be, cb, ct->color_u32, 1.0f, 1.0f);
                } else {
                    rt_clean_invalidate_be(cb_be);
                }
                invalidate_last_tex_for_image(cb->surface.image);
            } else {
                rt_clean_invalidate_img(cb->surface.image);
                GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                              cb->surface.image, cb->surface.imageSize);
                if (cb->viewMip > 0u && cb->surface.mipmaps && cb->surface.mipmapSize) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  cb->surface.mipmaps, cb->surface.mipmapSize);
                }
            }
            g_gx2.frame_clears++;
        }
    } else if (ct->tex && nvn_format_is_depth(ct->tex->format)) {
        if (pass_throttle_is_skipping_tex(ct->tex, true, ct->has_view ? &ct->view : NULL)) {
#if GX2_PROF
            prof_add_excl_rt_clr(&s_prof.clear_ns, _tct0, _sub_rt0, _sub_clr0);
#endif
            return;
        }
        Gx2TexBackend *db_be = NULL;
        GX2DepthBuffer *db = pass_rt_resolve_depth_cached(
            ct->tex, ct->has_view ? 1u : 0u, ct->has_view ? &ct->view : NULL, &db_be);
        if (db) {
            float depth_val = 1.0f;
            if (r->x[6] == 0) {
                memcpy(&depth_val, &ct->color_u32[0], 4);
            } else if (r->x[6] == 1) {
                depth_val = (float)(int32_t)ct->color_u32[0];
            } else {
                depth_val = (float)ct->color_u32[0];
            }
            uint8_t st_val = (uint8_t)(ct->color_u32[1] & 0xFFu);
            GX2ClearFlags flags = nvn_format_has_stencil(ct->tex->format)
                                ? GX2_CLEAR_FLAGS_BOTH : GX2_CLEAR_FLAGS_DEPTH;
            uint32_t opt_rect[4] = { 0u, 0u, 0u, 0u };
            const uint32_t *rect_ptr = NULL;
            if (ct->region[3] > 0 && ct->region[4] > 0) {
                uint32_t mip = db->viewMip;
                uint32_t rtw = (mip < 32u) ? (db->surface.width  >> mip) : 1u;
                uint32_t rth = (mip < 32u) ? (db->surface.height >> mip) : 1u;
                if (!rtw) rtw = 1u;
                if (!rth) rth = 1u;
                uint32_t log_w = (mip < 32u) ? (ct->tex->width  >> mip) : 1u;
                uint32_t log_h = (mip < 32u) ? (ct->tex->height >> mip) : 1u;
                if (!log_w) log_w = 1u;
                if (!log_h) log_h = 1u;
                uint32_t rx = (ct->region[0] > 0) ? (uint32_t)ct->region[0] : 0u;
                uint32_t ry = (ct->region[1] > 0) ? (uint32_t)ct->region[1] : 0u;
                uint32_t rw = (uint32_t)ct->region[3];
                uint32_t rh = (uint32_t)ct->region[4];
                if (rx > 0u || ry > 0u || rw < log_w || rh < log_h) {
                    opt_rect[0] = (log_w > rtw) ? (uint32_t)(((uint64_t)rx * rtw) / log_w) : rx;
                    opt_rect[1] = (log_h > rth) ? (uint32_t)(((uint64_t)ry * rth) / log_h) : ry;
                    opt_rect[2] = (log_w > rtw) ? (uint32_t)(((uint64_t)rw * rtw + log_w - 1u) / log_w) : rw;
                    opt_rect[3] = (log_h > rth) ? (uint32_t)(((uint64_t)rh * rth + log_h - 1u) / log_h) : rh;
                    rect_ptr = opt_rect;
                }
            }
            uint32_t dbits_chk = 0u;
            memcpy(&dbits_chk, &depth_val, 4u);
            // Wave Q6: Elide redundant full-rect depth/stencil clears when target mip/slice is already clean!
            if (rect_ptr == NULL && db_be &&
                rt_clean_matches_depth(db_be, db->surface.image, db->viewMip,
                                       db->viewFirstSlice, db->viewNumSlices, db->surface.aa,
                                       (uint8_t)flags, dbits_chk,
                                       (flags & GX2_CLEAR_FLAGS_STENCIL) ? st_val : 0u,
                                       (flags & GX2_CLEAR_FLAGS_STENCIL) ? 0xFFu : 0u,
                                       1.0f, 1.0f)) {
                sync_draw_slow_flags();
#if GX2_PROF
                prof_add_excl_rt_clr(&s_prof.clear_ns, _tct0, _sub_rt0, _sub_clr0);
#endif
                return;
            }
            if (db_be && db_be->needs_initial_clear) {
                bool full_clear = (rect_ptr == NULL &&
                                   db->viewMip == 0u &&
                                   db->viewFirstSlice == 0u &&
                                   db_be->levels <= 1u &&
                                   db_be->layers <= 1u);
                rt_clean_invalidate_be(db_be);
                if (full_clear) {
                    db_be->needs_initial_clear = false;
                    gx2_tex_sync_fast_flags(db_be);
                } else {
                    if (g_gx2.in_render_pass) gx2_replay_end_active_pass();
                    gx2_tex_ensure_initial_clear(db_be);
                    db = gx2_tex_ensure_depth_target(ct->tex, ct->has_view ? &ct->view : NULL);
                    if (!db) {
#if GX2_PROF
                        prof_add_excl_rt_clr(&s_prof.clear_ns, _tct0, _sub_rt0, _sub_clr0);
#endif
                        return;
                    }
                }
                if (s_st.pass_need_init_clear) refresh_pass_need_init_clear();
            }
            bool used_tri = try_fast_tri_clear_depth_stencil(
                db, false, depth_val,
                (flags & GX2_CLEAR_FLAGS_DEPTH) != 0,
                st_val, 0xFFu,
                (flags & GX2_CLEAR_FLAGS_STENCIL) != 0,
                1.0f, 1.0f, rect_ptr);
            if (!used_tri) {
                GX2ClearDepthStencilEx(db, depth_val, st_val, flags);
                g_gx2.ctx_dirty = true;
                if (g_gx2.in_render_pass) s_st.targets_dirty = true;
                gx2_replay_invalidate_state_cache();
            }
            if (s_st.bound_db && s_st.bound_db != db && s_st.bound_db->surface.image == db->surface.image) {
                s_st.bound_db_val  = *db;
                s_st.bound_db      = &s_st.bound_db_val;
                s_st.bound_db_sgen = 0u;
            }
            // Wave J P3.2a: Lazy DB->TEX invalidation (flushed on first sample/copy/present via
            // ensure_tex_gpu_readable() inside resolve_one_texture_miss() / copy / present!).
            if (db_be) {
                if (db_be->db.hiZPtr) {
                    db_be->db_needs_expand = true;
                }
                db_be->db_inval_dirty = true;
                if (db->viewMip > 0u && db->surface.mipmaps && db->surface.mipmapSize) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  db->surface.mipmaps, db->surface.mipmapSize);
                }
                if (db->viewMip == 0u) {
                    gx2_tb_set_drs(db_be, 1.0f, 1.0f);
                }
                gx2_tex_sync_fast_flags(db_be);
                if (rect_ptr == NULL) {
                    uint32_t dbits = 0u;
                    memcpy(&dbits, &depth_val, 4u);
                    rt_clean_mark_depth(db_be, db, (uint8_t)flags, dbits,
                                        (flags & GX2_CLEAR_FLAGS_STENCIL) ? st_val : 0u,
                                        (flags & GX2_CLEAR_FLAGS_STENCIL) ? 0xFFu : 0u,
                                        1.0f, 1.0f);
                } else {
                    rt_clean_invalidate_be(db_be);
                }
                invalidate_last_tex_for_image(db->surface.image);
            } else {
                rt_clean_invalidate_img(db->surface.image);
                GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                              db->surface.image, db->surface.imageSize);
                if (db->viewMip > 0u && db->surface.mipmaps && db->surface.mipmapSize) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  db->surface.mipmaps, db->surface.mipmapSize);
                }
            }
            g_gx2.frame_clears++;
        }
    }
    sync_draw_slow_flags();
#if GX2_PROF
    prof_add_excl_rt_clr(&s_prof.clear_ns, _tct0, _sub_rt0, _sub_clr0);
#endif
}

static __attribute__((noinline)) void handle_clear_buffer(const CmdRec *r) {
    upd_ubo_flush_dirty();
    uint64_t addr = r->x[0];
    uint64_t size = r->x[1];
    uint32_t val  = (uint32_t)r->x[2];
    if (addr >= GUEST_LO && size && addr + size <= GUEST_HI) {
        settled_clean_attr_invalidate();
        s_sub_had_attr_mut = true;
        zc_guard_cpu_mutation(addr, size);
        uint32_t *dst = (uint32_t *)g_ptr(addr);
        uint32_t words = (uint32_t)(size / 4ull);
        for (uint32_t i = 0; i < words; i++) le_st32(dst + i, val);
        backend_pool_written(addr, size);
        refresh_tex_mut_gen();
    }
}

static __attribute__((noinline)) void handle_draw_arrays_indirect(const CmdRec *r) {
    uint64_t ind = r->x[1];
    if (ind) {
        CmdDrawArraysRec syn;
        syn.op        = (uint16_t)CMD_DRAW_ARRAYS;
        syn.hdr_sz    = (uint8_t)sizeof(CmdDrawArraysRec);
        syn.flags     = (uint8_t)(r->x[0] & 0xFu);
        syn.size      = (uint32_t)sizeof(CmdDrawArraysRec);
        syn.first     = g_ld32(ind + 8);  // first
        syn.count     = g_ld32(ind + 0);  // count
        syn.base_inst = g_ld32(ind + 12); // baseInstance
        syn.inst_cnt  = g_ld32(ind + 4);  // instanceCount
        execute_draw((const CmdHdr *)&syn, false);
    }
}

static __attribute__((noinline)) void handle_draw_elements_indirect(const CmdRec *r) {
    uint64_t ind = r->x[3];
    if (ind) {
        uint32_t idx_nvn = (uint32_t)r->x[1];
        uint64_t idx_sz  = (idx_nvn == 2u) ? 4ull : 2ull;
        CmdDrawElemRec syn;
        syn.op        = (uint16_t)CMD_DRAW_ELEMENTS;
        syn.hdr_sz    = (uint8_t)sizeof(CmdDrawElemRec);
        syn.flags     = (uint8_t)((r->x[0] & 0xFu) | ((idx_nvn & 3u) << 4));
        syn.size      = (uint32_t)sizeof(CmdDrawElemRec);
        syn.idx_addr  = r->x[2] + (uint64_t)g_ld32(ind + 8) * idx_sz; // indexAddr + firstIndex
        syn.count     = g_ld32(ind + 0);  // count
        syn.base_vtx  = g_ld32(ind + 12); // baseVertex
        syn.base_inst = g_ld32(ind + 16); // baseInstance
        syn.inst_cnt  = g_ld32(ind + 4);  // instanceCount
        execute_draw((const CmdHdr *)&syn, true);
    }
}

static __attribute__((noinline)) void handle_dispatch(const CmdRec *r) {
    upd_ubo_flush_dirty();
    if (!s_st.program || !(s_st.program->stage_mask & (1u << 5)) || !s_st.program->stages[5].hash) {
        return;
    }
    uint64_t cs_hash = s_st.program->stages[5].hash;
    if (gx2_shader_lookup_hashes(WSHP_HASH_CAS_VS, cs_hash) == NULL) {
        static uint64_t s_seen_noop_cs[32];
        static uint32_t s_seen_noop_cnt = 0u;
        bool seen = false;
        for (uint32_t i = 0; i < s_seen_noop_cnt; i++) {
            if (s_seen_noop_cs[i] == cs_hash) { seen = true; break; }
        }
        if (!seen) {
            if (s_seen_noop_cnt < 32u) s_seen_noop_cs[s_seen_noop_cnt++] = cs_hash;
            Gx2ComputeBindings cb;
            memset(&cb, 0, sizeof cb);
            memcpy(cb.ubos,     s_st.ubos[5],        sizeof cb.ubos);
            memcpy(cb.ssbos,    s_st.ssbos[5],       sizeof cb.ssbos);
            memcpy(cb.textures, s_st.tex_handles[5], sizeof cb.textures);
            memcpy(cb.images,   s_st.img_handles[5], sizeof cb.images);
            cb.tex_pool = s_st.tex_pool;
            cb.smp_pool = s_st.smp_pool;
            gx2_compute_dispatch(s_st.program, (uint32_t)r->x[0], (uint32_t)r->x[1], (uint32_t)r->x[2], &cb);
        }
        return;
    }
    gx2_replay_end_active_pass();
    gx2_replay_flush_staged_cpu_to_gpu();
    gx2_tex_flush_pending_uploads();
    Gx2ComputeBindings cb;
    memset(&cb, 0, sizeof cb);
    memcpy(cb.ubos,     s_st.ubos[5],        sizeof cb.ubos);
    memcpy(cb.ssbos,    s_st.ssbos[5],       sizeof cb.ssbos);
    memcpy(cb.textures, s_st.tex_handles[5], sizeof cb.textures);
    memcpy(cb.images,   s_st.img_handles[5], sizeof cb.images);
    cb.tex_pool = s_st.tex_pool;
    cb.smp_pool = s_st.smp_pool;
    gx2_compute_dispatch(s_st.program, (uint32_t)r->x[0], (uint32_t)r->x[1], (uint32_t)r->x[2], &cb);
    rt_clean_invalidate_all();
    ring_caches_invalidate();
    static_ubo_invalidate_all(false);
    gx2_replay_invalidate_state_cache();
}

static __attribute__((noinline)) void handle_dispatch_indirect(const CmdRec *r) {
    upd_ubo_flush_dirty();
    uint64_t ind = r->x[0];
    if (!ind) return;
    if (!s_st.program || !(s_st.program->stage_mask & (1u << 5)) || !s_st.program->stages[5].hash) {
        return;
    }
    if (gx2_shader_lookup_hashes(WSHP_HASH_CAS_VS, s_st.program->stages[5].hash) == NULL) {
        return;
    }
    gx2_replay_end_active_pass();
    gx2_replay_flush_staged_cpu_to_gpu();
    gx2_tex_flush_pending_uploads();
    Gx2ComputeBindings cb;
    memset(&cb, 0, sizeof cb);
    memcpy(cb.ubos,     s_st.ubos[5],        sizeof cb.ubos);
    memcpy(cb.ssbos,    s_st.ssbos[5],       sizeof cb.ssbos);
    memcpy(cb.textures, s_st.tex_handles[5], sizeof cb.textures);
    memcpy(cb.images,   s_st.img_handles[5], sizeof cb.images);
    cb.tex_pool = s_st.tex_pool;
    cb.smp_pool = s_st.smp_pool;
    gx2_compute_dispatch(s_st.program, g_ld32(ind + 0), g_ld32(ind + 4), g_ld32(ind + 8), &cb);
    rt_clean_invalidate_all();
    ring_caches_invalidate();
    static_ubo_invalidate_all(false);
    gx2_replay_invalidate_state_cache();
}

static __attribute__((noinline)) void handle_copy_b2b(const CmdRec *r) {
    upd_ubo_flush_dirty();
#if GX2_PROF
    uint64_t _tcb0 = prof_now();
    s_prof.copy_b2b_cnt++;
#endif
    uint64_t src = r->x[0], dst = r->x[1], sz = r->x[2];
    if (src >= GUEST_LO && dst >= GUEST_LO && sz &&
        src + sz <= GUEST_HI && dst + sz <= GUEST_HI) {
        settled_clean_attr_invalidate();
        s_sub_had_attr_mut = true;
        zc_guard_cpu_mutation(dst, sz);
        memcpy(g_ptr(dst), g_cptr(src), (size_t)sz);
        backend_pool_written(dst, sz);
        refresh_tex_mut_gen();
    }
#if GX2_PROF
    s_prof.copy_b2b_ns += prof_now() - _tcb0;
#endif
}

static __attribute__((noinline)) void handle_copy_b2t(const CmdRec *r) {
    upd_ubo_flush_dirty();
#if GX2_PROF
    uint64_t _tbt0 = prof_now();
    s_prof.copy_b2t_cnt++;
#endif
    gx2_replay_end_active_pass();
    gx2_replay_flush_staged_cpu_to_gpu();
    reset_pass_clear_tracking();
    const NvnTexRefRec *tr = (const NvnTexRefRec *)r->extra;
    if (tr->tex && r->x[0]) {
        uint32_t mip        = tr->has_view && (tr->view.setmask & 1u) ? tr->view.base_level : 0u;
        uint32_t base_slice = tr->has_view && (tr->view.setmask & 2u) ? tr->view.min_layer  : 0u;
        uint32_t xoff       = tr->region[0] > 0 ? (uint32_t)tr->region[0] : 0u;
        uint32_t yoff       = tr->region[1] > 0 ? (uint32_t)tr->region[1] : 0u;
        uint32_t zoff       = tr->region[2] > 0 ? (uint32_t)tr->region[2] : 0u;
        uint32_t w          = tr->region[3] > 0 ? (uint32_t)tr->region[3] : tr->tex->width;
        uint32_t h          = tr->region[4] > 0 ? (uint32_t)tr->region[4] : tr->tex->height;
        uint32_t depth      = tr->region[5] > 0 ? (uint32_t)tr->region[5] : 1u;
        if (tr->tex->backend) {
#ifdef __WIIU__
            if (depth == 1u) {
                rt_clean_invalidate_be_mip_slice((Gx2TexBackend *)tr->tex->backend, mip, base_slice + zoff);
            } else {
                rt_clean_invalidate_be((Gx2TexBackend *)tr->tex->backend);
            }
#else
            rt_clean_invalidate_be((Gx2TexBackend *)tr->tex->backend);
#endif
        }
        uint64_t img_stride = s_st.copy_image_stride;
        if (depth > 1u && img_stride == 0ull) {
            const FormatInfo *fi = tr->tex->layout.fmt ? tr->tex->layout.fmt : nvn_format_info(tr->tex->format);
            uint32_t bw  = (fi && fi->bw)  ? fi->bw  : 1u;
            uint32_t bh  = (fi && fi->bh)  ? fi->bh  : 1u;
            uint32_t bpb = (fi && fi->bpb) ? fi->bpb : 4u;
            uint32_t wb  = (w + bw - 1u) / bw;
            uint32_t hb  = (h + bh - 1u) / bh;
            uint64_t row_stride = s_st.copy_row_stride ? s_st.copy_row_stride : ((uint64_t)wb * (uint64_t)bpb);
            img_stride = row_stride * (uint64_t)hb;
        }
        uint64_t src_addr = r->x[0];
        for (uint32_t d = 0u; d < depth; d++) {
            uint64_t slice_src = src_addr + (uint64_t)d * img_stride;
            if (slice_src < GUEST_LO || slice_src >= GUEST_HI) break;
            gx2_tex_upload_linear_region(tr->tex, (const uint8_t *)g_cptr(slice_src),
                                         (uint32_t)s_st.copy_row_stride,
                                         xoff, yoff, w, h, mip, base_slice + zoff + d);
        }
        refresh_tex_mut_gen();
    }
#if GX2_PROF
    s_prof.copy_b2t_ns += prof_now() - _tbt0;
#endif
}

static __attribute__((noinline)) void handle_copy_t2b(const CmdRec *r) {
    upd_ubo_flush_dirty();
    gx2_replay_end_active_pass();
    gx2_tex_flush_pending_uploads();
    gx2_replay_flush_staged_cpu_to_gpu();
    reset_pass_clear_tracking();
    const NvnTexRefRec *tr = (const NvnTexRefRec *)r->extra;
    uint64_t dst_addr = r->x[3];
    if (!tr || !tr->tex || dst_addr < GUEST_LO || dst_addr >= GUEST_HI) {
        return;
    }
    uint32_t mip        = tr->has_view && (tr->view.setmask & 1u) ? tr->view.base_level : 0u;
    uint32_t base_slice = tr->has_view && (tr->view.setmask & 2u) ? tr->view.min_layer  : 0u;
    uint32_t xoff       = tr->region[0] > 0 ? (uint32_t)tr->region[0] : 0u;
    uint32_t yoff       = tr->region[1] > 0 ? (uint32_t)tr->region[1] : 0u;
    uint32_t zoff       = tr->region[2] > 0 ? (uint32_t)tr->region[2] : 0u;
    uint32_t mip_w      = tr->tex->width  >> mip; if (!mip_w) mip_w = 1u;
    uint32_t mip_h      = tr->tex->height >> mip; if (!mip_h) mip_h = 1u;
    uint32_t w          = tr->region[3] > 0 ? (uint32_t)tr->region[3] : mip_w;
    uint32_t h          = tr->region[4] > 0 ? (uint32_t)tr->region[4] : mip_h;
    uint32_t depth      = tr->region[5] > 0 ? (uint32_t)tr->region[5] : 1u;
    uint32_t layer      = base_slice + zoff;

    const FormatInfo *fi = tr->tex->layout.fmt ? tr->tex->layout.fmt : nvn_format_info(tr->tex->format);
    uint32_t bw  = (fi && fi->bw)  ? fi->bw  : 1u;
    uint32_t bh  = (fi && fi->bh)  ? fi->bh  : 1u;
    uint32_t bpb = (fi && fi->bpb) ? fi->bpb : 4u;
    uint32_t wb  = (w + bw - 1u) / bw;
    uint32_t hb  = (h + bh - 1u) / bh;
    uint64_t tight_row  = (uint64_t)wb * (uint64_t)bpb;
    uint64_t row_stride = s_st.copy_row_stride ? s_st.copy_row_stride : tight_row;
    if (row_stride < tight_row) row_stride = tight_row;
    if (row_stride == 0ull || row_stride > 0xFFFFFFFFull || hb == 0u) {
        return;
    }
    uint32_t dst_row_pitch   = (uint32_t)row_stride;
    uint64_t dst_slice_bytes = row_stride * (uint64_t)hb;
    uint64_t img_stride      = s_st.copy_image_stride ? s_st.copy_image_stride : dst_slice_bytes;

    if (tr->tex->backend) {
        ensure_tex_gpu_readable((Gx2TexBackend *)tr->tex->backend);
    }
    for (uint32_t z = 0u; z < depth; z++) {
        uint64_t off = (uint64_t)z * img_stride;
        if (off > (GUEST_HI - dst_addr)) break;
        uint64_t slice_dst = dst_addr + off;
        if (slice_dst < GUEST_LO || slice_dst >= GUEST_HI ||
            dst_slice_bytes > (GUEST_HI - slice_dst)) {
            break;
        }
        zc_guard_cpu_mutation(slice_dst, dst_slice_bytes);
        gx2_tex_readback_linear_region(tr->tex, (uint8_t *)g_ptr(slice_dst),
                                       dst_row_pitch, xoff, yoff, w, h, mip, layer + z);
        backend_pool_written(slice_dst, dst_slice_bytes);
        gx2_guest_mark_dirty(slice_dst, dst_slice_bytes);
        settled_clean_attr_invalidate();
        s_sub_had_attr_mut = true;
    }
    refresh_tex_mut_gen();
}

static __attribute__((noinline)) void handle_copy_t2t(const CmdRec *r) {
    upd_ubo_flush_dirty();
#if GX2_PROF
    uint64_t _ttt0 = prof_now();
    s_prof.copy_t2t_cnt++;
#endif
    gx2_replay_end_active_pass();
    reset_pass_clear_tracking();
    const NvnTexRefRec *tr = (const NvnTexRefRec *)r->extra;
    if (tr[0].tex && tr[1].tex) {
        uint32_t smip     = tr[0].has_view && (tr[0].view.setmask & 1u) ? tr[0].view.base_level : 0u;
        uint32_t sbase_sl = tr[0].has_view && (tr[0].view.setmask & 2u) ? tr[0].view.min_layer  : 0u;
        uint32_t dmip     = tr[1].has_view && (tr[1].view.setmask & 1u) ? tr[1].view.base_level : 0u;
        uint32_t dbase_sl = tr[1].has_view && (tr[1].view.setmask & 2u) ? tr[1].view.min_layer  : 0u;
        uint32_t szoff    = tr[0].region[2] > 0 ? (uint32_t)tr[0].region[2] : 0u;
        uint32_t dzoff    = tr[1].region[2] > 0 ? (uint32_t)tr[1].region[2] : 0u;
        uint32_t sdepth   = tr[0].region[5] > 0 ? (uint32_t)tr[0].region[5] : 1u;
        uint32_t ddepth   = tr[1].region[5] > 0 ? (uint32_t)tr[1].region[5] : sdepth;
        uint32_t depth    = (ddepth < sdepth) ? ddepth : sdepth;
        if (depth == 0u) depth = 1u;
        if (tr[0].tex->backend) ensure_tex_gpu_readable((Gx2TexBackend *)tr[0].tex->backend);
        if (tr[1].tex->backend) {
#ifdef __WIIU__
            if (depth == 1u) {
                rt_clean_invalidate_be_mip_slice((Gx2TexBackend *)tr[1].tex->backend, dmip, dbase_sl + dzoff);
            } else {
                rt_clean_invalidate_be((Gx2TexBackend *)tr[1].tex->backend);
            }
#else
            rt_clean_invalidate_be((Gx2TexBackend *)tr[1].tex->backend);
#endif
            if (tr[0].region[3] > 0 && tr[0].region[4] > 0) {
                ensure_tex_gpu_readable((Gx2TexBackend *)tr[1].tex->backend);
            }
        }
        gx2_replay_flush_staged_cpu_to_gpu();
        for (uint32_t d = 0u; d < depth; d++) {
            uint32_t ssl = sbase_sl + szoff + d;
            uint32_t dsl = dbase_sl + dzoff + d;
            if (tr[0].region[3] > 0 && tr[0].region[4] > 0) {
                gx2_tex_copy_surface_region_queued(
                    tr[0].tex, smip, ssl,
                    tr[0].region[0], tr[0].region[1], tr[0].region[3], tr[0].region[4],
                    tr[1].tex, dmip, dsl,
                    tr[1].region[0], tr[1].region[1]);
            } else {
                gx2_tex_copy_surface_queued(tr[0].tex, smip, ssl, tr[1].tex, dmip, dsl);
            }
        }
        refresh_tex_mut_gen();
    }
#if GX2_PROF
    s_prof.copy_t2t_ns += prof_now() - _ttt0;
#endif
}

static __attribute__((noinline)) void handle_downsample(const CmdRec *r) {
    upd_ubo_flush_dirty();
#if GX2_PROF
    uint64_t _tds0 = prof_now();
    s_prof.copy_t2t_cnt++;
#endif
    gx2_replay_end_active_pass();
    reset_pass_clear_tracking();
    const NvnTexRefRec *tr = (const NvnTexRefRec *)r->extra;
    if (tr[0].tex && tr[1].tex) {
        uint32_t smip = tr[0].has_view && (tr[0].view.setmask & 1u) ? tr[0].view.base_level : 0u;
        uint32_t ssl  = tr[0].has_view && (tr[0].view.setmask & 2u) ? tr[0].view.min_layer  : 0u;
        uint32_t dmip = tr[1].has_view && (tr[1].view.setmask & 1u) ? tr[1].view.base_level : 0u;
        uint32_t dsl  = tr[1].has_view && (tr[1].view.setmask & 2u) ? tr[1].view.min_layer  : 0u;
        if (tr[0].tex->backend) ensure_tex_gpu_readable((Gx2TexBackend *)tr[0].tex->backend);
        if (tr[1].tex->backend) {
#ifdef __WIIU__
            rt_clean_invalidate_be_mip_slice((Gx2TexBackend *)tr[1].tex->backend, dmip, dsl);
#else
            rt_clean_invalidate_be((Gx2TexBackend *)tr[1].tex->backend);
#endif
        }
        gx2_replay_flush_staged_cpu_to_gpu();
        gx2_tex_copy_surface_queued(tr[0].tex, smip, ssl, tr[1].tex, dmip, dsl);
    }
#if GX2_PROF
    s_prof.copy_t2t_ns += prof_now() - _tds0;
#endif
}

static __attribute__((noinline)) void handle_update_uniform_buffer(const CmdRec2 *r) {
#if GX2_PROF
    uint64_t _tu0 = prof_now();
    s_prof.ubo_updates++;
#endif
    // (addr = buffer + offset in x[0], dataSize in x[1], payload at +sizeof(CmdRec2))
    uint64_t addr = r->x[0];
    uint64_t sz   = r->x[1];
    if (addr >= GUEST_LO && sz && addr + sz <= GUEST_HI) {
        // Wave Q10 G1: Check 4 KiB VBO/IBO occupancy bitmap + 64 KiB settled-clean attr bitmap
        // BEFORE mutating so unrelated UBO updates (~25/f) preserve dgen_epoch_settled &
        // s_settled_clean_attr_bmp while exact-counting Core 0's own non-attr dgen bumps!
        bool attr_overlap = false;
        uint32_t up0 = 0u, up1 = 0u;
        if (__builtin_expect(coh_page_range(addr, sz, &up0, &up1), 1)) {
            attr_overlap = attr_occ_overlaps_4k(up0, up1);
            if (__builtin_expect(!attr_overlap && s_settled_clean_attr_any, 0)) {
                uint32_t gp0 = up0 >> 4;
                uint32_t gp1 = up1 >> 4;
                for (uint32_t gp = gp0; gp <= gp1 && gp < GX2_DIRTY_PAGES; gp++) {
                    if ((s_settled_clean_attr_bmp[gp >> 5] & (1u << (gp & 31u))) != 0u) {
                        attr_overlap = true;
                        break;
                    }
                }
            }
        } else {
            attr_overlap = true;
        }
        zc_guard_cpu_mutation(addr, sz);
        void *hp = g_ptr(addr);
        memcpy(hp, (const uint8_t *)r + sizeof(CmdRec2), (size_t)sz);
        gx2_guest_mark_dirty(addr, sz);
        if (__builtin_expect(attr_overlap, 0)) {
            settled_clean_attr_invalidate();
            s_sub_had_attr_mut = true;
        } else {
            s_sub_nonattr_upd_bumps++;
        }
        // Defer & coalesce CMD_UPDATE_UNIFORM_BUFFER GX2Invalidate across interleaved Bind*/Set*
        // state ops into [s_upd_dirty_lo, s_upd_dirty_hi) until an action op (Draw/Dispatch/Copy/
        // ClearBuffer/Fence/Call/End); flush early if gap > 16 KiB or span > 64 KiB to avoid
        // inflating invalidation size across disjoint ranges.
        uint64_t end = addr + sz;
        if (s_upd_dirty_pending) {
            uint64_t new_lo = (addr < s_upd_dirty_lo) ? addr : s_upd_dirty_lo;
            uint64_t new_hi = (end  > s_upd_dirty_hi) ? end  : s_upd_dirty_hi;
            uint64_t gap    = (addr > s_upd_dirty_hi) ? (addr - s_upd_dirty_hi)
                            : ((s_upd_dirty_lo > end) ? (s_upd_dirty_lo - end) : 0ull);
            if (gap > 16384ull || (new_hi - new_lo) > 65536ull) {
                upd_ubo_flush_dirty();
                s_upd_dirty_lo      = addr;
                s_upd_dirty_hi      = end;
                s_upd_dirty_pending = true;
            } else {
                s_upd_dirty_lo = new_lo;
                s_upd_dirty_hi = new_hi;
            }
        } else {
            s_upd_dirty_lo      = addr;
            s_upd_dirty_hi      = end;
            s_upd_dirty_pending = true;
        }
        s_st.draw_slow_flags |= DRAW_SLOW_UPD_UBO;
    }
#if GX2_PROF
    s_prof.upd_ubo_ns += prof_now() - _tu0;
#endif
}

static __attribute__((noinline)) void handle_barrier(void) {
    upd_ubo_flush_dirty();
    static_ubo_on_barrier();
#ifdef __WIIU__
    refresh_tex_mut_gen();
#endif
    // Wave Q4 C1: Only materialize pending clears in handle_barrier() when a pending RT is currently
    // bound as a sampled texture; ensure_tex_gpu_readable() & copy ops already materialize before reading!
    if (__builtin_expect((s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db) &&
                         (s_st.rt_bound_tex_mask[0] | s_st.rt_bound_tex_mask[1]) != 0u, 0)) {
        uint8_t mat_cb = 0u;
        bool    mat_db = false;
        if (s_st.pending_rt_bind) {
            uint8_t cm = s_st.pending_clr_cb_mask;
            while (cm) {
                int i = __builtin_ctz(cm);
                cm &= (uint8_t)(cm - 1u);
                if (i < s_st.pending_rt_count && s_st.pending_rt_rec.tex[i] &&
                    s_st.pending_rt_rec.tex[i]->backend) {
                    const Gx2TexBackend *be = (const Gx2TexBackend *)s_st.pending_rt_rec.tex[i]->backend;
                    if (is_image_bound_in_last_tex(be->tex.surface.image)) {
                        mat_cb |= (uint8_t)(1u << i);
                    }
                }
            }
            if (s_st.pending_clr_db && s_st.pending_rt_rec.depth &&
                s_st.pending_rt_rec.depth->backend) {
                const Gx2TexBackend *dbe = (const Gx2TexBackend *)s_st.pending_rt_rec.depth->backend;
                if (is_image_bound_in_last_tex(dbe->tex.surface.image)) {
                    mat_db = true;
                }
            }
        } else {
            uint8_t cm = s_st.pending_clr_cb_mask;
            while (cm) {
                int i = __builtin_ctz(cm);
                cm &= (uint8_t)(cm - 1u);
                if (i < s_st.rt_count && s_st.bound_cb[i] &&
                    is_image_bound_in_last_tex(s_st.bound_cb[i]->surface.image)) {
                    mat_cb |= (uint8_t)(1u << i);
                }
            }
            if (s_st.pending_clr_db && s_st.bound_db &&
                is_image_bound_in_last_tex(s_st.bound_db->surface.image)) {
                mat_db = true;
            }
        }
        if (mat_cb != 0u || mat_db) {
            materialize_pending_clears(mat_cb, mat_db);
        }
    }
#if GX2_PROF
    uint64_t _tbr0 = prof_now();
    s_prof.barriers++;
#endif
    if (g_gx2.initialized && g_gx2.in_render_pass && s_st.pass_drew_any) {
        for (int i = 0; i < s_st.rt_count; i++) {
            if (s_st.bound_cb[i] && s_st.bound_cb[i]->surface.image) {
                const void *img = s_st.bound_cb[i]->surface.image;
                Gx2TexBackend *cb_be = (s_st.rt_color[i] && s_st.rt_color[i]->backend)
                                     ? (Gx2TexBackend *)s_st.rt_color[i]->backend : NULL;
                if (!cb_be || (cb_be->cb_inval_dirty && is_image_bound_in_last_tex(img))) {
                    GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                  (void *)img, s_st.bound_cb[i]->surface.imageSize);
                    if (cb_be) {
                        if (cb_be->cb_inval_mip_dirty && cb_be->tex.surface.mipmaps && cb_be->tex.surface.mipmapSize) {
                            GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                                          cb_be->tex.surface.mipmaps, cb_be->tex.surface.mipmapSize);
                        }
                        cb_be->cb_inval_dirty     = false;
                        cb_be->cb_inval_mip_dirty = false;
                        gx2_tex_sync_fast_flags(cb_be);
                    }
                    s_st.pass_cb_marked_dirty = false;
                    s_st.pass_rt_dirty_done   = false;
                }
            }
        }
        if (s_st.bound_db && s_st.bound_db->surface.image) {
            const void *img = s_st.bound_db->surface.image;
            Gx2TexBackend *db_be = (s_st.rt_depth && s_st.rt_depth->backend)
                                 ? (Gx2TexBackend *)s_st.rt_depth->backend : NULL;
            if (db_be && db_be->db_needs_expand && is_image_bound_in_last_tex(img)) {
                expand_depth_if_needed(db_be);
                s_st.pass_db_marked_dirty = false;
                s_st.pass_rt_dirty_done   = false;
            } else if (!db_be || (db_be->db_inval_dirty && is_image_bound_in_last_tex(img))) {
                GX2Invalidate(GX2_INVALIDATE_MODE_DEPTH_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                              (void *)img, s_st.bound_db->surface.imageSize);
                invalidate_last_tex_for_image(img);
                if (db_be) {
                    db_be->db_inval_dirty = false;
                    gx2_tex_sync_fast_flags(db_be);
                }
                s_st.pass_db_marked_dirty = false;
                s_st.pass_rt_dirty_done   = false;
            }
        }
        sync_draw_slow_flags();
    }
#if GX2_PROF
    s_prof.barrier_ns += prof_now() - _tbr0;
#endif
}

// ================================================================== Command list execution
static void handle_fence_sync(const CmdRec1 *r) {
    // Replaying a fence on the CPU is not GPU completion. Publish a real GX2
    // retirement fence after all preceding staged writes and GPU commands.
    upd_ubo_flush_dirty();
    gx2_replay_flush_staged_cpu_to_gpu();
    nvn_sync_set_seq(r->x[0], backend_fence_seq());
    static uint32_t fence_diag_count;
    if (fence_diag_count++ < 4u) {
        LOG("[nvn/sync] command fence published with GPU retirement sequence\n");
    }
}

static __attribute__((noinline)) void replay_list_cold_op(const CmdHdr *h, uint32_t op, const uint8_t *p) {
    const uint8_t *extra = p + h->hdr_sz;
    switch (op) {
    case CMD_BIND_BLEND: {
        uint8_t tgt = extra[0] & 7u;
        if (!eq8_u32(s_st.blend[tgt], extra)) {
            memcpy(s_st.blend[tgt], extra, 8);
            s_st.dirty_flags      |= DIRTY_FF_BLEND;
            s_st.dirty_blend_mask |= (uint8_t)(1u << tgt);
        }
        break;
    }
    case CMD_BIND_CHANNEL_MASK: {
        uint32_t cm = *(const acnh_u32u *)extra;
        if (cm != s_st.channel_mask) {
            s_st.channel_mask = cm;
            s_st.dirty_flags |= DIRTY_FF_CMASK;
        }
        break;
    }
    case CMD_BIND_COLOR:
        if (!eq4_u32(s_st.color_state, extra)) {
            if (s_st.color_state[0] != extra[0] || s_st.color_state[1] != extra[1]) {
                s_st.dirty_flags |= DIRTY_FF_BLEND;
            }
            if (s_st.color_state[2] != extra[2]) {
                s_st.dirty_flags |= DIRTY_FF_ATEST;
            }
            *(acnh_u32u *)s_st.color_state = *(const acnh_u32u *)extra;
        }
        break;
    case CMD_BIND_DEPTH_STENCIL:
        if (!eq8_u32(s_st.ds_state, extra)) {
            memcpy(s_st.ds_state, extra, 8);
            s_st.dirty_flags |= DIRTY_FF_DS;
        }
        break;
    case CMD_BIND_MULTISAMPLE: {
        _Static_assert((sizeof(NvnMultisampleStateRec) & 3u) == 0u,
                       "NvnMultisampleStateRec must be 4-byte multiple");
        if (!eq_u32n(&s_st.ms_state, extra, (uint32_t)(sizeof s_st.ms_state / 4u))) {
            memcpy(&s_st.ms_state, extra, sizeof s_st.ms_state);
            s_st.dirty_flags |= DIRTY_FF_MISC;
        }
        break;
    }
    case CMD_BIND_POLYGON:
        if (!eq4_u32(s_st.poly_state, extra)) {
            *(acnh_u32u *)s_st.poly_state = *(const acnh_u32u *)extra;
            s_st.dirty_flags |= DIRTY_FF_POLY;
        }
        break;
    case CMD_BIND_VERTEX_ATTRIB: {
        int n = (int)((const CmdRec1 *)p)->x[0];
        if (n < 0)  n = 0;
        if (n > 16) n = 16;
        if (n != s_st.nattrib || (n > 0 && !eq_u32n(s_st.attribs, extra, (uint32_t)n))) {
            s_st.nattrib = n;
            const acnh_u32u *src_a = (const acnh_u32u *)extra;
            uint16_t bmask = 0u;
            for (int i = 0; i < n; i++) {
                uint32_t a = src_a[i];
                s_st.attribs[i] = a;
                if ((a & 0xFFu) != 0u && ((a >> 8) & 0x1Fu) < 16u) {
                    bmask |= (uint16_t)(1u << i);
                }
            }
            s_st.bound_attrib_mask = bmask;
            s_st.dirty_flags |= DIRTY_FETCH;
        }
        break;
    }
    case CMD_BIND_VERTEX_STREAM:
        handle_bind_vertex_stream((const CmdRec1 *)p);
        break;
    case CMD_BIND_STORAGE_BUFFERS: {
        const CmdBindRec *rb = (const CmdBindRec *)p;
        uint32_t stg   = rb->a;
        uint32_t first = rb->b;
        uint32_t count = rb->c;
        const NvnBufRange *br = (const NvnBufRange *)extra;
        if (stg < 6u) {
            bool changed = false;
            for (uint32_t i = 0; i < count && (first + i) < 16u; i++) {
                uint32_t sl = first + i;
                if (s_st.ssbos[stg][sl].address != br[i].address ||
                    s_st.ssbos[stg][sl].size    != br[i].size) {
                    s_st.ssbos[stg][sl] = br[i];
                    changed = true;
                    if (stg < 2u) {
                        if (br[i].address && br[i].size) s_st.ssbo_bound_mask[stg] |=  (uint16_t)(1u << sl);
                        else                             s_st.ssbo_bound_mask[stg] &= (uint16_t)~(1u << sl);
                    }
                }
            }
            if (changed && stg < 2u) {
                s_st.ssbo_dirty = true;
                dirty_all_res_masks();
            }
        }
        break;
    }
    case CMD_BIND_IMAGES: {
        const CmdBindRec *rb = (const CmdBindRec *)p;
        uint32_t stg   = rb->a;
        uint32_t first = rb->b;
        uint32_t count = rb->c;
        const uint64_t *hs = (const uint64_t *)extra;
        if (stg < 6u) {
            for (uint32_t i = 0; i < count && (first + i) < 8u; i++) {
                s_st.img_handles[stg][first + i] = hs[i];
            }
        }
        break;
    }
    case CMD_SET_TEXTURE_POOL: {
        NvnDescPool *np = (NvnDescPool *)(uintptr_t)((const CmdRec1 *)p)->x[0];
        uint32_t tpg = __atomic_load_n(&g_nvn_tex_pool_write_gen, __ATOMIC_ACQUIRE);
        if (tpg != s_st.cur_tex_pool_gen) {
            s_st.cur_tex_pool_gen      = tpg;
            s_st.cur_tex_pool_gen_even = ((tpg & 1u) == 0u && tpg != 0u) ? tpg : 0xFFFFFFFFu;
#ifdef __WIIU__
            s_tex_fast_valid_mask[0]   = 0u;
            s_tex_fast_valid_mask[1]   = 0u;
#endif
        }
        s_st.tex_pool_quiescent = ((tpg & 1u) == 0u && tpg != 0u);
        if (np != s_st.tex_pool) {
            s_st.tex_pool = np;
            memset(s_st.last_tex_slot, 0, sizeof s_st.last_tex_slot);
#ifdef __WIIU__
            tex_fast_l1_clear_all();
#endif
            dirty_all_res_masks();
        }
        break;
    }
    case CMD_SET_SAMPLER_POOL: {
        NvnDescPool *np = (NvnDescPool *)(uintptr_t)((const CmdRec1 *)p)->x[0];
        uint32_t spg = __atomic_load_n(&g_nvn_smp_pool_write_gen, __ATOMIC_ACQUIRE);
        if (spg != s_st.cur_smp_pool_gen) {
            s_st.cur_smp_pool_gen      = spg;
            s_st.cur_smp_pool_gen_even = ((spg & 1u) == 0u && spg != 0u) ? spg : 0xFFFFFFFFu;
#ifdef __WIIU__
            s_tex_fast_valid_mask[0]   = 0u;
            s_tex_fast_valid_mask[1]   = 0u;
#endif
        }
        s_st.smp_pool_quiescent = ((spg & 1u) == 0u && spg != 0u);
        if (np != s_st.smp_pool) {
            s_st.smp_pool = np;
            memset(s_st.last_tex_slot, 0, sizeof s_st.last_tex_slot);
#ifdef __WIIU__
            tex_fast_l1_clear_all();
#endif
            dirty_all_res_masks();
        }
        break;
    }
    case CMD_SET_RENDER_TARGETS:
        handle_set_render_targets(h, p);
        break;
    case CMD_SET_VIEWPORTS: {
        const CmdBindRec *rb = (const CmdBindRec *)p;
        if (rb->b == 0u && rb->c > 0u) {
            if (!s_st.vp_valid || !eq16_u32(s_st.vp, extra)) {
                memcpy(s_st.vp, extra, 16);
                s_st.vp_valid     = true;
                s_st.dirty_flags |= DIRTY_VP_SCISSOR;
            }
        }
        break;
    }
    case CMD_SET_SCISSORS: {
        const CmdBindRec *rb = (const CmdBindRec *)p;
        if (rb->b == 0u && rb->c > 0u) {
            if (!s_st.scissor_valid || !eq16_u32(s_st.scissor, extra)) {
                memcpy(s_st.scissor, extra, 16);
                s_st.scissor_valid = true;
                s_st.dirty_flags  |= DIRTY_VP_SCISSOR;
            }
        }
        break;
    }
    case CMD_SET_DEPTH_RANGES: {
        const CmdBindRec *rb = (const CmdBindRec *)p;
        if (rb->b == 0u && rb->c > 0u) {
            if (!eq8_u32(s_st.depth_range, extra)) {
                memcpy(s_st.depth_range, extra, 8);
                s_st.dirty_flags |= DIRTY_VP_SCISSOR;
            }
        }
        break;
    }
    case CMD_SET_BLEND_COLOR:
        if (!eq16_u32(s_st.blend_color, extra)) {
            memcpy(s_st.blend_color, extra, 16);
            s_st.dirty_flags |= DIRTY_FF_BCOLOR;
        }
        break;
    case CMD_SET_STENCIL: {
        const CmdBindRec *rb = (const CmdBindRec *)p;
        uint32_t kind = rb->a;
        int face      = (int)rb->b;
        uint8_t val   = (uint8_t)rb->c;
        bool changed  = false;
        if (kind == 0u) {
            if ((face & 1) && s_st.stencil_ref[0] != val) { s_st.stencil_ref[0] = val; changed = true; }
            if ((face & 2) && s_st.stencil_ref[1] != val) { s_st.stencil_ref[1] = val; changed = true; }
        } else if (kind == 1u) {
            if ((face & 1) && s_st.stencil_mask[0] != val) { s_st.stencil_mask[0] = val; changed = true; }
            if ((face & 2) && s_st.stencil_mask[1] != val) { s_st.stencil_mask[1] = val; changed = true; }
        } else {
            if ((face & 1) && s_st.stencil_val_mask[0] != val) { s_st.stencil_val_mask[0] = val; changed = true; }
            if ((face & 2) && s_st.stencil_val_mask[1] != val) { s_st.stencil_val_mask[1] = val; changed = true; }
        }
        if (changed && s_st.ds_state[3] != 0u) {
            s_st.dirty_flags |= DIRTY_FF_DS;
        }
        break;
    }
    case CMD_SET_PRIMITIVE_RESTART: {
        const CmdBindRec *rb = (const CmdBindRec *)p;
        bool en      = (rb->a != 0u);
        uint32_t idx = rb->c;
        if (s_st.prim_restart_en != en || (en && s_st.prim_restart_idx != idx)) {
            s_st.prim_restart_en  = en;
            s_st.prim_restart_idx = idx;
            s_st.dirty_flags     |= DIRTY_PRIM_RESTART;
        } else {
            s_st.prim_restart_idx = idx;
        }
        break;
    }
    case CMD_SET_ALPHA_REF: {
        const CmdRec *r = (const CmdRec *)p;
        if (s_st.alpha_ref != r->f[0]) {
            s_st.alpha_ref = r->f[0];
            if (s_st.color_state[2] != 0u && s_st.color_state[2] != 8u) {
                s_st.dirty_flags |= DIRTY_FF_ATEST;
            }
        }
        break;
    }
    case CMD_SET_POLYGON_OFFSET: {
        float po[3];
        if (__builtin_expect(h->hdr_sz == sizeof(CmdHdr), 1)) {
            memcpy(po, extra, 12u);
        } else {
            const CmdRec *r = (const CmdRec *)p;
            po[0] = r->f[0];
            po[1] = r->f[1];
            po[2] = r->f[2];
        }
        if (s_st.poly_offset[0] != po[0] || s_st.poly_offset[1] != po[1] || s_st.poly_offset[2] != po[2]) {
            s_st.poly_offset[0] = po[0];
            s_st.poly_offset[1] = po[1];
            s_st.poly_offset[2] = po[2];
            if (s_st.poly_state[3] != 0u) {
                s_st.dirty_flags |= DIRTY_FF_POLY;
            }
        }
        break;
    }
    case CMD_SET_LINE_WIDTH: {
        float lw;
        if (__builtin_expect(h->hdr_sz == sizeof(CmdHdr), 1)) {
            memcpy(&lw, extra, 4u);
        } else {
            lw = ((const CmdRec *)p)->f[0];
        }
        if (!s_st.line_width_cached || s_st.last_line_width != lw) {
            s_st.last_line_width   = lw;
            s_st.line_width_cached = true;
            s_st.dirty_flags      |= DIRTY_FF_MISC;
        }
        break;
    }
    case CMD_SET_POINT_SIZE: {
        float ps;
        if (__builtin_expect(h->hdr_sz == sizeof(CmdHdr), 1)) {
            memcpy(&ps, extra, 4u);
        } else {
            ps = ((const CmdRec *)p)->f[0];
        }
        if (!s_st.point_size_cached || s_st.last_point_size != ps) {
            s_st.last_point_size   = ps;
            s_st.point_size_cached = true;
            s_st.dirty_flags      |= DIRTY_FF_MISC;
        }
        break;
    }
    case CMD_SET_RENDER_ENABLE:
        s_st.render_enable = (h->flags != 0u);
        break;
    case CMD_SET_RENDER_ENABLE_CONDITIONAL: {
        uint32_t mode = h->flags;
        uint64_t addr = ((const CmdRec1 *)p)->x[0];
        if (addr >= GUEST_LO && addr + 32ull <= GUEST_HI) {
            uint64_t a0 = g_ld64(addr + 0);
            uint64_t b0 = g_ld64(addr + 16);
            bool eq = (a0 == b0);
            s_st.render_enable = (mode == 0u) ? eq : !eq;
        } else {
            s_st.render_enable = true;
        }
        break;
    }
    case CMD_SET_COPY_STRIDES: {
        const CmdRec2 *rc = (const CmdRec2 *)p;
        s_st.copy_row_stride   = rc->x[0];
        s_st.copy_image_stride = rc->x[1];
        break;
    }
    case CMD_CLEAR_COLOR:
        handle_clear_color((const CmdRec *)p);
        break;
    case CMD_CLEAR_DEPTH_STENCIL:
        handle_clear_depth_stencil((const CmdRec *)p);
        break;
    case CMD_CLEAR_TEXTURE:
        handle_clear_texture((const CmdRec *)p);
        break;
    case CMD_CLEAR_BUFFER:
        handle_clear_buffer((const CmdRec *)p);
        break;
    case CMD_DRAW_ARRAYS:
        execute_draw(h, false);
        break;
    case CMD_DRAW_ARRAYS_INDIRECT:
        handle_draw_arrays_indirect((const CmdRec *)p);
        break;
    case CMD_DRAW_ELEMENTS_INDIRECT:
        handle_draw_elements_indirect((const CmdRec *)p);
        break;
    case CMD_DISPATCH:
        handle_dispatch((const CmdRec *)p);
        break;
    case CMD_DISPATCH_INDIRECT:
        handle_dispatch_indirect((const CmdRec *)p);
        break;
    case CMD_COPY_BUFFER_TO_BUFFER:
        handle_copy_b2b((const CmdRec *)p);
        break;
    case CMD_COPY_BUFFER_TO_TEXTURE:
        handle_copy_b2t((const CmdRec *)p);
        break;
    case CMD_COPY_TEXTURE_TO_BUFFER:
        handle_copy_t2b((const CmdRec *)p);
        break;
    case CMD_COPY_TEXTURE_TO_TEXTURE:
        handle_copy_t2t((const CmdRec *)p);
        break;
    case CMD_DOWNSAMPLE:
        handle_downsample((const CmdRec *)p);
        break;
    case CMD_UPDATE_UNIFORM_BUFFER:
        handle_update_uniform_buffer((const CmdRec2 *)p);
        break;
    case CMD_FENCE_SYNC:
        handle_fence_sync((const CmdRec1 *)p);
        break;
    case CMD_SIGNAL_EVENT: {
        const CmdRec *r = (const CmdRec *)p;
        uint64_t ev_ga = r->x[0];
        if (ev_ga) {
            uint64_t ea = g_ld64(ev_ga);
            if (ea) g_st32(ea, (uint32_t)r->x[3]);
        }
        break;
    }
    case CMD_REPORT_COUNTER: {
        const CmdRec *r = (const CmdRec *)p;
        uint64_t dst = r->x[1];
        if (dst >= GUEST_LO && dst + 16ull <= GUEST_HI) {
            uint64_t ns    = rt_game_ns();
            uint64_t ticks = (ns / 625ull) * 384ull + ((ns % 625ull) * 384ull) / 625ull;
            g_st64(dst + 0, 0ull);
            g_st64(dst + 8, ticks);
        }
        break;
    }
    case CMD_REPORT_VALUE: {
        const CmdRec *r = (const CmdRec *)p;
        if (r->x[1]) g_st32(r->x[1], (uint32_t)r->x[0]);
        break;
    }
    case CMD_BARRIER:
        handle_barrier();
        break;
    default:
        break;
    }
}

static void replay_list(uint64_t handle, int depth);

static inline void replay_bind_ubo_one(uint32_t stg, uint32_t sl, uint64_t addr, uint64_t sz) {
    if (__builtin_expect(stg < 6u && sl < SHADER_PAK_MAX_CBUFS, 1)) {
        NvnBufRange *dst = &s_st.ubos[stg][sl];
        if (((dst->address ^ addr) | (dst->size ^ sz)) != 0ull) {
            dst->address = addr;
            dst->size    = sz;
            if (stg < 2u && sl < 32u) s_st.dirty_ubo_mask[stg] |= (1u << sl);
        }
    }
}

static inline void replay_bind_ubo4(uint32_t slot, uint64_t addr, uint64_t sz) {
    if (__builtin_expect(slot == 0xFFFFFFFFu, 0)) return;
    uint8_t b0 = (uint8_t)(slot & 0xFFu);
    if (b0 != 0xFFu) replay_bind_ubo_one(0u, (uint32_t)(int32_t)(int8_t)b0, addr, sz);
    uint8_t b1 = (uint8_t)((slot >> 8) & 0xFFu);
    if (b1 != 0xFFu) replay_bind_ubo_one(1u, (uint32_t)(int32_t)(int8_t)b1, addr, sz);
    if (__builtin_expect((slot >> 16) != 0xFFFFu, 0)) {
        uint8_t b2 = (uint8_t)((slot >> 16) & 0xFFu);
        if (b2 != 0xFFu) replay_bind_ubo_one(2u, (uint32_t)(int32_t)(int8_t)b2, addr, sz);
        uint8_t b3 = (uint8_t)(slot >> 24);
        if (b3 != 0xFFu) replay_bind_ubo_one(5u, (uint32_t)(int32_t)(int8_t)b3, addr, sz);
    }
}

static inline const CmdDrawElemRec *inspect_simple_baked_dl(uint64_t handle) {
    if (!handle) return NULL;
    const uint8_t *p = (const uint8_t *)(uintptr_t)handle;
    // Wave Q5 C6: 128-entry direct-mapped cache (handle -> SimpleBakedInfo) with inline header/draw validation.
    const CmdHdr *h0 = (const CmdHdr *)p;
    uint32_t h0_op_sz = ((uint32_t)h0->op << 16) | ((uint32_t)h0->size & 0xFFFFu);
    uint64_t h0_word  = 0ull;
    if (__builtin_expect(h0->op != CMD_END && h0->size >= 16u, 1)) {
        memcpy(&h0_word, p + 8u, 8u);
    }
    uint32_t slot = (uint32_t)((((uintptr_t)handle >> 4) ^ ((uintptr_t)handle >> 11)) &
                               (SIMPLE_BAKED_DL_CACHE_CAP - 1u));
    SimpleBakedInfo *ce = &s_simple_baked_dl_cache[slot];
    if (__builtin_expect(ce->gen == s_simple_baked_dl_gen &&
                         ce->handle == handle &&
                         ce->hdr0_op_sz == h0_op_sz &&
                         ce->hdr0_word == h0_word, 1)) {
        const CmdDrawElemRec *dr = ce->draw_rec;
        if (dr == NULL) return NULL;
        if (__builtin_expect(dr->op == CMD_DRAW_ELEMENTS &&
                             dr->size == sizeof(CmdDrawElemRec) &&
                             dr->idx_addr == ce->draw_idx &&
                             dr->count == ce->draw_cnt &&
                             dr->flags == ce->draw_flags &&
                             ce->end_hdr != NULL &&
                             ce->end_hdr->op == CMD_END, 1)) {
            return dr;
        }
    }
    const CmdDrawElemRec *found = NULL;
    const CmdHdr *end_hdr = NULL;
    for (int k = 0; k < 16; k++) {
        const CmdHdr *h = (const CmdHdr *)p;
        uint32_t op = h->op;
        if (op == CMD_END) {
            end_hdr = h;
            break;
        }
        if (op == CMD_JUMP) {
            if (h->size < sizeof(CmdRec1)) { found = NULL; break; }
            p = (const uint8_t *)(uintptr_t)((const CmdRec1 *)p)->x[0];
            if (!p) { found = NULL; break; }
            continue;
        }
        if (h->size < sizeof(CmdHdr)) { found = NULL; break; }
        if (op == CMD_NOP || op == CMD_BIND_VERTEX_ATTRIB ||
            op == CMD_BIND_VERTEX_STREAM || op == CMD_BIND_VERTEX_BUFFERS) {
            p += h->size;
            continue;
        }
        if (op == CMD_DRAW_ELEMENTS && !found) {
            const CmdDrawElemRec *de = (const CmdDrawElemRec *)h;
            uint32_t idx_nvn = (uint32_t)((de->flags >> 4) & 3u);
            if (idx_nvn != 1u || de->count == 0u || !de->idx_addr) { found = NULL; break; }
            found = de;
            p += h->size;
            continue;
        }
        found = NULL;
        break;
    }
    if (!end_hdr) found = NULL;
    ce->handle     = handle;
    ce->draw_rec   = found;
    ce->end_hdr    = found ? end_hdr : NULL;
    ce->gen        = s_simple_baked_dl_gen;
    ce->hdr0_op_sz = h0_op_sz;
    ce->hdr0_word  = h0_word;
    if (found) {
        ce->draw_idx   = found->idx_addr;
        ce->draw_cnt   = found->count;
        ce->draw_flags = found->flags;
    } else {
        ce->draw_idx   = 0ull;
        ce->draw_cnt   = 0u;
        ce->draw_flags = 0u;
    }
    return found;
}

// Wave O (Cut O2): Coalesced per-instance UBO rebind + baked geometry DL replay.
// Replays instance 0 via full replay_list() (binding shader/tex/FF/VBO/IBO once); for verified
// simple baked geometry DLs, instances 1..count-1 rebind ONLY the 1 per-instance UBO + emit draw!
static __attribute__((noinline)) void replay_call_ubo_batch(const CmdCallUboBatchRec *rb, int depth) {
    if (__builtin_expect(s_upd_dirty_pending, 0)) upd_ubo_flush_dirty();
    uint32_t count = rb->count;
    if (__builtin_expect(count == 0u, 0)) return;
    uint64_t handle   = rb->handle;
    uint32_t ubo_slot = rb->ubo_slot;
    uint64_t ubo_size = (uint64_t)rb->ubo_size;
    const uint64_t *addrs = (const uint64_t *)((const uint8_t *)rb + sizeof(CmdCallUboBatchRec));

    const CmdDrawElemRec *simple = (count >= 2u && depth < 8) ? inspect_simple_baked_dl(handle) : NULL;

    // Instance 0: full normal replay (binds VBO/IBO/shader/tex/FF/RT cleanly).
    replay_bind_ubo4(ubo_slot, addrs[0], ubo_size);
    replay_list(handle, depth + 1);
    if (count == 1u) return;

    // Fast path for instances 1..count-1 if DL is a verified single-draw U16_LE baked mesh
    // and all post-instance-0 state invariants hold cleanly.
    Gx2ShaderProg *sp = s_st.last_resolved_sp;
    if (__builtin_expect(simple != NULL &&
                         g_gx2.initialized && s_st.render_enable && s_st.program != NULL &&
                         s_st.draw_slow_flags == 0u &&
                         s_st.dirty_flags == 0u &&
                         (s_st.dirty_vbo_mask & s_st.eff_used_streams) == 0u &&
                         s_st.bound_attrib_mask != 0u &&
                         sp != NULL && sp == s_st.last_bound_sp && sp->vs != NULL &&
                         sp->has_pak_meta && !sp->is_fallback &&
                         g_nvn_window_origin == s_st.last_win_origin &&
                         ((s_st.dirty_tex_mask[0] & sp->used_tex_mask[0]) |
                          (s_st.dirty_tex_mask[1] & sp->used_tex_mask[1])) == 0u &&
                         ((s_st.dirty_ubo_mask[0] & sp->used_ubo_mask[0]) |
                          (s_st.dirty_ubo_mask[1] & sp->used_ubo_mask[1])) == 0u &&
                         s_st.last_bind_ring_gen == s_ring_cache_gen &&
                         s_st.last_bind_tex2d_gen == s_tex2d_pool_gen &&
                         s_st.last_ibo_addr == simple->idx_addr &&
                         s_st.last_ibo_bytes >= (uint64_t)simple->count * 2ull &&
                         s_st.last_ibo_ptr != NULL &&
                         (((uintptr_t)s_st.last_ibo_ptr & 1u) == 0u) &&
                         s_st.last_ibo_sub == s_st.cur_sub_gen &&
                         (!s_st.last_ibo_coh || s_st.last_ibo_ring_gen == s_ring_cache_gen) &&
                         (ubo_slot >> 16) == 0xFFFFu && ubo_size != 0ull, 1)) {
#if GX2_PROF && GX2_PROF_SUBDRAW
        uint64_t _tb0 = prof_now();
#endif
        uint8_t b0 = (uint8_t)(ubo_slot & 0xFFu);
        uint8_t b1 = (uint8_t)((ubo_slot >> 8) & 0xFFu);
        uint32_t vs_idx = (b0 != 0xFFu) ? (uint32_t)(int32_t)(int8_t)b0 : 0xFFFFFFFFu;
        uint32_t fs_idx = (b1 != 0xFFu) ? (uint32_t)(int32_t)(int8_t)b1 : 0xFFFFFFFFu;
        bool has_vs = (vs_idx < SHADER_PAK_MAX_CBUFS);
        bool has_fs = (fs_idx < SHADER_PAK_MAX_CBUFS);
        bool vs_use = has_vs && (((sp->used_ubo_mask[0] >> vs_idx) & 1u) != 0u);
#ifdef __WIIU__
        bool fs_use = has_fs && ((s_st.bound_stages & 2u) != 0u) && (sp->ps != NULL) &&
                      (((sp->used_ubo_mask[1] >> fs_idx) & 1u) != 0u);
#else
        bool fs_use = has_fs && ((s_st.bound_stages & 2u) != 0u) &&
                      (((sp->used_ubo_mask[1] >> fs_idx) & 1u) != 0u);
#endif
        uint8_t vs_bind = vs_use ? sp->ubo_to_bind[0][vs_idx] : 0u;
        uint8_t fs_bind = fs_use ? sp->ubo_to_bind[1][fs_idx] : 0u;
        if ((!vs_use || (vs_bind & SHADER_PAK_BIND_TEX_FLAG) == 0u) &&
            (!fs_use || (fs_bind & SHADER_PAK_BIND_TEX_FLAG) == 0u)) {
            uint32_t vs_max_sz = (vs_use && (uint32_t)vs_bind < 16u) ? (uint32_t)sp->ubo_max_sz[0][vs_bind] : 0u;
            uint32_t fs_max_sz = (fs_use && (uint32_t)fs_bind < 16u) ? (uint32_t)sp->ubo_max_sz[1][fs_bind] : 0u;
            uint32_t vs_clamp  = vs_use ? ((vs_max_sz && vs_max_sz <= 65536u) ? vs_max_sz : 65536u) : 0u;
            uint32_t fs_clamp  = fs_use ? ((fs_max_sz && fs_max_sz <= 65536u) ? fs_max_sz : 65536u) : 0u;
            uint32_t max_clamp = (vs_clamp > fs_clamp) ? vs_clamp : fs_clamp;
            uint32_t raw_copy_sz = (ubo_size > (uint64_t)max_clamp) ? max_clamp : (uint32_t)ubo_size;
            uint32_t slot_sz     = (raw_copy_sz + 255u) & ~255u;
            GX2PrimitiveMode prim = map_primitive((uint32_t)(simple->flags & 0xFu));
            uint32_t de_count  = simple->count;
            uint32_t base_vtx  = simple->base_vtx;
            uint32_t base_inst = simple->base_inst;
            uint32_t inst_cnt  = simple->inst_cnt ? simple->inst_cnt : 1u;
            const void *draw_ptr = s_st.last_ibo_ptr;
            uint32_t ring_gen  = s_ring_cache_gen;
            uint32_t tex2d_gen = s_tex2d_pool_gen;
            bool depth_only = (s_st.rt_count == 0) || !(s_st.bound_stages & 2u);

            // Wave Q4 C1 + Q5 C4 + Q11 1C: Surgical single-mip clean invalidation before batch draws!
            if (__builtin_expect(!s_st.pass_rt_dirty_done && s_clean_rt_cnt != 0u, 0)) {
                for (int ri = 0; ri < s_st.rt_count && ri < 8; ri++) {
                    if (s_st.rt_color[ri] && s_st.rt_color[ri]->backend &&
                        ((Gx2TexBackend *)s_st.rt_color[ri]->backend)->clean_kind != 0u) {
#ifdef __WIIU__
                        if (s_st.bound_cb[ri]) {
                            if (s_st.bound_cb[ri]->viewNumSlices <= 1u) {
                                rt_clean_invalidate_be_mip_slice((Gx2TexBackend *)s_st.rt_color[ri]->backend,
                                                                 s_st.bound_cb[ri]->viewMip,
                                                                 s_st.bound_cb[ri]->viewFirstSlice);
                            } else {
                                rt_clean_invalidate_be((Gx2TexBackend *)s_st.rt_color[ri]->backend);
                            }
                        } else
#endif
                        rt_clean_invalidate_be((Gx2TexBackend *)s_st.rt_color[ri]->backend);
                    }
                }
                if (s_st.rt_depth && s_st.rt_depth->backend &&
                    ((Gx2TexBackend *)s_st.rt_depth->backend)->clean_kind != 0u &&
                    ((s_st.ds_state[0] && s_st.ds_state[1]) ||
                     (s_st.ds_state[3] && nvn_format_has_stencil(s_st.rt_depth->format)))) {
#ifdef __WIIU__
                    if (s_st.bound_db) {
                        if (s_st.bound_db->viewNumSlices <= 1u) {
                            rt_clean_invalidate_be_mip_slice((Gx2TexBackend *)s_st.rt_depth->backend,
                                                             s_st.bound_db->viewMip,
                                                             s_st.bound_db->viewFirstSlice);
                        } else {
                            rt_clean_invalidate_be((Gx2TexBackend *)s_st.rt_depth->backend);
                        }
                    } else
#endif
                    rt_clean_invalidate_be((Gx2TexBackend *)s_st.rt_depth->backend);
                }
            }

            // Wave Q4 C2 + Q5 C1 + Q6 + Q9 + Q13: Fused single-pass s_ring_ubo_cache probe + non-coherent
            // static-UBO lookup + zero-probe streaming fast-path for unique per-tile FieldMap batches
            // (bypasses 4-way probe/PLRU/L2 churn once consecutive misses prove streaming on !depth_only)
            // into contiguous ubo_ring block (count <= 128), followed by one coalesced flush & hoisted loops!
            if (__builtin_expect((vs_use || fs_use) && s_force_guest_ubo_snapshot &&
                                 count <= 128u && slot_sz > 0u && slot_sz <= 16384u &&
                                 s_st.ubo_ring != NULL &&
                                 (!vs_use || vs_bind < 16u) && (!fs_use || fs_bind < 16u), 1)) {
                const uint8_t *inst_ptr[128];
                uint32_t       inst_sz[128];
                bool           all_ok        = true;
                bool           any_rebind    = false;
                uint32_t       miss_cnt      = 0u;
                uint32_t       batch_hits_l  = 0u;
                uint32_t       consec_misses = 0u;
                bool           stream_mode   = false;
#if GX2_PROF
                uint32_t       batch_hits    = 0u;
#endif
                uint64_t       scan_prev     = addrs[0];
                uint64_t       final_addr    = addrs[0];
                const uint8_t *final_src     = NULL;
                uint32_t       final_guest_sz = raw_copy_sz;
                bool           final_coh     = true;
                uint32_t       final_dgen    = 0u;
                uint32_t       cur_gen       = s_ring_cache_gen;
                uint32_t       cur_sub       = s_coh_sub_gen;
                uint16_t       cur_mut       = s_cur_mut_gen;
                const bool     try_static    = (s_static_ubo_live_cnt != 0u &&
                                                raw_copy_sz >= 8u &&
                                                raw_copy_sz <= STATIC_UBO_MAX_BYTES &&
                                                slot_sz <= STATIC_UBO_SLOT_BYTES);
                // Wave Q13 fix: Keep Wave Q7 cross-frame persistent ring-slot reuse active
                // on !depth_only batches (bypassing s_ring_ubo_cache caused ubo_ring wraps=2!).
                const bool     can_stream    = false;
                uint32_t       ring_cap      = s_st.ubo_ring_half_cap;
                uint32_t       aligned_pos   = (s_st.ubo_ring_pos + 255u) & ~255u;
                uint32_t       cur_off       = aligned_pos;
                uint8_t       *ring_base     = s_st.ubo_ring + (size_t)s_st.ubo_ring_half * ring_cap;
                uint8_t       *blk           = ring_base + aligned_pos;

                for (uint32_t i = 1u; i < count; i++) {
                    uint64_t a = addrs[i];
                    if (__builtin_expect(a < GUEST_LO || a >= GUEST_HI ||
                                         (uint64_t)raw_copy_sz > (GUEST_HI - a), 0)) {
                        all_ok = false;
                        break;
                    }
                    if (a == scan_prev) {
                        inst_ptr[i] = NULL;
                        inst_sz[i]  = 0u;
                        continue;
                    }
                    scan_prev  = a;
                    any_rebind = true;
                    const uint8_t *src = (const uint8_t *)g_cptr(a);
                    if (__builtin_expect(stream_mode, 0)) {
                        // Wave Q13: Zero-probe streaming fast-path for unique per-tile FieldMap UBOs
                        // (0 4-way probes, 0 PLRU churn, 0 L2 shared-UBO evictions!).
                        if (__builtin_expect(cur_off > ring_cap || slot_sz > ring_cap - cur_off, 0)) {
                            all_ok = false;
                            break;
                        }
                        uint8_t *dst = ring_base + cur_off;
                        cur_off += slot_sz;
                        miss_cnt++;
                        ubo_copy_to_ring(dst, src, raw_copy_sz, slot_sz);
                        inst_ptr[i]    = dst;
                        inst_sz[i]     = slot_sz;
                        final_addr     = a;
                        final_src      = src;
                        final_guest_sz = raw_copy_sz;
                        final_coh      = true;
                        final_dgen     = 0u;
                        continue;
                    }
                    uint32_t set  = (uint32_t)((((uintptr_t)src >> 8) ^ ((uintptr_t)src >> 14)) & (RING_UBO_SETS - 1u));
                    uint32_t base = set * RING_UBO_WAYS;
                    RingUboCacheEntry *hit_e = NULL;
                    uint32_t hit_way = 0u;
                    for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
                        RingUboCacheEntry *re = &s_ring_ubo_cache[base + w];
                        if (re->gen != cur_gen) continue;
                        if (re->src == src && re->dst != NULL) {
                            if (re->src_size < raw_copy_sz) continue;
                            if (__builtin_expect(re->sub_gen == cur_sub, 1)) {
                                if (__builtin_expect(re->mut_gen == cur_mut, 1)) {
                                    hit_e   = re;
                                    hit_way = w;
                                    break;
                                }
                                RingUboCacheCold *rc = &s_ring_ubo_cold[base + w];
                                uint32_t ep1 = (rc->p0 != 0xFFFFFFFFu) ? (rc->p0 + (uint32_t)rc->p1_delta) : 0u;
                                if (mut_gen_pages_clean(rc->p0, ep1, re->mut_gen)) {
                                    re->mut_gen = cur_mut;
                                    hit_e       = re;
                                    hit_way     = w;
                                    break;
                                }
                                re->gen = 0u;
                            } else {
                                // Wave Q7: Cross-frame persistent ring-slot reuse for unchanged batch UBOs!
                                RingUboCacheCold *rc = &s_ring_ubo_cold[base + w];
                                uint32_t ep1 = (rc->p0 != 0xFFFFFFFFu) ? (rc->p0 + (uint32_t)rc->p1_delta) : 0u;
                                if (!mut_gen_pages_clean(rc->p0, ep1, re->mut_gen)) {
                                    re->gen = 0u;
                                    continue;
                                }
                                if (rc->miss_streak >= 2u && rc->miss_streak < 17u) {
                                    rc->miss_streak = (uint8_t)(rc->miss_streak + 1u);
                                    re->gen = 0u;
                                    continue;
                                }
                                uint32_t esz = RING_UBO_UNPACK_SZ(re);
                                uint32_t hsz = (re->src_size < esz) ? re->src_size : esz;
                                if (ring_ubo_bytes_equal(src, re->dst, hsz)) {
                                    re->sub_gen     = cur_sub;
                                    re->mut_gen     = cur_mut;
                                    rc->miss_streak = 0u;
                                    hit_e           = re;
                                    hit_way         = w;
                                    break;
                                }
                                rc->miss_streak = (rc->miss_streak < 17u) ? (uint8_t)(rc->miss_streak + 1u) : 2u;
                                re->gen = 0u;
                            }
                        }
                    }
                    if (hit_e != NULL) {
                        uint32_t hidx = base + hit_way;
                        inst_ptr[i] = hit_e->dst;
                        inst_sz[i]  = RING_UBO_UNPACK_SZ(hit_e);
                        ring_ubo_lru_mark_mru(set, hit_way);
                        batch_hits_l++;
                        consec_misses = 0u;
#if GX2_PROF
                        batch_hits++;
#endif
                        final_addr     = a;
                        final_src      = src;
                        final_guest_sz = hit_e->src_size;
                        final_coh      = RING_UBO_IS_COH(hit_e);
                        final_dgen     = final_coh ? 0u : s_ring_ubo_cold[hidx].dgen;
                    } else {
                        // Wave Q9: Strictly non-coherent Persistent Static-UBO lookup only (0-cost 1-branch skip when empty)
                        if (__builtin_expect(try_static, 0)) {
                            StaticUboEntry *se = static_ubo_lookup(src, raw_copy_sz);
                            if (se != NULL) {
                                static_ubo_insert_ring_alias(src, set, ring_ubo_lru_victim(set), se);
                                inst_ptr[i] = se->dst;
                                inst_sz[i]  = (uint32_t)se->bind_sz;
                                batch_hits_l++;
                                consec_misses = 0u;
#if GX2_PROF
                                batch_hits++;
#endif
                                final_addr     = a;
                                final_src      = src;
                                final_guest_sz = se->raw_copy_sz;
                                final_coh      = false;
                                final_dgen     = se->dgen;
                                continue;
                            }
                        }
                        // Wave Q10.5 + Q13: Stream into contiguous ubo_ring block. On DepthShadow (depth_only)
                        // or low-miss batches, populate s_ring_ubo_cache so DepthShadow->Main & cross-frame
                        // repeats hit; once consecutive unique misses on !depth_only prove streaming, switch
                        // to stream_mode and skip cache insertion to eliminate 4-way probe/LRU/L2 churn!
                        if (__builtin_expect(cur_off > ring_cap || slot_sz > ring_cap - cur_off, 0)) {
                            all_ok = false;
                            break;
                        }
                        uint8_t *dst = ring_base + cur_off;
                        cur_off += slot_sz;
                        miss_cnt++;
                        consec_misses++;
                        ubo_copy_to_ring(dst, src, raw_copy_sz, slot_sz);
                        if (can_stream &&
                            ((batch_hits_l == 0u && consec_misses >= 2u) || consec_misses >= 4u)) {
                            stream_mode = true;
                        } else {
                            uint32_t pick_way = RING_UBO_WAYS;
                            for (uint32_t w = 0u; w < RING_UBO_WAYS; w++) {
                                if (s_ring_ubo_cache[base + w].gen != cur_gen) {
                                    pick_way = w;
                                    break;
                                }
                            }
                            if (pick_way == RING_UBO_WAYS) {
                                pick_way = ring_ubo_lru_victim(set);
                            }
                            uint32_t pick = base + pick_way;
                            uint8_t prev_miss = (s_ring_ubo_cache[pick].src == src &&
                                                 s_ring_ubo_cache[pick].src_size == raw_copy_sz)
                                              ? s_ring_ubo_cold[pick].miss_streak : 0u;
                            uint32_t p0 = 0xFFFFFFFFu, p1 = 0u;
                            if (__builtin_expect(g_guest_arena != NULL, 1)) {
                                uintptr_t off = (uintptr_t)src - (uintptr_t)g_guest_arena;
                                if (__builtin_expect(off < g_guest_arena_size, 1)) {
                                    uint32_t cp0 = (uint32_t)(off >> COH_PAGE_SHIFT);
                                    uint32_t cp1 = (raw_copy_sz > 0u)
                                                 ? (uint32_t)((off + (uintptr_t)raw_copy_sz - 1u) >> COH_PAGE_SHIFT)
                                                 : cp0;
                                    if (__builtin_expect(cp0 < COH_MAX_PAGES, 1)) {
                                        p0 = cp0;
                                        p1 = (cp1 < COH_MAX_PAGES) ? cp1 : (COH_MAX_PAGES - 1u);
                                    }
                                }
                            }
                            RingUboCacheEntry *ne = &s_ring_ubo_cache[pick];
                            RingUboCacheCold  *nc = &s_ring_ubo_cold[pick];
                            ne->src       = src;
                            ne->dst       = dst;
                            ne->gen       = cur_gen;
                            ne->sub_gen   = cur_sub;
                            ne->src_size  = raw_copy_sz;
                            ne->sz_blocks = RING_UBO_PACK_SZ(slot_sz, true);
                            ne->mut_gen   = cur_mut;
                            nc->p0        = p0;
                            nc->dgen      = 0u;
                            nc->p1_delta  = (p0 != 0xFFFFFFFFu && p1 >= p0) ? (uint16_t)(p1 - p0) : 0u;
                            nc->flags     = (uint8_t)(RING_UBO_COLD_COH |
                                                      ((p0 != 0xFFFFFFFFu) ? RING_UBO_COLD_GUEST : 0u));
                            nc->miss_streak = prev_miss;
                            if (p0 != 0xFFFFFFFFu) {
                                ring_ubo_occ_mark_range(p0, p1);
                            }
                            ring_ubo_lru_mark_mru(set, pick_way);
                        }
                        inst_ptr[i]    = dst;
                        inst_sz[i]     = slot_sz;
                        final_addr     = a;
                        final_src      = src;
                        final_guest_sz = raw_copy_sz;
                        final_coh      = true;
                        final_dgen     = 0u;
                    }
                }
                if (__builtin_expect(all_ok, 1)) {
                    if (miss_cnt > 0u) {
                        uint32_t total_bytes = cur_off - aligned_pos;
                        s_st.ubo_ring_pos = cur_off;
                        s_st.ubo_frame_used_mask |= (1u << s_st.ubo_ring_half);
                        if (cur_off > s_st.ubo_half_hwm[s_st.ubo_ring_half]) {
                            s_st.ubo_half_hwm[s_st.ubo_ring_half] = cur_off;
                        }
#if GX2_PROF
                        s_prof.ubo_ring_misses += miss_cnt;
#endif
#ifdef __WIIU__
                        if (!g_gx2_is_real_wiiu)
#endif
                        ubo_ring_mark_dirty(blk, total_bytes, GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
                        gx2_replay_flush_staged_before_draw();
                    } else {
#ifdef __WIIU__
                        if (__builtin_expect(s_ring_dirty_sync, 0)) {
                            gx2_replay_flush_staged_before_draw();
                        }
#endif
                    }
#if GX2_PROF
                    s_prof.ubo_cache_hits += batch_hits;
#endif
                    // Wave Q6: Hoist stage-use checks outside inner draw loop!
                    if (vs_use && fs_use) {
                        uint32_t vb = (uint32_t)vs_bind;
                        uint32_t fb = (uint32_t)fs_bind;
                        for (uint32_t i = 1u; i < count; i++) {
                            const uint8_t *p = inst_ptr[i];
                            if (p != NULL) {
                                uint32_t bsz = inst_sz[i];
                                set_stage_ubo_dedup(0, vb, bsz, p);
                                set_stage_ubo_dedup(1, fb, bsz, p);
                            }
                            emit_gx2_draw_indexed(prim, de_count, GX2_INDEX_TYPE_U16_LE, draw_ptr,
                                                  base_vtx, inst_cnt, base_inst);
                        }
                    } else if (vs_use) {
                        uint32_t vb = (uint32_t)vs_bind;
                        for (uint32_t i = 1u; i < count; i++) {
                            const uint8_t *p = inst_ptr[i];
                            if (p != NULL) {
                                set_stage_ubo_dedup(0, vb, inst_sz[i], p);
                            }
                            emit_gx2_draw_indexed(prim, de_count, GX2_INDEX_TYPE_U16_LE, draw_ptr,
                                                  base_vtx, inst_cnt, base_inst);
                        }
                    } else {
                        uint32_t fb = (uint32_t)fs_bind;
                        for (uint32_t i = 1u; i < count; i++) {
                            const uint8_t *p = inst_ptr[i];
                            if (p != NULL) {
                                set_stage_ubo_dedup(1, fb, inst_sz[i], p);
                            }
                            emit_gx2_draw_indexed(prim, de_count, GX2_INDEX_TYPE_U16_LE, draw_ptr,
                                                  base_vtx, inst_cnt, base_inst);
                        }
                    }
                    if (any_rebind) {
                        if (has_vs) {
                            s_st.ubos[0][vs_idx].address = final_addr;
                            s_st.ubos[0][vs_idx].size    = ubo_size;
                        }
                        if (has_fs) {
                            s_st.ubos[1][fs_idx].address = final_addr;
                            s_st.ubos[1][fs_idx].size    = ubo_size;
                        }
                        if (vs_use) {
                            s_st.last_ubo[0][vs_bind].guest_src  = final_src;
                            s_st.last_ubo[0][vs_bind].guest_sz   = (uint64_t)final_guest_sz;
                            s_st.last_ubo[0][vs_bind].guest_coh  = final_coh;
                            s_st.last_ubo[0][vs_bind].guest_dgen = final_dgen;
                            s_st.last_ubo_live_mask[0]          |= (uint16_t)(1u << vs_bind);
                            if (final_coh) s_st.last_ubo_noncoh_mask[0] &= (uint16_t)~(1u << vs_bind);
                            else           s_st.last_ubo_noncoh_mask[0] |= (uint16_t)(1u << vs_bind);
                        }
                        if (fs_use) {
                            s_st.last_ubo[1][fs_bind].guest_src  = final_src;
                            s_st.last_ubo[1][fs_bind].guest_sz   = (uint64_t)final_guest_sz;
                            s_st.last_ubo[1][fs_bind].guest_coh  = final_coh;
                            s_st.last_ubo[1][fs_bind].guest_dgen = final_dgen;
                            s_st.last_ubo_live_mask[1]          |= (uint16_t)(1u << fs_bind);
                            if (final_coh) s_st.last_ubo_noncoh_mask[1] &= (uint16_t)~(1u << fs_bind);
                            else           s_st.last_ubo_noncoh_mask[1] |= (uint16_t)(1u << fs_bind);
                        }
                        if (has_vs && !vs_use && final_addr != addrs[0]) s_st.dirty_ubo_mask[0] |= (1u << vs_idx);
                        if (has_fs && !fs_use && final_addr != addrs[0]) s_st.dirty_ubo_mask[1] |= (1u << fs_idx);
                    }
                    uint32_t batch_draws = count - 1u;
                    g_gx2.frame_draws += batch_draws;
                    if (__builtin_expect(s_st.pass_is_win_rt, 0)) {
                        g_gx2.frame_win_draws += batch_draws;
                    } else if (__builtin_expect(depth_only, 0)) {
                        g_gx2.frame_depth_draws += batch_draws;
                    }
#if GX2_PROF
                    s_prof.draws += batch_draws;
                    if (depth_only) s_prof.depth_only_draws += batch_draws;
                    s_prof.same_sp_hits += batch_draws;
#if GX2_PROF_SUBDRAW
                    uint64_t _dt_batch = prof_now() - _tb0;
                    s_prof.draw_total_ns += _dt_batch;
#endif
                    if (depth_only) {
                        s_st.pass_prof_depth_draws += batch_draws;
#if GX2_PROF_SUBDRAW
                        s_st.pass_prof_depth_ns    += _dt_batch;
#endif
                    } else {
                        s_st.pass_prof_draws       += batch_draws;
#if GX2_PROF_SUBDRAW
                        s_st.pass_prof_ns          += _dt_batch;
#endif
                    }
#endif
                    return;
                }
                if (miss_cnt > 0u) {
                    ubo_ring_caches_invalidate();
                }
            }

            // Fallback per-instance loop (count > 128, ring wrap, OOB, or !snapshot) with shared VS/FS single-probe bind!
            uint64_t prev_addr  = addrs[0];
            uint32_t done_draws = 0u;
            for (uint32_t i = 1u; i < count; i++) {
                uint64_t addr = addrs[i];
                if (__builtin_expect(addr < GUEST_LO || addr >= GUEST_HI, 0)) {
                    if (done_draws > 0u) {
                        g_gx2.frame_draws += done_draws;
                        if (__builtin_expect(s_st.pass_is_win_rt, 0)) g_gx2.frame_win_draws += done_draws;
                        else if (__builtin_expect(depth_only, 0))     g_gx2.frame_depth_draws += done_draws;
#if GX2_PROF
                        s_prof.draws += done_draws;
                        if (depth_only) s_prof.depth_only_draws += done_draws;
                        s_prof.same_sp_hits += done_draws;
#if GX2_PROF_SUBDRAW
                        uint64_t _dt_batch = prof_now() - _tb0;
                        s_prof.draw_total_ns += _dt_batch;
#endif
                        if (depth_only) {
                            s_st.pass_prof_depth_draws += done_draws;
#if GX2_PROF_SUBDRAW
                            s_st.pass_prof_depth_ns    += _dt_batch;
#endif
                        } else {
                            s_st.pass_prof_draws       += done_draws;
#if GX2_PROF_SUBDRAW
                            s_st.pass_prof_ns          += _dt_batch;
#endif
                        }
#endif
                    }
                    for (uint32_t j = i; j < count; j++) {
                        replay_bind_ubo4(ubo_slot, addrs[j], ubo_size);
                        replay_list(handle, depth + 1);
                    }
                    return;
                }
                if (addr != prev_addr) {
                    prev_addr = addr;
                    if (has_vs) {
                        s_st.ubos[0][vs_idx].address = addr;
                        s_st.ubos[0][vs_idx].size    = ubo_size;
                    }
                    if (has_fs) {
                        s_st.ubos[1][fs_idx].address = addr;
                        s_st.ubos[1][fs_idx].size    = ubo_size;
                    }
                    if (vs_use || fs_use) {
                        NvnBufRange br = { addr, ubo_size };
                        ubo_batch_begin();
                        if (vs_use && fs_use && vs_bind < 16u && fs_bind < 16u) {
                            bind_ubo_block_fast(0, (uint32_t)vs_bind, br, max_clamp);
                            const void *vp = s_st.last_ubo[0][vs_bind].ptr;
                            if (vp != NULL && s_st.last_ubo[0][vs_bind].guest_src == g_cptr(addr)) {
                                set_stage_ubo_dedup(1, (uint32_t)fs_bind, s_st.last_ubo[0][vs_bind].size, vp);
                                s_st.last_ubo[1][fs_bind].guest_src  = s_st.last_ubo[0][vs_bind].guest_src;
                                s_st.last_ubo[1][fs_bind].guest_sz   = s_st.last_ubo[0][vs_bind].guest_sz;
                                s_st.last_ubo[1][fs_bind].guest_coh  = s_st.last_ubo[0][vs_bind].guest_coh;
                                s_st.last_ubo[1][fs_bind].guest_dgen = s_st.last_ubo[0][vs_bind].guest_dgen;
                                uint16_t fbit = (uint16_t)(1u << fs_bind);
                                s_st.last_ubo_live_mask[1] |= fbit;
                                if (s_st.last_ubo[1][fs_bind].guest_coh) s_st.last_ubo_noncoh_mask[1] &= (uint16_t)~fbit;
                                else                                     s_st.last_ubo_noncoh_mask[1] |= fbit;
                            } else {
                                bind_ubo_block_fast(1, (uint32_t)fs_bind, br, fs_max_sz);
                            }
                        } else {
                            if (vs_use) bind_ubo_block_fast(0, (uint32_t)vs_bind, br, vs_max_sz);
                            if (fs_use) bind_ubo_block_fast(1, (uint32_t)fs_bind, br, fs_max_sz);
                        }
                        ubo_batch_end();
                        if (__builtin_expect(s_ring_cache_gen != ring_gen ||
                                             s_tex2d_pool_gen != tex2d_gen, 0)) {
                            if (done_draws > 0u) {
                                g_gx2.frame_draws += done_draws;
                                if (__builtin_expect(s_st.pass_is_win_rt, 0)) g_gx2.frame_win_draws += done_draws;
                                else if (__builtin_expect(depth_only, 0))     g_gx2.frame_depth_draws += done_draws;
#if GX2_PROF
                                s_prof.draws += done_draws;
                                if (depth_only) s_prof.depth_only_draws += done_draws;
                                s_prof.same_sp_hits += done_draws;
#if GX2_PROF_SUBDRAW
                                uint64_t _dt_batch = prof_now() - _tb0;
                                s_prof.draw_total_ns += _dt_batch;
#endif
                                if (depth_only) {
                                    s_st.pass_prof_depth_draws += done_draws;
#if GX2_PROF_SUBDRAW
                                    s_st.pass_prof_depth_ns    += _dt_batch;
#endif
                                } else {
                                    s_st.pass_prof_draws       += done_draws;
#if GX2_PROF_SUBDRAW
                                    s_st.pass_prof_ns          += _dt_batch;
#endif
                                }
#endif
                            }
                            if (has_vs) s_st.dirty_ubo_mask[0] |= (1u << vs_idx);
                            if (has_fs) s_st.dirty_ubo_mask[1] |= (1u << fs_idx);
                            replay_list(handle, depth + 1);
                            for (uint32_t j = i + 1u; j < count; j++) {
                                replay_bind_ubo4(ubo_slot, addrs[j], ubo_size);
                                replay_list(handle, depth + 1);
                            }
                            return;
                        }
                    }
                }
                done_draws++;
                gx2_replay_flush_staged_before_draw();
                emit_gx2_draw_indexed(prim, de_count, GX2_INDEX_TYPE_U16_LE, draw_ptr,
                                      base_vtx, inst_cnt, base_inst);
            }
            if (done_draws > 0u) {
                g_gx2.frame_draws += done_draws;
                if (__builtin_expect(s_st.pass_is_win_rt, 0)) {
                    g_gx2.frame_win_draws += done_draws;
                } else if (__builtin_expect(depth_only, 0)) {
                    g_gx2.frame_depth_draws += done_draws;
                }
#if GX2_PROF
                s_prof.draws += done_draws;
                if (depth_only) s_prof.depth_only_draws += done_draws;
                s_prof.same_sp_hits += done_draws;
#if GX2_PROF_SUBDRAW
                uint64_t _dt_batch = prof_now() - _tb0;
                s_prof.draw_total_ns += _dt_batch;
#endif
                if (depth_only) {
                    s_st.pass_prof_depth_draws += done_draws;
#if GX2_PROF_SUBDRAW
                    s_st.pass_prof_depth_ns    += _dt_batch;
#endif
                } else {
                    s_st.pass_prof_draws       += done_draws;
#if GX2_PROF_SUBDRAW
                    s_st.pass_prof_ns          += _dt_batch;
#endif
                }
#endif
            }
            if (has_vs && !vs_use && prev_addr != addrs[0]) s_st.dirty_ubo_mask[0] |= (1u << vs_idx);
            if (has_fs && !fs_use && prev_addr != addrs[0]) s_st.dirty_ubo_mask[1] |= (1u << fs_idx);
            return;
        }
#ifdef __WIIU__
        else {
            // Wave Q8 Cut 4: Lightweight batch loop supporting SHADER_PAK_BIND_TEX_FLAG UBOs
            // (stages into s_vs/fs_tex2d_pool via bind_buf_as_tex2d() + regular UBO if the other stage is non-TEX).
            GX2PrimitiveMode prim = map_primitive((uint32_t)(simple->flags & 0xFu));
            uint32_t de_count  = simple->count;
            uint32_t base_vtx  = simple->base_vtx;
            uint32_t base_inst = simple->base_inst;
            uint32_t inst_cnt  = simple->inst_cnt ? simple->inst_cnt : 1u;
            const void *draw_ptr = s_st.last_ibo_ptr;
            uint32_t ring_gen  = s_ring_cache_gen;
            uint32_t tex2d_gen = s_tex2d_pool_gen;
            bool depth_only    = (s_st.rt_count == 0) || !(s_st.bound_stages & 2u);
            uint32_t vs_max_sz = (vs_use && (vs_bind & SHADER_PAK_BIND_TEX_FLAG) == 0u && (uint32_t)vs_bind < 16u)
                               ? (uint32_t)sp->ubo_max_sz[0][vs_bind] : 0u;
            uint32_t fs_max_sz = (fs_use && (fs_bind & SHADER_PAK_BIND_TEX_FLAG) == 0u && (uint32_t)fs_bind < 16u)
                               ? (uint32_t)sp->ubo_max_sz[1][fs_bind] : 0u;

            if (__builtin_expect(!s_st.pass_rt_dirty_done && s_clean_rt_cnt != 0u, 0)) {
                for (int ri = 0; ri < s_st.rt_count && ri < 8; ri++) {
                    if (s_st.rt_color[ri] && s_st.rt_color[ri]->backend &&
                        ((Gx2TexBackend *)s_st.rt_color[ri]->backend)->clean_kind != 0u) {
#ifdef __WIIU__
                        if (s_st.bound_cb[ri]) {
                            if (s_st.bound_cb[ri]->viewNumSlices <= 1u) {
                                rt_clean_invalidate_be_mip_slice((Gx2TexBackend *)s_st.rt_color[ri]->backend,
                                                                 s_st.bound_cb[ri]->viewMip,
                                                                 s_st.bound_cb[ri]->viewFirstSlice);
                            } else {
                                rt_clean_invalidate_be((Gx2TexBackend *)s_st.rt_color[ri]->backend);
                            }
                        } else
#endif
                        rt_clean_invalidate_be((Gx2TexBackend *)s_st.rt_color[ri]->backend);
                    }
                }
                if (s_st.rt_depth && s_st.rt_depth->backend &&
                    ((Gx2TexBackend *)s_st.rt_depth->backend)->clean_kind != 0u &&
                    ((s_st.ds_state[0] && s_st.ds_state[1]) ||
                     (s_st.ds_state[3] && nvn_format_has_stencil(s_st.rt_depth->format)))) {
#ifdef __WIIU__
                    if (s_st.bound_db) {
                        if (s_st.bound_db->viewNumSlices <= 1u) {
                            rt_clean_invalidate_be_mip_slice((Gx2TexBackend *)s_st.rt_depth->backend,
                                                             s_st.bound_db->viewMip,
                                                             s_st.bound_db->viewFirstSlice);
                        } else {
                            rt_clean_invalidate_be((Gx2TexBackend *)s_st.rt_depth->backend);
                        }
                    } else
#endif
                    rt_clean_invalidate_be((Gx2TexBackend *)s_st.rt_depth->backend);
                }
            }

            uint64_t prev_addr  = addrs[0];
            uint32_t done_draws = 0u;
            for (uint32_t i = 1u; i < count; i++) {
                uint64_t addr = addrs[i];
                if (__builtin_expect(addr < GUEST_LO || addr >= GUEST_HI, 0)) {
                    if (done_draws > 0u) {
                        g_gx2.frame_draws += done_draws;
                        if (__builtin_expect(s_st.pass_is_win_rt, 0)) g_gx2.frame_win_draws += done_draws;
                        else if (__builtin_expect(depth_only, 0))     g_gx2.frame_depth_draws += done_draws;
#if GX2_PROF
                        s_prof.draws += done_draws;
                        if (depth_only) s_prof.depth_only_draws += done_draws;
                        s_prof.same_sp_hits += done_draws;
#if GX2_PROF_SUBDRAW
                        uint64_t _dt_batch = prof_now() - _tb0;
                        s_prof.draw_total_ns += _dt_batch;
#endif
                        if (depth_only) {
                            s_st.pass_prof_depth_draws += done_draws;
#if GX2_PROF_SUBDRAW
                            s_st.pass_prof_depth_ns    += _dt_batch;
#endif
                        } else {
                            s_st.pass_prof_draws       += done_draws;
#if GX2_PROF_SUBDRAW
                            s_st.pass_prof_ns          += _dt_batch;
#endif
                        }
#endif
                    }
                    for (uint32_t j = i; j < count; j++) {
                        replay_bind_ubo4(ubo_slot, addrs[j], ubo_size);
                        replay_list(handle, depth + 1);
                    }
                    return;
                }
                if (addr != prev_addr) {
                    prev_addr = addr;
                    if (has_vs) {
                        s_st.ubos[0][vs_idx].address = addr;
                        s_st.ubos[0][vs_idx].size    = ubo_size;
                    }
                    if (has_fs) {
                        s_st.ubos[1][fs_idx].address = addr;
                        s_st.ubos[1][fs_idx].size    = ubo_size;
                    }
                    NvnBufRange br = { addr, ubo_size };
                    ubo_batch_begin();
                    if (vs_use) {
                        if (vs_bind & SHADER_PAK_BIND_TEX_FLAG) {
                            bind_buf_as_tex2d(0, (uint32_t)(vs_bind & 0x7Fu), br, 256u, 16u);
                        } else {
                            bind_ubo_block_fast(0, (uint32_t)vs_bind, br, vs_max_sz);
                        }
                    }
                    if (fs_use) {
                        if (fs_bind & SHADER_PAK_BIND_TEX_FLAG) {
                            bind_buf_as_tex2d(1, (uint32_t)(fs_bind & 0x7Fu), br, 256u, 16u);
                        } else {
                            bind_ubo_block_fast(1, (uint32_t)fs_bind, br, fs_max_sz);
                        }
                    }
                    ubo_batch_end();
                    if (__builtin_expect(s_ring_cache_gen != ring_gen ||
                                         s_tex2d_pool_gen != tex2d_gen, 0)) {
                        if (done_draws > 0u) {
                            g_gx2.frame_draws += done_draws;
                            if (__builtin_expect(s_st.pass_is_win_rt, 0)) g_gx2.frame_win_draws += done_draws;
                            else if (__builtin_expect(depth_only, 0))     g_gx2.frame_depth_draws += done_draws;
#if GX2_PROF
                            s_prof.draws += done_draws;
                            if (depth_only) s_prof.depth_only_draws += done_draws;
                            s_prof.same_sp_hits += done_draws;
#if GX2_PROF_SUBDRAW
                            uint64_t _dt_batch = prof_now() - _tb0;
                            s_prof.draw_total_ns += _dt_batch;
#endif
                            if (depth_only) {
                                s_st.pass_prof_depth_draws += done_draws;
#if GX2_PROF_SUBDRAW
                                s_st.pass_prof_depth_ns    += _dt_batch;
#endif
                            } else {
                                s_st.pass_prof_draws       += done_draws;
#if GX2_PROF_SUBDRAW
                                s_st.pass_prof_ns          += _dt_batch;
#endif
                            }
#endif
                        }
                        if (has_vs) s_st.dirty_ubo_mask[0] |= (1u << vs_idx);
                        if (has_fs) s_st.dirty_ubo_mask[1] |= (1u << fs_idx);
                        replay_list(handle, depth + 1);
                        for (uint32_t j = i + 1u; j < count; j++) {
                            replay_bind_ubo4(ubo_slot, addrs[j], ubo_size);
                            replay_list(handle, depth + 1);
                        }
                        return;
                    }
                }
                done_draws++;
                gx2_replay_flush_staged_before_draw();
                emit_gx2_draw_indexed(prim, de_count, GX2_INDEX_TYPE_U16_LE, draw_ptr,
                                      base_vtx, inst_cnt, base_inst);
            }
            if (done_draws > 0u) {
                g_gx2.frame_draws += done_draws;
                if (__builtin_expect(s_st.pass_is_win_rt, 0)) {
                    g_gx2.frame_win_draws += done_draws;
                } else if (__builtin_expect(depth_only, 0)) {
                    g_gx2.frame_depth_draws += done_draws;
                }
#if GX2_PROF
                s_prof.draws += done_draws;
                if (depth_only) s_prof.depth_only_draws += done_draws;
                s_prof.same_sp_hits += done_draws;
#if GX2_PROF_SUBDRAW
                uint64_t _dt_batch = prof_now() - _tb0;
                s_prof.draw_total_ns += _dt_batch;
#endif
                if (depth_only) {
                    s_st.pass_prof_depth_draws += done_draws;
#if GX2_PROF_SUBDRAW
                    s_st.pass_prof_depth_ns    += _dt_batch;
#endif
                } else {
                    s_st.pass_prof_draws       += done_draws;
#if GX2_PROF_SUBDRAW
                    s_st.pass_prof_ns          += _dt_batch;
#endif
                }
#endif
            }
            if (has_vs && !vs_use && prev_addr != addrs[0]) s_st.dirty_ubo_mask[0] |= (1u << vs_idx);
            if (has_fs && !fs_use && prev_addr != addrs[0]) s_st.dirty_ubo_mask[1] |= (1u << fs_idx);
            return;
        }
#endif
    }

    // Fallback for complex/non-simple DLs or unusual state: 100% bit-exact per-instance replay.
    for (uint32_t i = 1u; i < count; i++) {
        replay_bind_ubo4(ubo_slot, addrs[i], ubo_size);
        replay_list(handle, depth + 1);
    }
}

static void replay_list(uint64_t handle, int depth) {
    if (!handle || depth > 8) return;
    const uint8_t *p = (const uint8_t *)(uintptr_t)handle;

    for (int guard = 0; p && guard < 1000000; guard++) {
        const CmdHdr *h = (const CmdHdr *)p;
        uint32_t op = h->op;

        // R6: Dense switch(op) dispatch for the hottest ops (balanced binary dispatch under -fno-jump-tables);
        // all cold ops outlined to replay_list_cold_op()!
        switch (op) {
        case CMD_BIND_UNIFORM_BUFFERS: {
            const CmdBindRec *rb = (const CmdBindRec *)p;
            uint32_t stg   = rb->a;
            uint32_t first = rb->b;
            uint32_t count = rb->c;
            const NvnBufRange *br = (const NvnBufRange *)(p + sizeof(CmdBindRec));
            if (__builtin_expect(count == 1u && stg < 2u && first < SHADER_PAK_MAX_CBUFS, 1)) {
                NvnBufRange b0 = br[0];
                NvnBufRange *dst = &s_st.ubos[stg][first];
                if (((dst->address ^ b0.address) | (dst->size ^ b0.size)) != 0ull) {
                    *dst = b0;
                    s_st.dirty_ubo_mask[stg] |= (1u << first);
                }
            } else if (stg < 6u) {
                uint32_t dmask = 0u;
                for (uint32_t i = 0; i < count && (first + i) < SHADER_PAK_MAX_CBUFS; i++) {
                    uint32_t sl = first + i;
                    NvnBufRange bi = br[i];
                    NvnBufRange *dst = &s_st.ubos[stg][sl];
                    if (((dst->address ^ bi.address) | (dst->size ^ bi.size)) != 0ull) {
                        *dst = bi;
                        if (sl < 32u) dmask |= (1u << sl);
                    }
                }
                if (stg < 2u && dmask) s_st.dirty_ubo_mask[stg] |= dmask;
            }
            break;
        }
        case CMD_BIND_TEXTURES: {
            const CmdBindRec *rb = (const CmdBindRec *)p;
            uint32_t stg   = rb->a;
            uint32_t first = rb->b;
            uint32_t count = rb->c;
            const uint64_t *hs = (const uint64_t *)(p + sizeof(CmdBindRec));
            if (__builtin_expect(count == 1u && stg < 2u && first < 32u, 1)) {
                uint64_t h0 = hs[0];
                if (s_st.tex_handles[stg][first] != h0) {
                    s_st.tex_handles[stg][first] = h0;
                    s_st.dirty_tex_mask[stg]    |= (1u << first);
                }
            } else if (stg < 6u) {
                uint32_t dmask = 0u;
                for (uint32_t i = 0; i < count && (first + i) < 32u; i++) {
                    uint32_t sl = first + i;
                    if (s_st.tex_handles[stg][sl] != hs[i]) {
                        s_st.tex_handles[stg][sl] = hs[i];
                        dmask |= (1u << sl);
                    }
                }
                if (stg < 2u && dmask) s_st.dirty_tex_mask[stg] |= dmask;
            }
            break;
        }
        case CMD_BIND_VERTEX_BUFFERS: {
            const CmdBindRec *rb = (const CmdBindRec *)p;
            uint32_t first = rb->b;
            uint32_t count = rb->c;
            const NvnBufRange *br = (const NvnBufRange *)(p + sizeof(CmdBindRec));
            if (__builtin_expect(count == 1u && first < 16u, 1)) {
                NvnBufRange b0 = br[0];
                NvnBufRange *dst = &s_st.vbos[first];
                if (((dst->address ^ b0.address) | (dst->size ^ b0.size)) != 0ull) {
                    *dst = b0;
                    s_st.dirty_vbo_mask |= (1u << first);
                }
            } else {
                uint32_t dmask = 0u;
                for (uint32_t i = 0; i < count && (first + i) < 16u; i++) {
                    uint32_t sl = first + i;
                    NvnBufRange bi = br[i];
                    NvnBufRange *dst = &s_st.vbos[sl];
                    if (((dst->address ^ bi.address) | (dst->size ^ bi.size)) != 0ull) {
                        *dst = bi;
                        dmask |= (1u << sl);
                    }
                }
                if (dmask) s_st.dirty_vbo_mask |= dmask;
            }
            break;
        }
        case CMD_DRAW_ELEMENTS:
            execute_draw(h, true);
            break;
        case CMD_BIND_PROGRAM: {
            const CmdRec2 *rp = (const CmdRec2 *)p;
            NvnProgram *old_prog = s_st.program;
            uint32_t old_stages  = s_st.bound_stages;
            s_st.program = nvn_bind_program(s_st.program, &s_st.bound_stages,
                                            (NvnProgram *)(uintptr_t)rp->x[0], (uint32_t)rp->x[1]);
            if (s_st.program != old_prog || ((s_st.bound_stages ^ old_stages) & 2u)) {
                s_st.last_resolved_prog = NULL;
                s_st.last_resolved_sp   = NULL;
            }
            break;
        }
        case CMD_DRAW_ARRAYS:
            execute_draw(h, false);
            break;
        case CMD_CALL: {
            if (__builtin_expect(s_upd_dirty_pending, 0)) upd_ubo_flush_dirty();
            uint32_t n = (uint32_t)((const CmdRec1 *)p)->x[0];
            const uint64_t *sub = (const uint64_t *)(p + sizeof(CmdRec1));
            for (uint32_t i = 0; i < n; i++) {
                replay_list(sub[i], depth + 1);
            }
            break;
        }
#ifdef CMD_CALL_UBO_BATCH
        case CMD_CALL_UBO_BATCH:
            replay_call_ubo_batch((const CmdCallUboBatchRec *)p, depth);
            break;
#endif
        case CMD_JUMP:
            p = (const uint8_t *)(uintptr_t)((const CmdRec1 *)p)->x[0];
            continue;
        case CMD_END:
            if (__builtin_expect(s_upd_dirty_pending, 0)) upd_ubo_flush_dirty();
            return;
        default:
            replay_list_cold_op(h, op, p);
            break;
        }

        if (__builtin_expect(h->size < sizeof(CmdHdr), 0)) break;
        p += h->size;
    }
    if (__builtin_expect(s_upd_dirty_pending, 0)) upd_ubo_flush_dirty();
}

void gx2_replay_execute_batch_direct(const uint64_t *handles, int count) {
    uint64_t _te0 = wiiu_time_ns();
    uint64_t _rw0 = s_ring_reuse_wait_ns;
    if (g_gx2.t_first_gpu_kick_ns == 0ull) {
        g_gx2.t_first_gpu_kick_ns = _te0;
    }
    if (s_st.mid_flush_last_ns == 0ull) {
        s_st.mid_flush_last_ns = _te0;
    }
#if GX2_PROF
    s_prof.submits++;
#endif
    g_gx2.submit_ts_cache = g_gx2.initialized ? GX2GetLastSubmittedTimeStamp() : 0;
    s_retired_ts_cache    = g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0;
    // Safe-mode L1+: force conservative UBO snapshot & emit extra GPU invalidate barrier before submit
    // (zero overhead at L0_NORMAL; restores SD-configured snapshot flag on hysteresis step-down).
    if (__builtin_expect(gx2_safe_mode_level() >= GPU_SAFE_L1_SNAPSHOT_SAFE, 0)) {
        s_force_guest_ubo_snapshot  = true;
        s_safe_mode_snapshot_active = true;
        if (g_gx2.initialized) {
            GX2Invalidate(GX2_INVALIDATE_MODE_RECOVERY_ALL, NULL, 0u);
        }
    } else {
        s_safe_mode_snapshot_active = false;
        if (__builtin_expect(s_force_guest_ubo_snapshot != s_force_guest_ubo_snapshot_cfg, 0)) {
            s_force_guest_ubo_snapshot = s_force_guest_ubo_snapshot_cfg;
        }
    }
    gx2_guest_flush_begin_submit();
    uint32_t prev_tex_pool_gen = s_st.cur_tex_pool_gen;
    uint32_t prev_smp_pool_gen = s_st.cur_smp_pool_gen;
    s_st.cur_sub_gen           = gx2_guest_flush_cur_sub();
    s_st.cur_tex_pool_gen      = __atomic_load_n(&g_nvn_tex_pool_write_gen, __ATOMIC_ACQUIRE);
    s_st.cur_smp_pool_gen      = __atomic_load_n(&g_nvn_smp_pool_write_gen, __ATOMIC_ACQUIRE);
    s_st.cur_tex_pool_gen_even = ((s_st.cur_tex_pool_gen & 1u) == 0u && s_st.cur_tex_pool_gen != 0u)
                               ? s_st.cur_tex_pool_gen : 0xFFFFFFFFu;
    s_st.cur_smp_pool_gen_even = ((s_st.cur_smp_pool_gen & 1u) == 0u && s_st.cur_smp_pool_gen != 0u)
                               ? s_st.cur_smp_pool_gen : 0xFFFFFFFFu;
    s_st.tex_pool_quiescent    = ((s_st.cur_tex_pool_gen & 1u) == 0u && s_st.cur_tex_pool_gen != 0u);
    s_st.smp_pool_quiescent    = ((s_st.cur_smp_pool_gen & 1u) == 0u && s_st.cur_smp_pool_gen != 0u);
#ifdef __WIIU__
    {
        uint16_t cur_f16 = (uint16_t)g_gx2.frame_count;
        if (s_st.cur_tex_pool_gen != prev_tex_pool_gen ||
            s_st.cur_smp_pool_gen != prev_smp_pool_gen ||
            s_st.cur_tex_pool_gen_even == 0xFFFFFFFFu ||
            s_st.cur_smp_pool_gen_even == 0xFFFFFFFFu ||
            s_tex_fast_valid_frame != cur_f16) {
            s_tex_fast_valid_mask[0] = 0u;
            s_tex_fast_valid_mask[1] = 0u;
            s_tex_fast_valid_frame   = cur_f16;
        }
    }
#endif
    refresh_tex_mut_gen();
    {
        bool low_aniso = (g_gx2.last_frame_draws >= 250u ||
                          g_gx2.frame_drs_scale < 0.999f ||
                          (g_gx2.last_frame_draws >= 60u && g_gx2.last_gpu_busy_ms > 28.0f));
        if (__builtin_expect(low_aniso != s_last_smp_low_aniso, 0)) {
            s_last_smp_low_aniso = low_aniso;
            smp_resolve_cache_invalidate();
        }
    }
    s_sub_cpu_gates_worldao = (acnh_perf_get_worldao_skips_u32() > 0u);
    bool pool_changed = false;
    {
        uint32_t pcg = __atomic_load_n(&g_gx2_pool_change_gen, __ATOMIC_ACQUIRE);
        if (__builtin_expect(pcg != s_last_pool_change_gen, 0)) {
            s_last_pool_change_gen = pcg;
            pool_changed = true;
            memset(s_coh_zc_entry,        0, sizeof s_coh_zc_entry);
            memset(s_coh_zc_flushed_slab, 0, sizeof s_coh_zc_flushed_slab);
            memset(s_ubo_coh_64k_pages,   0, sizeof s_ubo_coh_64k_pages);
            memset(s_nc_ubo_cache,        0, sizeof s_nc_ubo_cache);
            s_coh_ban_min_p = 0xFFFFFFFFu;
            s_coh_ban_max_p = 0u;
            ring_caches_invalidate();
            static_ubo_invalidate_all(false);
            simple_baked_dl_cache_invalidate();
            static_tex2d_evict_all();
        }
    }
#if GX2_PROF
    uint64_t _tls0 = prof_now();
    gx2_tex_sync_dirty_linear_outside_pass();
    s_prof.lin_sync_ns += prof_now() - _tls0;
#else
    gx2_tex_sync_dirty_linear_outside_pass();
#endif
    sync_draw_slow_flags();
    if (++s_coh_sub_gen == 0u) {
        memset(s_coh_zc_flushed_slab, 0, sizeof s_coh_zc_flushed_slab);
        memset(s_nc_ubo_cache,        0, sizeof s_nc_ubo_cache);
        coh_snap_cache_invalidate();
        s_coh_sub_gen = 1u;
    }
    reset_pass_clear_tracking();
    clean_attr_cache_invalidate();
    s_st.ssbo_dirty         = true;
    s_st.last_resolved_prog = NULL;
    s_st.last_resolved_sp   = NULL;
    // 2-submit-settled global dirty-gen epoch short-circuit (Wave Q10 G1):
    // gx2_guest_dirty_gen_at(0,0,NULL) reads s_global_dirty_gen with Acquire semantics.
    // Core 0's own non-attr CMD_UPDATE_UNIFORM_BUFFER calls increment s_global_dirty_gen by +1
    // AND s_sub_nonattr_upd_bumps by +1 (while leaving all cached/settled VBO/IBO pages untouched).
    // Checking exact delta `(uint32_t)(cur_global_dgen - s_dgen_epoch_ref_gd) == s_sub_nonattr_upd_bumps`
    // guarantees ZERO external Core 1/2 gx2_guest_mark_dirty() or gx2_guest_pool_changed() calls
    // (any concurrent external bump or 32-bit wrap-through-0 breaks exact equality immediately!).
    uint32_t cur_global_dgen = gx2_guest_dirty_gen_at(0ull, 0ull, NULL);
    bool no_ext_dgen_bump    = (!pool_changed &&
                                cur_global_dgen != 0u &&
                                s_dgen_epoch_ref_gd != 0u &&
                                (uint32_t)(cur_global_dgen - s_dgen_epoch_ref_gd) == s_sub_nonattr_upd_bumps &&
                                !s_sub_had_attr_mut &&
                                s_local_noncoh_bump_gen == s_last_sub_local_noncoh_gen);
    bool dgen_epoch_settled  = (no_ext_dgen_bump && s_dgen_epoch_armed);
    if (!no_ext_dgen_bump) {
        s_dgen_epoch_armed          = false;
        s_dgen_settled_epoch        = 0u;
        s_last_sub_local_noncoh_gen = s_local_noncoh_bump_gen;
        settled_clean_attr_invalidate();
    } else {
        s_dgen_epoch_armed   = true;
        s_dgen_settled_epoch = cur_global_dgen;
    }
    s_dgen_epoch_ref_gd     = cur_global_dgen;
    s_last_sub_global_dgen  = cur_global_dgen;
    s_sub_nonattr_upd_bumps = 0u;
    s_sub_had_attr_mut      = false;
    s_st.dgen_epoch_settled = dgen_epoch_settled;
    if (!dgen_epoch_settled) {
        settled_clean_attr_invalidate();
    }
    // Preserve s_ring_ubo_cache, s_gmem_ring_cache, s_st.last_bound_sp (when no SSBOs active),
    // and non-coherent static last_ubo/last_vbo bindings across mid-frame submits; iterate only
    // live slots via bitmasks (__builtin_ctz) instead of scanning all 32 UBO + 16 VBO slots!
    uint16_t inv_gx2_ubo[2] = { 0u, 0u };
    for (int st = 0; st < 2; st++) {
        uint32_t live = s_st.last_ubo_live_mask[st];
        if (!live) continue;
        uint32_t nc_m  = live & s_st.last_ubo_noncoh_mask[st];
        uint32_t coh_m = live & ~nc_m;
        if (coh_m) {
            inv_gx2_ubo[st]            |= (uint16_t)coh_m;
            s_st.last_ubo_live_mask[st] &= (uint16_t)~coh_m;
            while (coh_m) {
                uint32_t sl = (uint32_t)__builtin_ctz(coh_m);
                coh_m &= coh_m - 1u;
                s_st.last_ubo[st][sl].guest_src  = NULL;
                s_st.last_ubo[st][sl].guest_sz   = 0u;
                s_st.last_ubo[st][sl].guest_dgen = 0u;
                s_st.last_ubo[st][sl].guest_coh  = true;
            }
        }
        if (!dgen_epoch_settled) {
            while (nc_m) {
                uint32_t sl = (uint32_t)__builtin_ctz(nc_m);
                nc_m &= nc_m - 1u;
                const void *gsrc = s_st.last_ubo[st][sl].guest_src;
                bool keep = false;
                if (gsrc && g_guest_arena &&
                    (const uint8_t *)gsrc >= g_guest_arena &&
                    (const uint8_t *)gsrc < g_guest_arena + g_guest_arena_size) {
                    uint64_t ga = g_to_guest(gsrc);
                    uint64_t gs = s_st.last_ubo[st][sl].guest_sz;
                    if (!pool_changed && ga >= GUEST_LO && ga < GUEST_HI && gs > 0ull && ga + gs <= GUEST_HI) {
                        uint32_t p0 = (uint32_t)((ga - GUEST_LO) >> 16);
                        uint32_t p1 = (uint32_t)(((ga + gs - 1ull) - GUEST_LO) >> 16);
                        if (p0 == p1 && p0 < GX2_DIRTY_PAGES) {
                            keep = (__atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED) == s_st.last_ubo[st][sl].guest_dgen);
                        } else {
                            bool coh = false;
                            uint32_t dgen = gx2_guest_dirty_gen_at(ga, gs, &coh);
                            keep = (!coh && dgen == s_st.last_ubo[st][sl].guest_dgen);
                        }
                    } else {
                        bool coh = false;
                        uint32_t dgen = gx2_guest_dirty_gen_at(ga, gs, &coh);
                        keep = (!coh && dgen == s_st.last_ubo[st][sl].guest_dgen);
                    }
                }
                if (!keep) {
                    s_st.last_ubo[st][sl].guest_src  = NULL;
                    s_st.last_ubo[st][sl].guest_sz   = 0u;
                    s_st.last_ubo[st][sl].guest_dgen = 0u;
                    s_st.last_ubo[st][sl].guest_coh  = true;
                    s_st.last_ubo_live_mask[st]     &= (uint16_t)~(1u << sl);
                    s_st.last_ubo_noncoh_mask[st]   &= (uint16_t)~(1u << sl);
                    inv_gx2_ubo[st]                 |= (uint16_t)(1u << sl);
                }
            }
        }
    }
    const Gx2ShaderProg *prev_sp = s_st.last_bound_sp;
    if (prev_sp && prev_sp->has_pak_meta && !prev_sp->is_fallback &&
        prev_sp->pak.vs_ssbo_read == 0u && s_st.ssbo_bound_mask[1] == 0u) {
        for (int st = 0; st < 2; st++) {
            uint32_t um = prev_sp->used_ubo_mask[st];
            uint32_t dm = 0u;
            while (um) {
                uint32_t ubo_idx = (uint32_t)__builtin_ctz(um);
                um &= um - 1u;
                uint8_t bind = prev_sp->ubo_to_bind[st][ubo_idx];
                if (bind & SHADER_PAK_BIND_TEX_FLAG) {
                    dm |= (1u << ubo_idx);
                } else if (bind < 16u && ((inv_gx2_ubo[st] >> bind) & 1u)) {
                    dm |= (1u << ubo_idx);
                }
            }
            s_st.dirty_ubo_mask[st] |= dm;
        }
        if (s_st.cur_tex_pool_gen != prev_tex_pool_gen ||
            s_st.cur_smp_pool_gen != prev_smp_pool_gen) {
            s_st.dirty_tex_mask[0] = 0xFFFFFFFFu;
            s_st.dirty_tex_mask[1] = 0xFFFFFFFFu;
        } else {
            for (int st = 0; st < 2; st++) {
                uint32_t tcnt = prev_sp->tex_cnt[st];
                for (uint32_t i = 0u; i < tcnt; i++) {
                    uint8_t unit = prev_sp->tex_unit[st][i];
                    if (unit >= 16u) continue;
                    Gx2TexBackend *tb = s_st.last_tex_slot[st][unit].tb;
                    if (!tb || tb->fast_flags != 0u) {
                        uint8_t sl = prev_sp->tex_slot[st][i];
                        if (sl < 32u) s_st.dirty_tex_mask[st] |= (1u << sl);
                    }
                }
            }
        }
    } else {
        s_st.last_bound_sp     = NULL;
        s_st.dirty_ubo_mask[0] = 0xFFFFFFFFu;
        s_st.dirty_ubo_mask[1] = 0xFFFFFFFFu;
    }
    uint32_t live_vbo  = s_st.last_vbo_live_mask;
    uint32_t dirty_vbo = (~live_vbo) & 0xFFFFu;
    uint32_t nc_vbo    = live_vbo & s_st.last_vbo_noncoh_mask;
    uint32_t coh_vbo   = live_vbo & ~nc_vbo;
    if (coh_vbo) {
        s_st.last_vbo_live_mask &= (uint16_t)~coh_vbo;
        dirty_vbo               |= coh_vbo;
        while (coh_vbo) {
            uint32_t s = (uint32_t)__builtin_ctz(coh_vbo);
            coh_vbo &= coh_vbo - 1u;
            s_st.last_vbo[s].guest_addr = 0ull;
        }
    }
    if (!dgen_epoch_settled) {
        while (nc_vbo) {
            uint32_t s = (uint32_t)__builtin_ctz(nc_vbo);
            nc_vbo &= nc_vbo - 1u;
            uint64_t ga = s_st.last_vbo[s].guest_addr;
            uint64_t gs = s_st.last_vbo[s].guest_size;
            bool keep = false;
            if (!pool_changed && ga >= GUEST_LO && ga < GUEST_HI && gs > 0ull && ga + gs <= GUEST_HI) {
                uint32_t p0 = (uint32_t)((ga - GUEST_LO) >> 16);
                uint32_t p1 = (uint32_t)(((ga + gs - 1ull) - GUEST_LO) >> 16);
                if (p0 == p1 && p0 < GX2_DIRTY_PAGES) {
                    keep = (__atomic_load_n(&g_gx2_page_dirty_gen[p0], __ATOMIC_RELAXED) == s_st.last_vbo[s].dirty_gen);
                } else {
                    bool coh = false;
                    uint32_t dgen = gx2_guest_dirty_gen_at(ga, gs, &coh);
                    keep = (!coh && dgen == s_st.last_vbo[s].dirty_gen);
                }
            } else if (ga != 0ull && gs > 0ull) {
                bool coh = false;
                uint32_t dgen = gx2_guest_dirty_gen_at(ga, gs, &coh);
                keep = (!coh && dgen == s_st.last_vbo[s].dirty_gen);
            }
            if (!keep) {
                s_st.last_vbo[s].guest_addr = 0ull;
                s_st.last_vbo_live_mask    &= (uint16_t)~(1u << s);
                s_st.last_vbo_noncoh_mask  &= (uint16_t)~(1u << s);
                dirty_vbo                  |= (1u << s);
            }
        }
    }
    s_st.dirty_vbo_mask   |= dirty_vbo;
    for (int i = 0; i < count; i++) {
        if (handles[i]) {
            s_st.copy_row_stride   = 0ull;
            s_st.copy_image_stride = 0ull;
            replay_list(handles[i], 0);
        }
    }
    // R1: Never let pending_rt_next_p dangle across submits into a freed command buffer.
    s_st.pending_rt_next_p = NULL;
    // R2: Flush any deferred depth/color clear safely before submit end!
    if (__builtin_expect(s_st.pending_clr_cb_mask != 0u || s_st.pending_clr_db, 0)) {
        materialize_pending_clears(s_st.pending_clr_cb_mask, s_st.pending_clr_db);
    }
    if (__builtin_expect(s_upd_dirty_pending, 0)) upd_ubo_flush_dirty();
    if (s_coalesce_staged_dcstore || g_gx2_is_real_wiiu) {
        gx2_replay_flush_staged_cpu_to_gpu();
    }
    maybe_emit_mid_frame_flush_paced();
    uint64_t dt     = wiiu_time_ns() - _te0;
    uint64_t rw_dt  = s_ring_reuse_wait_ns - _rw0;
    uint64_t net_dt = (dt > rw_dt) ? (dt - rw_dt) : 0ull;
    g_gx2.cur_frame_replay_ns += net_dt;
#if GX2_PROF
    s_prof.replay_ns += net_dt;
#endif
}

void backend_execute(uint64_t handle) {
    if (!handle) return;
    gx2_enqueue_batch(&handle, 1);
}

void backend_execute_batch(const uint64_t *handles, int count) {
    if (!handles || count <= 0) return;
    gx2_enqueue_batch(handles, count);
}
