#!/usr/bin/env python3
"""Stage 3 ACNH_LATTE_STRICT Real-Wii-U Hardware Contract Validator test suite.

Verifies:
  1. Clean compilation of gx2_latte_strict.c with host clang (-std=c11 -O1 -Wall -Wextra -Werror).
  2. Clean Wii U cross-compiler syntax check with powerpc-eabi-gcc (-std=c11 -Wall -Wextra -Werror -fsyntax-only).
  3. Positive multi-pass frame test (0 faults across MEM1/MEM2/FG, HiZ, BC4, tex2d, UBO/VBO/IBO, 2-frame retire).
  4. Negative tests proving EVERY SINGLE ONE of L1..L10 fires its exact LatteStrictError code.
  5. Strict-abort mode verification (both abort_hook and real SIGABRT exit).
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GX2_DIR = ROOT / "runtime" / "nvn" / "gx2"
STRICT_H = GX2_DIR / "gx2_latte_strict.h"
STRICT_C = GX2_DIR / "gx2_latte_strict.c"

C_HARNESS = r"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gx2_latte_strict.h"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, name) do { \
    if (cond) { \
        g_pass++; \
        printf("  [PASS] %s\n", (name)); \
    } else { \
        g_fail++; \
        fprintf(stderr, "  [FAIL] %s (line %d)\n", (name), __LINE__); \
    } \
} while (0)

static void *aligned_buf(size_t align, size_t size) {
    void *p = NULL;
    if (posix_memalign(&p, align, size) != 0) {
        fprintf(stderr, "posix_memalign(%zu, %zu) failed\n", align, size);
        exit(2);
    }
    memset(p, 0, size);
    return p;
}

static uint32_t make_regs2(uint32_t comp_map, uint32_t endian_swap) {
    return (latte_expected_dst_sel(comp_map) << 16) | ((endian_swap & 3u) << 12);
}

static int g_abort_hook_calls = 0;
static LatteStrictError g_abort_hook_last_code = LATTE_ERR_NONE;

static void test_abort_hook(const LatteStrictFault *f, void *user) {
    (void)user;
    g_abort_hook_calls++;
    g_abort_hook_last_code = f ? f->code : LATTE_ERR_NONE;
}

// =========================================================================
// Positive Test: Clean multi-pass real-Wii-U frame (0 faults)
// =========================================================================
static void test_positive_clean_multipass_frame(void) {
    printf("\n=== Positive: Clean Multi-Pass Real-Wii-U Frame ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true /* is_real_wiiu */, LATTE_MODE_RECORD_ONLY);

    // Simulated MEM1 (2 MiB), MEM2 (2 MiB), FG (1 MiB), all 4096B aligned
    uint8_t *mem1 = (uint8_t *)aligned_buf(4096, 2u * 1024u * 1024u);
    uint8_t *mem2 = (uint8_t *)aligned_buf(4096, 2u * 1024u * 1024u);
    uint8_t *fg   = (uint8_t *)aligned_buf(4096, 1u * 1024u * 1024u);

    CHECK(latte_strict_register_mem_region(&v, LATTE_MEM_MEM1, mem1, 2u * 1024u * 1024u), "register MEM1");
    CHECK(latte_strict_register_mem_region(&v, LATTE_MEM_MEM2, mem2, 2u * 1024u * 1024u), "register MEM2");
    CHECK(latte_strict_register_mem_region(&v, LATTE_MEM_FG,   fg,   1u * 1024u * 1024u), "register FG");

    // Surfaces:
    //   1: Scene Color RT in MEM1 (1x AA, UNORM_R8_G8_B8_A8, 4096B align)
    //   2: Scene Depth RT in MEM1 (1x AA, HiZ enabled, 4096B align)
    //   3: Post-proc FLOAT_R32 RT in MEM2 (1x AA, 4096B align)
    //   4: BC4 CPU texture in MEM2 (compMap = 0x00000000 R,R,R,R)
    //   5: tex2d cbuf texture in MEM2 (UINT_R32_G32_B32_A32, native LE on real Wii U)
    //   6: TV Color RT in MEM1
    uint8_t *cb_scene_ptr = mem1 + 0x00000;
    uint8_t *db_scene_ptr = mem1 + 0x80000;
    uint8_t *cb_tv_ptr    = mem1 + 0x100000;
    uint8_t *rt_post_ptr  = mem2 + 0x00000;
    uint8_t *tex_bc4_ptr  = mem2 + 0x40000;
    uint8_t *tex_2d_ptr   = mem2 + 0x80000;

    // Buffers & shaders in MEM2
    uint8_t *ubo_ptr  = mem2 + 0xC0000; // 256B aligned
    uint8_t *vbo_ptr  = mem2 + 0xC1000; // 64B aligned
    uint8_t *ibo_ptr  = mem2 + 0xC2000; // 2B aligned
    uint8_t *vs_ptr   = mem2 + 0xC4000; // 256B aligned
    uint8_t *ps_ptr   = mem2 + 0xC5000; // 256B aligned
    uint8_t *scan_ptr = fg   + 0x00000; // 4096B aligned

    latte_strict_register_surface(&v, 1u, cb_scene_ptr, 64u * 1024u, 4096u,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE1X,
                                  true, false, false, "scene_cb");
    latte_strict_register_surface(&v, 2u, db_scene_ptr, 64u * 1024u, 4096u,
                                  LATTE_FMT_FLOAT_R32, LATTE_AA_MODE1X,
                                  true, true, true, "scene_db_hiz");
    latte_strict_register_surface(&v, 3u, rt_post_ptr, 64u * 1024u, 4096u,
                                  LATTE_FMT_FLOAT_R32, LATTE_AA_MODE1X,
                                  false, false, false, "post_r32f");
    latte_strict_register_surface(&v, 4u, tex_bc4_ptr, 16u * 1024u, 256u,
                                  LATTE_FMT_UNORM_BC4, LATTE_AA_MODE1X,
                                  false, false, false, "bc4_tex");
    latte_strict_register_surface(&v, 5u, tex_2d_ptr, 8u * 1024u, 256u,
                                  LATTE_FMT_UINT_R32_G32_B32_A32, LATTE_AA_MODE1X,
                                  false, false, false, "cbuf_tex2d");
    latte_strict_register_surface(&v, 6u, cb_tv_ptr, 64u * 1024u, 4096u,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE1X,
                                  true, false, false, "tv_cb");

    // Populate CPU textures, buffers, and shaders & invalidate properly
    memset(tex_bc4_ptr, 0x5A, 16u * 1024u);
    latte_strict_on_cpu_write_surface(&v, 4u);
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU_TEXTURE, tex_bc4_ptr, 16u * 1024u);

    memset(tex_2d_ptr, 0x33, 8u * 1024u);
    latte_strict_on_cpu_write_surface(&v, 5u);
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU_TEXTURE, tex_2d_ptr, 8u * 1024u);

    memset(ubo_ptr, 0x11, 1024u);
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU | LATTE_INVAL_UNIFORM_BLOCK, ubo_ptr, 1024u);
    memset(vbo_ptr, 0x22, 4096u);
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU_ATTRIBUTE_BUFFER, vbo_ptr, 4096u);
    memset(ibo_ptr, 0x44, 512u);
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU_ATTRIBUTE_BUFFER, ibo_ptr, 512u);
    memset(vs_ptr, 0xAA, 1024u);
    memset(ps_ptr, 0xBB, 1024u);
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU_SHADER, vs_ptr, 1024u);
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU_SHADER, ps_ptr, 1024u);

    // ---- Pass 1: 3D Scene Pass (clears, restore ctx, rebind CB+DB, bind resources, draw)
    latte_strict_on_clear_color(&v, 1u, "clear_scene_cb");
    latte_strict_on_clear_depth(&v, 2u, "clear_scene_db");
    latte_strict_on_restore_ctx(&v);
    latte_strict_on_set_color_buffer(&v, 0u, 1u, "bind_scene_cb");
    latte_strict_on_set_depth_buffer(&v, 2u, "bind_scene_db");
    latte_strict_on_set_alpha_to_mask(&v, false);

    LatteShaderDesc sh = {
        .vs_code = vs_ptr, .vs_size = 1024u,
        .ps_code = ps_ptr, .ps_size = 1024u,
        .vs_gpr = 42u, .vs_stack = 32u,
        .ps_gpr = 190u, .ps_stack = 128u,
        .r600_patched = 1u,
        .tag = "scene_shader"
    };
    latte_strict_on_bind_shader(&v, &sh);
    latte_strict_on_bind_buffer(&v, LATTE_BUF_UBO, ubo_ptr, 1024u, 0u, "scene_ubo");
    latte_strict_on_bind_buffer(&v, LATTE_BUF_VBO, vbo_ptr, 4096u, 0u, "scene_vbo");
    latte_strict_on_bind_buffer(&v, LATTE_BUF_IBO, ibo_ptr, 512u, 2u, "scene_ibo");

    // Bind BC4 texture (compMap == 0x00000000 -> DST_SEL == 0x000)
    LatteTexBindDesc t_bc4 = {
        .surf_id = 4u, .stage = 1u, .unit = 0u,
        .regs2 = make_regs2(0x00000000u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00000000u,
        .gx2_fmt = LATTE_FMT_UNORM_BC4,
        .endian_kind = LATTE_SURF_ENDIAN_LE,
        .mag_filter = LATTE_XY_FILTER_LINEAR,
        .min_filter = LATTE_XY_FILTER_LINEAR,
        .mip_filter = LATTE_MIP_FILTER_LINEAR,
        .check_regs = true,
        .tag = "bc4_bind"
    };
    latte_strict_on_bind_tex(&v, &t_bc4);

    // Bind tex2d cbuf texture (real Wii U -> ENDIAN_SWAP_NONE)
    LatteTexBindDesc t_2d = {
        .surf_id = 5u, .stage = 0u, .unit = 0u,
        .regs2 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00010203u,
        .gx2_fmt = LATTE_FMT_UINT_R32_G32_B32_A32,
        .endian_kind = LATTE_SURF_ENDIAN_TEX2D,
        .mag_filter = LATTE_XY_FILTER_POINT,
        .min_filter = LATTE_XY_FILTER_POINT,
        .mip_filter = LATTE_MIP_FILTER_NONE,
        .check_regs = true,
        .tag = "tex2d_bind"
    };
    latte_strict_on_bind_tex(&v, &t_2d);

    latte_strict_on_draw(&v, true /* writes_depth */, "scene_draw");
    latte_strict_on_end_pass(&v);
    latte_strict_on_clear_targets(&v);
    latte_strict_on_unbind_all_tex(&v);

    // ---- Between passes: Expand HiZ depth, invalidate CB & DB -> TEX, copy scene_cb -> post_r32f
    latte_strict_on_expand_depth(&v, 2u, "expand_scene_db");
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_DEPTH_BUFFER | LATTE_INVAL_TEXTURE,
                                   db_scene_ptr, 64u * 1024u);
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_COLOR_BUFFER | LATTE_INVAL_TEXTURE,
                                   cb_scene_ptr, 64u * 1024u);
    latte_strict_on_copy_surface(&v, 1u, 3u, "copy_scene_to_post");
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_COLOR_BUFFER | LATTE_INVAL_TEXTURE,
                                   rt_post_ptr, 64u * 1024u);

    // ---- Pass 2: Composite to TV CB sampling scene_cb, expanded scene_db, and FLOAT_R32 post_rt (POINT)
    latte_strict_on_clear_color(&v, 6u, "clear_tv_cb");
    latte_strict_on_restore_ctx(&v);
    latte_strict_on_set_color_buffer(&v, 0u, 6u, "bind_tv_cb");

    LatteTexBindDesc t_scene = {
        .surf_id = 1u, .stage = 1u, .unit = 0u,
        .regs2 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00010203u,
        .gx2_fmt = LATTE_FMT_UNORM_R8_G8_B8_A8,
        .endian_kind = LATTE_SURF_ENDIAN_LE,
        .mag_filter = LATTE_XY_FILTER_LINEAR,
        .min_filter = LATTE_XY_FILTER_LINEAR,
        .mip_filter = LATTE_MIP_FILTER_NONE,
        .check_regs = true,
        .tag = "sample_scene_cb"
    };
    LatteTexBindDesc t_depth = {
        .surf_id = 2u, .stage = 1u, .unit = 1u,
        .regs2 = make_regs2(0x00000000u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00000000u,
        .gx2_fmt = LATTE_FMT_FLOAT_R32,
        .endian_kind = LATTE_SURF_ENDIAN_LE,
        .mag_filter = LATTE_XY_FILTER_POINT,
        .min_filter = LATTE_XY_FILTER_POINT,
        .mip_filter = LATTE_MIP_FILTER_NONE,
        .check_regs = true,
        .tag = "sample_scene_db"
    };
    LatteTexBindDesc t_post = {
        .surf_id = 3u, .stage = 1u, .unit = 2u,
        .regs2 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00010203u,
        .gx2_fmt = LATTE_FMT_FLOAT_R32,
        .endian_kind = LATTE_SURF_ENDIAN_LE,
        .mag_filter = LATTE_XY_FILTER_POINT,
        .min_filter = LATTE_XY_FILTER_POINT,
        .mip_filter = LATTE_MIP_FILTER_POINT,
        .check_regs = true,
        .tag = "sample_post_r32f"
    };
    latte_strict_on_bind_tex(&v, &t_scene);
    latte_strict_on_bind_tex(&v, &t_depth);
    latte_strict_on_bind_tex(&v, &t_post);
    latte_strict_on_draw(&v, false, "composite_draw");
    latte_strict_on_end_pass(&v);

    // Scanbuffer check + 2-frame retire + clean free
    latte_strict_check_scanbuffer(&v, scan_ptr, 512u * 1024u, "tv_scanbuf");
    latte_strict_on_frame_present(&v); // frame 1 -> 2
    latte_strict_on_frame_present(&v); // frame 2 -> 3 (frame 1 now retired!)
    latte_strict_on_free_surface(&v, 3u, "free_post_rt_after_2_frames");

    if (latte_strict_total_faults(&v) != 0u) {
        fprintf(stderr, "  Unexpected fault: %s: %s\n",
                latte_strict_err_name(latte_strict_last_fault(&v)->code),
                latte_strict_last_fault(&v)->msg);
    }
    CHECK(latte_strict_total_faults(&v) == 0u, "clean multi-pass frame completes with 0 faults");
    CHECK(latte_strict_get_surface_taint(&v, 3u) == SURF_FREED, "retired surface transitions to SURF_FREED");

    free(mem1);
    free(mem2);
    free(fg);
}

// =========================================================================
// Negative L1: LATTE_ERR_COMPMAP_REGS (BC4 compMap == 0x00000000 clobber)
// =========================================================================
static void test_L1_compmap(void) {
    printf("\n=== L1: LATTE_ERR_COMPMAP_REGS ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    // Real Wii U gx2.rpl clobbers compMap=0x00000000 (R,R,R,R) to default RGBA (0x00010203 -> dst_sel=0x688)
    uint32_t clobbered_regs2 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_NONE);
    bool ok = latte_strict_check_compmap(&v, clobbered_regs2, 0x00000000u, "bc4_clobber");
    CHECK(!ok, "L1 rejects BC4 compMap==0x00000000 clobbered to RGBA");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_COMPMAP_REGS, "L1 emits LATTE_ERR_COMPMAP_REGS");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_COMPMAP_REGS) == 1u, "L1 counter == 1");

    // Properly re-stamped BC4 regs[2] passes
    uint32_t exact_regs2 = make_regs2(0x00000000u, LATTE_ENDIAN_SWAP_NONE);
    CHECK(latte_strict_check_compmap(&v, exact_regs2, 0x00000000u, "bc4_exact"), "L1 accepts exact BC4 dst_sel");

    // Arbitrary swizzle mismatch (BGRA vs RGBA)
    CHECK(!latte_strict_check_compmap(&v, clobbered_regs2, 0x02010003u, "bgra_mismatch"), "L1 rejects BGRA mismatch");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_COMPMAP_REGS) == 2u, "L1 counter == 2");
}

// =========================================================================
// Negative L2: LATTE_ERR_ENDIAN_SWAP (tex2d / CPU-BE / LE)
// =========================================================================
static void test_L2_endian_swap(void) {
    printf("\n=== L2: LATTE_ERR_ENDIAN_SWAP ===\n");
    LatteStrictValidator v_hw, v_cemu;
    latte_strict_init(&v_hw, true, LATTE_MODE_RECORD_ONLY);
    latte_strict_init(&v_cemu, false, LATTE_MODE_RECORD_ONLY);

    // Real Wii U tex2d UINT_R32x4 expects NONE (0), not 8_IN_32 (2)
    uint32_t r_8in32 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_8_IN_32);
    uint32_t r_none  = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_NONE);
    uint32_t r_8in16 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_8_IN_16);

    CHECK(!latte_strict_check_endian_swap(&v_hw, r_8in32, LATTE_FMT_UINT_R32_G32_B32_A32,
                                          LATTE_SURF_ENDIAN_TEX2D, "hw_tex2d_bad"),
          "L2 rejects 8_IN_32 on real Wii U tex2d");
    CHECK(latte_strict_last_fault(&v_hw)->code == LATTE_ERR_ENDIAN_SWAP, "L2 emits LATTE_ERR_ENDIAN_SWAP");

    // Cemu tex2d UINT_R32x4 expects 8_IN_32 (2), not NONE (0)
    CHECK(!latte_strict_check_endian_swap(&v_cemu, r_none, LATTE_FMT_UINT_R32_G32_B32_A32,
                                          LATTE_SURF_ENDIAN_TEX2D, "cemu_tex2d_bad"),
          "L2 rejects NONE on Cemu tex2d UINT_R32x4");
    CHECK(latte_strict_last_fault(&v_cemu)->code == LATTE_ERR_ENDIAN_SWAP, "L2 Cemu fault code matches");
    CHECK(latte_strict_check_endian_swap(&v_cemu, r_8in32, LATTE_FMT_UINT_R32_G32_B32_A32,
                                         LATTE_SURF_ENDIAN_TEX2D, "cemu_tex2d_ok"),
          "L2 accepts 8_IN_32 on Cemu tex2d");

    // CPU-BE UINT_R16x4 expects 8_IN_16 (1)
    CHECK(!latte_strict_check_endian_swap(&v_hw, r_none, LATTE_FMT_UINT_R16_G16_B16_A16,
                                          LATTE_SURF_ENDIAN_CPU_BE, "cpube_u16x4_bad"),
          "L2 rejects NONE on CPU-BE UINT_R16x4");
    CHECK(latte_strict_check_endian_swap(&v_hw, r_8in16, LATTE_FMT_UINT_R16_G16_B16_A16,
                                         LATTE_SURF_ENDIAN_CPU_BE, "cpube_u16x4_ok"),
          "L2 accepts 8_IN_16 on CPU-BE UINT_R16x4");

    // LE surface expects NONE (0)
    CHECK(!latte_strict_check_endian_swap(&v_hw, r_8in32, LATTE_FMT_UNORM_R8_G8_B8_A8,
                                          LATTE_SURF_ENDIAN_LE, "le_bad"),
          "L2 rejects 8_IN_32 on LE surface");
    CHECK(latte_strict_fault_count(&v_hw, LATTE_ERR_ENDIAN_SWAP) == 3u, "L2 HW counter == 3");
}

// =========================================================================
// Negative L3: LATTE_ERR_A2M_1X_AA (AlphaToMask on 1x AA CB)
// =========================================================================
static void test_L3_a2m_1x_aa(void) {
    printf("\n=== L3: LATTE_ERR_A2M_1X_AA ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    uint8_t *buf1x = (uint8_t *)aligned_buf(4096, 65536);
    uint8_t *buf2x = (uint8_t *)aligned_buf(4096, 65536);
    latte_strict_register_surface(&v, 1u, buf1x, 65536, 4096,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE1X,
                                  false, false, false, "cb_1x");
    latte_strict_register_surface(&v, 2u, buf2x, 65536, 4096,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE2X,
                                  false, false, false, "cb_2x");

    latte_strict_on_restore_ctx(&v);
    latte_strict_on_set_color_buffer(&v, 0u, 1u, "cb0_1x");
    latte_strict_on_set_alpha_to_mask(&v, true);

    bool ok = latte_strict_on_draw(&v, false, "draw_a2m_1x");
    CHECK(!ok, "L3 rejects AlphaToMask on AA_MODE1X CB");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_A2M_1X_AA, "L3 emits LATTE_ERR_A2M_1X_AA");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_A2M_1X_AA) == 1u, "L3 counter == 1");

    // Switch CB0 to 2x AA -> AlphaToMask allowed!
    latte_strict_on_set_color_buffer(&v, 0u, 2u, "cb0_2x");
    CHECK(latte_strict_on_draw(&v, false, "draw_a2m_2x"), "L3 allows AlphaToMask on AA_MODE2X CB");

    free(buf1x);
    free(buf2x);
}

// =========================================================================
// Negative L4: LATTE_ERR_CTX_CLOBBER (missing restore after clear/copy)
// =========================================================================
static void test_L4_ctx_clobber(void) {
    printf("\n=== L4: LATTE_ERR_CTX_CLOBBER ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    uint8_t *cb_buf = (uint8_t *)aligned_buf(4096, 65536);
    latte_strict_register_surface(&v, 1u, cb_buf, 65536, 4096,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE1X,
                                  false, false, false, "cb");

    // 1) Clear color clobbers context -> draw without restore faults
    latte_strict_on_clear_color(&v, 1u, "clear_cb");
    CHECK(!latte_strict_on_draw(&v, false, "draw_no_restore"), "L4 rejects draw immediately after clear");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_CTX_CLOBBER, "L4 emits LATTE_ERR_CTX_CLOBBER");

    // 2) Restore ctx WITHOUT rebinding RT -> rt_rebound still false -> faults
    latte_strict_on_restore_ctx(&v);
    CHECK(!latte_strict_on_draw(&v, false, "draw_no_rt_rebind"), "L4 rejects draw without RT rebind");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_CTX_CLOBBER) == 2u, "L4 counter == 2");

    // 3) Rebind RT, but unset half_z -> faults
    latte_strict_on_set_color_buffer(&v, 0u, 1u, "rebind_cb");
    latte_strict_on_set_half_z(&v, false);
    CHECK(!latte_strict_on_draw(&v, false, "draw_no_half_z"), "L4 rejects draw when half_z == false");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_CTX_CLOBBER) == 3u, "L4 counter == 3");

    // 4) Restore half_z -> clean draw passes
    latte_strict_on_set_half_z(&v, true);
    CHECK(latte_strict_on_draw(&v, false, "draw_restored"), "L4 passes once ctx+ubo+half_z+rt all restored");

    free(cb_buf);
}

// =========================================================================
// Negative L5: LATTE_ERR_ALIGN (UBO/VBO/IBO/Shader/Surface/Scanbuf)
// =========================================================================
static void test_L5_align(void) {
    printf("\n=== L5: LATTE_ERR_ALIGN ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    uint8_t *base = (uint8_t *)aligned_buf(4096, 131072);

    // UBO misaligned (+128), UBO size=0, UBO size=65537
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_UBO, base + 128, 256, 0, "ubo_misalign"), "L5 rejects UBO +128B");
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_UBO, base, 0, 0, "ubo_sz0"), "L5 rejects UBO size 0");
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_UBO, base, 65537, 0, "ubo_sz_over"), "L5 rejects UBO size 65537");
    CHECK(latte_strict_check_align(&v, LATTE_ALIGN_UBO, base, 65536, 0, "ubo_ok"), "L5 accepts 256B-aligned 64KiB UBO");

    // VBO misaligned (+32)
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_VBO, base + 32, 256, 0, "vbo_misalign"), "L5 rejects VBO +32B");
    CHECK(latte_strict_check_align(&v, LATTE_ALIGN_VBO, base + 64, 256, 0, "vbo_ok"), "L5 accepts 64B-aligned VBO");

    // IBO misaligned (+1 for elem_sz=2, bad size for elem_sz=4)
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_IBO, base + 1, 64, 2, "ibo_misalign"), "L5 rejects IBO +1 for U16");
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_IBO, base, 62, 4, "ibo_bad_sz"), "L5 rejects IBO size%4!=0");
    CHECK(latte_strict_check_align(&v, LATTE_ALIGN_IBO, base + 4, 64, 4, "ibo_ok"), "L5 accepts aligned U32 IBO");

    // Shader misaligned (+64)
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_SHADER, base + 64, 512, 0, "sh_misalign"), "L5 rejects Shader +64B");

    // Surface max(256, align): align=1024 -> +256 fails
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_SURFACE, base + 256, 4096, 1024, "surf_misalign"),
          "L5 rejects Surface +256B when surf_align=1024");
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_SURFACE, base + 128, 4096, 64, "surf_min256"),
          "L5 enforces min 256B even if surf_align=64");

    // Scanbuffer misaligned (+2048)
    CHECK(!latte_strict_check_align(&v, LATTE_ALIGN_SCANBUF, base + 2048, 65536, 0, "scan_misalign"),
          "L5 rejects Scanbuf +2048B");
    CHECK(latte_strict_check_align(&v, LATTE_ALIGN_SCANBUF, base, 65536, 0, "scan_ok"),
          "L5 accepts 4096B-aligned Scanbuf");

    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_ALIGN, "L5 last fault == LATTE_ERR_ALIGN");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_ALIGN) == 10u, "L5 counter == 10");

    free(base);
}

// =========================================================================
// Negative L6: LATTE_ERR_MEM_BOUNDS (OOB pointer & is_mem1 mismatch)
// =========================================================================
static void test_L6_mem_bounds(void) {
    printf("\n=== L6: LATTE_ERR_MEM_BOUNDS ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    uint8_t *mem1 = (uint8_t *)aligned_buf(4096, 65536);
    uint8_t *mem2 = (uint8_t *)aligned_buf(4096, 65536);
    uint8_t *oob  = (uint8_t *)aligned_buf(4096, 65536);

    latte_strict_register_mem_region(&v, LATTE_MEM_MEM1, mem1, 65536);
    latte_strict_register_mem_region(&v, LATTE_MEM_MEM2, mem2, 65536);

    // 1) Completely OOB pointer
    CHECK(!latte_strict_check_mem_bounds(&v, oob, 4096, false, true, "oob_ptr"),
          "L6 rejects OOB pointer");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_MEM_BOUNDS, "L6 emits LATTE_ERR_MEM_BOUNDS");

    // 2) Straddles end of MEM2
    CHECK(!latte_strict_check_mem_bounds(&v, mem2 + 65536 - 256, 512, false, true, "straddle"),
          "L6 rejects range straddling past MEM2 end");

    // 3) is_mem1 flag mismatch: MEM2 pointer claimed as MEM1
    CHECK(!latte_strict_check_mem_bounds(&v, mem2, 4096, true, true, "mem2_as_mem1"),
          "L6 rejects is_mem1=true for MEM2 pointer");

    // 4) is_mem1 flag mismatch: MEM1 pointer claimed as !MEM1
    CHECK(!latte_strict_check_mem_bounds(&v, mem1, 4096, false, true, "mem1_as_mem2"),
          "L6 rejects is_mem1=false for MEM1 pointer");

    // 5) Valid MEM1 & MEM2 checks pass
    CHECK(latte_strict_check_mem_bounds(&v, mem1, 4096, true, true, "mem1_ok"), "L6 accepts valid MEM1");
    CHECK(latte_strict_check_mem_bounds(&v, mem2, 4096, false, true, "mem2_ok"), "L6 accepts valid MEM2");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_MEM_BOUNDS) == 4u, "L6 counter == 4");

    free(mem1);
    free(mem2);
    free(oob);
}

// =========================================================================
// Negative L7: LATTE_ERR_SHADER_LIMITS (GPR>248, stack>256, r600_patched==0, bilinear R32F)
// =========================================================================
static void test_L7_shader_limits(void) {
    printf("\n=== L7: LATTE_ERR_SHADER_LIMITS ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    // 1) GPR > 248
    LatteShaderDesc bad_gpr = {
        .vs_gpr = 60u, .vs_stack = 32u,
        .ps_gpr = 189u, .ps_stack = 32u, // 60 + 189 = 249 > 248
        .r600_patched = 1u, .tag = "gpr_over"
    };
    CHECK(!latte_strict_on_bind_shader(&v, &bad_gpr), "L7 rejects vs_gpr+ps_gpr == 249 > 248");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_SHADER_LIMITS, "L7 emits LATTE_ERR_SHADER_LIMITS");

    // 2) Stack > 256
    LatteShaderDesc bad_stack = {
        .vs_gpr = 40u, .vs_stack = 100u,
        .ps_gpr = 160u, .ps_stack = 157u, // 100 + 157 = 257 > 256
        .r600_patched = 1u, .tag = "stack_over"
    };
    CHECK(!latte_strict_on_bind_shader(&v, &bad_stack), "L7 rejects vs_stack+ps_stack == 257 > 256");

    // 3) r600_patched == 0
    LatteShaderDesc unpatched = {
        .vs_gpr = 40u, .vs_stack = 32u,
        .ps_gpr = 160u, .ps_stack = 64u,
        .r600_patched = 0u, .tag = "unpatched_r600"
    };
    CHECK(!latte_strict_on_bind_shader(&v, &unpatched), "L7 rejects r600_patched == 0");

    // 4) FLOAT_R32* with bilinear filter
    CHECK(!latte_strict_check_tex_filter(&v, LATTE_FMT_FLOAT_R32,
                                         LATTE_XY_FILTER_LINEAR, LATTE_XY_FILTER_POINT,
                                         LATTE_MIP_FILTER_NONE, "r32f_lin_mag"),
          "L7 rejects LINEAR mag filter on FLOAT_R32");
    CHECK(!latte_strict_check_tex_filter(&v, LATTE_FMT_FLOAT_R32_G32,
                                         LATTE_XY_FILTER_POINT, LATTE_XY_FILTER_LINEAR,
                                         LATTE_MIP_FILTER_NONE, "rg32f_lin_min"),
          "L7 rejects LINEAR min filter on FLOAT_R32_G32");
    CHECK(!latte_strict_check_tex_filter(&v, LATTE_FMT_FLOAT_R32_G32_B32_A32,
                                         LATTE_XY_FILTER_POINT, LATTE_XY_FILTER_POINT,
                                         LATTE_MIP_FILTER_LINEAR, "rgba32f_lin_mip"),
          "L7 rejects LINEAR mip filter on FLOAT_R32_G32_B32_A32");

    // Positive: POINT on FLOAT_R32 passes
    CHECK(latte_strict_check_tex_filter(&v, LATTE_FMT_FLOAT_R32,
                                        LATTE_XY_FILTER_POINT, LATTE_XY_FILTER_POINT,
                                        LATTE_MIP_FILTER_NONE, "r32f_point_ok"),
          "L7 accepts POINT filter on FLOAT_R32");

    CHECK(latte_strict_fault_count(&v, LATTE_ERR_SHADER_LIMITS) == 6u, "L7 counter == 6");
}

// =========================================================================
// Negative L8: LATTE_ERR_PASS_ORDER (mid-pass copy/expand & unexpanded HiZ read)
// =========================================================================
static void test_L8_pass_order(void) {
    printf("\n=== L8: LATTE_ERR_PASS_ORDER ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    uint8_t *cb_a = (uint8_t *)aligned_buf(4096, 65536);
    uint8_t *cb_b = (uint8_t *)aligned_buf(4096, 65536);
    uint8_t *db_h = (uint8_t *)aligned_buf(4096, 65536);

    latte_strict_register_surface(&v, 1u, cb_a, 65536, 4096,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE1X,
                                  false, false, false, "cb_a");
    latte_strict_register_surface(&v, 2u, cb_b, 65536, 4096,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE1X,
                                  false, false, false, "cb_b");
    latte_strict_register_surface(&v, 3u, db_h, 65536, 4096,
                                  LATTE_FMT_FLOAT_R32, LATTE_AA_MODE1X,
                                  false, true, true, "db_hiz");

    // Make cb_a readable, clear HiZ depth (sets db_needs_expand = true)
    latte_strict_on_clear_color(&v, 1u, "clear_a");
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_COLOR_BUFFER | LATTE_INVAL_TEXTURE, cb_a, 65536);
    latte_strict_on_clear_depth(&v, 3u, "clear_hiz");

    // Start render pass
    latte_strict_on_begin_pass(&v);

    // 1) GX2CopySurface mid-pass -> L8 fault
    CHECK(!latte_strict_on_copy_surface(&v, 1u, 2u, "midpass_copy"),
          "L8 rejects GX2CopySurface while in_render_pass == true");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_PASS_ORDER, "L8 emits LATTE_ERR_PASS_ORDER");

    // 2) GX2ExpandDepthBuffer mid-pass -> L8 fault
    CHECK(!latte_strict_on_expand_depth(&v, 3u, "midpass_expand"),
          "L8 rejects GX2ExpandDepthBuffer while in_render_pass == true");

    // Re-dirty HiZ depth and end pass, invalidate DB|TEX WITHOUT expanding HiZ!
    latte_strict_on_end_pass(&v);
    latte_strict_on_clear_depth(&v, 3u, "clear_hiz_again");
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_DEPTH_BUFFER | LATTE_INVAL_TEXTURE, db_h, 65536);

    // 3) Binding unexpanded HiZ depth surface as a texture -> L8 fault
    LatteTexBindDesc t_hiz = {
        .surf_id = 3u, .stage = 1u, .unit = 0u,
        .regs2 = make_regs2(0x00000000u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00000000u,
        .gx2_fmt = LATTE_FMT_FLOAT_R32,
        .endian_kind = LATTE_SURF_ENDIAN_LE,
        .mag_filter = LATTE_XY_FILTER_POINT,
        .min_filter = LATTE_XY_FILTER_POINT,
        .mip_filter = LATTE_MIP_FILTER_NONE,
        .check_regs = true,
        .tag = "unexpanded_hiz_bind"
    };
    CHECK(!latte_strict_on_bind_tex(&v, &t_hiz), "L8 rejects binding unexpanded HiZ surface as texture");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_PASS_ORDER, "L8 unexpanded HiZ emits LATTE_ERR_PASS_ORDER");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_PASS_ORDER) == 3u, "L8 counter == 3");

    free(cb_a);
    free(cb_b);
    free(db_h);
}

// =========================================================================
// Negative L9: LATTE_ERR_LIFETIME_TAINT (uninit read, 1-frame premature free, RT feedback, UAF)
// =========================================================================
static void test_L9_lifetime_taint(void) {
    printf("\n=== L9: LATTE_ERR_LIFETIME_TAINT ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    uint8_t *rt_a = (uint8_t *)aligned_buf(4096, 65536);
    latte_strict_register_surface(&v, 1u, rt_a, 65536, 4096,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE1X,
                                  false, false, false, "rt_a");

    // 1) Reading uninitialized RT as texture -> L9 fault
    LatteTexBindDesc t_uninit = {
        .surf_id = 1u, .stage = 1u, .unit = 0u,
        .regs2 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00010203u,
        .gx2_fmt = LATTE_FMT_UNORM_R8_G8_B8_A8,
        .endian_kind = LATTE_SURF_ENDIAN_LE,
        .mag_filter = LATTE_XY_FILTER_LINEAR,
        .min_filter = LATTE_XY_FILTER_LINEAR,
        .mip_filter = LATTE_MIP_FILTER_NONE,
        .check_regs = true,
        .tag = "uninit_rt_read"
    };
    CHECK(!latte_strict_on_bind_tex(&v, &t_uninit), "L9 rejects reading SURF_UNINIT RT");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_LIFETIME_TAINT, "L9 emits LATTE_ERR_LIFETIME_TAINT");

    // 2) Clear + invalidate + bind as active CB AND sample simultaneously -> RT feedback hazard
    latte_strict_on_clear_color(&v, 1u, "clear_rt_a");
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_COLOR_BUFFER | LATTE_INVAL_TEXTURE, rt_a, 65536);
    latte_strict_on_restore_ctx(&v);
    latte_strict_on_set_color_buffer(&v, 0u, 1u, "bind_cb0_rt_a");
    t_uninit.tag = "rt_feedback";
    CHECK(!latte_strict_on_bind_tex(&v, &t_uninit), "L9 rejects RT feedback hazard (active CB bound as tex)");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_LIFETIME_TAINT, "L9 feedback emits LATTE_ERR_LIFETIME_TAINT");
    latte_strict_on_unbind_all_tex(&v);

    // Draw into rt_a during frame 1 (last_gpu_bind_ts == 1)
    CHECK(latte_strict_on_draw(&v, false, "draw_rt_a"), "draw into rt_a cleanly");
    latte_strict_on_end_pass(&v);
    latte_strict_on_clear_targets(&v);

    // 3) Advance ONLY 1 frame -> retired_ts (1) <= last_gpu_bind_ts (1) -> 1-frame premature free & reuse!
    latte_strict_on_frame_present(&v);
    CHECK(!latte_strict_on_free_surface(&v, 1u, "premature_free_1f"),
          "L9 rejects 1-frame premature free (retired_ts <= last_gpu_bind_ts)");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_LIFETIME_TAINT, "L9 premature free fault code matches");
    CHECK(!latte_strict_on_reuse_surface(&v, 1u, "premature_reuse_1f"),
          "L9 rejects 1-frame premature reuse");

    // 4) Advance 2nd frame -> retired_ts (2) > last_gpu_bind_ts (1) -> free succeeds, then UAF faults!
    latte_strict_on_frame_present(&v);
    CHECK(latte_strict_on_free_surface(&v, 1u, "safe_free_2f"), "L9 allows free after 2 frames");
    CHECK(!latte_strict_on_bind_tex(&v, &t_uninit), "L9 rejects use-after-free on SURF_FREED");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_LIFETIME_TAINT) == 5u, "L9 counter == 5");

    free(rt_a);
}

// =========================================================================
// Negative L10: LATTE_ERR_CACHE_COH (missing CPU invalidate, post-inval mutation, CB/DB->TEX seq)
// =========================================================================
static void test_L10_cache_coh(void) {
    printf("\n=== L10: LATTE_ERR_CACHE_COH ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_RECORD_ONLY);

    uint8_t *ubo = (uint8_t *)aligned_buf(256, 1024);
    uint8_t *cb  = (uint8_t *)aligned_buf(4096, 65536);
    uint8_t *db  = (uint8_t *)aligned_buf(4096, 65536);

    // 1) Bind UBO without any GX2Invalidate(CPU | UBO)
    memset(ubo, 0x10, 1024);
    CHECK(!latte_strict_on_bind_buffer(&v, LATTE_BUF_UBO, ubo, 1024, 0, "ubo_no_inval"),
          "L10 rejects UBO bind with no prior GX2Invalidate(CPU|UBO)");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_CACHE_COH, "L10 emits LATTE_ERR_CACHE_COH");

    // 2) Invalidate UBO properly -> bind passes
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU | LATTE_INVAL_UNIFORM_BLOCK, ubo, 1024);
    CHECK(latte_strict_on_bind_buffer(&v, LATTE_BUF_UBO, ubo, 1024, 0, "ubo_inval_ok"),
          "L10 accepts UBO after GX2Invalidate(CPU|UBO)");

    // 3) CPU mutates 1 byte inside UBO WITHOUT re-invalidating -> FNV-64 mismatch fires L10!
    ubo[512] ^= 0xFFu;
    CHECK(!latte_strict_on_bind_buffer(&v, LATTE_BUF_UBO, ubo, 1024, 0, "ubo_mutated_no_inval"),
          "L10 catches CPU UBO mutation without GX2Invalidate(CPU|UBO)");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_CACHE_COH, "L10 mutation fault code matches");

    // 4) Re-invalidate -> bind passes again
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_CPU | LATTE_INVAL_UNIFORM_BLOCK, ubo, 1024);
    CHECK(latte_strict_on_bind_buffer(&v, LATTE_BUF_UBO, ubo, 1024, 0, "ubo_reinval_ok"),
          "L10 accepts UBO after re-invalidation");

    // 5) CB->TEX transition without GX2Invalidate(CB | TEX) -> gpu_inval_seq != gpu_write_seq
    latte_strict_register_surface(&v, 1u, cb, 65536, 4096,
                                  LATTE_FMT_UNORM_R8_G8_B8_A8, LATTE_AA_MODE1X,
                                  false, false, false, "cb_coh");
    latte_strict_on_clear_color(&v, 1u, "clear_cb_coh");
    LatteTexBindDesc t_cb = {
        .surf_id = 1u, .stage = 1u, .unit = 0u,
        .regs2 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00010203u,
        .gx2_fmt = LATTE_FMT_UNORM_R8_G8_B8_A8,
        .endian_kind = LATTE_SURF_ENDIAN_LE,
        .mag_filter = LATTE_XY_FILTER_LINEAR,
        .min_filter = LATTE_XY_FILTER_LINEAR,
        .mip_filter = LATTE_MIP_FILTER_NONE,
        .check_regs = true,
        .tag = "cb_to_tex_no_inval"
    };
    CHECK(!latte_strict_on_bind_tex(&v, &t_cb), "L10 catches CB->TEX missing GX2Invalidate(CB|TEX)");
    CHECK(latte_strict_last_fault(&v)->code == LATTE_ERR_CACHE_COH, "L10 CB->TEX fault code matches");

    // Invalidate CB|TEX -> now passes
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_COLOR_BUFFER | LATTE_INVAL_TEXTURE, cb, 65536);
    CHECK(latte_strict_on_bind_tex(&v, &t_cb), "L10 accepts CB->TEX after GX2Invalidate(CB|TEX)");

    // 6) DB->TEX transition using WRONG domain (CB|TEX instead of DB|TEX) -> still catches L10!
    latte_strict_register_surface(&v, 2u, db, 65536, 4096,
                                  LATTE_FMT_FLOAT_R32, LATTE_AA_MODE1X,
                                  false, true, false, "db_coh");
    latte_strict_on_clear_depth(&v, 2u, "clear_db_coh");
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_COLOR_BUFFER | LATTE_INVAL_TEXTURE, db, 65536); // wrong domain!
    LatteTexBindDesc t_db = {
        .surf_id = 2u, .stage = 1u, .unit = 1u,
        .regs2 = make_regs2(0x00000000u, LATTE_ENDIAN_SWAP_NONE),
        .comp_map = 0x00000000u,
        .gx2_fmt = LATTE_FMT_FLOAT_R32,
        .endian_kind = LATTE_SURF_ENDIAN_LE,
        .mag_filter = LATTE_XY_FILTER_POINT,
        .min_filter = LATTE_XY_FILTER_POINT,
        .mip_filter = LATTE_MIP_FILTER_NONE,
        .check_regs = true,
        .tag = "db_to_tex_wrong_dom"
    };
    CHECK(!latte_strict_on_bind_tex(&v, &t_db), "L10 rejects DB->TEX invalidated with CB|TEX instead of DB|TEX");
    latte_strict_on_gx2_invalidate(&v, LATTE_INVAL_DEPTH_BUFFER | LATTE_INVAL_TEXTURE, db, 65536);
    CHECK(latte_strict_on_bind_tex(&v, &t_db), "L10 accepts DB->TEX after GX2Invalidate(DB|TEX)");
    CHECK(latte_strict_fault_count(&v, LATTE_ERR_CACHE_COH) == 4u, "L10 counter == 4");

    free(ubo);
    free(cb);
    free(db);
}

// =========================================================================
// Mode test: strict_abort hook verification
// =========================================================================
static void test_strict_abort_mode(void) {
    printf("\n=== Strict-Abort Mode ===\n");
    LatteStrictValidator v;
    latte_strict_init(&v, true, LATTE_MODE_STRICT_ABORT);
    latte_strict_set_abort_hook(&v, test_abort_hook, NULL);

    g_abort_hook_calls = 0;
    g_abort_hook_last_code = LATTE_ERR_NONE;
    uint32_t bad_regs2 = make_regs2(0x00010203u, LATTE_ENDIAN_SWAP_NONE);
    latte_strict_check_compmap(&v, bad_regs2, 0x00000000u, "strict_abort_hook_test");
    CHECK(g_abort_hook_calls == 1, "strict_abort invokes abort hook on violation");
    CHECK(g_abort_hook_last_code == LATTE_ERR_COMPMAP_REGS, "abort hook receives exact fault code");
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--trigger-real-abort") == 0) {
        LatteStrictValidator v;
        latte_strict_init(&v, true, LATTE_MODE_STRICT_ABORT);
        latte_strict_check_compmap(&v, make_regs2(0x00010203u, 0u), 0x00000000u, "real_abort");
        return 0; // should never reach here
    }

    test_positive_clean_multipass_frame();
    test_L1_compmap();
    test_L2_endian_swap();
    test_L3_a2m_1x_aa();
    test_L4_ctx_clobber();
    test_L5_align();
    test_L6_mem_bounds();
    test_L7_shader_limits();
    test_L8_pass_order();
    test_L9_lifetime_taint();
    test_L10_cache_coh();
    test_strict_abort_mode();

    printf("\nSummary: %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
"""


def find_ppc_gcc() -> str | None:
    candidates = [
        shutil.which("powerpc-eabi-gcc"),
        os.path.join(os.environ.get("DEVKITPPC", ""), "bin", "powerpc-eabi-gcc")
        if os.environ.get("DEVKITPPC")
        else None,
        "/opt/devkitpro/devkitPPC/bin/powerpc-eabi-gcc",
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def run_cmd(cmd: list[str], desc: str) -> subprocess.CompletedProcess:
    print(f"[STEP] {desc}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        if proc.stdout:
            print(proc.stdout)
        if proc.stderr:
            print(proc.stderr, file=sys.stderr)
        raise RuntimeError(f"{desc} failed with exit code {proc.returncode}")
    return proc


def main() -> int:
    assert STRICT_H.is_file(), f"Missing {STRICT_H}"
    assert STRICT_C.is_file(), f"Missing {STRICT_C}"

    with tempfile.TemporaryDirectory(prefix="latte_strict_test_") as tmp:
        tmp_dir = Path(tmp)
        harness_c = tmp_dir / "harness.c"
        harness_bin = tmp_dir / "test_latte_strict"
        strict_obj = tmp_dir / "gx2_latte_strict.o"
        harness_c.write_text(C_HARNESS, encoding="utf-8")

        # 1. Compile gx2_latte_strict.c standalone with clang -std=c11 -O1 -Wall -Wextra -Werror
        run_cmd(
            [
                "clang",
                "-std=c11",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(GX2_DIR),
                "-c",
                str(STRICT_C),
                "-o",
                str(strict_obj),
            ],
            "Compile gx2_latte_strict.c with clang (-std=c11 -O1 -Wall -Wextra -Werror)",
        )
        print("  [PASS] clang standalone compilation (0 warnings)")

        # 2. Cross-compile syntax check with powerpc-eabi-gcc -std=c11 -Wall -Wextra -Werror -fsyntax-only
        ppc_gcc = find_ppc_gcc()
        if not ppc_gcc:
            raise RuntimeError("powerpc-eabi-gcc not found in PATH or /opt/devkitpro/devkitPPC/bin")
        run_cmd(
            [
                ppc_gcc,
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsyntax-only",
                "-I",
                str(GX2_DIR),
                str(STRICT_C),
            ],
            "Syntax-check gx2_latte_strict.c with powerpc-eabi-gcc (-std=c11 -Wall -Wextra -Werror -fsyntax-only)",
        )
        print("  [PASS] powerpc-eabi-gcc syntax check (0 warnings, zero WUT headers)")

        # 3. Link and execute the C11 test harness
        run_cmd(
            [
                "clang",
                "-std=c11",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(GX2_DIR),
                str(harness_c),
                str(strict_obj),
                "-o",
                str(harness_bin),
            ],
            "Build C11 L1-L10 test harness",
        )

        res = subprocess.run([str(harness_bin)], capture_output=True, text=True)
        print(res.stdout, end="")
        if res.stderr:
            print(res.stderr, file=sys.stderr, end="")
        if res.returncode != 0:
            raise RuntimeError(f"C11 test harness failed (exit {res.returncode})")

        # 4. Verify real SIGABRT termination in LATTE_MODE_STRICT_ABORT without abort_hook
        abort_res = subprocess.run(
            [str(harness_bin), "--trigger-real-abort"],
            capture_output=True,
            text=True,
        )
        if abort_res.returncode != -signal.SIGABRT:
            raise RuntimeError(
                f"Expected SIGABRT ({-signal.SIGABRT}), got {abort_res.returncode}; "
                f"stderr={abort_res.stderr!r}"
            )
        if "LATTE_ERR_COMPMAP_REGS" not in abort_res.stderr:
            raise RuntimeError(f"Expected diagnostic in stderr, got: {abort_res.stderr!r}")
        print("  [PASS] LATTE_MODE_STRICT_ABORT terminates with SIGABRT + diagnostic message")

    print("\nALL STAGE 3 ACNH_LATTE_STRICT TESTS PASSED (100%)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
