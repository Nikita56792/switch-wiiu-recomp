#!/usr/bin/env python3
"""Host contract & geometry verification for zero-copy NV12 movie upload on Wii U.

Verifies:
  1. Source contracts in runtime/nvn/gx2/gx2_textures.c (+ gx2_backend.h):
     - gx2_tex_upload_linear_zerocopy uses direct GX2CopySurface on LINEAR_ALIGNED
       caller memory without staging allocation, invalidates CPU->TEX cache, and
       returns the submitted GX2 GPU timestamp.
     - Strip GX2CopySurfaceEx fallback in gx2_tex_upload_linear_region is strictly
       guarded by g_gx2_is_real_wiiu (never runs on Cemu 2.6).
  2. Source contracts in runtime/core/runtime_bridge.c:
     - hle_nvn_upload_nv12 routes R8 (0x01) luma Y and RG8 (0x0D) chroma UV planes
       through gx2_tex_upload_linear_zerocopy and propagates out_gpu_ts / timestamp.
  3. Source contracts in runtime/hle/movie_wiiu.c:
     - Per-slot out_gpu_ts tracking on WiiuDecoder.
     - DCFlushRange on NV12 frame memory before GPU copy.
     - BT.709 black constant initialization (Y=0x10/16, UV=0x80/128).
     - gx2_drain_completed invoked before dec_free_out_host releases output buffers.
  4. Exact 1280x720 Y (R8) / 640x360 UV (RG8) Latte alignment, pitch, stride,
     UV-plane offset alignment, and BT.709 YUV->RGB conversion math.
"""
from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
GX2_TEX_C = ROOT / "runtime/nvn/gx2/gx2_textures.c"
GX2_HDR_H = ROOT / "runtime/nvn/gx2/gx2_backend.h"
BRIDGE_C = ROOT / "runtime/core/runtime_bridge.c"
MOVIE_C = ROOT / "runtime/hle/movie_wiiu.c"


def extract_function_body(src: str, signature_regex: str, label: str) -> str:
    m = re.search(signature_regex, src, re.M)
    assert m is not None, f"Missing expected function {label}"
    brace = src.find("{", m.end() - 1)
    assert brace != -1, f"Missing opening brace for {label}"
    depth = 0
    in_str = False
    esc = False
    i = brace
    n = len(src)
    while i < n:
        ch = src[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return src[m.start() : i + 1]
        i += 1
    raise AssertionError(f"Unclosed brace in {label}")


def check_gx2_textures_contracts() -> None:
    tex_src = GX2_TEX_C.read_text(encoding="utf-8", errors="replace")
    hdr_src = GX2_HDR_H.read_text(encoding="utf-8", errors="replace")

    assert re.search(r"\bgx2_tex_upload_linear_zerocopy\s*\(", hdr_src), (
        "gx2_backend.h must declare gx2_tex_upload_linear_zerocopy"
    )
    assert re.search(r"\bgx2_drain_completed\s*\(", hdr_src), (
        "gx2_backend.h must declare gx2_drain_completed"
    )

    zc_body = extract_function_body(
        tex_src,
        r"\buint64_t\s+gx2_tex_upload_linear_zerocopy\s*\(",
        "gx2_tex_upload_linear_zerocopy",
    )
    assert "GX2_TILE_MODE_LINEAR_ALIGNED" in zc_body, (
        "gx2_tex_upload_linear_zerocopy must construct a GX2_TILE_MODE_LINEAR_ALIGNED surface"
    )
    assert "GX2CopySurface(" in zc_body, (
        "gx2_tex_upload_linear_zerocopy must issue zero-copy GX2CopySurface()"
    )
    assert "tex_staging_alloc(" not in zc_body, (
        "gx2_tex_upload_linear_zerocopy must NEVER call tex_staging_alloc()"
    )
    assert (
        "GX2Invalidate(GX2_INVALIDATE_MODE_CPU_TEXTURE" in zc_body
        or "DCFlushRange(" in zc_body
    ), "gx2_tex_upload_linear_zerocopy must flush CPU->TEX cache before GX2CopySurface"
    assert "GX2GetLastSubmittedTimeStamp()" in zc_body, (
        "gx2_tex_upload_linear_zerocopy must return GX2GetLastSubmittedTimeStamp() for out_gpu_ts tracking"
    )

    # Verify strip GX2CopySurfaceEx fallback in gx2_tex_upload_linear_region is guarded by g_gx2_is_real_wiiu
    reg_body = extract_function_body(
        tex_src,
        r"\bvoid\s+gx2_tex_upload_linear_region\s*\(",
        "gx2_tex_upload_linear_region",
    )
    if "GX2CopySurfaceEx(" in reg_body:
        m_ex = re.search(r"GX2CopySurfaceEx\s*\(", reg_body)
        assert m_ex is not None
        # Confirm g_gx2_is_real_wiiu guards the strip path before GX2CopySurfaceEx
        preceding = reg_body[: m_ex.start()]
        assert re.search(r"if\s*\([^)]*g_gx2_is_real_wiiu", preceding), (
            "Strip GX2CopySurfaceEx in gx2_tex_upload_linear_region MUST be guarded by g_gx2_is_real_wiiu!"
        )


def check_runtime_bridge_contracts() -> None:
    bridge_src = BRIDGE_C.read_text(encoding="utf-8", errors="replace")
    assert "gx2_tex_upload_linear_zerocopy" in bridge_src, (
        "runtime_bridge.c must route NV12 R8/RG8 plane uploads via gx2_tex_upload_linear_zerocopy"
    )
    upload_body = extract_function_body(
        bridge_src,
        r"\bhle_nvn_upload_nv12(?:_ts)?\s*\(",
        "hle_nvn_upload_nv12(_ts)",
    )
    assert "0x01u" in upload_body or "0x01" in upload_body, (
        "hle_nvn_upload_nv12(_ts) must handle single-plane R8 (0x01) luma Y texture"
    )
    assert "0x0Du" in upload_body or "0x0du" in upload_body or "0x0D" in upload_body, (
        "hle_nvn_upload_nv12(_ts) must handle single-plane RG8 (0x0D) chroma UV texture"
    )
    assert (
        "out_gpu_ts" in bridge_src
        or "gpu_ts" in bridge_src
        or "out_submitted_ts" in bridge_src
        or re.search(r"uint64_t\s+hle_nvn_upload_nv12(?:_ts)?\s*\(", bridge_src)
        or re.search(r"uint64_t\s+\*\s*\w*ts\w*", upload_body)
    ), "runtime_bridge.c must propagate the zero-copy GX2 GPU timestamp"


def check_movie_wiiu_contracts() -> None:
    movie_src = MOVIE_C.read_text(encoding="utf-8", errors="replace")

    assert "out_gpu_ts" in movie_src, (
        "movie_wiiu.c must track per-slot out_gpu_ts for zero-copy NV12 output buffers"
    )
    assert "DCFlushRange(" in movie_src, (
        "movie_wiiu.c must call DCFlushRange() on decoded/NV12 frame memory before GPU read"
    )

    # BT.709 limited-range black initialization: Y = 0x10 (16), UV = 0x80 (128)
    black_body = extract_function_body(
        movie_src,
        r"\bmovie_fill_nv12_black\s*\(",
        "movie_fill_nv12_black",
    )
    assert re.search(r"memset\s*\([^,]+,\s*(?:0x10u?|16u?)\s*,", black_body), (
        "movie_fill_nv12_black must initialize Y plane to BT.709 black 0x10 (16)"
    )
    assert re.search(r"memset\s*\([^,]+,\s*(?:0x80u?|128u?)\s*,", black_body), (
        "movie_fill_nv12_black must initialize UV plane to BT.709 neutral chroma 0x80 (128)"
    )

    # gx2_drain_completed (via gx2_movie_drain_on_owner / dec_gpu_drain_before_teardown) must happen before freeing out_host buffers!
    drain_tok = "gx2_movie_drain_on_owner" if "gx2_movie_drain_on_owner" in movie_src else "gx2_drain_completed"
    assert drain_tok in movie_src, (
        "movie_wiiu.c must call gx2_drain_completed() / gx2_movie_drain_on_owner() before releasing zero-copy out_host buffers"
    )
    if drain_tok == "gx2_movie_drain_on_owner":
        dev_src = (ROOT / "runtime/nvn/gx2/gx2_device.c").read_text(encoding="utf-8", errors="replace")
        drain_body = extract_function_body(dev_src, r"\bvoid\s+gx2_movie_drain_on_owner\s*\(", "gx2_movie_drain_on_owner")
        cb_body = extract_function_body(dev_src, r"\bvoid\s+movie_drain_owner_cb\s*\(", "movie_drain_owner_cb")
        assert "gx2_drain_completed" in drain_body or ("movie_drain_owner_cb" in drain_body and "gx2_drain_completed" in cb_body), (
            "gx2_movie_drain_on_owner() must execute gx2_drain_completed()"
        )
    helper_tok = "dec_gpu_drain_before_teardown" if "dec_gpu_drain_before_teardown" in movie_src else drain_tok
    if helper_tok == "dec_gpu_drain_before_teardown":
        helper_body = extract_function_body(movie_src, r"\bvoid\s+dec_gpu_drain_before_teardown\s*\(", "dec_gpu_drain_before_teardown")
        assert drain_tok in helper_body, "dec_gpu_drain_before_teardown() must invoke gx2_movie_drain_on_owner()"
    free_body = extract_function_body(
        movie_src,
        r"\bdec_free_out_host\s*\(",
        "dec_free_out_host",
    )
    drain_inside_free = False
    if helper_tok in free_body:
        drain_pos = free_body.index(helper_tok)
        free_pos = min(
            (pos for tok in ("wiiu_mem1_free", "wiiu_mem2_rt_free", "wiiu_mem2_free", "free(d->out_host")
             if (pos := free_body.find(tok)) != -1),
            default=len(free_body),
        )
        assert drain_pos < free_pos, (
            f"{helper_tok}() inside dec_free_out_host() must execute BEFORE freeing out_host[]"
        )
        drain_inside_free = True

    if not drain_inside_free:
        close_body = extract_function_body(movie_src, r"\bdec_hw_close\s*\(", "dec_hw_close")
        assert helper_tok in close_body, (
            f"{helper_tok}() must appear inside dec_free_out_host() or before dec_free_out_host() in dec_hw_close()"
        )
        assert close_body.index(helper_tok) < close_body.index("dec_free_out_host"), (
            f"dec_hw_close() must call {helper_tok}() BEFORE dec_free_out_host()"
        )


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def bt709_nv12_to_rgb(y_val: int, u_val: int, v_val: int) -> tuple[int, int, int]:
    """Exact BT.709 fast integer path matching runtime_bridge.c."""
    y = max(0, y_val - 16)
    u = u_val - 128
    v = v_val - 128
    c298 = 298 * y + 128
    r = max(0, min(255, (c298 + 459 * v) >> 8))
    g = max(0, min(255, (c298 - 55 * u - 136 * v) >> 8))
    b = max(0, min(255, (c298 + 541 * u) >> 8))
    return (r, g, b)


def check_nv12_720p_geometry_math() -> None:
    """Verify exact 1280x720 Y (R8) & 640x360 UV (RG8) Latte LINEAR_ALIGNED math."""
    w, h = 1280, 720

    # Latte GX2_TILE_MODE_LINEAR_ALIGNED pitch alignment:
    # R8 (1 bpb): 256-byte row alignment -> 256 texels (and 64-texel tile multiple)
    # RG8 (2 bpb): 256-byte row alignment -> 128 texels (and 64-texel tile multiple)
    y_bpb = 1
    y_pitch_texels = align_up(w, 256 // y_bpb)
    y_pitch_bytes = y_pitch_texels * y_bpb
    y_size = y_pitch_bytes * h
    assert y_pitch_texels == 1280, f"Expected 1280 Y pitch texels, got {y_pitch_texels}"
    assert y_pitch_bytes == 1280 and (y_pitch_bytes % 256) == 0
    assert y_size == 921_600 == 900 * 1024
    assert (y_size % 256) == 0, "UV plane start offset (y_size) must be 256B-aligned for zero-copy GX2CopySurface"
    assert (y_size % 4096) == 0, "UV plane start offset (900 KiB) is also exact 4 KiB page-aligned"

    uv_w, uv_h, uv_bpb = (w + 1) >> 1, (h + 1) >> 1, 2
    assert (uv_w, uv_h) == (640, 360)
    uv_pitch_texels = align_up(uv_w, 256 // uv_bpb)
    uv_pitch_bytes = uv_pitch_texels * uv_bpb
    uv_size = uv_pitch_bytes * uv_h
    assert uv_pitch_texels == 640, f"Expected 640 UV pitch texels, got {uv_pitch_texels}"
    assert uv_pitch_bytes == 1280 == y_pitch_bytes, "Tightly packed NV12 UV row stride must equal Y row stride (1280 B)"
    assert (uv_pitch_bytes % 256) == 0
    assert uv_size == 460_800 == 450 * 1024
    assert (uv_size % 256) == 0

    total_nv12 = y_size + uv_size
    assert total_nv12 == 1_382_400 == 1350 * 1024
    aligned_4k = align_up(total_nv12, 4096)
    assert aligned_4k == 1_384_448 == 1352 * 1024

    # Verify misaligned non-256B-stride dimensions (e.g. 854x480) are detected as non-zero-copy-eligible
    bad_w = 854
    bad_lin_pitch = align_up(bad_w, 256)
    assert bad_lin_pitch * 1 != bad_w, "854-wide R8 tight stride must NOT match Latte 256B linear pitch"

    # Verify BT.709 black (Y=0x10, UV=0x80) and white (Y=0xEB, UV=0x80) conversion
    assert bt709_nv12_to_rgb(0x10, 0x80, 0x80) == (0, 0, 0), "BT.709 black must map to exact RGB(0,0,0)"
    assert bt709_nv12_to_rgb(0xEB, 0x80, 0x80) == (255, 255, 255), "BT.709 white must map to exact RGB(255,255,255)"
    # Verify legacy all-zero NV12 (Y=0, UV=0) would produce solid green (proving why 0x10/0x80 init matters!)
    r0, g0, b0 = bt709_nv12_to_rgb(0x00, 0x00, 0x00)
    assert g0 > 64 and r0 == 0 and b0 == 0


def main() -> int:
    check_nv12_720p_geometry_math()
    check_gx2_textures_contracts()
    check_runtime_bridge_contracts()
    check_movie_wiiu_contracts()
    print(
        "PASS test_movie_nv12_zerocopy: 1280x720 Y(900KiB,256B-al) + 640x360 UV(450KiB,256B-al), "
        "GX2CopySurface zero-copy, out_gpu_ts, DCFlushRange, BT.709 0x10/0x80, gx2_drain_completed, real-HW strip guard OK"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
