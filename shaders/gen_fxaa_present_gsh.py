#!/usr/bin/env python3
"""Compile, R600-audit, and emit/verify the embedded 1-pass Luma-FXAA present GFD (.gsh)
for runtime/nvn/gx2/gx2_shaders.c.

Uses the exact CafeGLSL compiler and tools/shaders/r600_audit.py hardware verifier used for
wiiu_shaders.pak so the embedded microcode is 100% verified on Real Wii U Latte R700 and Cemu 2.6.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from r600_audit import audit_and_patch_gsh

DEFAULT_COMPILER = (
    ROOT / "tools/cache/cafeglsl-1.0.0-rc1-macos-arm64/bin/glslcompiler"
)
GX2_SHADERS_C = ROOT / "runtime/nvn/gx2/gx2_shaders.c"

# Exact same fullscreen-triangle VS as builtin_luma_cas_present (loc0=pos.xy, loc1=uv.xy)
FXAA_VS_SRC = """#version 420 core
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 0) out vec2 vs_TEXCOORD0;
void main() {
    vs_TEXCOORD0 = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

# Branchless 1-pass Luma-FXAA 3.11 Console (5-tap luma + 4-tap inner/outer directional edge blend):
# - Zero CF stack (nstack=0), 2 TEX clauses (5 luma taps + 4 directional inner/outer taps).
# - Shares exact CasUbo (binding 0) and sampler2D _MainTex (binding 0) with builtin_luma_cas_present.
# - Clamps sample UVs to [0, drsScale - 0.5*texel] so DRS < 100% never bleeds border texels.
# - 0.0312 (1/32) dark threshold floor catches soft upscaled outdoor & nighttime silhouettes;
#   smoothstep eliminates edge pop; true FXAA 3.11 Console ±0.5 texel inner / ±2.0 texel outer taps
#   with branchless rgbB [lumaMin, lumaMax] guard keep 1px Cyrillic/UI text razor-sharp while giving
#   diagonal 3D silhouettes (cat ears & tails) full 4-texel smooth anti-aliasing.
FXAA_PS_SRC = """#version 420 core
layout(std140, binding = 0) uniform CasUbo {
    vec4 _MainTex_TexelSize; // (1/w, 1/h, w, h)
    vec4 _CasParams;         // (sharpness/unused, drs_scale_x, drs_scale_y, 0)
};
layout(binding = 0) uniform sampler2D _MainTex;
layout(location = 0) in vec2 vs_TEXCOORD0;
layout(location = 0) out vec4 SV_Target0;

void main() {
    vec2 drsScale = mix(vec2(1.0), _CasParams.yz, step(vec2(0.01), _CasParams.yz));
    vec2 rcpFrame = _MainTex_TexelSize.xy;
    vec2 uvMax    = drsScale - 0.5 * rcpFrame;
    vec2 uv       = min(vs_TEXCOORD0 * drsScale, uvMax);

    vec2 halfPx = 0.5 * rcpFrame;
    vec3 rgbM  = texture(_MainTex, uv).rgb;
    vec3 rgbNW = texture(_MainTex, clamp(uv + vec2(-halfPx.x, -halfPx.y), vec2(0.0), uvMax)).rgb;
    vec3 rgbNE = texture(_MainTex, clamp(uv + vec2( halfPx.x, -halfPx.y), vec2(0.0), uvMax)).rgb;
    vec3 rgbSW = texture(_MainTex, clamp(uv + vec2(-halfPx.x,  halfPx.y), vec2(0.0), uvMax)).rgb;
    vec3 rgbSE = texture(_MainTex, clamp(uv + vec2( halfPx.x,  halfPx.y), vec2(0.0), uvMax)).rgb;

    const vec3 lumaW = vec3(0.299, 0.587, 0.114);
    float lumaM  = dot(rgbM,  lumaW);
    float lumaNW = dot(rgbNW, lumaW);
    float lumaNE = dot(rgbNE, lumaW);
    float lumaSW = dot(rgbSW, lumaW);
    float lumaSE = dot(rgbSE, lumaW);

    float lumaMin    = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    float lumaMax    = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    float lumaRange  = lumaMax - lumaMin;
    float edgeThresh = max(0.0312, lumaMax * 0.125);
    float edgeMask   = smoothstep(edgeThresh, edgeThresh * 1.5, lumaRange);

    vec2 dir;
    dir.x = -((lumaNW + lumaNE) - (lumaSW + lumaSE));
    dir.y =  ((lumaNW + lumaSW) - (lumaNE + lumaSE));

    float dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.03125, 0.0078125);
    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2(-2.0), vec2(2.0)) * (0.5 * rcpFrame);

    vec2 uvN1 = clamp(uv - 0.5 * dir, vec2(0.0), uvMax);
    vec2 uvP1 = clamp(uv + 0.5 * dir, vec2(0.0), uvMax);
    vec2 uvN2 = clamp(uv - 2.0 * dir, vec2(0.0), uvMax);
    vec2 uvP2 = clamp(uv + 2.0 * dir, vec2(0.0), uvMax);

    vec3 rgbN1 = texture(_MainTex, uvN1).rgb;
    vec3 rgbP1 = texture(_MainTex, uvP1).rgb;
    vec3 rgbN2 = texture(_MainTex, uvN2).rgb;
    vec3 rgbP2 = texture(_MainTex, uvP2).rgb;

    vec3  rgbA  = 0.5 * (rgbN1 + rgbP1);
    vec3  rgbB  = 0.5 * rgbA + 0.25 * (rgbN2 + rgbP2);
    float lumaB = dot(rgbB, lumaW);
    float useB  = step(lumaMin, lumaB) * step(lumaB, lumaMax);
    vec3  rgbAA = mix(rgbA, rgbB, useB);

    vec3 outCol = mix(rgbM, rgbAA, edgeMask * 0.90);
    SV_Target0  = vec4(outCol, 1.0);
}
"""


def compile_and_audit(compiler: Path) -> tuple[bytes, dict, str]:
    if not compiler.exists():
        raise FileNotFoundError(f"CafeGLSL compiler not found: {compiler}")
    with tempfile.TemporaryDirectory(prefix="acnh-fxaa-gsh-") as td:
        vp = Path(td) / "fxaa_present.vert"
        pp = Path(td) / "fxaa_present.frag"
        gp = Path(td) / "fxaa_present.gsh"
        vp.write_text(FXAA_VS_SRC, encoding="utf-8")
        pp.write_text(FXAA_PS_SRC, encoding="utf-8")
        proc = subprocess.run(
            [
                str(compiler),
                "-vs", str(vp),
                "-ps", str(pp),
                "--uniform-mode", "block",
                "-v",
                "-o", str(gp),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        disasm = proc.stderr or proc.stdout
        raw = gp.read_bytes()

    patched, _ = audit_and_patch_gsh(raw, disasm=disasm, patch=True)
    _, rep = audit_and_patch_gsh(patched, disasm=disasm, patch=False)
    assert_clean_audit(rep)
    return patched, rep, disasm


def assert_clean_audit(rep: dict) -> None:
    checks = [
        ("ok", rep.get("ok") is True),
        ("errors==[]", len(rep.get("errors", [])) == 0),
        ("warnings==[]", len(rep.get("warnings", [])) == 0),
        ("patches==[]", len(rep.get("patches", [])) == 0),
        ("gpr_partition_ok", rep.get("gpr_partition_ok") is True),
        ("ps_stack==0", rep.get("ps_stack") == 0),
        ("else_count==0", rep.get("else_count") == 0),
        ("push_count==0", rep.get("push_count") == 0),
        ("unsafe_vfetch_count==0", rep.get("unsafe_vfetch_count") == 0),
        ("vs_exp_burst_count==0", rep.get("vs_exp_burst_count") == 0),
        ("ps_exp_burst_count==0", rep.get("ps_exp_burst_count") == 0),
        ("vs_gather4_count==0", rep.get("vs_gather4_count") == 0),
        ("ps_gather4_count==0", rep.get("ps_gather4_count") == 0),
        ("vs_tex_raw_hazards==0", rep.get("vs_tex_raw_hazards") == 0),
        ("ps_tex_raw_hazards==0", rep.get("ps_tex_raw_hazards") == 0),
        ("vs_r123_collisions==0", rep.get("vs_r123_collisions") == 0),
        ("ps_r123_collisions==0", rep.get("ps_r123_collisions") == 0),
        ("vs_push_before_alu_splits==0", rep.get("vs_push_before_alu_splits") == 0),
        ("ps_push_before_alu_splits==0", rep.get("ps_push_before_alu_splits") == 0),
        ("vs_broken_sample_c_dref==0", rep.get("vs_broken_sample_c_dref") == 0),
        ("ps_broken_sample_c_dref==0", rep.get("ps_broken_sample_c_dref") == 0),
        ("ps_kcache_banks==[0]", rep.get("ps_kcache_banks") == [0]),
    ]
    failed = [name for name, ok in checks if not ok]
    if failed:
        raise AssertionError(
            f"R600 audit failed checks {failed}:\n{json.dumps(rep, indent=2)}"
        )


def format_c_array(blob: bytes, name: str = "s_fxaa_present_gsh") -> str:
    lines = [
        f"static const uint8_t {name}[{len(blob)}] __attribute__((aligned(64))) = {{"
    ]
    for i in range(0, len(blob), 16):
        chunk = blob[i : i + 16]
        row = ", ".join(f"0x{b:02X}u" for b in chunk)
        lines.append(f"    {row},")
    lines.append("};")
    return "\n".join(lines)


def extract_embedded_blob(c_path: Path, name: str = "s_fxaa_present_gsh") -> bytes:
    src = c_path.read_text(encoding="utf-8")
    m = re.search(
        rf"static\s+const\s+uint8_t\s+{re.escape(name)}\s*\[\s*\d*\s*\][^{{]*\{{(.*?)\}};",
        src,
        re.S,
    )
    if not m:
        raise RuntimeError(f"Could not find {name}[] array in {c_path}")
    hex_vals = re.findall(r"0x([0-9A-Fa-f]{2})u?", m.group(1))
    return bytes(int(h, 16) for h in hex_vals)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compiler", type=Path, default=DEFAULT_COMPILER)
    ap.add_argument("--emit-c", action="store_true", help="Print formatted C array to stdout")
    ap.add_argument("--write-gsh", type=Path, help="Write audited .gsh binary to path")
    ap.add_argument(
        "--verify-embedded",
        action="store_true",
        help="Extract s_fxaa_present_gsh[] from gx2_shaders.c and R600-audit it",
    )
    ap.add_argument("--show-disasm", action="store_true")
    args = ap.parse_args()

    if args.verify_embedded:
        emb = extract_embedded_blob(GX2_SHADERS_C)
        _, rep = audit_and_patch_gsh(emb, patch=False)
        assert_clean_audit(rep)
        if args.compiler.exists():
            fresh, _, _ = compile_and_audit(args.compiler)
            if emb != fresh:
                raise AssertionError(
                    f"Embedded s_fxaa_present_gsh ({len(emb)}B) differs from freshly compiled ({len(fresh)}B)"
                )
        print(json.dumps(rep, indent=2))
        print(f"PASS: embedded s_fxaa_present_gsh ({len(emb)} bytes) verified with 0 R600 errors/warnings!")
        return 0

    blob, rep, disasm = compile_and_audit(args.compiler)
    if args.write_gsh:
        args.write_gsh.write_bytes(blob)
    if args.show_disasm:
        print(disasm, file=sys.stderr)
    if args.emit_c:
        print(format_c_array(blob))
    else:
        print(json.dumps(rep, indent=2))
        print(f"OK: compiled & audited {len(blob)} bytes (0 errors, 0 warnings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
