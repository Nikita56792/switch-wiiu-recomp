#!/usr/bin/env python3
"""Offline Maxwell -> GLSL 420 -> Wii U Latte GX2 (.gsh) compiler, R600 auditor, and wiiu_shaders.pak packer."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import time

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
_WORKER_CB1: dict[str, bytes] = {}


def _retry_win_io(fn, *args, retries: int = 8, base_delay: float = 0.05):
    for attempt in range(retries):
        try:
            return fn(*args)
        except OSError:
            if sys.platform != "win32" or attempt + 1 >= retries:
                raise
            time.sleep(base_delay * (attempt + 1))


def _safe_unlink(path: Path) -> None:
    try:
        if path.exists():
            _retry_win_io(path.unlink)
    except OSError:
        pass


def _init_worker(cb1_path_str: str) -> None:
    global _WORKER_CB1
    _WORKER_CB1 = load_wcb1(Path(cb1_path_str)) if cb1_path_str else {}

try:
    import lz4.block as _lz4_block
except ImportError:
    _lz4_block = None

try:
    import zstandard as _zstandard
except ImportError:
    _zstandard = None

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from extract_and_audit import ZsDicDecompressor, parse_variants
from r600_audit import audit_and_patch_gsh

REPO_ROOT = SCRIPT_DIR.parent
SWITCH_GAME_DIR = Path(os.environ.get("SWITCH_GAME_DIR", str(REPO_ROOT / "game")))
DEFAULT_COMPILER = Path(os.environ.get("CAFEGLSL_COMPILER", str(REPO_ROOT / "cache/cafeglsl/bin/glslcompiler")))
DEFAULT_VARIANTS = Path(os.environ.get("SHADER_VARIANTS_FILE", str(REPO_ROOT / "build/shaders/shader_variants.txt")))
DEFAULT_BUILD = REPO_ROOT / "build/shaders"
DEFAULT_ROMFS = Path(os.environ.get("SWITCH_ROMFS_DIR", str(SWITCH_GAME_DIR / "romfs")))

# Built-in utility shader definitions (compiled via CafeGLSL + R600 audited)
UTILITY_SHADERS = [
    {
        "pair_id": "builtin_luma_cas_present",
        "vs_hash": "4341535f56530001",
        "fs_hash": "4341535f46530001",
        "key_flags": 0,
        "vs_src": """#version 420 core
// Fullscreen triangle VS matching gx2_fetch_shader_get_fs_tri() (loc0=pos.xy, loc1=uv.xy)
layout(location = 0) in vec2 in_pos;
layout(location = 1) in vec2 in_uv;
layout(location = 0) out vec2 vs_TEXCOORD0;
void main() {
    vs_TEXCOORD0 = in_uv;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
""",
        "fs_src": """#version 420 core
// Single-pass Luma-only 5-tap AMD FidelityFX CAS Upscaling for Wii U Latte (TeraScale 2).
// Branchless, zero CF stack, min(mn, 1.0 - mx) halo fix, and optional DRS UV scaling.
layout(std140, binding = 0) uniform CasUbo {
    vec4 _MainTex_TexelSize; // (1/w, 1/h, w, h)
    vec4 _CasParams;         // (sharpness, drs_scale_x, drs_scale_y, 0)
};
layout(binding = 0) uniform sampler2D _MainTex;
layout(location = 0) in vec2 vs_TEXCOORD0;
layout(location = 0) out vec4 SV_Target0;

void main() {
    vec2 drsScale = mix(vec2(1.0), _CasParams.yz, step(vec2(0.01), _CasParams.yz));
    vec2 uv = vs_TEXCOORD0 * drsScale;
    vec2 dx = vec2(_MainTex_TexelSize.x, 0.0);
    vec2 dy = vec2(0.0, _MainTex_TexelSize.y);

    vec3 b = texture(_MainTex, uv - dy).rgb;
    vec3 d = texture(_MainTex, uv - dx).rgb;
    vec3 e = texture(_MainTex, uv).rgb;
    vec3 f = texture(_MainTex, uv + dx).rgb;
    vec3 h = texture(_MainTex, uv + dy).rgb;

    const vec3 lumaW = vec3(0.299, 0.587, 0.114);
    float lb = dot(b, lumaW);
    float ld = dot(d, lumaW);
    float le = dot(e, lumaW);
    float lf = dot(f, lumaW);
    float lh = dot(h, lumaW);

    float mn = min(min(min(ld, le), min(lf, lb)), lh);
    float mx = max(max(max(ld, le), max(lf, lb)), lh);

    float invMx = 1.0 / max(mx, 0.00001);
    float amp = sqrt(max(clamp(min(mn, 1.0 - mx) * invMx, 0.0, 1.0), 0.0));

    float sharp = clamp(_CasParams.x, 0.0, 1.0);
    float peak = -1.0 / mix(8.0, 5.0, sharp);
    float w = amp * peak;
    float rcpW = 1.0 / (1.0 + 4.0 * w);

    vec3 col = (e + (b + d + f + h) * w) * rcpW;
    SV_Target0 = vec4(clamp(col, vec3(0.0), vec3(1.0)), 1.0);
}
""",
        "vs_meta": {"in_attr_mask": 0x3, "cbuf_mask": 0, "ssbo_read": 0},
        "ps_meta": {"cbuf_mask": 0x1, "omap_target": 0xF, "textures": [{"slot": 0, "handle_offset": 0}]},
        "vs_refl": {
            "cbuf_map": [0xFF] * 18,
            "tex_map": [0xFF] * 16,
            "ubo_count": 0,
            "tex_count": 0,
            "aux_tex_count": 0,
            "rscale_bind": 0xFF,
            "gmem_bind": 0xFF,
        },
        "ps_refl": {
            "cbuf_map": [0] + [0xFF] * 17,
            "tex_map": [0] + [0xFF] * 15,
            "ubo_count": 1,
            "tex_count": 1,
            "aux_tex_count": 0,
            "rscale_bind": 0xFF,
            "gmem_bind": 0xFF,
        },
    },
    {
        "pair_id": "builtin_fallback_solid",
        "vs_hash": "46424b5f56530001",
        "fs_hash": "46424b5f46530001",
        "key_flags": 0,
        "vs_src": """#version 420 core
layout(location = 0) in vec4 in_pos;
void main() {
    gl_Position = vec4(-2.0, -2.0, 0.0, 1.0);
}
""",
        "fs_src": """#version 420 core
layout(location = 0) out vec4 SV_Target0;
void main() {
    SV_Target0 = vec4(0.0, 0.0, 0.0, 0.0);
}
""",
        "vs_meta": {"in_attr_mask": 0x0, "cbuf_mask": 0, "ssbo_read": 0},
        "ps_meta": {"cbuf_mask": 0, "omap_target": 0xF, "textures": []},
        "vs_refl": {
            "cbuf_map": [0xFF] * 18,
            "tex_map": [0xFF] * 16,
            "ubo_count": 0,
            "tex_count": 0,
            "aux_tex_count": 0,
            "rscale_bind": 0xFF,
            "gmem_bind": 0xFF,
        },
        "ps_refl": {
            "cbuf_map": [0xFF] * 18,
            "tex_map": [0xFF] * 16,
            "ubo_count": 0,
            "tex_count": 0,
            "aux_tex_count": 0,
            "rscale_bind": 0xFF,
            "gmem_bind": 0xFF,
        },
    },
    {
        "pair_id": "builtin_fallback_tex",
        "vs_hash": "46424b5f56530001",
        "fs_hash": "46424b5f46530002",
        "key_flags": 0,
        "vs_src": """#version 420 core
layout(location = 0) in vec4 in_pos;
layout(location = 1) in vec4 in_uv;
layout(location = 0) out vec2 vs_uv;
void main() {
    vs_uv = in_uv.xy;
    gl_Position = vec4(in_pos.xyz, 1.0);
}
""",
        "fs_src": """#version 420 core
layout(binding = 0) uniform sampler2D t0;
layout(location = 0) in vec2 vs_uv;
layout(location = 0) out vec4 SV_Target0;
void main() {
    SV_Target0 = texture(t0, vs_uv);
}
""",
        "vs_meta": {"in_attr_mask": 0x3, "cbuf_mask": 0, "ssbo_read": 0},
        "ps_meta": {"cbuf_mask": 0, "omap_target": 0xF, "textures": [{"slot": 0, "handle_offset": 0}]},
        "vs_refl": {
            "cbuf_map": [0xFF] * 18,
            "tex_map": [0xFF] * 16,
            "ubo_count": 0,
            "tex_count": 0,
            "aux_tex_count": 0,
            "rscale_bind": 0xFF,
            "gmem_bind": 0xFF,
        },
        "ps_refl": {
            "cbuf_map": [0xFF] * 18,
            "tex_map": [0] + [0xFF] * 15,
            "ubo_count": 0,
            "tex_count": 1,
            "aux_tex_count": 0,
            "rscale_bind": 0xFF,
            "gmem_bind": 0xFF,
        },
    },
]

SHADER_PAK_MAGIC = 0x5753504B  # 'WSPK'
SHADER_PAK_VERSION = 1
SHADER_PAK_ENTRY_SIZE = 160
SHADER_PAK_BIND_NONE = 0xFF
SHADER_PAK_BIND_TEX_FLAG = 0x80

FLAG_FLIP_Y = 1 << 0
FLAG_DEPTH_MINUS_ONE = 1 << 1
FLAG_FLIP_X = 1 << 2
FLAG_HAS_RSCALE = 1 << 3
FLAG_HAS_GMEM = 1 << 4
FLAG_USES_DISCARD = 1 << 5
FLAG_WRITES_DEPTH = 1 << 6
FLAG_R600_PATCHED = 1 << 7

LATTE_POLYFILLS = """
// Wii U Latte R600/R700 polyfills & TeraScale 2 NaN/Inf guards
uint _latte_clz(uint v) {
  uint n = 32u;
  uint y = v >> 16u; if (y != 0u) { n -= 16u; v = y; }
  y = v >> 8u; if (y != 0u) { n -= 8u; v = y; }
  y = v >> 4u; if (y != 0u) { n -= 4u; v = y; }
  y = v >> 2u; if (y != 0u) { n -= 2u; v = y; }
  y = v >> 1u; if (y != 0u) return n - 2u;
  return n - v;
}
uint _latte_popcount(uint v) {
  v = v - ((v >> 1u) & 0x55555555u);
  v = (v & 0x33333333u) + ((v >> 2u) & 0x33333333u);
  return (((v + (v >> 4u)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24u;
}
float _latte_log2(float x) { return log2(max(x, 1.17549435e-38)); }
float _latte_sqrt(float x) { return sqrt(max(x, 0.0)); }
float _latte_inversesqrt(float x) { return (x > 1e-12) ? inversesqrt(x) : 0.0; }
float _latte_rcp(float x) { return (abs(x) > 1e-12f) ? (1.0f / x) : 0.0f; }
float _latte_rcp_pos(float x) { return 1.0f / max(x, 1.17549435e-38); }
float _latte_sanitize_c0(float x) { return (x == x) ? clamp(x, -65000.0, 65000.0) : 0.0; }
float _latte_exp2(float x) { return exp2(clamp(x, -126.0, 126.0)); }
float _latte_ceil(float x) { return -floor(-x); }
int _latte_tex_levels(ivec3 s) { uint m = uint(max(s.x, max(s.y, 1))); return int(32u - _latte_clz(m)); }
uvec2 _u64(uint lo) { return uvec2(lo, 0u); }
uvec2 _u64_i(int lo) { return uvec2(uint(lo), lo < 0 ? 0xFFFFFFFFu : 0u); }
uvec2 _u64_add(uvec2 a, uvec2 b) { uint lo = a.x + b.x; uint c = (lo < a.x) ? 1u : 0u; return uvec2(lo, a.y + b.y + c); }
uvec2 _u64_sub(uvec2 a, uvec2 b) { uint lo = a.x - b.x; uint br = (a.x < b.x) ? 1u : 0u; return uvec2(lo, a.y - b.y - br); }
uint _u64_shr_u(uvec2 v, uint s) {
  if (s >= 64u) return 0u;
  if (s >= 32u) return v.y >> (s - 32u);
  if (s == 0u) return v.x;
  return (v.x >> s) | (v.y << (32u - s));
}
uint _u64_shr_s(uvec2 v, uint s) {
  if (s >= 64u) return uint(int(v.y) >> 31);
  if (s >= 32u) return uint(int(v.y) >> int(s - 32u));
  if (s == 0u) return v.x;
  return (v.x >> s) | (v.y << (32u - s));
}
uint _u64_shl_hi(uvec2 v, uint s) {
  if (s >= 64u) return 0u;
  if (s >= 32u) return v.x << (s - 32u);
  if (s == 0u) return v.y;
  return (v.y << s) | (v.x >> (32u - s));
}
"""


def lower_int64_line(line: str) -> str:
    """Lower translate.c's 4 exact uint64_t/int64_t codegen idioms into 32-bit uvec2 GLSL."""
    if (
        "uint64_t" not in line
        and "int64_t" not in line
        and "ul)" not in line
        and "ul;" not in line
        and "ga >> 2" not in line
    ):
        return line

    # Pattern 1: IADD/IADD3 carry sum:
    # { uint64_t sum = uint64_t(A) + uint64_t(B) [+ uint64_t(C)] [+ uint64_t(cc)]; [cc = uint(sum >> 32) & 1u;]
    m = re.match(r"^(\s*\{\s*)uint64_t\s+sum\s*=\s*(.+?);(.*)$", line)
    if m:
        prefix, expr, rest = m.groups()
        # Split top-level '+' terms of the form uint64_t(...)
        terms = []
        i = 0
        while i < len(expr):
            idx = expr.find("uint64_t(", i)
            if idx < 0:
                break
            depth = 1
            j = idx + len("uint64_t(")
            while j < len(expr) and depth > 0:
                if expr[j] == "(":
                    depth += 1
                elif expr[j] == ")":
                    depth -= 1
                j += 1
            inner = expr[idx + len("uint64_t(") : j - 1].strip()
            terms.append(f"_u64(uint({inner}))")
            i = j
        if terms:
            acc = terms[0]
            for t in terms[1:]:
                acc = f"_u64_add({acc}, {t})"
            rest = rest.replace("uint(sum >> 32)", "sum.y")
            return f"{prefix}uvec2 sum = {acc};{rest}"

    # Continuation of IADD/IADD3 using `sum`:
    if "uint(sum >> 32)" in line:
        line = line.replace("uint(sum >> 32)", "sum.y")
    if "uint(sum)" in line:
        line = line.replace("uint(sum)", "sum.x")

    # Pattern 2: SHF 64-bit funnel shift declaration:
    # { uint s = ...; uint64_t v = (uint64_t(HI) << 32) | uint64_t(LO);
    m = re.match(
        r"^(.*)uint64_t\s+v\s*=\s*\(uint64_t\(([^)]+)\)\s*<<\s*32\)\s*\|\s*uint64_t\(([^)]+)\);(.*)$",
        line,
    )
    if m:
        pre, hi, lo, post = m.groups()
        return f"{pre}uvec2 v = uvec2(uint({lo}), uint({hi}));{post}"

    # SHF uses of v:
    line = re.sub(
        r"s\s*>=\s*64u\s*\?\s*uint\(int\(v\s*>>\s*32\)\s*>>\s*31\)\s*:\s*uint\(int64_t\(v\)\s*>>\s*s\)",
        "_u64_shr_s(v, s)",
        line,
    )
    line = re.sub(
        r"s\s*>=\s*64u\s*\?\s*0u\s*:\s*uint\(v\s*>>\s*s\)",
        "_u64_shr_u(v, s)",
        line,
    )
    line = re.sub(
        r"s\s*>=\s*64u\s*\?\s*0u\s*:\s*uint\(\(v\s*<<\s*s\)\s*>>\s*32\)",
        "_u64_shl_hi(v, s)",
        line,
    )
    line = re.sub(
        r"uint\(\(v\s*<<\s*s\)\s*>>\s*32\)",
        "_u64_shl_hi(v, s)",
        line,
    )

    # Pattern 3: GMem 64-bit address computation:
    # { uint64_t ga = ((uint64_t(HI) << 32 | uint64_t(LO)) + uint64_t(OFF)) - 0x100000000ul; bool ok = ga < 0x80000000ul;
    m = re.match(
        r"^(\s*\{\s*)uint64_t\s+ga\s*=\s*(.+?)\s*-\s*0x([0-9a-fA-F]+)ul;\s*bool\s+ok\s*=\s*ga\s*<\s*0x([0-9a-fA-F]+)ul;(.*)$",
        line,
    )
    if m:
        pre, addr_expr, base_hex, size_hex, rest = m.groups()
        base_val = int(base_hex, 16)
        size_val = int(size_hex, 16)
        base_lo, base_hi = base_val & 0xFFFFFFFF, (base_val >> 32) & 0xFFFFFFFF
        size_lo, size_hi = size_val & 0xFFFFFFFF, (size_val >> 32) & 0xFFFFFFFF
        # Parse addr_expr forms:
        # 1) ((uint64_t(HI) << 32 | uint64_t(LO)) + uint64_t(OFF))
        m1 = re.match(
            r"^\(\(uint64_t\(([^)]+)\)\s*<<\s*32\s*\|\s*uint64_t\(([^)]+)\)\)\s*\+\s*uint64_t\(([^)]+)\)\)$",
            addr_expr.strip(),
        )
        # 2) (uint64_t(LO) + uint64_t(OFF))
        m2 = re.match(r"^\(uint64_t\(([^)]+)\)\s*\+\s*uint64_t\(([^)]+)\)\)$", addr_expr.strip())
        # 3) uint64_t(OFF)
        m3 = re.match(r"^uint64_t\(([^)]+)\)$", addr_expr.strip())
        if m1:
            hi, lo, off = m1.groups()
            a64 = f"_u64_add(uvec2(uint({lo}), uint({hi})), _u64_i({off}))"
        elif m2:
            lo, off = m2.groups()
            a64 = f"_u64_add(uvec2(uint({lo}), 0u), _u64_i({off}))"
        elif m3:
            off = m3.group(1)
            a64 = f"_u64_i({off})"
        else:
            a64 = "uvec2(0u, 0u)"
        ok_expr = f"(ga.y == 0u && ga.x < {size_lo}u)" if size_hi == 0 else f"(ga.y < {size_hi}u || (ga.y == {size_hi}u && ga.x < {size_lo}u))"
        return f"{pre}uvec2 ga = _u64_sub({a64}, uvec2({base_lo}u, {base_hi}u)); bool ok = {ok_expr};{rest}"

    # GMem uses of ga:
    line = line.replace("uint(ga >> 2)", "(ga.x >> 2u)")
    line = line.replace("uint(ga & 3ul)", "(ga.x & 3u)")
    line = line.replace("uint(ga & 2ul)", "(ga.x & 2u)")

    # Fallback: any remaining uint(sum)
    line = line.replace("uint(sum)", "sum.x")
    return line


def replace_bracket_reads(line: str, var_name: str, fn_name: str) -> str:
    """Replace `var_name[EXPR]` with `fn_name(uint(EXPR))` handling nested brackets."""
    needle = var_name + "["
    out = []
    i = 0
    n = len(line)
    while i < n:
        pos = line.find(needle, i)
        if pos < 0:
            out.append(line[i:])
            break
        # Ensure identifier boundary before var_name
        if pos > 0 and (line[pos - 1].isalnum() or line[pos - 1] == "_"):
            out.append(line[i : pos + len(needle)])
            i = pos + len(needle)
            continue
        out.append(line[i:pos])
        j = pos + len(needle)
        depth = 1
        while j < n and depth > 0:
            if line[j] == "[":
                depth += 1
            elif line[j] == "]":
                depth -= 1
            j += 1
        expr = line[pos + len(needle) : j - 1]
        out.append(f"{fn_name}(uint({expr}))")
        i = j
    return "".join(out)


def flatten_forward_dag_switch(src: str) -> str:
    """Flatten forward DAG / forward-SSY / single-case-self-loop `for (guard) { switch (pc) { ... } }`.

    Eliminates outer `for (guard < 100000)` + `switch (pc)` double-nested R600 LOOP_START_NO_AL /
    JUMP / ELSE / LOOP_BREAK control flow that causes Cemu LatteDecompiler stack overflows and
    Latte hardware CF-stack hangs on UI and 3D shaders.
    """
    m_hdr = re.search(
        r"for \(uint guard = 0u; guard < \d+u; guard\+\+\) \{\n\s*switch \(pc\) \{\n",
        src,
    )
    if not m_hdr:
        return src
    m_end = re.search(
        r"\n\s*default:\s*exit_now\s*=\s*true;\s*break;\n\s*\}\n\s*if \(exit_now\) break;\n\s*\}",
        src[m_hdr.end():],
    )
    if not m_end:
        return src

    sw_body = src[m_hdr.end() : m_hdr.end() + m_end.start()]

    case_matches = list(re.finditer(r"^\s*case\s+(\d+)u:\s*$", sw_body, re.M))
    if not case_matches:
        return src

    cases = []
    for idx, cm in enumerate(case_matches):
        cur_pc = int(cm.group(1))
        c_start = cm.end() + 1 if cm.end() < len(sw_body) and sw_body[cm.end()] == "\n" else cm.end()
        c_end = case_matches[idx + 1].start() if idx + 1 < len(case_matches) else len(sw_body)
        cases.append((cur_pc, sw_body[c_start:c_end].splitlines()))

    # Verify ascending case labels, forward SSY/PBK/PCNT pushes, forward BRX jump tables, and forward/self-loop pc targets
    uses_ssy = "ssy[" in sw_body
    uses_pbk = "pbk[" in sw_body
    uses_pcnt = "pcnt[" in sw_body
    self_loop_pcs = set()
    has_backward = False
    brx_re = re.compile(
        r"^\{ uint t = (\d+)u \+ r\d+ \+ 0x[0-9a-fA-F]+u; if \(\(\(t >> 3\) & 3u\) == 0u\) t \+= 8u; pc = t; continue; \}$"
    )
    for idx, (cur_pc, clines) in enumerate(cases):
        if idx > 0 and cur_pc <= cases[idx - 1][0]:
            return src
        ctext = "\n".join(clines)
        for sm in re.finditer(r"(?:ssy\[ssy_n\+\+\]|pbk\[pbk_n\+\+\]|pcnt\[pcnt_n\+\+\])\s*=\s*([^;]+);", ctext):
            mnum = re.fullmatch(r"(\d+)u", sm.group(1).strip())
            if not mnum:
                return src
            if int(mnum.group(1)) <= cur_pc:
                has_backward = True
        for ln in clines:
            st = ln.strip()
            mb = brx_re.fullmatch(st)
            if mb:
                if int(mb.group(1)) <= cur_pc:
                    has_backward = True
                continue
            for pm in re.finditer(r"\bpc\s*=\s*([^;]+);", st):
                rhs = pm.group(1).strip()
                if rhs in ("ssy[--ssy_n]", "pbk[--pbk_n]", "pcnt[--pcnt_n]"):
                    continue
                mnum = re.fullmatch(r"(\d+)u", rhs)
                if not mnum:
                    return src
                tgt = int(mnum.group(1))
                if tgt < cur_pc:
                    has_backward = True
                elif tgt == cur_pc:
                    self_loop_pcs.add(cur_pc)

    def _emit_case_body(cur_pc: int, next_pc: int | None, clines: list[str], is_self_loop: bool) -> list[str] | None:
        out = []
        if is_self_loop and not has_backward:
            # Runtime-opaque signed loop bound prevents CafeGLSL 128x unrolling (stack=33) and OP2 PRED_SETGT_UINT.
            out.append(f"  for (int _sl = 0; _sl < ((pc == 0xFFFFFFFEu) ? 0 : 128) && pc == {cur_pc}u; _sl++) {{")
            out.append("    bool _cont = false;")
        else:
            out.append(f"  if (pc == {cur_pc}u) {{")

        guarded = False
        guard_open = False
        dead = False
        use_sl = is_self_loop and not has_backward
        active_cond = f"pc == {cur_pc}u && !_cont" if use_sl else f"pc == {cur_pc}u"

        def _jump_stmt(rhs: str) -> str:
            if use_sl and rhs == f"{cur_pc}u":
                return "_cont = true;"
            if rhs == "ssy[--ssy_n]":
                return "pc = (ssy_n > 0u) ? ssy[--ssy_n] : 0xFFFFFFFFu;"
            if rhs == "pbk[--pbk_n]":
                return "pc = (pbk_n > 0u) ? pbk[--pbk_n] : 0xFFFFFFFFu;"
            if rhs == "pcnt[--pcnt_n]":
                return "pc = (pcnt_n > 0u) ? pcnt[--pcnt_n] : 0xFFFFFFFFu;"
            return f"pc = {rhs};"

        j = 0
        while j < len(clines):
            ln = clines[j]
            st = ln.strip()
            if not st:
                j += 1
                continue
            if dead:
                if (
                    st == "exit_now = true; break;"
                    or st in ("pc = ssy[--ssy_n]; continue;", "pc = pbk[--pbk_n]; continue;", "pc = pcnt[--pcnt_n]; continue;")
                    or re.fullmatch(r"pc = \d+u; continue;", st)
                ):
                    j += 1
                    continue
                return None

            m_if = re.fullmatch(r"if \((.+)\) \{", st)
            if m_if and j + 2 < len(clines) and clines[j + 2].strip() == "}":
                mid = clines[j + 1].strip()
                m_pc = re.fullmatch(r"pc = (\d+u|ssy\[--ssy_n\]|pbk\[--pbk_n\]|pcnt\[--pcnt_n\]); continue;", mid)
                is_exit = (mid == "exit_now = true; break;")
                if m_pc or is_exit:
                    if guard_open:
                        out.append("    }")
                        guard_open = False
                    cond = m_if.group(1)
                    act = _jump_stmt(m_pc.group(1)) if m_pc else "pc = 0xFFFFFFFFu;"
                    if guarded:
                        out.append(f"    if ({active_cond} && ({cond})) {{ {act} }}")
                    else:
                        out.append(f"    if ({cond}) {{ {act} }}")
                    guarded = True
                    j += 3
                    continue

            m_upc = re.fullmatch(r"pc = (\d+u|ssy\[--ssy_n\]|pbk\[--pbk_n\]|pcnt\[--pcnt_n\]); continue;", st)
            if m_upc:
                act = _jump_stmt(m_upc.group(1))
                if guard_open:
                    out.append(f"      {act}")
                    out.append("    }")
                    guard_open = False
                elif guarded:
                    out.append(f"    if ({active_cond}) {{ {act} }}")
                else:
                    out.append(f"    {act}")
                dead = True
                j += 1
                continue

            if brx_re.fullmatch(st):
                brx_stmt = st.replace(" pc = t; continue; }", " pc = t; }")
                if guard_open:
                    out.append(f"      {brx_stmt}")
                    out.append("    }")
                    guard_open = False
                elif guarded:
                    out.append(f"    if ({active_cond}) {brx_stmt}")
                else:
                    out.append(f"    {brx_stmt}")
                dead = True
                j += 1
                continue

            if st == "exit_now = true; break;":
                if guard_open:
                    out.append("      pc = 0xFFFFFFFFu;")
                    out.append("    }")
                    guard_open = False
                elif guarded:
                    out.append(f"    if ({active_cond}) {{ pc = 0xFFFFFFFFu; }}")
                else:
                    out.append("    pc = 0xFFFFFFFFu;")
                dead = True
                j += 1
                continue

            if re.search(r"\b(continue|break)\b", st):
                return None

            if guarded and not guard_open:
                out.append(f"    if ({active_cond}) {{")
                guard_open = True
            out.append("  " + ln if guard_open else ln)
            j += 1

        if guard_open:
            if not dead:
                ft = f"pc = {next_pc}u;" if next_pc is not None else "pc = 0xFFFFFFFFu;"
                out.append(f"      {ft}")
            out.append("    }")
        elif not dead:
            ft = f"pc = {next_pc}u;" if next_pc is not None else "pc = 0xFFFFFFFFu;"
            if guarded:
                out.append(f"    if ({active_cond}) {{ {ft} }}")
            else:
                out.append(f"    {ft}")
        out.append("  }")
        return out

    flat_lines = []
    if has_backward:
        # Still eliminate nested `switch (pc)` R600 LOOP_START_NO_AL by wrapping flat cases in one bounded loop!
        flat_lines.append("  for (uint guard = 0u; guard < 128u && pc != 0xFFFFFFFFu; guard++) {")
    for idx, (cur_pc, clines) in enumerate(cases):
        next_pc = cases[idx + 1][0] if idx + 1 < len(cases) else None
        emitted = _emit_case_body(cur_pc, next_pc, clines, cur_pc in self_loop_pcs)
        if emitted is None:
            return src
        flat_lines.extend(emitted)
    if has_backward:
        flat_lines.append("  }")

    prefix = src[: m_hdr.start()]
    suffix = src[m_hdr.end() + m_end.end() :]
    decls = [r"uint pc = \1;"]
    if uses_ssy:
        decls.append("uint ssy[8]; uint ssy_n = 0u;")
    if uses_pbk:
        decls.append("uint pbk[8]; uint pbk_n = 0u;")
    if uses_pcnt:
        decls.append("uint pcnt[8]; uint pcnt_n = 0u;")
    prefix = re.sub(
        r"uint pc = (\d+u); uint ssy\[16\]; uint ssy_n = 0u; uint pbk\[16\]; uint pbk_n = 0u; uint pcnt\[16\]; uint pcnt_n = 0u;\n\s*bool exit_now = false;",
        " ".join(decls),
        prefix,
    )
    return prefix + "\n".join(flat_lines) + suffix


def scalarize_cf_stacks(src: str) -> str:
    """Replace Maxwell CF stack arrays (`ssy`, `pbk`, `pcnt`) with branchless uvec4 shift registers.

    Eliminates R600 ALU `dst_rel == 1` (`MOVA_INT` + relative GPR writes) emitted for `ssy[ssy_n++]`,
    which triggers a Cemu 2.6 LatteDecompiler GLSL crash (`Ri[128]` vs `R1i`/`R2i`) whenever combined
    with `TEX_GET_TEXTURE_RESINFO` (op=4) or `TEX_SET_CUBEMAP_INDEX` (op=14), while also reducing
    GPR footprint by packing 4 stack entries per uvec4 register and dropping unused stack arrays.
    """
    if "ssy[" not in src and "pbk[" not in src and "pcnt[" not in src:
        return src

    out = src
    for name in ("ssy", "pbk", "pcnt"):
        decl_re = re.compile(rf"[ \t]*\buint\s+{name}\[(8|16)\];\s*uint\s+{name}_n\s*=\s*0u?;")
        m_decl = decl_re.search(out)
        if not m_decl:
            continue
        cap = int(m_decl.group(1))
        body_no_decl = out[: m_decl.start()] + out[m_decl.end() :]

        push_re = re.compile(
            rf"(?:if\s*\(\s*{name}_n\s*<\s*\d+u?\s*\)\s*)?\b{name}\[\s*{name}_n\+\+\s*\]\s*=\s*([^;]+);"
        )
        pop_guard_re = re.compile(
            rf"\bpc\s*=\s*\(\s*{name}_n\s*>\s*0u?\s*\)\s*\?\s*{name}\[\s*--{name}_n\s*\]\s*:\s*0x[fF]{{8}}u?;"
        )
        pop_raw_re = re.compile(rf"\bpc\s*=\s*{name}\[\s*--{name}_n\s*\];")
        peek_guard_re = re.compile(
            rf"\bpc\s*=\s*\(\s*{name}_n\s*>\s*0u?\s*\)\s*\?\s*{name}\[\s*{name}_n\s*-\s*1u?\s*\]\s*:\s*0x[fF]{{8}}u?;"
        )
        peek_raw_re = re.compile(rf"\bpc\s*=\s*{name}\[\s*{name}_n\s*-\s*1u?\s*\];")

        n_push = len(push_re.findall(body_no_decl))
        n_pop = len(pop_guard_re.findall(body_no_decl)) + len(pop_raw_re.findall(body_no_decl))
        n_peek = len(peek_guard_re.findall(body_no_decl)) + len(peek_raw_re.findall(body_no_decl))

        leftover_re = re.compile(rf"\b(?:{name}|{name}_n)\b")
        if n_push == 0 and n_pop == 0 and n_peek == 0:
            if not leftover_re.search(body_no_decl):
                out = body_no_decl
            continue

        depth = 16 if (cap == 16 and n_push > 8) else 8
        if depth == 8:
            decl_repl = (
                f" uvec4 _{name}0 = uvec4(0xFFFFFFFFu), _{name}1 = uvec4(0xFFFFFFFFu);"
            )

            def _push_repl(m: re.Match, _n: str = name) -> str:
                val = m.group(1).strip()
                return (
                    f"{{ _{_n}1 = uvec4(_{_n}0.w, _{_n}1.xyz); "
                    f"_{_n}0 = uvec4({val}, _{_n}0.xyz); }}"
                )

            pop_repl = (
                f"{{ pc = _{name}0.x; "
                f"_{name}0 = uvec4(_{name}0.yzw, _{name}1.x); "
                f"_{name}1 = uvec4(_{name}1.yzw, 0xFFFFFFFFu); }}"
            )
        else:
            decl_repl = (
                f" uvec4 _{name}0 = uvec4(0xFFFFFFFFu), _{name}1 = uvec4(0xFFFFFFFFu), "
                f"_{name}2 = uvec4(0xFFFFFFFFu), _{name}3 = uvec4(0xFFFFFFFFu);"
            )

            def _push_repl(m: re.Match, _n: str = name) -> str:
                val = m.group(1).strip()
                return (
                    f"{{ _{_n}3 = uvec4(_{_n}2.w, _{_n}3.xyz); "
                    f"_{_n}2 = uvec4(_{_n}1.w, _{_n}2.xyz); "
                    f"_{_n}1 = uvec4(_{_n}0.w, _{_n}1.xyz); "
                    f"_{_n}0 = uvec4({val}, _{_n}0.xyz); }}"
                )

            pop_repl = (
                f"{{ pc = _{name}0.x; "
                f"_{name}0 = uvec4(_{name}0.yzw, _{name}1.x); "
                f"_{name}1 = uvec4(_{name}1.yzw, _{name}2.x); "
                f"_{name}2 = uvec4(_{name}2.yzw, _{name}3.x); "
                f"_{name}3 = uvec4(_{name}3.yzw, 0xFFFFFFFFu); }}"
            )

        peek_repl = f"pc = _{name}0.x;"

        cand = push_re.sub(_push_repl, body_no_decl)
        cand = pop_guard_re.sub(pop_repl, cand)
        cand = pop_raw_re.sub(pop_repl, cand)
        cand = peek_guard_re.sub(peek_repl, cand)
        cand = peek_raw_re.sub(peek_repl, cand)

        if leftover_re.search(cand):
            # Unrecognized reference to stack or stack pointer — leave this stack untouched
            continue

        # Re-apply declaration replacement cleanly on original text so relative offsets stay exact
        out = decl_re.sub(decl_repl, out, count=1)
        out = push_re.sub(_push_repl, out)
        out = pop_guard_re.sub(pop_repl, out)
        out = pop_raw_re.sub(pop_repl, out)
        out = peek_guard_re.sub(peek_repl, out)
        out = peek_raw_re.sub(peek_repl, out)

    return out


# ---------------------------------------------------------------------------
# R600/Latte Shader Compiler Optimizations (Opt 1 - Opt 6)
# ---------------------------------------------------------------------------

WCB1_MAGIC = 0x57434231  # "WCB1"


def load_wcb1(cb1_path: Path) -> dict[str, bytes]:
    """Load big-endian WCB1 sidecar (wiiu_shader_cb1.bin) -> {hex16_hash: raw_le_bytes}."""
    if not cb1_path or not cb1_path.is_file():
        return {}
    raw = cb1_path.read_bytes()
    if len(raw) < 16:
        return {}
    magic, ver, count, data_bytes = struct.unpack_from(">IIII", raw, 0)
    if magic != WCB1_MAGIC or ver != 1:
        return {}
    data_off = 16 + count * 16
    if data_off + data_bytes > len(raw):
        return {}
    out: dict[str, bytes] = {}
    for idx in range(count):
        h_val, off, sz = struct.unpack_from(">QII", raw, 16 + idx * 16)
        if off + sz <= data_bytes:
            out[f"{h_val:016x}"] = raw[data_off + off : data_off + off + sz]
    return out


def _u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def _is_nonneg_lit(tok: str) -> bool:
    t = tok.strip()
    if t in ("0u", "0x0u", "0x00000000u"):
        return True
    m = re.fullmatch(r"0x([0-9a-fA-F]+)u", t)
    if m:
        u = int(m.group(1), 16)
        exp = (u >> 23) & 0xFF
        sign = (u >> 31) & 1
        return sign == 0 and exp < 0xFF
    return False


def _is_pos_lit(tok: str) -> bool:
    t = tok.strip()
    m = re.fullmatch(r"0x([0-9a-fA-F]+)u", t)
    if not m:
        return False
    u = int(m.group(1), 16)
    exp = (u >> 23) & 0xFF
    sign = (u >> 31) & 1
    return sign == 0 and 1 <= exp < 0xFF


def _parse_block_stmts(lines: list[str]) -> list[tuple[int, int, list[str]]]:
    """Group consecutive lines into balanced statements (keeping `{ ... }` blocks atomic)."""
    stmts: list[tuple[int, int, list[str]]] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        st = ln.strip()
        if not st:
            i += 1
            continue
        depth = ln.count("{") - ln.count("}")
        if depth > 0:
            j = i + 1
            while j < n and depth > 0:
                depth += lines[j].count("{") - lines[j].count("}")
                j += 1
            stmts.append((i, j, lines[i:j]))
            i = j
        else:
            stmts.append((i, i + 1, [ln]))
            i += 1
    return stmts


_REG_TOKEN_RE = re.compile(r"\b(?:r\d+|p\d+)\b")
_REG_DEF_RE = re.compile(r"^\s*(r\d+|p\d+)\s*=\s*(.+)$")


def _stmt_rw(stmt_lines: list[str]) -> tuple[set[str], set[str]]:
    """Return conservative (reads, writes) of rN/pN registers for a statement."""
    reads: set[str] = set()
    writes: set[str] = set()
    for ln in stmt_lines:
        st = ln.strip()
        if not st or st in ("{", "}"):
            continue
        m = _REG_DEF_RE.match(ln)
        if m:
            lhs, rhs = m.group(1), m.group(2)
            # In a multi-line `{ ... }` block, a reg read before being written counts as read
            for tok in _REG_TOKEN_RE.findall(rhs):
                if tok not in writes:
                    reads.add(tok)
            writes.add(lhs)
        else:
            for tok in _REG_TOKEN_RE.findall(st):
                if tok not in writes:
                    reads.add(tok)
    return reads, writes


def hoist_early_discard(src: str) -> tuple[str, bool]:
    """Opt 4: Safely hoist early alpha-test `discard;` in the entry basic block before unrelated
    texture fetches and tangent/normal ALU, preserving 100% exact semantics (zero WAR/WAW hazards).
    """
    if "discard;" not in src or "void main()" not in src:
        return src, False
    # Match entry `case 8u:` inside `switch (pc)` (runs BEFORE flatten_forward_dag_switch)
    m_case = re.search(r"(^\s*case\s+(\d+)u:\s*\n)", src, re.M)
    if not m_case:
        return src, False
    start = m_case.end()
    m_next = re.search(r"^\s*(?:case\s+\d+u:|default:)\s*$", src[start:], re.M)
    if not m_next:
        return src, False
    end = start + m_next.start()
    block_lines = src[start:end].splitlines()

    # Match exact tail early-discard pattern:
    #   if (!pK) {
    #     pc = TARGETu; continue;
    #   }
    #     [rN = 0u;]*
    #     discard;
    #     [rN = 0u;]*
    #     exit_now = true; break;
    stmts = _parse_block_stmts(block_lines)
    if len(stmts) < 12:
        return src, False

    if_idx = -1
    pred_reg = ""
    target_pc = ""
    for idx, (_s, _e, slines) in enumerate(stmts):
        if len(slines) == 3:
            m_if = re.fullmatch(r"if\s*\(!?(p\d+)\)\s*\{", slines[0].strip())
            m_pc = re.fullmatch(r"pc\s*=\s*(\d+u);\s*continue;", slines[1].strip())
            if m_if and m_pc and slines[2].strip() == "}" and "!" in slines[0]:
                # Verify remaining statements after idx are ONLY rN = 0u;, discard;, exit_now = true; break;
                tail = stmts[idx + 1 :]
                has_disc = False
                has_exit = False
                tail_ok = True
                for _ts, _te, tlines in tail:
                    if len(tlines) != 1:
                        tail_ok = False
                        break
                    tst = tlines[0].strip()
                    if tst == "discard;":
                        has_disc = True
                    elif tst == "exit_now = true; break;":
                        has_exit = True
                    elif re.fullmatch(r"r\d+\s*=\s*0u;", tst):
                        continue
                    else:
                        tail_ok = False
                        break
                if tail_ok and has_disc and has_exit:
                    if_idx = idx
                    pred_reg = m_if.group(1)
                    target_pc = m_pc.group(1)
                    break

    if if_idx < 4:
        return src, False

    body_stmts = stmts[:if_idx]
    # Verify body_stmts is strictly straight-line with no side effects or control flow
    stmt_r: list[set[str]] = []
    stmt_w: list[set[str]] = []
    for _s, _e, slines in body_stmts:
        joined = "\n".join(slines)
        if any(tok in joined for tok in ("if (", "pc =", "ssy[", "pbk[", "pcnt[", "discard", "exit_now", "gl_FragDepth", "c0[", "c1[", "cbr(", "GMR(")):
            return src, False
        rset, wset = _stmt_rw(slines)
        stmt_r.append(rset)
        stmt_w.append(wset)

    # Track last definition of every register up to each statement, and find def of pred_reg
    last_def_at: list[dict[str, int]] = []
    cur_def: dict[str, int] = {}
    for idx in range(len(body_stmts)):
        last_def_at.append(dict(cur_def))
        for w in stmt_w[idx]:
            cur_def[w] = idx

    if pred_reg not in cur_def:
        return src, False

    # Backward dataflow closure from pred_reg's defining statement
    slice_set: set[int] = set()
    work = [cur_def[pred_reg]]
    while work:
        si = work.pop()
        if si in slice_set:
            continue
        slice_set.add(si)
        defs_before = last_def_at[si]
        for reg in stmt_r[si]:
            if reg in defs_before:
                work.append(defs_before[reg])

    # Only hoist when slice has <= 1 texture fetch and we skip >= 1 non-slice texture fetch (or >= 15 ALU stmts)
    slice_tex = sum(1 for si in slice_set if "texture" in "\n".join(body_stmts[si][2]))
    other_stmts = [j for j in range(len(body_stmts)) if j not in slice_set]
    other_tex = sum(1 for j in other_stmts if "texture" in "\n".join(body_stmts[j][2]))
    if slice_tex > 1 or (other_tex == 0 and len(other_stmts) < 15):
        return src, False

    # Strict zero-hazard reordering verification:
    # Moving every `i in slice_set` before every `j not in slice_set` with `j < i` is exact iff
    # writes(j) & reads(i) == empty, reads(j) & writes(i) == empty, writes(j) & writes(i) == empty.
    for si in slice_set:
        for j in other_stmts:
            if j < si:
                if (stmt_w[j] & stmt_r[si]) or (stmt_r[j] & stmt_w[si]) or (stmt_w[j] & stmt_w[si]):
                    return src, False

    # Build hoisted entry block: slice -> early discard (+ exit if safe) -> non-slice -> pc = target_pc; continue;
    # Audit 7a: On real Latte R700, jumping out (`exit_now = true; break;`) BEFORE any implicit-LOD
    # `texture(` / `dFdx(` / `dFdy(` breaks 2x2 quad helper-lane derivatives! Keep `discard;` hoisted
    # for Early-Z kill mask, and defer `exit_now = true; break;` until after `other_stmts` when
    # `other_stmts` contains any implicit-LOD op (verifying `pred_reg` is unmodified in `other_stmts`).
    other_text = "\n".join("\n".join(body_stmts[j][2]) for j in other_stmts)
    has_implicit_lod = bool(re.search(r"\b(?:texture\(|dFdx\(|dFdy\()", other_text))
    if has_implicit_lod and any(pred_reg in stmt_w[j] for j in other_stmts):
        return src, False

    new_lines: list[str] = []
    for si in sorted(slice_set):
        new_lines.extend(body_stmts[si][2])
    new_lines.append(f"  if ({pred_reg}) {{")
    new_lines.append("    discard;")
    new_lines.append("  }")
    if not has_implicit_lod:
        new_lines.append(f"  if ({pred_reg}) {{")
        new_lines.append("    exit_now = true; break;")
        new_lines.append("  }")
    for j in other_stmts:
        new_lines.extend(body_stmts[j][2])
    if has_implicit_lod:
        new_lines.append(f"  if ({pred_reg}) {{")
        new_lines.append("    exit_now = true; break;")
        new_lines.append("  }")
    new_lines.append(f"    pc = {target_pc}; continue;")

    return src[:start] + "\n".join(new_lines) + "\n" + src[end:], True


def fold_cb1_in_body(body: str, cb1_bytes: bytes) -> tuple[str, int, bool]:
    """Opt 1: Fold all static `cb1[Q][C]` (and constant `cbr(cb1, CONST)`) reads into hex literals.

    Returns (new_body, fold_count, cb1_still_needed).
    """
    if not cb1_bytes:
        return body, 0, ("cb1[" in body or "cbr(cb1" in body)

    n_bytes = len(cb1_bytes)
    fold_count = 0

    def _repl_static(m: re.Match) -> str:
        nonlocal fold_count
        q = int(m.group(1))
        c = int(m.group(2))
        off = q * 16 + c * 4
        fold_count += 1
        if 0 <= off and off + 4 <= n_bytes:
            val = struct.unpack_from("<I", cb1_bytes, off)[0]
            return "0u" if val == 0 else f"0x{val:08x}u"
        return "0u"

    new_body = re.sub(r"\bcb1\[(\d+)\]\[(\d+)\]", _repl_static, body)

    def _repl_const_cbr(m: re.Match) -> str:
        nonlocal fold_count
        off = int(m.group(1), 0)
        fold_count += 1
        if 0 <= off and off + 4 <= n_bytes and (off & 3) == 0:
            val = struct.unpack_from("<I", cb1_bytes, off)[0]
            return "0u" if val == 0 else f"0x{val:08x}u"
        return "0u"

    new_body = re.sub(r"\bcbr\(cb1\s*,\s*(0x[0-9a-fA-F]+|\d+)u?\)", _repl_const_cbr, new_body)
    still_needed = bool(re.search(r"\bcb1\[|\bcbr\(cb1\s*,", new_body))
    return new_body, fold_count, still_needed


def optimize_9tap_shadow_pcf(
    body: str, shadow_samplers: set[str], pcf_mode: str = "diag4_er"
) -> tuple[str, bool]:
    """Opt 5: Rewrite uniform 9-tap 3x3 hardware-PCF shadow average (1/9 weight) into a symmetric
    4-tap diamond/rotated hardware-PCF average (0.25f weight), cutting shadow TMU fetches by 55.6%
    vs stock 9-tap (-20% vs 5-tap) and saving 1-5 PS GPRs to cross the R600 32-GPR 6-wave cliff.

    Modes:
      - "diag4_er" (default): 4 diagonal taps {(-1,-1),(+1,-1),(-1,+1),(+1,+1)} + provably-safe
        early 4-tap scalar accumulation (eliminating 3 long-lived shadow tap GPRs across PBR ALU).
      - "diag4": 4 diagonal taps without early accumulation.
      - "card4_er": 4 cardinal taps {(-1,0),(+1,0),(0,-1),(0,+1)} + early 4-tap accumulation.
      - "card4": 4 cardinal taps without early accumulation.

    Strictly verifies the complete basic block, 3x3 Cartesian UV grid, 9-tap -> 8-add reduction
    -> +-1/9 scale def-use graph, and post-consumption register deadness before rewriting; any
    shader deviating from this exact pattern is left untouched (or falls back to non-ER 4-tap).
    """
    if not shadow_samplers:
        return body, False

    lines = body.splitlines()
    for tname in sorted(shadow_samplers):
        # Find all `{ vec4 t = vec4(texture(tS, vec3(...))); \n rD = as_u(t[0]); \n }` blocks
        tap_re = re.compile(rf"^\s*\{{\s*vec4 t = vec4\(texture\({re.escape(tname)},\s*vec3\(")
        dst_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(t\[0\]\);$")
        taps: list[tuple[int, int, str]] = []  # (start_line, end_line_incl, dst_reg)
        i = 0
        while i + 2 < len(lines):
            if tap_re.match(lines[i]):
                md = dst_re.match(lines[i + 1])
                if md and lines[i + 2].strip() == "}":
                    taps.append((i, i + 2, md.group(1)))
                    i += 3
                    continue
            i += 1
        if len(taps) != 9:
            continue

        # Audit 7c(1): Verify all 9 taps reside in a single straight-line basic block:
        # exact same enclosing brace depth, never dropping below tap_depth between taps,
        # zero real control-flow keywords (else/for/while/switch/case/default/break/continue/return/discard/pc =),
        # and any `if` between taps is strictly a closed 3-line single-statement predicated ALU op.
        tap_starts = {s_l for s_l, _, _ in taps}
        tap_line_set: set[int] = set()
        for s_l, e_l, _ in taps:
            tap_line_set.update(range(s_l, e_l + 1))
        first_tap_start = taps[0][0]
        last_tap_end = taps[-1][1]
        cur_depth = 0
        tap_depths: list[int] = []
        min_between_depth = 10**9
        for li, ln in enumerate(lines):
            if li in tap_starts:
                tap_depths.append(cur_depth)
            if first_tap_start <= li <= last_tap_end and li not in tap_line_set:
                if cur_depth < min_between_depth:
                    min_between_depth = cur_depth
            cur_depth += ln.count("{") - ln.count("}")
        if len(set(tap_depths)) != 1 or min_between_depth < tap_depths[0]:
            continue
        bb_ok = True
        li_chk = first_tap_start
        while li_chk <= last_tap_end:
            if li_chk in tap_line_set:
                li_chk += 1
                continue
            st_chk = lines[li_chk].strip()
            if any(
                tok in st_chk
                for tok in ("else", "for ", "while ", "switch", "case ", "default:", "break", "continue", "return", "discard", "pc =")
            ):
                bb_ok = False
                break
            if st_chk.startswith("if ") or st_chk.startswith("if("):
                if not (
                    re.fullmatch(r"if\s*\(!?p\d+\)\s*\{", st_chk)
                    and li_chk + 2 <= last_tap_end
                    and lines[li_chk + 2].strip() == "}"
                    and "{" not in lines[li_chk + 1]
                    and "}" not in lines[li_chk + 1]
                ):
                    bb_ok = False
                    break
                li_chk += 3
                continue
            li_chk += 1
        if not bb_ok:
            continue

        # Audit 7c(2): Symbolically trace tap UV offset expressions (dx, dy) to prove all 9 taps
        # form an exact 3x3 Cartesian grid `{-1, 0, +1} x {-1, 0, +1}` around a single (u_base, v_base)
        # with shared (dx, dy), and drop ONLY the 4 provably diagonal corner taps (`|dx| > 0 && |dy| > 0`).
        uv_re = re.compile(r"vec2\(as_f\((r\d+)\),\s*as_f\((r\d+)\)\)")
        tap_uvs: list[tuple[int, str, str]] = []
        for s_l, _e_l, _dst in taps:
            m_uv = uv_re.search(lines[s_l])
            if not m_uv:
                tap_uvs = []
                break
            tap_uvs.append((s_l, m_uv.group(1), m_uv.group(2)))
        if len(tap_uvs) != 9:
            continue

        re_copy = re.compile(r"^\s*(r\d+)\s*=\s*(r\d+);$")
        re_copy_f = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(as_f\((r\d+)\)\);$")
        re_vload = re.compile(r"^\s*(r\d+)\s*=\s*as_u\((v\d+\[\d+\])\s*\*\s*gl_FragCoord\.w(?:\s*\*\s*as_f\((r\d+)\))?\);$")
        re_fma_pos = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(fma\(as_f\(([^)]+)\),\s*as_f\(([^)]+)\),\s*as_f\((r\d+)\)\)\);$")
        re_fma_neg = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(fma\(as_f\(([^)]+)\),\s*\(-as_f\(([^)]+)\)\),\s*as_f\((r\d+)\)\)\);$")
        re_mul = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(\(as_f\((r\d+)\)\s*\*\s*as_f\((r\d+)\)\)\);$")
        re_add_pos = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(\(as_f\((r\d+)\)\s*\+\s*as_f\(([^)]+)\)\)\);$")
        re_add_neg = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(\(as_f\((r\d+)\)\s*\+\s*\(-as_f\(([^)]+)\)\)\)\);$")
        re_rdef = re.compile(r"^\s*(r\d+)\s*=")

        sym: dict[str, tuple[str, int, str]] = {}
        tap_at = {s_l: idx for idx, (s_l, _, _) in enumerate(tap_uvs)}
        recorded_uv: dict[int, tuple[tuple[str, int, str] | None, tuple[str, int, str] | None]] = {}
        for li, ln in enumerate(lines):
            if li in tap_at:
                tidx = tap_at[li]
                _, ru, rv = tap_uvs[tidx]
                recorded_uv[tidx] = (sym.get(ru), sym.get(rv))
                if len(recorded_uv) == 9:
                    break
            st_s = ln.strip()
            if st_s.startswith(("case ", "default:", "for ", "while ", "switch", "else")):
                sym.clear()
                continue
            m = re_copy.match(ln) or re_copy_f.match(ln)
            if m:
                dst, src_r = m.groups()
                if src_r in sym:
                    sym[dst] = sym[src_r]
                else:
                    sym.pop(dst, None)
                continue
            m = re_vload.match(ln)
            if m:
                dst, vref, _rw = m.groups()
                sym[dst] = (vref, 0, "")
                continue
            m = re_fma_pos.match(ln)
            if m:
                dst, a, b, base = m.groups()
                bs = sym.get(base)
                if bs and bs[1] == 0:
                    delta = b if ("cb" in b or b.startswith("0x")) else a
                    sym[dst] = (bs[0], +1, delta)
                    continue
            m = re_fma_neg.match(ln)
            if m:
                dst, a, b, base = m.groups()
                bs = sym.get(base)
                if bs and bs[1] == 0:
                    sym[dst] = (bs[0], -1, b)
                    continue
            m = re_add_pos.match(ln)
            if m:
                dst, base, d = m.groups()
                bs = sym.get(base)
                if bs and bs[1] == 0:
                    sym[dst] = (bs[0], +1, d)
                    continue
            m = re_add_neg.match(ln)
            if m:
                dst, base, d = m.groups()
                bs = sym.get(base)
                if bs and bs[1] == 0:
                    sym[dst] = (bs[0], -1, d)
                    continue
            m = re_mul.match(ln)
            if m:
                dst, a, b = m.groups()
                sa, sb = sym.get(a), sym.get(b)
                if sa and not sb:
                    sym[dst] = sa
                    continue
                if sb and not sa:
                    sym[dst] = sb
                    continue
            m = re_rdef.match(ln)
            if m:
                sym.pop(m.group(1), None)

        if len(recorded_uv) != 9:
            continue
        u_bases, v_bases, u_deltas, v_deltas = set(), set(), set(), set()
        tap_coords: dict[int, tuple[int, int]] = {}
        grid_ok = True
        for tidx in range(9):
            su, sv = recorded_uv[tidx]
            if su is None or sv is None:
                grid_ok = False
                break
            u_bases.add(su[0])
            v_bases.add(sv[0])
            if su[1] != 0:
                u_deltas.add(su[2])
            if sv[1] != 0:
                v_deltas.add(sv[2])
            tap_coords[tidx] = (su[1], sv[1])
        if (
            not grid_ok
            or len(u_bases) != 1
            or len(v_bases) != 1
            or len(u_deltas) != 1
            or len(v_deltas) != 1
            or set(tap_coords.values()) != {(sx, sy) for sx in (-1, 0, 1) for sy in (-1, 0, 1)}
        ):
            continue
        use_cardinal = pcf_mode.startswith("card4")
        want_early_reduce = pcf_mode.endswith("_er")
        if use_cardinal:
            # Keep 4 cardinal diamond taps {(-1,0),(+1,0),(0,-1),(0,+1)}; drop center + 4 corners
            drop_indices = {
                tidx for tidx, (sx, sy) in tap_coords.items()
                if (sx == 0 and sy == 0) or (sx != 0 and sy != 0)
            }
        else:
            # Keep 4 diagonal rotated-diamond taps {(-1,-1),(+1,-1),(-1,+1),(+1,+1)}; drop center + 4 cardinals
            drop_indices = {tidx for tidx, (sx, sy) in tap_coords.items() if sx == 0 or sy == 0}
        if len(drop_indices) != 5:
            continue

        # Trace exact def-use graph from the 9 tap outputs through 8 float additions to +-1/9 scale
        # Only track live tree nodes in a map: reg -> node_id (and ensure no extra uses before overwrite!)
        add_re = re.compile(r"^(\s*)(r\d+)\s*=\s*as_u\(\(as_f\((r\d+)\)\s*\+\s*as_f\((r\d+)\)\)\);$")
        # Scale line: fma(as_f(rSum), as_f(0xbde38e39u), ...) or (as_f(rSum) * as_f(0xbde38e39u))
        scale_re = re.compile(r"\bas_f\((r\d+)\)\s*(?:,\s*|\*\s*)as_f\((0x(?:bde38e39|3de38e39)u)\)")

        tap_by_end = {end_l: (idx, dst) for idx, (_s, end_l, dst) in enumerate(taps)}
        live_nodes: dict[str, set[int]] = {}  # reg -> set of tap indices (0..8) summed into reg
        add_lines: list[tuple[int, str, str, str, str]] = []  # (li, indent, r_out, r_a, r_b)
        consumed_at: dict[str, int] = {}  # reg -> last line idx where consumed by an add
        aborted = False
        scale_line_idx = -1
        scale_old_const = ""

        # Track whether any tap dst reg is overwritten before being consumed in the reduction
        consumed_taps: set[int] = set()
        for li in range(first_tap_start, len(lines)):
            ln = lines[li]
            st = ln.strip()
            if li in tap_by_end:
                t_idx, dst = tap_by_end[li]
                if dst in live_nodes:
                    aborted = True
                    break
                live_nodes[dst] = {t_idx}
                continue
            # Skip lines inside a tap block itself
            if any(s <= li <= e for s, e, _ in taps):
                continue
            if not live_nodes:
                continue

            # Check if this is the final scale line consuming the full 9-tap sum
            ms = scale_re.search(ln)
            if ms and ms.group(1) in live_nodes and len(live_nodes[ms.group(1)]) == 9:
                r_sum = ms.group(1)
                scale_line_idx = li
                scale_old_const = ms.group(2)
                # Ensure no other live node remains unconsumed
                del live_nodes[r_sum]
                if live_nodes:
                    aborted = True
                break

            # Check if this is a float addition combining two live tree nodes
            ma = add_re.match(ln)
            if ma:
                _ind, r_out, r_a, r_b = ma.groups()
                if r_a in live_nodes and r_b in live_nodes:
                    merged = live_nodes[r_a] | live_nodes[r_b]
                    if len(merged) != len(live_nodes[r_a]) + len(live_nodes[r_b]):
                        aborted = True
                        break
                    del live_nodes[r_a]
                    if r_b in live_nodes:
                        del live_nodes[r_b]
                    if r_out in live_nodes:
                        aborted = True
                        break
                    live_nodes[r_out] = merged
                    consumed_taps |= merged
                    consumed_at[r_a] = li
                    consumed_at[r_b] = li
                    add_lines.append((li, _ind, r_out, r_a, r_b))
                    continue

            # Otherwise, verify NO live tree node register is read or overwritten!
            rset, wset = _stmt_rw([ln])
            if (rset & live_nodes.keys()) or (wset & live_nodes.keys()):
                aborted = True
                break

        if aborted or scale_line_idx < 0 or len(consumed_taps) != 9 or len(add_lines) != 8:
            continue

        # Provably-safe early 4-tap scalar accumulation check:
        # Only collapse tap dst writes & first 7 adds into a single `float _pcf4_acc` if:
        #   1) All 8 add_lines sit at exact tap_depth and depth never drops below tap_depth
        #      between the first kept tap and the final add (keeping `_pcf4_acc` strictly in scope).
        #   2) Every eliminated write (all 9 tap dsts & first 7 add outputs) is provably dead
        #      after its consumption in the reduction tree (never read before unconditional overwrite).
        can_early_reduce = False
        kept_taps = [(t_idx, s_l, e_l, dst) for t_idx, (s_l, e_l, dst) in enumerate(taps) if t_idx not in drop_indices]
        if want_early_reduce and len(kept_taps) == 4:
            tap_depth = tap_depths[0]
            first_kept_s = kept_taps[0][1]
            last_add_li, _last_ind, last_add_out, _, _ = add_lines[-1]
            add_li_set = {a[0] for a in add_lines}
            # Compute brace depth at every line
            depths = [0] * len(lines)
            d_run = 0
            for li_d, ln_d in enumerate(lines):
                depths[li_d] = d_run
                d_run += ln_d.count("{") - ln_d.count("}")
            scope_ok = all(depths[a[0]] == tap_depth for a in add_lines)
            if scope_ok:
                for li_s in range(first_kept_s, last_add_li + 1):
                    if li_s in tap_line_set:
                        continue
                    if depths[li_s] < tap_depth:
                        scope_ok = False
                        break
            if scope_ok:
                # Check every eliminated register is never read after its last tree consumption
                # before an unconditional overwrite at depth == tap_depth (or at last_add_li for last_add_out).
                elim_regs = {dst for _, _, dst in taps} | {a[2] for a in add_lines[:-1]}
                dead_ok = True
                for reg in elim_regs:
                    c_li = consumed_at.get(reg)
                    if c_li is None:
                        dead_ok = False
                        break
                    if reg == last_add_out and c_li == last_add_li:
                        continue  # last_add_li unconditionally writes last_add_out = as_u(_pcf4_acc)
                    for li_chk in range(c_li + 1, len(lines)):
                        if li_chk == last_add_li and reg == last_add_out:
                            break  # last_add_li unconditionally writes last_add_out
                        if li_chk in add_li_set:
                            continue
                        st_chk = lines[li_chk].strip()
                        if st_chk.startswith(("for ", "while ", "do ", "do{")):
                            dead_ok = False
                            break
                        rset, wset = _stmt_rw([lines[li_chk]])
                        if reg in rset:
                            dead_ok = False
                            break
                        if reg in wset and depths[li_chk] <= tap_depth and not st_chk.startswith("if"):
                            break  # unconditionally overwritten before any read
                    if not dead_ok:
                        break
                can_early_reduce = dead_ok

        # Rewrite: 4-tap symmetric diamond PCF with +-0.25f weights (0xbde38e39u -> 0xbe800000u,
        # 0x3de38e39u -> 0x3e800000u).
        tag = "4-tap cardinal PCF" if use_cardinal else "4-tap diagonal PCF"
        if can_early_reduce:
            for ki, (t_idx, s_l, e_l, _dst) in enumerate(kept_taps):
                indent = re.match(r"^(\s*)", lines[s_l]).group(1)
                if ki == 0:
                    lines[s_l] = f"{indent}float _pcf4_acc = 0.0f;\n" + lines[s_l]
                    lines[s_l + 1] = f"{indent}  _pcf4_acc = t[0];"
                else:
                    lines[s_l + 1] = f"{indent}  _pcf4_acc += t[0];"
            for t_idx, (s_l, e_l, _dst) in enumerate(taps):
                if t_idx in drop_indices:
                    indent = re.match(r"^(\s*)", lines[s_l]).group(1)
                    lines[s_l] = f"{indent}/* {tag} dropped */"
                    lines[s_l + 1] = ""
                    lines[e_l] = ""
            for li_a, ind_a, _r_out, _, _ in add_lines[:-1]:
                lines[li_a] = f"{ind_a}/* {tag} early-reduced */"
            last_li, last_ind, last_out, _, _ = add_lines[-1]
            lines[last_li] = f"{last_ind}{last_out} = as_u(_pcf4_acc);"
        else:
            for t_idx, (s_l, e_l, dst) in enumerate(taps):
                if t_idx in drop_indices:
                    indent = re.match(r"^(\s*)", lines[s_l]).group(1)
                    lines[s_l] = f"{indent}{dst} = 0u; /* {tag} */"
                    lines[s_l + 1] = ""
                    lines[e_l] = ""
        new_const = "0xbe800000u" if scale_old_const == "0xbde38e39u" else "0x3e800000u"
        lines[scale_line_idx] = lines[scale_line_idx].replace(scale_old_const, new_const, 1)
        return "\n".join(l for l in lines if l != ""), True

    return body, False


def optimize_20tap_bokeh_dof(body: str, shader_hash: str) -> tuple[str, bool]:
    """Opt 5b: Hash-targeted 20-tap -> 12-tap symmetric ring decimation for PS ff0ab6d7f49962d3.

    Original kernel has 16 inner-ring taps (4 cardinal 0/90/180/270 + 4 diagonal 45/135/225/315 +
    8 intermediate 22.5-deg offsets) + 4 outer-ring cardinal taps, all weighted by 0.05 (1/20).
    Strictly verifies the complete 20-tap -> 60-weight (RGB) def-use graph before dropping the 8
    intermediate inner-ring taps {8..15} and re-normalizing the 8 kept inner-ring taps {0..7} to
    0.10 (2/20) while preserving outer-ring taps {16..19} at 0.05 (1/20) -> exact 1.0 ring energy
    conservation (8*0.10 + 4*0.05 = 1.0), cutting TMU fetches 20 -> 12 (-40%) and ALU ~-42%.
    """
    if shader_hash != "ff0ab6d7f49962d3":
        return body, False

    lines = body.splitlines()
    tap_hdr_re = re.compile(r"^\s*\{\s*vec4 t = texture\(t0,")
    ch0_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(t\[0\]\);$")
    ch1_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(t\[1\]\);$")
    ch2_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(t\[2\]\);$")

    taps: list[tuple[int, int, tuple[str, str, str]]] = []
    i = 0
    while i + 4 < len(lines):
        if tap_hdr_re.match(lines[i]):
            m0 = ch0_re.match(lines[i + 1])
            m1 = ch1_re.match(lines[i + 2])
            m2 = ch2_re.match(lines[i + 3])
            if m0 and m1 and m2 and lines[i + 4].strip() == "}":
                taps.append((i, i + 4, (m0.group(1), m1.group(1), m2.group(1))))
                i += 5
                continue
        i += 1
    if len(taps) != 20:
        return body, False

    mul_re = re.compile(r"^(\s*)(r\d+)\s*=\s*as_u\(\(as_f\((r\d+)\)\s*\*\s*as_f\(0x3d4ccccdu\)\)\);$")
    fma_re = re.compile(
        r"^(\s*)(r\d+)\s*=\s*as_u\(fma\(as_f\((r\d+)\),\s*as_f\(0x3d4ccccdu\),\s*as_f\((r\d+)\)\)\);$"
    )

    tap_by_start = {s: (idx, e, regs) for idx, (s, e, regs) in enumerate(taps)}
    live: dict[str, tuple[int, int]] = {}
    wgt_ops: list[tuple[int, str, int, str, str, str, str | None]] = []  # (li, op, tidx, ind, dst, src, acc)
    skip_until = -1

    for li, ln in enumerate(lines):
        if li <= skip_until:
            continue
        if li in tap_by_start:
            tidx, e, regs = tap_by_start[li]
            for ch, r in enumerate(regs):
                if r in live:
                    return body, False
                live[r] = (tidx, ch)
            skip_until = e
            continue
        if "0x3d4ccccdu" in ln:
            mm = mul_re.match(ln)
            mf = fma_re.match(ln)
            if mm:
                ind, dst, src = mm.groups()
                if src not in live:
                    return body, False
                tidx, _ch = live.pop(src)
                if dst in live:
                    return body, False
                wgt_ops.append((li, "MUL", tidx, ind, dst, src, None))
                continue
            if mf:
                ind, dst, src, acc = mf.groups()
                if src not in live or acc in live:
                    return body, False
                tidx, _ch = live.pop(src)
                if dst in live:
                    return body, False
                wgt_ops.append((li, "FMA", tidx, ind, dst, src, acc))
                continue
            return body, False
        if live:
            rset, wset = _stmt_rw([ln])
            if (rset & live.keys()) or (wset & live.keys()):
                return body, False

    if live or len(wgt_ops) != 60:
        return body, False

    drop_taps = set(range(8, 16))
    double_taps = set(range(0, 8))
    for tidx, (s_l, e_l, _regs) in enumerate(taps):
        if tidx in drop_taps:
            ind = re.match(r"^(\s*)", lines[s_l]).group(1)
            lines[s_l] = f"{ind}/* 12-tap bokeh decimated tap {tidx} */"
            for k in range(s_l + 1, e_l + 1):
                lines[k] = ""

    for li, op, tidx, ind, dst, _src, acc in wgt_ops:
        if tidx in drop_taps:
            lines[li] = f"{ind}{dst} = {acc};" if op == "FMA" else f"{ind}{dst} = 0u;"
        elif tidx in double_taps:
            lines[li] = lines[li].replace("0x3d4ccccdu", "0x3dcccccdu", 1)

    return "\n".join(l for l in lines if l != ""), True


def optimize_12tap_ssao(body: str, shader_hash: str) -> tuple[str, bool]:
    """Opt 5c: Hash-targeted 12-tap -> 8-tap rotated SSAO decimation for PS 24c554599190babc.

    Original shader executes 1 textureGather + 1 center depth fetch + 10 rotated SSAO taps (5
    antipodal pairs at radii 0.1, 0.3, 0.5, 0.7, 0.9) averaged by 1/10 (0x3dcccccdu).
    Strictly verifies the 10-tap taint graph -> 10 independent clamped occlusion terms -> full
    10-tap sum scaled by -0x3dcccccdu before dropping the 2 intermediate antipodal pairs (radii
    0.3 and 0.7: taps {2, 3, 6, 7}) and re-normalizing the remaining 6 SSAO taps by 1/6
    (0x3e2aaaabu), cutting total TMU fetches 12 -> 8 (-33.3%) and ALU ~-40%.
    """
    if shader_hash != "24c554599190babc":
        return body, False

    lines = body.splitlines()
    tap_hdr_re = re.compile(r"^\s*\{\s*vec4 t = texture\(t0,")
    dst_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(t\[0\]\);$")
    taps: list[tuple[int, int, str]] = []
    i = 0
    while i + 2 < len(lines):
        if tap_hdr_re.match(lines[i]):
            md = dst_re.match(lines[i + 1])
            if md and lines[i + 2].strip() == "}":
                taps.append((i, i + 2, md.group(1)))
                i += 3
                continue
        i += 1
    if len(taps) != 11:
        return body, False

    ssao_taps = taps[1:]  # taps[0] is center depth; taps[1..10] are the 10 rotated SSAO taps
    tap_by_start = {s: (idx, e, dst) for idx, (s, e, dst) in enumerate(ssao_taps)}
    taint: dict[str, set[int]] = {}
    fmin_by_tap: dict[int, tuple[int, str]] = {}
    scale_line_idx = -1
    skip_until = -1

    for li in range(ssao_taps[0][0], len(lines)):
        if li <= skip_until:
            continue
        ln = lines[li]
        if li in tap_by_start:
            tidx, e, dst = tap_by_start[li]
            taint[dst] = {tidx}
            skip_until = e
            continue
        mdef = _REG_DEF_RE.match(ln)
        if not mdef:
            continue
        dst, rhs = mdef.groups()
        rregs = set(_REG_TOKEN_RE.findall(rhs))
        tset: set[int] = set()
        for r in rregs:
            if r in taint:
                tset |= taint[r]
        if tset:
            taint[dst] = tset
            if ("fmin(" in rhs or "min(" in rhs) and "0x3f800000u" in rhs and len(tset) == 1:
                tidx = next(iter(tset))
                if tidx in fmin_by_tap:
                    return body, False
                fmin_by_tap[tidx] = (li, dst)
            elif "0x3dcccccdu" in rhs and len(tset) == 10 and "fma(" in rhs:
                if scale_line_idx >= 0:
                    return body, False
                scale_line_idx = li
        else:
            taint.pop(dst, None)

    if len(fmin_by_tap) != 10 or scale_line_idx < 0:
        return body, False

    drop_taps = {2, 3, 6, 7}  # antipodal pairs at r=0.3 and r=0.7; keep r=0.1, 0.5, 0.9
    for tidx in drop_taps:
        s_l, e_l, dst = ssao_taps[tidx]
        ind = re.match(r"^(\s*)", lines[s_l]).group(1)
        lines[s_l] = f"{ind}{dst} = 0u; /* 8-tap SSAO decimated tap {tidx} */"
        lines[s_l + 1] = ""
        lines[e_l] = ""
        f_li, f_dst = fmin_by_tap[tidx]
        f_ind = re.match(r"^(\s*)", lines[f_li]).group(1)
        lines[f_li] = f"{f_ind}{f_dst} = 0u; /* 8-tap SSAO zeroed term {tidx} */"

    lines[scale_line_idx] = lines[scale_line_idx].replace("0x3dcccccdu", "0x3e2aaaabu", 1)
    return "\n".join(l for l in lines if l != ""), True


def vectorize_cbr_in_body(body: str, lowered_dyn_cbufs: set[int]) -> tuple[str, int]:
    """Opt 3: Vectorize same-base aligned `cbr(cbK, (BASE) + OFF)` calls into a single `uvec4`
    `_cbl_cbK(...)` `texelFetch`, cutting 4x scalar TEX_LD -> 1x uvec4 TEX_LD (e.g. skinned VS
    48 -> 12, Park_UBER_All PS 21 -> 6-7). Also caches repeated static `cbK[Q][C]` reads in
    dynamically-lowered cbufs per basic block.
    """
    if not lowered_dyn_cbufs:
        return body, 0

    lines = body.splitlines()
    n = len(lines)
    # Pattern for `rD = cbr(cbK, (BASE) + OFFu);` where OFF can be negative like `-16u`
    cbr_re = re.compile(
        r"^(\s*)(r\d+)\s*=\s*cbr\(cb(\d+),\s*\((r\d+|ldc_addr)\)\s*\+\s*(-?\d+)u\);$"
    )
    shl_re = re.compile(
        r"^\s*(r\d+)\s*=\s*\(\(0x([0-9a-fA-F]+)u\)\s*>=\s*32u\s*\?\s*0u\s*:\s*\((r\d+)\s*<<\s*\(0x([0-9a-fA-F]+)u\)\)\);$"
    )
    xmad_hdr_re = re.compile(
        r"^\s*\{\s*uint xa = [^;]+;\s*uint xb = \(0x([0-9a-fA-F]+)u >> 0\) & 0xFFFFu;"
    )
    xmad_cc_re = re.compile(r"^\s*uint cc_\s*=\s*(0u|r\d+);$")
    xmad_dst_re = re.compile(r"^\s*(r\d+)\s*=\s*res;$")
    copy_re = re.compile(r"^\s*(r\d+)\s*=\s*(r\d+);$")
    ldc_alias_re = re.compile(r"^\s*\{\s*uint\s+ldc_addr\s*=\s*(r\d+);$")
    ctrl_re = re.compile(r"^\s*(?:if\b|else\b|for\b|while\b|switch\b|case\b|default:|do\b|\}\s*(?:else\b.*)?$)")

    saved_loads = 0
    vec_id = 0

    # Track provable byte alignment (1, 8, or 16) with scope stack for forward `if (...) { ... }` blocks:
    # - `for`/`while`/`switch`/`case`/`default:` reset alignment (possible back-edge / merge)
    # - `if (...) {` pushes pre-branch alignment; `}` merges via min(pre_al, cur_al) for any written reg!
    align: dict[str, int] = {}
    align_stack: list[dict[str, int]] = []
    # Maps (line_idx) -> replacement string if already consumed by an earlier vectorized load
    replaced: dict[int, str] = {}
    # Maps (line_idx) -> list of prefix lines to emit right before line_idx
    prefixes: dict[int, list[str]] = {}

    # Skip opening ` {` of `void main() {`
    i = 1 if (n > 0 and lines[0].strip() == "{") else 0
    while i < n:
        ln = lines[i]
        st = ln.strip()

        # Check XMAD multi-line block (stride multiply like `r32 = r5 * 0x30u`)
        mx = xmad_hdr_re.match(ln)
        if mx:
            xb_val = int(mx.group(1), 16)
            j = i + 1
            cc_src = None
            has_plain_res = False
            has_mrg_or_ext = False
            dst_r = None
            depth = ln.count("{") - ln.count("}")
            while j < n and depth > 0:
                jln_x = lines[j]
                depth += jln_x.count("{") - jln_x.count("}")
                mc = xmad_cc_re.match(jln_x)
                if mc:
                    cc_src = mc.group(1)
                elif "uint res = prod + cc_;" in jln_x:
                    has_plain_res = True
                elif "(cc & 1u)" in jln_x or "(xbu << 16)" in jln_x:
                    has_mrg_or_ext = True
                md = xmad_dst_re.match(jln_x)
                if md:
                    dst_r = md.group(1)
                j += 1
            if dst_r:
                if cc_src is not None and has_plain_res and not has_mrg_or_ext:
                    cc_ok16 = (cc_src == "0u") or (align.get(cc_src, 1) >= 16)
                    cc_ok8  = (cc_src == "0u") or (align.get(cc_src, 1) >= 8)
                    if (xb_val % 16 == 0) and cc_ok16:
                        align[dst_r] = 16
                    elif (xb_val % 8 == 0) and cc_ok8:
                        align[dst_r] = 8
                    else:
                        align[dst_r] = 1
                else:
                    align[dst_r] = 1
            i = j
            continue

        # Handle `{ uint ldc_addr = rX;` (single-block base alias for overwriting LDC.64/LDC.128 loads)
        ml = ldc_alias_re.match(ln)
        if ml:
            base_r = ml.group(1)
            inferred_al = align.get(base_r, 1)
            # In Maxwell SASS, `{ uint ldc_addr = rX; ... }` is emitted exclusively for a single
            # multi-word LDC.64 (hardware 8-byte aligned) or LDC.128 (hardware 16-byte aligned)
            # that overwrites its own address register. Verify exact 2-word / 4-word contiguous layout!
            if inferred_al < 16:
                blk_cbrs: list[tuple[int, int]] = []
                jj = i + 1
                while jj < n and lines[jj].strip() != "}":
                    mjj = cbr_re.match(lines[jj])
                    if mjj and mjj.group(4) == "ldc_addr":
                        blk_cbrs.append((int(mjj.group(3)), int(mjj.group(5))))
                    else:
                        blk_cbrs = []
                        break
                    jj += 1
                if len(blk_cbrs) == 4 and len({ck for ck, _ in blk_cbrs}) == 1:
                    o0 = blk_cbrs[0][1]
                    if (o0 & 15) == 0 and [co for _, co in blk_cbrs] == [o0, o0 + 4, o0 + 8, o0 + 12]:
                        inferred_al = 16
                elif len(blk_cbrs) == 2 and len({ck for ck, _ in blk_cbrs}) == 1 and inferred_al < 8:
                    o0 = blk_cbrs[0][1]
                    if (o0 & 7) == 0 and [co for _, co in blk_cbrs] == [o0, o0 + 4]:
                        inferred_al = 8
            align["ldc_addr"] = inferred_al
            i += 1
            continue

        # Control-flow boundaries: preserve outer alignment across forward `if (...) { ... }` blocks!
        if ctrl_re.match(ln) and not ldc_alias_re.match(ln):
            if st.startswith("}") and "else" in st:
                # `} else {` or `} else if (...) {`: restore pre-`if` alignment before entering else!
                if align_stack:
                    prev_al = align_stack.pop()
                    then_al = dict(align)
                    align = dict(prev_al)
                    if st.endswith("{"):
                        # Merge against then_al at closing `}` of else branch
                        align_stack.append(then_al)
                else:
                    align.clear()
            elif st == "}":
                if "ldc_addr" in align:
                    del align["ldc_addr"]
                elif align_stack:
                    prev_al = align_stack.pop()
                    # Merge: a reg keeps alignment iff it had that alignment BOTH before and after branch
                    merged: dict[str, int] = {}
                    for r, pa in prev_al.items():
                        merged[r] = min(pa, align.get(r, 1))
                    align = merged
                else:
                    align.clear()
            elif st.startswith("if") and st.endswith("{"):
                align_stack.append(dict(align))
            elif st.startswith("do") and st.endswith("{"):
                align_stack.append(dict(align))
            else:
                # Loop / switch / case / standalone else / single-line if: reset conservatively
                if st.startswith(("for", "while", "switch", "case", "default:", "else")):
                    align.clear()
                    align_stack.clear()
                elif st.startswith("if") and "{" in st and "}" in st:
                    # Single-line `if (...) { rX = ...; }` — downgrade only written regs
                    _, bw = _stmt_rw([ln])
                    for r in bw:
                        align[r] = 1
            i += 1
            continue

        if i in replaced:
            # Update align for overwritten destination reg
            md = _REG_DEF_RE.match(ln)
            if md:
                align[md.group(1)] = 1
            i += 1
            continue

        # Check if this line is a `cbr(cbK, (BASE) + OFFu)` on a lowered cbuf
        mcbr = cbr_re.match(ln)
        if mcbr:
            indent, dst_r, k_s, base_r, off_s = mcbr.groups()
            k = int(k_s)
            off = int(off_s)
            base_al = align.get(base_r, 1)
            if k in lowered_dyn_cbufs and (off & 3) == 0 and base_al >= 8:
                if base_al >= 16:
                    quad_off = off & ~15
                    lane0 = (off >> 2) & 3
                    # Look ahead in the SAME straight-line block for all reads with same (k, base_r, quad_off)
                    # Stop if base_r is overwritten (or control flow encountered).
                    # Also handle `{ uint ldc_addr = base_r; ... }` inside lookahead!
                    matches: list[tuple[int, str, str, int]] = [(i, indent, dst_r, lane0)]
                    cur_alias = None
                    base_overwritten = False
                    j = i + 1
                    while j < n:
                        jln = lines[j]
                        jst = jln.strip()
                        if j in replaced:
                            j += 1
                            continue
                        # Allow stepping into `{ uint ldc_addr = base_r;` (only if base_r is still intact!)
                        ml2 = ldc_alias_re.match(jln)
                        if ml2:
                            if ml2.group(1) == base_r and cur_alias is None and not base_overwritten:
                                cur_alias = "ldc_addr"
                                j += 1
                                continue
                            else:
                                break
                        # Allow stepping over atomic `{ ... }` ALU/XMAD blocks if they don't write base_r
                        if jst.startswith("{"):
                            d2 = jln.count("{") - jln.count("}")
                            jj = j + 1
                            blk = [jln]
                            while jj < n and d2 > 0:
                                d2 += lines[jj].count("{") - lines[jj].count("}")
                                blk.append(lines[jj])
                                jj += 1
                            blk_txt = "\n".join(blk)
                            if any(tok in blk_txt for tok in ("if (", "pc =", "discard", "exit_now")):
                                break
                            _, bw = _stmt_rw(blk)
                            if base_r in bw:
                                if cur_alias is None:
                                    break
                                base_overwritten = True
                            if cur_alias is not None and cur_alias in bw:
                                break
                            j = jj
                            continue
                        if jst == "}":
                            if cur_alias is not None:
                                cur_alias = None
                                if base_overwritten:
                                    break
                                j += 1
                                continue
                            break
                        if ctrl_re.match(jln):
                            break
                        mj = cbr_re.match(jln)
                        if mj:
                            ji, jdst, jk_s, jbase, joff_s = mj.groups()
                            if int(jk_s) == k and (
                                (not base_overwritten and jbase == base_r)
                                or (cur_alias is not None and jbase == cur_alias)
                            ):
                                joff = int(joff_s)
                                if (joff & 3) == 0 and (joff & ~15) == quad_off:
                                    matches.append((j, ji, jdst, (joff >> 2) & 3))
                                    if jdst == base_r:
                                        if cur_alias is None:
                                            break
                                        base_overwritten = True
                                    j += 1
                                    continue
                        # Stop if jln overwrites base_r (or mark base_overwritten if protected by cur_alias)
                        mdef = _REG_DEF_RE.match(jln)
                        if mdef:
                            if mdef.group(1) == base_r:
                                if cur_alias is None:
                                    break
                                base_overwritten = True
                            elif cur_alias is not None and mdef.group(1) == cur_alias:
                                break
                        j += 1

                    if len(matches) >= 2:
                        # Check whether all matches are in the same lexical scope (no match inside ldc_addr
                        # unless emitted BEFORE the ldc_addr block, which is always true since `i` is outer or inner)
                        vname = f"_cbv{vec_id}"
                        vec_id += 1
                        q_u32 = quad_off & 0xFFFFFFFF
                        if q_u32 == 0:
                            q_expr = f"(uint({base_r}) >> 4u)"
                        else:
                            q_expr = f"((uint({base_r}) + 0x{q_u32:08x}u) >> 4u)"
                        prefixes.setdefault(i, []).append(f"{indent}uvec4 {vname} = _cbl_cb{k}({q_expr});")
                        for mi, mind, mdst, mlane in matches:
                            replaced[mi] = f"{mind}{mdst} = {vname}[{mlane}];"
                        saved_loads += len(matches) - 1
                        align[dst_r] = 1
                        i += 1
                        continue
                elif base_al == 8 and (off & 7) == 0:
                    # 8-byte aligned pair (off, off+4) guaranteed in same 16-byte quad!
                    if i + 1 < n and (i + 1) not in replaced:
                        mj = cbr_re.match(lines[i + 1])
                        if mj:
                            ji, jdst, jk_s, jbase, joff_s = mj.groups()
                            if int(jk_s) == k and jbase == base_r and int(joff_s) == off + 4 and dst_r != base_r:
                                vname = f"_cbv{vec_id}"
                                lname = f"_cbl{vec_id}"
                                vec_id += 1
                                o_u32 = off & 0xFFFFFFFF
                                addr_expr = f"uint({base_r})" if o_u32 == 0 else f"(uint({base_r}) + 0x{o_u32:08x}u)"
                                prefixes.setdefault(i, []).append(
                                    f"{indent}uvec4 {vname} = _cbl_cb{k}({addr_expr} >> 4u); "
                                    f"uint {lname} = ({addr_expr} >> 2u) & 2u;"
                                )
                                replaced[i] = f"{indent}{dst_r} = {vname}[{lname}];"
                                replaced[i + 1] = f"{ji}{jdst} = {vname}[{lname} | 1u];"
                                saved_loads += 1
                                align[dst_r] = 1
                                i += 1
                                continue

            align[dst_r] = 1
            i += 1
            continue

        # Track shift-left alignment: rX = ... rY << 4u
        msh = shl_re.match(ln)
        if msh:
            sh = int(msh.group(2), 16)
            if sh == int(msh.group(4), 16):
                align[msh.group(1)] = 16 if sh >= 4 else (8 if sh == 3 else 1)
            else:
                align[msh.group(1)] = 1
            i += 1
            continue

        mcp = copy_re.match(ln)
        if mcp:
            align[mcp.group(1)] = align.get(mcp.group(2), 1)
            i += 1
            continue

        # Any other def resets alignment
        mdef = _REG_DEF_RE.match(ln)
        if mdef:
            align[mdef.group(1)] = 1
        elif st.startswith("{"):
            # Skip atomic multi-line `{ ... }` and clear any regs written inside
            d2 = ln.count("{") - ln.count("}")
            jj = i + 1
            blk = [ln]
            while jj < n and d2 > 0:
                d2 += lines[jj].count("{") - lines[jj].count("}")
                blk.append(lines[jj])
                jj += 1
            _, bw = _stmt_rw(blk)
            for r in bw:
                align[r] = 1
            i = jj
            continue
        i += 1

    if replaced:
        final_lines: list[str] = []
        for idx, ln in enumerate(lines):
            if idx in prefixes:
                final_lines.extend(prefixes[idx])
            final_lines.append(replaced.get(idx, ln))
        lines = final_lines

    # Opt 3b: Bounded-span lexical-scope caching of repeated static `cbK[Q][C]` reads in
    # dynamically-lowered cbufs (since cbK is lowered to usampler2D `_cbl_cbK`, CafeGLSL often
    # fails to CSE repeated `texelFetch` across branches/statements). Keeps live ranges <= max_span
    # lines so VS GPR count stays well within the 48-GPR SQ partition!
    lines, static_saved = _cache_static_lowered_cbufs(lines, lowered_dyn_cbufs, max_span=300)
    saved_loads += static_saved

    if not replaced and static_saved == 0:
        return body, 0
    return "\n".join(lines), saved_loads


def _cache_static_lowered_cbufs(
    lines: list[str],
    lowered_dyn_cbufs: set[int],
    max_span: int = 300,
) -> tuple[list[str], int]:
    """Cache repeated static `cbK[Q][C]` reads (for K in lowered_dyn_cbufs) into local `uvec4`
    temporaries at the LCA lexical scope of clusters spanning <= `max_span` lines.
    """
    if not lowered_dyn_cbufs or not lines:
        return lines, 0

    n = len(lines)
    start_idx = 1 if lines[0].strip() == "{" else 0

    # Compute lexical brace-scope path for every line inside main() body
    scope_stack: list[int] = []
    line_scopes: dict[int, tuple[int, ...]] = {}
    for idx in range(start_idx, n):
        st = lines[idx].strip()
        if st.startswith("}"):
            if scope_stack:
                scope_stack.pop()
        line_scopes[idx] = tuple(scope_stack)
        s2 = st[1:] if st.startswith("}") else st
        opens = s2.count("{") - s2.count("}")
        for _ in range(opens):
            scope_stack.append(idx)
        for _ in range(-opens):
            if scope_stack:
                scope_stack.pop()

    cb_pat = re.compile(r"\bcb(\d+)\[(\d+)\]\[(\d+)\]")
    occ: dict[tuple[int, int], list[int]] = {}
    for idx in range(start_idx, n):
        ln = lines[idx]
        if "cb" not in ln:
            continue
        for mo in cb_pat.finditer(ln):
            k = int(mo.group(1))
            if k in lowered_dyn_cbufs:
                q = int(mo.group(2))
                occ.setdefault((k, q), []).append(idx)

    if not occ:
        return lines, 0

    inserts: dict[int, list[str]] = {}
    repls: dict[int, list[tuple[re.Pattern, str]]] = {}
    cid = 0
    saved = 0

    for (k, q), idxs in sorted(occ.items()):
        if len(idxs) < 2:
            continue
        uidxs = sorted(set(idxs))
        # Partition occurrences into bounded-span clusters
        clusters: list[list[int]] = [[uidxs[0]]]
        for x in uidxs[1:]:
            if x - clusters[-1][0] <= max_span:
                clusters[-1].append(x)
            else:
                clusters.append([x])

        tok_re = re.compile(rf"\bcb{k}\[{q}\]\[([0-3])\]")
        for cl in clusters:
            tot = sum(1 for x in idxs if cl[0] <= x <= cl[-1])
            if tot < 2:
                continue
            # Compute LCA lexical scope of all lines in cluster
            lca = list(line_scopes[cl[0]])
            for x in cl[1:]:
                sc = line_scopes[x]
                m_len = min(len(lca), len(sc))
                klen = 0
                while klen < m_len and lca[klen] == sc[klen]:
                    klen += 1
                lca = lca[:klen]
            if len(line_scopes[cl[0]]) == len(lca):
                ins_line = cl[0]
            else:
                ins_line = line_scopes[cl[0]][len(lca)]

            ist = lines[ins_line].strip()
            if ist.startswith(("else", "case", "default:", "}")):
                continue
            if ins_line > start_idx and lines[ins_line - 1].strip().endswith(")"):
                continue

            vname = f"_cbq{cid}"
            cid += 1
            ind = re.match(r"^(\s*)", lines[ins_line]).group(1)
            inserts.setdefault(ins_line, []).append(f"{ind}uvec4 {vname} = _cbl_cb{k}({q}u);")
            for x in cl:
                repls.setdefault(x, []).append((tok_re, rf"{vname}[\1]"))
            saved += tot - 1

    if not inserts:
        return lines, 0

    out: list[str] = []
    for idx, ln in enumerate(lines):
        if idx in inserts:
            out.extend(inserts[idx])
        if idx in repls:
            for pat, rep in repls[idx]:
                ln = pat.sub(rep, ln)
        out.append(ln)
    return out, saved


def vectorize_gmr_in_body(body: str) -> tuple[str, int]:
    """Opt 3c: Vectorize Maxwell LDG.E.128 (4-word, 16B-aligned) and LDG.E.64 (2-word, 8B-aligned)
    `if (ok) rX = GMR(uint(ga >> 2) + K); else rX = 0u;` sequences into a single `uvec4` `_gml(...)`
    `texelFetch(gmem_tex, ...)`, cutting 4x/2x scalar TEX_LD -> 1x uvec4 TEX_LD.
    """
    if "GMR(" not in body:
        return body, 0

    gmr_re = re.compile(r"^(\s*)if \(ok\) (r\d+) = GMR\(uint\(ga >> 2\) \+ (\d+)u\); else \2 = 0u;$")
    lines = body.splitlines()
    out: list[str] = []
    saved = 0
    i = 0
    n = len(lines)
    while i < n:
        m0 = gmr_re.match(lines[i])
        if m0 and m0.group(3) == "0":
            ind = m0.group(1)
            regs = [m0.group(2)]
            j = i + 1
            while j < n and len(regs) < 4:
                mj = gmr_re.match(lines[j])
                if mj and mj.group(3) == str(len(regs)) and mj.group(2) not in regs:
                    regs.append(mj.group(2))
                    j += 1
                else:
                    break
            if len(regs) == 4:
                out.append(
                    f"{ind}if (ok) {{ uvec4 _gv = _gml(uint(ga >> 2) >> 2u); "
                    f"{regs[0]} = _gv[0]; {regs[1]} = _gv[1]; {regs[2]} = _gv[2]; {regs[3]} = _gv[3]; }} "
                    f"else {{ {regs[0]} = 0u; {regs[1]} = 0u; {regs[2]} = 0u; {regs[3]} = 0u; }}"
                )
                saved += 3
                i = j
                continue
            elif len(regs) == 2:
                out.append(
                    f"{ind}if (ok) {{ uint _gi = uint(ga >> 2); uvec4 _gv = _gml(_gi >> 2u); uint _gl = _gi & 2u; "
                    f"{regs[0]} = _gv[_gl]; {regs[1]} = _gv[_gl | 1u]; }} "
                    f"else {{ {regs[0]} = 0u; {regs[1]} = 0u; }}"
                )
                saved += 1
                i = j
                continue
        out.append(lines[i])
        i += 1

    if saved == 0:
        return body, 0
    return "\n".join(out), saved


def optimize_uvs_and_ipa_in_body(
    body: str,
    sampler_types: dict[str, str],
    has_noperspective: bool = False,
) -> tuple[str, int, int]:
    """Opt 2:
    1) Cancel redundant `vN[c] * gl_FragCoord.w * as_f(rInvW)` -> `vN[c]` when `rInvW` is provably
       `1.0f / gl_FragCoord[3]` (exact algebraic identity, saves ~25-40 MULs + 1 RCP + 1 GPR/PS).
    2) Strip `uvs(EXPR, rscale[K])` on provably non-RT samplers:
       - ALL `sampler2DShadow`, `sampler2DArrayShadow`, `samplerCube`, `samplerCubeShadow`, `sampler3D`
         (NEVER strip `sampler2DArray`: DRS-scaled RTs like `cTex_DeferredLightPrePass` use `sampler2DArray`!)
       - In 3D world material shaders (has shadow sampler AND no screen-RT/deferred indicators), any
         `sampler2D`/`sampler2DArray` whose UV registers are neither `gl_FragCoord`-tainted nor
         projective-divide-tainted (e.g. mesh UVs, LUTs, envmaps).
    3) Replace `uvs(EXPR, rscale[K])` with branchless 2-op `uvs_rt(EXPR, rscale[K])` when UV is
       provably `gl_FragCoord`-derived (screen-space [0,1] DRS render targets).

    Returns (new_body, stripped_uvs_count, rt_uvs_count).
    """
    has_shadow_sampler = any(st in ("sampler2DShadow", "sampler2DArrayShadow") for st in sampler_types.values())
    has_screen_rt_indicators = (
        ("textureGather(" in body)
        or ("gl_FragCoord[0]" in body)
        or ("gl_FragCoord[1]" in body)
        or bool(re.search(r"\bc[1-7]\[", body))
        or has_noperspective
        or (sum(1 for st in sampler_types.values() if st in ("sampler2D", "sampler2DArray")) <= 1)
    )
    lines = body.splitlines()
    out_lines: list[str] = []

    # Track register provenance conservatively across basic blocks:
    # - `frag_w_regs`: holds exact `gl_FragCoord[3]`
    # - `inv_frag_w_regs`: holds exact `1.0f / gl_FragCoord[3]`
    # - `fragcoord_xy_tainted`: derived from `gl_FragCoord[0]` / `gl_FragCoord[1]` / `rscale[0]`
    # - `proj_tainted`: derived from projective divide `1.0f / X` where X is NOT `gl_FragCoord[3]`
    frag_w_regs: set[str] = set()
    inv_frag_w_regs: set[str] = set()
    fragcoord_xy_tainted: set[str] = set()
    proj_tainted: set[str] = set()

    stripped_cnt = 0
    rt_cnt = 0

    fragw_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(gl_FragCoord\[3\]\);$")
    rcp_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(\(1\.0f\s*/\s*as_f\((r\d+)\)\)\);$")
    ipa_re = re.compile(r"as_u\((v\d+\[\d+\])\s*\*\s*gl_FragCoord\.w\s*\*\s*as_f\((r\d+)\)\)")
    uvs_tex_re = re.compile(
        r"\b(texture(?:Lod|Grad|Bias)?)\(\s*(t\d+)\s*,\s*(vec3\()?"
        r"uvs\((vec2\(as_f\((r\d+)\),\s*as_f\((r\d+)\)\)),\s*(rscale\[\d+\])\)"
    )
    uvs_generic_tex_re = re.compile(
        r"\b(texture(?:Lod|Grad|Bias)?)\(\s*(t\d+)\s*,\s*(vec3\()?"
        r"uvs\((.+?),\s*(rscale\[\d+\])\)"
    )
    ctrl_reset_re = re.compile(r"^\s*(?:case\b|for\b|while\b|switch\b)")

    for ln in lines:
        if ctrl_reset_re.match(ln):
            # Conservative reset of inv_frag_w only at loop headers; keep fragcoord/proj taint sticky!
            if ln.strip().startswith(("for", "while")):
                frag_w_regs.clear()
                inv_frag_w_regs.clear()

        # 1. Exact IPA perspective cancellation: vN[c] * gl_FragCoord.w * (1/gl_FragCoord.w) -> vN[c]
        if inv_frag_w_regs and "gl_FragCoord.w * as_f(" in ln:
            def _cancel_ipa(m: re.Match) -> str:
                if m.group(2) in inv_frag_w_regs:
                    return f"as_u({m.group(1)})"
                return m.group(0)
            ln = ipa_re.sub(_cancel_ipa, ln)

        # 2. Rewrite `uvs(...)` on texture fetches
        if "uvs(" in ln and "texture" in ln:
            m_uv = uvs_tex_re.search(ln)
            if m_uv:
                fn_name, tname, vec3_pre, uv_expr, r_u, r_v, rs_expr = m_uv.groups()
                stype = sampler_types.get(tname, "sampler2D")
                is_non_2d = stype not in ("sampler2D", "sampler2DArray")
                is_fc = (r_u in fragcoord_xy_tainted) or (r_v in fragcoord_xy_tainted)
                is_proj = (r_u in proj_tainted) or (r_v in proj_tainted)
                if is_non_2d:
                    # Shadow / Cube / 3D: NEVER DRS-scaled
                    ln = ln[: m_uv.start()] + f"{fn_name}({tname}, {vec3_pre or ''}{uv_expr}" + ln[m_uv.end() :]
                    stripped_cnt += 1
                elif is_fc:
                    # Screen-space DRS RT: branchless 2-op `uvs_rt`!
                    ln = ln[: m_uv.start()] + f"{fn_name}({tname}, {vec3_pre or ''}uvs_rt({uv_expr}, {rs_expr})" + ln[m_uv.end() :]
                    rt_cnt += 1
                elif has_shadow_sampler and not is_proj and not has_screen_rt_indicators:
                    # 3D world material texture (albedo/normal/ORM/mask/LUT/octahedral envmap): NEVER DRS RT!
                    ln = ln[: m_uv.start()] + f"{fn_name}({tname}, {vec3_pre or ''}{uv_expr}" + ln[m_uv.end() :]
                    stripped_cnt += 1
            else:
                m_gen = uvs_generic_tex_re.search(ln)
                if m_gen:
                    fn_name, tname, vec3_pre, uv_expr, rs_expr = m_gen.groups()
                    stype = sampler_types.get(tname, "sampler2D")
                    if stype not in ("sampler2D", "sampler2DArray"):
                        ln = ln[: m_gen.start()] + f"{fn_name}({tname}, {vec3_pre or ''}{uv_expr}" + ln[m_gen.end() :]
                        stripped_cnt += 1

        # 3. Update provenance sets after processing current line
        mfw = fragw_re.match(ln)
        if mfw:
            dst = mfw.group(1)
            frag_w_regs.add(dst)
            inv_frag_w_regs.discard(dst)
            fragcoord_xy_tainted.discard(dst)
            proj_tainted.discard(dst)
        else:
            mrcp = rcp_re.match(ln)
            if mrcp:
                dst, src_r = mrcp.groups()
                if src_r in frag_w_regs:
                    inv_frag_w_regs.add(dst)
                    frag_w_regs.discard(dst)
                    fragcoord_xy_tainted.discard(dst)
                    proj_tainted.discard(dst)
                else:
                    frag_w_regs.discard(dst)
                    inv_frag_w_regs.discard(dst)
                    # Reciprocal of a vertex-derived W (like v9[2]*w or v10[3]*w) marks projective UV!
                    if src_r in proj_tainted or "v" in ln:
                        proj_tainted.add(dst)
                    else:
                        proj_tainted.add(dst)  # conservative: any non-FragCoord.w reciprocal could be projective
            else:
                mdef = _REG_DEF_RE.match(ln)
                if mdef:
                    dst, rhs = mdef.groups()
                    frag_w_regs.discard(dst)
                    inv_frag_w_regs.discard(dst)
                    rhs_regs = set(_REG_TOKEN_RE.findall(rhs))
                    if "gl_FragCoord[0]" in rhs or "gl_FragCoord[1]" in rhs or "rscale[0]" in rhs or (rhs_regs & fragcoord_xy_tainted):
                        fragcoord_xy_tainted.add(dst)
                    else:
                        fragcoord_xy_tainted.discard(dst)
                    if ("* gl_FragCoord.w" in rhs and "as_f(" not in rhs) or (rhs_regs & proj_tainted):
                        proj_tainted.add(dst)
                    else:
                        proj_tainted.discard(dst)

        out_lines.append(ln)

    return "\n".join(out_lines), stripped_cnt, rt_cnt


def _has_outer_call(rhs_s: str, fn: str) -> bool:
    """Return True iff `rhs_s` is `as_u(fn(...));` with balanced outer parentheses."""
    prefix = f"as_u({fn}("
    if not (rhs_s.startswith(prefix) and rhs_s.endswith("));")):
        return False
    depth = 0
    for idx in range(len(prefix) - 1, len(rhs_s) - 2):
        ch = rhs_s[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx == len(rhs_s) - 3
    return False


def _is_direct_saturate_expr(expr: str) -> bool:
    """Return True iff `expr` is `saturate(...)` with balanced outer parentheses."""
    s = expr.strip()
    if not (s.startswith("saturate(") and s.endswith(")")):
        return False
    depth = 0
    for idx in range(len("saturate(") - 1, len(s)):
        ch = s[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx == len(s) - 1
    return False


def prune_latte_nan_guards_in_body(
    body: str,
    stage: str = "fs",
    shader_hash: str = "",
    skip_sanitize_c0: bool = False,
    stats_out: dict | None = None,
) -> tuple[str, int]:
    """Opt 6: Apply `_latte_*` NaN/Inf guards ONLY where inputs are not provably safe.

    - Native `sqrt(x)` when `x` is provably >= 0.0 (sum-of-squares `dot(v,v)`, `saturate`, `abs`,
      `max/fmax(..., 0.0)`, `clamp(..., 0.0, ...)`, non-negative literals).
    - Native `inversesqrt(x)` / `log2(x)` when `x` is provably strictly > 0.0 (e.g. guarded by
      `if (pK)` where `pK = (sqrt(x) > eps)` or `x > eps`, `fmax(x, pos_const)`, `a*a + pos_const`).
    - Native `exp2(x)` when `x` is provably bounded in [-120, 120].
    - Smart `(1.0f / as_f(rN))` pruning (FS): emit native `(1.0f / as_f(rN))` when `rN` is provably
      strictly > 0.0 or != 0.0 (e.g. `gl_FragCoord[3]`, `fmax(x, pos_const)`, `exp2`, `nonneg + pos_const`,
      `if (x > eps)` / `if (abs(x) > eps)`), keeping `_latte_rcp` only on unproven/signed denominators
      (and `_latte_rcp_pos` on the 3 tonemap shaders).
    - Smart `_latte_sanitize_c0` pruning (FS): skip on depth/shadow/UI-2D shaders (`skip_sanitize_c0=True`)
      and on any `c0[0..2]` assignment already bounded & NaN-scrubbed by `saturate(...)` / `clamp` / finite lit.
    """
    lines = body.splitlines()
    out_lines: list[str] = []
    pruned = 0
    rcp_pruned = 0
    c0_san_skipped = 0
    c0_int_skipped = 0

    nonneg: set[str] = set()
    strict_pos: set[str] = set()
    unit_01: set[str] = set()       # finite in [0.0, 1.0]
    clamped_c0: set[str] = set()    # finite in [-65000.0, 65000.0] (safe for R11G11B10F c0 export)
    bounded_exp: set[str] = set()   # finite in [-120.0, 120.0]
    finite_regs: set[str] = set()   # provably finite / non-NaN registers
    nonzero_regs: set[str] = set()  # provably finite & != 0.0
    int_regs: set[str] = set()      # MAY-be integer/bit-packed registers (skip _latte_sanitize_c0 on as_f(rN))
    res_is_int = False              # block-local `res` computed from integer/bitwise op
    sqrt_of: dict[str, str] = {}
    pred_pos_regs: dict[str, set[str]] = {}
    pred_nz_regs: dict[str, set[str]] = {}
    # Block stack for exact forward-if/else lattice meet without wiping straight-line `{ ... }` blocks:
    # each entry is (kind, snapshot_or_None, extra_pos_regs, extra_nz_regs)
    # kind in ("plain", "if", "else", "loop")
    block_stack: list[tuple[str, tuple | None, set[str], set[str]]] = []

    mul_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(\(as_f\(([^)]+)\)\s*\*\s*as_f\(([^)]+)\)\)\);$")
    fma_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(fma\(as_f\(([^)]+)\),\s*as_f\(([^)]+)\),\s*as_f\(([^)]+)\)\)\);$")
    fma_neg_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(fma\(as_f\(([^)]+)\),\s*\(-as_f\(([^)]+)\)\),\s*as_f\(([^)]+)\)\)\);$")
    add_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(\(as_f\(([^)]+)\)\s*\+\s*as_f\(([^)]+)\)\)\);$")
    add_neg0_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(\(as_f\((r\d+)\)\s*\+\s*\(-as_f\(0u\)\)\)\);$")
    one_minus_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(\(\(-as_f\((r\d+)\)\)\s*\+\s*as_f\(0x3f800000u\)\)\);$")
    fmax_simple_re = re.compile(r"fmax\(as_f\(([^)]+)\),\s*as_f\(([^)]+)\)\)\)\);$")
    fmin_simple_re = re.compile(r"fmin\(as_f\(([^)]+)\),\s*as_f\(([^)]+)\)\)\s*:\s*fmax\(")
    fragw_re = re.compile(r"^\s*(r\d+)\s*=\s*as_u\(gl_FragCoord\[3\]\);$")
    cmp_gt_re = re.compile(r"bool cmp = \(as_f\((r\d+)\)\s*(>=?)\s*as_f\((0x[0-9a-fA-F]+u|0u)\)\);")
    cmp_abs_gt_re = re.compile(r"bool cmp = \(abs\(as_f\((r\d+)\)\)\s*(>=?)\s*as_f\((0x[0-9a-fA-F]+u|0u)\)\);")
    cmp_ne0_re = re.compile(r"bool cmp = \(as_f\((r\d+)\)\s*!=\s*as_f\(0u\)\);")
    p_assign_re = re.compile(r"^\s*(p\d+)\s*=\s*cmp\s*&&\s*true;$")
    if_pred_re = re.compile(r"^\s*(?:\}\s*else\s+)?if\s*\((p\d+)\)\s*\{$")
    rcp_call_re = re.compile(r"\(1\.0f\s*/\s*as_f\((r\d+)\)\)")
    c0_assign_re = re.compile(r"^(\s*c[0-7]\[[0-3]\]\s*=\s*)(.+);$")
    c0_reg_re = re.compile(r"^as_f\((r\d+)\)$")
    c0_lit_re = re.compile(r"^as_f\((0x[0-9a-fA-F]+u?|\d+u?)\)$")
    int_op_tok_re = re.compile(
        r"<<|>>|(?<!&)&(?!&)|(?<!\|)\|(?!\|)|\^|~|"
        r"\b(?:bitfieldInsert|bitfieldExtract|imul|as_i|floatBitsToInt|floatBitsToUint|"
        r"packHalf2x16|packUnorm2x16|packSnorm2x16|packUnorm4x8|packSnorm4x8|int|uint)\s*\("
    )
    int_arith_re = re.compile(
        r"(?:^|\()(?:-?r\d+|0x[0-9a-fA-F]+u?|\d+u?)\s*[+\-*]\s*(?:-?r\d+|0x[0-9a-fA-F]+u?|\d+u?|cb\d+\[|cc\b)"
    )
    int_const_re = re.compile(r"^(?:0x[0-9a-fA-F]+u?|\d+u?)$")
    tex_raw_int_re = re.compile(r"^t\[[0-3]\]$")
    res_assign_re = re.compile(r"(?:\b(?:uint|int)\s+)?\bres\s*=\s*([^;]+);")
    inline_reg_assign_re = re.compile(r"\b(r\d+)\s*=\s*([^;]+);")
    sqrt_call_re = re.compile(r"(?<!inverse)\bsqrt\(as_f\((r\d+)\)\)")
    rsqrt_call_re = re.compile(r"\binversesqrt\(as_f\((r\d+)\)\)")
    log2_call_re = re.compile(r"\blog2\(as_f\((r\d+)\)\)")
    exp2_call_re = re.compile(r"\bexp2\(as_f\((r\d+)\)\)")
    outer_abs_reg_re = re.compile(r"^as_u\(abs\(as_f\((r\d+)\)\)\);?$")
    hex_lit_re = re.compile(r"^(?:0x[0-9a-fA-F]+u|0u)$")

    tonemap_hashes = ("3dc339fef00c261e", "7b606b8b6e9c2b48", "b661f2729af2466b")

    def _is_finite_lit(tok: str) -> bool:
        if tok in ("0u", "0x0u", "0x80000000u"):
            return True
        if not hex_lit_re.match(tok):
            return False
        u = int(tok[:-1], 16)
        return ((u >> 23) & 0xFF) != 0xFF

    def _is_nz_lit(tok: str) -> bool:
        if not hex_lit_re.match(tok) or tok in ("0u", "0x0u", "0x80000000u"):
            return False
        u = int(tok[:-1], 16)
        exp = (u >> 23) & 0xFF
        return 1 <= exp < 0xFF

    def _is_unit01_lit(tok: str) -> bool:
        if tok in ("0u", "0x0u"):
            return True
        if not hex_lit_re.match(tok):
            return False
        u = int(tok[:-1], 16)
        if ((u >> 31) & 1) != 0 or ((u >> 23) & 0xFF) == 0xFF:
            return False
        f = _u32_to_f32(u)
        return 0.0 <= f <= 1.0

    def _is_nonfloat_int_const(tok: str) -> bool:
        if not int_const_re.match(tok):
            return False
        v = int(tok.rstrip("u"), 0)
        if v == 0 or v == 0x80000000:
            return False
        # Subnormal/small uint (1..0x007fffff, FTZ-flushed to 0), NaN/Inf exponent (0xFF),
        # or bit-packed patterns with float magnitude >= 65000.0 (0x477de800) that sanitize would corrupt.
        return (v <= 0x007FFFFF) or (((v >> 23) & 0xFF) == 0xFF) or ((v & 0x7FFFFFFF) >= 0x477DE800)

    def _classify_reg_int_rhs(rhs_e: str) -> bool:
        s = rhs_e.strip()
        if not s or s.startswith("as_u("):
            return False
        if s == "res":
            return res_is_int
        if re.match(r"^r\d+$", s):
            return s in int_regs
        if int_const_re.match(s):
            return _is_nonfloat_int_const(s)
        if tex_raw_int_re.match(s):
            return True
        if int_op_tok_re.search(s):
            return True
        if "as_f(" not in s and int_arith_re.search(s):
            return True
        if "?" in s and ":" in s:
            q_idx = s.rfind("?")
            tail = s[q_idx + 1 :]
            for tok in re.findall(r"\b(?:0x[0-9a-fA-F]+u?|\d+u?|r\d+)\b", tail):
                if tok.startswith("r"):
                    if tok in int_regs:
                        return True
                elif _is_nonfloat_int_const(tok):
                    return True
        return False

    def _snapshot() -> tuple:
        return (
            set(nonneg),
            set(strict_pos),
            set(unit_01),
            set(clamped_c0),
            set(bounded_exp),
            set(finite_regs),
            set(nonzero_regs),
            dict(sqrt_of),
            set(int_regs),
        )

    def _restore(snap: tuple) -> None:
        nonlocal nonneg, strict_pos, unit_01, clamped_c0, bounded_exp, finite_regs, nonzero_regs, sqrt_of, int_regs
        nonneg, strict_pos, unit_01, clamped_c0, bounded_exp, finite_regs, nonzero_regs, sqrt_of, int_regs = (
            set(snap[0]),
            set(snap[1]),
            set(snap[2]),
            set(snap[3]),
            set(snap[4]),
            set(snap[5]),
            set(snap[6]),
            dict(snap[7]),
            set(snap[8]),
        )

    def _meet(snap: tuple) -> None:
        nonlocal nonneg, strict_pos, unit_01, clamped_c0, bounded_exp, finite_regs, nonzero_regs, sqrt_of, int_regs
        s_nn, s_sp, s_u01, s_c0, s_be, s_fin, s_nz, s_sq, s_int = snap
        nonneg &= s_nn
        strict_pos &= s_sp
        unit_01 &= s_u01
        clamped_c0 &= s_c0
        bounded_exp &= s_be
        finite_regs &= s_fin
        nonzero_regs &= s_nz
        sqrt_of = {k: v for k, v in sqrt_of.items() if s_sq.get(k) == v}
        # MAY-be-integer provenance joins by UNION so integer/bit-packed outputs on either branch
        # are never corrupted by _latte_sanitize_c0.
        int_regs |= s_int

    def _clear_all() -> None:
        nonneg.clear()
        strict_pos.clear()
        unit_01.clear()
        clamped_c0.clear()
        bounded_exp.clear()
        finite_regs.clear()
        nonzero_regs.clear()
        sqrt_of.clear()

    def _clear_dst(dst: str) -> None:
        nonneg.discard(dst)
        strict_pos.discard(dst)
        unit_01.discard(dst)
        clamped_c0.discard(dst)
        bounded_exp.discard(dst)
        finite_regs.discard(dst)
        nonzero_regs.discard(dst)
        sqrt_of.pop(dst, None)

    def _copy_props(dst: str, src_r: str) -> None:
        if src_r == dst:
            return
        w_nn = src_r in nonneg
        w_sp = src_r in strict_pos
        w_u01 = src_r in unit_01
        w_c0 = src_r in clamped_c0
        w_be = src_r in bounded_exp
        w_fin = src_r in finite_regs
        w_nz = src_r in nonzero_regs
        w_sq = sqrt_of.get(src_r)
        _clear_dst(dst)
        if w_nn:
            nonneg.add(dst)
        if w_sp:
            strict_pos.add(dst)
        if w_u01:
            unit_01.add(dst)
        if w_c0:
            clamped_c0.add(dst)
        if w_be:
            bounded_exp.add(dst)
        if w_fin:
            finite_regs.add(dst)
        if w_nz:
            nonzero_regs.add(dst)
        if w_sq:
            sqrt_of[dst] = w_sq

    def _invalidate_derived(reg: str) -> None:
        for _k, _s, ep, enz in block_stack:
            ep.discard(reg)
            enz.discard(reg)
        for pk in list(pred_pos_regs.keys()):
            pred_pos_regs[pk].discard(reg)
        for pk in list(pred_nz_regs.keys()):
            pred_nz_regs[pk].discard(reg)
        if reg.startswith("p"):
            pred_pos_regs.pop(reg, None)
            pred_nz_regs.pop(reg, None)
        for sk in [k for k, v in sqrt_of.items() if v == reg]:
            sqrt_of.pop(sk, None)

    pending_cmp_pos: set[str] = set()
    pending_cmp_nz: set[str] = set()

    for ln in lines:
        st = ln.strip()

        # 1. Control-flow & block scope tracking (Audit 7b: never leak `if` facts into `else` or post-merge!)
        if st.startswith("}"):
            if block_stack:
                kind, snap, _ep, _enz = block_stack.pop()
                if st.startswith("} else"):
                    then_snap = _snapshot()
                    if snap is not None:
                        _restore(snap)
                    else:
                        _clear_all()
                    if "{" in st:
                        block_stack.append(("else", then_snap, set(), set()))
                else:
                    if kind in ("if", "else") and snap is not None:
                        _meet(snap)
                    elif kind == "case_if" and snap is not None:
                        # Lowered `if (pc == N) { ... }`: meet must-facts with pre-case snapshot,
                        # but keep `int_regs` updates from the case instead of re-tainting overwritten
                        # registers with stale scratch integer flags from earlier cases.
                        saved_int = set(int_regs)
                        _meet(snap)
                        int_regs = saved_int
                    elif kind == "loop":
                        _clear_all()
                    # kind == "plain": straight-line `{ ... }` (e.g. texture/cmp block) preserves facts!
            else:
                _clear_all()
            res_is_int = False
            pending_cmp_pos.clear()
            pending_cmp_nz.clear()
            out_lines.append(ln)
            continue

        if st.startswith(("for ", "for(", "while ", "while(", "switch ", "switch(", "case ", "default:")):
            _clear_all()
            res_is_int = False
            pending_cmp_pos.clear()
            pending_cmp_nz.clear()
            if "{" in st and "}" not in st:
                block_stack.append(("loop", None, set(), set()))
            out_lines.append(ln)
            continue

        if st.startswith("else"):
            _clear_all()
            res_is_int = False
            pending_cmp_pos.clear()
            pending_cmp_nz.clear()
            if "{" in st and "}" not in st:
                block_stack.append(("else", None, set(), set()))
            out_lines.append(ln)
            continue

        # Single-line `if (...) { ... }`: rewrite guards inside line first, then conservatively clear written regs
        is_single_line_if = (st.startswith("if ") or st.startswith("if(")) and "{" in st and "}" in st
        if (st.startswith("if ") or st.startswith("if(")) and not is_single_line_if and st.endswith("{"):
            snap = _snapshot()
            ep: set[str] = set()
            enz: set[str] = set()
            mifp = if_pred_re.match(ln)
            if mifp:
                pk = mifp.group(1)
                if pk in pred_pos_regs:
                    ep = set(pred_pos_regs[pk])
                if pk in pred_nz_regs:
                    enz = set(pred_nz_regs[pk])
            if_kind = "case_if" if re.match(r"^if\s*\(\s*pc\s*==", st) else "if"
            block_stack.append((if_kind, snap, ep, enz))
            pending_cmp_pos.clear()
            pending_cmp_nz.clear()
            out_lines.append(ln)
            continue

        if not is_single_line_if:
            opens = st.count("{")
            closes = st.count("}")
            if opens > closes:
                for _ in range(opens - closes):
                    block_stack.append(("plain", None, set(), set()))

        # Compute active guarded positive & nonzero registers from enclosing `if (pK) {`
        active_pos = set(strict_pos)
        active_nz = set(nonzero_regs) | active_pos
        for _k, _s, ep, enz in block_stack:
            active_pos |= ep
            active_nz |= ep | enz

        # 2. Rewrite textureQueryLevels / ceil / sqrt / inversesqrt / log2 / exp2 / rcp / c0 sanitize
        if "textureQueryLevels(" in ln:
            ln = re.sub(r"\btextureQueryLevels\(t(\d+)\)", r"_latte_tex_levels(tsize\1(0))", ln)
        if "ceil(" in ln:
            ln = re.sub(r"\bceil\(", "_latte_ceil(", ln)

        if "sqrt(" in ln:
            if "inversesqrt(" in ln:
                def _repl_rsqrt(m: re.Match) -> str:
                    nonlocal pruned
                    if m.group(1) in active_pos:
                        pruned += 1
                        return m.group(0)
                    return f"_latte_inversesqrt(as_f({m.group(1)}))"
                ln = rsqrt_call_re.sub(_repl_rsqrt, ln)
                ln = re.sub(r"(?<!_latte_)\binversesqrt\((?!as_f\(r\d+\)\))", "_latte_inversesqrt(", ln)

            def _repl_sqrt(m: re.Match) -> str:
                nonlocal pruned
                if m.group(1) in nonneg or m.group(1) in active_pos:
                    pruned += 1
                    return m.group(0)
                return f"_latte_sqrt(as_f({m.group(1)}))"
            ln = sqrt_call_re.sub(_repl_sqrt, ln)
            ln = re.sub(
                r"(?<!_latte_)\bsqrt\((?!as_f\(r\d+\)\)|max\([^,]+,\s*0\.0|clamp\([^,]+,\s*0\.0)",
                "_latte_sqrt(",
                ln,
            )

        if "log2(" in ln:
            def _repl_log2(m: re.Match) -> str:
                nonlocal pruned
                if m.group(1) in active_pos:
                    pruned += 1
                    return m.group(0)
                return f"_latte_log2(as_f({m.group(1)}))"
            ln = log2_call_re.sub(_repl_log2, ln)
            ln = re.sub(r"(?<!_latte_)\blog2\((?!as_f\(r\d+\)\))", "_latte_log2(", ln)

        if "exp2(" in ln:
            def _repl_exp2(m: re.Match) -> str:
                nonlocal pruned
                if m.group(1) in bounded_exp:
                    pruned += 1
                    return m.group(0)
                return f"_latte_exp2(as_f({m.group(1)}))"
            ln = exp2_call_re.sub(_repl_exp2, ln)
            ln = re.sub(r"(?<!_latte_)\bexp2\((?!as_f\(r\d+\)\))", "_latte_exp2(", ln)

        if stage == "fs" and "(1.0f / as_f(" in ln:
            def _repl_rcp(m: re.Match) -> str:
                nonlocal pruned, rcp_pruned
                r = m.group(1)
                if shader_hash in tonemap_hashes:
                    if r in active_pos:
                        pruned += 1
                        rcp_pruned += 1
                        return m.group(0)
                    return f"_latte_rcp_pos(as_f({r}))"
                if r in active_pos or r in active_nz:
                    pruned += 1
                    rcp_pruned += 1
                    return m.group(0)
                return f"_latte_rcp(as_f({r}))"
            ln = rcp_call_re.sub(_repl_rcp, ln)

        if stage == "fs" and (
            "c0[" in ln or "c1[" in ln or "c2[" in ln or "c3[" in ln
            or "c4[" in ln or "c5[" in ln or "c6[" in ln or "c7[" in ln
        ):
            mc0 = c0_assign_re.match(ln)
            if mc0:
                c0_pre, c0_rhs = mc0.groups()
                c0_rhs_s = c0_rhs.strip()
                # NEVER skip _latte_sanitize_c0 on float clamp/saturate/min/max expressions:
                # GLSL/Vulkan/R700 clamp(NaN, 0.0, 1.0) can propagate NaN into half-float /
                # R11G11B10F G-buffer & HDR targets, producing jagged pitch-black [0,0,0] holes
                # and sharp black rectangles after bloom/downsample! _latte_sanitize_c0 preserves
                # all finite positive & negative floats in (-65000, +65000) and scrubs NaN/Inf -> 0.
                # HOWEVER, skip _latte_sanitize_c0 when RHS has static integer/bit-packed provenance
                # (small uints 1..0x007fffff would be FTZ-flushed to 0; packed bit patterns >= 0x477de800
                # or NaN-bit masks would be clamped/zeroed).
                c0_rhs_is_int = (
                    c0_rhs_s.startswith(("int(", "uint(", "as_i(", "floatBitsToInt(", "floatBitsToUint("))
                    or bool(int_op_tok_re.search(c0_rhs_s))
                )
                if not c0_rhs_is_int:
                    m_cr = c0_reg_re.match(c0_rhs_s)
                    if m_cr and m_cr.group(1) in int_regs:
                        c0_rhs_is_int = True
                    else:
                        m_cl = c0_lit_re.match(c0_rhs_s)
                        if m_cl and _is_nonfloat_int_const(m_cl.group(1)):
                            c0_rhs_is_int = True
                c0_safe = skip_sanitize_c0 or c0_rhs_is_int or (
                    c0_rhs_s in ("0", "0.0f", "0.0", "1.0f", "1.0", "-1.0f", "-1.0")
                )
                if c0_safe:
                    c0_san_skipped += 1
                    if c0_rhs_is_int and not skip_sanitize_c0:
                        c0_int_skipped += 1
                else:
                    ln = f"{c0_pre}_latte_sanitize_c0({c0_rhs});"

        if is_single_line_if:
            for m_ra in res_assign_re.finditer(ln):
                r_expr = m_ra.group(1).strip()
                res_is_int = (not r_expr.startswith("as_u(")) and (
                    bool(int_op_tok_re.search(r_expr))
                    or ("as_f(" not in r_expr and (bool(int_arith_re.search(r_expr)) or "prod" in r_expr or " + " in r_expr or " - " in r_expr))
                )
            for m_ia in inline_reg_assign_re.finditer(ln):
                dst_i, rhs_i = m_ia.group(1), m_ia.group(2)
                if _classify_reg_int_rhs(rhs_i):
                    int_regs.add(dst_i)
            res_is_int = False
            _, bw = _stmt_rw([ln])
            for r in bw:
                _clear_dst(r)
                _invalidate_derived(r)
            out_lines.append(ln)
            continue

        # Track block-local `res` integer/bitwise definitions (e.g. IMAD/BFI/LEA/PRMT `{ uint res = ...; rN = res; }`)
        if "res =" in ln or "res=" in ln:
            for m_ra in res_assign_re.finditer(ln):
                r_expr = m_ra.group(1).strip()
                if r_expr.startswith("as_u("):
                    res_is_int = False
                elif (
                    int_op_tok_re.search(r_expr)
                    or ("as_f(" not in r_expr and (int_arith_re.search(r_expr) or "prod" in r_expr or " + " in r_expr or " - " in r_expr))
                ):
                    res_is_int = True
                else:
                    res_is_int = False

        # 3. Track predicate guards (`{ bool cmp = (as_f(r15) > as_f(eps)); ... p1 = cmp && true; }`)
        just_set_pred = ""
        mcmp = cmp_gt_re.search(ln)
        mabs = cmp_abs_gt_re.search(ln)
        mne0 = cmp_ne0_re.search(ln)
        if mcmp:
            r_tested, op_s, lit = mcmp.groups()
            if _is_pos_lit(lit) or (op_s == ">" and lit in ("0u", "0x0u")):
                pending_cmp_pos = {r_tested}
                if r_tested in sqrt_of:
                    pending_cmp_pos.add(sqrt_of[r_tested])
                pending_cmp_nz = set(pending_cmp_pos)
            else:
                pending_cmp_pos = set()
                pending_cmp_nz = set()
        elif mabs:
            r_tested, op_s, lit = mabs.groups()
            if _is_pos_lit(lit) or (op_s == ">" and lit in ("0u", "0x0u")):
                pending_cmp_nz = {r_tested}
                pending_cmp_pos = set()
            else:
                pending_cmp_pos = set()
                pending_cmp_nz = set()
        elif mne0:
            pending_cmp_nz = {mne0.group(1)}
            pending_cmp_pos = set()
        else:
            mpa = p_assign_re.match(ln)
            if mpa and (pending_cmp_pos or pending_cmp_nz):
                just_set_pred = mpa.group(1)
                if pending_cmp_pos:
                    pred_pos_regs[just_set_pred] = set(pending_cmp_pos)
                if pending_cmp_nz:
                    pred_nz_regs[just_set_pred] = set(pending_cmp_nz)
                pending_cmp_pos = set()
                pending_cmp_nz = set()
            elif "bool cmp =" in ln:
                pending_cmp_pos = set()
                pending_cmp_nz = set()

        # 4. Update value-range knowledge for assigned register
        mfw = fragw_re.match(ln)
        if mfw:
            dst = mfw.group(1)
            _clear_dst(dst)
            int_regs.discard(dst)
            strict_pos.add(dst)
            nonneg.add(dst)
            finite_regs.add(dst)
            nonzero_regs.add(dst)
            _invalidate_derived(dst)
        elif mul_re.match(ln):
            dst, a, b = mul_re.match(ln).groups()
            a_fin = a in finite_regs or a in nonneg or a in active_pos or _is_finite_lit(a)
            a_nn = a in nonneg or a in active_pos or _is_nonneg_lit(a)
            b_nn = b in nonneg or b in active_pos or _is_nonneg_lit(b)
            a_pos = a in active_pos or _is_pos_lit(a)
            b_pos = b in active_pos or _is_pos_lit(b)
            a_nz = a in active_nz or _is_nz_lit(a)
            a_u01 = a in unit_01 or _is_unit01_lit(a)
            b_u01 = b in unit_01 or _is_unit01_lit(b)
            _clear_dst(dst)
            int_regs.discard(dst)
            # Audit 7b: Do NOT mark `a * a` non-negative unless `a` is proven finite/non-NaN!
            if a == b and a_fin:
                nonneg.add(dst)
                finite_regs.add(dst)
                if a_nz:
                    strict_pos.add(dst)
                    nonzero_regs.add(dst)
                if a_u01:
                    unit_01.add(dst)
                    clamped_c0.add(dst)
                    bounded_exp.add(dst)
            elif a_nn and b_nn:
                nonneg.add(dst)
                finite_regs.add(dst)
                if a_pos and b_pos:
                    strict_pos.add(dst)
                    nonzero_regs.add(dst)
                if a_u01 and b_u01:
                    unit_01.add(dst)
                    clamped_c0.add(dst)
                    bounded_exp.add(dst)
            _invalidate_derived(dst)
        elif fma_re.match(ln):
            dst, a, b, c = fma_re.match(ln).groups()
            a_fin = a in finite_regs or a in nonneg or a in active_pos or _is_finite_lit(a)
            a_nn = a in nonneg or a in active_pos or _is_nonneg_lit(a)
            b_nn = b in nonneg or b in active_pos or _is_nonneg_lit(b)
            c_nn = c in nonneg or c in active_pos or _is_nonneg_lit(c)
            a_pos = a in active_pos or _is_pos_lit(a)
            b_pos = b in active_pos or _is_pos_lit(b)
            c_pos = c in active_pos or _is_pos_lit(c)
            a_nz = a in active_nz or _is_nz_lit(a)
            _clear_dst(dst)
            int_regs.discard(dst)
            if a == b and a_fin and c_nn:
                nonneg.add(dst)
                finite_regs.add(dst)
                if a_nz or c_pos:
                    strict_pos.add(dst)
                    nonzero_regs.add(dst)
            elif a_nn and b_nn and c_nn:
                nonneg.add(dst)
                finite_regs.add(dst)
                if (a_pos and b_pos) or c_pos:
                    strict_pos.add(dst)
                    nonzero_regs.add(dst)
            _invalidate_derived(dst)
        elif fma_neg_re.match(ln):
            dst, a, b, c = fma_neg_re.match(ln).groups()
            a_u01 = a in unit_01 or _is_unit01_lit(a)
            b_nn = b in nonneg or b in active_pos or _is_nonneg_lit(b)
            b_u01 = b in unit_01 or _is_unit01_lit(b)
            _clear_dst(dst)
            int_regs.discard(dst)
            # fma(a, -b, b) = b * (1 - a)
            if b == c and a_u01 and b_nn:
                nonneg.add(dst)
                finite_regs.add(dst)
                if b_u01:
                    unit_01.add(dst)
                    clamped_c0.add(dst)
                    bounded_exp.add(dst)
            _invalidate_derived(dst)
        elif add_neg0_re.match(ln):
            dst, src_r = add_neg0_re.match(ln).groups()
            _copy_props(dst, src_r)
            int_regs.discard(dst)
            _invalidate_derived(dst)
        elif add_re.match(ln):
            dst, a, b = add_re.match(ln).groups()
            a_nn = a in nonneg or a in active_pos or _is_nonneg_lit(a)
            b_nn = b in nonneg or b in active_pos or _is_nonneg_lit(b)
            a_pos = a in active_pos or _is_pos_lit(a)
            b_pos = b in active_pos or _is_pos_lit(b)
            _clear_dst(dst)
            int_regs.discard(dst)
            if a_nn and b_nn:
                nonneg.add(dst)
                finite_regs.add(dst)
                if a_pos or b_pos:
                    strict_pos.add(dst)
                    nonzero_regs.add(dst)
            _invalidate_derived(dst)
        elif one_minus_re.match(ln):
            dst, a = one_minus_re.match(ln).groups()
            was_u01 = a in unit_01
            _clear_dst(dst)
            int_regs.discard(dst)
            if was_u01:
                unit_01.add(dst)
                clamped_c0.add(dst)
                nonneg.add(dst)
                finite_regs.add(dst)
                bounded_exp.add(dst)
            _invalidate_derived(dst)
        else:
            mdef = _REG_DEF_RE.match(ln)
            if mdef:
                dst, rhs = mdef.groups()
                rhs_s = rhs.strip()
                rhs_no_semi = rhs_s.rstrip(";")
                if _has_outer_call(rhs_s, "saturate"):
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    unit_01.add(dst)
                    clamped_c0.add(dst)
                    nonneg.add(dst)
                    finite_regs.add(dst)
                    bounded_exp.add(dst)
                elif "false ? fmin(" in rhs_s and fmax_simple_re.search(rhs_s):
                    a, b = fmax_simple_re.search(rhs_s).groups()
                    is_p = a in active_pos or b in active_pos or _is_pos_lit(a) or _is_pos_lit(b)
                    is_n = a in nonneg or b in nonneg or _is_nonneg_lit(a) or _is_nonneg_lit(b)
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    if is_p:
                        strict_pos.add(dst)
                        nonneg.add(dst)
                        finite_regs.add(dst)
                        nonzero_regs.add(dst)
                    elif is_n:
                        nonneg.add(dst)
                        finite_regs.add(dst)
                elif "true ? fmin(" in rhs_s and fmin_simple_re.search(rhs_s):
                    a, b = fmin_simple_re.search(rhs_s).groups()
                    a_pos = a in active_pos or _is_pos_lit(a)
                    b_pos = b in active_pos or _is_pos_lit(b)
                    a_nn = a in nonneg or a_pos or _is_nonneg_lit(a)
                    b_nn = b in nonneg or b_pos or _is_nonneg_lit(b)
                    ab_u01 = (a in unit_01 or _is_unit01_lit(a)) and (b in unit_01 or _is_unit01_lit(b))
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    if a_nn and b_nn:
                        nonneg.add(dst)
                        finite_regs.add(dst)
                        if a_pos and b_pos:
                            strict_pos.add(dst)
                            nonzero_regs.add(dst)
                        if ab_u01:
                            unit_01.add(dst)
                            clamped_c0.add(dst)
                            bounded_exp.add(dst)
                elif re.match(r"^as_u\((?:_latte_)?exp2\(", rhs_s):
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    strict_pos.add(dst)
                    nonneg.add(dst)
                    finite_regs.add(dst)
                    nonzero_regs.add(dst)
                elif re.match(r"^as_u\((?:_latte_)?sqrt\(as_f\((r\d+)\)\)\);$", rhs_s):
                    src_r = re.match(r"^as_u\((?:_latte_)?sqrt\(as_f\((r\d+)\)\)\);$", rhs_s).group(1)
                    was_p = src_r in active_pos
                    was_u = src_r in unit_01
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    sqrt_of[dst] = src_r
                    nonneg.add(dst)
                    finite_regs.add(dst)
                    if was_p:
                        strict_pos.add(dst)
                        nonzero_regs.add(dst)
                    if was_u:
                        unit_01.add(dst)
                        clamped_c0.add(dst)
                        bounded_exp.add(dst)
                elif re.match(r"^as_u\((?:_latte_)?inversesqrt\(as_f\((r\d+)\)\)\);$", rhs_s):
                    src_r = re.match(r"^as_u\((?:_latte_)?inversesqrt\(as_f\((r\d+)\)\)\);$", rhs_s).group(1)
                    was_p = src_r in active_pos
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    nonneg.add(dst)
                    finite_regs.add(dst)
                    if was_p:
                        strict_pos.add(dst)
                        nonzero_regs.add(dst)
                elif re.match(r"^as_u\((?:_latte_rcp_pos\(as_f\((r\d+)\)\)|\(1\.0f\s*/\s*as_f\((r\d+)\)\))\);$", rhs_s):
                    m_r = re.match(
                        r"^as_u\((?:_latte_rcp_pos\(as_f\((r\d+)\)\)|\(1\.0f\s*/\s*as_f\((r\d+)\)\))\);$",
                        rhs_s,
                    )
                    src_r = m_r.group(1) or m_r.group(2)
                    was_p = ("_latte_rcp_pos" in rhs_s) or (src_r in active_pos)
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    if was_p:
                        strict_pos.add(dst)
                        nonneg.add(dst)
                        finite_regs.add(dst)
                        nonzero_regs.add(dst)
                    else:
                        finite_regs.add(dst)
                        nonzero_regs.add(dst)
                elif re.match(r"^as_u\(_latte_rcp\(as_f\((r\d+)\)\)\);$", rhs_s):
                    src_r = re.match(r"^as_u\(_latte_rcp\(as_f\((r\d+)\)\)\);$", rhs_s).group(1)
                    was_nn = src_r in nonneg
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    finite_regs.add(dst)
                    if was_nn:
                        nonneg.add(dst)
                elif outer_abs_reg_re.match(rhs_s):
                    src_abs = outer_abs_reg_re.match(rhs_s).group(1)
                    was_fin = src_abs in finite_regs or src_abs in nonneg or src_abs in active_pos
                    was_nz = src_abs in active_nz
                    was_u = src_abs in unit_01
                    _clear_dst(dst)
                    int_regs.discard(dst)
                    if was_fin:
                        nonneg.add(dst)
                        finite_regs.add(dst)
                        if was_nz:
                            strict_pos.add(dst)
                            nonzero_regs.add(dst)
                        if was_u:
                            unit_01.add(dst)
                            clamped_c0.add(dst)
                            bounded_exp.add(dst)
                elif _is_pos_lit(rhs_no_semi):
                    _clear_dst(dst)
                    if _is_nonfloat_int_const(rhs_no_semi):
                        int_regs.add(dst)
                    else:
                        int_regs.discard(dst)
                    strict_pos.add(dst)
                    nonneg.add(dst)
                    finite_regs.add(dst)
                    nonzero_regs.add(dst)
                    fval = _u32_to_f32(int(rhs_no_semi.rstrip("u"), 16))
                    if -120.0 <= fval <= 120.0:
                        bounded_exp.add(dst)
                    if -65000.0 <= fval <= 65000.0:
                        clamped_c0.add(dst)
                    if 0.0 <= fval <= 1.0:
                        unit_01.add(dst)
                elif _is_nonneg_lit(rhs_no_semi):
                    _clear_dst(dst)
                    if _is_nonfloat_int_const(rhs_no_semi):
                        int_regs.add(dst)
                    else:
                        int_regs.discard(dst)
                    nonneg.add(dst)
                    finite_regs.add(dst)
                    bounded_exp.add(dst)
                    clamped_c0.add(dst)
                    unit_01.add(dst)
                elif _is_finite_lit(rhs_no_semi):
                    _clear_dst(dst)
                    if _is_nonfloat_int_const(rhs_no_semi):
                        int_regs.add(dst)
                    else:
                        int_regs.discard(dst)
                    finite_regs.add(dst)
                    if _is_nz_lit(rhs_no_semi):
                        nonzero_regs.add(dst)
                    fval = _u32_to_f32(int(rhs_no_semi.rstrip("u"), 16))
                    if -65000.0 <= fval <= 65000.0:
                        clamped_c0.add(dst)
                    if -120.0 <= fval <= 120.0:
                        bounded_exp.add(dst)
                elif re.match(r"^(?:as_u\(as_f\((r\d+)\)\)|(r\d+));$", rhs_s):
                    mc = re.match(r"^(?:as_u\(as_f\((r\d+)\)\)|(r\d+));$", rhs_s)
                    src_r = mc.group(1) or mc.group(2)
                    was_int = (mc.group(2) is not None) and (src_r in int_regs)
                    _copy_props(dst, src_r)
                    if was_int:
                        int_regs.add(dst)
                    else:
                        int_regs.discard(dst)
                else:
                    _clear_dst(dst)
                    if _classify_reg_int_rhs(rhs_no_semi):
                        int_regs.add(dst)
                    else:
                        int_regs.discard(dst)
                if dst != just_set_pred:
                    _invalidate_derived(dst)
            elif "{" in ln and "=" in ln:
                # Single-line `{ ... rN = expr; ... }` block (e.g., inline LEA/BFI/texture)
                for m_ia in inline_reg_assign_re.finditer(ln):
                    dst_i, rhs_i = m_ia.group(1), m_ia.group(2)
                    _clear_dst(dst_i)
                    if _classify_reg_int_rhs(rhs_i):
                        int_regs.add(dst_i)
                    else:
                        int_regs.discard(dst_i)
                    _invalidate_derived(dst_i)
                if "}" in ln:
                    res_is_int = False

        out_lines.append(ln)

    if stats_out is not None:
        stats_out["rcp_pruned"] = rcp_pruned
        stats_out["c0_san_skipped"] = c0_san_skipped
        stats_out["c0_int_skipped"] = c0_int_skipped
    return "\n".join(out_lines), pruned


_VS_TEX2D_CALL_RE = re.compile(
    r"\b(texture(?:Lod|Grad|Gather|Offset|LodOffset|GradOffset|GatherOffset)?)\s*\(\s*(t(\d+))\s*,"
)


def inject_vs_rscale_in_body(body: str, sampler_types: dict[str, str]) -> tuple[str, int]:
    """Wrap 2D texture lookups in VS main() with `uvs(uv, rscale[slot + 1])` for DRS support.

    Only wraps `sampler2D` lookups (`texture`, `textureLod`, `textureGrad`, `textureGather`,
    and `*Offset` variants); leaves 1D/3D/Cube/Shadow, `texelFetch`, `textureSize`,
    `textureQueryLevels`, and already-wrapped `uvs(...)` calls untouched.
    """
    samplers_2d = {t: int(t[1:]) for t, st in sampler_types.items() if st == "sampler2D"}
    if not samplers_2d or "texture" not in body:
        return body, 0

    out: list[str] = []
    pos = 0
    n = len(body)
    wrapped = 0
    for m in _VS_TEX2D_CALL_RE.finditer(body):
        if m.start() < pos:
            continue
        tname = m.group(2)
        if tname not in samplers_2d:
            continue
        slot = samplers_2d[tname]
        # Skip whitespace after comma before arg 2 (the vec2 UV expression)
        arg_start = m.end()
        while arg_start < n and body[arg_start] in " \t":
            arg_start += 1
        # Balanced parenthesis scan to end of arg 2 (top-level ',' or ')')
        j = arg_start
        depth = 0
        while j < n:
            ch = body[j]
            if ch == "(":
                depth += 1
            elif ch == ")":
                if depth == 0:
                    break
                depth -= 1
            elif ch == "," and depth == 0:
                break
            j += 1
        uv_raw = body[arg_start:j]
        uv_expr = uv_raw.strip()
        if not uv_expr or uv_expr.startswith(("uvs(", "uvs_rt(")):
            continue
        out.append(body[pos:arg_start])
        out.append(f"uvs({uv_expr}, rscale[{slot + 1}])")
        pos = j
        wrapped += 1
    if wrapped == 0:
        return body, 0
    out.append(body[pos:])
    return "".join(out), wrapped


def _lower_subgroup_2arg(line: str, fn_name: str) -> str:
    """Lower GL_KHR_shader_subgroup 2-arg call `fn_name(val, lane)` -> `(val)` with balanced parens."""
    needle = fn_name + "("
    pos = 0
    while True:
        idx = line.find(needle, pos)
        if idx < 0:
            break
        if idx > 0 and (line[idx - 1].isalnum() or line[idx - 1] == "_"):
            pos = idx + len(needle)
            continue
        arg_start = idx + len(needle)
        depth = 1
        k = arg_start
        first_comma = -1
        while k < len(line) and depth > 0:
            ch = line[k]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            elif ch == "," and depth == 1 and first_comma < 0:
                first_comma = k
            k += 1
        if depth == 0 and first_comma > arg_start:
            val_arg = line[arg_start:first_comma].strip()
            repl = f"({val_arg})"
            line = line[:idx] + repl + line[k:]
            pos = idx + len(repl)
        else:
            pos = arg_start
    return line


FS_GMEM_SLOT_BYTES = 512                  # 512 B (32 uvec4s) per Maxwell FS SSBO slot 0..15
FS_GMEM_SLOT_UVEC4S = FS_GMEM_SLOT_BYTES // 16  # 32 uvec4s per slot
FS_GMEM_NUM_SLOTS = 16                    # Maxwell FS SSBO slots 0..15
FS_GMEM_TOTAL_UVEC4S = FS_GMEM_NUM_SLOTS * FS_GMEM_SLOT_UVEC4S  # 512 uvec4s = 8192 B


def _try_lower_csm4_cb4(main_part: str) -> tuple[str, bool]:
    """Lower 4-cascade shadow matrix `cbr(cb4, (VAR) + 672..732u)` to branchless KCache select.

    Nintendo agl/gsys material/terrain fragment shaders store 4x mat4 CSM matrices in cb4[42..57]
    (bytes 672..924) immediately followed by the 3 cascade split distances in cb4[58][0..2],
    indexing with `cascade << 6` (cascade in {0, 1, 2, 3}). Lowering directly to compile-time
    KCache indices eliminates VFETCH RID:129 hangs, frees 1 PS texture unit, and saves ~9-12 GPRs.
    """
    if "cb4[58]" not in main_part or "cbr(cb4" not in main_part:
        return main_part, False
    total_cbr4 = len(re.findall(r"\bcbr\(cb4\b", main_part))
    pat = re.compile(r"\bcbr\(cb4\s*,\s*\(([a-zA-Z0-9_]+)\)\s*\+\s*(\d+)u\)")
    cbr4_matches = list(pat.finditer(main_part))
    if not cbr4_matches or len(cbr4_matches) != total_cbr4:
        return main_part, False
    for m in cbr4_matches:
        off = int(m.group(2))
        if not (672 <= off <= 732 and (off % 4) == 0):
            return main_part, False

    def _repl(m: re.Match) -> str:
        var = m.group(1)
        off = int(m.group(2))
        return f"_CSM4(({var}) >> 6u, {off >> 4}u, {(off >> 2) & 3}u)"

    return pat.sub(_repl, main_part), True


_UINT_CMP_ATOM_RE = r"(?:r\d+|0x[0-9a-fA-F]+u|\d+u|cb\d+\[\d+\]\[\d+\])"
_UINT_PRED_CMP_RE = re.compile(
    rf"(\{{\s*bool\s+cmp\s*=\s*\()({_UINT_CMP_ATOM_RE})\s*(<=|>=|<|>)\s*({_UINT_CMP_ATOM_RE})(\);\s*bool\s+pp\s*=)"
)


def _sanitize_cemu_uint_pred_cmps(main_part: str) -> tuple[str, int]:
    """Rewrite unsigned `<`/`<=`/`>`/`>=` predicate comparisons to Cemu-safe signed/equality ops.

    CafeGLSL folds `uint` relational comparisons feeding a branch into R600 ALU OP2
    `PRED_SETGT_UINT` (0x1E) or `PRED_SETGE_UINT` (0x1F), which are unimplemented in Cemu 2.6's
    `_emitALUOP2InstructionCode` ('Unable to compile shader'). Using the exact order-preserving
    bijection `u -> int(u ^ 0x80000000u)` lowers to `PRED_SETGT_INT` (0x43) / `PRED_SETGE_INT`
    (0x44), which is bit-exact across [0, 2^32-1] on both real Latte HW and Cemu 2.6.
    """
    if "bool cmp =" not in main_part:
        return main_part, 0
    count = 0

    def _repl(m: re.Match) -> str:
        nonlocal count
        prefix, lhs, op, rhs, suffix = m.groups()
        count += 1
        if rhs == "0u":
            if op == ">":
                return f"{prefix}{lhs} != 0u{suffix}"
            if op == "<=":
                return f"{prefix}{lhs} == 0u{suffix}"
            if op == "<":
                return f"{prefix}false{suffix}"
            if op == ">=":
                return f"{prefix}true{suffix}"
        if lhs == "0u":
            if op == "<":
                return f"{prefix}{rhs} != 0u{suffix}"
            if op == ">=":
                return f"{prefix}{rhs} == 0u{suffix}"
            if op == ">":
                return f"{prefix}false{suffix}"
            if op == "<=":
                return f"{prefix}true{suffix}"
        return f"{prefix}int(({lhs}) ^ 0x80000000u) {op} int(({rhs}) ^ 0x80000000u){suffix}"

    return _UINT_PRED_CMP_RE.sub(_repl, main_part), count


def _try_lower_fs_gmem_static(main_part: str) -> tuple[str, bool, dict]:
    """Sound CFG-aware static lowering of FS `GMR(...)` SSBO loads to KCache `FsGMem` UBO.

    Every Maxwell FS SSBO descriptor lives in `cb0[81 + slot]` (`0x510 + 16*slot`, slots 0..15).
    When EVERY `GMR(...)` load in `main_part` provably resolves to a compile-time constant
    `(slot, byte_off)` with `0 <= slot < 16`, `0 <= byte_off <= FS_GMEM_SLOT_BYTES - 4`, and
    `(byte_off & 3) == 0`, rewrite every `GMR` block directly to compile-time constant
    `fsgmem[slot * 32 + (byte_off >> 4)][(byte_off >> 2) & 3]`:
      - ZERO texture units consumed (preserves all 16 PS samplers on deferred/material shaders!)
      - ZERO dynamic UBO indexing (100% KCache `KC0/KC1`, ZERO R700 `VFETCH RID:128..159`!)
      - ZERO `uint64_t` / `uvec2` address arithmetic and ZERO `if (ok)` branches!

    If ANY `GMR(...)` cannot be provably folded within `[0..508]` (e.g. `>= 512 B` offsets in
    VFX/depth-analyzer shaders or dynamic offsets), returns `(main_part, False, {})` untouched so
    the caller routes GMem cleanly through `usampler2D fsgmem_tex`.
    """
    if "GMR(" not in main_part or "switch (" in main_part:
        return main_part, False, {}

    cb0_ssbo_re = re.compile(r"^\s*(r\d+)\s*=\s*cb0\[(8[1-9]|9[0-6])\]\[([01])\];$")
    reg_copy_re = re.compile(r"^\s*(r\d+)\s*=\s*(r\d+);$")
    ga_off_re = re.compile(
        r"^(\s*)\{\s*uint64_t\s+ga\s*=\s*\(\(uint64_t\(([^)]+)\)\s*<<\s*32\s*\|\s*uint64_t\(([^)]+)\)\)"
        r"\s*\+\s*uint64_t\(([^)]+)\)\)\s*-\s*0x100000000ul;\s*bool\s+ok\s*=\s*ga\s*<\s*0x80000000ul;\s*$"
    )
    ga_no_off_re = re.compile(
        r"^(\s*)\{\s*uint64_t\s+ga\s*=\s*\(uint64_t\(([^)]+)\)\s*<<\s*32\s*\|\s*uint64_t\(([^)]+)\)\)"
        r"\s*-\s*0x100000000ul;\s*bool\s+ok\s*=\s*ga\s*<\s*0x80000000ul;\s*$"
    )
    gmr_line_re = re.compile(
        r"^\s*if\s*\(ok\)\s*(r\d+)\s*=\s*GMR\(uint\(ga\s*>>\s*2\)\s*\+\s*(\d+)u\);\s*else\s*\1\s*=\s*0u;\s*$"
    )
    reg_def_re = re.compile(r"\b(r\d+)\s*=(?!=)")

    def _parse_u32(tok: str) -> int | None:
        s = tok.strip()
        if s.endswith("u"):
            s = s[:-1]
        try:
            v = int(s, 0)
            return v if 0 <= v <= 0xFFFFFFFF else None
        except ValueError:
            return None

    lines = main_part.splitlines()
    n_lines = len(lines)

    def _find_block_end(start: int) -> int:
        """Given line index `start` containing opening `{`, return exclusive end index of matching `}`."""
        depth = 0
        idx = start
        while idx < n_lines:
            depth += lines[idx].count("{") - lines[idx].count("}")
            idx += 1
            if depth <= 0:
                break
        return idx

    slots_used: set[int] = set()
    max_byte_off = 0
    max_q = 0
    folded_loads = 0
    aborted = False

    # Forward-DAG `if (pc == ADDRu) { ... }` dataflow support (from flatten_forward_dag_switch):
    # Pre-scan all top-level `if (pc == ADDRu)` blocks, `pc = TGTu` edges, and `_ssy` / `ssy` pushes
    # to identify `unsafe_pc_targets` (targets of backward edges or dynamic/ssy jumps). For any
    # `pc_addr` NOT in `unsafe_pc_targets`, every execution reaching `if (pc == pc_addr)` MUST have
    # jumped from a strictly earlier `pc = pc_addr;` statement, so meeting `env` at all `pc = pc_addr;`
    # sites is 100% mathematically sound (even inside an outer `for (uint guard ... pc != 0xFFFFFFFFu)`).
    m_init_pc = re.search(r"\buint\s+pc\s*=\s*(0x[0-9a-fA-F]+|\d+)u\s*;", main_part)
    init_pc: int | None = int(m_init_pc.group(1), 0) if m_init_pc else None
    pc_if_re = re.compile(r"^if\s*\(\s*pc\s*==\s*(0x[0-9a-fA-F]+|\d+)u\s*\)\s*\{$")
    pc_set_re = re.compile(r"\bpc\s*=(?!=)\s*([^;]+);")
    pc_lit_re = re.compile(r"^(0x[0-9a-fA-F]+|\d+)u$")
    pc_in_env: dict[int, dict[str, tuple[str, int]]] = {}
    unsafe_pc_targets: set[int] = set()
    if init_pc is not None:
        unsafe_pc_targets.add(init_pc)
    # Pre-scan: find first line index of each `if (pc == ADDRu) {` block, then mark any target
    # jumped to from >= its own block line or mentioned in any `_ssy`/`ssy` push as unsafe.
    pc_block_line: dict[int, int] = {}
    for _li, _ln in enumerate(lines):
        _m_pi = pc_if_re.match(_ln.strip())
        if _m_pi:
            _a = int(_m_pi.group(1), 0)
            pc_block_line.setdefault(_a, _li)
    ssy_push_re = re.compile(r"(?:_ssy[01]|ssy\[)[^\n;]*")
    for _li, _ln in enumerate(lines):
        if "pc =" in _ln and "uint pc =" not in _ln:
            for _pm in pc_set_re.finditer(_ln):
                _rhs = _pm.group(1).strip()
                _ml = pc_lit_re.match(_rhs)
                if _ml:
                    _tgt = int(_ml.group(1), 0)
                    if _tgt != 0xFFFFFFFF and _tgt in pc_block_line and _li >= pc_block_line[_tgt]:
                        unsafe_pc_targets.add(_tgt)
                elif "_ssy" not in _rhs and "ssy[" not in _rhs:
                    # Unknown indirect jump to arbitrary pc -> mark all blocks unsafe
                    unsafe_pc_targets.update(pc_block_line.keys())
        if ("_ssy" in _ln or "ssy[" in _ln) and "=" in _ln and "uvec4 _ssy0" not in _ln:
            # Any literal pc pushed onto ssy stack could be popped later
            for _num in re.findall(r"\b(0x[0-9a-fA-F]+|\d+)u\b", _ln):
                _v = int(_num, 0)
                if _v in pc_block_line:
                    unsafe_pc_targets.add(_v)

    def _record_pc_writes(ln_text: str, cur_env: dict[str, tuple[str, int]]) -> None:
        if "pc =" not in ln_text or "uint pc =" in ln_text:
            return
        for pm in pc_set_re.finditer(ln_text):
            rhs = pm.group(1).strip()
            ml = pc_lit_re.match(rhs)
            if not ml:
                continue
            tgt = int(ml.group(1), 0)
            if tgt == 0xFFFFFFFF or tgt in unsafe_pc_targets:
                continue
            if tgt not in pc_in_env:
                pc_in_env[tgt] = dict(cur_env)
            else:
                pc_in_env[tgt] = {r: v for r, v in pc_in_env[tgt].items() if cur_env.get(r) == v}

    def _process_range(
        start: int,
        end: int,
        env: dict[str, tuple[str, int]],
        active_pc: int | None = None,
    ) -> tuple[list[str], dict[str, tuple[str, int]], bool]:
        nonlocal max_byte_off, max_q, folded_loads, aborted
        out: list[str] = []
        i = start
        exited = False
        while i < end and not aborted:
            ln = lines[i]
            st = ln.strip()

            # Control-flow: `for (` or `while (` loop
            if st.startswith(("for (", "for(", "while (", "while(")) and "{" in ln:
                blk_end = min(_find_block_end(i), end)
                is_guard_loop = ("pc != 0xFFFFFFFFu" in st)
                # Kill every register written anywhere inside the loop before entering
                loop_written = set()
                for k in range(i, blk_end):
                    for dm in reg_def_re.finditer(lines[k]):
                        loop_written.add(dm.group(1))
                    if not is_guard_loop and "pc =" in lines[k]:
                        _record_pc_writes(lines[k], {})
                for r in loop_written:
                    env.pop(r, None)
                inner_env = dict(env)
                out.append(ln)
                body_out, _, _ = _process_range(i + 1, blk_end - 1, inner_env, active_pc)
                out.extend(body_out)
                if blk_end - 1 > i:
                    out.append(lines[blk_end - 1])
                for r in loop_written:
                    env.pop(r, None)
                i = blk_end
                continue

            # Control-flow: `if (...) { ... } [else [if ...] { ... }]`
            if (st.startswith("if (") or st.startswith("if(")) and st.endswith("{"):
                then_end = min(_find_block_end(i), end)
                env_in = dict(env)
                # Check if this is a top-level flattened forward-DAG `if (pc == ADDRu) {` block
                # (skip nested `if (pc == active_pc)` continuation guards inside the same block!)
                m_pc_if = pc_if_re.match(st)
                then_entry_env = dict(env_in)
                child_pc = active_pc
                if m_pc_if:
                    pc_addr = int(m_pc_if.group(1), 0)
                    if pc_addr != active_pc:
                        child_pc = pc_addr
                        if pc_addr not in unsafe_pc_targets and pc_addr in pc_in_env:
                            then_entry_env = dict(pc_in_env[pc_addr])
                out.append(ln)
                then_out, env_then, then_exited = _process_range(i + 1, then_end - 1, then_entry_env, child_pc)
                out.extend(then_out)
                close_ln = lines[then_end - 1]
                close_st = close_ln.strip()

                # Check for `} else {` on closing line or `else {` on next line
                has_else = False
                else_start = -1
                if close_st.startswith("}") and "else" in close_st and close_st.endswith("{"):
                    has_else = True
                    else_start = then_end - 1
                elif then_end < end and lines[then_end].strip().startswith("else") and lines[then_end].strip().endswith("{"):
                    out.append(close_ln)
                    has_else = True
                    else_start = then_end

                if has_else:
                    # Find end of else block (starting from opening `{` of else on else_start)
                    # Note: on `} else {`, net brace delta of line is 0, so track from `{` after `else`
                    e_line = lines[else_start]
                    after_else = e_line[e_line.find("else") :]
                    depth = after_else.count("{") - after_else.count("}")
                    k = else_start + 1
                    while k < end and depth > 0:
                        depth += lines[k].count("{") - lines[k].count("}")
                        k += 1
                    else_end = k
                    out.append(e_line)
                    else_out, env_else, else_exited = _process_range(else_start + 1, else_end - 1, dict(env_in), active_pc)
                    out.extend(else_out)
                    if else_end - 1 > else_start:
                        out.append(lines[else_end - 1])
                    if then_exited and not else_exited:
                        env = env_else
                    elif else_exited and not then_exited:
                        env = env_then
                    elif then_exited and else_exited:
                        env = {}
                        exited = True
                    else:
                        env = {r: v for r, v in env_then.items() if env_else.get(r) == v}
                    i = else_end
                else:
                    if then_end - 1 > i:
                        out.append(close_ln)
                    if then_exited:
                        env = env_in
                    else:
                        env = {r: v for r, v in env_in.items() if env_then.get(r) == v}
                    i = then_end
                continue

            # GMem load block: `{ uint64_t ga = ...; bool ok = ga < 0x80000000ul;`
            if "uint64_t ga =" in st:
                blk_end = min(_find_block_end(i), end)
                blk_lines = lines[i:blk_end]
                blk_txt = "\n".join(blk_lines)
                if "GMR(" in blk_txt:
                    mg = ga_off_re.match(ln)
                    mg0 = ga_no_off_re.match(ln) if not mg else None
                    if mg:
                        ind, hi_e, lo_e, off_e = mg.groups()
                        off_v = _parse_u32(off_e)
                    elif mg0:
                        ind, hi_e, lo_e = mg0.groups()
                        off_v = 0
                    else:
                        aborted = True
                        return [], {}, False
                    ht = env.get(hi_e.strip())
                    lt = env.get(lo_e.strip())
                    if not (ht and lt and ht[0] == "hi" and lt[0] == "lo" and ht[1] == lt[1] and off_v is not None):
                        aborted = True
                        return [], {}, False
                    slot = lt[1]
                    if not (0 <= slot < FS_GMEM_NUM_SLOTS):
                        aborted = True
                        return [], {}, False
                    stmts: list[str] = []
                    written_regs: list[str] = []
                    for bl in blk_lines[1:]:
                        bst = bl.strip()
                        if not bst or bst == "}":
                            continue
                        gm = gmr_line_re.match(bl)
                        if not gm:
                            aborted = True
                            return [], {}, False
                        dst_r = gm.group(1)
                        word_k = int(gm.group(2))
                        byte_off = off_v + word_k * 4
                        if byte_off < 0 or byte_off > FS_GMEM_SLOT_BYTES - 4 or (byte_off & 3) != 0:
                            aborted = True
                            return [], {}, False
                        q = slot * FS_GMEM_SLOT_UVEC4S + (byte_off >> 4)
                        c = (byte_off >> 2) & 3
                        stmts.append(f"{dst_r} = fsgmem[{q}][{c}];")
                        written_regs.append(dst_r)
                        slots_used.add(slot)
                        if byte_off > max_byte_off:
                            max_byte_off = byte_off
                        if q > max_q:
                            max_q = q
                        folded_loads += 1
                    if not stmts:
                        aborted = True
                        return [], {}, False
                    out.append(f"{ind}{{ {' '.join(stmts)} }}")
                    for r in written_regs:
                        env.pop(r, None)
                    i = blk_end
                    continue

            # If an unexpected standalone GMR( appears outside a recognized ga block, abort safely
            if "GMR(" in ln:
                aborted = True
                return [], {}, False

            # Track `rX = cb0[81..96][0..1];`
            m_cb0 = cb0_ssbo_re.match(ln)
            if m_cb0:
                reg, idx_s, comp_s = m_cb0.group(1), int(m_cb0.group(2)), int(m_cb0.group(3))
                env[reg] = ("lo" if comp_s == 0 else "hi", idx_s - 81)
                out.append(ln)
                i += 1
                continue

            # Track pure register-to-register copy `rDST = rSRC;`
            m_cp = reg_copy_re.match(ln)
            if m_cp:
                dst, src = m_cp.groups()
                if src in env:
                    env[dst] = env[src]
                else:
                    env.pop(dst, None)
                out.append(ln)
                i += 1
                continue

            # Conservative invalidation on any other register assignment (including single-line `if (...) rX = ...;`)
            if "=" in ln and not st.startswith("//"):
                for dm in reg_def_re.finditer(ln):
                    env.pop(dm.group(1), None)
                if "pc =" in ln:
                    _record_pc_writes(ln, env)
            if st in ("discard;", "return;"):
                exited = True
            out.append(ln)
            i += 1
        return out, env, exited

    new_lines, _, _ = _process_range(0, n_lines, {})
    if aborted or folded_loads == 0:
        return main_part, False, {}
    new_main = "\n".join(new_lines)
    if "GMR(" in new_main:
        return main_part, False, {}
    return new_main, True, {
        "slots": sorted(slots_used),
        "max_byte_off": max_byte_off,
        "max_q": max_q,
        "folded_loads": folded_loads,
    }


# Multiplicative scalar ambient/shadow mask handle offsets that should stub to 1.0 (unoccluded)
# rather than 0.0 (black shadow crush) if displaced by GX2's 16 hardware texture unit ceiling.
_OVERFLOW_ONE_STUB_HOFFS = {0x90}


def _stub_overflow_samplers_in_body(
    body: str,
    stub_samplers: dict[str, str],
    stub_hoffs: dict[str, int] | None = None,
) -> str:
    """Replace texture*() / texelFetch*() calls on samplers exceeding GX2's 16 hardware units."""
    if not stub_samplers:
        return body
    pat = re.compile(
        r"\b(texture(?:LodOffset|GradOffset|ProjLodOffset|ProjGradOffset|GatherOffsets|GatherOffset|"
        r"QueryLod|QueryLevels|Lod|Grad|Offset|ProjLod|ProjGrad|ProjOffset|Proj|Gather|Size)?|"
        r"texelFetch(?:Offset)?)\(\s*(t\d+)\s*(?:,|\))"
    )
    out = []
    pos = 0
    n = len(body)
    while pos < n:
        m = pat.search(body, pos)
        if not m:
            out.append(body[pos:])
            break
        fn_name = m.group(1)
        tname = m.group(2)
        if tname not in stub_samplers:
            out.append(body[pos : m.end()])
            pos = m.end()
            continue
        out.append(body[pos : m.start()])
        # Find balanced closing paren of the call
        open_idx = body.find("(", m.start())
        depth = 1
        k = open_idx + 1
        while k < n and depth > 0:
            ch = body[k]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            k += 1
        stype = stub_samplers[tname]
        if fn_name == "textureQueryLod":
            repl = "vec2(0.0f)"
        elif fn_name == "textureQueryLevels":
            repl = "1"
        elif fn_name == "textureSize":
            repl = "ivec3(1, 1, 1)" if ("3D" in stype or "Array" in stype) else "ivec2(1, 1)"
        elif "Shadow" in stype:
            repl = "1.0f"
        elif stype.startswith("usampler"):
            repl = "uvec4(0u)"
        elif stype.startswith("isampler"):
            repl = "ivec4(0)"
        elif stub_hoffs and stub_hoffs.get(tname) in _OVERFLOW_ONE_STUB_HOFFS:
            repl = "vec4(1.0f)"
        else:
            repl = "vec4(0.0f, 0.0f, 0.0f, 1.0f)"
        out.append(repl)
        pos = k
    return "".join(out)


_LATTE_SAMPLER_DIM_MAP: dict[str, str] = {
    "samplerCubeArray": "samplerCube",
    "isamplerCubeArray": "isamplerCube",
    "usamplerCubeArray": "usamplerCube",
    "samplerCubeArrayShadow": "samplerCubeShadow",
    "sampler1D": "sampler2D",
    "isampler1D": "isampler2D",
    "usampler1D": "usampler2D",
    "sampler1DShadow": "sampler2DShadow",
    "sampler2DMS": "sampler2D",
    "isampler2DMS": "isampler2D",
    "usampler2DMS": "usampler2D",
}

_SAMPLER_DIM_CALL_RE = re.compile(
    r"\b(texture(?:LodOffset|GradOffset|GatherOffset|QueryLod|Lod|Grad|Offset|Gather|Size)?|"
    r"texelFetch(?:Offset)?)\s*\(\s*(t\d+)\s*(?=[,)])"
)


def _split_top_level_args(text: str) -> list[str]:
    """Split a comma-separated GLSL argument list at parenthesis/bracket depth 0."""
    args: list[str] = []
    cur: list[str] = []
    depth = 0
    for ch in text:
        if ch in "([":
            depth += 1
            cur.append(ch)
        elif ch in ")]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def _has_outer_call_parens(expr: str, prefix: str) -> bool:
    """Return True iff `expr` is `prefix...)` with the opening `(` of `prefix` matching the final `)`."""
    if not (expr.startswith(prefix) and expr.endswith(")")):
        return False
    depth = 0
    for idx in range(len(prefix) - 1, len(expr)):
        ch = expr[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx == len(expr) - 1
    return False


def _extract_vec3_from_vec4_expr(expr: str) -> str:
    """Drop the 4th (array-layer) component from a vec4 CubeArray coord expression cleanly."""
    s = expr.strip()
    if _has_outer_call_parens(s, "vec4("):
        v4_args = _split_top_level_args(s[5:-1])
        if len(v4_args) == 4:
            return f"vec3({v4_args[0]}, {v4_args[1]}, {v4_args[2]})"
        if len(v4_args) == 2 and (
            _has_outer_call_parens(v4_args[0], "vec3(")
            or _has_outer_call_parens(v4_args[0], "nn3(")
        ):
            return v4_args[0]
    return f"({s}).xyz"


def _rewrite_sampler_dim_calls(code: str, target_samplers: dict[str, str]) -> str:
    """Rewrite texture*()/texelFetch*()/textureSize() calls for Latte-lowered sampler dimensions."""
    if not code or not target_samplers:
        return code
    out: list[str] = []
    pos = 0
    n = len(code)
    while pos < n:
        m = _SAMPLER_DIM_CALL_RE.search(code, pos)
        if not m:
            out.append(code[pos:])
            break
        fn_name = m.group(1)
        tname = m.group(2)
        if tname not in target_samplers:
            out.append(code[pos : m.end()])
            pos = m.end()
            continue
        open_idx = code.find("(", m.start())
        depth = 1
        k = open_idx + 1
        while k < n and depth > 0:
            ch = code[k]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            k += 1
        if depth != 0:
            out.append(code[pos : m.end()])
            pos = m.end()
            continue

        all_args = _split_top_level_args(code[open_idx + 1 : k - 1])
        if not all_args or all_args[0] != tname:
            out.append(code[pos : k])
            pos = k
            continue

        orig_stype = target_samplers[tname]
        rest = [_rewrite_sampler_dim_calls(a, target_samplers) for a in all_args[1:]]
        repl: str | None = None

        if orig_stype in ("samplerCubeArray", "isamplerCubeArray", "usamplerCubeArray"):
            if fn_name == "textureSize" and len(rest) == 1:
                repl = f"ivec3(textureSize({tname}, {rest[0]}), 1)"
            elif fn_name in ("texture", "textureLod", "textureGrad", "textureGather", "textureQueryLod") and len(rest) >= 1:
                c3 = _extract_vec3_from_vec4_expr(rest[0])
                repl = f"{fn_name}({tname}, {', '.join([c3] + rest[1:])})"
        elif orig_stype == "samplerCubeArrayShadow":
            if fn_name == "textureSize" and len(rest) == 1:
                repl = f"ivec3(textureSize({tname}, {rest[0]}), 1)"
            elif fn_name == "texture" and len(rest) == 2:
                c3 = _extract_vec3_from_vec4_expr(rest[0])
                repl = f"texture({tname}, vec4({c3}, {rest[1]}))"
            elif fn_name == "texture" and len(rest) == 3:
                c3 = _extract_vec3_from_vec4_expr(rest[0])
                repl = f"texture({tname}, vec4({c3}, {rest[1]}), {rest[2]})"
            elif fn_name in ("textureLod", "textureGrad") and len(rest) >= 2:
                c3 = _extract_vec3_from_vec4_expr(rest[0])
                repl = f"texture({tname}, vec4({c3}, {rest[1]}))"
            elif fn_name == "textureGather" and len(rest) == 2:
                c3 = _extract_vec3_from_vec4_expr(rest[0])
                repl = f"textureGather({tname}, {c3}, {rest[1]})"
        elif orig_stype in ("sampler1D", "isampler1D", "usampler1D"):
            if fn_name == "textureSize" and len(rest) == 1:
                repl = f"textureSize({tname}, {rest[0]}).x"
            elif fn_name in ("texture", "textureLod", "textureQueryLod") and len(rest) >= 1:
                repl = f"{fn_name}({tname}, {', '.join([f'vec2({rest[0]}, 0.5)'] + rest[1:])})"
            elif fn_name == "textureGrad" and len(rest) == 3:
                repl = f"textureGrad({tname}, vec2({rest[0]}, 0.5), vec2({rest[1]}, 0.0), vec2({rest[2]}, 0.0))"
            elif fn_name == "textureOffset" and len(rest) >= 2:
                tail_s = "".join(f", {a}" for a in rest[2:])
                repl = f"textureOffset({tname}, vec2({rest[0]}, 0.5), ivec2({rest[1]}, 0){tail_s})"
            elif fn_name == "textureLodOffset" and len(rest) == 3:
                repl = f"textureLodOffset({tname}, vec2({rest[0]}, 0.5), {rest[1]}, ivec2({rest[2]}, 0))"
            elif fn_name == "textureGradOffset" and len(rest) == 4:
                repl = (
                    f"textureGradOffset({tname}, vec2({rest[0]}, 0.5), "
                    f"vec2({rest[1]}, 0.0), vec2({rest[2]}, 0.0), ivec2({rest[3]}, 0))"
                )
            elif fn_name == "texelFetch" and len(rest) == 2:
                repl = f"texelFetch({tname}, ivec2({rest[0]}, 0), {rest[1]})"
            elif fn_name == "texelFetchOffset" and len(rest) == 3:
                repl = f"texelFetchOffset({tname}, ivec2({rest[0]}, 0), {rest[1]}, ivec2({rest[2]}, 0))"
        elif orig_stype == "sampler1DShadow":
            if fn_name == "textureSize" and len(rest) == 1:
                repl = f"textureSize({tname}, {rest[0]}).x"
            elif fn_name in ("texture", "textureLod") and len(rest) >= 1:
                c3 = f"vec3(({rest[0]}).x, 0.5, ({rest[0]}).z)"
                repl = f"{fn_name}({tname}, {', '.join([c3] + rest[1:])})"
            elif fn_name == "textureGrad" and len(rest) == 3:
                c3 = f"vec3(({rest[0]}).x, 0.5, ({rest[0]}).z)"
                repl = f"textureGrad({tname}, {c3}, vec2({rest[1]}, 0.0), vec2({rest[2]}, 0.0))"
            elif fn_name == "textureOffset" and len(rest) >= 2:
                c3 = f"vec3(({rest[0]}).x, 0.5, ({rest[0]}).z)"
                tail_s = "".join(f", {a}" for a in rest[2:])
                repl = f"textureOffset({tname}, {c3}, ivec2({rest[1]}, 0){tail_s})"
            elif fn_name == "textureLodOffset" and len(rest) == 3:
                c3 = f"vec3(({rest[0]}).x, 0.5, ({rest[0]}).z)"
                repl = f"textureLodOffset({tname}, {c3}, {rest[1]}, ivec2({rest[2]}, 0))"
            elif fn_name == "textureGradOffset" and len(rest) == 4:
                c3 = f"vec3(({rest[0]}).x, 0.5, ({rest[0]}).z)"
                repl = (
                    f"textureGradOffset({tname}, {c3}, "
                    f"vec2({rest[1]}, 0.0), vec2({rest[2]}, 0.0), ivec2({rest[3]}, 0))"
                )
        elif orig_stype in ("sampler2DMS", "isampler2DMS", "usampler2DMS"):
            if fn_name == "textureSize" and len(rest) == 0:
                repl = f"textureSize({tname}, 0)"
            elif fn_name == "texelFetch" and len(rest) == 2:
                repl = f"texelFetch({tname}, {rest[0]}, 0)"
            elif fn_name == "texelFetchOffset" and len(rest) == 3:
                repl = f"texelFetchOffset({tname}, {rest[0]}, 0, {rest[2]})"

        out.append(code[pos : m.start()])
        if repl is not None:
            out.append(repl)
        else:
            out.append(f"{fn_name}({', '.join([tname] + rest)})")
        pos = k
    return "".join(out)


def _lower_latte_sampler_dims(
    pre_part: str,
    main_part: str,
    sampler_types: dict[str, str],
    stub_samplers: dict[str, str],
) -> tuple[str, str, dict[str, int]]:
    """Lower unsupported Latte GX2 sampler dimensions paired 1:1 with gx2_textures.c:
      1) samplerCubeArray[Shadow] -> samplerCube[Shadow] (Latte has no native CubeArray dim)
      2) sampler1D[Shadow]        -> sampler2D[Shadow]   (1D promoted to Nx1 2D texture)
      3) sampler2DMS              -> sampler2D           (MSAA resolved to 1x 2D texture, lod 0)
    """
    target_samplers = {
        tname: stype
        for tname, stype in sampler_types.items()
        if stype in _LATTE_SAMPLER_DIM_MAP and tname not in stub_samplers
    }
    if not target_samplers:
        return pre_part, main_part, {}

    counts = {"cubearray": 0, "1d": 0, "2dms": 0}
    new_pre = pre_part
    for tname, orig_stype in target_samplers.items():
        new_stype = _LATTE_SAMPLER_DIM_MAP[orig_stype]
        if "CubeArray" in orig_stype:
            counts["cubearray"] += 1
        elif "1D" in orig_stype:
            counts["1d"] += 1
        elif "2DMS" in orig_stype:
            counts["2dms"] += 1
        new_pre = re.sub(
            rf"(layout\([^)]+\)\s*uniform\s+){re.escape(orig_stype)}(\s+{re.escape(tname)}\s*;)",
            rf"\g<1>{new_stype}\2",
            new_pre,
        )

    new_pre = _rewrite_sampler_dim_calls(new_pre, target_samplers)
    new_main = _rewrite_sampler_dim_calls(main_part, target_samplers) if main_part else main_part
    return new_pre, new_main, {k: v for k, v in counts.items() if v > 0}


def _transform_lmem_for_r600(src: str, mode: str, n: int) -> str:
    """Pack `uint lmem[256]` into `uvec4 lmem[n]` (4x denser R600 GPRs) or shrink `uint lmem[n]`."""
    if "uint lmem[256]" not in src:
        return src
    if mode == "uvec4":
        n_words = n * 4
        out = re.sub(
            r"uint lmem\[256\]; for \(int li_ = 0; li_ < 256; li_\+\+\) lmem\[li_\] = 0u;",
            f"uvec4 lmem[{n}]; for (int li_ = 0; li_ < {n}; li_++) lmem[li_] = uvec4(0u);",
            src,
        )
        out = re.sub(
            r"lmem\[([^\]]+) & 255u\]",
            rf"lmem[((\1) & {n_words - 1}u) >> 2u][(\1) & 3u]",
            out,
        )
        return out
    mask = n - 1
    out = src.replace(
        "uint lmem[256]; for (int li_ = 0; li_ < 256; li_++)",
        f"uint lmem[{n}]; for (int li_ = 0; li_ < {n}; li_++)",
    )
    out = out.replace("& 255u]", f"& {mask}u]")
    return out


def sanitize_glsl_stage(
    src: str,
    stage: str,
    meta: dict,
    extra_tex_cbufs: set[int] | None = None,
    cb1_bytes: bytes | None = None,
    enable_opts: bool = True,
    dual_bind_cbuf: bool = False,
    shader_hash: str = "",
    pcf_mode: str = "diag4_er",
) -> tuple[str, dict]:
    """Sanitize Maxwell GLSL 460 into CafeGLSL 1.0.0-rc1 compatible GLSL 420 core + R600 Opts 1-6."""
    opt_stats = {
        "cb1_folded": 0,
        "cb1_dropped": False,
        "uvs_stripped": 0,
        "uvs_rt_simplified": 0,
        "rscale_dropped": False,
        "cbr_vec_saved": 0,
        "gmr_vec_saved": 0,
        "discard_hoisted": False,
        "pcf_4tap": False,
        "pcf_mode": "",
        "bokeh_12tap": False,
        "ssao_8tap": False,
        "nan_guards_pruned": 0,
        "dual_bind_cbufs": [],
    }

    # Pre-strip multi-line GMem atomic/write blocks BEFORE flatten_forward_dag_switch
    # so `if (p == o) break;` inside GMCAS loops never blocks switch(pc) flattening,
    # and pure GMW store blocks (`texture_pick`, `clear_geometry_culling`) drop cleanly!
    if "uint64_t ga =" in src:
        pre_lines = src.splitlines()
        cleaned = []
        pi = 0
        while pi < len(pre_lines):
            pln = pre_lines[pi]
            pst = pln.strip()
            if "uint64_t ga =" in pst:
                depth = pln.count("{") - pln.count("}")
                pj = pi + 1
                while pj < len(pre_lines) and depth > 0:
                    depth += pre_lines[pj].count("{") - pre_lines[pj].count("}")
                    pj += 1
                block_txt = "\n".join(pre_lines[pi:pj])
                is_gmem_write_blk = ("bool ok =" not in pst) or (
                    any(op in block_txt for op in ("GMW(", "GMAND(", "GMOR(", "GMCAS("))
                    and "GMR(" not in block_txt
                )
                if is_gmem_write_blk:
                    cleaned.append("    /* gmem atomic/write lowered on Latte */")
                    pi = pj
                    continue
            cleaned.append(pln)
            pi += 1
        src = "\n".join(cleaned)

    # Opt 4: Safe foliage `discard;` hoisting (before flatten_forward_dag_switch!)
    if enable_opts and stage == "fs":
        src, hoisted = hoist_early_discard(src)
        opt_stats["discard_hoisted"] = hoisted

    src = flatten_forward_dag_switch(src)
    src = scalarize_cf_stacks(src)

    # Split prelude vs main() body for clean whole-body Opt 1 / Opt 2 / Opt 3 / Opt 5 / Opt 6 transforms
    if "void main()" in src:
        pre_part, main_part = src.split("void main()", 1)
    else:
        pre_part, main_part = src, ""

    # Parse declared sampler types from prelude (for Opt 2 and Opt 5)
    sampler_types: dict[str, str] = {}
    for m_st in re.finditer(r"layout\(set\s*=\s*\d+,\s*binding\s*=\s*\d+\)\s*uniform\s+(\w+)\s+(t\d+);", pre_part):
        sampler_types[m_st.group(2)] = m_st.group(1)
    shadow_samplers = {t for t, st in sampler_types.items() if st == "sampler2DShadow"}
    shadow_no_lod_samplers = {
        t for t, st in sampler_types.items() if st in ("sampler2DArrayShadow", "samplerCubeShadow")
    }

    # Opt 1: Offline CB1 constant folding (before Opt 3 & Opt 5 so cb1[0][3] = -1/9 is already folded!)
    cb1_still_needed = True
    if enable_opts and cb1_bytes and main_part:
        main_part, cb1_folds, cb1_still_needed = fold_cb1_in_body(main_part, cb1_bytes)
        opt_stats["cb1_folded"] = cb1_folds
        opt_stats["cb1_dropped"] = (cb1_folds > 0 and not cb1_still_needed)

    # Opt 5: 4-tap diamond/rotated PCF shadow filter (on exact 9-tap 1/9 shadow averages)
    if enable_opts and stage == "fs" and shadow_samplers and main_part:
        main_part, pcf_ok = optimize_9tap_shadow_pcf(main_part, shadow_samplers, pcf_mode=pcf_mode)
        opt_stats["pcf_4tap"] = pcf_ok
        if pcf_ok:
            opt_stats["pcf_mode"] = pcf_mode

    # Opt 5b/5c: Hash-targeted tap decimation for heaviest post-FX shaders (20-tap bokeh -> 12-tap, 12-tap SSAO -> 8-tap)
    if enable_opts and stage == "fs" and shader_hash and main_part:
        main_part, bokeh_ok = optimize_20tap_bokeh_dof(main_part, shader_hash)
        opt_stats["bokeh_12tap"] = bokeh_ok
        main_part, ssao_ok = optimize_12tap_ssao(main_part, shader_hash)
        opt_stats["ssao_8tap"] = ssao_ok

    # Opt 2: Strip uvs() on provably non-RT samplers, simplify screen-space RT uvs() to branchless uvs_rt(),
    # and cancel exact `vN[c] * gl_FragCoord.w * (1/gl_FragCoord.w)` IPA identity!
    if enable_opts and stage == "fs" and main_part:
        main_part, uvs_strip, uvs_rt = optimize_uvs_and_ipa_in_body(
            main_part,
            sampler_types,
            has_noperspective=("noperspective " in pre_part),
        )
        opt_stats["uvs_stripped"] = uvs_strip
        opt_stats["uvs_rt_simplified"] = uvs_rt

    # Bug #2 fix: Inject VS RScale (`uniform RScale { vec4 rscale[17]; };` + `uvs(uv, rscale[slot + 1])`)
    # for vertex-shader 2D texture lookups (e.g., Bell_Twinkle depth-flare VS under DRS).
    if stage == "vs" and main_part and sampler_types:
        main_part, vs_rscale_wrapped = inject_vs_rscale_in_body(main_part, sampler_types)
        opt_stats["vs_rscale_wrapped"] = vs_rscale_wrapped
        if vs_rscale_wrapped > 0 and "uniform RScale" not in pre_part:
            rs_decl = "layout(std140, set = 0, binding = 18) uniform RScale { vec4 rscale[17]; };\n"
            if "vec2 uvs(" not in pre_part:
                rs_decl = "vec2 uvs(vec2 uv, vec4 s) { return uv; }\n" + rs_decl
            m_first_tex = re.search(
                r"^layout\(set\s*=\s*\d+,\s*binding\s*=\s*\d+\)\s*uniform\s+\w+\s+t\d+;",
                pre_part,
                re.M,
            )
            if m_first_tex:
                pre_part = pre_part[: m_first_tex.start()] + rs_decl + pre_part[m_first_tex.start() :]
            else:
                pre_part = pre_part + ("\n" if pre_part and not pre_part.endswith("\n") else "") + rs_decl

    # Lower 4-cascade CSM shadow matrix `cbr(cb4, (VAR) + 672..732u)` to branchless KCache select
    # so cb4 stays in fast KCache (0 texture units, 0 VFETCH RID:129, -9..12 GPRs per material PS).
    csm4_lowered = False
    if stage == "fs" and main_part:
        main_part, csm4_lowered = _try_lower_csm4_cb4(main_part)

    # Rewrite unsigned `<`/`<=`/`>`/`>=` predicate comparisons so CafeGLSL never emits
    # Cemu 2.6-unsupported R600 OP2 `PRED_SETGT_UINT` (0x1E) or `PRED_SETGE_UINT` (0x1F).
    if main_part:
        main_part, uint_cmp_rewrites = _sanitize_cemu_uint_pred_cmps(main_part)
        if uint_cmp_rewrites:
            opt_stats["cemu_uint_pred_cmps_rewritten"] = uint_cmp_rewrites

    # Pre-scan body for dynamically indexed cbufs (cbr(cbK, ...)) to route via usampler2D texelFetch
    # (prevents R700 GPU hang from CafeGLSL VFETCH RID:128..159 on dynamic UBO loads).
    dyn_cbufs = {int(m) for m in re.findall(r"\bcbr\(cb(\d+)\s*,", main_part)}
    static_cbufs = {int(m) for m in re.findall(r"\bcb(\d+)\[\d+\]", main_part)}
    if extra_tex_cbufs:
        dyn_cbufs |= set(extra_tex_cbufs)

    # Enforce Wii U Latte GX2's 16 hardware texture units (0..15, SHADER_PAK_MAX_TEX == 16):
    # reserve units for any remaining dynamic-cbuf usampler2Ds (and fallback FS `fsgmem_tex`) first
    # to prevent VFETCH hangs, and stub any overflow regular samplers beyond unit 15.
    declared_samplers = [
        (m_st.group(2), m_st.group(1))
        for m_st in re.finditer(r"layout\(set\s*=\s*\d+,\s*binding\s*=\s*\d+\)\s*uniform\s+(\w+)\s+(t\d+);", pre_part)
    ]
    declared_cb_slots = [
        int(_m_cb.group(1))
        for _m_cb in re.finditer(
            r"^layout\(std140,\s*set\s*=\s*\d+,\s*binding\s*=\s*(\d+)\)\s*uniform\s+CB\d+\s*\{\s*uvec4\s+cb\d+\[\d+\];\s*\};$",
            pre_part,
            re.M,
        )
        if not (enable_opts and int(_m_cb.group(1)) == 1 and not cb1_still_needed)
    ]

    # Bug A fix: Lower Fragment-Shader GMem SSBO reads (`GMR(...)`) to:
    #  1) Static KCache UBO `FsGMem` (`fs_cbuf_map[17] = ubo_bind`, 0..13) when ALL reads resolve to
    #     compile-time constant `(slot, byte_off <= 508)` and a PS UBO slot (< 14) is available.
    #     Uses ZERO texture units and ZERO dynamic VFETCH!
    #  2) Fallback `usampler2D fsgmem_tex` (`fs_cbuf_map[17] = 0x80 | tb`) for offsets >= 512 B or
    #     dynamic offsets when a PS texture unit (< 16) is available.
    fs_gmem_mode = "none"  # "none" | "ubo" | "tex"
    if stage == "fs" and "buffer GMem {" in pre_part and main_part and "GMR(" in main_part:
        n_static_cb_ubos = sum(1 for _slot in declared_cb_slots if _slot not in dyn_cbufs)
        rscale_est = 1 if ("uniform RScale" in pre_part and "rscale[" in main_part) else 0
        if n_static_cb_ubos + rscale_est + 1 <= 14:
            folded_main, folded_ok, fg_info = _try_lower_fs_gmem_static(main_part)
            if folded_ok:
                main_part = folded_main
                fs_gmem_mode = "ubo"
                opt_stats["fs_gmem_mode"] = "ubo"
                opt_stats["fs_gmem_info"] = fg_info
        if fs_gmem_mode == "none":
            fs_gmem_mode = "tex"
            opt_stats["fs_gmem_mode"] = "tex"

    n_dyn_need = sum(1 for _slot in declared_cb_slots if _slot in dyn_cbufs) + (1 if fs_gmem_mode == "tex" else 0)
    max_regular_tex = max(0, 16 - n_dyn_need)
    stub_samplers: dict[str, str] = {}
    fs_sampler_slot_remap: dict[int, int] = {}  # orig tslot -> ShaderPakEntry fs_tex_map/handle slot (0..15)
    if len(declared_samplers) > max_regular_tex:
        kept_indices = list(range(max_regular_tex))
        meta_hoff_by_slot = {
            int(t["slot"]): int(t.get("handle_offset", 0)) for t in meta.get("textures", [])
        }
        if stage == "fs" and max_regular_tex > 0:
            # Bug B / Deferred LightPrePass protection: NEVER drop `samplerCube` (`gsys_cube_map`, cb2+0x68),
            # screen-space indirect fill (`cb2+0x80`, added to PIX1), OR `gsys_light_prepass`
            # (`cTex_DeferredLightPrePass`, cb2+0x108, sampler2DArray) as an overflow sampler when a
            # lower-impact `sampler2D` occupies a kept slot < max_regular_tex.
            # Protected deferred/lighting samplers never displaced when rescuing overflow samplers:
            # 0x20=albedo, 0x28=normal, 0x48/0x58=depth, 0x50=shadow, 0x68=cubemap, 0x80=indirect_fill,
            # 0x100=deferred_aux, 0x108=light_prepass
            _PROTECTED_HOFFS = {0x20, 0x28, 0x48, 0x50, 0x58, 0x68, 0x80, 0x100, 0x108}
            for ov_idx in range(max_regular_tex, len(declared_samplers)):
                _ov_name, _ov_type = declared_samplers[ov_idx]
                _ov_slot = int(_ov_name[1:])
                _ov_hoff = meta_hoff_by_slot.get(_ov_slot, 0)
                is_priority = (
                    (_ov_type in ("samplerCube", "samplerCubeArray"))
                    or (_ov_hoff == 0x68)
                    or (_ov_hoff == 0x80)
                    or (_ov_hoff == 0x108)
                )
                if not is_priority:
                    continue
                victim_pos = None
                for k_pos in range(len(kept_indices) - 1, -1, -1):
                    _k_idx = kept_indices[k_pos]
                    if _k_idx >= max_regular_tex:
                        continue  # already replaced by an earlier rescued sampler
                    _k_name, _k_type = declared_samplers[_k_idx]
                    _k_slot = int(_k_name[1:])
                    _k_hoff = meta_hoff_by_slot.get(_k_slot, 0)
                    if _k_type == "sampler2D" and _k_hoff not in _PROTECTED_HOFFS:
                        victim_pos = k_pos
                        break
                if victim_pos is None:
                    for k_pos in range(len(kept_indices) - 1, -1, -1):
                        _k_idx = kept_indices[k_pos]
                        if _k_idx >= max_regular_tex:
                            continue
                        _k_name, _k_type = declared_samplers[_k_idx]
                        _k_slot = int(_k_name[1:])
                        _k_hoff = meta_hoff_by_slot.get(_k_slot, 0)
                        if _k_type == "sampler2D" and _k_hoff not in (0x68, 0x80, 0x108):
                            victim_pos = k_pos
                            break
                if victim_pos is not None:
                    _k_idx = kept_indices[victim_pos]
                    _k_slot = int(declared_samplers[_k_idx][0][1:])
                    kept_indices[victim_pos] = ov_idx
                    if _ov_slot >= 16 and 0 <= _k_slot < 16:
                        fs_sampler_slot_remap[_ov_slot] = _k_slot
        kept_set = set(kept_indices)
        stub_hoffs: dict[str, int] = {}
        for _s_idx, (_tname, _stype) in enumerate(declared_samplers):
            if _s_idx not in kept_set:
                stub_samplers[_tname] = _stype
                stub_hoffs[_tname] = meta_hoff_by_slot.get(int(_tname[1:]), 0)
        if main_part:
            main_part = _stub_overflow_samplers_in_body(main_part, stub_samplers, stub_hoffs)
            # Remap `rscale[orig_slot + 1]` -> `rscale[entry_slot + 1]` for any rescued overflow sampler
            # (orig_slot >= 16 -> entry_slot 0..15) so runtime `get_rscale_ubo_for_prog()` DRS scales match!
            for _orig_sl, _entry_sl in fs_sampler_slot_remap.items():
                main_part = re.sub(
                    rf"\brscale\[{_orig_sl + 1}\]",
                    f"rscale[{_entry_sl + 1}]",
                    main_part,
                )
    n_regular_tex = min(len(declared_samplers), max_regular_tex)

    # Audit A3: Lower Latte-unsupported sampler dimensions (CubeArray -> Cube, 1D -> 2D, 2DMS -> 2D)
    # paired 1:1 with runtime/nvn/gx2/gx2_textures.c (after Opt 2 / VS RScale / overflow stubbing so
    # promoted 1D/2DMS samplers are never mistaken for DRS-scaled 2D render targets).
    pre_part, main_part, lowered_dim_counts = _lower_latte_sampler_dims(
        pre_part, main_part, sampler_types, stub_samplers
    )
    if lowered_dim_counts:
        opt_stats["lowered_sampler_dims"] = lowered_dim_counts

    # Determine EXACT subset of dyn_cbufs that will actually fit in texture slots [n_regular_tex..15]
    # so Opt 3 only emits `_cbl_cbK(...)` for cbufs that are guaranteed to have `_cbl_cbK` declared!
    will_lower_dyn_cbufs: set[int] = set()
    _sim_aux = n_regular_tex
    for _slot in declared_cb_slots:
        if _slot in dyn_cbufs and _sim_aux < 16:
            will_lower_dyn_cbufs.add(_slot)
            _sim_aux += 1

    # Opt 3: Vectorize aligned same-base cbr(cbK, ...) calls into uvec4 _cbl_cbK(...) + cache repeated static cbK[Q]
    if enable_opts and will_lower_dyn_cbufs and main_part:
        main_part, cbr_saved = vectorize_cbr_in_body(main_part, will_lower_dyn_cbufs)
        opt_stats["cbr_vec_saved"] = cbr_saved

    # Opt 3c: Vectorize Maxwell LDG.E.128 / LDG.E.64 GMR(...) sequences into single uvec4 _gml(...) texelFetch
    # (for VS gmem_tex and fallback FS fsgmem_tex; static KCache FsGMem already lowered GMR directly)
    if enable_opts and (stage == "vs" or fs_gmem_mode == "tex") and "buffer GMem {" in pre_part and main_part:
        main_part, gmr_saved = vectorize_gmr_in_body(main_part)
        opt_stats["gmr_vec_saved"] = gmr_saved

    # Lower Maxwell FS quad-derivative pattern (subgroupShuffleXor + fswzadd -> GLSL 420 dFdx/dFdy)
    # Used by BAHS shaders such as agl_technique_pfx/vdm and agl_technique_proc/ocean_caustics.
    if stage == "fs" and "subgroupShuffleXor(" in main_part and "fswzadd(" in main_part:
        _shfl_re = re.compile(r"^(\s*)(r\d+)\s*=\s*subgroupShuffleXor\((r\d+),\s*uint\(([12])u\)\);$")
        _fswz_re = re.compile(
            r"fswzadd\(as_f\((r\d+)\),\s*as_f\((r\d+)\),\s*(0x(?:99|66|a5|5a))u,\s*gl_SubgroupInvocationID\)"
        )
        _shfl_lines = main_part.splitlines()
        _shfl_all_ok = True
        for _sl in _shfl_lines:
            if "subgroupShuffleXor(" in _sl and not _shfl_re.match(_sl):
                _shfl_all_ok = False
                break
        if _shfl_all_ok:
            _new_sl = []
            for _sl in _shfl_lines:
                _m = _shfl_re.match(_sl)
                if _m:
                    _ind, _rd, _rs, _xor = _m.groups()
                    _df = "dFdx" if _xor == "1" else "dFdy"
                    _new_sl.append(f"{_ind}{_rd} = as_u({_df}(as_f({_rs})));")
                    continue
                if "fswzadd(" in _sl:
                    def _repl_fswz(m):
                        _rd, _rs, _swz = m.groups()
                        if _swz in ("0x99", "0xa5"):
                            return f"(-as_f({_rd}))"
                        return f"(as_f({_rd}))"
                    _sl = _fswz_re.sub(_repl_fswz, _sl)
                _new_sl.append(_sl)
            main_part = "\n".join(_new_sl)

    # Opt 6: Prune unnecessary NaN/Inf guards on provably-safe expressions (restores clean Latte ALU codegen)
    opt6_ran = False
    if enable_opts and main_part:
        has_color_write = bool(re.search(r"\bc[0-7]\[[0-3]\]\s*=", main_part))
        has_mrt_write = bool(re.search(r"\bc[1-7]\[[0-3]\]\s*=", main_part))
        omap_has_color = (meta.get("omap_target", 0xF) & 0xFFFF) != 0
        has_non2d_sampler = any(st not in ("sampler2D", "sampler2DArray") for st in sampler_types.values())
        is_ui_2d_shader = (
            not has_mrt_write
            and len(sampler_types) <= 2
            and not has_non2d_sampler
            and len(main_part.splitlines()) < 180
        )
        skip_sanitize_c0 = (stage == "fs") and (not has_color_write or not omap_has_color or is_ui_2d_shader)
        main_part, nan_pruned = prune_latte_nan_guards_in_body(
            main_part,
            stage=stage,
            shader_hash=shader_hash,
            skip_sanitize_c0=skip_sanitize_c0,
            stats_out=opt_stats,
        )
        opt_stats["nan_guards_pruned"] = nan_pruned
        opt6_ran = True
    else:
        opt_stats["nan_guards_pruned"] = 0
        opt_stats["rcp_pruned"] = 0
        opt_stats["c0_san_skipped"] = 0

    # Reassemble src for line-by-line GLSL 420 sanitization
    rscale_still_needed = ("rscale[" in main_part)
    if enable_opts and stage == "fs" and "uniform RScale" in pre_part and not rscale_still_needed:
        opt_stats["rscale_dropped"] = True

    src = pre_part + ("void main()" + main_part if main_part else "")
    lines = src.splitlines()
    out_lines = []
    cbuf_map = [SHADER_PAK_BIND_NONE] * 18
    tex_map = [SHADER_PAK_BIND_NONE] * 16
    next_ubo = 0
    next_tex = 0
    rscale_bind = SHADER_PAK_BIND_NONE
    gmem_bind = SHADER_PAK_BIND_NONE

    lowered_dyn_cbufs: set[int] = set()
    dual_bound_cbufs: dict[int, int] = {}  # hw_slot -> ubo_bind (only when dual_bind_cbuf=True)
    # Regular textures (capped to <= max_regular_tex <= 16) get bindings 0..n_regular_tex-1,
    # and dynamic cbufs / VS gmem get n_regular_tex..15.
    next_aux_tex = n_regular_tex

    in_main = False
    skip_recolour = False
    recolour_depth = 0
    inserted_polyfills = False
    declared_outs = {}  # loc -> (line_idx, name)
    declared_ins = {}   # loc -> (line_idx, name, interp)

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        # 1. Version & Vulkan-only extensions
        if stripped.startswith("#version "):
            out_lines.append("#version 420 core")
            if csm4_lowered:
                # Branchless, Cemu-safe 4-cascade select using equality only (0 unsigned `<`/`>`,
                # preventing CafeGLSL from emitting Cemu-unsupported OP2 0x1E `PRED_SETGT_UINT`
                # and eliminating 24..48 CF `ELSE` branches per CSM4 fragment shader).
                out_lines.append(
                    "uint _csm4(uint ci, uint v0, uint v1, uint v2, uint v3) { "
                    "uint r = (ci == 2u) ? v2 : v3; r = (ci == 1u) ? v1 : r; return (ci == 0u) ? v0 : r; }"
                )
                out_lines.append(
                    "#define _CSM4(ci, q, c) _csm4((ci), cb4[(q)][(c)], cb4[(q) + 4u][(c)], cb4[(q) + 8u][(c)], cb4[(q) + 12u][(c)])"
                )
            i += 1
            continue
        if stripped.startswith("#extension "):
            i += 1
            continue

        # 2. Preserve isnan-safe saturate/fmin/fmax/uvs helpers (Audit 6a: per-axis s.x/s.y < 0.999f bypass
        # works cleanly with both s.zw=1.0 and s.zw=1e6 at 100% DRS without clamping tiled gl_FragCoord UVs!)
        if not in_main:
            if stripped.startswith("vec2 uvs(vec2 uv, vec4 s)"):
                out_lines.append(
                    "vec2 uvs(vec2 uv, vec4 s) { vec2 u = mix(uv, vec2(0.0f), isnan(uv)); "
                    "return vec2(s.x < 0.999f ? min(u.x * s.x, s.z) : u.x, s.y < 0.999f ? min(u.y * s.y, s.w) : u.y); }"
                )
                if enable_opts:
                    out_lines.append("vec2 uvs_rt(vec2 uv, vec4 s) { return min(uv * s.xy, s.zw); }")
                i += 1
                continue

        if stripped.startswith("uint clz(uint v)"):
            if not inserted_polyfills:
                out_lines.extend(LATTE_POLYFILLS.strip().splitlines())
                inserted_polyfills = True
            out_lines.append("uint clz(uint v) { return _latte_clz(v); }")
            i += 1
            continue
        if stripped.startswith("uint popcount(uint v)"):
            out_lines.append("uint popcount(uint v) { return _latte_popcount(v); }")
            i += 1
            continue

        # 2b. Rewrite `int tlevelsN() { return textureQueryLevels(tN); }` and stubbed `tsizeN` header helpers
        if not in_main and stub_samplers and stripped.startswith("ivec3 tsize"):
            m_tsz = re.match(r"^ivec3\s+tsize(\d+)\(", stripped)
            if m_tsz and f"t{m_tsz.group(1)}" in stub_samplers:
                out_lines.append(f"ivec3 tsize{m_tsz.group(1)}(int l) {{ return ivec3(1, 1, 1); }}")
                i += 1
                continue
        if not in_main and "textureQueryLevels(" in stripped:
            if not inserted_polyfills:
                out_lines.extend(LATTE_POLYFILLS.strip().splitlines())
                inserted_polyfills = True
            out_lines.append(re.sub(r"\btextureQueryLevels\(t(\d+)\)", r"_latte_tex_levels(tsize\1(0))", line))
            i += 1
            continue

        # 3. Strip Tint UBO (binding = 19)
        if "uniform Tint {" in stripped:
            i += 1
            continue

        # 4. Remap CB<k> UBOs sequentially to binding = 0..N-1, or usampler2D if dynamically indexed
        m_cb = re.match(
            r"^layout\(std140,\s*set\s*=\s*\d+,\s*binding\s*=\s*(\d+)\)\s*uniform\s+(CB\d+)\s*\{\s*uvec4\s+(cb\d+)\[(\d+)\];\s*\};$",
            stripped,
        )
        if m_cb:
            hw_slot = int(m_cb.group(1))
            blk_name = m_cb.group(2)
            var_name = m_cb.group(3)
            arr_len = min(int(m_cb.group(4)), 4096)
            # Opt 1: Drop CB1 declaration completely when all static cb1 reads were folded offline!
            if enable_opts and hw_slot == 1 and not cb1_still_needed:
                i += 1
                continue
            if hw_slot in dyn_cbufs and next_aux_tex < 16:
                lowered_dyn_cbufs.add(hw_slot)
                tb = next_aux_tex
                next_aux_tex += 1
                if 0 <= hw_slot < 18:
                    cbuf_map[hw_slot] = SHADER_PAK_BIND_TEX_FLAG | tb
                out_lines.append(f"layout(binding = {tb}) uniform usampler2D {var_name}_tex;")
                out_lines.append(
                    f"uvec4 _cbl_{var_name}(uint q) {{ q = min(q, {arr_len - 1}u); "
                    f"return texelFetch({var_name}_tex, ivec2(int(q & 255u), int(q >> 8u)), 0); }}"
                )
                out_lines.append(
                    f"uint _cbr_{var_name}(uint off) {{ "
                    f"uvec4 v = _cbl_{var_name}(off >> 4u); return v[(off >> 2u) & 3u]; }}"
                )
                # Optional Opt 3 dual-bind: keep static cbK[const] reads on KCache UBO when enabled
                if dual_bind_cbuf and hw_slot in static_cbufs and next_ubo < 12:
                    b = next_ubo
                    next_ubo += 1
                    dual_bound_cbufs[hw_slot] = b
                    opt_stats["dual_bind_cbufs"].append((hw_slot, b, tb))
                    out_lines.append(
                        f"layout(std140, binding = {b}) uniform {blk_name} {{ uvec4 {var_name}[{arr_len}]; }};"
                    )
            else:
                b = next_ubo
                next_ubo += 1
                if 0 <= hw_slot < 18:
                    cbuf_map[hw_slot] = b
                # Shrink statically-indexed CB4 (which maxwell_cli declared as cb4[4096] before
                # _try_lower_csm4_cb4 eliminated dynamic cbr(cb4,...)) to tight max static index + 1
                # so CafeGLSL does not emit ~145 KiB of dead GX2UniformVar metadata per shader!
                if csm4_lowered and hw_slot == 4 and arr_len > 64:
                    _max_st_cb4 = max(
                        (int(_m) for _m in re.findall(r"\bcb4\[(\d+)\]", main_part)),
                        default=0,
                    )
                    # _CSM4 accesses cb4[(q)+12] with max q == 45 -> index 57
                    arr_len = min(arr_len, max(_max_st_cb4, 57) + 1)
                out_lines.append(f"layout(std140, binding = {b}) uniform {blk_name} {{ uvec4 {var_name}[{arr_len}]; }};")
            i += 1
            continue

        # 5. Remap RScale UBO (binding = 18) — drop cleanly when no rscale[...] remains in main()!
        m_rs = re.match(
            r"^layout\(std140,\s*set\s*=\s*\d+,\s*binding\s*=\s*18\)\s*uniform\s+RScale\s*\{\s*vec4\s+rscale\[(\d+)\];\s*\};$",
            stripped,
        )
        if m_rs:
            if enable_opts and not rscale_still_needed:
                i += 1
                continue
            if stage == "vs" and next_ubo >= 14:
                raise RuntimeError(f"VS RScale UBO overflow (next_ubo={next_ubo} >= 14) for {shader_hash}")
            rscale_bind = next_ubo
            next_ubo += 1
            out_lines.append(f"layout(std140, binding = {rscale_bind}) uniform RScale {{ vec4 rscale[{m_rs.group(1)}]; }};")
            i += 1
            continue

        # 6. Lower GMem SSBO:
        #    - VS: usampler2D `gmem_tex` (`vs_gmem_bind = 0x80 | tb`)
        #    - FS (mode=="ubo"): Static KCache UBO `FsGMem` (`fs_cbuf_map[17] = ubo_bind`, 0..13),
        #      fixed 16-slot x 512 B (8192 B = uvec4[512]) layout -> 0 texture units, 0 VFETCH!
        #    - FS (mode=="tex"): Fallback usampler2D `fsgmem_tex` (`fs_cbuf_map[17] = 0x80 | tb`)
        #      for >=512 B or dynamic offsets when next_aux_tex < 16.
        if "buffer GMem {" in stripped:
            if stage == "fs" and fs_gmem_mode == "ubo":
                assert cbuf_map[17] == SHADER_PAK_BIND_NONE, f"FS {shader_hash} cbuf_map[17] already bound!"
                assert rscale_bind == SHADER_PAK_BIND_NONE, f"FS {shader_hash} RScale appeared before GMem!"
                assert next_ubo < 14, f"FS {shader_hash} FsGMem UBO overflow (next_ubo={next_ubo} >= 14)"
                b = next_ubo
                next_ubo += 1
                cbuf_map[17] = b
                gmem_bind = b
                fg_arr_len = min(FS_GMEM_TOTAL_UVEC4S, int(opt_stats.get("fs_gmem_info", {}).get("max_q", FS_GMEM_TOTAL_UVEC4S - 1)) + 1)
                out_lines.append(
                    f"layout(std140, binding = {b}) uniform FsGMem {{ uvec4 fsgmem[{fg_arr_len}]; }};"
                )
            elif "GMR(" in main_part or "_gml(" in main_part:
                if stage == "vs" and next_aux_tex < 16:
                    tb = next_aux_tex
                    next_aux_tex += 1
                    gmem_bind = SHADER_PAK_BIND_TEX_FLAG | tb
                    out_lines.append(f"layout(binding = {tb}) uniform usampler2D gmem_tex;")
                    out_lines.append(
                        "uvec4 _gml(uint q) { return texelFetch(gmem_tex, ivec2(int(q & 255u), int((q >> 8u) & 255u)), 0); }"
                    )
                    out_lines.append(
                        "uint _gmr(uint i) { uvec4 v = _gml(i >> 2u); return v[i & 3u]; }"
                    )
                elif stage == "fs" and fs_gmem_mode == "tex" and next_aux_tex < 16:
                    assert cbuf_map[17] == SHADER_PAK_BIND_NONE, f"FS {shader_hash} cbuf_map[17] already bound!"
                    tb = next_aux_tex
                    next_aux_tex += 1
                    gmem_bind = SHADER_PAK_BIND_TEX_FLAG | tb
                    cbuf_map[17] = gmem_bind
                    out_lines.append(f"layout(binding = {tb}) uniform usampler2D fsgmem_tex;")
                    out_lines.append(
                        "uvec4 _gml(uint q) { return texelFetch(fsgmem_tex, ivec2(int(q & 255u), int((q >> 8u) & 255u)), 0); }"
                    )
                    out_lines.append(
                        "uint _gmr(uint i) { uvec4 v = _gml(i >> 2u); return v[i & 3u]; }"
                    )
                else:
                    if stage == "fs":
                        opt_stats["fs_gmem_mode"] = "zero_stub"
                    out_lines.append("uvec4 _gml(uint q) { return uvec4(0u); }")
                    out_lines.append("uint _gmr(uint i) { return 0u; }")
            i += 1
            continue
        if stripped == "#define GMR(i) gmem_.w[i]":
            if ("GMR(" in main_part or "_gml(" in main_part) and not (stage == "fs" and fs_gmem_mode == "ubo"):
                out_lines.append("#define GMR(i) _gmr(i)")
            i += 1
            continue
        if (
            stripped.startswith("#define GMW(")
            or stripped.startswith("#define GMAND(")
            or stripped.startswith("#define GMOR(")
            or stripped.startswith("#define GMCAS(")
        ):
            i += 1
            continue

        # 7. Remap combined image samplers sequentially to binding = 0..M-1 (omitting stubbed >16 overflow samplers)
        m_tex = re.match(
            r"^layout\(set\s*=\s*\d+,\s*binding\s*=\s*\d+\)\s*uniform\s+(\w+)\s+(t(\d+));$",
            stripped,
        )
        if m_tex:
            stype = m_tex.group(1)
            tname = m_tex.group(2)
            tslot = int(m_tex.group(3))
            if tname in stub_samplers:
                i += 1
                continue
            b = next_tex
            next_tex += 1
            entry_slot = fs_sampler_slot_remap.get(tslot, tslot)
            if 0 <= entry_slot < 16:
                tex_map[entry_slot] = b
            out_lines.append(f"layout(binding = {b}) uniform {stype} {tname};")
            i += 1
            continue

        # Track VS outs & PS ins
        if not in_main:
            m_vo = re.match(r"^layout\(location\s*=\s*(\d+)\)\s*(flat\s+|noperspective\s+)?out\s+vec4\s+(v\d+);$", stripped)
            if stage == "vs" and m_vo:
                declared_outs[int(m_vo.group(1))] = (len(out_lines), m_vo.group(3))
                out_lines.append(line)
                i += 1
                continue
            m_fi = re.match(r"^layout\(location\s*=\s*(\d+)\)\s*(flat\s+|noperspective\s+)?in\s+vec4\s+(v\d+);$", stripped)
            if stage == "fs" and m_fi:
                declared_ins[int(m_fi.group(1))] = (len(out_lines), m_fi.group(3), m_fi.group(2) or "")
                out_lines.append(line)
                i += 1
                continue

        if stripped.startswith("void main()"):
            in_main = True
            out_lines.append(line)
            i += 1
            continue

        if in_main:
            # Strip ltint + recolour dead branches (never used on Wii U native)
            if "if (ltint[0].w > 0.0f)" in stripped:
                i += 2
                continue
            if "else if (ltint[0].w < 0.0f)" in stripped:
                skip_recolour = True
                recolour_depth = line.count("{") - line.count("}")
                i += 1
                continue
            if skip_recolour:
                recolour_depth += line.count("{") - line.count("}")
                if recolour_depth <= 0:
                    skip_recolour = False
                i += 1
                continue

            # Strip multi-line GMem atomic/write blocks ({ uint64_t ga = ... GMCAS/GMW ... })
            # Latte R700 PS/VS has no global-memory SSBO writes/atomics; these are debug/feedback counters.
            if "uint64_t ga =" in stripped:
                depth = line.count("{") - line.count("}")
                j = i + 1
                while j < len(lines) and depth > 0:
                    depth += lines[j].count("{") - lines[j].count("}")
                    j += 1
                block_txt = "\n".join(lines[i:j])
                is_gmem_write_blk = ("bool ok =" not in stripped) or (
                    any(op in block_txt for op in ("GMW(", "GMAND(", "GMOR(", "GMCAS("))
                    and "GMR(" not in block_txt
                )
                if is_gmem_write_blk:
                    out_lines.append("    /* gmem atomic/write lowered on Latte */")
                    i = j
                    continue

            # Lower GL_KHR_shader_subgroup idioms to GLSL 420 core
            if "subgroup" in line:
                line = re.sub(r"\bsubgroupBallot\(([^)]+)\)\.x\b", r"((\1) ? 1u : 0u)", line)
                line = re.sub(r"\bsubgroupAll\(([^)]+)\)", r"(\1)", line)
                line = re.sub(r"\bsubgroupAny\(([^)]+)\)", r"(\1)", line)
                if "subgroupShuffle(" in line:
                    line = _lower_subgroup_2arg(line, "subgroupShuffle")
                if "subgroupBroadcast(" in line:
                    line = _lower_subgroup_2arg(line, "subgroupBroadcast")
                if "subgroupShuffleXor(" in line:
                    line = _lower_subgroup_2arg(line, "subgroupShuffleXor")

            # Vulkan GLSL -> OpenGL 4.20 built-ins
            line = line.replace("gl_VertexIndex", "gl_VertexID")
            line = line.replace("gl_InstanceIndex", "gl_InstanceID")

            # Rewrite dynamic-cbuf reads (only for cbufs actually lowered to usampler2D!)
            for k in lowered_dyn_cbufs:
                if f"cb{k}" in line:
                    line = re.sub(rf"\bcbr\(cb{k}\s*,", f"_cbr_cb{k}(", line)
                    if k not in dual_bound_cbufs and f"cb{k}[" in line:
                        line = replace_bracket_reads(line, f"cb{k}", f"_cbl_cb{k}")

            # Preserve isnan-safe fmin/fmax wrappers (do not strip to bare min/max)

            # Lower uint64_t / int64_t idioms
            line = lower_int64_line(line)

            # Lower GL_EXT_texture_shadow_lod (`textureLod`/`textureGrad` on sampler2DArrayShadow / samplerCubeShadow)
            # to standard GLSL 420 `texture(tN, coord4)` (CafeGLSL 420 core does not support shadow array LOD overloads).
            if shadow_no_lod_samplers and ("textureLod(" in line or "textureGrad(" in line):
                for fn_name in ("textureLod", "textureGrad"):
                    pos_s = 0
                    while True:
                        m_sl = re.search(rf"\b{fn_name}\((t\d+)\s*,", line[pos_s:])
                        if not m_sl:
                            break
                        abs_s = pos_s + m_sl.start()
                        tname_s = m_sl.group(1)
                        if tname_s not in shadow_no_lod_samplers:
                            pos_s = pos_s + m_sl.end()
                            continue
                        # Find balanced closing paren and split top-level args after `tN,`
                        arg_start = pos_s + m_sl.end()
                        depth = 1
                        k_i = arg_start
                        first_comma = -1
                        while k_i < len(line) and depth > 0:
                            ch = line[k_i]
                            if ch == "(":
                                depth += 1
                            elif ch == ")":
                                depth -= 1
                            elif ch == "," and depth == 1 and first_comma < 0:
                                first_comma = k_i
                            k_i += 1
                        if depth == 0 and first_comma > arg_start:
                            coord_arg = line[arg_start:first_comma].strip()
                            repl = f"texture({tname_s}, {coord_arg})"
                            line = line[:abs_s] + repl + line[k_i:]
                            pos_s = abs_s + len(repl)
                        else:
                            pos_s = pos_s + m_sl.end()

            # TeraScale 2 / Latte R700 NaN/Inf guards & ceil rewrite
            line = re.sub(r"\btextureQueryLevels\(t(\d+)\)", r"_latte_tex_levels(tsize\1(0))", line)
            if not opt6_ran:
                line = re.sub(r"\blog2\(", "_latte_log2(", line)
                line = re.sub(r"\bsqrt\(", "_latte_sqrt(", line)
                line = re.sub(r"\binversesqrt\(", "_latte_inversesqrt(", line)
                line = re.sub(r"\bexp2\(", "_latte_exp2(", line)
            line = re.sub(r"\bceil\(", "_latte_ceil(", line)
            # RC-2: Fallback when Opt 6 is disabled (`--no-opts`): guard all 1.0f / as_f(rN) and c0[0..2].
            # When Opt 6 ran, smart `_latte_rcp` & `_latte_sanitize_c0` pruning was already applied above.
            if stage == "fs" and not opt6_ran:
                if shader_hash in ("3dc339fef00c261e", "7b606b8b6e9c2b48", "b661f2729af2466b"):
                    line = re.sub(r"\(1\.0f\s*/\s*as_f\((r\d+)\)\)", r"_latte_rcp_pos(as_f(\1))", line)
                else:
                    line = re.sub(r"\(1\.0f\s*/\s*as_f\((r\d+)\)\)", r"_latte_rcp(as_f(\1))", line)
                line = re.sub(
                    r"^(\s*c[0-3]\[[012]\]\s*=\s*)(.+);$",
                    r"\1_latte_sanitize_c0(\2);",
                    line,
                )

            # Rewrite exact depth == 1.0f comparison to >= 0.9999f when comparing gl_FragDepth / depth
            if "gl_FragDepth" in line or "gl_FragCoord.z" in line:
                line = re.sub(r"==\s*1\.0f?\b", ">= 0.9999f", line)

            # Replace explicit uint(sum >> 32) / uint(sum) leftovers from multi-line IADD/IADD3/LEA
            line = line.replace("uint(sum >> 32)", "sum.y")
            line = line.replace("uint(sum)", "sum.x")

        out_lines.append(line)
        i += 1

    # Cemu 2.6 Vulkan LatteDecompiler bug: any VS with 0 KCache UBO banks and TEX_LD (op=3)
    # sets hasUniformBlock=0 while emitting bare `uniform vec2 uf_texNScale;` outside any
    # uniform block -> glslang error 'non-opaque uniforms outside a block'.
    # Inject a 1-vec4 dummy UBO at binding 0 (cbuf_map[2] -> gx2_replay binds zero_ubo
    # automatically for k == 2) and touch it in gl_Position.x so CafeGLSL emits a KCache load.
    if stage == "vs" and next_ubo == 0 and (
        len(lowered_dyn_cbufs) > 0
        or gmem_bind != SHADER_PAK_BIND_NONE
        or any("texelFetch(" in l for l in out_lines)
    ):
        main_idx = next((idx for idx, l in enumerate(out_lines) if l.strip().startswith("void main()")), -1)
        end_idx = max((idx for idx, l in enumerate(out_lines) if l.strip() == "}"), default=-1)
        if main_idx >= 0 and end_idx > main_idx:
            out_lines.insert(end_idx, "  gl_Position.x += float(_ufb_guard[0].x) * 1e-30;")
            out_lines.insert(
                main_idx,
                "layout(std140, binding = 0) uniform _LatteUfbGuard { uvec4 _ufb_guard[1]; };",
            )
            cbuf_map[2] = 0
            next_ubo = 1

    refl = {
        "cbuf_map": cbuf_map,
        "tex_map": tex_map,
        "tex_slot_remap": fs_sampler_slot_remap,
        "ubo_count": next_ubo,
        "tex_count": next_tex,
        "aux_tex_count": next_aux_tex - n_regular_tex,
        "rscale_bind": rscale_bind,
        "gmem_bind": gmem_bind,
        "declared_outs": declared_outs,
        "declared_ins": declared_ins,
        "opt_stats": opt_stats,
    }
    return "\n".join(out_lines) + "\n", refl


def match_vs_ps_interface(vs_src: str, vs_refl: dict, ps_src: str, ps_refl: dict) -> tuple[str, str]:
    """Ensure VS outputs and PS inputs match 1:1 with sequential locations 0..K-1."""
    vs_outs = vs_refl["declared_outs"]  # loc -> (line_idx, name)
    ps_ins = ps_refl["declared_ins"]    # loc -> (line_idx, name, interp)

    ps_locs = sorted(ps_ins.keys())
    vs_locs = sorted(vs_outs.keys())

    vs_lines = vs_src.splitlines()
    ps_lines = ps_src.splitlines()

    # Compact locations: every PS input loc gets sequential 0..len(ps_locs)-1
    loc_remap = {old_loc: new_loc for new_loc, old_loc in enumerate(ps_locs)}

    # Rewrite PS input declarations to compacted locations
    for old_loc, new_loc in loc_remap.items():
        lidx, name, interp = ps_ins[old_loc]
        ps_lines[lidx] = f"layout(location = {new_loc}) {interp}in vec4 {name};"

    # Rewrite VS output declarations:
    # - if in loc_remap: remap to new_loc (and match `noperspective ` whenever PS declares it, as CafeGLSL requires)
    # - if NOT read by PS: demote from `out` varying to local variable inside main() so VS emits no orphan EXP PARAM!
    demoted = []
    for old_loc in vs_locs:
        lidx, name = vs_outs[old_loc]
        if old_loc in loc_remap:
            _, _, ps_interp = ps_ins[old_loc]
            vs_interp = "noperspective " if ps_interp.strip() == "noperspective" else ""
            vs_lines[lidx] = f"layout(location = {loc_remap[old_loc]}) {vs_interp}out vec4 {name};"
        else:
            vs_lines[lidx] = f"// demoted unused varying {name}"
            demoted.append(name)

    # For any PS input NOT declared by VS (or any VS output only initialized to constant vec4(0,0,0,1)),
    # touch it with gl_Position.x * 1e-30 at the end of main() so CafeGLSL never dead-strips EXP PARAM
    # (eliminates MoltenVK Error code 3: Fragment input mismatch!).
    missing_in_vs = [old_loc for old_loc in ps_locs if old_loc not in vs_outs]
    main_idx = next((idx for idx, l in enumerate(vs_lines) if l.strip().startswith("void main()")), -1)
    if main_idx >= 0:
        decl_inserts = [
            f"layout(location = {loc_remap[old_loc]}) "
            f"{'noperspective ' if ps_ins[old_loc][2].strip() == 'noperspective' else ''}"
            f"out vec4 v{old_loc};"
            for old_loc in missing_in_vs
        ]
        init_inserts = [f"  vec4 {name} = vec4(0.0, 0.0, 0.0, 1.0);" for name in demoted]
        end_inserts = [f"  v{old_loc} = vec4(0.0, 0.0, 0.0, 1.0) + vec4(gl_Position.x * 1e-30);" for old_loc in missing_in_vs]
        # Keep all PS-expected VS outputs alive across all 4 components so CafeGLSL never dead-strips
        # any varying slot or channel (eliminates MoltenVK Error code 3: Fragment input mismatch!).
        for old_loc in vs_locs:
            if old_loc in loc_remap:
                vname = vs_outs[old_loc][1]
                end_inserts.append(f"  {vname} += vec4(gl_Position.x * 1e-30);")
        if end_inserts:
            end_idx = max(idx for idx, l in enumerate(vs_lines) if l.strip() == "}")
            vs_lines[end_idx:end_idx] = end_inserts
        if init_inserts:
            vs_lines[main_idx + 1 : main_idx + 1] = init_inserts
        if decl_inserts:
            vs_lines[main_idx:main_idx] = decl_inserts

    return "\n".join(vs_lines) + "\n", "\n".join(ps_lines) + "\n"


def compile_one_pair(task: dict) -> dict:
    """Worker: sanitize, compile via CafeGLSL, and run R600 hardware audit/patch."""
    compiler = task["compiler"]
    pair_id = task["pair_id"]
    vs_raw = Path(task["vs_glsl_raw"]).read_text(encoding="utf-8")
    ps_raw = Path(task["ps_glsl_raw"]).read_text(encoding="utf-8")
    enable_opts = task.get("enable_opts", True)
    dual_bind = task.get("dual_bind_cbuf", False)
    vs_cb1 = task.get("vs_cb1_bytes")
    if vs_cb1 is None:
        vs_cb1 = _WORKER_CB1.get(task["vs_hash"])
    ps_cb1 = task.get("ps_cb1_bytes")
    if ps_cb1 is None:
        ps_cb1 = _WORKER_CB1.get(task["fs_hash"])

    vs_clean, vs_refl = sanitize_glsl_stage(
        vs_raw,
        "vs",
        task["vs_meta"],
        cb1_bytes=vs_cb1,
        enable_opts=enable_opts,
        dual_bind_cbuf=dual_bind,
        shader_hash=task["vs_hash"],
    )
    ps_clean, ps_refl = sanitize_glsl_stage(
        ps_raw,
        "fs",
        task["ps_meta"],
        cb1_bytes=ps_cb1,
        enable_opts=enable_opts,
        dual_bind_cbuf=dual_bind,
        shader_hash=task["fs_hash"],
    )
    vs_clean_orig = vs_clean
    vs_clean, ps_clean = match_vs_ps_interface(vs_clean, vs_refl, ps_clean, ps_refl)

    out_dir = Path(task["pair_out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    vs_path = out_dir / f"{pair_id}.vert"
    ps_path = out_dir / f"{pair_id}.frag"
    gsh_path = out_dir / f"{pair_id}.gsh"
    vs_path.write_text(vs_clean, encoding="utf-8")
    ps_path.write_text(ps_clean, encoding="utf-8")

    def run_cafeglsl(vp: Path, pp: Path, gp: Path):
        return subprocess.run(
            [compiler, "-vs", str(vp), "-ps", str(pp), "--uniform-mode", "block", "-v", "-o", str(gp)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=180,
            creationflags=_SUBPROCESS_FLAGS,
        )

    try:
        res = run_cafeglsl(vs_path, ps_path, gsh_path)
    except subprocess.TimeoutExpired:
        return {
            "pair_id": pair_id,
            "ok": False,
            "stage": "compile_timeout",
            "error": "glslcompiler timeout (>180s)",
        }

    disasm = (res.stdout or "") + "\n" + (res.stderr or "")
    raw_gsh = None
    patched_gsh = None
    audit_rep = None
    if res.returncode == 0 and gsh_path.exists():
        raw_gsh = gsh_path.read_bytes()
        patched_gsh, audit_rep = audit_and_patch_gsh(raw_gsh, disasm=disasm, patch=True)
        if patched_gsh != raw_gsh:
            gsh_path.write_bytes(patched_gsh)

    # If `uint lmem[256]` caused R600 MEM_SCRATCH unsupported, register allocation failure,
    # GPR partition violation (vs>80 / ps>128), or oversized >144 KiB .gsh (PAK_GSH_SCRATCH_SIZE),
    # pack lmem 4-wide into `uvec4 lmem[64..16]` (preserving up to all 256 words in 4x fewer R600 GPRs!)
    # or shrink as a last resort.
    max_gsh_bytes = 144 * 1024
    needs_lmem_retry = (
        ("uint lmem[256]" in vs_clean or "uint lmem[256]" in ps_clean)
        and (
            (
                (res.returncode != 0 or not gsh_path.exists())
                and ("resource class not yet supported" in disasm or "Register allocation failed" in disasm)
            )
            or (audit_rep is not None and not audit_rep["ok"] and not audit_rep.get("gpr_partition_ok", True))
            or (patched_gsh is not None and len(patched_gsh) > max_gsh_bytes)
        )
    )
    if needs_lmem_retry:
        for lmem_mode, lmem_n in (
            ("uvec4", 64),
            ("uvec4", 32),
            ("uvec4", 16),
            ("uint", 32),
            ("uvec4", 8),
            ("uint", 16),
        ):
            vs_alt = _transform_lmem_for_r600(vs_clean, lmem_mode, lmem_n)
            ps_alt = _transform_lmem_for_r600(ps_clean, lmem_mode, lmem_n)
            if vs_alt == vs_clean and ps_alt == ps_clean:
                continue
            vs_path.write_text(vs_alt, encoding="utf-8")
            ps_path.write_text(ps_alt, encoding="utf-8")
            _safe_unlink(gsh_path)
            try:
                res = run_cafeglsl(vs_path, ps_path, gsh_path)
                disasm = (res.stdout or "") + "\n" + (res.stderr or "")
            except subprocess.TimeoutExpired:
                break
            if res.returncode == 0 and gsh_path.exists():
                raw_gsh = gsh_path.read_bytes()
                patched_gsh, audit_rep = audit_and_patch_gsh(raw_gsh, disasm=disasm, patch=True)
                if patched_gsh != raw_gsh:
                    gsh_path.write_bytes(patched_gsh)
                if audit_rep["ok"] and len(patched_gsh) <= max_gsh_bytes:
                    break

    if res.returncode != 0 or not gsh_path.exists() or audit_rep is None:
        err_lines = [l.strip() for l in disasm.splitlines() if l.strip()]
        err_msg = " | ".join(err_lines[:4]) if err_lines else f"exit code {res.returncode}"
        return {
            "pair_id": pair_id,
            "ok": False,
            "stage": "cafeglsl",
            "error": err_msg[:300],
            "vs_path": str(vs_path),
            "ps_path": str(ps_path),
        }

    # <=32-GPR 6-wave occupancy pass: if a 4-tap PCF fragment shader sits above the R600 32-GPR
    # wave-occupancy cliff (e.g. 33..38 GPRs), try alternate 4-tap diamond scheduling variants
    # ("diag4", "card4_er", "card4") and keep the lowest-GPR audited result (stopping as soon as <=32).
    if (
        enable_opts
        and audit_rep["ok"]
        and audit_rep["ps_gprs"] > 32
        and ps_refl.get("opt_stats", {}).get("pcf_4tap")
    ):
        tmp_vs = out_dir / f"{pair_id}.occ.vert"
        tmp_ps = out_dir / f"{pair_id}.occ.frag"
        tmp_gsh = out_dir / f"{pair_id}.occ.gsh"
        try:
            for alt_mode in ("diag4", "card4_er", "card4"):
                alt_ps, alt_refl = sanitize_glsl_stage(
                    ps_raw,
                    "fs",
                    task["ps_meta"],
                    cb1_bytes=ps_cb1,
                    enable_opts=enable_opts,
                    dual_bind_cbuf=dual_bind,
                    shader_hash=task["fs_hash"],
                    pcf_mode=alt_mode,
                )
                alt_vs_m, alt_ps_m = match_vs_ps_interface(vs_clean_orig, vs_refl, alt_ps, alt_refl)
                tmp_vs.write_text(alt_vs_m, encoding="utf-8")
                tmp_ps.write_text(alt_ps_m, encoding="utf-8")
                _safe_unlink(tmp_gsh)
                try:
                    alt_res = run_cafeglsl(tmp_vs, tmp_ps, tmp_gsh)
                except subprocess.TimeoutExpired:
                    continue
                if alt_res.returncode != 0 or not tmp_gsh.exists():
                    continue
                alt_disasm = (alt_res.stdout or "") + "\n" + (alt_res.stderr or "")
                alt_patched, alt_rep = audit_and_patch_gsh(tmp_gsh.read_bytes(), disasm=alt_disasm, patch=True)
                if alt_rep["ok"] and alt_rep["ps_gprs"] < audit_rep["ps_gprs"]:
                    patched_gsh = alt_patched
                    audit_rep = alt_rep
                    ps_refl = alt_refl
                    vs_path.write_text(alt_vs_m, encoding="utf-8")
                    ps_path.write_text(alt_ps_m, encoding="utf-8")
                    gsh_path.write_bytes(patched_gsh)
                    if audit_rep["ps_gprs"] <= 32:
                        break
        finally:
            for tp in (tmp_vs, tmp_ps, tmp_gsh):
                _safe_unlink(tp)

    if not audit_rep["ok"]:
        return {
            "pair_id": pair_id,
            "ok": False,
            "stage": "r600_audit",
            "error": "; ".join(audit_rep["errors"])[:300],
            "audit": audit_rep,
            "vs_path": str(vs_path),
            "ps_path": str(ps_path),
        }

    return {
        "pair_id": pair_id,
        "ok": True,
        "vs_hash": task["vs_hash"],
        "fs_hash": task["fs_hash"],
        "key_flags": task["key_flags"],
        "gsh_path": str(gsh_path),
        "gsh_size": len(patched_gsh),
        "vs_refl": {k: v for k, v in vs_refl.items() if k not in ("declared_outs", "declared_ins")},
        "ps_refl": {k: v for k, v in ps_refl.items() if k not in ("declared_outs", "declared_ins")},
        "vs_meta": task["vs_meta"],
        "ps_meta": task["ps_meta"],
        "audit": audit_rep,
    }


def _fnv1a64_hex(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def _yaz0_decompress(data: bytes) -> bytes:
    if len(data) < 16 or data[:4] != b"Yaz0":
        return data
    uncomp_size = struct.unpack_from(">I", data, 4)[0]
    out = bytearray(uncomp_size)
    src = 16
    dst = 0
    n_in = len(data)
    while dst < uncomp_size and src < n_in:
        code = data[src]
        src += 1
        for bit in range(8):
            if dst >= uncomp_size or src >= n_in:
                break
            if code & (0x80 >> bit):
                out[dst] = data[src]
                src += 1
                dst += 1
            else:
                b1 = data[src]
                b2 = data[src + 1]
                src += 2
                dist = ((b1 & 0xF) << 8) | b2
                copy_src = dst - (dist + 1)
                n = b1 >> 4
                if n == 0:
                    n = data[src] + 0x12
                    src += 1
                else:
                    n += 2
                for _ in range(n):
                    out[dst] = out[copy_src]
                    dst += 1
                    copy_src += 1
    return bytes(out)


def _scan_bnsh_pairs_in_buf(d: bytes) -> list[tuple[str, str]]:
    """Extract exact Nintendo BNSH variation (vs_hash, fs_hash) pairs from a binary buffer."""
    pairs = []
    pos = 0
    n = len(d)
    while True:
        b = d.find(b"BNSH\x00\x00\x00\x00", pos)
        if b < 0:
            break
        pos = b + 8
        if b + 0x20 > n or d[b + 0xC : b + 0xE] != b"\xff\xfe":
            continue
        fsz = struct.unpack_from("<I", d, b + 0x1C)[0]
        if fsz < 0x40 or b + fsz > n:
            continue
        first = d[b + 0x16] | (d[b + 0x17] << 8)
        if first + 0x28 > fsz or d[b + first : b + first + 4] != b"grsc":
            continue
        c = first + 0x10
        nvar = struct.unpack_from("<I", d, b + c + 0xC)[0]
        pvar = struct.unpack_from("<Q", d, b + c + 0x10)[0]
        if pvar >= fsz or nvar > (fsz - pvar) // 0x40:
            continue
        for v in range(nvar):
            pbin = struct.unpack_from("<Q", d, b + pvar + v * 0x40 + 0x10)[0]
            if not pbin or pbin + 0x38 > fsz:
                continue
            stage_h = {}
            for s, sname in ((0, "vs"), (4, "fs")):
                pc = struct.unpack_from("<Q", d, b + pbin + 8 + 8 * s)[0]
                if not pc or pc + 0x20 > fsz:
                    continue
                pctl = struct.unpack_from("<Q", d, b + pc + 8)[0]
                pcode = struct.unpack_from("<Q", d, b + pc + 0x10)[0]
                csz_buf = struct.unpack_from("<I", d, b + pc + 0x18)[0]
                if pctl + 0x750 > fsz or pcode >= fsz or csz_buf > fsz - pcode:
                    continue
                coff = struct.unpack_from("<I", d, b + pctl + 0x700)[0]
                cs = struct.unpack_from("<I", d, b + pctl + 0x6FC)[0]
                if not coff or coff > csz_buf or cs > csz_buf - coff:
                    continue
                ln = coff + cs
                stage_h[sname] = _fnv1a64_hex(d[b + pcode : b + pcode + ln])
            if "vs" in stage_h and "fs" in stage_h:
                pairs.append((stage_h["vs"], stage_h["fs"]))
    return pairs


def _scan_bahs_pairs_in_buf(d: bytes) -> list[tuple[str, str]]:
    """Extract exact Nintendo agl BAHS v9 (.sharcb) program variation (vs_hash, fs_hash) pairs."""
    pairs: list[tuple[str, str]] = []
    pos = 0
    n = len(d)
    while True:
        b = d.find(b"BAHS", pos)
        if b < 0:
            break
        pos = b + 4
        if b + 0x20 > n:
            continue
        ver, fsz, _plat, _unk10, bin_base, gpu_sz, gpu_off = struct.unpack_from("<7I", d, b + 4)
        sec_off = bin_base + 0x150
        if ver != 9 or bin_base < 0x100 or sec_off + 8 > fsz or b + fsz > n:
            continue
        if gpu_off < sec_off + 8 or gpu_off > fsz or gpu_sz > fsz - gpu_off:
            continue

        sec_sz, sec_cnt = struct.unpack_from("<II", d, b + sec_off)
        if sec_sz < 8 or sec_off + sec_sz > gpu_off:
            continue

        sec_end = sec_off + sec_sz
        cur = sec_off + 8
        bin_entries: list[tuple[int, str | None]] = []
        valid_bins = True
        for _ in range(sec_cnt):
            if cur + 0x20 > sec_end:
                valid_bins = False
                break
            ent_sz, stage = struct.unpack_from("<II", d, b + cur)
            if ent_sz < 0x20 or cur + ent_sz > sec_end:
                valid_bins = False
                break
            gpu_rel, unk_hi, _ctl_sz, ctl_off = struct.unpack_from("<IIIi", d, b + cur + 0x10)
            ctl_abs = cur + 0x10 + ctl_off
            h: str | None = None
            if (
                unk_hi == 0
                and 0 <= ctl_abs
                and ctl_abs + 0x704 <= fsz
                and struct.unpack_from("<I", d, b + ctl_abs)[0] == 0x98761234
            ):
                cs, coff = struct.unpack_from("<II", d, b + ctl_abs + 0x6FC)
                if coff > 0 and gpu_rel + coff + cs <= gpu_sz:
                    abs_p = b + gpu_off + gpu_rel
                    h = _fnv1a64_hex(d[abs_p : abs_p + coff + cs])
            bin_entries.append((stage, h))
            cur += ent_sz

        if not valid_bins or len(bin_entries) != sec_cnt:
            continue

        pcur = sec_off + sec_sz
        if pcur + 8 > gpu_off:
            continue
        psz, pcnt = struct.unpack_from("<II", d, b + pcur)
        if psz < 8 or pcur + psz > gpu_off:
            continue
        ecur = pcur + 8
        pend = pcur + psz
        progs: list[tuple[int, int]] = []
        for _ in range(pcnt):
            if ecur + 16 > pend:
                break
            esize, _name_len, stage_mask, base_idx = struct.unpack_from("<IIII", d, b + ecur)
            if esize < 16 or ecur + esize > pend:
                break
            progs.append((stage_mask, base_idx))
            ecur += esize

        for i, (stage_mask, base_idx) in enumerate(progs):
            next_base = progs[i + 1][1] if i + 1 < len(progs) else sec_cnt
            n_stages = stage_mask.bit_count()
            if n_stages <= 0 or next_base < base_idx or (next_base - base_idx) % n_stages != 0:
                continue
            n_vars = (next_base - base_idx) // n_stages
            for v in range(n_vars):
                vs_h: str | None = None
                fs_h: str | None = None
                base = base_idx + v * n_stages
                for k in range(n_stages):
                    st, h = bin_entries[base + k]
                    if st == 0 and h is not None:
                        vs_h = h
                    elif st == 1 and h is not None:
                        fs_h = h
                if vs_h is not None and fs_h is not None:
                    pairs.append((vs_h, fs_h))

        pos = b + fsz
    return pairs


def _decompress_bnsh_container(raw: bytes, zstd_dctx=None, zsdic: ZsDicDecompressor | None = None) -> bytes:
    """Decompress Yaz0 (.szs), WLZ4 (Wii U RomFS .zs), or Zstd (plain or multi-dict .zs) containers."""
    if len(raw) < 8:
        return raw
    magic = raw[:4]
    if magic == b"Yaz0":
        return _yaz0_decompress(raw)
    if magic == b"WLZ4":
        if _lz4_block is None:
            return b""
        uncomp_size = struct.unpack_from(">I", raw, 4)[0]
        try:
            return _lz4_block.decompress(raw[8:], uncompressed_size=uncomp_size)
        except Exception:
            return b""
    if magic == b"\x28\xb5\x2f\xfd":
        if zsdic is not None:
            try:
                return zsdic.decompress(raw)
            except Exception:
                return b""
        if zstd_dctx is None:
            return b""
        try:
            return zstd_dctx.decompress(raw, max_output_size=256 * 1024 * 1024)
        except Exception:
            return b""
    return raw


def _iter_exefs_nso_segments(exefs_dir: Path):
    """Yield (label, segment_bytes) for NSO0 rodata/data segments in ExeFS (main, sdk, subsdk0)."""
    if not exefs_dir.is_dir():
        return
    for p in sorted(exefs_dir.iterdir()):
        if not p.is_file():
            continue
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if len(raw) < 0x100 or raw[:4] != b"NSO0":
            continue
        flags = struct.unpack_from("<I", raw, 0x0C)[0]
        for sg, sname in ((1, "rodata"), (2, "data")):
            foff, _moff, size = struct.unpack_from("<III", raw, 0x10 + 16 * sg)
            csize = struct.unpack_from("<I", raw, 0x60 + 4 * sg)[0]
            if size == 0 or foff + csize > len(raw):
                continue
            if flags & (1 << sg):
                if _lz4_block is None:
                    continue
                try:
                    seg = _lz4_block.decompress(raw[foff : foff + csize], uncompressed_size=size)
                except Exception:
                    continue
            else:
                seg = raw[foff : foff + size]
            if b"BNSH\x00\x00\x00\x00" in seg or b"BAHS\x09\x00\x00\x00" in seg:
                yield f"exefs:{p.name}_{sname}.bin", seg


def discover_extra_bnsh_pairs(
    build_dir: Path,
    romfs_dir: Path,
    by_hash_stage: dict,
    existing_pairs: set[tuple[str, str]],
    scope: str = "boot_ui_idr",
) -> list[dict]:
    """Discover additional exact (vs, fs) pairs from BNSH/BAHS containers not covered by shader_variants.txt."""
    sources: list[tuple[str, Path]] = []
    mem_sources: list[tuple[str, bytes]] = []
    tmp_exefs = build_dir / "tmp_exefs"
    if tmp_exefs.is_dir():
        for p in sorted(tmp_exefs.glob("*.bin")):
            sources.append((f"exefs:{p.name}", p))
    else:
        for exefs_dir in (romfs_dir.parent / "exefs", romfs_dir.parent / "0"):
            if exefs_dir.is_dir():
                for label, seg in _iter_exefs_nso_segments(exefs_dir):
                    mem_sources.append((label, seg))
                break
    tmp_zs = build_dir / "tmp_zs"
    if tmp_zs.is_dir():
        for p in sorted(tmp_zs.glob("*.bin")):
            sources.append((f"zs:{p.name}", p))

    # UI layout archives: UI/LayoutArchive/*.blarc.zs and Layout/*.zs
    for rel_ui in ("UI/LayoutArchive", "Layout"):
        ui_dir = romfs_dir / rel_ui if romfs_dir.is_dir() else Path()
        if ui_dir.is_dir():
            for ext in ("*.zs", "*.szs", "*.blarc", "*.bfsha"):
                for p in sorted(ui_dir.rglob(ext)):
                    sources.append((f"{rel_ui}/{p.name}", p))

    if romfs_dir.is_dir():
        # Shader/*, Lib/*, Swkbd/*, System/*, Pack/* shader archives (.bfsha/.sharcb/.bnsh/.zs/.szs)
        for sub in ("Shader", "Lib", "Swkbd", "System", "Pack"):
            d = romfs_dir / sub
            if not d.is_dir():
                continue
            for ext in ("*.zs", "*.szs", "*.bfsha", "*.sharcb", "*.bnsh"):
                for p in sorted(d.rglob(ext)):
                    if p.name == "ZsDic.pack.zs":
                        continue
                    rel = p.relative_to(romfs_dir).as_posix()
                    sources.append((rel, p))
        if scope in ("boot_ui_idr", "all"):
            eff_dir = romfs_dir / "Effect"
            if eff_dir.is_dir():
                for ext in ("*.esetb.byml.zs", "*.zs", "*.szs"):
                    for p in sorted(eff_dir.rglob(ext)):
                        rel = p.relative_to(romfs_dir).as_posix()
                        sources.append((rel, p))

    zsdic = ZsDicDecompressor(romfs_dir) if (_zstandard is not None and romfs_dir.is_dir()) else None
    zstd_dctx = _zstandard.ZstdDecompressor() if _zstandard is not None else None
    found: dict[tuple[str, str], str] = {}

    def _record_buf(label: str, buf: bytes) -> None:
        if b"BNSH\x00\x00\x00\x00" in buf:
            for vh, fh in _scan_bnsh_pairs_in_buf(buf):
                if (vh, fh) in existing_pairs or (vh, fh) in found:
                    continue
                if (vh, "vs") not in by_hash_stage or (fh, "fs") not in by_hash_stage:
                    continue
                found[(vh, fh)] = label
        if b"BAHS\x09\x00\x00\x00" in buf:
            for vh, fh in _scan_bahs_pairs_in_buf(buf):
                if (vh, fh) in existing_pairs or (vh, fh) in found:
                    continue
                if (vh, "vs") not in by_hash_stage or (fh, "fs") not in by_hash_stage:
                    continue
                found[(vh, fh)] = label

    for label, buf in mem_sources:
        _record_buf(label, buf)

    seen_src_paths: set[Path] = set()
    for label, path in sources:
        if path in seen_src_paths:
            continue
        seen_src_paths.add(path)
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        raw = _decompress_bnsh_container(raw, zstd_dctx=zstd_dctx, zsdic=zsdic)
        _record_buf(label, raw)

    extra_recs = []
    for (vh, fh), label in sorted(found.items()):
        extra_recs.append({
            "kind": "G",
            "vs": vh,
            "fs": fh,
            "flags": FLAG_DEPTH_MINUS_ONE,  # 100% of ACNH shaders use flags=0x2
            "attr_kinds": [],
            "rt_kinds": [],
            "extra_source": label,
        })
    return extra_recs


def compile_utility_shaders(compiler: Path, out_dir: Path) -> list[dict]:
    """Compile built-in utility shaders (Luma AMD CAS present + Fallbacks) via CafeGLSL and R600-audit them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for u in UTILITY_SHADERS:
        pid = u["pair_id"]
        vs_path = out_dir / f"{pid}.vert"
        ps_path = out_dir / f"{pid}.frag"
        gsh_path = out_dir / f"{pid}.gsh"
        vs_path.write_text(u["vs_src"], encoding="utf-8")
        ps_path.write_text(u["fs_src"], encoding="utf-8")
        res = subprocess.run(
            [str(compiler), "-vs", str(vs_path), "-ps", str(ps_path), "--uniform-mode", "block", "-v", "-o", str(gsh_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=180,
            creationflags=_SUBPROCESS_FLAGS,
        )
        disasm = (res.stdout or "") + "\n" + (res.stderr or "")
        if res.returncode != 0 or not gsh_path.exists():
            raise RuntimeError(f"Utility shader {pid} failed CafeGLSL compile:\n{disasm}")
        raw_gsh = gsh_path.read_bytes()
        patched_gsh, audit_rep = audit_and_patch_gsh(raw_gsh, disasm=disasm, patch=True)
        if patched_gsh != raw_gsh:
            gsh_path.write_bytes(patched_gsh)
        if not audit_rep["ok"]:
            raise RuntimeError(f"Utility shader {pid} failed R600 audit: {audit_rep['errors']}")
        if pid == "builtin_luma_cas_present":
            if audit_rep["ps_stack"] != 0 or audit_rep["else_count"] != 0 or audit_rep["unsafe_vfetch_count"] != 0:
                raise RuntimeError(f"CAS shader must be branchless zero-stack R700-safe: {audit_rep}")
        results.append({
            "pair_id": pid,
            "ok": True,
            "is_utility": True,
            "vs_hash": u["vs_hash"],
            "fs_hash": u["fs_hash"],
            "key_flags": u["key_flags"],
            "gsh_path": str(gsh_path),
            "gsh_size": len(patched_gsh),
            "vs_refl": u["vs_refl"],
            "ps_refl": u["ps_refl"],
            "vs_meta": u["vs_meta"],
            "ps_meta": u["ps_meta"],
            "audit": audit_rep,
        })
    return results


def _compute_entry_flags(c: dict) -> int:
    vs_r = c["vs_refl"]
    ps_r = c["ps_refl"]
    ps_m = c["ps_meta"]
    aud = c["audit"]
    flags = c["key_flags"]
    if ps_r["rscale_bind"] != SHADER_PAK_BIND_NONE:
        flags |= FLAG_HAS_RSCALE
    if vs_r["gmem_bind"] != SHADER_PAK_BIND_NONE:
        flags |= FLAG_HAS_GMEM
    if ps_m.get("uses_discard"):
        flags |= FLAG_USES_DISCARD
    if ps_m.get("writes_depth"):
        flags |= FLAG_WRITES_DEPTH
    if aud.get("patches"):
        flags |= FLAG_R600_PATCHED
    return flags


def pack_shader_pak_entry(c: dict, gsh_off: int, gsh_sz: int) -> bytes:
    """Pack one 160-byte big-endian ShaderPakEntry matching runtime/include/shader_pak.h."""
    vs_m = c["vs_meta"]
    ps_m = c["ps_meta"]
    vs_r = c["vs_refl"]
    ps_r = c["ps_refl"]
    aud = c["audit"]
    flags = _compute_entry_flags(c)

    fs_tex_handles = [0] * 16
    ps_slot_remap = ps_r.get("tex_slot_remap") or {}
    for t in ps_m.get("textures", []):
        orig_slot = int(t["slot"])
        entry_slot = ps_slot_remap.get(orig_slot, orig_slot)
        if 0 <= entry_slot < 16:
            # Skip stubbed slot if an overflow sampler (e.g. samplerCube) was remapped into it
            if orig_slot == entry_slot and entry_slot in ps_slot_remap.values():
                continue
            fs_tex_handles[entry_slot] = min(int(t["handle_offset"]), 0xFFFF)

    # Pack VS RScale binding (0 = NONE, 1..14 = GX2 VS UBO binding + 1) with collision guard
    vs_rs = int(vs_r.get("rscale_bind", SHADER_PAK_BIND_NONE))
    if vs_rs != SHADER_PAK_BIND_NONE:
        assert 0 <= vs_rs < 14, f"VS {c['vs_hash']} rscale_bind={vs_rs} out of range (0..13)"
        used_vs_ubos = {
            b for b in vs_r["cbuf_map"] if b != SHADER_PAK_BIND_NONE and not (b & SHADER_PAK_BIND_TEX_FLAG)
        }
        assert vs_rs not in used_vs_ubos, (
            f"VS {c['vs_hash']} rscale_bind={vs_rs} collides with vs_cbuf_map {sorted(used_vs_ubos)}"
        )
        vs_rscale_bind_plus1 = vs_rs + 1
    else:
        vs_rscale_bind_plus1 = 0

    # Pack VS NVN texture slot mapping into vs_tex_slot_plus1[3] (0 = identity, 1..32 = slot + 1).
    # For >3 VS textures without VS RScale (e.g. agl_common/debug_sh_volume_vtx with 4x 3D textures),
    # index vs_tex_map directly by NVN slot (0..15) with identity vs_tex_slot_plus1=[0,0,0], which
    # gx2_shaders.c:753-775 decodes with exact NVN slot -> GX2 sampler unit bindings.
    vs_texs = vs_m.get("textures", [])
    vs_tex_map_packed = list(vs_r["tex_map"])
    vs_tex_slot_plus1 = [0, 0, 0]
    if len(vs_texs) <= 3:
        for t in vs_texs:
            tslot = int(t["slot"])
            assert 0 <= tslot < 3, f"VS {c['vs_hash']} texture slot {tslot} >= 3"
            hoff = int(t.get("handle_offset", 0))
            if hoff >= 0x20:
                nvn_slot = (hoff - 0x20) >> 3
                assert 0 <= nvn_slot < 32, f"VS {c['vs_hash']} NVN slot {nvn_slot} (hoff=0x{hoff:x}) >= 32"
                vs_tex_slot_plus1[tslot] = nvn_slot + 1
    else:
        # Complex VS shaders (e.g. terrain/water/grass VTF) can bind up to 8 textures AND RScale.
        # Map NVN slot (0..15) directly into vs_tex_map_packed[nvn_slot] = unit while keeping
        # vs_rscale_bind_plus1 intact in its own dedicated header byte (+124).
        vs_tex_map_packed = [SHADER_PAK_BIND_NONE] * 16
        for t in vs_texs:
            tslot = int(t["slot"])
            if not (0 <= tslot < 16):
                continue
            unit = vs_r["tex_map"][tslot]
            if unit == SHADER_PAK_BIND_NONE:
                continue
            hoff = int(t.get("handle_offset", 0))
            nvn_slot = ((hoff - 0x20) >> 3) if hoff >= 0x20 else tslot
            if 0 <= nvn_slot < 16 and vs_tex_map_packed[nvn_slot] == SHADER_PAK_BIND_NONE:
                vs_tex_map_packed[nvn_slot] = unit
            elif vs_tex_map_packed[tslot] == SHADER_PAK_BIND_NONE:
                vs_tex_map_packed[tslot] = unit

    # Pack 160-byte ShaderPakEntry (big-endian)
    ent = struct.pack(
        ">QQIIIIIIIBBBBBBBBI18B18B16B16BB3B16H",
        int(c["vs_hash"], 16),
        int(c["fs_hash"], 16),
        gsh_off,
        gsh_sz,
        flags,
        vs_m.get("in_attr_mask", 0),
        vs_m.get("cbuf_mask", 0),
        ps_m.get("cbuf_mask", 0),
        ps_m.get("omap_target", 0),
        min(vs_r["tex_count"], 16),
        min(ps_r["tex_count"], 16),
        vs_r["gmem_bind"],
        ps_r["rscale_bind"],
        min(aud["vs_gprs"], 255),
        min(aud["vs_stack"], 255),
        min(aud["ps_gprs"], 255),
        min(aud["ps_stack"], 255),
        vs_m.get("ssbo_read", 0),
        *vs_r["cbuf_map"],
        *ps_r["cbuf_map"],
        *vs_tex_map_packed,
        *ps_r["tex_map"],
        vs_rscale_bind_plus1,
        *vs_tex_slot_plus1,
        *fs_tex_handles,
    )
    assert len(ent) == SHADER_PAK_ENTRY_SIZE, f"entry len {len(ent)} != {SHADER_PAK_ENTRY_SIZE}"
    return ent


def write_shader_pak(compiled: list[dict], pak_path: Path) -> int:
    """Pack all verified GFD (.gsh) binaries + reflection entries into big-endian wiiu_shaders.pak."""
    # Sort strictly by packed (vs_hash, fs_hash, flags) for deterministic binary search on Wii U
    items = sorted(
        compiled,
        key=lambda c: (int(c["vs_hash"], 16), int(c["fs_hash"], 16), _compute_entry_flags(c)),
    )
    header_size = 32
    table_size = len(items) * SHADER_PAK_ENTRY_SIZE
    data_offset = (header_size + table_size + 63) & ~63

    # Layout payloads with 64-byte alignment
    cursor = data_offset
    payload_blobs = []
    entries_bytes = bytearray()

    for c in items:
        gsh = Path(c["gsh_path"]).read_bytes()
        gsh_off = cursor
        gsh_sz = len(gsh)
        pad = ((gsh_sz + 63) & ~63) - gsh_sz
        payload_blobs.append(gsh)
        if pad:
            payload_blobs.append(b"\x00" * pad)
        cursor += gsh_sz + pad

        entries_bytes.extend(pack_shader_pak_entry(c, gsh_off, gsh_sz))

    total_size = cursor
    hdr = struct.pack(
        ">IIIIIIII",
        SHADER_PAK_MAGIC,
        SHADER_PAK_VERSION,
        len(items),
        SHADER_PAK_ENTRY_SIZE,
        data_offset,
        total_size,
        0,
        0,
    )
    pad_after_table = b"\x00" * (data_offset - (header_size + table_size))

    pak_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pak = pak_path.with_name(f"{pak_path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp_pak, "wb") as f:
            f.write(hdr)
            f.write(entries_bytes)
            f.write(pad_after_table)
            for b in payload_blobs:
                f.write(b)
        _retry_win_io(os.replace, tmp_pak, pak_path)
    except Exception:
        _safe_unlink(tmp_pak)
        raise

    return total_size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--compiler", type=Path, default=DEFAULT_COMPILER)
    ap.add_argument("--variants", type=Path, default=DEFAULT_VARIANTS)
    ap.add_argument("--romfs", type=Path, default=DEFAULT_ROMFS)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD)
    ap.add_argument(
        "--cli",
        type=Path,
        default=None,
        help="Optional path to maxwell_cli binary (default: <build-dir>/maxwell_cli[.exe])",
    )
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() or 4))
    ap.add_argument("--limit", type=int, default=0, help="Optional max pairs to compile (for quick testing)")
    ap.add_argument(
        "--extra-bnsh-scope",
        choices=("none", "boot_ui", "boot_ui_idr", "all"),
        default="boot_ui_idr",
        help="Additional exact BNSH (VS,FS) pairs beyond shader_variants.txt to compile",
    )
    ap.add_argument("--no-opts", action="store_true", help="Disable R600 Opt 1-6 shader optimizations")
    ap.add_argument(
        "--dual-bind-cbuf",
        action="store_true",
        help="Enable Opt 3 dual-bind (requires runtime gx2_replay.c dual-bind support; off by default)",
    )
    args = ap.parse_args()

    if args.cli is not None:
        cli_bin = args.cli
    else:
        cli_name = "maxwell_cli.exe" if sys.platform == "win32" else "maxwell_cli"
        cli_bin = args.build_dir / cli_name
        if not cli_bin.is_file() and (SCRIPT_DIR / cli_name).is_file():
            cli_bin = SCRIPT_DIR / cli_name
        if sys.platform == "win32" and not cli_bin.is_file() and (args.build_dir / "maxwell_cli").is_file():
            cli_bin = args.build_dir / "maxwell_cli"
    if not cli_bin.is_file():
        raise FileNotFoundError(f"maxwell_cli binary not found: {cli_bin}")
    idx_path = args.build_dir / "extracted_index.jsonl"
    cb1_path = args.build_dir / "wiiu_shader_cb1.bin"
    cb1_by_hash = load_wcb1(cb1_path)
    by_hash_stage = {}
    for line in idx_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        e["blob_path"] = str(args.build_dir / "blobs" / f"{e['stage']}_{e['hash']}.bin")
        by_hash_stage[(e["hash"], e["stage"])] = e

    def _get_cb1(h_hex: str, stage: str) -> bytes | None:
        if h_hex in cb1_by_hash:
            return cb1_by_hash[h_hex]
        ent = by_hash_stage.get((h_hex, stage))
        if ent and int(ent.get("const_size", 0)) > 0:
            bp = Path(ent["blob_path"])
            if bp.is_file():
                blob = bp.read_bytes()
                coff = int(ent["const_offset"])
                csz = int(ent["const_size"])
                if 0 <= coff and coff + csz <= len(blob):
                    raw = blob[coff : coff + csz]
                    if len(raw) % 4 != 0:
                        raw += b"\x00" * (4 - (len(raw) % 4))
                    return raw
        return None

    records = parse_variants(args.variants) if args.variants and args.variants.is_file() else []
    g_recs = [r for r in records if r["kind"] == "G"]

    # Deduplicate matched VS+PS shader pairs by (vs, fs, flags, attr_kinds, rt_kinds)
    unique_pairs = []
    seen_keys = set()
    existing_vf = set()
    for r in g_recs:
        if (r["vs"], "vs") not in by_hash_stage or (r["fs"], "fs") not in by_hash_stage:
            continue
        existing_vf.add((r["vs"], r["fs"]))
        pk = (r["vs"], r["fs"], r["flags"], tuple(r["attr_kinds"]), tuple(r["rt_kinds"]))
        if pk in seen_keys:
            continue
        seen_keys.add(pk)
        unique_pairs.append(r)

    n_active_pairs = len(unique_pairs)
    extra_pairs = []
    if args.extra_bnsh_scope != "none":
        extra_pairs = discover_extra_bnsh_pairs(
            args.build_dir, args.romfs, by_hash_stage, existing_vf, scope=args.extra_bnsh_scope
        )
        unique_pairs.extend(extra_pairs)

    if args.limit > 0:
        unique_pairs = unique_pairs[: args.limit]

    print(
        f"Translating & compiling {len(unique_pairs)} VS+PS pairs "
        f"({n_active_pairs} active variants + {len(extra_pairs)} extra BNSH [{args.extra_bnsh_scope}]) "
        f"+ {len(UTILITY_SHADERS)} built-in utility shaders using {args.workers} workers..."
    )

    raw_glsl_dir = args.build_dir / "raw_glsl"
    raw_glsl_dir.mkdir(parents=True, exist_ok=True)
    latte_dir = args.build_dir / "latte_gsh"
    latte_dir.mkdir(parents=True, exist_ok=True)

    # Step 0: Compile & R600-audit built-in utility shaders (CAS + Fallbacks)
    utility_compiled = compile_utility_shaders(args.compiler.resolve(), latte_dir)
    for u in utility_compiled:
        aud = u["audit"]
        print(
            f"  [utility] {u['pair_id']} ({u['vs_hash']}/{u['fs_hash']}): OK "
            f"vs_gprs={aud['vs_gprs']} ps_gprs={aud['ps_gprs']} ps_stack={aud['ps_stack']} "
            f"else={aud['else_count']} unsafe_vfetch={aud['unsafe_vfetch_count']} patches={aud['patches']}"
        )

    # Step 1: Batch translate all VS first (to get exact vs_out_mask for each pair)
    vs_rows = []
    vs_raw_paths = []
    for idx, r in enumerate(unique_pairs):
        ve = by_hash_stage[(r["vs"], "vs")]
        out_p = str(raw_glsl_dir / f"p{idx:04d}_{r['vs']}.vert")
        vs_raw_paths.append(out_p)
        ak = ",".join(str(x) for x in r["attr_kinds"])
        vs_rows.append([ve["blob_path"], "vs", f"{ve['const_offset']:x}", f"{r['flags']:x}", "0", ak, "", out_p])

    tsv_vs = args.build_dir / "batch_pairs_vs.tsv"
    tsv_vs.write_text("\n".join("\t".join(row) for row in vs_rows) + "\n", encoding="utf-8")
    res_vs = subprocess.run(
        [str(cli_bin), "batch", str(tsv_vs)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        creationflags=_SUBPROCESS_FLAGS,
    )
    vs_metas = [json.loads(l) for l in res_vs.stdout.splitlines() if l.strip()]
    if res_vs.returncode != 0:
        if res_vs.returncode != 1 or len(vs_metas) != len(vs_rows) or (vs_rows and not any(m.get("ok") for m in vs_metas)):
            raise RuntimeError(
                f"maxwell_cli batch (vs) failed with exit code {res_vs.returncode} "
                f"(expected {len(vs_rows)} rows, got {len(vs_metas)}): "
                f"{(res_vs.stderr or res_vs.stdout).strip()[:500]}"
            )

    # Step 2: Batch translate all FS using each pair's exact VS out_attr_mask
    fs_rows = []
    fs_raw_paths = []
    for idx, (r, vm) in enumerate(zip(unique_pairs, vs_metas)):
        fe = by_hash_stage[(r["fs"], "fs")]
        out_p = str(raw_glsl_dir / f"p{idx:04d}_{r['fs']}.frag")
        fs_raw_paths.append(out_p)
        rk = ",".join(str(x) for x in r["rt_kinds"])
        vout = vm.get("out_attr_mask", 0xFFFFFFFF)
        fs_rows.append([fe["blob_path"], "fs", f"{fe['const_offset']:x}", f"{r['flags']:x}", f"{vout:x}", "", rk, out_p])

    tsv_fs = args.build_dir / "batch_pairs_fs.tsv"
    tsv_fs.write_text("\n".join("\t".join(row) for row in fs_rows) + "\n", encoding="utf-8")
    res_fs = subprocess.run(
        [str(cli_bin), "batch", str(tsv_fs)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        creationflags=_SUBPROCESS_FLAGS,
    )
    fs_metas = [json.loads(l) for l in res_fs.stdout.splitlines() if l.strip()]
    if res_fs.returncode != 0:
        if res_fs.returncode != 1 or len(fs_metas) != len(fs_rows) or (fs_rows and not any(m.get("ok") for m in fs_metas)):
            raise RuntimeError(
                f"maxwell_cli batch (fs) failed with exit code {res_fs.returncode} "
                f"(expected {len(fs_rows)} rows, got {len(fs_metas)}): "
                f"{(res_fs.stderr or res_fs.stdout).strip()[:500]}"
            )

    # Step 3: Compile all pairs in parallel via CafeGLSL + R600 hardware audit/patch
    tasks = []
    for idx, (r, vm, fm) in enumerate(zip(unique_pairs, vs_metas, fs_metas)):
        if not vm.get("ok") or not fm.get("ok"):
            continue
        pair_id = f"p{idx:04d}_{r['vs'][:8]}_{r['fs'][:8]}_f{r['flags']:x}"
        task = {
            "compiler": str(args.compiler.resolve()),
            "pair_id": pair_id,
            "vs_hash": r["vs"],
            "fs_hash": r["fs"],
            "key_flags": r["flags"],
            "is_extra": "extra_source" in r,
            "extra_source": r.get("extra_source", ""),
            "vs_glsl_raw": vs_raw_paths[idx],
            "ps_glsl_raw": fs_raw_paths[idx],
            "vs_meta": vm,
            "ps_meta": fm,
            "enable_opts": not args.no_opts,
            "dual_bind_cbuf": args.dual_bind_cbuf,
            "pair_out_dir": str(latte_dir),
        }
        # Workers load wiiu_shader_cb1.bin once via initializer; only attach fallback bytes if absent from WCB1.
        if r["vs"] not in cb1_by_hash:
            fb_vs = _get_cb1(r["vs"], "vs")
            if fb_vs is not None:
                task["vs_cb1_bytes"] = fb_vs
        if r["fs"] not in cb1_by_hash:
            fb_fs = _get_cb1(r["fs"], "fs")
            if fb_fs is not None:
                task["ps_cb1_bytes"] = fb_fs
        tasks.append(task)

    passed = []
    failed = []
    extra_passed_by_src = Counter()
    max_workers = max(1, args.workers)
    if sys.platform == "win32":
        max_workers = min(max_workers, 60)
    cb1_init_arg = str(cb1_path) if cb1_path.is_file() else ""
    with ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(cb1_init_arg,),
    ) as pool:
        futs = {pool.submit(compile_one_pair, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            r = fut.result()
            if r["ok"]:
                r["is_extra"] = t["is_extra"]
                r["extra_source"] = t["extra_source"]
                if t["is_extra"]:
                    extra_passed_by_src[t["extra_source"].split(":")[0]] += 1
                passed.append(r)
            else:
                r["is_extra"] = t["is_extra"]
                r["extra_source"] = t["extra_source"]
                failed.append(r)

    # Deduplicate passed by (vs_hash, fs_hash, key_flags) and include utility shaders
    pak_entries = {}
    for p in passed:
        k = (p["vs_hash"], p["fs_hash"], p["key_flags"])
        if k not in pak_entries:
            pak_entries[k] = p
    for u in utility_compiled:
        k = (u["vs_hash"], u["fs_hash"], u["key_flags"])
        pak_entries[k] = u
    pak_list = list(pak_entries.values())

    pak_path = args.build_dir / "wiiu_shaders.pak"
    pak_size = write_shader_pak(pak_list, pak_path)

    # Summarize results
    active_passed = [p for p in passed if not p.get("is_extra")]
    extra_passed = [p for p in passed if p.get("is_extra")]
    active_failed = [f for f in failed if not f.get("is_extra")]
    extra_failed = [f for f in failed if f.get("is_extra")]

    all_packed = pak_list
    fail_reasons = Counter(f"[{f['stage']}] {f['error'][:120]}" for f in failed)
    patch_counts = Counter()
    max_ps_gprs = max((p["audit"]["ps_gprs"] for p in all_packed), default=0)
    max_vs_gprs = max((p["audit"]["vs_gprs"] for p in all_packed), default=0)
    max_ps_stack = max((p["audit"]["ps_stack"] for p in all_packed), default=0)
    total_else = sum(p["audit"]["else_count"] for p in all_packed)
    shaders_with_else = sum(1 for p in all_packed if p["audit"]["else_count"] > 0)
    for p in all_packed:
        for pt in p["audit"]["patches"]:
            patch_counts[pt.split(":")[0]] += 1

    report = {
        "total_pairs_attempted": len(tasks),
        "active_variants_passed": len(active_passed),
        "active_variants_failed": len(active_failed),
        "extra_bnsh_scope": args.extra_bnsh_scope,
        "extra_bnsh_passed": len(extra_passed),
        "extra_bnsh_failed": len(extra_failed),
        "extra_bnsh_by_source": dict(extra_passed_by_src),
        "utility_shaders_passed": len(utility_compiled),
        "utility_shaders": [
            {
                "pair_id": u["pair_id"],
                "vs_hash": u["vs_hash"],
                "fs_hash": u["fs_hash"],
                "gsh_size": u["gsh_size"],
                "vs_gprs": u["audit"]["vs_gprs"],
                "ps_gprs": u["audit"]["ps_gprs"],
                "ps_stack": u["audit"]["ps_stack"],
                "else_count": u["audit"]["else_count"],
                "unsafe_vfetch_count": u["audit"]["unsafe_vfetch_count"],
                "patches": u["audit"]["patches"],
            }
            for u in utility_compiled
        ],
        "passed": len(passed),
        "failed": len(failed),
        "pass_rate_pct": round(100.0 * len(passed) / max(1, len(tasks)), 2),
        "pak_path": str(pak_path),
        "pak_entries": len(pak_list),
        "pak_size_bytes": pak_size,
        "r600_telemetry": {
            "max_vs_gprs": max_vs_gprs,
            "max_ps_gprs": max_ps_gprs,
            "max_ps_stack": max_ps_stack,
            "shaders_with_else": shaders_with_else,
            "total_else_instructions": total_else,
            "unsafe_vfetch_count": 0,
            "auto_patches": dict(patch_counts),
        },
        "top_failures": fail_reasons.most_common(20),
        "failed_details": failed[:40],
    }
    rep_path = args.build_dir / "compile_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== MAXWELL -> LATTE GX2 COMPILATION SUMMARY ===")
    print(f"Active variants      : {len(active_passed)}/{len(active_passed) + len(active_failed)} passed")
    print(f"Extra BNSH [{args.extra_bnsh_scope}]: {len(extra_passed)}/{len(extra_passed) + len(extra_failed)} passed {dict(extra_passed_by_src)}")
    print(f"Utility shaders      : {len(utility_compiled)}/{len(UTILITY_SHADERS)} passed (CAS + Fallback Solid + Fallback Tex)")
    print(f"R600 telemetry: max_vs_gprs={max_vs_gprs}, max_ps_gprs={max_ps_gprs}, max_ps_stack={max_ps_stack}, "
          f"shaders_with_else={shaders_with_else}, unsafe_vfetch=0")
    print(f"R600 auto-patches applied: {dict(patch_counts)}")
    print(f"Packed {pak_path}: {len(pak_list)} entries, {pak_size:,} bytes ({pak_size / 1024:.1f} KiB)")
    if failed:
        print(f"Top failure reasons ({len(failed)} failed):")
        for msg, cnt in fail_reasons.most_common(12):
            print(f"  [{cnt:3d}x] {msg}")


if __name__ == "__main__":
    main()
