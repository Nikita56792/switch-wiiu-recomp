#!/usr/bin/env python3
"""Stage 1 Tier-0 Binary & Static Contract Gate for acnh-wiiu.

Runs 10 fast automated checks (<3s total) against the compiled Wii U binaries
(`build/acnh.elf`, `build/acnh_rt.elf`, `build/obj_rpx/**/*.o`,
`build/obj_rt_rpl/**/*.o`, `build/acnh.rpx`, `build/acnh_rt.rpl`), `Makefile`,
`runtime/` inline asm, `specs/*.toml`, and optional staged `build/title/`.

Exit codes:
  0  All required checks PASS
  1  One or more checks FAIL
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


FMA_MNEMONICS = frozenset({
    "fmadd", "fmsub", "fnmadd", "fnmsub",
    "fmadds", "fmsubs", "fnmadds", "fnmsubs",
})
FORBIDDEN_MNEMONICS = frozenset({"eieio", "dcbt", "dcbtst", "dcbi"})

EXC_HANDLER_LIMIT = 512
RUNTIME_STACK_LIMIT = 14 * 1024  # 14 KiB
RUNTIME_STACK_ALLOWLIST_PATTERNS = (
    "rom_direct_wlz4_by_idx",
    "hle_game_0311eda0",
    "FSEv*",
    "HUFv*",
)

STAGED_STRAY_PATTERNS = (
    "._*",
    ".DS_Store",
    "acnh_bot.txt",
    "acnh_mem.cfg",
    "acnh_gfx_*",
    "acnh_prof.txt",
)

RE_FUNC_HDR = re.compile(r"^[0-9a-fA-F]+ <([^>]+)>:")
RE_STWU_R1 = re.compile(r"^r1\s*,\s*-(\d+)\(r1\)$")
RE_ADDI_R0_R0 = re.compile(r"^r0\s*,\s*r0\s*,")
RE_LI_IMM = re.compile(r"^(r\d+)\s*,")
RE_TLS_RELOC = re.compile(r"\bR_PPC_(?:[A-Z0-9_]*(?:TLS|DTPMOD|DTPREL|TPREL)[A-Z0-9_]*)\b")
RE_EXPLICIT_FMA_CALL = re.compile(r"\b(?:__builtin_fmaf?|fmaf?)\s*\(")
RE_ASM_START = re.compile(r"\b(?:__asm__|asm)\s*(?:(?:__volatile__|volatile)\s*)?\(")
RE_RT_ELF_PREFIX = re.compile(r"^(?:hle_|nvn_|gx2_|acnh_|t[1-5])")


def find_tool(name: str, preferred_paths: List[str]) -> str:
    for p in preferred_paths:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"Required tool '{name}' not found in {preferred_paths} or PATH"
    )


def resolve_toolchain() -> Dict[str, str]:
    dkp = os.environ.get("DEVKITPRO", "/opt/devkitpro")
    dkppc = os.environ.get("DEVKITPPC", f"{dkp}/devkitPPC")
    return {
        "objdump": find_tool("powerpc-eabi-objdump", [f"{dkppc}/bin/powerpc-eabi-objdump"]),
        "readelf": find_tool("powerpc-eabi-readelf", [f"{dkppc}/bin/powerpc-eabi-readelf"]),
        "nm": find_tool("powerpc-eabi-nm", [f"{dkppc}/bin/powerpc-eabi-nm"]),
        "readrpl": find_tool("readrpl", [f"{dkp}/tools/bin/readrpl"]),
    }


def run_cmd(cmd: List[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def is_stack_allowlisted(fn_name: str) -> bool:
    base = fn_name.split(".", 1)[0]
    for pat in RUNTIME_STACK_ALLOWLIST_PATTERNS:
        if fnmatch.fnmatchcase(fn_name, pat) or fnmatch.fnmatchcase(base, pat):
            return True
    return False


def parse_objdump_disasm(disasm: str) -> dict:
    """Single-pass disassembly scanner for ELF or multi-object objdump -d output."""
    bad_lwarx: List[Tuple[str, str]] = []
    addi_r0: List[Tuple[str, str]] = []
    forbidden: List[Tuple[str, str]] = []
    fma_by_obj: Dict[str, List[Tuple[str, str]]] = {}
    stwux_r1: List[Tuple[str, str, str]] = []
    frames: List[Tuple[int, str, str]] = []
    fns_by_obj: Dict[str, set] = {}

    cur_obj = ""
    cur_fn = "<unknown>"
    # Track recent lwarx r0 within last 4 instructions: (countdown, fn, line)
    recent_lwarx_r0: Optional[Tuple[int, str, str]] = None

    for line in disasm.splitlines():
        if not line:
            continue
        if line.endswith(":     file format elf32-powerpc"):
            cur_obj = line.split(":", 1)[0].strip()
            recent_lwarx_r0 = None
            continue
        m_fn = RE_FUNC_HDR.match(line)
        if m_fn:
            cur_fn = m_fn.group(1)
            fns_by_obj.setdefault(cur_obj, set()).add(cur_fn)
            recent_lwarx_r0 = None
            continue

        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ins = parts[2].strip()
        if not ins:
            continue
        toks = ins.split(None, 1)
        mnem = toks[0]
        ops = toks[1] if len(toks) > 1 else ""

        # Check 1: lwarx / stwcx. with rA != 0
        if mnem in ("lwarx", "stwcx."):
            args = [a.strip() for a in ops.split(",")]
            if len(args) >= 2 and args[1] != "0":
                bad_lwarx.append((cur_fn, line.strip()))
            if mnem == "lwarx" and args and args[0] == "r0":
                recent_lwarx_r0 = (4, cur_fn, line.strip())
                continue

        # Check 2: addi r0, r0, ... or lwarx r0 followed within 4 insns by addi r0, r0, ... / li r0, ...
        if mnem == "addi" and RE_ADDI_R0_R0.match(ops):
            addi_r0.append((cur_fn, line.strip()))
        if recent_lwarx_r0 is not None:
            rem, lfn, lline = recent_lwarx_r0
            if mnem == "addi" and RE_ADDI_R0_R0.match(ops):
                addi_r0.append((lfn, f"{lline} -> {line.strip()}"))
            elif mnem == "li":
                # PowerPC assembles `addi rD, r0, SIMM` into `li rD, SIMM` (rA=0 literal).
                m_li = RE_LI_IMM.match(ops)
                if m_li and m_li.group(1) == "r0":
                    addi_r0.append((lfn, f"{lline} -> {line.strip()}"))
            rem -= 1
            recent_lwarx_r0 = (rem, lfn, lline) if rem > 0 else None

        # Check 3: forbidden instructions
        if mnem in FORBIDDEN_MNEMONICS:
            forbidden.append((cur_fn, line.strip()))

        # Check 5: FMA instructions
        if mnem in FMA_MNEMONICS:
            fma_by_obj.setdefault(cur_obj, []).append((cur_fn, line.strip()))

        # Check 7: stack frame allocation
        if mnem == "stwu":
            m_st = RE_STWU_R1.match(ops)
            if m_st:
                frames.append((int(m_st.group(1)), cur_fn, cur_obj))
        elif mnem == "stwux" and ops.replace(" ", "").startswith("r1,r1,"):
            stwux_r1.append((cur_obj, cur_fn, line.strip()))

    return {
        "bad_lwarx": bad_lwarx,
        "addi_r0": addi_r0,
        "forbidden": forbidden,
        "fma_by_obj": fma_by_obj,
        "stwux_r1": stwux_r1,
        "frames": frames,
        "fns_by_obj": fns_by_obj,
    }


def scan_runtime_lwarx_addi_r0(runtime_dir: Path) -> List[Tuple[str, int, str]]:
    """Static check: inline asm blocks in runtime/ with lwarx + addi/subi must not use =&r / =r."""
    violations: List[Tuple[str, int, str]] = []
    files = sorted(
        list(runtime_dir.rglob("*.c"))
        + list(runtime_dir.rglob("*.h"))
        + list(runtime_dir.rglob("*.inc"))
    )
    for path in files:
        txt = path.read_text(encoding="utf-8", errors="replace")
        if "lwarx" not in txt:
            continue
        for m in RE_ASM_START.finditer(txt):
            i = m.end()
            depth = 1
            in_str = False
            esc = False
            n = len(txt)
            while i < n and depth > 0:
                ch = txt[i]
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
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                i += 1
            blk = txt[m.end():i - 1]
            if "lwarx" not in blk:
                continue
            if not re.search(r"\b(?:addi|subi)\b", blk):
                continue
            # Check output constraints section (after first ':' outside quotes)
            if re.search(r'"\s*=[&]?r\s*"', blk):
                line_no = txt[:m.start()].count("\n") + 1
                rel = str(path.relative_to(runtime_dir.parent))
                snippet = " ".join(
                    ln.strip() for ln in blk.splitlines()
                    if any(k in ln for k in ("lwarx", "addi", "subi", "=&r", "=r"))
                )
                violations.append((rel, line_no, snippet[:160]))
    return violations


def check_tls_elf(readelf: str, elf_path: Path) -> Tuple[List[str], List[str]]:
    """Check readelf -r -S for any TLS relocation types or non-empty .tdata/.tbss."""
    out = run_cmd([readelf, "-W", "-r", "-S", str(elf_path)]).stdout
    tls_relocs: List[str] = []
    tls_sections: List[str] = []
    for line in out.splitlines():
        if RE_TLS_RELOC.search(line):
            tls_relocs.append(line.strip())
        # Section header line: "  [ 7] .tdata  PROGBITS  addr  off  size ..."
        m_sec = re.match(
            r"^\s*\[\s*\d+\]\s+(\.tdata|\.tbss)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\b",
            line,
        )
        if m_sec:
            sec_name = m_sec.group(1)
            sec_size = int(m_sec.group(2), 16)
            if sec_size > 0:
                tls_sections.append(f"{sec_name} ({sec_size} bytes)")
    return tls_relocs, tls_sections


def check_makefile_fp_contract(makefile_path: Path) -> Tuple[bool, List[str]]:
    txt = makefile_path.read_text(encoding="utf-8", errors="replace")
    # Join backslash-continued lines
    joined = re.sub(r"\\\n\s*", " ", txt)
    missing: List[str] = []
    for var in ("CFLAGS", "RPL_CFLAGS", "O2_CFLAGS", "HOT_CFLAGS", "COLD_CFLAGS"):
        m = re.search(rf"^\s*{var}\s*:?=\s*(.*)$", joined, re.M)
        if not m:
            if var == "O2_CFLAGS":
                continue
            missing.append(f"{var} (not found)")
        elif "-ffp-contract=off" not in m.group(1):
            missing.append(f"{var} (missing -ffp-contract=off)")
    for var in ("RPL_HOT_CFLAGS",):
        m = re.search(rf"^\s*{var}\s*:?=\s*(.*)$", joined, re.M)
        if m and "-ffp-contract=off" not in m.group(1):
            missing.append(f"{var} (missing -ffp-contract=off)")
    # When LTO is enabled on RPX_LDFLAGS, link-time codegen MUST also carry -ffp-contract=off.
    m_ld = re.search(r"^\s*RPX_LDFLAGS\s*:?=\s*(.*)$", joined, re.M)
    if m_ld and "-flto" in m_ld.group(1) and "-ffp-contract=off" not in m_ld.group(1):
        missing.append("RPX_LDFLAGS (has -flto without -ffp-contract=off)")
    return (len(missing) == 0, missing)


def check_prod_prof_off(root: Path, nm_bin: str) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    details: List[str] = []

    makefile_txt = (root / "Makefile").read_text(encoding="utf-8", errors="replace")
    if re.search(r"-DGX2_PROF\s*=\s*1\b", makefile_txt):
        issues.append("Makefile enables -DGX2_PROF=1")
    if re.search(r"-DACNH_CPUPROF\s*=\s*1\b", makefile_txt):
        issues.append("Makefile enables -DACNH_CPUPROF=1")
    if re.search(r"-DACNH_DIAG_PROFILERS\s*=\s*1\b", makefile_txt):
        issues.append("Makefile enables -DACNH_DIAG_PROFILERS=1")
    if re.search(r"-DACNH_PHASE_TIMERS\s*=\s*1\b", makefile_txt):
        issues.append("Makefile enables -DACNH_PHASE_TIMERS=1")

    perf_hdr = root / "runtime/include/acnh_perf_hooks.h"
    if perf_hdr.is_file():
        ptxt = perf_hdr.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"^\s*#\s*define\s+ACNH_DIAG_PROFILERS\s+0\b", ptxt, re.M):
            issues.append("acnh_perf_hooks.h missing '#define ACNH_DIAG_PROFILERS 0'")
        else:
            details.append("acnh_perf_hooks.h: #define ACNH_DIAG_PROFILERS 0")

    # GX2_PROF=0 binary proof in gx2_replay.o
    gx2_obj = root / "build/obj_rpx/nvn/gx2/gx2_replay.o"
    if gx2_obj.is_file():
        nm_out = run_cmd([nm_bin, str(gx2_obj)]).stdout
        bad_syms = [
            ln.strip()
            for ln in nm_out.splitlines()
            if re.search(r"\b(?:s_prof|gx2_prof)\b", ln)
        ]
        if bad_syms:
            issues.append(f"gx2_replay.o contains prof symbols: {bad_syms[:5]}")
        else:
            details.append("gx2_replay.o: 0 s_prof/gx2_prof symbols")
    else:
        issues.append(f"Missing {gx2_obj}")

    # GX2_PROF=0 source check
    gx2_src = root / "runtime/nvn/gx2/gx2_replay.c"
    if gx2_src.is_file():
        gtxt = gx2_src.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"^\s*#\s*define\s+GX2_PROF\s+0\b", gtxt, re.M):
            issues.append("gx2_replay.c missing '#define GX2_PROF 0'")

    # ACNH_CPUPROF=0 binary proof: when ACNH_CPUPROF==0, cprof_enabled() compiles the #else
    # opt-in branch that opens "/vol/external01/acnh_prof.txt", so the string is present in kernel.o.
    kernel_obj = root / "build/obj_rpx/core/kernel.o"
    kernel_src = root / "runtime/core/kernel.c"
    bin_ok = False
    if kernel_obj.is_file():
        raw = kernel_obj.read_bytes()
        if b"acnh_prof.txt" in raw:
            bin_ok = True
            details.append("kernel.o: opt-in 'acnh_prof.txt' string present (ACNH_CPUPROF=0)")
        else:
            issues.append("kernel.o missing opt-in 'acnh_prof.txt' string (compiled with ACNH_CPUPROF=1?)")
    else:
        issues.append(f"Missing {kernel_obj}")

    if kernel_src.is_file():
        ktxt = kernel_src.read_text(encoding="utf-8", errors="replace")
        if not re.search(r"^\s*#\s*define\s+ACNH_CPUPROF\s+0\b", ktxt, re.M):
            issues.append("kernel.c missing '#define ACNH_CPUPROF 0'")
        else:
            details.append("kernel.c: #define ACNH_CPUPROF 0")

    return (len(issues) == 0 and bin_ok, issues if issues else details)


def check_undef_and_readrpl(
    root: Path, nm_bin: str, readrpl_bin: str
) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    details: List[str] = []

    for rel in ("build/acnh.elf", "build/acnh_rt.elf"):
        p = root / rel
        if not p.is_file():
            issues.append(f"Missing {rel}")
            continue
        out = run_cmd([nm_bin, "-u", str(p)]).stdout
        strong = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("U ")]
        if strong:
            issues.append(f"{rel}: {len(strong)} strong undefined symbols ({strong[:5]})")
        else:
            details.append(f"{rel}: 0 strong U")

    for rel in ("build/acnh.rpx", "build/acnh_rt.rpl"):
        p = root / rel
        if not p.is_file():
            issues.append(f"Missing {rel}")
            continue
        res = run_cmd([readrpl_bin, "-h", str(p)], check=False)
        if res.returncode != 0:
            issues.append(f"readrpl -h {rel} failed (rc={res.returncode}): {res.stderr.strip()}")
        else:
            details.append(f"readrpl -h {rel}: OK")

    return (len(issues) == 0, issues if issues else details)


def check_staged_title(
    root: Path, require_hot_parity: bool = False
) -> Tuple[bool, List[str], List[str]]:
    issues: List[str] = []
    warnings: List[str] = []
    details: List[str] = []
    title_dir = root / "build/title"
    if not title_dir.is_dir():
        return (False, [f"Missing staged directory {title_dir}"], [])

    strays: List[str] = []
    for dirpath, dirnames, filenames in os.walk(title_dir):
        for name in list(dirnames) + list(filenames):
            if any(fnmatch.fnmatchcase(name, pat) for pat in STAGED_STRAY_PATTERNS):
                strays.append(str(Path(dirpath, name).relative_to(root)))
    if strays:
        issues.append(f"Stray files in build/title/: {strays[:10]}")
    else:
        details.append("0 stray files in build/title/")

    # Required SHA-256 parity: acnh.rpx and acnh_rt.rpl
    for fname in ("acnh.rpx", "acnh_rt.rpl"):
        src = root / "build" / fname
        dst = title_dir / "code" / fname
        if not src.is_file():
            issues.append(f"Missing build/{fname}")
        elif not dst.is_file():
            issues.append(f"Missing build/title/code/{fname}")
        else:
            h_src = sha256_file(src)
            h_dst = sha256_file(dst)
            if h_src != h_dst:
                issues.append(
                    f"SHA-256 mismatch for {fname}: build={h_src[:12]} != title/code={h_dst[:12]}"
                )
            else:
                details.append(f"{fname} SHA-256 match ({h_src[:12]})")

    # Parity for acnh_hot_0.rpl (advisory WARN by default; hard FAIL under --require-staged)
    hot_src = root / "build/acnh_hot_0.rpl"
    hot_dst = title_dir / "code/acnh_hot_0.rpl"
    if hot_src.is_file() and hot_dst.is_file():
        h_src = sha256_file(hot_src)
        h_dst = sha256_file(hot_dst)
        if h_src != h_dst:
            msg = (
                f"acnh_hot_0.rpl differs: build={h_src[:12]} ({hot_src.stat().st_size}B) "
                f"vs title/code={h_dst[:12]} ({hot_dst.stat().st_size}B)"
            )
            if require_hot_parity:
                issues.append(msg)
            else:
                warnings.append(msg)
        else:
            details.append(f"acnh_hot_0.rpl SHA-256 match ({h_src[:12]})")
    elif require_hot_parity and hot_src.is_file() and not hot_dst.is_file():
        issues.append("Missing build/title/code/acnh_hot_0.rpl (present in build/)")

    return (len(issues) == 0, issues if issues else details, warnings)


def check_source_freshness(
    root: Path, allow_stale: bool = False
) -> Tuple[bool, str, List[str]]:
    """Check 10: Compare max mtime of runtime/**/*.[ch] and specs/*.toml against build/acnh.rpx."""
    rpx = root / "build/acnh.rpx"
    if not rpx.is_file():
        return (False, f"Missing {rpx}", [])

    rpx_mtime = rpx.stat().st_mtime
    sources: List[Path] = []
    rt_dir = root / "runtime"
    if rt_dir.is_dir():
        sources.extend(rt_dir.rglob("*.c"))
        sources.extend(rt_dir.rglob("*.h"))
    specs_dir = root / "specs"
    if specs_dir.is_dir():
        sources.extend(specs_dir.glob("*.toml"))

    stale: List[Tuple[float, str]] = []
    for p in sources:
        try:
            mt = p.stat().st_mtime
        except OSError:
            continue
        if mt > rpx_mtime:
            stale.append((mt, str(p.relative_to(root))))

    if not stale:
        return (
            True,
            f"build/acnh.rpx is fresh across {len(sources)} runtime/*.[ch] & specs/*.toml sources",
            [],
        )

    stale.sort(key=lambda item: -item[0])
    newest_mt, newest_rel = stale[0]
    delta_s = newest_mt - rpx_mtime
    sample = ", ".join(rel for _, rel in stale[:3])
    detail = (
        f"{len(stale)} source(s) newer than build/acnh.rpx "
        f"(newest: {newest_rel} +{delta_s:.1f}s; e.g. {sample}); rebuild with 'make all'"
    )
    if allow_stale:
        return (True, f"allowed stale (--allow-stale): {detail}", [detail])
    return (False, detail, [])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1 Tier-0 Binary & Static Contract Gate for acnh-wiiu"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to acnh-wiiu directory (default: parent of tools/)",
    )
    parser.add_argument(
        "--check-staged",
        action="store_true",
        help="Require and run Check 9 (STAGED_TITLE) even if build/title/code/acnh.rpx is absent",
    )
    parser.add_argument(
        "--require-staged",
        action="store_true",
        help="Promote Check 9 (STAGED_TITLE) and acnh_hot_0.rpl SHA mismatch from WARN/SKIP to hard FAIL",
    )
    parser.add_argument(
        "--skip-staged",
        action="store_true",
        help="Skip Check 9 (STAGED_TITLE)",
    )
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="Allow Check 10 (SOURCE_FRESHNESS) to pass when runtime/*.[ch] or specs/*.toml are newer than build/acnh.rpx",
    )
    parser.add_argument(
        "--strict-no-fma",
        action="store_true",
        help="Fail Check 5 on ANY FMA instruction, including explicit fmaf()/fma() TUs",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    root: Path = args.root.resolve()
    tc = resolve_toolchain()

    elf_main = root / "build/acnh.elf"
    elf_rt = root / "build/acnh_rt.elf"
    for p in (elf_main, elf_rt):
        if not p.is_file():
            print(f"[FAIL] Missing required ELF: {p}", file=sys.stderr)
            return 1

    # Single objdump pass over both ELFs (fast: ~0.45s total)
    elf_disasm = run_cmd([tc["objdump"], "-d", str(elf_main), str(elf_rt)]).stdout
    elf_scan = parse_objdump_disasm(elf_disasm)

    # Single objdump pass over all runtime .o files (~0.55s total)
    rpx_objs = sorted(glob.glob(str(root / "build/obj_rpx/**/*.o"), recursive=True))
    rpl_objs = sorted(glob.glob(str(root / "build/obj_rt_rpl/**/*.o"), recursive=True))
    all_objs = rpx_objs + rpl_objs
    if not all_objs:
        print("[FAIL] No object files found under build/obj_rpx/ or build/obj_rt_rpl/", file=sys.stderr)
        return 1
    obj_disasm = run_cmd([tc["objdump"], "-d"] + all_objs).stdout
    obj_scan = parse_objdump_disasm(obj_disasm)

    results: List[Tuple[str, bool, str]] = []

    def record(name: str, passed: bool, msg: str) -> None:
        results.append((name, passed, msg))

    # --- Check 1: BAD_LWARX ---
    c1_bad = elf_scan["bad_lwarx"]
    if c1_bad:
        sample = "; ".join(f"{fn}: {ln}" for fn, ln in c1_bad[:5])
        record("BAD_LWARX", False, f"{len(c1_bad)} lwarx/stwcx. with rA != 0 ({sample})")
    else:
        record("BAD_LWARX", True, "0 lwarx/stwcx. with rA != 0 in acnh.elf & acnh_rt.elf")

    # --- Check 2: LWARX_ADDI_R0 ---
    c2_bin = elf_scan["addi_r0"]
    c2_src = scan_runtime_lwarx_addi_r0(root / "runtime")
    c2_ok = (len(c2_bin) == 0) and (len(c2_src) == 0)
    if c2_ok:
        record("LWARX_ADDI_R0", True, "0 addi r0,r0 / lwarx r0+li in ELFs; 0 '=&r' lwarx+addi blocks in runtime/")
    else:
        parts = []
        if c2_bin:
            parts.append(f"ELF={len(c2_bin)} ({c2_bin[0][0]}: {c2_bin[0][1]})")
        if c2_src:
            locs = ", ".join(f"{f}:{ln}" for f, ln, _ in c2_src[:8])
            parts.append(f"runtime '=&r' in lwarx+addi={len(c2_src)} [{locs}]")
        record("LWARX_ADDI_R0", False, "; ".join(parts))

    # --- Check 3: FORBIDDEN ---
    c3_bad = elf_scan["forbidden"]
    if c3_bad:
        sample = "; ".join(f"{fn}: {ln}" for fn, ln in c3_bad[:5])
        record("FORBIDDEN", False, f"{len(c3_bad)} forbidden insns ({sample})")
    else:
        record("FORBIDDEN", True, "0 eieio/dcbt/dcbtst/dcbi in acnh.elf & acnh_rt.elf")

    # --- Check 4: R_PPC_TLS ---
    tls_relocs_all: List[str] = []
    tls_secs_all: List[str] = []
    for p in (elf_main, elf_rt):
        r, s = check_tls_elf(tc["readelf"], p)
        tls_relocs_all.extend(f"{p.name}: {x}" for x in r)
        tls_secs_all.extend(f"{p.name}: {x}" for x in s)
    c4_ok = (len(tls_relocs_all) == 0) and (len(tls_secs_all) == 0)
    if c4_ok:
        record("R_PPC_TLS", True, "0 TLS relocations and 0-byte .tdata/.tbss in acnh.elf & acnh_rt.elf")
    else:
        record(
            "R_PPC_TLS",
            False,
            f"TLS relocs={len(tls_relocs_all)} {tls_relocs_all[:3]}, sections={tls_secs_all[:3]}",
        )

    # --- Check 5: NO_FMA ---
    mk_ok, mk_missing = check_makefile_fp_contract(root / "Makefile")
    unintended_fma: List[str] = []
    explicit_fma_tus = 0
    explicit_fma_insns = 0
    for obj_path, hits in sorted(obj_scan["fma_by_obj"].items()):
        rel_obj = os.path.relpath(obj_path, root / "build")
        src_rel = re.sub(r"^obj_(?:rpx|rt_rpl)/", "runtime/", rel_obj)[:-2] + ".c"
        src_path = root / src_rel
        has_explicit = False
        if not args.strict_no_fma and src_path.is_file():
            stxt = src_path.read_text(encoding="utf-8", errors="replace")
            has_explicit = bool(RE_EXPLICIT_FMA_CALL.search(stxt))
        if has_explicit:
            explicit_fma_tus += 1
            explicit_fma_insns += len(hits)
        else:
            unintended_fma.append(f"{rel_obj} ({len(hits)} insns, e.g. {hits[0][0]})")

    c5_ok = mk_ok and (len(unintended_fma) == 0)
    if c5_ok:
        non_fma_tus = len(all_objs) - explicit_fma_tus
        record(
            "NO_FMA",
            True,
            f"Makefile -ffp-contract=off OK; 0 unintended FMA across {non_fma_tus} non-fmaf TUs "
            f"({explicit_fma_tus} explicit-fmaf() TUs: {explicit_fma_insns} intentional insns)",
        )
    else:
        parts = []
        if not mk_ok:
            parts.append(f"Makefile missing -ffp-contract=off on: {', '.join(mk_missing)}")
        if unintended_fma:
            parts.append(f"unintended FMA in {len(unintended_fma)} objs: {unintended_fma[:5]}")
        record("NO_FMA", False, "; ".join(parts))

    # --- Check 6: PROD_PROF_OFF ---
    c6_ok, c6_info = check_prod_prof_off(root, tc["nm"])
    record("PROD_PROF_OFF", c6_ok, "; ".join(c6_info))

    # --- Check 7: STACK_CEILINGS ---
    # Forbid stwux r1,r1,... in runtime objects (obj_rpx/**/*.o) AND linked runtime ELF functions
    rpx_obj_set = set(os.path.abspath(p) for p in rpx_objs)
    rt_stwux = [x for x in obj_scan["stwux_r1"] if os.path.abspath(x[0]) in rpx_obj_set]

    # Collect all runtime function names (base names without LTO clone suffixes) from obj_rpx
    rt_fn_bases = set()
    for obj, fns in obj_scan["fns_by_obj"].items():
        if os.path.abspath(obj) in rpx_obj_set:
            for fn in fns:
                rt_fn_bases.add(fn)
                rt_fn_bases.add(fn.split(".", 1)[0])

    # Collect max stack frame per function in runtime objects and in ELFs
    rt_max_by_fn: Dict[str, int] = {}
    for sz, fn, obj in obj_scan["frames"]:
        if os.path.abspath(obj) in rpx_obj_set:
            if sz > rt_max_by_fn.get(fn, 0):
                rt_max_by_fn[fn] = sz

    elf_max_by_fn: Dict[str, int] = {}
    for sz, fn, _ in elf_scan["frames"]:
        if sz > elf_max_by_fn.get(fn, 0):
            elf_max_by_fn[fn] = sz

    def is_runtime_elf_fn(fn: str) -> bool:
        base = fn.split(".", 1)[0]
        return (
            fn in rt_max_by_fn
            or base in rt_max_by_fn
            or fn in rt_fn_bases
            or base in rt_fn_bases
            or bool(RE_RT_ELF_PREFIX.match(base))
        )

    elf_rt_stwux = [x for x in elf_scan["stwux_r1"] if is_runtime_elf_fn(x[1])]

    exc_violations: List[str] = []
    for fn, sz in sorted(elf_max_by_fn.items()):
        if fn == "handle_cpu_exception" or fn.startswith("exc_cb_"):
            if sz > EXC_HANDLER_LIMIT:
                exc_violations.append(f"{fn}={sz}B > {EXC_HANDLER_LIMIT}B")

    frame_violations: List[str] = []
    seen_viol_fns = set()
    for fn, sz in sorted(rt_max_by_fn.items(), key=lambda kv: -kv[1]):
        if sz > RUNTIME_STACK_LIMIT and not is_stack_allowlisted(fn):
            frame_violations.append(f"{fn}={sz}B > {RUNTIME_STACK_LIMIT}B")
            seen_viol_fns.add(fn)
    # Also enforce <= 14 KiB on final linked ELF runtime symbols so -flto can never hide stack growth
    elf_rt_max_by_fn: Dict[str, int] = {}
    for fn, sz in elf_max_by_fn.items():
        if is_runtime_elf_fn(fn):
            elf_rt_max_by_fn[fn] = sz
            if sz > RUNTIME_STACK_LIMIT and not is_stack_allowlisted(fn) and fn not in seen_viol_fns:
                frame_violations.append(f"{fn}[elf]={sz}B > {RUNTIME_STACK_LIMIT}B")
                seen_viol_fns.add(fn)

    c7_ok = (
        len(rt_stwux) == 0
        and len(elf_rt_stwux) == 0
        and len(exc_violations) == 0
        and len(frame_violations) == 0
    )
    # Merge obj_rpx and linked ELF runtime frames for reporting
    merged_rt_max = dict(rt_max_by_fn)
    for fn, sz in elf_rt_max_by_fn.items():
        if sz > merged_rt_max.get(fn, 0):
            merged_rt_max[fn] = sz
    top10_rt = sorted(merged_rt_max.items(), key=lambda kv: -kv[1])[:10]
    exc_seen = [
        f"{fn}={sz}B"
        for fn, sz in sorted(elf_max_by_fn.items())
        if fn == "handle_cpu_exception" or fn.startswith("exc_cb_")
    ]
    c7_parts = []
    if rt_stwux:
        c7_parts.append(f"stwux in obj_rpx={len(rt_stwux)} ({rt_stwux[0][1]})")
    if elf_rt_stwux:
        c7_parts.append(f"stwux in elf runtime={len(elf_rt_stwux)} ({elf_rt_stwux[0][1]})")
    if exc_violations:
        c7_parts.append(f"exc handler ceiling: {', '.join(exc_violations)}")
    if frame_violations:
        c7_parts.append(f"runtime frame >14KiB: {', '.join(frame_violations[:5])}")
    if c7_ok:
        max_fn, max_sz = top10_rt[0] if top10_rt else ("<none>", 0)
        c7_parts.append(
            f"0 stwux in obj_rpx/elf-rt; exc handlers OK ({', '.join(exc_seen) or '0B'}); "
            f"max runtime frame={max_fn} ({max_sz}B <= 14KiB)"
        )
    record("STACK_CEILINGS", c7_ok, "; ".join(c7_parts))

    # --- Check 8: UNDEF_SYMS & READRPL ---
    c8_ok, c8_info = check_undef_and_readrpl(root, tc["nm"], tc["readrpl"])
    record("UNDEF_SYMS_READRPL", c8_ok, "; ".join(c8_info))

    # --- Check 9: STAGED_TITLE ---
    staged_rpx = root / "build/title/code/acnh.rpx"
    staged_warnings: List[str] = []
    if args.require_staged or (not args.skip_staged and (args.check_staged or staged_rpx.is_file())):
        c9_ok, c9_info, staged_warnings = check_staged_title(
            root, require_hot_parity=args.require_staged
        )
        record("STAGED_TITLE", c9_ok, "; ".join(c9_info))
    else:
        record("STAGED_TITLE", True, "skipped (build/title/code/acnh.rpx not present)")

    # --- Check 10: SOURCE_FRESHNESS ---
    c10_ok, c10_msg, freshness_warnings = check_source_freshness(
        root, allow_stale=args.allow_stale
    )
    record("SOURCE_FRESHNESS", c10_ok, c10_msg)

    elapsed = time.monotonic() - t0
    passed_cnt = sum(1 for _, ok, _ in results if ok)
    total_cnt = len(results)

    print(f"=== verify_binary_contracts ({elapsed:.2f}s) ===")
    for idx, (name, ok, msg) in enumerate(results, 1):
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {idx:2d}. {name:<18s} {msg}")
    for w in staged_warnings:
        print(f"  [WARN]     STAGED_TITLE       {w}")
    for w in freshness_warnings:
        print(f"  [WARN]     SOURCE_FRESHNESS   {w}")

    print("  Top-10 runtime stack frames (obj_rpx):")
    for rank, (fn, sz) in enumerate(top10_rt, 1):
        allow_tag = " [allowlisted]" if is_stack_allowlisted(fn) else ""
        print(f"    {rank:2d}. {sz:6d} B  {fn}{allow_tag}")

    print(f"Summary: {passed_cnt}/{total_cnt} checks PASSED in {elapsed:.2f}s")
    return 0 if passed_cnt == total_cnt else 1


if __name__ == "__main__":
    sys.exit(main())
