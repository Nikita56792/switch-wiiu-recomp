#!/usr/bin/env python3
"""Stage 1 Tier-0 Binary & Static Contract Gate for switch-wiiu-recomp ports.

Enforces ALL 10 Espresso / Cafe OS binary invariants (<3s total) against the
compiled Wii U binaries (`build/<prefix>.elf`, `build/<prefix>_rt.elf`,
`build/obj_rpx/**/*.o`, `build/obj_rt_rpl/**/*.o`, `build/<prefix>.rpx`,
`build/<prefix>_rt.rpl`, all present AOT RPL shards `build/<prefix>_{hot,main,sdk}_*.rpl`
and matching `build/obj_hot_rpl/*.elf`), `Makefile`, `rpl_pack.py`, `runtime/` inline asm,
`specs/*.toml`, and optional staged `build/title/`.

The 10 enforced contracts:
  1. BAD_LWARX          — 0 `lwarx`/`stwcx.` with rA != 0
  2. LWARX_ADDI_R0      — 0 `addi r0, r0` / `lwarx r0 + li r0` in ELFs; 0 `"=&r"` in lwarx+addi asm
  3. FORBIDDEN          — 0 `eieio`, `dcbt`, `dcbtst`, `dcbi`
  4. R_PPC_TLS          — 0 TLS relocations and 0-byte `.tdata`/`.tbss`
  5. NO_FMA             — `-ffp-contract=off` on ALL Makefile & rpl_pack.py flag sets + 0 unintended FMA insns
  6. PROD_PROF_OFF      — Production profiling macros & symbols OFF (`GX2_PROF=0`, `CPUPROF=0`)
  7. STACK_CEILINGS     — 0 `stwux r1,r1,*`, exception handlers <= 512 B, runtime frames <= 14 KiB
  8. UNDEF_SYMS_READRPL — 0 strong undefined symbols (`U `) in ELFs + `readrpl -h` PASS
  9. STAGED_TITLE       — 0 stray files, SHA-256 parity across RPX/RPL shards, and optional `cos.xml max_codesize` cap
 10. SOURCE_FRESHNESS   — `build/<prefix>.rpx` newer than all `runtime/**/*.[ch]` & `specs/*.toml`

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
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


FMA_MNEMONICS = frozenset({
    "fmadd", "fmsub", "fnmadd", "fnmsub",
    "fmadds", "fmsubs", "fnmadds", "fnmsubs",
})
FORBIDDEN_MNEMONICS = frozenset({"eieio", "dcbt", "dcbtst", "dcbi"})

RE_AOT_GEN_HELPER = re.compile(
    r"^(?:hot0_|hot_\d+_|main_\d+_|sdk_\d+_|_tc_|_[A-Za-z0-9_]+_tc_|__rpl_start$|[A-Za-z0-9_]+_rpl_get_module$)"
)

EXC_HANDLER_LIMIT = 512
RUNTIME_STACK_LIMIT = 14 * 1024  # 14 KiB

RUNTIME_STACK_ALLOWLIST_PATTERNS = (
    "rom_direct_wlz4_by_idx",
    "FSEv*",
    "HUFv*",
)

STAGED_STRAY_PATTERNS = (
    "._*",
    ".DS_Store",
    "*_bot.txt",
    "*_mem.cfg",
    "*_gfx_*",
    "*_prof.txt",
)

RE_FUNC_HDR = re.compile(r"^[0-9a-fA-F]+ <([^>]+)>:")
RE_STWU_R1 = re.compile(r"^r1\s*,\s*-(\d+)\(r1\)$")
RE_ADDI_R0_R0 = re.compile(r"^r0\s*,\s*r0\s*,")
RE_LI_IMM = re.compile(r"^(r\d+)\s*,")
RE_TLS_RELOC = re.compile(r"\bR_PPC_(?:[A-Z0-9_]*(?:TLS|DTPMOD|DTPREL|TPREL)[A-Z0-9_]*)\b")
RE_EXPLICIT_FMA_CALL = re.compile(r"\b(?:__builtin_fmaf?|fmaf?)\s*\(")
RE_ASM_START = re.compile(r"\b(?:__asm__|asm)\s*(?:(?:__volatile__|volatile)\s*)?\(")
RE_RT_ELF_PREFIX = re.compile(r"^(?:hle_|nvn_|gx2_|totk_|bc_vm_|acnh_)")


def find_tool(name: str, preferred_paths: List[str]) -> str:
    for p in preferred_paths:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"Required tool '{name}' not found in {preferred_paths} or PATH")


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


def _nat_sort_key(p: Path) -> Tuple:
    parts = re.split(r"(\d+)", p.name)
    return tuple(int(x) if x.isdigit() else x for x in parts)


def detect_prefix(root: Path, explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    build_dir = root / "build"
    if build_dir.is_dir():
        rpxs = sorted(build_dir.glob("*.rpx"))
        if rpxs:
            return rpxs[0].stem
        elfs = sorted(p for p in build_dir.glob("*.elf") if not p.stem.endswith("_rt"))
        if elfs:
            return elfs[0].stem
    return "acnh"


def discover_aot_rpls(dir_path: Path, prefix: str) -> List[Path]:
    """Glob all present <prefix>_{hot,main,sdk}_*.rpl in dir_path."""
    if not dir_path.is_dir():
        return []
    globs = (f"{prefix}_hot_*.rpl", f"{prefix}_main_*.rpl", f"{prefix}_sdk_*.rpl")
    found: List[Path] = []
    seen = set()
    for pat in globs:
        for p in sorted(dir_path.glob(pat), key=_nat_sort_key):
            if p.is_file() and p.name not in seen:
                seen.add(p.name)
                found.append(p)
    return found


def discover_aot_elfs(root: Path, prefix: str) -> List[Path]:
    """Glob all present <prefix>_{hot,main,sdk}_*.elf under build/obj_hot_rpl/."""
    obj_hot_dir = root / "build/obj_hot_rpl"
    if not obj_hot_dir.is_dir():
        return []
    globs = (f"{prefix}_hot_*.elf", f"{prefix}_main_*.elf", f"{prefix}_sdk_*.elf")
    found: List[Path] = []
    seen = set()
    for pat in globs:
        for p in sorted(obj_hot_dir.glob(pat), key=_nat_sort_key):
            if p.is_file() and p.name not in seen:
                seen.add(p.name)
                found.append(p)
    return found


def is_stack_allowlisted(fn_name: str) -> bool:
    base = fn_name.split(".", 1)[0]
    for pat in RUNTIME_STACK_ALLOWLIST_PATTERNS:
        if fnmatch.fnmatchcase(fn_name, pat) or fnmatch.fnmatchcase(base, pat):
            return True
    return False


def parse_objdump_disasm(disasm: Iterable[str] | str) -> dict:
    """Single-pass disassembly scanner for ELF or multi-object objdump -d output (string or line stream)."""
    bad_lwarx: List[Tuple[str, str]] = []
    addi_r0: List[Tuple[str, str]] = []
    forbidden: List[Tuple[str, str]] = []
    fma_by_obj: Dict[str, List[Tuple[str, str]]] = {}
    stwux_r1: List[Tuple[str, str, str]] = []
    frames: List[Tuple[int, str, str]] = []
    fns_by_obj: Dict[str, set] = {}

    cur_obj = ""
    cur_fn = "<unknown>"
    recent_lwarx_r0: Optional[Tuple[int, str, str]] = None

    lines_iter = disasm.splitlines() if isinstance(disasm, str) else disasm
    for raw_line in lines_iter:
        line = raw_line.rstrip("\r\n")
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

        # Check 2: addi r0, r0, ... or lwarx r0 followed within 4 insns by addi r0, r0 / li r0
        if mnem == "addi" and RE_ADDI_R0_R0.match(ops):
            addi_r0.append((cur_fn, line.strip()))
        if recent_lwarx_r0 is not None:
            rem, lfn, lline = recent_lwarx_r0
            if mnem == "addi" and RE_ADDI_R0_R0.match(ops):
                addi_r0.append((lfn, f"{lline} -> {line.strip()}"))
            elif mnem == "li":
                m_li = RE_LI_IMM.match(ops)
                if m_li and m_li.group(1) == "r0":
                    addi_r0.append((lfn, f"{lline} -> {line.strip()}"))
            rem -= 1
            recent_lwarx_r0 = (rem, lfn, lline) if rem > 0 else None

        # Check 3: forbidden instructions (eieio, dcbt, dcbtst, dcbi)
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
    if not runtime_dir.is_dir():
        return []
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
            blk = txt[m.end() : i - 1]
            if "lwarx" not in blk:
                continue
            if not re.search(r"\b(?:addi|subi)\b", blk):
                continue
            if re.search(r'"\s*=[&]?r\s*"', blk):
                line_no = txt[: m.start()].count("\n") + 1
                rel = str(path.relative_to(runtime_dir.parent))
                snippet = " ".join(
                    ln.strip()
                    for ln in blk.splitlines()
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
    m_ld = re.search(r"^\s*RPX_LDFLAGS\s*:?=\s*(.*)$", joined, re.M)
    if m_ld and "-flto" in m_ld.group(1) and "-ffp-contract=off" not in m_ld.group(1):
        missing.append("RPX_LDFLAGS (has -flto without -ffp-contract=off)")
    return (len(missing) == 0, missing)


def check_rpl_pack_fp_contract(rpl_pack_path: Path) -> Tuple[bool, List[str]]:
    if not rpl_pack_path.is_file():
        return (True, [])
    txt = rpl_pack_path.read_text(encoding="utf-8", errors="replace")
    missing: List[str] = []
    for var in ("PPC_CFLAGS", "PPC_T0_CFLAGS", "PPC_HOT_PS_CFLAGS", "PPC_HOT_CFLAGS"):
        m = re.search(rf"^\s*{var}\s*=\s*\[(.*?)\]", txt, re.M | re.S)
        if not m:
            missing.append(f"rpl_pack.py:{var} (not found)")
        elif "-ffp-contract=off" not in m.group(1):
            missing.append(f"rpl_pack.py:{var} (missing -ffp-contract=off)")
    return (len(missing) == 0, missing)


def scan_objdump_files(objdump_bin: str, paths: List[str | Path]) -> dict:
    """Stream `powerpc-eabi-objdump -d` line-by-line so multi-shard AOT ELFs (~25+ MiB .text) use minimal RAM."""
    stderr_chunks: List[str] = []
    proc = subprocess.Popen(
        [objdump_bin, "-d", *[str(p) for p in paths]],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdout is not None and proc.stderr is not None

    def _drain_stderr() -> None:
        try:
            for chunk in iter(lambda: proc.stderr.read(65536), ""):
                stderr_chunks.append(chunk)
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()
    try:
        res = parse_objdump_disasm(proc.stdout)
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
    rc = proc.wait()
    err_thread.join()
    if rc != 0:
        raise subprocess.CalledProcessError(
            rc, [objdump_bin, "-d", "..."], output="", stderr="".join(stderr_chunks)
        )
    return res


def check_prod_prof_off(root: Path, nm_bin: str) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    details: List[str] = []

    makefile_txt = (root / "Makefile").read_text(encoding="utf-8", errors="replace")
    for flag in (
        "GX2_PROF",
        "TOTK_CPUPROF",
        "TOTK_DIAG_PROFILERS",
        "TOTK_PHASE_TIMERS",
        "ACNH_CPUPROF",
        "ACNH_DIAG_PROFILERS",
        "ACNH_PHASE_TIMERS",
    ):
        if re.search(rf"-D{flag}\s*=\s*1\b", makefile_txt):
            issues.append(f"Makefile enables -D{flag}=1")

    for hdr_rel, macro in (
        ("runtime/include/totk_perf_hooks.h", "TOTK_DIAG_PROFILERS"),
        ("runtime/include/acnh_perf_hooks.h", "ACNH_DIAG_PROFILERS"),
    ):
        perf_hdr = root / hdr_rel
        if perf_hdr.is_file():
            ptxt = perf_hdr.read_text(encoding="utf-8", errors="replace")
            if re.search(rf"^\s*#\s*define\s+{macro}\s+[1-9]\d*\b", ptxt, re.M):
                issues.append(f"{hdr_rel} enables {macro} != 0 (must be 0 or omitted in production)")
            elif re.search(rf"^\s*#\s*define\s+{macro}\s+0\b", ptxt, re.M):
                details.append(f"{perf_hdr.name}: #define {macro} 0")
            else:
                details.append(f"{perf_hdr.name}: {macro} OFF")

    gx2_obj = root / "build/obj_rpx/nvn/gx2/gx2_replay.o"
    if gx2_obj.is_file():
        nm_out = run_cmd([nm_bin, str(gx2_obj)]).stdout
        bad_syms = [ln.strip() for ln in nm_out.splitlines() if re.search(r"\b(?:s_prof|gx2_prof)\b", ln)]
        if bad_syms:
            issues.append(f"gx2_replay.o contains prof symbols: {bad_syms[:5]}")
        else:
            details.append("gx2_replay.o: 0 s_prof/gx2_prof symbols")
    gx2_src = root / "runtime/nvn/gx2/gx2_replay.c"
    if gx2_src.is_file():
        gtxt = gx2_src.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^\s*#\s*define\s+GX2_PROF\s+1\b", gtxt, re.M):
            issues.append("gx2_replay.c defines GX2_PROF 1 (must be 0 in production)")
        elif re.search(r"^\s*#\s*define\s+GX2_PROF\s+0\b", gtxt, re.M):
            details.append("gx2_replay.c: #define GX2_PROF 0")

    kernel_src = root / "runtime/core/kernel.c"
    kernel_obj = root / "build/obj_rpx/core/kernel.o"
    if kernel_src.is_file():
        ktxt = kernel_src.read_text(encoding="utf-8", errors="replace")
        for macro in ("TOTK_CPUPROF", "ACNH_CPUPROF"):
            if re.search(rf"^\s*#\s*define\s+{macro}\s+1\b", ktxt, re.M):
                issues.append(f"kernel.c defines {macro} 1 (must be 0 in production)")
            elif re.search(rf"^\s*#\s*define\s+{macro}\s+0\b", ktxt, re.M):
                details.append(f"kernel.c: #define {macro} 0")
                if kernel_obj.is_file():
                    raw = kernel_obj.read_bytes()
                    if b"totk_prof.txt" in raw or b"acnh_prof.txt" in raw:
                        details.append("kernel.o: opt-in prof path present (CPUPROF=0)")
                    else:
                        issues.append("kernel.o missing opt-in prof path string (compiled with CPUPROF=1?)")

    if not details and not issues:
        details.append("Makefile & object profiling flags OFF")
    return (len(issues) == 0, issues if issues else details)


def check_undef_and_readrpl(
    root: Path, nm_bin: str, readrpl_bin: str, prefix: str
) -> Tuple[bool, List[str]]:
    issues: List[str] = []
    details: List[str] = []

    elf_checks: List[Tuple[str, Path]] = [
        (f"build/{prefix}.elf", root / f"build/{prefix}.elf"),
        (f"build/{prefix}_rt.elf", root / f"build/{prefix}_rt.elf"),
    ]
    for aot_elf in discover_aot_elfs(root, prefix):
        elf_checks.append((str(aot_elf.relative_to(root)), aot_elf))

    for rel, p in elf_checks:
        if not p.is_file():
            issues.append(f"Missing {rel}")
            continue
        out = run_cmd([nm_bin, "-u", str(p)]).stdout
        strong = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("U ")]
        if strong:
            issues.append(f"{rel}: {len(strong)} strong undefined symbols ({strong[:5]})")
        else:
            details.append(f"{rel}: 0 strong U")

    rpl_checks: List[Tuple[str, Path]] = [
        (f"build/{prefix}.rpx", root / f"build/{prefix}.rpx"),
        (f"build/{prefix}_rt.rpl", root / f"build/{prefix}_rt.rpl"),
    ]
    for aot_rpl in discover_aot_rpls(root / "build", prefix):
        rpl_checks.append((str(aot_rpl.relative_to(root)), aot_rpl))

    for rel, p in rpl_checks:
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
    root: Path,
    prefix: str,
    require_hot_parity: bool = False,
    staged_dir: Optional[Path] = None,
    max_codesize_mib: Optional[int] = None,
) -> Tuple[bool, List[str], List[str]]:
    issues: List[str] = []
    warnings: List[str] = []
    details: List[str] = []
    title_dir = staged_dir.resolve() if staged_dir is not None else (root / "build/title")
    if not title_dir.is_dir():
        return (False, [f"Missing staged directory {title_dir}"], [])

    strays: List[str] = []
    for dirpath, dirnames, filenames in os.walk(title_dir):
        for name in list(dirnames) + list(filenames):
            if any(fnmatch.fnmatchcase(name, pat) for pat in STAGED_STRAY_PATTERNS):
                strays.append(str(Path(dirpath, name).relative_to(title_dir)))
    if strays:
        issues.append(f"Stray files in {title_dir.name}/: {strays[:10]}")
    else:
        details.append(f"0 stray files in {title_dir.name}/")

    for fname in (f"{prefix}.rpx", f"{prefix}_rt.rpl"):
        src = root / "build" / fname
        dst = title_dir / "code" / fname
        if not src.is_file():
            issues.append(f"Missing build/{fname}")
        elif not dst.is_file():
            issues.append(f"Missing {title_dir.name}/code/{fname}")
        else:
            h_src = sha256_file(src)
            h_dst = sha256_file(dst)
            if h_src != h_dst:
                issues.append(f"SHA-256 mismatch for {fname}: build={h_src[:12]} != title/code={h_dst[:12]}")
            else:
                details.append(f"{fname} SHA-256 match ({h_src[:12]})")

    build_aot = {p.name: p for p in discover_aot_rpls(root / "build", prefix)}
    staged_aot = {p.name: p for p in discover_aot_rpls(title_dir / "code", prefix)}
    all_aot_names = sorted(
        set(build_aot) | set(staged_aot),
        key=lambda nm: _nat_sort_key(Path(nm)),
    )
    for rpl_name in all_aot_names:
        hot_src = build_aot.get(rpl_name)
        hot_dst = staged_aot.get(rpl_name)
        if hot_src and hot_dst:
            h_src = sha256_file(hot_src)
            h_dst = sha256_file(hot_dst)
            if h_src != h_dst:
                msg = (
                    f"{rpl_name} differs: build={h_src[:12]} ({hot_src.stat().st_size}B) "
                    f"vs title/code={h_dst[:12]} ({hot_dst.stat().st_size}B)"
                )
                if require_hot_parity:
                    issues.append(msg)
                else:
                    warnings.append(msg)
            else:
                details.append(f"{rpl_name} SHA-256 match ({h_src[:12]})")
        elif hot_src and not hot_dst:
            msg = f"Missing {title_dir.name}/code/{rpl_name} (present in build/)"
            if require_hot_parity:
                issues.append(msg)
            else:
                warnings.append(msg)
        elif hot_dst and not hot_src:
            msg = f"Orphaned staged shard {title_dir.name}/code/{rpl_name} (absent from build/)"
            if require_hot_parity:
                issues.append(msg)
            else:
                warnings.append(msg)

    cos_xml = title_dir / "code/cos.xml"
    if cos_xml.is_file() and max_codesize_mib is not None and max_codesize_mib > 0:
        cos_root = ET.parse(cos_xml).getroot()
        mcs_txt = cos_root.findtext("max_codesize") or ""
        if mcs_txt:
            mcs = int(mcs_txt, 16)
            limit_bytes = max_codesize_mib * 1024 * 1024
            if mcs > limit_bytes:
                issues.append(
                    f"cos.xml max_codesize=0x{mcs:08X} ({mcs / 1048576:.1f} MiB) > {max_codesize_mib} MiB ceiling"
                )
            else:
                details.append(f"cos.xml max_codesize={mcs // 1048576} MiB <= {max_codesize_mib} MiB")

    return (len(issues) == 0, issues if issues else details, warnings)


def check_source_freshness(
    root: Path, prefix: str, allow_stale: bool = False
) -> Tuple[bool, str, List[str]]:
    """Check 10: Compare max mtime of runtime/**/*.[ch] and specs/*.toml against build/<prefix>.rpx."""
    rpx = root / f"build/{prefix}.rpx"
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
            f"build/{prefix}.rpx is fresh across {len(sources)} runtime/*.[ch] & specs/*.toml sources",
            [],
        )

    stale.sort(key=lambda item: -item[0])
    newest_mt, newest_rel = stale[0]
    delta_s = newest_mt - rpx_mtime
    sample = ", ".join(rel for _, rel in stale[:3])
    detail = (
        f"{len(stale)} source(s) newer than build/{prefix}.rpx "
        f"(newest: {newest_rel} +{delta_s:.1f}s; e.g. {sample}); rebuild with 'make all'"
    )
    if allow_stale:
        return (True, f"allowed stale (--allow-stale): {detail}", [detail])
    return (False, detail, [])


def main() -> int:
    here = Path(__file__).resolve().parent
    default_root = here.parent if (here.parent / "runtime").is_dir() else here.parent.parent
    parser = argparse.ArgumentParser(
        description="Stage 1 Tier-0 Binary & Static Contract Gate for switch-wiiu-recomp"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help="Path to port workspace root directory",
    )
    parser.add_argument(
        "--prefix",
        default=None,
        help="Binary filename prefix (e.g. acnh, totk; default: auto-detect from build/*.rpx)",
    )
    parser.add_argument(
        "--max-codesize-mib",
        type=int,
        default=None,
        help="Optional cos.xml max_codesize ceiling in MiB (e.g. 40 for hybrid TXBC ports)",
    )
    parser.add_argument(
        "--check-staged",
        action="store_true",
        help="Require and run Check 9 (STAGED_TITLE) even if build/title/code/<prefix>.rpx is absent",
    )
    parser.add_argument(
        "--staged-dir",
        type=Path,
        default=None,
        help="Path to staged Wii U title directory for Check 9 (implies --check-staged; default: build/title)",
    )
    parser.add_argument(
        "--require-staged",
        action="store_true",
        help="Promote Check 9 (STAGED_TITLE) and hot RPL SHA mismatch from WARN/SKIP to hard FAIL",
    )
    parser.add_argument(
        "--skip-staged",
        action="store_true",
        help="Skip Check 9 (STAGED_TITLE)",
    )
    parser.add_argument(
        "--allow-stale",
        action="store_true",
        help="Allow Check 10 (SOURCE_FRESHNESS) to pass when sources are newer than build/<prefix>.rpx",
    )
    parser.add_argument(
        "--strict-no-fma",
        action="store_true",
        help="Fail Check 5 on ANY FMA instruction, including explicit fmaf()/fma() TUs",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    root: Path = args.root.resolve()
    prefix = detect_prefix(root, args.prefix)
    tc = resolve_toolchain()

    elf_main = root / f"build/{prefix}.elf"
    elf_rt = root / f"build/{prefix}_rt.elf"
    for p in (elf_main, elf_rt):
        if not p.is_file():
            print(f"[FAIL] Missing required ELF: {p}", file=sys.stderr)
            return 1

    aot_elfs = discover_aot_elfs(root, prefix)
    elf_targets = [elf_main, elf_rt, *aot_elfs]
    elf_scan = scan_objdump_files(tc["objdump"], elf_targets)

    rpx_objs = sorted(glob.glob(str(root / "build/obj_rpx/**/*.o"), recursive=True))
    rpl_objs = sorted(glob.glob(str(root / "build/obj_rt_rpl/**/*.o"), recursive=True))
    all_objs = rpx_objs + rpl_objs
    if not all_objs:
        print("[FAIL] No object files found under build/obj_rpx/ or build/obj_rt_rpl/", file=sys.stderr)
        return 1
    obj_scan = scan_objdump_files(tc["objdump"], all_objs)

    results: List[Tuple[str, bool, str]] = []

    def record(name: str, passed: bool, msg: str) -> None:
        results.append((name, passed, msg))

    # --- Check 1: BAD_LWARX ---
    c1_bad = elf_scan["bad_lwarx"]
    if c1_bad:
        sample = "; ".join(f"{fn}: {ln}" for fn, ln in c1_bad[:5])
        record("BAD_LWARX", False, f"{len(c1_bad)} lwarx/stwcx. with rA != 0 ({sample})")
    else:
        names = " & ".join(p.name for p in elf_targets)
        record("BAD_LWARX", True, f"0 lwarx/stwcx. with rA != 0 in {names}")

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
        names = " & ".join(p.name for p in elf_targets)
        record("FORBIDDEN", True, f"0 eieio/dcbt/dcbtst/dcbi in {names}")

    # --- Check 4: R_PPC_TLS ---
    tls_relocs_all: List[str] = []
    tls_secs_all: List[str] = []
    for p in elf_targets:
        r, s = check_tls_elf(tc["readelf"], p)
        tls_relocs_all.extend(f"{p.name}: {x}" for x in r)
        tls_secs_all.extend(f"{p.name}: {x}" for x in s)
    c4_ok = (len(tls_relocs_all) == 0) and (len(tls_secs_all) == 0)
    if c4_ok:
        names = " & ".join(p.name for p in elf_targets)
        record("R_PPC_TLS", True, f"0 TLS relocations and 0-byte .tdata/.tbss in {names}")
    else:
        record(
            "R_PPC_TLS",
            False,
            f"TLS relocs={len(tls_relocs_all)} {tls_relocs_all[:3]}, sections={tls_secs_all[:3]}",
        )

    # --- Check 5: NO_FMA ---
    mk_ok, mk_missing = check_makefile_fp_contract(root / "Makefile")
    rpl_pack_p = root / "recompiler/rpl_pack.py"
    if not rpl_pack_p.is_file():
        rpl_pack_p = root / "tools/recomp/rpl_pack.py"
    rp_ok, rp_missing = check_rpl_pack_fp_contract(rpl_pack_p)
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

    aot_elf_abs = {os.path.abspath(str(p)): p.name for p in aot_elfs}
    aot_lifted_fma_insns = 0
    for elf_path, hits in sorted(elf_scan["fma_by_obj"].items()):
        ename = aot_elf_abs.get(os.path.abspath(elf_path))
        if not ename:
            continue
        bad_helper_hits = []
        lifted_hits = []
        for fn, ln in hits:
            if RE_AOT_GEN_HELPER.match(fn):
                bad_helper_hits.append((fn, ln))
            elif fn.startswith("f_"):
                lifted_hits.append((fn, ln))
        if bad_helper_hits:
            unintended_fma.append(
                f"{ename} helper ({len(bad_helper_hits)} insns, e.g. {bad_helper_hits[0][0]})"
            )
        if lifted_hits:
            if args.strict_no_fma:
                unintended_fma.append(
                    f"{ename} lifted ({len(lifted_hits)} insns, e.g. {lifted_hits[0][0]})"
                )
            else:
                aot_lifted_fma_insns += len(lifted_hits)

    c5_ok = mk_ok and rp_ok and (len(unintended_fma) == 0)
    if c5_ok:
        non_fma_tus = len(all_objs) - explicit_fma_tus
        aot_note = (
            f"; {len(aot_elfs)} AOT ELF(s) OK (0 helper FMA, {aot_lifted_fma_insns} explicit lifted FMA)"
            if aot_elfs
            else ""
        )
        record(
            "NO_FMA",
            True,
            f"Makefile & rpl_pack.py -ffp-contract=off OK; 0 unintended FMA across {non_fma_tus} non-fmaf TUs "
            f"({explicit_fma_tus} explicit-fmaf() TUs: {explicit_fma_insns} intentional insns){aot_note}",
        )
    else:
        parts = []
        if not mk_ok:
            parts.append(f"Makefile missing -ffp-contract=off on: {', '.join(mk_missing)}")
        if not rp_ok:
            parts.append(f"rpl_pack.py missing -ffp-contract=off on: {', '.join(rp_missing)}")
        if unintended_fma:
            parts.append(f"unintended FMA in {len(unintended_fma)} target(s): {unintended_fma[:5]}")
        record("NO_FMA", False, "; ".join(parts))

    # --- Check 6: PROD_PROF_OFF ---
    c6_ok, c6_info = check_prod_prof_off(root, tc["nm"])
    record("PROD_PROF_OFF", c6_ok, "; ".join(c6_info))

    # --- Check 7: STACK_CEILINGS ---
    rpx_obj_set = set(os.path.abspath(p) for p in rpx_objs)
    rt_elf_set = {os.path.abspath(str(elf_main)), os.path.abspath(str(elf_rt))}
    rt_stwux = [x for x in obj_scan["stwux_r1"] if os.path.abspath(x[0]) in rpx_obj_set]

    rt_fn_bases = set()
    for obj, fns in obj_scan["fns_by_obj"].items():
        if os.path.abspath(obj) in rpx_obj_set:
            for fn in fns:
                rt_fn_bases.add(fn)
                rt_fn_bases.add(fn.split(".", 1)[0])

    rt_max_by_fn: Dict[str, int] = {}
    for sz, fn, obj in obj_scan["frames"]:
        if os.path.abspath(obj) in rpx_obj_set and sz > rt_max_by_fn.get(fn, 0):
            rt_max_by_fn[fn] = sz

    elf_max_by_fn: Dict[str, int] = {}
    for sz, fn, obj in elf_scan["frames"]:
        if os.path.abspath(obj) in rt_elf_set and sz > elf_max_by_fn.get(fn, 0):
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

    elf_rt_stwux = [
        x for x in elf_scan["stwux_r1"]
        if os.path.abspath(x[0]) in rt_elf_set and is_runtime_elf_fn(x[1])
    ]

    exc_violations: List[str] = []
    for fn, sz in sorted(elf_max_by_fn.items()):
        if (fn == "handle_cpu_exception" or fn.startswith("exc_cb_")) and sz > EXC_HANDLER_LIMIT:
            exc_violations.append(f"{fn}={sz}B > {EXC_HANDLER_LIMIT}B")

    frame_violations: List[str] = []
    seen_viol_fns = set()
    for fn, sz in sorted(rt_max_by_fn.items(), key=lambda kv: -kv[1]):
        if sz > RUNTIME_STACK_LIMIT and not is_stack_allowlisted(fn):
            frame_violations.append(f"{fn}={sz}B > {RUNTIME_STACK_LIMIT}B")
            seen_viol_fns.add(fn)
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
    c8_ok, c8_info = check_undef_and_readrpl(root, tc["nm"], tc["readrpl"], prefix)
    record("UNDEF_SYMS_READRPL", c8_ok, "; ".join(c8_info))

    # --- Check 9: STAGED_TITLE ---
    staged_dir = args.staged_dir.resolve() if args.staged_dir is not None else (root / "build/title")
    staged_rpx = staged_dir / f"code/{prefix}.rpx"
    staged_warnings: List[str] = []
    if args.require_staged or args.staged_dir is not None or (
        not args.skip_staged and (args.check_staged or staged_rpx.is_file())
    ):
        c9_ok, c9_info, staged_warnings = check_staged_title(
            root,
            prefix,
            require_hot_parity=args.require_staged,
            staged_dir=staged_dir,
            max_codesize_mib=args.max_codesize_mib,
        )
        record("STAGED_TITLE", c9_ok, "; ".join(c9_info))
    else:
        record("STAGED_TITLE", True, f"skipped (build/title/code/{prefix}.rpx not present)")

    # --- Check 10: SOURCE_FRESHNESS ---
    c10_ok, c10_msg, freshness_warnings = check_source_freshness(root, prefix, allow_stale=args.allow_stale)
    record("SOURCE_FRESHNESS", c10_ok, c10_msg)

    elapsed = time.monotonic() - t0
    passed_cnt = sum(1 for _, ok, _ in results if ok)
    total_cnt = len(results)

    print(f"=== verify_binary_contracts [{prefix}] ({elapsed:.2f}s) ===")
    for idx, (name, ok, msg) in enumerate(results, 1):
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {idx:2d}. {name:<18s} {msg}")
    for w in staged_warnings:
        print(f"  [WARN]     STAGED_TITLE       {w}")
    for w in freshness_warnings:
        print(f"  [WARN]     SOURCE_FRESHNESS   {w}")

    print("  Top-10 runtime stack frames (obj_rpx + linked ELF):")
    for rank, (fn, sz) in enumerate(top10_rt, 1):
        allow_tag = " [allowlisted]" if is_stack_allowlisted(fn) else ""
        print(f"    {rank:2d}. {sz:6d} B  {fn}{allow_tag}")

    print(f"Summary: {passed_cnt}/{total_cnt} checks PASSED in {elapsed:.2f}s")
    return 0 if passed_cnt == total_cnt else 1


if __name__ == "__main__":
    raise SystemExit(main())
