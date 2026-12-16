#!/usr/bin/env python3
"""Wii U Hardware-Twin Static Auditor & Calibrated Espresso Predictor for acnh-wiiu.

Audits compiled PowerPC ELF/RPL artifacts (`acnh.elf`, `acnh_hot_0.rpl`, `acnh_main_*.rpl`,
`cos.xml`) and runtime telemetry logs (`acnh_wiiu.log` / `cemu.log`) to:
  1. Catch Cemu-invisible Real Wii U regressions statically before flashing an SD card
     (e.g., Wave W.7's `--hot-max-fns 550` eviction of 3,136+ hot functions, `acnh_hot_0.rpl`
     L2 budget overflow, `lwsync`/`hwsync`/`isync` barrier bloat, broken `acnh_read_tb32`).
  2. Parse `[ACNH/5S]`, `[ACNH/C1]`, `[ACNH/C1W]`, `[ACNH/TWIN]`, `[ACNH/MEM]`, `[cpuprof]`,
     and legacy fallback telemetry (`cmdbuf overflow trim`, `evicted resident RomFS tables`,
     `upload incomplete`, gameplay `OOM-NULL`, `t2w=`, `fb_rate`, `ui-load boost`,
     `MailBox`/`cPost`, `[fs] io_stats`) across scene buckets (`cTitle`, `MainField`,
     `Indoor`, `All_3D`).
  3. Predict Real Wii U Espresso (1.243 GHz 3-core PPC 750CL) `c1_active_ms` and FPS as an
     honest uncertainty interval calibrated directly against archived paired Wave W.6, W.7
     & W.8.2 Cemu <-> Real Wii U runs (`specs/wiiu_twin_calibration.json`).
  4. Enforce Static + Runtime Hardware-Twin regression gates (`twin_gates_ok`).

Public Python API (imported by `tools/packaging/test_cemu.py` and tests):
  - audit_binary(elf_path, title_code_dir=None, hot_list_path=None) -> dict
  - analyze_log(log_path, binary_audit=None, baseline=None, calibration_path=None) -> dict
  - analyze_cemu_run(log_path, elf_path=None, title_code_dir=None,
                     baseline_path=None, calibration_path=None) -> dict
  - format_summary(report) -> str

CLI Subcommands:
  - audit-binary
  - analyze-log
  - calibrate
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CALIBRATION_PATH = REPO_ROOT / "specs" / "wiiu_twin_calibration.json"
DEFAULT_DIAGNOSTICS_DIR = REPO_ROOT / "build" / "diagnostics"

# Wii U Cafe RPL / ELF constants
ELF_MAGIC = b"\x7fELF"
SHF_EXECINSTR = 0x4
SHF_RPL_ZLIB = 0x08000000
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_NOBITS = 8
SHT_DYNSYM = 11

# Static Gate Thresholds
HOT_RPL_MIN_FNS = 2000
HOT_RPL_MIN_COVERAGE_PCT = 55.0
HOT_RPL_MAX_TEXT_BYTES = 3_670_016  # 3.5 MiB (3.5 * 1024 * 1024)
BARRIER_MAX_LWSYNC = 1950
BARRIER_MAX_HWSYNC = 285
BARRIER_MAX_ISYNC = 2250
BARRIER_MAX_WEIGHTED = 3700.0
TB32_MAX_INSNS = 2

# Runtime Gate Thresholds
C1_REGRESSION_SLACK_MS = 0.5
C1_NO_BASELINE_CEIL_CEMU_MS = 30.0
C1_NO_BASELINE_CEIL_WIIU_MS = 75.0
RENDER_SMP_RDR_TRIGGER_MS = 4.0
RENDER_SMP_MIN_MS = 1.2
CMDBUF_MAX_STEADY_TRIMS_300F = 5

# Default physics calibration (overridden when specs/wiiu_twin_calibration.json exists)
DEFAULT_MODEL_PARAMS: dict[str, Any] = {
    "k_c1_base": 2.4472,
    "k_game_base": 2.5143,
    "k_oth_base": 1.1881,
    "phase_relative_weights": {
        "amc": 1.0,
        "mdl": 1.0,
        "rdr": 1.0,
        "shd": 1.0,
        "ui": 1.0,
        "sub": 1.0,
        "oth": 0.473,
    },
    "ft_overhead_ms": 5.991,
    "ref_hot_coverage": 0.85,
    "w7_hot_coverage": 0.15,
    "hot_list_reference_total": 4140,
    "cold_rpl_full_drop_ms": 6.69,
    "cold_rpl_ctitle_factor": 1.0,
    "cpuprof_ref_cold_share": 0.15,
    "ref_weighted_barriers": 4026.5,  # W.7 acnh.elf: 2344 + 2.5*303 + 0.5*1850
    "barrier_weights": {"lwsync": 1.0, "hwsync": 2.5, "isync": 0.5},
    "barrier_ms_per_1000_weighted": 1.0,
    "barrier_delta_clamp_ms": [-3.0, 6.0],
    "cmdbuf_free_trims_per_300f": 2.0,
    "cmdbuf_ms_per_excess_trim": 0.025,
    "cmdbuf_trim_ms_espresso_scale": 3.5,
    "cmdbuf_penalty_cap_ms": 12.0,
    "dcflush_free_kb_per_frame": 16.0,
    "dcflush_ms_per_kb_frame": 0.004,
    "dcstore_free_kb_per_frame": 128.0,
    "dcstore_ms_per_kb_frame": 0.0005,
    "dcflush_penalty_cap_ms": 10.0,
    "fifo_avg_fraction_of_max": 0.35,
    "fifo_penalty_cap_ms": 10.0,
    "smp_rdr_trigger_ms": 4.0,
    "smp_rnd_min_ms": 1.2,
    "smp_starvation_max_penalty_ms": 1.0,
    "uncertainty_rel_c1": 0.08,
    "min_uncertainty_fps": 0.8,
}

# Compiled regexes for disassembly and log parsing
_RE_OBJDUMP_SYM = re.compile(r"^[0-9a-fA-F]+\s+<([^>]+)>:\s*$")
_RE_OBJDUMP_INSN = re.compile(
    r"^\s*[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{2}\s+){4}\s*([a-zA-Z0-9_.+-]+)(?:\s+(.*))?$"
)
_RE_READELF_SEC = re.compile(
    r"^\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)"
)
_RE_RUNTIME_TS = re.compile(r"\[\+([\d.]+)s\s+C\d+\]")
_RE_KV = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s|,)]+)")

_RE_STAGE = re.compile(
    r"(?:\[stage\]\s+RequestChangeStage\s+TargetStage=|TargetStage=)'([^']+)'"
)
_RE_INDOOR_ENTER = re.compile(r"ExpHeap::tryCreate\('IndoorActor(?:Idr|Room)'")
_RE_INDOOR_EXIT = re.compile(r"ExpHeap::tryCreate\('PageHolder_cMapMini'")
_RE_HOT0_LOG = re.compile(
    r"(?:registered gamelib part 'hot_0'\s*\([^,]+,\s*(\d+)\s+fns|loaded acnh_hot_0\.rpl\s*\((\d+)\s+fns)"
)
_RE_MEM2_BANNER = re.compile(r"MEM2=0x[0-9a-fA-F]+\((\d+)M\)")
_RE_ARENA_SIZE = re.compile(r"guest arena:[^\n]*?\bsize=(\d+)\s*MiB")
_RE_IO_STATS = re.compile(
    r"\[fs\]\s+io_stats\(([^)]*)\):\s+reads=(\d+)\s+disk_mb=([\d.]+)\s+out_mb=([\d.]+)\s+"
    r"io_ms=([\d.]+)\s+decomp_ms=([\d.]+)(?:\s+lz4_misses=(\d+))?"
)
_RE_CMDBUF_TRIM = re.compile(
    r"(?:\[nvn\]\s+cmdbuf overflow trim|nvn_cmdbuf_trim|cmdbuf_trim_overflow)",
    re.IGNORECASE,
)
_RE_CMDBUF_NOW_KIB = re.compile(r"\bnow\s+(\d+)\s*KiB\b")
_RE_ROM_TABLES_EVICT = re.compile(
    r"(?:\[fs\]\s+evicted resident RomFS tables|rom_tables[^\n]*?\bevict)",
    re.IGNORECASE,
)
_RE_ROM_TABLES_RELOAD = re.compile(
    r"(?:\[fs\]\s+reloaded resident RomFS tables|rom_tables[^\n]*?\breload)",
    re.IGNORECASE,
)
_RE_RELOAD_MS = re.compile(r"\bin\s+([\d.]+)\s*ms\b")
_RE_UPLOAD_INCOMPLETE = re.compile(r"upload incomplete", re.IGNORECASE)
_RE_OOM_NULL = re.compile(r"\bOOM-NULL\b")
_RE_BENIGN_OOM_STUB = re.compile(
    r"(?:enl::\w*|\bNetworkUse\b|\bNetSystemMgr\b|\bNet[A-Z]\w*|\bnet_stubs\b|nn::nex|"
    r"\bMoviePlayer\b|\bmNotSeadThreadHeap\b|skipping 240 MiB)",
    re.IGNORECASE,
)
_RE_MOVIE_DRAIN = re.compile(
    r"(?:movie_drain(?:ing)?=1|gx2_movie_drain|\[movie\]\s*(?:drain|start|play|open))",
    re.IGNORECASE,
)
_RE_T2W = re.compile(r"\bt2w=(\d+)\b")
_RE_FB_RATE = re.compile(
    r"(?:ANOM_GPU_FALLBACK_TEX|gpu_fallback_tex|gpu_fb_tex|fb_rate|fb_tex_rate)\s*(?:=|:|\(\+?)\s*\+?(\d+(?:\.\d+)?)"
)
_RE_UI_BOOST_ON = re.compile(r"ui-load boost\s+ON\b", re.IGNORECASE)
_RE_UI_BOOST_OFF = re.compile(r"ui-load boost\s+OFF\s*\(([^,)]+)", re.IGNORECASE)
_RE_MAILBOX = re.compile(r"(?:Ftr_MailBox|\bMailBox\b)")
_RE_CPOST = re.compile(r"(?:'cPost'|PageHolder_cPost|\bcPost\b)")
_RE_CPUPROF_MOD_PAIR = re.compile(
    r"(acnh_hot_0\.rpl|acnh_main_\d+\.rpl|acnh_main_\*\.rpl|acnh\.rpx|acnh_rt\.rpl|"
    r"\bhot_0\b|\bcold_rpl\b|\bmain_rpl\b|\brpx\b|\brt_rpl\b)\s*[:=]\s*([\d.]+)%"
)
_RE_PRIMARY_F_SYM = re.compile(r"^(?:fn_|f_)([0-9a-fA-F]+)$")
_RE_FN_PREFIX_SYM = re.compile(r"^fn_")


# ---------------------------------------------------------------------------
# Toolchain & Path Discovery
# ---------------------------------------------------------------------------

def find_ppc_tool(name: str) -> str | None:
    """Locate a devkitPPC tool (e.g. powerpc-eabi-objdump) in PATH or devkitPro dirs."""
    found = shutil.which(name)
    if found:
        return found
    candidates: list[Path] = []
    devkitppc = os.environ.get("DEVKITPPC")
    if devkitppc:
        candidates.append(Path(devkitppc) / "bin" / name)
    devkitpro = os.environ.get("DEVKITPRO")
    if devkitpro:
        candidates.append(Path(devkitpro) / "devkitPPC" / "bin" / name)
    candidates.append(Path("/opt/devkitpro/devkitPPC/bin") / name)
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def discover_hot_list_path(
    elf_path: Path | None = None,
    title_code_dir: Path | None = None,
) -> Path | None:
    """Auto-discover the hot function list (`hot_functions.txt` or `hot_main_addrs.txt`)."""
    candidates: list[Path] = [
        REPO_ROOT / "tools" / "recomp" / "hot_functions.txt",
        REPO_ROOT / "build" / "hot_main_addrs.txt",
    ]
    if elf_path is not None:
        candidates.append(elf_path.parent / "hot_main_addrs.txt")
        candidates.append(elf_path.parent / "hot_functions.txt")
    if title_code_dir is not None:
        candidates.append(title_code_dir.parent.parent / "hot_main_addrs.txt")
        candidates.append(title_code_dir.parent.parent / "hot_functions.txt")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _parse_hot_list(path: Path) -> tuple[set[int], set[str], int]:
    """Parse a hot function list file containing hex addresses and/or symbol names."""
    addrs: set[int] = set()
    names: set[str] = set()
    total = 0
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        tok = line.split()[0]
        total += 1
        if tok.lower().startswith("0x"):
            try:
                addrs.add(int(tok, 16))
                continue
            except ValueError:
                pass
        m = _RE_PRIMARY_F_SYM.match(tok)
        if m:
            addrs.add(int(m.group(1), 16))
            names.add(tok)
            continue
        if re.fullmatch(r"[0-9a-fA-F]{6,8}", tok):
            addrs.add(int(tok, 16))
            continue
        names.add(tok)
    return addrs, names, total


# ---------------------------------------------------------------------------
# Pure-Python Cafe RPL / ELF32 Parser (handles zlib-compressed Wii U RPLs)
# ---------------------------------------------------------------------------

def _read_elf_or_rpl_info(path: Path, readelf_bin: str | None = None, nm_bin: str | None = None) -> dict[str, Any]:
    """Parse a Wii U big-endian Cafe RPL (with SHF_RPL_ZLIB) or standard ELF32/64 binary.

    Returns section `.text` uncompressed byte size, `fn_addrs` table (if present),
    and `fn_*` / `f_<hex>` defined symbol sets.
    """
    data = path.read_bytes()
    if len(data) < 52 or data[:4] != ELF_MAGIC:
        raise ValueError(f"{path}: not an ELF/RPL binary")

    ei_class = data[4]  # 1 = ELF32, 2 = ELF64
    ei_data = data[5]   # 1 = little endian, 2 = big endian
    endian = ">" if ei_data == 2 else "<"

    if ei_class == 1:
        e_shoff = struct.unpack_from(f"{endian}I", data, 32)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(f"{endian}HHH", data, 46)
        shdrs = [
            struct.unpack_from(f"{endian}IIIIIIIIII", data, e_shoff + i * e_shentsize)
            for i in range(e_shnum)
        ]

        def load_sec(idx: int) -> bytes:
            _nm, sh_type, sh_flags, _addr, sh_off, sh_size, _lk, _inf, _al, _es = shdrs[idx]
            if sh_type == SHT_NOBITS or sh_size == 0:
                return b""
            raw = data[sh_off : sh_off + sh_size]
            if sh_flags & SHF_RPL_ZLIB:
                if len(raw) < 4:
                    return b""
                dec_sz = struct.unpack_from(">I", raw, 0)[0]
                out = zlib.decompress(raw[4:])
                if len(out) != dec_sz:
                    raise ValueError(f"{path}: section {idx} zlib size mismatch ({len(out)} != {dec_sz})")
                return out
            return raw

        shstr = load_sec(e_shstrndx) if e_shstrndx < e_shnum else b""

        def sec_name(off: int) -> str:
            if not shstr or off >= len(shstr):
                return ""
            end = shstr.find(b"\0", off)
            if end < 0:
                end = len(shstr)
            return shstr[off:end].decode("utf-8", "replace")

        text_bytes = 0
        sections: dict[str, int] = {}
        for i, sh in enumerate(shdrs):
            nm = sec_name(sh[0])
            sh_type, sh_flags, sh_size = sh[1], sh[2], sh[5]
            if sh_type == SHT_NOBITS:
                uncomp = sh_size
            elif sh_flags & SHF_RPL_ZLIB:
                raw = data[sh[4] : sh[4] + 4]
                uncomp = struct.unpack_from(">I", raw, 0)[0] if len(raw) == 4 else sh_size
            else:
                uncomp = sh_size
            if nm:
                sections[nm] = uncomp
            if nm == ".text" or nm.startswith(".text."):
                text_bytes += uncomp

        fn_addrs: list[int] = []
        fn_prefix_syms: set[str] = set()
        f_hex_addrs: set[int] = set()
        all_defined_syms: set[str] = set()

        for sym_sec_type in (SHT_SYMTAB, SHT_DYNSYM):
            sym_idx = next((i for i, s in enumerate(shdrs) if s[1] == sym_sec_type), None)
            if sym_idx is None:
                continue
            str_idx = shdrs[sym_idx][6]
            if str_idx >= e_shnum:
                continue
            syms_raw = load_sec(sym_idx)
            strtab = load_sec(str_idx)
            for o in range(0, len(syms_raw) - 15, 16):
                st_name, st_value, st_size, _st_info, _st_other, st_shndx = struct.unpack_from(
                    f"{endian}IIIBBH", syms_raw, o
                )
                if st_name >= len(strtab):
                    continue
                end = strtab.find(b"\0", st_name)
                if end < 0:
                    end = len(strtab)
                nm = strtab[st_name:end].decode("utf-8", "replace")
                if not nm:
                    continue
                if st_shndx != 0:
                    all_defined_syms.add(nm)
                    if _RE_FN_PREFIX_SYM.match(nm):
                        fn_prefix_syms.add(nm)
                    m_fh = _RE_PRIMARY_F_SYM.match(nm)
                    if m_fh:
                        f_hex_addrs.add(int(m_fh.group(1), 16))
                if nm.endswith("_fn_addrs") and st_size > 0 and st_shndx < e_shnum and not fn_addrs:
                    sec = load_sec(st_shndx)
                    sec_addr = shdrs[st_shndx][3]
                    rel_off = st_value - sec_addr
                    cnt = st_size // 4
                    if 0 <= rel_off and rel_off + cnt * 4 <= len(sec):
                        fn_addrs = list(struct.unpack_from(f"{endian}{cnt}I", sec, rel_off))

        if fn_addrs:
            fn_count = len(fn_addrs)
            count_source = "fn_addrs_table"
            addr_set = set(fn_addrs)
        elif fn_prefix_syms:
            fn_count = len(fn_prefix_syms)
            count_source = "symtab_fn_prefix"
            addr_set = set(f_hex_addrs)
        elif f_hex_addrs:
            fn_count = len(f_hex_addrs)
            count_source = "symtab_f_hex"
            addr_set = set(f_hex_addrs)
        else:
            fn_count = 0
            count_source = "none"
            addr_set = set()

        return {
            "text_bytes": text_bytes,
            "sections": sections,
            "fn_count": fn_count,
            "fn_count_source": count_source,
            "fn_addrs": addr_set,
            "fn_prefix_syms": fn_prefix_syms,
            "defined_syms_count": len(all_defined_syms),
        }

    # Fallback for ELF64 or non-standard layouts via readelf/nm
    text_bytes = 0
    fn_prefix_syms = set()
    f_hex_addrs = set()
    if readelf_bin:
        out = subprocess.check_output([readelf_bin, "-S", "-W", str(path)], text=True, errors="replace")
        for line in out.splitlines():
            m = _RE_READELF_SEC.match(line)
            if m and (m.group(1) == ".text" or m.group(1).startswith(".text.")):
                text_bytes += int(m.group(5), 16)
    if nm_bin:
        for flags in (["-D", "--defined-only"], ["--defined-only"]):
            try:
                out = subprocess.check_output([nm_bin, *flags, str(path)], text=True, errors="replace", stderr=subprocess.DEVNULL)
            except subprocess.CalledProcessError:
                continue
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 3:
                    nm = parts[2]
                    if _RE_FN_PREFIX_SYM.match(nm):
                        fn_prefix_syms.add(nm)
                    m_fh = _RE_PRIMARY_F_SYM.match(nm)
                    if m_fh:
                        f_hex_addrs.add(int(m_fh.group(1), 16))
            if fn_prefix_syms or f_hex_addrs:
                break
    return {
        "text_bytes": text_bytes,
        "sections": {},
        "fn_count": len(fn_prefix_syms) if fn_prefix_syms else len(f_hex_addrs),
        "fn_count_source": "nm_fallback",
        "fn_addrs": f_hex_addrs,
        "fn_prefix_syms": fn_prefix_syms,
        "defined_syms_count": len(fn_prefix_syms) + len(f_hex_addrs),
    }


def _scan_ppc_barriers_raw(text_bytes_buf: bytes) -> dict[str, int]:
    """Pure-Python PPC32 big-endian fallback scanner for barrier/cache instructions."""
    counts = Counter({"lwsync": 0, "hwsync": 0, "isync": 0, "eieio": 0, "dcbst": 0, "dcbf": 0})
    n = len(text_bytes_buf) - (len(text_bytes_buf) % 4)
    for (insn,) in struct.iter_unpack(">I", text_bytes_buf[:n]):
        if insn == 0x7C2004AC:
            counts["lwsync"] += 1
        elif insn == 0x7C0004AC:
            counts["hwsync"] += 1
        elif insn == 0x4C00012C:
            counts["isync"] += 1
        elif insn == 0x7C0006AC:
            counts["eieio"] += 1
        elif (insn & 0xFFE007FF) == 0x7C00006C:
            counts["dcbst"] += 1
        elif (insn & 0xFC0007FF) == 0x7C0000AC:
            counts["dcbf"] += 1
    return dict(counts)


def _scan_elf_barriers_and_tb32(
    elf_path: Path,
    objdump_bin: str | None,
    readelf_bin: str | None,
) -> dict[str, Any]:
    """Scan `acnh.elf` `.text` (and `.text.hot`/`.text.acnh_hot`) for barriers and `acnh_read_tb32`."""
    text_sections: dict[str, int] = {}

    if readelf_bin:
        try:
            out = subprocess.check_output(
                [readelf_bin, "-S", "-W", str(elf_path)],
                text=True,
                errors="replace",
                stderr=subprocess.DEVNULL,
            )
            for line in out.splitlines():
                m = _RE_READELF_SEC.match(line)
                if not m:
                    continue
                sec_name = m.group(1)
                sec_size = int(m.group(5), 16)
                if sec_name in (".text", ".text.hot", ".text.acnh_hot") or sec_name.startswith(".text."):
                    text_sections[sec_name] = sec_size
        except subprocess.CalledProcessError:
            pass

    if not text_sections:
        # Pure-Python ELF section header fallback
        try:
            info = _read_elf_or_rpl_info(elf_path)
            for nm, sz in info["sections"].items():
                if nm in (".text", ".text.hot", ".text.acnh_hot") or nm.startswith(".text."):
                    text_sections[nm] = sz
        except Exception:
            pass

    if not text_sections:
        text_sections[".text"] = 0

    barriers = Counter({"lwsync": 0, "hwsync": 0, "isync": 0, "eieio": 0, "dcbst": 0, "dcbf": 0})
    tb32_found = False
    tb32_insns: list[str] = []

    if objdump_bin:
        cmd = [objdump_bin, "-d"]
        for sec in text_sections:
            cmd.extend(["-j", sec])
        cmd.append(str(elf_path))
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        in_tb32 = False
        for line in proc.stdout.splitlines():
            ms = _RE_OBJDUMP_SYM.match(line)
            if ms:
                if ms.group(1) == "acnh_read_tb32":
                    in_tb32 = True
                    tb32_found = True
                    tb32_insns = []
                else:
                    in_tb32 = False
                continue
            m = _RE_OBJDUMP_INSN.match(line)
            if m:
                mnem = m.group(1).lower()
                if mnem == "lwsync":
                    barriers["lwsync"] += 1
                elif mnem in ("hwsync", "sync"):
                    barriers["hwsync"] += 1
                elif mnem == "isync":
                    barriers["isync"] += 1
                elif mnem == "eieio":
                    barriers["eieio"] += 1
                elif mnem == "dcbst":
                    barriers["dcbst"] += 1
                elif mnem == "dcbf":
                    barriers["dcbf"] += 1
                if in_tb32:
                    op = (m.group(2) or "").strip()
                    tb32_insns.append(f"{mnem} {op}".strip())
            elif in_tb32 and not line.strip():
                in_tb32 = False
    else:
        # Pure-Python raw ELF `.text` fallback when devkitPPC is absent
        data = elf_path.read_bytes()
        if len(data) >= 52 and data[:4] == ELF_MAGIC and data[4] == 1 and data[5] == 2:
            e_shoff = struct.unpack_from(">I", data, 32)[0]
            e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(">HHH", data, 46)
            shdrs = [
                struct.unpack_from(">IIIIIIIIII", data, e_shoff + i * e_shentsize)
                for i in range(e_shnum)
            ]
            shstr_sh = shdrs[e_shstrndx]
            shstr = data[shstr_sh[4] : shstr_sh[4] + shstr_sh[5]]
            for sh in shdrs:
                end = shstr.find(b"\0", sh[0])
                nm = shstr[sh[0] : (end if end >= 0 else len(shstr))].decode("utf-8", "replace")
                if nm in text_sections:
                    raw_cnts = _scan_ppc_barriers_raw(data[sh[4] : sh[4] + sh[5]])
                    for k, v in raw_cnts.items():
                        barriers[k] += v

    elf_text_bytes = text_sections.get(".text", 0)
    elf_hot_text_bytes = text_sections.get(".text.hot", 0) + text_sections.get(".text.acnh_hot", 0)
    elf_total_text_bytes = sum(text_sections.values())

    weighted = barriers["lwsync"] + 2.5 * barriers["hwsync"] + 0.5 * barriers["isync"]
    return {
        "text_sections": text_sections,
        "elf_text_bytes": elf_text_bytes,
        "elf_hot_text_bytes": elf_hot_text_bytes,
        "elf_total_text_bytes": elf_total_text_bytes,
        "barriers": dict(barriers),
        "weighted_barriers": round(weighted, 2),
        "tb32_found": tb32_found,
        "tb32_insn_count": len(tb32_insns),
        "tb32_insns": tb32_insns,
    }


def _parse_cos_xml(cos_xml_path: Path) -> int | None:
    """Parse `<max_codesize>` hexBinary value (bytes) from `cos.xml`."""
    if not cos_xml_path.is_file():
        return None
    text = cos_xml_path.read_text(encoding="utf-8", errors="replace")
    try:
        root = ET.fromstring(text)
        el = root.find("max_codesize")
        if el is not None and el.text:
            return int(el.text.strip(), 16)
    except ET.ParseError:
        pass
    m = re.search(r"<max_codesize[^>]*>\s*([0-9a-fA-F]+)\s*</max_codesize>", text)
    if m:
        return int(m.group(1), 16)
    return None


def evaluate_static_gates(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Evaluate the 4 static Espresso binary gates on a binary audit dict."""
    gates: dict[str, dict[str, Any]] = {}

    hot_fn_count = audit.get("hot_fn_count")
    hot_list_total = audit.get("hot_list_total") or 0
    hot_cov_pct = audit.get("hot_coverage_pct")
    if hot_fn_count is None:
        gates["TWIN_HOT_RPL_COVERAGE"] = {
            "passed": False,
            "value": None,
            "threshold": f">= {HOT_RPL_MIN_FNS} fns (or >= {HOT_RPL_MIN_COVERAGE_PCT:.0f}%)",
            "detail": "acnh_hot_0.rpl not found or unreadable",
        }
    else:
        cov_ok = (hot_fn_count >= HOT_RPL_MIN_FNS)
        cov_str = f" ({hot_cov_pct:.1f}% of {hot_list_total})" if (hot_cov_pct is not None and hot_list_total > 0) else ""
        gates["TWIN_HOT_RPL_COVERAGE"] = {
            "passed": cov_ok,
            "value": hot_fn_count,
            "threshold": f">= {HOT_RPL_MIN_FNS} fns",
            "detail": (
                f"hot_0={hot_fn_count} fns{cov_str}"
                + ("" if cov_ok else f" — BELOW {HOT_RPL_MIN_FNS} floor (cold-RPL L2 thrash catastrophe!)")
            ),
        }

    hot_text_bytes = audit.get("hot_text_bytes")
    if hot_text_bytes is None:
        gates["TWIN_HOT_RPL_TEXT_BUDGET"] = {
            "passed": False,
            "value": None,
            "threshold": f"<= {HOT_RPL_MAX_TEXT_BYTES} B (3.50 MiB)",
            "detail": "acnh_hot_0.rpl missing",
        }
    else:
        mib = hot_text_bytes / 1048576.0
        ok = hot_text_bytes <= HOT_RPL_MAX_TEXT_BYTES
        gates["TWIN_HOT_RPL_TEXT_BUDGET"] = {
            "passed": ok,
            "value": hot_text_bytes,
            "threshold": f"<= {HOT_RPL_MAX_TEXT_BYTES} B (3.50 MiB)",
            "detail": f"acnh_hot_0.rpl .text={hot_text_bytes} B ({mib:.3f} MiB)",
        }

    barriers = audit.get("barriers") or {}
    lws = int(barriers.get("lwsync", 0))
    hws = int(barriers.get("hwsync", 0))
    isy = int(barriers.get("isync", 0))
    weighted = round(lws + 2.5 * hws + 0.5 * isy, 1)
    bar_ok = (
        (lws <= BARRIER_MAX_LWSYNC)
        and (hws <= BARRIER_MAX_HWSYNC)
        and (isy <= BARRIER_MAX_ISYNC)
        and (weighted <= BARRIER_MAX_WEIGHTED)
    )
    bar_fail_parts = []
    if lws > BARRIER_MAX_LWSYNC:
        bar_fail_parts.append(f"lwsync {lws}>{BARRIER_MAX_LWSYNC}")
    if hws > BARRIER_MAX_HWSYNC:
        bar_fail_parts.append(f"hwsync {hws}>{BARRIER_MAX_HWSYNC}")
    if isy > BARRIER_MAX_ISYNC:
        bar_fail_parts.append(f"isync {isy}>{BARRIER_MAX_ISYNC}")
    if weighted > BARRIER_MAX_WEIGHTED:
        bar_fail_parts.append(f"weighted {weighted}>{BARRIER_MAX_WEIGHTED}")
    gates["TWIN_BARRIER_BUDGET"] = {
        "passed": bar_ok,
        "value": {"lwsync": lws, "hwsync": hws, "isync": isy, "weighted": weighted},
        "threshold": {
            "lwsync": BARRIER_MAX_LWSYNC,
            "hwsync": BARRIER_MAX_HWSYNC,
            "isync": BARRIER_MAX_ISYNC,
            "weighted": BARRIER_MAX_WEIGHTED,
        },
        "detail": (
            f"lwsync={lws} hwsync={hws} isync={isy} weighted={weighted}"
            + ("" if bar_ok else " — EXCEEDED: " + ", ".join(bar_fail_parts))
        ),
    }

    tb32_found = bool(audit.get("tb32_found", False))
    tb32_n = int(audit.get("tb32_insn_count", 0))
    tb32_insns = audit.get("tb32_insns") or []
    tb32_mnems_ok = True
    if tb32_insns:
        joined = " ".join(s.lower() for s in tb32_insns)
        tb32_mnems_ok = ("mftb" in joined or "mfspr" in joined) and ("blr" in joined)
    tb32_ok = tb32_found and (1 <= tb32_n <= TB32_MAX_INSNS) and tb32_mnems_ok
    gates["TWIN_TB32_INLINE"] = {
        "passed": tb32_ok,
        "value": tb32_n if tb32_found else None,
        "threshold": f"<= {TB32_MAX_INSNS} insns (mftb + blr)",
        "detail": (
            f"acnh_read_tb32={tb32_n} insns ({'; '.join(tb32_insns)})"
            if tb32_found
            else "acnh_read_tb32 symbol not found in ELF disassembly"
        ),
    }

    return gates


def audit_binary(
    elf_path: str | Path,
    title_code_dir: str | Path | None = None,
    hot_list_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run static Espresso PPC750CL audit on `acnh.elf` and staged Wii U RPL artifacts."""
    elf_p = Path(elf_path)
    if not elf_p.is_file():
        raise FileNotFoundError(f"ELF binary not found: {elf_p}")

    code_dir: Path | None = Path(title_code_dir) if title_code_dir is not None else None
    if code_dir is None:
        for cand in (elf_p.parent / "title" / "code", REPO_ROOT / "build" / "title" / "code"):
            if cand.is_dir():
                code_dir = cand
                break

    hl_path: Path | None = Path(hot_list_path) if hot_list_path is not None else discover_hot_list_path(elf_p, code_dir)

    objdump_bin = find_ppc_tool("powerpc-eabi-objdump")
    readelf_bin = find_ppc_tool("powerpc-eabi-readelf")
    nm_bin = find_ppc_tool("powerpc-eabi-nm")

    elf_scan = _scan_elf_barriers_and_tb32(elf_p, objdump_bin, readelf_bin)

    hot_addrs_list: set[int] = set()
    hot_names_list: set[str] = set()
    hot_list_total = 0
    if hl_path is not None and hl_path.is_file():
        hot_addrs_list, hot_names_list, hot_list_total = _parse_hot_list(hl_path)

    hot_fn_count: int | None = None
    hot_fn_count_source: str | None = None
    hot_text_bytes: int | None = None
    hot_list_matched: int | None = None
    hot_coverage_pct: float | None = None
    hot_fn_ratio_pct: float | None = None
    hot_rpl_path: Path | None = None
    cold_rpl_count = 0
    cold_rpl_text_bytes = 0
    cold_rpl_breakdown: dict[str, dict[str, int]] = {}
    cos_max_codesize: int | None = None
    extra_rpl_text_bytes = 0

    if code_dir is not None and code_dir.is_dir():
        cand_hot = code_dir / "acnh_hot_0.rpl"
        if not cand_hot.is_file():
            # Fallback to build/acnh_hot_0.rpl or build/rpls/acnh_hot_0.rpl if adjacent
            for alt in (elf_p.parent / "acnh_hot_0.rpl", elf_p.parent / "rpls" / "acnh_hot_0.rpl"):
                if alt.is_file():
                    cand_hot = alt
                    break
        if cand_hot.is_file():
            hot_rpl_path = cand_hot
            hinfo = _read_elf_or_rpl_info(cand_hot, readelf_bin=readelf_bin, nm_bin=nm_bin)
            hot_fn_count = hinfo["fn_count"]
            hot_fn_count_source = hinfo["fn_count_source"]
            hot_text_bytes = hinfo["text_bytes"]

            if hot_list_total > 0:
                hot_fn_ratio_pct = round(100.0 * hot_fn_count / hot_list_total, 2)
                if hot_addrs_list and hinfo["fn_addrs"]:
                    hot_list_matched = len(hinfo["fn_addrs"] & hot_addrs_list)
                    hot_coverage_pct = round(100.0 * hot_list_matched / hot_list_total, 2)
                elif hot_names_list and hinfo["fn_prefix_syms"]:
                    hot_list_matched = len(hinfo["fn_prefix_syms"] & hot_names_list)
                    hot_coverage_pct = round(100.0 * hot_list_matched / hot_list_total, 2)
                else:
                    hot_list_matched = min(hot_fn_count, hot_list_total)
                    hot_coverage_pct = round(100.0 * hot_list_matched / hot_list_total, 2)

        for cold_p in sorted(code_dir.glob("acnh_main_*.rpl")):
            cinfo = _read_elf_or_rpl_info(cold_p, readelf_bin=readelf_bin, nm_bin=nm_bin)
            cold_rpl_count += 1
            cold_rpl_text_bytes += cinfo["text_bytes"]
            cold_rpl_breakdown[cold_p.name] = {
                "text_bytes": cinfo["text_bytes"],
                "fn_count": cinfo["fn_count"],
            }

        for extra_name in ("acnh_sdk_0.rpl", "acnh_rt.rpl"):
            ep = code_dir / extra_name
            if ep.is_file():
                try:
                    einfo = _read_elf_or_rpl_info(ep, readelf_bin=readelf_bin, nm_bin=nm_bin)
                    extra_rpl_text_bytes += einfo["text_bytes"]
                except Exception:
                    pass

        cos_max_codesize = _parse_cos_xml(code_dir / "cos.xml")

    total_code_bytes = (
        elf_scan["elf_total_text_bytes"]
        + (hot_text_bytes or 0)
        + cold_rpl_text_bytes
        + extra_rpl_text_bytes
    )

    result: dict[str, Any] = {
        "elf_path": str(elf_p),
        "title_code_dir": str(code_dir) if code_dir else None,
        "hot_rpl_path": str(hot_rpl_path) if hot_rpl_path else None,
        "hot_list_path": str(hl_path) if hl_path else None,
        "tools": {
            "objdump": objdump_bin,
            "readelf": readelf_bin,
            "nm": nm_bin,
        },
        "elf_text_bytes": elf_scan["elf_text_bytes"],
        "elf_hot_text_bytes": elf_scan["elf_hot_text_bytes"],
        "elf_total_text_bytes": elf_scan["elf_total_text_bytes"],
        "elf_text_sections": elf_scan["text_sections"],
        "barriers": elf_scan["barriers"],
        "weighted_barriers": elf_scan["weighted_barriers"],
        "tb32_found": elf_scan["tb32_found"],
        "tb32_insn_count": elf_scan["tb32_insn_count"],
        "tb32_insns": elf_scan["tb32_insns"],
        "hot_fn_count": hot_fn_count,
        "hot_fn_count_source": hot_fn_count_source,
        "hot_text_bytes": hot_text_bytes,
        "hot_text_mib": round(hot_text_bytes / 1048576.0, 3) if hot_text_bytes is not None else None,
        "hot_list_total": hot_list_total,
        "hot_list_matched": hot_list_matched,
        "hot_coverage_pct": hot_coverage_pct,
        "hot_fn_ratio_pct": hot_fn_ratio_pct,
        "cold_rpl_count": cold_rpl_count,
        "cold_rpl_text_bytes": cold_rpl_text_bytes,
        "cold_rpl_text_mib": round(cold_rpl_text_bytes / 1048576.0, 3),
        "cold_rpl_breakdown": cold_rpl_breakdown,
        "cos_max_codesize": cos_max_codesize,
        "cos_max_codesize_hex": f"0x{cos_max_codesize:08x}" if cos_max_codesize is not None else None,
        "cos_max_codesize_mib": round(cos_max_codesize / 1048576.0, 2) if cos_max_codesize is not None else None,
        "total_code_bytes": total_code_bytes,
        "total_code_mib": round(total_code_bytes / 1048576.0, 2),
    }

    gates = evaluate_static_gates(result)
    result["gates"] = gates
    result["static_gates_ok"] = all(g["passed"] for g in gates.values())
    return result


# ---------------------------------------------------------------------------
# Runtime Log Parser & Telemetry Extractor
# ---------------------------------------------------------------------------

def _safe_float(val: str) -> float | None:
    try:
        return float(val.rstrip("%msKMG"))
    except ValueError:
        return None


def _parse_kv_pairs(segment: str) -> dict[str, str]:
    return {m.group(1): m.group(2) for m in _RE_KV.finditer(segment)}


def _parse_val_and_cnt(raw: str) -> tuple[float | None, int | None]:
    if "/" in raw:
        a, b = raw.split("/", 1)
        fa = _safe_float(a)
        try:
            ib = int(b)
        except ValueError:
            ib = None
        return fa, ib
    return _safe_float(raw), None


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = min(len(s) - 1, lo + 1)
    frac = k - lo
    return s[lo] + frac * (s[hi] - s[lo])


def _stats_summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "median": round(statistics.median(values), 3),
        "p90": round(_percentile(values, 90.0), 3),
        "mean": round(statistics.mean(values), 3),
    }


def _aggregate_bucket(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute median/p90/mean statistics for a scene bucket."""
    fields = (
        "fps", "ft_ms", "draws", "passes", "c1_active_ms", "cpu_work_ms", "cpu_wait_ms",
        "rep_ms", "gpu_ms", "amc_ms", "mdl_ms", "rdr_ms", "shd_ms", "ui_ms", "sub_ms",
        "oth_ms", "oth_act_ms", "game_phases_ms", "amc_c0_ms", "amc_c2_ms", "rnd_c0_ms",
        "rnd_c2_ms", "shd_c2_ms", "amc_smp_ms", "rnd_smp_ms", "kwait_ms", "c1_wall_ms", "gap_ms",
    )
    out: dict[str, Any] = {"count": len(samples)}
    for fld in fields:
        vals = [float(s[fld]) for s in samples if s.get(fld) is not None]
        if vals:
            out[fld] = _stats_summary(vals)
    return out


def _detect_platform(
    lines: list[str],
    mem2_banner_mb: int | None,
    arena_mb: int | None,
    io_stats_last: dict[str, Any] | None,
    twin_windows: list[dict[str, Any]],
    mainfield_bucket: dict[str, Any],
    all3d_bucket: dict[str, Any],
) -> dict[str, Any]:
    """Auto-detect whether a log originated from Cemu or Real Wii U hardware."""
    cemu_score = 0
    wiiu_score = 0
    evidence: list[str] = []

    has_osconsole = any("[OSConsole]" in l for l in lines[:200])
    if has_osconsole:
        cemu_score += 4
        evidence.append("[OSConsole] Cemu log prefix")

    if any("Cemu" in l for l in lines[:80]):
        cemu_score += 3
        evidence.append("Cemu banner")

    if mem2_banner_mb is not None:
        if mem2_banner_mb >= 950:
            cemu_score += 3
            evidence.append(f"MEM2={mem2_banner_mb}M (Cemu extended arena)")
        elif 800 <= mem2_banner_mb <= 870:
            wiiu_score += 3
            evidence.append(f"MEM2={mem2_banner_mb}M (Retail/Aroma Wii U)")

    if arena_mb is not None:
        if arena_mb >= 800:
            cemu_score += 2
            evidence.append(f"guest_arena={arena_mb}MiB (Cemu)")
        elif 700 <= arena_mb <= 780 and (mem2_banner_mb is None or mem2_banner_mb < 900):
            wiiu_score += 1
            evidence.append(f"guest_arena={arena_mb}MiB (Retail policy)")

    if io_stats_last and io_stats_last.get("disk_mb", 0) >= 10.0 and io_stats_last.get("io_ms", 0) > 0:
        mbps = io_stats_last["disk_mb"] / (io_stats_last["io_ms"] / 1000.0)
        if mbps >= 80.0:
            cemu_score += 3
            evidence.append(f"FS throughput={mbps:.0f} MB/s (host SSD / Cemu)")
        elif mbps <= 30.0:
            wiiu_score += 3
            evidence.append(f"FS throughput={mbps:.1f} MB/s (Wii U SD/IOS-FS)")

    if any(w.get("sim_io_ms", 0.0) > 0.0 or w.get("sim_gpu_ms", 0.0) > 0.0 or w.get("timing", 0) > 0 for w in twin_windows):
        cemu_score += 3
        evidence.append("[ACNH/TWIN] Hardware-Twin timing simulator active (Cemu)")

    if any("[bot] ACNH Automated Gameplay Bot ENABLED" in l for l in lines[:40]):
        cemu_score += 1
        evidence.append("Automated gameplay bot enabled")

    ref_b = mainfield_bucket if mainfield_bucket.get("count", 0) > 0 else all3d_bucket
    if ref_b.get("count", 0) > 0:
        rep_med = (ref_b.get("rep_ms") or {}).get("median")
        gpu_med = (ref_b.get("gpu_ms") or {}).get("median")
        c1_med = (ref_b.get("c1_active_ms") or {}).get("median")
        if rep_med is not None and gpu_med is not None:
            if rep_med >= 8.0 and gpu_med >= 15.0:
                wiiu_score += 2
                evidence.append(f"rep={rep_med:.1f}ms gpu={gpu_med:.1f}ms (Real Wii U Latte/Espresso)")
            elif rep_med <= 5.0 and gpu_med <= 12.0:
                cemu_score += 2
                evidence.append(f"rep={rep_med:.1f}ms gpu={gpu_med:.1f}ms (Cemu host GPU)")
        elif c1_med is not None:
            if c1_med >= 42.0:
                wiiu_score += 1
                evidence.append(f"c1_active={c1_med:.1f}ms (Espresso range)")
            elif c1_med <= 32.0:
                cemu_score += 1
                evidence.append(f"c1_active={c1_med:.1f}ms (Cemu range)")

    if wiiu_score > cemu_score and wiiu_score >= 2:
        platform = "real_wiiu"
    elif cemu_score > wiiu_score and cemu_score >= 1:
        platform = "cemu"
    else:
        platform = "unknown"

    return {
        "platform": platform,
        "cemu_score": cemu_score,
        "wiiu_score": wiiu_score,
        "evidence": evidence,
    }


def parse_runtime_log(log_path: str | Path) -> dict[str, Any]:
    """Parse all telemetry, events, and scene buckets from an `acnh_wiiu.log` or `cemu.log`."""
    p = Path(log_path)
    text = p.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    stage = "BOOT"
    seen_mainfield = False
    in_indoor = False
    in_3d_ever = False
    last_ts: float | None = None
    last_movie_drain_ts: float | None = None
    last_movie_drain_line: int | None = None
    has_stage_markers = False
    has_heap_scene_markers = False

    mem2_banner_mb: int | None = None
    arena_mb: int | None = None
    log_hot_fn_count: int | None = None
    io_stats_last: dict[str, Any] | None = None

    # Ordered frame records indexed by frame number (plus list for unnumbered synthetic lines)
    frame_records: list[dict[str, Any]] = []
    frame_by_num: dict[int, dict[str, Any]] = {}

    twin_windows: list[dict[str, Any]] = []
    mem_samples: list[dict[str, Any]] = []
    cpuprof_mod_samples: list[dict[str, float]] = []

    cmdbuf_trim_total = 0
    cmdbuf_trim_steady = 0
    cmdbuf_max_kib: int | None = None

    rom_tables_evict_total = 0
    rom_tables_evict_non_movie = 0
    rom_tables_evict_movie = 0
    rom_tables_reload_total = 0
    rom_tables_reload_ms_total = 0.0

    upload_incomplete_count = 0
    oom_null_total = 0
    oom_null_benign = 0
    oom_null_gameplay = 0
    oom_null_gameplay_samples: list[str] = []

    t2w_nonzero_count = 0
    t2w_max = 0
    fb_rate_values: list[float] = []
    ui_boost_on_count = 0
    ui_boost_timeout_count = 0
    mailbox_events = 0
    cpost_events = 0
    stage_transitions: list[dict[str, Any]] = []

    def get_or_create_frame(
        fnum: int | None, st: str, seen_mf: bool, indoor: bool, ts: float | None
    ) -> dict[str, Any]:
        if fnum is not None and fnum in frame_by_num:
            return frame_by_num[fnum]
        rec: dict[str, Any] = {
            "f": fnum,
            "ts": ts,
            "stage": st,
            "seen_mainfield": seen_mf,
            "in_indoor": indoor,
        }
        frame_records.append(rec)
        if fnum is not None:
            frame_by_num[fnum] = rec
        return rec

    for line_idx, raw_line in enumerate(lines):
        line = raw_line.strip()
        if not line:
            continue

        m_ts = _RE_RUNTIME_TS.search(line)
        if m_ts:
            last_ts = float(m_ts.group(1))

        if mem2_banner_mb is None and "MEM2=" in line:
            m_m2 = _RE_MEM2_BANNER.search(line)
            if m_m2:
                mem2_banner_mb = int(m_m2.group(1))

        if arena_mb is None and "guest arena:" in line:
            m_ar = _RE_ARENA_SIZE.search(line)
            if m_ar:
                arena_mb = int(m_ar.group(1))

        if log_hot_fn_count is None and ("hot_0" in line):
            m_h0 = _RE_HOT0_LOG.search(line)
            if m_h0:
                log_hot_fn_count = int(m_h0.group(1) or m_h0.group(2))

        if _RE_MOVIE_DRAIN.search(line):
            last_movie_drain_ts = last_ts
            last_movie_drain_line = line_idx

        m_st = _RE_STAGE.search(line)
        if m_st:
            stage = m_st.group(1)
            has_stage_markers = True
            in_indoor = False
            if "MainField" in stage or "FrontOfAirPort" in stage:
                seen_mainfield = True
            stage_transitions.append({"ts": last_ts, "stage": stage})

        if "ExpHeap::tryCreate(" in line:
            if _RE_INDOOR_ENTER.search(line):
                in_indoor = True
                has_heap_scene_markers = True
            elif _RE_INDOOR_EXIT.search(line):
                in_indoor = False
                has_heap_scene_markers = True

        if "[fs] io_stats" in line:
            m_io = _RE_IO_STATS.search(line)
            if m_io:
                io_ms = float(m_io.group(5))
                disk_mb = float(m_io.group(3))
                io_stats_last = {
                    "tag": m_io.group(1),
                    "reads": int(m_io.group(2)),
                    "disk_mb": disk_mb,
                    "out_mb": float(m_io.group(4)),
                    "io_ms": io_ms,
                    "decomp_ms": float(m_io.group(6)),
                    "lz4_misses": int(m_io.group(7)) if m_io.group(7) else 0,
                    "disk_mb_per_s": round(disk_mb / (io_ms / 1000.0), 2) if io_ms > 0 else None,
                }

        # [ACNH/5S]
        if "[ACNH/5S]" in line:
            kv = _parse_kv_pairs(line.split("[ACNH/5S]", 1)[1])
            fnum = int(float(kv["f"])) if "f" in kv else None
            rec = get_or_create_frame(fnum, stage, seen_mainfield, in_indoor, last_ts)
            if "fps" in kv:
                rec["fps"] = _safe_float(kv["fps"])
            if "ft" in kv:
                rec["ft_ms"] = _safe_float(kv["ft"])
            elif rec.get("fps") and rec["fps"] > 0.1:
                rec["ft_ms"] = 1000.0 / rec["fps"]
            if "draws" in kv:
                d = _safe_float(kv["draws"])
                rec["draws"] = int(round(d)) if d is not None else None
                min_3d_d = 80 if in_indoor else 150
                if rec["draws"] is not None and rec["draws"] >= min_3d_d:
                    in_3d_ever = True
            if "passes" in kv:
                rec["passes"] = _safe_float(kv["passes"])
            if "cpu_work_ms" in kv:
                rec["cpu_work_ms"] = _safe_float(kv["cpu_work_ms"])
            if "cpu_wait_ms" in kv:
                rec["cpu_wait_ms"] = _safe_float(kv["cpu_wait_ms"])
            if "rep_ms" in kv:
                rec["rep_ms"] = _safe_float(kv["rep_ms"])
            if "gpu_ms" in kv:
                rec["gpu_ms"] = _safe_float(kv["gpu_ms"])
            for k_act in ("c1_active_ms", "c1_active", "c1_act"):
                if k_act in kv:
                    rec["c1_active_ms"] = _safe_float(kv[k_act])
                    rec["_c1_from_sum"] = False
                    break
            if rec.get("c1_active_ms") is None and rec.get("cpu_work_ms") is not None:
                rec["c1_active_ms"] = rec["cpu_work_ms"]
            continue

        # [ACNH/C1]
        if "[ACNH/C1]" in line:
            kv = _parse_kv_pairs(line.split("[ACNH/C1]", 1)[1])
            fnum = int(float(kv["f"])) if "f" in kv else None
            rec = get_or_create_frame(fnum, stage, seen_mainfield, in_indoor, last_ts)
            if "fps" in kv and rec.get("fps") is None:
                rec["fps"] = _safe_float(kv["fps"])
            if "ft" in kv and rec.get("ft_ms") is None:
                rec["ft_ms"] = _safe_float(kv["ft"])
            elif rec.get("ft_ms") is None and rec.get("fps") and rec["fps"] > 0.1:
                rec["ft_ms"] = 1000.0 / rec["fps"]
            if "draws" in kv and rec.get("draws") is None:
                d = _safe_float(kv["draws"])
                rec["draws"] = int(round(d)) if d is not None else None
                min_3d_d = 80 if in_indoor else 150
                if rec["draws"] is not None and rec["draws"] >= min_3d_d:
                    in_3d_ever = True
            for k_act in ("c1_active_ms", "c1_active", "c1_act"):
                if k_act in kv and rec.get("c1_active_ms") is None:
                    rec["c1_active_ms"] = _safe_float(kv[k_act])
                    rec["_c1_from_sum"] = False
                    break
            for ph_key, dst_key in (
                ("amc", "amc_ms"), ("mdl", "mdl_ms"), ("rdr", "rdr_ms"),
                ("shd", "shd_ms"), ("ui", "ui_ms"), ("sub", "sub_ms"),
                ("oth", "oth_ms"), ("gap", "gap_ms"),
            ):
                if ph_key in kv:
                    rec[dst_key] = _safe_float(kv[ph_key])
            for smp_key, dst_key in (
                ("amc_c0", "amc_c0_ms"), ("amc_c2", "amc_c2_ms"),
                ("rnd_c0", "rnd_c0_ms"), ("rnd_c2", "rnd_c2_ms"),
                ("shd_c2", "shd_c2_ms"),
            ):
                if smp_key in kv:
                    v, cnt = _parse_val_and_cnt(kv[smp_key])
                    rec[dst_key] = v
                    if cnt is not None:
                        rec[f"{smp_key}_cnt"] = cnt
            if rec.get("amc_c0_ms") is not None or rec.get("amc_c2_ms") is not None:
                rec["amc_smp_ms"] = (rec.get("amc_c0_ms") or 0.0) + (rec.get("amc_c2_ms") or 0.0)
            if rec.get("rnd_c0_ms") is not None or rec.get("rnd_c2_ms") is not None:
                rec["rnd_smp_ms"] = (rec.get("rnd_c0_ms") or 0.0) + (rec.get("rnd_c2_ms") or 0.0)
            if rec.get("c1_active_ms") is None:
                ph_vals = [rec.get(k) for k in ("amc_ms", "mdl_ms", "rdr_ms", "shd_ms", "ui_ms", "sub_ms", "oth_ms") if rec.get(k) is not None]
                if ph_vals:
                    rec["c1_active_ms"] = sum(ph_vals)
                    rec["_c1_from_sum"] = True
            continue

        # [ACNH/C1W]
        if "[ACNH/C1W]" in line:
            seg = line.split("[ACNH/C1W]", 1)[1]
            kv = _parse_kv_pairs(seg)
            fnum = int(float(kv["f"])) if "f" in kv else None
            rec = get_or_create_frame(fnum, stage, seen_mainfield, in_indoor, last_ts)
            if "kwait" in kv:
                rec["kwait_ms"] = _safe_float(kv["kwait"])
            if "c1_wall" in kv:
                rec["c1_wall_ms"] = _safe_float(kv["c1_wall"])
            if "act" in kv and (rec.get("c1_active_ms") is None or rec.get("_c1_from_sum")):
                rec["c1_active_ms"] = _safe_float(kv["act"])
                rec["_c1_from_sum"] = False
            if "wait" in kv and rec.get("cpu_wait_ms") is None:
                rec["cpu_wait_ms"] = _safe_float(kv["wait"])
            if "rep" in kv and rec.get("rep_ms") is None:
                rec["rep_ms"] = _safe_float(kv["rep"])
            continue

        # [ACNH/TWIN]
        if "[ACNH/TWIN]" in line:
            kv = _parse_kv_pairs(line.split("[ACNH/TWIN]", 1)[1])
            win_f = int(float(kv.get("win", "300")))
            if win_f <= 0:
                win_f = 300
            scale_300 = 300.0 / float(win_f)
            trims = int(float(kv.get("trims", "0")))
            dcf_kb = int(float(kv.get("dcf_kb", "0")))
            dcs_kb = int(float(kv.get("dcs_kb", "0")))
            near_movie = (
                (
                    last_movie_drain_ts is not None
                    and last_ts is not None
                    and 0.0 <= (last_ts - last_movie_drain_ts) <= 15.0
                )
                or (
                    last_ts is None
                    and last_movie_drain_line is not None
                    and 0 <= (line_idx - last_movie_drain_line) <= 10
                )
            )
            twin_windows.append({
                "f": int(float(kv.get("f", "0"))),
                "ts": last_ts,
                "stage": stage,
                "in_3d": in_3d_ever,
                "near_movie_drain": near_movie,
                "win": win_f,
                "trims": trims,
                "trims_per_300f": round(trims * scale_300, 2),
                "trim_ms": float(kv.get("trim_ms", "0.0")),
                "dcf": int(float(kv.get("dcf", "0"))),
                "dcf_kb": dcf_kb,
                "dcf_kb_per_300f": round(dcf_kb * scale_300, 2),
                "dcs": int(float(kv.get("dcs", "0"))),
                "dcs_kb": dcs_kb,
                "dcs_kb_per_300f": round(dcs_kb * scale_300, 2),
                "fifo_w": int(float(kv.get("fifo_w", "0"))),
                "fifo_w_per_300f": round(int(float(kv.get("fifo_w", "0"))) * scale_300, 2),
                "fifo_max_us": int(float(kv.get("fifo_max_us", "0"))),
                "tbl_ev": int(float(kv.get("tbl_ev", "0"))),
                "vbo_ev": int(float(kv.get("vbo_ev", "0"))),
                "tex_ev": int(float(kv.get("tex_ev", "0"))),
                "uib_n": int(float(kv.get("uib_n", "0"))),
                "uib_ms": int(float(kv.get("uib_ms", "0"))),
                "sim_io_ms": float(kv.get("sim_io_ms", "0.0")),
                "sim_gpu_ms": float(kv.get("sim_gpu_ms", "0.0")),
                "timing": int(float(kv.get("timing", "0"))),
            })
            continue

        # [ACNH/MEM]
        if "[ACNH/MEM]" in line:
            kv = _parse_kv_pairs(line.split("[ACNH/MEM]", 1)[1])
            parsed_mem = {k: _safe_float(v) for k, v in kv.items() if _safe_float(v) is not None}
            if parsed_mem:
                parsed_mem["ts"] = last_ts
                mem_samples.append(parsed_mem)
            continue

        # [cpuprof] module hit shares
        if "[cpuprof" in line:
            matches = _RE_CPUPROF_MOD_PAIR.findall(line)
            if matches:
                mod_row = {"hot_rpl_pct": 0.0, "cold_rpl_pct": 0.0, "rpx_pct": 0.0, "rt_rpl_pct": 0.0}
                for mod_name, pct_s in matches:
                    pct = float(pct_s)
                    low = mod_name.lower()
                    if "hot_0" in low:
                        mod_row["hot_rpl_pct"] += pct
                    elif "main_" in low or "cold" in low:
                        mod_row["cold_rpl_pct"] += pct
                    elif "acnh_rt" in low or low == "rt_rpl":
                        mod_row["rt_rpl_pct"] += pct
                    elif "rpx" in low:
                        mod_row["rpx_pct"] += pct
                cpuprof_mod_samples.append(mod_row)

        # Legacy / fallback event counters
        if _RE_CMDBUF_TRIM.search(line):
            cmdbuf_trim_total += 1
            if in_3d_ever:
                cmdbuf_trim_steady += 1
            m_kib = _RE_CMDBUF_NOW_KIB.search(line)
            if m_kib:
                kb = int(m_kib.group(1))
                cmdbuf_max_kib = kb if cmdbuf_max_kib is None else max(cmdbuf_max_kib, kb)

        if _RE_ROM_TABLES_EVICT.search(line):
            rom_tables_evict_total += 1
            near_movie_ev = (
                (
                    last_movie_drain_ts is not None
                    and last_ts is not None
                    and 0.0 <= (last_ts - last_movie_drain_ts) <= 10.0
                )
                or (
                    last_ts is None
                    and last_movie_drain_line is not None
                    and 0 <= (line_idx - last_movie_drain_line) <= 10
                )
            )
            is_movie = (
                "movie_drain=1" in line.lower()
                or ("3d=0" in line and near_movie_ev)
            )
            if is_movie:
                rom_tables_evict_movie += 1
            else:
                rom_tables_evict_non_movie += 1

        if _RE_ROM_TABLES_RELOAD.search(line):
            rom_tables_reload_total += 1
            m_rms = _RE_RELOAD_MS.search(line)
            if m_rms:
                rom_tables_reload_ms_total += float(m_rms.group(1))

        if _RE_UPLOAD_INCOMPLETE.search(line):
            upload_incomplete_count += 1

        if _RE_OOM_NULL.search(line):
            oom_null_total += 1
            if _RE_BENIGN_OOM_STUB.search(line):
                oom_null_benign += 1
            else:
                oom_null_gameplay += 1
                if len(oom_null_gameplay_samples) < 5:
                    oom_null_gameplay_samples.append(line[:200])

        m_t2w = _RE_T2W.search(line)
        if m_t2w:
            v = int(m_t2w.group(1))
            if v > 0:
                t2w_nonzero_count += 1
                t2w_max = max(t2w_max, v)

        for m_fb in _RE_FB_RATE.finditer(line):
            fb_rate_values.append(float(m_fb.group(1)))

        if _RE_UI_BOOST_ON.search(line):
            ui_boost_on_count += 1
        m_uib_off = _RE_UI_BOOST_OFF.search(line)
        if m_uib_off and "timeout" in m_uib_off.group(1).lower():
            ui_boost_timeout_count += 1

        if _RE_MAILBOX.search(line):
            mailbox_events += 1
        if _RE_CPOST.search(line):
            cpost_events += 1

    # Compute per-frame game_phases_ms and oth_act_ms (stripping [ACNH/C1W] kwait from oth)
    for rec in frame_records:
        game_vals = [
            float(rec[k])
            for k in ("amc_ms", "mdl_ms", "rdr_ms", "shd_ms", "ui_ms", "sub_ms")
            if rec.get(k) is not None
        ]
        if len(game_vals) >= 2:
            game_sum = sum(game_vals)
            rec["game_phases_ms"] = game_sum
            if rec.get("oth_ms") is not None:
                oth_val = float(rec["oth_ms"])
                kw_val = rec.get("kwait_ms")
                c1_val = rec.get("c1_active_ms")
                if (
                    kw_val is not None
                    and float(kw_val) > 0.0
                    and c1_val is not None
                    and (game_sum + oth_val) > float(c1_val) + 0.5
                ):
                    oth_val = max(0.0, oth_val - float(kw_val))
                rec["oth_act_ms"] = oth_val

    # Classify frame samples into scene buckets: cTitle, MainField, Indoor, All_3D
    ctitle_samples: list[dict[str, Any]] = []
    mainfield_samples: list[dict[str, Any]] = []
    mainfield_all3d_samples: list[dict[str, Any]] = []
    indoor_samples: list[dict[str, Any]] = []
    all3d_samples: list[dict[str, Any]] = []

    steady_3d_frames_span = 0
    first_3d_f: int | None = None
    last_3d_f: int | None = None

    for rec in frame_records:
        draws = rec.get("draws")
        fps = rec.get("fps")
        c1_act = rec.get("c1_active_ms")
        cpu_work = rec.get("cpu_work_ms")

        # Exclude single-frame boot/loading stalls
        if cpu_work is not None and cpu_work >= 250.0:
            continue
        if fps is not None and fps < 1.0:
            continue
        if c1_act is None and draws is None:
            continue

        st_low = (rec.get("stage") or "").lower()
        seen_mf = bool(rec.get("seen_mainfield"))
        in_ind = bool(rec.get("in_indoor"))
        explicit_indoor_stage = (
            "mainfield" not in st_low
            and "frontofairport" not in st_low
            and any(k in st_low for k in ("tent", "house", "indoor", "shop", "museum"))
        )
        # Resident Services Tent / small rooms render true 3D at 88..149 draws (2D fades are 39..57)
        min_3d_draws = 80 if (in_ind or explicit_indoor_stage) else 150
        is_3d = (draws is not None and draws >= min_3d_draws) or (draws is None and c1_act is not None and c1_act >= 5.0)
        if not is_3d:
            continue

        all3d_samples.append(rec)
        if rec.get("f") is not None:
            if first_3d_f is None:
                first_3d_f = rec["f"]
            last_3d_f = rec["f"]

        if "title" in st_low:
            ctitle_samples.append(rec)
        elif in_ind:
            indoor_samples.append(rec)
        elif "mainfield" in st_low or "frontofairport" in st_low:
            mainfield_all3d_samples.append(rec)
            if draws is None or draws >= 650:
                mainfield_samples.append(rec)
            elif not has_heap_scene_markers:
                # Fallback for stripped/synthetic logs lacking IndoorActorIdr/PageHolder_cMapMini heap markers
                indoor_samples.append(rec)
        elif explicit_indoor_stage:
            indoor_samples.append(rec)
        elif not has_stage_markers:
            # No [stage] markers (e.g., concise or synthetic log): classify by draws
            if draws is None or draws >= 650:
                mainfield_samples.append(rec)
                mainfield_all3d_samples.append(rec)
            elif not seen_mf:
                ctitle_samples.append(rec)
            else:
                indoor_samples.append(rec)
        else:
            # Stage markers exist (e.g. cGrowUp / cSaveGameClose): only infer indoor when heap markers absent
            if not has_heap_scene_markers and seen_mf and draws is not None and draws < 650:
                indoor_samples.append(rec)

    if first_3d_f is not None and last_3d_f is not None and last_3d_f > first_3d_f:
        steady_3d_frames_span = last_3d_f - first_3d_f

    buckets = {
        "cTitle": _aggregate_bucket(ctitle_samples),
        "MainField": _aggregate_bucket(mainfield_samples),
        "MainField_all3d": _aggregate_bucket(mainfield_all3d_samples),
        "Indoor": _aggregate_bucket(indoor_samples),
        "All_3D": _aggregate_bucket(all3d_samples),
    }

    # Summarize [ACNH/TWIN] windows (steady vs all)
    steady_twin = [w for w in twin_windows if w["in_3d"] or w["f"] > 300]
    if not steady_twin:
        steady_twin = list(twin_windows)

    has_twin = len(twin_windows) > 0
    if has_twin:
        twin_trims_max_300f = max(w["trims_per_300f"] for w in steady_twin)
        twin_trims_med_300f = statistics.median(w["trims_per_300f"] for w in steady_twin)
        twin_trim_ms_med_300f = statistics.median(w["trim_ms"] for w in steady_twin)
        twin_dcf_kb_med_300f = statistics.median(w["dcf_kb_per_300f"] for w in steady_twin)
        twin_dcs_kb_med_300f = statistics.median(w["dcs_kb_per_300f"] for w in steady_twin)
        twin_fifo_w_med_300f = statistics.median(w["fifo_w_per_300f"] for w in steady_twin)
        twin_fifo_max_us = max(w["fifo_max_us"] for w in steady_twin)
        twin_tbl_ev_total = sum(w["tbl_ev"] for w in twin_windows)
        twin_tbl_ev_non_movie = sum(w["tbl_ev"] for w in twin_windows if not w["near_movie_drain"])
        twin_vbo_ev_total = sum(w["vbo_ev"] for w in twin_windows)
        twin_tex_ev_total = sum(w["tex_ev"] for w in twin_windows)
        twin_uib_n_total = sum(w["uib_n"] for w in twin_windows)
        twin_uib_ms_total = sum(w["uib_ms"] for w in twin_windows)
    else:
        legacy_trims_300f = (
            round(cmdbuf_trim_steady * 300.0 / max(300.0, float(steady_3d_frames_span)), 2)
            if cmdbuf_trim_steady > 0
            else 0.0
        )
        twin_trims_max_300f = legacy_trims_300f
        twin_trims_med_300f = legacy_trims_300f
        twin_trim_ms_med_300f = 0.0
        twin_dcf_kb_med_300f = 0.0
        twin_dcs_kb_med_300f = 0.0
        twin_fifo_w_med_300f = 0.0
        twin_fifo_max_us = 0
        twin_tbl_ev_total = 0
        twin_tbl_ev_non_movie = 0
        twin_vbo_ev_total = 0
        twin_tex_ev_total = 0
        twin_uib_n_total = ui_boost_on_count
        twin_uib_ms_total = 0

    effective_tbl_ev_non_movie = max(twin_tbl_ev_non_movie, rom_tables_evict_non_movie)

    # Summarize [cpuprof] module hits
    cpuprof_summary: dict[str, Any] | None = None
    if cpuprof_mod_samples:
        cpuprof_summary = {
            "sample_count": len(cpuprof_mod_samples),
            "hot_rpl_pct": round(statistics.median(r["hot_rpl_pct"] for r in cpuprof_mod_samples), 2),
            "cold_rpl_pct": round(statistics.median(r["cold_rpl_pct"] for r in cpuprof_mod_samples), 2),
            "rpx_pct": round(statistics.median(r["rpx_pct"] for r in cpuprof_mod_samples), 2),
            "rt_rpl_pct": round(statistics.median(r["rt_rpl_pct"] for r in cpuprof_mod_samples), 2),
        }

    platform_info = _detect_platform(
        lines,
        mem2_banner_mb=mem2_banner_mb,
        arena_mb=arena_mb,
        io_stats_last=io_stats_last,
        twin_windows=twin_windows,
        mainfield_bucket=buckets["MainField"],
        all3d_bucket=buckets["All_3D"],
    )

    return {
        "log_path": str(p),
        "line_count": len(lines),
        "platform": platform_info["platform"],
        "platform_detection": platform_info,
        "mem2_banner_mb": mem2_banner_mb,
        "arena_mb": arena_mb,
        "log_hot_fn_count": log_hot_fn_count,
        "stage_transitions": stage_transitions,
        "has_heap_scene_markers": has_heap_scene_markers,
        "buckets": buckets,
        "has_twin_telemetry": has_twin,
        "twin_window_count": len(twin_windows),
        "twin_summary": {
            "steady_trims_max_per_300f": round(twin_trims_max_300f, 2),
            "steady_trims_med_per_300f": round(twin_trims_med_300f, 2),
            "steady_trim_ms_med_per_300f": round(twin_trim_ms_med_300f, 2),
            "steady_dcf_kb_med_per_300f": round(twin_dcf_kb_med_300f, 2),
            "steady_dcs_kb_med_per_300f": round(twin_dcs_kb_med_300f, 2),
            "steady_fifo_w_med_per_300f": round(twin_fifo_w_med_300f, 2),
            "steady_fifo_max_us": twin_fifo_max_us,
            "tbl_ev_total": twin_tbl_ev_total,
            "tbl_ev_non_movie": effective_tbl_ev_non_movie,
            "vbo_ev_total": twin_vbo_ev_total,
            "tex_ev_total": twin_tex_ev_total,
            "uib_n_total": twin_uib_n_total,
            "uib_ms_total": twin_uib_ms_total,
        },
        "cpuprof": cpuprof_summary,
        "mem_samples_count": len(mem_samples),
        "io_stats": io_stats_last,
        "events": {
            "cmdbuf_trim_total": cmdbuf_trim_total,
            "cmdbuf_trim_steady": cmdbuf_trim_steady,
            "cmdbuf_max_kib": cmdbuf_max_kib,
            "rom_tables_evict_total": rom_tables_evict_total,
            "rom_tables_evict_non_movie": rom_tables_evict_non_movie,
            "rom_tables_evict_movie": rom_tables_evict_movie,
            "rom_tables_reload_total": rom_tables_reload_total,
            "rom_tables_reload_ms_total": round(rom_tables_reload_ms_total, 1),
            "upload_incomplete_count": upload_incomplete_count,
            "oom_null_total": oom_null_total,
            "oom_null_benign": oom_null_benign,
            "oom_null_gameplay": oom_null_gameplay,
            "oom_null_gameplay_samples": oom_null_gameplay_samples,
            "t2w_nonzero_count": t2w_nonzero_count,
            "t2w_max": t2w_max,
            "fb_rate_max": max(fb_rate_values) if fb_rate_values else 0.0,
            "ui_boost_on_count": ui_boost_on_count,
            "ui_boost_timeout_count": ui_boost_timeout_count,
            "mailbox_events": mailbox_events,
            "cpost_events": cpost_events,
        },
    }


# ---------------------------------------------------------------------------
# Calibrated Real Wii U Espresso Predictor
# ---------------------------------------------------------------------------

def load_calibration(calibration_path: str | Path | None = None) -> dict[str, Any]:
    """Load calibration JSON from disk, falling back cleanly to DEFAULT_MODEL_PARAMS."""
    path = Path(calibration_path) if calibration_path is not None else DEFAULT_CALIBRATION_PATH
    if path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        params = dict(DEFAULT_MODEL_PARAMS)
        params.update(data.get("model_params") or {})
        return {
            "calibration_path": str(path),
            "loaded_from_disk": True,
            "model_params": params,
            "residuals": data.get("residuals") or {},
        }
    return {
        "calibration_path": str(path),
        "loaded_from_disk": False,
        "model_params": dict(DEFAULT_MODEL_PARAMS),
        "residuals": {},
    }


def _extract_phase_split(bucket: dict[str, Any]) -> tuple[float, float, dict[str, float]] | None:
    """Return normalized (game_ms, oth_act_ms, game_phase_map) summing to c1_active_ms, or None."""
    c1_stat = bucket.get("c1_active_ms")
    if not c1_stat:
        return None
    c1_med = float(c1_stat["median"])

    game_keys = ("amc", "mdl", "rdr", "shd", "ui", "sub")
    game_phases: dict[str, float] = {}
    for pk in game_keys:
        st = bucket.get(f"{pk}_ms")
        if st is not None:
            game_phases[pk] = float(st["median"])

    if len(game_phases) < 2:
        return None

    g_stat = bucket.get("game_phases_ms")
    game_raw = float(g_stat["median"]) if g_stat is not None else sum(game_phases.values())

    oa_stat = bucket.get("oth_act_ms")
    if oa_stat is not None:
        oth_raw = float(oa_stat["median"])
    elif bucket.get("oth_ms") is not None:
        oth_raw = float(bucket["oth_ms"]["median"])
        kwait_st = bucket.get("kwait_ms")
        if kwait_st is not None:
            kwait_med = float(kwait_st["median"])
            if (game_raw + oth_raw) > c1_med + 0.5 and kwait_med > 0.0:
                oth_raw = max(0.0, oth_raw - kwait_med)
    else:
        oth_raw = max(0.0, c1_med - game_raw)

    total = game_raw + oth_raw
    if total <= 0.1:
        return None

    norm = c1_med / total
    norm_game = game_raw * norm
    norm_oth = oth_raw * norm
    g_sum_parts = sum(game_phases.values())
    part_scale = (norm_game / g_sum_parts) if g_sum_parts > 0.01 else 1.0
    norm_parts = {pk: v * part_scale for pk, v in game_phases.items()}
    return norm_game, norm_oth, norm_parts


def _compute_base_wiiu_c1(bucket: dict[str, Any], params: dict[str, Any]) -> tuple[float | None, str]:
    """Compute base Espresso Core-1 active time from Cemu MainField/cTitle telemetry.

    When [ACNH/C1] phase splits (`amc`/`mdl`/`rdr`/`ui` + `oth_act`) are available,
    scales `game_phases` separately from `oth_act` using calibrated Espresso/Cemu
    factors (`k_game_base`, `k_oth_base`) so Cemu's ~6 ms fixed emulator `oth_act`
    floor is not over-multiplied by ~2.5x. Falls back cleanly to scalar `k_c1_base`
    when W.6 or simplified logs lack [ACNH/C1] phase telemetry.
    """
    c1_stat = bucket.get("c1_active_ms")
    if not c1_stat:
        return None, "missing_c1_active"
    c1_med = float(c1_stat["median"])
    k_base = float(params["k_c1_base"])

    split = _extract_phase_split(bucket)
    if split is not None and "k_game_base" in params and "k_oth_base" in params:
        norm_game, norm_oth, _ = split
        k_game = float(params["k_game_base"])
        k_oth = float(params["k_oth_base"])
        base = norm_game * k_game + norm_oth * k_oth
        return round(base, 3), "phase_split_game_oth"

    if split is not None:
        norm_game, norm_oth, norm_parts = split
        rel_w = params.get("phase_relative_weights") or {}
        base = (
            sum(val * (k_base * float(rel_w.get(pk, 1.0))) for pk, val in norm_parts.items())
            + norm_oth * (k_base * float(rel_w.get("oth", 1.0)))
        )
        return round(base, 3), "phase_weighted"

    return round(c1_med * k_base, 3), "c1_active_scalar"


def _compute_penalties(
    parsed: dict[str, Any],
    binary_audit: dict[str, Any] | None,
    params: dict[str, Any],
    bucket: dict[str, Any],
    *,
    is_ctitle: bool = False,
) -> dict[str, Any]:
    """Compute the 6 additive Cemu-invisible Real Wii U Espresso penalty terms."""
    # 1. cold_rpl_penalty_ms (from [cpuprof] cold-RPL share, binary_audit hot_0 coverage, or boot log hot_0 count)
    ref_cov = float(params["ref_hot_coverage"])
    w7_cov = float(params["w7_hot_coverage"])
    cov_span = max(0.05, ref_cov - w7_cov)
    full_drop_ms = float(params["cold_rpl_full_drop_ms"])
    ref_list_total = int(params["hot_list_reference_total"])

    cold_rpl_source = "assumed_healthy"
    actual_hot_cov: float | None = None
    cold_rpl_penalty = 0.0

    cpuprof = parsed.get("cpuprof")
    if cpuprof and (cpuprof.get("hot_rpl_pct", 0.0) + cpuprof.get("cold_rpl_pct", 0.0)) > 1.0:
        cold_share = float(cpuprof["cold_rpl_pct"]) / 100.0
        ref_cold = float(params["cpuprof_ref_cold_share"])
        cold_rpl_penalty = max(0.0, (cold_share - ref_cold) / cov_span) * full_drop_ms
        actual_hot_cov = max(0.0, min(1.0, 1.0 - cold_share))
        cold_rpl_source = f"cpuprof_cold_rpl={cpuprof['cold_rpl_pct']:.1f}%"
    elif binary_audit is not None and binary_audit.get("hot_fn_count") is not None:
        if binary_audit.get("hot_coverage_pct") is not None:
            actual_hot_cov = float(binary_audit["hot_coverage_pct"]) / 100.0
            cold_rpl_source = f"binary_audit_cov={binary_audit['hot_coverage_pct']:.1f}%"
        else:
            actual_hot_cov = min(1.0, float(binary_audit["hot_fn_count"]) / max(1, ref_list_total))
            cold_rpl_source = f"binary_audit_fns={binary_audit['hot_fn_count']}"
        cold_rpl_penalty = max(0.0, (ref_cov - actual_hot_cov) / cov_span) * full_drop_ms
    elif parsed.get("log_hot_fn_count") is not None:
        hfn = int(parsed["log_hot_fn_count"])
        actual_hot_cov = min(1.0, float(hfn) / max(1, ref_list_total))
        cold_rpl_penalty = max(0.0, (ref_cov - actual_hot_cov) / cov_span) * full_drop_ms
        cold_rpl_source = f"log_hot_0_fns={hfn}"

    if is_ctitle:
        cold_rpl_penalty *= float(params.get("cold_rpl_ctitle_factor", 0.75))

    # 2. barrier_delta_ms (credit for removing barriers, penalty for adding barriers vs W.7 baseline)
    barrier_delta_ms = 0.0
    if binary_audit is not None and binary_audit.get("barriers"):
        b = binary_audit["barriers"]
        bw = params["barrier_weights"]
        weighted = (
            float(b.get("lwsync", 0)) * float(bw["lwsync"])
            + float(b.get("hwsync", 0)) * float(bw["hwsync"])
            + float(b.get("isync", 0)) * float(bw["isync"])
        )
        ref_w = float(params["ref_weighted_barriers"])
        slope = float(params["barrier_ms_per_1000_weighted"]) / 1000.0
        clamp_lo, clamp_hi = params["barrier_delta_clamp_ms"]
        barrier_delta_ms = max(float(clamp_lo), min(float(clamp_hi), (weighted - ref_w) * slope))

    # 3. cmdbuf_thrash_ms (when trims per 300f > 2)
    twin_s = parsed["twin_summary"]
    trims_300f = float(twin_s["steady_trims_med_per_300f"])
    trim_ms_300f = float(twin_s["steady_trim_ms_med_per_300f"])
    free_trims = float(params["cmdbuf_free_trims_per_300f"])
    cmdbuf_thrash_ms = 0.0
    if trims_300f > free_trims:
        excess = trims_300f - free_trims
        by_count = excess * float(params["cmdbuf_ms_per_excess_trim"])
        by_ms = (trim_ms_300f * float(params["cmdbuf_trim_ms_espresso_scale"])) / 300.0
        cmdbuf_thrash_ms = min(float(params["cmdbuf_penalty_cap_ms"]), max(by_count, by_ms))

    # 4. dcflush_penalty_ms (proportional to dcf_kb & dcs_kb per 300f)
    dcf_kb_per_f = float(twin_s["steady_dcf_kb_med_per_300f"]) / 300.0
    dcs_kb_per_f = float(twin_s["steady_dcs_kb_med_per_300f"]) / 300.0
    dcflush_penalty_ms = min(
        float(params["dcflush_penalty_cap_ms"]),
        max(0.0, dcf_kb_per_f - float(params["dcflush_free_kb_per_frame"])) * float(params["dcflush_ms_per_kb_frame"])
        + max(0.0, dcs_kb_per_f - float(params["dcstore_free_kb_per_frame"])) * float(params["dcstore_ms_per_kb_frame"]),
    )

    # 5. fifo_stall_penalty_ms (g_gx2_fifo_pending waits)
    fifo_w_300f = float(twin_s["steady_fifo_w_med_per_300f"])
    fifo_max_us = float(twin_s["steady_fifo_max_us"])
    fifo_stall_penalty_ms = 0.0
    if fifo_w_300f > 0.0:
        if fifo_max_us > 0.0:
            fifo_stall_penalty_ms = min(
                float(params["fifo_penalty_cap_ms"]),
                (fifo_w_300f * (fifo_max_us / 1000.0) * float(params["fifo_avg_fraction_of_max"])) / 300.0,
            )
        elif fifo_w_300f > 5.0:
            fifo_stall_penalty_ms = min(float(params["fifo_penalty_cap_ms"]), (fifo_w_300f * 0.01) / 300.0)

    # 6. smp_starvation_penalty_ms (rnd_c0 + rnd_c2 collapsed while rdr is high)
    smp_starvation_penalty_ms = 0.0
    rdr_st = bucket.get("rdr_ms")
    rnd_st = bucket.get("rnd_smp_ms")
    if rdr_st is not None and rnd_st is not None:
        rdr_med = float(rdr_st["median"])
        rnd_med = float(rnd_st["median"])
        rdr_trig = float(params["smp_rdr_trigger_ms"])
        rnd_min = float(params["smp_rnd_min_ms"])
        if rdr_med >= rdr_trig and rnd_med < rnd_min:
            deficit = max(0.0, (rnd_min - rnd_med) / rnd_min)
            smp_starvation_penalty_ms = deficit * float(params["smp_starvation_max_penalty_ms"])

    total = (
        cold_rpl_penalty
        + barrier_delta_ms
        + cmdbuf_thrash_ms
        + dcflush_penalty_ms
        + fifo_stall_penalty_ms
        + smp_starvation_penalty_ms
    )
    return {
        "cold_rpl_penalty_ms": round(cold_rpl_penalty, 3),
        "cold_rpl_source": cold_rpl_source,
        "actual_hot_coverage": round(actual_hot_cov, 4) if actual_hot_cov is not None else None,
        "barrier_delta_ms": round(barrier_delta_ms, 3),
        "cmdbuf_thrash_ms": round(cmdbuf_thrash_ms, 3),
        "dcflush_penalty_ms": round(dcflush_penalty_ms, 3),
        "fifo_stall_penalty_ms": round(fifo_stall_penalty_ms, 3),
        "smp_starvation_penalty_ms": round(smp_starvation_penalty_ms, 3),
        "total_penalty_ms": round(total, 3),
    }


def predict_wiiu_performance(
    parsed: dict[str, Any],
    binary_audit: dict[str, Any] | None = None,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Predict Real Wii U Espresso `c1_active_ms` & FPS interval from parsed log + binary audit."""
    cal = calibration if calibration is not None else load_calibration()
    params = cal["model_params"]
    ft_oh = float(params["ft_overhead_ms"])
    rel_unc = float(params["uncertainty_rel_c1"])
    cal_rmse_fps = float((cal.get("residuals") or {}).get("rmse_fps", 0.0) or 0.0)
    min_unc_fps = max(float(params["min_uncertainty_fps"]), cal_rmse_fps)

    buckets = parsed["buckets"]
    mf_bucket = buckets["MainField"] if buckets["MainField"]["count"] > 0 else buckets["All_3D"]
    ct_bucket = buckets["cTitle"]
    platform = parsed["platform"]

    mf_pen = _compute_penalties(parsed, binary_audit, params, mf_bucket, is_ctitle=False)
    ct_pen = _compute_penalties(parsed, binary_audit, params, ct_bucket, is_ctitle=True) if ct_bucket["count"] > 0 else None

    if platform == "real_wiiu":
        # Observed directly on Real Wii U hardware — report observed values honestly alongside penalty attribution
        obs_c1 = (mf_bucket.get("c1_active_ms") or {}).get("median")
        obs_fps = (mf_bucket.get("fps") or {}).get("median")
        obs_ct_fps = (ct_bucket.get("fps") or {}).get("median") if ct_bucket["count"] > 0 else None
        return {
            "mode": "observed_real_wiiu",
            "source_platform": "real_wiiu",
            "base_wiiu_c1_ms": round(obs_c1 - mf_pen["total_penalty_ms"], 2) if obs_c1 is not None else None,
            "base_scaling_method": "observed_hardware",
            "penalties": mf_pen,
            "predicted_mainfield_c1_ms_low": round(obs_c1 * 0.96, 2) if obs_c1 is not None else None,
            "predicted_mainfield_c1_ms_mid": round(obs_c1, 2) if obs_c1 is not None else None,
            "predicted_mainfield_c1_ms_high": round(obs_c1 * 1.04, 2) if obs_c1 is not None else None,
            "predicted_mainfield_fps_high": round(obs_fps * 1.04, 2) if obs_fps is not None else None,
            "predicted_mainfield_fps_mid": round(obs_fps, 2) if obs_fps is not None else None,
            "predicted_mainfield_fps_low": round(obs_fps * 0.96, 2) if obs_fps is not None else None,
            "predicted_ctitle_fps_mid": round(obs_ct_fps, 2) if obs_ct_fps is not None else None,
            "predicted_ctitle_fps_range": (
                [round(obs_ct_fps * 0.96, 2), round(obs_ct_fps * 1.04, 2)] if obs_ct_fps is not None else None
            ),
            "calibration_uncertainty_fps": 0.5,
            "calibration_path": cal["calibration_path"],
            "calibration_loaded_from_disk": cal["loaded_from_disk"],
        }

    base_mf_c1, base_method = _compute_base_wiiu_c1(mf_bucket, params)
    if base_mf_c1 is None:
        return {
            "mode": "cemu_to_wiiu_projected",
            "source_platform": platform,
            "base_wiiu_c1_ms": None,
            "base_scaling_method": base_method,
            "penalties": mf_pen,
            "predicted_mainfield_c1_ms_low": None,
            "predicted_mainfield_c1_ms_mid": None,
            "predicted_mainfield_c1_ms_high": None,
            "predicted_mainfield_fps_high": None,
            "predicted_mainfield_fps_mid": None,
            "predicted_mainfield_fps_low": None,
            "predicted_ctitle_fps_mid": None,
            "predicted_ctitle_fps_range": None,
            "calibration_uncertainty_fps": round(min_unc_fps, 2),
            "calibration_path": cal["calibration_path"],
            "calibration_loaded_from_disk": cal["loaded_from_disk"],
        }

    mid_c1 = max(5.0, base_mf_c1 + mf_pen["total_penalty_ms"])
    # Honest uncertainty interval: ±rel_unc on Espresso scaling + penalty variance
    half_c1 = max(2.5, mid_c1 * rel_unc)
    low_c1 = max(5.0, mid_c1 - half_c1)
    high_c1 = mid_c1 + half_c1

    # Cap at 30.0 FPS (ACNH 30 FPS VSync cadence)
    fps_mid = min(30.0, 1000.0 / (mid_c1 + ft_oh))
    fps_high = min(30.0, 1000.0 / (low_c1 + ft_oh))
    fps_low = min(30.0, 1000.0 / (high_c1 + ft_oh))
    unc_fps = max(min_unc_fps, 0.5 * (fps_high - fps_low))

    ct_fps_mid: float | None = None
    ct_fps_range: list[float] | None = None
    ct_c1_mid: float | None = None
    if ct_bucket["count"] > 0 and ct_pen is not None:
        base_ct_c1, _ = _compute_base_wiiu_c1(ct_bucket, params)
        if base_ct_c1 is not None:
            ct_c1_mid = max(5.0, base_ct_c1 + ct_pen["total_penalty_ms"])
            ct_half = max(2.0, ct_c1_mid * rel_unc)
            ct_fps_mid = min(30.0, 1000.0 / (ct_c1_mid + ft_oh))
            ct_fps_hi = min(30.0, 1000.0 / (max(5.0, ct_c1_mid - ct_half) + ft_oh))
            ct_fps_lo = min(30.0, 1000.0 / (ct_c1_mid + ct_half + ft_oh))
            ct_fps_range = [round(ct_fps_lo, 2), round(ct_fps_hi, 2)]

    return {
        "mode": "cemu_to_wiiu_projected",
        "source_platform": platform,
        "base_wiiu_c1_ms": round(base_mf_c1, 2),
        "base_scaling_method": base_method,
        "ft_overhead_ms": round(ft_oh, 2),
        "penalties": mf_pen,
        "predicted_mainfield_c1_ms_low": round(low_c1, 2),
        "predicted_mainfield_c1_ms_mid": round(mid_c1, 2),
        "predicted_mainfield_c1_ms_high": round(high_c1, 2),
        "predicted_mainfield_fps_high": round(fps_high, 2),
        "predicted_mainfield_fps_mid": round(fps_mid, 2),
        "predicted_mainfield_fps_low": round(fps_low, 2),
        "predicted_ctitle_c1_ms_mid": round(ct_c1_mid, 2) if ct_c1_mid is not None else None,
        "predicted_ctitle_fps_mid": round(ct_fps_mid, 2) if ct_fps_mid is not None else None,
        "predicted_ctitle_fps_range": ct_fps_range,
        "calibration_uncertainty_fps": round(unc_fps, 2),
        "calibration_path": cal["calibration_path"],
        "calibration_loaded_from_disk": cal["loaded_from_disk"],
    }


# ---------------------------------------------------------------------------
# Runtime Gates & Main Entry Points
# ---------------------------------------------------------------------------

def _extract_baseline_c1_ms(baseline: dict[str, Any] | None) -> float | None:
    """Extract MainField `c1_active_ms` from either a compact baseline dict or a full twin report."""
    if not baseline:
        return None
    for k in ("mainfield_c1_active_ms", "c1_active_ms"):
        if k in baseline and baseline[k] is not None:
            return float(baseline[k])
    buckets = baseline.get("buckets") or (baseline.get("telemetry") or {}).get("buckets")
    if isinstance(buckets, dict):
        mf = buckets.get("MainField") or {}
        c1 = mf.get("c1_active_ms")
        if isinstance(c1, dict) and c1.get("median") is not None:
            return float(c1["median"])
        if isinstance(c1, (int, float)):
            return float(c1)
    return None


def evaluate_runtime_gates(
    parsed: dict[str, Any],
    baseline: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate the 6 Runtime Hardware-Twin regression gates."""
    gates: dict[str, dict[str, Any]] = {}
    mf = parsed["buckets"]["MainField"]
    ref_b = mf if mf["count"] > 0 else parsed["buckets"]["All_3D"]
    platform = parsed["platform"]

    # 1. TWIN_C1_ACTIVE_REGRESSION
    mf_c1_stat = ref_b.get("c1_active_ms")
    mf_c1 = float(mf_c1_stat["median"]) if mf_c1_stat else None
    base_c1 = _extract_baseline_c1_ms(baseline)
    if mf_c1 is None:
        gates["TWIN_C1_ACTIVE_REGRESSION"] = {
            "passed": True,
            "value": None,
            "threshold": f"<= {base_c1 + C1_REGRESSION_SLACK_MS:.2f} ms" if base_c1 is not None else f"<= {C1_NO_BASELINE_CEIL_CEMU_MS:.1f} ms",
            "detail": "No MainField/3D c1_active_ms samples in log",
        }
    elif base_c1 is not None:
        limit = base_c1 + C1_REGRESSION_SLACK_MS
        delta = mf_c1 - base_c1
        ok = mf_c1 <= limit
        gates["TWIN_C1_ACTIVE_REGRESSION"] = {
            "passed": ok,
            "value": round(mf_c1, 2),
            "threshold": f"<= {limit:.2f} ms (baseline {base_c1:.2f} + {C1_REGRESSION_SLACK_MS:.1f})",
            "detail": f"MainField c1_active_ms={mf_c1:.2f} ms ({delta:+.2f} ms vs baseline {base_c1:.2f} ms)",
        }
    else:
        ceil_ms = C1_NO_BASELINE_CEIL_WIIU_MS if platform == "real_wiiu" else C1_NO_BASELINE_CEIL_CEMU_MS
        ok = mf_c1 <= ceil_ms
        gates["TWIN_C1_ACTIVE_REGRESSION"] = {
            "passed": ok,
            "value": round(mf_c1, 2),
            "threshold": f"<= {ceil_ms:.1f} ms (no baseline)",
            "detail": f"MainField c1_active_ms={mf_c1:.2f} ms (ceiling {ceil_ms:.1f} ms, no baseline)",
        }

    # 2. TWIN_RENDER_SMP_ACTIVE
    rdr_st = ref_b.get("rdr_ms")
    rnd_st = ref_b.get("rnd_smp_ms")
    if rdr_st is not None and float(rdr_st["median"]) >= RENDER_SMP_RDR_TRIGGER_MS:
        rdr_med = float(rdr_st["median"])
        rnd_med = float(rnd_st["median"]) if rnd_st is not None else 0.0
        ok = rnd_med >= RENDER_SMP_MIN_MS
        gates["TWIN_RENDER_SMP_ACTIVE"] = {
            "passed": ok,
            "value": round(rnd_med, 2),
            "threshold": f">= {RENDER_SMP_MIN_MS:.1f} ms when rdr >= {RENDER_SMP_RDR_TRIGGER_MS:.1f} ms",
            "detail": (
                f"rnd_c0+rnd_c2={rnd_med:.2f} ms with rdr={rdr_med:.2f} ms"
                + ("" if ok else " — Render SMP collapsed on Core 0/2!")
            ),
        }
    else:
        rdr_med = float(rdr_st["median"]) if rdr_st is not None else None
        gates["TWIN_RENDER_SMP_ACTIVE"] = {
            "passed": True,
            "value": round(float(rnd_st["median"]), 2) if rnd_st is not None else None,
            "threshold": f">= {RENDER_SMP_MIN_MS:.1f} ms when rdr >= {RENDER_SMP_RDR_TRIGGER_MS:.1f} ms",
            "detail": (
                f"N/A (rdr={rdr_med:.2f} ms < {RENDER_SMP_RDR_TRIGGER_MS:.1f} ms)"
                if rdr_med is not None
                else "N/A (no [ACNH/C1] phase telemetry in log)"
            ),
        }

    # 3. TWIN_ROM_TABLES_RESIDENT
    tbl_ev = int(parsed["twin_summary"]["tbl_ev_non_movie"])
    gates["TWIN_ROM_TABLES_RESIDENT"] = {
        "passed": tbl_ev == 0,
        "value": tbl_ev,
        "threshold": "== 0 outside movie drain",
        "detail": (
            "g_rom.tables stayed resident (0 non-movie evictions)"
            if tbl_ev == 0
            else f"g_rom.tables evicted {tbl_ev}x outside movie drain (triggers 400-3500ms SD reload stalls on Wii U)"
        ),
    }

    # 4. TWIN_CMDBUF_NO_THRASH
    trims_max = float(parsed["twin_summary"]["steady_trims_max_per_300f"])
    ok_trims = trims_max <= CMDBUF_MAX_STEADY_TRIMS_300F
    gates["TWIN_CMDBUF_NO_THRASH"] = {
        "passed": ok_trims,
        "value": round(trims_max, 2),
        "threshold": f"<= {CMDBUF_MAX_STEADY_TRIMS_300F} trims / 300f",
        "detail": (
            f"steady trims/300f max={trims_max:.2f}"
            + ("" if ok_trims else " — cmdbuf overflow trim storm (s_overflow_lock convoy on Wii U!)")
        ),
    }

    # 5. TWIN_NO_UPLOAD_INCOMPLETE
    up_inc = int(parsed["events"]["upload_incomplete_count"])
    gates["TWIN_NO_UPLOAD_INCOMPLETE"] = {
        "passed": up_inc == 0,
        "value": up_inc,
        "threshold": "== 0",
        "detail": f"upload incomplete count={up_inc}",
    }

    # 6. TWIN_NO_GAMEPLAY_OOM
    gp_oom = int(parsed["events"]["oom_null_gameplay"])
    benign_oom = int(parsed["events"]["oom_null_benign"])
    samples = parsed["events"]["oom_null_gameplay_samples"]
    gates["TWIN_NO_GAMEPLAY_OOM"] = {
        "passed": gp_oom == 0,
        "value": gp_oom,
        "threshold": "== 0 (excl. offline net stubs & MoviePlayer probe)",
        "detail": (
            f"gameplay OOM-NULL={gp_oom} (benign excluded={benign_oom})"
            + (f" — first: {samples[0]}" if samples else "")
        ),
    }

    return gates


def analyze_log(
    log_path: str | Path,
    binary_audit: dict[str, Any] | None = None,
    baseline: dict[str, Any] | None = None,
    calibration_path: str | Path | None = None,
) -> dict[str, Any]:
    """Analyze a runtime log, predict Real Wii U Espresso performance, and evaluate Twin gates."""
    parsed = parse_runtime_log(log_path)
    cal = load_calibration(calibration_path)
    prediction = predict_wiiu_performance(parsed, binary_audit=binary_audit, calibration=cal)

    gates: dict[str, dict[str, Any]] = {}
    if binary_audit is not None:
        static_gates = binary_audit.get("gates") or evaluate_static_gates(binary_audit)
        gates.update(static_gates)
    gates.update(evaluate_runtime_gates(parsed, baseline=baseline))

    warnings: list[str] = []
    if (
        binary_audit is not None
        and binary_audit.get("hot_fn_count") is not None
        and parsed.get("log_hot_fn_count") is not None
        and int(binary_audit["hot_fn_count"]) != int(parsed["log_hot_fn_count"])
    ):
        warnings.append(
            f"hot_0 mismatch: binary_audit={binary_audit['hot_fn_count']} fns vs log boot={parsed['log_hot_fn_count']} fns"
        )

    failed_gates = [name for name, g in gates.items() if not g["passed"]]
    return {
        "log_path": parsed["log_path"],
        "platform": parsed["platform"],
        "platform_detection": parsed["platform_detection"],
        "telemetry": parsed,
        "buckets": parsed["buckets"],
        "binary_audit": binary_audit,
        "prediction": prediction,
        "gates": gates,
        "twin_gates_ok": len(failed_gates) == 0,
        "failed_gates": failed_gates,
        "warnings": warnings,
    }


def analyze_cemu_run(
    log_path: str | Path,
    elf_path: str | Path | None = None,
    title_code_dir: str | Path | None = None,
    baseline_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
) -> dict[str, Any]:
    """End-to-end helper for `test_cemu.py`: audits ELF/RPLs + analyzes Cemu run vs baseline."""
    binary_audit: dict[str, Any] | None = None
    if elf_path is not None and Path(elf_path).is_file():
        binary_audit = audit_binary(elf_path, title_code_dir=title_code_dir)

    baseline: dict[str, Any] | None = None
    if baseline_path is not None:
        bp = Path(baseline_path)
        if bp.is_file():
            if bp.suffix.lower() == ".json":
                baseline = json.loads(bp.read_text(encoding="utf-8"))
            else:
                baseline = parse_runtime_log(bp)

    return analyze_log(
        log_path=log_path,
        binary_audit=binary_audit,
        baseline=baseline,
        calibration_path=calibration_path,
    )


def format_summary(report: dict[str, Any]) -> str:
    """Format a concise, auditable console summary of a Hardware-Twin report."""
    lines: list[str] = []
    lines.append("=== Wii U Hardware-Twin Report ===")
    lines.append(f"Log:      {report.get('log_path', 'N/A')}")
    plat = report.get("platform", "unknown")
    ev = (report.get("platform_detection") or {}).get("evidence") or []
    lines.append(f"Platform: {plat}" + (f" ({'; '.join(ev[:3])})" if ev else ""))

    ba = report.get("binary_audit")
    if ba:
        b = ba.get("barriers") or {}
        cov = f" ({ba['hot_coverage_pct']:.1f}% of {ba['hot_list_total']})" if ba.get("hot_coverage_pct") is not None else ""
        lines.append(
            f"Binary:   hot_0={ba.get('hot_fn_count')} fns{cov}, "
            f"hot_text={ba.get('hot_text_mib')} MiB, "
            f"barriers={b.get('lwsync', 0)}/{b.get('hwsync', 0)}/{b.get('isync', 0)} (lw/hw/i), "
            f"tb32={ba.get('tb32_insn_count')} insns"
        )

    buckets = report.get("buckets") or {}
    for bname in ("MainField", "cTitle", "Indoor", "All_3D"):
        b = buckets.get(bname)
        if not b or b.get("count", 0) == 0:
            continue
        fps_m = (b.get("fps") or {}).get("median")
        c1_m = (b.get("c1_active_ms") or {}).get("median")
        dr_m = (b.get("draws") or {}).get("median")
        parts = [f"n={b['count']}"]
        if fps_m is not None:
            parts.append(f"fps={fps_m:.2f}")
        if c1_m is not None:
            parts.append(f"c1_act={c1_m:.2f}ms")
        if dr_m is not None:
            parts.append(f"draws={dr_m:.0f}")
        if b.get("rdr_ms") and b.get("rnd_smp_ms"):
            parts.append(f"rdr={b['rdr_ms']['median']:.1f}ms rnd_smp={b['rnd_smp_ms']['median']:.2f}ms")
        lines.append(f"  {bname:10s}: " + "  ".join(parts))

    pred = report.get("prediction") or {}
    if pred.get("predicted_mainfield_fps_mid") is not None:
        pen = pred.get("penalties") or {}
        lines.append(
            f"Real Wii U Prediction ({pred.get('mode')}):"
        )
        lines.append(
            f"  MainField c1_ms: {pred['predicted_mainfield_c1_ms_low']:.2f} .. "
            f"{pred['predicted_mainfield_c1_ms_mid']:.2f} .. "
            f"{pred['predicted_mainfield_c1_ms_high']:.2f} ms "
            f"(base={pred.get('base_wiiu_c1_ms')} ms, penalties={pen.get('total_penalty_ms', 0):+.2f} ms)"
        )
        lines.append(
            f"  MainField FPS:   {pred['predicted_mainfield_fps_low']:.2f} – "
            f"{pred['predicted_mainfield_fps_high']:.2f} FPS "
            f"(mid {pred['predicted_mainfield_fps_mid']:.2f} ± {pred['calibration_uncertainty_fps']:.2f} FPS)"
        )
        if pred.get("predicted_ctitle_fps_range"):
            lo, hi = pred["predicted_ctitle_fps_range"]
            lines.append(
                f"  cTitle FPS:      {lo:.2f} – {hi:.2f} FPS (mid {pred.get('predicted_ctitle_fps_mid', 0):.2f} FPS)"
            )
        nz_pen = [
            f"{k.replace('_penalty_ms', '').replace('_ms', '')}={v:+.2f}ms"
            for k, v in pen.items()
            if k.endswith("_ms") and k != "total_penalty_ms" and abs(float(v)) >= 0.01
        ]
        if nz_pen:
            lines.append("  Penalties:       " + ", ".join(nz_pen))

    if report.get("warnings"):
        for w in report["warnings"]:
            lines.append(f"  WARN: {w}")

    gates = report.get("gates") or {}
    if gates:
        lines.append("Gates:")
        for name, g in gates.items():
            tag = "PASS" if g["passed"] else "FAIL"
            lines.append(f"  [{tag}] {name}: {g['detail']} (req: {g['threshold']})")
        overall = "PASS" if report.get("twin_gates_ok") else f"FAIL ({len(report.get('failed_gates', []))} failed)"
        lines.append(f"Overall TWIN_GATES: {overall}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Transparent 3-Point Calibration Against Real Archived W.6, W.7 & W.8.2 Runs
# ---------------------------------------------------------------------------

def calibrate(
    diagnostics_dir: str | Path = DEFAULT_DIAGNOSTICS_DIR,
    hot_list_path: str | Path | None = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Fit & verify Espresso calibration parameters directly from archived W.6, W.7 & W.8.2 paired logs."""
    diag = Path(diagnostics_dir)
    paired_files = {
        "w6_wiiu": diag / "real_wiiu_wave_w6_test1" / "acnh_wiiu.log",
        "w6_cemu_tour": diag / "wave_w6_final_tour_cert" / "acnh_wiiu.log",
        "w6_cemu_bench": diag / "wave_w6_fixed_nophone_bench" / "acnh_wiiu.log",
        "w7_wiiu": diag / "real_wiiu_wave_w7_test1" / "acnh_wiiu.log",
        "w7_cemu_tour": diag / "wave_w7_island_tour_cert_clean" / "acnh_wiiu.log",
        "w8_2_wiiu": diag / "real_wiiu_wave_w8_2_test1" / "acnh_wiiu.log",
        "w8_2_cemu_tour": diag / "wave_w8_2_island_tour_cert" / "acnh_wiiu.log",
    }
    missing = [f"{k}: {p}" for k, p in paired_files.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing archived paired calibration logs:\n  " + "\n  ".join(missing))

    parsed = {k: parse_runtime_log(p) for k, p in paired_files.items()}

    hl_path = Path(hot_list_path) if hot_list_path is not None else discover_hot_list_path()
    hot_list_total = 4140
    if hl_path is not None and hl_path.is_file():
        _, _, hot_list_total = _parse_hot_list(hl_path)

    def bmed(key: str, bucket: str, fld: str) -> float:
        return float(parsed[key]["buckets"][bucket][fld]["median"])

    # 1. Fit scalar Espresso Core-1 fallback (`k_c1_base`) directly to W.6 clean hot_0 baseline
    #    (W.6 logs lack [ACNH/C1] phase splits; used when predicting logs without phase telemetry).
    w6_cemu_mf_c1 = bmed("w6_cemu_tour", "MainField", "c1_active_ms")
    w6_wiiu_mf_c1 = bmed("w6_wiiu", "MainField", "c1_active_ms")
    w6_cemu_ct_c1 = bmed("w6_cemu_tour", "cTitle", "c1_active_ms")
    w6_wiiu_ct_c1 = bmed("w6_wiiu", "cTitle", "c1_active_ms")

    k_c1_base = (
        (w6_cemu_mf_c1 * w6_wiiu_mf_c1 + w6_cemu_ct_c1 * w6_wiiu_ct_c1)
        / (w6_cemu_mf_c1 ** 2 + w6_cemu_ct_c1 ** 2)
    )

    # 2. Fit Real Wii U frame-time overhead (ft - c1_active_ms) across all 3 real hardware anchors
    oh_w6_mf = bmed("w6_wiiu", "MainField", "ft_ms") - w6_wiiu_mf_c1
    oh_w7_mf_hi = bmed("w7_wiiu", "MainField", "ft_ms") - bmed("w7_wiiu", "MainField", "c1_active_ms")
    oh_w7_mf_3d = bmed("w7_wiiu", "MainField_all3d", "ft_ms") - bmed("w7_wiiu", "MainField_all3d", "c1_active_ms")
    oh_w8_2_mf = bmed("w8_2_wiiu", "MainField", "ft_ms") - bmed("w8_2_wiiu", "MainField", "c1_active_ms")
    ft_overhead_ms = (oh_w6_mf + oh_w7_mf_hi + oh_w7_mf_3d + oh_w8_2_mf) / 4.0

    # 3. Calibrate cold_rpl_full_drop_ms from W.6 -> W.7 real hardware delta:
    #    W.6 -> W.7 Real Wii U delta: MainField_all3d (+6.31 ms), cTitle (+7.39 ms) -> ~6.69 ms at 0.85 -> 0.15 drop.
    #    cTitle runs the full 3D island flyover and saw >= MainField cold-RPL regression -> cold_rpl_ctitle_factor=1.0.
    w6_wiiu_mf_all3d = bmed("w6_wiiu", "MainField", "c1_active_ms")
    w7_wiiu_mf_all3d = bmed("w7_wiiu", "MainField_all3d", "c1_active_ms")
    w7_wiiu_ct_c1 = bmed("w7_wiiu", "cTitle", "c1_active_ms")
    raw_delta_mf = w7_wiiu_mf_all3d - w6_wiiu_mf_all3d
    raw_delta_ct = w7_wiiu_ct_c1 - w6_wiiu_ct_c1
    # Normalize observed average delta to canonical 0.70 coverage drop (0.85 -> 0.15)
    w7_hot_fns = int(parsed["w7_wiiu"]["log_hot_fn_count"] or 550)
    w7_cov_obs = min(1.0, w7_hot_fns / max(1, hot_list_total))
    obs_drop = max(0.2, 0.85 - w7_cov_obs)
    cold_rpl_full_drop_ms = round(((raw_delta_mf + raw_delta_ct) / 2.0) * (0.70 / obs_drop), 2)
    # Keep anchored near observed +6.5 ms hardware delta
    cold_rpl_full_drop_ms = max(5.5, min(7.0, cold_rpl_full_drop_ms))
    cold_rpl_ctitle_factor = 1.0

    # 4. Fit 2-regime Espresso/Cemu phase scalers (`k_game_base` for amc+mdl+rdr+shd+ui+sub,
    #    `k_oth_base` for `oth_act` after removing explicit Espresso penalties) across W.7 & W.8.2.
    pen_params = dict(DEFAULT_MODEL_PARAMS)
    pen_params.update({
        "hot_list_reference_total": hot_list_total,
        "cold_rpl_full_drop_ms": cold_rpl_full_drop_ms,
        "cold_rpl_ctitle_factor": cold_rpl_ctitle_factor,
    })

    c_games: list[float] = []
    w_games: list[float] = []
    c_oths: list[float] = []
    w_oths_clean: list[float] = []
    observed_phase_ratios: dict[str, dict[str, float]] = {}

    for wave_tag in ("w7", "w8_2"):
        for bname, is_ct in (("MainField", False), ("cTitle", True)):
            bc = parsed[f"{wave_tag}_cemu_tour"]["buckets"][bname]
            bw = parsed[f"{wave_tag}_wiiu"]["buckets"][bname]
            sc = _extract_phase_split(bc)
            sw = _extract_phase_split(bw)
            if sc is None or sw is None:
                continue
            cg, co, c_parts = sc
            wg, wo, w_parts = sw
            pen = _compute_penalties(
                parsed[f"{wave_tag}_cemu_tour"], None, pen_params, bc, is_ctitle=is_ct
            )["total_penalty_ms"]
            c_games.append(cg)
            w_games.append(wg)
            c_oths.append(co)
            w_oths_clean.append(max(0.0, wo - pen))
            ratios_row: dict[str, float] = {
                "game_phases": round(wg / cg, 3) if cg > 0.1 else 0.0,
                "oth_act_raw": round(wo / co, 3) if co > 0.1 else 0.0,
                "oth_act_minus_penalties": round(max(0.0, wo - pen) / co, 3) if co > 0.1 else 0.0,
            }
            for pk in ("amc", "mdl", "rdr"):
                if c_parts.get(pk, 0.0) > 0.1 and pk in w_parts:
                    ratios_row[pk] = round(w_parts[pk] / c_parts[pk], 3)
            observed_phase_ratios[f"{wave_tag}_{bname}"] = ratios_row

    k_game_base = (
        sum(c * w for c, w in zip(c_games, w_games)) / sum(c * c for c in c_games)
        if c_games
        else k_c1_base
    )
    k_oth_base = (
        sum(c * w for c, w in zip(c_oths, w_oths_clean)) / sum(c * c for c in c_oths)
        if c_oths
        else k_c1_base
    )
    phase_rel_weights = {
        "amc": 1.0,
        "mdl": 1.0,
        "rdr": 1.0,
        "shd": 1.0,
        "ui": 1.0,
        "sub": 1.0,
        "oth": round(k_oth_base / k_game_base, 3) if k_game_base > 0.1 else 1.0,
    }

    params = dict(DEFAULT_MODEL_PARAMS)
    params.update({
        "k_c1_base": round(k_c1_base, 4),
        "k_game_base": round(k_game_base, 4),
        "k_oth_base": round(k_oth_base, 4),
        "phase_relative_weights": phase_rel_weights,
        "ft_overhead_ms": round(ft_overhead_ms, 3),
        "hot_list_reference_total": hot_list_total,
        "cold_rpl_full_drop_ms": cold_rpl_full_drop_ms,
        "cold_rpl_ctitle_factor": cold_rpl_ctitle_factor,
    })

    # 5. Evaluate exact residuals across all paired W.6, W.7 and W.8.2 points
    cal_stub = {"calibration_path": str(out_path or DEFAULT_CALIBRATION_PATH), "loaded_from_disk": False, "model_params": params, "residuals": {}}

    pred_w6_tour = predict_wiiu_performance(parsed["w6_cemu_tour"], binary_audit=None, calibration=cal_stub)
    pred_w6_bench = predict_wiiu_performance(parsed["w6_cemu_bench"], binary_audit=None, calibration=cal_stub)
    pred_w7_tour = predict_wiiu_performance(parsed["w7_cemu_tour"], binary_audit=None, calibration=cal_stub)
    pred_w8_2_tour = predict_wiiu_performance(parsed["w8_2_cemu_tour"], binary_audit=None, calibration=cal_stub)

    w8_2_wiiu_mf_c1 = bmed("w8_2_wiiu", "MainField", "c1_active_ms")
    w8_2_wiiu_ct_c1 = bmed("w8_2_wiiu", "cTitle", "c1_active_ms")

    pairs_eval = [
        {
            "pair": "W6_Cemu_Tour -> W6_Real_WiiU (MainField)",
            "cemu_c1_ms": round(w6_cemu_mf_c1, 2),
            "observed_wiiu_c1_ms": round(w6_wiiu_mf_c1, 2),
            "predicted_wiiu_c1_ms": pred_w6_tour["predicted_mainfield_c1_ms_mid"],
            "observed_wiiu_fps": round(bmed("w6_wiiu", "MainField", "fps"), 2),
            "predicted_wiiu_fps": pred_w6_tour["predicted_mainfield_fps_mid"],
        },
        {
            "pair": "W6_Cemu_Bench -> W6_Real_WiiU (MainField)",
            "cemu_c1_ms": round(bmed("w6_cemu_bench", "MainField", "c1_active_ms"), 2),
            "observed_wiiu_c1_ms": round(w6_wiiu_mf_c1, 2),
            "predicted_wiiu_c1_ms": pred_w6_bench["predicted_mainfield_c1_ms_mid"],
            "observed_wiiu_fps": round(bmed("w6_wiiu", "MainField", "fps"), 2),
            "predicted_wiiu_fps": pred_w6_bench["predicted_mainfield_fps_mid"],
        },
        {
            "pair": "W6_Cemu_Tour -> W6_Real_WiiU (cTitle)",
            "cemu_c1_ms": round(w6_cemu_ct_c1, 2),
            "observed_wiiu_c1_ms": round(w6_wiiu_ct_c1, 2),
            "predicted_wiiu_c1_ms": pred_w6_tour["predicted_ctitle_c1_ms_mid"],
            "observed_wiiu_fps": round(bmed("w6_wiiu", "cTitle", "fps"), 2),
            "predicted_wiiu_fps": pred_w6_tour["predicted_ctitle_fps_mid"],
        },
        {
            "pair": "W7_Cemu_Tour -> W7_Real_WiiU (MainField draws>=650)",
            "cemu_c1_ms": round(bmed("w7_cemu_tour", "MainField", "c1_active_ms"), 2),
            "observed_wiiu_c1_ms": round(bmed("w7_wiiu", "MainField", "c1_active_ms"), 2),
            "predicted_wiiu_c1_ms": pred_w7_tour["predicted_mainfield_c1_ms_mid"],
            "observed_wiiu_fps": round(bmed("w7_wiiu", "MainField", "fps"), 2),
            "predicted_wiiu_fps": pred_w7_tour["predicted_mainfield_fps_mid"],
        },
        {
            "pair": "W7_Cemu_Tour -> W7_Real_WiiU (MainField all3d)",
            "cemu_c1_ms": round(bmed("w7_cemu_tour", "MainField_all3d", "c1_active_ms"), 2),
            "observed_wiiu_c1_ms": round(w7_wiiu_mf_all3d, 2),
            "predicted_wiiu_c1_ms": pred_w7_tour["predicted_mainfield_c1_ms_mid"],
            "observed_wiiu_fps": round(bmed("w7_wiiu", "MainField_all3d", "fps"), 2),
            "predicted_wiiu_fps": pred_w7_tour["predicted_mainfield_fps_mid"],
        },
        {
            "pair": "W7_Cemu_Tour -> W7_Real_WiiU (cTitle)",
            "cemu_c1_ms": round(bmed("w7_cemu_tour", "cTitle", "c1_active_ms"), 2),
            "observed_wiiu_c1_ms": round(w7_wiiu_ct_c1, 2),
            "predicted_wiiu_c1_ms": pred_w7_tour["predicted_ctitle_c1_ms_mid"],
            "observed_wiiu_fps": round(bmed("w7_wiiu", "cTitle", "fps"), 2),
            "predicted_wiiu_fps": pred_w7_tour["predicted_ctitle_fps_mid"],
        },
        {
            "pair": "W8.2_Cemu_Tour -> W8.2_Real_WiiU (MainField)",
            "cemu_c1_ms": round(bmed("w8_2_cemu_tour", "MainField", "c1_active_ms"), 2),
            "observed_wiiu_c1_ms": round(w8_2_wiiu_mf_c1, 2),
            "predicted_wiiu_c1_ms": pred_w8_2_tour["predicted_mainfield_c1_ms_mid"],
            "observed_wiiu_fps": round(bmed("w8_2_wiiu", "MainField", "fps"), 2),
            "predicted_wiiu_fps": pred_w8_2_tour["predicted_mainfield_fps_mid"],
        },
        {
            "pair": "W8.2_Cemu_Tour -> W8.2_Real_WiiU (cTitle)",
            "cemu_c1_ms": round(bmed("w8_2_cemu_tour", "cTitle", "c1_active_ms"), 2),
            "observed_wiiu_c1_ms": round(w8_2_wiiu_ct_c1, 2),
            "predicted_wiiu_c1_ms": pred_w8_2_tour["predicted_ctitle_c1_ms_mid"],
            "observed_wiiu_fps": round(bmed("w8_2_wiiu", "cTitle", "fps"), 2),
            "predicted_wiiu_fps": pred_w8_2_tour["predicted_ctitle_fps_mid"],
        },
    ]

    for row in pairs_eval:
        row["err_c1_ms"] = round(row["predicted_wiiu_c1_ms"] - row["observed_wiiu_c1_ms"], 2)
        row["err_fps"] = round(row["predicted_wiiu_fps"] - row["observed_wiiu_fps"], 2)

    fps_errs = [abs(r["err_fps"]) for r in pairs_eval]
    rmse_fps = round(math.sqrt(sum(e * e for e in fps_errs) / len(fps_errs)), 3)
    max_abs_err_fps = round(max(fps_errs), 3)

    def _obs_snapshot(key: str) -> dict[str, Any]:
        pr = parsed[key]
        out: dict[str, Any] = {
            "platform": pr["platform"],
            "hot_fn_count": pr["log_hot_fn_count"],
            "mem2_banner_mb": pr["mem2_banner_mb"],
            "io_mb_per_s": (pr.get("io_stats") or {}).get("disk_mb_per_s"),
        }
        for bname in ("MainField", "MainField_all3d", "cTitle", "Indoor", "All_3D"):
            b = pr["buckets"][bname]
            if b["count"] == 0:
                continue
            snap = {
                "count": b["count"],
                "fps_median": (b.get("fps") or {}).get("median"),
                "ft_ms_median": (b.get("ft_ms") or {}).get("median"),
                "c1_active_ms_median": (b.get("c1_active_ms") or {}).get("median"),
                "draws_median": (b.get("draws") or {}).get("median"),
                "rep_ms_median": (b.get("rep_ms") or {}).get("median"),
                "gpu_ms_median": (b.get("gpu_ms") or {}).get("median"),
            }
            if b.get("amc_ms"):
                snap["phases_median"] = {
                    pk: (b.get(f"{pk}_ms") or {}).get("median")
                    for pk in ("amc", "mdl", "rdr", "shd", "ui", "sub", "oth", "oth_act", "game_phases", "kwait", "amc_smp", "rnd_smp")
                    if b.get(f"{pk}_ms") is not None
                }
            out[bname] = snap
        return out

    def _rel_str(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(REPO_ROOT.resolve()))
        except ValueError:
            return str(p)

    artifact = {
        "schema_version": 1,
        "generated_by": "tools/wiiu_hardware_twin.py calibrate",
        "calibration_anchors": ["W.6", "W.7", "W.8.2"],
        "hardware_spec": {
            "cpu": "IBM Espresso 1.243 GHz 3-core PPC 750CL (32 KiB L1I/L1D, 2 MiB Core-1 L2, 512 KiB Core-0/2 L2)",
            "gpu": "AMD Latte 550 MHz R600 (320 ALU, 16 TMU, 32 MiB MEM1 eDRAM)",
            "memory": "1 GiB retail MEM2 (~853 MiB usable under Aroma), 12.8 GB/s DDR3",
        },
        "provenance": {
            **{k: _rel_str(p) for k, p in paired_files.items()},
            "hot_list": _rel_str(hl_path) if hl_path else None,
        },
        "observed": {k: _obs_snapshot(k) for k in paired_files},
        "w6_to_w7_observed_hardware_delta": {
            "w6_hot_fns": parsed["w6_wiiu"]["log_hot_fn_count"],
            "w7_hot_fns": parsed["w7_wiiu"]["log_hot_fn_count"],
            "mainfield_all3d_c1_delta_ms": round(raw_delta_mf, 2),
            "ctitle_c1_delta_ms": round(raw_delta_ct, 2),
            "w7_mainfield_rnd_smp_ms": (parsed["w7_wiiu"]["buckets"]["MainField"].get("rnd_smp_ms") or {}).get("median"),
        },
        "w7_to_w8_2_observed_hardware_delta": {
            "w7_hot_fns": parsed["w7_wiiu"]["log_hot_fn_count"],
            "w8_2_hot_fns": parsed["w8_2_wiiu"]["log_hot_fn_count"],
            "mainfield_c1_delta_ms": round(w8_2_wiiu_mf_c1 - bmed("w7_wiiu", "MainField", "c1_active_ms"), 2),
            "mainfield_fps_delta": round(bmed("w8_2_wiiu", "MainField", "fps") - bmed("w7_wiiu", "MainField", "fps"), 2),
            "ctitle_c1_delta_ms": round(w8_2_wiiu_ct_c1 - w7_wiiu_ct_c1, 2),
            "ctitle_fps_delta": round(bmed("w8_2_wiiu", "cTitle", "fps") - bmed("w7_wiiu", "cTitle", "fps"), 2),
            "w8_2_mainfield_rnd_smp_ms": (parsed["w8_2_wiiu"]["buckets"]["MainField"].get("rnd_smp_ms") or {}).get("median"),
        },
        "observed_phase_ratios": observed_phase_ratios,
        "model_params": params,
        "residuals": {
            "pairs": pairs_eval,
            "rmse_fps": rmse_fps,
            "max_abs_err_fps": max_abs_err_fps,
            "calibration_uncertainty_fps": round(max(float(params["min_uncertainty_fps"]), rmse_fps), 2),
        },
    }

    if out_path is not None:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    return artifact


# ---------------------------------------------------------------------------
# CLI Interface
# ---------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="wiiu_hardware_twin.py",
        description="Wii U Hardware-Twin Static Auditor & Calibrated Espresso Predictor",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit-binary", help="Run static Espresso audit on acnh.elf and Wii U RPLs")
    p_aud.add_argument("--elf", type=Path, default=REPO_ROOT / "build" / "acnh.elf", help="Path to acnh.elf")
    p_aud.add_argument("--title-code-dir", type=Path, default=None, help="Path to build/title/code directory")
    p_aud.add_argument("--hot-list", type=Path, default=None, help="Path to hot_functions.txt / hot_main_addrs.txt")
    p_aud.add_argument("--json", action="store_true", help="Emit JSON output")
    p_aud.add_argument("--strict", action="store_true", help="Exit 1 if any static gate fails")

    p_log = sub.add_parser("analyze-log", help="Analyze runtime log, predict Real Wii U perf, and check gates")
    p_log.add_argument("log_path", type=Path, help="Path to acnh_wiiu.log or cemu.log")
    p_log.add_argument("--elf", type=Path, default=None, help="Optional acnh.elf for combined static+runtime audit")
    p_log.add_argument("--title-code-dir", type=Path, default=None, help="Optional build/title/code directory")
    p_log.add_argument("--baseline", type=Path, default=None, help="Optional baseline twin JSON or prior log")
    p_log.add_argument("--calibration", type=Path, default=None, help="Path to wiiu_twin_calibration.json")
    p_log.add_argument("--json", action="store_true", help="Emit JSON output")
    p_log.add_argument("--out", type=Path, default=None, help="Optional file path to write JSON report")
    p_log.add_argument("--strict", action="store_true", help="Exit 1 if any Hardware-Twin gate fails")

    p_cal = sub.add_parser("calibrate", help="Calibrate Espresso predictor from archived W.6, W.7 & W.8.2 paired logs")
    p_cal.add_argument("--diagnostics-dir", type=Path, default=DEFAULT_DIAGNOSTICS_DIR, help="Diagnostics directory")
    p_cal.add_argument("--hot-list", type=Path, default=None, help="Hot function list path")
    p_cal.add_argument("--out", type=Path, default=DEFAULT_CALIBRATION_PATH, help="Output calibration JSON path")
    p_cal.add_argument("--json", action="store_true", help="Emit full JSON to stdout")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    if args.cmd == "audit-binary":
        rep = audit_binary(args.elf, title_code_dir=args.title_code_dir, hot_list_path=args.hot_list)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            b = rep["barriers"]
            print("=== Wii U Hardware-Twin Static Binary Audit ===")
            print(f"ELF:      {rep['elf_path']} (.text={rep['elf_text_bytes']} B, total_text={rep['elf_total_text_bytes']} B)")
            print(f"Barriers: lwsync={b['lwsync']}  hwsync={b['hwsync']}  isync={b['isync']}  eieio={b['eieio']}  dcbst={b['dcbst']}  dcbf={b['dcbf']}  (weighted={rep['weighted_barriers']})")
            print(f"TB32:     found={rep['tb32_found']}  insns={rep['tb32_insn_count']}  ({'; '.join(rep['tb32_insns'])})")
            print(
                f"Hot RPL:  fns={rep['hot_fn_count']} ({rep['hot_fn_count_source']}), "
                f"coverage={rep['hot_coverage_pct']}% ({rep['hot_list_matched']}/{rep['hot_list_total']}), "
                f".text={rep['hot_text_bytes']} B ({rep['hot_text_mib']} MiB)"
            )
            print(
                f"Cold RPL: count={rep['cold_rpl_count']}, .text={rep['cold_rpl_text_bytes']} B ({rep['cold_rpl_text_mib']} MiB), "
                f"cos_max_codesize={rep['cos_max_codesize_hex']} ({rep['cos_max_codesize_mib']} MiB)"
            )
            print("Gates:")
            for name, g in rep["gates"].items():
                tag = "PASS" if g["passed"] else "FAIL"
                print(f"  [{tag}] {name}: {g['detail']} (req: {g['threshold']})")
            print(f"Overall STATIC_GATES: {'PASS' if rep['static_gates_ok'] else 'FAIL'}")
        return 1 if (args.strict and not rep["static_gates_ok"]) else 0

    if args.cmd == "analyze-log":
        rep = analyze_cemu_run(
            log_path=args.log_path,
            elf_path=args.elf,
            title_code_dir=args.title_code_dir,
            baseline_path=args.baseline,
            calibration_path=args.calibration,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(format_summary(rep))
        return 1 if (args.strict and not rep["twin_gates_ok"]) else 0

    if args.cmd == "calibrate":
        cal = calibrate(
            diagnostics_dir=args.diagnostics_dir,
            hot_list_path=args.hot_list,
            out_path=args.out,
        )
        if args.json:
            print(json.dumps(cal, indent=2))
        else:
            mp = cal["model_params"]
            res = cal["residuals"]
            print(f"=== Wii U Hardware-Twin Calibration written to {args.out} ===")
            print(
                f"Params: k_c1_base={mp['k_c1_base']}  k_game_base={mp.get('k_game_base')}  "
                f"k_oth_base={mp.get('k_oth_base')}  ft_overhead_ms={mp['ft_overhead_ms']}  "
                f"cold_rpl_full_drop_ms={mp['cold_rpl_full_drop_ms']}  "
                f"phase_rel={mp['phase_relative_weights']}"
            )
            print("Paired Fit Residuals:")
            for r in res["pairs"]:
                print(
                    f"  {r['pair']:50s}: cemu={r['cemu_c1_ms']:5.2f}ms -> "
                    f"pred={r['predicted_wiiu_c1_ms']:5.2f}ms/{r['predicted_wiiu_fps']:5.2f}fps  "
                    f"obs={r['observed_wiiu_c1_ms']:5.2f}ms/{r['observed_wiiu_fps']:5.2f}fps  "
                    f"(err={r['err_fps']:+5.2f} FPS)"
                )
            print(f"Summary: RMSE={res['rmse_fps']:.3f} FPS, max|err|={res['max_abs_err_fps']:.3f} FPS, uncertainty=±{res['calibration_uncertainty_fps']:.2f} FPS")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
