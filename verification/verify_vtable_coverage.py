#!/usr/bin/env python3
"""Build-time static vtable & function-pointer dispatch coverage verifier.

Scans all `.data.rel.ro` / `.data` / `.rodata` pointers into `exefs/main` `.text`
(`0x01000000..0x03212000`) — including all Itanium C++ vtables, secondary vtables,
callback tables, and init/fini arrays — and verifies that EVERY reachable target
is resolvable at runtime via:
  1. Generated function tables (`build/gen_turbo/main/*/*_table.c`),
  2. Staged Wii U binary RPLs (`build/title/code/acnh_*.rpl` or `build/rpls/`), and
  3. Active production runtime HLE overrides (`hle_override` / `GameHotHleEntry`
     tables in `runtime/`, covering L2-reclaimed pure-replacement HLEs).

Also checks that every function address table is strictly ascending sorted
(required by `dispatch_lookup()` binary search) and that staged RPL tables match
generated C tables (catches stale RPLs before packaging).

Exit codes:
  0  100% of reachable vtable & function-pointer targets are covered and all
     tables are sorted (and staged RPLs match if checked).
  1  Missing PCs, unsorted table, or staged RPL coverage mismatch detected.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

MAIN_BASE = 0x01000000
MAIN_TEXT_MAX_END = 0x03212000

# ELF dynamic & AArch64 relocation constants
DT_NULL = 0
DT_PLTRELSZ = 2
DT_HASH = 4
DT_STRTAB = 5
DT_SYMTAB = 6
DT_RELA = 7
DT_RELASZ = 8
DT_INIT = 12
DT_FINI = 13
DT_JMPREL = 23
DT_INIT_ARRAY = 25
DT_FINI_ARRAY = 26
DT_INIT_ARRAYSZ = 27
DT_FINI_ARRAYSZ = 28

R_AARCH64_ABS64 = 257
R_AARCH64_GLOB_DAT = 1025
R_AARCH64_JUMP_SLOT = 1026
R_AARCH64_RELATIVE = 1027

# Wii U RPL ELF section flag for zlib-compressed sections
SHF_RPL_ZLIB = 0x08000000
SHT_SYMTAB = 2

# Regexes for generated tables and runtime HLE override extraction
RE_FN_ADDRS_BLOCK = re.compile(r"([A-Za-z0-9_]+)_fn_addrs\[\]\s*=\s*\{([^}]+)\}", re.S)
RE_HEX_TOKEN = re.compile(r"0x[0-9a-fA-F]+")
RE_DEFINE_HEX = re.compile(
    r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)\s+\(?\s*(0x[0-9a-fA-F]+)[uUlL]*\s*\)?",
    re.M,
)
RE_HEX_LIT = re.compile(r"^0x([0-9a-fA-F]+)[uUlL]*$")
RE_HLE_OVERRIDE = re.compile(
    r"\bhle_override\s*\(\s*([^,\n]+?)\s*,\s*([^,\n]+?)\s*,\s*([^)\n]+?)\s*\)"
)
RE_TABLE_ENTRY = re.compile(
    r"\{\s*(0x[0-9a-fA-F]+)[uUlL]*\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*\"([^\"]*)\"\s*\}"
)
RE_TINY_LEAF_CASE = re.compile(r"\bcase\s+(0x[0-9a-fA-F]+)[uUlL]*\s*:")


def lz4_decompress_block(src: bytes, uncompressed_size: int) -> bytes:
    """Decompress raw LZ4 block using lz4.block (fast) or pure-Python fallback."""
    try:
        import lz4.block  # type: ignore

        return lz4.block.decompress(src, uncompressed_size=uncompressed_size)
    except ImportError:
        pass

    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        token = src[i]
        i += 1
        lit_len = token >> 4
        if lit_len == 15:
            while True:
                b = src[i]
                i += 1
                lit_len += b
                if b != 255:
                    break
        out.extend(src[i : i + lit_len])
        i += lit_len
        if i >= n:
            break
        offset = src[i] | (src[i + 1] << 8)
        i += 2
        if offset == 0:
            raise ValueError("LZ4 stream error: zero match offset")
        match_len = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while True:
                b = src[i]
                i += 1
                match_len += b
                if b != 255:
                    break
        start = len(out) - offset
        if match_len <= offset:
            out.extend(out[start : start + match_len])
        else:
            for k in range(match_len):
                out.append(out[start + k])
    if len(out) != uncompressed_size:
        raise ValueError(
            f"LZ4 decompressed size mismatch: got {len(out)}, expected {uncompressed_size}"
        )
    return bytes(out)


class MainNso:
    """Minimal standalone Switch NSO0 image + MOD0/DT_RELA parser."""

    def __init__(self, path: Path, base: int = MAIN_BASE):
        raw = path.read_bytes()
        if raw[:4] != b"NSO0":
            raise ValueError(f"{path}: not an NSO0 binary (magic={raw[:4]!r})")
        self.path = path
        self.base = base
        flags = struct.unpack_from("<I", raw, 0x0C)[0]
        self.build_id = raw[0x40:0x60].rstrip(b"\0").hex()

        segs: List[Tuple[int, bytes]] = []
        for i in range(3):
            file_off, mem_off, dec_size = struct.unpack_from("<III", raw, 0x10 + i * 0x10)
            comp_size = struct.unpack_from("<I", raw, 0x60 + i * 4)[0]
            chunk = raw[file_off : file_off + comp_size]
            if flags & (1 << i):
                chunk = lz4_decompress_block(chunk, dec_size)
            segs.append((mem_off, chunk))

        self.bss_size = struct.unpack_from("<I", raw, 0x3C)[0]
        self.text = (segs[0][0], len(segs[0][1]))
        self.rodata = (segs[1][0], len(segs[1][1]))
        self.data = (segs[2][0], len(segs[2][1]))
        end = segs[2][0] + len(segs[2][1]) + self.bss_size
        self.size = (end + 0xFFF) & ~0xFFF

        img = bytearray(self.size)
        for mem_off, chunk in segs:
            img[mem_off : mem_off + len(chunk)] = chunk
        self.image = memoryview(img)

        self.dyn: Dict[int, int] = {}
        self.syms: List[Tuple[str, int, int, int, int]] = []
        self.relocs: List[Tuple[int, int, int, int]] = []
        self._parse_mod0()

    def u32(self, off: int) -> int:
        return struct.unpack_from("<I", self.image, off)[0]

    def u64(self, off: int) -> int:
        return struct.unpack_from("<Q", self.image, off)[0]

    def i64(self, off: int) -> int:
        return struct.unpack_from("<q", self.image, off)[0]

    def cstr(self, off: int) -> str:
        raw = self.image.obj
        end = raw.index(b"\0", off)
        return raw[off:end].decode("utf-8", "replace")

    def _parse_mod0(self) -> None:
        mod0 = self.u32(4)
        if bytes(self.image[mod0 : mod0 + 4]) != b"MOD0":
            raise ValueError(f"{self.path}: invalid MOD0 header at 0x{mod0:x}")
        dyn_off = mod0 + struct.unpack_from("<i", self.image, mod0 + 4)[0]

        off = dyn_off
        while True:
            tag, val = self.u64(off), self.u64(off + 8)
            off += 16
            if tag == DT_NULL:
                break
            self.dyn.setdefault(tag, val)

        strtab = self.dyn.get(DT_STRTAB, 0)
        if DT_HASH in self.dyn and DT_SYMTAB in self.dyn:
            nchain = self.u32(self.dyn[DT_HASH] + 4)
            st = self.dyn[DT_SYMTAB]
            syms_out: List[Tuple[str, int, int, int, int]] = []
            for i in range(nchain):
                o = st + i * 24
                name_off, info, _other, shndx = struct.unpack_from("<IBBH", self.image, o)
                value, size = struct.unpack_from("<QQ", self.image, o + 8)
                syms_out.append((self.cstr(strtab + name_off), info, shndx, value, size))
            self.syms = syms_out

        relocs_out: List[Tuple[int, int, int, int]] = []
        for base_tag, size_tag in ((DT_RELA, DT_RELASZ), (DT_JMPREL, DT_PLTRELSZ)):
            if base_tag in self.dyn and size_tag in self.dyn:
                b = self.dyn[base_tag]
                n = self.dyn[size_tag] // 24
                for i in range(n):
                    r_off, r_info, r_add = struct.unpack_from("<QQq", self.image, b + i * 24)
                    relocs_out.append((r_off, r_info & 0xFFFFFFFF, r_info >> 32, r_add))
        self.relocs = relocs_out

    def symbol_names_by_va(self) -> Dict[int, str]:
        out: Dict[int, str] = {}
        for name, _info, shndx, value, _size in self.syms:
            if name and shndx != 0 and value:
                out.setdefault(self.base + value, name)
        return out


def scan_main_text_pointers(nso: MainNso) -> Dict[str, object]:
    """Extract all vtable & `.data.rel.ro`/`.data`/`.rodata` pointers into main `.text`."""
    text_lo = nso.text[0]
    text_hi = min(nso.text[0] + nso.text[1], MAIN_TEXT_MAX_END - nso.base)
    ro_lo, ro_hi = nso.rodata[0], nso.rodata[0] + nso.rodata[1]
    data_lo, data_hi = nso.data[0], nso.data[0] + nso.data[1]

    def in_text(off: int) -> bool:
        return text_lo <= off < text_hi and (off & 3) == 0

    rel_map: Dict[int, int] = {}
    ptr_sites: Dict[int, List[int]] = defaultdict(list)  # target_va -> [site_va, ...]
    total_reloc_slots = 0
    ro_reloc_slots = 0
    data_reloc_slots = 0
    sym_reloc_slots = 0

    for r_off, typ, sym_idx, r_add in nso.relocs:
        if typ == R_AARCH64_RELATIVE:
            rel_map[r_off] = r_add
            if in_text(r_add):
                target_va = nso.base + r_add
                site_va = nso.base + r_off
                ptr_sites[target_va].append(site_va)
                total_reloc_slots += 1
                if ro_lo <= r_off < ro_hi:
                    ro_reloc_slots += 1
                elif data_lo <= r_off < data_hi:
                    data_reloc_slots += 1
        elif typ in (R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT):
            if sym_idx < len(nso.syms):
                _nm, _info, shndx, sval, _sz = nso.syms[sym_idx]
                if shndx != 0:
                    target_off = sval + r_add
                    if in_text(target_off):
                        ptr_sites[nso.base + target_off].append(nso.base + r_off)
                        sym_reloc_slots += 1

    # Also include DT_INIT / DT_FINI / DT_INIT_ARRAY / DT_FINI_ARRAY entries in .text
    init_fini_pcs: Set[int] = set()
    for tag in (DT_INIT, DT_FINI):
        if tag in nso.dyn and in_text(nso.dyn[tag]):
            va = nso.base + nso.dyn[tag]
            init_fini_pcs.add(va)
            ptr_sites[va].append(nso.base + nso.dyn[tag])
    for arr_tag, sz_tag in ((DT_INIT_ARRAY, DT_INIT_ARRAYSZ), (DT_FINI_ARRAY, DT_FINI_ARRAYSZ)):
        if arr_tag in nso.dyn and sz_tag in nso.dyn:
            arr, sz = nso.dyn[arr_tag], nso.dyn[sz_tag]
            for off in range(arr, arr + sz, 8):
                val = rel_map.get(off, nso.u64(off))
                if in_text(val):
                    va = nso.base + val
                    init_fini_pcs.add(va)
                    if (nso.base + off) not in ptr_sites[va]:
                        ptr_sites[va].append(nso.base + off)

    # Identify Itanium C++ vtable clusters:
    # Contiguous 8-byte runs of R_AARCH64_RELATIVE -> .text slots preceded by
    #   [start - 16]: offset_to_top (small non-positive int64, not relocated)
    #   [start - 8] : RTTI typeinfo pointer (reloc outside .text) or 0 (no RTTI)
    text_rel_offs = sorted(off for off, add in rel_map.items() if in_text(add))
    vtable_clusters = 0
    vtable_slots = 0
    vtable_pcs: Set[int] = set()

    i = 0
    n_offs = len(text_rel_offs)
    while i < n_offs:
        start = text_rel_offs[i]
        j = i
        while j + 1 < n_offs and text_rel_offs[j + 1] == text_rel_offs[j] + 8:
            j += 1
        is_vt = False
        if start >= data_lo + 16:
            ott = nso.i64(start - 16)
            rtti_rel = rel_map.get(start - 8)
            rtti_raw = nso.u64(start - 8)
            if -0x100000 <= ott <= 0 and (start - 16) not in rel_map:
                if (rtti_rel is not None and not in_text(rtti_rel)) or (
                    rtti_rel is None and rtti_raw == 0
                ):
                    is_vt = True
        if is_vt:
            vtable_clusters += 1
            vtable_slots += j - i + 1
            for k in range(i, j + 1):
                vtable_pcs.add(nso.base + rel_map[text_rel_offs[k]])
        i = j + 1

    return {
        "text_va_lo": nso.base + text_lo,
        "text_va_hi": nso.base + text_hi,
        "ro_va_lo": nso.base + ro_lo,
        "ro_va_hi": nso.base + ro_hi,
        "data_va_lo": nso.base + data_lo,
        "data_va_hi": nso.base + data_hi,
        "vtable_clusters": vtable_clusters,
        "vtable_slots": vtable_slots,
        "vtable_pcs": vtable_pcs,
        "all_pcs": set(ptr_sites.keys()),
        "ptr_sites": ptr_sites,
        "total_reloc_slots": total_reloc_slots,
        "ro_reloc_slots": ro_reloc_slots,
        "data_reloc_slots": data_reloc_slots,
        "sym_reloc_slots": sym_reloc_slots,
        "init_fini_count": len(init_fini_pcs),
    }


def is_strictly_sorted(addrs: Sequence[int]) -> bool:
    return all(addrs[i] < addrs[i + 1] for i in range(len(addrs) - 1))


def load_gen_tables(gen_main_dir: Path) -> Tuple[Set[int], Dict[str, int], List[str]]:
    """Parse `build/gen_turbo/main/*/*_table.c` fn_addrs[] arrays."""
    all_addrs: Set[int] = set()
    per_part: Dict[str, int] = {}
    unsorted_parts: List[str] = []

    table_files = sorted(gen_main_dir.glob("*/*_table.c"))
    for path in table_files:
        txt = path.read_text(encoding="utf-8", errors="replace")
        m = RE_FN_ADDRS_BLOCK.search(txt)
        if not m:
            continue
        part = m.group(1)
        addrs = [int(tok, 16) for tok in RE_HEX_TOKEN.findall(m.group(2))]
        if not is_strictly_sorted(addrs):
            unsorted_parts.append(f"{path.name} ({part})")
        per_part[part] = len(addrs)
        all_addrs.update(addrs)

    return all_addrs, per_part, unsorted_parts


def read_rpl_fn_addrs(path: Path) -> Tuple[str, List[int]]:
    """Parse a Wii U big-endian 32-bit RPL binary and extract its `*_fn_addrs` table."""
    data = path.read_bytes()
    if data[:4] != b"\x7fELF":
        raise ValueError(f"{path}: not an ELF/RPL file")
    e_shoff = struct.unpack_from(">I", data, 32)[0]
    e_shentsize, e_shnum, _e_shstrndx = struct.unpack_from(">HHH", data, 46)

    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        shdrs.append(struct.unpack_from(">IIIIIIIIII", data, off))

    def load_sec(idx: int) -> bytes:
        _name, _type, flags, _addr, off, sz, _link, _info, _align, _entsz = shdrs[idx]
        raw = data[off : off + sz]
        if flags & SHF_RPL_ZLIB:
            dec_sz = struct.unpack_from(">I", raw, 0)[0]
            raw = zlib.decompress(raw[4:])
            if len(raw) != dec_sz:
                raise ValueError(f"{path}: section {idx} zlib size mismatch")
        return raw

    symtab_idx = next((i for i, s in enumerate(shdrs) if s[1] == SHT_SYMTAB), None)
    if symtab_idx is None:
        return path.stem, []

    syms_raw = load_sec(symtab_idx)
    strtab = load_sec(shdrs[symtab_idx][6])

    for o in range(0, len(syms_raw), 16):
        st_name, st_value, st_size, _info, _other, st_shndx = struct.unpack_from(
            ">IIIBBH", syms_raw, o
        )
        end = strtab.index(b"\0", st_name)
        name = strtab[st_name:end].decode("utf-8", "replace")
        if name.endswith("_fn_addrs") and st_size > 0 and st_shndx < len(shdrs):
            sec = load_sec(st_shndx)
            sec_addr = shdrs[st_shndx][3]
            rel_off = st_value - sec_addr
            cnt = st_size // 4
            addrs = list(struct.unpack_from(f">{cnt}I", sec, rel_off))
            return name[: -len("_fn_addrs")], addrs

    return path.stem, []


def load_staged_rpls(rpl_dir: Path) -> Tuple[Set[int], Dict[str, int], List[str]]:
    """Extract all `acnh_main_*.rpl` and `acnh_hot_0.rpl` function address tables."""
    all_addrs: Set[int] = set()
    per_rpl: Dict[str, int] = {}
    unsorted_rpls: List[str] = []

    rpl_files = sorted(rpl_dir.glob("acnh_main_*.rpl"))
    hot_rpl = rpl_dir / "acnh_hot_0.rpl"
    if hot_rpl.is_file():
        rpl_files.insert(0, hot_rpl)

    for path in rpl_files:
        _sym_part, addrs = read_rpl_fn_addrs(path)
        if not is_strictly_sorted(addrs):
            unsorted_rpls.append(path.name)
        per_rpl[path.name] = len(addrs)
        all_addrs.update(addrs)

    return all_addrs, per_rpl, unsorted_rpls


def strip_c_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


def filter_production_c(src: str) -> str:
    """Exclude `#ifdef GAME_HOT_HLE_STANDALONE` and `#if 0` blocks."""
    out: List[str] = []
    stack: List[List[object]] = []
    for line in src.splitlines(True):
        s = line.strip()
        if re.match(r"^#\s*ifdef\s+GAME_HOT_HLE_STANDALONE\b", s) or re.match(
            r"^#\s*if\s+defined\s*\(\s*GAME_HOT_HLE_STANDALONE\s*\)", s
        ):
            stack.append(["standalone", False])
            out.append("\n")
            continue
        if re.match(r"^#\s*ifndef\s+GAME_HOT_HLE_STANDALONE\b", s) or re.match(
            r"^#\s*if\s+!\s*defined\s*\(\s*GAME_HOT_HLE_STANDALONE\s*\)", s
        ):
            stack.append(["standalone", True])
            out.append("\n")
            continue
        if re.match(r"^#\s*if\s+0\b", s):
            stack.append(["if0", False])
            out.append("\n")
            continue
        if re.match(r"^#\s*if", s):
            stack.append(["normal", True])
            out.append(line)
            continue
        if re.match(r"^#\s*else\b", s):
            if stack and stack[-1][0] in ("standalone", "if0"):
                stack[-1][1] = not bool(stack[-1][1])
            out.append(line)
            continue
        if re.match(r"^#\s*elif\b", s):
            if stack and stack[-1][0] in ("standalone", "if0"):
                stack[-1][1] = True
            out.append(line)
            continue
        if re.match(r"^#\s*endif\b", s):
            if stack:
                stack.pop()
            out.append(line)
            continue
        out.append(line if all(bool(item[1]) for item in stack) else "\n")
    return "".join(out)


def load_runtime_overrides(runtime_dir: Path) -> Dict[int, str]:
    """Collect active main-range runtime HLE overrides and tiny-leaf dispatch PCs."""
    macros: Dict[str, int] = {}
    override_sources: Dict[int, str] = {}

    files = sorted(
        list(runtime_dir.rglob("*.c"))
        + list(runtime_dir.rglob("*.h"))
        + list(runtime_dir.rglob("*.inc"))
    )
    cached: List[Tuple[Path, str, str]] = []
    for path in files:
        raw = path.read_text(encoding="utf-8", errors="replace")
        if "#define" in raw or "# define" in raw:
            for m in RE_DEFINE_HEX.finditer(raw):
                macros[m.group(1)] = int(m.group(2), 16)
        if (
            "hle_override" in raw
            or "GameHotHleEntry" in raw
            or "dispatch_try_tiny_leaf" in raw
        ):
            cached.append((path, str(path.relative_to(runtime_dir)), raw))

    for path, rel, raw in cached:
        txt = filter_production_c(strip_c_comments(raw))

        for m in RE_HLE_OVERRIDE.finditer(txt):
            arg0 = m.group(1).strip()
            arg2 = m.group(3).strip().strip('"')
            if (
                arg0.startswith("uint64_t")
                or "tbl[i]" in arg0
                or "entries[i]" in arg0
                or "_table[i]" in arg0
            ):
                continue
            pc: Optional[int] = None
            mh = RE_HEX_LIT.match(arg0)
            if mh:
                pc = int(mh.group(1), 16)
            elif arg0 in macros:
                pc = macros[arg0]
            if pc is not None and MAIN_BASE <= pc < MAIN_TEXT_MAX_END:
                override_sources.setdefault(pc, f"hle_override({arg2}) @ {rel}")

        if path.suffix == ".c" and "GameHotHleEntry" in txt:
            for m in RE_TABLE_ENTRY.finditer(txt):
                pc = int(m.group(1), 16)
                name = m.group(3)
                if MAIN_BASE <= pc < MAIN_TEXT_MAX_END:
                    override_sources.setdefault(pc, f"GameHotHleEntry({name}) @ {rel}")

        if rel == "core/dispatch.c":
            m_leaf = re.search(
                r"dispatch_try_tiny_leaf\s*\([^{]+\{(.*?)^\}",
                txt,
                re.S | re.M,
            )
            if m_leaf:
                for cm in RE_TINY_LEAF_CASE.finditer(m_leaf.group(1)):
                    pc = int(cm.group(1), 16)
                    if MAIN_BASE <= pc < MAIN_TEXT_MAX_END:
                        override_sources.setdefault(pc, f"dispatch_try_tiny_leaf @ {rel}")

    return override_sources


def resolve_default_rpl_dir(root: Path) -> Optional[Path]:
    for cand in (root / "build/title/code", root / "build/rpls", root / "build"):
        if list(cand.glob("acnh_main_*.rpl")):
            return cand
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify 100% dispatch coverage for all vtable & function pointers in exefs/main."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to acnh-wiiu workspace root",
    )
    parser.add_argument(
        "--main-nso",
        type=Path,
        default=None,
        help="Path to exefs/main NSO0 (default: <root>/build/title/content/exefs/main)",
    )
    parser.add_argument(
        "--gen-dir",
        type=Path,
        default=None,
        help="Path to generated main tables dir (default: <root>/build/gen_turbo/main)",
    )
    parser.add_argument(
        "--rpl-dir",
        type=Path,
        default=None,
        help="Path to staged acnh_*.rpl directory (auto-detects build/title/code or build/rpls)",
    )
    parser.add_argument(
        "--no-rpl",
        action="store_true",
        help="Skip binary staged RPL fn_addrs verification",
    )
    parser.add_argument(
        "--strict-tables-only",
        action="store_true",
        help="Require every target in generated tables (disallow runtime hle_override L2-reclaim coverage)",
    )
    parser.add_argument(
        "--max-show",
        type=int,
        default=50,
        help="Maximum missing PCs to display in report (default: 50)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report instead of human summary",
    )
    args = parser.parse_args()

    t0 = time.monotonic()
    root = args.root.resolve()
    main_nso_path = (args.main_nso or (root / "build/title/content/exefs/main")).resolve()
    gen_dir = (args.gen_dir or (root / "build/gen_turbo/main")).resolve()
    runtime_dir = (root / "runtime").resolve()
    rpl_dir = None if args.no_rpl else (args.rpl_dir.resolve() if args.rpl_dir else resolve_default_rpl_dir(root))

    if not main_nso_path.is_file():
        print(f"ERROR: exefs/main not found at {main_nso_path}", file=sys.stderr)
        return 1
    if not gen_dir.is_dir():
        print(f"ERROR: generated table directory not found at {gen_dir}", file=sys.stderr)
        return 1

    nso = MainNso(main_nso_path, base=MAIN_BASE)
    scan = scan_main_text_pointers(nso)
    sym_names = nso.symbol_names_by_va()

    gen_addrs, gen_parts, gen_unsorted = load_gen_tables(gen_dir)
    if not gen_addrs:
        print(f"ERROR: no *_table.c function address tables found in {gen_dir}", file=sys.stderr)
        return 1

    rpl_addrs: Set[int] = set()
    rpl_parts: Dict[str, int] = {}
    rpl_unsorted: List[str] = []
    rpl_checked = False
    if rpl_dir is not None and rpl_dir.is_dir():
        rpl_addrs, rpl_parts, rpl_unsorted = load_staged_rpls(rpl_dir)
        rpl_checked = bool(rpl_addrs)

    overrides = {} if args.strict_tables_only else load_runtime_overrides(runtime_dir)
    override_pcs = set(overrides.keys())

    all_pcs: Set[int] = scan["all_pcs"]  # type: ignore[assignment]
    vtable_pcs: Set[int] = scan["vtable_pcs"]  # type: ignore[assignment]
    ptr_sites: Dict[int, List[int]] = scan["ptr_sites"]  # type: ignore[assignment]

    gen_resolvable = gen_addrs | override_pcs
    missing_gen = sorted(all_pcs - gen_resolvable)
    missing_vt_gen = sorted(vtable_pcs - gen_resolvable)
    reclaimed_in_all = sorted((all_pcs - gen_addrs) & override_pcs)
    reclaimed_in_vt = sorted((vtable_pcs - gen_addrs) & override_pcs)

    missing_rpl: List[int] = []
    rpl_vs_gen_only_gen: List[int] = []
    rpl_vs_gen_only_rpl: List[int] = []
    if rpl_checked:
        rpl_resolvable = rpl_addrs | override_pcs
        missing_rpl = sorted(all_pcs - rpl_resolvable)
        rpl_vs_gen_only_gen = sorted(gen_addrs - rpl_addrs)
        rpl_vs_gen_only_rpl = sorted(rpl_addrs - gen_addrs)

    elapsed = time.monotonic() - t0
    ok = (
        len(missing_gen) == 0
        and len(gen_unsorted) == 0
        and (not rpl_checked or (len(missing_rpl) == 0 and len(rpl_unsorted) == 0))
    )

    if args.json:
        report = {
            "ok": ok,
            "elapsed_sec": round(elapsed, 4),
            "main_nso": str(main_nso_path),
            "build_id": nso.build_id,
            "text_range": [f"0x{scan['text_va_lo']:08x}", f"0x{scan['text_va_hi']:08x}"],
            "vtable_clusters": scan["vtable_clusters"],
            "vtable_slots": scan["vtable_slots"],
            "vtable_unique_pcs": len(vtable_pcs),
            "vtable_in_tables": len(vtable_pcs & gen_addrs),
            "vtable_in_hle_overrides": len(reclaimed_in_vt),
            "vtable_missing": [f"0x{pc:08x}" for pc in missing_vt_gen],
            "all_reloc_slots": scan["total_reloc_slots"],
            "all_unique_pcs": len(all_pcs),
            "all_in_tables": len(all_pcs & gen_addrs),
            "all_in_hle_overrides": len(reclaimed_in_all),
            "all_missing": [f"0x{pc:08x}" for pc in missing_gen],
            "gen_table_parts": gen_parts,
            "gen_table_total_unique": len(gen_addrs),
            "gen_unsorted": gen_unsorted,
            "rpl_checked": rpl_checked,
            "rpl_dir": str(rpl_dir) if rpl_dir else None,
            "rpl_parts": rpl_parts,
            "rpl_total_unique": len(rpl_addrs),
            "rpl_missing": [f"0x{pc:08x}" for pc in missing_rpl],
            "rpl_unsorted": rpl_unsorted,
            "rpl_table_parity_delta": {
                "only_in_gen": len(rpl_vs_gen_only_gen),
                "only_in_rpl": len(rpl_vs_gen_only_rpl),
            },
            "runtime_override_count": len(override_pcs),
        }
        print(json.dumps(report, indent=2))
        return 0 if ok else 1

    print("=== ACNH Static Vtable & Function-Pointer Coverage Verification ===")
    print(
        f"NSO: {main_nso_path} (build_id={nso.build_id[:16]}...)\n"
        f"  .text:   0x{scan['text_va_lo']:08x}..0x{scan['text_va_hi']:08x} "
        f"({(scan['text_va_hi'] - scan['text_va_lo']) / (1024 * 1024):.2f} MiB)\n"
        f"  .rodata: 0x{scan['ro_va_lo']:08x}..0x{scan['ro_va_hi']:08x}\n"
        f"  .data:   0x{scan['data_va_lo']:08x}..0x{scan['data_va_hi']:08x}"
    )
    print(
        f"Scanned pointers into .text:\n"
        f"  Itanium C++ vtables: {scan['vtable_clusters']:,} clusters, "
        f"{scan['vtable_slots']:,} slots, {len(vtable_pcs):,} unique PCs\n"
        f"  All .data.rel.ro/.data/.rodata relocs: {scan['total_reloc_slots']:,} RELATIVE slots "
        f"(ro={scan['ro_reloc_slots']:,}, data={scan['data_reloc_slots']:,}, "
        f"sym={scan['sym_reloc_slots']:,}, init/fini={scan['init_fini_count']:,}), "
        f"{len(all_pcs):,} unique PCs"
    )
    print(
        f"Generated tables ({gen_dir}): {len(gen_parts)} parts, "
        f"{len(gen_addrs):,} unique functions"
        + (f" [UNSORTED: {', '.join(gen_unsorted)}]" if gen_unsorted else " (all strictly sorted)")
    )
    if rpl_checked:
        parity_note = (
            "1:1 parity with gen_turbo"
            if (not rpl_vs_gen_only_gen and not rpl_vs_gen_only_rpl)
            else f"DRIFT: +{len(rpl_vs_gen_only_rpl)} rpl-only, -{len(rpl_vs_gen_only_gen)} gen-only"
        )
        print(
            f"Staged RPL binaries ({rpl_dir}): {len(rpl_parts)} RPLs, "
            f"{len(rpl_addrs):,} unique functions ({parity_note})"
            + (f" [UNSORTED: {', '.join(rpl_unsorted)}]" if rpl_unsorted else "")
        )
    if not args.strict_tables_only:
        print(f"Active runtime HLE overrides + tiny-leaf PCs scanned: {len(override_pcs):,}")

    vt_covered = len(vtable_pcs) - len(missing_vt_gen)
    all_covered = len(all_pcs) - len(missing_gen)
    vt_pct = (100.0 * vt_covered / len(vtable_pcs)) if vtable_pcs else 100.0
    all_pct = (100.0 * all_covered / len(all_pcs)) if all_pcs else 100.0

    print("\nCoverage Summary:")
    print(
        f"  C++ vtable targets:     {vt_covered:,} / {len(vtable_pcs):,} ({vt_pct:.3f}%) "
        f"[tables={len(vtable_pcs & gen_addrs):,}, hle_override={len(reclaimed_in_vt):,}, "
        f"missing={len(missing_vt_gen):,}]"
    )
    print(
        f"  All .text ptr targets:  {all_covered:,} / {len(all_pcs):,} ({all_pct:.3f}%) "
        f"[tables={len(all_pcs & gen_addrs):,}, hle_override={len(reclaimed_in_all):,}, "
        f"missing={len(missing_gen):,}]"
    )
    if rpl_checked:
        rpl_cov = len(all_pcs) - len(missing_rpl)
        rpl_pct = (100.0 * rpl_cov / len(all_pcs)) if all_pcs else 100.0
        print(
            f"  Staged RPL coverage:    {rpl_cov:,} / {len(all_pcs):,} ({rpl_pct:.3f}%) "
            f"[rpl_tables={len(all_pcs & rpl_addrs):,}, hle_override={len((all_pcs - rpl_addrs) & override_pcs):,}, "
            f"missing={len(missing_rpl):,}]"
        )

    if reclaimed_in_all:
        print(
            f"\nL2-reclaimed targets covered via active runtime hle_override ({len(reclaimed_in_all)}):"
        )
        for pc in reclaimed_in_all:
            print(f"  0x{pc:08x}  {overrides[pc]}")

    if missing_gen:
        print(f"\nMISSING PCs ({len(missing_gen)}) — WOULD TRIGGER FATAL AT RUNTIME:")
        for pc in missing_gen[: args.max_show]:
            sites = ptr_sites.get(pc, [])
            site_preview = ", ".join(f"0x{s:08x}" for s in sites[:3])
            if len(sites) > 3:
                site_preview += f" (+{len(sites) - 3} more)"
            sym = sym_names.get(pc, "")
            sym_s = f" ({sym})" if sym else ""
            print(f"  0x{pc:08x}{sym_s}  referenced at [{site_preview}]")
        if len(missing_gen) > args.max_show:
            print(f"  ... and {len(missing_gen) - args.max_show} more")

    if rpl_checked and missing_rpl:
        print(f"\nMISSING PCs IN STAGED RPLs ({len(missing_rpl)}):")
        for pc in missing_rpl[: args.max_show]:
            print(f"  0x{pc:08x}")

    status = "PASS" if ok else "FAIL"
    print(f"\nResult: {status} ({elapsed:.2f}s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
