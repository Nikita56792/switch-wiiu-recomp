#!/usr/bin/env python3
"""Safe R_PPC_NONE relocation stripper for Cafe OS (Wii U) `.rpl` / `.rpx` modules.

`powerpc-eabi-ld --emit-relocs` + `elf2rpl` leaves resolved local branches and
dropped relocations as 12-byte `R_PPC_NONE` (`r_type == 0`) tombstones inside
`SHT_RELA` sections (over 92% of all relocations in lifted ACNH gamelib RPLs:
~5.65M entries, ~15.8 MiB on disk and ~64.6 MiB uncompressed in `OSDynLoad`).

This tool strips all `R_PPC_NONE` entries from every `SHT_RELA` section while
reproducing the exact binary conventions of `devkitPro/wut` `elf2rpl`:
  1. Preserves all non-RELA sections (`.text`, `.rodata`, `.data`, `.eh_frame`,
     `.fexports`, `.fimport_*`, `.symtab`, `.strtab`, `.shstrtab`, etc.)
     100% byte-for-byte identically (both on-disk and decompressed).
  2. Preserves every non-`R_PPC_NONE` (`(r_info & 0xFF) != 0`) `Elf32_Rela`
     entry in exact original order with identical `(r_offset, r_info, r_addend)`.
     (If a non-empty `SHT_RELA` section contained ONLY `R_PPC_NONE` entries, a
     single 12-byte `(0, 0, 0)` sentinel is kept so `sh_size > 0`, matching
     `elf2rpl`'s `calculateSectionOffsets` non-empty section invariant.)
  3. Re-encodes modified `SHT_RELA` sections using `elf2rpl`'s exact zlib rule:
     `SHF_RPL_ZLIB` (`0x08000000`) + `>I` uncompressed size + `zlib.compress(level)`
     iff `len(uncompressed) >= 24` (`0x18`), otherwise stored raw with
     `SHF_RPL_ZLIB` cleared. Unmodified `SHT_RELA` sections keep their exact
     original on-disk bytes.
  4. Recomputes `SHT_RPL_FILEINFO.tempSize` (offset `+0x1C`) using `elf2rpl`'s
     exact `generateFileInfo` formula:
         tempSize = sum(uncompressed_size + 0x80
                        for sec with sh_addr < 0x02000000
                        excluding (sh_addr == 0 and sh_type in {CRCS, FILEINFO}))
     Asserts that the input RPL's original `tempSize` matches this exact formula
     before modifying a single byte.
  5. Recomputes `SHT_RPL_CRCS` (`0x80000003`) using `elf2rpl`'s exact formula:
     `zlib.crc32(decompressed_bytes) & 0xFFFFFFFF` for every non-empty section
     except `SHT_NULL`, `SHT_NOBITS`, and `SHT_RPL_CRCS` itself (`0`), including
     updating `SHT_RPL_FILEINFO`'s own CRC entry after patching `tempSize`.
  6. Re-lays out section file offsets using `elf2rpl`'s exact 6-pass order
     starting at `e_shoff + align_up(e_shnum * e_shentsize, 64)`:
       Pass 1: SHT_RPL_CRCS
       Pass 2: SHT_RPL_FILEINFO
       Pass 3: Data (SHF_WRITE|SHF_ALLOC, not SHF_EXECINSTR, not IMPORTS/NOBITS)
       Pass 4: Load (SHF_ALLOC & (EXPORTS/IMPORTS or neither W nor X))
       Pass 5: Code (SHF_EXECINSTR, not EXPORTS/IMPORTS/CRCS/FILEINFO/NOBITS)
       Pass 6: Temp (not ALLOC and not EXECINSTR, e.g. SHT_RELA)
  7. Built-in `--verify` self-check independently parses both input and output,
     proves byte-for-byte non-RELA identity, exact non-NONE relocation equality,
     CRC32 & FileInfo validity, layout integrity, and runs `readrpl -a` with
     strict error/CRC-warning scanning.

Usage:
  strip_rpl_none_relocs.py input.rpl output.rpl [--verify]
  strip_rpl_none_relocs.py --in-dir build/rpls --out-dir build/rpls_stripped_test --verify
  strip_rpl_none_relocs.py --in-place path/to/mod.rpl [--verify]
  strip_rpl_none_relocs.py --check build/rpls/*.rpl
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def _retry_win_io(fn, *args, retries: int = 8, base_delay: float = 0.05):
    for attempt in range(retries):
        try:
            return fn(*args)
        except OSError:
            if sys.platform != "win32" or attempt + 1 >= retries:
                raise
            time.sleep(base_delay * (attempt + 1))

# ELF32-BE / Cafe OS RPL constants
ELF_MAGIC = b"\x7fELF"
ELFCLASS32 = 1
ELFDATA2MSB = 2
EABI_CAFE = 0xCAFE
ET_CAFE_RPL = 0xFE01
EM_PPC = 20

SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4
SHF_RPL_ZLIB = 0x08000000

SHT_NULL = 0
SHT_RELA = 4
SHT_NOBITS = 8
SHT_RPL_EXPORTS = 0x80000001
SHT_RPL_IMPORTS = 0x80000002
SHT_RPL_CRCS = 0x80000003
SHT_RPL_FILEINFO = 0x80000004

R_PPC_NONE = 0
RELA_ENTRY_SIZE = 12
ELF2RPL_ZLIB_MIN_SIZE = 24  # 0x18, proven from elf2rpl deflateSections
ELF2RPL_TEMP_SEC_PAD = 0x80  # 128 B per non-alloc section, proven from elf2rpl
ELF2RPL_SHDR_ALIGN = 64  # 0x40, proven from elf2rpl calculateSectionOffsets
RPL_FILEINFO_MIN_SIZE = 96
RPL_FILEINFO_TEMPSIZE_OFF = 0x1C
RPL_FILEINFO_COMPLEVEL_OFF = 0x44
RPL_FILEINFO_VERSION = 0xCAFE0402

READRPL_ERROR_MARKERS = (
    "unexpected crc for section",
    "failed elf file checks",
    "couldn't decompress",
    "invalid elf magic",
    "error reading section",
    "could not open",
)


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def _is_exec_file(path: str) -> bool:
    return os.path.isfile(path) and (sys.platform == "win32" or os.access(path, os.X_OK))


def find_readrpl(explicit: Optional[str] = None, devkitpro: Optional[str] = None) -> str:
    exe_names = ("readrpl.exe", "readrpl") if sys.platform == "win32" else ("readrpl",)
    if explicit:
        if _is_exec_file(explicit):
            return explicit
        if (
            sys.platform == "win32"
            and not explicit.lower().endswith(".exe")
            and _is_exec_file(explicit + ".exe")
        ):
            return explicit + ".exe"
        raise FileNotFoundError(f"readrpl not executable at {explicit}")
    dkp_roots: List[Path] = []
    for raw_dkp in (devkitpro, os.environ.get("DEVKITPRO"), "/opt/devkitpro"):
        if raw_dkp:
            p = Path(raw_dkp)
            if p not in dkp_roots:
                dkp_roots.append(p)
    candidates: List[str] = []
    for root in dkp_roots:
        for exe in exe_names:
            cand = str(root / "tools" / "bin" / exe)
            candidates.append(cand)
            if _is_exec_file(cand):
                return cand
    for exe in exe_names:
        found = shutil.which(exe)
        if found:
            return found
    raise FileNotFoundError(
        f"readrpl not found in {candidates} or PATH (pass --readrpl, --devkitpro, or set DEVKITPRO)"
    )


@dataclass
class Section:
    index: int
    sh_name: int
    sh_type: int
    sh_flags: int
    sh_addr: int
    sh_offset: int
    sh_size: int
    sh_link: int
    sh_info: int
    sh_addralign: int
    sh_entsize: int
    raw_bytes: bytes  # exact on-disk payload (empty for SHT_NULL / SHT_NOBITS)
    name: str = ""

    def decompressed_bytes(self) -> bytes:
        if self.sh_type in (SHT_NULL, SHT_NOBITS) or not self.raw_bytes:
            return b""
        if self.sh_flags & SHF_RPL_ZLIB:
            if len(self.raw_bytes) < 4:
                raise ValueError(
                    f"Section [{self.index}] {self.name!r}: SHF_RPL_ZLIB set but len={len(self.raw_bytes)} < 4"
                )
            expected_len = struct.unpack_from(">I", self.raw_bytes, 0)[0]
            dec = zlib.decompress(self.raw_bytes[4:])
            if len(dec) != expected_len:
                raise ValueError(
                    f"Section [{self.index}] {self.name!r}: zlib decompressed size {len(dec)} != header {expected_len}"
                )
            return dec
        return self.raw_bytes

    def uncompressed_size(self) -> int:
        if self.sh_type == SHT_NULL:
            return 0
        if self.sh_type == SHT_NOBITS:
            return self.sh_size
        if not self.raw_bytes:
            return 0
        if self.sh_flags & SHF_RPL_ZLIB:
            return struct.unpack_from(">I", self.raw_bytes, 0)[0]
        return len(self.raw_bytes)

    def pack_shdr(self) -> bytes:
        return struct.pack(
            ">IIIIIIIIII",
            self.sh_name,
            self.sh_type,
            self.sh_flags,
            self.sh_addr,
            self.sh_offset,
            self.sh_size,
            self.sh_link,
            self.sh_info,
            self.sh_addralign,
            self.sh_entsize,
        )


@dataclass
class ParsedRpl:
    ehdr_bytes: bytes
    e_entry: int
    e_phoff: int
    e_shoff: int
    e_flags: int
    e_ehsize: int
    e_phentsize: int
    e_phnum: int
    e_shentsize: int
    e_shnum: int
    e_shstrndx: int
    sections: List[Section]
    crc_idx: int
    fileinfo_idx: int
    file_size: int

    def stored_crcs(self) -> Tuple[int, ...]:
        crc_raw = self.sections[self.crc_idx].raw_bytes
        if len(crc_raw) != self.e_shnum * 4:
            raise ValueError(
                f"SHT_RPL_CRCS size {len(crc_raw)} != shnum*4 ({self.e_shnum * 4})"
            )
        return struct.unpack(f">{self.e_shnum}I", crc_raw)

    def fileinfo_bytes(self) -> bytes:
        sec = self.sections[self.fileinfo_idx]
        if sec.sh_flags & SHF_RPL_ZLIB:
            raise ValueError("SHT_RPL_FILEINFO unexpectedly has SHF_RPL_ZLIB set")
        if len(sec.raw_bytes) < RPL_FILEINFO_MIN_SIZE:
            raise ValueError(
                f"SHT_RPL_FILEINFO size {len(sec.raw_bytes)} < {RPL_FILEINFO_MIN_SIZE}"
            )
        return sec.raw_bytes

    def fileinfo_temp_size(self) -> int:
        return struct.unpack_from(">I", self.fileinfo_bytes(), RPL_FILEINFO_TEMPSIZE_OFF)[0]

    def fileinfo_comp_level(self) -> int:
        lvl = struct.unpack_from(">i", self.fileinfo_bytes(), RPL_FILEINFO_COMPLEVEL_OFF)[0]
        return lvl if 1 <= lvl <= 9 else 6


@dataclass
class RelaSectionStat:
    index: int
    name: str
    old_disk_bytes: int
    new_disk_bytes: int
    old_uncomp_bytes: int
    new_uncomp_bytes: int
    total_relocs: int
    stripped_none_relocs: int
    kept_relocs: int
    sentinel_kept: bool = False


@dataclass
class StripStats:
    in_path: Path
    out_path: Path
    old_file_bytes: int
    new_file_bytes: int
    old_temp_size: int
    new_temp_size: int
    total_relocs_before: int
    stripped_none_relocs: int
    kept_relocs_after: int
    old_rela_disk_bytes: int
    new_rela_disk_bytes: int
    old_rela_uncomp_bytes: int
    new_rela_uncomp_bytes: int
    rela_sections: List[RelaSectionStat] = field(default_factory=list)
    verified: bool = False


def parse_rpl(data: bytes, label: str = "<memory>") -> ParsedRpl:
    if len(data) < 52 or data[:4] != ELF_MAGIC:
        raise ValueError(f"{label}: not an ELF/RPL binary")
    e_ident = data[:16]
    if e_ident[4] != ELFCLASS32 or e_ident[5] != ELFDATA2MSB:
        raise ValueError(f"{label}: expected 32-bit big-endian ELF")
    (
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from(">HHIIIIIHHHHHH", data, 16)
    e_abi = struct.unpack_from(">H", e_ident, 7)[0]
    if e_abi != EABI_CAFE or e_type != ET_CAFE_RPL or e_machine != EM_PPC:
        raise ValueError(
            f"{label}: unexpected RPL header (abi=0x{e_abi:x}, type=0x{e_type:x}, machine={e_machine})"
        )
    if e_ehsize != 52 or e_shentsize != 40 or e_phnum != 0:
        raise ValueError(
            f"{label}: unexpected ELF sizes (ehsize={e_ehsize}, shentsize={e_shentsize}, phnum={e_phnum})"
        )
    if e_shoff + e_shnum * e_shentsize > len(data):
        raise ValueError(f"{label}: section header table exceeds file size")

    sections: List[Section] = []
    crc_idxs: List[int] = []
    fi_idxs: List[int] = []
    for i in range(e_shnum):
        hdr = struct.unpack_from(">IIIIIIIIII", data, e_shoff + i * e_shentsize)
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = hdr
        if sh_type in (SHT_NULL, SHT_NOBITS) or sh_size == 0:
            raw = b""
        else:
            if sh_offset + sh_size > len(data):
                raise ValueError(
                    f"{label}: section [{i}] range 0x{sh_offset:x}+0x{sh_size:x} exceeds file size 0x{len(data):x}"
                )
            raw = data[sh_offset : sh_offset + sh_size]
        sec = Section(
            index=i,
            sh_name=sh_name,
            sh_type=sh_type,
            sh_flags=sh_flags,
            sh_addr=sh_addr,
            sh_offset=sh_offset,
            sh_size=sh_size,
            sh_link=sh_link,
            sh_info=sh_info,
            sh_addralign=sh_addralign,
            sh_entsize=sh_entsize,
            raw_bytes=raw,
        )
        sections.append(sec)
        if sh_type == SHT_RPL_CRCS:
            crc_idxs.append(i)
        elif sh_type == SHT_RPL_FILEINFO:
            fi_idxs.append(i)

    if len(crc_idxs) != 1:
        raise ValueError(f"{label}: expected exactly 1 SHT_RPL_CRCS section, found {len(crc_idxs)}")
    if len(fi_idxs) != 1:
        raise ValueError(f"{label}: expected exactly 1 SHT_RPL_FILEINFO section, found {len(fi_idxs)}")
    if not (0 <= e_shstrndx < e_shnum):
        raise ValueError(f"{label}: invalid e_shstrndx={e_shstrndx}")

    shstr = sections[e_shstrndx].decompressed_bytes()
    for sec in sections:
        if sec.sh_name < len(shstr):
            end = shstr.find(b"\x00", sec.sh_name)
            if end != -1:
                sec.name = shstr[sec.sh_name : end].decode("ascii", "replace")

    return ParsedRpl(
        ehdr_bytes=data[:52],
        e_entry=e_entry,
        e_phoff=e_phoff,
        e_shoff=e_shoff,
        e_flags=e_flags,
        e_ehsize=e_ehsize,
        e_phentsize=e_phentsize,
        e_phnum=e_phnum,
        e_shentsize=e_shentsize,
        e_shnum=e_shnum,
        e_shstrndx=e_shstrndx,
        sections=sections,
        crc_idx=crc_idxs[0],
        fileinfo_idx=fi_idxs[0],
        file_size=len(data),
    )


def compute_section_crc(sec: Section) -> int:
    """Exact elf2rpl CRC32 formula: CRC32 over decompressed bytes, 0 for NULL/NOBITS/CRCS/empty."""
    if sec.sh_type in (SHT_NULL, SHT_NOBITS, SHT_RPL_CRCS) or not sec.raw_bytes:
        return 0
    return zlib.crc32(sec.decompressed_bytes()) & 0xFFFFFFFF


def compute_temp_size(sections: Sequence[Section]) -> int:
    """Exact elf2rpl generateFileInfo tempSize formula."""
    total = 0
    for sec in sections:
        if sec.sh_addr < 0x02000000:
            if sec.sh_addr == 0 and sec.sh_type in (SHT_RPL_CRCS, SHT_RPL_FILEINFO):
                continue
            total += sec.uncompressed_size() + ELF2RPL_TEMP_SEC_PAD
    return total


def compute_elf2rpl_offsets(
    sections: Sequence[Section], e_shoff: int, e_shentsize: int
) -> Tuple[List[int], int]:
    """Exact elf2rpl calculateSectionOffsets 6-pass layout."""
    n = len(sections)
    offsets: List[Optional[int]] = [None] * n
    cursor = e_shoff + align_up(n * e_shentsize, ELF2RPL_SHDR_ALIGN)

    # Pass 0: SHT_NULL and SHT_NOBITS have sh_offset = 0
    for i, sec in enumerate(sections):
        if sec.sh_type in (SHT_NULL, SHT_NOBITS):
            offsets[i] = 0

    # Pass 1: SHT_RPL_CRCS
    for i, sec in enumerate(sections):
        if sec.sh_type == SHT_RPL_CRCS:
            offsets[i] = cursor
            cursor += len(sec.raw_bytes)

    # Pass 2: SHT_RPL_FILEINFO
    for i, sec in enumerate(sections):
        if sec.sh_type == SHT_RPL_FILEINFO:
            offsets[i] = cursor
            cursor += len(sec.raw_bytes)

    # Pass 3: Data sections — (W|A) and not X, excluding IMPORTS/CRCS/FILEINFO/NOBITS
    for i, sec in enumerate(sections):
        if len(sec.raw_bytes) == 0 or sec.sh_type in (
            SHT_RPL_IMPORTS,
            SHT_RPL_CRCS,
            SHT_RPL_FILEINFO,
            SHT_NOBITS,
        ):
            continue
        if (sec.sh_flags & (SHF_WRITE | SHF_ALLOC | SHF_EXECINSTR)) == (SHF_WRITE | SHF_ALLOC):
            offsets[i] = cursor
            cursor += len(sec.raw_bytes)

    # Pass 4: Load sections — SHF_ALLOC and (EXPORTS/IMPORTS or neither W nor X)
    for i, sec in enumerate(sections):
        if len(sec.raw_bytes) == 0 or not (sec.sh_flags & SHF_ALLOC):
            continue
        if sec.sh_type in (SHT_RPL_EXPORTS, SHT_RPL_IMPORTS) or (
            sec.sh_flags & (SHF_WRITE | SHF_EXECINSTR)
        ) == 0:
            offsets[i] = cursor
            cursor += len(sec.raw_bytes)

    # Pass 5: Code sections — SHF_EXECINSTR, excluding EXPORTS/IMPORTS/CRCS/FILEINFO/NOBITS
    for i, sec in enumerate(sections):
        if len(sec.raw_bytes) == 0 or sec.sh_type in (
            SHT_RPL_EXPORTS,
            SHT_RPL_IMPORTS,
            SHT_RPL_CRCS,
            SHT_RPL_FILEINFO,
            SHT_NOBITS,
        ):
            continue
        if sec.sh_flags & SHF_EXECINSTR:
            offsets[i] = cursor
            cursor += len(sec.raw_bytes)

    # Pass 6: Temp / non-alloc sections — neither ALLOC nor EXECINSTR (SHT_RELA, etc.)
    for i, sec in enumerate(sections):
        if len(sec.raw_bytes) == 0 or sec.sh_type in (
            SHT_RPL_IMPORTS,
            SHT_RPL_CRCS,
            SHT_RPL_FILEINFO,
            SHT_NOBITS,
        ):
            continue
        if (sec.sh_flags & (SHF_ALLOC | SHF_EXECINSTR)) == 0:
            offsets[i] = cursor
            cursor += len(sec.raw_bytes)

    final_offsets: List[int] = []
    for i, off in enumerate(offsets):
        if off is None:
            sec = sections[i]
            raise ValueError(
                f"Failed to calculate offset for section [{i}] {sec.name!r} "
                f"(type=0x{sec.sh_type:x}, flags=0x{sec.sh_flags:x}, size={len(sec.raw_bytes)})"
            )
        final_offsets.append(off)
    return final_offsets, cursor


def validate_rpl_invariants(rpl: ParsedRpl, label: str = "<rpl>") -> None:
    """Prove CRC32, FileInfo.version/tempSize, and 6-pass layout match elf2rpl exactly."""
    fi_bytes = rpl.fileinfo_bytes()
    fi_ver = struct.unpack_from(">I", fi_bytes, 0)[0]
    if fi_ver != RPL_FILEINFO_VERSION:
        raise ValueError(f"{label}: unexpected SHT_RPL_FILEINFO version 0x{fi_ver:08x}")

    stored_crcs = rpl.stored_crcs()
    for sec in rpl.sections:
        calc = compute_section_crc(sec)
        if stored_crcs[sec.index] != calc:
            raise ValueError(
                f"{label}: CRC32 mismatch on section [{sec.index}] {sec.name!r}: "
                f"stored=0x{stored_crcs[sec.index]:08x} != computed=0x{calc:08x}"
            )

    expected_temp = compute_temp_size(rpl.sections)
    actual_temp = rpl.fileinfo_temp_size()
    if actual_temp != expected_temp:
        raise ValueError(
            f"{label}: tempSize formula mismatch: stored=0x{actual_temp:x} ({actual_temp}) "
            f"!= elf2rpl_formula=0x{expected_temp:x} ({expected_temp})"
        )

    expected_offs, expected_end = compute_elf2rpl_offsets(
        rpl.sections, rpl.e_shoff, rpl.e_shentsize
    )
    for sec, exp_off in zip(rpl.sections, expected_offs):
        if sec.sh_offset != exp_off:
            raise ValueError(
                f"{label}: section [{sec.index}] {sec.name!r} sh_offset=0x{sec.sh_offset:x} "
                f"!= elf2rpl_layout=0x{exp_off:x}"
            )
    if expected_end != rpl.file_size:
        raise ValueError(
            f"{label}: file size 0x{rpl.file_size:x} != elf2rpl_layout_end=0x{expected_end:x}"
        )


def encode_section_payload(uncompressed: bytes, comp_level: int) -> Tuple[bytes, bool]:
    """Encode a section payload following elf2rpl deflateSections (>= 24 bytes -> SHF_RPL_ZLIB)."""
    if len(uncompressed) >= ELF2RPL_ZLIB_MIN_SIZE:
        comp = zlib.compress(uncompressed, level=comp_level)
        return struct.pack(">I", len(uncompressed)) + comp, True
    return uncompressed, False


def parse_rela_entries(raw: bytes, label: str = "<rela>") -> List[Tuple[int, int, int]]:
    if len(raw) % RELA_ENTRY_SIZE != 0:
        raise ValueError(f"{label}: SHT_RELA uncompressed size {len(raw)} not multiple of 12")
    return list(struct.iter_unpack(">III", raw))


def strip_rpl_bytes(
    data: bytes,
    label: str = "<memory>",
    allow_nonzero_none: bool = False,
) -> Tuple[bytes, StripStats]:
    """Strip all R_PPC_NONE relocations from an RPL/RPX binary in memory."""
    rpl = parse_rpl(data, label=label)
    validate_rpl_invariants(rpl, label=label)

    comp_level = rpl.fileinfo_comp_level()
    old_temp_size = rpl.fileinfo_temp_size()
    old_crcs = list(rpl.stored_crcs())

    new_sections: List[Section] = []
    new_crcs = list(old_crcs)
    rela_stats: List[RelaSectionStat] = []

    total_relocs_before = 0
    total_stripped_none = 0
    total_kept_after = 0
    old_rela_disk_bytes = 0
    new_rela_disk_bytes = 0
    old_rela_uncomp_bytes = 0
    new_rela_uncomp_bytes = 0

    for sec in rpl.sections:
        if sec.sh_type != SHT_RELA:
            new_sections.append(
                Section(
                    index=sec.index,
                    sh_name=sec.sh_name,
                    sh_type=sec.sh_type,
                    sh_flags=sec.sh_flags,
                    sh_addr=sec.sh_addr,
                    sh_offset=sec.sh_offset,
                    sh_size=sec.sh_size,
                    sh_link=sec.sh_link,
                    sh_info=sec.sh_info,
                    sh_addralign=sec.sh_addralign,
                    sh_entsize=sec.sh_entsize,
                    raw_bytes=sec.raw_bytes,
                    name=sec.name,
                )
            )
            continue

        if sec.sh_entsize not in (0, RELA_ENTRY_SIZE):
            raise ValueError(
                f"{label}: section [{sec.index}] {sec.name!r} unexpected sh_entsize={sec.sh_entsize}"
            )

        dec = sec.decompressed_bytes()
        entries = parse_rela_entries(dec, label=f"{label}:{sec.name}")
        kept_chunks = bytearray()
        n_total = len(entries)
        n_none = 0
        for r_off, r_info, r_add in entries:
            if (r_info & 0xFF) == R_PPC_NONE:
                if not allow_nonzero_none and (r_info != 0 or r_add != 0):
                    raise ValueError(
                        f"{label}:{sec.name}: non-zero R_PPC_NONE entry "
                        f"(offset=0x{r_off:x}, info=0x{r_info:x}, addend=0x{r_add:x})"
                    )
                n_none += 1
            else:
                kept_chunks += struct.pack(">III", r_off, r_info, r_add)

        sentinel_kept = False
        if n_none == 0:
            # Section had zero R_PPC_NONE entries: preserve exact original on-disk bytes!
            new_raw = sec.raw_bytes
            new_flags = sec.sh_flags
            new_uncomp_len = len(dec)
            new_crc = old_crcs[sec.index]
        else:
            if len(kept_chunks) == 0 and len(dec) > 0:
                # Defensive guard: elf2rpl forbids 0-byte non-NULL/non-NOBITS sections.
                # Keep one 12-byte (0, 0, 0) R_PPC_NONE sentinel so sh_size == 12 > 0.
                kept_chunks += struct.pack(">III", 0, 0, 0)
                sentinel_kept = True
                n_none -= 1
            new_dec = bytes(kept_chunks)
            new_uncomp_len = len(new_dec)
            new_raw, is_zlib = encode_section_payload(new_dec, comp_level)
            new_flags = (sec.sh_flags | SHF_RPL_ZLIB) if is_zlib else (sec.sh_flags & ~SHF_RPL_ZLIB)
            new_crc = zlib.crc32(new_dec) & 0xFFFFFFFF if new_dec else 0

        new_crcs[sec.index] = new_crc
        new_sec = Section(
            index=sec.index,
            sh_name=sec.sh_name,
            sh_type=sec.sh_type,
            sh_flags=new_flags,
            sh_addr=sec.sh_addr,
            sh_offset=0,
            sh_size=len(new_raw),
            sh_link=sec.sh_link,
            sh_info=sec.sh_info,
            sh_addralign=sec.sh_addralign,
            sh_entsize=sec.sh_entsize,
            raw_bytes=new_raw,
            name=sec.name,
        )
        new_sections.append(new_sec)

        n_kept = n_total - n_none
        total_relocs_before += n_total
        total_stripped_none += n_none
        total_kept_after += n_kept
        old_rela_disk_bytes += len(sec.raw_bytes)
        new_rela_disk_bytes += len(new_raw)
        old_rela_uncomp_bytes += len(dec)
        new_rela_uncomp_bytes += new_uncomp_len
        rela_stats.append(
            RelaSectionStat(
                index=sec.index,
                name=sec.name,
                old_disk_bytes=len(sec.raw_bytes),
                new_disk_bytes=len(new_raw),
                old_uncomp_bytes=len(dec),
                new_uncomp_bytes=new_uncomp_len,
                total_relocs=n_total,
                stripped_none_relocs=n_none,
                kept_relocs=n_kept,
                sentinel_kept=sentinel_kept,
            )
        )

    # Update SHT_RPL_FILEINFO.tempSize and its CRC32
    new_temp_size = compute_temp_size(new_sections)
    if new_temp_size > old_temp_size:
        raise RuntimeError(
            f"{label}: internal error: new_temp_size (0x{new_temp_size:x}) > old_temp_size (0x{old_temp_size:x})"
        )
    fi_sec = new_sections[rpl.fileinfo_idx]
    fi_buf = bytearray(fi_sec.raw_bytes)
    struct.pack_into(">I", fi_buf, RPL_FILEINFO_TEMPSIZE_OFF, new_temp_size)
    fi_sec.raw_bytes = bytes(fi_buf)
    fi_sec.sh_size = len(fi_sec.raw_bytes)
    new_crcs[rpl.fileinfo_idx] = zlib.crc32(fi_sec.raw_bytes) & 0xFFFFFFFF

    # Rebuild SHT_RPL_CRCS (its own CRC slot MUST remain 0)
    new_crcs[rpl.crc_idx] = 0
    crc_sec = new_sections[rpl.crc_idx]
    crc_sec.raw_bytes = struct.pack(f">{rpl.e_shnum}I", *new_crcs)
    crc_sec.sh_size = len(crc_sec.raw_bytes)

    # Re-layout all section file offsets using elf2rpl's exact 6-pass order
    new_offs, total_size = compute_elf2rpl_offsets(
        new_sections, rpl.e_shoff, rpl.e_shentsize
    )
    for sec, off in zip(new_sections, new_offs):
        sec.sh_offset = off
        if sec.sh_type not in (SHT_NULL, SHT_NOBITS):
            sec.sh_size = len(sec.raw_bytes)

    # Assemble output binary
    out = bytearray(total_size)
    out[0:52] = rpl.ehdr_bytes
    for i, sec in enumerate(new_sections):
        sh_pos = rpl.e_shoff + i * rpl.e_shentsize
        out[sh_pos : sh_pos + rpl.e_shentsize] = sec.pack_shdr()
    for sec in new_sections:
        if sec.sh_type not in (SHT_NULL, SHT_NOBITS) and sec.raw_bytes:
            out[sec.sh_offset : sec.sh_offset + len(sec.raw_bytes)] = sec.raw_bytes

    stats = StripStats(
        in_path=Path(label),
        out_path=Path(label),
        old_file_bytes=len(data),
        new_file_bytes=len(out),
        old_temp_size=old_temp_size,
        new_temp_size=new_temp_size,
        total_relocs_before=total_relocs_before,
        stripped_none_relocs=total_stripped_none,
        kept_relocs_after=total_kept_after,
        old_rela_disk_bytes=old_rela_disk_bytes,
        new_rela_disk_bytes=new_rela_disk_bytes,
        old_rela_uncomp_bytes=old_rela_uncomp_bytes,
        new_rela_uncomp_bytes=new_rela_uncomp_bytes,
        rela_sections=rela_stats,
    )
    return bytes(out), stats


def verify_stripped_rpl(
    orig_bytes: bytes,
    new_bytes: bytes,
    out_path: Optional[Path] = None,
    readrpl_bin: Optional[str] = None,
    run_readrpl: bool = True,
    devkitpro: Optional[str] = None,
) -> Dict[str, int]:
    """Independently verify stripped RPL against original bytes + readrpl -a."""
    orig = parse_rpl(orig_bytes, label="<orig>")
    new = parse_rpl(new_bytes, label=str(out_path or "<stripped>"))

    # 1. Exact elf2rpl invariants on output (CRCs, tempSize, 6-pass offsets, file end)
    validate_rpl_invariants(new, label=str(out_path or "<stripped>"))

    # 2. ELF header & section header structural equality
    if orig.ehdr_bytes != new.ehdr_bytes:
        raise AssertionError("ELF32 header bytes changed")
    if len(orig.sections) != len(new.sections):
        raise AssertionError("Section count changed")

    # 3. Section-by-section verification
    orig_crcs = orig.stored_crcs()
    new_crcs = new.stored_crcs()
    non_rela_verified = 0
    rela_verified = 0
    total_non_none = 0
    remaining_none = 0

    for osec, nsec in zip(orig.sections, new.sections):
        for field_name in (
            "sh_name",
            "sh_type",
            "sh_addr",
            "sh_link",
            "sh_info",
            "sh_addralign",
            "sh_entsize",
        ):
            if getattr(osec, field_name) != getattr(nsec, field_name):
                raise AssertionError(
                    f"Section [{osec.index}] {osec.name!r}: {field_name} changed "
                    f"({getattr(osec, field_name)} -> {getattr(nsec, field_name)})"
                )

        if osec.sh_type == SHT_RPL_CRCS:
            continue
        if osec.sh_type == SHT_RPL_FILEINFO:
            ofi = osec.raw_bytes
            nfi = nsec.raw_bytes
            if len(ofi) != len(nfi):
                raise AssertionError("SHT_RPL_FILEINFO length changed")
            if ofi[:RPL_FILEINFO_TEMPSIZE_OFF] != nfi[:RPL_FILEINFO_TEMPSIZE_OFF]:
                raise AssertionError("SHT_RPL_FILEINFO bytes before tempSize changed")
            if ofi[RPL_FILEINFO_TEMPSIZE_OFF + 4 :] != nfi[RPL_FILEINFO_TEMPSIZE_OFF + 4 :]:
                raise AssertionError("SHT_RPL_FILEINFO bytes after tempSize changed")
            continue

        if osec.sh_type != SHT_RELA:
            if osec.sh_flags != nsec.sh_flags or osec.sh_size != nsec.sh_size:
                raise AssertionError(
                    f"Non-RELA section [{osec.index}] {osec.name!r} flags/size changed"
                )
            if osec.raw_bytes != nsec.raw_bytes:
                raise AssertionError(
                    f"Non-RELA section [{osec.index}] {osec.name!r} on-disk bytes differ"
                )
            if osec.decompressed_bytes() != nsec.decompressed_bytes():
                raise AssertionError(
                    f"Non-RELA section [{osec.index}] {osec.name!r} decompressed bytes differ"
                )
            if orig_crcs[osec.index] != new_crcs[osec.index]:
                raise AssertionError(
                    f"Non-RELA section [{osec.index}] {osec.name!r} CRC changed"
                )
            non_rela_verified += 1
            continue

        # SHT_RELA: exact equality of every non-R_PPC_NONE entry in exact order
        o_entries = parse_rela_entries(osec.decompressed_bytes(), label=f"orig:{osec.name}")
        n_entries = parse_rela_entries(nsec.decompressed_bytes(), label=f"new:{nsec.name}")
        o_non_none = [e for e in o_entries if (e[1] & 0xFF) != R_PPC_NONE]
        n_non_none = [e for e in n_entries if (e[1] & 0xFF) != R_PPC_NONE]
        n_none_left = len(n_entries) - len(n_non_none)

        if o_non_none != n_non_none:
            raise AssertionError(
                f"SHT_RELA [{osec.index}] {osec.name!r}: non-R_PPC_NONE relocations differ "
                f"(orig={len(o_non_none)} vs new={len(n_non_none)})"
            )
        if len(o_non_none) > 0 and n_none_left != 0:
            raise AssertionError(
                f"SHT_RELA [{osec.index}] {osec.name!r}: {n_none_left} R_PPC_NONE entries still present"
            )
        if len(o_non_none) == 0 and len(o_entries) > 0 and n_entries != [(0, 0, 0)]:
            raise AssertionError(
                f"SHT_RELA [{osec.index}] {osec.name!r}: expected single sentinel (0,0,0), got {n_entries}"
            )
        if len(nsec.raw_bytes) == 0 or nsec.sh_offset == 0:
            raise AssertionError(
                f"SHT_RELA [{osec.index}] {osec.name!r}: empty payload or zero sh_offset"
            )
        total_non_none += len(n_non_none)
        remaining_none += n_none_left
        rela_verified += 1

    # 4. External readrpl -a verification
    if run_readrpl:
        rr = find_readrpl(readrpl_bin, devkitpro=devkitpro)
        run_env = None
        if devkitpro:
            run_env = os.environ.copy()
            run_env["DEVKITPRO"] = devkitpro
        if out_path is not None:
            target = str(out_path)
            tmp_ctx = None
        else:
            tmp_ctx = tempfile.NamedTemporaryFile(suffix=".rpl", delete=False)
            tmp_ctx.write(new_bytes)
            tmp_ctx.close()
            target = tmp_ctx.name
        try:
            proc = subprocess.run(
                [rr, "-a", target],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                env=run_env,
                creationflags=_SUBPROCESS_FLAGS,
            )
            if proc.returncode != 0:
                raise AssertionError(
                    f"readrpl -a {target} exited {proc.returncode}: {proc.stderr.strip()}"
                )
            if proc.stderr.strip():
                raise AssertionError(
                    f"readrpl -a {target} emitted stderr: {proc.stderr.strip()[:500]}"
                )
            low_out = proc.stdout.lower()
            for marker in READRPL_ERROR_MARKERS:
                if marker in low_out:
                    idx = low_out.index(marker)
                    snippet = proc.stdout[max(0, idx - 40) : idx + 160].replace("\n", " ")
                    raise AssertionError(f"readrpl -a {target} reported error: {snippet}")
            for required in ("ElfHeader", "Sections:", "SHT_RPL_CRCS", "SHT_RPL_FILEINFO"):
                if required not in proc.stdout:
                    raise AssertionError(
                        f"readrpl -a {target} missing expected section '{required}'"
                    )
        finally:
            if tmp_ctx is not None:
                try:
                    _retry_win_io(os.unlink, tmp_ctx.name)
                except OSError:
                    pass

    return {
        "non_rela_sections": non_rela_verified,
        "rela_sections": rela_verified,
        "kept_non_none_relocs": total_non_none,
        "remaining_none_relocs": remaining_none,
    }


def strip_rpl_file(
    in_path: Path,
    out_path: Optional[Path] = None,
    verify: bool = True,
    readrpl_bin: Optional[str] = None,
    allow_nonzero_none: bool = False,
    devkitpro: Optional[str] = None,
) -> StripStats:
    """Strip R_PPC_NONE relocations from `in_path` and write to `out_path` (or in-place)."""
    in_path = Path(in_path)
    dst_path = Path(out_path) if out_path is not None else in_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    orig_bytes = in_path.read_bytes()
    new_bytes, stats = strip_rpl_bytes(
        orig_bytes,
        label=str(in_path),
        allow_nonzero_none=allow_nonzero_none,
    )
    stats.in_path = in_path
    stats.out_path = dst_path

    # Atomic write: write to temp file in destination dir, verify before replacing!
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_path.name}.", suffix=".tmp", dir=str(dst_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(new_bytes)
        os.chmod(tmp_path, (in_path.stat().st_mode & 0o777) or 0o644)
        if verify:
            verify_stripped_rpl(
                orig_bytes,
                new_bytes,
                out_path=tmp_path,
                readrpl_bin=readrpl_bin,
                run_readrpl=True,
                devkitpro=devkitpro,
            )
            stats.verified = True
        _retry_win_io(os.replace, tmp_path, dst_path)
    except Exception:
        try:
            if tmp_path.exists():
                _retry_win_io(tmp_path.unlink)
        except OSError:
            pass
        raise

    return stats


def format_stats_line(st: StripStats) -> str:
    disk_delta = st.old_file_bytes - st.new_file_bytes
    temp_delta = st.old_temp_size - st.new_temp_size
    pct_none = (100.0 * st.stripped_none_relocs / st.total_relocs_before) if st.total_relocs_before else 0.0
    vtag = " [VERIFIED]" if st.verified else ""
    return (
        f"{st.in_path.name:18s} | "
        f"disk: {st.old_file_bytes:9,d} -> {st.new_file_bytes:9,d} B (-{disk_delta/1048576.0:5.2f} MiB) | "
        f"tempSize: 0x{st.old_temp_size:07x} -> 0x{st.new_temp_size:07x} (-{temp_delta/1048576.0:5.2f} MiB) | "
        f"NONE stripped: {st.stripped_none_relocs:7,d}/{st.total_relocs_before:7,d} ({pct_none:5.2f}%) "
        f"kept={st.kept_relocs_after:6,d}{vtag}"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Strip R_PPC_NONE relocations from Cafe OS .rpl/.rpx files safely."
    )
    ap.add_argument("paths", nargs="*", help="Single mode: <in.rpl> <out.rpl>; or files for --in-place / --check")
    ap.add_argument("--in-dir", type=Path, help="Batch input directory containing *.rpl")
    ap.add_argument("--out-dir", type=Path, help="Batch output directory (must differ from --in-dir unless --in-place)")
    ap.add_argument("--glob", default="*.rpl", help="Glob pattern for --in-dir (default: *.rpl)")
    ap.add_argument("--in-place", action="store_true", help="Atomically replace input file(s) after stripping/verification")
    ap.add_argument("--check", action="store_true", help="Validate CRC32, tempSize, and elf2rpl layout without modifying files")
    ap.add_argument("--verify", action="store_true", help="Run full self-check + readrpl -a verification")
    ap.add_argument("--readrpl", default=None, help="Explicit path to readrpl binary")
    ap.add_argument("--devkitpro", default=None, help="Path to devkitPro installation (default: $DEVKITPRO or /opt/devkitpro)")
    ap.add_argument("--allow-nonzero-none", action="store_true", help="Allow stripping R_PPC_NONE entries with non-zero sym/addend")
    args = ap.parse_args(argv)

    if args.check:
        targets: List[Path] = [Path(p) for p in args.paths]
        if args.in_dir:
            targets.extend(sorted(args.in_dir.glob(args.glob)))
        if not targets:
            ap.error("--check requires input file(s) or --in-dir")
        for p in targets:
            rpl = parse_rpl(p.read_bytes(), label=str(p))
            validate_rpl_invariants(rpl, label=str(p))
            print(
                f"[OK] {p.name:18s} shnum={rpl.e_shnum:2d} size={rpl.file_size:9,d} B "
                f"tempSize=0x{rpl.fileinfo_temp_size():07x} CRC32={rpl.e_shnum}/{rpl.e_shnum} layout=EXACT"
            )
        return 0

    pairs: List[Tuple[Path, Path]] = []
    if args.in_dir:
        in_files = sorted(args.in_dir.glob(args.glob))
        if not in_files:
            sys.exit(f"No files matching {args.glob!r} in {args.in_dir}")
        if args.in_place:
            pairs = [(p, p) for p in in_files]
        else:
            if not args.out_dir:
                ap.error("--in-dir requires --out-dir (or --in-place)")
            if args.in_dir.resolve() == args.out_dir.resolve():
                ap.error("--out-dir matches --in-dir; pass --in-place explicitly if intended")
            pairs = [(p, args.out_dir / p.name) for p in in_files]
    elif args.in_place:
        if not args.paths:
            ap.error("--in-place requires at least one file path (or --in-dir)")
        pairs = [(Path(p), Path(p)) for p in args.paths]
    else:
        if len(args.paths) != 2:
            ap.error("Provide <input.rpl> <output.rpl>, or use --in-dir/--out-dir, --in-place, or --check")
        pairs = [(Path(args.paths[0]), Path(args.paths[1]))]

    all_stats: List[StripStats] = []
    for in_p, out_p in pairs:
        st = strip_rpl_file(
            in_p,
            out_p,
            verify=args.verify,
            readrpl_bin=args.readrpl,
            allow_nonzero_none=args.allow_nonzero_none,
            devkitpro=args.devkitpro,
        )
        all_stats.append(st)
        print(format_stats_line(st))

    if len(all_stats) > 1:
        tot_old_disk = sum(s.old_file_bytes for s in all_stats)
        tot_new_disk = sum(s.new_file_bytes for s in all_stats)
        tot_old_temp = sum(s.old_temp_size for s in all_stats)
        tot_new_temp = sum(s.new_temp_size for s in all_stats)
        tot_relocs = sum(s.total_relocs_before for s in all_stats)
        tot_none = sum(s.stripped_none_relocs for s in all_stats)
        tot_kept = sum(s.kept_relocs_after for s in all_stats)
        tot_old_rela_u = sum(s.old_rela_uncomp_bytes for s in all_stats)
        tot_new_rela_u = sum(s.new_rela_uncomp_bytes for s in all_stats)
        print("-" * 125)
        print(
            f"TOTAL ({len(all_stats):2d} files)  | "
            f"disk: {tot_old_disk:10,d} -> {tot_new_disk:10,d} B (-{(tot_old_disk-tot_new_disk)/1048576.0:5.2f} MiB) | "
            f"tempSize: {tot_old_temp:10,d} -> {tot_new_temp:10,d} B (-{(tot_old_temp-tot_new_temp)/1048576.0:5.2f} MiB) | "
            f"NONE: {tot_none:,d}/{tot_relocs:,d} ({100.0*tot_none/max(1,tot_relocs):.2f}%) kept={tot_kept:,d} | "
            f"zlib inflate saved: -{(tot_old_rela_u-tot_new_rela_u)/1048576.0:.2f} MiB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
