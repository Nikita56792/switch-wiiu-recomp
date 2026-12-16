#!/usr/bin/env python3
"""Tier-0 RomFS Completeness & Resource Skip-Safety Verifier for acnh-wiiu.

Validates:
  1. WRFX v2 structural integrity (romfs_index.bin + romfs_*.pak bounds & < 2047 MiB limit).
  2. Every rule predicate in specs/resource_skip_policy.toml against all ~66,793 RomFS paths,
     enforcing min_files, must_not_match, and must_exist_in_romfs invariants.
  3. Every provider.hooks VA in specs/resource_skip_policy.toml is actively registered via
     hle_override(...) in runtime/core/loader.c (plus key runtime buffer constants).
  4. Full WLZ4 decompression + SARC/SFAT + inner `pbc\\0` validation of all 136
     Model/FldOut*_pbc.Nin_NX_NVN.zs assets directly from romfs_*.pak (<= 55,296 B).
  5. All 14 languages' Message/*_<region>.sarc.zs uncompressed totals vs MsgHeapTextRes(L)
     (`13696 KiB + lang_extra`) with a clean headroom table.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import fnmatch
import re
import struct
import sys
import time
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROMFS_DATA_START = 0x200
ROM_ENC_RAW = 0
ROM_ENC_WLZ4 = 3
ROM_ENC_WLZ4_ZS = 4
ROM_ENC_WLZ4_SZS = 5


# ---------------------------------------------------------------------------
# LZ4 block decompression (lz4.block -> ctypes liblz4 -> pure-Python fallback)
# ---------------------------------------------------------------------------

def _pure_python_lz4_block_decompress(src: bytes, uncompressed_size: int) -> bytes:
    """Pure-Python LZ4 raw block decompressor (fallback if neither lz4.block nor liblz4 exists)."""
    out = bytearray(uncompressed_size)
    ip = 0
    op = 0
    src_len = len(src)

    while ip < src_len:
        token = src[ip]
        ip += 1

        lit_len = token >> 4
        if lit_len == 15:
            while True:
                if ip >= src_len:
                    raise ValueError("LZ4 truncated literal length")
                s = src[ip]
                ip += 1
                lit_len += s
                if s != 255:
                    break

        if ip + lit_len > src_len or op + lit_len > uncompressed_size:
            raise ValueError("LZ4 literal overflow")
        out[op : op + lit_len] = src[ip : ip + lit_len]
        ip += lit_len
        op += lit_len

        if ip >= src_len:
            break

        if ip + 2 > src_len:
            raise ValueError("LZ4 truncated match offset")
        offset = src[ip] | (src[ip + 1] << 8)
        ip += 2
        if offset == 0 or offset > op:
            raise ValueError(f"LZ4 invalid match offset {offset} at op={op}")

        match_len = (token & 0x0F) + 4
        if (token & 0x0F) == 15:
            while True:
                if ip >= src_len:
                    raise ValueError("LZ4 truncated match length")
                s = src[ip]
                ip += 1
                match_len += s
                if s != 255:
                    break

        if op + match_len > uncompressed_size:
            raise ValueError("LZ4 match overflow")

        match_pos = op - offset
        if offset >= match_len:
            out[op : op + match_len] = out[match_pos : match_pos + match_len]
            op += match_len
        else:
            for _ in range(match_len):
                out[op] = out[match_pos]
                op += 1
                match_pos += 1

    if op != uncompressed_size:
        raise ValueError(f"LZ4 decoded {op} bytes, expected {uncompressed_size}")
    return bytes(out)


def _init_lz4_decompressor() -> tuple[str, Callable[[bytes, int], bytes]]:
    try:
        import lz4.block as _lz4_block  # type: ignore

        def _dec_pkg(src: bytes, uncomp_sz: int) -> bytes:
            out = _lz4_block.decompress(src, uncompressed_size=uncomp_sz)
            if len(out) != uncomp_sz:
                raise ValueError(f"lz4.block size mismatch: {len(out)} != {uncomp_sz}")
            return out

        return "lz4.block", _dec_pkg
    except Exception:
        pass

    candidates = [
        ctypes.util.find_library("lz4"),
        "/opt/homebrew/lib/liblz4.dylib",
        "/usr/local/lib/liblz4.dylib",
        "liblz4.dylib",
        "liblz4.so.1",
        "liblz4.so",
    ]
    for cand in candidates:
        if not cand:
            continue
        try:
            lib = ctypes.CDLL(cand)
            fn = lib.LZ4_decompress_safe
            fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
            fn.restype = ctypes.c_int

            def _dec_ctypes(src: bytes, uncomp_sz: int, _fn=fn) -> bytes:
                dst = ctypes.create_string_buffer(uncomp_sz)
                rc = _fn(src, dst, len(src), uncomp_sz)
                if rc != uncomp_sz:
                    raise ValueError(f"LZ4_decompress_safe rc={rc} != {uncomp_sz}")
                return dst.raw

            return f"ctypes({cand})", _dec_ctypes
        except Exception:
            continue

    return "pure-python", _pure_python_lz4_block_decompress


# ---------------------------------------------------------------------------
# WRFX v2 parser & RomFS data structures
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class RomEntry:
    path: str
    virt_size: int
    start: int
    pak_off: int
    disk_size: int
    pak_id: int
    enc: int


@dataclass(slots=True)
class WrfxIndex:
    version: int
    nfiles: int
    ndirs: int
    npaks: int
    tables_off: int
    tables_size: int
    total_size: int
    pak_sizes: list[int]
    entries: list[RomEntry]
    by_path: dict[str, RomEntry]


def uncomp_from_zstd_raw_framed(vsz: int) -> int:
    """Invert zstd_raw_framed_size(n) from build_romfs_index.py / fs_wiiu.c."""
    if vsz <= 12:
        return 0
    rem = vsz - 9
    full_blocks, tail = divmod(rem, 131072 + 3)
    if tail == 0:
        return full_blocks * 131072
    if tail < 3:
        raise ValueError(f"Invalid zstd raw framed size: {vsz}")
    return full_blocks * 131072 + (tail - 3)


def parse_and_validate_wrfx_v2(
    content_dir: Path,
    romfs_cfg: dict,
    errors: list[str],
) -> WrfxIndex | None:
    idx_path = content_dir / "romfs_index.bin"
    if not idx_path.is_file():
        errors.append(f"Missing RomFS index: {idx_path}")
        return None

    data = idx_path.read_bytes()
    if len(data) < 48 + ROMFS_DATA_START:
        errors.append(f"romfs_index.bin truncated: {len(data)} bytes")
        return None

    magic, ver, nfiles, tables_off, tables_size, total_size, npaks, pad = struct.unpack_from(
        ">4sIIQQQIQ", data, 0
    )
    expected_ver = int(romfs_cfg.get("wrfx_version", 2))
    max_paks = int(romfs_cfg.get("max_paks", 16))
    max_pak_bytes = int(romfs_cfg.get("max_pak_bytes", 2047 * 1024 * 1024))
    min_total_files = int(romfs_cfg.get("min_total_files", 66000))

    if magic != b"WRFX":
        errors.append(f"WRFX bad magic: {magic!r} (expected b'WRFX')")
        return None
    if ver != expected_ver:
        errors.append(f"WRFX bad version: {ver} (expected {expected_ver})")
        return None
    if npaks < 1 or npaks > max_paks:
        errors.append(f"WRFX invalid npaks={npaks} (expected 1..{max_paks})")
        return None
    if nfiles < min_total_files:
        errors.append(f"WRFX nfiles={nfiles} < min_total_files={min_total_files}")
    if tables_size == 0:
        errors.append("WRFX tables_size == 0")
        return None

    expected_idx_size = 48 + ROMFS_DATA_START + tables_size + nfiles * 24
    if len(data) != expected_idx_size:
        errors.append(
            f"romfs_index.bin size mismatch: actual={len(data)}, expected={expected_idx_size}"
        )
        return None

    # Validate RomFS header (0x200 bytes)
    rom_hdr = data[48 : 48 + ROMFS_DATA_START]
    (
        hdr_sz,
        dhash_off,
        dhash_sz,
        dmeta_off,
        dmeta_sz,
        fhash_off,
        fhash_sz,
        fmeta_off,
        fmeta_sz,
        data_start,
    ) = struct.unpack_from("<10Q", rom_hdr, 0)

    if hdr_sz != 0x50:
        errors.append(f"RomFS header size 0x{hdr_sz:x} != 0x50")
    if data_start != ROMFS_DATA_START:
        errors.append(f"RomFS data_start 0x{data_start:x} != 0x{ROMFS_DATA_START:x}")
    if dhash_off != tables_off:
        errors.append(f"RomFS dhash_off ({dhash_off}) != WRFX tables_off ({tables_off})")
    if fmeta_off + fmeta_sz != total_size:
        errors.append(
            f"RomFS fmeta_off+fmeta_sz ({fmeta_off + fmeta_sz}) != total_size ({total_size})"
        )
    if tables_off + tables_size != total_size:
        errors.append(
            f"WRFX tables_off+tables_size ({tables_off + tables_size}) != total_size ({total_size})"
        )

    # Validate all romfs_<p>.pak files exist and stay strictly below 2047 MiB
    pak_sizes: list[int] = []
    for p in range(npaks):
        pak_path = content_dir / f"romfs_{p}.pak"
        if not pak_path.is_file():
            errors.append(f"Missing WRFX v2 container: {pak_path}")
            pak_sizes.append(0)
            continue
        psz = pak_path.stat().st_size
        pak_sizes.append(psz)
        if psz <= 0:
            errors.append(f"{pak_path.name} is empty")
        if psz >= max_pak_bytes:
            errors.append(
                f"{pak_path.name} size {psz} >= limit {max_pak_bytes} (2047 MiB 32-bit fseek limit)"
            )

    # Parse 24-byte WRFX v2 records and check bounds
    recs_off = 48 + ROMFS_DATA_START + tables_size
    recs_list: list[tuple[int, int, int, int, int, int]] = []
    rec_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    prev_end = ROMFS_DATA_START
    bad_pak_bounds = 0
    bad_order = 0

    for i in range(nfiles):
        start, vsz, pak_off, dsz, pid, enc, _rsv = struct.unpack_from(
            ">QIIIBBH", data, recs_off + i * 24
        )
        if pid >= npaks:
            bad_pak_bounds += 1
            if bad_pak_bounds <= 5:
                errors.append(f"Record #{i}: pak_id={pid} >= npaks={npaks}")
        elif pak_off + dsz > pak_sizes[pid]:
            bad_pak_bounds += 1
            if bad_pak_bounds <= 5:
                errors.append(
                    f"Record #{i}: pak_off({pak_off}) + disk_size({dsz}) > "
                    f"romfs_{pid}.pak size ({pak_sizes[pid]})"
                )
        if start < prev_end or start + vsz > tables_off:
            bad_order += 1
            if bad_order <= 5:
                errors.append(
                    f"Record #{i}: virtual range [{start}, {start + vsz}) invalid "
                    f"(prev_end={prev_end}, tables_off={tables_off})"
                )
        prev_end = start + vsz
        recs_list.append((start, vsz, pak_off, dsz, pid, enc))
        rec_buckets[(start, vsz)].append(i)

    if bad_pak_bounds > 5:
        errors.append(f"... plus {bad_pak_bounds - 5} more pak bounds errors")
    if bad_order > 5:
        errors.append(f"... plus {bad_order - 5} more virtual layout errors")

    # Parse RomFS DirMeta and FileMeta tables
    tables_view = memoryview(data)[48 + ROMFS_DATA_START : recs_off]
    dmeta_rel = dmeta_off - tables_off
    fmeta_rel = fmeta_off - tables_off

    dir_info: dict[int, tuple[int, str]] = {}
    off = 0
    while off < dmeta_sz:
        parent, _sib, _cdir, _cfile, _nhash, nlen = struct.unpack_from(
            "<6I", tables_view, dmeta_rel + off
        )
        name = bytes(tables_view[dmeta_rel + off + 0x18 : dmeta_rel + off + 0x18 + nlen]).decode(
            "utf-8"
        )
        dir_info[off] = (parent, name)
        off += 0x18 + ((nlen + 3) & ~3)

    dir_paths: dict[int, str] = {}
    for doff in dir_info:
        parts: list[str] = []
        cur = doff
        guard = 0
        while cur != 0:
            p, nm = dir_info[cur]
            parts.append(nm)
            cur = p
            guard += 1
            if guard > 64:
                errors.append(f"Cycle detected in RomFS DirMeta at off={doff}")
                break
        parts.reverse()
        dir_paths[doff] = "/".join(parts)

    entries: list[RomEntry] = []
    by_path: dict[str, RomEntry] = {}
    missing_recs = 0
    f_idx = 0
    off = 0
    while off < fmeta_sz:
        parent, _sib, f_data_off, f_size, _nhash, nlen = struct.unpack_from(
            "<IIQQII", tables_view, fmeta_rel + off
        )
        name = bytes(tables_view[fmeta_rel + off + 0x20 : fmeta_rel + off + 0x20 + nlen]).decode(
            "utf-8"
        )
        dp = dir_paths[parent]
        rel = f"{dp}/{name}" if dp else name
        vstart = data_start + f_data_off
        rec: tuple[int, int, int, int, int, int] | None = None
        if f_idx < nfiles and recs_list[f_idx][0] == vstart and recs_list[f_idx][1] == f_size:
            rec = recs_list[f_idx]
        else:
            bucket = rec_buckets.get((vstart, f_size))
            if bucket:
                rec = recs_list[bucket.pop(0)]
        f_idx += 1
        if rec is None:
            missing_recs += 1
            if missing_recs <= 5:
                errors.append(
                    f"FileMeta '{rel}' (start={vstart}, size={f_size}) not found in WRFX records"
                )
        else:
            start, vsz, pak_off, dsz, pid, enc = rec
            ent = RomEntry(
                path=rel,
                virt_size=f_size,
                start=start,
                pak_off=pak_off,
                disk_size=dsz,
                pak_id=pid,
                enc=enc,
            )
            entries.append(ent)
            by_path[rel] = ent
        off += 0x20 + ((nlen + 3) & ~3)

    if len(entries) != nfiles:
        errors.append(f"Parsed FileMeta count ({len(entries)}) != WRFX nfiles ({nfiles})")

    return WrfxIndex(
        version=ver,
        nfiles=nfiles,
        ndirs=len(dir_info),
        npaks=npaks,
        tables_off=tables_off,
        tables_size=tables_size,
        total_size=total_size,
        pak_sizes=pak_sizes,
        entries=entries,
        by_path=by_path,
    )


# ---------------------------------------------------------------------------
# Policy rule predicate evaluation
# ---------------------------------------------------------------------------

def match_rule(path: str, virt_size: int | None, match_cfg: dict) -> bool:
    prefix = match_cfg.get("prefix")
    if prefix and not path.startswith(prefix):
        return False

    suffixes = match_cfg.get("suffixes")
    if suffixes and not any(path.endswith(s) for s in suffixes):
        return False

    for sub in match_cfg.get("substrings", []):
        if sub not in path:
            return False

    for ex_sub in match_cfg.get("exclude_substrings", []):
        if ex_sub in path:
            return False

    ex_paths = match_cfg.get("exclude_paths")
    if ex_paths and path in ex_paths:
        return False

    min_vbytes = match_cfg.get("min_virtual_bytes")
    if min_vbytes is not None and virt_size is not None and virt_size < int(min_vbytes):
        return False

    return True


def is_glob(pattern: str) -> bool:
    return any(ch in pattern for ch in ("*", "?", "["))


def decode_magic(spec_str: str) -> bytes:
    """Decode magic string such as 'pbc\\0' or 'pbc\x00' into exact bytes."""
    s = spec_str.replace("\\0", "\x00")
    return s.encode("latin1")


# ---------------------------------------------------------------------------
# Provider hook verification against runtime/core/loader.c
# ---------------------------------------------------------------------------

def parse_loader_hle_overrides(loader_path: Path) -> dict[int, tuple[str, str]]:
    """Return {va_int: (handler_fn, description)} for all active hle_override() calls."""
    text = loader_path.read_text(encoding="utf-8")
    overrides: dict[int, tuple[str, str]] = {}
    pat = re.compile(
        r'hle_override\s*\(\s*(0x[0-9a-fA-F]+)(?:ull|ULL|ul|UL|u|U)?\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*"([^"]*)"\s*\)'
    )
    for raw_line in text.splitlines():
        line = raw_line.split("//", 1)[0]
        m = pat.search(line)
        if m:
            va = int(m.group(1), 16)
            overrides[va] = (m.group(2), m.group(3))
    return overrides


def verify_loader_constants(loader_path: Path, rules: dict, errors: list[str]) -> list[str]:
    notes: list[str] = []
    text = loader_path.read_text(encoding="utf-8")

    # Verify PBC_CACHE_SLOT_BYTES == fldout_pbc_on_demand.max_uncomp_bytes
    pbc_rule = rules.get("fldout_pbc_on_demand")
    if pbc_rule and "max_uncomp_bytes" in pbc_rule:
        want = int(pbc_rule["max_uncomp_bytes"])
        m = re.search(r"#define\s+PBC_CACHE_SLOT_BYTES\s+\(\s*(\d+)u?\s*\*\s*(\d+)u?\s*\)", text)
        if not m:
            errors.append("Could not locate PBC_CACHE_SLOT_BYTES define in loader.c")
        else:
            got = int(m.group(1)) * int(m.group(2))
            if got != want:
                errors.append(
                    f"loader.c PBC_CACHE_SLOT_BYTES={got} != policy max_uncomp_bytes={want}"
                )
            else:
                notes.append(f"PBC_CACHE_SLOT_BYTES={got} B")

    # Verify DOUBUTSUGO_SCRATCH_SZ == bars_ima_virtual_compression.scratch_bytes
    bars_rule = rules.get("bars_ima_virtual_compression")
    if bars_rule and "scratch_bytes" in bars_rule:
        want = int(bars_rule["scratch_bytes"])
        m = re.search(r"DOUBUTSUGO_SCRATCH_SZ\s*=\s*(0x[0-9a-fA-F]+|\d+)u?", text)
        if not m:
            errors.append("Could not locate DOUBUTSUGO_SCRATCH_SZ in loader.c")
        else:
            got = int(m.group(1), 0)
            if got != want:
                errors.append(
                    f"loader.c DOUBUTSUGO_SCRATCH_SZ={got} != policy scratch_bytes={want}"
                )
            else:
                notes.append(f"DOUBUTSUGO_SCRATCH_SZ={got} B")

    return notes


# ---------------------------------------------------------------------------
# Full FldOut*_pbc WLZ4 + SARC + pbc\0 verification
# ---------------------------------------------------------------------------

def verify_fldout_pbc_assets(
    content_dir: Path,
    pbc_entries: list[RomEntry],
    pbc_rule: dict,
    lz4_decompress: Callable[[bytes, int], bytes],
    errors: list[str],
) -> dict:
    max_uncomp_limit = int(pbc_rule["max_uncomp_bytes"])
    container_magic = str(pbc_rule.get("container", "SARC")).encode("ascii")
    inner_magic = decode_magic(str(pbc_rule.get("inner_magic", "pbc\\0")))

    # Group by pak_id so we only open each needed .pak once
    by_pak: dict[int, list[RomEntry]] = defaultdict(list)
    for ent in pbc_entries:
        by_pak[ent.pak_id].append(ent)

    verified = 0
    non_sea_ok = 0
    sea_ok = 0
    min_uncomp = 1 << 30
    max_uncomp = 0
    min_pbc = 1 << 30
    max_pbc = 0

    for pid, ents in sorted(by_pak.items()):
        ents.sort(key=lambda e: e.pak_off)
        pak_path = content_dir / f"romfs_{pid}.pak"
        with open(pak_path, "rb") as fp:
            for ent in ents:
                fp.seek(ent.pak_off)
                raw = fp.read(ent.disk_size)
                if len(raw) != ent.disk_size:
                    errors.append(f"{ent.path}: short read ({len(raw)} != {ent.disk_size})")
                    continue
                if len(raw) < 8 or raw[:4] != b"WLZ4":
                    errors.append(f"{ent.path}: missing WLZ4 magic (got {raw[:4]!r})")
                    continue
                uncomp_sz = struct.unpack_from(">I", raw, 4)[0]
                if uncomp_sz < 0x30 or uncomp_sz > max_uncomp_limit:
                    errors.append(
                        f"{ent.path}: uncomp_sz={uncomp_sz} out of range [48, {max_uncomp_limit}]"
                    )
                    continue
                try:
                    dec = lz4_decompress(raw[8:], uncomp_sz)
                except Exception as exc:
                    errors.append(f"{ent.path}: LZ4 decompress failed: {exc}")
                    continue

                if dec[:4] != container_magic:
                    errors.append(
                        f"{ent.path}: container magic {dec[:4]!r} != {container_magic!r}"
                    )
                    continue

                hdr_sz = struct.unpack_from("<H", dec, 4)[0]
                data_off = struct.unpack_from("<I", dec, 12)[0]
                if hdr_sz + 0x1C > uncomp_sz or dec[hdr_sz : hdr_sz + 4] != b"SFAT":
                    errors.append(f"{ent.path}: invalid SFAT header at offset 0x{hdr_sz:x}")
                    continue

                sfat_hdr, node_cnt = struct.unpack_from("<HH", dec, hdr_sz + 4)
                ent_off = hdr_sz + sfat_hdr
                if node_cnt < 1 or ent_off + 16 > uncomp_sz:
                    errors.append(
                        f"{ent.path}: invalid SFAT node_cnt={node_cnt}, ent_off={ent_off}"
                    )
                    continue

                s, e = struct.unpack_from("<II", dec, ent_off + 8)
                pbc_off = data_off + s
                pbc_sz = e - s if e >= s else 0
                if pbc_sz < 0x14 or pbc_off + pbc_sz > uncomp_sz:
                    errors.append(
                        f"{ent.path}: invalid inner PBC range off={pbc_off} sz={pbc_sz} uncomp={uncomp_sz}"
                    )
                    continue

                got_magic = dec[pbc_off : pbc_off + len(inner_magic)]
                if got_magic != inner_magic:
                    errors.append(
                        f"{ent.path}: inner magic {got_magic!r} != {inner_magic!r}"
                    )
                    continue

                verified += 1
                if ent.path.startswith("Model/FldOutSea"):
                    sea_ok += 1
                else:
                    non_sea_ok += 1
                if uncomp_sz < min_uncomp:
                    min_uncomp = uncomp_sz
                if uncomp_sz > max_uncomp:
                    max_uncomp = uncomp_sz
                if pbc_sz < min_pbc:
                    min_pbc = pbc_sz
                if pbc_sz > max_pbc:
                    max_pbc = pbc_sz

    return {
        "verified": verified,
        "non_sea": non_sea_ok,
        "sea": sea_ok,
        "min_uncomp": min_uncomp if verified else 0,
        "max_uncomp": max_uncomp,
        "min_pbc": min_pbc if verified else 0,
        "max_pbc": max_pbc,
        "limit": max_uncomp_limit,
    }


# ---------------------------------------------------------------------------
# 14-language Message/*_<region>.sarc.zs vs MsgHeapTextRes(L) verification
# ---------------------------------------------------------------------------

def verify_message_heaps(
    content_dir: Path,
    wrfx: WrfxIndex,
    msg_cfg: dict,
    errors: list[str],
) -> list[dict]:
    base_kib = int(msg_cfg.get("base_kib", 13696))
    extra_1536 = set(msg_cfg.get("extra_1536_kib_regions", ["EUde", "EUfr", "USfr"]))
    extra_768 = set(msg_cfg.get("extra_768_kib_regions", ["EUes", "EUit", "EUnl", "USes"]))
    expected_regions = list(msg_cfg.get("expected_regions", []))
    expected_per_region = int(msg_cfg.get("files_per_region", 11))

    msg_entries = [
        e for e in wrfx.entries if e.path.startswith("Message/") and e.path.endswith(".sarc.zs")
    ]

    # Cross-check WLZ4 header orig_size in .pak against inverted zstd_raw_framed_size from romfs_index.bin
    pak_fps = [open(content_dir / f"romfs_{p}.pak", "rb") for p in range(wrfx.npaks)]
    region_bytes: dict[str, int] = defaultdict(int)
    region_counts: dict[str, int] = defaultdict(int)
    try:
        for ent in msg_entries:
            stem = ent.path[len("Message/") : -len(".sarc.zs")]
            if "_" not in stem:
                errors.append(f"Unexpected Message filename without region suffix: {ent.path}")
                continue
            region = stem.rsplit("_", 1)[1]
            if ent.enc == ROM_ENC_WLZ4_ZS:
                orig_sz = uncomp_from_zstd_raw_framed(ent.virt_size)
                fp = pak_fps[ent.pak_id]
                fp.seek(ent.pak_off)
                hdr8 = fp.read(8)
                if len(hdr8) != 8 or hdr8[:4] != b"WLZ4":
                    errors.append(f"{ent.path}: expected WLZ4 header in pak_{ent.pak_id}")
                else:
                    wlz4_orig = struct.unpack_from(">I", hdr8, 4)[0]
                    if wlz4_orig != orig_sz:
                        errors.append(
                            f"{ent.path}: WLZ4 orig_sz ({wlz4_orig}) != index inverse ({orig_sz})"
                        )
            elif ent.enc == ROM_ENC_RAW:
                orig_sz = ent.virt_size
            else:
                errors.append(f"{ent.path}: unexpected encoding {ent.enc}")
                orig_sz = ent.virt_size

            region_bytes[region] += orig_sz
            region_counts[region] += 1
    finally:
        for fp in pak_fps:
            fp.close()

    found_regions = sorted(region_bytes.keys())
    if expected_regions:
        missing = sorted(set(expected_regions) - set(found_regions))
        extra = sorted(set(found_regions) - set(expected_regions))
        if missing:
            errors.append(f"Missing Message regions: {missing}")
        if extra:
            errors.append(f"Unexpected Message regions: {extra}")

    rows: list[dict] = []
    for reg in found_regions:
        cnt = region_counts[reg]
        if expected_per_region and cnt != expected_per_region:
            errors.append(
                f"Message region {reg}: found {cnt} files, expected {expected_per_region}"
            )
        extra_kib = 1536 if reg in extra_1536 else (768 if reg in extra_768 else 0)
        budget_kib = base_kib + extra_kib
        uncomp_bytes = region_bytes[reg]
        uncomp_kib = uncomp_bytes / 1024.0
        headroom_kib = budget_kib - uncomp_kib
        ok = headroom_kib > 0.0
        if not ok:
            errors.append(
                f"Message region {reg} overflows MsgHeapTextRes: "
                f"{uncomp_kib:.1f} KiB > {budget_kib} KiB"
            )
        rows.append(
            {
                "region": reg,
                "files": cnt,
                "uncomp_kib": uncomp_kib,
                "extra_kib": extra_kib,
                "budget_kib": budget_kib,
                "headroom_kib": headroom_kib,
                "ok": ok,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> int:
    t0 = time.perf_counter()

    script_dir = Path(__file__).resolve().parent
    acnh_root = script_dir.parent

    ap = argparse.ArgumentParser(
        description="Verify ACNH Wii U WRFX v2 RomFS completeness and resource skip-safety."
    )
    ap.add_argument(
        "--policy",
        type=Path,
        default=acnh_root / "specs" / "resource_skip_policy.toml",
        help="Path to resource_skip_policy.toml",
    )
    ap.add_argument(
        "--content-dir",
        type=Path,
        default=acnh_root / "build" / "title" / "content",
        help="Directory containing romfs_index.bin and romfs_*.pak",
    )
    ap.add_argument(
        "--loader",
        type=Path,
        default=acnh_root / "runtime" / "core" / "loader.c",
        help="Path to runtime/core/loader.c",
    )
    args = ap.parse_args()

    errors: list[str] = []

    if not args.policy.is_file():
        print(f"FAIL: policy file not found: {args.policy}", file=sys.stderr)
        return 1
    with open(args.policy, "rb") as f:
        policy = tomllib.load(f)

    lz4_backend, lz4_decompress = _init_lz4_decompressor()

    print("=== ACNH Wii U Tier-0 RomFS Completeness & Resource Skip-Safety Verifier ===")
    print(f"Policy     : {args.policy}")
    print(f"Content dir: {args.content_dir}")
    print(f"LZ4 backend: {lz4_backend}")
    print()

    # 1. WRFX v2 structural integrity
    romfs_cfg = policy.get("romfs", {})
    wrfx = parse_and_validate_wrfx_v2(args.content_dir, romfs_cfg, errors)
    if wrfx is None:
        for e in errors:
            print(f"  [ERROR] {e}", file=sys.stderr)
        return 1

    pak_summary = ", ".join(
        f"romfs_{i}.pak={sz / (1024 * 1024):.1f} MiB" for i, sz in enumerate(wrfx.pak_sizes)
    )
    print(
        f"[1/5] WRFX v{wrfx.version} Integrity: "
        f"{wrfx.nfiles:,} files, {wrfx.ndirs} dirs, {wrfx.npaks} paks "
        f"(virtual={wrfx.total_size / (1024 * 1024):.1f} MiB) [{pak_summary}]"
    )

    # 2. Rule predicate evaluation against all RomFS paths
    rules: dict[str, dict] = policy.get("rules", {})
    matched_by_rule: dict[str, list[RomEntry]] = {}
    print(f"\n[2/5] Resource Skip/Transform Rules ({len(rules)} rules across {wrfx.nfiles:,} paths):")
    print(f"  {'Rule':<30s} {'Kind':<18s} {'Matched':>7s} {'Min':>5s} {'MustNot':>7s}  Status")
    print(f"  {'-'*30} {'-'*18} {'-'*7} {'-'*5} {'-'*7}  ------")

    for rule_id, rule in rules.items():
        mcfg = rule.get("match", {})
        matched = [e for e in wrfx.entries if match_rule(e.path, e.virt_size, mcfg)]
        matched_by_rule[rule_id] = matched

        min_files = int(rule.get("min_files", 0))
        rule_ok = True
        if len(matched) < min_files:
            errors.append(
                f"Rule '{rule_id}': matched {len(matched)} files < min_files={min_files}"
            )
            rule_ok = False

        # Optional sub-bucket counts
        if "min_non_sea_files" in rule:
            non_sea = sum(1 for e in matched if not e.path.startswith("Model/FldOutSea"))
            if non_sea < int(rule["min_non_sea_files"]):
                errors.append(
                    f"Rule '{rule_id}': non-sea matched {non_sea} < {rule['min_non_sea_files']}"
                )
                rule_ok = False
        if "min_sea_files" in rule:
            sea = sum(1 for e in matched if e.path.startswith("Model/FldOutSea"))
            if sea < int(rule["min_sea_files"]):
                errors.append(
                    f"Rule '{rule_id}': sea matched {sea} < {rule['min_sea_files']}"
                )
                rule_ok = False
        if "min_doubutsugo_files" in rule:
            d_pref = str(rule.get("doubutsugo_prefix", "Sound/Resource/Doubutsugo_"))
            dcnt = sum(1 for e in matched if e.path.startswith(d_pref))
            if dcnt < int(rule["min_doubutsugo_files"]):
                errors.append(
                    f"Rule '{rule_id}': Doubutsugo_ matched {dcnt} < {rule['min_doubutsugo_files']}"
                )
                rule_ok = False

        # Verify must_not_match both as predicate unit-check and across all matched RomFS paths
        mnm_violations = 0
        for pat in rule.get("must_not_match", []):
            if is_glob(pat):
                for e in matched:
                    if fnmatch.fnmatchcase(e.path, pat):
                        mnm_violations += 1
                        errors.append(
                            f"Rule '{rule_id}': must_not_match glob '{pat}' matched '{e.path}'"
                        )
            else:
                # Direct predicate test (even for synthetic/uncompressed names)
                if match_rule(pat, None, mcfg):
                    mnm_violations += 1
                    errors.append(
                        f"Rule '{rule_id}': must_not_match path '{pat}' matched rule predicate"
                    )
                # Also verify it did not sneak into matched RomFS entries
                if any(e.path == pat for e in matched):
                    mnm_violations += 1
                    errors.append(
                        f"Rule '{rule_id}': must_not_match RomFS path '{pat}' in matched set"
                    )
        if mnm_violations:
            rule_ok = False

        # Verify critical companion/exception assets exist in RomFS
        for req_path in rule.get("must_exist_in_romfs", []):
            if req_path not in wrfx.by_path:
                errors.append(f"Rule '{rule_id}': required RomFS asset missing: '{req_path}'")
                rule_ok = False

        # Verify provider source file exists when specified
        prov = rule.get("provider", {})
        src_rel = prov.get("source")
        if src_rel:
            src_path = acnh_root / src_rel
            if not src_path.is_file():
                errors.append(f"Rule '{rule_id}': provider source missing: {src_path}")
                rule_ok = False

        status = "PASS" if rule_ok else "FAIL"
        mnm_str = f"{mnm_violations}/{len(rule.get('must_not_match', []))}"
        print(
            f"  {rule_id:<30s} {rule.get('kind', ''):<18s} "
            f"{len(matched):>7d} {min_files:>5d} {mnm_str:>7s}  {status}"
        )

    # 3. Verify every provider.hooks VA is registered via hle_override() in loader.c
    print(f"\n[3/5] Provider Hook Registration ({args.loader.name}):")
    if not args.loader.is_file():
        errors.append(f"Missing loader.c: {args.loader}")
        overrides: dict[int, tuple[str, str]] = {}
    else:
        overrides = parse_loader_hle_overrides(args.loader)

    hook_count = 0
    for rule_id, rule in rules.items():
        hooks = rule.get("provider", {}).get("hooks", [])
        for h in hooks:
            hook_count += 1
            va = int(h, 16)
            reg = overrides.get(va)
            if reg is None:
                errors.append(
                    f"Rule '{rule_id}': provider hook {h} NOT registered via hle_override() in {args.loader}"
                )
                print(f"  0x{va:08x} ({rule_id}) -> MISSING [FAIL]")
            else:
                fn_name, desc = reg
                print(f"  0x{va:08x} ({rule_id}) -> {fn_name} ({desc}) [OK]")

    const_notes = verify_loader_constants(args.loader, rules, errors) if args.loader.is_file() else []
    if const_notes:
        print(f"  Constants verified: {', '.join(const_notes)} (total hooks={hook_count})")

    # 4. Decompress & validate ALL Model/FldOut*_pbc.Nin_NX_NVN.zs assets
    pbc_rule = rules.get("fldout_pbc_on_demand", {})
    pbc_entries = matched_by_rule.get("fldout_pbc_on_demand", [])
    pbc_stats = verify_fldout_pbc_assets(
        args.content_dir, pbc_entries, pbc_rule, lz4_decompress, errors
    )
    pbc_headroom = pbc_stats["limit"] - pbc_stats["max_uncomp"]
    print(
        f"\n[4/5] FldOut*_pbc WLZ4->SARC->pbc\\0 Decompression: "
        f"{pbc_stats['verified']}/{len(pbc_entries)} OK "
        f"(non-sea={pbc_stats['non_sea']}, sea={pbc_stats['sea']}), "
        f"uncomp=[{pbc_stats['min_uncomp']}..{pbc_stats['max_uncomp']}] B "
        f"(limit={pbc_stats['limit']} B, headroom={pbc_headroom} B), "
        f"inner pbc=[{pbc_stats['min_pbc']}..{pbc_stats['max_pbc']}] B"
    )

    # 5. 14-language Message/*_<region>.sarc.zs vs MsgHeapTextRes(L)
    msg_cfg = policy.get("message_heap_budgets", {})
    msg_rows = verify_message_heaps(args.content_dir, wrfx, msg_cfg, errors)
    print(
        f"\n[5/5] Message/*_<region>.sarc.zs vs {msg_cfg.get('heap_name', 'MsgHeapTextRes')}(L) "
        f"({len(msg_rows)} languages):"
    )
    print(
        f"  {'Region':<6s} {'Files':>5s} {'Uncomp (KiB)':>13s} "
        f"{'Budget (KiB)':>15s} {'Headroom (KiB)':>15s}  Status"
    )
    print(f"  {'-'*6} {'-'*5} {'-'*13} {'-'*15} {'-'*15}  ------")
    for row in msg_rows:
        extra_tag = f"+{row['extra_kib']}" if row["extra_kib"] else "+0"
        budget_str = f"{row['budget_kib']} ({extra_tag})"
        print(
            f"  {row['region']:<6s} {row['files']:>5d} {row['uncomp_kib']:>13.1f} "
            f"{budget_str:>15s} {row['headroom_kib']:>15.1f}  {'PASS' if row['ok'] else 'FAIL'}"
        )

    elapsed = time.perf_counter() - t0
    print()
    if errors:
        print(f"FAIL ({len(errors)} error(s)) in {elapsed:.2f}s:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(f"ALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
