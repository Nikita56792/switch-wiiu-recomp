#!/usr/bin/env python3
"""Pack Switch NSO .text sections (rtld, main, subsdk*, sdk) into a 4 KiB WLZ4-paged `TXBC` cold bytecode image.

Binary format (`TXBC` v1, all fields Little-Endian for host & Wii U Espresso PPC32-BE portability):
  Header (32 B):
    char     magic[4]        = "TXBC"
    uint32_t version         = 1
    uint32_t page_size       = 4096 (4 KiB default; configurable via --page-size)
    uint32_t num_segments
    uint32_t num_pages
    uint32_t flags           = 0
    uint64_t total_raw_bytes

  Segment Directory (num_segments * 24 B, sorted ascending by base_va):
    uint64_t base_va
    uint32_t text_size
    uint32_t first_page
    uint32_t num_pages
    uint32_t mod_id          (0=rtld, 1=main, 2=subsdk0, 3=sdk)

  Page Table (num_pages * 16 B):
    uint64_t file_off
    uint32_t comp_sz         (< raw_sz => raw LZ4 block; == raw_sz => uncompressed raw)
    uint32_t raw_sz          (<= page_size)

  Payloads:
    4-byte aligned LZ4 block payloads for each page.

Usage:
  bc_pack.py <exefs_dir> <out_bc_path> [--rt-h runtime/include/rt.h] [--page-size 4096] [--fast | --hc-level 9]
"""
import argparse
import os
import re
import struct
import sys
import time
from pathlib import Path

import lz4.block

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / 'runtime').is_dir() else HERE.parent.parent
sys.path.insert(0, str(HERE))

from nso import Nso

TXBC_MAGIC = b'TXBC'
TXBC_VERSION = 1
DEFAULT_PAGE_SIZE = 4096

# Default Switch logical VA layout (overridden automatically if rt.h defines *_BASE)
DEFAULT_BASES = {
    'rtld':    0x00800000,
    'main':    0x01000000,
    'subsdk0': 0x05800000,
    'sdk':     0x06000000,
}
MOD_IDS = {'rtld': 0, 'main': 1, 'subsdk0': 2, 'sdk': 3}


def read_rt_base(name: str, rt_h: Path | None) -> int:
    sym = f'{name.upper()}_BASE'
    candidates = []
    if rt_h:
        candidates.append(rt_h)
    elif os.environ.get('RECOMP_RT_H'):
        candidates.append(Path(os.environ['RECOMP_RT_H']))
    elif os.environ.get('TOTK_RT_H'):
        candidates.append(Path(os.environ['TOTK_RT_H']))
    elif os.environ.get('ACNH_RT_H'):
        candidates.append(Path(os.environ['ACNH_RT_H']))
    else:
        candidates.append(ROOT / 'runtime' / 'include' / 'rt.h')
    for p in candidates:
        if p.exists():
            m = re.search(rf'^#define\s+{sym}\s+(0x[0-9a-fA-F]+)', p.read_text(encoding='utf-8'), re.M)
            if m:
                return int(m.group(1), 16)
    return DEFAULT_BASES[name]


def pack_cold_bc(exefs_dir: Path, out_path: Path, modules=('rtld', 'main', 'subsdk0', 'sdk'),
                 base_overrides=None, rt_h: Path | None = None,
                 page_size: int = DEFAULT_PAGE_SIZE,
                 fast: bool = False, hc_level: int = 9) -> dict:
    if page_size < 1024 or (page_size & (page_size - 1)) != 0:
        raise ValueError(f'page_size must be a power of two >= 1024, got {page_size}')
    t0 = time.perf_counter()
    base_overrides = base_overrides or {}

    loaded = []
    for mod in modules:
        p = exefs_dir / mod
        if not p.exists():
            continue
        base = base_overrides[mod] if mod in base_overrides and base_overrides[mod] is not None else read_rt_base(mod, rt_h)
        n = Nso(str(p))
        t_off, t_sz = n.text
        text_bytes = bytes(n.image[t_off:t_off + t_sz])
        loaded.append((base + t_off, mod, text_bytes))

    if not loaded:
        raise RuntimeError(f'No NSO modules found in {exefs_dir} (checked {modules})')

    loaded.sort(key=lambda x: x[0])

    # Verify non-overlapping VA ranges
    for (va0, m0, b0), (va1, m1, _b1) in zip(loaded, loaded[1:]):
        if va0 + len(b0) > va1:
            raise RuntimeError(f'Overlapping .text segments: {m0} ({va0:#x}+{len(b0):#x}) > {m1} ({va1:#x})')

    segments = []
    page_blobs = []
    page_raw_sizes = []
    total_raw = 0
    total_comp_payload = 0
    uncomp_pages = 0

    for base_va, mod, text_bytes in loaded:
        text_sz = len(text_bytes)
        first_page = len(page_blobs)
        num_pages = (text_sz + page_size - 1) // page_size
        for pi in range(num_pages):
            off = pi * page_size
            raw = text_bytes[off:off + page_size]
            raw_sz = len(raw)
            if fast:
                comp = lz4.block.compress(raw, mode='fast', store_size=False)
            else:
                comp = lz4.block.compress(raw, mode='high_compression', compression=hc_level, store_size=False)
            if len(comp) >= raw_sz:
                comp = raw
                uncomp_pages += 1
            page_blobs.append(comp)
            page_raw_sizes.append(raw_sz)
            total_raw += raw_sz
            total_comp_payload += len(comp)
        segments.append((base_va, text_sz, first_page, num_pages, MOD_IDS.get(mod, 0), mod))

    num_segments = len(segments)
    num_pages = len(page_blobs)
    header_sz = 32
    seg_dir_sz = num_segments * 24
    page_tbl_sz = num_pages * 16
    payload_off = (header_sz + seg_dir_sz + page_tbl_sz + 3) & ~3

    page_entries = []
    cur_off = payload_off
    for blob, raw_sz in zip(page_blobs, page_raw_sizes):
        page_entries.append((cur_off, len(blob), raw_sz))
        cur_off = (cur_off + len(blob) + 3) & ~3

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + '.tmp')
    with open(tmp_path, 'wb') as f:
        f.write(struct.pack('<4sIIIIIQ', TXBC_MAGIC, TXBC_VERSION, page_size,
                            num_segments, num_pages, 0, total_raw))
        for base_va, text_sz, first_pg, npg, mod_id, _mod in segments:
            f.write(struct.pack('<QIIII', base_va, text_sz, first_pg, npg, mod_id))
        for file_off, comp_sz, raw_sz in page_entries:
            f.write(struct.pack('<QII', file_off, comp_sz, raw_sz))
        pos = header_sz + seg_dir_sz + page_tbl_sz
        if pos < payload_off:
            f.write(b'\x00' * (payload_off - pos))
        for blob in page_blobs:
            f.write(blob)
            pad = (-len(blob)) & 3
            if pad:
                f.write(b'\x00' * pad)
    os.replace(tmp_path, out_path)

    elapsed = time.perf_counter() - t0
    final_sz = out_path.stat().st_size
    return {
        'path': str(out_path),
        'page_size': page_size,
        'segments': [(m, va, sz, npg) for va, sz, _, npg, _, m in segments],
        'num_pages': num_pages,
        'uncomp_pages': uncomp_pages,
        'total_raw_bytes': total_raw,
        'total_comp_payload': total_comp_payload,
        'final_file_bytes': final_sz,
        'ratio': final_sz / max(1, total_raw),
        'elapsed_s': elapsed,
    }


def main():
    ap = argparse.ArgumentParser(description='Pack Switch NSO .text sections into a 4 KiB WLZ4-paged TXBC image')
    ap.add_argument('exefs_dir', help='Directory containing rtld, main, subsdk0, sdk NSOs')
    ap.add_argument('out_bc', help='Output .bc file path (e.g. build/game_cold.bc)')
    ap.add_argument('--modules', default='rtld,main,subsdk0,sdk', help='Comma-separated NSO module list')
    ap.add_argument('--rt-h', default=None, help='Path to runtime/include/rt.h for module bases')
    ap.add_argument('--page-size', type=int, default=DEFAULT_PAGE_SIZE,
                    help='TXBC page size in bytes (power of two >= 1024; default: 4096)')
    ap.add_argument('--rtld-base', default=None)
    ap.add_argument('--main-base', default=None)
    ap.add_argument('--subsdk0-base', default=None)
    ap.add_argument('--sdk-base', default=None)
    ap.add_argument('--fast', action='store_true', help='Use fast LZ4 instead of LZ4-HC')
    ap.add_argument('--hc-level', type=int, default=9, help='LZ4-HC compression level (default: 9)')
    args = ap.parse_args()

    exefs = Path(args.exefs_dir).resolve()
    if not (exefs / 'main').exists() and (exefs / 'exefs' / 'main').exists():
        exefs = exefs / 'exefs'

    overrides = {}
    for mod in ('rtld', 'main', 'subsdk0', 'sdk'):
        val = getattr(args, f'{mod}_base')
        if val is not None:
            overrides[mod] = int(val, 0)

    mods = [m.strip() for m in args.modules.split(',') if m.strip()]
    rt_h = Path(args.rt_h).resolve() if args.rt_h else None
    info = pack_cold_bc(exefs, Path(args.out_bc).resolve(), modules=mods,
                        base_overrides=overrides, rt_h=rt_h, page_size=args.page_size,
                        fast=args.fast, hc_level=args.hc_level)

    print(f'bc_pack: wrote {info["path"]} (page_size={info["page_size"]} B) in {info["elapsed_s"]:.2f}s')
    for m, va, sz, npg in info['segments']:
        print(f'  seg {m:8s} va=0x{va:08x}..0x{va + sz:08x}  raw={sz:>10,d} B ({sz/1048576.0:6.2f} MiB)  pages={npg}')
    print(f'  TOTAL: {info["total_raw_bytes"]:,} B ({info["total_raw_bytes"]/1048576.0:.2f} MiB) '
          f'-> {info["final_file_bytes"]:,} B ({info["final_file_bytes"]/1048576.0:.2f} MiB, '
          f'{100.0 * info["ratio"]:.1f}%, {info["num_pages"]} pages, {info["uncomp_pages"]} stored raw)')


if __name__ == '__main__':
    main()
