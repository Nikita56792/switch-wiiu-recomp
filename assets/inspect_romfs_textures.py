#!/usr/bin/env python3
"""Inspect real ACNH v1.0.0 RomFS archives (Zstd/Yaz0 -> SARC/FRES -> BNTX/BRTI).

Scans System/, Layout/, Font/, Effect/, plus a configurable sample (default 600+)
of Model/*.Nin_NX_NVN.zs archives and reports:
  - Exact BNTX texture format breakdown (ASTC 4x4..12x12, BC1..BC7, RGBA8, R8, etc.)
  - Dimension histogram (max(width, height) buckets)
  - Estimated VRAM before vs after Wii U BC1/BC3/BC4/BC5 + max_dim=512 conversion
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import struct
import sys
import zstandard

REPO_ROOT = Path(__file__).resolve().parent.parent
SWITCH_GAME_DIR = Path(os.environ.get("SWITCH_GAME_DIR", str(REPO_ROOT / "game")))
DEFAULT_ROMFS = Path(os.environ.get("SWITCH_ROMFS_DIR", str(SWITCH_GAME_DIR / "romfs")))

BNTX_FMT_TYPE_NAMES = {
    0x02: ("R8", 1, 1, 1),
    0x07: ("R5G6B5", 2, 1, 1),
    0x08: ("RGB5A1", 2, 1, 1),
    0x09: ("RG8", 2, 1, 1),
    0x0B: ("RGBA8", 4, 1, 1),
    0x0C: ("RGB10A2", 4, 1, 1),
    0x0E: ("BGRA8", 4, 1, 1),
    0x0F: ("R11G11B10F", 4, 1, 1),
    0x10: ("R16", 2, 1, 1),
    0x12: ("RG16", 4, 1, 1),
    0x14: ("RGBA16", 8, 1, 1),
    0x1A: ("BC1", 8, 4, 4),
    0x1B: ("BC2", 16, 4, 4),
    0x1C: ("BC3", 16, 4, 4),
    0x1D: ("BC4", 8, 4, 4),
    0x1E: ("BC5", 16, 4, 4),
    0x1F: ("BC6H", 16, 4, 4),
    0x20: ("BC7", 16, 4, 4),
    0x2D: ("ASTC_4x4", 16, 4, 4),
    0x2E: ("ASTC_5x4", 16, 5, 4),
    0x2F: ("ASTC_5x5", 16, 5, 5),
    0x30: ("ASTC_6x5", 16, 6, 5),
    0x31: ("ASTC_6x6", 16, 6, 6),
    0x32: ("ASTC_8x5", 16, 8, 5),
    0x33: ("ASTC_8x6", 16, 8, 6),
    0x34: ("ASTC_8x8", 16, 8, 8),
    0x35: ("ASTC_10x5", 16, 10, 5),
    0x36: ("ASTC_10x6", 16, 10, 6),
    0x37: ("ASTC_10x8", 16, 10, 8),
    0x38: ("ASTC_10x10", 16, 10, 10),
    0x39: ("ASTC_12x10", 16, 12, 10),
    0x3A: ("ASTC_12x12", 16, 12, 12),
}

BNTX_DATA_TYPES = {
    0x01: "UNORM",
    0x02: "SNORM",
    0x03: "UINT",
    0x04: "SINT",
    0x05: "FLOAT",
    0x06: "SRGB",
    0x0A: "UFLOAT",
}


def fmt_name(fmt: int) -> str:
    hi = (fmt >> 8) & 0xFFFF
    lo = fmt & 0xFF
    base = BNTX_FMT_TYPE_NAMES.get(hi, (f"UNK_{hi:02X}", 4, 1, 1))[0]
    dt = BNTX_DATA_TYPES.get(lo, f"{lo:02X}")
    return f"{base}_{dt}"


def yaz0_decompress(data: bytes) -> bytes:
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


def calc_mipchain_bytes(w: int, h: int, layers: int, mips: int, bpb: int, bw: int, bh: int) -> int:
    total = 0
    cw, ch = w, h
    for _ in range(max(1, mips)):
        wb = (cw + bw - 1) // bw
        hb = (ch + bh - 1) // bh
        total += wb * hb * bpb
        cw = max(1, cw // 2)
        ch = max(1, ch // 2)
    return total * max(1, layers)


def estimate_wiiu_bytes(fmt: int, w: int, h: int, layers: int, mips: int, max_dim: int = 512) -> int:
    hi = (fmt >> 8) & 0xFFFF
    nw, nh = w, h
    if max_dim > 0 and max(nw, nh) > max_dim:
        scale = max_dim / float(max(nw, nh))
        nw = max(4, (int(round(nw * scale)) + 3) & ~3)
        nh = max(4, (int(round(nh * scale)) + 3) & ~3)
    new_mips = min(mips, int(math.floor(math.log2(max(nw, nh)))) + 1) if mips > 1 else 1
    # Native Wii U formats: BC1(8B), BC4(8B), BC3(16B), BC5(16B), R8(1B), RG8(2B), RGBA8(4B)
    if hi in (0x1A, 0x1D):  # BC1 / BC4
        bpb, bw, bh = 8, 4, 4
    elif hi in (0x1B, 0x1C, 0x1E):  # BC2 / BC3 / BC5
        bpb, bw, bh = 16, 4, 4
    elif hi in (0x1F, 0x20) or (0x2D <= hi <= 0x3A):  # BC6H / BC7 / ASTC -> ~BC1/BC3 avg (12B/block est, or BC3=16B conservative; use 12B realistic mix)
        bpb, bw, bh = 12, 4, 4
    else:
        _, bpb, bw, bh = BNTX_FMT_TYPE_NAMES.get(hi, ("UNK", 4, 1, 1))
    return calc_mipchain_bytes(nw, nh, layers, new_mips, bpb, bw, bh)


def extract_bntx_textures(buf: bytes) -> list[tuple[int, int, int, int, int, int, str]]:
    """Find every BNTX container inside buf (handles SARC, nested SARC, FRES, PTCL) and parse BRTI headers."""
    out = []
    pos = 0
    while True:
        idx = buf.find(b"BNTX\x00\x00\x00\x00", pos)
        if idx < 0:
            break
        pos = idx + 8
        if idx + 0x48 > len(buf):
            continue
        fsize = struct.unpack_from("<I", buf, idx + 0x1C)[0]
        if fsize < 0x50 or idx + fsize > len(buf):
            fsize = len(buf) - idx
        b = buf[idx : idx + fsize]
        if b[0x20:0x24] != b"NX  ":
            continue
        tex_cnt, info_ptrs_off = struct.unpack_from("<IQ", b, 0x24)
        if tex_cnt > 4096 or info_ptrs_off + tex_cnt * 8 > len(b):
            continue
        for i in range(tex_cnt):
            brti_off = struct.unpack_from("<Q", b, info_ptrs_off + i * 8)[0]
            if brti_off + 0x78 > len(b) or b[brti_off : brti_off + 4] != b"BRTI":
                continue
            flags, dim, tile_mode, swizzle, mip_cnt, samples, fmt, access_flags = struct.unpack_from(
                "<BBHHHIII", b, brti_off + 0x10
            )
            w, h, d, arr_len, bh_log2 = struct.unpack_from("<IIIII", b, brti_off + 0x24)
            img_sz = struct.unpack_from("<I", b, brti_off + 0x50)[0]
            name_off = struct.unpack_from("<Q", b, brti_off + 0x60)[0]
            tname = ""
            if 0 < name_off + 2 < len(b):
                nlen = struct.unpack_from("<H", b, name_off)[0]
                if name_off + 2 + nlen <= len(b):
                    tname = b[name_off + 2 : name_off + 2 + nlen].decode("utf-8", errors="replace")
            out.append((fmt, w, h, max(1, arr_len), max(1, mip_cnt), img_sz, tname))
    return out


def _scan_batch(paths_and_cats: list[tuple[str, str]], max_dim: int) -> dict:
    dctx = zstandard.ZstdDecompressor()
    fmt_counts = Counter()
    base_fmt_counts = Counter()
    dim_buckets = Counter()
    cat_tex = Counter()
    cat_files = Counter()
    vram_before = 0
    vram_after = 0
    raw_zs_bytes = 0
    uncomp_bytes = 0
    oversized = 0
    needs_transcode = 0
    total_tex = 0

    for p_str, cat in paths_and_cats:
        p = Path(p_str)
        cat_files[cat] += 1
        try:
            raw = p.read_bytes()
            raw_zs_bytes += len(raw)
            if p.suffix == ".zs":
                dec = dctx.decompress(raw)
            elif raw[:4] == b"Yaz0":
                dec = yaz0_decompress(raw)
            else:
                dec = raw
            uncomp_bytes += len(dec)
        except Exception:
            continue

        texs = extract_bntx_textures(dec)
        for fmt, w, h, layers, mips, img_sz, tname in texs:
            total_tex += 1
            cat_tex[cat] += 1
            hi = (fmt >> 8) & 0xFFFF
            fn = fmt_name(fmt)
            fmt_counts[fn] += 1
            base = BNTX_FMT_TYPE_NAMES.get(hi, (f"UNK_{hi:02X}", 4, 1, 1))[0]
            base_fmt_counts[base] += 1

            md = max(w, h)
            if md <= 64:
                dim_buckets["<=64"] += 1
            elif md <= 128:
                dim_buckets["65..128"] += 1
            elif md <= 256:
                dim_buckets["129..256"] += 1
            elif md <= 512:
                dim_buckets["257..512"] += 1
            elif md <= 1024:
                dim_buckets["513..1024"] += 1
            else:
                dim_buckets[">1024"] += 1

            if md > max_dim:
                oversized += 1
            if hi in (0x1F, 0x20) or (0x2D <= hi <= 0x3A):
                needs_transcode += 1

            _, bpb, bw, bh = BNTX_FMT_TYPE_NAMES.get(hi, ("UNK", 4, 1, 1))
            orig_est = img_sz if img_sz > 0 else calc_mipchain_bytes(w, h, layers, mips, bpb, bw, bh)
            vram_before += orig_est
            vram_after += estimate_wiiu_bytes(fmt, w, h, layers, mips, max_dim=max_dim)

    return {
        "fmt_counts": dict(fmt_counts),
        "base_fmt_counts": dict(base_fmt_counts),
        "dim_buckets": dict(dim_buckets),
        "cat_tex": dict(cat_tex),
        "cat_files": dict(cat_files),
        "vram_before": vram_before,
        "vram_after": vram_after,
        "raw_zs_bytes": raw_zs_bytes,
        "uncomp_bytes": uncomp_bytes,
        "oversized": oversized,
        "needs_transcode": needs_transcode,
        "total_tex": total_tex,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--romfs", type=Path, default=DEFAULT_ROMFS)
    ap.add_argument("--model-sample", type=int, default=600, help="Number of Model/*.Nin_NX_NVN.zs files to sample (0=all)")
    ap.add_argument("--max-dim", type=int, default=512, help="Target Wii U max texture dimension")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    romfs = args.romfs.resolve()
    if not romfs.is_dir():
        sys.exit(f"RomFS not found: {romfs}")

    targets: list[tuple[str, str]] = []
    for sub in ("System", "Layout", "Font", "Effect", "Env", "Stage"):
        d = romfs / sub
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and (p.suffix in (".zs", ".szs", ".bntx", ".bfres")):
                    targets.append((str(p), sub))

    model_dir = romfs / "Model"
    all_models = sorted(p for p in model_dir.glob("*.Nin_NX_NVN.zs")) if model_dir.is_dir() else []
    total_models = len(all_models)
    if args.model_sample > 0 and total_models > args.model_sample:
        # Evenly stratified sample across alphabetical Model/ archive classes
        step = total_models / float(args.model_sample)
        sampled_models = [all_models[int(i * step)] for i in range(args.model_sample)]
    else:
        sampled_models = all_models
    for p in sampled_models:
        targets.append((str(p), "Model"))

    print(
        f"[audit] Scanning {len(targets)} archives "
        f"(all System/Layout/Font/Effect/Env/Stage + {len(sampled_models)}/{total_models} Model/*.Nin_NX_NVN.zs) "
        f"with {args.workers} workers ...",
        flush=True,
    )

    chunks = [targets[i::args.workers] for i in range(args.workers)]
    agg = {
        "fmt_counts": Counter(),
        "base_fmt_counts": Counter(),
        "dim_buckets": Counter(),
        "cat_tex": Counter(),
        "cat_files": Counter(),
        "vram_before": 0,
        "vram_after": 0,
        "raw_zs_bytes": 0,
        "uncomp_bytes": 0,
        "oversized": 0,
        "needs_transcode": 0,
        "total_tex": 0,
    }

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_scan_batch, ch, args.max_dim) for ch in chunks if ch]
        for fut in futs:
            r = fut.result()
            for k in ("fmt_counts", "base_fmt_counts", "dim_buckets", "cat_tex", "cat_files"):
                agg[k].update(r[k])
            for k in ("vram_before", "vram_after", "raw_zs_bytes", "uncomp_bytes", "oversized", "needs_transcode", "total_tex"):
                agg[k] += r[k]

    print("\n=== ACNH v1.0.0 RomFS Texture Audit ===")
    print(f"Archives scanned : {len(targets)} (Model sample: {len(sampled_models)}/{total_models})")
    print(f"Total textures   : {agg['total_tex']}")
    print(f"Needs transcode  : {agg['needs_transcode']} ({100.0*agg['needs_transcode']/max(1,agg['total_tex']):.1f}% ASTC/BC6H/BC7)")
    print(f"Oversized >{args.max_dim}px : {agg['oversized']} ({100.0*agg['oversized']/max(1,agg['total_tex']):.1f}%)")
    print(f"Compressed size  : {agg['raw_zs_bytes']/1048576:.1f} MiB -> Decompressed: {agg['uncomp_bytes']/1048576:.1f} MiB")
    vb = agg["vram_before"] / 1048576.0
    va = agg["vram_after"] / 1048576.0
    delta_pct = ((va - vb) / vb * 100.0) if vb > 0 else 0.0
    print(f"Sample VRAM      : {vb:.2f} MiB (Switch BNTX) -> {va:.2f} MiB (Wii U BC1-BC5 + max_dim={args.max_dim}, {delta_pct:+.1f}%)")

    print("\n--- Category Breakdown ---")
    for cat in sorted(agg["cat_files"]):
        print(f"  {cat:<10s}: {agg['cat_files'][cat]:>5d} archives, {agg['cat_tex'][cat]:>6d} textures")

    print("\n--- Base Format Breakdown ---")
    for k, v in agg["base_fmt_counts"].most_common():
        print(f"  {k:<12s}: {v:>6d} ({100.0*v/max(1,agg['total_tex']):5.1f}%)")

    print("\n--- Detailed BNTX Format Breakdown ---")
    for k, v in agg["fmt_counts"].most_common():
        print(f"  {k:<18s}: {v:>6d} ({100.0*v/max(1,agg['total_tex']):5.1f}%)")

    print("\n--- Dimension Histogram (max(W, H)) ---")
    for b in ("<=64", "65..128", "129..256", "257..512", "513..1024", ">1024"):
        v = agg["dim_buckets"].get(b, 0)
        print(f"  {b:<10s}: {v:>6d} ({100.0*v/max(1,agg['total_tex']):5.1f}%)")

    if args.json_out:
        out_obj = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in agg.items()}
        out_obj["model_sampled"] = len(sampled_models)
        out_obj["model_total"] = total_models
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
        print(f"\n[audit] Wrote JSON report -> {args.json_out}")


if __name__ == "__main__":
    main()
