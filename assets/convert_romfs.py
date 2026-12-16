#!/usr/bin/env python3
"""Offline ACNH v1.0.0 RomFS -> Wii U asset pipeline.

Performs parallel conversion of Switch RomFS -> acnh-wiiu/build/romfs_wiiu/:
  1. Decompresses .zs (Zstd) and .szs (Yaz0) containers.
  2. Recursively traverses SARC -> nested SARC / FRES (BFRES v9) / BNTX:
     - Deswizzles & decodes ASTC / BC6H / BC7 (and oversized >max_dim textures)
       via native ARM64 `texdecode_cli --batch` (wrapping nx-main's tegra.c,
       astc.c, bc_soft.c).
     - Resizes with straight-alpha mipmap preservation (RGB and A filtered
       independently so smoothness/gloss alpha never causes neon mip explosion).
     - Encodes to Wii U GX2-native BC1 (opaque) / BC3 (alpha) / BC4 / BC5 (normals)
       via `etcpak`.
     - Optionally deswizzles native BC1-BC5 textures to linear layout as well so
       Espresso CPU never pays Tegra GOB deswizzle cost at runtime.
     - Updates BNTX BRTI headers (`tile_mode = 1` linear, `flags |= 0x80` Wii U
       marker, `block_height_log2 = 0`, `format`, `width`, `height`, `mip_count`,
       `image_size`, `mip_offs[]`), rebuilds BRTD + relocates `_RLT` cleanly!
     - Repacks FRES (updating embedded BNTX & FRES `_RLT` when expanded) and SARC.
  3. Repacks compressed archives to Wii U fast LZ4 (`WLZ4`):
     Header: b'WLZ4' + uint32_be(orig_size) + raw lz4_block (3-5x faster on Espresso).
  4. Updates `System/Resource/ResourceSizeTable.srsizetable` (RSTB) entries for
     every converted archive whose decompressed size changed.

Supports `--limit N` for fast verification and full mode for the complete 6.3 GB RomFS.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import zlib

import etcpak
import lz4.block
import numpy as np
from PIL import Image
import zstandard

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
TEXDECODE_BIN = SCRIPT_DIR / "texdecode_cli"
SWITCH_GAME_DIR = Path(os.environ.get("SWITCH_GAME_DIR", str(REPO_ROOT / "game")))
DEFAULT_ROMFS = Path(os.environ.get("SWITCH_ROMFS_DIR", str(SWITCH_GAME_DIR / "romfs")))
DEFAULT_OUT_DIR = REPO_ROOT / "build/romfs_wiiu"

WLZ4_MAGIC = b"WLZ4"
WIIU_BRTI_FLAG = 0x80  # Bit 7 in BRTI flags marks pre-converted Wii U linear surface

# BNTX format info: hi_byte -> (bpb, bw, bh, is_wiiu_native)
BNTX_FMT_INFO = {
    0x02: (1, 1, 1, True),    # R8
    0x07: (2, 1, 1, True),    # R5G6B5
    0x08: (2, 1, 1, True),    # RGB5A1
    0x09: (2, 1, 1, True),    # RG8
    0x0B: (4, 1, 1, True),    # RGBA8
    0x0C: (4, 1, 1, True),    # RGB10A2
    0x0E: (4, 1, 1, True),    # BGRA8
    0x10: (2, 1, 1, True),    # R16
    0x12: (4, 1, 1, True),    # RG16
    0x14: (8, 1, 1, True),    # RGBA16
    0x1A: (8, 4, 4, True),    # BC1
    0x1B: (16, 4, 4, True),   # BC2
    0x1C: (16, 4, 4, True),   # BC3
    0x1D: (8, 4, 4, True),    # BC4
    0x1E: (16, 4, 4, True),   # BC5
    0x1F: (16, 4, 4, False),  # BC6H -> transcode
    0x20: (16, 4, 4, False),  # BC7  -> transcode
    0x2D: (16, 4, 4, False),  # ASTC 4x4
    0x2E: (16, 5, 4, False),  # ASTC 5x4
    0x2F: (16, 5, 5, False),  # ASTC 5x5
    0x30: (16, 6, 5, False),  # ASTC 6x5
    0x31: (16, 6, 6, False),  # ASTC 6x6
    0x32: (16, 8, 5, False),  # ASTC 8x5
    0x33: (16, 8, 6, False),  # ASTC 8x6
    0x34: (16, 8, 8, False),  # ASTC 8x8
    0x35: (16, 10, 5, False), # ASTC 10x5
    0x36: (16, 10, 6, False), # ASTC 10x6
    0x37: (16, 10, 8, False), # ASTC 10x8
    0x38: (16, 10, 10, False),# ASTC 10x10
    0x39: (16, 12, 10, False),# ASTC 12x10
    0x3A: (16, 12, 12, False),# ASTC 12x12
}


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1) if a > 1 else v


def div_up(a: int, b: int) -> int:
    return (a + b - 1) // b


def _resize_rgba_straight(img_rgba: Image.Image, size: tuple[int, int], resample) -> Image.Image:
    """Resize RGBA with RGB and Alpha filtered independently (no PIL premultiplied-alpha division!).
    Prevents neon RGB explosion in mipmaps of textures that store smoothness/gloss/mask in Alpha."""
    if img_rgba.mode != "RGBA":
        return img_rgba.resize(size, resample)
    rgb = img_rgba.convert("RGB").resize(size, resample)
    a = img_rgba.getchannel("A").resize(size, resample)
    r, g, b = rgb.split()
    return Image.merge("RGBA", (r, g, b, a))


def pack_wlz4(raw: bytes, high_compression: bool = False) -> bytes:
    if high_compression:
        comp = lz4.block.compress(raw, mode="high_compression", compression=9, store_size=False)
    else:
        comp = lz4.block.compress(raw, store_size=False)
    return WLZ4_MAGIC + struct.pack(">I", len(raw)) + comp


def unpack_wlz4(data: bytes) -> bytes:
    if len(data) < 8 or data[:4] != WLZ4_MAGIC:
        raise ValueError("Not a WLZ4 stream")
    orig_size = struct.unpack_from(">I", data, 4)[0]
    return lz4.block.decompress(data[8:], uncompressed_size=orig_size)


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


def yaz0_compress_store(raw: bytes) -> bytes:
    """Valid, fast Yaz0 stream (literal chunks) for small system tables like RSTB."""
    out = bytearray(b"Yaz0" + struct.pack(">III", len(raw), 0, 0))
    n = len(raw)
    pos = 0
    while pos < n:
        out.append(0xFF)
        end = min(pos + 8, n)
        out.extend(raw[pos:end])
        pos = end
    return bytes(out)


class TexDecodeWorker:
    """Persistent subprocess pipe to native ARM64 `texdecode_cli --batch`."""

    def __init__(self, binary: Path = TEXDECODE_BIN):
        self.binary = binary
        self.proc = subprocess.Popen(
            [str(binary), "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=0,
        )

    def _call(self, op: int, fmt: int, w: int, h: int, tile_mode: int, bh_log2: int, data: bytes) -> bytes | None:
        hdr = struct.pack("<7I", op, fmt, w, h, tile_mode, bh_log2, len(data))
        self.proc.stdin.write(hdr)
        if data:
            self.proc.stdin.write(data)
        self.proc.stdin.flush()
        resp = self._read_exact(8)
        if not resp:
            return None
        rc, out_len = struct.unpack("<2i", resp)
        if rc != 0:
            return None
        return self._read_exact(out_len) if out_len > 0 else b""

    def _read_exact(self, n: int) -> bytes:
        chunks = []
        rem = n
        while rem > 0:
            c = self.proc.stdout.read(rem)
            if not c:
                raise EOFError("texdecode_cli exited unexpectedly")
            chunks.append(c)
            rem -= len(c)
        return b"".join(chunks)

    def decode_rgba(self, fmt: int, w: int, h: int, tile_mode: int, bh_log2: int, data: bytes) -> bytes | None:
        return self._call(0, fmt, w, h, tile_mode, bh_log2, data)

    def deswizzle(self, fmt: int, w: int, h: int, tile_mode: int, bh_log2: int, data: bytes) -> bytes | None:
        return self._call(1, fmt, w, h, tile_mode, bh_log2, data)

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            self.proc.wait(timeout=5)


def is_normal_name(name: str) -> bool:
    low = name.lower()
    return low.endswith("_nrm") or "_nrm_" in low or "normal" in low


def is_eye_alb_name(name: str) -> bool:
    """High-contrast character eye albedo (mEye_Alb.*): preserve lossless RGBA8 at <=128px
    so 4x4 BC1/BC3 RGB565 endpoint quantization never turns eyelid/iris edges olive-green."""
    return "eye_alb" in name.lower()


def highres_tex_max_dim(rel_path: str, tex_name: str) -> int | None:
    """Return an explicit max-dim override (and exempt from mip-0 drop) for hero
    text-bearing signs, posters, and Airport counter/interior albedo textures.
    Returns None when the standard global max_dim / mip-0 drop rules should apply."""
    rel_norm = rel_path.replace("\\", "/")
    if "/" in rel_norm and not rel_norm.lower().startswith("model/"):
        return None
    fname = os.path.basename(rel_norm).lower()
    tlow = tex_name.lower()

    # Never exempt UI thumbnails/icons (Layout_FtrIcon_*, Layout_NpcPoster_*, Layout_DIYRecipeIcon_*)
    if fname.startswith("layout_"):
        return None

    # Opening / Airport Tour Counter SignBoard (all 13 localized archives + base)
    if fname.startswith("idrobjtourcounterdemosignboard"):
        if "signboard_alb" in tlow:
            return 2048
        if "signboard_emi" in tlow:
            return 1024
        return None

    # Opening / Airport Tour Counter poster + counter/walls/roof/floor albedos
    if fname.startswith("idrtourcounterdemo_tex_"):
        if "mtoolset_alb" in fname or tlow == "mtoolset_alb":
            return 1024
        if (
            any(k in fname for k in ("mcounter_alb", "mwall_alb", "mroof_alb", "mfloor_alb"))
            and tlow.endswith("_alb")
        ):
            return 512
        return None

    # Island Airport interior hero albedos (keep <= 1024 so wall + objset stay < 1.5 MiB total)
    if fname.startswith("idrairport00_tex_"):
        if ("mwall_alb" in fname or "mobjset_alb" in fname) and tlow.endswith("_alb"):
            return 1024
        return None

    # Other hero SignBoard / CountdownBoard / Poster albedos (plus museum signboard emissives)
    if "signboard" in fname:
        if tlow.endswith("_alb") or tlow.endswith("_emi"):
            return 512
        return None

    if fname.startswith("evtobjcountdownboard") and "board01_alb" in tlow:
        return 1024

    if "poster" in fname and tlow.endswith("_alb"):
        return 512

    return None


def encode_bc_surface(rgba_img: Image.Image, target_hi: int, target_lo: int = 0x01) -> bytes:
    """Encode an RGBA8 PIL image to BC1/BC3/BC4/BC5 via etcpak (or raw RGBA8/R8/RG8),
    padding tiny mips (<4) cleanly only for 4x4 block-compressed formats.
    Preserves BC4_SNORM (0x1D02) and BC5_SNORM (0x1E02) by converting unsigned [0..255]
    endpoints back to int8 [-128..127] via XOR 0x80 (exact inverse of texdecode_cli's +128).
    """
    w, h = rgba_img.size
    is_bc = target_hi in (0x1A, 0x1C, 0x1D, 0x1E)
    if is_bc and (w < 4 or h < 4 or (w % 4 != 0) or (h % 4 != 0)):
        pw = max(4, align_up(w, 4))
        ph = max(4, align_up(h, 4))
        rgba_img = _resize_rgba_straight(rgba_img, (pw, ph), Image.Resampling.BILINEAR)
        w, h = pw, ph
    raw = rgba_img.tobytes("raw", "RGBA")
    if target_hi == 0x1A:
        return etcpak.compress_bc1(raw, w, h)
    elif target_hi == 0x1C:
        return etcpak.compress_bc3(raw, w, h)
    elif target_hi == 0x1D:
        enc = etcpak.compress_bc4(raw, w, h)
        if target_lo == 0x02:  # BC4_SNORM
            blocks = np.frombuffer(enc, dtype=np.uint8).reshape(-1, 8).copy()
            blocks[:, [0, 1]] ^= 0x80
            return blocks.tobytes()
        return enc
    elif target_hi == 0x1E:
        enc = etcpak.compress_bc5(raw, w, h)
        if target_lo == 0x02:  # BC5_SNORM (RC-6: never silently mutate to BC5_UNORM)
            blocks = np.frombuffer(enc, dtype=np.uint8).reshape(-1, 16).copy()
            blocks[:, [0, 1, 8, 9]] ^= 0x80
            return blocks.tobytes()
        return enc
    elif target_hi == 0x0B:
        return raw
    elif target_hi == 0x02:
        return rgba_img.getchannel("R").tobytes()
    elif target_hi == 0x09:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4)
        return arr[:, :2].tobytes()
    else:
        return etcpak.compress_bc3(raw, w, h)


def build_linear_mipchain(
    base_img: Image.Image,
    target_hi: int,
    orig_mip_cnt: int,
    max_dim: int,
    target_lo: int = 0x01,
) -> tuple[list[bytes], int, int]:
    """Resize if > max_dim (multiple of 4 for BC formats) and generate straight-alpha linear mip chain."""
    w, h = base_img.size
    is_bc = target_hi in (0x1A, 0x1C, 0x1D, 0x1E)

    if max_dim > 0 and max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        if is_bc:
            nw = max(4, align_up(max(1, int(round(w * scale))), 4))
            nh = max(4, align_up(max(1, int(round(h * scale))), 4))
        else:
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
        base_img = _resize_rgba_straight(base_img, (nw, nh), Image.Resampling.LANCZOS)
        w, h = nw, nh

    if is_bc and w >= 4 and h >= 4 and (w % 4 != 0 or h % 4 != 0):
        nw = align_up(w, 4)
        nh = align_up(h, 4)
        base_img = _resize_rgba_straight(base_img, (nw, nh), Image.Resampling.LANCZOS)
        w, h = nw, nh

    max_possible_mips = int(math.floor(math.log2(max(w, h)))) + 1
    target_mips = min(max(1, orig_mip_cnt), max_possible_mips)

    mips: list[bytes] = []
    cw, ch = w, h
    cur = base_img
    for lvl in range(target_mips):
        mips.append(encode_bc_surface(cur, target_hi, target_lo=target_lo))
        if lvl + 1 < target_mips:
            cw = max(1, cw // 2)
            ch = max(1, ch // 2)
            cur = _resize_rgba_straight(base_img, (cw, ch), Image.Resampling.LANCZOS)
    return mips, w, h


def process_bntx(
    bntx: bytes,
    decoder: TexDecodeWorker,
    max_dim: int,
    deswizzle_all: bool,
    stats: dict,
    rel_path: str = "",
) -> tuple[bytes, bool]:
    """Transcode ASTC/BC6H/BC7 + oversized textures inside a BNTX container, keeping _RLT valid."""
    if len(bntx) < 0x50 or bntx[:8] != b"BNTX\x00\x00\x00\x00" or bntx[0x20:0x24] != b"NX  ":
        return bntx, False

    rlt_off = struct.unpack_from("<I", bntx, 0x18)[0]
    orig_fsize = struct.unpack_from("<I", bntx, 0x1C)[0]
    tex_cnt, info_ptrs_off, data_blk_off = struct.unpack_from("<IQQ", bntx, 0x24)
    if tex_cnt == 0 or tex_cnt > 4096 or data_blk_off + 16 > len(bntx):
        return bntx, False
    if bntx[data_blk_off : data_blk_off + 4] != b"BRTD":
        return bntx, False
    if rlt_off + 16 > len(bntx) or bntx[rlt_off : rlt_off + 4] != b"_RLT":
        return bntx, False

    # Parse all BRTI entries first
    brtis = []
    any_work = False
    for i in range(tex_cnt):
        boff = struct.unpack_from("<Q", bntx, info_ptrs_off + i * 8)[0]
        if boff + 0x78 > data_blk_off or bntx[boff : boff + 4] != b"BRTI":
            return bntx, False
        flags, dim, tile_mode, swizzle, mip_cnt, samples, fmt, access_flags = struct.unpack_from(
            "<BBHHHIII", bntx, boff + 0x10
        )
        w, h, d, arr_len, bh_log2 = struct.unpack_from("<IIIII", bntx, boff + 0x24)
        img_sz, align, comp_sel, tex_type = struct.unpack_from("<IIII", bntx, boff + 0x50)
        name_off, parent_off, ptrs_off = struct.unpack_from("<QQQ", bntx, boff + 0x60)
        tname = ""
        if 0 < name_off + 2 < data_blk_off:
            nlen = struct.unpack_from("<H", bntx, name_off)[0]
            if name_off + 2 + nlen <= data_blk_off:
                tname = bntx[name_off + 2 : name_off + 2 + nlen].decode("utf-8", errors="replace")
        mip_offs = [struct.unpack_from("<Q", bntx, ptrs_off + m * 8)[0] for m in range(mip_cnt)]
        hi = (fmt >> 8) & 0xFFFF
        finfo = BNTX_FMT_INFO.get(hi)
        is_eye_alb = is_eye_alb_name(tname)
        needs_eye_rgba8 = is_eye_alb and finfo is not None and (hi != 0x0B or max(w, h) > 128)
        needs_tc = finfo is not None and not finfo[3]
        hr_max_dim = highres_tex_max_dim(rel_path, tname)
        eff_max_dim = hr_max_dim if hr_max_dim is not None else max_dim
        is_oversized = eff_max_dim > 0 and max(w, h) > eff_max_dim and finfo is not None
        needs_deswz = deswizzle_all and tile_mode == 0 and finfo is not None and d == 1 and samples <= 1
        if (needs_tc or is_oversized or needs_eye_rgba8 or needs_deswz) and d == 1 and samples <= 1 and arr_len >= 1:
            any_work = True
        brtis.append(
            {
                "boff": boff,
                "flags": flags,
                "dim": dim,
                "tile_mode": tile_mode,
                "swizzle": swizzle,
                "mip_cnt": mip_cnt,
                "samples": samples,
                "fmt": fmt,
                "access_flags": access_flags,
                "w": w,
                "h": h,
                "d": d,
                "arr_len": max(1, arr_len),
                "bh_log2": bh_log2,
                "img_sz": img_sz,
                "align": max(align, 512),
                "comp_sel": comp_sel,
                "tex_type": tex_type,
                "ptrs_off": ptrs_off,
                "mip_offs": mip_offs,
                "name": tname,
                "needs_eye_rgba8": needs_eye_rgba8,
                "needs_tc": needs_tc,
                "is_oversized": is_oversized,
                "needs_deswz": needs_deswz,
                "eff_max_dim": eff_max_dim,
            }
        )

    if not any_work:
        return bntx, False

    # Keep sec[0] (0 .. data_blk_off) completely intact in layout; edit BRTI fields & mip_offs in-place
    sec0 = bytearray(bntx[:data_blk_off])
    brtd_payload = bytearray()
    data_start_abs = data_blk_off + 16  # 16-byte BRTD header

    for t in brtis:
        stats["textures_total"] += 1
        boff = t["boff"]
        fmt = t["fmt"]
        hi = (fmt >> 8) & 0xFFFF
        lo = fmt & 0xFF
        w, h, d, arr_len = t["w"], t["h"], t["d"], t["arr_len"]
        mip_cnt = t["mip_cnt"]
        tile_mode = t["tile_mode"]
        bh_log2 = t["bh_log2"]
        mip_offs = t["mip_offs"]
        img_sz = t["img_sz"]
        tex_align = max(t["align"], 512)

        # Pad current BRTD payload so this texture starts on tex_align boundary
        cur_abs = data_start_abs + len(brtd_payload)
        pad = align_up(cur_abs, tex_align) - cur_abs
        if pad:
            brtd_payload.extend(b"\x00" * pad)
        new_base_abs = data_start_abs + len(brtd_payload)

        can_convert = (d == 1 and t["samples"] <= 1 and hi in BNTX_FMT_INFO)
        orig_base = mip_offs[0] if mip_offs else data_start_abs
        orig_blob = bntx[orig_base : min(rlt_off, orig_base + img_sz)]

        if not can_convert or (not t["needs_tc"] and not t["is_oversized"] and not t["needs_eye_rgba8"] and not t["needs_deswz"]):
            # Copy raw blob verbatim and shift mip_offs by delta
            delta = new_base_abs - orig_base
            brtd_payload.extend(orig_blob)
            for m in range(mip_cnt):
                struct.pack_into("<Q", sec0, t["ptrs_off"] + m * 8, mip_offs[m] + delta)
            stats["textures_passthrough"] += 1
            continue

        layer_stride = img_sz // arr_len if arr_len > 1 else img_sz

        if t["needs_tc"] or t["is_oversized"] or t["needs_eye_rgba8"]:
            # Decode level 0 for every layer, choose Wii U BC format, resize + build straight-alpha mips
            layer_images: list[Image.Image] = []
            decode_ok = True
            for layer in range(arr_len):
                l_start = orig_base + layer * layer_stride
                if mip_cnt > 1:
                    l_end = min(rlt_off, l_start + (mip_offs[1] - orig_base))
                else:
                    l_end = min(rlt_off, l_start + layer_stride)
                raw_lvl0 = bntx[l_start:l_end]
                rgba_bytes = decoder.decode_rgba(fmt, w, h, tile_mode, bh_log2, raw_lvl0)
                if rgba_bytes is None or len(rgba_bytes) != w * h * 4:
                    decode_ok = False
                    break
                layer_images.append(Image.frombytes("RGBA", (w, h), rgba_bytes))

            if not decode_ok:
                delta = new_base_abs - orig_base
                brtd_payload.extend(orig_blob)
                for m in range(mip_cnt):
                    struct.pack_into("<Q", sec0, t["ptrs_off"] + m * 8, mip_offs[m] + delta)
                stats["textures_passthrough"] += 1
                continue

            # Select optimal Wii U GX2-native target format
            if t["needs_eye_rgba8"]:
                # Lossless 128x64 RGBA8_SRGB eliminates 4x4 BC1/BC3 RGB565 olive-green rim artifacts
                # while keeping ~44 KiB/tex (smaller than Switch 256x128 BC7!).
                target_hi = 0x0B  # RGBA8
                target_lo = 0x06 if lo == 0x06 else 0x01
                stats["textures_transcoded"] += 1
            elif t["needs_tc"]:
                if is_normal_name(t["name"]):
                    target_hi = 0x1E  # BC5 UNORM
                    target_lo = 0x01
                else:
                    # Inspect alpha across all layers: opaque -> BC1 (half VRAM!), alpha -> BC3
                    has_alpha = False
                    for im in layer_images:
                        a_min, _ = im.getchannel("A").getextrema()
                        if a_min < 255:
                            has_alpha = True
                            break
                    target_hi = 0x1C if has_alpha else 0x1A
                    target_lo = 0x06 if lo == 0x06 else 0x01
                stats["textures_transcoded"] += 1
            else:
                # Oversized native Wii U texture: preserve format family (BC1/BC3/BC4/BC5/RGBA8/R8/RG8)
                target_hi = hi if hi in (0x1A, 0x1C, 0x1D, 0x1E, 0x0B, 0x02, 0x09) else 0x1C
                # RC-6: Preserve exact subformat (including BC5_SNORM 0x1E02 & BC4_SNORM 0x1D02)
                target_lo = lo
                stats["textures_downscaled"] += 1

            new_fmt = (target_hi << 8) | target_lo
            all_layers_mips: list[list[bytes]] = []
            nw, nh = w, h
            if target_hi == 0x0B and is_eye_alb_name(t["name"]):
                tex_max_dim = min(max_dim, 128) if max_dim > 0 else 128
            else:
                tex_max_dim = t["eff_max_dim"]
            for im in layer_images:
                mips_bytes, nw, nh = build_linear_mipchain(im, target_hi, mip_cnt, tex_max_dim, target_lo=target_lo)
                all_layers_mips.append(mips_bytes)

            new_mip_cnt = len(all_layers_mips[0])
            # Pack layers sequentially; record level offsets from layer 0 (standard BNTX layout)
            new_mip_abs: list[int] = []
            layer_total = 0
            for layer_idx, mips_bytes in enumerate(all_layers_mips):
                l_start_len = len(brtd_payload)
                for m_idx, mb in enumerate(mips_bytes):
                    # Align each mip inside layer to 64 bytes
                    cur_rel = len(brtd_payload) - l_start_len
                    mpad = align_up(cur_rel, 64) - cur_rel
                    if mpad:
                        brtd_payload.extend(b"\x00" * mpad)
                    if layer_idx == 0:
                        new_mip_abs.append(data_start_abs + len(brtd_payload))
                    brtd_payload.extend(mb)
                if arr_len > 1:
                    # Pad each array layer to 512 bytes for uniform layer stride
                    cur_lsz = len(brtd_payload) - l_start_len
                    lpad = align_up(cur_lsz, 512) - cur_lsz
                    if lpad:
                        brtd_payload.extend(b"\x00" * lpad)
                if layer_idx == 0:
                    layer_total = len(brtd_payload) - l_start_len

            new_img_sz = len(brtd_payload) - (new_base_abs - data_start_abs)
            new_flags = t["flags"] | WIIU_BRTI_FLAG
            # Update BRTI header fields
            struct.pack_into("<BBHHHIII", sec0, boff + 0x10,
                             new_flags, t["dim"], 1, 0, new_mip_cnt, t["samples"], new_fmt, t["access_flags"])
            struct.pack_into("<IIIII", sec0, boff + 0x24, nw, nh, d, arr_len, 0)
            struct.pack_into("<II", sec0, boff + 0x50, new_img_sz, 512)
            # Update all orig mip_offs slots (trailing slots point to last valid mip so _RLT stays valid)
            for m in range(mip_cnt):
                val = new_mip_abs[m] if m < new_mip_cnt else new_mip_abs[-1]
                struct.pack_into("<Q", sec0, t["ptrs_off"] + m * 8, val)
        else:
            # Native Wii U format <= max_dim: pure-C Tegra deswizzle to linear (tile_mode=1)
            new_mip_abs = []
            deswz_ok = True
            layer_chunks = []
            for layer in range(arr_len):
                l_base = orig_base + layer * layer_stride
                cw, ch = w, h
                m_list = []
                for m in range(mip_cnt):
                    m_rel = mip_offs[m] - orig_base
                    m_next_rel = (mip_offs[m + 1] - orig_base) if (m + 1 < mip_cnt) else layer_stride
                    raw_m = bntx[l_base + m_rel : min(rlt_off, l_base + m_next_rel)]
                    lin_m = decoder.deswizzle(fmt, cw, ch, tile_mode, bh_log2, raw_m)
                    if lin_m is None:
                        deswz_ok = False
                        break
                    m_list.append(lin_m)
                    cw = max(1, cw // 2)
                    ch = max(1, ch // 2)
                if not deswz_ok:
                    break
                layer_chunks.append(m_list)

            if not deswz_ok:
                delta = new_base_abs - orig_base
                brtd_payload.extend(orig_blob)
                for m in range(mip_cnt):
                    struct.pack_into("<Q", sec0, t["ptrs_off"] + m * 8, mip_offs[m] + delta)
                stats["textures_passthrough"] += 1
                continue

            for layer_idx, m_list in enumerate(layer_chunks):
                l_start_len = len(brtd_payload)
                for mb in m_list:
                    cur_rel = len(brtd_payload) - l_start_len
                    mpad = align_up(cur_rel, 64) - cur_rel
                    if mpad:
                        brtd_payload.extend(b"\x00" * mpad)
                    if layer_idx == 0:
                        new_mip_abs.append(data_start_abs + len(brtd_payload))
                    brtd_payload.extend(mb)
                if arr_len > 1:
                    cur_lsz = len(brtd_payload) - l_start_len
                    lpad = align_up(cur_lsz, 512) - cur_lsz
                    if lpad:
                        brtd_payload.extend(b"\x00" * lpad)

            new_img_sz = len(brtd_payload) - (new_base_abs - data_start_abs)
            new_flags = t["flags"] | WIIU_BRTI_FLAG
            struct.pack_into("<BBHHHIII", sec0, boff + 0x10,
                             new_flags, t["dim"], 1, 0, mip_cnt, t["samples"], fmt, t["access_flags"])
            struct.pack_into("<I", sec0, boff + 0x34, 0)  # bh_log2 = 0
            struct.pack_into("<II", sec0, boff + 0x50, new_img_sz, 512)
            for m in range(mip_cnt):
                struct.pack_into("<Q", sec0, t["ptrs_off"] + m * 8, new_mip_abs[m])
            stats["textures_deswizzled"] += 1

    # Align BRTD end to 0x1000 before _RLT (matches Nintendo Switch BNTX spec)
    end_abs = data_start_abs + len(brtd_payload)
    rlt_pad = align_up(end_abs, 0x1000) - end_abs
    if rlt_pad:
        brtd_payload.extend(b"\x00" * rlt_pad)

    new_brtd_sz = 16 + len(brtd_payload)
    new_rlt_off = data_blk_off + new_brtd_sz
    brtd_hdr = struct.pack("<4sIQ", b"BRTD", 0, new_brtd_sz)

    # Relocate _RLT tail block: update _RLT.pos and sec[1].sz
    rlt_tail = bytearray(bntx[rlt_off:orig_fsize])
    if len(rlt_tail) >= 16 + 2 * 24:
        struct.pack_into("<I", rlt_tail, 4, new_rlt_off)
        sec_cnt = struct.unpack_from("<I", rlt_tail, 8)[0]
        for s in range(sec_cnt):
            soff = 16 + s * 24
            s_pos = struct.unpack_from("<I", rlt_tail, soff + 8)[0]
            if s_pos == data_blk_off:
                struct.pack_into("<I", rlt_tail, soff + 12, new_brtd_sz)

    new_fsize = new_rlt_off + len(rlt_tail)
    struct.pack_into("<II", sec0, 0x18, new_rlt_off, new_fsize)

    return bytes(sec0) + brtd_hdr + bytes(brtd_payload) + bytes(rlt_tail), True


def process_fres(
    fres: bytes,
    decoder: TexDecodeWorker,
    max_dim: int,
    deswizzle_all: bool,
    stats: dict,
    rel_path: str = "",
) -> tuple[bytes, bool]:
    """Rewrite embedded BNTX inside a Switch BFRES v9 file while keeping FRES _RLT 100% valid."""
    if len(fres) < 0x100 or fres[:8] != b"FRES    ":
        return fres, False

    rlt_off = struct.unpack_from("<I", fres, 0x18)[0]
    orig_fsize = struct.unpack_from("<I", fres, 0x1C)[0]
    emb_off = struct.unpack_from("<Q", fres, 0xB8)[0]
    emb_cnt = struct.unpack_from("<H", fres, 0xEC)[0]

    if emb_cnt == 0 or emb_cnt > 64 or emb_off == 0 or emb_off + emb_cnt * 16 > len(fres):
        return fres, False

    # Find embedded BNTX entry
    bntx_idx = -1
    bntx_off = 0
    bntx_sz = 0
    for i in range(emb_cnt):
        e_off, e_sz = struct.unpack_from("<QQ", fres, emb_off + i * 16)
        if 0 < e_off < len(fres) - 8 and fres[e_off : e_off + 8] == b"BNTX\x00\x00\x00\x00":
            bntx_idx = i
            bntx_off = e_off
            bntx_sz = e_sz
            break

    if bntx_idx < 0:
        return fres, False

    orig_bntx = fres[bntx_off : bntx_off + bntx_sz]
    new_bntx, changed = process_bntx(orig_bntx, decoder, max_dim, deswizzle_all, stats, rel_path=rel_path)
    if not changed:
        return fres, False

    # Check if BNTX sits in the last FRES _RLT section right before _RLT
    if rlt_off + 16 > len(fres) or fres[rlt_off : rlt_off + 4] != b"_RLT":
        return fres, False
    sec_cnt = struct.unpack_from("<I", fres, rlt_off + 8)[0]
    last_sec_idx = -1
    last_sec_sz = 0
    for s in range(sec_cnt):
        soff = rlt_off + 16 + s * 24
        s_pos, s_sz = struct.unpack_from("<II", fres, soff + 8)
        if s_pos == bntx_off and s_pos + s_sz == rlt_off:
            last_sec_idx = s
            last_sec_sz = s_sz
            break

    if last_sec_idx >= 0:
        # We can safely shrink OR grow the last section right before _RLT!
        new_sec_sz = align_up(len(new_bntx), 0x1000)
        new_rlt_off = bntx_off + new_sec_sz
        head = bytearray(fres[:bntx_off])
        struct.pack_into("<Q", head, emb_off + bntx_idx * 16 + 8, len(new_bntx))
        rlt_tail = bytearray(fres[rlt_off:orig_fsize])
        struct.pack_into("<I", rlt_tail, 4, new_rlt_off)
        struct.pack_into("<I", rlt_tail, 16 + last_sec_idx * 24 + 12, new_sec_sz)
        new_fsize = new_rlt_off + len(rlt_tail)
        struct.pack_into("<II", head, 0x18, new_rlt_off, new_fsize)
        pad = b"\x00" * (new_sec_sz - len(new_bntx))
        return bytes(head) + new_bntx + pad + bytes(rlt_tail), True

    # Non-tail embedded BNTX: only safe in-place when <= orig_bntx size
    if len(new_bntx) <= bntx_sz:
        out = bytearray(fres)
        out[bntx_off : bntx_off + len(new_bntx)] = new_bntx
        out[bntx_off + len(new_bntx) : bntx_off + bntx_sz] = b"\x00" * (bntx_sz - len(new_bntx))
        struct.pack_into("<Q", out, emb_off + bntx_idx * 16 + 8, len(new_bntx))
        return bytes(out), True

    # Fallback: retry with stricter cap so it fits in-place
    if max_dim > 128:
        new_bntx2, ch2 = process_bntx(orig_bntx, decoder, max_dim // 2, deswizzle_all, stats, rel_path=rel_path)
        if ch2 and len(new_bntx2) <= bntx_sz:
            out = bytearray(fres)
            out[bntx_off : bntx_off + len(new_bntx2)] = new_bntx2
            out[bntx_off + len(new_bntx2) : bntx_off + bntx_sz] = b"\x00" * (bntx_sz - len(new_bntx2))
            struct.pack_into("<Q", out, emb_off + bntx_idx * 16 + 8, len(new_bntx2))
            return bytes(out), True

    return fres, False


def process_sarc(
    sarc: bytes,
    decoder: TexDecodeWorker,
    max_dim: int,
    deswizzle_all: bool,
    stats: dict,
    rel_path: str = "",
) -> tuple[bytes, bool]:
    """Recursively process all children inside a Nintendo SARC archive and repack cleanly."""
    if len(sarc) < 0x20 or sarc[:4] != b"SARC":
        return sarc, False
    hdr_len, bom, fsize, data_off, ver = struct.unpack_from("<HHIIH", sarc, 4)
    if bom != 0xFEFF:
        return sarc, False
    sfat_magic, sfat_hdr, node_cnt, hash_key = struct.unpack_from("<4sHHI", sarc, hdr_len)
    if sfat_magic != b"SFAT":
        return sarc, False
    sfnt_off = hdr_len + sfat_hdr + node_cnt * 16

    entries = []
    any_changed = False
    for i in range(node_cnt):
        nhash, attr, start, end = struct.unpack_from("<IIII", sarc, hdr_len + sfat_hdr + i * 16)
        has_name = bool(attr >> 24)
        name = ""
        if has_name:
            noff = (attr & 0xFFFFFF) * 4
            name_end = sarc.index(0, sfnt_off + 8 + noff)
            name = sarc[sfnt_off + 8 + noff : name_end].decode("utf-8", errors="replace")
        child = sarc[data_off + start : data_off + end]
        new_child, ch = process_payload(child, decoder, max_dim, deswizzle_all, stats, rel_path=rel_path)
        if ch:
            any_changed = True
        entries.append((nhash, attr, name, new_child, start))

    if not any_changed:
        return sarc, False

    # Preserve SARC header + SFAT + SFNT prefix, rebuild data region with GPU-safe alignment
    prefix = bytearray(sarc[:data_off])
    data_buf = bytearray()
    for i, (nhash, attr, name, payload, orig_start) in enumerate(entries):
        if payload[:8] in (b"FRES    ", b"BNTX\x00\x00\x00\x00") or name.endswith((".bfres", ".bntx")):
            al = 0x1000
        elif payload[:4] == b"SARC":
            al = 0x1000
        else:
            al = 0x80
        cur_abs = data_off + len(data_buf)
        pad = align_up(cur_abs, al) - cur_abs
        if pad:
            data_buf.extend(b"\x00" * pad)
        new_start = len(data_buf)
        data_buf.extend(payload)
        new_end = len(data_buf)
        struct.pack_into("<IIII", prefix, hdr_len + sfat_hdr + i * 16, nhash, attr, new_start, new_end)

    new_total = data_off + len(data_buf)
    struct.pack_into("<I", prefix, 8, new_total)
    return bytes(prefix) + bytes(data_buf), True


def process_embedded_bntx_inplace(
    blob: bytes,
    decoder: TexDecodeWorker,
    max_dim: int,
    deswizzle_all: bool,
    stats: dict,
    rel_path: str = "",
) -> tuple[bytes, bool]:
    """Rewrite embedded BNTX block(s) inside VFXB/FFNT/other Switch containers in-place."""
    if len(blob) < 0x50 or b"BNTX\x00\x00\x00\x00" not in blob:
        return blob, False
    out = bytearray(blob)
    any_changed = False
    pos = 0
    while True:
        bi = out.find(b"BNTX\x00\x00\x00\x00", pos)
        if bi < 0:
            break
        orig_sz = struct.unpack_from("<I", out, bi + 0x1C)[0]
        if orig_sz < 0x50 or bi + orig_sz > len(out):
            pos = bi + 8
            continue
        orig_bntx = bytes(out[bi : bi + orig_sz])
        cap = max_dim
        new_bntx, changed = process_bntx(orig_bntx, decoder, cap, deswizzle_all, stats, rel_path=rel_path)
        while changed and len(new_bntx) > orig_sz and cap > 64:
            cap //= 2
            new_bntx, changed = process_bntx(orig_bntx, decoder, cap, deswizzle_all, stats, rel_path=rel_path)
        if changed and len(new_bntx) <= orig_sz:
            out[bi : bi + len(new_bntx)] = new_bntx
            if len(new_bntx) < orig_sz:
                out[bi + len(new_bntx) : bi + orig_sz] = b"\x00" * (orig_sz - len(new_bntx))
            any_changed = True
        pos = bi + orig_sz
    return bytes(out), any_changed


def process_payload(
    buf: bytes,
    decoder: TexDecodeWorker,
    max_dim: int,
    deswizzle_all: bool,
    stats: dict,
    rel_path: str = "",
) -> tuple[bytes, bool]:
    if len(buf) < 16:
        return buf, False
    magic4 = buf[:4]
    if magic4 == b"SARC":
        return process_sarc(buf, decoder, max_dim, deswizzle_all, stats, rel_path=rel_path)
    if buf[:8] == b"FRES    ":
        return process_fres(buf, decoder, max_dim, deswizzle_all, stats, rel_path=rel_path)
    if buf[:8] == b"BNTX\x00\x00\x00\x00":
        return process_bntx(buf, decoder, max_dim, deswizzle_all, stats, rel_path=rel_path)
    if magic4 in (b"VFXB", b"FFNT") or b"BNTX\x00\x00\x00\x00" in buf:
        return process_embedded_bntx_inplace(buf, decoder, max_dim, deswizzle_all, stats, rel_path=rel_path)
    return buf, False


def _worker_convert_chunk(
    items: list[tuple[str, str, str]],
    max_dim: int,
    deswizzle_all: bool,
    lz4_hc: bool,
) -> dict:
    """ProcessPoolExecutor worker: keeps one persistent `texdecode_cli --batch` pipe."""
    dctx = zstandard.ZstdDecompressor()
    decoder = TexDecodeWorker(TEXDECODE_BIN)
    stats = {
        "files_processed": 0,
        "files_repacked_wlz4": 0,
        "files_copied": 0,
        "files_errors": 0,
        "textures_total": 0,
        "textures_transcoded": 0,
        "textures_downscaled": 0,
        "textures_deswizzled": 0,
        "textures_passthrough": 0,
        "in_bytes": 0,
        "out_bytes": 0,
        "uncomp_in_bytes": 0,
        "uncomp_out_bytes": 0,
        "rstb_updates": {},  # rel_no_ext -> new_uncomp_size
        "errors": [],
    }
    try:
        for src_s, dst_s, rel_posix in items:
            src = Path(src_s)
            dst = Path(dst_s)
            dst.parent.mkdir(parents=True, exist_ok=True)
            stats["files_processed"] += 1
            try:
                raw = src.read_bytes()
                stats["in_bytes"] += len(raw)

                if src.suffix == ".zs":
                    dec = dctx.decompress(raw)
                    stats["uncomp_in_bytes"] += len(dec)
                    new_dec, _ = process_payload(dec, decoder, max_dim, deswizzle_all, stats, rel_path=rel_posix)
                    stats["uncomp_out_bytes"] += len(new_dec)
                    out_bytes = pack_wlz4(new_dec, high_compression=lz4_hc)
                    dst.write_bytes(out_bytes)
                    stats["out_bytes"] += len(out_bytes)
                    stats["files_repacked_wlz4"] += 1
                    rstb_key = rel_posix[:-3]  # strip .zs
                    stats["rstb_updates"][rstb_key] = len(new_dec)

                elif src.suffix == ".szs" and raw[:4] == b"Yaz0":
                    dec = yaz0_decompress(raw)
                    stats["uncomp_in_bytes"] += len(dec)
                    new_dec, _ = process_payload(dec, decoder, max_dim, deswizzle_all, stats, rel_path=rel_posix)
                    stats["uncomp_out_bytes"] += len(new_dec)
                    out_bytes = pack_wlz4(new_dec, high_compression=lz4_hc)
                    dst.write_bytes(out_bytes)
                    stats["out_bytes"] += len(out_bytes)
                    stats["files_repacked_wlz4"] += 1
                    rstb_key = rel_posix[:-4]  # strip .szs
                    stats["rstb_updates"][rstb_key] = len(new_dec)

                elif src.suffix in (".bntx", ".bfres"):
                    stats["uncomp_in_bytes"] += len(raw)
                    new_dec, _ = process_payload(raw, decoder, max_dim, deswizzle_all, stats, rel_path=rel_posix)
                    stats["uncomp_out_bytes"] += len(new_dec)
                    dst.write_bytes(new_dec)
                    stats["out_bytes"] += len(new_dec)
                    stats["files_copied"] += 1
                    stats["rstb_updates"][rel_posix] = len(new_dec)

                else:
                    shutil.copy2(src, dst)
                    stats["out_bytes"] += len(raw)
                    stats["files_copied"] += 1
            except Exception as exc:
                stats["files_errors"] += 1
                if len(stats["errors"]) < 20:
                    stats["errors"].append(f"{rel_posix}: {exc}")
    finally:
        decoder.close()
    return stats


def update_rstb(src_rstb: Path, dst_rstb: Path, size_updates: dict[str, int]) -> int:
    """Update ACNH System/Resource/ResourceSizeTable.srsizetable (Yaz0-compressed RSTB) with new sizes."""
    if not src_rstb.is_file():
        return 0
    raw_in = src_rstb.read_bytes()
    rstb = bytearray(yaz0_decompress(raw_in) if raw_in[:4] == b"Yaz0" else raw_in)
    if len(rstb) < 12 or rstb[:4] != b"RSTB":
        shutil.copy2(src_rstb, dst_rstb)
        return 0

    crc_cnt, name_cnt = struct.unpack_from("<II", rstb, 4)
    # Build crc32 -> entry_offset index
    crc_to_off: dict[int, int] = {}
    for i in range(crc_cnt):
        off = 12 + i * 8
        c = struct.unpack_from("<I", rstb, off)[0]
        crc_to_off[c] = off

    updated = 0
    for key, new_uncomp in size_updates.items():
        c = zlib.crc32(key.encode("utf-8")) & 0xFFFFFFFF
        off = crc_to_off.get(c)
        if off is not None:
            old_sz = struct.unpack_from("<I", rstb, off + 4)[0]
            # ACNH RSTB entries include nn::g3d/ResModel runtime object overhead on top of file size;
            # never shrink below old_sz unless explicitly stripped, and always grow when BC3/linear expands payload.
            padded = align_up(new_uncomp + 16384, 32)
            new_val = max(old_sz, padded)
            struct.pack_into("<I", rstb, off + 4, new_val)
            updated += 1

    dst_rstb.parent.mkdir(parents=True, exist_ok=True)
    # Keep ResourceSizeTable.srsizetable as valid Yaz0 so native sead Yaz0 reader parses it directly
    dst_rstb.write_bytes(yaz0_compress_store(bytes(rstb)))
    return updated


def collect_romfs_files(
    romfs: Path,
    limit: int,
    include_dirs: list[str] | None,
    file_list: Path | None = None,
) -> list[Path]:
    all_files: list[Path] = []
    skip_names = {".DS_Store", "OpeningMovie.webm", "ResourceSizeTable.srsizetable"}

    if file_list is not None:
        seen = set()
        for raw_line in file_list.read_text(encoding="utf-8").splitlines():
            rel = raw_line.strip()
            if not rel or rel.startswith("#"):
                continue
            p = romfs / rel
            if p.is_file() and p.name not in skip_names and not p.name.startswith("._") and p not in seen:
                seen.add(p)
                all_files.append(p)
        return all_files[:limit] if limit > 0 else all_files

    if include_dirs:
        roots = [romfs / d for d in include_dirs if (romfs / d).exists()]
    else:
        roots = [romfs]

    for root in roots:
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name in skip_names or p.name.startswith("._"):
                continue
            all_files.append(p)

    if limit > 0 and len(all_files) > limit:
        # When testing with --limit N, pick a representative mix of Layout (ASTC/BC7) + Model (FRES/BC1-5/BC7) + Font!
        by_cat: dict[str, list[Path]] = {"Layout": [], "Font": [], "Model": [], "Effect": [], "Other": []}
        for p in all_files:
            top = p.relative_to(romfs).parts[0]
            by_cat[top if top in by_cat else "Other"].append(p)
        picked: list[Path] = []
        # Reserve ~40% Layout (rich in ASTC 4x4/6x6/8x8 & BC7!), ~40% Model (FRES + BNTX), ~10% Font, ~10% Effect/Other
        quotas = [
            ("Layout", max(1, int(limit * 0.40))),
            ("Model",  max(1, int(limit * 0.40))),
            ("Font",   max(1, int(limit * 0.10))),
            ("Effect", max(1, int(limit * 0.04))),
            ("Other",  limit),
        ]
        for cat, q in quotas:
            need = min(q, limit - len(picked))
            if need <= 0:
                break
            pool = by_cat[cat]
            if len(pool) <= need:
                picked.extend(pool)
            else:
                step = len(pool) / float(need)
                picked.extend(pool[int(i * step)] for i in range(need))
        return picked[:limit]

    return all_files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--romfs", type=Path, default=DEFAULT_ROMFS)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--max-dim", type=int, default=512, help="Max Wii U texture width/height (default 512)")
    ap.add_argument("--limit", type=int, default=0, help="Limit total files processed for fast test runs (0=full RomFS)")
    ap.add_argument("--dirs", nargs="*", default=None, help="Optional subdirectories to restrict conversion to")
    ap.add_argument("--file-list", type=Path, default=None, help="Optional file containing relative RomFS paths to convert")
    ap.add_argument("--incremental-rstb", action="store_true", help="Merge RSTB updates into existing output RSTB if present")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    ap.add_argument("--no-deswizzle-native", action="store_true", help="Leave native Wii U BC1-BC5 textures Tegra-swizzled")
    ap.add_argument("--lz4-hc", action="store_true", help="Use LZ4-HC level 9 (smaller files, slower offline build)")
    ap.add_argument("--report", type=Path, default=None, help="Write JSON summary report")
    args = ap.parse_args()

    if not TEXDECODE_BIN.is_file():
        sys.exit(f"Missing compiled native helper {TEXDECODE_BIN}. Compile texdecode_cli.c first!")

    romfs = args.romfs.resolve()
    out_dir = args.out.resolve()
    if not romfs.is_dir():
        sys.exit(f"RomFS directory not found: {romfs}")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = collect_romfs_files(romfs, args.limit, args.dirs, args.file_list)
    t0 = time.monotonic()
    print(
        f"[convert] Converting {len(files)} RomFS files -> {out_dir} "
        f"(max_dim={args.max_dim}, workers={args.workers}, deswizzle_all={not args.no_deswizzle_native}) ...",
        flush=True,
    )

    work_items = [
        (str(p), str(out_dir / p.relative_to(romfs)), p.relative_to(romfs).as_posix())
        for p in files
    ]
    n_workers = max(1, min(args.workers, len(work_items)))
    chunks = [work_items[i::n_workers] for i in range(n_workers)]

    agg = {
        "files_processed": 0,
        "files_repacked_wlz4": 0,
        "files_copied": 0,
        "files_errors": 0,
        "textures_total": 0,
        "textures_transcoded": 0,
        "textures_downscaled": 0,
        "textures_deswizzled": 0,
        "textures_passthrough": 0,
        "in_bytes": 0,
        "out_bytes": 0,
        "uncomp_in_bytes": 0,
        "uncomp_out_bytes": 0,
        "errors": [],
    }
    rstb_updates: dict[str, int] = {}

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [
            ex.submit(_worker_convert_chunk, ch, args.max_dim, not args.no_deswizzle_native, args.lz4_hc)
            for ch in chunks if ch
        ]
        for fut in as_completed(futs):
            r = fut.result()
            for k in (
                "files_processed", "files_repacked_wlz4", "files_copied", "files_errors",
                "textures_total", "textures_transcoded", "textures_downscaled",
                "textures_deswizzled", "textures_passthrough",
                "in_bytes", "out_bytes", "uncomp_in_bytes", "uncomp_out_bytes",
            ):
                agg[k] += r[k]
            agg["errors"].extend(r["errors"])
            rstb_updates.update(r["rstb_updates"])

    # Update ResourceSizeTable.srsizetable
    rstb_src = romfs / "System/Resource/ResourceSizeTable.srsizetable"
    rstb_dst = out_dir / "System/Resource/ResourceSizeTable.srsizetable"
    rstb_base = rstb_dst if (args.incremental_rstb and rstb_dst.is_file()) else rstb_src
    rstb_n = update_rstb(rstb_base, rstb_dst, rstb_updates)

    dt = time.monotonic() - t0
    agg["rstb_updated_entries"] = rstb_n
    agg["elapsed_sec"] = round(dt, 2)
    ratio = (agg["out_bytes"] / agg["uncomp_out_bytes"]) if agg["uncomp_out_bytes"] else 0.0

    print("\n=== RomFS Wii U Conversion Summary ===")
    print(f"Elapsed          : {dt:.2f}s ({agg['files_processed']/max(0.01,dt):.1f} files/s)")
    print(f"Files processed  : {agg['files_processed']} (WLZ4 repacked: {agg['files_repacked_wlz4']}, copied: {agg['files_copied']}, errors: {agg['files_errors']})")
    print(f"Textures seen    : {agg['textures_total']} (ASTC/BC7 transcoded: {agg['textures_transcoded']}, downscaled: {agg['textures_downscaled']}, deswizzled: {agg['textures_deswizzled']}, passthrough: {agg['textures_passthrough']})")
    print(f"Uncompressed B   : {agg['uncomp_in_bytes']/1048576:.2f} MiB -> {agg['uncomp_out_bytes']/1048576:.2f} MiB")
    print(f"Compressed B     : {agg['in_bytes']/1048576:.2f} MiB (Zstd/Yaz0) -> {agg['out_bytes']/1048576:.2f} MiB (WLZ4, {ratio*100:.1f}% of uncomp)")
    print(f"RSTB updated     : {rstb_n} entries -> {rstb_dst}")
    if agg["errors"]:
        print(f"Errors (first 5) : {agg['errors'][:5]}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")

    if agg["files_errors"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
