#!/usr/bin/env python3
"""Fast zero-recompression BNTX mip-0 halving + exact delta-based RSTB sync for Wii U RomFS.

For every already-linear (tile_mode==1) Wii U texture in Model/ and Effect/ with
max(w, h) >= --min-dim (default 256) and mip_cnt >= 2, drops mip 0 cleanly by slicing
existing precomputed mips 1..N-1 (zero decode/re-encode -> ~40-60s across all 3.6 GiB
of Model/ on 14 cores!) and updates BRTI headers, BRTD offsets, BNTX _RLT, FRES _RLT,
and SARC tables.

Then recalculates System/Resource/ResourceSizeTable.srsizetable (RSTB) across the
entire RomFS using exact header-only uncompressed size deltas against the original
Switch RomFS, eliminating 2x-8x stale Switch 1080p over-allocations in ares::ResourceMgr!
"""
import argparse
import os
import shutil
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import lz4.block
import zstandard

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SWITCH_GAME_DIR = Path(os.environ.get("SWITCH_GAME_DIR", str(REPO_ROOT / "game")))
DEFAULT_ORIG_ROMFS = Path(os.environ.get("SWITCH_ROMFS_DIR", str(SWITCH_GAME_DIR / "romfs")))
DEFAULT_WIIU_ROMFS = REPO_ROOT / "build/romfs_wiiu"
DEFAULT_TITLE_ROMFS = REPO_ROOT / "build/title/content/romfs_wiiu"

# Block-compressed BNTX format high bytes (require width >= 4, height >= 4)
BC_FORMATS_HI = {0x1A, 0x1B, 0x1C, 0x1D, 0x1E}


def is_eye_alb_name(name: str) -> bool:
    """Protect character eye albedo (mEye_Alb.*) from mip-0 halving."""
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


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def load_wlz4(raw: bytes) -> bytes:
    if len(raw) >= 8 and raw[:4] == b"WLZ4":
        orig = struct.unpack_from(">I", raw, 4)[0]
        return lz4.block.decompress(raw[8:], uncompressed_size=orig)
    return raw


def pack_wlz4(data: bytes) -> bytes:
    comp = lz4.block.compress(data, store_size=False)
    return b"WLZ4" + struct.pack(">I", len(data)) + comp


def yaz0_decompress(src: bytes) -> bytes:
    if len(src) < 16 or src[:4] != b"Yaz0":
        return src
    uncomp_sz = struct.unpack_from(">I", src, 4)[0]
    out = bytearray(uncomp_sz)
    sp = 16
    dp = 0
    src_len = len(src)
    while dp < uncomp_sz and sp < src_len:
        code = src[sp]
        sp += 1
        for bit in range(8):
            if dp >= uncomp_sz or sp >= src_len:
                break
            if code & (0x80 >> bit):
                out[dp] = src[sp]
                dp += 1
                sp += 1
            else:
                if sp + 1 >= src_len:
                    break
                b1 = src[sp]
                b2 = src[sp + 1]
                sp += 2
                dist = ((b1 & 0x0F) << 8) | b2
                copy_src = dp - (dist + 1)
                n = b1 >> 4
                if n == 0:
                    if sp >= src_len:
                        break
                    n = src[sp] + 0x12
                    sp += 1
                else:
                    n += 2
                for _ in range(n):
                    if dp >= uncomp_sz:
                        break
                    out[dp] = out[copy_src]
                    dp += 1
                    copy_src += 1
    return bytes(out)


def yaz0_compress_store(data: bytes) -> bytes:
    out = bytearray()
    out.extend(b"Yaz0")
    out.extend(struct.pack(">III", len(data), 0, 0))
    n = len(data)
    pos = 0
    while pos < n:
        out.append(0xFF)
        end = min(pos + 8, n)
        out.extend(data[pos:end])
        pos = end
    return bytes(out)


def drop_mip0_bntx(bntx: bytes, min_dim: int, stats: dict, rel_path: str = "") -> tuple[bytes, bool]:
    """Drop mip 0 from eligible linear (tile_mode==1) BNTX textures with zero re-compression."""
    if len(bntx) < 0x50 or bntx[:8] != b"BNTX\x00\x00\x00\x00":
        return bntx, False

    rlt_off = struct.unpack_from("<I", bntx, 0x18)[0]
    orig_fsize = struct.unpack_from("<I", bntx, 0x1C)[0]
    if rlt_off < 0x50 or rlt_off + 16 > len(bntx) or orig_fsize > len(bntx):
        return bntx, False
    if bntx[rlt_off : rlt_off + 4] != b"_RLT":
        return bntx, False

    tex_cnt = struct.unpack_from("<I", bntx, 0x24)[0]
    info_arr_off = struct.unpack_from("<Q", bntx, 0x28)[0]
    data_blk_off = struct.unpack_from("<Q", bntx, 0x30)[0]
    if tex_cnt == 0 or tex_cnt > 4096:
        return bntx, False
    if data_blk_off < 0x40 or data_blk_off + 16 > rlt_off:
        return bntx, False
    if bntx[data_blk_off : data_blk_off + 4] != b"BRTD":
        return bntx, False

    brtis = []
    any_drop = False
    for i in range(tex_cnt):
        boff = struct.unpack_from("<Q", bntx, info_arr_off + i * 8)[0]
        if boff + 0x78 > data_blk_off or bntx[boff : boff + 4] != b"BRTI":
            return bntx, False
        flags, dim, tile_mode, swizzle, mip_cnt, samples, fmt, access_flags = struct.unpack_from(
            "<BBHHHIII", bntx, boff + 0x10
        )
        w, h, d, arr_len, bh_log2 = struct.unpack_from("<IIIII", bntx, boff + 0x24)
        img_sz, align = struct.unpack_from("<II", bntx, boff + 0x50)
        name_off = struct.unpack_from("<Q", bntx, boff + 0x60)[0]
        ptrs_off = struct.unpack_from("<Q", bntx, boff + 0x70)[0]
        tname = ""
        if 0 < name_off + 2 < data_blk_off:
            nlen = struct.unpack_from("<H", bntx, name_off)[0]
            if name_off + 2 + nlen <= data_blk_off:
                tname = bntx[name_off + 2 : name_off + 2 + nlen].decode("utf-8", errors="replace")
        if mip_cnt == 0 or mip_cnt > 16 or ptrs_off + mip_cnt * 8 > data_blk_off:
            return bntx, False
        mip_offs = [struct.unpack_from("<Q", bntx, ptrs_off + m * 8)[0] for m in range(mip_cnt)]
        hi = (fmt >> 8) & 0xFFFF

        hr_max_dim = highres_tex_max_dim(rel_path, tname)
        is_highres_exempt = hr_max_dim is not None and max(w, h) <= hr_max_dim

        can_drop = False
        if (
            tile_mode == 1
            and d == 1
            and samples <= 1
            and arr_len >= 1
            and max(w, h) >= min_dim
            and mip_cnt >= 2
            and not is_eye_alb_name(tname)
            and not is_highres_exempt
        ):
            nw = max(1, w // 2)
            nh = max(1, h // 2)
            dims_ok = (nw >= 4 and nh >= 4) if (hi in BC_FORMATS_HI) else (nw >= 1 and nh >= 1)
            layer_stride = img_sz // arr_len if arr_len > 1 else img_sz
            # Verify mip offsets are strictly increasing and inside layer_stride
            orig_base = mip_offs[0]
            offs_ok = (
                orig_base >= data_blk_off + 16
                and orig_base + img_sz <= rlt_off
                and mip_offs[1] > orig_base
                and all(mip_offs[m + 1] > mip_offs[m] for m in range(mip_cnt - 1))
                and (mip_offs[-1] - orig_base) < layer_stride
                and (arr_len == 1 or img_sz % arr_len == 0)
            )
            if dims_ok and offs_ok:
                can_drop = True
                any_drop = True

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
                "ptrs_off": ptrs_off,
                "mip_offs": mip_offs,
                "can_drop": can_drop,
            }
        )

    if not any_drop:
        return bntx, False

    sec0 = bytearray(bntx[:data_blk_off])
    brtd_payload = bytearray()
    data_start_abs = data_blk_off + 16

    for t in brtis:
        stats["textures_seen"] += 1
        boff = t["boff"]
        w, h, d, arr_len = t["w"], t["h"], t["d"], t["arr_len"]
        mip_cnt = t["mip_cnt"]
        mip_offs = t["mip_offs"]
        img_sz = t["img_sz"]
        tex_align = max(t["align"], 512)

        cur_abs = data_start_abs + len(brtd_payload)
        pad = align_up(cur_abs, tex_align) - cur_abs
        if pad:
            brtd_payload.extend(b"\x00" * pad)
        new_base_abs = data_start_abs + len(brtd_payload)

        orig_base = mip_offs[0]
        if not t["can_drop"]:
            orig_blob = bntx[orig_base : min(rlt_off, orig_base + img_sz)]
            delta = new_base_abs - orig_base
            brtd_payload.extend(orig_blob)
            for m in range(mip_cnt):
                struct.pack_into("<Q", sec0, t["ptrs_off"] + m * 8, mip_offs[m] + delta)
            stats["textures_kept"] += 1
            continue

        layer_stride = img_sz // arr_len if arr_len > 1 else img_sz
        new_mip_cnt = mip_cnt - 1
        nw = max(1, w // 2)
        nh = max(1, h // 2)
        new_mip_abs: list[int] = []

        for layer_idx in range(arr_len):
            l_orig_base = orig_base + layer_idx * layer_stride
            l_start_len = len(brtd_payload)
            for m in range(1, mip_cnt):
                m_rel = mip_offs[m] - orig_base
                m_next_rel = (mip_offs[m + 1] - orig_base) if (m + 1 < mip_cnt) else layer_stride
                chunk = bntx[l_orig_base + m_rel : l_orig_base + m_next_rel]
                cur_rel = len(brtd_payload) - l_start_len
                mpad = align_up(cur_rel, 64) - cur_rel
                if mpad:
                    brtd_payload.extend(b"\x00" * mpad)
                if layer_idx == 0:
                    new_mip_abs.append(data_start_abs + len(brtd_payload))
                brtd_payload.extend(chunk)
            if arr_len > 1:
                cur_lsz = len(brtd_payload) - l_start_len
                lpad = align_up(cur_lsz, 512) - cur_lsz
                if lpad:
                    brtd_payload.extend(b"\x00" * lpad)

        new_img_sz = len(brtd_payload) - (new_base_abs - data_start_abs)
        assert new_img_sz < img_sz, f"mip0 drop did not shrink: {new_img_sz} >= {img_sz}"
        assert len(new_mip_abs) == new_mip_cnt

        # Update BRTI header: mip_cnt, width, height, img_sz, align
        struct.pack_into("<H", sec0, boff + 0x16, new_mip_cnt)
        struct.pack_into("<II", sec0, boff + 0x24, nw, nh)
        struct.pack_into("<II", sec0, boff + 0x50, new_img_sz, tex_align)
        # Update all orig mip_offs slots (trailing slot points to last valid mip so _RLT stays valid)
        for m in range(mip_cnt):
            val = new_mip_abs[m] if m < new_mip_cnt else new_mip_abs[-1]
            struct.pack_into("<Q", sec0, t["ptrs_off"] + m * 8, val)

        stats["textures_dropped"] += 1
        stats["brtd_bytes_saved"] += img_sz - new_img_sz

    # Align BRTD end to 0x1000 before _RLT
    end_abs = data_start_abs + len(brtd_payload)
    rlt_pad = align_up(end_abs, 0x1000) - end_abs
    if rlt_pad:
        brtd_payload.extend(b"\x00" * rlt_pad)

    new_brtd_sz = 16 + len(brtd_payload)
    new_rlt_off = data_blk_off + new_brtd_sz
    brtd_hdr = struct.pack("<4sIQ", b"BRTD", 0, new_brtd_sz)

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

    out = bytes(sec0) + brtd_hdr + bytes(brtd_payload) + bytes(rlt_tail)
    # Self-verify BNTX header & _RLT integrity
    assert len(out) == new_fsize
    assert out[new_rlt_off : new_rlt_off + 4] == b"_RLT"
    assert struct.unpack_from("<I", out, new_rlt_off + 4)[0] == new_rlt_off
    return out, True


def process_fres(fres: bytes, min_dim: int, stats: dict, rel_path: str = "") -> tuple[bytes, bool]:
    if len(fres) < 0x100 or fres[:8] != b"FRES    ":
        return fres, False

    rlt_off = struct.unpack_from("<I", fres, 0x18)[0]
    orig_fsize = struct.unpack_from("<I", fres, 0x1C)[0]
    emb_off = struct.unpack_from("<Q", fres, 0xB8)[0]
    emb_cnt = struct.unpack_from("<H", fres, 0xEC)[0]

    if emb_cnt == 0 or emb_cnt > 64 or emb_off == 0 or emb_off + emb_cnt * 16 > len(fres):
        return fres, False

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
    new_bntx, changed = drop_mip0_bntx(orig_bntx, min_dim, stats, rel_path=rel_path)
    if not changed:
        return fres, False

    if rlt_off + 16 > len(fres) or fres[rlt_off : rlt_off + 4] != b"_RLT":
        return fres, False
    sec_cnt = struct.unpack_from("<I", fres, rlt_off + 8)[0]
    last_sec_idx = -1
    for s in range(sec_cnt):
        soff = rlt_off + 16 + s * 24
        s_pos, s_sz = struct.unpack_from("<II", fres, soff + 8)
        if s_pos == bntx_off and s_pos + s_sz == rlt_off:
            last_sec_idx = s
            break

    if last_sec_idx >= 0:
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
        out = bytes(head) + new_bntx + pad + bytes(rlt_tail)
        assert len(out) == new_fsize and out[new_rlt_off : new_rlt_off + 4] == b"_RLT"
        return out, True

    if len(new_bntx) <= bntx_sz:
        out = bytearray(fres)
        out[bntx_off : bntx_off + len(new_bntx)] = new_bntx
        out[bntx_off + len(new_bntx) : bntx_off + bntx_sz] = b"\x00" * (bntx_sz - len(new_bntx))
        struct.pack_into("<Q", out, emb_off + bntx_idx * 16 + 8, len(new_bntx))
        return bytes(out), True

    return fres, False


def process_sarc(sarc: bytes, min_dim: int, stats: dict, rel_path: str = "") -> tuple[bytes, bool]:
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
        name = ""
        if attr >> 24:
            noff = (attr & 0xFFFFFF) * 4
            name_end = sarc.index(0, sfnt_off + 8 + noff)
            name = sarc[sfnt_off + 8 + noff : name_end].decode("utf-8", errors="replace")
        child = sarc[data_off + start : data_off + end]
        new_child, ch = process_payload(child, min_dim, stats, rel_path=rel_path)
        if ch:
            any_changed = True
        entries.append((nhash, attr, name, new_child))

    if not any_changed:
        return sarc, False

    prefix = bytearray(sarc[:data_off])
    data_buf = bytearray()
    for i, (nhash, attr, name, payload) in enumerate(entries):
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


def process_embedded_bntx_inplace(blob: bytes, min_dim: int, stats: dict, rel_path: str = "") -> tuple[bytes, bool]:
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
        new_bntx, changed = drop_mip0_bntx(orig_bntx, min_dim, stats, rel_path=rel_path)
        if changed and len(new_bntx) <= orig_sz:
            out[bi : bi + len(new_bntx)] = new_bntx
            if len(new_bntx) < orig_sz:
                out[bi + len(new_bntx) : bi + orig_sz] = b"\x00" * (orig_sz - len(new_bntx))
            any_changed = True
        pos = bi + orig_sz
    return bytes(out), any_changed


def process_payload(buf: bytes, min_dim: int, stats: dict, rel_path: str = "") -> tuple[bytes, bool]:
    if len(buf) < 16:
        return buf, False
    magic4 = buf[:4]
    if magic4 == b"SARC":
        return process_sarc(buf, min_dim, stats, rel_path=rel_path)
    if buf[:8] == b"FRES    ":
        return process_fres(buf, min_dim, stats, rel_path=rel_path)
    if buf[:8] == b"BNTX\x00\x00\x00\x00":
        return drop_mip0_bntx(buf, min_dim, stats, rel_path=rel_path)
    if magic4 in (b"VFXB", b"FFNT") or b"BNTX\x00\x00\x00\x00" in buf:
        return process_embedded_bntx_inplace(buf, min_dim, stats, rel_path=rel_path)
    return buf, False


def _worker_drop_chunk(
    items: list[tuple[str, str, str]],
    min_dim: int,
    dry_run: bool,
) -> dict:
    stats = {
        "files_scanned": 0,
        "files_modified": 0,
        "files_errors": 0,
        "textures_seen": 0,
        "textures_dropped": 0,
        "textures_kept": 0,
        "brtd_bytes_saved": 0,
        "uncomp_in": 0,
        "uncomp_out": 0,
        "disk_in": 0,
        "disk_out": 0,
        "errors": [],
    }
    for wiiu_s, title_s, rel_posix in items:
        p = Path(wiiu_s)
        stats["files_scanned"] += 1
        try:
            raw = p.read_bytes()
            is_wlz4 = len(raw) >= 8 and raw[:4] == b"WLZ4"
            dec = load_wlz4(raw) if is_wlz4 else raw
            stats["uncomp_in"] += len(dec)
            stats["disk_in"] += len(raw)

            new_dec, changed = process_payload(dec, min_dim, stats, rel_path=rel_posix)
            if not changed:
                stats["uncomp_out"] += len(dec)
                stats["disk_out"] += len(raw)
                continue

            stats["files_modified"] += 1
            stats["uncomp_out"] += len(new_dec)
            out_bytes = pack_wlz4(new_dec) if is_wlz4 else new_dec
            stats["disk_out"] += len(out_bytes)

            if not dry_run:
                # Verify WLZ4 round-trip before overwriting
                if is_wlz4:
                    assert load_wlz4(out_bytes) == new_dec
                tmp = p.with_suffix(p.suffix + ".tmp")
                tmp.write_bytes(out_bytes)
                tmp.replace(p)
                if title_s:
                    tp = Path(title_s)
                    tp.parent.mkdir(parents=True, exist_ok=True)
                    if tp.is_symlink():
                        tp.unlink()
                    ttmp = tp.with_suffix(tp.suffix + ".tmp")
                    ttmp.write_bytes(out_bytes)
                    ttmp.replace(tp)
        except Exception as exc:
            stats["files_errors"] += 1
            if len(stats["errors"]) < 20:
                stats["errors"].append(f"{wiiu_s}: {exc}")
    return stats


def probe_switch_uncomp_size(p: Path) -> int:
    """Fast header-only uncompressed size probe for original Switch RomFS files."""
    st_sz = p.stat().st_size
    suf = p.suffix
    if suf == ".zs":
        with open(p, "rb") as f:
            head = f.read(18)
        if len(head) >= 4 and head[:4] == b"\x28\xb5\x2f\xfd":
            params = zstandard.get_frame_parameters(head)
            cs = params.content_size
            if cs >= 0 and cs < (1 << 31):
                return int(cs)
        # Rare fallback if content_size omitted in zstd header
        dctx = zstandard.ZstdDecompressor()
        return len(dctx.decompress(p.read_bytes()))
    if suf == ".szs":
        with open(p, "rb") as f:
            head = f.read(8)
        if len(head) == 8 and head[:4] == b"Yaz0":
            return struct.unpack_from(">I", head, 4)[0]
    return st_sz


def probe_wiiu_uncomp_size(p: Path) -> int:
    """Fast header-only uncompressed size probe for Wii U RomFS files."""
    st_sz = p.stat().st_size
    if st_sz >= 8:
        with open(p, "rb") as f:
            head = f.read(8)
        if head[:4] == b"WLZ4":
            return struct.unpack_from(">I", head, 4)[0]
        if head[:4] == b"Yaz0":
            return struct.unpack_from(">I", head, 4)[0]
    return st_sz


def sync_exact_rstb(
    orig_romfs: Path,
    wiiu_romfs: Path,
    title_romfs: Path | None,
    dry_run: bool,
) -> tuple[int, int, int]:
    """Recompute exact delta-based RSTB entries across the entire RomFS from original Switch RSTB."""
    t0 = time.monotonic()
    orig_rstb_path = orig_romfs / "System/Resource/ResourceSizeTable.srsizetable"
    raw_orig = orig_rstb_path.read_bytes()
    rstb = bytearray(yaz0_decompress(raw_orig) if raw_orig[:4] == b"Yaz0" else raw_orig)
    assert rstb[:4] == b"RSTB", f"Bad RSTB magic: {rstb[:4]!r}"
    crc_cnt, name_cnt = struct.unpack_from("<II", rstb, 4)

    crc_to_off: dict[int, int] = {}
    for i in range(crc_cnt):
        off = 12 + i * 8
        c = struct.unpack_from("<I", rstb, off)[0]
        crc_to_off[c] = off

    shrunk_cnt = 0
    grown_cnt = 0
    total_saved = 0
    top_savings: list[tuple[int, str, int, int]] = []

    skip_names = {".DS_Store", "ResourceSizeTable.srsizetable", "OpeningMovie.webm"}
    for root, dirs, files in os.walk(wiiu_romfs):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        root_p = Path(root)
        rel_dir = root_p.relative_to(wiiu_romfs)
        for fn in files:
            if fn in skip_names or fn.startswith("._") or fn.startswith("."):
                continue
            wp = root_p / fn
            rel_p = rel_dir / fn
            op = orig_romfs / rel_p
            if not op.is_file():
                continue

            rel_posix = rel_p.as_posix()
            if rel_posix.endswith(".zs"):
                key = rel_posix[:-3]
            elif rel_posix.endswith(".szs"):
                key = rel_posix[:-4]
            else:
                key = rel_posix

            c = zlib.crc32(key.encode("utf-8")) & 0xFFFFFFFF
            off = crc_to_off.get(c)
            if off is None:
                continue

            orig_r = struct.unpack_from("<I", rstb, off + 4)[0]
            sw_sz = probe_switch_uncomp_size(op)
            wu_sz = probe_wiiu_uncomp_size(wp)
            if wu_sz == sw_sz:
                continue

            if wu_sz < sw_sz:
                delta = sw_sz - wu_sz
                # Preserve Nintendo's exact per-file runtime object overhead (orig_r - sw_sz),
                # plus a 16 KiB safety margin for linear alignment/BC headers, never below wu_sz + 32 KiB.
                new_r = max(orig_r - delta + 16384, wu_sz + 32768)
                new_r = align_up(new_r, 32)
                if new_r < orig_r:
                    saved = orig_r - new_r
                    total_saved += saved
                    shrunk_cnt += 1
                    struct.pack_into("<I", rstb, off + 4, new_r)
                    if saved >= 512 * 1024:
                        top_savings.append((saved, key, orig_r, new_r))
            else:
                # Wii U file grew (e.g., ASTC -> BC3): add exact growth + 16 KiB margin
                grow = wu_sz - sw_sz
                new_r = align_up(max(orig_r + grow + 16384, wu_sz + 32768), 32)
                if new_r > orig_r:
                    grown_cnt += 1
                    struct.pack_into("<I", rstb, off + 4, new_r)

    top_savings.sort(reverse=True)
    dt = time.monotonic() - t0
    print(
        f"\n[RSTB] scanned RomFS in {dt:.2f}s: shrunk={shrunk_cnt} entries (-{total_saved/1048576:.1f} MiB total sum), "
        f"grown={grown_cnt} entries"
    )
    for sav, key, old_r, new_r in top_savings[:15]:
        print(f"  -{sav/1048576:5.2f}M  {old_r/1048576:5.2f}M -> {new_r/1048576:5.2f}M  {key}")

    if not dry_run:
        out_yaz0 = yaz0_compress_store(bytes(rstb))
        assert yaz0_decompress(out_yaz0) == bytes(rstb)
        dsts = [wiiu_romfs / "System/Resource/ResourceSizeTable.srsizetable"]
        if title_romfs is not None and title_romfs.is_dir():
            dsts.append(title_romfs / "System/Resource/ResourceSizeTable.srsizetable")
        for dst in dsts:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink():
                dst.unlink()
            dst.write_bytes(out_yaz0)
            print(f"[RSTB] wrote {dst} ({len(out_yaz0)} bytes)")

    return shrunk_cnt, grown_cnt, total_saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--orig-romfs", type=Path, default=DEFAULT_ORIG_ROMFS)
    ap.add_argument("--wiiu-romfs", type=Path, default=DEFAULT_WIIU_ROMFS)
    ap.add_argument("--title-romfs", type=Path, default=DEFAULT_TITLE_ROMFS)
    ap.add_argument("--dirs", nargs="*", default=["Model", "Effect"])
    ap.add_argument("--min-dim", type=int, default=256, help="Drop mip 0 for linear textures with max(w,h) >= min_dim")
    ap.add_argument("--files", nargs="*", default=None, help="Optional explicit relative file list for targeted tests")
    ap.add_argument("--workers", type=int, default=min(14, os.cpu_count() or 4))
    ap.add_argument("--skip-mip-drop", action="store_true", help="Only run exact RSTB sync")
    ap.add_argument("--skip-rstb", action="store_true", help="Only run mip-0 drop")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="Allow running mip-0 drop even if marker exists")
    args = ap.parse_args()

    wiiu_romfs = args.wiiu_romfs.resolve()
    title_romfs = args.title_romfs.resolve() if args.title_romfs.is_dir() else None
    marker = wiiu_romfs / ".mip0_dropped"

    if not args.skip_mip_drop:
        if marker.exists() and not args.force and not args.files and not args.dry_run:
            print(f"[mip0] marker {marker} already exists (pass --force to run again); skipping mip-0 drop.")
        else:
            t0 = time.monotonic()
            work_items: list[tuple[str, str, str]] = []
            if args.files:
                for rel in args.files:
                    p = wiiu_romfs / rel
                    if p.is_file():
                        tp = str(title_romfs / rel) if title_romfs else ""
                        work_items.append((str(p), tp, Path(rel).as_posix()))
            else:
                for d in args.dirs:
                    root = wiiu_romfs / d
                    if not root.is_dir():
                        continue
                    for p in sorted(root.rglob("*")):
                        if not p.is_file() or p.name.startswith(".") or p.name.endswith(".tmp"):
                            continue
                        rel = p.relative_to(wiiu_romfs)
                        tp = str(title_romfs / rel) if title_romfs else ""
                        work_items.append((str(p), tp, rel.as_posix()))

            print(
                f"[mip0] Scanning {len(work_items)} files in {args.files or args.dirs} "
                f"(min_dim={args.min_dim}, workers={args.workers}, dry_run={args.dry_run})...",
                flush=True,
            )
            n_workers = max(1, min(args.workers, len(work_items))) if work_items else 1
            chunks = [work_items[i::n_workers] for i in range(n_workers)]

            agg = {
                "files_scanned": 0,
                "files_modified": 0,
                "files_errors": 0,
                "textures_seen": 0,
                "textures_dropped": 0,
                "textures_kept": 0,
                "brtd_bytes_saved": 0,
                "uncomp_in": 0,
                "uncomp_out": 0,
                "disk_in": 0,
                "disk_out": 0,
                "errors": [],
            }
            if work_items:
                with ProcessPoolExecutor(max_workers=n_workers) as ex:
                    futs = [ex.submit(_worker_drop_chunk, ch, args.min_dim, args.dry_run) for ch in chunks if ch]
                    for fut in as_completed(futs):
                        r = fut.result()
                        for k in agg:
                            if k == "errors":
                                agg[k].extend(r[k])
                            else:
                                agg[k] += r[k]

            dt = time.monotonic() - t0
            print(f"\n=== Wii U Mip-0 Drop Summary ({dt:.2f}s) ===")
            print(f"Files scanned    : {agg['files_scanned']} (modified: {agg['files_modified']}, errors: {agg['files_errors']})")
            print(f"Textures seen    : {agg['textures_seen']} (dropped mip0: {agg['textures_dropped']}, kept: {agg['textures_kept']})")
            print(f"BRTD saved       : {agg['brtd_bytes_saved']/1048576:.2f} MiB")
            print(f"Uncompressed B   : {agg['uncomp_in']/1048576:.2f} MiB -> {agg['uncomp_out']/1048576:.2f} MiB (saved {(agg['uncomp_in']-agg['uncomp_out'])/1048576:.2f} MiB)")
            print(f"Disk WLZ4 B      : {agg['disk_in']/1048576:.2f} MiB -> {agg['disk_out']/1048576:.2f} MiB (saved {(agg['disk_in']-agg['disk_out'])/1048576:.2f} MiB)")
            if agg["errors"]:
                print(f"Errors (first 10): {agg['errors'][:10]}")
                sys.exit(1)
            if not args.dry_run and not args.files:
                marker.write_text(f"min_dim={args.min_dim} dirs={args.dirs}\n", encoding="utf-8")

    if not args.skip_rstb:
        sync_exact_rstb(args.orig_romfs.resolve(), wiiu_romfs, title_romfs, args.dry_run)


if __name__ == "__main__":
    main()
