#!/usr/bin/env python3
"""Offline Wii U RomFS RAM optimizer for ACNH v1.0.0.

Applies two huge lossless RAM optimizations (saving ~22.5 MiB guest heap RAM
with ZERO visual/gameplay impact for EN/JP/EU):

1. Strip unused Nvidia Maxwell GPU microcode from:
   - System/Agl/agl_resource.Nin_NX_NVN.release.szs (7 BAHS v9 .sharcb files, -6.64 MiB)
   - Shader/Park_Proc.Nin_NX_NVN.release.szs (1 BAHS v9 .sharcb file, -0.07 MiB)
   - Effect/Park_Idr.Nin_NX_NVN.szs (VFXB GRSN FSHA0 + GRSC FSHA1 BNSH pools, -0.96 MiB)
   - Shader/apkg.Nin_NX_NVN.release.szs (FSHA 3x BNSH pools, -0.20 MiB)
   Each unique Maxwell shader blob is replaced with a 256-byte WUSH/HSUW hash stub
   matching runtime/nvn/objects.c (nvn_shader_stage_hash & nvnProgramSetShaders)
   and wiiu_shaders.pak byte-for-byte.

2. Stub the 6 unused CJK fonts in Font/ScalableFont.sarc.zs (-14.62 MiB):
   - Replaces DFPT_Y8.bfttf, DFPT_ZY9.bfttf, DFP_GB_Y9_0.bfttf, DFP_GBZY9_0.bfttf,
     AsiaKSDNR-B.bfttf, AsiaKYGDE.bfttf with valid tiny Nintendo BFTTF/BFOTF stubs
     (independent 0x2000-aligned copies so in-place XOR decryption is 100% safe).
   - Keeps all EN/JP/EU fonts (nintendoP_Seurat-B.bfttf,
     nintendoP_RodinNTLG-EB_003_Park.bfotf, ParkExt.bfttf, etc.) 100% intact.
   - Updates System/Resource/ResourceSizeTable.srsizetable for Font/ScalableFont.sarc.

Backs up original converted files to build/romfs_backups/ before modifying,
syncs updated files (real copies, no symlinks) into build/title/content/romfs_wiiu/,
and rebuilds build/romfs_index.bin + build/title/content/romfs_index.bin.
"""
from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import lz4.block

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from strip_maxwell_ucode import (  # noqa: E402
    STUB_SIZE,
    WUSH_MAGIC_1,
    WUSH_MAGIC_2,
    fnv1a_64,
    iter_rlt_ptrs,
    shrink_bnsh,
    shrink_single_bnsh_fsha,
    yaz0_compress_store,
    yaz0_decompress,
)

ROOT = SCRIPT_DIR.parents[1]
DEFAULT_WIIU_ROMFS = ROOT / "build/romfs_wiiu"
DEFAULT_TITLE_ROMFS = ROOT / "build/title/content/romfs_wiiu"
DEFAULT_BACKUP_DIR = ROOT / "build/romfs_backups"
DEFAULT_INDEX = ROOT / "build/romfs_index.bin"
DEFAULT_TITLE_INDEX = ROOT / "build/title/content/romfs_index.bin"

CJK_STUB_FONTS = {
    "DFPT_Y8.bfttf",
    "DFPT_ZY9.bfttf",
    "DFP_GB_Y9_0.bfttf",
    "DFP_GBZY9_0.bfttf",
    "AsiaKSDNR-B.bfttf",
    "AsiaKYGDE.bfttf",
}


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1) if a > 1 else v


def load_wlz4(path: Path) -> bytes:
    raw = path.read_bytes()
    if raw[:4] == b"WLZ4":
        usz = struct.unpack_from(">I", raw, 4)[0]
        return lz4.block.decompress(raw[8:], uncompressed_size=usz)
    if raw[:4] == b"Yaz0":
        return yaz0_decompress(raw)
    return raw


def pack_wlz4(raw: bytes) -> bytes:
    comp = lz4.block.compress(raw, store_size=False)
    return b"WLZ4" + struct.pack(">I", len(raw)) + comp


def parse_sarc(buf: bytes) -> dict:
    assert buf[:4] == b"SARC", f"Bad SARC magic: {buf[:4]!r}"
    hdr_len, bom, fsize, data_off, ver = struct.unpack_from("<HHIIH", buf, 4)
    assert bom == 0xFEFF and fsize == len(buf), (
        f"SARC header mismatch: bom={bom:#x} fsize={fsize:#x} len={len(buf):#x}"
    )
    sfat_magic, sfat_hdr, n_nodes, hash_key = struct.unpack_from("<4sHHI", buf, hdr_len)
    assert sfat_magic == b"SFAT"
    sfnt_off = hdr_len + sfat_hdr + n_nodes * 16
    sfnt_magic, sfnt_hdr = struct.unpack_from("<4sH", buf, sfnt_off)
    assert sfnt_magic == b"SFNT"
    names_base = sfnt_off + sfnt_hdr
    entries = []
    for i in range(n_nodes):
        nhash, attr, soff, eoff = struct.unpack_from("<IIII", buf, hdr_len + sfat_hdr + i * 16)
        if attr & 0x01000000:
            noff = (attr & 0xFFFFFF) * 4
            end = buf.index(b"\x00", names_base + noff)
            name = buf[names_base + noff : end].decode("utf-8")
        else:
            name = ""
        entries.append(
            {
                "hash": nhash,
                "attr": attr,
                "name": name,
                "soff": soff,
                "eoff": eoff,
                "data": buf[data_off + soff : data_off + eoff],
            }
        )
    return {
        "hdr_prefix": bytearray(buf[:data_off]),
        "hdr_len": hdr_len,
        "sfat_hdr": sfat_hdr,
        "data_off": data_off,
        "entries": entries,
    }


def rebuild_sarc(parsed: dict, new_datas: list[bytes], entry_aligns: list[int]) -> bytes:
    """Rebuild a SARC preserving exact header/SFAT/SFNT metadata and per-entry alignment."""
    hdr = bytearray(parsed["hdr_prefix"])
    hdr_len = parsed["hdr_len"]
    sfat_hdr = parsed["sfat_hdr"]
    data_off = parsed["data_off"]
    entries = parsed["entries"]
    assert len(new_datas) == len(entries) == len(entry_aligns)

    payload = bytearray()
    for i, (ent, ndata, aln) in enumerate(zip(entries, new_datas, entry_aligns)):
        cur = align_up(len(payload), aln)
        if cur > len(payload):
            payload += b"\x00" * (cur - len(payload))
        soff = cur
        payload += ndata
        eoff = len(payload)
        # Update SFAT node soff/eoff (keep hash and attr untouched)
        node_off = hdr_len + sfat_hdr + i * 16
        struct.pack_into("<II", hdr, node_off + 8, soff, eoff)

    total_sz = data_off + len(payload)
    struct.pack_into("<I", hdr, 8, total_sz)
    out = bytes(hdr) + bytes(payload)
    # Self-verify round-trip parse
    chk = parse_sarc(out)
    assert len(chk["entries"]) == len(entries)
    for orig_e, chk_e, ndata in zip(entries, chk["entries"], new_datas):
        assert chk_e["name"] == orig_e["name"]
        assert chk_e["data"] == ndata
    return out


def shrink_bahs_v9(bahs_orig: bytes, label: str = "") -> tuple[bytes, int]:
    """Strip Maxwell GPU microcode from a BAHS v9 (.sharcb) file into 256-byte WUSH stubs."""
    buf = bytearray(bahs_orig)
    magic, ver, fsize, plat, unk10, data_off, gpu_sz, gpu_off = struct.unpack_from("<4s7I", buf, 0)
    assert magic == b"BAHS" and ver == 9, f"{label}: unexpected BAHS magic/ver {magic!r}/{ver}"
    assert fsize == len(buf), f"{label}: fileSize {fsize:#x} != len {len(buf):#x}"
    assert gpu_off + gpu_sz == fsize, f"{label}: gpuPool end {gpu_off+gpu_sz:#x} != {fsize:#x}"

    sec_off = 0x1150
    sec_sz, sec_cnt = struct.unpack_from("<II", buf, sec_off)
    assert sec_off + sec_sz <= gpu_off

    key_to_stub_idx: dict[tuple[int, int, int], int] = {}
    stubs: list[bytes] = []
    pos = sec_off + 8

    for idx in range(sec_cnt):
        ent_sz, stage, unk8, sub_sz = struct.unpack_from("<IIII", buf, pos)
        assert sub_sz == ent_sz - 0x10, f"{label}[{idx}]: sub_sz mismatch"
        gpu_rel, unk_hi, ctl_sz, ctl_off = struct.unpack_from("<IIIi", buf, pos + 0x10)
        assert unk_hi == 0, f"{label}[{idx}]: unexpected high offset {unk_hi:#x}"
        ctl_abs = pos + 0x10 + ctl_off
        ctl_magic = struct.unpack_from("<I", buf, ctl_abs)[0]
        assert ctl_magic == 0x98761234, f"{label}[{idx}]: bad NVN control magic {ctl_magic:#x}"

        cs = struct.unpack_from("<I", buf, ctl_abs + 0x6FC)[0]
        coff = struct.unpack_from("<I", buf, ctl_abs + 0x700)[0]
        assert coff > 0, f"{label}[{idx}]: zero const_offset"
        abs_p = gpu_off + gpu_rel
        orig_len = coff + cs
        assert abs_p + orig_len <= fsize, f"{label}[{idx}]: shader code OOB"

        key = (gpu_rel, coff, cs)
        if key not in key_to_stub_idx:
            orig_blob = bytes(buf[abs_p : abs_p + orig_len])
            # Idempotency check: if already a WUSH stub, preserve its embedded hash!
            if (
                len(orig_blob) >= 0x1C
                and struct.unpack_from("<I", orig_blob, 0x04)[0] == WUSH_MAGIC_1
                and struct.unpack_from("<I", orig_blob, 0x18)[0] == WUSH_MAGIC_2
            ):
                stub = bytearray(orig_blob[:STUB_SIZE].ljust(STUB_SIZE, b"\x00"))
            else:
                h = fnv1a_64(orig_blob)
                stub = bytearray(STUB_SIZE)
                stub[0x00:0x04] = orig_blob[0x00:0x04]
                struct.pack_into("<I", stub, 0x04, WUSH_MAGIC_1)
                struct.pack_into("<Q", stub, 0x08, h)
                struct.pack_into("<II", stub, 0x10, coff, cs)
                struct.pack_into("<I", stub, 0x18, WUSH_MAGIC_2)
                if len(orig_blob) >= 0x34:
                    stub[0x30:0x34] = orig_blob[0x30:0x34]
            key_to_stub_idx[key] = len(stubs)
            stubs.append(bytes(stub))

        new_gpu_rel = key_to_stub_idx[key] * STUB_SIZE
        struct.pack_into("<I", buf, pos + 0x10, new_gpu_rel)
        pos += ent_sz

    assert pos == sec_off + sec_sz, f"{label}: walked end {pos:#x} != {sec_off+sec_sz:#x}"

    new_pool_raw = b"".join(stubs)
    new_gpu_sz = align_up(len(new_pool_raw), 0x1000)
    assert new_gpu_sz <= gpu_sz, f"{label}: GPU pool grew ({gpu_sz:#x} -> {new_gpu_sz:#x})"
    delta = gpu_sz - new_gpu_sz
    assert (delta & 0xFFF) == 0

    struct.pack_into("<I", buf, 0x08, gpu_off + new_gpu_sz)
    struct.pack_into("<I", buf, 0x18, new_gpu_sz)
    out = bytes(buf[:gpu_off]) + new_pool_raw.ljust(new_gpu_sz, b"\x00")
    assert len(out) == gpu_off + new_gpu_sz

    # Self-verify every entry in rebuilt BAHS points to a valid WUSH stub with matching magic/SPH0
    v_pos = sec_off + 8
    for idx in range(sec_cnt):
        ent_sz, stage, _, _ = struct.unpack_from("<IIII", out, v_pos)
        grel, uhi, _, coff_rel = struct.unpack_from("<IIIi", out, v_pos + 0x10)
        assert uhi == 0 and grel + STUB_SIZE <= new_gpu_sz
        sp = gpu_off + grel
        assert struct.unpack_from("<I", out, sp + 0x04)[0] == WUSH_MAGIC_1
        assert struct.unpack_from("<I", out, sp + 0x18)[0] == WUSH_MAGIC_2
        assert struct.unpack_from("<Q", out, sp + 0x08)[0] != 0
        m = struct.unpack_from("<I", out, sp)[0]
        if stage in (0, 1):
            assert m == 0x12345678
        v_pos += ent_sz

    print(
        f"    BAHS {label:32s}: {fsize/1048576:5.2f} -> {len(out)/1048576:5.2f} MiB "
        f"(gpu {gpu_sz/1048576:.2f}->{new_gpu_sz/1048576:.2f}M, saved {delta/1048576:.2f}M, "
        f"{sec_cnt} entries / {len(stubs)} stubs)"
    )
    return out, delta


def shrink_multi_bnsh_fsha(bfsha_orig: bytes, label: str = "") -> tuple[bytes, int]:
    """Shrink an FSHA containing 1 or more BNSH blocks (e.g. apkg Park_UBER.Nin_NX_NVN.bfsha)."""
    buf = bytearray(bfsha_orig)
    fsha_len = struct.unpack_from("<I", buf, 0x1C)[0]
    assert fsha_len == len(buf)

    # Find all BNSH blocks
    bnsh_list = []
    idx = 0
    while True:
        b = buf.find(b"BNSH\x00\x00\x00\x00", idx)
        if b < 0:
            break
        bsz = struct.unpack_from("<I", buf, b + 0x1C)[0]
        first = struct.unpack_from("<H", buf, b + 0x16)[0]
        pool_off = struct.unpack_from("<Q", buf, b + first + 0x10 + 0x18)[0]
        _, psz, pdoff = struct.unpack_from("<III", buf, b + pool_off)
        bnsh_list.append((b, bsz, pdoff, psz))
        idx = b + bsz

    assert bnsh_list, f"{label}: no BNSH found"

    # Shrink each BNSH whose pool can actually shrink
    new_chunks = []
    shifts = []  # (orig_start, orig_pool_end, delta_removed)
    total_delta = 0
    for bi, (b, bsz, pdoff, psz) in enumerate(bnsh_list):
        if psz > 0x1000:
            try:
                bnew, d = shrink_bnsh(bytes(buf[b : b + bsz]))
            except AssertionError:
                bnew, d = bytes(buf[b : b + bsz]), 0
        else:
            bnew, d = bytes(buf[b : b + bsz]), 0
        assert (d & 0xFFF) == 0
        new_chunks.append((b, bsz, bnew, d))
        shifts.append((b, b + pdoff + psz, d))
        total_delta += d

    if total_delta == 0:
        return bfsha_orig, 0

    # Update FSHA _RLT sec[1] pointers: for each pointer `val`, subtract sum of deltas
    # of all BNSHs whose removed pool precedes `val`!
    f_rlt = struct.unpack_from("<I", buf, 0x18)[0]
    magic, frlt_pos, fn_sec = struct.unpack_from("<4sII", buf, f_rlt)
    assert magic == b"_RLT" and frlt_pos == f_rlt and fn_sec == 2

    shifted = 0
    for at in iter_rlt_ptrs(buf, f_rlt, 1):
        val = struct.unpack_from("<Q", buf, at)[0]
        sub = 0
        for b, b_pool_end, d in shifts:
            if d == 0:
                continue
            if val >= b_pool_end:
                sub += d
            else:
                # Pointer must not fall inside the removed pool!
                b_new_pool_end = b_pool_end - d
                assert val < b_new_pool_end, (
                    f"{label}: FSHA ptr {val:#x} at {at:#x} falls inside removed pool of BNSH@{b:#x}"
                )
        if sub:
            struct.pack_into("<Q", buf, at, val - sub)
            shifted += 1

    # Update FSHA header & _RLT metadata
    struct.pack_into("<I", buf, 0x18, f_rlt - total_delta)
    struct.pack_into("<I", buf, 0x1C, fsha_len - total_delta)
    struct.pack_into("<I", buf, f_rlt + 0x04, f_rlt - total_delta)
    _, s1_pos, s1_sz, _, _ = struct.unpack_from("<QIIII", buf, f_rlt + 0x10 + 1 * 0x18)
    struct.pack_into("<I", buf, f_rlt + 0x10 + 1 * 0x18 + 0x0C, s1_sz - total_delta)

    # Assemble shrunk FSHA preserving exact inter-BNSH padding (all deltas are 4 KiB aligned!)
    parts = []
    cur = 0
    for b, bsz, bnew, d in new_chunks:
        parts.append(bytes(buf[cur:b]))
        parts.append(bnew)
        cur = b + bsz
    parts.append(bytes(buf[cur:]))
    out = b"".join(parts)
    assert len(out) == fsha_len - total_delta

    # Self-verify FSHA _RLT
    new_frlt = struct.unpack_from("<I", out, 0x18)[0]
    assert out[new_frlt : new_frlt + 4] == b"_RLT"
    for si in range(2):
        _, sp, ss, _, _ = struct.unpack_from("<QIIII", out, new_frlt + 0x10 + si * 0x18)
        for at in iter_rlt_ptrs(out, new_frlt, si):
            val = struct.unpack_from("<Q", out, at)[0]
            assert sp <= val < sp + ss, (
                f"{label}: FSHA verify fail sec[{si}] at={at:#x} val={val:#x} not in [{sp:#x}, {sp+ss:#x})"
            )

    print(
        f"    FSHA {label}: {fsha_len/1048576:.3f} -> {len(out)/1048576:.3f} MiB "
        f"(saved {total_delta/1048576:.3f} MiB, {shifted} relocs shifted)"
    )
    return out, total_delta


def shrink_vfxb_both_fshas(sarc_orig: bytes, label: str = "") -> tuple[bytes, int]:
    """Shrink VFXB SARC (Park_Idr): strip both GRSN FSHA0 and GRSC FSHA1."""
    parsed = parse_sarc(sarc_orig)
    assert len(parsed["entries"]) == 1
    vfxb = bytearray(parsed["entries"][0]["data"])
    assert vfxb[:4] == b"VFXB"
    vfxb_len = struct.unpack_from("<I", vfxb, 0x1C)[0]
    assert vfxb_len == len(vfxb)

    pos = struct.unpack_from("<H", vfxb, 0x16)[0]
    grsn_pos = -1
    while pos != 0xFFFFFFFF and pos + 0x20 <= len(vfxb):
        if vfxb[pos : pos + 4] == b"GRSN":
            grsn_pos = pos
            break
        sib = struct.unpack_from("<I", vfxb, pos + 12)[0]
        if sib == 0xFFFFFFFF or sib == 0:
            break
        pos += sib
    assert grsn_pos >= 0, f"{label}: GRSN not found"

    grsn_blk_sz, grsn_child, grsn_sib, _, grsn_data_off = struct.unpack_from("<IIIII", vfxb, grsn_pos + 4)
    assert grsn_sib == 0xFFFFFFFF
    grsc_pos = grsn_pos + grsn_child
    assert vfxb[grsc_pos : grsc_pos + 4] == b"GRSC"
    grsc_blk_sz, grsc_child, grsc_sib, _, grsc_data_off = struct.unpack_from("<IIIII", vfxb, grsc_pos + 4)
    assert grsc_child == 0xFFFFFFFF and grsc_sib == 0xFFFFFFFF

    f0_pos = grsn_pos + grsn_data_off
    f0_len = struct.unpack_from("<I", vfxb, f0_pos + 0x1C)[0]
    assert f0_len == grsn_blk_sz
    f1_pos = grsc_pos + grsc_data_off
    f1_len = struct.unpack_from("<I", vfxb, f1_pos + 0x1C)[0]
    assert f1_len == grsc_blk_sz and f1_pos + f1_len == vfxb_len

    f0_new, d0 = shrink_single_bnsh_fsha(bytes(vfxb[f0_pos : f0_pos + f0_len]))
    f1_new, d1 = shrink_single_bnsh_fsha(bytes(vfxb[f1_pos : f1_pos + f1_len]))
    total_delta = d0 + d1

    struct.pack_into("<I", vfxb, 0x1C, vfxb_len - total_delta)
    struct.pack_into("<I", vfxb, grsn_pos + 4, grsn_blk_sz - d0)
    struct.pack_into("<I", vfxb, grsc_pos + 4, grsc_blk_sz - d1)
    struct.pack_into("<I", vfxb, grsc_pos + 20, grsc_data_off - d0)

    vfxb_new = (
        bytes(vfxb[:f0_pos])
        + f0_new
        + bytes(vfxb[f0_pos + f0_len : f1_pos])
        + f1_new
    )
    assert len(vfxb_new) == vfxb_len - total_delta
    assert vfxb_new[f1_pos - d0 : f1_pos - d0 + 4] == b"FSHA", "GRSC FSHA1 misaligned!"

    sarc_new = rebuild_sarc(parsed, [vfxb_new], [0x1000])
    return sarc_new, total_delta


def backup_once(src: Path, backup_root: Path, rel: str) -> Path:
    dst = backup_root / rel
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"  [backup] saved original -> {dst}")
    else:
        print(f"  [backup] already exists (using as clean source): {dst}")
    return dst


def sync_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    shutil.copy2(src, dst)
    assert not dst.is_symlink()


def update_rstb_yaz0(rstb_src_backup: Path, dst_paths: list[Path], updates: dict[str, int]) -> None:
    """Apply delta subtractions to RSTB (idempotently from backup) and write Yaz0-stored RSTB."""
    raw = rstb_src_backup.read_bytes()
    data = bytearray(yaz0_decompress(raw) if raw[:4] == b"Yaz0" else raw)
    assert data[:4] == b"RSTB", f"Bad RSTB magic: {data[:4]!r}"
    crc_cnt, name_cnt = struct.unpack_from("<II", data, 4)

    for rel_key, delta in updates.items():
        if delta == 0:
            continue
        tcrc = zlib.crc32(rel_key.encode("utf-8")) & 0xFFFFFFFF
        found = False
        for i in range(crc_cnt):
            off = 12 + i * 8
            c, sz = struct.unpack_from("<II", data, off)
            if c == tcrc:
                new_sz = sz - delta
                assert new_sz > 0x10000, f"RSTB entry '{rel_key}' shrunk too small: {new_sz}"
                struct.pack_into("<I", data, off + 4, new_sz)
                print(
                    f"  [RSTB] '{rel_key}': {sz} ({sz/1048576:.2f} MiB) -> "
                    f"{new_sz} ({new_sz/1048576:.2f} MiB), delta=-{delta/1048576:.2f} MiB"
                )
                found = True
                break
        if not found:
            raise RuntimeError(f"RSTB key '{rel_key}' (crc={tcrc:#x}) not found!")

    out_yaz0 = yaz0_compress_store(bytes(data))
    # Verify round-trip Yaz0 decompression
    chk = yaz0_decompress(out_yaz0)
    assert chk == bytes(data)
    for dst in dst_paths:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            dst.unlink()
        dst.write_bytes(out_yaz0)
        print(f"  [RSTB] wrote {dst} ({len(out_yaz0)} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wiiu-romfs", type=Path, default=DEFAULT_WIIU_ROMFS)
    ap.add_argument("--title-romfs", type=Path, default=DEFAULT_TITLE_ROMFS)
    ap.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    ap.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ap.add_argument("--title-index", type=Path, default=DEFAULT_TITLE_INDEX)
    ap.add_argument(
        "--font-stub",
        choices=("tiny_bfotf", "parkext"),
        default="tiny_bfotf",
        help="Stub source for the 6 CJK fonts (default: FOT-NewRodinPro-EB_Park.bfotf = 3.4 KiB)",
    )
    args = ap.parse_args()

    summary = []
    rstb_updates: dict[str, int] = {}

    # ------------------------------------------------------------------
    # 1A. System/Agl/agl_resource.Nin_NX_NVN.release.szs (7 BAHS v9 files)
    # ------------------------------------------------------------------
    rel = "System/Agl/agl_resource.Nin_NX_NVN.release.szs"
    print(f"\n=== [1A] {rel} ===")
    bkp = backup_once(args.wiiu_romfs / rel, args.backup_dir, rel)
    orig_comp_sz = bkp.stat().st_size
    sarc_orig = load_wlz4(bkp)
    parsed = parse_sarc(sarc_orig)
    new_datas = []
    aligns = []
    total_d = 0
    for ent in parsed["entries"]:
        aligns.append(0x1000)
        if ent["name"].endswith(".sharcb"):
            nd, d = shrink_bahs_v9(ent["data"], ent["name"])
            new_datas.append(nd)
            total_d += d
        else:
            new_datas.append(ent["data"])
    sarc_new = rebuild_sarc(parsed, new_datas, aligns)
    wlz4_new = pack_wlz4(sarc_new)
    assert load_wlz4_bytes(wlz4_new) == sarc_new
    (args.wiiu_romfs / rel).write_bytes(wlz4_new)
    sync_file(args.wiiu_romfs / rel, args.title_romfs / rel)
    summary.append((rel, len(sarc_orig), len(sarc_new), orig_comp_sz, len(wlz4_new)))

    # ------------------------------------------------------------------
    # 1B. Shader/Park_Proc.Nin_NX_NVN.release.szs (1 BAHS v9 file)
    # ------------------------------------------------------------------
    rel = "Shader/Park_Proc.Nin_NX_NVN.release.szs"
    print(f"\n=== [1B] {rel} ===")
    bkp = backup_once(args.wiiu_romfs / rel, args.backup_dir, rel)
    orig_comp_sz = bkp.stat().st_size
    sarc_orig = load_wlz4(bkp)
    parsed = parse_sarc(sarc_orig)
    nd, d = shrink_bahs_v9(parsed["entries"][0]["data"], parsed["entries"][0]["name"])
    sarc_new = rebuild_sarc(parsed, [nd], [0x1000])
    wlz4_new = pack_wlz4(sarc_new)
    assert load_wlz4_bytes(wlz4_new) == sarc_new
    (args.wiiu_romfs / rel).write_bytes(wlz4_new)
    sync_file(args.wiiu_romfs / rel, args.title_romfs / rel)
    summary.append((rel, len(sarc_orig), len(sarc_new), orig_comp_sz, len(wlz4_new)))

    # ------------------------------------------------------------------
    # 1C. Effect/Park_Idr.Nin_NX_NVN.szs (VFXB GRSN FSHA0 + GRSC FSHA1)
    # ------------------------------------------------------------------
    rel = "Effect/Park_Idr.Nin_NX_NVN.szs"
    print(f"\n=== [1C] {rel} ===")
    bkp = backup_once(args.wiiu_romfs / rel, args.backup_dir, rel)
    orig_comp_sz = bkp.stat().st_size
    sarc_orig = load_wlz4(bkp)
    sarc_new, d = shrink_vfxb_both_fshas(sarc_orig, rel)
    wlz4_new = pack_wlz4(sarc_new)
    assert load_wlz4_bytes(wlz4_new) == sarc_new
    (args.wiiu_romfs / rel).write_bytes(wlz4_new)
    sync_file(args.wiiu_romfs / rel, args.title_romfs / rel)
    summary.append((rel, len(sarc_orig), len(sarc_new), orig_comp_sz, len(wlz4_new)))

    # ------------------------------------------------------------------
    # 1D. Shader/apkg.Nin_NX_NVN.release.szs (FSHA 3x BNSH + 4 AAMPs)
    # ------------------------------------------------------------------
    rel = "Shader/apkg.Nin_NX_NVN.release.szs"
    print(f"\n=== [1D] {rel} ===")
    bkp = backup_once(args.wiiu_romfs / rel, args.backup_dir, rel)
    orig_comp_sz = bkp.stat().st_size
    sarc_orig = load_wlz4(bkp)
    parsed = parse_sarc(sarc_orig)
    new_datas = []
    aligns = []
    for ent in parsed["entries"]:
        if ent["name"].endswith(".bfsha"):
            nd, d = shrink_multi_bnsh_fsha(ent["data"], ent["name"])
            new_datas.append(nd)
            aligns.append(0x1000)
        else:
            new_datas.append(ent["data"])
            aligns.append(0x8)
    sarc_new = rebuild_sarc(parsed, new_datas, aligns)
    wlz4_new = pack_wlz4(sarc_new)
    assert load_wlz4_bytes(wlz4_new) == sarc_new
    (args.wiiu_romfs / rel).write_bytes(wlz4_new)
    sync_file(args.wiiu_romfs / rel, args.title_romfs / rel)
    summary.append((rel, len(sarc_orig), len(sarc_new), orig_comp_sz, len(wlz4_new)))

    # ------------------------------------------------------------------
    # 2. Font/ScalableFont.sarc.zs (stub 6 CJK fonts, keep EN/JP/EU intact)
    # ------------------------------------------------------------------
    rel = "Font/ScalableFont.sarc.zs"
    print(f"\n=== [2] {rel} (stub={args.font_stub}) ===")
    bkp = backup_once(args.wiiu_romfs / rel, args.backup_dir, rel)
    orig_comp_sz = bkp.stat().st_size
    sarc_orig = load_wlz4(bkp)
    parsed = parse_sarc(sarc_orig)

    stub_name = "FOT-NewRodinPro-EB_Park.bfotf" if args.font_stub == "tiny_bfotf" else "ParkExt.bfttf"
    stub_bytes = next(e["data"] for e in parsed["entries"] if e["name"] == stub_name)
    print(f"  Using stub '{stub_name}' ({len(stub_bytes)} bytes) for 6 CJK fonts:")

    new_datas = []
    aligns = []
    stubbed_count = 0
    for ent in parsed["entries"]:
        aligns.append(0x2000)
        if ent["name"] in CJK_STUB_FONTS:
            print(
                f"    STUB {ent['name']:36s}: {len(ent['data'])/1048576:5.2f} MiB -> "
                f"{len(stub_bytes)/1024:5.1f} KiB"
            )
            new_datas.append(stub_bytes)
            stubbed_count += 1
        else:
            print(
                f"    KEEP {ent['name']:36s}: {len(ent['data'])/1048576:5.2f} MiB"
            )
            new_datas.append(ent["data"])
    assert stubbed_count == 6, f"Expected 6 CJK fonts, found {stubbed_count}"

    sarc_new = rebuild_sarc(parsed, new_datas, aligns)
    font_delta = len(sarc_orig) - len(sarc_new)
    wlz4_new = pack_wlz4(sarc_new)
    assert load_wlz4_bytes(wlz4_new) == sarc_new
    (args.wiiu_romfs / rel).write_bytes(wlz4_new)
    sync_file(args.wiiu_romfs / rel, args.title_romfs / rel)
    summary.append((rel, len(sarc_orig), len(sarc_new), orig_comp_sz, len(wlz4_new)))
    rstb_updates["Font/ScalableFont.sarc"] = font_delta

    # ------------------------------------------------------------------
    # 3. Update ResourceSizeTable.srsizetable
    # ------------------------------------------------------------------
    rstb_rel = "System/Resource/ResourceSizeTable.srsizetable"
    print(f"\n=== [3] {rstb_rel} ===")
    rstb_bkp = backup_once(args.wiiu_romfs / rstb_rel, args.backup_dir, rstb_rel)
    update_rstb_yaz0(rstb_bkp, [args.wiiu_romfs / rstb_rel, args.title_romfs / rstb_rel], rstb_updates)

    # ------------------------------------------------------------------
    # 4. Rebuild build/romfs_index.bin & copy to build/title/content/romfs_index.bin
    # ------------------------------------------------------------------
    print("\n=== [4] Rebuilding romfs_index.bin ===")
    idx_script = SCRIPT_DIR / "build_romfs_index.py"
    subprocess.run(
        [sys.executable, str(idx_script), "--romfs", str(args.wiiu_romfs), "--out", str(args.index)],
        check=True,
    )
    sync_file(args.index, args.title_index)
    print(f"  Synced {args.index} -> {args.title_index}")

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print("\n================ OPTIMIZATION SUMMARY ================")
    tot_uo = tot_un = tot_co = tot_cn = 0
    for r, uo, un, co, cn in summary:
        tot_uo += uo
        tot_un += un
        tot_co += co
        tot_cn += cn
        print(
            f"  {r:48s}  uncomp: {uo/1048576:6.2f} -> {un/1048576:6.2f} MiB (-{(uo-un)/1048576:5.2f} MiB)  "
            f"WLZ4: {co/1048576:5.2f} -> {cn/1048576:5.2f} MiB"
        )
    print("-" * 105)
    print(
        f"  {'TOTAL':48s}  uncomp: {tot_uo/1048576:6.2f} -> {tot_un/1048576:6.2f} MiB (-{(tot_uo-tot_un)/1048576:5.2f} MiB)  "
        f"WLZ4: {tot_co/1048576:5.2f} -> {tot_cn/1048576:5.2f} MiB (-{(tot_co-tot_cn)/1048576:5.2f} MiB)"
    )


def load_wlz4_bytes(raw: bytes) -> bytes:
    assert raw[:4] == b"WLZ4"
    usz = struct.unpack_from(">I", raw, 4)[0]
    return lz4.block.decompress(raw[8:], uncompressed_size=usz)


if __name__ == "__main__":
    main()
