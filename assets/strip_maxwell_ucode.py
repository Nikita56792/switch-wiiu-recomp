#!/usr/bin/env python3
"""Offline Wii U RAM optimizer: strip unused Nvidia Maxwell GPU microcode from
Park_UBER_All.Nin_NX_NVN.szs (FSHA -> BNSH[0] GPU shader code pool), replacing
each unique shader code blob with a 256-byte tagged hash stub ("WUSH"/"HSUW")
that preserves the exact 64-bit FNV-1a shader hash and NVN stage header words.

Reclaims ~19.7 MiB of uncompressed runtime RAM in GfxStaticModelShader AND
~19.7 MiB of peak decompression headroom in cRes (~39.4 MiB total Wii U MEM2).
"""
import argparse
import hashlib
import os
import struct
import sys
import zlib
from pathlib import Path

import lz4.block


WUSH_MAGIC_1 = 0x57555348  # "WUSH" @ +0x04
WUSH_MAGIC_2 = 0x48535557  # "HSUW" @ +0x18
STUB_SIZE = 0x100          # 256-byte NVN shader code alignment


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    mask = 0xFFFFFFFFFFFFFFFF
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & mask
    return h


def yaz0_decompress(src: bytes) -> bytes:
    if src[:4] != b"Yaz0":
        return src
    uncomp_size = struct.unpack_from(">I", src, 4)[0]
    out = bytearray(uncomp_size)
    s = 16
    d = 0
    n = len(src)
    while d < uncomp_size and s < n:
        code = src[s]
        s += 1
        for bit in range(8):
            if d >= uncomp_size or s >= n:
                break
            if code & (0x80 >> bit):
                out[d] = src[s]
                d += 1
                s += 1
            else:
                b1 = src[s]
                b2 = src[s + 1]
                s += 2
                dist = (((b1 & 0x0F) << 8) | b2) + 1
                cnt = b1 >> 4
                if cnt == 0:
                    cnt = src[s] + 0x12
                    s += 1
                else:
                    cnt += 2
                for _ in range(cnt):
                    out[d] = out[d - dist]
                    d += 1
    assert d == uncomp_size, f"Yaz0 decode short: {d} != {uncomp_size}"
    return bytes(out)


def iter_rlt_ptrs(buf: bytes, rlt_off: int, sec_idx: int):
    """Yield every file offset `at` listed in _RLT section `sec_idx`."""
    magic, _pos, n_sec = struct.unpack_from("<4sII", buf, rlt_off)
    assert magic == b"_RLT", f"Bad _RLT magic: {magic!r}"
    assert 0 <= sec_idx < n_sec
    ent_base = rlt_off + 0x10 + n_sec * 0x18
    _ptr, _spos, _ssz, e_idx, e_cnt = struct.unpack_from(
        "<QIIII", buf, rlt_off + 0x10 + sec_idx * 0x18
    )
    for k in range(e_cnt):
        e_pos, sc, oc, pc = struct.unpack_from("<IHBB", buf, ent_base + (e_idx + k) * 8)
        cur = e_pos
        for _ in range(sc):
            for _ in range(oc):
                yield cur
                cur += 8
            cur += pc * 8


def shrink_bnsh(bnsh_orig: bytes) -> tuple[bytes, int]:
    """Shrink BNSH GPU shader code pool (sec[4]) to 256-byte hash stubs.
    Returns (new_bnsh_bytes, delta_bytes_removed_4k_aligned).
    """
    buf = bytearray(bnsh_orig)
    fsz = struct.unpack_from("<I", buf, 0x1C)[0]
    assert fsz == len(buf), f"BNSH fsize mismatch: {fsz} != {len(buf)}"

    first = struct.unpack_from("<H", buf, 0x16)[0]
    assert buf[first:first + 4] == b"grsc", "Expected grsc block"
    c = first + 0x10
    nvar = struct.unpack_from("<I", buf, c + 0x0C)[0]
    pvar = struct.unpack_from("<Q", buf, c + 0x10)[0]
    pool_off = struct.unpack_from("<Q", buf, c + 0x18)[0]

    pool_flags, pool_sz, pool_data_off = struct.unpack_from("<III", buf, pool_off)
    rlt_off = struct.unpack_from("<I", buf, 0x18)[0]
    magic, rlt_pos, n_sec = struct.unpack_from("<4sII", buf, rlt_off)
    assert magic == b"_RLT" and rlt_pos == rlt_off and n_sec == 6

    # Verify sec[4] is exactly the GPU code pool and sec[5] is right after it
    _, s4_pos, s4_sz, _, _ = struct.unpack_from("<QIIII", buf, rlt_off + 0x10 + 4 * 0x18)
    _, s5_pos, s5_sz, _, _ = struct.unpack_from("<QIIII", buf, rlt_off + 0x10 + 5 * 0x18)
    assert s4_pos == pool_data_off and s4_sz == pool_sz, (
        f"sec[4] mismatch: ({s4_pos:#x}, {s4_sz:#x}) vs pool ({pool_data_off:#x}, {pool_sz:#x})"
    )
    assert s5_pos == pool_data_off + pool_sz, f"sec[5] not adjacent: {s5_pos:#x}"

    # 1. Collect all shader stages referencing the code pool and build (pcode, coff, cs) -> stub index
    # Also track any pc struct locations so we update both pc+0x10 (pcode) and pc+0x18 (csz_buf).
    key_to_stub_idx: dict[tuple[int, int, int], int] = {}
    stubs: list[bytes] = []
    pc_updates: dict[int, int] = {}  # addr_of_pcode_field -> new_pcode_offset
    pcode_unique_map: dict[int, set[int]] = {}

    for v in range(nvar):
        pbin = struct.unpack_from("<Q", buf, pvar + v * 0x40 + 0x10)[0]
        if not pbin or pbin + 0x38 > fsz:
            continue
        for s in range(6):
            pc = struct.unpack_from("<Q", buf, pbin + 8 + 8 * s)[0]
            if not pc or pc + 0x20 > fsz:
                continue
            pctl = struct.unpack_from("<Q", buf, pc + 0x08)[0]
            pcode = struct.unpack_from("<Q", buf, pc + 0x10)[0]
            csz_buf = struct.unpack_from("<I", buf, pc + 0x18)[0]
            if not pcode:
                continue
            assert pool_data_off <= pcode < pool_data_off + pool_sz, (
                f"pcode {pcode:#x} outside code pool"
            )
            coff = struct.unpack_from("<I", buf, pctl + 0x700)[0]
            cs = struct.unpack_from("<I", buf, pctl + 0x6FC)[0]
            orig_len = coff + cs
            assert pcode + orig_len <= fsz, f"shader code OOB at {pcode:#x} len {orig_len:#x}"

            key = (pcode, coff, cs)
            if key not in key_to_stub_idx:
                orig_blob = bytes(buf[pcode : pcode + orig_len])
                h = fnv1a_64(orig_blob)
                stub = bytearray(STUB_SIZE)
                # +0x00: original magic (0x12345678 for graphics, or compute word)
                stub[0x00:0x04] = orig_blob[0x00:0x04]
                # +0x04: WUSH magic 1
                struct.pack_into("<I", stub, 0x04, WUSH_MAGIC_1)
                # +0x08: exact 64-bit FNV-1a hash of original Maxwell code+const
                struct.pack_into("<Q", stub, 0x08, h)
                # +0x10: original const_offset, +0x14: const_size
                struct.pack_into("<II", stub, 0x10, coff, cs)
                # +0x18: WUSH magic 2
                struct.pack_into("<I", stub, 0x18, WUSH_MAGIC_2)
                # +0x30: original SPH0 word (stage selector in nvnProgramSetShaders)
                if len(orig_blob) >= 0x34:
                    stub[0x30:0x34] = orig_blob[0x30:0x34]
                idx = len(stubs)
                stubs.append(bytes(stub))
                key_to_stub_idx[key] = idx

            new_pcode = pool_data_off + key_to_stub_idx[key] * STUB_SIZE
            pc_updates[pc + 0x10] = new_pcode
            pcode_unique_map.setdefault(pcode, set()).add(new_pcode)
            # Update csz_buf to STUB_SIZE so pcode + csz_buf stays inside shrunk pool
            struct.pack_into("<I", buf, pc + 0x18, STUB_SIZE)

    new_pool_raw = b"".join(stubs)
    new_pool_sz = (len(new_pool_raw) + 0xFFF) & ~0xFFF  # 4 KiB aligned
    assert new_pool_sz < pool_sz, "Pool did not shrink!"
    delta = pool_sz - new_pool_sz
    assert (delta & 0xFFF) == 0, "delta must be 4 KiB aligned"

    # 2. Verify and rewrite EVERY _RLT sec[4] pointer!
    sec4_count = 0
    for at in iter_rlt_ptrs(buf, rlt_off, 4):
        old_val = struct.unpack_from("<Q", buf, at)[0]
        if at == pool_off + 0x08:
            # MemoryPoolInfo.data_ptr stays at pool_data_off!
            assert old_val == pool_data_off
            sec4_count += 1
            continue
        if at in pc_updates:
            struct.pack_into("<Q", buf, at, pc_updates[at])
            sec4_count += 1
            continue
        # Fallback: if another pointer references a known pcode uniquely
        if old_val in pcode_unique_map and len(pcode_unique_map[old_val]) == 1:
            struct.pack_into("<Q", buf, at, next(iter(pcode_unique_map[old_val])))
            sec4_count += 1
            continue
        raise RuntimeError(
            f"Unhandled BNSH _RLT sec[4] pointer at {at:#x} -> {old_val:#x}"
        )

    # 3. Shift EVERY _RLT sec[5] pointer (string table after pool) down by delta
    sec5_count = 0
    for at in iter_rlt_ptrs(buf, rlt_off, 5):
        old_val = struct.unpack_from("<Q", buf, at)[0]
        assert old_val >= s5_pos, f"sec[5] ptr at {at:#x} -> {old_val:#x} < {s5_pos:#x}"
        struct.pack_into("<Q", buf, at, old_val - delta)
        sec5_count += 1

    # 4. Update BNSH headers & _RLT section metadata (before slicing out the removed pool bytes)
    # BNSH header: +0x10 name_off, +0x18 reloc_off, +0x1c file_size
    old_name_off = struct.unpack_from("<I", buf, 0x10)[0]
    assert old_name_off >= s5_pos
    struct.pack_into("<I", buf, 0x10, old_name_off - delta)
    struct.pack_into("<I", buf, 0x18, rlt_off - delta)
    struct.pack_into("<I", buf, 0x1C, fsz - delta)

    # grsc block header: +0x04 next_blk_off, +0x08 blk_size
    grsc_next = struct.unpack_from("<I", buf, first + 0x04)[0]
    grsc_blk = struct.unpack_from("<I", buf, first + 0x08)[0]
    struct.pack_into("<II", buf, first + 0x04, grsc_next - delta, grsc_blk - delta)

    # MemoryPoolInfo.size
    struct.pack_into("<I", buf, pool_off + 0x04, new_pool_sz)

    # _RLT header pos, sec[4].sz, sec[5].pos
    struct.pack_into("<I", buf, rlt_off + 0x04, rlt_off - delta)
    struct.pack_into("<I", buf, rlt_off + 0x10 + 4 * 0x18 + 0x0C, new_pool_sz)
    struct.pack_into("<I", buf, rlt_off + 0x10 + 5 * 0x18 + 0x08, s5_pos - delta)

    # 5. Assemble shrunk BNSH: [0..pool_data_off) + padded stubs + [s5_pos..end)
    padded_pool = new_pool_raw.ljust(new_pool_sz, b"\x00")
    out = bytes(buf[:pool_data_off]) + padded_pool + bytes(buf[s5_pos:])
    assert len(out) == fsz - delta

    # 6. Self-verify all 6 _RLT sections in rebuilt BNSH!
    new_rlt = struct.unpack_from("<I", out, 0x18)[0]
    assert out[new_rlt : new_rlt + 4] == b"_RLT"
    for si in range(6):
        _, sp, ss, _, _ = struct.unpack_from("<QIIII", out, new_rlt + 0x10 + si * 0x18)
        for at in iter_rlt_ptrs(out, new_rlt, si):
            val = struct.unpack_from("<Q", out, at)[0]
            assert sp <= val < sp + ss, (
                f"Verify fail BNSH sec[{si}]: at={at:#x} val={val:#x} not in [{sp:#x}, {sp+ss:#x})"
            )

    print(
        f"  BNSH[0] shrunk: {fsz/1048576:.2f} MiB -> {len(out)/1048576:.2f} MiB "
        f"(saved {delta/1048576:.2f} MiB, {len(stubs)} unique stubs, "
        f"{sec4_count} sec4 + {sec5_count} sec5 relocs verified)"
    )
    return out, delta


def shrink_fsha(bfsha_orig: bytes) -> tuple[bytes, int]:
    buf = bytearray(bfsha_orig)
    fsha_len = struct.unpack_from("<I", buf, 0x1C)[0]
    assert fsha_len == len(buf)

    b0 = buf.find(b"BNSH\x00\x00\x00\x00")
    assert b0 >= 0
    b0_sz = struct.unpack_from("<I", buf, b0 + 0x1C)[0]
    b1 = buf.find(b"BNSH\x00\x00\x00\x00", b0 + 8)
    assert b1 > b0 + b0_sz

    bnsh0_new, delta = shrink_bnsh(bytes(buf[b0 : b0 + b0_sz]))

    # Update FSHA _RLT sec[1] pointers >= b1 by -delta
    f_rlt = struct.unpack_from("<I", buf, 0x18)[0]
    magic, frlt_pos, fn_sec = struct.unpack_from("<4sII", buf, f_rlt)
    assert magic == b"_RLT" and frlt_pos == f_rlt and fn_sec == 2

    shifted = 0
    for at in iter_rlt_ptrs(buf, f_rlt, 1):
        val = struct.unpack_from("<Q", buf, at)[0]
        if val >= b1:
            struct.pack_into("<Q", buf, at, val - delta)
            shifted += 1
        else:
            # Must stay strictly before BNSH[0]'s shrunk pool end
            assert val < b0 + 0xBFB000, f"Unexpected FSHA ptr {val:#x} inside BNSH[0] pool!"

    # Update FSHA header & _RLT metadata
    struct.pack_into("<I", buf, 0x18, f_rlt - delta)
    struct.pack_into("<I", buf, 0x1C, fsha_len - delta)
    struct.pack_into("<I", buf, f_rlt + 0x04, f_rlt - delta)
    _, s1_pos, s1_sz, _, _ = struct.unpack_from("<QIIII", buf, f_rlt + 0x10 + 1 * 0x18)
    struct.pack_into("<I", buf, f_rlt + 0x10 + 1 * 0x18 + 0x0C, s1_sz - delta)

    # Assemble shrunk FSHA (note padding between b0+b0_sz and b1 is preserved verbatim!)
    pad_len = b1 - (b0 + b0_sz)
    out = (
        bytes(buf[:b0])
        + bnsh0_new
        + bytes(buf[b0 + b0_sz : b1])
        + bytes(buf[b1:])
    )
    assert len(out) == fsha_len - delta

    # Self-verify FSHA _RLT
    new_frlt = struct.unpack_from("<I", out, 0x18)[0]
    assert out[new_frlt : new_frlt + 4] == b"_RLT"
    for si in range(2):
        _, sp, ss, _, _ = struct.unpack_from("<QIIII", out, new_frlt + 0x10 + si * 0x18)
        for at in iter_rlt_ptrs(out, new_frlt, si):
            val = struct.unpack_from("<Q", out, at)[0]
            assert sp <= val < sp + ss, (
                f"Verify fail FSHA sec[{si}]: at={at:#x} val={val:#x} not in [{sp:#x}, {sp+ss:#x})"
            )
    assert out[b1 - delta : b1 - delta + 4] == b"BNSH", "BNSH[1] misaligned!"
    print(
        f"  FSHA shrunk: {fsha_len/1048576:.2f} MiB -> {len(out)/1048576:.2f} MiB "
        f"({shifted} FSHA pointers shifted, BNSH[1] @ {b1-delta:#x})"
    )
    return out, delta


def shrink_single_bnsh_fsha(bfsha_orig: bytes) -> tuple[bytes, int]:
    """Shrink an FSHA file containing a single BNSH (e.g. Park_Static VFXB GRSN FSHA0)."""
    buf = bytearray(bfsha_orig)
    fsha_len = struct.unpack_from("<I", buf, 0x1C)[0]
    assert fsha_len == len(buf), f"FSHA len mismatch: {fsha_len:#x} != {len(buf):#x}"

    b0 = buf.find(b"BNSH\x00\x00\x00\x00")
    assert b0 >= 0
    b0_sz = struct.unpack_from("<I", buf, b0 + 0x1C)[0]
    assert buf.find(b"BNSH\x00\x00\x00\x00", b0 + 8) < 0, "Expected single BNSH"

    bnsh0_new, delta = shrink_bnsh(bytes(buf[b0 : b0 + b0_sz]))

    f_rlt = struct.unpack_from("<I", buf, 0x18)[0]
    magic, frlt_pos, fn_sec = struct.unpack_from("<4sII", buf, f_rlt)
    assert magic == b"_RLT" and frlt_pos == f_rlt and fn_sec == 2

    # Ensure no FSHA sec[1] pointer falls inside or past BNSH0's removed pool
    for at in iter_rlt_ptrs(buf, f_rlt, 1):
        val = struct.unpack_from("<Q", buf, at)[0]
        assert val < b0 + len(bnsh0_new), f"FSHA sec[1] ptr {val:#x} past shrunk BNSH0!"

    # Update FSHA header & _RLT metadata
    struct.pack_into("<I", buf, 0x18, f_rlt - delta)
    struct.pack_into("<I", buf, 0x1C, fsha_len - delta)
    struct.pack_into("<I", buf, f_rlt + 0x04, f_rlt - delta)
    _, s1_pos, s1_sz, _, _ = struct.unpack_from("<QIIII", buf, f_rlt + 0x10 + 1 * 0x18)
    struct.pack_into("<I", buf, f_rlt + 0x10 + 1 * 0x18 + 0x0C, s1_sz - delta)

    out = bytes(buf[:b0]) + bnsh0_new + bytes(buf[b0 + b0_sz :])
    assert len(out) == fsha_len - delta

    new_frlt = struct.unpack_from("<I", out, 0x18)[0]
    assert out[new_frlt : new_frlt + 4] == b"_RLT"
    for si in range(2):
        _, sp, ss, _, _ = struct.unpack_from("<QIIII", out, new_frlt + 0x10 + si * 0x18)
        for at in iter_rlt_ptrs(out, new_frlt, si):
            val = struct.unpack_from("<Q", out, at)[0]
            assert sp <= val < sp + ss, (
                f"Verify fail FSHA0 sec[{si}]: at={at:#x} val={val:#x} not in [{sp:#x}, {sp+ss:#x})"
            )
    print(f"  VFXB FSHA0 shrunk: {fsha_len/1048576:.2f} MiB -> {len(out)/1048576:.2f} MiB")
    return out, delta


def shrink_park_static_sarc(sarc_orig: bytes) -> tuple[bytes, int]:
    """Shrink Effect/Park_Static.Nin_NX_NVN.szs (SARC -> Particle.Nin_NX_NVN.ptcl VFXB -> GRSN FSHA0)."""
    assert sarc_orig[:4] == b"SARC"
    hdr_len, bom, fsize, data_off = struct.unpack_from("<HHII", sarc_orig, 4)
    assert bom == 0xFEFF and fsize == len(sarc_orig)
    _, sfat_hdr, n_nodes = struct.unpack_from("<4sHH", sarc_orig, hdr_len)
    assert n_nodes == 1
    h, attr, s_off, e_off = struct.unpack_from("<IIII", sarc_orig, hdr_len + sfat_hdr)
    assert s_off == 0 and data_off + e_off == fsize

    vfxb = bytearray(sarc_orig[data_off : data_off + e_off])
    assert vfxb[:4] == b"VFXB"
    vfxb_len = struct.unpack_from("<I", vfxb, 0x1C)[0]
    assert vfxb_len == len(vfxb)

    # Locate top-level GRSN block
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
    assert grsn_pos >= 0, "GRSN block not found in VFXB"

    grsn_blk_sz, grsn_child, grsn_sib, _, grsn_data_off = struct.unpack_from("<IIIII", vfxb, grsn_pos + 4)
    assert grsn_sib == 0xFFFFFFFF, "Expected GRSN to be last top-level block"
    grsc_pos = grsn_pos + grsn_child
    assert vfxb[grsc_pos : grsc_pos + 4] == b"GRSC"
    grsc_blk_sz, grsc_child, grsc_sib, _, grsc_data_off = struct.unpack_from("<IIIII", vfxb, grsc_pos + 4)
    assert grsc_child == 0xFFFFFFFF and grsc_sib == 0xFFFFFFFF

    fsha0_pos = grsn_pos + grsn_data_off
    fsha0_len = struct.unpack_from("<I", vfxb, fsha0_pos + 0x1C)[0]
    assert fsha0_len == grsn_blk_sz
    fsha1_pos = grsc_pos + grsc_data_off
    assert fsha1_pos >= fsha0_pos + fsha0_len

    fsha0_new, delta = shrink_single_bnsh_fsha(bytes(vfxb[fsha0_pos : fsha0_pos + fsha0_len]))

    # Update VFXB file_size, GRSN.blk_sz, and GRSC.data_off
    struct.pack_into("<I", vfxb, 0x1C, vfxb_len - delta)
    struct.pack_into("<I", vfxb, grsn_pos + 4, grsn_blk_sz - delta)
    struct.pack_into("<I", vfxb, grsc_pos + 20, grsc_data_off - delta)

    # Preserve exact padding between end of FSHA0 and start of FSHA1 (delta is 4 KiB-aligned!)
    vfxb_new = bytes(vfxb[:fsha0_pos]) + fsha0_new + bytes(vfxb[fsha0_pos + fsha0_len :])
    assert len(vfxb_new) == vfxb_len - delta
    assert vfxb_new[fsha1_pos - delta : fsha1_pos - delta + 4] == b"FSHA", "GRSC FSHA1 misaligned!"

    hdr = bytearray(sarc_orig[:data_off])
    struct.pack_into("<I", hdr, 8, fsize - delta)
    struct.pack_into("<I", hdr, hdr_len + sfat_hdr + 12, e_off - delta)
    return bytes(hdr) + vfxb_new, delta


def shrink_park_uber_sarc(sarc_orig: bytes) -> tuple[bytes, int]:
    assert sarc_orig[:4] == b"SARC"
    hdr_len, bom, fsize, data_off = struct.unpack_from("<HHII", sarc_orig, 4)
    assert bom == 0xFEFF and fsize == len(sarc_orig)
    _, sfat_hdr, n_nodes = struct.unpack_from("<4sHH", sarc_orig, hdr_len)
    assert n_nodes == 1
    h, attr, s_off, e_off = struct.unpack_from("<IIII", sarc_orig, hdr_len + sfat_hdr)
    assert s_off == 0 and data_off + e_off == fsize

    bfsha_new, delta = shrink_fsha(sarc_orig[data_off : data_off + e_off])

    hdr = bytearray(sarc_orig[:data_off])
    struct.pack_into("<I", hdr, 8, fsize - delta)
    struct.pack_into("<I", hdr, hdr_len + sfat_hdr + 12, e_off - delta)
    return bytes(hdr) + bfsha_new, delta


def update_rstb_entry(rstb_path: Path, rel_key: str, delta: int) -> None:
    """Subtract `delta` from the RSTB entry for `rel_key` (preserving runtime overhead!)."""
    raw = rstb_path.read_bytes()
    assert raw[:4] == b"WLZ4", f"Expected WLZ4 RSTB at {rstb_path}"
    usz = struct.unpack_from("<I", raw, 4)[0]
    data = bytearray(lz4.block.decompress(raw[8:], uncompressed_size=usz))
    assert data[:4] == b"RSTB"
    crc_count, name_count = struct.unpack_from("<II", data, 4)
    target_crc = zlib.crc32(rel_key.encode("utf-8")) & 0xFFFFFFFF

    # Binary search CRC table (starts at +12, 8 bytes per entry: u32 crc, u32 size)
    lo, hi = 0, crc_count - 1
    found = False
    while lo <= hi:
        mid = (lo + hi) // 2
        off = 12 + mid * 8
        c, sz = struct.unpack_from("<II", data, off)
        if c == target_crc:
            new_sz = sz - delta
            assert new_sz > 0x100000
            struct.pack_into("<I", data, off + 4, new_sz)
            print(
                f"  RSTB {rstb_path}: '{rel_key}' {sz/1048576:.2f} MiB -> {new_sz/1048576:.2f} MiB"
            )
            found = True
            break
        elif c < target_crc:
            lo = mid + 1
        else:
            hi = mid - 1
    if not found:
        raise RuntimeError(f"RSTB key '{rel_key}' (crc={target_crc:#x}) not found in {rstb_path}")

    comp = lz4.block.compress(bytes(data), store_size=False)
    rstb_path.write_bytes(b"WLZ4" + struct.pack("<I", len(data)) + comp)


def yaz0_compress_store(raw: bytes) -> bytes:
    """Wrap raw bytes in uncompressed Yaz0 framing (fast, lossless)."""
    n = len(raw)
    out = bytearray(16 + ((n + 7) // 8) + n)
    out[0:4] = b"Yaz0"
    struct.pack_into(">I", out, 4, n)
    s = 0
    d = 16
    while s < n:
        chunk = min(8, n - s)
        out[d] = 0xFF
        d += 1
        out[d : d + chunk] = raw[s : s + chunk]
        s += chunk
        d += chunk
    return bytes(out[:d])


def rebuild_romfs_index(romfs_dir: Path, out_index: Path) -> None:
    """Rebuild WRFX v1 prebuilt RomFS index (exact binary format expected by fs_wiiu.c)."""
    import subprocess
    script = Path(__file__).parent / "build_romfs_index.py"
    if script.exists():
        subprocess.run(
            [sys.executable, str(script), "--romfs", str(romfs_dir), "--out", str(out_index)],
            check=True,
        )
    else:
        raise RuntimeError(f"Missing {script}")


def main():
    repo_root = Path(__file__).resolve().parent.parent
    switch_game_dir = Path(os.environ.get("SWITCH_GAME_DIR", str(repo_root / "game")))
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--orig-romfs",
        type=Path,
        default=Path(os.environ.get("SWITCH_ROMFS_DIR", str(switch_game_dir / "romfs"))),
    )
    ap.add_argument(
        "--wiiu-romfs",
        type=Path,
        default=repo_root / "build/romfs_wiiu",
    )
    ap.add_argument(
        "--title-romfs",
        type=Path,
        default=repo_root / "build/title/content/romfs",
    )
    ap.add_argument(
        "--title-index",
        type=Path,
        default=repo_root / "build/title/content/romfs_index.bin",
    )
    args = ap.parse_args()

    rel = "Shader/Park_UBER_All.Nin_NX_NVN.szs"
    orig_file = args.orig_romfs / rel
    print(f"[strip_maxwell_ucode] reading original {orig_file}")
    orig_raw = orig_file.read_bytes()
    sarc_orig = yaz0_decompress(orig_raw)
    print(f"  Original uncompressed SARC: {len(sarc_orig)/1048576:.2f} MiB")

    sarc_new, delta = shrink_park_uber_sarc(sarc_orig)
    comp = lz4.block.compress(sarc_new, store_size=False)
    # WLZ4 header uses BIG-ENDIAN uint32 uncompressed size (matches convert_romfs.py & fs_wiiu.c!)
    wlz4 = b"WLZ4" + struct.pack(">I", len(sarc_new)) + comp
    print(
        f"  WLZ4 packed: {len(wlz4)/1048576:.2f} MiB (uncomp {len(sarc_new)/1048576:.2f} MiB)"
    )

    # Write to both build/romfs_wiiu and build/title/content/romfs
    for root in (args.wiiu_romfs, args.title_romfs):
        if root.is_dir():
            dst = root / rel
            dst.write_bytes(wlz4)
            print(f"  wrote {dst}")

    # Update RSTB in both locations (idempotently compute from original Yaz0-compressed RSTB)
    rstb_rel = "System/Resource/ResourceSizeTable.srsizetable"
    orig_rstb_raw = (args.orig_romfs / rstb_rel).read_bytes()
    orig_rstb_bytes = yaz0_decompress(orig_rstb_raw) if orig_rstb_raw[:4] == b"Yaz0" else orig_rstb_raw
    assert orig_rstb_bytes[:4] == b"RSTB", f"Bad RSTB magic: {orig_rstb_bytes[:4]!r}"
    orig_crc_cnt = struct.unpack_from("<I", orig_rstb_bytes, 4)[0]
    crc_map = {}
    for i in range(orig_crc_cnt):
        c, sz = struct.unpack_from("<II", orig_rstb_bytes, 12 + i * 8)
        crc_map[c] = sz

    candidates = [
        "Shader/Park_UBER_All.Nin_NX_NVN",
        "Shader/Park_UBER_All.Nin_NX_NVN.sarc",
        "Shader/Park_UBER_All.Nin_NX_NVN.bfsha",
        "Shader/Park_UBER_All.Nin_NX_NVN.szs",
        "Shader/Park_UBER_All.bfsha",
        "Shader/Park_UBER_All.sarc",
        "Shader/Park_UBER_All",
    ]
    found_key = None
    orig_val = None
    for cand in candidates:
        tcrc = zlib.crc32(cand.encode("utf-8")) & 0xFFFFFFFF
        if tcrc in crc_map:
            found_key = cand
            orig_val = crc_map[tcrc]
            break
    if found_key is not None:
        target_val = orig_val - delta
        print(
            f"  RSTB key '{found_key}': orig={orig_val/1048576:.2f} MiB -> target={target_val/1048576:.2f} MiB"
        )
        tcrc = zlib.crc32(found_key.encode("utf-8")) & 0xFFFFFFFF

        for root in (args.wiiu_romfs, args.title_romfs):
            rp = root / rstb_rel
            if not rp.exists():
                continue
            raw = rp.read_bytes()
            data = bytearray(yaz0_decompress(raw) if raw[:4] == b"Yaz0" else raw)
            assert data[:4] == b"RSTB"
            crc_cnt = struct.unpack_from("<I", data, 4)[0]
            for i in range(crc_cnt):
                off = 12 + i * 8
                c, cur_sz = struct.unpack_from("<II", data, off)
                if c == tcrc:
                    struct.pack_into("<I", data, off + 4, target_val)
                    print(f"  updated {rp}: {cur_sz/1048576:.2f} -> {target_val/1048576:.2f} MiB")
                    break
            rp.write_bytes(yaz0_compress_store(bytes(data)))
    else:
        print("  note: Park_UBER_All not indexed in RSTB (sized directly from RomFS virtual file size)")

    if args.title_romfs.is_dir():
        # 2. Also strip unused Maxwell GPU microcode from Effect/Park_Static.Nin_NX_NVN.szs (~7.6 MiB saved!)
        # IMPORTANT: read from wiiu_romfs (WLZ4) so Wii U BC1/BC3/BC5 converted BNTX textures are preserved!
        ps_rel = "Effect/Park_Static.Nin_NX_NVN.szs"
        ps_wiiu_file = args.wiiu_romfs / ps_rel
        print(f"[strip_maxwell_ucode] reading Wii U converted {ps_wiiu_file}")
        ps_raw = ps_wiiu_file.read_bytes()
        if ps_raw[:4] == b"WLZ4":
            ps_usz = struct.unpack_from(">I", ps_raw, 4)[0]
            ps_sarc_orig = lz4.block.decompress(ps_raw[8:], uncompressed_size=ps_usz)
        else:
            ps_sarc_orig = yaz0_decompress(ps_raw)
        print(f"  Current Park_Static uncompressed SARC: {len(ps_sarc_orig)/1048576:.2f} MiB")
        if len(ps_sarc_orig) > 28 * 1048576:
            ps_sarc_new, ps_delta = shrink_park_static_sarc(ps_sarc_orig)
            ps_comp = lz4.block.compress(ps_sarc_new, store_size=False)
            ps_wlz4 = b"WLZ4" + struct.pack(">I", len(ps_sarc_new)) + ps_comp
            print(
                f"  Park_Static WLZ4 packed: {len(ps_wlz4)/1048576:.2f} MiB "
                f"(uncomp {len(ps_sarc_new)/1048576:.2f} MiB, saved {ps_delta/1048576:.2f} MiB)"
            )
            for root in (args.wiiu_romfs, args.title_romfs):
                if root.is_dir():
                    dst = root / ps_rel
                    dst.write_bytes(ps_wlz4)
                    print(f"  wrote {dst}")
        else:
            print("  Park_Static already stripped; skipping")

        rebuild_romfs_index(args.title_romfs, args.title_index)
    print("[strip_maxwell_ucode] DONE!")


if __name__ == "__main__":
    main()
