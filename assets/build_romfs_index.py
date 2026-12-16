#!/usr/bin/env python3
"""Build prebuilt Wii U RomFS index (WRFX v1) matching runtime/services/fs_wiiu.c byte-for-byte.

Eliminates 66,792-file recursive FSA directory scanning on Wii U / Cemu startup (~0.02s load).
"""
import argparse
import os
import struct
import time
from pathlib import Path

ROMFS_EMPTY = 0xFFFFFFFF
ROMFS_DATA_START = 0x200
ROM_ENC_RAW = 0
ROM_ENC_WLZ4 = 3
ROM_ENC_WLZ4_ZS = 4
ROM_ENC_WLZ4_SZS = 5

BARS_IMA_MAX = 768
BARS_IMA_MODE_DOUBUTSUGO = 0
BARS_IMA_MODE_ADPCM = 1

BARS_MODE_B_EXACT_SCAN_NAMES = frozenset({
    "Npc.bars",
    "UI_MenuDevice.bars",
    "Character_HumanActor.bars",
    "Pl_Footstep.bars",
    "Player.bars",
    "TreeWind.bars",
    "Env.bars",
    "Ftr_Slide.bars",
    "River.bars",
    "Sea.bars",
    "Npc_Vocal_Girl.bars",
    "Npc_Vocal_Boy.bars",
    "Npc_Vocal_Man.bars",
    "FtrDrinkmachine.bars",
    "FtrWashingmachine.bars",
})


def bars_mode_a_check_bwav(hdr: bytes, orig_span: int) -> int:
    if len(hdr) < 0x5C or orig_span < 0x5C or hdr[:4] != b"BWAV":
        return 0
    is_pref, ch_cnt = struct.unpack_from("<HH", hdr, 0x0C)
    if is_pref != 0 or ch_cnt != 1:
        return 0
    codec = struct.unpack_from("<H", hdr, 0x10)[0]
    nsamp = struct.unpack_from("<I", hdr, 0x18)[0]
    nonpref_off = struct.unpack_from("<I", hdr, 0x40)[0]
    if codec != 0 or nsamp == 0 or nonpref_off < 0x5C or nonpref_off + nsamp * 2 > orig_span:
        return 0
    new_np_off = (nonpref_off + 63) & ~63
    return new_np_off + 8 + (nsamp >> 1)


def bars_mode_b_check_bwav(hdr: bytes, orig_span: int) -> int:
    if len(hdr) < 0x10 or orig_span < 0x10 or hdr[:4] != b"BWAV":
        return 0
    is_pref, ch_cnt = struct.unpack_from("<HH", hdr, 0x0C)
    if is_pref != 0 or ch_cnt < 1 or ch_cnt > 2:
        return 0
    hdr_min = 0x10 + ch_cnt * 0x4C
    if len(hdr) < hdr_min or orig_span < hdr_min:
        return 0
    ch_rel = (hdr_min + 63) & ~63
    for c in range(ch_cnt):
        sc_off = 0x10 + c * 0x4C
        codec = struct.unpack_from("<H", hdr, sc_off + 0x00)[0]
        sr = struct.unpack_from("<I", hdr, sc_off + 0x04)[0]
        nsamp = struct.unpack_from("<I", hdr, sc_off + 0x08)[0]
        np_nsamp = struct.unpack_from("<I", hdr, sc_off + 0x0C)[0]
        np_off = struct.unpack_from("<I", hdr, sc_off + 0x30)[0]
        full_f = nsamp // 14
        rem_s = nsamp % 14
        adp_b = full_f * 8 + ((1 + (rem_s + 1) // 2) if rem_s else 0)
        if (codec != 1 or sr < 44100 or nsamp < 224 or np_nsamp != nsamp or
                np_off < hdr_min or np_off + adp_b > orig_span):
            return 0
        ch_rel = (ch_rel + 63) & ~63
        n24 = (nsamp + 1) // 2
        ima_bytes = 8 + (n24 // 2)
        ch_rel += ima_bytes
    return ch_rel


def rom_bars_estimate_virt_size(read_slice, name: str, orig_sz: int, enc: int, mode: int) -> int:
    """Port of fs_wiiu.c rom_bars_estimate_virt_size() — exact byte-for-byte parity."""
    if mode == BARS_IMA_MODE_ADPCM and name.startswith("Melody_"):
        return ((((orig_sz * 7) >> 4) + 4096 + 63) & ~63)

    if enc == ROM_ENC_RAW and orig_sz >= 16:
        hdr_read_sz = min(orig_sz, 8192)
        hdr_buf = read_slice(0, hdr_read_sz)
        if len(hdr_buf) == hdr_read_sz and hdr_buf[:4] == b"BARS":
            cnt = struct.unpack_from("<I", hdr_buf, 12)[0]
            off_tbl = 16 + cnt * 4
            tbl_sz = cnt * 8
            if 0 < cnt <= 4096 and off_tbl + tbl_sz <= orig_sz:
                if off_tbl + tbl_sz <= hdr_read_sz:
                    tbl = hdr_buf[off_tbl : off_tbl + tbl_sz]
                else:
                    tbl = read_slice(off_tbl, tbl_sz)
                if len(tbl) == tbl_sz:
                    first_bwav = orig_sz
                    bos = []
                    for i in range(cnt):
                        bo = struct.unpack_from("<I", tbl, i * 8 + 4)[0]
                        if bo != 0xFFFFFFFF and bo < orig_sz:
                            if bo < first_bwav:
                                first_bwav = bo
                            bos.append(bo)
                    uniq_bos = sorted(set(bos))
                    uniq = len(uniq_bos)
                    if first_bwav < orig_sz and uniq > 0:
                        body = orig_sz - first_bwav
                        if mode == BARS_IMA_MODE_ADPCM:
                            if body < 65536:
                                return orig_sz
                            bo0 = uniq_bos[0]
                            span0 = (uniq_bos[1] - bo0) if uniq > 1 else (orig_sz - bo0)
                            hlen0 = min(span0, 0xA8)
                            if bo0 + hlen0 <= hdr_read_sz:
                                bhdr0 = hdr_buf[bo0 : bo0 + hlen0]
                            else:
                                bhdr0 = read_slice(bo0, hlen0)
                            if len(bhdr0) == hlen0:
                                csz0 = bars_mode_b_check_bwav(bhdr0, span0)
                                if csz0 == 0:
                                    return orig_sz
                                if uniq == 1:
                                    return ((first_bwav + 63) & ~63) + ((csz0 + 63) & ~63)
                                if name in BARS_MODE_B_EXACT_SCAN_NAMES:
                                    exact = ((first_bwav + 63) & ~63) + ((csz0 + 63) & ~63)
                                    hdrs_ok = True
                                    for u in range(1, uniq):
                                        bo = uniq_bos[u]
                                        span = (uniq_bos[u + 1] - bo) if (u + 1 < uniq) else (orig_sz - bo)
                                        hlen = min(span, 0xA8)
                                        bhdr = read_slice(bo, hlen)
                                        if len(bhdr) != hlen:
                                            hdrs_ok = False
                                            break
                                        csz = bars_mode_b_check_bwav(bhdr, span)
                                        w = csz if csz > 0 else span
                                        exact += (w + 63) & ~63
                                    if hdrs_ok and exact <= 0xFFFFFFFF:
                                        return exact
                                else:
                                    est = first_bwav + ((body * 7) >> 4) + uniq * 192 + 2048
                                    return (est + 63) & ~63
                        else:
                            exact = (first_bwav + 63) & ~63
                            hdrs_ok = True
                            for u in range(uniq):
                                bo = uniq_bos[u]
                                span = (uniq_bos[u + 1] - bo) if (u + 1 < uniq) else (orig_sz - bo)
                                hlen = min(span, 0x5C)
                                if bo + hlen <= hdr_read_sz:
                                    bhdr = hdr_buf[bo : bo + hlen]
                                else:
                                    bhdr = read_slice(bo, hlen)
                                if len(bhdr) != hlen:
                                    hdrs_ok = False
                                    break
                                csz = bars_mode_a_check_bwav(bhdr, span)
                                w = csz if csz > 0 else span
                                exact += (w + 63) & ~63
                            if hdrs_ok and exact <= 0xFFFFFFFF:
                                return exact
                            est = first_bwav + (body // 4) + uniq * 192 + 4096
                            return (est + 63) & ~63

    if mode == BARS_IMA_MODE_DOUBUTSUGO:
        return ((orig_sz // 4) + 81920 + 63) & ~63
    return ((orig_sz // 2) + 32768 + 63) & ~63


def generate_bars_sidecar(pak_dir: Path, idx_path: Path | None = None, out_path: Path | None = None) -> Path:
    """Generate precomputed wiiu_bars_ima.bin sidecar from WRFX v2 romfs_index.bin + romfs_*.pak."""
    t0 = time.time()
    idx_path = idx_path or (pak_dir / "romfs_index.bin")
    out_path = out_path or (pak_dir / "wiiu_bars_ima.bin")

    with open(idx_path, "rb") as fp:
        hdr = fp.read(48)
        assert len(hdr) == 48 and hdr[:4] == b"WRFX", f"Invalid WRFX header in {idx_path}"
        ver, nfiles, tables_off, tables_size, total_size, npaks = struct.unpack_from(">IIQQQI", hdr, 4)
        assert ver == 2, f"BARS sidecar requires WRFX v2 index (got v{ver})"
        rom_hdr = fp.read(ROMFS_DATA_START)
        tables = fp.read(tables_size)
        recs = fp.read(nfiles * 24)
        assert len(rom_hdr) == ROMFS_DATA_START and len(tables) == tables_size and len(recs) == nfiles * 24

    (_, dhash_off, dhash_size, dmeta_off, dmeta_size,
     _fhash_off, _fhash_size, fmeta_off, fmeta_size, data_start) = struct.unpack_from("<10Q", rom_hdr, 0)
    nbd = dhash_size // 4
    dhash_rel = dhash_off - tables_off
    dmeta_rel = dmeta_off - tables_off
    fmeta_rel = fmeta_off - tables_off

    # Build start -> (file_idx, size, pak_off, disk_sz, pak_id, enc) lookup matching rom_find_file_by_start()
    file_entries = []
    start_map: dict[int, list[int]] = {}
    for i in range(nfiles):
        start, vsz, pak_off, disk_sz, pak_id, enc, _pad = struct.unpack_from(">QIIIBBH", recs, i * 24)
        file_entries.append((start, vsz, pak_off, disk_sz, pak_id, enc))
        start_map.setdefault(start, []).append(i)

    # Locate directory "Sound/Resource" inside tables
    dir_off = 0
    for seg in (b"Sound", b"Resource"):
        bucket = romfs_name_hash(dir_off, seg) % nbd
        cur = struct.unpack_from("<I", tables, dhash_rel + bucket * 4)[0]
        found = False
        for _ in range(4096):
            if cur == ROMFS_EMPTY or cur + 0x18 > dmeta_size:
                break
            parent, _sib, _cdir, _cfile, next_hash, nlen = struct.unpack_from("<6I", tables, dmeta_rel + cur)
            if (parent == dir_off and nlen == len(seg) and
                    cur + 0x18 + nlen <= dmeta_size and
                    tables[dmeta_rel + cur + 0x18 : dmeta_rel + cur + 0x18 + nlen] == seg):
                dir_off = cur
                found = True
                break
            cur = next_hash
        assert found, f"Directory segment {seg!r} not found in {idx_path}"

    foff = struct.unpack_from("<I", tables, dmeta_rel + dir_off + 0x0C)[0]

    pak_fps = [open(pak_dir / f"romfs_{p}.pak", "rb") for p in range(npaks)]
    entries = []
    tot_orig = 0
    tot_virt = 0
    try:
        for _ in range(16384):
            if foff == ROMFS_EMPTY or len(entries) >= BARS_IMA_MAX or foff + 0x20 > fmeta_size:
                break
            _parent, next_sib, f_data_off, f_size, _next_hash, nlen = struct.unpack_from(
                "<IIQQII", tables, fmeta_rel + foff
            )
            sz_rel = fmeta_rel + foff + 0x10
            if f_size >= (128 << 10) and 5 < nlen < 120 and foff + 0x20 + nlen <= fmeta_size:
                name_b = tables[fmeta_rel + foff + 0x20 : fmeta_rel + foff + 0x20 + nlen]
                if name_b.endswith(b".bars") and name_b != b"Bgm_Base.bars":
                    name = name_b.decode("utf-8", errors="replace")
                    mode = BARS_IMA_MODE_DOUBUTSUGO if (nlen > 11 and name_b.startswith(b"Doubutsugo_")) else BARS_IMA_MODE_ADPCM
                    # Match rom_find_file_by_start(data_start + f_data_off, f_size, true)
                    cand_idxs = start_map.get(data_start + f_data_off, [])
                    idx = -1
                    for ci in cand_idxs:
                        if file_entries[ci][1] == f_size:
                            idx = ci
                            break
                    if idx < 0 and cand_idxs:
                        idx = cand_idxs[0]
                    if 0 <= idx < nfiles:
                        _st, orig_sz, pak_off, _disk_sz, pak_id, enc = file_entries[idx]
                        pfp = pak_fps[pak_id]

                        def _read_slice(rel_off: int, length: int, _fp=pfp, _base=pak_off) -> bytes:
                            _fp.seek(_base + rel_off)
                            return _fp.read(length)

                        virt_sz = rom_bars_estimate_virt_size(_read_slice, name, orig_sz, enc, mode)
                        if virt_sz < orig_sz and (orig_sz - virt_sz) >= 32768:
                            entries.append((idx, orig_sz, virt_sz, mode, sz_rel))
                            tot_orig += orig_sz
                            tot_virt += virt_sz
            foff = next_sib
    finally:
        for pfp in pak_fps:
            pfp.close()

    entries.sort(key=lambda e: e[0])
    out_buf = bytearray(32 + len(entries) * 24)
    struct.pack_into(">4sIIIQQ", out_buf, 0,
                     b"BIMA", 1, len(entries), nfiles, tables_size, total_size)
    for i, (file_idx, orig_sz, virt_sz, mode, sz_rel) in enumerate(entries):
        struct.pack_into(">IIIB3xQ", out_buf, 32 + i * 24,
                         file_idx, orig_sz, virt_sz, mode, sz_rel)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out_buf)
    print(f"[bars-sidecar] wrote {out_path}: {len(entries)} banks, "
          f"{tot_orig / 1048576:.2f} MiB -> {tot_virt / 1048576:.2f} MiB "
          f"(-{(tot_orig - tot_virt) / 1048576:.2f} MiB), "
          f"size={len(out_buf)} B ({len(out_buf) / 1024:.2f} KiB) in {time.time() - t0:.2f}s")
    return out_path


def zstd_raw_framed_size(n: int) -> int:
    if n == 0:
        return 12
    blocks = (n + 131071) // 131072
    return 9 + blocks * 3 + n


def yaz0_raw_framed_size(n: int) -> int:
    return 16 + ((n + 7) // 8) + n


def romfs_name_hash(parent: int, name_bytes: bytes) -> int:
    h = (parent ^ 123456789) & 0xFFFFFFFF
    for b in name_bytes:
        h = (((h >> 5) | ((h << 27) & 0xFFFFFFFF)) ^ b) & 0xFFFFFFFF
    return h


def romfs_bucket_count(n: int) -> int:
    if n < 3:
        return 3
    if n < 19:
        return n | 1
    c = n | 1
    while any(c % p == 0 for p in (2, 3, 5, 7, 11, 13, 17)):
        c += 1
    return c


class DirNode:
    __slots__ = ('name', 'parent', 'dirs', 'files', 'off')
    def __init__(self, name: str, parent):
        self.name = name
        self.parent = parent
        self.dirs = []
        self.files = []
        self.off = 0


class FileNode:
    __slots__ = ('name', 'rel', 'parent', 'size', 'enc', 'off', 'data_off')
    def __init__(self, name: str, rel: str, parent, size: int, enc: int):
        self.name = name
        self.rel = rel
        self.parent = parent
        self.size = size
        self.enc = enc
        self.off = 0
        self.data_off = 0


def probe_file(full_path: str, name: str, st_size: int) -> tuple[int, int]:
    if st_size >= 8:
        with open(full_path, 'rb') as f:
            hdr = f.read(8)
        if hdr[:4] == b'WLZ4':
            orig = struct.unpack_from('>I', hdr, 4)[0]
            if name.endswith('.zs'):
                return zstd_raw_framed_size(orig), ROM_ENC_WLZ4_ZS
            if name.endswith('.szs'):
                return yaz0_raw_framed_size(orig), ROM_ENC_WLZ4_SZS
            return orig, ROM_ENC_WLZ4
    return st_size, ROM_ENC_RAW


def scan_dir(path: str, rel: str, name: str, parent) -> DirNode:
    node = DirNode(name, parent)
    with os.scandir(path) as it:
        entries = [e for e in it if e.name not in ('.', '..') and not e.name.startswith('._') and e.name != '.DS_Store']
    entries.sort(key=lambda e: e.name)
    for e in entries:
        subrel = f'{rel}/{e.name}' if rel else e.name
        if e.is_dir(follow_symlinks=False):
            node.dirs.append(scan_dir(e.path, subrel, e.name, node))
        elif e.is_file(follow_symlinks=True):
            st = e.stat()
            sz, enc = probe_file(e.path, e.name, st.st_size)
            node.files.append(FileNode(e.name, subrel, node, sz, enc))
    return node


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--romfs', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--pack-dir', type=Path, default=None,
                    help='If set, emit WRFX v2 + packed romfs_<N>.pak containers (<=1.6 GiB each) to stay well below Wii U 65535-entry FST limit')
    ap.add_argument('--max-pak-mb', type=int, default=1600,
                    help='Max size per romfs_<N>.pak container in MiB (must stay < 2047 MiB for 32-bit fseek on Wii U)')
    ap.add_argument('--bars-sidecar', type=Path, default=None,
                    help='Standalone mode: generate wiiu_bars_ima.bin sidecar from an existing WRFX v2 pak directory (containing romfs_index.bin + romfs_*.pak)')
    args = ap.parse_args()

    if args.bars_sidecar is not None:
        generate_bars_sidecar(args.bars_sidecar, out_path=args.out)
        return

    if args.romfs is None or args.out is None:
        ap.error('--romfs and --out are required unless --bars-sidecar is specified')

    t0 = time.time()
    root = scan_dir(str(args.romfs), '', '', None)

    dirs = [root]
    files = []
    def flatten(d: DirNode):
        for sub in d.dirs:
            dirs.append(sub)
        for f in d.files:
            files.append(f)
        for sub in d.dirs:
            flatten(sub)
    flatten(root)

    dsize = 0
    for d in dirs:
        d.off = dsize
        nl = len(d.name.encode('utf-8'))
        dsize += 0x18 + ((nl + 3) & ~3)

    fsize = 0
    for f in files:
        f.off = fsize
        nl = len(f.name.encode('utf-8'))
        fsize += 0x20 + ((nl + 3) & ~3)

    data = 0
    for f in files:
        data = (data + 15) & ~15
        f.data_off = data
        data += f.size

    nbd = romfs_bucket_count(len(dirs))
    nbf = romfs_bucket_count(len(files))
    dbuck = [ROMFS_EMPTY] * nbd
    fbuck = [ROMFS_EMPTY] * nbf
    dtab = bytearray(max(dsize, 4))
    ftab = bytearray(max(fsize, 4))

    for d in dirs:
        nb = d.name.encode('utf-8')
        parent = d.parent.off if d.parent else 0
        sib = ROMFS_EMPTY
        if d.parent:
            idx = d.parent.dirs.index(d)
            if idx + 1 < len(d.parent.dirs):
                sib = d.parent.dirs[idx + 1].off
        h = romfs_name_hash(parent, nb) % nbd
        prev_h = dbuck[h]
        child_dir = d.dirs[0].off if d.dirs else ROMFS_EMPTY
        child_file = d.files[0].off if d.files else ROMFS_EMPTY
        struct.pack_into('<6I', dtab, d.off, parent, sib, child_dir, child_file, prev_h, len(nb))
        dtab[d.off + 0x18 : d.off + 0x18 + len(nb)] = nb
        dbuck[h] = d.off

    wlz4_cnt = 0
    for f in files:
        nb = f.name.encode('utf-8')
        sib = ROMFS_EMPTY
        # Fast O(1) sibling lookup via per-dir list order
        if f.enc != ROM_ENC_RAW:
            wlz4_cnt += 1
    # Assign siblings in O(N)
    for d in dirs:
        for i, f in enumerate(d.files):
            nb = f.name.encode('utf-8')
            sib = d.files[i + 1].off if i + 1 < len(d.files) else ROMFS_EMPTY
            h = romfs_name_hash(d.off, nb) % nbf
            prev_h = fbuck[h]
            struct.pack_into('<IIQQII', ftab, f.off, d.off, sib, f.data_off, f.size, prev_h, len(nb))
            ftab[f.off + 0x20 : f.off + 0x20 + len(nb)] = nb
            fbuck[h] = f.off

    dhash_off = (ROMFS_DATA_START + data + 3) & ~3
    dmeta_off = dhash_off + 4 * nbd
    fhash_off = dmeta_off + dsize
    fmeta_off = fhash_off + 4 * nbf
    total_size = fmeta_off + fsize

    rom_hdr = bytearray(ROMFS_DATA_START)
    struct.pack_into('<10Q', rom_hdr, 0,
                     0x50,
                     dhash_off, 4 * nbd,
                     dmeta_off, dsize,
                     fhash_off, 4 * nbf,
                     fmeta_off, fsize,
                     ROMFS_DATA_START)

    tables = bytearray()
    tables += struct.pack(f'<{nbd}I', *dbuck)
    tables += dtab[:dsize]
    tables += struct.pack(f'<{nbf}I', *fbuck)
    tables += ftab[:fsize]
    assert len(tables) == total_size - dhash_off

    if args.pack_dir is not None:
        args.pack_dir.mkdir(parents=True, exist_ok=True)
        for old in args.pack_dir.glob('romfs_*.pak'):
            old.unlink()
        max_pak_bytes = int(args.max_pak_mb) * 1024 * 1024
        assert 64 * 1024 * 1024 <= max_pak_bytes < (2040 * 1024 * 1024)

        pak_id = 0
        pak_off = 0
        pak_f = open(args.pack_dir / f'romfs_{pak_id}.pak', 'wb')
        recs = bytearray(len(files) * 24)
        total_disk = 0
        for i, f in enumerate(files):
            src_path = args.romfs / f.rel
            raw = src_path.read_bytes()
            disk_sz = len(raw)
            # Align each entry to 16 bytes inside .pak for fast DMA/cache reads
            pad = (-pak_off) & 15
            if pak_off > 0 and pak_off + pad + disk_sz > max_pak_bytes:
                pak_f.close()
                pak_id += 1
                assert pak_id < 16, 'Too many romfs .pak splits (>16)'
                pak_off = 0
                pad = 0
                pak_f = open(args.pack_dir / f'romfs_{pak_id}.pak', 'wb')
            if pad:
                pak_f.write(b'\x00' * pad)
                pak_off += pad
            entry_off = pak_off
            pak_f.write(raw)
            pak_off += disk_sz
            total_disk += disk_sz
            struct.pack_into('>QIIIBBH', recs, i * 24,
                             ROMFS_DATA_START + f.data_off,
                             f.size, entry_off, disk_sz, pak_id, f.enc, 0)
        pak_f.close()
        npaks = pak_id + 1

        # WRFX v2 48-byte header:
        # 0:4 magic, 4:8 ver=2, 8:12 nfiles, 12:20 tables_off, 20:28 tables_size, 28:36 total_size, 36:40 npaks, 40:48 pad
        wrfx_hdr = struct.pack('>4sIIQQQIQ',
                               b'WRFX', 2, len(files),
                               dhash_off, len(tables), total_size,
                               npaks, 0)
        assert len(wrfx_hdr) == 48

        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, 'wb') as out:
            out.write(wrfx_hdr)
            out.write(rom_hdr)
            out.write(tables)
            out.write(recs)

        print(f'[wrfx-v2] wrote {args.out} + {npaks} pak files in {args.pack_dir}: '
              f'{len(dirs)} dirs, {len(files)} files ({wlz4_cnt} WLZ4), '
              f'index={args.out.stat().st_size / 1048576:.2f} MiB, '
              f'paks={total_disk / 1048576:.1f} MiB, virtual={total_size >> 20} MiB in {time.time() - t0:.2f}s')
        generate_bars_sidecar(args.pack_dir, idx_path=args.out, out_path=args.pack_dir / 'wiiu_bars_ima.bin')
        return

    str_buf = bytearray()
    recs = bytearray(len(files) * 24)
    for i, f in enumerate(files):
        poff = len(str_buf)
        str_buf += f.rel.encode('utf-8') + b'\x00'
        struct.pack_into('>QQIB3x', recs, i * 24,
                         ROMFS_DATA_START + f.data_off,
                         f.size, poff, f.enc)

    # Exact 48-byte layout matching fs_wiiu.c:
    # 0:4 magic, 4:8 ver, 8:12 nfiles, 12:20 tables_off, 20:28 tables_size, 28:36 total_size, 36:40 strings_sz, 40:48 pad
    wrfx_hdr = struct.pack('>4sIIQQQIQ',
                           b'WRFX', 1, len(files),
                           dhash_off, len(tables), total_size,
                           len(str_buf), 0)
    assert len(wrfx_hdr) == 48

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'wb') as out:
        out.write(wrfx_hdr)
        out.write(rom_hdr)
        out.write(tables)
        out.write(recs)
        out.write(str_buf)

    print(f'[wrfx] wrote {args.out}: {len(dirs)} dirs, {len(files)} files ({wlz4_cnt} WLZ4), '
          f'index={args.out.stat().st_size / 1048576:.2f} MiB, virtual={total_size >> 20} MiB in {time.time() - t0:.2f}s')


if __name__ == '__main__':
    main()
