#!/usr/bin/env python3
"""Fast Bit-Exact .bars IMA-ADPCM Pre-Baker & Boot-Order WRFX v2 .pak Repacker.

Reads an existing WRFX v2 RomFS pack directory (e.g. build/romfs_pak/):
  - romfs_index.bin   (WRFX v2)
  - wiiu_bars_ima.bin (BIMA v1 sidecar)
  - romfs_0..N.pak    (already-converted textures & WLZ4 blobs)

Outputs a repacked WRFX v2 RomFS pack directory (e.g. build/romfs_pak_wave_v/):
  1. Pre-bakes all BIMA-listed Sound/Resource/*.bars files offline using the
     exact C algorithm from runtime/services/fs_wiiu.c via build/bars_ima_baker
     (eliminating runtime PPC IMA-ADPCM transcoding CPU stalls & fixing any
     analytical Melody_* virt_sz underestimates).
  2. Patches FileMeta.size (le64 at sz_rel) inside RomFS tables and updates the
     corresponding 24-byte WRFX v2 records (vsz = disk_sz = baked_sz, enc = 0),
     leaving f_data_off (start), hash tables, and the start-sorted order of
     files[] 100% untouched for O(log N) rom_read_bytes() binary search.
  3. Clusters physical file placement inside romfs_0..N.pak into Boot (Tier 0),
     Title & Island (Tier 1), and Remaining (Tier 2) priority tiers, aligned to
     64 bytes for zero-copy Cafe OS FSReadFileWithPos DMA, enforcing
     MAX_PAK_SIZE <= 1600 MiB (< 2047 MiB FAT32/WFS 32-bit fseek limit).
  4. Emits an updated BIMA v1 wiiu_bars_ima.bin sidecar (count = 0 when 100%
     of banks bake offline) matching (nfiles, tables_size, total_size).
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROMFS_DATA_START = 0x200
ROM_ENC_RAW = 0
ALIGN_BYTES = 64
MAX_PAKS = 16
LIMIT_32BIT_PAK_BYTES = 2047 * 1024 * 1024

# Core cold-boot Sound/Resource/*.bars banks placed first inside Tier 0 Sound/Resource/
BOOT_BARS_PRIORITY = (
    "Bgm_Base.bars",
    "Doubutsugo_",
    "TreeWind.bars",
    "River.bars",
    "Sea.bars",
    "Player.bars",
    "Character_HumanActor.bars",
    "Pl_Footstep.bars",
    "UI_MenuDevice.bars",
    "Env.bars",
    "Npc.bars",
)

# Boot / resident / title / common UI layouts in Tier 0
BOOT_LAYOUT_KEYWORDS = (
    "Boot",
    "Resident",
    "Swkbd",
    "Title",
    "PocketMenu",
    "Common",
    "LCmn",
    "SaveIcon",
    "LoadIcon",
    "Loading",
    "TalkMessage",
    "Talk",
    "KeyGuide",
    "MainScreen",
    "Fade",
    "System",
    "AutoSave",
    "Dialog",
    "Cmn",
)

# Language grouping order inside Message/ (EUru & USen first, contiguous per region)
LANG_ORDER = {
    "EUru": 0,
    "USen": 1,
    "EUen": 2,
    "JPja": 3,
    "EUde": 4,
    "EUfr": 5,
    "EUes": 6,
    "EUit": 7,
    "EUnl": 8,
    "USes": 9,
    "USfr": 10,
    "CNzh": 11,
    "TWzh": 12,
    "KRko": 13,
}


def classify_file_tier(path: str, orig_idx: int) -> tuple[int, ...]:
    """Return a deterministic sort key (tier, sub_bucket, ..., orig_idx) for physical pak order.

    Tier 0: Cold Boot (+9.5s..+42s)
    Tier 1: Title & Island (+42s..+90s)
    Tier 2: All remaining files (preserved in original order)
    """
    # --- Tier 0: Cold Boot ---
    # 1. System/Font/, System/, Shader/, Param/, StaticParam*, Env/
    if path.startswith("System/Font/"):
        return (0, 0, orig_idx)
    if path.startswith("System/"):
        return (0, 1, orig_idx)
    if path.startswith("Shader/"):
        return (0, 2, orig_idx)
    if (
        path.startswith("Param/")
        or path.startswith("Pack/StaticParam")
        or "StaticParam" in path
        or path.startswith("Env/")
    ):
        return (0, 3, orig_idx)

    # 2. Effect/ (boot EffectStaticResHeap & Park_*) + ELink2DB / SLink2DB
    if path.startswith("Effect/"):
        return (0, 10, orig_idx)
    if path.startswith("ELink2/") or path.startswith("SLink2/"):
        return (0, 11, orig_idx)

    # 3. Sound/ metadata + Sound/Resource/*.bars (excluding 1.4 GiB Sound/Resource/Stream/*)
    if path.startswith("Sound/") and not path.startswith("Sound/Resource/Stream/"):
        if path.startswith("Sound/Resource/"):
            fname = path[len("Sound/Resource/") :]
            if fname.endswith(".bars"):
                for rank, pat in enumerate(BOOT_BARS_PRIORITY):
                    if fname == pat or (pat.endswith("_") and fname.startswith(pat)):
                        return (0, 20, rank, orig_idx)
                return (0, 22, orig_idx)
        else:
            # Tiny Sound/{Attenuation,Bgm,Bus,FxParam,Group,LoopAssetList,ResourceList*}
            return (0, 19, orig_idx)

    # 4. Model/FldUnit*, Model/FldProcGrass*, Model/FldOut*_pbc*
    if (
        path.startswith("Model/FldUnit")
        or path.startswith("Model/FldProcGrass")
        or (path.startswith("Model/FldOut") and "_pbc" in path)
    ):
        return (0, 30, orig_idx)

    # 5. Bcsv/, EventFlow/System_*, EventFlow/Demo_*, EventFlow/Boot_*
    if path.startswith("Bcsv/"):
        return (0, 40, orig_idx)
    if (
        path.startswith("EventFlow/System_")
        or path.startswith("EventFlow/Demo_")
        or path.startswith("EventFlow/Boot_")
    ):
        return (0, 41, orig_idx)

    # 6. Message/ grouped by language, EUru & USen first
    if path.startswith("Message/"):
        fname = path[len("Message/") :]
        if fname == "App.msbp":
            return (0, 50, -1, orig_idx)
        reg = ""
        if fname.endswith(".sarc.zs"):
            stem = fname[: -len(".sarc.zs")]
            if "_" in stem:
                reg = stem.rsplit("_", 1)[1]
        return (0, 50, LANG_ORDER.get(reg, 99), orig_idx)

    # 7. Font/, Layout/ (boot/resident/Swkbd/Title/PocketMenu/Common*/SaveIcon/LoadIcon/Talk*/KeyGuide/MainScreen)
    if path.startswith("Font/"):
        return (0, 60, orig_idx)
    if path.startswith("Layout/"):
        fname = path[len("Layout/") :]
        if any(k in fname for k in BOOT_LAYOUT_KEYWORDS):
            return (0, 61, orig_idx)
        return (1, 80, orig_idx)

    # --- Tier 1: Title & Island ---
    if path.startswith("Model/"):
        fname = path[len("Model/") :]
        if fname.startswith("UnitIcon"):
            return (1, 10, orig_idx)
        if fname.startswith("Pl"):  # Player*, Plt*, Plaza*
            return (1, 11, orig_idx)
        if fname.startswith("Fld"):  # Remaining Fld* (incl. FldOut* visual strips)
            return (1, 12, orig_idx)
        if fname.startswith("Plant") or fname.startswith("Tree") or fname.startswith("Env"):
            return (1, 13, orig_idx)
        if fname.startswith("Npc"):
            return (1, 20, orig_idx)
        if fname.startswith("Ftr"):
            return (1, 30, orig_idx)
    if path.startswith("EventFlow/"):
        return (1, 70, orig_idx)
    if (
        path.startswith("AnimationInfo/")
        or path.startswith("AnimationSequence/")
        or path.startswith("Stage/")
        or path.startswith("Rumble/")
    ):
        return (1, 75, orig_idx)

    # --- Tier 2: All remaining files in original order ---
    return (2, 0, orig_idx)


def parse_romfs_paths(
    rom_hdr: bytes,
    tables: bytes | bytearray | memoryview,
    tables_off: int,
    recs: list[tuple[int, int, int, int, int, int]],
) -> list[str]:
    """Reconstruct exact RomFS relative path for every file_idx in recs."""
    (
        hdr_sz,
        dhash_off,
        _dhash_sz,
        dmeta_off,
        dmeta_sz,
        _fhash_off,
        _fhash_sz,
        fmeta_off,
        fmeta_sz,
        data_start,
    ) = struct.unpack_from("<10Q", rom_hdr, 0)
    assert hdr_sz == 0x50 and data_start == ROMFS_DATA_START, "Invalid RomFS header"
    assert dhash_off == tables_off, "RomFS dhash_off != WRFX tables_off"

    dmeta_rel = dmeta_off - tables_off
    fmeta_rel = fmeta_off - tables_off

    dir_info: dict[int, tuple[int, str]] = {}
    off = 0
    while off < dmeta_sz:
        parent, _sib, _cdir, _cfile, _nhash, nlen = struct.unpack_from(
            "<6I", tables, dmeta_rel + off
        )
        name = bytes(tables[dmeta_rel + off + 0x18 : dmeta_rel + off + 0x18 + nlen]).decode(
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
                raise RuntimeError(f"Cycle in DirMeta at off={doff}")
        parts.reverse()
        dir_paths[doff] = "/".join(parts)

    nfiles = len(recs)
    rec_buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (start, vsz, *_rest) in enumerate(recs):
        rec_buckets[(start, vsz)].append(i)

    paths = [""] * nfiles
    assigned = 0
    f_idx = 0
    off = 0
    while off < fmeta_sz:
        parent, _sib, f_data_off, f_size, _nhash, nlen = struct.unpack_from(
            "<IIQQII", tables, fmeta_rel + off
        )
        name = bytes(tables[fmeta_rel + off + 0x20 : fmeta_rel + off + 0x20 + nlen]).decode(
            "utf-8"
        )
        dp = dir_paths[parent]
        rel = f"{dp}/{name}" if dp else name
        vstart = data_start + f_data_off

        if f_idx < nfiles and recs[f_idx][0] == vstart and recs[f_idx][1] == f_size and not paths[f_idx]:
            target_idx = f_idx
        else:
            bucket = rec_buckets.get((vstart, f_size))
            if not bucket:
                raise RuntimeError(f"FileMeta '{rel}' (start={vstart}, sz={f_size}) missing in recs")
            target_idx = bucket.pop(0)
        paths[target_idx] = rel
        assigned += 1
        f_idx += 1
        off += 0x20 + ((nlen + 3) & ~3)

    assert assigned == nfiles, f"Assigned {assigned} paths != nfiles {nfiles}"
    assert all(paths), "Unassigned empty path found in RomFS records"
    return paths


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        chunk = stream.read(n - got)
        if not chunk:
            raise EOFError(f"Unexpected EOF from bars_ima_baker (got {got}/{n})")
        mv[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def _bake_worker_chunk(
    baker_bin: Path,
    src_pak_paths: list[Path],
    jobs: list[tuple[int, str, int, int, int, int, int, int]],
) -> list[tuple[int, bool, int, bytes, bool]]:
    """Run a persistent `bars_ima_baker --batch-stdio` process over a shard of BIMA jobs.

    Each job tuple: (file_idx, path, orig_sz, virt_sz, mode, sz_rel, pak_id, pak_off)
    Returns list of: (file_idx, baked_ok, used_virt_sz, baked_bytes, recovered_exact)
    """
    if not jobs:
        return []

    src_fds = [os.open(str(p), os.O_RDONLY) for p in src_pak_paths]
    proc = subprocess.Popen(
        [str(baker_bin), "--batch-stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None
    results: list[tuple[int, bool, int, bytes, bool]] = []

    def _call_baker(raw: bytes, dst_cap: int, mode: int) -> tuple[bool, int, bytes]:
        proc.stdin.write(struct.pack("<III", len(raw), dst_cap, mode))
        proc.stdin.write(raw)
        proc.stdin.flush()
        resp = _read_exact(proc.stdout, 8)
        ok_u, final_sz = struct.unpack("<II", resp)
        if ok_u == 1:
            baked = _read_exact(proc.stdout, dst_cap)
            return True, final_sz, baked
        return False, 0, b""

    try:
        for file_idx, path, orig_sz, virt_sz, mode, _sz_rel, pak_id, pak_off in jobs:
            raw = os.pread(src_fds[pak_id], orig_sz, pak_off)
            if len(raw) != orig_sz:
                raise IOError(f"Short pread for {path}: {len(raw)} != {orig_sz}")

            ok, final_sz, baked = _call_baker(raw, virt_sz, mode)
            if ok:
                if baked[:4] != b"BARS" or len(baked) != virt_sz or final_sz > virt_sz:
                    raise RuntimeError(
                        f"Invalid baked BARS output for {path}: magic={baked[:4]!r} len={len(baked)} final={final_sz}"
                    )
                results.append((file_idx, True, virt_sz, baked, False))
                continue

            # Analytical virt_sz underestimate (e.g., Melody_NpcNormal_squ* heuristic):
            # Retry with dst_cap=orig_sz to determine exact compressed final_sz, then re-bake at exact final_sz!
            ok_probe, exact_sz, _probe_buf = _call_baker(raw, orig_sz, mode)
            if ok_probe and 16 <= exact_sz < orig_sz and (orig_sz - exact_sz) >= 32768:
                ok_exact, final_sz2, baked_exact = _call_baker(raw, exact_sz, mode)
                if (
                    ok_exact
                    and final_sz2 == exact_sz
                    and len(baked_exact) == exact_sz
                    and baked_exact[:4] == b"BARS"
                ):
                    results.append((file_idx, True, exact_sz, baked_exact, True))
                    continue

            results.append((file_idx, False, orig_sz, b"", False))

        proc.stdin.write(struct.pack("<III", 0, 0, 0))
        proc.stdin.flush()
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"bars_ima_baker --batch-stdio exited with status {rc}")
    finally:
        for fd in src_fds:
            os.close(fd)
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    return results


def repack_romfs(
    src_dir: Path,
    dst_dir: Path,
    baker_bin: Path,
    max_pak_mb: int,
    align: int,
    workers: int,
) -> None:
    t_start = time.perf_counter()

    if src_dir.resolve() == dst_dir.resolve():
        raise ValueError("--dst-dir must be distinct from --src-dir (never overwrite in place)")
    if not baker_bin.is_file():
        raise FileNotFoundError(f"bars_ima_baker binary not found: {baker_bin}")
    if align <= 0 or (align & (align - 1)) != 0:
        raise ValueError(f"--align must be a power of 2 (got {align})")

    max_pak_bytes = max_pak_mb * 1024 * 1024
    if not (64 * 1024 * 1024 <= max_pak_bytes < LIMIT_32BIT_PAK_BYTES):
        raise ValueError(f"--max-pak-mb={max_pak_mb} out of safe range [64, 2046]")

    # 1. Read source WRFX v2 index
    src_idx_path = src_dir / "romfs_index.bin"
    idx_bytes = src_idx_path.read_bytes()
    magic, ver, nfiles, tables_off, tables_size, total_size, src_npaks, pad = struct.unpack_from(
        ">4sIIQQQIQ", idx_bytes, 0
    )
    assert magic == b"WRFX" and ver == 2, f"Expected WRFX v2 in {src_idx_path}"
    assert pad == 0, f"Unexpected WRFX pad={pad}"
    expected_idx_len = 48 + ROMFS_DATA_START + tables_size + nfiles * 24
    assert len(idx_bytes) == expected_idx_len, (
        f"WRFX index length mismatch: {len(idx_bytes)} != {expected_idx_len}"
    )

    rom_hdr = bytes(idx_bytes[48 : 48 + ROMFS_DATA_START])
    tables = bytearray(idx_bytes[48 + ROMFS_DATA_START : 48 + ROMFS_DATA_START + tables_size])
    recs_off = 48 + ROMFS_DATA_START + tables_size

    recs: list[tuple[int, int, int, int, int, int]] = []
    for i in range(nfiles):
        start, vsz, pak_off, disk_sz, pid, enc, _rsv = struct.unpack_from(
            ">QIIIBBH", idx_bytes, recs_off + i * 24
        )
        recs.append((start, vsz, pak_off, disk_sz, pid, enc))

    src_pak_paths = [src_dir / f"romfs_{p}.pak" for p in range(src_npaks)]
    src_pak_sizes = [p.stat().st_size for p in src_pak_paths]
    src_total_pak_bytes = sum(src_pak_sizes)

    t_parse = time.perf_counter()
    paths = parse_romfs_paths(rom_hdr, tables, tables_off, recs)
    print(
        f"[1/4] Parsed WRFX v2 ({nfiles:,} files, {src_npaks} paks = "
        f"{src_total_pak_bytes / 1048576:.2f} MiB) in {time.perf_counter() - t_parse:.2f}s"
    )

    # 2. Parse BIMA v1 sidecar and pre-bake all listed .bars banks in parallel
    t_bake0 = time.perf_counter()
    src_bima_path = src_dir / "wiiu_bars_ima.bin"
    bima_bytes = src_bima_path.read_bytes()
    b_magic, b_ver, b_cnt, b_nfiles, b_tsz, b_totsz = struct.unpack_from(">4sIIIQQ", bima_bytes, 0)
    assert b_magic == b"BIMA" and b_ver == 1, f"Expected BIMA v1 in {src_bima_path}"
    assert b_nfiles == nfiles and b_tsz == tables_size and b_totsz == total_size, (
        "BIMA header does not match source romfs_index.bin"
    )
    assert len(bima_bytes) == 32 + b_cnt * 24, "BIMA file truncated"

    bima_jobs: list[tuple[int, str, int, int, int, int, int, int]] = []
    bima_meta: dict[int, tuple[int, int, int, int]] = {}
    for i in range(b_cnt):
        file_idx, orig_sz, virt_sz, mode, sz_rel = struct.unpack_from(
            ">IIIB3xQ", bima_bytes, 32 + i * 24
        )
        start, rec_vsz, pak_off, disk_sz, pid, enc = recs[file_idx]
        assert enc == ROM_ENC_RAW and rec_vsz == orig_sz and disk_sz == orig_sz, (
            f"Unexpected source record for BIMA entry idx={file_idx} ({paths[file_idx]})"
        )
        cur_table_sz = struct.unpack_from("<Q", tables, sz_rel)[0]
        assert cur_table_sz == orig_sz, (
            f"FileMeta.size mismatch at sz_rel={sz_rel}: {cur_table_sz} != {orig_sz}"
        )
        bima_meta[file_idx] = (orig_sz, virt_sz, mode, sz_rel)
        bima_jobs.append((file_idx, paths[file_idx], orig_sz, virt_sz, mode, sz_rel, pid, pak_off))

    # Sort jobs by physical (pak_id, pak_off) for sequential reads, then distribute round-robin
    bima_jobs.sort(key=lambda j: (j[6], j[7]))
    n_workers = max(1, min(workers, len(bima_jobs))) if bima_jobs else 1
    shards = [bima_jobs[w::n_workers] for w in range(n_workers)]

    baked_blobs: dict[int, bytes] = {}
    baked_sizes: dict[int, int] = {}
    recovered_list: list[tuple[str, int, int, int]] = []
    unbaked_entries: list[tuple[int, int, int, int, int]] = []
    tot_bars_orig = 0
    tot_bars_baked = 0

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_bake_worker_chunk, baker_bin, src_pak_paths, sh) for sh in shards]
        for fut in futs:
            for file_idx, ok, used_virt_sz, blob, recovered_exact in fut.result():
                orig_sz, old_virt_sz, mode, sz_rel = bima_meta[file_idx]
                start = recs[file_idx][0]
                next_start = recs[file_idx + 1][0] if (file_idx + 1) < nfiles else tables_off
                if ok:
                    assert start + used_virt_sz <= next_start, (
                        f"Virtual span overflow for idx={file_idx}: {start}+{used_virt_sz} > {next_start}"
                    )
                    assert len(blob) == used_virt_sz and blob[:4] == b"BARS"
                    # Patch 8-byte LE FileMeta.size inside RomFS tables; leave f_data_off & hash tables untouched!
                    struct.pack_into("<Q", tables, sz_rel, used_virt_sz)
                    baked_blobs[file_idx] = blob
                    baked_sizes[file_idx] = used_virt_sz
                    tot_bars_orig += orig_sz
                    tot_bars_baked += used_virt_sz
                    if recovered_exact:
                        recovered_list.append((paths[file_idx], orig_sz, old_virt_sz, used_virt_sz))
                else:
                    unbaked_entries.append((file_idx, orig_sz, old_virt_sz, mode, sz_rel))

    unbaked_entries.sort(key=lambda e: e[0])
    print(
        f"[2/4] Baked {len(baked_blobs)}/{b_cnt} .bars banks offline "
        f"({tot_bars_orig / 1048576:.2f} MiB -> {tot_bars_baked / 1048576:.2f} MiB, "
        f"-{(tot_bars_orig - tot_bars_baked) / 1048576:.2f} MiB) "
        f"using {n_workers} workers in {time.perf_counter() - t_bake0:.2f}s"
    )
    if recovered_list:
        print(
            f"      Recovered {len(recovered_list)} bank(s) whose BIMA heuristic virt_sz underestimated exact IMA size:"
        )
        for rpath, rorig, rold, rexact in sorted(recovered_list):
            print(
                f"        - {rpath}: orig={rorig:,} B, old_virt={rold:,} B -> exact_baked={rexact:,} B "
                f"(+{rexact - rold:,} B vs old estimate, -{rorig - rexact:,} B vs orig)"
            )
    if unbaked_entries:
        print(f"      WARNING: {len(unbaked_entries)} bank(s) left unbaked in wiiu_bars_ima.bin")

    # 3. Compute Boot / Title / Island clustered physical write order
    t_pack0 = time.perf_counter()
    order_items = [(classify_file_tier(paths[i], i), i) for i in range(nfiles)]
    order_items.sort(key=lambda x: x[0])

    dst_dir.mkdir(parents=True, exist_ok=True)
    for old_pak in dst_dir.glob("romfs_*.pak"):
        old_pak.unlink()

    # Keep updated 24-byte WRFX v2 records in EXACT original start-sorted order!
    out_recs = bytearray(nfiles * 24)
    src_fds = [os.open(str(p), os.O_RDONLY) for p in src_pak_paths]

    pak_id = 0
    pak_off = 0
    pak_fp = open(dst_dir / f"romfs_{pak_id}.pak", "wb", buffering=8 * 1024 * 1024)
    dst_pak_sizes: list[int] = []

    tier_counts = [0, 0, 0]
    tier_spans: dict[int, list[tuple[int, int, int]]] = {0: [], 1: [], 2: []}
    cur_tier_start: dict[int, tuple[int, int] | None] = {0: None, 1: None, 2: None}
    cur_tier_end: dict[int, tuple[int, int] | None] = {0: None, 1: None, 2: None}
    pad_zeros = b"\x00" * align

    try:
        for sort_key, file_idx in order_items:
            tier = sort_key[0]
            start, orig_vsz, src_pak_off, src_disk_sz, src_pid, orig_enc = recs[file_idx]

            if file_idx in baked_blobs:
                payload = baked_blobs.pop(file_idx)
                new_vsz = len(payload)
                new_disk_sz = new_vsz
                new_enc = ROM_ENC_RAW
            else:
                new_vsz = orig_vsz
                new_disk_sz = src_disk_sz
                new_enc = orig_enc
                if new_disk_sz > 0:
                    payload = os.pread(src_fds[src_pid], new_disk_sz, src_pak_off)
                    if len(payload) != new_disk_sz:
                        raise IOError(
                            f"Short pread for idx={file_idx} ({paths[file_idx]}): {len(payload)} != {new_disk_sz}"
                        )
                else:
                    payload = b""

            pad = (-pak_off) & (align - 1)
            if pak_off > 0 and pak_off + pad + new_disk_sz > max_pak_bytes:
                pak_fp.close()
                dst_pak_sizes.append(pak_off)
                pak_id += 1
                assert pak_id < MAX_PAKS, f"Exceeded MAX_PAKS={MAX_PAKS}"
                pak_off = 0
                pad = 0
                pak_fp = open(dst_dir / f"romfs_{pak_id}.pak", "wb", buffering=8 * 1024 * 1024)

            if pad:
                pak_fp.write(pad_zeros[:pad])
                pak_off += pad

            entry_off = pak_off
            assert (entry_off & (align - 1)) == 0
            if new_disk_sz > 0:
                pak_fp.write(payload)
                pak_off += new_disk_sz
            assert pak_off <= max_pak_bytes and pak_off < LIMIT_32BIT_PAK_BYTES

            # Write 24-byte WRFX v2 record at original start-sorted index `file_idx`!
            struct.pack_into(
                ">QIIIBBH",
                out_recs,
                file_idx * 24,
                start,
                new_vsz,
                entry_off,
                new_disk_sz,
                pak_id,
                new_enc,
                0,
            )

            tier_counts[tier] += 1
            if cur_tier_start[tier] is None:
                cur_tier_start[tier] = (pak_id, entry_off)
            cur_tier_end[tier] = (pak_id, pak_off)

        pak_fp.close()
        dst_pak_sizes.append(pak_off)
    finally:
        for fd in src_fds:
            os.close(fd)
        if not pak_fp.closed:
            pak_fp.close()

    dst_npaks = len(dst_pak_sizes)
    dst_total_pak_bytes = sum(dst_pak_sizes)
    print(
        f"[3/4] Repacked {nfiles:,} files into {dst_npaks} paks "
        f"({dst_total_pak_bytes / 1048576:.2f} MiB, {align}B aligned) "
        f"in {time.perf_counter() - t_pack0:.2f}s"
    )
    for p, sz in enumerate(dst_pak_sizes):
        print(f"      romfs_{p}.pak: {sz:,} B ({sz / 1048576:.2f} MiB)")

    for t in (0, 1, 2):
        s_pos = cur_tier_start[t]
        e_pos = cur_tier_end[t]
        if s_pos and e_pos:
            if s_pos[0] == e_pos[0]:
                span_mb = (e_pos[1] - s_pos[1]) / 1048576.0
                span_str = (
                    f"romfs_{s_pos[0]}.pak [0x{s_pos[1]:08x}..0x{e_pos[1]:08x}) ({span_mb:.2f} MiB)"
                )
            else:
                span_str = (
                    f"romfs_{s_pos[0]}.pak:0x{s_pos[1]:08x} .. "
                    f"romfs_{e_pos[0]}.pak:0x{e_pos[1]:08x}"
                )
            print(f"      Tier {t}: {tier_counts[t]:6,d} files -> {span_str}")

    # 4. Write WRFX v2 romfs_index.bin & BIMA v1 wiiu_bars_ima.bin
    t_idx0 = time.perf_counter()
    out_wrfx_hdr = struct.pack(
        ">4sIIQQQIQ",
        b"WRFX",
        2,
        nfiles,
        tables_off,
        tables_size,
        total_size,
        dst_npaks,
        0,
    )
    assert len(out_wrfx_hdr) == 48

    out_idx_path = dst_dir / "romfs_index.bin"
    with open(out_idx_path, "wb") as f_out:
        f_out.write(out_wrfx_hdr)
        f_out.write(rom_hdr)
        f_out.write(tables)
        f_out.write(out_recs)

    out_bima = bytearray(32 + len(unbaked_entries) * 24)
    struct.pack_into(
        ">4sIIIQQ",
        out_bima,
        0,
        b"BIMA",
        1,
        len(unbaked_entries),
        nfiles,
        tables_size,
        total_size,
    )
    for i, (fidx, osz, vsz, mode, sz_rel) in enumerate(unbaked_entries):
        struct.pack_into(">IIIB3xQ", out_bima, 32 + i * 24, fidx, osz, vsz, mode, sz_rel)

    out_bima_path = dst_dir / "wiiu_bars_ima.bin"
    out_bima_path.write_bytes(out_bima)

    elapsed = time.perf_counter() - t_start
    delta_bytes = src_total_pak_bytes - dst_total_pak_bytes
    print(
        f"[4/4] Wrote {out_idx_path.name} ({out_idx_path.stat().st_size:,} B) + "
        f"{out_bima_path.name} ({len(out_bima)} B, count={len(unbaked_entries)}) "
        f"in {time.perf_counter() - t_idx0:.2f}s"
    )
    print()
    print("=== REPACK SUMMARY ===")
    print(
        f"Total pak size : {src_total_pak_bytes / 1048576:.2f} MiB -> "
        f"{dst_total_pak_bytes / 1048576:.2f} MiB ({-delta_bytes / 1048576:+.2f} MiB)"
    )
    print(f"Baked BARS     : {len(baked_sizes)}/{b_cnt} (BIMA runtime count={len(unbaked_entries)})")
    print(f"Wall time      : {elapsed:.2f}s")


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    acnh_root = script_dir.parent.parent

    ap = argparse.ArgumentParser(
        description="Fast offline .bars IMA-ADPCM baker + boot-order WRFX v2 .pak repacker."
    )
    ap.add_argument(
        "--src-dir",
        type=Path,
        default=acnh_root / "build" / "romfs_pak",
        help="Source WRFX v2 pack directory (default: build/romfs_pak)",
    )
    ap.add_argument(
        "--dst-dir",
        type=Path,
        default=acnh_root / "build" / "romfs_pak_wave_v",
        help="Destination WRFX v2 pack directory (default: build/romfs_pak_wave_v)",
    )
    ap.add_argument(
        "--baker",
        type=Path,
        default=acnh_root / "build" / "bars_ima_baker",
        help="Path to compiled bars_ima_baker host binary (default: build/bars_ima_baker)",
    )
    ap.add_argument(
        "--max-pak-mb",
        type=int,
        default=1600,
        help="Max MiB per romfs_<N>.pak split (default: 1600, must be < 2047)",
    )
    ap.add_argument(
        "--align",
        type=int,
        default=ALIGN_BYTES,
        help="Physical pak_off byte alignment (default: 64)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Parallel bars_ima_baker worker count (default: min(8, cpu_count))",
    )
    args = ap.parse_args()

    repack_romfs(
        src_dir=args.src_dir,
        dst_dir=args.dst_dir,
        baker_bin=args.baker,
        max_pak_mb=args.max_pak_mb,
        align=args.align,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
