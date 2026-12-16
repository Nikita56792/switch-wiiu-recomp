#!/usr/bin/env python3
"""Stage the complete Wii U title tree (code/, content/, meta/) for Cemu 2.6 and NUSPacker WUP packaging.

Uses APFS copy-on-write clones (`cp -cR`) on macOS so multi-GB RomFS/ExeFS trees consume ~0 extra disk bytes.
Automatically sizes `cos.xml` `max_codesize` from the actual Cafe OS Code Area footprint
(`SHT_RPL_FILEINFO` `textSize + trampAddition + loadSize`, excluding `datamem` `.rodata`/`.data`/`.bss`
which Cafe OS allocates in `0x10000000` MEM2 data/heap rather than `max_codesize`) across
acnh.rpx + acnh_rt.rpl + all split acnh_main_*.rpl + acnh_sdk_*.rpl modules.
"""
import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SWITCH_GAME_DIR = Path(os.environ.get("SWITCH_GAME_DIR", str(ROOT / "game")))
DEFAULT_EXEFS = Path(os.environ.get("SWITCH_EXEFS_DIR", str(SWITCH_GAME_DIR / "exefs")))
DEFAULT_ROMFS = ROOT / "build/romfs_wiiu"
DEFAULT_SHADERS = ROOT / "build/shaders/wiiu_shaders.pak"
DEFAULT_RPLS = ROOT / "build/rpls"
DEFAULT_TITLE = ROOT / "build/title"
READRPL = Path("/opt/devkitpro/tools/bin/readrpl")


def clone_file(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    rc = subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True)
    if rc.returncode != 0:
        shutil.copy2(src, dst)


def clone_tree(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["cp", "-cR", str(src), str(dst)], capture_output=True)
    if rc.returncode != 0:
        shutil.copytree(src, dst)


SHT_NOBITS       = 0x00000008
SHT_RPL_FILEINFO = 0x80000004
SHF_ALLOC        = 0x00000002
SHF_RPL_ZLIB     = 0x08000000
CAFE_DATAMEM_LO  = 0x10000000
CAFE_LOADMEM_LO  = 0xC0000000
CAFE_CODE_ALIGN  = 0x00010000  # 64 KiB worst-case per-module Cafe OS Code Area alignment granularity


def _align_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align if val > 0 else 0


def rpl_fileinfo_sizes(path: Path) -> tuple[int, int, int]:
    """Return (text_plus_tramp_bytes, load_bytes, data_bytes) for a Cafe OS RPX/RPL.

    Reads SHT_RPL_FILEINFO directly (big-endian ELF32, decompressing SHF_RPL_ZLIB when set).
    Falls back to summing SHF_ALLOC ELF sections partitioned by Cafe OS address space
    (codemem < 0x10000000, datamem [0x10000000, 0xC0000000), loadmem >= 0xC0000000).
    """
    raw = path.read_bytes()
    if raw[:4] != b"\x7fELF":
        est = path.stat().st_size * 3
        return est, 0, 0

    e_shoff = struct.unpack_from(">I", raw, 32)[0]
    e_shentsize, e_shnum = struct.unpack_from(">HH", raw, 46)
    sec_text = 0
    sec_load = 0
    sec_data = 0
    fi_sizes = None

    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from(">IIIII", raw, off + 4)
        is_zlib = bool(sh_flags & SHF_RPL_ZLIB)
        if sh_type == SHT_RPL_FILEINFO:
            if is_zlib:
                fi_raw = zlib.decompress(raw[sh_offset + 4 : sh_offset + sh_size])
            else:
                fi_raw = raw[sh_offset : sh_offset + sh_size]
            if len(fi_raw) >= 40:
                # RplFileInfo: magic(0), textSize(1), textAlign(2), dataSize(3), dataAlign(4),
                #              loadSize(5), loadAlign(6), tempSize(7), trampAdjust(8), trampAddition(9)
                vals = struct.unpack_from(">IIIIIIIIII", fi_raw, 0)
                fi_text = vals[1] + vals[9]
                fi_data = vals[3]
                fi_load = vals[5]
                fi_sizes = (fi_text, fi_load, fi_data)
        if sh_flags & SHF_ALLOC:
            uncomp = struct.unpack_from(">I", raw, sh_offset)[0] if is_zlib else sh_size
            if CAFE_DATAMEM_LO <= sh_addr < CAFE_LOADMEM_LO:
                sec_data += uncomp
            elif sh_addr >= CAFE_LOADMEM_LO:
                sec_load += uncomp
            elif sh_type != SHT_NOBITS:
                sec_text += uncomp

    if fi_sizes is not None:
        return fi_sizes
    return sec_text, sec_load, sec_data


def rpl_uncompressed_code_bytes(path: Path) -> int:
    """Return Cafe OS Code Area bytes (textSize + trampAddition + loadSize) of an RPX/RPL.

    Excludes datamem (.rodata/.eh_frame/.data/.bss at 0x10000000), which Cafe OS allocates in
    the MEM2 data area / default heap rather than inside cos.xml max_codesize (0x02000000).
    """
    text_sz, load_sz, _data_sz = rpl_fileinfo_sizes(path)
    return text_sz + load_sz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--title", type=Path, default=DEFAULT_TITLE)
    ap.add_argument("--rpx", type=Path, default=ROOT / "build/acnh.rpx")
    ap.add_argument("--rt-rpl", type=Path, default=ROOT / "build/acnh_rt.rpl")
    ap.add_argument("--rpls-dir", type=Path, default=DEFAULT_RPLS)
    ap.add_argument("--exefs", type=Path, default=DEFAULT_EXEFS)
    ap.add_argument("--romfs", type=Path, default=DEFAULT_ROMFS)
    ap.add_argument("--shaders", type=Path, default=DEFAULT_SHADERS)
    ap.add_argument("--skip-romfs", action="store_true", help="Skip cloning RomFS if already staged")
    args = ap.parse_args()

    code_dir = args.title / "code"
    content_dir = args.title / "content"
    meta_dir = args.title / "meta"
    code_dir.mkdir(parents=True, exist_ok=True)
    content_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # 1. Ensure meta + XMLs exist via pack_console.py --meta-only, and always sync
    #    canonical templates (meta.xml, bootMovie.h264) so updates propagate cleanly.
    templates_dir = ROOT / "tools/packaging/templates"
    hero_tpl = templates_dir / "bootHero16x9.png"
    tv_tga = meta_dir / "bootTvTex.tga"
    drc_tga = meta_dir / "bootDrcTex.tga"
    need_meta_regen = (
        not (meta_dir / "meta.xml").exists()
        or not (code_dir / "app.xml").exists()
        or not tv_tga.exists()
        or not drc_tga.exists()
        or (hero_tpl.is_file() and (
            hero_tpl.stat().st_mtime > tv_tga.stat().st_mtime
            or hero_tpl.stat().st_mtime > drc_tga.stat().st_mtime
        ))
    )
    if need_meta_regen:
        subprocess.run([
            sys.executable, str(ROOT / "tools/packaging/pack_console.py"),
            "--meta-only", "--title", str(args.title),
        ], check=True)
    else:
        shutil.copyfile(templates_dir / "meta.xml", meta_dir / "meta.xml")
        shutil.copyfile(templates_dir / "app.xml", code_dir / "app.xml")
    boot_movie_candidates = [templates_dir / "bootMovie.h264"]
    if os.environ.get("WIIU_BOOT_MOVIE"):
        boot_movie_candidates.append(Path(os.environ["WIIU_BOOT_MOVIE"]))
    for bm_cand in boot_movie_candidates:
        if bm_cand.is_file() and bm_cand.stat().st_size > 1000:
            shutil.copyfile(bm_cand, meta_dir / "bootMovie.h264")
            break

    # 2. Stage RPX + acnh_rt.rpl + all split game RPLs into code/
    if not args.rpx.exists():
        sys.exit(f"Missing RPX: {args.rpx}")
    rpx_dst = code_dir / "acnh.rpx"
    clone_file(args.rpx, rpx_dst)
    # Remove any legacy acnh_wiiu.rpx so code/ has a single canonical RPX
    legacy_rpx = code_dir / "acnh_wiiu.rpx"
    if legacy_rpx.exists() or legacy_rpx.is_symlink():
        legacy_rpx.unlink()
    if args.rt_rpl.exists():
        clone_file(args.rt_rpl, code_dir / "acnh_rt.rpl")

    staged_bins = [rpx_dst]
    if (code_dir / "acnh_rt.rpl").exists():
        staged_bins.append(code_dir / "acnh_rt.rpl")

    rpl_sources = [r for r in sorted(args.rpls_dir.glob("*.rpl")) if r.name != "acnh_rt.rpl"] if args.rpls_dir.exists() else []
    if rpl_sources:
        # Remove stale acnh_hot_*.rpl / acnh_main_*.rpl / acnh_sdk_*.rpl only when replacing from rpls_dir
        for old in code_dir.glob("acnh_hot_*.rpl"):
            old.unlink()
        for old in code_dir.glob("acnh_main_*.rpl"):
            old.unlink()
        for old in code_dir.glob("acnh_sdk_*.rpl"):
            old.unlink()
        for rpl in rpl_sources:
            dst = code_dir / rpl.name
            clone_file(rpl, dst)
            staged_bins.append(dst)
    else:
        # Preserve already-staged game RPLs in code_dir so cos.xml max_codesize still includes all 13 modules!
        for existing in sorted(code_dir.glob("acnh_*.rpl")):
            if existing.name == "acnh_rt.rpl":
                continue
            staged_bins.append(existing)

    # 3. Compute exact Cafe OS Code Area footprint (textSize + loadSize, excluding datamem/bss)
    #    and update cos.xml max_codesize.
    #    Cafe OS maps RPX/RPL dataSize (.rodata/.eh_frame/.data/.bss @ 0x10000000) in the MEM2
    #    data area / default heap, NOT inside max_codesize (0x02000000). Counting dataSize inside
    #    max_codesize double-counts ~13.5 MiB of real Wii U physical MEM2!
    total_text = 0
    total_load = 0
    total_data = 0
    total_code_aligned = 0
    print("=== Staged Cafe OS Code Modules ===")
    for b in staged_bins:
        text_sz, load_sz, data_sz = rpl_fileinfo_sizes(b)
        code_sz = text_sz + load_sz
        total_text += text_sz
        total_load += load_sz
        total_data += data_sz
        total_code_aligned += _align_up(text_sz, CAFE_CODE_ALIGN) + _align_up(load_sz, CAFE_CODE_ALIGN)
        print(
            f"  {b.name:22s}: disk={b.stat().st_size / 1048576:6.2f} MiB  "
            f"code+load={code_sz / 1048576:6.2f} MiB "
            f"(text={text_sz / 1048576:5.2f}M load={load_sz / 1048576:4.2f}M)  "
            f"data_mem2={data_sz / 1048576:5.2f}M"
        )

    total_code = total_text + total_load
    # Round up per-module 64 KiB-aligned (textSize + loadSize) to next 1 MiB boundary with >= 1.0 MiB
    # headroom for OSDynLoad import trampolines (~42 KiB), loader metadata, and Aroma hooks
    # (floor 148 MiB = 0x09400000, cap 224 MiB = 0x0E000000).
    needed = ((total_code_aligned + 0x00100000 + 0x000FFFFF) // 0x00100000) * 0x00100000
    max_codesize = max(0x09400000, min(0x0E000000, needed))
    print(
        f"  TOTAL code+load = {total_code / 1048576:.2f} MiB "
        f"(64K-aligned={total_code_aligned / 1048576:.2f} MiB; "
        f"excluded data+bss={total_data / 1048576:.2f} MiB in MEM2) -> "
        f"cos.xml max_codesize = {max_codesize:#010x} ({max_codesize // 1048576} MiB)"
    )

    cos_path = code_dir / "cos.xml"
    cos_txt = (templates_dir / "cos.xml").read_text(encoding="utf-8")
    cos_txt = re.sub(
        r"(<argstr[^>]*>)[^<]*(</argstr>)",
        r"\g<1>acnh.rpx\g<2>",
        cos_txt,
    )
    cos_txt = re.sub(
        r"(<max_codesize[^>]*>)[0-9A-Fa-f]+(</max_codesize>)",
        rf"\g<1>{max_codesize:08X}\g<2>",
        cos_txt,
    )
    cos_txt = re.sub(
        r"(<default_stack1_size[^>]*>)[0-9A-Fa-f]+(</default_stack1_size>)",
        r"\g<1>00020000\g<2>",
        cos_txt,
    )
    for k in (0, 1, 2):
        cos_txt = re.sub(
            rf"(<exception_stack{k}_size[^>]*>)[0-9A-Fa-f]+(</exception_stack{k}_size>)",
            r"\g<1>00004000\g<2>",
            cos_txt,
        )
    cos_path.write_text(cos_txt, encoding="utf-8")

    # 4. Stage ExeFS (main, sdk, main.npdm — skip subsdk0)
    exefs_dst = content_dir / "exefs"
    exefs_dst.mkdir(parents=True, exist_ok=True)
    for nm in ("main", "sdk", "main.npdm"):
        src = args.exefs / nm
        if src.exists():
            clone_file(src, exefs_dst / nm)
    print(f"Staged ExeFS -> {exefs_dst}")

    # 5. Stage wiiu_shaders.pak + wiiu_shader_cb1.bin sidecar
    if args.shaders.exists():
        clone_file(args.shaders, content_dir / "wiiu_shaders.pak")
        print(f"Staged shaders ({args.shaders.stat().st_size / 1048576:.2f} MiB) -> {content_dir / 'wiiu_shaders.pak'}")
    cb1_src = args.shaders.parent / "wiiu_shader_cb1.bin"
    if cb1_src.exists():
        clone_file(cb1_src, content_dir / "wiiu_shader_cb1.bin")
        print(f"Staged CB1 sidecar ({cb1_src.stat().st_size / 1024:.1f} KiB) -> {content_dir / 'wiiu_shader_cb1.bin'}")

    # 6. Stage WRFX v2 packed RomFS containers (romfs_index.bin + romfs_0..N.pak)
    #    Keeping content/ at ~25 files (instead of 66,819 loose files) avoids Wii U IOS-FS 65535 FST limit (Error 157-9999)!
    pak_dir = ROOT / "build/romfs_pak"
    v2_idx = pak_dir / "romfs_index.bin"
    paks = sorted(pak_dir.glob("romfs_*.pak")) if pak_dir.exists() else []
    if v2_idx.exists() and paks:
        clone_file(v2_idx, content_dir / "romfs_index.bin")
        print(f"Staged WRFX v2 romfs_index.bin ({v2_idx.stat().st_size / 1048576:.2f} MiB)")
        for old_pak in content_dir.glob("romfs_*.pak"):
            old_pak.unlink()
        for pak in paks:
            clone_file(pak, content_dir / pak.name)
            print(f"Staged {pak.name} ({pak.stat().st_size / 1048576:.1f} MiB)")
        bars_sidecar = pak_dir / "wiiu_bars_ima.bin"
        if bars_sidecar.exists():
            clone_file(bars_sidecar, content_dir / "wiiu_bars_ima.bin")
            print(f"Staged BARS IMA sidecar ({bars_sidecar.stat().st_size / 1024:.1f} KiB) -> {content_dir / 'wiiu_bars_ima.bin'}")
        # Remove any legacy 66,819-file loose content/romfs tree!
        loose_romfs = content_dir / "romfs"
        if loose_romfs.exists() or loose_romfs.is_symlink():
            if loose_romfs.is_symlink():
                loose_romfs.unlink()
            else:
                shutil.rmtree(loose_romfs)
            print("Removed legacy loose content/romfs/ tree (replaced by WRFX v2 .pak containers)")
    else:
        idx_src = ROOT / "build/romfs_index.bin"
        if idx_src.exists():
            clone_file(idx_src, content_dir / "romfs_index.bin")
            print(f"Staged romfs_index.bin ({idx_src.stat().st_size / 1048576:.2f} MiB)")
        if not args.skip_romfs and args.romfs.exists():
            clone_tree(args.romfs, content_dir / "romfs")
            print(f"Staged RomFS (APFS CoW) -> {content_dir / 'romfs'}")

    # Strip any macOS metadata files
    for junk in list(args.title.rglob(".DS_Store")) + list(args.title.rglob("._*")):
        junk.unlink(missing_ok=True)

    print(f"DONE: Wii U title staged at {args.title}")


if __name__ == "__main__":
    main()
