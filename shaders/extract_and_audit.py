#!/usr/bin/env python3
"""Extract all Maxwell shaders from Switch RomFS/ExeFS (supporting optional Pack/ZsDic multi-dict Zstd) and audit."""
import argparse
from collections import Counter, defaultdict
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import lz4.block
import zstandard

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
SWITCH_GAME_DIR = Path(os.environ.get("SWITCH_GAME_DIR", str(REPO_ROOT / "game")))

DEFAULT_ROMFS = Path(os.environ.get("SWITCH_ROMFS_DIR", str(SWITCH_GAME_DIR / "romfs")))
DEFAULT_EXEFS = Path(os.environ.get("SWITCH_EXEFS_DIR", str(SWITCH_GAME_DIR / "exefs")))
DEFAULT_VARIANTS = Path(os.environ.get("SHADER_VARIANTS_FILE", str(REPO_ROOT / "specs/shader_variants.txt")))
DEFAULT_OUT = REPO_ROOT / "build/shaders"
DEFAULT_CLI = SCRIPT_DIR / "maxwell_cli"

SHADER_MAGICS = (
    b"BNSH\x00\x00\x00\x00",
    b"BAHS\x09\x00\x00\x00",
    b"\x78\x56\x34\x12",
    b"\x79\x56\x34\x12",
)

SHADER_SUBDIRS = (
    "Shader",
    "Lib",
    "UI",
    "Effect",
    "Layout",
    "System",
    "Swkbd",
    "Pack",
    "Font",
    "Env",
    "Stage",
    "BDLI",
)


def _has_shader_magic(buf: bytes) -> bool:
    return any(m in buf for m in SHADER_MAGICS)


def _parse_sarc(data: bytes) -> dict[str, bytes]:
    """Parse a little-endian Nintendo SARC archive into {name: bytes}."""
    if len(data) < 0x20 or data[:4] != b"SARC":
        return {}
    bom = struct.unpack_from("<H", data, 6)[0]
    if bom != 0xFEFF:
        return {}
    hdr_sz = struct.unpack_from("<H", data, 4)[0]
    data_off = struct.unpack_from("<I", data, 12)[0]
    sfat_off = hdr_sz
    if sfat_off + 12 > len(data) or data[sfat_off : sfat_off + 4] != b"SFAT":
        return {}
    sfat_hdr_sz, node_cnt = struct.unpack_from("<HH", data, sfat_off + 4)
    nodes_off = sfat_off + sfat_hdr_sz
    sfnt_off = nodes_off + node_cnt * 16
    if sfnt_off + 8 > len(data) or data[sfnt_off : sfnt_off + 4] != b"SFNT":
        return {}
    sfnt_hdr_sz = struct.unpack_from("<H", data, sfnt_off + 4)[0]
    str_base = sfnt_off + sfnt_hdr_sz
    out: dict[str, bytes] = {}
    for i in range(node_cnt):
        noff = nodes_off + i * 16
        if noff + 16 > len(data):
            break
        _nhash, name_flags, ds, de = struct.unpack_from("<IIII", data, noff)
        if name_flags & 0x01000000:
            soff = str_base + (name_flags & 0xFFFFFF) * 4
            z = data.find(b"\x00", soff)
            name = data[soff:z].decode("utf-8", "replace") if z >= 0 else f"node_{i}"
        else:
            name = f"node_{i}"
        if data_off + de <= len(data):
            out[name] = data[data_off + ds : data_off + de]
    return out


class ZsDicDecompressor:
    """Multi-dictionary Zstd decompressor backed by Pack/ZsDic.pack.zs when present in RomFS."""

    def __init__(self, romfs_dir: Path | None = None):
        self.plain = zstandard.ZstdDecompressor()
        self.by_id: dict[int, zstandard.ZstdDecompressor] = {}
        self.dict_names: dict[int, str] = {}
        if romfs_dir is not None:
            self.load_from_romfs(romfs_dir)

    def load_from_romfs(self, romfs_dir: Path) -> None:
        candidates = [
            romfs_dir / "Pack" / "ZsDic.pack.zs",
            romfs_dir / "Pack" / "ZsDic.pack",
        ]
        for p in candidates:
            if not p.is_file():
                continue
            try:
                raw = p.read_bytes()
                if raw[:4] == b"\x28\xb5\x2f\xfd":
                    raw = self.plain.decompress(raw, max_output_size=64 * 1024 * 1024)
                entries = _parse_sarc(raw)
                for name, blob in entries.items():
                    if not name.endswith(".zsdic") or not blob:
                        continue
                    cdict = zstandard.ZstdCompressionDict(blob)
                    did = cdict.dict_id()
                    self.by_id[did] = zstandard.ZstdDecompressor(dict_data=cdict)
                    self.dict_names[did] = name
                if self.by_id:
                    return
            except Exception:
                continue

    def decompress(self, raw: bytes, max_output_size: int = 256 * 1024 * 1024) -> bytes:
        if len(raw) < 4 or raw[:4] != b"\x28\xb5\x2f\xfd":
            return raw
        did = 0
        try:
            did = zstandard.get_frame_parameters(raw).dict_id
        except Exception:
            did = 0
        dctx = self.by_id.get(did, self.plain)
        try:
            return dctx.decompress(raw, max_output_size=max_output_size)
        except Exception:
            # Streaming fallback for frames without content_size or mismatched dict ID
            for cand in ([dctx] + ([self.plain] if dctx is not self.plain else []) + list(self.by_id.values())):
                try:
                    with cand.stream_reader(io.BytesIO(raw)) as r:
                        return r.read()
                except Exception:
                    continue
            raise

# Exact NVN format -> ShaderKey kind (0=float, 1=sint, 2=uint) from nx-main/runtime/nvn/vulkan/exec.c
ATTR_UINT_FMTS = {0x03, 0x08, 0x0B, 0x0F, 0x14, 0x17, 0x1B, 0x20, 0x23, 0x27, 0x2C, 0x2F, 0x3E}
ATTR_SINT_FMTS = {0x04, 0x09, 0x0C, 0x10, 0x15, 0x18, 0x1C, 0x21, 0x24, 0x28, 0x2D, 0x30}
RT_UINT_FMTS = {0x03, 0x08, 0x0B, 0x0F, 0x14, 0x17, 0x27, 0x2C, 0x2F, 0x3E}
RT_SINT_FMTS = {0x04, 0x09, 0x0C, 0x10, 0x15, 0x18, 0x28, 0x2D, 0x30}


def attr_kind(fmt: int) -> int:
    if fmt in ATTR_UINT_FMTS:
        return 2
    if fmt in ATTR_SINT_FMTS:
        return 1
    return 0


def rt_kind(fmt: int) -> int:
    if fmt in RT_UINT_FMTS:
        return 2
    if fmt in RT_SINT_FMTS:
        return 1
    return 0


def parse_variants(path: Path) -> list[dict]:
    records = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        kind = parts[0]
        kv = {}
        for tok in parts[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        if kind == "C":
            cs = kv["cs"].lower().zfill(16)
            local = [int(x) for x in kv.get("l", "1,1,1").split(",")]
            cp = kv.get("cp", "").lower().zfill(16) if "cp" in kv else ""
            cc = [int(x, 16) for x in kv.get("cc", "0/0").split("/")]
            records.append({
                "line": lineno,
                "kind": "C",
                "cs": cs,
                "local": local,
                "cp": cp,
                "cc": cc,
            })
        elif kind == "G":
            vs = kv["vs"].lower().zfill(16)
            fs = kv["fs"].lower().zfill(16)
            flags = int(kv.get("f", "0"), 16)
            attribs = [int(x, 16) for x in kv["a"].split(",") if x] if kv.get("a") else []
            colors = []
            for tok in (kv.get("c", "").split(",") if kv.get("c") else []):
                if not tok:
                    continue
                fmt_hex = tok.split(":")[0]
                colors.append(int(fmt_hex, 16))
            vp = kv.get("vp", "").lower().zfill(16) if "vp" in kv else ""
            fp = kv.get("fp", "").lower().zfill(16) if "fp" in kv else ""
            vc = [int(x, 16) for x in kv.get("vc", "0/0").split("/")]
            fc = [int(x, 16) for x in kv.get("fc", "0/0").split("/")]
            records.append({
                "line": lineno,
                "kind": "G",
                "vs": vs,
                "fs": fs,
                "flags": flags,
                "attribs": attribs,
                "attr_kinds": [attr_kind(a & 0xFF) for a in attribs],
                "colors": colors,
                "rt_kinds": [rt_kind(c) for c in colors[:8]],
                "depth": int(kv.get("d", "0"), 16),
                "channel_mask": int(kv.get("m", "f"), 16),
                "blend_on": int(kv.get("b", "0"), 16),
                "vp": vp,
                "vc": vc,
                "fp": fp,
                "fc": fc,
            })
    return records


def extract_exefs_nso_segments(exefs_dir: Path, tmp_dir: Path) -> list[Path]:
    """Decompress NSO0 rodata/data segments from ExeFS binaries (main, sdk, subsdk0)."""
    out_files = []
    if not exefs_dir.is_dir():
        return out_files
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(exefs_dir.iterdir()):
        if not p.is_file():
            continue
        raw = p.read_bytes()
        if len(raw) < 0x100 or raw[:4] != b"NSO0":
            continue
        flags = struct.unpack_from("<I", raw, 0x0C)[0]
        for sg, sname in ((1, "rodata"), (2, "data")):
            foff, _moff, size = struct.unpack_from("<III", raw, 0x10 + 16 * sg)
            csize = struct.unpack_from("<I", raw, 0x60 + 4 * sg)[0]
            if size == 0 or foff + csize > len(raw):
                continue
            if flags & (1 << sg):
                seg = lz4.block.decompress(raw[foff : foff + csize], uncompressed_size=size)
            else:
                seg = raw[foff : foff + size]
            if _has_shader_magic(seg):
                out_p = tmp_dir / f"{p.name}_{sname}.bin"
                out_p.write_bytes(seg)
                out_files.append(out_p)
    return out_files


def extract_zs_shader_files(romfs_dir: Path, tmp_dir: Path) -> list[Path]:
    """Decompress Zstd (.zs) files in shader-bearing RomFS subdirs (auto-loading Pack/ZsDic.pack.zs if present)."""
    out_files = []
    if not romfs_dir.is_dir():
        return out_files
    zs_dec = ZsDicDecompressor(romfs_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    seen_paths: set[Path] = set()
    for sub in SHADER_SUBDIRS:
        d = romfs_dir / sub
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.zs")):
            if p in seen_paths or p.name == "ZsDic.pack.zs":
                continue
            seen_paths.add(p)
            try:
                raw = p.read_bytes()
                dec = zs_dec.decompress(raw)
            except Exception:
                continue
            if _has_shader_magic(dec):
                rel_safe = p.relative_to(romfs_dir).as_posix().replace("/", "__")
                out_p = tmp_dir / f"{rel_safe}.bin"
                out_p.write_bytes(dec)
                out_files.append(out_p)
    return out_files


def run_batch_translate(cli_bin: Path, rows: list[list[str]], work_dir: Path, name: str) -> list[dict]:
    if not rows:
        return []
    tsv_path = work_dir / f"batch_{name}.tsv"
    tsv_path.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    res = subprocess.run(
        [str(cli_bin), "batch", str(tsv_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        creationflags=_SUBPROCESS_FLAGS,
    )
    results = []
    for line in res.stdout.splitlines():
        line = line.strip()
        if line:
            results.append(json.loads(line))
    if res.returncode != 0:
        # maxwell_cli batch exits 1 when >=1 individual shader returns {"ok":false} while still
        # emitting one JSON result per input row; any other exit code, truncated output, or
        # 100% failure indicates a fatal CLI/launch error.
        if res.returncode != 1 or len(results) != len(rows) or not any(r.get("ok") for r in results):
            raise RuntimeError(
                f"maxwell_cli batch ({name}) failed with exit code {res.returncode} "
                f"(expected {len(rows)} rows, got {len(results)}): "
                f"{(res.stderr or res.stdout).strip()[:500]}"
            )
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--romfs", type=Path, default=DEFAULT_ROMFS)
    ap.add_argument("--exefs", type=Path, default=DEFAULT_EXEFS)
    ap.add_argument("--variants", type=Path, default=DEFAULT_VARIANTS)
    ap.add_argument("--cli", type=Path, default=DEFAULT_CLI)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    records = parse_variants(args.variants) if args.variants and args.variants.is_file() else []
    g_recs = [r for r in records if r["kind"] == "G"]
    c_recs = [r for r in records if r["kind"] == "C"]

    # Build target list for raw 0x12345678 scanning in addition to BNSH/BAHS extraction
    target_rows = set()
    for r in g_recs:
        if r["vp"] and r["vc"][0]:
            target_rows.add(f"{r['vp']} {r['vs']} {r['vc'][0]:x} {r['vc'][1]:x} vs")
        if r["fp"] and r["fc"][0]:
            target_rows.add(f"{r['fp']} {r['fs']} {r['fc'][0]:x} {r['fc'][1]:x} fs")
    targets_path = args.out / "targets.tsv"
    targets_path.write_text("\n".join(sorted(target_rows)) + "\n", encoding="utf-8")

    # Decompress ExeFS NSO0 segments and Zstd (.zs) shader-bearing files using Pack/ZsDic.pack.zs
    exefs_bins = extract_exefs_nso_segments(args.exefs, args.out / "tmp_exefs")
    zs_bins = extract_zs_shader_files(args.romfs, args.out / "tmp_zs")

    # Scan RomFS shader-bearing directories
    scan_dirs = []
    for sub in SHADER_SUBDIRS:
        p = args.romfs / sub
        if p.exists():
            scan_dirs.append(str(p))
    if exefs_bins:
        scan_dirs.append(str(args.out / "tmp_exefs"))
    if zs_bins:
        scan_dirs.append(str(args.out / "tmp_zs"))

    cmd = [str(args.cli), "scan", "--out", str(args.out), "--targets", str(targets_path)] + scan_dirs
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"maxwell_cli scan failed with exit code {res.returncode}: "
            f"{(res.stderr or res.stdout).strip()[:500]}"
        )
    stdout_lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
    if not stdout_lines:
        raise RuntimeError("maxwell_cli scan produced empty output")
    scan_summary = json.loads(stdout_lines[-1])

    # Load extracted index
    idx_path = Path(scan_summary["index"])
    extracted = []
    by_hash_stage = {}
    by_hash = defaultdict(list)
    stage_counts = Counter()
    source_file_counts = Counter()
    for line in idx_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ent = json.loads(line)
        ent["blob_path"] = str(args.out / "blobs" / f"{ent['stage']}_{ent['hash']}.bin")
        extracted.append(ent)
        by_hash_stage[(ent["hash"], ent["stage"])] = ent
        by_hash[ent["hash"]].append(ent)
        stage_counts[ent["stage"]] += 1
        source_file_counts[ent["file"]] += 1

    # Match shader_variants.txt
    active_vs_hashes = sorted({r["vs"] for r in g_recs})
    active_fs_hashes = sorted({r["fs"] for r in g_recs})
    active_cs_hashes = sorted({r["cs"] for r in c_recs})

    matched_vs = [h for h in active_vs_hashes if (h, "vs") in by_hash_stage]
    missing_vs = [h for h in active_vs_hashes if (h, "vs") not in by_hash_stage]
    matched_fs = [h for h in active_fs_hashes if (h, "fs") in by_hash_stage]
    missing_fs = [h for h in active_fs_hashes if (h, "fs") not in by_hash_stage]
    matched_cs = [h for h in active_cs_hashes if (h, "cs") in by_hash_stage]
    missing_cs = [h for h in active_cs_hashes if (h, "cs") not in by_hash_stage]

    # Translate ALL extracted compute shaders to audit them completely!
    cs_glsl_dir = args.out / "compute_glsl"
    cs_glsl_dir.mkdir(parents=True, exist_ok=True)
    all_cs = [e for e in extracted if e["stage"] == "cs"]
    cs_batch_rows = []
    for e in all_cs:
        out_glsl = str(cs_glsl_dir / f"cs_{e['hash']}.comp")
        cs_batch_rows.append([
            e["blob_path"], "cs", f"{e['const_offset']:x}", "0", "0", "", "", out_glsl
        ])
    cs_trans = run_batch_translate(args.cli, cs_batch_rows, args.out, "cs")

    active_cs_local = {r["cs"]: r["local"] for r in c_recs}
    compute_audit = []
    for e, tr in zip(all_cs, cs_trans):
        is_active = e["hash"] in active_cs_local
        compute_audit.append({
            "hash": e["hash"],
            "prefix": e["prefix"],
            "active_in_variants": is_active,
            "workgroup_local_size": active_cs_local.get(e["hash"]),
            "size": e["size"],
            "const_offset": e["const_offset"],
            "const_size": e["const_size"],
            "source_file": e["file"],
            "blob_path": e["blob_path"],
            "glsl_path": str(cs_glsl_dir / f"cs_{e['hash']}.comp"),
            "translate_ok": tr.get("ok", False),
            "error": tr.get("error", ""),
            "num_insts": tr.get("num_insts", 0),
            "cbuf_mask": tr.get("cbuf_mask", 0),
            "cbuf_size": tr.get("cbuf_size", []),
            "ssbo_read": tr.get("ssbo_read", 0),
            "tex_count": tr.get("tex_count", 0),
            "tex_types": tr.get("tex_types", []),
            "uses_gmem": tr.get("uses_gmem", False),
            "uses_gmem_store": tr.get("uses_gmem_store", False),
            "uses_shared": tr.get("uses_shared", False),
            "uses_local": tr.get("uses_local", False),
            "uses_subgroup": tr.get("uses_subgroup", False),
            "uses_int64": tr.get("uses_int64", False),
            "uses_switch": tr.get("uses_switch", False),
        })

    # Translate all matched active VS and FS (or all extracted VS/FS when no variants trace exists yet)
    vs_key_map = {}
    fs_key_map = {}
    for r in g_recs:
        if r["vs"] not in vs_key_map:
            vs_key_map[r["vs"]] = r
        if r["fs"] not in fs_key_map:
            fs_key_map[r["fs"]] = r

    audit_vs_hashes = matched_vs if g_recs else sorted(e["hash"] for e in extracted if e["stage"] == "vs")
    audit_fs_hashes = matched_fs if g_recs else sorted(e["hash"] for e in extracted if e["stage"] == "fs")

    vs_rows = []
    vs_list = []
    for h in audit_vs_hashes:
        e = by_hash_stage[(h, "vs")]
        r = vs_key_map.get(h)
        ak = ",".join(str(x) for x in r["attr_kinds"]) if r else ""
        flags = r["flags"] if r else 0x2
        vs_rows.append([e["blob_path"], "vs", f"{e['const_offset']:x}", f"{flags:x}", "0", ak, "", ""])
        vs_list.append(e)
    vs_trans = run_batch_translate(args.cli, vs_rows, args.out, "active_vs")
    vs_meta = {e["hash"]: tr for e, tr in zip(vs_list, vs_trans)}

    fs_rows = []
    fs_list = []
    for h in audit_fs_hashes:
        e = by_hash_stage[(h, "fs")]
        r = fs_key_map.get(h)
        rk = ",".join(str(x) for x in r["rt_kinds"]) if r else ""
        flags = r["flags"] if r else 0x2
        vout = vs_meta.get(r["vs"], {}).get("out_attr_mask", 0xFFFFFFFF) if r else 0xFFFFFFFF
        fs_rows.append([e["blob_path"], "fs", f"{e['const_offset']:x}", f"{flags:x}", f"{vout:x}", "", rk, ""])
        fs_list.append(e)
    fs_trans = run_batch_translate(args.cli, fs_rows, args.out, "active_fs")
    fs_meta = {e["hash"]: tr for e, tr in zip(fs_list, fs_trans)}

    def summarize_stage(meta_dict):
        total = len(meta_dict)
        ok = sum(1 for m in meta_dict.values() if m.get("ok"))
        errs = Counter(m.get("error", "") for m in meta_dict.values() if not m.get("ok"))
        feats = Counter()
        max_cbufs = 0
        max_tex = 0
        max_rts = 0
        for m in meta_dict.values():
            if not m.get("ok"):
                continue
            for f in ("uses_gmem", "uses_gmem_store", "uses_shared", "uses_local", "uses_rscale",
                      "uses_tint", "uses_discard", "writes_depth", "writes_point_size",
                      "uses_subgroup", "uses_int64", "uses_switch"):
                if m.get(f):
                    feats[f] += 1
            if m.get("ssbo_read", 0):
                feats["has_ssbo_read"] += 1
            cb_cnt = bin(m.get("cbuf_mask", 0)).count("1")
            max_cbufs = max(max_cbufs, cb_cnt)
            max_tex = max(max_tex, m.get("tex_count", 0))
            omap = m.get("omap_target", 0)
            rts = sum(1 for i in range(8) if (omap >> (i * 4)) & 0xF)
            if rts > 1:
                feats["mrt_gt1"] += 1
            max_rts = max(max_rts, rts)
        return {
            "total": total,
            "translate_ok": ok,
            "translate_fail": total - ok,
            "errors": dict(errs),
            "features": dict(feats),
            "max_cbufs_per_shader": max_cbufs,
            "max_tex_per_shader": max_tex,
            "max_rts_per_shader": max_rts,
        }

    # Unique active VS+PS shader pairs (ignoring pure pipeline state like blend/depth)
    unique_pairs = {}
    for r in g_recs:
        pk = (r["vs"], r["fs"], r["flags"], tuple(r["attr_kinds"]), tuple(r["rt_kinds"]))
        if pk not in unique_pairs:
            unique_pairs[pk] = r
    unique_vs_fs_hashes = sorted({(r["vs"], r["fs"]) for r in g_recs})

    matched_g_recs = sum(1 for r in g_recs if (r["vs"], "vs") in by_hash_stage and (r["fs"], "fs") in by_hash_stage)
    matched_c_recs = sum(1 for r in c_recs if (r["cs"], "cs") in by_hash_stage)

    audit = {
        "romfs": str(args.romfs),
        "variants_file": str(args.variants),
        "extraction": {
            "total_unique_shaders": len(extracted),
            "by_stage": dict(stage_counts),
            "source_files_count": len(source_file_counts),
            "top_source_files": source_file_counts.most_common(25),
        },
        "variants_matching": {
            "total_variant_records": len(records),
            "graphics_records": len(g_recs),
            "graphics_records_matched": matched_g_recs,
            "compute_records": len(c_recs),
            "compute_records_matched": matched_c_recs,
            "unique_active_vs": len(active_vs_hashes),
            "matched_active_vs": len(matched_vs),
            "missing_active_vs": missing_vs,
            "unique_active_fs": len(active_fs_hashes),
            "matched_active_fs": len(matched_fs),
            "missing_active_fs": missing_fs,
            "unique_active_cs": len(active_cs_hashes),
            "matched_active_cs": len(matched_cs),
            "missing_active_cs": missing_cs,
            "unique_vs_fs_hash_pairs": len(unique_vs_fs_hashes),
            "unique_vs_fs_key_pairs": len(unique_pairs),
        },
        "active_vs_translation": summarize_stage(vs_meta),
        "active_fs_translation": summarize_stage(fs_meta),
        "compute_shaders": {
            "total_extracted_cs": len(all_cs),
            "active_variant_cs_count": sum(1 for c in compute_audit if c["active_in_variants"]),
            "active_compute_shaders": [c for c in compute_audit if c["active_in_variants"]],
            "all_compute_shaders": compute_audit,
        },
    }

    audit_path = args.out / "shader_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

    print("=== SWITCH MAXWELL SHADER EXTRACTION & AUDIT ===")
    print(f"Total unique shaders extracted: {len(extracted)} -> {dict(stage_counts)}")
    print(f"Variant records: {len(records)} total ({len(g_recs)} G, {len(c_recs)} C)")
    print(f"  Matched G records: {matched_g_recs}/{len(g_recs)}  (VS: {len(matched_vs)}/{len(active_vs_hashes)}, FS: {len(matched_fs)}/{len(active_fs_hashes)})")
    print(f"  Matched C records: {matched_c_recs}/{len(c_recs)}  (CS: {len(matched_cs)}/{len(active_cs_hashes)})")
    print(f"  Unique (vs,fs) pairs: {len(unique_vs_fs_hashes)} hash pairs / {len(unique_pairs)} key pairs")
    print(f"Active VS translate: {audit['active_vs_translation']}")
    print(f"Active FS translate: {audit['active_fs_translation']}")
    print(f"Compute shaders: {len(all_cs)} total extracted, {audit['compute_shaders']['active_variant_cs_count']} active in variants")
    for c in audit["compute_shaders"]["active_compute_shaders"]:
        print(f"  ACTIVE CS {c['hash']} local={c['workgroup_local_size']} insts={c['num_insts']} "
              f"gmem={c['uses_gmem']}(store={c['uses_gmem_store']}) shared={c['uses_shared']} "
              f"tex={c['tex_count']}{c['tex_types']} ssbo=0x{c['ssbo_read']:x} cbuf=0x{c['cbuf_mask']:x} "
              f"file={c['source_file']}")
    print(f"Wrote {audit_path}")


if __name__ == "__main__":
    main()
