#!/usr/bin/env python3
"""Pack Maxwell compiler constants (CB1) for all extracted shaders into a compact WCB1 sidecar.

Format (Big-Endian header & sorted index for zero-swap PPC32 binary search, raw LE CB1 payload):
  Header (16 bytes):
    uint32 magic      = 0x57434231 ("WCB1")
    uint32 version    = 1
    uint32 count      = number of unique shader hashes with CB1 data
    uint32 data_bytes = total payload bytes
  Index table (count * 16 bytes, sorted ascending by hash):
    uint64 hash       = 64-bit FNV-1a Maxwell code+const hash
    uint32 data_off   = byte offset into payload (4-byte aligned)
    uint32 raw_size   = byte length of CB1 data (padded to multiple of 4)
  Payload (data_bytes bytes):
    Raw Little-Endian Maxwell CB1 constant bytes (tightly packed).
"""
import argparse
import json
import shutil
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUILD = ROOT / "build/shaders"
DEFAULT_TITLE_CONTENT = ROOT / "build/title/content"

WCB1_MAGIC = 0x57434231  # "WCB1"
WCB1_VERSION = 1


def pack_cb1(build_dir: Path, out_path: Path, mirror_path: Path | None = None) -> dict:
    idx_path = build_dir / "extracted_index.jsonl"
    blobs_dir = build_dir / "blobs"
    if not idx_path.is_file():
        raise FileNotFoundError(f"Missing extracted shader index: {idx_path}")

    cb1_by_hash: dict[int, bytes] = {}
    for line in idx_path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        csz = int(e.get("const_size", 0))
        if csz <= 0:
            continue
        coff = int(e["const_offset"])
        stage = e["stage"]
        h_hex = e["hash"]
        h_val = int(h_hex, 16)
        blob_path = blobs_dir / f"{stage}_{h_hex}.bin"
        blob = blob_path.read_bytes()
        if coff < 0 or coff + csz > len(blob):
            raise ValueError(f"{blob_path.name}: const slice [{coff:#x}..{coff+csz:#x}] exceeds len {len(blob):#x}")
        raw = blob[coff : coff + csz]
        if len(raw) % 4 != 0:
            raw += b"\x00" * (4 - (len(raw) % 4))
        prev = cb1_by_hash.get(h_val)
        if prev is not None and prev != raw:
            raise ValueError(f"CB1 payload conflict for hash {h_hex}")
        cb1_by_hash[h_val] = raw

    sorted_items = sorted(cb1_by_hash.items(), key=lambda kv: kv[0])
    index_buf = bytearray()
    payload_buf = bytearray()
    for h_val, raw in sorted_items:
        off = len(payload_buf)
        assert (off & 3) == 0
        index_buf.extend(struct.pack(">QII", h_val, off, len(raw)))
        payload_buf.extend(raw)

    hdr = struct.pack(">IIII", WCB1_MAGIC, WCB1_VERSION, len(sorted_items), len(payload_buf))
    out_bytes = hdr + bytes(index_buf) + bytes(payload_buf)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out_bytes)
    if mirror_path is not None and mirror_path.resolve() != out_path.resolve():
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, mirror_path)

    return {
        "count": len(sorted_items),
        "data_bytes": len(payload_buf),
        "file_bytes": len(out_bytes),
        "out_path": str(out_path),
        "mirror_path": str(mirror_path) if mirror_path else None,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD)
    ap.add_argument("--out", type=Path, default=DEFAULT_TITLE_CONTENT / "wiiu_shader_cb1.bin")
    ap.add_argument("--mirror", type=Path, default=DEFAULT_BUILD / "wiiu_shader_cb1.bin")
    args = ap.parse_args()

    res = pack_cb1(args.build_dir, args.out, args.mirror)
    print(
        f"Packed WCB1 v{WCB1_VERSION}: {res['count']} entries, "
        f"raw CB1={res['data_bytes']:,} B ({res['data_bytes'] / 1024:.1f} KiB), "
        f"file={res['file_bytes']:,} B ({res['file_bytes'] / 1024:.1f} KiB) -> {res['out_path']}"
    )
    if res["mirror_path"]:
        print(f"Mirrored -> {res['mirror_path']}")


if __name__ == "__main__":
    main()
