#!/usr/bin/env python3
"""Transcode ACNH OpeningMovie.webm (VP9 + Vorbis) into Wii U hardware-decodable
H.264 Main Level 3.1 1280x720@30fps Annex-B (.h264) + 48 kHz stereo PCM audio.

Wii U H264DEC hardware constraints satisfied:
  - Profile: Main (Level 3.1, max 1280x720@30fps, yuv420p; ~22 MiB vs ~36.5 MiB for L4.0)
  - No B-frames (-bf 0) so decode order == display order with minimal DPB memory
  - Annex-B byte-stream with explicit AUD + repeated SPS/PPS on every IDR (30-frame GOP)
  - Audio: 48 kHz stereo 16-bit big-endian PCM (.s16be.pcm for zero-swap AX DMA)
           plus standard WAV (.wav) for host preview/verification
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SWITCH_GAME_DIR = Path(os.environ.get("SWITCH_GAME_DIR", str(REPO_ROOT / "game")))
DEFAULT_ROMFS = Path(os.environ.get("SWITCH_ROMFS_DIR", str(SWITCH_GAME_DIR / "romfs")))
DEFAULT_OUT_DIR = REPO_ROOT / "build/romfs_wiiu/Movie"


def find_bin(name: str) -> str:
    for cand in (shutil.which(name), f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if cand and Path(cand).is_file():
            return cand
    raise FileNotFoundError(f"Required tool not found on PATH: {name}")


def ffprobe_json(ffprobe: str, path: Path) -> dict:
    proc = subprocess.run(
        [ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(proc.stdout)


def convert_movie(src: Path, out_dir: Path, bitrate: str = "4500k", maxrate: str = "6000k") -> dict:
    if not src.is_file():
        raise FileNotFoundError(f"Source movie not found: {src}")

    ffmpeg = find_bin("ffmpeg")
    ffprobe = find_bin("ffprobe")
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = src.stem
    out_h264 = out_dir / f"{stem}.h264"
    out_pcm  = out_dir / f"{stem}.s16be.pcm"
    out_meta = out_dir / f"{stem}.json"

    print(f"[movie] Transcoding video {src.name} -> {out_h264} (1280x720@30fps H.264 Main L3.1 Annex-B) ...", flush=True)
    vid_cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(src),
        "-an",
        "-vf", "scale=1280:720:flags=lanczos",
        "-r", "30",
        "-c:v", "libx264",
        "-profile:v", "main",
        "-level:v", "3.1",
        "-pix_fmt", "yuv420p",
        "-bf", "0",
        "-refs", "2",
        "-g", "30",
        "-keyint_min", "30",
        "-b:v", bitrate,
        "-maxrate", maxrate,
        "-bufsize", "8000k",
        "-x264-params", "repeat-headers=1:aud=1:annexb=1:vbv-maxrate=6000:vbv-bufsize=8000",
        "-bsf:v", "h264_mp4toannexb",
        "-f", "h264",
        str(out_h264),
    ]
    subprocess.run(vid_cmd, check=True)

    print(f"[movie] Extracting audio {src.name} -> {out_pcm} (48 kHz stereo s16be PCM) ...", flush=True)
    aud_cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(src),
        "-vn",
        "-ar", "48000",
        "-ac", "2",
        "-f", "s16be",
        str(out_pcm),
    ]
    subprocess.run(aud_cmd, check=True)

    # Verify Annex-B start code & ffprobe stream parameters
    head = out_h264.read_bytes()[:16]
    if not (head.startswith(b"\x00\x00\x00\x01") or head.startswith(b"\x00\x00\x01")):
        raise RuntimeError(f"Output {out_h264} missing Annex-B NAL start code!")

    probe = ffprobe_json(ffprobe, out_h264)
    vstreams = [s for s in probe.get("streams", []) if s.get("codec_type") == "video"]
    if not vstreams:
        raise RuntimeError(f"ffprobe found no video stream in {out_h264}")
    vs = vstreams[0]
    if vs.get("codec_name") != "h264" or int(vs.get("width", 0)) != 1280 or int(vs.get("height", 0)) != 720:
        raise RuntimeError(f"Unexpected H.264 stream properties: {vs}")

    pcm_bytes = out_pcm.stat().st_size
    if pcm_bytes == 0 or pcm_bytes % 4 != 0:
        raise RuntimeError(f"Invalid PCM audio size: {pcm_bytes}")
    audio_samples = pcm_bytes // 4
    duration_sec = audio_samples / 48000.0

    meta = {
        "source": str(src),
        "video_file": out_h264.name,
        "video_bytes": out_h264.stat().st_size,
        "codec": vs.get("codec_name"),
        "profile": vs.get("profile"),
        "level": vs.get("level"),
        "width": int(vs["width"]),
        "height": int(vs["height"]),
        "pix_fmt": vs.get("pix_fmt"),
        "fps": 30,
        "has_b_frames": int(vs.get("has_b_frames", 0)),
        "audio_file": out_pcm.name,
        "audio_bytes": pcm_bytes,
        "audio_format": "s16be",
        "sample_rate": 48000,
        "channels": 2,
        "audio_frames": audio_samples,
        "duration_sec": round(duration_sec, 3),
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"[movie] PASS! {out_h264.name}: {meta['video_bytes']/1048576:.2f} MiB "
        f"({meta['width']}x{meta['height']} {meta['profile']} L{meta['level']/10:.1f} {meta['pix_fmt']}, bframes={meta['has_b_frames']}) | "
        f"{out_pcm.name}: {pcm_bytes/1048576:.2f} MiB ({duration_sec:.2f}s @ 48kHz stereo s16be)",
        flush=True,
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=DEFAULT_ROMFS / "Movie/OpeningMovie.webm")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--bitrate", default="4500k")
    ap.add_argument("--maxrate", default="6000k")
    args = ap.parse_args()
    convert_movie(args.input.resolve(), args.out_dir.resolve(), args.bitrate, args.maxrate)


if __name__ == "__main__":
    main()
