#!/usr/bin/env python3
"""
AFG1 Canonical NVN Logical Frame Graph Inspector & Zero-Screenshot Diff Oracle.

Usage:
  diff_frame_graph.py --inspect <file.afg> [--frame N] [--max-frames N] [--verbose]
  diff_frame_graph.py --diff <ref.afg> <dut.afg> [--strict-ubo] [--ignore-frame-count]
"""

import argparse
from dataclasses import dataclass, field
import struct
import sys
from typing import Dict, List, Optional, Tuple

AFG_FILE_MAGIC = 0x31474641   # "AFG1"
AFG_FRAME_MAGIC = 0x4D524641  # "AFRM"
AFG_VERSION = 1
AFG_FLICKER_WINDOW = 8

AFG_FLICKER_TOPO = 1 << 0
AFG_FLICKER_TEX = 1 << 1
AFG_FLICKER_UBO = 1 << 2

FILE_HDR_FMT = "<8I"
FILE_HDR_SIZE = struct.calcsize(FILE_HDR_FMT)  # 32

FRAME_HDR_FMT = "<10IBBHIHHI3Q"
FRAME_HDR_SIZE = struct.calcsize(FRAME_HDR_FMT)  # 80

RT_ATTACH_FMT = "<4HIBBH"
RT_ATTACH_SIZE = struct.calcsize(RT_ATTACH_FMT)  # 16

PASS_HEAD_FMT = "<5Q7IHBB"
PASS_HEAD_SIZE = struct.calcsize(PASS_HEAD_FMT)  # 72
PASS_REC_SIZE = PASS_HEAD_SIZE + 9 * RT_ATTACH_SIZE  # 216

SHADER_BUCKET_FMT = "<3Q2I"
SHADER_BUCKET_SIZE = struct.calcsize(SHADER_BUCKET_FMT)  # 32

assert FILE_HDR_SIZE == 32
assert FRAME_HDR_SIZE == 80
assert RT_ATTACH_SIZE == 16
assert PASS_REC_SIZE == 216
assert SHADER_BUCKET_SIZE == 32


@dataclass
class RtAttach:
    rt_logical_id: int
    width: int
    height: int
    slices: int
    nvn_fmt: int
    mip: int
    min_layer: int
    pad: int = 0

    def summary(self) -> str:
        if self.rt_logical_id == 0:
            return "none"
        s = f"RT#{self.rt_logical_id}(fmt=0x{self.nvn_fmt:x},{self.width}x{self.height}"
        if self.mip:
            s += f",m{self.mip}"
        if self.slices > 1 or self.min_layer:
            s += f",L{self.min_layer}+{self.slices}"
        return s + ")"

    def pack(self) -> bytes:
        return struct.pack(
            RT_ATTACH_FMT,
            self.rt_logical_id,
            self.width,
            self.height,
            self.slices,
            self.nvn_fmt,
            self.mip,
            self.min_layer,
            self.pad,
        )


@dataclass
class ShaderBucket:
    vs_hash: int
    fs_hash: int
    verts: int
    draws: int
    prim_mask: int

    def pack(self) -> bytes:
        return struct.pack(
            SHADER_BUCKET_FMT,
            self.vs_hash,
            self.fs_hash,
            self.verts,
            self.draws,
            self.prim_mask,
        )


@dataclass
class PassRecord:
    pass_rt_hash: int
    shader_hist_hash: int
    tex_digest: int
    ubo_digest: int
    total_verts: int
    draw_count: int
    clear_mask: int
    barrier_count: int
    dead_slot_draws: int
    nan_ubo_draws: int
    inf_ubo_draws: int
    zero_ubo_draws: int
    rt_count: int
    has_depth: int
    color: List[RtAttach] = field(default_factory=list)
    depth: RtAttach = field(default_factory=lambda: RtAttach(0, 0, 0, 0, 0, 0, 0, 0))
    buckets: List[ShaderBucket] = field(default_factory=list)

    def pack(self) -> bytes:
        head = struct.pack(
            PASS_HEAD_FMT,
            self.pass_rt_hash,
            self.shader_hist_hash,
            self.tex_digest,
            self.ubo_digest,
            self.total_verts,
            self.draw_count,
            self.clear_mask,
            self.barrier_count,
            self.dead_slot_draws,
            self.nan_ubo_draws,
            self.inf_ubo_draws,
            self.zero_ubo_draws,
            len(self.buckets),
            self.rt_count,
            self.has_depth,
        )
        colors = list(self.color[:8])
        while len(colors) < 8:
            colors.append(RtAttach(0, 0, 0, 0, 0, 0, 0, 0))
        parts = [head] + [c.pack() for c in colors] + [self.depth.pack()] + [b.pack() for b in self.buckets]
        return b"".join(parts)


@dataclass
class FrameRecord:
    frame_index: int
    total_draws: int
    dead_slot_draws: int
    nan_ubo_draws: int
    inf_ubo_draws: int
    zero_ubo_draws: int
    flicker_events: int
    flicker_flags: int
    flicker_p2_len: int
    present_rt_id: int
    present_fmt: int
    present_width: int
    present_height: int
    topology_hash: int
    semantic_hash: int
    tex_frame_hash: int
    passes: List[PassRecord] = field(default_factory=list)

    def pack(self) -> bytes:
        body = b"".join(p.pack() for p in self.passes)
        rec_bytes = FRAME_HDR_SIZE + len(body)
        hdr = struct.pack(
            FRAME_HDR_FMT,
            AFG_FRAME_MAGIC,
            rec_bytes,
            self.frame_index,
            len(self.passes),
            self.total_draws,
            self.dead_slot_draws,
            self.nan_ubo_draws,
            self.inf_ubo_draws,
            self.zero_ubo_draws,
            self.flicker_events,
            self.flicker_flags,
            self.flicker_p2_len,
            self.present_rt_id,
            self.present_fmt,
            self.present_width,
            self.present_height,
            0,
            self.topology_hash,
            self.semantic_hash,
            self.tex_frame_hash,
        )
        return hdr + body


def parse_afg(path: str) -> Tuple[List[FrameRecord], Optional[str]]:
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < FILE_HDR_SIZE:
        raise ValueError(f"{path}: file too small ({len(data)} bytes) for AFG1 header")

    magic, version, _flags, header_size, *_ = struct.unpack_from(FILE_HDR_FMT, data, 0)
    if magic != AFG_FILE_MAGIC:
        raise ValueError(f"{path}: bad magic 0x{magic:08x} (expected 0x{AFG_FILE_MAGIC:08x} 'AFG1')")
    if version != AFG_VERSION:
        raise ValueError(f"{path}: unsupported AFG version {version} (expected {AFG_VERSION})")
    if header_size < FILE_HDR_SIZE or header_size > len(data):
        raise ValueError(f"{path}: invalid header_size {header_size}")

    pos = header_size
    frames: List[FrameRecord] = []
    warn: Optional[str] = None

    while pos < len(data):
        if len(data) - pos < FRAME_HDR_SIZE:
            warn = f"truncated trailing frame header at offset {pos} ({len(data) - pos} bytes)"
            break

        vals = struct.unpack_from(FRAME_HDR_FMT, data, pos)
        (
            rec_magic,
            rec_bytes,
            frame_index,
            pass_count,
            total_draws,
            dead_slot_draws,
            nan_ubo_draws,
            inf_ubo_draws,
            zero_ubo_draws,
            flicker_events,
            flicker_flags,
            flicker_p2_len,
            present_rt_id,
            present_fmt,
            present_width,
            present_height,
            _reserved,
            topology_hash,
            semantic_hash,
            tex_frame_hash,
        ) = vals

        if rec_magic != AFG_FRAME_MAGIC:
            raise ValueError(f"{path}: bad frame magic 0x{rec_magic:08x} at offset {pos}")
        if rec_bytes < FRAME_HDR_SIZE or pos + rec_bytes > len(data):
            warn = f"truncated frame {frame_index} at offset {pos} (need {rec_bytes} bytes, have {len(data) - pos})"
            break

        cur = pos + FRAME_HDR_SIZE
        end = pos + rec_bytes
        passes: List[PassRecord] = []

        for pi in range(pass_count):
            if cur + PASS_REC_SIZE > end:
                raise ValueError(f"{path}: truncated pass {pi} in frame {frame_index}")
            pvals = struct.unpack_from(PASS_HEAD_FMT, data, cur)
            (
                pass_rt_hash,
                shader_hist_hash,
                tex_digest,
                ubo_digest,
                total_verts,
                draw_count,
                clear_mask,
                barrier_count,
                p_dead,
                p_nan,
                p_inf,
                p_zero,
                bucket_count,
                rt_count,
                has_depth,
            ) = pvals
            cur += PASS_HEAD_SIZE

            colors: List[RtAttach] = []
            for _ in range(8):
                colors.append(RtAttach(*struct.unpack_from(RT_ATTACH_FMT, data, cur)))
                cur += RT_ATTACH_SIZE
            depth = RtAttach(*struct.unpack_from(RT_ATTACH_FMT, data, cur))
            cur += RT_ATTACH_SIZE

            buckets: List[ShaderBucket] = []
            if cur + bucket_count * SHADER_BUCKET_SIZE > end:
                raise ValueError(f"{path}: truncated shader buckets in frame {frame_index} pass {pi}")
            for _ in range(bucket_count):
                buckets.append(ShaderBucket(*struct.unpack_from(SHADER_BUCKET_FMT, data, cur)))
                cur += SHADER_BUCKET_SIZE

            passes.append(
                PassRecord(
                    pass_rt_hash=pass_rt_hash,
                    shader_hist_hash=shader_hist_hash,
                    tex_digest=tex_digest,
                    ubo_digest=ubo_digest,
                    total_verts=total_verts,
                    draw_count=draw_count,
                    clear_mask=clear_mask,
                    barrier_count=barrier_count,
                    dead_slot_draws=p_dead,
                    nan_ubo_draws=p_nan,
                    inf_ubo_draws=p_inf,
                    zero_ubo_draws=p_zero,
                    rt_count=rt_count,
                    has_depth=has_depth,
                    color=colors[:rt_count],
                    depth=depth,
                    buckets=buckets,
                )
            )

        frames.append(
            FrameRecord(
                frame_index=frame_index,
                total_draws=total_draws,
                dead_slot_draws=dead_slot_draws,
                nan_ubo_draws=nan_ubo_draws,
                inf_ubo_draws=inf_ubo_draws,
                zero_ubo_draws=zero_ubo_draws,
                flicker_events=flicker_events,
                flicker_flags=flicker_flags,
                flicker_p2_len=flicker_p2_len,
                present_rt_id=present_rt_id,
                present_fmt=present_fmt,
                present_width=present_width,
                present_height=present_height,
                topology_hash=topology_hash,
                semantic_hash=semantic_hash,
                tex_frame_hash=tex_frame_hash,
                passes=passes,
            )
        )
        pos = end

    return frames, warn


def write_afg(path: str, frames: List[FrameRecord]) -> None:
    hdr = struct.pack(FILE_HDR_FMT, AFG_FILE_MAGIC, AFG_VERSION, 0, FILE_HDR_SIZE, 0, 0, 0, 0)
    with open(path, "wb") as f:
        f.write(hdr)
        for fr in frames:
            f.write(fr.pack())


def _detect_p2_run(seq: List[int]) -> int:
    n = len(seq)
    if n < 4:
        return 0
    a, b = seq[-1], seq[-2]
    if a == b:
        return 0
    if seq[-3] != a or seq[-4] != b:
        return 0
    run = 4
    while run < n and seq[n - 1 - run] == seq[n + 1 - run]:
        run += 1
    return run


def analyze_period2_flicker(frames: List[FrameRecord]) -> List[Tuple[int, int, int]]:
    """Independently run W=8 sliding-window Period-2 (A-B-A-B) detection.
    Returns list of (frame_index, flags, p2_len) for frames with topo/tex flicker.
    """
    win_topo: List[int] = []
    win_tex: List[int] = []
    win_sem: List[int] = []
    events: List[Tuple[int, int, int]] = []
    for fr in frames:
        win_topo.append(fr.topology_hash)
        win_tex.append(fr.tex_frame_hash)
        win_sem.append(fr.semantic_hash)
        if len(win_topo) > AFG_FLICKER_WINDOW:
            win_topo.pop(0)
            win_tex.pop(0)
            win_sem.pop(0)
        p2_topo = _detect_p2_run(win_topo)
        p2_tex = _detect_p2_run(win_tex)
        p2_ubo = _detect_p2_run(win_sem)
        flags = 0
        if p2_topo >= 4:
            flags |= AFG_FLICKER_TOPO
        if p2_tex >= 4:
            flags |= AFG_FLICKER_TEX
        if p2_ubo >= 4:
            flags |= AFG_FLICKER_UBO
        if flags & (AFG_FLICKER_TOPO | AFG_FLICKER_TEX):
            events.append((fr.frame_index, flags, max(p2_topo, p2_tex)))
    return events


def fmt_flicker_flags(flags: int, p2_len: int) -> str:
    if not flags:
        return "-"
    tags = []
    if flags & AFG_FLICKER_TOPO:
        tags.append("TOPO")
    if flags & AFG_FLICKER_TEX:
        tags.append("TEX")
    if flags & AFG_FLICKER_UBO:
        tags.append("UBO")
    return f"{'+'.join(tags)}(p2={p2_len})"


def cmd_inspect(path: str, only_frame: Optional[int], max_frames: Optional[int], verbose: bool) -> int:
    frames, warn = parse_afg(path)
    if warn:
        print(f"WARNING: {warn}", file=sys.stderr)

    total_passes = sum(len(fr.passes) for fr in frames)
    total_draws = sum(fr.total_draws for fr in frames)
    total_dead = sum(fr.dead_slot_draws for fr in frames)
    total_nan = sum(fr.nan_ubo_draws for fr in frames)
    total_inf = sum(fr.inf_ubo_draws for fr in frames)
    total_zero = sum(fr.zero_ubo_draws for fr in frames)
    rec_flickers = frames[-1].flicker_events if frames else 0
    recomputed_flickers = analyze_period2_flicker(frames)
    uniq_topo = len({fr.topology_hash for fr in frames})
    active_frames = sum(1 for fr in frames if fr.total_draws > 0 or len(fr.passes) > 0)

    print(f"AFG1 Capture: {path}")
    print(
        f"Summary: frames={len(frames)} (active={active_frames}) passes={total_passes} "
        f"draws={total_draws} uniq_topo={uniq_topo} dead_slots={total_dead} "
        f"nan_ubos={total_nan} inf_ubos={total_inf} zero_ubos={total_zero} "
        f"flicker_events={rec_flickers} (verified_p2={len(recomputed_flickers)})"
    )
    if recomputed_flickers:
        sample = ", ".join(
            f"f{fidx}:{fmt_flicker_flags(fl, ln)}" for fidx, fl, ln in recomputed_flickers[:10]
        )
        print(f"Period-2 Flicker Events: {sample}" + (" ..." if len(recomputed_flickers) > 10 else ""))

    shown = 0
    for fr in frames:
        if only_frame is not None and fr.frame_index != only_frame:
            continue
        if max_frames is not None and shown >= max_frames:
            print(f"... ({len(frames) - shown} more frames omitted; use --max-frames or --frame N)")
            break
        shown += 1

        flk = fmt_flicker_flags(fr.flicker_flags, fr.flicker_p2_len)
        pres = (
            f"RT#{fr.present_rt_id}({fr.present_width}x{fr.present_height},0x{fr.present_fmt:x})"
            if fr.present_rt_id or fr.present_width
            else "none"
        )
        print(
            f"\nFrame {fr.frame_index}: passes={len(fr.passes)} draws={fr.total_draws} "
            f"dead={fr.dead_slot_draws} nan_ubo={fr.nan_ubo_draws} inf_ubo={fr.inf_ubo_draws} "
            f"flicker={flk} (cum={fr.flicker_events}) present={pres}"
        )
        print(
            f"  topo={fr.topology_hash:016x} tex={fr.tex_frame_hash:016x} sem={fr.semantic_hash:016x}"
        )

        if verbose or only_frame is not None or len(fr.passes) <= 32:
            for pi, p in enumerate(fr.passes):
                rts = ", ".join(c.summary() for c in p.color) if p.color else "no-color"
                dep = p.depth.summary() if p.has_depth else "no-depth"
                print(
                    f"  Pass[{pi:02d}] rt_hash={p.pass_rt_hash:016x} [{rts} | D:{dep}] "
                    f"draws={p.draw_count} verts={p.total_verts} clr=0x{p.clear_mask:x} "
                    f"bar={p.barrier_count} dead={p.dead_slot_draws} nan={p.nan_ubo_draws} "
                    f"sh_hash={p.shader_hist_hash:016x} tex={p.tex_digest:016x} ubo={p.ubo_digest:016x}"
                )
                if verbose or only_frame is not None:
                    for b in p.buckets:
                        print(
                            f"    Shader vs={b.vs_hash:016x} fs={b.fs_hash:016x} "
                            f"draws={b.draws} verts={b.verts} prim=0x{b.prim_mask:x}"
                        )
    return 0


def _diff_pass(frame_idx: int, pi: int, rp: PassRecord, dp: PassRecord, strict_ubo: bool) -> List[str]:
    errs: List[str] = []
    prefix = f"Frame {frame_idx} Pass[{pi}]"

    if rp.pass_rt_hash != dp.pass_rt_hash or rp.rt_count != dp.rt_count or rp.has_depth != dp.has_depth:
        r_rts = ", ".join(c.summary() for c in rp.color) + (f" | D:{rp.depth.summary()}" if rp.has_depth else "")
        d_rts = ", ".join(c.summary() for c in dp.color) + (f" | D:{dp.depth.summary()}" if dp.has_depth else "")
        errs.append(
            f"{prefix}: RT topology mismatch: ref=({rp.pass_rt_hash:016x} [{r_rts}]) "
            f"dut=({dp.pass_rt_hash:016x} [{d_rts}])"
        )
    if rp.clear_mask != dp.clear_mask:
        errs.append(f"{prefix}: clear_mask mismatch: ref=0x{rp.clear_mask:x} dut=0x{dp.clear_mask:x}")
    if rp.draw_count != dp.draw_count:
        errs.append(f"{prefix}: draw_count mismatch: ref={rp.draw_count} dut={dp.draw_count}")
    if rp.total_verts != dp.total_verts:
        errs.append(f"{prefix}: total_verts mismatch: ref={rp.total_verts} dut={dp.total_verts}")

    if rp.shader_hist_hash != dp.shader_hist_hash:
        rmap: Dict[Tuple[int, int], ShaderBucket] = {(b.vs_hash, b.fs_hash): b for b in rp.buckets}
        dmap: Dict[Tuple[int, int], ShaderBucket] = {(b.vs_hash, b.fs_hash): b for b in dp.buckets}
        all_keys = sorted(set(rmap.keys()) | set(dmap.keys()))
        sdetails = []
        for k in all_keys:
            rb = rmap.get(k)
            db = dmap.get(k)
            if rb is None:
                sdetails.append(f"EXTRA(vs={k[0]:016x},fs={k[1]:016x},draws={db.draws},verts={db.verts})")
            elif db is None:
                sdetails.append(f"MISSING(vs={k[0]:016x},fs={k[1]:016x},draws={rb.draws},verts={rb.verts})")
            elif (rb.draws, rb.verts, rb.prim_mask) != (db.draws, db.verts, db.prim_mask):
                sdetails.append(
                    f"DELTA(vs={k[0]:016x},fs={k[1]:016x},draws:{rb.draws}->{db.draws},"
                    f"verts:{rb.verts}->{db.verts},prim:0x{rb.prim_mask:x}->0x{db.prim_mask:x})"
                )
        errs.append(
            f"{prefix}: shader_hist mismatch (ref={rp.shader_hist_hash:016x} dut={dp.shader_hist_hash:016x}): "
            + ("; ".join(sdetails[:6]) if sdetails else "bucket hash changed")
        )

    if rp.tex_digest != dp.tex_digest:
        errs.append(
            f"{prefix}: texture/swizzle digest mismatch: ref={rp.tex_digest:016x} dut={dp.tex_digest:016x} "
            f"(dead_slots: ref={rp.dead_slot_draws} dut={dp.dead_slot_draws})"
        )
    elif dp.dead_slot_draws > rp.dead_slot_draws:
        errs.append(
            f"{prefix}: dead_slot_draws regression: ref={rp.dead_slot_draws} dut={dp.dead_slot_draws}"
        )

    if dp.nan_ubo_draws > rp.nan_ubo_draws:
        errs.append(f"{prefix}: nan_ubo_draws regression: ref={rp.nan_ubo_draws} dut={dp.nan_ubo_draws}")
    if dp.inf_ubo_draws > rp.inf_ubo_draws:
        errs.append(f"{prefix}: inf_ubo_draws regression: ref={rp.inf_ubo_draws} dut={dp.inf_ubo_draws}")
    if strict_ubo and rp.ubo_digest != dp.ubo_digest:
        errs.append(f"{prefix}: ubo_digest mismatch (--strict-ubo): ref={rp.ubo_digest:016x} dut={dp.ubo_digest:016x}")

    return errs


def cmd_diff(ref_path: str, dut_path: str, strict_ubo: bool, ignore_frame_count: bool, max_errors: int) -> int:
    ref_frames, ref_warn = parse_afg(ref_path)
    dut_frames, dut_warn = parse_afg(dut_path)
    if ref_warn:
        print(f"WARNING (ref): {ref_warn}", file=sys.stderr)
    if dut_warn:
        print(f"WARNING (dut): {dut_warn}", file=sys.stderr)

    errors: List[str] = []

    if not ignore_frame_count and len(ref_frames) != len(dut_frames):
        errors.append(f"Frame count mismatch: ref={len(ref_frames)} dut={len(dut_frames)}")

    # Independent W=8 Period-2 temporal flicker verification on both captures
    ref_p2 = analyze_period2_flicker(ref_frames)
    dut_p2 = analyze_period2_flicker(dut_frames)
    ref_p2_cnt = max(ref_frames[-1].flicker_events if ref_frames else 0, len(ref_p2))
    dut_p2_cnt = max(dut_frames[-1].flicker_events if dut_frames else 0, len(dut_p2))
    if dut_p2_cnt > ref_p2_cnt:
        detail = ", ".join(f"f{fidx}:{fmt_flicker_flags(fl, ln)}" for fidx, fl, ln in dut_p2[:6])
        errors.append(
            f"Temporal Period-2 (A-B-A-B) flicker regression: ref={ref_p2_cnt} dut={dut_p2_cnt}"
            + (f" [{detail}]" if detail else "")
        )

    n_cmp = min(len(ref_frames), len(dut_frames))
    matched_frames = 0
    for i in range(n_cmp):
        rf = ref_frames[i]
        df = dut_frames[i]
        frame_errs: List[str] = []

        if df.flicker_events > rf.flicker_events:
            frame_errs.append(
                f"Frame {df.frame_index}: flicker_events regression: ref={rf.flicker_events} "
                f"dut={df.flicker_events} ({fmt_flicker_flags(df.flicker_flags, df.flicker_p2_len)})"
            )
        if df.dead_slot_draws > rf.dead_slot_draws:
            frame_errs.append(
                f"Frame {df.frame_index}: dead_slot_draws regression: ref={rf.dead_slot_draws} dut={df.dead_slot_draws}"
            )
        if df.nan_ubo_draws > rf.nan_ubo_draws:
            frame_errs.append(
                f"Frame {df.frame_index}: nan_ubo_draws regression: ref={rf.nan_ubo_draws} dut={df.nan_ubo_draws}"
            )
        if rf.total_draws != df.total_draws:
            frame_errs.append(
                f"Frame {df.frame_index}: total_draws mismatch: ref={rf.total_draws} dut={df.total_draws}"
            )

        if len(rf.passes) != len(df.passes):
            frame_errs.append(
                f"Frame {df.frame_index}: pass_count mismatch: ref={len(rf.passes)} dut={len(df.passes)}"
            )
            r_hashes = [p.pass_rt_hash for p in rf.passes]
            d_hashes = [p.pass_rt_hash for p in df.passes]
            missing = [h for h in r_hashes if h not in d_hashes]
            extra = [h for h in d_hashes if h not in r_hashes]
            if missing:
                frame_errs.append(
                    f"Frame {df.frame_index}: missing pass_rt_hash(es): "
                    + ", ".join(f"{h:016x}" for h in missing[:6])
                )
            if extra:
                frame_errs.append(
                    f"Frame {df.frame_index}: extra pass_rt_hash(es): "
                    + ", ".join(f"{h:016x}" for h in extra[:6])
                )

        n_pass = min(len(rf.passes), len(df.passes))
        for pi in range(n_pass):
            frame_errs.extend(_diff_pass(df.frame_index, pi, rf.passes[pi], df.passes[pi], strict_ubo))

        if rf.topology_hash != df.topology_hash and not frame_errs:
            frame_errs.append(
                f"Frame {df.frame_index}: topology_hash mismatch: ref={rf.topology_hash:016x} dut={df.topology_hash:016x}"
            )
        if rf.tex_frame_hash != df.tex_frame_hash and not frame_errs:
            frame_errs.append(
                f"Frame {df.frame_index}: tex_frame_hash mismatch: ref={rf.tex_frame_hash:016x} dut={df.tex_frame_hash:016x}"
            )
        if strict_ubo and rf.semantic_hash != df.semantic_hash and not frame_errs:
            frame_errs.append(
                f"Frame {df.frame_index}: semantic_hash mismatch (--strict-ubo): "
                f"ref={rf.semantic_hash:016x} dut={df.semantic_hash:016x}"
            )

        if frame_errs:
            errors.extend(frame_errs)
        else:
            matched_frames += 1

    if errors:
        print(
            f"AFG1 DIFF FAIL: {len(errors)} mismatch(es) across {n_cmp} compared frames "
            f"(matched={matched_frames}, ref_frames={len(ref_frames)}, dut_frames={len(dut_frames)})"
        )
        for e in errors[:max_errors]:
            print(f"  - {e}")
        if len(errors) > max_errors:
            print(f"  ... ({len(errors) - max_errors} more mismatches omitted)")
        return 1

    print(
        f"AFG1 DIFF PASS: {matched_frames}/{n_cmp} frames match structurally "
        f"(ref={ref_path}, dut={dut_path}, flicker_events={dut_p2_cnt})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="AFG1 Canonical Frame Graph Inspector & Diff Oracle")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inspect", metavar="FILE", help="Inspect an AFG1 capture file")
    mode.add_argument("--diff", nargs=2, metavar=("REF", "DUT"), help="Structurally diff two AFG1 captures")

    ap.add_argument("--frame", type=int, default=None, help="Inspect only a specific 1-based frame index")
    ap.add_argument("--max-frames", type=int, default=None, help="Limit printed frames in --inspect")
    ap.add_argument("-v", "--verbose", action="store_true", help="Print per-shader buckets in --inspect")
    ap.add_argument("--strict-ubo", action="store_true", help="Also fail --diff on UBO content digest deltas")
    ap.add_argument("--ignore-frame-count", action="store_true", help="Compare min(ref, dut) frames without failing on length mismatch")
    ap.add_argument("--max-errors", type=int, default=50, help="Maximum diff mismatches to print")

    args = ap.parse_args()
    if args.inspect:
        return cmd_inspect(args.inspect, args.frame, args.max_frames, args.verbose)
    return cmd_diff(args.diff[0], args.diff[1], args.strict_ubo, args.ignore_frame_count, args.max_errors)


if __name__ == "__main__":
    sys.exit(main())
