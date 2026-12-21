#!/usr/bin/env python3
"""Wii U Latte GX2 (R600/R700) GFD (.gsh) hardware verifier and auto-patcher.

Audits CafeGLSL-compiled GFD (.gsh) binaries for real Wii U Latte GPU hardware safety:
- Valid Gfx2 container & BLK{ block structure (VS header=3, VS code=5, PS header=6, PS code=7)
- cb_shader_control (0x2823C) vs cb_shader_mask (auto-patched for MRT >= 2)
- num_spi_vs_out_id <= 10 and matches ceil(n_exports / 4) (auto-patched)
- num_spi_ps_input_cntl matches spi_ps_in_control_0 & 0x3F (auto-patched; fixes FRONT_FACE_ENA interp slot to 0x780)
- R600 TEX_SAMPLE* SRC_SEL==7 (SQ_SEL_MASK) -> 0 (SQ_SEL_X) & TEX_SAMPLE_C_L fix (auto-patched)
- VS EXP PARAM slots vs PS input count interface verification
- Zero unsafe constant-buffer VFETCH RID:128..159 (hangs real Wii U GPU)
- Control-flow ELSE / ALU_PUSH_BEFORE / GPRs / CF stack / KCache bank telemetry
"""
import argparse
import json
from pathlib import Path
import re
import struct
import sys


UNSAFE_VFETCH_RE = re.compile(r"\bVFETCH\b.*\bRID:(?:12[89]|1[345]\d)\b")
ELSE_RE = re.compile(r"\bELSE\b")
PUSH_RE = re.compile(r"\bALU_PUSH_BEFORE\b")

# Exact R600/R700 ALU OP2 opcodes that hit Cemu 2.6 LatteDecompiler's unsupported path
# (`_emitALUOP2InstructionCode` jump table at VA 0x100c42cac -> default 0x100c3fd82 ->
# `shader->hasError = 1` -> "Unable to compile shader" -> draws silently dropped).
# Note: 0x1A (NOP) and 0x50/0x51/0x52 (DOT4/DOT4_IEEE/CUBE) are handled directly inside
# `_emitALUClauseCode` before calling `_emitALUOP2InstructionCode`, so they are supported.
# Any OP2 opcode > 0x79 is also rejected (`cmpq $0x79, %rax; ja 0x100c3fd82`).
CEMU_UNSUPPORTED_OP2 = frozenset({
    0x07, 0x12, 0x15, 0x17, 0x1B, 0x1C, 0x1D, 0x1E, 0x1F,
    0x24, 0x25, 0x26, 0x27, 0x28, 0x29, 0x2A, 0x2B, 0x2F,
    0x40, 0x41, 0x48, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E, 0x4F,
    0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x5B,
    0x5C, 0x5D, 0x5E, 0x5F, 0x60, 0x64, 0x74, 0x76, 0x77, 0x78,
})
CEMU_OP2_MAX_VALID = 0x79


def expand_r600_exp_burst(code: bytes) -> tuple[bytes, int]:
    """Expand R600/R700 EXP/EXP_DONE instructions with BURST_COUNT > 0 into individual burst=0 EXPs.

    Cemu's LatteDecompiler omits tail slots (base+1 .. base+burst) for multi-slot EXP bursts,
    triggering MoltenVK pipeline compile failures on macOS. Individual burst=0 EXPs are 100%
    semantically identical on both real Wii U Latte hardware and Cemu.
    """
    n_qwords = len(code) // 8
    if n_qwords == 0:
        return code, 0

    # Find CF section limit (minimum ALU/TEX/VTX clause qword address) and EOP index
    clause_start = n_qwords
    eop_idx = -1
    has_burst = False
    for i in range(n_qwords):
        if i >= clause_start:
            break
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        if (w1 >> 29) & 1:
            addr = w0 & 0x3FFFFF
            if addr > i:
                clause_start = min(clause_start, addr)
        else:
            inst = (w1 >> 23) & 0x7F
            if inst in (0x01, 0x02):
                addr = w0 & 0xFFFFFF
                if addr > i:
                    clause_start = min(clause_start, addr)
            elif inst in (0x27, 0x28):
                if ((w1 >> 17) & 0xF) > 0:
                    has_burst = True
            if ((w1 >> 21) & 1) and inst in (0x00, 0x27, 0x28, 0x29):
                eop_idx = i
                break

    if not has_burst:
        return code, 0

    cf_count = min(clause_start, (eop_idx + 1) if eop_idx >= 0 else clause_start)
    # Build expanded CF stream and old->new CF qword index map
    new_cf = []
    old_to_new = {}
    expanded_count = 0
    for i in range(cf_count):
        old_to_new[i] = len(new_cf)
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        is_alu = bool((w1 >> 29) & 1)
        inst = (w1 >> 23) & 0x7F
        burst = (w1 >> 17) & 0xF
        if not is_alu and inst in (0x27, 0x28) and burst > 0:
            abase = w0 & 0x1FFF
            rw_gpr = (w0 >> 15) & 0x7F
            orig_eop = (w1 >> 21) & 1
            for k in range(burst + 1):
                kw0 = (w0 & ~((0x7F << 15) | 0x1FFF)) | (((rw_gpr + k) & 0x7F) << 15) | ((abase + k) & 0x1FFF)
                k_inst = inst if k == burst else 0x27
                k_eop = orig_eop if k == burst else 0
                kw1 = (w1 & ~((0x7F << 23) | (1 << 21) | (0xF << 17))) | (k_inst << 23) | (k_eop << 21)
                new_cf.append((kw0, kw1, False))
            expanded_count += 1
        else:
            new_cf.append((w0, w1, True))
    # Preserve any padding CF qwords between cf_count and clause_start
    for i in range(cf_count, clause_start):
        old_to_new[i] = len(new_cf)
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        new_cf.append((w0, w1, False))
    old_to_new[clause_start] = len(new_cf)

    # Maintain 16-byte (2-qword) alignment for ALU/TEX/VTX clauses
    shift = len(new_cf) - clause_start
    if shift & 1:
        new_cf.append((0, 0, False))  # CF_NOP after EOP
        shift += 1

    # Patch clause addresses and CF branch targets
    CF_BRANCH_OPS = {0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12}
    out = bytearray()
    for w0, w1, is_orig in new_cf:
        if is_orig:
            if (w1 >> 29) & 1:
                addr = w0 & 0x3FFFFF
                if addr >= clause_start:
                    w0 = (w0 & ~0x3FFFFF) | ((addr + shift) & 0x3FFFFF)
            else:
                inst = (w1 >> 23) & 0x7F
                if inst in (0x01, 0x02):
                    addr = w0 & 0xFFFFFF
                    if addr >= clause_start:
                        w0 = (w0 & ~0xFFFFFF) | ((addr + shift) & 0xFFFFFF)
                elif inst in CF_BRANCH_OPS:
                    tgt = w0 & 0xFFFFFF
                    if tgt in old_to_new:
                        w0 = (w0 & ~0xFFFFFF) | (old_to_new[tgt] & 0xFFFFFF)
        out.extend(struct.pack("<II", w0, w1))

    out.extend(code[clause_start * 8:])
    return bytes(out), expanded_count


def sanitize_r600_tex_masks(code: bytes, allow_gather4: bool = False) -> tuple[bytes, int, list[tuple[int, int, int]]]:
    """Sanitize TEX_SAMPLE* SRC_SEL==7 -> 0 and report active CF_ALU KCache banks.
    When allow_gather4=True (for native Wii U hardware shaders such as SGSR v1),
    preserve TEX_GATHER4 (op=31) intact while still sanitizing unused src_sel==7/W hazards."""
    buf = bytearray(code)
    n_qwords = len(buf) // 8
    clause_limit = n_qwords
    tex_clauses = []
    kcache_hits = []

    i = 0
    while i < clause_limit:
        w0, w1 = struct.unpack_from("<II", buf, i * 8)
        is_alu = bool((w1 >> 29) & 1)
        if is_alu:
            addr = w0 & 0x3FFFFF
            b0 = (w0 >> 22) & 0xF
            b1 = (w0 >> 26) & 0xF
            m0 = (w0 >> 30) & 0x3
            m1 = w1 & 0x3
            if addr > i:
                clause_limit = min(clause_limit, addr)
            if m0:
                kcache_hits.append((i, 0, b0))
            if m1:
                kcache_hits.append((i, 1, b1))
        else:
            inst = (w1 >> 23) & 0x7F
            if inst in (0x01, 0x02):
                addr = w0 & 0xFFFFFF
                cnt = (((w1 >> 10) & 0x7) | (((w1 >> 19) & 0x1) << 3)) + 1
                if addr > i:
                    clause_limit = min(clause_limit, addr)
                if inst == 0x01:
                    tex_clauses.append((addr, cnt))
            eop = (w1 >> 21) & 1
            if eop and inst in (0x00, 0x27, 0x28, 0x29):
                break
        i += 1

    fixes = 0
    visited_tex = set()
    for addr, cnt in tex_clauses:
        if addr in visited_tex:
            continue
        visited_tex.add(addr)
        # RC-3: Track (gpr -> set of channels 0..3) written by earlier TEX instructions in THIS CF_TEX clause
        # so replacing unused `sel == 7` (or unused W `sel == 4`) NEVER introduces a same-clause RAW hazard!
        written_in_clause: dict[int, set[int]] = {}
        for t in range(cnt):
            off = addr * 8 + t * 16
            if off + 12 > len(buf):
                break
            tw0, tw1, tw2 = struct.unpack_from("<III", buf, off)
            op = tw0 & 0x1F
            src_gpr = (tw0 >> 16) & 0x7F
            src_rel = (tw0 >> 23) & 1
            dst_gpr = tw1 & 0x7F
            dst_rel = (tw1 >> 7) & 1
            cur_tw1 = tw1

            if op == 6 or (11 <= op <= 31):
                new_tw0 = tw0
                new_tw2 = tw2
                # Pick a hazard-free replacement channel for `src_gpr`:
                # prefer src_sel_x or src_sel_y when < 4 and not written earlier in this CF_TEX clause;
                # else any channel 0..3 not written earlier; else SQ_SEL_0 (4) if all 4 channels were written.
                w_chs = written_in_clause.get(src_gpr, set()) if not src_rel else set()
                sx = (new_tw2 >> 20) & 7
                sy = (new_tw2 >> 23) & 7
                safe_sel = None
                for cand in (sx, sy, 0, 1, 2, 3):
                    if cand < 4 and cand not in w_chs:
                        safe_sel = cand
                        break
                if safe_sel is None:
                    safe_sel = 4  # SQ_SEL_0 (constant, zero register dependency)

                # RC-3: NEVER overwrite `sel == 4` (SQ_SEL_0) on shift==26 (Z channel), because
                # 3D/Cube/2DArray samplers use Z=0.0 (`sel == 4`) as an active coordinate (2D samplers emit `sel == 7`).
                unused_4_shifts = ()
                if op == 16:
                    unused_4_shifts = (29,)
                elif op == 31:
                    if allow_gather4:
                        # Native Wii U Latte R700 hardware path (e.g. SGSR v1): preserve TEX_GATHER4 (op=31)
                        # intact while still sanitizing unused W (shift 29) and masked src_sel==7 lanes.
                        unused_4_shifts = (29,)
                    else:
                        # Replace TEX_GATHER4 (op=31, only 3 hits in all 4299 shaders) with
                        # bilinear TEX_SAMPLE (op=16) reading channel 0 across active dst lanes.
                        # Fixes Cemu 2.6 Vulkan/glslang compile failure ('Unable to compile shader').
                        new_tw0 = (new_tw0 & ~0x1F) | 16
                        new_tw1 = tw1
                        for dsh in (9, 12, 15, 18):
                            dsel = (new_tw1 >> dsh) & 7
                            if dsel in (1, 2, 3):
                                new_tw1 = (new_tw1 & ~(7 << dsh)) | (0 << dsh)
                        if new_tw1 != tw1:
                            struct.pack_into("<I", buf, off + 4, new_tw1)
                            cur_tw1 = new_tw1
                            fixes += 1
                        unused_4_shifts = (29,)
                elif op == 25 and ((new_tw2 >> 29) & 7) == 4:
                    # Bug A3 fix: TEX_SAMPLE_C_L (op=25) passes Dref in Z (shift 26) and LOD in W (shift 29).
                    # When LOD == 0.0 (W == 4 / SQ_SEL_0), rewrite to TEX_SAMPLE_C_LZ (op=27), which reads
                    # Dref from W (shift 29) and ignores Z (shift 26). Move old_z -> W and set Z -> safe_sel;
                    # do NOT include 29 in unused_4_shifts so W (Dref) is preserved intact!
                    old_z = (new_tw2 >> 26) & 7
                    new_tw0 = (new_tw0 & ~0x1F) | 27
                    new_tw2 = (new_tw2 & ~(7 << 29)) | (old_z << 29)
                    new_tw2 = (new_tw2 & ~(7 << 26)) | (safe_sel << 26)
                    unused_4_shifts = ()

                for shift in (20, 23, 26, 29):
                    sel = (new_tw2 >> shift) & 7
                    if sel == 7 or (sel == 4 and shift in unused_4_shifts):
                        new_tw2 = (new_tw2 & ~(7 << shift)) | (safe_sel << shift)
                if new_tw0 != tw0 or new_tw2 != tw2:
                    struct.pack_into("<I", buf, off, new_tw0)
                    struct.pack_into("<I", buf, off + 8, new_tw2)
                    fixes += 1

            # Record destination channels written by this TEX instruction for subsequent instructions in this clause
            if not dst_rel:
                wch = {dc for dc, dsh in enumerate((9, 12, 15, 18)) if ((cur_tw1 >> dsh) & 7) != 7}
                if wch:
                    written_in_clause.setdefault(dst_gpr, set()).update(wch)

    return bytes(buf), fixes, kcache_hits


def scan_r600_tex_raw_hazards(code: bytes) -> list[tuple[int, int, int, int]]:
    """Audit RC-3: Detect any same-clause CF_TEX RAW hazard where a TEX instruction reads
    a channel (< 4) of `src_gpr` written by an earlier TEX instruction in the same CF_TEX clause.
    Returns list of (clause_addr, tex_idx, src_gpr, colliding_chan).
    """
    n_qwords = len(code) // 8
    clause_limit = n_qwords
    tex_clauses = []
    i = 0
    while i < clause_limit:
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        if (w1 >> 29) & 1:
            addr = w0 & 0x3FFFFF
            if addr > i:
                clause_limit = min(clause_limit, addr)
        else:
            inst = (w1 >> 23) & 0x7F
            if inst in (0x01, 0x02):
                addr = w0 & 0xFFFFFF
                cnt = (((w1 >> 10) & 0x7) | (((w1 >> 19) & 0x1) << 3)) + 1
                if addr > i:
                    clause_limit = min(clause_limit, addr)
                if inst == 0x01:
                    tex_clauses.append((addr, cnt))
            if ((w1 >> 21) & 1) and inst in (0x00, 0x27, 0x28, 0x29):
                break
        i += 1

    hazards = []
    visited = set()
    for addr, cnt in tex_clauses:
        if addr in visited:
            continue
        visited.add(addr)
        written: dict[int, set[int]] = {}
        for t in range(cnt):
            off = addr * 8 + t * 16
            if off + 12 > len(code):
                break
            tw0, tw1, tw2 = struct.unpack_from("<III", code, off)
            src_gpr = (tw0 >> 16) & 0x7F
            src_rel = (tw0 >> 23) & 1
            dst_gpr = tw1 & 0x7F
            dst_rel = (tw1 >> 7) & 1
            if not src_rel and src_gpr in written:
                wset = written[src_gpr]
                for sh in (20, 23, 26, 29):
                    sel = (tw2 >> sh) & 7
                    if sel < 4 and sel in wset:
                        hazards.append((addr, t, src_gpr, sel))
                        break
            if not dst_rel:
                wch = {dc for dc, dsh in enumerate((9, 12, 15, 18)) if ((tw1 >> dsh) & 7) != 7}
                if wch:
                    written.setdefault(dst_gpr, set()).update(wch)
    return hazards


def fix_r600_r123_op3_aliasing(code: bytes, sq_res: int, patch: bool = True) -> tuple[bytes, int, int]:
    """Fix Cemu 2.6 LatteDecompiler R123 PV/PS aliasing (both same-group AND cross-group T-slot).

    1. Same-group: when gshCompile emits an XYZW-slot instruction and a T-slot OP3 instruction in
       the same VLIW ALU group both writing dummy sink R123.<c>, Cemu aliases PV.<c> and PS to
       R123i.<c> so the T-slot overwrites PV.<c>.
    2. Cross-group (G -> G+1): when group G's T-slot writes dummy sink R123.<c> and feeds PS into
       group G+1, Cemu aliases G+1's PS to R123i.<c> WITHOUT emitting %backupReg0i when an earlier
       slot in G+1 overwrites R123.<c> before a later slot in G+1 reads PS (e.g. NpcSpRco/NpcSpRcm
       mEye shader p0174 CF[16] G6->G7 -> forced albedo.r = 1.0!).

    Reassigning colliding T-slot DST_GPRs from R123 to parity-alternating free scratch GPRs
    (scratch0 for even groups, scratch1 for odd groups, keeping DST_CHAN unchanged so the
    instruction stays strictly in the T-slot on both real Wii U Latte HW and Cemu) eliminates
    both forms of aliasing completely with zero semantic change on real Latte HW.
    """
    n_qw = len(code) // 8
    clause_limit = n_qw
    alu_clauses = []
    for i in range(n_qw):
        if i >= clause_limit:
            break
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        if (w1 >> 29) & 1:
            addr = w0 & 0x3FFFFF
            cnt = ((w1 >> 18) & 0x7F) + 1
            if addr > i:
                clause_limit = min(clause_limit, addr)
            alu_clauses.append((addr, cnt))
        else:
            inst = (w1 >> 23) & 0x7F
            if inst in (0x01, 0x02):
                addr = w0 & 0xFFFFFF
                if addr > i:
                    clause_limit = min(clause_limit, addr)
            if ((w1 >> 21) & 1) and inst in (0x00, 0x27, 0x28, 0x29):
                break

    collisions: dict[int, int] = {}  # sq -> group parity (0 or 1)
    visited = set()
    max_gpr = -1
    for addr, cnt in alu_clauses:
        if addr in visited:
            continue
        visited.add(addr)
        q = addr
        end = min(addr + cnt, n_qw)
        grp_idx = 0
        prev_t = None  # (sq, dst_chan, grp_idx) for group G's T-slot writing R123
        while q < end:
            grp = []
            max_lit = -1
            while q < end:
                aw0, aw1 = struct.unpack_from("<II", code, q * 8)
                src0_sel = aw0 & 0x1FF
                src0_ch = (aw0 >> 10) & 3
                src1_sel = (aw0 >> 13) & 0x1FF
                src1_ch = (aw0 >> 23) & 3
                last = (aw0 >> 31) & 1
                is_op3 = ((aw1 >> 15) & 7) != 0
                op2 = 0 if is_op3 else ((aw1 >> 7) & 0x7FF)
                src2_sel = (aw1 & 0x1FF) if is_op3 else 0
                src2_ch = ((aw1 >> 10) & 3) if is_op3 else 0
                write_mask = 1 if is_op3 else ((aw1 >> 4) & 1)
                dst_gpr = (aw1 >> 21) & 0x7F
                dst_rel = (aw1 >> 28) & 1
                dst_chan = (aw1 >> 29) & 3
                reads_ps = (src0_sel == 255) or (src1_sel == 255) or (is_op3 and src2_sel == 255)
                if src0_sel == 253:
                    max_lit = max(max_lit, src0_ch)
                if src1_sel == 253:
                    max_lit = max(max_lit, src1_ch)
                if is_op3 and src2_sel == 253:
                    max_lit = max(max_lit, src2_ch)
                for sel in (src0_sel, src1_sel, src2_sel if is_op3 else 255):
                    if sel < 120:
                        max_gpr = max(max_gpr, sel)
                if write_mask and dst_gpr < 120:
                    max_gpr = max(max_gpr, dst_gpr)
                grp.append((q, write_mask, dst_gpr, dst_chan, dst_rel, is_op3, op2, reads_ps))
                q += 1
                if last:
                    break
            if max_lit >= 0:
                q += (max_lit // 2) + 1

            # Check cross-group (G -> G+1) T-slot R123.<c> -> PS clobber in G+1
            if prev_t is not None:
                prev_sq, prev_dc, prev_gidx = prev_t
                clobbered = False
                for _sq, wm, dg, dc, dr, _is_op3, _op2, reads_ps in grp:
                    if reads_ps and clobbered:
                        collisions[prev_sq] = prev_gidx & 1
                        break
                    if wm and dg == 123 and dr == 0 and dc == prev_dc:
                        clobbered = True

            # Check same-group R123.<c> collisions and identify this group's T-slot R123 write
            seen_chans = set()
            used_xyzw_chans = set()
            cur_t = None
            n_grp = len(grp)
            for idx, (sq, wm, dg, dc, dr, is_op3, op2, _reads_ps) in enumerate(grp):
                is_t_slot = (not is_op3 and 0x61 <= op2 < 0x80) or (dc in used_xyzw_chans) or (n_grp == 5 and idx == 4)
                if not is_t_slot:
                    used_xyzw_chans.add(dc)
                if wm and dg == 123 and dr == 0:
                    if dc in seen_chans:
                        collisions[sq] = grp_idx & 1
                    else:
                        seen_chans.add(dc)
                    if is_t_slot:
                        cur_t = (sq, dc, grp_idx)

            prev_t = cur_t
            grp_idx += 1

    if not collisions or not patch:
        return code, len(collisions), sq_res

    parities = set(collisions.values())
    cur_gprs = sq_res & 0xFF
    scratch0 = max(cur_gprs, max_gpr + 1)
    need = 2 if len(parities) > 1 else 1
    if scratch0 + need - 1 >= 120:
        return code, len(collisions), sq_res

    buf = bytearray(code)
    for sq, par in collisions.items():
        sg = (scratch0 + par) if need == 2 else scratch0
        aw1 = struct.unpack_from("<I", buf, sq * 8 + 4)[0]
        aw1 = (aw1 & ~(0x7F << 21)) | ((sg & 0x7F) << 21)
        struct.pack_into("<I", buf, sq * 8 + 4, aw1)

    new_gprs = max(cur_gprs, scratch0 + need)
    new_sq_res = (sq_res & ~0xFF) | (new_gprs & 0xFF)
    return bytes(buf), len(collisions), new_sq_res


PRED_SET_TO_SET_MAP = {
    0x20: 0x0C,  # PRED_SETE      -> SETE_DX10
    0x21: 0x0D,  # PRED_SETGT     -> SETGT_DX10
    0x22: 0x0E,  # PRED_SETGE     -> SETGE_DX10
    0x23: 0x0F,  # PRED_SETNE     -> SETNE_DX10
    0x42: 0x3A,  # PRED_SETE_INT  -> SETE_INT
    0x43: 0x3B,  # PRED_SETGT_INT -> SETGT_INT
    0x44: 0x3C,  # PRED_SETGE_INT -> SETGE_INT
    0x45: 0x3D,  # PRED_SETNE_INT -> SETNE_INT
}
R600_KILL_OPS = {0x2C, 0x2D, 0x2E, 0x2F, 0x40, 0x41, 0x46, 0x47, 0x48, 0x49}


def fix_r600_push_before_alu_split(code: bytes, sq_res: int, patch: bool = True) -> tuple[bytes, int, int]:
    """Fix CafeGLSL R700 KCache clause-splitter miscompile across ALU_PUSH_BEFORE.

    When CafeGLSL splits a KCache-heavy ALU clause at the end of an ALU_PUSH_BEFORE (0x29),
    the tail ALU (0x28) executes AFTER the PRED_SET* (UM=1) has already masked off inactive
    lanes, even though the tail instructions belong BEFORE the branch (JUMP 0x0a).

    Fix: convert CF[i] to plain ALU (0x28) and rewrite its last-group PRED_SET* (UM=1) in place
    to SET*_DX10 / SET*_INT writing 0xFFFFFFFF/0 into a fresh scratch GPR R[scratch].<chan>;
    let CF[i+1] run unconditionally; then insert a new CF_ALU_PUSH_BEFORE right before JUMP
    executing a 1-qword PRED_SETNE_INT (UM=1) R[scratch].<chan>, 0 appended at the end of code.
    """
    n_qw = len(code) // 8
    if n_qw < 3:
        return code, 0, sq_res

    clause_limit = n_qw
    eop_idx = -1
    cfs = []
    for i in range(n_qw):
        if i >= clause_limit:
            break
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        is_alu = bool((w1 >> 29) & 1)
        if is_alu:
            alu_op = (w1 >> 26) & 0xF
            addr = w0 & 0x3FFFFF
            cnt = ((w1 >> 18) & 0x7F) + 1
            if addr > i:
                clause_limit = min(clause_limit, addr)
            cfs.append(("ALU", alu_op, w0, w1, addr, cnt))
        else:
            inst = (w1 >> 23) & 0x7F
            addr = w0 & 0xFFFFFF
            if inst in (0x01, 0x02) and addr > i:
                clause_limit = min(clause_limit, addr)
            cfs.append(("CF", inst, w0, w1, addr, 0))
            if ((w1 >> 21) & 1) and inst in (0x00, 0x27, 0x28, 0x29):
                eop_idx = i
                break

    cf_count = min(clause_limit, (eop_idx + 1) if eop_idx >= 0 else len(cfs))
    cfs = cfs[:cf_count]

    def _parse_alu_groups(addr: int, cnt: int):
        q = addr
        end = min(addr + cnt, n_qw)
        groups = []
        while q < end:
            grp = []
            max_lit = -1
            while q < end:
                aw0, aw1 = struct.unpack_from("<II", code, q * 8)
                s0 = aw0 & 0x1FF
                s0_ch = (aw0 >> 10) & 3
                s1 = (aw0 >> 13) & 0x1FF
                s1_ch = (aw0 >> 23) & 3
                pred_sel = (aw0 >> 29) & 3
                last = (aw0 >> 31) & 1
                is_op3 = ((aw1 >> 15) & 7) != 0
                if s0 == 253:
                    max_lit = max(max_lit, s0_ch)
                if s1 == 253:
                    max_lit = max(max_lit, s1_ch)
                if is_op3:
                    s2 = aw1 & 0x1FF
                    s2_ch = (aw1 >> 10) & 3
                    if s2 == 253:
                        max_lit = max(max_lit, s2_ch)
                    grp.append((q, True, (aw1 >> 13) & 0x1F, pred_sel, 0, 0, 1, (aw1 >> 21) & 0x7F, (aw1 >> 29) & 3, s0, s1, s2))
                else:
                    op2 = (aw1 >> 7) & 0x7FF
                    um = (aw1 >> 2) & 1
                    up = (aw1 >> 3) & 1
                    wm = (aw1 >> 4) & 1
                    grp.append((q, False, op2, pred_sel, um, up, wm, (aw1 >> 21) & 0x7F, (aw1 >> 29) & 3, s0, s1, 255))
                q += 1
                if last:
                    break
            if max_lit >= 0:
                q += (max_lit // 2) + 1
            groups.append(grp)
        return groups

    hits = []
    for i in range(cf_count - 2):
        c0, c1, c2 = cfs[i], cfs[i + 1], cfs[i + 2]
        if not (
            c0[0] == "ALU" and c0[1] == 0x9
            and c1[0] == "ALU" and c1[1] == 0x8
            and c2[0] == "CF" and c2[1] == 0x0A
        ):
            continue
        g0 = _parse_alu_groups(c0[4], c0[5])
        g1 = _parse_alu_groups(c1[4], c1[5])
        if not g0:
            continue
        if any(ins[3] != 0 or ((not ins[1]) and (ins[2] in R600_KILL_OPS)) for grp in g1 for ins in grp):
            continue
        preds = [
            ins for ins in g0[-1]
            if (not ins[1]) and (ins[2] in PRED_SET_TO_SET_MAP) and ins[4] == 1 and ins[5] == 0 and ins[6] == 0
        ]
        if len(preds) != 1:
            continue
        pred = preds[0]
        hits.append((i, pred[0], pred[2], pred[8]))

    if not hits or not patch:
        return code, len(hits), sq_res

    # Find highest GPR (< 120) used anywhere in ALU clauses
    max_gpr = -1
    visited_alu = set()
    for c in cfs:
        if c[0] == "ALU" and c[4] not in visited_alu:
            visited_alu.add(c[4])
            for grp in _parse_alu_groups(c[4], c[5]):
                for ins in grp:
                    for sel in (ins[9], ins[10], ins[11]):
                        if sel < 120:
                            max_gpr = max(max_gpr, sel)
                    if ins[6] and ins[7] < 120:
                        max_gpr = max(max_gpr, ins[7])

    cur_gprs = sq_res & 0xFF
    scratch_gpr = max(cur_gprs, max_gpr + 1)
    if scratch_gpr >= 120:
        return code, len(hits), sq_res

    # Rewrite each matched PRED_SET* in place inside the ALU payload slice
    alu_buf = bytearray(code[clause_limit * 8:])
    hit_by_cf = {}
    for cf_i, pred_qw, pred_op2, pred_dc in hits:
        orig_wqm = cfs[cf_i][3] & (1 << 30)  # RC-7: preserve WQM (bit 30) from CF[hit]
        hit_by_cf[cf_i] = (pred_qw, pred_op2, pred_dc, orig_wqm)
        rel_off = (pred_qw - clause_limit) * 8
        aw1 = struct.unpack_from("<I", alu_buf, rel_off + 4)[0]
        new_op2 = PRED_SET_TO_SET_MAP[pred_op2]
        # Preserve SRC0_ABS(0), SRC1_ABS(1), BANK_SWIZZLE(18..20), DST_CHAN(29..30);
        # clear UM(2), UP(3), OMOD(5..6), OP2(7..17), DST_GPR(21..27), DST_REL(28), CLAMP(31);
        # set WM=1(4), OP2=new_op2, DST_GPR=scratch_gpr.
        new_aw1 = (aw1 & 0x601C0003) | (1 << 4) | (new_op2 << 7) | ((scratch_gpr & 0x7F) << 21)
        struct.pack_into("<I", alu_buf, rel_off + 4, new_aw1)

    # Build expanded CF stream and old->new CF qword map
    new_cf = []
    old_to_new = {}
    for i in range(cf_count):
        old_to_new[i] = len(new_cf)
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        if i in hit_by_cf:
            # ALU_PUSH_BEFORE (0x9) -> plain ALU (0x8), preserving BARRIER/WQM/COUNT/KCACHE
            w1 = (w1 & ~(0xF << 26)) | (0x8 << 26)
        new_cf.append([w0, w1, True, None])
        if (i - 1) in hit_by_cf:
            # Insert new CF_ALU_PUSH_BEFORE right after CF[hit+1] and before CF[hit+2] (JUMP)
            # RC-7: copy WQM (bit 30) from CF[hit] into the inserted CF_ALU_PUSH_BEFORE w1!
            _, _, pred_dc, orig_wqm = hit_by_cf[i - 1]
            new_cf.append([0, (1 << 31) | orig_wqm | (0x9 << 26), False, pred_dc])
    for i in range(cf_count, clause_limit):
        old_to_new[i] = len(new_cf)
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        new_cf.append([w0, w1, False, None])
    old_to_new[clause_limit] = len(new_cf)

    # Maintain 16-byte (2-qword) alignment for existing TEX/VTX/ALU clauses
    shift = len(new_cf) - clause_limit
    if shift & 1:
        new_cf.append([0, 0, False, None])  # CF_NOP after EOP
        shift += 1

    # Append 1-qword PRED_SETNE_INT (UM=1) R[scratch].<chan>, 0 clauses for each inserted CF
    for entry in new_cf:
        pred_dc = entry[3]
        if pred_dc is not None:
            new_alu_qw = clause_limit + shift + (len(alu_buf) // 8)
            entry[0] = new_alu_qw & 0x3FFFFF
            # PRED_SETNE_INT _.x(R0), R[scratch].<pred_dc>, 0 (SRC1=248), LAST=1, UM=1, UP=0, WM=0
            aw0 = (1 << 31) | (248 << 13) | ((pred_dc & 3) << 10) | (scratch_gpr & 0x1FF)
            aw1 = (0x45 << 7) | (1 << 2)
            alu_buf.extend(struct.pack("<II", aw0, aw1))

    # Relocate all original CF clause addresses and branch targets
    CF_BRANCH_OPS = {0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F, 0x10, 0x11, 0x12}
    out = bytearray()
    for w0, w1, is_orig, _ in new_cf:
        if is_orig:
            if (w1 >> 29) & 1:
                addr = w0 & 0x3FFFFF
                if addr >= clause_limit:
                    w0 = (w0 & ~0x3FFFFF) | ((addr + shift) & 0x3FFFFF)
            else:
                inst = (w1 >> 23) & 0x7F
                if inst in (0x01, 0x02):
                    addr = w0 & 0xFFFFFF
                    if addr >= clause_limit:
                        w0 = (w0 & ~0xFFFFFF) | ((addr + shift) & 0xFFFFFF)
                elif inst in CF_BRANCH_OPS:
                    tgt = w0 & 0xFFFFFF
                    if tgt in old_to_new:
                        w0 = (w0 & ~0xFFFFFF) | (old_to_new[tgt] & 0xFFFFFF)
        out.extend(struct.pack("<II", w0, w1))

    out.extend(alu_buf)
    new_gprs = max(cur_gprs, scratch_gpr + 1)
    new_sq_res = (sq_res & ~0xFF) | (new_gprs & 0xFF)
    return bytes(out), len(hits), new_sq_res


def scan_r600_stage_ops(code: bytes) -> dict:
    """Scan an R600/R700 shader stage for KCache banks, EXP bursts, ALU dst_rel, and TEX ops."""
    n_qwords = len(code) // 8
    clause_limit = n_qwords
    alu_clauses = []
    tex_clauses = []
    kcache_banks = set()
    exp_burst_count = 0

    i = 0
    while i < clause_limit:
        w0, w1 = struct.unpack_from("<II", code, i * 8)
        is_alu = bool((w1 >> 29) & 1)
        if is_alu:
            addr = w0 & 0x3FFFFF
            cnt = ((w1 >> 18) & 0x7F) + 1
            b0 = (w0 >> 22) & 0xF
            b1 = (w0 >> 26) & 0xF
            m0 = (w0 >> 30) & 0x3
            m1 = w1 & 0x3
            if addr > i:
                clause_limit = min(clause_limit, addr)
            alu_clauses.append((addr, cnt))
            if m0:
                kcache_banks.add(b0)
            if m1:
                kcache_banks.add(b1)
        else:
            inst = (w1 >> 23) & 0x7F
            if inst in (0x01, 0x02):
                addr = w0 & 0xFFFFFF
                cnt = (((w1 >> 10) & 0x7) | (((w1 >> 19) & 0x1) << 3)) + 1
                if addr > i:
                    clause_limit = min(clause_limit, addr)
                if inst == 0x01:
                    tex_clauses.append((addr, cnt))
            elif inst in (0x27, 0x28):
                if ((w1 >> 17) & 0xF) > 0:
                    exp_burst_count += 1
            eop = (w1 >> 21) & 1
            if eop and inst in (0x00, 0x27, 0x28, 0x29):
                break
        i += 1

    alu_dst_rel_count = 0
    cemu_unsupported_op2_count = 0
    cemu_unsupported_op2_ops: set[int] = set()
    visited_alu = set()
    for addr, cnt in alu_clauses:
        if addr in visited_alu:
            continue
        visited_alu.add(addr)
        q = addr
        end = min(addr + cnt, n_qwords)
        while q < end:
            max_lit = -1
            while q < end:
                aw0, aw1 = struct.unpack_from("<II", code, q * 8)
                s0 = aw0 & 0x1FF
                s0_ch = (aw0 >> 10) & 3
                s1 = (aw0 >> 13) & 0x1FF
                s1_ch = (aw0 >> 23) & 3
                last = (aw0 >> 31) & 1
                is_op3 = ((aw1 >> 15) & 7) != 0
                if s0 == 253:
                    max_lit = max(max_lit, s0_ch)
                if s1 == 253:
                    max_lit = max(max_lit, s1_ch)
                if is_op3:
                    s2 = aw1 & 0x1FF
                    s2_ch = (aw1 >> 10) & 3
                    if s2 == 253:
                        max_lit = max(max_lit, s2_ch)
                else:
                    op2 = (aw1 >> 7) & 0x7FF
                    if op2 in CEMU_UNSUPPORTED_OP2 or op2 > CEMU_OP2_MAX_VALID:
                        cemu_unsupported_op2_count += 1
                        cemu_unsupported_op2_ops.add(op2)
                if (aw1 >> 28) & 1:
                    alu_dst_rel_count += 1
                q += 1
                if last:
                    break
            if max_lit >= 0:
                q += (max_lit // 2) + 1

    tex_ld_count = 0
    tex_resinfo_count = 0
    tex_set_cubemap_idx_count = 0
    gather4_count = 0
    broken_sample_c_dref_count = 0
    visited_tex = set()
    for addr, cnt in tex_clauses:
        if addr in visited_tex:
            continue
        visited_tex.add(addr)
        for t in range(cnt):
            off = addr * 8 + t * 16
            if off + 12 > len(code):
                break
            tw0, _tw1, tw2 = struct.unpack_from("<III", code, off)
            op = tw0 & 0x1F
            if op == 3:
                tex_ld_count += 1
            elif op == 4:
                tex_resinfo_count += 1
            elif op == 14:
                tex_set_cubemap_idx_count += 1
            elif op == 31:
                gather4_count += 1
            elif op in (24, 27):
                sx = (tw2 >> 20) & 7
                sy = (tw2 >> 23) & 7
                sw = (tw2 >> 29) & 7
                # TEX_SAMPLE_C (24) and TEX_SAMPLE_C_LZ (27) read Dref from W (shift 29).
                # W==7 (MASKED) is always broken; W==4 (SQ_SEL_0) is broken whenever UV is active
                # (literal texture(tS, vec3(0,0,0)) legitimately has sx==4, sy==4, sw==4).
                if sw == 7 or (sw == 4 and (sx < 4 or sy < 4)):
                    broken_sample_c_dref_count += 1
            elif op == 25 and ((tw2 >> 29) & 7) == 4:
                broken_sample_c_dref_count += 1

    return {
        "kcache_banks": sorted(kcache_banks),
        "exp_burst_count": exp_burst_count,
        "alu_dst_rel_count": alu_dst_rel_count,
        "cemu_unsupported_op2_count": cemu_unsupported_op2_count,
        "cemu_unsupported_op2_ops": sorted(cemu_unsupported_op2_ops),
        "tex_ld_count": tex_ld_count,
        "tex_resinfo_count": tex_resinfo_count,
        "tex_set_cubemap_idx_count": tex_set_cubemap_idx_count,
        "gather4_count": gather4_count,
        "broken_sample_c_dref_count": broken_sample_c_dref_count,
    }


def scan_vs_exports(vs_prog: bytes) -> tuple[int, list[int]]:
    """Scan R700 VS CF instructions for POS and PARAM exports."""
    param_exps = []
    pos_exps = 0
    for i in range(0, len(vs_prog) - 7, 8):
        w0, w1 = struct.unpack_from("<II", vs_prog, i)
        inst_alu = (w1 >> 26) & 0xF
        inst_non_alu = (w1 >> 23) & 0x7F
        if inst_alu not in (8, 9, 10, 11) and inst_non_alu in (0x27, 0x28):
            etype = (w0 >> 13) & 3
            abase = w0 & 0x1FFF
            burst = (w1 >> 17) & 0xF
            if etype == 2:
                param_exps.extend(range(abase, abase + burst + 1))
            elif etype == 1:
                pos_exps += burst + 1
            if (w1 >> 21) & 1:
                break
    return pos_exps, param_exps


def audit_and_patch_gsh(
    payload: bytes,
    disasm: str = "",
    patch: bool = True,
    allow_gather4: bool = False,
) -> tuple[bytes, dict]:
    """Audit a CafeGLSL GFD (.gsh) binary and optionally apply R600/Latte hardware patches."""
    errors = []
    warnings = []
    patches = []

    if len(payload) < 32 or payload[:4] != b"Gfx2":
        return payload, {
            "ok": False,
            "errors": ["invalid Gfx2 header"],
            "warnings": [],
            "patches": [],
        }

    buf = bytearray(payload)
    pos = 32
    blocks = {}
    while pos + 32 <= len(buf):
        magic, hdr_sz, _maj, _minv, btype, data_sz, _bid, _idx = struct.unpack_from(">4sIIIIIII", buf, pos)
        if magic != b"BLK{":
            errors.append(f"invalid BLK{{ magic at 0x{pos:x}")
            break
        body_start = pos + hdr_sz
        body_end = body_start + data_sz
        if body_end > len(buf):
            errors.append(f"truncated BLK{{ type={btype} at 0x{pos:x}")
            break
        blocks[btype] = (body_start, body_end)
        pos = body_end

    for req_bt, label in ((3, "VS header"), (5, "VS program"), (6, "PS header"), (7, "PS program")):
        if req_bt not in blocks:
            errors.append(f"missing GFD block {req_bt} ({label})")

    if errors:
        return bytes(buf), {"ok": False, "errors": errors, "warnings": warnings, "patches": patches}

    vs_hdr_s, vs_hdr_e = blocks[3]
    vs_prg_s, vs_prg_e = blocks[5]
    ps_hdr_s, ps_hdr_e = blocks[6]
    ps_prg_s, ps_prg_e = blocks[7]

    # 1. Inspect & patch VS header registers
    vs_sq_res = struct.unpack_from(">I", buf, vs_hdr_s + 0x00)[0]
    vs_out_cfg, vs_nout = struct.unpack_from(">II", buf, vs_hdr_s + 0x08)
    vs_gprs = vs_sq_res & 0xFF
    vs_stack = (vs_sq_res >> 8) & 0xFF
    n_exports = ((vs_out_cfg >> 1) & 0x1F) + 1
    exp_vs_nout = max(1, min(10, (n_exports + 3) // 4))
    if vs_nout > 10 or vs_nout != exp_vs_nout:
        if patch:
            struct.pack_into(">I", buf, vs_hdr_s + 0x0C, exp_vs_nout)
            patches.append(f"num_spi_vs_out_id:{vs_nout}->{exp_vs_nout}")
            vs_nout = exp_vs_nout
        else:
            errors.append(f"num_spi_vs_out_id={vs_nout} expected {exp_vs_nout}")

    # 2. Inspect & patch PS header registers
    ps_sq_res = struct.unpack_from(">I", buf, ps_hdr_s + 0x00)[0]
    ps_ctrl0, ps_ctrl1, ps_nin = struct.unpack_from(">III", buf, ps_hdr_s + 0x08)
    ps_gprs = ps_sq_res & 0xFF
    ps_stack = (ps_sq_res >> 8) & 0xFF

    # Ensure gl_FrontFacing (FRONT_FACE_ENA = 0x100) slot is populated by SPI on real Latte R700:
    # NUM_INTERP, num_spi_ps_input_cntl, and ps_gprs must all be > FRONT_FACE_ADDR, and
    # SPI_PS_INPUT_CNTL[ff_addr] = 0x780 (SEMANTIC=0x80 | DEFAULT_VAL=3=(1,1,1,1) | FLAT_SHADE=1),
    # which works identically under both R700 interpretations of FRONT_FACE_ALL_BITS=0.
    if (ps_ctrl1 & 0x100):
        ff_addr = (ps_ctrl1 >> 12) & 0x1F
        need_nin = ff_addr + 1
        in0_nin = ps_ctrl0 & 0x3F
        if ps_hdr_s + 20 + ff_addr * 4 + 4 <= ps_hdr_e:
            ff_cntl = struct.unpack_from(">I", buf, ps_hdr_s + 20 + ff_addr * 4)[0]
            if patch:
                ff_changed = False
                if in0_nin < need_nin:
                    ps_ctrl0 = (ps_ctrl0 & ~0x3F) | need_nin
                    struct.pack_into(">I", buf, ps_hdr_s + 0x08, ps_ctrl0)
                    ff_changed = True
                if ps_nin < need_nin:
                    ps_nin = need_nin
                    struct.pack_into(">I", buf, ps_hdr_s + 0x10, ps_nin)
                    ff_changed = True
                if ps_gprs < need_nin:
                    ps_sq_res = (ps_sq_res & ~0xFF) | need_nin
                    struct.pack_into(">I", buf, ps_hdr_s + 0x00, ps_sq_res)
                    ps_gprs = need_nin
                    ff_changed = True
                if ff_cntl == 0 or ff_cntl == 0x480:
                    struct.pack_into(">I", buf, ps_hdr_s + 20 + ff_addr * 4, 0x780)
                    ff_cntl = 0x780
                    ff_changed = True
                if ff_changed:
                    patches.append(f"fix_frontface_interp:ff={ff_addr},nin={need_nin},cntl=0x{ff_cntl:x}")
            else:
                if in0_nin < need_nin:
                    errors.append(f"FRONT_FACE_ENA=1 with NUM_INTERP={in0_nin} < {need_nin} (ff={ff_addr})")
                if ps_nin < need_nin:
                    errors.append(f"FRONT_FACE_ENA=1 with num_spi_ps_input_cntl={ps_nin} < {need_nin} (ff={ff_addr})")
                if ps_gprs < need_nin:
                    errors.append(f"FRONT_FACE_ENA=1 with ps_gprs={ps_gprs} < {need_nin} (ff={ff_addr})")
                if ff_cntl == 0 or ff_cntl == 0x480:
                    errors.append(f"FRONT_FACE_ENA=1 with spi_ps_input_cntl[{ff_addr}]=0x{ff_cntl:x} (expected 0x780)")
        else:
            errors.append(f"FRONT_FACE_ENA=1 with out-of-bounds ff_addr={ff_addr}")

    # num_spi_ps_input_cntl vs NUM_INTERP
    in0_nin = ps_ctrl0 & 0x3F
    if ps_nin != in0_nin and in0_nin <= 32:
        if patch:
            struct.pack_into(">I", buf, ps_hdr_s + 0x10, in0_nin)
            patches.append(f"num_spi_ps_input_cntl:{ps_nin}->{in0_nin}")
            ps_nin = in0_nin
        else:
            errors.append(f"num_spi_ps_input_cntl={ps_nin} != NUM_INTERP={in0_nin}")

    # cb_shader_control vs cb_shader_mask (critical for MRT >= 2 on real Latte GPU)
    cb_mask, cb_ctrl = struct.unpack_from(">II", buf, ps_hdr_s + 0x94)
    exp_cb_ctrl = sum((1 << i) for i in range(8) if (cb_mask >> (i * 4)) & 0xF)
    if exp_cb_ctrl != 0 and cb_ctrl != exp_cb_ctrl:
        if patch:
            struct.pack_into(">I", buf, ps_hdr_s + 0x98, exp_cb_ctrl)
            patches.append(f"cb_shader_control:0x{cb_ctrl:x}->0x{exp_cb_ctrl:x}(mask=0x{cb_mask:x})")
            cb_ctrl = exp_cb_ctrl
        else:
            errors.append(f"cb_shader_control=0x{cb_ctrl:x} != expected 0x{exp_cb_ctrl:x} (mask=0x{cb_mask:x})")

    # 3. Sanitize R600 TEX_SAMPLE* SRC_SEL==7 -> 0 and masked EXP PARAM/PIX (sel==7 -> 0,0,0,1)
    vs_code = bytearray(buf[vs_prg_s:vs_prg_e])
    ps_code = bytearray(buf[ps_prg_s:ps_prg_e])
    if patch:
        vs_exp_fixes = 0
        for k in range(0, len(vs_code) - 7, 8):
            w0, w1 = struct.unpack_from("<II", vs_code, k)
            if ((w1 >> 26) & 0xF) not in (8, 9, 10, 11) and ((w1 >> 23) & 0x7F) in (0x27, 0x28):
                if ((w0 >> 13) & 3) == 2:
                    nw1 = w1
                    for ch, sh in enumerate((0, 3, 6, 9)):
                        if ((nw1 >> sh) & 7) == 7:
                            nw1 = (nw1 & ~(7 << sh)) | ((5 if ch == 3 else 4) << sh)
                    if nw1 != w1:
                        struct.pack_into("<I", vs_code, k + 4, nw1)
                        vs_exp_fixes += 1
                if (w1 >> 21) & 1:
                    break
        if vs_exp_fixes:
            patches.append(f"vs_exp_param_unmask:{vs_exp_fixes}")
        ps_pix_fixes = 0
        for k in range(0, len(ps_code) - 7, 8):
            w0, w1 = struct.unpack_from("<II", ps_code, k)
            if ((w1 >> 26) & 0xF) not in (8, 9, 10, 11) and ((w1 >> 23) & 0x7F) in (0x27, 0x28):
                if ((w0 >> 13) & 3) == 0 and ((w1 >> 0) & 7, (w1 >> 3) & 7, (w1 >> 6) & 7, (w1 >> 9) & 7) == (7, 7, 7, 7):
                    nw1 = (w1 & ~0xFFF) | (4 | (4 << 3) | (4 << 6) | (5 << 9))
                    struct.pack_into("<I", ps_code, k + 4, nw1)
                    ps_pix_fixes += 1
                if (w1 >> 21) & 1:
                    break
        if ps_pix_fixes:
            patches.append(f"ps_exp_pix_unmask:{ps_pix_fixes}")
    new_vs, vs_tex_fixes, vs_kc = sanitize_r600_tex_masks(bytes(vs_code), allow_gather4=allow_gather4)
    new_ps, ps_tex_fixes, ps_kc = sanitize_r600_tex_masks(bytes(ps_code), allow_gather4=allow_gather4)
    vs_burst_fixes = 0
    ps_burst_fixes = 0
    vs_r123_fixes = 0
    ps_r123_fixes = 0
    vs_pb_fixes = 0
    ps_pb_fixes = 0
    if patch:
        new_vs, vs_r123_fixes, new_vs_sq = fix_r600_r123_op3_aliasing(new_vs, vs_sq_res, patch=True)
        new_ps, ps_r123_fixes, new_ps_sq = fix_r600_r123_op3_aliasing(new_ps, ps_sq_res, patch=True)
        if vs_r123_fixes:
            if new_vs_sq != vs_sq_res:
                struct.pack_into(">I", buf, vs_hdr_s + 0x00, new_vs_sq)
                vs_sq_res = new_vs_sq
                vs_gprs = vs_sq_res & 0xFF
            patches.append(f"vs_r123_op3_fixes:{vs_r123_fixes}")
        if ps_r123_fixes:
            if new_ps_sq != ps_sq_res:
                struct.pack_into(">I", buf, ps_hdr_s + 0x00, new_ps_sq)
                ps_sq_res = new_ps_sq
                ps_gprs = ps_sq_res & 0xFF
            patches.append(f"ps_r123_op3_fixes:{ps_r123_fixes}")
        new_vs, vs_pb_fixes, new_vs_sq = fix_r600_push_before_alu_split(new_vs, vs_sq_res, patch=True)
        new_ps, ps_pb_fixes, new_ps_sq = fix_r600_push_before_alu_split(new_ps, ps_sq_res, patch=True)
        if vs_pb_fixes:
            if new_vs_sq != vs_sq_res:
                struct.pack_into(">I", buf, vs_hdr_s + 0x00, new_vs_sq)
                vs_sq_res = new_vs_sq
                vs_gprs = vs_sq_res & 0xFF
            patches.append(f"vs_push_before_alu_split:{vs_pb_fixes}")
        if ps_pb_fixes:
            if new_ps_sq != ps_sq_res:
                struct.pack_into(">I", buf, ps_hdr_s + 0x00, new_ps_sq)
                ps_sq_res = new_ps_sq
                ps_gprs = ps_sq_res & 0xFF
            patches.append(f"ps_push_before_alu_split:{ps_pb_fixes}")
        new_vs, vs_burst_fixes = expand_r600_exp_burst(new_vs)
        new_ps, ps_burst_fixes = expand_r600_exp_burst(new_ps)
        if vs_burst_fixes:
            patches.append(f"vs_exp_burst_expand:{vs_burst_fixes}")
        if ps_burst_fixes:
            patches.append(f"ps_exp_burst_expand:{ps_burst_fixes}")
        if vs_tex_fixes:
            patches.append(f"vs_tex_src_sel_fixes:{vs_tex_fixes}")
        if ps_tex_fixes:
            patches.append(f"ps_tex_src_sel_fixes:{ps_tex_fixes}")
        if len(new_vs) != (vs_prg_e - vs_prg_s) or len(new_ps) != (ps_prg_e - ps_prg_s):
            # Update GX2VertexShader.size (0xd0) and GX2PixelShader.size (0xa4) and rebuild GFD blocks
            if vs_hdr_s + 0xD4 <= vs_hdr_e:
                struct.pack_into(">I", buf, vs_hdr_s + 0xD0, len(new_vs))
            if ps_hdr_s + 0xA8 <= ps_hdr_e:
                struct.pack_into(">I", buf, ps_hdr_s + 0xA4, len(new_ps))
            rebuilt = bytearray(buf[:32])
            p2 = 32
            while p2 + 32 <= len(buf):
                m2, hsz2, maj2, min2, bt2, dsz2, bid2, idx2 = struct.unpack_from(">4sIIIIIII", buf, p2)
                body2 = buf[p2 + hsz2 : p2 + hsz2 + dsz2]
                if bt2 == 5:
                    body2 = new_vs
                elif bt2 == 7:
                    body2 = new_ps
                rebuilt.extend(struct.pack(">4sIIIIIII", m2, hsz2, maj2, min2, bt2, len(body2), bid2, idx2))
                rebuilt.extend(body2)
                p2 += hsz2 + dsz2
            buf = rebuilt
            # Refresh block offsets for post-patch verification
            blocks.clear()
            p3 = 32
            while p3 + 32 <= len(buf):
                m3, hsz3, _, _, bt3, dsz3, _, _ = struct.unpack_from(">4sIIIIIII", buf, p3)
                blocks[bt3] = (p3 + hsz3, p3 + hsz3 + dsz3)
                p3 += hsz3 + dsz3
            vs_hdr_s, vs_hdr_e = blocks[3]
            vs_prg_s, vs_prg_e = blocks[5]
            ps_hdr_s, ps_hdr_e = blocks[6]
            ps_prg_s, ps_prg_e = blocks[7]
        else:
            if vs_tex_fixes or vs_r123_fixes or bytes(vs_code) != bytes(buf[vs_prg_s:vs_prg_e]):
                buf[vs_prg_s:vs_prg_e] = new_vs
            if ps_tex_fixes or ps_r123_fixes or bytes(ps_code) != bytes(buf[ps_prg_s:ps_prg_e]):
                buf[ps_prg_s:ps_prg_e] = new_ps
    else:
        new_vs = bytes(vs_code)
        new_ps = bytes(ps_code)
        if vs_tex_fixes or ps_tex_fixes:
            errors.append(f"unpatched TEX src_sel/op fixes remaining (vs={vs_tex_fixes}, ps={ps_tex_fixes})")

    # 4. Verify VS exports vs VS header & PS inputs
    pos_exps, param_exps = scan_vs_exports(new_vs)
    if pos_exps < 1:
        errors.append("VS emitted no POS export")
    expected_vs_params = list(range(n_exports))
    if sorted(set(param_exps)) != expected_vs_params:
        warnings.append(f"VS EXP PARAM {param_exps} vs VS n_exports {n_exports}")
    vs_sems = set()
    for k in range(vs_nout):
        if vs_hdr_s + 0x10 + (k + 1) * 4 <= vs_hdr_e:
            w = struct.unpack_from(">I", buf, vs_hdr_s + 0x10 + k * 4)[0]
            for b in range(4):
                if k * 4 + b < n_exports:
                    vs_sems.add((w >> (b * 8)) & 0xFF)
    for k in range(ps_nin):
        if ps_hdr_s + 20 + (k + 1) * 4 <= ps_hdr_e:
            cntl = struct.unpack_from(">I", buf, ps_hdr_s + 20 + k * 4)[0]
            sem = cntl & 0xFF
            if sem != 0xFF and (cntl & 0x20000) and sem not in vs_sems and patch:
                patched_slot = False
                for vk in range(vs_nout):
                    if vs_hdr_s + 0x10 + (vk + 1) * 4 <= vs_hdr_e:
                        w = struct.unpack_from(">I", buf, vs_hdr_s + 0x10 + vk * 4)[0]
                        for b in range(4):
                            if vk * 4 + b < n_exports and ((w >> (b * 8)) & 0xFF) == 0xFF:
                                nw = (w & ~(0xFF << (b * 8))) | (sem << (b * 8))
                                struct.pack_into(">I", buf, vs_hdr_s + 0x10 + vk * 4, nw)
                                vs_sems.add(sem)
                                patches.append(f"spi_vs_out_id[{vk}]:0x{w:08x}->0x{nw:08x}(pt_sprite_tex)")
                                patched_slot = True
                                break
                        if patched_slot:
                            break
            if sem != 0x80 and sem != 0xFF and not (cntl & 0x20000):
                if sem not in vs_sems:
                    warnings.append(f"PS input[{k}] semantic 0x{sem:02x} missing from VS exports {sorted(vs_sems)}")

    # 5. Disassembly & Cemu Vulkan / real Latte R700 hardware safety checks
    vs_ops = scan_r600_stage_ops(new_vs)
    ps_ops = scan_r600_stage_ops(new_ps)
    vs_tex_hazards = scan_r600_tex_raw_hazards(new_vs)
    ps_tex_hazards = scan_r600_tex_raw_hazards(new_ps)
    if vs_tex_hazards or ps_tex_hazards:
        errors.append(
            f"same-clause CF_TEX RAW hazard remaining (vs={len(vs_tex_hazards)}, ps={len(ps_tex_hazards)})"
        )
    _, vs_r123_rem, _ = fix_r600_r123_op3_aliasing(new_vs, vs_sq_res, patch=False)
    _, ps_r123_rem, _ = fix_r600_r123_op3_aliasing(new_ps, ps_sq_res, patch=False)
    if vs_r123_rem > 0 or ps_r123_rem > 0:
        errors.append(f"R123 same-group OP3 T-slot aliasing remaining (vs={vs_r123_rem}, ps={ps_r123_rem})")
    _, vs_pb_rem, _ = fix_r600_push_before_alu_split(new_vs, vs_sq_res, patch=False)
    _, ps_pb_rem, _ = fix_r600_push_before_alu_split(new_ps, ps_sq_res, patch=False)
    if vs_pb_rem > 0 or ps_pb_rem > 0:
        errors.append(f"ALU_PUSH_BEFORE KCache clause split remaining (vs={vs_pb_rem}, ps={ps_pb_rem})")
    vs_zero_ubo_tex_ld = (len(vs_ops["kcache_banks"]) == 0 and vs_ops["tex_ld_count"] > 0)
    if vs_zero_ubo_tex_ld:
        errors.append(
            f"VS has 0 KCache UBO banks with TEX_LD (op=3, hits={vs_ops['tex_ld_count']}) "
            f"(Cemu Vulkan 'non-opaque uniforms outside a block' trap)"
        )
    if vs_ops["broken_sample_c_dref_count"] > 0 or ps_ops["broken_sample_c_dref_count"] > 0:
        errors.append(
            f"broken TEX_SAMPLE_C/LZ Dref channel (vs={vs_ops['broken_sample_c_dref_count']}, "
            f"ps={ps_ops['broken_sample_c_dref_count']})"
        )
    vs_dst_rel_tex_hazard = (
        vs_ops["alu_dst_rel_count"] > 0
        and (vs_ops["tex_resinfo_count"] > 0 or vs_ops["tex_set_cubemap_idx_count"] > 0)
    )
    ps_dst_rel_tex_hazard = (
        ps_ops["alu_dst_rel_count"] > 0
        and (ps_ops["tex_resinfo_count"] > 0 or ps_ops["tex_set_cubemap_idx_count"] > 0)
    )
    if vs_dst_rel_tex_hazard:
        errors.append(
            f"VS ALU dst_rel ({vs_ops['alu_dst_rel_count']}) with TEX resinfo/cubemap_idx "
            f"(op4={vs_ops['tex_resinfo_count']}, op14={vs_ops['tex_set_cubemap_idx_count']}) "
            f"(Cemu 2.6 LatteDecompiler Ri/R1i/R2i GLSL compile failure)"
        )
    if ps_dst_rel_tex_hazard:
        errors.append(
            f"PS ALU dst_rel ({ps_ops['alu_dst_rel_count']}) with TEX resinfo/cubemap_idx "
            f"(op4={ps_ops['tex_resinfo_count']}, op14={ps_ops['tex_set_cubemap_idx_count']}) "
            f"(Cemu 2.6 LatteDecompiler Ri/R1i/R2i GLSL compile failure)"
        )
    if vs_ops["cemu_unsupported_op2_count"] > 0:
        ops_hex = ",".join(f"0x{op:02x}" for op in vs_ops["cemu_unsupported_op2_ops"])
        errors.append(
            f"VS Cemu-unsupported R600 ALU OP2 ({vs_ops['cemu_unsupported_op2_count']} insts: {ops_hex}) "
            f"(Cemu 2.6 'Unable to compile shader')"
        )
    if ps_ops["cemu_unsupported_op2_count"] > 0:
        ops_hex = ",".join(f"0x{op:02x}" for op in ps_ops["cemu_unsupported_op2_ops"])
        errors.append(
            f"PS Cemu-unsupported R600 ALU OP2 ({ps_ops['cemu_unsupported_op2_count']} insts: {ops_hex}) "
            f"(Cemu 2.6 'Unable to compile shader')"
        )

    unsafe_vfetch = UNSAFE_VFETCH_RE.findall(disasm) if disasm else []
    if unsafe_vfetch:
        errors.append(f"unsafe UBO VFETCH RID:128..159 ({len(unsafe_vfetch)} hits): {unsafe_vfetch[:2]}")
    else_cnt = len(ELSE_RE.findall(disasm)) if disasm else 0
    push_cnt = len(PUSH_RE.findall(disasm)) if disasm else 0
    if else_cnt > 0:
        warnings.append(f"CF ELSE count={else_cnt}")
    # Audit 7d: Enforce exact Latte Tier-0 (vs<=48, ps<=200) OR Tier-1 (vs<=80, ps<=168) GPR partition limits
    # (and architectural 128 GPR/thread stage cap, failing if vs_gprs > 80 or ps_gprs > 200).
    fits_tier0 = (vs_gprs <= 48 and ps_gprs <= 200)
    fits_tier1 = (vs_gprs <= 80 and ps_gprs <= 168)
    gpr_partition_ok = (vs_gprs <= 80 and ps_gprs <= 200 and ps_gprs <= 128 and (fits_tier0 or fits_tier1))
    if not gpr_partition_ok:
        errors.append(
            f"GPR partition violation vs={vs_gprs} ps={ps_gprs} "
            f"(requires Tier-0 vs<=48&ps<=200 or Tier-1 vs<=80&ps<=168, ps<=128)"
        )

    report = {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "patches": patches,
        "vs_bytes": len(new_vs),
        "ps_bytes": len(new_ps),
        "vs_gprs": vs_gprs,
        "vs_stack": vs_stack,
        "ps_gprs": ps_gprs,
        "ps_stack": ps_stack,
        "gpr_partition_ok": gpr_partition_ok,
        "num_spi_vs_out_id": vs_nout,
        "num_spi_ps_input_cntl": ps_nin,
        "cb_shader_mask": cb_mask,
        "cb_shader_control": cb_ctrl,
        "vs_pos_exports": pos_exps,
        "vs_param_exports": param_exps,
        "unsafe_vfetch_count": len(unsafe_vfetch),
        "else_count": else_cnt,
        "push_count": push_cnt,
        "vs_kcache_banks": vs_ops["kcache_banks"],
        "ps_kcache_banks": ps_ops["kcache_banks"],
        "vs_tex_ld_count": vs_ops["tex_ld_count"],
        "vs_zero_ubo_tex_ld": vs_zero_ubo_tex_ld,
        "vs_exp_burst_count": vs_ops["exp_burst_count"],
        "ps_exp_burst_count": ps_ops["exp_burst_count"],
        "vs_gather4_count": vs_ops["gather4_count"],
        "ps_gather4_count": ps_ops["gather4_count"],
        "allow_gather4": allow_gather4,
        "vs_tex_raw_hazards": len(vs_tex_hazards),
        "ps_tex_raw_hazards": len(ps_tex_hazards),
        "vs_r123_collisions": vs_r123_rem,
        "ps_r123_collisions": ps_r123_rem,
        "vs_push_before_alu_splits": vs_pb_rem,
        "ps_push_before_alu_splits": ps_pb_rem,
        "vs_broken_sample_c_dref": vs_ops["broken_sample_c_dref_count"],
        "ps_broken_sample_c_dref": ps_ops["broken_sample_c_dref_count"],
        "vs_alu_dst_rel_count": vs_ops["alu_dst_rel_count"],
        "ps_alu_dst_rel_count": ps_ops["alu_dst_rel_count"],
        "vs_tex_resinfo_count": vs_ops["tex_resinfo_count"],
        "ps_tex_resinfo_count": ps_ops["tex_resinfo_count"],
        "vs_tex_set_cubemap_idx_count": vs_ops["tex_set_cubemap_idx_count"],
        "ps_tex_set_cubemap_idx_count": ps_ops["tex_set_cubemap_idx_count"],
        "vs_dst_rel_tex_hazard": vs_dst_rel_tex_hazard,
        "ps_dst_rel_tex_hazard": ps_dst_rel_tex_hazard,
        "vs_cemu_unsupported_op2": vs_ops["cemu_unsupported_op2_count"],
        "ps_cemu_unsupported_op2": ps_ops["cemu_unsupported_op2_count"],
        "vs_cemu_unsupported_op2_ops": [f"0x{op:02x}" for op in vs_ops["cemu_unsupported_op2_ops"]],
        "ps_cemu_unsupported_op2_ops": [f"0x{op:02x}" for op in ps_ops["cemu_unsupported_op2_ops"]],
    }
    return bytes(buf), report


def audit_pak(pak_path: Path, patch_inplace: bool = False) -> dict:
    """Audit (and optionally patch in-place) every shader pair in a big-endian wiiu_shaders.pak (WSPK) archive."""
    raw = pak_path.read_bytes()
    if len(raw) < 32 or raw[:4] != b"WSPK":
        return {"ok": False, "error": "invalid WSPK header"}
    data = bytearray(raw)
    magic, ver, count, esz, data_off, total_sz, _, _ = struct.unpack_from(">IIIIIIII", data, 0)
    if esz != 160:
        return {"ok": False, "error": f"unexpected ShaderPakEntry size {esz} (expected 160)"}
    errors = 0
    bad_entry_meta = 0
    miss_def = 0
    burst_gt_0 = 0
    gather4 = 0
    zero_ubo_tex_ld_vs = 0
    r123_collisions = 0
    push_before_alu_splits = 0
    tex_raw_hazards = 0
    broken_sample_c_dref = 0
    dst_rel_tex_hazards = 0
    cemu_unsupported_op2 = 0
    gpr_partition_violations = 0
    patched_pairs = 0
    size_changed = False
    patched_blobs: list[bytes] = []
    zero_ubo_vs_hashes = set()
    error_samples = []

    for idx in range(count):
        off = 32 + idx * esz
        vh, fh, gsh_off, gsh_sz, flags = struct.unpack_from(">QQIII", data, off)
        gsh = bytes(data[gsh_off : gsh_off + gsh_sz])
        patched_gsh, rep = audit_and_patch_gsh(gsh, patch=patch_inplace)
        if patch_inplace and patched_gsh != gsh:
            if len(patched_gsh) != gsh_sz:
                size_changed = True
            else:
                data[gsh_off : gsh_off + gsh_sz] = patched_gsh
            # Update vs_gprs (+48), vs_stack (+49), ps_gprs (+50), ps_stack (+51) in ShaderPakEntry
            data[off + 48] = min(rep["vs_gprs"], 255)
            data[off + 49] = min(rep["vs_stack"], 255)
            data[off + 50] = min(rep["ps_gprs"], 255)
            data[off + 51] = min(rep["ps_stack"], 255)
            patched_pairs += 1
        if patch_inplace:
            patched_blobs.append(patched_gsh)

        # Verify ShaderPakEntry reflection/header fields (runtime/include/shader_pak.h)
        vs_tex_count, fs_tex_count, vs_gmem_bind, fs_rscale_bind, ent_vs_gprs, ent_vs_stack, ent_ps_gprs, ent_ps_stack = (
            struct.unpack_from(">BBBBBBBB", data, off + 44)
        )
        vs_cbuf_map = data[off + 56 : off + 74]
        fs_cbuf_map = data[off + 74 : off + 92]
        vs_tex_map = data[off + 92 : off + 108]
        fs_tex_map = data[off + 108 : off + 124]
        vs_rscale_bind_plus1 = data[off + 124]
        vs_tex_slot_plus1 = data[off + 125 : off + 128]
        meta_errs = []
        if vs_tex_count > 16:
            meta_errs.append(f"vs_tex_count={vs_tex_count} > 16")
        elif vs_tex_count != sum(1 for x in vs_tex_map if x != 0xFF):
            meta_errs.append(f"vs_tex_count={vs_tex_count} != vs_tex_map active count")
        if fs_tex_count > 16:
            meta_errs.append(f"fs_tex_count={fs_tex_count} > 16")
        elif fs_tex_count != sum(1 for x in fs_tex_map if x != 0xFF):
            meta_errs.append(f"fs_tex_count={fs_tex_count} != fs_tex_map active count")
        if vs_gmem_bind != 0xFF and (vs_gmem_bind & 0x7F) >= 16:
            meta_errs.append(f"vs_gmem_bind=0x{vs_gmem_bind:02x} out of range")
        elif bool(flags & (1 << 4)) != (vs_gmem_bind != 0xFF):
            meta_errs.append(f"vs_gmem_bind=0x{vs_gmem_bind:02x} mismatches FLAG_HAS_GMEM (flags=0x{flags:x})")
        if vs_rscale_bind_plus1 > 0:
            vs_rs = vs_rscale_bind_plus1 - 1
            used_vs_ubos = {x for x in vs_cbuf_map if x != 0xFF and not (x & 0x80)}
            if vs_rs >= 14:
                meta_errs.append(f"vs_rscale_bind={vs_rs} out of range (>=14)")
            elif vs_rs in used_vs_ubos:
                meta_errs.append(f"vs_rscale_bind={vs_rs} collides with vs_cbuf_map {sorted(used_vs_ubos)}")
        for ti, sl_p1 in enumerate(vs_tex_slot_plus1):
            if sl_p1 > 32:
                meta_errs.append(f"vs_tex_slot_plus1[{ti}]={sl_p1} out of range (>32)")
        if fs_rscale_bind != 0xFF and fs_rscale_bind >= 16:
            meta_errs.append(f"fs_rscale_bind={fs_rscale_bind} out of range")
        else:
            exp_rscale = (
                sum(1 for x in fs_cbuf_map if x != 0xFF and not (x & 0x80))
                if (flags & (1 << 3))
                else 0xFF
            )
            if fs_rscale_bind != exp_rscale:
                meta_errs.append(f"fs_rscale_bind={fs_rscale_bind} != expected {exp_rscale}")
        # Verify fs_cbuf_map[17] (fs_gmem_bind: 0..13 static KCache UBO or 0x80|tb fallback usampler2D)
        fs_gmem_bind = fs_cbuf_map[17]
        if fs_gmem_bind != 0xFF:
            if fs_gmem_bind & 0x80:
                fg_tb = fs_gmem_bind & 0x7F
                used_fs_tex = {x for x in fs_tex_map if x != 0xFF} | {
                    (x & 0x7F) for x in fs_cbuf_map[:17] if x != 0xFF and (x & 0x80)
                }
                if fg_tb >= 16:
                    meta_errs.append(f"fs_gmem_bind=0x{fs_gmem_bind:02x} tex unit out of range (>=16)")
                elif fg_tb in used_fs_tex:
                    meta_errs.append(f"fs_gmem_bind=0x{fs_gmem_bind:02x} collides with FS tex units {sorted(used_fs_tex)}")
            else:
                used_fs_ubos = {x for x in fs_cbuf_map[:17] if x != 0xFF and not (x & 0x80)}
                if fs_rscale_bind != 0xFF:
                    used_fs_ubos.add(fs_rscale_bind)
                if fs_gmem_bind >= 14:
                    meta_errs.append(f"fs_gmem_bind={fs_gmem_bind} UBO binding out of range (>=14)")
                elif fs_gmem_bind in used_fs_ubos:
                    meta_errs.append(f"fs_gmem_bind={fs_gmem_bind} collides with FS UBOs {sorted(used_fs_ubos)}")
        if rep["ok"]:
            if ent_vs_gprs != min(rep["vs_gprs"], 255):
                meta_errs.append(f"entry vs_gprs={ent_vs_gprs} != gsh vs_gprs={rep['vs_gprs']}")
            if ent_ps_gprs != min(rep["ps_gprs"], 255):
                meta_errs.append(f"entry ps_gprs={ent_ps_gprs} != gsh ps_gprs={rep['ps_gprs']}")
        if meta_errs:
            bad_entry_meta += 1
            rep["errors"].extend(meta_errs)
            rep["ok"] = False

        if not rep["ok"]:
            errors += 1
            if len(error_samples) < 20:
                error_samples.append({
                    "idx": idx,
                    "vs_hash": f"{vh:016x}",
                    "fs_hash": f"{fh:016x}",
                    "flags": flags,
                    "errors": rep["errors"],
                })
        for w in rep.get("warnings", []):
            if "missing from VS exports" in w:
                miss_def += 1
        if rep.get("vs_exp_burst_count", 0) > 0 or rep.get("ps_exp_burst_count", 0) > 0:
            burst_gt_0 += 1
        if rep.get("vs_gather4_count", 0) > 0 or rep.get("ps_gather4_count", 0) > 0:
            gather4 += 1
        if rep.get("vs_zero_ubo_tex_ld", False):
            zero_ubo_tex_ld_vs += 1
            zero_ubo_vs_hashes.add(f"{vh:016x}")
        if rep.get("vs_r123_collisions", 0) > 0 or rep.get("ps_r123_collisions", 0) > 0:
            r123_collisions += 1
        if rep.get("vs_push_before_alu_splits", 0) > 0 or rep.get("ps_push_before_alu_splits", 0) > 0:
            push_before_alu_splits += 1
        if rep.get("vs_tex_raw_hazards", 0) > 0 or rep.get("ps_tex_raw_hazards", 0) > 0:
            tex_raw_hazards += 1
        if rep.get("vs_broken_sample_c_dref", 0) > 0 or rep.get("ps_broken_sample_c_dref", 0) > 0:
            broken_sample_c_dref += 1
        if rep.get("vs_dst_rel_tex_hazard", False) or rep.get("ps_dst_rel_tex_hazard", False):
            dst_rel_tex_hazards += 1
        if rep.get("vs_cemu_unsupported_op2", 0) > 0 or rep.get("ps_cemu_unsupported_op2", 0) > 0:
            cemu_unsupported_op2 += 1
        if not rep.get("gpr_partition_ok", True):
            gpr_partition_violations += 1

    if patch_inplace and patched_pairs > 0:
        if size_changed:
            # Rebuild 64-byte-aligned WSPK payload region preserving exact header/table ordering
            cursor = data_off
            payload_parts = []
            for idx, blob in enumerate(patched_blobs):
                off = 32 + idx * esz
                gsh_off = cursor
                gsh_sz = len(blob)
                pad = ((gsh_sz + 63) & ~63) - gsh_sz
                struct.pack_into(">II", data, off + 16, gsh_off, gsh_sz)
                payload_parts.append(blob)
                if pad:
                    payload_parts.append(b"\x00" * pad)
                cursor += gsh_sz + pad
            new_total_sz = cursor
            struct.pack_into(">I", data, 20, new_total_sz)
            with open(pak_path, "wb") as f:
                f.write(data[:data_off])
                for part in payload_parts:
                    f.write(part)
        else:
            pak_path.write_bytes(bytes(data))

    ok = (
        errors == 0
        and bad_entry_meta == 0
        and miss_def == 0
        and burst_gt_0 == 0
        and gather4 == 0
        and zero_ubo_tex_ld_vs == 0
        and r123_collisions == 0
        and push_before_alu_splits == 0
        and tex_raw_hazards == 0
        and broken_sample_c_dref == 0
        and dst_rel_tex_hazards == 0
        and cemu_unsupported_op2 == 0
        and gpr_partition_violations == 0
    )
    return {
        "ok": ok,
        "pak_path": str(pak_path),
        "total": count,
        "patched_pairs": patched_pairs,
        "errors": errors,
        "bad_entry_meta": bad_entry_meta,
        "miss_def": miss_def,
        "burst>0": burst_gt_0,
        "gather4": gather4,
        "zero_ubo_tex_ld_vs": zero_ubo_tex_ld_vs,
        "r123_collisions": r123_collisions,
        "push_before_alu_splits": push_before_alu_splits,
        "tex_raw_hazards": tex_raw_hazards,
        "broken_sample_c_dref": broken_sample_c_dref,
        "dst_rel_tex_hazards": dst_rel_tex_hazards,
        "cemu_unsupported_op2": cemu_unsupported_op2,
        "gpr_partition_violations": gpr_partition_violations,
        "zero_ubo_tex_ld_vs_unique": sorted(zero_ubo_vs_hashes),
        "error_samples": error_samples,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gsh", type=Path, help="Path to a .gsh binary or wiiu_shaders.pak archive")
    ap.add_argument("--patch-inplace", "--patch", dest="patch_inplace", action="store_true")
    ap.add_argument(
        "--allow-gather4",
        action="store_true",
        help="Preserve TEX_GATHER4 (op=31) intact for native Wii U Latte hardware shaders (e.g. SGSR v1)",
    )
    args = ap.parse_args()
    data = args.gsh.read_bytes()
    if data[:4] == b"WSPK":
        rep = audit_pak(args.gsh, patch_inplace=args.patch_inplace)
        print(json.dumps(rep, indent=2))
        sys.exit(0 if rep["ok"] else 1)
    patched, rep = audit_and_patch_gsh(data, patch=args.patch_inplace, allow_gather4=args.allow_gather4)
    if args.patch_inplace and patched != data:
        args.gsh.write_bytes(patched)
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
