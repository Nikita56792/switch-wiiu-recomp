"""Recompiles ACNH v1.0.0 for Wii U Espresso (PPC32-BE): lifts main and sdk, skipping subsdk0 (HLE'd to h264.rpl).

Usage:
  gen_game.py <exefs dir or game dir> <output dir>
              [--rpl-split N] [--max-funcs-per-rpl M]
              [--sdk-reachable-only] [-j N]

Reads MAIN_BASE and SDK_BASE from acnh-wiiu/runtime/include/rt.h.
Writes <outdir>/main/..., <outdir>/sdk/..., <outdir>/gamelib_modules.c, and <outdir>/rpl_build_manifest.json.
"""
import argparse
import bisect
import json
import os
import re
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

from gen import Module, discover_entries, rt_const
from nso import (
    Nso,
    R_AARCH64_ABS64,
    R_AARCH64_GLOB_DAT,
    R_AARCH64_JUMP_SLOT,
    R_AARCH64_RELATIVE,
    DT_FINI,
    DT_FINI_ARRAY,
    DT_FINI_ARRAYSZ,
    DT_INIT_ARRAY,
    DT_INIT_ARRAYSZ,
)


# Explicit runtime-invoked SDK entrypoints (thread trampolines, init, allocator, mutex/TLS hooks)
RUNTIME_SDK_EXPLICIT_ADDRS = (
    0x050D42C0,  # ThreadManagerImplByHorizon thread entry
    0x050A11A0,  # nn::init::Start
    0x05048460,  # nn::util::RelocationTable::Relocate
    0x050485C0,  # nn::util::RelocationTable::Unrelocate
    0x050CD5F0,  # nn::os::GetTlsValue
    0x050D58C0,  # InternalCriticalSectionImplByHorizon::Enter
    0x050D59B0,  # InternalCriticalSectionImplByHorizon::Leave
    0x050A2200,  # nn::lmem::detail::InitHeapHead
    0x050A3070,  # nn::lmem::detail::CreateFrameHeap
    0x050A1A30,  # nn::lmem::CreateFrameHeap
    0x050CFB48,  # inside 0x050cfae0
    0x050CFAE0,  # ThreadManager helper
    0x050CCA20,  # nn::os::SdkMutexType::Lock (wrapped by diag override)
    0x050CCAA0,  # nn::os::SdkMutexType::Unlock (wrapped by diag override)
)


def _writes_gpr_rd(w: int) -> bool:
    """Return True if AArch64 instruction writes GPR bits[4:0]."""
    op0 = (w >> 25) & 0xF
    if op0 in (0b1010, 0b1011):  # Branch / Exception / System
        return False
    if (w & 0x0A000000) == 0x08000000:  # Loads / Stores
        if (w >> 26) & 1:  # SIMD/FP load/store does not write GPR rd
            return False
        if (w & 0x3A000000) == 0x28000000:  # LDP/STP
            return bool((w >> 22) & 1)
        if (w & 0x3A000000) == 0x38000000:  # Single load/store
            return ((w >> 22) & 3) != 0
        return True
    if (op0 & 0b0111) == 0b0111:  # SIMD / FP data processing
        return (w & 0x5F200000) == 0x1E200000
    return True


def _collect_runtime_sdk_refs(runtime_dir: Path):
    """Scan runtime/ C sources for hle_register(_impl) intercepts and loader_find_symbol/guest_sym roots."""
    hle_runtime_names = set()
    rt_sym_roots = set()
    if not runtime_dir.exists():
        return hle_runtime_names, rt_sym_roots
    for p in runtime_dir.rglob('*.c'):
        txt = p.read_text(errors='ignore')
        for m in re.finditer(r'hle_register(?:_impl)?\s*\(\s*"([^"]+)"', txt):
            hle_runtime_names.add(m.group(1))
        for m in re.finditer(r'(?:loader_find_symbol|guest_sym)\s*\(\s*"([^"]+)"', txt):
            rt_sym_roots.add(m.group(1))
    return hle_runtime_names, rt_sym_roots


def resolve_exefs(game_dir: Path) -> Path:
    if (game_dir / 'main').exists():
        return game_dir
    if (game_dir / 'exefs' / 'main').exists():
        return game_dir / 'exefs'
    sys.exit(f'{game_dir}: cannot find main NSO (checked ./main and ./exefs/main)')


def compute_sdk_reachable(main_path: Path, sdk_path: Path, sdk_base: int, hle_path: Path):
    """Compute exact, sound guest addresses of sdk functions reachable from main + sdk init/fini + runtime.

    Uses exact PLT (`JUMP_SLOT`) resolution, CFG-sound ADRP+ADD/LDR/LDP/LDRQ/MOV dataflow separating
    single GOT/pointer slot loads from object/vtable address-takes, named ELF data symbol ranges,
    and Itanium C++ multi-inheritance vtable cluster expansion (bridging negative offset_to_top only).
    """
    from collections import defaultdict

    main_nso = Nso(str(main_path))
    m_sdk = Module('sdk', str(sdk_path), sdk_base)
    entries, _, _, _ = discover_entries(m_sdk)
    entry_list = sorted(entries)

    hle_want = set()
    if hle_path and hle_path.exists():
        hle_want = {l.strip() for l in hle_path.read_text().splitlines()
                    if l.strip() and not l.startswith('#')}

    hle_runtime_names, rt_sym_roots = _collect_runtime_sdk_refs(ROOT / 'runtime')

    # Map all sdk exports (both text and data symbols with sizes)
    sdk_exports = {}
    sdk_data_syms = []
    for name, info, shndx, value, size in m_sdk.nso.syms:
        if shndx and name:
            addr = sdk_base + value
            sdk_exports[name] = (info, addr, size)
            if not m_sdk.in_text(addr) and size > 0:
                sdk_data_syms.append((addr, addr + size, name))
    sdk_data_syms.sort()
    sdk_data_sym_starts = [x[0] for x in sdk_data_syms]

    def find_data_sym(addr):
        i = bisect.bisect_right(sdk_data_sym_starts, addr) - 1
        if i >= 0 and sdk_data_syms[i][0] <= addr < sdk_data_syms[i][1]:
            return sdk_data_syms[i]
        return None

    def containing_entry(addr):
        if addr in entries:
            return addr
        i = bisect.bisect_right(entry_list, addr) - 1
        if i >= 0 and entry_list[i] <= addr < entries[entry_list[i]][0]:
            return entry_list[i]
        return None

    # Build exact sdk internal reloc map: slot_addr -> target_addr
    reloc_at = {}
    got_addrs = set()
    non_got_reloc_addrs = []
    for r_off, typ, sym_idx, r_add in m_sdk.nso.relocs:
        where = sdk_base + r_off
        if typ == R_AARCH64_RELATIVE:
            reloc_at[where] = sdk_base + r_add
            non_got_reloc_addrs.append(where)
        elif typ in (R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT):
            if sym_idx < len(m_sdk.nso.syms):
                _, _, shndx, val, _ = m_sdk.nso.syms[sym_idx]
                if shndx:
                    reloc_at[where] = sdk_base + val + r_add
                    if typ in (R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT):
                        got_addrs.add(where)
                    else:
                        non_got_reloc_addrs.append(where)
    non_got_reloc_addrs.sort()
    got_lo = min(got_addrs) if got_addrs else 0
    got_hi = (max(got_addrs) + 8) if got_addrs else 0

    init_lo = sdk_base + m_sdk.nso.dyn.get(DT_INIT_ARRAY, 0)
    init_hi = init_lo + m_sdk.nso.dyn.get(DT_INIT_ARRAYSZ, 0)
    fini_lo = sdk_base + m_sdk.nso.dyn.get(DT_FINI_ARRAY, 0)
    fini_hi = fini_lo + m_sdk.nso.dyn.get(DT_FINI_ARRAYSZ, 0)

    # Group non-GOT relocs into vtable/table clusters: contiguous (gap == 8) OR
    # 16-byte gap with negative int64 (Itanium C++ multi-inheritance secondary vtable offset_to_top).
    # Never bridges across offset_to_top == 0 (adjacent unrelated vtables) or init/fini arrays.
    clusters = []
    for a in non_got_reloc_addrs:
        if (init_lo <= a < init_hi) or (fini_lo <= a < fini_hi):
            continue
        if clusters:
            prev = clusters[-1][1]
            gap = a - prev
            merge = (gap == 8)
            if gap == 16:
                mid_val = m_sdk.nso.u64(prev + 8 - sdk_base)
                if mid_val >= 0xFFFFFFFFFFFF0000:
                    merge = True
            if merge:
                clusters[-1][1] = a
                clusters[-1][2].append(a)
                continue
        clusters.append([a, a, [a]])
    cluster_starts = [c[0] for c in clusters]

    def find_cluster(addr):
        i = bisect.bisect_right(cluster_starts, addr + 16) - 1
        if i >= 0 and clusters[i][0] - 16 <= addr <= clusters[i][1]:
            return i
        return None

    # Build root set
    code_roots = set()
    data_roots = set()

    # 1. All symbols imported by main (DT_RELA + DT_JMPREL + imports) that live in sdk
    main_sym_refs = {s[0] for s in main_nso.imports()}
    for _, _, sym_idx, _ in main_nso.relocs:
        if sym_idx and sym_idx < len(main_nso.syms):
            nm = main_nso.syms[sym_idx][0]
            if nm:
                main_sym_refs.add(nm)
    for sym in main_sym_refs:
        if sym in sdk_exports:
            _, addr, _ = sdk_exports[sym]
            if m_sdk.in_text(addr):
                # Symbols registered in runtime HLE are bound by loader.c directly to HLE_BASE for main
                if sym not in hle_runtime_names:
                    e = containing_entry(addr)
                    if e is not None:
                        code_roots.add(e)
            else:
                data_roots.add(addr)

    # 2. SDK DT_INIT / DT_INIT_ARRAY / DT_FINI / DT_FINI_ARRAY functions
    for off in m_sdk.nso.init_funcs():
        e = containing_entry(sdk_base + off)
        if e is not None:
            code_roots.add(e)
    if DT_FINI in m_sdk.nso.dyn:
        e = containing_entry(sdk_base + m_sdk.nso.dyn[DT_FINI])
        if e is not None:
            code_roots.add(e)
    if DT_FINI_ARRAY in m_sdk.nso.dyn and DT_FINI_ARRAYSZ in m_sdk.nso.dyn:
        arr, sz = m_sdk.nso.dyn[DT_FINI_ARRAY], m_sdk.nso.dyn[DT_FINI_ARRAYSZ]
        rel_map = {r_off: r_add for r_off, typ, _, r_add in m_sdk.nso.relocs if typ == R_AARCH64_RELATIVE}
        for off in range(arr, arr + sz, 8):
            val = rel_map.get(off, m_sdk.nso.u64(off))
            if val:
                e = containing_entry(sdk_base + val)
                if e is not None:
                    code_roots.add(e)

    # 3. Explicit runtime-called SDK entrypoints & loader_find_symbol/guest_sym targets
    for a in RUNTIME_SDK_EXPLICIT_ADDRS:
        e = containing_entry(a)
        if e is not None:
            code_roots.add(e)
    for sym in rt_sym_roots:
        if sym in sdk_exports:
            _, addr, _ = sdk_exports[sym]
            if m_sdk.in_text(addr):
                e = containing_entry(addr)
                if e is not None:
                    code_roots.add(e)
            else:
                data_roots.add(addr)

    # 4. Writable .data relocs (after fini_array) as conservative data roots
    for a in non_got_reloc_addrs:
        if a >= fini_hi and a >= got_hi:
            data_roots.add(a)

    # 5. Map --hle compile-time stubbed addresses (gen.py emits 1-line hle_*(c) stub, so don't traverse body)
    hle_addrs = set()
    for name, info, shndx, value, size in m_sdk.nso.syms:
        if shndx and name in hle_want:
            e = containing_entry(sdk_base + value)
            if e is not None:
                hle_addrs.add(e)

    # 6. SDK PLT stub -> target map (critical: sdk calls its own exports via .plt!)
    sdk_plt_target = {
        pc: sdk_exports[nm][1]
        for pc, nm in m_sdk.plt_names().items()
        if nm in sdk_exports
    }

    # 7. CFG-sound ADRP/ADR dataflow per function
    def scan_func_refs_cfg(fn_start, fn_end, labels):
        code_targets, obj_targets, slot_targets = set(), set(), set()
        bb_set = {fn_start} | {l for l in labels if fn_start <= l < fn_end}
        for pc in range(fn_start, fn_end, 4):
            ins = m_sdk.lift(pc)
            if ins.kind in ('b', 'bcond', 'br', 'ret', 'trap') and pc + 4 < fn_end:
                bb_set.add(pc + 4)
        bb_starts = sorted(bb_set)
        bb_idx = {a: i for i, a in enumerate(bb_starts)}
        nbb = len(bb_starts)
        succ = [[] for _ in range(nbb)]
        for i, s in enumerate(bb_starts):
            e = bb_starts[i + 1] if i + 1 < nbb else fn_end
            ins = m_sdk.lift(e - 4)
            if ins.kind == 'b':
                if ins.target in bb_idx:
                    succ[i].append(bb_idx[ins.target])
            elif ins.kind == 'bcond':
                if ins.target in bb_idx:
                    succ[i].append(bb_idx[ins.target])
                if i + 1 < nbb:
                    succ[i].append(i + 1)
            elif ins.kind not in ('br', 'ret', 'trap'):
                if i + 1 < nbb:
                    succ[i].append(i + 1)

        in_state = [defaultdict(set) for _ in range(nbb)]
        q_bb = deque(range(nbb))
        in_q = set(range(nbb))
        iters = 0
        max_iters = nbb * 8 + 32
        while q_bb and iters < max_iters:
            iters += 1
            bi = q_bb.popleft()
            in_q.discard(bi)
            adrp = {r: set(ps) for r, ps in in_state[bi].items()}
            s = bb_starts[bi]
            e = bb_starts[bi + 1] if bi + 1 < nbb else fn_end
            for pc in range(s, e, 4):
                w = m_sdk.word(pc)
                if (w & 0x9F000000) == 0x10000000:  # ADR
                    rd = w & 31
                    imm = ((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)
                    if imm & (1 << 20):
                        imm -= 1 << 21
                    t = pc + imm
                    if m_sdk.in_text(t):
                        ce = containing_entry(t)
                        if ce is not None:
                            code_targets.add(ce)
                    elif sdk_base <= t < sdk_base + m_sdk.nso.size:
                        obj_targets.add(t)
                    adrp.pop(rd, None)
                elif (w & 0x9F000000) == 0x90000000:  # ADRP
                    rd = w & 31
                    imm = ((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)
                    if imm & (1 << 20):
                        imm -= 1 << 21
                    adrp[rd] = {(pc & ~0xFFF) + (imm << 12)}
                elif (w & 0xFF800000) == 0x91000000:  # ADD imm 64-bit
                    rn, rd = (w >> 5) & 31, w & 31
                    if rn in adrp:
                        off = ((w >> 10) & 0xFFF) << (12 if (w >> 22) & 1 else 0)
                        for p in adrp[rn]:
                            t = p + off
                            if m_sdk.in_text(t):
                                ce = containing_entry(t)
                                if ce is not None:
                                    code_targets.add(ce)
                            elif sdk_base <= t < sdk_base + m_sdk.nso.size:
                                obj_targets.add(t)
                    adrp.pop(rd, None)
                elif (w & 0xFFC00000) == 0xF9400000:  # LDR X uimm
                    rn, rd = (w >> 5) & 31, w & 31
                    if rn in adrp:
                        off = ((w >> 10) & 0xFFF) * 8
                        for p in adrp[rn]:
                            slot_targets.add(p + off)
                    adrp.pop(rd, None)
                elif (w & 0xFFC00000) == 0x3DC00000:  # LDR Q uimm (16B -> 2 ptr slots)
                    rn = (w >> 5) & 31
                    if rn in adrp:
                        off = ((w >> 10) & 0xFFF) * 16
                        for p in adrp[rn]:
                            slot_targets.add(p + off)
                            slot_targets.add(p + off + 8)
                elif (w & 0xFFC00000) == 0xA9400000:  # LDP X
                    rn, rt, rt2 = (w >> 5) & 31, w & 31, (w >> 10) & 31
                    if rn in adrp:
                        imm7 = (w >> 15) & 0x7F
                        if imm7 & 0x40:
                            imm7 -= 0x80
                        for p in adrp[rn]:
                            slot_targets.add(p + imm7 * 8)
                            slot_targets.add(p + imm7 * 8 + 8)
                    adrp.pop(rt, None)
                    adrp.pop(rt2, None)
                elif (w & 0xFFC00000) in (0xB9400000, 0x39400000, 0x79400000, 0xF9000000,
                                          0xB9000000, 0x39000000, 0xFD400000, 0xBD400000):
                    rn, rd = (w >> 5) & 31, w & 31
                    if rn in adrp:
                        shift = (w >> 30) & 3
                        off = ((w >> 10) & 0xFFF) << shift
                        for p in adrp[rn]:
                            slot_targets.add(p + off)
                    if (w & 0xFFC00000) in (0xB9400000, 0x39400000, 0x79400000):
                        adrp.pop(rd, None)
                elif (w & 0xFFE0FFE0) == 0xAA0003E0:  # MOV Xd, Xm
                    rm, rd = (w >> 16) & 31, w & 31
                    if rm in adrp:
                        adrp[rd] = set(adrp[rm])
                    else:
                        adrp.pop(rd, None)
                elif (w & 0xFC000000) == 0x94000000 or (w & 0xFFFFFC1F) == 0xD63F0000:  # BL / BLR
                    for r in list(adrp.keys()):
                        if r <= 18:
                            del adrp[r]
                else:
                    if _writes_gpr_rd(w):
                        adrp.pop(w & 31, None)
                        if (w & 0x3A400000) == 0x28400000 and not ((w >> 26) & 1):
                            adrp.pop((w >> 10) & 31, None)
            for nxt in succ[bi]:
                changed = False
                for r, ps in adrp.items():
                    if not ps.issubset(in_state[nxt][r]):
                        in_state[nxt][r] |= ps
                        changed = True
                if changed and nxt not in in_q:
                    q_bb.append(nxt)
                    in_q.add(nxt)
        return code_targets, obj_targets, slot_targets

    # Run transitive code + data BFS to fixed point
    visited_code = set(code_roots)
    visited_obj = set(data_roots)
    visited_slots = set()
    visited_clusters = set()
    q_code = deque(code_roots)
    q_obj = deque(data_roots)

    def add_code(t):
        e = containing_entry(t)
        if e is not None and e not in visited_code:
            visited_code.add(e)
            q_code.append(e)

    def add_obj(d):
        if d not in visited_obj:
            visited_obj.add(d)
            q_obj.append(d)

    def process_slot(slot):
        if slot in visited_slots:
            return
        visited_slots.add(slot)
        target = reloc_at.get(slot)
        if target is None:
            return
        if m_sdk.in_text(target):
            add_code(target)
        elif sdk_base <= target < sdk_base + m_sdk.nso.size:
            add_obj(target)

    while q_code or q_obj:
        while q_code:
            a = q_code.popleft()
            if a in hle_addrs:
                continue
            if a in sdk_plt_target:
                add_code(sdk_plt_target[a])
            end, labels, _, ext = entries[a]
            for t in ext:
                add_code(t)
            ct, ot, st = scan_func_refs_cfg(a, end, labels)
            for t in ct:
                add_code(t)
            for d in ot:
                add_obj(d)
            for s in st:
                process_slot(s)
        while q_obj:
            d = q_obj.popleft()
            process_slot(d)
            if got_lo <= d < got_hi:
                continue  # Single GOT entry only; never expand neighboring GOT entries!
            sym = find_data_sym(d)
            if sym is not None:
                s0, s1, _ = sym
                lo_i = bisect.bisect_left(non_got_reloc_addrs, s0)
                while lo_i < len(non_got_reloc_addrs) and non_got_reloc_addrs[lo_i] < s1:
                    process_slot(non_got_reloc_addrs[lo_i])
                    lo_i += 1
            else:
                ci = find_cluster(d)
                if ci is not None and ci not in visited_clusters:
                    visited_clusters.add(ci)
                    for slot in clusters[ci][2]:
                        process_slot(slot)

    return sorted(visited_code), len(entries), len(code_roots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('game_dir', help='Directory containing main/sdk NSOs or exefs/')
    ap.add_argument('outdir')
    ap.add_argument('--rpl-split', type=int, default=9, help='Number of RPL parts for main (default: 9, ~19 MiB .text each)')
    ap.add_argument('--max-funcs-per-rpl', type=int, default=0, help='Max functions per RPL part')
    ap.add_argument('--sdk-reachable-only', action='store_true',
                    help='Lift only sdk functions reachable from main imports and sdk init')
    ap.add_argument('--hle', default=str(HERE / 'hle_symbols_wiiu.txt'))
    ap.add_argument('--limit-main', type=int, default=0)
    ap.add_argument('--limit-sdk', type=int, default=0)
    ap.add_argument('-j', type=int, default=max(1, min(4, os.cpu_count() or 2)))
    args = ap.parse_args()

    exefs = resolve_exefs(Path(args.game_dir).resolve())
    out = Path(args.outdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    main_base = rt_const('MAIN_BASE')
    sdk_base = rt_const('SDK_BASE')
    hle_base = rt_const('HLE_BASE')

    main_path = exefs / 'main'
    sdk_path = exefs / 'sdk'
    if not sdk_path.exists():
        sys.exit(f'{exefs}: missing sdk NSO')

    main_nso = Nso(str(main_path))
    sdk_nso = Nso(str(sdk_path))
    assert main_base + main_nso.size <= sdk_base, 'main overlaps SDK_BASE!'
    assert sdk_base + sdk_nso.size <= hle_base, 'sdk overlaps HLE_BASE!'
    print(f'main     {main_base:#x} size {main_nso.size:#x} text {main_nso.text[1]:#x}', file=sys.stderr)
    print(f'sdk      {sdk_base:#x} size {sdk_nso.size:#x} text {sdk_nso.text[1]:#x}', file=sys.stderr)
    print('subsdk0  SKIPPED (HLE -> Wii U h264.rpl)', file=sys.stderr)

    sdk_addrs_file = None
    if args.sdk_reachable_only:
        tr = time.time()
        reach, total_sdk, nroots = compute_sdk_reachable(main_path, sdk_path, sdk_base, Path(args.hle))
        sdk_addrs_file = out / 'sdk_reachable_addrs.txt'
        sdk_addrs_file.write_text('\n'.join(f'0x{a:x}' for a in reach) + '\n')
        print(f'sdk reachability: {len(reach)}/{total_sdk} functions reachable from {nroots} roots '
              f'({100.0 * len(reach) / max(1, total_sdk):.1f}%, {time.time() - tr:.1f}s)', file=sys.stderr)

    jobs = [
        ('main', main_path, main_base, out / 'main', args.rpl_split, args.max_funcs_per_rpl, None, None, args.limit_main),
        ('sdk', sdk_path, sdk_base, out / 'sdk', 1, 0, args.hle, sdk_addrs_file, args.limit_sdk),
    ]

    def run_gen(job):
        name, path, base, mod_out, split, max_f, hle, only_f, lim = job
        cmd = [sys.executable, str(HERE / 'gen.py'), name, str(path), hex(base), str(mod_out),
               '--rpl-split', str(split)]
        if max_f > 0:
            cmd += ['--max-funcs-per-rpl', str(max_f)]
        if hle:
            cmd += ['--hle', str(hle)]
        if only_f:
            cmd += ['--only-addrs', str(only_f)]
        if lim > 0:
            cmd += ['--limit', str(lim)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return name, r.returncode, r.stderr

    with ThreadPoolExecutor(max_workers=min(args.j, len(jobs))) as ex:
        for name, rc, log in ex.map(run_gen, jobs):
            print(log.rstrip(), file=sys.stderr)
            if rc:
                sys.exit(f'{name}: gen.py failed ({rc})')

    all_parts = []
    for name in ('main', 'sdk'):
        mf = json.loads((out / name / f'{name}_rpl_manifest.json').read_text())
        for p in mf['parts']:
            p['parent_module'] = name
            all_parts.append(p)

    # Emit gamelib_modules.c for static builds / host testing
    lines = [
        '// Generated by tools/recomp/gen_game.py',
        '#include "rt.h"',
        '',
    ]
    for p in all_parts:
        pn = p['part']
        lines.append(f'extern const GameLibModule {pn}_module;')
    lines.append('')
    lines.append('void gamelib_register_all_static(void) {')
    for p in all_parts:
        lines.append(f'    gamelib_register_part(&{p["part"]}_module);')
    lines.append('}')
    (out / 'gamelib_modules.c').write_text('\n'.join(lines) + '\n')
    (out / 'rpl_build_manifest.json').write_text(json.dumps({'parts': all_parts}, indent=2) + '\n')
    print(f'gen_game: generated {len(all_parts)} RPL part(s) in {time.time() - t0:.1f}s', file=sys.stderr)


if __name__ == '__main__':
    main()
