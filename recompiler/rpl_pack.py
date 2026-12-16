"""Pack a split-RPL lifted code part into a Wii U `.rpl` binary via devkitPPC + rplexportgen + rplimportgen + elf2rpl.

Clean Split-RPL Link Model:
  - Exports EXACTLY ONE symbol: `const GameLibModule *acnh_rpl_get_module(void)`
  - Imports ONLY from `acnh_rt.rpl` (via `rplimportgen` / `.fimport_acnh_rt` section)
  - Statically links tiny libgcc/newlib leaf helpers (`__ashldi3`, `_restgpr_*`, `memset`/`memcpy`/`setjmp`)
    with ZERO cross-RPL relocation dependencies between game parts!
  - Enforces `.text <= --max-text-mib` (default 24 MiB) and optionally cleans intermediate `.o`/`.elf` files.

Usage:
  rpl_pack.py --part <name> [--rpl-name <acnh_main_0>] --src-dir <dir> --out-dir <dir>
              [--rpl-out <path/to/acnh_main_0.rpl>]
              [--include <runtime/include>]
              [--rt-import-def <acnh_rt.def>]
              [--max-text-mib 24] [-j N] [--compile-only] [--clean-intermediates]
"""
import argparse
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_DKP_PATH = '/opt/devkitpro/tools/bin:/opt/devkitpro/devkitPPC/bin'
WUT_ROOT = Path(os.environ.get('DEVKITPRO', '/opt/devkitpro')) / 'wut'

PPC_CFLAGS = [
    '-DESPRESSO', '-D__WIIU__',
    '-mcpu=750', '-meabi', '-mhard-float', '-mpowerpc-gfxopt', '-Wa,-m750cl',
    '-Os', '-ffp-contract=off', '-fdata-sections',
    '-fno-exceptions', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables',
    '-fno-jump-tables', '-fno-if-conversion', '-fno-if-conversion2',
    '-Wall', '-Wextra', '-Wno-unused-label', '-Wno-unused-parameter',
]

PPC_T0_CFLAGS = [
    '-DESPRESSO', '-D__WIIU__',
    '-mcpu=750', '-meabi', '-mhard-float', '-mpowerpc-gfxopt', '-Wa,-m750cl',
    '-O2', '-ffp-contract=off', '-fdata-sections',
    '-fno-math-errno', '-fno-trapping-math', '-fomit-frame-pointer',
    '-fno-exceptions', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables',
    '-fno-jump-tables',
    '-Wall', '-Wextra', '-Wno-unused-label', '-Wno-unused-parameter',
]

PPC_HOT_PS_CFLAGS = [
    '-DESPRESSO', '-D__WIIU__',
    '-mcpu=750', '-meabi', '-mhard-float', '-mpowerpc-gfxopt', '-Wa,-m750cl',
    '-O3', '-ffp-contract=off', '-fdata-sections',
    '-fno-math-errno', '-fno-trapping-math', '-fomit-frame-pointer',
    '-fno-exceptions', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables',
    '-fno-jump-tables',
    '-Wall', '-Wextra', '-Wno-unused-label', '-Wno-unused-parameter',
]

PPC_HOT_CFLAGS = [
    '-DESPRESSO', '-D__WIIU__',
    '-mcpu=750', '-meabi', '-mhard-float', '-mpowerpc-gfxopt', '-Wa,-m750cl',
    '-Os', '-ffp-contract=off', '-fdata-sections',
    '-fno-math-errno', '-fno-trapping-math', '-fomit-frame-pointer',
    '-fno-exceptions', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables',
    '-fno-jump-tables',
    '-Wall', '-Wextra', '-Wno-unused-label', '-Wno-unused-parameter',
]


def tool_env():
    env = os.environ.copy()
    env['DEVKITPRO'] = env.get('DEVKITPRO', '/opt/devkitpro')
    env['DEVKITPPC'] = env.get('DEVKITPPC', '/opt/devkitpro/devkitPPC')
    if DEFAULT_DKP_PATH not in env.get('PATH', ''):
        env['PATH'] = DEFAULT_DKP_PATH + ':' + env.get('PATH', '')
    return env


def write_exports_def(path: Path, rpl_name: str):
    content = (
        f':NAME {rpl_name}\n'
        ':TEXT\n'
        'acnh_rpl_get_module\n'
    )
    path.write_text(content)


def write_rpl_start(path: Path):
    content = (
        '// Minimal Cafe OS RPL entry point\n'
        'int __rpl_start(int reason, void *handle) {\n'
        '    (void)reason; (void)handle;\n'
        '    return 0;\n'
        '}\n'
    )
    path.write_text(content)


def write_link_ld(path: Path, extra_fimport: str = 'acnh_rt'):
    wut_ld = (WUT_ROOT / 'share/wut.ld').read_text()
    ld = wut_ld.replace('ENTRY(__rpx_start)', 'ENTRY(__rpl_start)')
    # Keep never-taken *_zzz_slow_*.o / *_slow_*.o strictly LAST in .text, AFTER
    # libm/libc/libgcc leaves (sinf, cosf, sqrtf, memcpy, _restgpr_*) so active
    # hot_0 code + math leaves form one contiguous Espresso L2-resident prefix.
    text_glob = '      *(.text .stub .text.* .gnu.linkonce.t.*)\n'
    if text_glob in ld:
        ld = ld.replace(
            text_glob,
            '      *(EXCLUDE_FILE(*_zzz_slow_*.o *_slow_*.o) .text .stub .text.* .gnu.linkonce.t.*)\n'
            '      *_zzz_slow_*.o(.text .stub .text.* .gnu.linkonce.t.*)\n'
            '      *_slow_*.o(.text .stub .text.* .gnu.linkonce.t.*)\n',
            1,
        )
    if extra_fimport and f'.fimport_{extra_fimport}' not in ld:
        inject = (
            f'   .fimport_{extra_fimport} ALIGN(16) : {{\n'
            f'      KEEP ( *(.fimport_{extra_fimport}) )\n'
            f'      *(.fimport_{extra_fimport}.*)\n'
            f'   }} > loadmem\n'
        )
        ld = ld.replace('   .fimport_avm ALIGN(16)', inject + '   .fimport_avm ALIGN(16)', 1)
    path.write_text(ld)


def run_cmd(cmd, env, desc=''):
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(f'FAILED ({desc}): {" ".join(cmd)}\n{r.stdout}\n{r.stderr}\n')
        raise RuntimeError(f'command failed: {desc}')
    return r.stdout


def parse_size_text(size_out: str) -> int:
    total = 0
    for line in size_out.splitlines()[1:]:
        parts = line.split()
        if parts and parts[0].isdigit():
            total += int(parts[0])
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, help='Part prefix in src-dir (e.g. main_p0 or sdk)')
    ap.add_argument('--rpl-name', help='Cafe OS RPL internal name (default: --part, e.g. acnh_main_0)')
    ap.add_argument('--src-dir', required=True, help='Directory containing <part>_*.c and <part>_table.c')
    ap.add_argument('--out-dir', required=True, help='Work directory for intermediate .o / .elf files')
    ap.add_argument('--rpl-out', help='Final .rpl output path (default: <out-dir>/<rpl-name>.rpl)')
    ap.add_argument('--include', default=str(Path(__file__).resolve().parent.parent.parent / 'runtime/include'))
    ap.add_argument('--rt-import-def', default=str(Path(__file__).resolve().parent / 'acnh_rt.def'),
                    help='acnh_rt.def import definition file (pass "" to disable)')
    ap.add_argument('--rt-lib', help='Optional static runtime .a or .o to link against (overrides --rt-import-def)')
    ap.add_argument('--max-text-mib', type=float, default=24.0)
    ap.add_argument('--compile-only', action='store_true', help='Compile .o + generate exports/ld without final link')
    ap.add_argument('--clean-intermediates', action='store_true', help='Remove .o/.elf/.S/.ld after packing .rpl')
    ap.add_argument('--no-strip-none-relocs', action='store_true',
                    help='Skip post-elf2rpl R_PPC_NONE relocation stripping')
    ap.add_argument('-j', type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    env = tool_env()
    rpl_name = args.rpl_name or args.part
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rpl_path = Path(args.rpl_out).resolve() if args.rpl_out else (out_dir / f'{rpl_name}.rpl')
    rpl_path.parent.mkdir(parents=True, exist_ok=True)
    inc = Path(args.include).resolve()

    c_files = sorted(Path(p) for p in glob.glob(str(src_dir / f'{args.part}_*.c')))
    if not c_files:
        sys.exit(f'No {args.part}_*.c files found in {src_dir}')

    # Generate exports.def, exports.S, rpl_start.c, and link.ld
    def_path = out_dir / f'{rpl_name}.def'
    exp_s = out_dir / f'{rpl_name}_exports.S'
    exp_o = out_dir / f'{rpl_name}_exports.o'
    start_c = out_dir / f'{rpl_name}_rpl_start.c'
    start_o = out_dir / f'{rpl_name}_rpl_start.o'
    ld_path = out_dir / f'{rpl_name}_link.ld'

    write_exports_def(def_path, rpl_name)
    write_rpl_start(start_c)
    write_link_ld(ld_path, extra_fimport='acnh_rt')

    run_cmd(['rplexportgen', str(def_path), str(exp_s)], env, 'rplexportgen')
    run_cmd(['powerpc-eabi-gcc', '-mcpu=750', '-meabi', '-c', str(exp_s), '-o', str(exp_o)], env, 'assemble exports')
    run_cmd(['powerpc-eabi-gcc', *PPC_CFLAGS, '-c', str(start_c), '-o', str(start_o)], env, 'compile rpl_start')

    extra_objs = [exp_o, start_o]
    imp_s = imp_o = None
    if not args.rt_lib and args.rt_import_def:
        imp_s = out_dir / f'{rpl_name}_acnh_rt_imports.S'
        imp_o = out_dir / f'{rpl_name}_acnh_rt_imports.o'
        run_cmd(['rplimportgen', args.rt_import_def, str(imp_s)], env, 'rplimportgen')
        run_cmd(['powerpc-eabi-gcc', '-mcpu=750', '-meabi', '-c', str(imp_s), '-o', str(imp_o)], env, 'assemble imports')
        extra_objs.append(imp_o)

    def compile_one(cf: Path):
        of = out_dir / (cf.stem + '.o')
        if cf.stem.endswith('_ps'):
            flags = PPC_HOT_PS_CFLAGS
        elif cf.stem.endswith('_rtcache') or '_t0_' in cf.stem or '_t1_' in cf.stem or cf.stem.startswith('sdk_hot_'):
            flags = PPC_T0_CFLAGS
        elif '_hot_' in cf.stem or '_t2_' in cf.stem:
            flags = PPC_HOT_CFLAGS
        else:
            flags = PPC_CFLAGS
        extra = []
        if args.part == 'hot_0' or cf.stem.startswith('hot_0_'):
            extra = ['-DACNH_HOT0_LOCAL_HELPERS', f'-I{src_dir}']
        cmd = ['powerpc-eabi-gcc', *flags, *extra, f'-I{inc}', '-c', str(cf), '-o', str(of)]
        run_cmd(cmd, env, f'compile {cf.name}')
        return of

    # Strict L2 cache priority layout in .text:
    #   0: *_ps.o, *_rtcache.o, *_t0_*.o (-O3/-O2 top hottest helpers + ~450 funcs)
    #   1: *_hot_*.o (legacy hot chunks)
    #   2: *_t1_*.o (-O2 next hot funcs)
    #   3: *_t2_*.o (-Os remaining hot funcs)
    #   4: *_t2_cold_*.o
    #   5: regular cold .o
    #   6: *_table.o
    #   7: *_zzz_slow_*.o / *_slow_*.o (-Os never-taken FPCR!=0 fallbacks, strictly LAST -> 0 L2 footprint!)
    def _obj_sort_key(p: Path):
        s = p.stem
        if s.endswith('_ps') or s.endswith('_rtcache'):
            return (0, '0_' + p.name)
        if '_t0_' in s:
            return (0, '1_' + p.name)
        if '_hot_' in s:
            return (1, p.name)
        if '_t1_' in s:
            return (2, p.name)
        if '_t2_cold_' in s:
            return (4, p.name)
        if '_t2_' in s:
            return (3, p.name)
        if '_zzz_slow_' in s or '_slow_' in s:
            return (7, p.name)
        if s.endswith('_table'):
            return (6, p.name)
        return (5, p.name)

    c_files.sort(key=_obj_sort_key)

    with ThreadPoolExecutor(max_workers=max(1, args.j)) as ex:
        objs = list(ex.map(compile_one, c_files))

    size_out = run_cmd(['powerpc-eabi-size', *[str(o) for o in objs]], env, 'powerpc-eabi-size')
    text_bytes = parse_size_text(size_out)
    text_mib = text_bytes / (1024.0 * 1024.0)
    tier_bytes = {'ps': 0, 'rtcache': 0, 't0': 0, 'hot': 0, 't1': 0, 't2': 0, 't2_cold': 0, 'slow': 0, 'other': 0}
    for line in size_out.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 6 and parts[0].isdigit():
            tb = int(parts[0])
            fn = Path(parts[-1]).stem
            if fn.endswith('_ps'):
                tier_bytes['ps'] += tb
            elif fn.endswith('_rtcache'):
                tier_bytes['rtcache'] += tb
            elif '_t0_' in fn:
                tier_bytes['t0'] += tb
            elif '_hot_' in fn:
                tier_bytes['hot'] += tb
            elif '_t1_' in fn:
                tier_bytes['t1'] += tb
            elif '_t2_cold_' in fn:
                tier_bytes['t2_cold'] += tb
            elif '_t2_' in fn:
                tier_bytes['t2'] += tb
            elif '_zzz_slow_' in fn or '_slow_' in fn:
                tier_bytes['slow'] += tb
            else:
                tier_bytes['other'] += tb
    active_b = (tier_bytes['ps'] + tier_bytes['rtcache'] + tier_bytes['t0'] +
                tier_bytes['hot'] + tier_bytes['t1'] + tier_bytes['t2'] + tier_bytes['t2_cold'])
    if active_b > 0:
        print(f'{rpl_name}: compiled {len(objs)} objs, total .text = {text_bytes:,} B ({text_mib:.2f} MiB) | '
              f'active(ps+rtcache+t0+hot+t1+t2)={active_b:,} B ({active_b/1048576.0:.2f} MiB) '
              f'[ps={tier_bytes["ps"]/1024.0:.1f}K rtcache={tier_bytes["rtcache"]/1024.0:.1f}K '
              f't0={tier_bytes["t0"]/1024.0:.1f}K hot={tier_bytes["hot"]/1024.0:.1f}K t1={tier_bytes["t1"]/1024.0:.1f}K '
              f't2={tier_bytes["t2"]/1024.0:.1f}K t2_cold={tier_bytes["t2_cold"]/1024.0:.1f}K] | '
              f'zzz_slow={tier_bytes["slow"]/1024.0:.1f}K')
    else:
        print(f'{rpl_name}: compiled {len(objs)} objs, total .text = {text_bytes:,} bytes ({text_mib:.2f} MiB)')
    if text_mib > args.max_text_mib:
        sys.exit(f'{rpl_name}: .text {text_mib:.2f} MiB exceeds limit {args.max_text_mib:.2f} MiB! Increase --rpl-split.')

    if args.compile_only:
        return

    elf_path = out_dir / f'{rpl_name}.elf'
    link_cmd = [
        'powerpc-eabi-gcc', '-mcpu=750', '-meabi', '-mhard-float',
        '-nostartfiles', f'-Wl,-T,{ld_path}',
        '-Wl,--gc-sections', '-Wl,--emit-relocs', '-Wl,--no-eh-frame-hdr',
        '-Wl,-z,nocopyreloc', '-Wl,--entry=__rpl_start',
        '-Wl,--undefined=acnh_rpl_get_module',
        *[str(o) for o in extra_objs],
        *[str(o) for o in objs],
    ]
    if args.rt_lib:
        link_cmd.append(args.rt_lib)
    link_cmd += ['-lc', '-lm', '-lgcc', '-o', str(elf_path)]
    run_cmd(link_cmd, env, 'link elf')

    elf_size_out = run_cmd(['powerpc-eabi-size', str(elf_path)], env, 'elf size')
    elf_text = parse_size_text(elf_size_out)
    # Audit ELF for PPC32 lwarx/stwcx. with rA != 0 (Cemu/Espresso reservation hazard)
    # and hoisted self-branch infinite loops (`48 00 00 00: b .`)
    dis = run_cmd(['powerpc-eabi-objdump', '-d', str(elf_path)], env, 'objdump lwarx audit')
    bad_llsc = []
    bad_self_loops = []
    for line in dis.splitlines():
        if '\tlwarx ' in line or '\tstwcx. ' in line:
            ops = line.split('\t')[-1].strip().split(',')
            if len(ops) >= 2 and ops[1].strip() not in ('0', 'r0'):
                bad_llsc.append(line.strip())
        elif '\t48 00 00 00 \tb ' in line:
            bad_self_loops.append(line.strip())
    if bad_llsc:
        sys.exit(f'{rpl_name}: FAILED lwarx/stwcx. audit ({len(bad_llsc)} bad insns): {bad_llsc[:5]}')
    if bad_self_loops:
        sys.exit(f'{rpl_name}: FAILED spin-loop self-branch audit ({len(bad_self_loops)} `b .` insns): {bad_self_loops[:5]}')
    run_cmd(['elf2rpl', '-r', str(elf_path), str(rpl_path)], env, 'elf2rpl')
    strip_note = ''
    if not args.no_strip_none_relocs:
        recomp_dir = str(Path(__file__).resolve().parent)
        if recomp_dir not in sys.path:
            sys.path.insert(0, recomp_dir)
        from strip_rpl_none_relocs import strip_rpl_file
        readrpl_cand = Path(env['DEVKITPRO']) / 'tools/bin/readrpl'
        st = strip_rpl_file(
            rpl_path,
            rpl_path,
            verify=True,
            readrpl_bin=str(readrpl_cand) if readrpl_cand.is_file() else None,
        )
        strip_note = (
            f', stripped R_PPC_NONE={st.stripped_none_relocs:,}/{st.total_relocs_before:,} '
            f'(disk -{st.old_file_bytes - st.new_file_bytes:,} B, '
            f'tempSize 0x{st.old_temp_size:x}->0x{st.new_temp_size:x})'
        )
    print(f'{rpl_name}: packed {rpl_path} (rpl={rpl_path.stat().st_size:,} B, elf .text={elf_text:,} B / {elf_text/1048576.0:.2f} MiB, lwarx/stwcx rA!=0: 0, b.: 0{strip_note})')

    if args.clean_intermediates:
        for f in [*objs, *extra_objs, elf_path, def_path, exp_s, start_c, ld_path]:
            try:
                if f and f.exists():
                    f.unlink()
            except OSError:
                pass
        if imp_s and imp_s.exists():
            imp_s.unlink()


if __name__ == '__main__':
    main()
