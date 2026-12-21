"""Pack a split-RPL lifted code part into a Wii U `.rpl` binary via devkitPPC + rplexportgen + rplimportgen + elf2rpl.

Clean Split-RPL Link Model:
  - Exports EXACTLY ONE symbol: `const GameLibModule *<export_sym>(void)` (default: `acnh_rpl_get_module`)
  - Imports ONLY from `<rt_module>.rpl` (via `rplimportgen` / `.fimport_<rt_module>` section)
  - Statically links tiny libgcc/newlib leaf helpers (`__ashldi3`, `_restgpr_*`, `memset`/`memcpy`/`setjmp`)
    with ZERO cross-RPL relocation dependencies between game parts!
  - Enforces `.text <= --max-text-mib` (default 24 MiB) and optionally cleans intermediate `.o`/`.elf` files.
  - Automatically runs `strip_rpl_none_relocs.py` post-`elf2rpl` so zero dead `R_PPC_NONE` relocations ship!

Usage:
  rpl_pack.py --part <name> [--rpl-name <game_hot_0>] --src-dir <dir> --out-dir <dir>
              [--rpl-out <path/to/game_hot_0.rpl>]
              [--include <runtime/include>]
              [--rt-import-def <game_rt.def>]
              [--rt-module <game_rt>] [--export-sym <game_rpl_get_module>]
              [--max-text-mib 24] [-j N] [--compile-only] [--clean-intermediates]
"""
import argparse
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0


def _retry_win_io(fn, *args, retries=8, base_delay=0.05):
    for attempt in range(retries):
        try:
            return fn(*args)
        except OSError:
            if sys.platform != 'win32' or attempt + 1 >= retries:
                raise
            time.sleep(base_delay * (attempt + 1))


def _rsp_quote(p) -> str:
    s = p.as_posix() if isinstance(p, Path) else str(p).replace('\\', '/')
    s = s.replace('"', '\\"')
    return f'"{s}"'


def _write_rsp(path: Path, items) -> None:
    content = '\n'.join(_rsp_quote(x) for x in items) + '\n'
    path.write_text(content, encoding='utf-8', newline='\n')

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
    '-O2', '-fno-tree-pre', '-ffp-contract=off', '-fdata-sections',
    '-fno-math-errno', '-fno-trapping-math', '-fomit-frame-pointer',
    '-fno-exceptions', '-fno-asynchronous-unwind-tables', '-fno-unwind-tables',
    '-fno-jump-tables',
    '-Wall', '-Wextra', '-Wno-unused-label', '-Wno-unused-parameter', '-Wno-unused-but-set-variable',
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
    '-Wall', '-Wextra', '-Wno-unused-label', '-Wno-unused-parameter', '-Wno-unused-but-set-variable',
]


def tool_env(devkitpro=None):
    env = os.environ.copy()
    dkp = str(devkitpro) if devkitpro else env.get('DEVKITPRO', '/opt/devkitpro')
    dkp_path = Path(dkp)
    env['DEVKITPRO'] = dkp
    if devkitpro or 'DEVKITPPC' not in env:
        env['DEVKITPPC'] = str(dkp_path / 'devkitPPC')
    bin_dirs = [str(dkp_path / 'tools' / 'bin'), str(dkp_path / 'devkitPPC' / 'bin')]
    cur_path = env.get('PATH', '')
    cur_parts = cur_path.split(os.pathsep) if cur_path else []
    prepend = [d for d in bin_dirs if d not in cur_parts]
    if prepend:
        env['PATH'] = os.pathsep.join(prepend + ([cur_path] if cur_path else []))
    return env


def _dkp_bin(name: str, env: dict) -> str:
    dkp = Path(env.get('DEVKITPRO', '/opt/devkitpro'))
    exts = ('',) if (sys.platform != 'win32' or name.lower().endswith('.exe')) else ('.exe', '')
    for sub in (('devkitPPC', 'bin'), ('tools', 'bin')):
        d = dkp.joinpath(*sub)
        for ext in exts:
            cand = d / (name + ext)
            if cand.is_file() and (sys.platform == 'win32' or os.access(cand, os.X_OK)):
                return str(cand)
    found = shutil.which(name, path=env.get('PATH'))
    if found:
        return found
    if sys.platform == 'win32' and not name.lower().endswith('.exe'):
        found = shutil.which(name + '.exe', path=env.get('PATH'))
        if found:
            return found
    return name


def write_exports_def(path: Path, rpl_name: str, export_sym: str = 'acnh_rpl_get_module'):
    content = (
        f':NAME {rpl_name}\n'
        ':TEXT\n'
        f'{export_sym}\n'
    )
    path.write_text(content, encoding='utf-8', newline='\n')


def write_rpl_start(path: Path):
    content = (
        '// Minimal Cafe OS RPL entry point\n'
        'int __rpl_start(int reason, void *handle) {\n'
        '    (void)reason; (void)handle;\n'
        '    return 0;\n'
        '}\n'
    )
    path.write_text(content, encoding='utf-8', newline='\n')


def write_link_ld(path: Path, extra_fimport: str = 'acnh_rt', wut_root: Path = WUT_ROOT):
    wut_ld = (Path(wut_root) / 'share/wut.ld').read_text(encoding='utf-8')
    ld = wut_ld.replace('ENTRY(__rpx_start)', 'ENTRY(__rpl_start)')
    ld = ld.replace('KEEP (*(.eh_frame))', '*(.eh_frame)')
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
    path.write_text(ld, encoding='utf-8', newline='\n')


def run_cmd(cmd, env, desc=''):
    r = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        stdin=subprocess.DEVNULL,
        creationflags=_SUBPROCESS_FLAGS,
    )
    if r.returncode != 0:
        sys.stderr.write(f'FAILED ({desc}): {" ".join(cmd)}\n{r.stdout}\n{r.stderr}\n')
        raise RuntimeError(f'command failed: {desc}')
    return r.stdout


def parse_size_text(size_out: str) -> int:
    total = 0
    for line in size_out.splitlines()[1:]:
        parts = line.split(None, 5)
        if parts and parts[0].isdigit():
            total += int(parts[0])
    return total


def audit_elf_objdump(ppc_objdump: str, elf_path: Path, env: dict):
    """Stream powerpc-eabi-objdump -d line-by-line to audit lwarx/stwcx. and `b .` without buffering 300+ MiB."""
    bad_llsc = []
    bad_self_loops = []
    stderr_chunks = []

    proc = subprocess.Popen(
        [ppc_objdump, '-d', str(elf_path)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        errors='replace',
        creationflags=_SUBPROCESS_FLAGS,
    )
    assert proc.stdout is not None and proc.stderr is not None

    def _drain_stderr():
        try:
            for chunk in iter(lambda: proc.stderr.read(65536), ''):
                stderr_chunks.append(chunk)
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    err_thread = threading.Thread(target=_drain_stderr, daemon=True)
    err_thread.start()
    try:
        for line in proc.stdout:
            if '\tlwarx ' in line or '\tstwcx. ' in line:
                ops = line.split('\t')[-1].strip().split(',')
                if len(ops) >= 2 and ops[1].strip() not in ('0', 'r0'):
                    bad_llsc.append(line.strip())
            elif '\t48 00 00 00 \tb ' in line:
                bad_self_loops.append(line.strip())
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
    rc = proc.wait()
    err_thread.join()
    if rc != 0:
        err_text = ''.join(stderr_chunks)
        sys.stderr.write(f'FAILED (objdump lwarx audit): {ppc_objdump} -d {elf_path}\n{err_text}\n')
        raise RuntimeError('command failed: objdump lwarx audit')
    return bad_llsc, bad_self_loops


def main():
    here = Path(__file__).resolve().parent
    default_inc = here.parent / 'runtime/include'
    if not default_inc.is_dir():
        default_inc = here.parent.parent / 'runtime/include'
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', required=True, help='Part prefix in src-dir (e.g. main_p0 or sdk)')
    ap.add_argument('--rpl-name', help='Cafe OS RPL internal name (default: --part, e.g. game_hot_0)')
    ap.add_argument('--src-dir', required=True, help='Directory containing <part>_*.c and <part>_table.c')
    ap.add_argument('--out-dir', required=True, help='Work directory for intermediate .o / .elf files')
    ap.add_argument('--rpl-out', help='Final .rpl output path (default: <out-dir>/<rpl-name>.rpl)')
    ap.add_argument('--include', default=str(default_inc))
    ap.add_argument('--rt-import-def', default=str(here / 'acnh_rt.def'),
                    help='Runtime .def import definition file (pass "" to disable)')
    ap.add_argument('--rt-module', default='acnh_rt', help='Runtime RPL module name for .fimport (default: acnh_rt)')
    ap.add_argument('--export-sym', default='acnh_rpl_get_module', help='Exported getter symbol (default: acnh_rpl_get_module)')
    ap.add_argument('--rt-lib', help='Optional static runtime .a or .o to link against (overrides --rt-import-def)')
    ap.add_argument('--max-text-mib', type=float, default=24.0)
    ap.add_argument('--compile-only', action='store_true', help='Compile .o + generate exports/ld without final link')
    ap.add_argument('--clean-intermediates', action='store_true', help='Remove .o/.elf/.S/.ld after packing .rpl')
    ap.add_argument('--no-strip-none-relocs', action='store_true',
                    help='Skip post-elf2rpl R_PPC_NONE relocation stripping')
    ap.add_argument('--devkitpro', default=None,
                    help='Path to devkitPro installation (default: $DEVKITPRO or /opt/devkitpro)')
    ap.add_argument('--wut-root', default=None,
                    help='Path to wut directory (default: <devkitpro>/wut)')
    ap.add_argument('-j', type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    env = tool_env(args.devkitpro)
    wut_root = Path(args.wut_root).resolve() if args.wut_root else (Path(env['DEVKITPRO']) / 'wut')
    ppc_gcc = _dkp_bin('powerpc-eabi-gcc', env)
    ppc_size = _dkp_bin('powerpc-eabi-size', env)
    ppc_objdump = _dkp_bin('powerpc-eabi-objdump', env)
    rplexportgen = _dkp_bin('rplexportgen', env)
    rplimportgen = _dkp_bin('rplimportgen', env)
    elf2rpl = _dkp_bin('elf2rpl', env)
    rpl_name = args.rpl_name or args.part
    src_dir = Path(args.src_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rpl_path = Path(args.rpl_out).resolve() if args.rpl_out else (out_dir / f'{rpl_name}.rpl')
    rpl_path.parent.mkdir(parents=True, exist_ok=True)
    inc = Path(args.include).resolve()

    c_files = sorted(src_dir.glob(f'{args.part}_*.c'))
    if not c_files:
        sys.exit(f'No {args.part}_*.c files found in {src_dir}')

    # Generate exports.def, exports.S, rpl_start.c, and link.ld
    def_path = out_dir / f'{rpl_name}.def'
    exp_s = out_dir / f'{rpl_name}_exports.S'
    exp_o = out_dir / f'{rpl_name}_exports.o'
    start_c = out_dir / f'{rpl_name}_rpl_start.c'
    start_o = out_dir / f'{rpl_name}_rpl_start.o'
    ld_path = out_dir / f'{rpl_name}_link.ld'

    write_exports_def(def_path, rpl_name, export_sym=args.export_sym)
    write_rpl_start(start_c)
    write_link_ld(ld_path, extra_fimport=args.rt_module, wut_root=wut_root)

    run_cmd([rplexportgen, str(def_path), str(exp_s)], env, 'rplexportgen')
    run_cmd([ppc_gcc, '-mcpu=750', '-meabi', '-c', str(exp_s), '-o', str(exp_o)], env, 'assemble exports')
    run_cmd([ppc_gcc, *PPC_CFLAGS, '-c', str(start_c), '-o', str(start_o)], env, 'compile rpl_start')

    extra_objs = [exp_o, start_o]
    imp_s = imp_o = None
    if not args.rt_lib and args.rt_import_def:
        imp_s = out_dir / f'{rpl_name}_{args.rt_module}_imports.S'
        imp_o = out_dir / f'{rpl_name}_{args.rt_module}_imports.o'
        run_cmd([rplimportgen, args.rt_import_def, str(imp_s)], env, 'rplimportgen')
        run_cmd([ppc_gcc, '-mcpu=750', '-meabi', '-c', str(imp_s), '-o', str(imp_o)], env, 'assemble imports')
        extra_objs.append(imp_o)

    has_local_helpers = (
        (src_dir / f'{args.part}_rtcache.h').is_file()
        or (src_dir / f'{args.part}_ps.c').is_file()
        or (src_dir / 'hot_helpers.h').is_file()
    )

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
        is_local_helper_shard = (
            args.part.startswith(('hot_', 'sdk_', 'main_'))
            or cf.stem.startswith(('hot_', 'sdk_', 'main_'))
        )
        if has_local_helpers and is_local_helper_shard:
            extra = ['-DRECOMP_HOT0_LOCAL_HELPERS', '-DACNH_HOT0_LOCAL_HELPERS', f'-I{src_dir}']
        cmd = [ppc_gcc, *flags, *extra, f'-I{inc}', '-c', str(cf), '-o', str(of)]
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

    size_rsp = out_dir / f'{rpl_name}_size.rsp'
    _write_rsp(size_rsp, objs)
    size_out = run_cmd([ppc_size, f'@{size_rsp}'], env, 'powerpc-eabi-size')
    text_bytes = parse_size_text(size_out)
    text_mib = text_bytes / (1024.0 * 1024.0)
    tier_bytes = {'ps': 0, 'rtcache': 0, 't0': 0, 'hot': 0, 't1': 0, 't2': 0, 't2_cold': 0, 'slow': 0, 'other': 0}
    for line in size_out.splitlines()[1:]:
        parts = line.split(None, 5)
        if len(parts) >= 6 and parts[0].isdigit():
            tb = int(parts[0])
            fn = Path(parts[5].strip()).stem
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
    link_rsp = out_dir / f'{rpl_name}_link.rsp'
    _write_rsp(link_rsp, [*extra_objs, *objs])
    link_cmd = [
        ppc_gcc, '-mcpu=750', '-meabi', '-mhard-float',
        '-fno-use-linker-plugin',
        '-nostartfiles', '-T', ld_path.as_posix(),
        '-Wl,--gc-sections', '-Wl,--emit-relocs', '-Wl,--no-eh-frame-hdr',
        '-Wl,-z,nocopyreloc', '-Wl,--entry=__rpl_start',
        f'-Wl,--undefined={args.export_sym}',
        f'@{link_rsp}',
    ]
    if args.rt_lib:
        link_cmd.append(args.rt_lib)
    link_cmd += ['-lc', '-lm', '-lgcc', '-o', str(elf_path)]
    run_cmd(link_cmd, env, 'link elf')

    elf_size_out = run_cmd([ppc_size, str(elf_path)], env, 'elf size')
    elf_text = parse_size_text(elf_size_out)
    # Audit ELF for PPC32 lwarx/stwcx. with rA != 0 (Cemu/Espresso reservation hazard)
    # and hoisted self-branch infinite loops (`48 00 00 00: b .`)
    bad_llsc, bad_self_loops = audit_elf_objdump(ppc_objdump, elf_path, env)
    if bad_llsc:
        sys.exit(f'{rpl_name}: FAILED lwarx/stwcx. audit ({len(bad_llsc)} bad insns): {bad_llsc[:5]}')
    if bad_self_loops:
        sys.exit(f'{rpl_name}: FAILED spin-loop self-branch audit ({len(bad_self_loops)} `b .` insns): {bad_self_loops[:5]}')
    rpl_tmp = rpl_path.with_name(rpl_path.name + '.tmp')
    try:
        run_cmd([elf2rpl, '-r', str(elf_path), str(rpl_tmp)], env, 'elf2rpl')
        _retry_win_io(os.replace, rpl_tmp, rpl_path)
    except Exception:
        try:
            if rpl_tmp.exists():
                _retry_win_io(rpl_tmp.unlink)
        except OSError:
            pass
        raise
    strip_note = ''
    if not args.no_strip_none_relocs:
        recomp_dir = str(Path(__file__).resolve().parent)
        if recomp_dir not in sys.path:
            sys.path.insert(0, recomp_dir)
        from strip_rpl_none_relocs import strip_rpl_file
        readrpl_cand = _dkp_bin('readrpl', env)
        st = strip_rpl_file(
            rpl_path,
            rpl_path,
            verify=True,
            readrpl_bin=readrpl_cand if Path(readrpl_cand).is_file() else None,
            devkitpro=env['DEVKITPRO'],
        )
        strip_note = (
            f', stripped R_PPC_NONE={st.stripped_none_relocs:,}/{st.total_relocs_before:,} '
            f'(disk -{st.old_file_bytes - st.new_file_bytes:,} B, '
            f'tempSize 0x{st.old_temp_size:x}->0x{st.new_temp_size:x})'
        )
    print(f'{rpl_name}: packed {rpl_path} (rpl={rpl_path.stat().st_size:,} B, elf .text={elf_text:,} B / {elf_text/1048576.0:.2f} MiB, lwarx/stwcx rA!=0: 0, b.: 0{strip_note})')

    if args.clean_intermediates:
        for f in [*objs, *extra_objs, elf_path, def_path, exp_s, start_c, ld_path, size_rsp, link_rsp, imp_s]:
            try:
                if f and f.exists():
                    _retry_win_io(f.unlink)
            except OSError:
                pass


if __name__ == '__main__':
    main()
