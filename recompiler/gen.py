"""Generate portable C (PPC32-BE / Wii U Espresso & hosts) for an NSO module, with split-RPL support.

Usage:
  gen.py <name> <nso> <base> <outdir>
         [--hle hle_symbols_wiiu.txt]
         [--rpl-split N] [--max-funcs-per-rpl M]
         [--only-addrs FILE]
         [--chunk N] [--chunk-bytes N] [--big-fn N] [--limit N]
"""
import argparse
import array
import bisect
import gc
import io
import json
import math
import os
import re
import struct
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import unicorn as uc
from unicorn import arm64_const as A

from analyze import eh_frame_functions, eh_frame_ranges
from lifter import COND_NAMES, Insn, Lifter, Unsupported, bits, decode_bit_masks, extend_expr, hx, ones, sext, shift_expr
from nso import Nso, R_AARCH64_RELATIVE
from simd_c import vfp_expand_imm

SCRATCH_MEM = 0x7300000000
JT_WINDOW = 96

# Optional game-specific VA profile tables (loaded via --profile <json>; ALL EMPTY by default!).
# Zero hardcoded game VAs exist here so any Switch title can use this lifter cleanly.
HOOKS = set()
GAME_HOT_HLE_ADDRS = set()
EXCLUDE_FROM_HOT_EMIT = set()
RESCUED_HOT_T0_T1_ADDRS = set()
COLD_O2_PROMOTE = set()
NO_DIRECT_CALL = set()
INLINE_BYPASS_VAS = {}       # {module_name: {va: (kind, sym)}}
NO_INLINE_LD64_VAS = set()   # VAs where ADRP+LDR64 must stay out-of-line g_ld64_r
NO_RTCACHE_VAS = set()       # VAs excluded from hot_0 inline-cache / rtcache
SDK_FONTLL_RANGE = None      # optional (lo, hi) tuple for SDK internal PLT bypass
HLE_VA_RANGE = (0, 0)        # dynamically loaded from rt.h (HLE_BASE, HLE_BASE + HLE_SIZE)
GUEST_LO_VA = 0              # dynamically loaded from rt.h (GUEST_LO; asserts 0 lifted loads < GUEST_LO)
EXPORT_SYM_NAME = 'acnh_rpl_get_module'
RT_MODULE_NAME = 'acnh_rt'


_RE_CONST_MEM_LOAD = re.compile(
    r'\b(?:H?(?:LD|ST)(?:8|16|32|64)\s*\(\s*(?:\(uint32_t\)\s*)?(0x[0-9a-fA-F]+)u?l*\s*[,)]'
    r'|g_ld64_r\s*\([^,]+,\s*\d+\s*,\s*(0x[0-9a-fA-F]+)u?l*\s*\)'
    r'|(?:turbo_v_ld_m|hot_v_ld|v_ld)\s*\([^)]*,\s*(0x[0-9a-fA-F]+)u?l*\s*\))'
)


def _assert_no_low_const_loads(fn_va, lines):
    """MEM-A2 invariant: fail build if any lifted constant-address load/store targets VA < GUEST_LO."""
    if GUEST_LO_VA <= 0:
        return
    for ln in lines:
        for m in _RE_CONST_MEM_LOAD.finditer(ln):
            hx_s = m.group(1) or m.group(2) or m.group(3)
            addr = int(hx_s, 16)
            if addr < GUEST_LO_VA:
                raise RuntimeError(
                    f'MEM-A2 violation: lifted constant memory access at 0x{addr:08x} < GUEST_LO '
                    f'(0x{GUEST_LO_VA:08x}) in {fname(fn_va)}: {ln.strip()}'
                )


def _parse_va_set(vals):
    out = set()
    for v in vals or ():
        out.add(int(v, 0) if isinstance(v, str) else int(v))
    return out


def load_profile(profile_path):
    """Load optional per-game VA profile JSON into module-level tables (defaults are ALL empty)."""
    global HOOKS, GAME_HOT_HLE_ADDRS, EXCLUDE_FROM_HOT_EMIT, RESCUED_HOT_T0_T1_ADDRS
    global COLD_O2_PROMOTE, NO_DIRECT_CALL, INLINE_BYPASS_VAS, NO_INLINE_LD64_VAS
    global NO_RTCACHE_VAS, SDK_FONTLL_RANGE
    if not profile_path:
        return
    data = json.loads(Path(profile_path).read_text(encoding='utf-8'))
    HOOKS = _parse_va_set(data.get('hooks'))
    GAME_HOT_HLE_ADDRS = _parse_va_set(data.get('game_hot_hle_addrs'))
    EXCLUDE_FROM_HOT_EMIT = GAME_HOT_HLE_ADDRS | _parse_va_set(data.get('exclude_from_hot_emit'))
    RESCUED_HOT_T0_T1_ADDRS = _parse_va_set(data.get('rescued_hot_t0_t1_addrs'))
    COLD_O2_PROMOTE = _parse_va_set(data.get('cold_o2_promote'))
    NO_DIRECT_CALL = GAME_HOT_HLE_ADDRS | _parse_va_set(data.get('no_direct_call'))
    NO_INLINE_LD64_VAS = _parse_va_set(data.get('no_inline_ld64_vas'))
    NO_RTCACHE_VAS = _parse_va_set(data.get('no_rtcache_vas'))
    fr = data.get('sdk_fontll_range')
    if fr and len(fr) == 2:
        SDK_FONTLL_RANGE = (int(fr[0], 0) if isinstance(fr[0], str) else int(fr[0]),
                            int(fr[1], 0) if isinstance(fr[1], str) else int(fr[1]))
    else:
        SDK_FONTLL_RANGE = None
    ib = {}
    for mod_name, entries_map in (data.get('inline_bypass_vas') or {}).items():
        mod_out = {}
        for k, v in entries_map.items():
            va = int(k, 0) if isinstance(k, str) else int(k)
            mod_out[va] = (v[0], v[1])
        ib[mod_name] = mod_out
    INLINE_BYPASS_VAS = ib

# Direct PLT bypass tables for hot functions (100% errno/getreent-free in hot_0.rpl!)
DIRECT_LIBC_HLE = {
    'memcpy', 'memmove', 'memset', 'memcmp', 'bcmp', 'strlen', 'strcmp', 'strncmp', 'memchr',
}
DIRECT_MATH_F1 = {
    'sinf': 'hot0_fast_sinf', 'cosf': 'hot0_fast_cosf', 'tanf': 'hot0_fast_tanf', 'atanf': 'atanf',
    'acosf': 'hot0_fast_acosf', 'expf': 'turbo_expf',
    'sqrtf': 'turbo_sqrtf', 'floorf': 'floorf', 'ceilf': 'ceilf',
}
DIRECT_MATH_F2 = {'atan2f': 'atan2f', 'powf': 'powf'}
DIRECT_MATH_D1 = {
    'sin': 'sin', 'cos': 'cos', 'tan': 'tan', 'atan': 'atan',
    'floor': 'floor', 'ceil': 'ceil',
}
DIRECT_MATH_D2 = {'atan2': 'atan2'}
SYS_TICK_SYMS = {'_ZN2nn2os13GetSystemTickEv', 'nnosGetSystemTick'}
CORE_NUM_SYMS = {
    '_ZN2nn2os20GetCurrentCoreNumberEv',
    'nnosGetCurrentCoreNumber',
    '_ZNK2nn2os6detail26ThreadManagerImplByHorizon20GetCurrentCoreNumberEv',
}
NN_OS_ARG0_SYMS = frozenset({
    '_ZN2nn2os9LockMutexEPNS0_9MutexTypeE',
    '_ZN2nn2os11UnlockMutexEPNS0_9MutexTypeE',
    '_ZN2nn2os12TryLockMutexEPNS0_9MutexTypeE',
    '_ZN2nn2os13FinalizeMutexEPNS0_9MutexTypeE',
    '_ZN2nn2os28IsMutexLockedByCurrentThreadEPKNS0_9MutexTypeE',
    '_ZN2nn2os15AcquireReadLockEPNS0_20ReaderWriterLockTypeE',
    '_ZN2nn2os15ReleaseReadLockEPNS0_20ReaderWriterLockTypeE',
    '_ZN2nn2os18TryAcquireReadLockEPNS0_20ReaderWriterLockTypeE',
    '_ZN2nn2os16AcquireWriteLockEPNS0_20ReaderWriterLockTypeE',
    '_ZN2nn2os16ReleaseWriteLockEPNS0_20ReaderWriterLockTypeE',
    '_ZN2nn2os19TryAcquireWriteLockEPNS0_20ReaderWriterLockTypeE',
    '_ZN2nn2os30IsWriteLockHeldByCurrentThreadEPKNS0_20ReaderWriterLockTypeE',
    '_ZN2nn2os16SignalLightEventEPNS0_14LightEventTypeE',
    '_ZN2nn2os14WaitLightEventEPNS0_14LightEventTypeE',
    '_ZN2nn2os15ClearLightEventEPNS0_14LightEventTypeE',
    '_ZN2nn2os18FinalizeLightEventEPNS0_14LightEventTypeE',
    '_ZN2nn2os17ConvertToTimeSpanENS0_4TickE',
    '_ZN2nn2os11SleepThreadENS_8TimeSpanE',
    '__cxa_guard_release',
    'nnosLockMutex', 'nnosUnlockMutex', 'nnosTryLockMutex',
    'nnosAcquireReadLock', 'nnosReleaseReadLock', 'nnosTryAcquireReadLock',
    'nnosAcquireWriteLock', 'nnosReleaseWriteLock', 'nnosTryAcquireWriteLock',
    'nnosSignalLightEvent', 'nnosWaitLightEvent', 'nnosClearLightEvent',
    'nnosSleepThread',
})
NN_OS_NOARG_SYMS = frozenset({
    '_ZN2nn2os16GetCurrentThreadEv',
    '_ZN2nn2os11YieldThreadEv',
    'nnosGetCurrentThread',
    'nnosYieldThread',
})
COLD_BYPASS_HDR = (
    'void hle_memcpy(Cpu *c);\n'
    'void hle_memmove(Cpu *c);\n'
    'void hle_memset(Cpu *c);\n'
    'void hle_memcmp(Cpu *c);\n'
    'void hle_bcmp(Cpu *c);\n'
    'void hle_strlen(Cpu *c);\n'
    'void hle_strcmp(Cpu *c);\n'
    'void hle_strncmp(Cpu *c);\n'
    'void hle_memchr(Cpu *c);\n'
    'void rt_fast_sqrtf(Cpu *c);\n'
    'void rt_fast_sinf(Cpu *c);\n'
    'void rt_fast_cosf(Cpu *c);\n'
    'void rt_fast_acosf(Cpu *c);\n'
    'void rt_sead_cs_lock(Cpu *c);\n'
    'void rt_sead_cs_unlock(Cpu *c);\n'
    'static inline void cold_isync(void) {\n'
    '#ifdef __WIIU__\n'
    '    __asm__ volatile("isync" ::: "memory");\n'
    '#else\n'
    '    __atomic_thread_fence(__ATOMIC_ACQUIRE);\n'
    '#endif\n'
    '}\n'
)
HOT_STEP_HDR = (
    'extern void rt_bc_vm_exec(Cpu *c, uint64_t pc);\n'
    '#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)\n'
    'void hot0_v_fsqrt_s(Cpu *c, int Q, int d, int n);\n'
    '#define hot_v_fsqrt_s(c, Q, d, n) hot0_v_fsqrt_s((c), (Q), (d), (n))\n'
    '#else\n'
    'static inline void hot_v_fsqrt_s(Cpu *c, int Q, int d, int n) {\n'
    '    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {\n'
    '        float r0 = turbo_sqrtf(v_getf32(&c->v[n], 0));\n'
    '        float r1 = turbo_sqrtf(v_getf32(&c->v[n], 1));\n'
    '        if (Q) {\n'
    '            float r2 = turbo_sqrtf(v_getf32(&c->v[n], 2));\n'
    '            float r3 = turbo_sqrtf(v_getf32(&c->v[n], 3));\n'
    '            if (__builtin_expect(r0 == r0 && r1 == r1 && r2 == r2 && r3 == r3, 1)) {\n'
    '                v_putf32(&c->v[d], 0, r0); v_putf32(&c->v[d], 1, r1);\n'
    '                v_putf32(&c->v[d], 2, r2); v_putf32(&c->v[d], 3, r3);\n'
    '                return;\n'
    '            }\n'
    '        } else {\n'
    '            if (__builtin_expect(r0 == r0 && r1 == r1, 1)) {\n'
    '                v_putf32(&c->v[d], 0, r0); v_putf32(&c->v[d], 1, r1);\n'
    '                ((acnh_u32u *)c->v[d].b)[2] = 0u; ((acnh_u32u *)c->v[d].b)[3] = 0u;\n'
    '                return;\n'
    '            }\n'
    '        }\n'
    '    }\n'
    '    v_fop_s(c, FOP_SQRT, Q, d, n, n);\n'
    '}\n'
    '#endif\n'
    'typedef uint64_t __attribute__((aligned(1), may_alias)) _recomp_hot_u64u;\n'
    'static inline __attribute__((always_inline)) uint8_t *hot_st64_step(uint8_t *p, uint64_t v) {\n'
    '#if defined(__PPC__) && !defined(__PPC64__) && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)\n'
    '    uint32_t lo = (uint32_t)v, hi = (uint32_t)(v >> 32), off4 = 4u;\n'
    '    __asm__ (\n'
    '        "stwbrx %2, 0, %0\\n\\t"\n'
    '        "stwbrx %3, %0, %4\\n\\t"\n'
    '        "addi   %0, %0, 8"\n'
    '        : "+b"(p), "=m"(*(_recomp_hot_u64u *)p)\n'
    '        : "r"(lo), "r"(hi), "r"(off4)\n'
    '    );\n'
    '    return p;\n'
    '#else\n'
    '    le_st64(p, v);\n'
    '    return p + 8;\n'
    '#endif\n'
    '}\n'
    'static inline __attribute__((always_inline)) const uint8_t *hot_ld64_step(const uint8_t *p, uint64_t *out) {\n'
    '#if defined(__PPC__) && !defined(__PPC64__) && defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)\n'
    '    uint32_t lo, hi, off4 = 4u;\n'
    '    __asm__ (\n'
    '        "lwbrx  %1, 0, %0\\n\\t"\n'
    '        "lwbrx  %2, %0, %3\\n\\t"\n'
    '        "addi   %0, %0, 8"\n'
    '        : "+b"(p), "=&r"(lo), "=r"(hi)\n'
    '        : "r"(off4), "m"(*(const _recomp_hot_u64u *)p)\n'
    '    );\n'
    '    *out = ((uint64_t)hi << 32) | (uint64_t)lo;\n'
    '    return p;\n'
    '#else\n'
    '    *out = le_ld64(p);\n'
    '    return p + 8;\n'
    '#endif\n'
    '}\n'
    'static inline __attribute__((always_inline)) void hot_fp_op_s_fast(Cpu *c, int op, int d, int n, int m) {\n'
    '    float a = v_getf32(&c->v[n], 0);\n'
    '    float b = v_getf32(&c->v[m], 0);\n'
    '    float r = (op == FOP_ADD) ? (a + b) : (op == FOP_SUB) ? (a - b) : (op == FOP_MUL) ? (a * b) : (a / b);\n'
    '    if (__builtin_expect(r == r, 1)) { hot_v_setf32(c, d, r); return; }\n'
    '    fp_op_s(c, op, d, n, m);\n'
    '}\n'
    'static inline __attribute__((always_inline)) void hot_fp_op_d_fast(Cpu *c, int op, int d, int n, int m) {\n'
    '    double a = v_getf64(&c->v[n], 0);\n'
    '    double b = v_getf64(&c->v[m], 0);\n'
    '    double r = (op == FOP_ADD) ? (a + b) : (op == FOP_SUB) ? (a - b) : (op == FOP_MUL) ? (a * b) : (a / b);\n'
    '    if (__builtin_expect(r == r, 1)) { hot_v_setf64(c, d, r); return; }\n'
    '    fp_op_d(c, op, d, n, m);\n'
    '}\n'
    'static inline __attribute__((always_inline)) void hot_fp_cmp_s_fast(Cpu *c, int n, int m, int zero) {\n'
    '    float a = v_getf32(&c->v[n], 0);\n'
    '    float b = zero ? 0.0f : v_getf32(&c->v[m], 0);\n'
    '    c->nzcv = (a == b) ? 0x60000000ull : (a < b) ? 0x80000000ull : (a > b) ? 0x20000000ull : 0x30000000ull;\n'
    '}\n'
    'static inline __attribute__((always_inline)) void hot_fp_cmp_d_fast(Cpu *c, int n, int m, int zero) {\n'
    '    double a = v_getf64(&c->v[n], 0);\n'
    '    double b = zero ? 0.0 : v_getf64(&c->v[m], 0);\n'
    '    c->nzcv = (a == b) ? 0x60000000ull : (a < b) ? 0x80000000ull : (a > b) ? 0x20000000ull : 0x30000000ull;\n'
    '}\n'
    'static inline __attribute__((always_inline)) void hot_fp_fma_s_fast(Cpu *c, int na, int nn, int d, int n, int m, int a) {\n'
    '    float x = v_getf32(&c->v[n], 0);\n'
    '    float y = v_getf32(&c->v[m], 0);\n'
    '    float z = v_getf32(&c->v[a], 0);\n'
    '    if (nn) x = -x;\n'
    '    if (na) z = -z;\n'
    '    float r = __builtin_fmaf(x, y, z);\n'
    '    if (__builtin_expect(r == r, 1)) { hot_v_setf32(c, d, r); return; }\n'
    '    fp_fma_s(c, na, nn, d, n, m, a);\n'
    '}\n'
)
PATCHES = {}

_RE_CAST32_PREFIX = re.compile(r'\((?:uint32_t|int32_t|uint16_t|int16_t|uint8_t|int8_t)\)\s*$')
_RE_CAST32_ADD_LHS = re.compile(r'\(uint32_t\)\(\s*$')
_RE_TBZ_SHIFT = re.compile(r'^\s*>>\s*(\d+)\s*\)\s*&\s*1\b')
_RE_AND_MASK32 = re.compile(r'^\s*&\s*0x([0-9a-f]+)ull\b')
_RE_LIT64_CONST = re.compile(r'^(?:\(uint64_t\)\()?\s*0x([0-9a-f]+)ull\s*\)?$')
_RE_AND64_U32_RHS = re.compile(r'^\(uint64_t\)\([^;]+&\s*0x([0-9a-f]+)ull\)$')
_RE_SP_PAIR_WB = re.compile(
    r'uint64_t b_ = c->sp; uint64_t nb_ = b_ \+ 0x([0-9a-f]+)ull; uint32_t ea_ = \(uint32_t\)\((b_|nb_)\);'
)
_RE_SP_SINGLE_PRE = re.compile(
    r'uint64_t b_ = c->sp; uint64_t ea_ = b_ \+ 0x([0-9a-f]+)ull;'
)
_RE_SP_SINGLE_POST = re.compile(
    r'uint64_t b_ = c->sp; uint64_t ea_ = b_;'
)
_RE_SP_POST_WB = re.compile(r'c->sp = b_ \+ 0x([0-9a-f]+)ull;')
_RE_SP_ADD_SELF = re.compile(r'^c->sp = \(uint64_t\)\(c->sp ([+-]) 0x([0-9a-f]+)ull\);$')
_RE_SP_ADD_EXPR = re.compile(r'\(uint64_t\)\(c->sp ([+-]) 0x([0-9a-f]+)ull\)')
_RE_LD64_SIMPLE = re.compile(r'^c->x\[(\d+)\] = \(uint64_t\)\(HLD64\((.+)\)\);$')
_RE_ADD64_IMM = re.compile(r'^c->x\[(\d+)\] = \(uint64_t\)\((c->x\[(\d+)\]|c->sp) \+ 0x([0-9a-f]+)ull\);$')
_RE_SUB64_IMM = re.compile(r'^c->x\[(\d+)\] = \(uint64_t\)\((c->x\[(\d+)\]|c->sp) - 0x([0-9a-f]+)ull\);$')
_RE_ADD64_REG = re.compile(r'^c->x\[(\d+)\] = \(uint64_t\)\(c->x\[(\d+)\] \+ c->x\[(\d+)\]\);$')
_RE_MOV64_REG = re.compile(r'^c->x\[(\d+)\] = \(uint64_t\)\(c->x\[(\d+)\]\);$')
_RE_LIT64_ASG = re.compile(r'^c->x\[(\d+)\] = \(uint64_t\)\(0x([0-9a-f]+)ull\);$')
_RE_TURBO_LDA = re.compile(r'^c->x\[(\d+)\] = \(uint64_t\)\(turbo_lda(8|32)_m\(mem, (c->x\[(\d+)\]|c->sp)\)\);$')
_RE_CBZ64 = re.compile(r'^c->x\[(\d+)\]\s*(==|!=)\s*0$')
_RE_GPR_PAIR_WB = re.compile(
    r'uint64_t b_ = (c->x\[(\d+)\]|c->sp); uint64_t nb_ = b_ \+ 0x([0-9a-f]+)ull; uint32_t ea_ = \(uint32_t\)\((b_|nb_)\);'
)
_RE_GPR_SINGLE_PRE = re.compile(
    r'uint64_t b_ = (c->x\[(\d+)\]|c->sp); uint64_t ea_ = b_ \+ 0x([0-9a-f]+)ull;'
)
_RE_GPR_SINGLE_POST = re.compile(
    r'uint64_t b_ = (c->x\[(\d+)\]|c->sp); uint64_t ea_ = b_;'
)
_RE_GPR_POST_WB = re.compile(r'(c->x\[(\d+)\]|c->sp) = b_ \+ 0x([0-9a-f]+)ull;')
_RE_CAST32_X = re.compile(r'\(uint32_t\)c->x\[(\d+)\]')
_RE_CAST32_SP = re.compile(r'\(uint32_t\)c->sp\b')


def sext26(w):
    v = w & 0x03FFFFFF
    return v - 0x04000000 if v & 0x02000000 else v


def setjmp_call(a):
    """Host setjmp (portable newlib/POSIX setjmp, NOT _setjmp) inside the lifted function frame."""
    return (f'c->x[30] = {hx(a + 4)}; {{ uint64_t jb_ = c->x[0]; if (!setjmp(*(jmp_buf *)rt_setjmp_slot(c, jb_))) '
            f'{{ rt_setjmp_save(c, jb_); c->x[0] = 0; }} }}  /* setjmp */')


def fname(a):
    return f'f_{a:x}'


def sanitize(sym):
    return 'hle_' + re.sub(r'[^A-Za-z0-9_]', '_', sym)


def rt_const(name, rt_h_path=None):
    if rt_h_path:
        rt_h = Path(rt_h_path)
    elif os.environ.get('RECOMP_RT_H'):
        rt_h = Path(os.environ['RECOMP_RT_H'])
    elif os.environ.get('TOTK_RT_H'):
        rt_h = Path(os.environ['TOTK_RT_H'])
    elif os.environ.get('ACNH_RT_H'):
        rt_h = Path(os.environ['ACNH_RT_H'])
    else:
        here = Path(__file__).resolve().parent
        cand1 = here.parent / 'runtime/include/rt.h'
        cand2 = here.parent.parent / 'runtime/include/rt.h'
        rt_h = cand1 if cand1.is_file() else cand2
    m = re.search(rf'^#define\s+{name}\s+(0x[0-9a-fA-F]+)', rt_h.read_text(encoding='utf-8'), re.M)
    if not m:
        raise RuntimeError(f'{rt_h}: missing {name}')
    return int(m[1], 16)


class Module:
    def __init__(self, name, path, base):
        self.name = name
        self.nso = Nso(path)
        self.base = base
        n = self.nso
        self.lo = base + n.text[0]
        self.hi = base + n.text[0] + n.text[1]
        t0, t1 = n.text[0], (n.text[1] // 4) * 4
        words = array.array('I')
        with memoryview(n.image) as mv:
            words.frombytes(mv[t0:t0 + t1])
        if sys.byteorder == 'big':
            words.byteswap()
        self.words = words
        text_mv = memoryview(n.image)[t0:t0 + t1]
        self.lifter = Lifter(base, simd='c', inline_mode=False,
                             text_bytes=text_mv, text_lo=self.lo, text_hi=self.lo + t1)
        self.inline_lifter = Lifter(base, simd='c', inline_mode=True,
                                    text_bytes=text_mv, text_lo=self.lo, text_hi=self.lo + t1)
        self.turbo_lifter = Lifter(base, simd='c', inline_mode=True, turbo_mem=True,
                                   text_bytes=text_mv, text_lo=self.lo, text_hi=self.lo + t1)
        self.cache = {}
        self.inline_cache = {}
        self.turbo_cache = {}
        self._unsupported_pcs = set()
        self.stats = Counter()
        self.mu = None
        self.plt_info = self.plt_stubs()
        self.got_ptr_slots = self._build_got_ptr_slots()
        self.cold_bypass = self._build_cold_bypass()
        self.sdk_fontll_plt_direct = self._build_sdk_fontll_plt_direct()
        self.setjmp = self.setjmp_targets()
        self.ret_flush_all_set = set()
        self.nzcv_in_targets = set()
        self.scratch_in_targets = set()
        self.indirect_nzcv_safe = False
        self.callee_arg_reads = {}
        self.tiny_leaves = {}

    def _build_got_ptr_slots(self):
        """Return guest addresses of immutable RELRO .got/.got.plt slots populated by dynamic relocations.
        Every slot holds a strictly 32-bit guest virtual address on Wii U (upper32 == 0)."""
        n = self.nso
        pltgot = n.dyn.get(3)     # DT_PLTGOT
        init_arr = n.dyn.get(25)  # DT_INIT_ARRAY
        slots = set()
        for off, typ, _sym, _add in n.relocs:
            if typ in (1025, 1026):  # R_AARCH64_GLOB_DAT, R_AARCH64_JUMP_SLOT
                slots.add(self.base + off)
            elif pltgot is not None and init_arr is not None and pltgot <= off < init_arr:
                if typ in (257, 1027):  # R_AARCH64_ABS64, R_AARCH64_RELATIVE in .got
                    slots.add(self.base + off)
        return slots

    def _build_cold_bypass(self):
        out = {}
        for pc, (sym, _got) in self.plt_info.items():
            if sym == '_ZN2nn2os11GetTlsValueENS0_7TlsSlotE':
                out[pc] = ('tls_get', sym)
            elif sym == '_ZN2nn2os11SetTlsValueENS0_7TlsSlotEm':
                out[pc] = ('tls_set', sym)
            elif sym == '__cxa_guard_acquire':
                out[pc] = ('cxa_guard_acquire', sym)
            elif sym in SYS_TICK_SYMS:
                out[pc] = ('sys_tick', sym)
            elif sym in CORE_NUM_SYMS:
                out[pc] = ('core_num', sym)
            elif sym in DIRECT_LIBC_HLE:
                out[pc] = ('libc', sym)
        for name, _info, shndx, value, _size in self.nso.syms:
            if not shndx or not name:
                continue
            addr = self.base + value
            if not self.in_text(addr):
                continue
            if name == '_ZN2nn2os11GetTlsValueENS0_7TlsSlotE':
                out[addr] = ('tls_get', name)
            elif name == '_ZN2nn2os11SetTlsValueENS0_7TlsSlotEm':
                out[addr] = ('tls_set', name)
            elif name == '__cxa_guard_acquire':
                out[addr] = ('cxa_guard_acquire', name)
            elif name in SYS_TICK_SYMS:
                out[addr] = ('sys_tick', name)
            elif name in CORE_NUM_SYMS:
                out[addr] = ('core_num', name)
            elif name in DIRECT_LIBC_HLE:
                out[addr] = ('libc', name)
        for va, spec in INLINE_BYPASS_VAS.get(self.name, {}).items():
            out.setdefault(va, spec)
        return out

    def _build_sdk_fontll_plt_direct(self):
        """Optionally resolve SDK-internal PLT stubs in SDK_FONTLL_RANGE (disabled unless set via --profile)."""
        if self.name != 'sdk' or not SDK_FONTLL_RANGE:
            return {}
        lo_r, hi_r = SDK_FONTLL_RANGE
        sym_def = {}
        for name, _info, shndx, value, _size in self.nso.syms:
            if shndx and name:
                addr = self.base + value
                if lo_r <= addr < hi_r and addr not in NO_DIRECT_CALL:
                    sym_def[name] = addr
        out = {}
        for pc, (sym, _got) in self.plt_info.items():
            if sym in DIRECT_LIBC_HLE or pc in self.cold_bypass:
                continue
            def_addr = sym_def.get(sym)
            if def_addr is not None:
                out[pc] = def_addr
        return out

    def plt_stubs(self):
        n = self.nso
        slot = {off: n.syms[sym][0] for off, typ, sym, add in n.relocs if typ == 1026 and sym < len(n.syms)}
        out = {}
        w = self.words
        for i in range(len(w) - 3):
            if (w[i] & 0x9F00001F) != 0x90000010 or (w[i + 1] & 0xFFC003FF) != 0xF9400211 or w[i + 3] != 0xD61F0220:
                continue
            imm = ((w[i] >> 5) & 0x7FFFF) << 2 | ((w[i] >> 29) & 3)
            if imm & (1 << 20):
                imm -= 1 << 21
            pc = self.lo + i * 4
            got = (pc & ~0xFFF) + (imm << 12) + ((w[i + 1] >> 10) & 0xFFF) * 8
            name = slot.get(got - self.base)
            if name:
                out[pc] = (name, got)
        return out

    def plt_names(self):
        return {pc: nm for pc, (nm, _) in self.plt_info.items()}

    def setjmp_targets(self):
        names = {'setjmp', '_setjmp', '__setjmp'}
        t = {a for a, nm in self.plt_names().items() if nm in names}
        for name, info, shndx, value, size in self.nso.syms:
            if shndx and name in names:
                t.add(self.base + value)
        return t

    def in_text(self, a):
        return self.lo <= a < self.hi and a % 4 == 0

    def word(self, a):
        return self.words[(a - self.lo) // 4]

    def clear_caches(self):
        self.cache.clear()
        self.inline_cache.clear()
        self.turbo_cache.clear()

    def lift(self, a, inline_mode=False, turbo_mem=False):
        if turbo_mem:
            cache = self.turbo_cache
            lifter = self.turbo_lifter
        elif inline_mode:
            cache = self.inline_cache
            lifter = self.inline_lifter
        else:
            cache = self.cache
            lifter = self.lifter
        ins = cache.get(a)
        if ins is None:
            try:
                ins = lifter.lift(self.word(a), a)
            except Unsupported as e:
                if not inline_mode and not turbo_mem and a not in self._unsupported_pcs:
                    self._unsupported_pcs.add(a)
                    self.stats['unsupported'] += 1
                ins = Insn('trap', f'rt_udf(c, {hx(a)}); /* {e} */')
            if len(cache) >= 50_000:
                cache.clear()
            cache[a] = ins
        return ins

    def boundaries(self):
        n, b = self.nso, self.base
        starts = set()
        for a in eh_frame_functions(n):
            starts.add(b + a)
        for name, info, shndx, value, size in n.syms:
            if shndx and (info & 0xF) == 2:
                starts.add(b + value)
        for off, typ, sym, add in n.relocs:
            if typ == R_AARCH64_RELATIVE:
                starts.add(b + add)
        return sorted(a for a in starts if self.in_text(a))

    # ------------------------------------------------------------ jump tables

    def emu(self):
        if self.mu is None:
            mu = uc.Uc(uc.UC_ARCH_ARM64, uc.UC_MODE_ARM)
            n = self.nso
            mu.mem_map(self.base, len(n.image))
            mu.mem_write(self.base, bytes(n.image))
            mu.mem_map(SCRATCH_MEM, 0x100000)
            mu.reg_write(A.UC_ARM64_REG_CPACR_EL1, 0x300000)
            self.mu = mu
        return self.mu

    def jump_table(self, br_pc, entry, end):
        r = self._jump_table_static(br_pc, entry, end)
        if r is None:
            r = self._jump_table_fallthrough(br_pc, entry, end)
        if r is None:
            r = self._jump_table_taken(br_pc, entry, end)
        return r

    def _jump_table_static(self, br_pc, entry, end):
        """Pure static Clang AArch64 jump-table resolver (ADR + LDRB/H/W/SB/SH/SW + ADD LSL/ext + BR).
        Rescues jump tables where unrelated MADD/LDR between CMP and BR crash Unicorn emulation."""
        rn = bits(self.word(br_pc), 5, 5)
        if rn == 31:
            return None

        # Step 1: Scan backward <= 16 insns from br_pc for ADD Xrn, Xbase, Xoff/Woff, LSL/ext #add_sh
        add_pc = None
        add_sh = 0
        r_a = r_b = None
        ext_signed = None
        ext_bits = None
        a = br_pc - 4
        while a >= entry and br_pc - a <= 16 * 4:
            w = self.word(a)
            ins = self.lift(a)
            if ins.kind != 'op':
                return None
            if (w & 0xFF200000) == 0x8B000000 and bits(w, 22, 2) == 0 and (w & 31) == rn:
                add_pc = a
                add_sh = bits(w, 10, 6)
                r_a, r_b = bits(w, 5, 5), bits(w, 16, 5)
                break
            if (w & 0xFFE00000) == 0x8B200000 and (w & 31) == rn:
                opt = bits(w, 13, 3)
                add_pc = a
                add_sh = bits(w, 10, 3)
                r_a, r_b = bits(w, 5, 5), bits(w, 16, 5)
                ext_signed = opt in (4, 5, 6, 7)
                ext_bits = {0: 8, 1: 16, 2: 32, 3: 64, 4: 8, 5: 16, 6: 32, 7: 64}[opt]
                break
            # Stop if something else writes rn
            _, w_tmp = self._gpr_rw_from_code(ins.code)
            if rn in w_tmp:
                return None
            a -= 4
        if add_pc is None or r_a == 31 or r_b == 31:
            return None

        # Step 2: Scan backward <= 24 insns from add_pc for ADR Xbase and reg-offset LDR Woff, [Xtbl, Xidx]
        # When add_sh > 0 or ext_signed is not None, r_b MUST be Xoff and r_a MUST be Xbase; else either order.
        base_cands = {r_a} if (add_sh > 0 or ext_signed is not None) else {r_a, r_b}
        off_cands = {r_b} if (add_sh > 0 or ext_signed is not None) else {r_a, r_b}
        adr_val = None
        xbase = None
        ldr_pc = None
        xtbl = xidx = elem_sz = None
        ldr_signed = False
        a = add_pc - 4
        while a >= entry and add_pc - a <= 24 * 4:
            w = self.word(a)
            ins = self.lift(a)
            if ins.kind != 'op':
                break
            # ADR Xd, imm
            if adr_val is None and (w & 0x9F000000) == 0x10000000 and (w & 31) in base_cands:
                d_adr = w & 31
                imm = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
                adr_val = (a + imm) & 0xFFFFFFFFFFFFFFFF
                xbase = d_adr
                off_cands = {r_b if d_adr == r_a else r_a}
            # Register-offset LDR{B|H|W|SB|SH|SW} Wt, [Xn, Xm/Wm, ...]
            elif ldr_pc is None and (w & 0x3B200C00) == 0x38200800 and (w & 31) in off_cands:
                size = bits(w, 30, 2)
                opc = bits(w, 22, 2)
                if opc in (1, 2, 3) and size < 3 and not (size == 2 and opc == 3):
                    d_ldr = w & 31
                    ldr_pc = a
                    elem_sz = 1 << size
                    ldr_signed = opc in (2, 3)
                    xtbl = bits(w, 5, 5)
                    xidx = bits(w, 16, 5)
                    base_cands = {r_a if d_ldr == r_b else r_b}
            else:
                _, w_tmp = self._gpr_rw_from_code(ins.code)
                if adr_val is None:
                    base_cands -= w_tmp
                if ldr_pc is None:
                    off_cands -= w_tmp
            if adr_val is not None and ldr_pc is not None:
                break
            a -= 4
        if adr_val is None or ldr_pc is None or xtbl == 31 or xidx == 31:
            return None

        # Step 3: Resolve candidate tbl_va addresses for Xtbl
        tbl_cands = []
        # 3a. Backward linear scan from ldr_pc - 4 to entry
        cur_reg = xtbl
        acc_off = 0
        a = ldr_pc - 4
        while a >= entry:
            w = self.word(a)
            ins = self.lift(a)
            if ins.kind == 'op':
                if (w & 0x9F000000) == 0x10000000 and (w & 31) == cur_reg:  # ADR
                    imm = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
                    tbl_cands.append((a + imm + acc_off) & 0xFFFFFFFFFFFFFFFF)
                    break
                if (w & 0x9F000000) == 0x90000000 and (w & 31) == cur_reg:  # ADRP
                    imm = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
                    page = ((a & ~0xFFF) + (imm << 12)) & 0xFFFFFFFFFFFFFFFF
                    tbl_cands.append((page + acc_off) & 0xFFFFFFFFFFFFFFFF)
                    break
                if (w & 0xFF800000) == 0x91000000 and (w & 31) == cur_reg:  # ADD Xd, Xn, #imm12
                    rn_add = bits(w, 5, 5)
                    if rn_add == 31:
                        break
                    off = bits(w, 10, 12) << (12 if bits(w, 22, 1) else 0)
                    acc_off += off
                    cur_reg = rn_add
                    a -= 4
                    continue
                if (w & 0xFFE0FFE0) == 0xAA0003E0 and (w & 31) == cur_reg and bits(w, 16, 5) < 31:  # MOV
                    cur_reg = bits(w, 16, 5)
                    a -= 4
                    continue
                _, w_tmp = self._gpr_rw_from_code(ins.code)
                if cur_reg in w_tmp:
                    break
            elif ins.kind in ('bl', 'blr') and cur_reg < 19:
                break
            a -= 4

        # 3b. Fallback: scan [entry, ldr_pc) for ADRP+ADD into xtbl landing inside .rodata
        ro_lo = self.base + self.nso.rodata[0]
        ro_hi = ro_lo + self.nso.rodata[1]
        if not tbl_cands or not (ro_lo <= tbl_cands[0] < ro_hi):
            adrp_map = {}
            ro_hits = []
            for a2 in range(entry, ldr_pc, 4):
                w2 = self.word(a2)
                if (w2 & 0x9F000000) == 0x90000000:
                    d2 = w2 & 31
                    imm = sext((bits(w2, 5, 19) << 2) | bits(w2, 29, 2), 21)
                    page = ((a2 & ~0xFFF) + (imm << 12)) & 0xFFFFFFFFFFFFFFFF
                    adrp_map[d2] = page
                    if d2 == xtbl and ro_lo <= page < ro_hi:
                        ro_hits.append(page)
                elif (w2 & 0xFF800000) == 0x91000000:
                    d2, s2 = w2 & 31, bits(w2, 5, 5)
                    if s2 in adrp_map:
                        off = bits(w2, 10, 12) << (12 if bits(w2, 22, 1) else 0)
                        va = (adrp_map[s2] + off) & 0xFFFFFFFFFFFFFFFF
                        if d2 == xtbl and ro_lo <= va < ro_hi:
                            ro_hits.append(va)
                    adrp_map.pop(d2, None)
                elif (w2 & 0x9F000000) == 0x10000000 and (w2 & 31) == xtbl:
                    imm = sext((bits(w2, 5, 19) << 2) | bits(w2, 29, 2), 21)
                    va = (a2 + imm) & 0xFFFFFFFFFFFFFFFF
                    if ro_lo <= va < ro_hi:
                        ro_hits.append(va)
                else:
                    ins2 = self.lift(a2)
                    if ins2.kind in ('bl', 'blr'):
                        for rr in list(adrp_map):
                            if rr < 19:
                                adrp_map.pop(rr, None)
                    elif ins2.kind == 'op':
                        _, w_tmp = self._gpr_rw_from_code(ins2.code)
                        for rr in w_tmp:
                            adrp_map.pop(rr, None)
            for va in reversed(ro_hits):
                if va not in tbl_cands:
                    tbl_cands.append(va)
        if not tbl_cands:
            return None

        # Step 4: Resolve entry count scanning backward <= 48 insns from ldr_pc
        count_cands = []
        idx_al = {xidx}
        a = ldr_pc - 4
        while a >= entry and ldr_pc - a <= 48 * 4:
            w = self.word(a)
            ins = self.lift(a)
            if ins.kind == 'op':
                rd_a = w & 31
                if rd_a in idx_al:
                    # AND Wd/Xd, Wn, #imm (bitmask-bounded index, e.g. f_1704d7c!)
                    if (w & 0x7F800000) == 0x12000000:
                        sf_m, N_m = bits(w, 31, 1), bits(w, 22, 1)
                        if sf_m or not N_m:
                            try:
                                mask, _ = decode_bit_masks(N_m, bits(w, 10, 6), bits(w, 16, 6), 64 if sf_m else 32, True)
                                if 0 < mask < 256 and ((mask + 1) & mask) == 0:
                                    count_cands.append(mask + 1)
                            except Unsupported:
                                pass
                        src_m = bits(w, 5, 5)
                        if src_m < 31:
                            idx_al.add(src_m)
                    # UBFM (UBFX #lsb, #width)
                    elif (w & 0x7F800000) == 0x53000000:
                        immr_u, imms_u = bits(w, 16, 6), bits(w, 10, 6)
                        if imms_u >= immr_u:
                            width = imms_u - immr_u + 1
                            if 1 <= width <= 8:
                                count_cands.append(1 << width)
                        src_m = bits(w, 5, 5)
                        if src_m < 31:
                            idx_al.add(src_m)
                    # SBFM (SXTW/etc.)
                    elif (w & 0x7F800000) == 0x13000000:
                        src_m = bits(w, 5, 5)
                        if src_m < 31:
                            idx_al.add(src_m)
                    # MOV Wd/Xd, Wm/Xm
                    elif (w & 0x7FE0FFE0) == 0x2A0003E0:
                        src_m = bits(w, 16, 5)
                        if src_m < 31:
                            idx_al.add(src_m)
                    # ADD/SUB Wd/Xd, Wn, #imm (keep tracking alias if overwritten? no, stop on unrelated write)
                    else:
                        idx_al.discard(rd_a)
            elif (w & 0xFF000010) == 0x54000000 and bits(w, 0, 4) in (8, 2):  # B.HI / B.CS guard
                g_cond = bits(w, 0, 4)
                c_pc = a - 4
                while c_pc >= entry and a - c_pc <= 12 * 4:
                    cw = self.word(c_pc)
                    if (cw & 0x7F80001F) == 0x7100001F and bits(cw, 22, 1) == 0:
                        cmp_r = bits(cw, 5, 5)
                        lim = bits(cw, 10, 12)
                        cnt = lim + 1 if g_cond == 8 else lim
                        if 0 < cnt <= 4096 and (
                            cmp_r in idx_al
                            or cmp_r in self._index_regs(c_pc, ldr_pc, xidx)
                            or (ldr_pc - a <= 6 * 4 and a - c_pc <= 4 * 4)
                        ):
                            count_cands.append(cnt)
                        break
                    if self.lift(c_pc).kind != 'op':
                        break
                    c_pc -= 4
                if count_cands:
                    break
            elif ins.kind in ('b', 'bl', 'blr', 'br', 'ret', 'trap'):
                break
            a -= 4

        # 4b. Check taken B.LS / B.CC guard targeting start of this jump-table block
        if not count_cands:
            blk_s = ldr_pc
            while blk_s - 4 >= entry and ldr_pc - (blk_s - 4) <= 12 * 4 and self.lift(blk_s - 4).kind == 'op':
                blk_s -= 4
            for g in range(entry, end, 4):
                gw = self.word(g)
                if (gw & 0xFF000010) != 0x54000000 or bits(gw, 0, 4) not in (9, 3):
                    continue
                gt = g + sext(bits(gw, 5, 19), 19) * 4
                if not (blk_s <= gt <= ldr_pc):
                    continue
                c_pc = g - 4
                while c_pc >= entry and g - c_pc <= 8 * 4:
                    cw = self.word(c_pc)
                    if (cw & 0x7F80001F) == 0x7100001F and bits(cw, 22, 1) == 0:
                        lim = bits(cw, 10, 12)
                        cnt = lim + 1 if bits(gw, 0, 4) == 9 else lim
                        if 0 < cnt <= 4096:
                            count_cands.append(cnt)
                        break
                    if self.lift(c_pc).kind != 'op':
                        break
                    c_pc -= 4

        if not count_cands:
            return None

        # Step 5: Read & validate every jump-table entry from self.nso.image
        img = self.nso.image
        img_len = len(img)
        use_signed = ext_signed if ext_signed is not None else ldr_signed
        fmt = {
            (1, False): '<B', (1, True): '<b',
            (2, False): '<H', (2, True): '<h',
            (4, False): '<I', (4, True): '<i',
        }[(elem_sz, use_signed)]
        for tbl_va in tbl_cands:
            for cnt in count_cands:
                off0 = tbl_va - self.base
                if off0 < 0 or off0 + cnt * elem_sz > img_len:
                    continue
                targets = []
                valid = True
                for i in range(cnt):
                    val = struct.unpack_from(fmt, img, off0 + i * elem_sz)[0]
                    if ext_bits is not None and ext_bits < elem_sz * 8:
                        val = sext(val & ((1 << ext_bits) - 1), ext_bits) if use_signed else (val & ((1 << ext_bits) - 1))
                    t = (adr_val + (val << add_sh)) & 0xFFFFFFFFFFFFFFFF
                    if not (entry <= t < end) or (t & 3) != 0:
                        valid = False
                        break
                    targets.append(t)
                if valid and targets:
                    return sorted(set(targets))
        return None

    def _index_regs(self, start, at, idx):
        def copy_src(w):
            if (w & 0x7F800000) == 0x12000000:
                return bits(w, 5, 5)
            if (w & 0x7FE0FFE0) == 0x2A0003E0:
                return bits(w, 16, 5)
            if (w & 0x7F800000) in (0x53000000, 0x13000000):
                return bits(w, 5, 5)
            return None
        regs = {idx}
        changed = True
        while changed:
            changed = False
            for a in range(start, at, 4):
                w = self.word(a)
                rd, src = w & 31, copy_src(w)
                if src is None or src >= 31 or rd >= 31:
                    continue
                for x, y in ((rd, src), (src, rd)):
                    if x in regs and y not in regs:
                        regs.add(y)
                        changed = True
        return sorted(regs)

    def _set_index(self, mu, regs, i):
        for r in regs:
            mu.reg_write(A.UC_ARM64_REG_X0 + r if r < 29 else A.UC_ARM64_REG_X29, i)

    def _emulate_table(self, br_pc, entry, end, start, idx, count, set_at):
        mu = self.emu()
        rn = bits(self.word(br_pc), 5, 5)

        def step_to(frm, to):
            pc = frm
            for _ in range(JT_WINDOW + 16):
                if pc == to:
                    return True
                mu.emu_start(pc, 0, count=1)
                pc = mu.reg_read(A.UC_ARM64_REG_PC)
            return False

        targets = []
        try:
            for i in range(count):
                for r in range(29):
                    mu.reg_write(A.UC_ARM64_REG_X0 + r, SCRATCH_MEM + 0x80000)
                mu.reg_write(A.UC_ARM64_REG_SP, SCRATCH_MEM + 0x80000)
                a2 = entry
                while a2 < start:
                    w2 = self.word(a2)
                    if (w2 & 0x1F000000) == 0x10000000 or (w2 & 0xFF800000) == 0x91000000:
                        mu.emu_start(a2, 0, count=1)
                    a2 += 4
                if set_at != start and not step_to(start, set_at):
                    return None
                self._set_index(mu, [idx], i)
                if not step_to(set_at, br_pc):
                    return None
                t = mu.reg_read(A.UC_ARM64_REG_X0 + rn if rn < 29 else
                                (A.UC_ARM64_REG_X29 if rn == 29 else A.UC_ARM64_REG_X30))
                if not (entry <= t < end) or t % 4:
                    return None
                targets.append(t)
        except uc.UcError:
            return None
        return sorted(set(targets))

    def _jump_table_taken(self, br_pc, entry, end):
        s = br_pc
        while s - 4 >= entry and br_pc - (s - 4) <= 4 * 12 and self.lift(s - 4).kind == 'op':
            s -= 4
        for g in range(entry, end, 4):
            w = self.word(g)
            if (w & 0xFF000010) != 0x54000000 or bits(w, 0, 4) not in (9, 3):
                continue
            t = g + sext(bits(w, 5, 19), 19) * 4
            if t != s:
                continue
            cw = self.word(g - 4) if g - 4 >= entry else 0
            if (cw & 0x7F80001F) != 0x7100001F or bits(cw, 22, 1):
                continue
            limit = bits(cw, 10, 12)
            count = limit + 1 if bits(w, 0, 4) == 9 else limit
            if count <= 0 or count > 4096:
                continue
            return self._emulate_table(br_pc, entry, end, s, bits(cw, 5, 5), count, s)
        return None

    def _jump_table_fallthrough(self, br_pc, entry, end):
        rn = bits(self.word(br_pc), 5, 5)
        a = br_pc - 4
        guard = cmp = None
        while a >= entry and br_pc - a <= 4 * JT_WINDOW:
            w = self.word(a)
            if (w & 0xFF000010) == 0x54000000 and bits(w, 0, 4) in (8, 2):
                guard = a
                break
            if self.lift(a).kind in ('b', 'bl', 'blr', 'br', 'ret', 'trap'):
                return None
            a -= 4
        if guard is None:
            return None
        a = guard - 4
        while a >= entry and guard - a <= 4 * 8:
            w = self.word(a)
            if (w & 0x7F80001F) == 0x7100001F:
                cmp = a
                break
            if self.lift(a).kind != 'op':
                return None
            a -= 4
        if cmp is None:
            return None
        w = self.word(cmp)
        if bits(w, 22, 1):
            return None
        limit = bits(w, 10, 12)
        count = limit + 1 if bits(self.word(guard), 0, 4) == 8 else limit
        if count <= 0 or count > 4096:
            return None
        idx = bits(w, 5, 5)
        start = cmp
        while start - 4 >= entry and cmp - (start - 4) <= 4 * 12 and self.lift(start - 4).kind == 'op':
            start -= 4
        idx_regs = self._index_regs(start, cmp, idx)
        mu = self.emu()
        targets = []

        def step_to(frm, to):
            pc = frm
            for _ in range(JT_WINDOW + 16):
                if pc == to:
                    return True
                mu.emu_start(pc, 0, count=1)
                pc = mu.reg_read(A.UC_ARM64_REG_PC)
            return False

        try:
            for i in range(count):
                for r in range(29):
                    mu.reg_write(A.UC_ARM64_REG_X0 + r, SCRATCH_MEM + 0x80000)
                mu.reg_write(A.UC_ARM64_REG_SP, SCRATCH_MEM + 0x80000)
                a2 = entry
                while a2 < start:
                    w2 = self.word(a2)
                    if (w2 & 0x1F000000) == 0x10000000 or (w2 & 0xFF800000) == 0x91000000:
                        mu.emu_start(a2, 0, count=1)
                    a2 += 4
                if not step_to(start, cmp):
                    return None
                self._set_index(mu, idx_regs, i)
                if not step_to(cmp, br_pc):
                    return None
                t = mu.reg_read(A.UC_ARM64_REG_X0 + rn if rn < 29 else
                                (A.UC_ARM64_REG_X29 if rn == 29 else A.UC_ARM64_REG_X30))
                if not (entry <= t < end) or t % 4:
                    return None
                targets.append(t)
        except uc.UcError:
            return None
        return sorted(set(targets))

    def computed_target(self, br_pc, entry):
        rn = bits(self.word(br_pc), 5, 5)
        a = br_pc - 4
        while a >= entry and br_pc - a <= 4 * JT_WINDOW:
            w = self.word(a)
            if self.lift(a).kind != 'op':
                return False
            if (w & 31) == rn:
                if (w & 0x1F000000) == 0x0B000000:
                    return True
                if (w & 0x9F000000) == 0x10000000:
                    return True
                return False
            a -= 4
        return False

    def scan(self, entry, end):
        labels, ext, tables = {entry}, set(), {}
        terminated = False
        for a in range(entry, end, 4):
            ins = self.lift(a)
            if ins.kind in ('b', 'bcond'):
                t = ins.target
                if entry <= t < end:
                    labels.add(t)
                elif self.in_text(t):
                    ext.add(t)
            elif ins.kind == 'bl':
                if self.in_text(ins.target):
                    ext.add(ins.target)
            elif ins.kind == 'br':
                jt = self.jump_table(a, entry, end)
                if jt:
                    tables[a] = jt
                    labels.update(jt)
                    self.stats['jumptables'] += 1
                elif self.computed_target(a, entry):
                    tables[a] = 'all'
                    self.stats['br_all_labels'] += 1
                else:
                    self.stats['br_dispatch'] += 1
            terminated = ins.kind in ('b', 'br', 'ret', 'trap')
        if not terminated and end < self.hi:
            ext.add(end)
        return labels, ext, tables

    def emit_function(self, entry, end, labels, tables, hle, part_funcs=None, inline_mode=False,
                      allow_f32_fast=True, rtcache_targets=None, hot0_blr_mode=None,
                      rtcache_got_targets=None):
        """Emit C source for one function. If part_funcs is set, targets outside part_funcs use rt_dispatch."""
        if entry in hle:
            self._refs = set()
            return [
                f'void {fname(entry)}(Cpu *c) {{',
                f'    {sanitize(hle[entry])}(c);',
                '}',
            ]
        # Wave H Eng 7: Emit direct 3-load inline body for hot PLT stubs (e.g. f_320e5c0 GetTlsValue)
        # so runtime callers via t*_call(c, 0x<plt_stub>, ...) bypass GOT + rt_br + 2nd dispatch hop!
        cb_ent = self.cold_bypass.get(entry) if entry in self.plt_info else None
        if cb_ent is not None:
            ck_e, _ = cb_ent
            if ck_e == 'tls_get':
                self._refs = set()
                self.stats['cold_tls_get'] += 1
                return [
                    f'void {fname(entry)}(Cpu * __restrict c) {{',
                    '    uint8_t * __restrict const mem = c->mem;',
                    '    uint32_t _tp = le_ld32(mem + (uint32_t)c->tpidrro + 0x1f8u);',
                    '    c->x[0] = le_ld64_off(mem, _tp + 0x80u + ((uint32_t)c->x[0] << 3));',
                    '}',
                ]
            if ck_e == 'tls_set':
                self._refs = set()
                self.stats['cold_tls_set'] += 1
                return [
                    f'void {fname(entry)}(Cpu * __restrict c) {{',
                    '    uint8_t * __restrict const mem = c->mem;',
                    '    uint32_t _tp = le_ld32(mem + (uint32_t)c->tpidrro + 0x1f8u);',
                    '    le_st64_off(mem, _tp + 0x80u + ((uint32_t)c->x[0] << 3), c->x[1]);',
                    '}',
                ]
            if ck_e == 'sys_tick':
                self._refs = set()
                self.stats['cold_sys_tick'] += 1
                return [
                    f'void {fname(entry)}(Cpu *c) {{',
                    '    c->x[0] = rt_ticks();',
                    '}',
                ]
            if ck_e == 'core_num':
                self._refs = set()
                self.stats['cold_core_num'] += 1
                return [
                    f'void {fname(entry)}(Cpu *c) {{',
                    '    c->x[0] = (uint64_t)rt_current_core(c);',
                    '}',
                ]
        refs = set()

        def direct_ok(t):
            if not self.in_text(t):
                return False
            if t in NO_DIRECT_CALL:
                return False
            if part_funcs is not None and t not in part_funcs:
                return False
            return True

        def ext_jump(t):
            cb = self.cold_bypass.get(t)
            if cb is not None:
                ck, sym = cb
                if ck == 'tls_get':
                    self.stats['cold_tls_get'] += 1
                    return '{ uint32_t _tp = LD32((uint32_t)c->tpidrro + 0x1f8u); c->x[0] = LD64(_tp + 0x80u + ((uint32_t)c->x[0] << 3)); return; }'
                if ck == 'hk_tls_get':
                    self.stats['cold_hk_tls_get'] += 1
                    return '{ uint32_t _tp = LD32((uint32_t)c->tpidrro + 0x1f8u); uint32_t _ha = LD32(_tp + 0x80u + (LD32(0x4aa4094u) << 3)); c->x[0] = LD64(_ha + (((uint32_t)c->x[0] & 0xffffu) << 3)); return; }'
                if ck == 'tls_set':
                    self.stats['cold_tls_set'] += 1
                    return '{ uint32_t _tp = LD32((uint32_t)c->tpidrro + 0x1f8u); ST64(_tp + 0x80u + ((uint32_t)c->x[0] << 3), c->x[1]); return; }'
                if ck == 'sys_tick':
                    self.stats['cold_sys_tick'] += 1
                    return '{ c->x[0] = rt_ticks(); return; }'
                if ck == 'core_num':
                    self.stats['cold_core_num'] += 1
                    return '{ c->x[0] = (uint64_t)rt_current_core(c); return; }'
                if ck == 'noop_ret':
                    self.stats['cold_noop_ret'] += 1
                    return 'return;'
                if ck == 'add_x0_24':
                    self.stats['cold_add_x0_24'] += 1
                    return '{ c->x[0] = (uint64_t)(c->x[0] + 0x24ull); return; }'
                if ck == 'u8_lt8':
                    self.stats['cold_u8_lt8'] += 1
                    return '{ c->x[0] = (uint64_t)(LD8((uint32_t)c->x[0]) < 8u); return; }'
                if ck == 'u16_ne_glob_42d2598':
                    self.stats['cold_u16_ne_glob_42d2598'] += 1
                    return '{ c->x[0] = (uint64_t)(LD16((uint32_t)c->x[0]) != LD16(LD32(0x42d2598u))); return; }'
                if ck == 'u32_eq5':
                    self.stats['cold_u32_eq5'] += 1
                    return '{ c->x[0] = (uint64_t)(LD32((uint32_t)c->x[0]) == 5u); return; }'
                if ck == 'safe_str_term':
                    self.stats['cold_safe_str_term'] += 1
                    return '{ uint32_t _s = (uint32_t)c->x[0]; ST8(LD32(_s + 8u) + LD32(_s + 0x10u) - 1u, 0u); return; }'
                if ck == 'libc':
                    self.stats[f'cold_libc_{sym}'] += 1
                    return f'TAIL_CALL(hle_{sym}(c));'
                if ck == 'fast_math':
                    self.stats[f'cold_math_{sym}'] += 1
                    return f'TAIL_CALL(rt_fast_{sym}(c));'
                if ck == 'sead_cs':
                    self.stats[f'cold_sead_cs_{sym}'] += 1
                    return f'TAIL_CALL(rt_sead_cs_{sym}(c));'
            dt = self.sdk_fontll_plt_direct.get(t)
            if dt is not None and direct_ok(dt):
                t = dt
            if not direct_ok(t):
                if rtcache_targets is not None and _is_rtcache_target(t):
                    rtcache_targets.add(t)
                    self.stats['hot0_tc_tails'] += 1
                    return f'TAIL_CALL(_tc_{t:08x}(c));'
                if t < 0x100000000:
                    return f'TAIL_CALL(rt_tail(c, 0x{t:x}u));'
                return f'c->pc = {hx(t)}; TAIL_CALL(rt_dispatch(c));'
            refs.add(t)
            return f'TAIL_CALL({fname(t)}(c));'

        all_labels = any(v == 'all' for v in tables.values())
        labels = set(range(entry, end, 4)) if all_labels else set(labels)

        nins = (end - entry) // 4
        has_setjmp = bool(self.setjmp) and any(
            self.lift(a).kind == 'bl' and self.lift(a).target in self.setjmp
            for a in range(entry, end, 4)
        )
        split_lim = 2500 if (inline_mode and not all_labels) else 1200
        if not has_setjmp and (len(labels) > 280 or nins > split_lim):
            out = self._emit_split_function(entry, end, labels, tables, all_labels, direct_ok, ext_jump, refs,
                                            inline_mode=inline_mode, rtcache_targets=rtcache_targets,
                                            hot0_blr_mode=hot0_blr_mode, rtcache_got_targets=rtcache_got_targets)
            self._refs = refs
            return out

        def jump(t):
            if entry <= t < end:
                return f'goto L_{t:x};'
            return ext_jump(t)

        if inline_mode:
            out = self._emit_hot_turbo_function(entry, end, labels, tables, all_labels, direct_ok,
                                                jump, ext_jump, refs, allow_f32_fast=allow_f32_fast,
                                                rtcache_targets=rtcache_targets, hot0_blr_mode=hot0_blr_mode,
                                                rtcache_got_targets=rtcache_got_targets)
            self._refs = refs
            return out

        out = [f'void {fname(entry)}(Cpu *c) {{', f'    FN_ENTER({hx(entry)});']
        if entry in HOOKS:
            out.append(f'    if (rt_hook(c, {hx(entry)})) return;')
        disp_jump = 'goto L_dispatch;' if all_labels else 'TAIL_CALL(rt_dispatch(c));'
        last = self._emit_range(entry, end, labels, tables, all_labels, direct_ok, jump, disp_jump,
                                refs, out, split_large_jt=False, disp_fn=None, inline_mode=inline_mode)
        if last not in ('b', 'br', 'ret', 'trap'):
            out.append('    ' + jump(end) if end < self.hi else f'    rt_udf(c, {hx(end)});')
        if all_labels:
            out.append('L_dispatch:')
            cases = ' '.join(f'case 0x{t:x}u: goto L_{t:x};' for t in range(entry, end, 4))
            out.append(f'    if (!(c->pc >> 32)) switch ((uint32_t)c->pc) {{ {cases} default: break; }}')
            out.append('    TAIL_CALL(rt_dispatch(c));')
        out.append('}')
        self._refs = refs
        return out

    # ------------------------------------------------------------ Wave 2 Turbo Hot Function Compiler

    @staticmethod
    def _gpr_rw_from_code(code):
        """Extract exact (reads, writes) GPR sets (ints 0..30 and 'sp') from a lifted C statement."""
        reads, writes = set(), set()
        # Strip outer braces and split sequential sub-statements
        s = code.strip()
        if s.startswith('{') and s.endswith('}'):
            s = s[1:-1]
        for sub in s.split(';'):
            sub = sub.strip()
            if not sub:
                continue
            m_asg = re.match(r'^(c->x\[(\d+)\]|c->sp)\s*=(?!=)\s*(.*)$', sub)
            if m_asg:
                rhs = m_asg.group(3)
                for rm in re.finditer(r'c->x\[(\d+)\]', rhs):
                    r = int(rm.group(1))
                    if r not in writes:
                        reads.add(r)
                if 'c->sp' in rhs and 'sp' not in writes:
                    reads.add('sp')
                dst = 'sp' if m_asg.group(1) == 'c->sp' else int(m_asg.group(2))
                writes.add(dst)
            else:
                for rm in re.finditer(r'c->x\[(\d+)\]', sub):
                    r = int(rm.group(1))
                    if r not in writes:
                        reads.add(r)
                if 'c->sp' in sub and 'sp' not in writes:
                    reads.add('sp')
        return reads, writes

    @staticmethod
    def _check_code_gpr_64(code, needs_64):
        """Mark any GPR r (0..30) in needs_64 if `code` reads bits 63:32 of c->x[r]
        or writes a value to c->x[r] that is NOT proven 32-bit zero-extending."""
        s = code.strip()
        if s.startswith('{') and s.endswith('}'):
            s = s[1:-1]
        is_ldp32 = '(uint64_t)HLD32(' in s
        is_wb32 = ('(uint64_t)HLD32(' in s or '(uint64_t)HLD16(' in s or
                   '(uint64_t)HLD8(' in s or '(uint64_t)(uint32_t)(' in s)

        def check_reads(expr):
            for rm in re.finditer(r'c->x\[(\d+)\]', expr):
                k = int(rm.group(1))
                if k in needs_64:
                    continue
                before = expr[:rm.start()]
                after = expr[rm.end():]
                if _RE_CAST32_PREFIX.search(before):
                    continue
                # `(uint32_t)(c->x[k] + ...)` only depends on bits 31:0 of c->x[k]
                if _RE_CAST32_ADD_LHS.search(before) and re.match(r'^\s*[+-]\s*', after):
                    continue
                m_tbz = _RE_TBZ_SHIFT.match(after)
                if m_tbz and int(m_tbz.group(1)) < 32:
                    continue
                m_and = _RE_AND_MASK32.match(after)
                if m_and and int(m_and.group(1), 16) < 0x100000000:
                    continue
                needs_64.add(k)

        for sub in s.split(';'):
            sub = sub.strip()
            if not sub:
                continue
            m_asg = re.match(r'^(c->x\[(\d+)\]|c->sp)\s*=(?!=)\s*(.*)$', sub)
            if m_asg:
                rhs = m_asg.group(3).strip()
                check_reads(rhs)
                if m_asg.group(1) != 'c->sp':
                    r = int(m_asg.group(2))
                    if r not in needs_64:
                        m_lit = _RE_LIT64_CONST.match(rhs)
                        m_and32 = _RE_AND64_U32_RHS.match(rhs)
                        ok32 = (
                            rhs.startswith('(uint32_t)(') or
                            rhs.startswith('(uint64_t)HLD32(') or
                            rhs.startswith('(uint64_t)HLD16(') or
                            rhs.startswith('(uint64_t)HLD8(') or
                            rhs.startswith('(uint64_t)(uint32_t)') or
                            (m_lit is not None and int(m_lit.group(1), 16) < 0x100000000) or
                            (m_and32 is not None and int(m_and32.group(1), 16) < 0x100000000) or
                            (rhs in ('v0_', 'v1_') and is_ldp32) or
                            (rhs == 'v_' and is_wb32)
                        )
                        if not ok32:
                            needs_64.add(r)
            else:
                check_reads(sub)

    @staticmethod
    def _rewrite_unpromoted_lo32(code):
        """Replace `(uint32_t)c->x[r]` -> `c->x32[r].lo` and `(uint32_t)c->sp` -> `c->sp32.lo`."""
        if '(uint32_t)c->x[' in code:
            code = _RE_CAST32_X.sub(r'c->x32[\1].lo', code)
        if '(uint32_t)c->sp' in code:
            code = _RE_CAST32_SP.sub('c->sp32.lo', code)
        return code

    @staticmethod
    def _rewrite_gprs(code, promoted, narrow_u32=(), sp_narrow=False):
        """Replace c->x[r] -> _w{r}/_x{r} and c->sp -> _sp32/_sp for all promoted GPRs."""
        if not promoted:
            return code
        if narrow_u32:
            s_strip = code.strip()
            m_ld = _RE_LD64_SIMPLE.match(s_strip)
            if m_ld:
                rd = int(m_ld.group(1))
                if rd in narrow_u32:
                    code = f'_w{rd} = HLD32({m_ld.group(2)});'
            else:
                m_add = _RE_ADD64_IMM.match(s_strip)
                if m_add:
                    rd = int(m_add.group(1))
                    if rd in narrow_u32:
                        imm_v = int(m_add.group(4), 16)
                        if imm_v < 0x100000000:
                            if m_add.group(2) == 'c->sp':
                                if sp_narrow:
                                    code = f'_w{rd} = _sp32 + 0x{imm_v:x}u;' if imm_v else f'_w{rd} = _sp32;'
                            else:
                                rn = int(m_add.group(3))
                                if rn in narrow_u32:
                                    code = f'_w{rd} = _w{rn} + 0x{imm_v:x}u;' if imm_v else f'_w{rd} = _w{rn};'
                else:
                    m_sub = _RE_SUB64_IMM.match(s_strip)
                    if m_sub:
                        rd = int(m_sub.group(1))
                        if rd in narrow_u32:
                            imm_v = int(m_sub.group(4), 16)
                            if imm_v < 0x100000000:
                                if m_sub.group(2) == 'c->sp':
                                    if sp_narrow:
                                        code = f'_w{rd} = _sp32 - 0x{imm_v:x}u;' if imm_v else f'_w{rd} = _sp32;'
                                else:
                                    rn = int(m_sub.group(3))
                                    if rn in narrow_u32:
                                        code = f'_w{rd} = _w{rn} - 0x{imm_v:x}u;' if imm_v else f'_w{rd} = _w{rn};'
                    else:
                        m_mov = _RE_MOV64_REG.match(s_strip)
                        if m_mov:
                            rd, rn = int(m_mov.group(1)), int(m_mov.group(2))
                            if rd in narrow_u32:
                                if rn in narrow_u32:
                                    code = f'_w{rd} = _w{rn};'
                                else:
                                    code = f'_w{rd} = (uint32_t)c->x[{rn}];'
                        else:
                            m_addr = _RE_ADD64_REG.match(s_strip)
                            if m_addr:
                                rd, rn, rm = int(m_addr.group(1)), int(m_addr.group(2)), int(m_addr.group(3))
                                if rd in narrow_u32 and rn in narrow_u32 and rm in narrow_u32:
                                    code = f'_w{rd} = _w{rn} + _w{rm};'
                            else:
                                m_lit = _RE_LIT64_ASG.match(s_strip)
                                if m_lit:
                                    rd = int(m_lit.group(1))
                                    val = int(m_lit.group(2), 16)
                                    if rd in narrow_u32 and val < 0x100000000:
                                        code = f'_w{rd} = 0x{val:x}u;'
                                else:
                                    m_lda = _RE_TURBO_LDA.match(s_strip)
                                    if m_lda:
                                        rd = int(m_lda.group(1))
                                        if rd in narrow_u32:
                                            code = f'_w{rd} = (uint32_t)turbo_lda{m_lda.group(2)}_m(mem, {m_lda.group(3)});'
        # Generalized 32-bit WB load/store base narrowing for ANY narrowed GPR or sp_narrow
        if 'uint64_t b_ = ' in code:
            def _is_nb(tok, r_grp):
                if tok == 'c->sp':
                    return sp_narrow
                return int(r_grp) in narrow_u32
            def _nb_var(tok, r_grp):
                return '_sp32' if tok == 'c->sp' else f'_w{r_grp}'
            m_pw = _RE_GPR_PAIR_WB.search(code)
            if m_pw and _is_nb(m_pw.group(1), m_pw.group(2)):
                bv = _nb_var(m_pw.group(1), m_pw.group(2))
                off32 = int(m_pw.group(3), 16) & 0xFFFFFFFF
                code = _RE_GPR_PAIR_WB.sub(
                    f'uint32_t b_ = {bv}; uint32_t nb_ = b_ + 0x{off32:x}u; uint32_t ea_ = {m_pw.group(4)};',
                    code, count=1,
                )
                code = code.replace(f'{m_pw.group(1)} = nb_;', f'{bv} = nb_;')
            else:
                m_sp = _RE_GPR_SINGLE_PRE.search(code)
                if m_sp and _is_nb(m_sp.group(1), m_sp.group(2)):
                    bv = _nb_var(m_sp.group(1), m_sp.group(2))
                    off32 = int(m_sp.group(3), 16) & 0xFFFFFFFF
                    code = _RE_GPR_SINGLE_PRE.sub(
                        f'uint32_t b_ = {bv}; uint32_t ea_ = b_ + 0x{off32:x}u;',
                        code, count=1,
                    )
                    code = code.replace(f'{m_sp.group(1)} = ea_;', f'{bv} = ea_;')
                else:
                    m_spo = _RE_GPR_SINGLE_POST.search(code)
                    if m_spo and _is_nb(m_spo.group(1), m_spo.group(2)):
                        bv = _nb_var(m_spo.group(1), m_spo.group(2))
                        code = _RE_GPR_SINGLE_POST.sub(f'uint32_t b_ = {bv}; uint32_t ea_ = b_;', code, count=1)
                        code = _RE_GPR_POST_WB.sub(
                            lambda m: f'{bv} = b_ + 0x{int(m.group(3), 16) & 0xFFFFFFFF:x}u;'
                                      if m.group(1) == m_spo.group(1) else m.group(0),
                            code, count=1,
                        )
        if 'sp' in promoted and 'c->sp' in code:
            if sp_narrow:
                m_self = _RE_SP_ADD_SELF.match(code.strip())
                if m_self:
                    imm32 = int(m_self.group(2), 16) & 0xFFFFFFFF
                    code = f'_sp32 = _sp32 {m_self.group(1)} 0x{imm32:x}u;'
                else:
                    if '(uint64_t)(c->sp ' in code:
                        code = _RE_SP_ADD_EXPR.sub(
                            lambda m: f'(uint64_t)(uint32_t)(_sp32 {m.group(1)} 0x{int(m.group(2), 16) & 0xFFFFFFFF:x}u)',
                            code,
                        )
                    code = re.sub(r'c->sp\b', '_sp32', code)
            else:
                code = re.sub(r'c->sp\b', '_sp', code)
        if 'c->x[' in code:
            code = re.sub(
                r'c->x\[(\d+)\]',
                lambda m: (f'_w{m.group(1)}' if int(m.group(1)) in narrow_u32 else f'_x{m.group(1)}')
                          if int(m.group(1)) in promoted else m.group(0),
                code,
            )
        return code

    @staticmethod
    def _decode_fast_bitfield(w):
        """Decode UBFM/SBFM into clean, 100% bit-exact native C expressions (eliminating ROR64/mask/sign-bit bloat)."""
        op0 = bits(w, 25, 4)
        if (op0 & 0b1110) != 0b1000 or bits(w, 23, 3) != 6:
            return None
        sf, opc, N = bits(w, 31, 1), bits(w, 29, 2), bits(w, 22, 1)
        if N != sf or opc not in (0, 2):
            return None
        immr, imms, rn, rd = bits(w, 16, 6), bits(w, 10, 6), bits(w, 5, 5), bits(w, 0, 5)
        size = 64 if sf else 32
        if not sf and (immr >= 32 or imms >= 32):
            return None
        if rd == 31:
            return {'rd': 31, 'rn': rn, 'rn_needs_64': False, 'rd_needs_64': False, 'emit': lambda gv, nu: '(void)0;'}

        if opc == 2:  # UBFM
            if imms == size - 1:  # LSR #immr
                rn_n64 = bool(sf)
                rd_n64 = bool(sf and immr < 32)
                def _emit_lsr(gv, nu, _sf=sf, _rd=rd, _rn=rn, _immr=immr):
                    dst = gv(_rd)
                    src = ('0ull' if _rn == 31 else gv(_rn)) if _sf else ('0u' if _rn == 31 else f'(uint32_t){gv(_rn)}')
                    val = src if _immr == 0 else f'({src} >> {_immr})'
                    if _sf and _rd not in nu:
                        return f'{dst} = (uint64_t){val};'
                    return f'{dst} = (uint32_t){val};'
                return {'rd': rd, 'rn': rn, 'rn_needs_64': rn_n64, 'rd_needs_64': rd_n64, 'emit': _emit_lsr}
            if imms + 1 == immr:  # LSL #(size - immr)
                sh = size - immr
                rn_n64 = bool(sf)
                rd_n64 = bool(sf)
                def _emit_lsl(gv, nu, _sf=sf, _rd=rd, _rn=rn, _sh=sh):
                    dst = gv(_rd)
                    src = ('0ull' if _rn == 31 else gv(_rn)) if _sf else ('0u' if _rn == 31 else f'(uint32_t){gv(_rn)}')
                    cast = '(uint64_t)' if _sf else '(uint32_t)'
                    return f'{dst} = {cast}({src} << {_sh});'
                return {'rd': rd, 'rn': rn, 'rn_needs_64': rn_n64, 'rd_needs_64': rd_n64, 'emit': _emit_lsl}
            if imms >= immr:  # UBFX #immr, #(imms - immr + 1)
                width = imms - immr + 1
                rn_n64 = bool(sf and imms >= 32)
                rd_n64 = bool(sf and width > 32)
                def _emit_ubfx(gv, nu, _sf=sf, _rd=rd, _rn=rn, _immr=immr, _imms=imms, _w=width):
                    dst = gv(_rd)
                    use32 = (not _sf) or (_imms < 32)
                    src = ('0u' if _rn == 31 else f'(uint32_t){gv(_rn)}') if use32 else ('0ull' if _rn == 31 else gv(_rn))
                    if _immr == 0 and _w == 8:
                        expr = f'(uint32_t)(uint8_t){src}'
                    elif _immr == 0 and _w == 16:
                        expr = f'(uint32_t)(uint16_t){src}'
                    elif _immr == 0 and _w == 32:
                        expr = f'(uint32_t){src}'
                    else:
                        shifted = src if _immr == 0 else f'({src} >> {_immr})'
                        mask = (1 << _w) - 1
                        mlit = f'0x{mask:x}u' if use32 else hx(mask)
                        expr = f'({shifted} & {mlit})'
                    if _sf and _rd not in nu:
                        return f'{dst} = (uint64_t){expr};'
                    return f'{dst} = (uint32_t){expr};'
                return {'rd': rd, 'rn': rn, 'rn_needs_64': rn_n64, 'rd_needs_64': rd_n64, 'emit': _emit_ubfx}
            # UBFIZ #(size - immr), #(imms + 1)
            sh = size - immr
            width = imms + 1
            rn_n64 = bool(sf and imms >= 32)
            rd_n64 = bool(sf and (sh + width) > 32)
            def _emit_ubfiz(gv, nu, _sf=sf, _rd=rd, _rn=rn, _sh=sh, _imms=imms, _w=width, _rd64=rd_n64):
                dst = gv(_rd)
                mask = (1 << _w) - 1
                if not _sf or not _rd64:
                    src = '0u' if _rn == 31 else f'(uint32_t){gv(_rn)}'
                    expr = f'(({src} & 0x{mask:x}u) << {_sh})'
                    return f'{dst} = {"(uint64_t)" if (_sf and _rd not in nu) else "(uint32_t)"}{expr};'
                src = '0ull' if _rn == 31 else (f'(uint64_t)(uint32_t){gv(_rn)}' if _imms < 32 else gv(_rn))
                return f'{dst} = (uint64_t)(({src} & {hx(mask)}) << {_sh});'
            return {'rd': rd, 'rn': rn, 'rn_needs_64': rn_n64, 'rd_needs_64': rd_n64, 'emit': _emit_ubfiz}

        # opc == 0: SBFM
        if imms == size - 1:  # ASR #immr
            rn_n64 = bool(sf)
            rd_n64 = bool(sf)
            def _emit_asr(gv, nu, _sf=sf, _rd=rd, _rn=rn, _immr=immr):
                dst = gv(_rd)
                if _sf:
                    src = '0ull' if _rn == 31 else gv(_rn)
                    return f'{dst} = (uint64_t)((int64_t){src} >> {_immr});'
                src = '0u' if _rn == 31 else f'(uint32_t){gv(_rn)}'
                return f'{dst} = (uint32_t)((int32_t){src} >> {_immr});'
            return {'rd': rd, 'rn': rn, 'rn_needs_64': rn_n64, 'rd_needs_64': rd_n64, 'emit': _emit_asr}
        if immr == 0 and imms in (7, 15, 31) and (sf or imms < 31):  # SXTB / SXTH / SXTW
            stype = {7: 'int8_t', 15: 'int16_t', 31: 'int32_t'}[imms]
            rn_n64 = False
            rd_n64 = bool(sf)
            def _emit_sxt(gv, nu, _sf=sf, _rd=rd, _rn=rn, _st=stype):
                dst = gv(_rd)
                src = '0u' if _rn == 31 else f'(uint32_t){gv(_rn)}'
                if _sf:
                    return f'{dst} = (uint64_t)(int64_t)({_st}){src};'
                return f'{dst} = (uint32_t)(int32_t)({_st}){src};'
            return {'rd': rd, 'rn': rn, 'rn_needs_64': rn_n64, 'rd_needs_64': rd_n64, 'emit': _emit_sxt}
        if imms >= immr:  # SBFX #immr, #(imms - immr + 1)
            rn_n64 = bool(sf and imms >= 32)
            rd_n64 = bool(sf)
            def _emit_sbfx(gv, nu, _sf=sf, _rd=rd, _rn=rn, _immr=immr, _imms=imms):
                dst = gv(_rd)
                if not _sf:
                    src = '0u' if _rn == 31 else f'(uint32_t){gv(_rn)}'
                    shl = 31 - _imms
                    shr = 32 - (_imms - _immr + 1)
                    s_in = f'({src} << {shl})' if shl else src
                    return f'{dst} = (uint32_t)((int32_t){s_in} >> {shr});'
                if _imms < 32:
                    src = '0u' if _rn == 31 else f'(uint32_t){gv(_rn)}'
                    shl = 31 - _imms
                    shr = 32 - (_imms - _immr + 1)
                    s_in = f'({src} << {shl})' if shl else src
                    return f'{dst} = (uint64_t)(int64_t)((int32_t){s_in} >> {shr});'
                src = '0ull' if _rn == 31 else gv(_rn)
                shl = 63 - _imms
                shr = 64 - (_imms - _immr + 1)
                s_in = f'({src} << {shl})' if shl else src
                return f'{dst} = (uint64_t)((int64_t){s_in} >> {shr});'
            return {'rd': rd, 'rn': rn, 'rn_needs_64': rn_n64, 'rd_needs_64': rd_n64, 'emit': _emit_sbfx}
        # SBFIZ #(size - immr), #(imms + 1)
        sh_out = size - immr
        rn_n64 = bool(sf and imms >= 32)
        rd_n64 = bool(sf)
        def _emit_sbfiz(gv, nu, _sf=sf, _rd=rd, _rn=rn, _imms=imms, _sho=sh_out):
            dst = gv(_rd)
            if not _sf:
                src = '0u' if _rn == 31 else f'(uint32_t){gv(_rn)}'
                sh = 31 - _imms
                se = f'((int32_t)({src} << {sh}) >> {sh})' if sh else f'(int32_t){src}'
                return f'{dst} = (uint32_t)((uint32_t){se} << {_sho});'
            if _imms < 32:
                src = '0u' if _rn == 31 else f'(uint32_t){gv(_rn)}'
                sh = 31 - _imms
                se = f'((int32_t)({src} << {sh}) >> {sh})' if sh else f'(int32_t){src}'
                return f'{dst} = (uint64_t)((uint64_t)(int64_t){se} << {_sho});'
            src = '0ull' if _rn == 31 else gv(_rn)
            sh = 63 - _imms
            se = f'((int64_t)({src} << {sh}) >> {sh})' if sh else f'(int64_t){src}'
            return f'{dst} = (uint64_t)((uint64_t){se} << {_sho});'
        return {'rd': rd, 'rn': rn, 'rn_needs_64': rn_n64, 'rd_needs_64': rd_n64, 'emit': _emit_sbfiz}

    @staticmethod
    def _decode_stp_ldp64(w):
        """Decode 64-bit GPR STP/LDP (opc==2, mode in {1,2,3}) for contiguous stepping chain fusion."""
        if (bits(w, 25, 4) & 0b0101) != 0b0100 or bits(w, 26, 1) != 0 or bits(w, 27, 3) != 0b101:
            return None
        opc, mode, L = bits(w, 30, 2), bits(w, 23, 2), bits(w, 22, 1)
        if opc != 2 or mode not in (1, 2, 3):
            return None
        return {
            'L': L, 'mode': mode, 'off': sext(bits(w, 15, 7), 7) << 3,
            'rt': bits(w, 0, 5), 'rt2': bits(w, 10, 5), 'rn': bits(w, 5, 5),
        }

    @staticmethod
    def _decode_flag_producer(w):
        """Decode fusable NZCV producer instruction. Returns dict or None."""
        # 1. SUBS / ADDS immediate
        if (w & 0x3F800000) == 0x31000000:
            sf, opc, sh = bits(w, 31, 1), bits(w, 30, 1), bits(w, 22, 1)
            rd, rn = bits(w, 0, 5), bits(w, 5, 5)
            imm = bits(w, 10, 12) << (12 if sh else 0)
            a = ('c->sp' if rn == 31 else f'c->x[{rn}]') if sf else ('(uint32_t)c->sp' if rn == 31 else f'(uint32_t)c->x[{rn}]')
            b = hx(imm) if sf else f'0x{imm:x}u'
            return {'kind': 'subs' if opc else 'adds', 'sf': sf, 'rd': rd, 'a': a, 'b': b}
        # 2. ANDS immediate
        if (w & 0x7F800000) == 0x72000000:
            sf, N = bits(w, 31, 1), bits(w, 22, 1)
            if not sf and N:
                return None
            try:
                imm, _ = decode_bit_masks(N, bits(w, 10, 6), bits(w, 16, 6), 64 if sf else 32, True)
            except Unsupported:
                return None
            rd, rn = bits(w, 0, 5), bits(w, 5, 5)
            a = ('0ull' if rn == 31 else f'c->x[{rn}]') if sf else ('0u' if rn == 31 else f'(uint32_t)c->x[{rn}]')
            b = hx(imm) if sf else f'0x{imm:x}u'
            return {'kind': 'ands', 'sf': sf, 'rd': rd, 'a': a, 'b': b, 'inv_b': False}
        # 3. SUBS / ADDS shifted or extended reg
        if (w & 0x3F000000) == 0x2B000000:
            sf, opc = bits(w, 31, 1), bits(w, 30, 1)
            rd, rn, rm = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
            if bits(w, 21, 1) == 0:
                sh, amt = bits(w, 22, 2), bits(w, 10, 6)
                if sh == 3 or (not sf and amt >= 32):
                    return None
                a = ('0ull' if rn == 31 else f'c->x[{rn}]') if sf else ('0u' if rn == 31 else f'(uint32_t)c->x[{rn}]')
                rm_e = ('0ull' if rm == 31 else f'c->x[{rm}]') if sf else ('0u' if rm == 31 else f'(uint32_t)c->x[{rm}]')
                b = shift_expr(sf, rm_e, sh, amt)
            else:
                if bits(w, 22, 2):
                    return None
                option, amt = bits(w, 13, 3), bits(w, 10, 3)
                a = ('c->sp' if rn == 31 else f'c->x[{rn}]') if sf else ('(uint32_t)c->sp' if rn == 31 else f'(uint32_t)c->x[{rn}]')
                b = extend_expr(rm, option, amt)
                if not sf:
                    b = f'(uint32_t)({b})'
            return {'kind': 'subs' if opc else 'adds', 'sf': sf, 'rd': rd, 'a': a, 'b': b}
        # 4. ANDS / BICS shifted reg
        if (w & 0x7F000000) == 0x6A000000:
            sf, sh, N, amt = bits(w, 31, 1), bits(w, 22, 2), bits(w, 21, 1), bits(w, 10, 6)
            if not sf and amt >= 32:
                return None
            rd, rn, rm = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
            a = ('0ull' if rn == 31 else f'c->x[{rn}]') if sf else ('0u' if rn == 31 else f'(uint32_t)c->x[{rn}]')
            rm_e = ('0ull' if rm == 31 else f'c->x[{rm}]') if sf else ('0u' if rm == 31 else f'(uint32_t)c->x[{rm}]')
            b = shift_expr(sf, rm_e, sh, amt)
            return {'kind': 'ands', 'sf': sf, 'rd': rd, 'a': a, 'b': b, 'inv_b': bool(N)}
        # 5. FCMP single (t == 0)
        if (w & 0xFFE0FC07) == 0x1E202000:
            return {'kind': 'fcmp_s', 'rn': bits(w, 5, 5), 'rm': bits(w, 16, 5), 'zero': bits(w, 3, 1)}
        return None

    @staticmethod
    def _decode_flag_consumer(w, pc):
        """Decode fusable NZCV consumer instruction (B.cond, CSEL/CSINC/CSINV/CSNEG, FCSEL)."""
        if (w & 0xFF000010) == 0x54000000:
            cond = bits(w, 0, 4)
            if cond < 14:
                return {'kind': 'bcond', 'cond': cond, 'target': pc + sext(bits(w, 5, 19), 19) * 4}
        if (w & 0x3FE00800) == 0x1A800000:
            cond = bits(w, 12, 4)
            if cond < 14:
                return {
                    'kind': 'csel', 'cond': cond,
                    'sf': bits(w, 31, 1), 'op': bits(w, 30, 1), 'o2': bits(w, 10, 2),
                    'rd': bits(w, 0, 5), 'rn': bits(w, 5, 5), 'rm': bits(w, 16, 5),
                }
        if (w & 0xFF200C00) == 0x1E200C00:
            t = bits(w, 22, 2)
            cond = bits(w, 12, 4)
            if t in (0, 1) and cond < 14:
                return {
                    'kind': 'fcsel', 'cond': cond, 't': t,
                    'rd': bits(w, 0, 5), 'rn': bits(w, 5, 5), 'rm': bits(w, 16, 5),
                }
        return None

    @staticmethod
    def _decode_ccmp(w):
        """Decode CCMP/CCMN (register or immediate) for CMP + CCMP + consumer chain fusion."""
        if (w & 0x3FE00410) != 0x3A400000:
            return None
        cond = bits(w, 12, 4)
        if cond >= 14:
            return None
        sf, op, is_imm = bits(w, 31, 1), bits(w, 30, 1), bits(w, 11, 1)
        rn, nzcv = bits(w, 5, 5), bits(w, 0, 4)
        a = ('0ull' if rn == 31 else f'c->x[{rn}]') if sf else ('0u' if rn == 31 else f'(uint32_t)c->x[{rn}]')
        if is_imm:
            imm5 = bits(w, 16, 5)
            b = hx(imm5) if sf else f'0x{imm5:x}u'
        else:
            rm = bits(w, 16, 5)
            b = ('0ull' if rm == 31 else f'c->x[{rm}]') if sf else ('0u' if rm == 31 else f'(uint32_t)c->x[{rm}]')
        return {
            'kind': 'subs' if op else 'adds',
            'sf': sf, 'rd': 31, 'a': a, 'b': b,
            'cond': cond, 'nzcv': nzcv,
        }

    @staticmethod
    def _eval_nzcv_cond(cond, nzcv4):
        """Evaluate AArch64 condition `cond` (0..13) on a 4-bit immediate NZCV (bit3=N,2=Z,1=C,0=V)."""
        N = (nzcv4 >> 3) & 1
        Z = (nzcv4 >> 2) & 1
        C = (nzcv4 >> 1) & 1
        V = nzcv4 & 1
        base = {
            0: Z == 1,
            2: C == 1,
            4: N == 1,
            6: V == 1,
            8: C == 1 and Z == 0,
            10: N == V,
            12: Z == 0 and N == V,
        }[cond & 14]
        return (not base) if (cond & 1) else base

    def _nzcv_rw(self, w, kind, target=None):
        """Return (reads_nzcv, writes_nzcv) for exact backward NZCV liveness."""
        if kind == 'ret':
            return False, True
        if kind == 'blr':
            return False, True
        if kind == 'bl':
            if target in self.nzcv_in_targets:
                return True, True
            return False, True
        if kind in ('br', 'trap'):
            return True, False
        # Producers / writers
        if (w & 0x3F800000) == 0x31000000:  # ADDS/SUBS imm
            return False, True
        if (w & 0x7F800000) == 0x72000000:  # ANDS imm
            return False, True
        if (w & 0x3F000000) == 0x2B000000:  # ADDS/SUBS reg
            return False, True
        if (w & 0x7F000000) == 0x6A000000:  # ANDS/BICS reg
            return False, True
        if (w & 0xFF20FC07) == 0x1E202000:  # FCMP s/d
            return False, True
        if (w & 0xFFFFFFE0) == 0xD51B4200:  # MSR NZCV
            return False, True
        if (w & 0xFFFFFFE0) == 0xD53B4200:  # MRS NZCV
            return True, False
        if (w & 0x3FE0FC00) == 0x3A000000:  # ADCS/SBCS (reads C, writes NZCV)
            return True, True
        if (w & 0x3FE0FC00) == 0x1A000000:  # ADC/SBC (reads C)
            return True, False
        if (w & 0x3FE00410) == 0x3A400000:  # CCMP/CCMN reg & imm (reads cond, writes NZCV)
            return True, True
        if (w & 0xFF200C00) == 0x1E200400:  # FCCMP s/d (reads cond, writes NZCV)
            return True, True
        if (w & 0xFF000010) == 0x54000000 and bits(w, 0, 4) < 14:  # B.cond
            return True, False
        if (w & 0x3FE00800) == 0x1A800000 and bits(w, 12, 4) < 14:  # CSEL*
            return True, False
        if (w & 0xFF200C00) == 0x1E200C00 and bits(w, 12, 4) < 14:  # FCSEL
            return True, False
        if (w & 0xFFE0001F) == 0xD4000001:  # SVC
            return True, False
        return False, False

    @staticmethod
    def _fused_cond_expr(prod, cond, a_expr, b_expr, r_expr=None):
        """Build exact C boolean expression for (prod, cond), or None if not fusable."""
        pk = prod['kind']
        if pk == 'fcmp_s':
            # Exact AArch64 FCMP condition mapping with NaN (unordered => C=1,V=1,N=0,Z=0)
            return {
                0:  f'({a_expr} == {b_expr})',                                  # EQ: Z
                1:  f'({a_expr} != {b_expr})',                                  # NE: !Z (True on NaN)
                2:  f'(!({a_expr} < {b_expr}))',                                # CS: C (==, >, NaN)
                3:  f'({a_expr} < {b_expr})',                                   # CC: !C (< only)
                4:  f'({a_expr} < {b_expr})',                                   # MI: N (< only)
                5:  f'(!({a_expr} < {b_expr}))',                                # PL: !N (==, >, NaN)
                6:  f'(({a_expr} != {a_expr}) || ({b_expr} != {b_expr}))',      # VS: V (unordered)
                7:  f'(({a_expr} == {a_expr}) && ({b_expr} == {b_expr}))',      # VC: !V (ordered)
                8:  f'(!({a_expr} <= {b_expr}))',                               # HI: C&&!Z (>, NaN)
                9:  f'({a_expr} <= {b_expr})',                                  # LS: !C||Z (<= only)
                10: f'({a_expr} >= {b_expr})',                                  # GE: N==V (>= only)
                11: f'(!({a_expr} >= {b_expr}))',                               # LT: N!=V (<, NaN)
                12: f'({a_expr} > {b_expr})',                                   # GT: !Z&&N==V (> only)
                13: f'(!({a_expr} > {b_expr}))',                                # LE: Z||N!=V (<=, NaN)
            }.get(cond)
        sz = 64 if prod['sf'] else 32
        st = f'int{sz}_t'
        ut = f'uint{sz}_t'
        z = '0ull' if prod['sf'] else '0u'
        if pk == 'subs':
            if cond in (6, 7):  # VS/VC rare; keep helper
                return None
            return {
                0:  f'({a_expr} == {b_expr})',
                1:  f'({a_expr} != {b_expr})',
                2:  f'({a_expr} >= {b_expr})',
                3:  f'({a_expr} < {b_expr})',
                4:  f'(({st})({r_expr if r_expr else f"({ut})({a_expr} - {b_expr})"}) < 0)',
                5:  f'(({st})({r_expr if r_expr else f"({ut})({a_expr} - {b_expr})"}) >= 0)',
                8:  f'({a_expr} > {b_expr})',
                9:  f'({a_expr} <= {b_expr})',
                10: f'(({st}){a_expr} >= ({st}){b_expr})',
                11: f'(({st}){a_expr} < ({st}){b_expr})',
                12: f'(({st}){a_expr} > ({st}){b_expr})',
                13: f'(({st}){a_expr} <= ({st}){b_expr})',
            }.get(cond)
        if pk == 'adds':
            if cond in (6, 7, 10, 11, 12, 13):  # signed overflow/signed cmp on ADDS: keep helper
                return None
            re_ = r_expr if r_expr else f'({ut})({a_expr} + {b_expr})'
            return {
                0: f'({re_} == {z})',
                1: f'({re_} != {z})',
                2: f'({re_} < {a_expr})',
                3: f'({re_} >= {a_expr})',
                4: f'(({st}){re_} < 0)',
                5: f'(({st}){re_} >= 0)',
                8: f'({re_} < {a_expr} && {re_} != {z})',
                9: f'(!({re_} < {a_expr} && {re_} != {z}))',
            }.get(cond)
        if pk == 'ands':
            if cond in (2, 3, 6, 7, 8, 9):
                return None
            re_ = r_expr if r_expr else f'({ut})({a_expr} & {b_expr})'
            return {
                0:  f'({re_} == {z})',
                1:  f'({re_} != {z})',
                4:  f'(({st}){re_} < 0)',
                5:  f'(({st}){re_} >= 0)',
                10: f'(({st}){re_} >= 0)',
                11: f'(({st}){re_} < 0)',
                12: f'(({st}){re_} > 0)',
                13: f'(({st}){re_} <= 0)',
            }.get(cond)
        return None

    @staticmethod
    def _decode_scalar_f32(w, pc):
        """Decode pure scalar f32 instruction for native-BE `float _s0.._s31` promotion.
        Returns a descriptor dict or None (meaning canonical / non-scalar-f32).
        """
        op0 = bits(w, 25, 4)
        # 1. FP/SIMD loads & stores
        if (op0 & 0b0101) == 0b0100 and bits(w, 26, 1) == 1:
            rt = bits(w, 0, 5)
            # Literal LDR St (scale 2: opc == 0)
            if bits(w, 27, 3) == 0b011 and bits(w, 24, 2) == 0:
                opc = bits(w, 30, 2)
                if opc == 0:
                    addr = (pc + sext(bits(w, 5, 19), 19) * 4) & 0xFFFFFFFF
                    return {'op': 'f32_ld_lit', 'rt': rt, 'addr': addr, 's_read': (), 's_write': (rt,)}
                return {'op': 'canon_v_w', 'v_write': (rt,)}
            # Pair LDP/STP St/Dt/Qt
            if bits(w, 27, 3) == 0b101:
                opc, mode, L = bits(w, 30, 2), bits(w, 23, 2), bits(w, 22, 1)
                imm7_raw, rt2, rn = bits(w, 15, 7), bits(w, 10, 5), bits(w, 5, 5)
                if opc == 0:  # 32-bit float pair!
                    return {
                        'op': 'f32_ldp' if L else 'f32_stp',
                        'rt': rt, 'rt2': rt2, 'rn': rn, 'mode': mode, 'imm7': imm7_raw,
                        's_read': () if L else (rt, rt2), 's_write': (rt, rt2) if L else (),
                    }
                if opc in (1, 2):  # 64-bit / 128-bit pair (e.g. callee-save d8..d15!)
                    return {'op': 'canon_v_w' if L else 'canon_v_r',
                            'v_write': (rt, rt2) if L else (), 'v_read': () if L else (rt, rt2)}
                return None
            # Single reg LDR/STR Bt/Ht/St/Dt/Qt
            if bits(w, 27, 3) == 0b111:
                size, opc, rn = bits(w, 30, 2), bits(w, 22, 2), bits(w, 5, 5)
                scale = 4 if (opc & 2) else size
                L = opc & 1
                if (opc & 2) and size:
                    return None
                if scale == 2:
                    if bits(w, 24, 2) == 1:  # uimm
                        off = bits(w, 10, 12) << 2
                        return {
                            'op': 'f32_ld_u' if L else 'f32_st_u',
                            'rt': rt, 'rn': rn, 'off': off,
                            's_read': () if L else (rt,), 's_write': (rt,) if L else (),
                        }
                    if bits(w, 24, 2) == 0:
                        kind = bits(w, 10, 2)
                        if bits(w, 21, 1):
                            if kind == 2 and bits(w, 13, 3) in (2, 3, 6, 7):
                                return {
                                    'op': 'f32_ld_x' if L else 'f32_st_x',
                                    'rt': rt, 'rn': rn, 'rm': bits(w, 16, 5),
                                    'option': bits(w, 13, 3), 'S': bits(w, 12, 1),
                                    's_read': () if L else (rt,), 's_write': (rt,) if L else (),
                                }
                            return None
                        if kind != 2:
                            return {
                                'op': 'f32_ld_s' if L else 'f32_st_s',
                                'rt': rt, 'rn': rn, 'kind': kind, 'imm9': bits(w, 12, 9),
                                's_read': () if L else (rt,), 's_write': (rt,) if L else (),
                            }
                        return None
                else:
                    return {'op': 'canon_v_w' if L else 'canon_v_r',
                            'v_write': (rt,) if L else (), 'v_read': () if L else (rt,)}
            return None

        # 2. MOV Vd.16B, Vn.16B (ORR Vd.16B, Vn.16B, Vn.16B)
        if (w & 0xFFE0FC00) == 0x4EA01C00 and bits(w, 5, 5) == bits(w, 16, 5):
            d, n = bits(w, 0, 5), bits(w, 5, 5)
            return {'op': 'v_mov128', 'd': d, 'n': n}

        # 2a. MOVI Dd/Vd, #0 (128-bit zeroing — hot_v_setf32(c, d, 0.0f) zeroes all 128 bits!)
        if (w & 0xFFFFFFE0) in (0x2F00E400, 0x0F000400, 0x4F000400, 0x6F00E400,
                                0x0F00E400, 0x4F00E400, 0x0F008400, 0x4F008400):
            d = bits(w, 0, 5)
            return {'op': 'f32_imm', 'd': d, 'val': 0, 's_read': (), 's_write': (d,)}

        # 2b. AdvSIMD scalar indexed FP (FMUL/FMLA/FMLS Sd, Sn, Vm.S[idx], u==0), DUP Sd, Vn.S[idx],
        #     scalar SCVTF/UCVTF Sd, Sn, & scalar FCVTZS/FCVTZU Sd, Sn (rm==3)
        if (w & 0xDFFFFC00) == 0x5E21D800:
            d, n = bits(w, 0, 5), bits(w, 5, 5)
            return {'op': 'f32_scalar_fromint', 'uns': bits(w, 29, 1), 'd': d, 'n': n,
                    's_read': (), 's_write': (d,), 'v_read': (n,)}
        if (w & 0xDFFFFC00) == 0x5EA1B800:
            d, n = bits(w, 0, 5), bits(w, 5, 5)
            return {'op': 'f32_scalar_toint', 'uns': bits(w, 29, 1), 'd': d, 'n': n,
                    's_read': (n,), 's_write': (), 'v_write': (d,)}
        if (op0 & 0b0111) == 0b0111:
            op0_hi, op1, op2, op3 = bits(w, 28, 4), bits(w, 23, 2), bits(w, 19, 4), bits(w, 10, 9)
            if (op0_hi & 0b1101) == 0b0101:  # AdvSIMD scalar
                # DUP Sd, Vn.S[idx] (sz==2)
                if op1 == 0 and not (op2 & 0b1100) and (op3 & 0b000100001) == 1:
                    if not bits(w, 29, 1) and not bits(w, 11, 4):
                        imm5 = bits(w, 16, 5)
                        if (imm5 & 7) == 4:
                            return {'op': 'f32_scalar_dup', 'd': bits(w, 0, 5), 'n': bits(w, 5, 5), 'idx': imm5 >> 3,
                                    's_read': (), 's_write': (bits(w, 0, 5),), 'v_read': (bits(w, 5, 5),)}
                # FMUL/FMLA/FMLS Sd, Sn, Vm.S[idx] (sz==2, U==0)
                if (op1 & 2) and not (op3 & 1):
                    U, sz, opc = bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 4)
                    if sz == 2 and U == 0 and opc in (1, 5, 9):
                        L, M, rm, H = bits(w, 21, 1), bits(w, 20, 1), bits(w, 16, 4), bits(w, 11, 1)
                        d, n, m = bits(w, 0, 5), bits(w, 5, 5), (M << 4) | rm
                        idx = (H << 1) | L
                        sr = (n,) if opc == 9 else (d, n)
                        return {'op': 'f32_scalar_idx', 'opc': opc, 'd': d, 'n': n, 'm': m, 'idx': idx,
                                's_read': sr, 's_write': (d,), 'v_read': (m,)}
            elif (op0_hi & 0b1011) == 0 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 0:  # TBL / TBX
                d, n, m, ln, op_t = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 13, 2), bits(w, 12, 1)
                vr = tuple(((n + k) & 31) for k in range(ln + 1)) + (m,) + ((d,) if op_t else ())
                return {'op': 'canon_v_rw', 'v_read': vr, 'v_write': (d,)}
            elif (op0_hi & 0b1011) == 0 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 2:  # PERMUTE
                d, n, m = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
                return {'op': 'canon_v_rw', 'v_read': (n, m), 'v_write': (d,)}
            elif (op0_hi & 0b1011) == 0b0010 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100001) == 0:  # EXT
                d, n, m = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
                return {'op': 'canon_v_rw', 'v_read': (n, m), 'v_write': (d,)}
            elif (op0_hi & 0b1001) == 0:  # AdvSIMD vector (exact v_read/v_write so unrelated _s regs aren't flushed!)
                d, n = bits(w, 0, 5), bits(w, 5, 5)
                if op1 == 0 and not (op2 & 0b1100) and (op3 & 0b000100001) == 1:  # copy (INS/DUP/UMOV/SMOV)
                    op_b, imm4 = bits(w, 29, 1), bits(w, 11, 4)
                    if op_b:
                        return {'op': 'canon_v_rw', 'v_read': (d, n), 'v_write': (d,)}
                    if imm4 == 0:  # DUP elem
                        return {'op': 'canon_v_rw', 'v_read': (n,), 'v_write': (d,)}
                    if imm4 == 1:  # DUP gen
                        return {'op': 'canon_v_w', 'v_read': (), 'v_write': (d,)}
                    if imm4 == 3:  # INS gen
                        return {'op': 'canon_v_rw', 'v_read': (d,), 'v_write': (d,)}
                    if imm4 in (5, 7):  # SMOV / UMOV
                        return {'op': 'canon_v_r', 'v_read': (n,), 'v_write': ()}
                if op1 == 2 and op2 == 0 and (op3 & 1):  # modimm (MOVI/MVNI/ORRI/BICI)
                    c4 = bits(w, 12, 4)
                    if c4 < 12 and (c4 & 1):
                        return {'op': 'canon_v_rw', 'v_read': (d,), 'v_write': (d,)}
                    return {'op': 'canon_v_w', 'v_write': (d,), 'v_read': ()}
                if not (op1 & 2) and (op2 & 7) == 4 and (op3 & 0b110000011) == 0b10:  # misc2 (FABS/FNEG/FSQRT/NOT/REV64/...)
                    opc_m = bits(w, 12, 5)
                    reads_d = (opc_m == 6) or (opc_m in (0b10010, 0b10100, 0b10110) and bits(w, 30, 1))
                    return {'op': 'canon_v_rw', 'v_read': (d, n) if reads_d else (n,), 'v_write': (d,)}
                if not (op1 & 2) and (op2 & 7) == 6 and (op3 & 0b110000011) == 0b10:  # across
                    return {'op': 'canon_v_rw', 'v_read': (n,), 'v_write': (d,)}
                if op1 == 2 and op2 and (op3 & 1):  # shift_imm
                    opc_s = bits(w, 11, 5)
                    reads_d = opc_s in (2, 6, 8, 10) or (0b10000 <= opc_s <= 0b10011 and bits(w, 30, 1))
                    return {'op': 'canon_v_rw', 'v_read': (d, n) if reads_d else (n,), 'v_write': (d,)}
                if not (op1 & 2) and (op2 & 4) and (op3 & 1):  # three_same
                    m = bits(w, 16, 5)
                    U, opc = bits(w, 29, 1), bits(w, 11, 5)
                    reads_d = (opc in (15, 18)) or (opc == 3 and U == 1 and bits(w, 22, 2) >= 1) or (U == 0 and opc == 0b11001)
                    return {'op': 'canon_v_rw', 'v_read': (d, n, m) if reads_d else (n, m), 'v_write': (d,)}
                if (op1 & 2) and not (op3 & 1):  # indexed vector
                    opc, sz = bits(w, 12, 4), bits(w, 22, 2)
                    if sz in (1, 2, 3):
                        m = bits(w, 16, 4) if sz == 1 else ((bits(w, 20, 1) << 4) | bits(w, 16, 4))
                        reads_d = opc in (0, 1, 2, 3, 4, 5, 6, 7)
                        return {'op': 'canon_v_rw', 'v_read': (d, n, m) if reads_d else (n, m), 'v_write': (d,)}

        # 3. Scalar FP data processing (t == 0)
        if (op0 & 0b0111) == 0b0111 and (bits(w, 28, 4) & 0b0101) == 0b0001:
            if bits(w, 29, 1):
                return None
            op1, op2, op3 = bits(w, 23, 2), bits(w, 19, 4), bits(w, 10, 9)
            t = bits(w, 22, 2)
            # FP DP3: FMADD / FMSUB / FNMADD / FNMSUB (t == 0)
            if (op1 & 2) and not bits(w, 31, 1) and t == 0:
                o1, o0 = bits(w, 21, 1), bits(w, 15, 1)
                d, n, m, a = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 10, 5)
                return {'op': 'f32_fma', 'na': o1, 'nn': o1 ^ o0, 'd': d, 'n': n, 'm': m, 'a': a,
                        's_read': (n, m, a), 's_write': (d,)}
            if not (op1 & 2) and (op2 & 4):
                # FP INT (FMOV GPR<->S, SCVTF/UCVTF, FCVT* to int)
                if (op3 & 0b111111) == 0 and t == 0:
                    sf, rmode, opc, n, d = bits(w, 31, 1), bits(w, 19, 2), bits(w, 16, 3), bits(w, 5, 5), bits(w, 0, 5)
                    if opc == 6 and not sf and not rmode:  # FMOV Wd, Sn
                        return {'op': 'f32_to_gpr', 'd': d, 'n': n, 's_read': (n,), 's_write': ()}
                    if opc == 7 and not sf and not rmode:  # FMOV Sd, Wn
                        return {'op': 'f32_from_gpr', 'd': d, 'n': n, 's_read': (), 's_write': (d,)}
                    if opc in (2, 3) and not rmode:  # SCVTF/UCVTF Sd, Wn/Xn
                        return {'op': 'f32_fromint', 'sf': sf, 'uns': opc & 1, 'd': d, 'n': n,
                                's_read': (), 's_write': (d,)}
                    if opc in (0, 1, 4, 5):
                        if opc in (4, 5) and rmode:
                            return None
                        rm = 4 if opc in (4, 5) else rmode
                        return {'op': 'f32_toint', 'sf': sf, 'uns': opc & 1, 'rm': rm, 'd': d, 'n': n,
                                's_read': (n,), 's_write': ()}
                    return None
                if bits(w, 31, 1):
                    return None
                # FP DP1 (FMOV/FABS/FNEG/FSQRT, FCVT S<->D)
                if (op3 & 0b11111) == 0b10000:
                    opc, d, n = bits(w, 15, 6), bits(w, 0, 5), bits(w, 5, 5)
                    if t == 0 and opc in (0, 1, 2, 3):
                        return {'op': 'f32_dp1', 'opc': opc, 'd': d, 'n': n, 's_read': (n,), 's_write': (d,)}
                    if t == 0 and opc == 5:  # FCVT Dd, Sn
                        return {'op': 'f32_s2d', 'd': d, 'n': n, 's_read': (n,), 's_write': (), 'v_write': (d,)}
                    if t == 1 and opc == 4:  # FCVT Sd, Dn
                        return {'op': 'f32_d2s', 'd': d, 'n': n, 's_read': (), 's_write': (d,), 'v_read': (n,)}
                    return None
                # FP CMP (t == 0)
                if (op3 & 0b1111) == 0b1000 and t == 0 and not bits(w, 14, 2) and not bits(w, 0, 3):
                    n, m, zero = bits(w, 5, 5), bits(w, 16, 5), bits(w, 3, 1)
                    return {'op': 'f32_cmp', 'n': n, 'm': m, 'zero': zero,
                            's_read': (n,) if zero else (n, m), 's_write': ()}
                # FP IMM (t == 0)
                if (op3 & 0b111) == 0b100 and t == 0 and not bits(w, 5, 5):
                    imm8, d = bits(w, 13, 8), bits(w, 0, 5)
                    val = vfp_expand_imm(imm8, 32)
                    return {'op': 'f32_imm', 'd': d, 'val': val, 's_read': (), 's_write': (d,)}
                # FP DP2 (t == 0)
                if (op3 & 3) == 2 and t == 0:
                    opc, d, n, m = bits(w, 12, 4), bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
                    if opc <= 8:
                        return {'op': 'f32_dp2', 'opc': opc, 'd': d, 'n': n, 'm': m,
                                's_read': (n, m), 's_write': (d,)}
                    return None
                # FP CSEL (t == 0)
                if (op3 & 3) == 3 and t == 0:
                    d, n, m, cnd = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 12, 4)
                    return {'op': 'f32_csel', 'd': d, 'n': n, 'm': m, 'cond': cnd,
                            's_read': (n, m), 's_write': (d,)}
        return None

    @staticmethod
    def _touches_v_regs(w, ins_code):
        """True if instruction accesses any V/FP register."""
        op0 = bits(w, 25, 4)
        if (op0 & 0b0111) == 0b0111:
            return True
        if (op0 & 0b0101) == 0b0100 and bits(w, 26, 1) == 1:
            return True
        return 'c->v[' in ins_code

    # ------------------------------------------------------------ A5 Paired-Singles Superblock Lowering

    def _extract_rodata_tbl_swizzles(self, bb_pcs, adrp_fused):
        """Per-BB .rodata 16-byte TBL mask tracker -> folds 32-bit lane permutes to exact lane tuples.
        Returns (rodata_tbl_swizzle, rodata_mask_ld_pcs) where:
          rodata_tbl_swizzle[pc] = (d, n, ln, m, mask_pc, lanes_4)
          rodata_mask_ld_pcs     = {ld_pc: rt} for .rodata LDR Qt loads used as TBL masks
        """
        ro_lo = self.base + self.nso.rodata[0]
        ro_hi = ro_lo + self.nso.rodata[1]
        img = self.nso.image
        rodata_tbl = {}
        mask_lds = {}
        for pcs in bb_pcs:
            gpr_c = {}    # r -> exact 64-bit guest VA
            v_mask = {}   # vt -> (ld_pc, 16-byte bytes)
            for pc in pcs:
                if pc in adrp_fused:
                    fk, rd_a, val_a = adrp_fused[pc]
                    if fk == 'add':
                        gpr_c[rd_a] = val_a
                    else:
                        gpr_c.pop(rd_a, None)
                    continue
                w = self.word(pc)
                op0 = bits(w, 25, 4)
                # Track ADRP / ADR / ADD Xd, Xn, #imm12
                if (w & 0x9F000000) == 0x90000000:  # ADRP
                    rd_a = w & 31
                    if rd_a < 31:
                        imm_a = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
                        gpr_c[rd_a] = ((pc & ~0xFFF) + (imm_a << 12)) & 0xFFFFFFFFFFFFFFFF
                    continue
                if (w & 0x9F000000) == 0x10000000:  # ADR
                    rd_a = w & 31
                    if rd_a < 31:
                        imm_a = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
                        gpr_c[rd_a] = (pc + imm_a) & 0xFFFFFFFFFFFFFFFF
                    continue
                if (w & 0xFF800000) == 0x91000000:  # ADD Xd, Xn/SP, #imm12
                    rd_a, rn_a = w & 31, bits(w, 5, 5)
                    if rd_a < 31:
                        if rn_a in gpr_c:
                            off = bits(w, 10, 12) << (12 if bits(w, 22, 1) else 0)
                            gpr_c[rd_a] = (gpr_c[rn_a] + off) & 0xFFFFFFFFFFFFFFFF
                        else:
                            gpr_c.pop(rd_a, None)
                    continue
                # LDR Qt from .rodata (uimm, simm9, or literal)
                ea_q = None
                rt_q = None
                if (w & 0xFFC00000) == 0x3DC00000:  # LDR Qt, [Xn, #uimm]
                    rn_q, rt_q = bits(w, 5, 5), w & 31
                    if rn_q in gpr_c:
                        ea_q = gpr_c[rn_q] + (bits(w, 10, 12) << 4)
                elif (w & 0xFFE00C00) == 0x3C400000:  # LDUR Qt, [Xn, #simm9]
                    rn_q, rt_q = bits(w, 5, 5), w & 31
                    if rn_q in gpr_c:
                        ea_q = gpr_c[rn_q] + sext(bits(w, 12, 9), 9)
                elif (w & 0xFF000000) == 0x9C000000:  # LDR Qt, literal
                    rt_q = w & 31
                    ea_q = (pc + sext(bits(w, 5, 19), 19) * 4) & 0xFFFFFFFFFFFFFFFF
                if rt_q is not None:
                    if ea_q is not None and ro_lo <= ea_q and ea_q + 16 <= ro_hi:
                        off_ro = ea_q - self.base
                        v_mask[rt_q] = (pc, bytes(img[off_ro:off_ro + 16]))
                    else:
                        v_mask.pop(rt_q, None)
                    continue
                # MOV Vd.16B, Vn.16B propagates known mask
                if (w & 0xFFE0FC00) == 0x4EA01C00 and bits(w, 5, 5) == bits(w, 16, 5):
                    d_m, n_m = w & 31, bits(w, 5, 5)
                    if n_m in v_mask:
                        v_mask[d_m] = v_mask[n_m]
                    else:
                        v_mask.pop(d_m, None)
                    continue
                # TBL Vd.16B, {Vn.16B[, Vn+1.16B]}, Vm.16B (Q==1, op==0, ln in (0, 1))
                if (op0 & 0b0111) == 0b0111:
                    op0_hi, op1, op2, op3 = bits(w, 28, 4), bits(w, 23, 2), bits(w, 19, 4), bits(w, 10, 9)
                    if (op0_hi & 0b1011) == 0 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 0:
                        Q, m_r, ln, op_t, n_r, d_r = (bits(w, 30, 1), bits(w, 16, 5), bits(w, 13, 2),
                                                      bits(w, 12, 1), bits(w, 5, 5), bits(w, 0, 5))
                        if Q == 1 and op_t == 0 and ln in (0, 1) and bits(w, 22, 2) == 0 and m_r in v_mask:
                            mask_pc, mb = v_mask[m_r]
                            max_b = 16 * (ln + 1)
                            lanes_4 = []
                            ok = True
                            for j in range(4):
                                b0, b1, b2, b3 = mb[4 * j], mb[4 * j + 1], mb[4 * j + 2], mb[4 * j + 3]
                                if b0 >= max_b and b1 >= max_b and b2 >= max_b and b3 >= max_b:
                                    lanes_4.append(('zero', 0))
                                elif (b0 & 3) == 0 and b0 < max_b and b1 == b0 + 1 and b2 == b0 + 2 and b3 == b0 + 3:
                                    lanes_4.append(('lane', (n_r + (b0 >> 4)) & 31, (b0 >> 2) & 3))
                                else:
                                    ok = False
                                    break
                            if ok:
                                rodata_tbl[pc] = (d_r, n_r, ln, m_r, mask_pc, tuple(lanes_4))
                                mask_lds[mask_pc] = m_r
                        v_mask.pop(d_r, None)
                        continue
                # Invalidate written GPRs / V-regs conservatively
                ins_t = self.lift(pc, turbo_mem=True)
                if ins_t.kind in ('bl', 'blr') or (ins_t.kind == 'op' and 'rt_svc(' in ins_t.code):
                    gpr_c.clear()
                    v_mask.clear()
                else:
                    if ins_t.kind == 'op':
                        _, w_g = self._gpr_rw_from_code(ins_t.code)
                        for rg in w_g:
                            gpr_c.pop(rg, None)
                    df_t = self._decode_scalar_f32(w, pc)
                    if df_t is not None:
                        for rv in df_t.get('s_write', ()) + df_t.get('v_write', ()):
                            v_mask.pop(rv, None)
                    elif self._touches_v_regs(w, ins_t.code):
                        v_mask.clear()
        return rodata_tbl, mask_lds

    @staticmethod
    def _emit_folded_tbl_c(info):
        """Emit fast zero-swap 4-word integer swizzle for a .rodata-folded TBL (host & outside PS superblocks)."""
        d, _n, _ln, _m, _mpc, lanes_4 = info
        stmts = []
        for j, sp in enumerate(lanes_4):
            if sp[0] == 'zero':
                stmts.append(f'uint32_t _t{j} = 0u;')
            else:
                stmts.append(f'uint32_t _t{j} = *(const acnh_u32u *)(c->v[{sp[1]}].b + {sp[2] * 4}u);')
        for j in range(4):
            stmts.append(f'*(acnh_u32u *)(c->v[{d}].b + {j * 4}u) = _t{j};')
        return '{ ' + ' '.join(stmts) + ' }'

    @staticmethod
    def _decode_ps_vec_op(w, pc, rodata_tbl_swizzle=None):
        """Decode a single-precision vector op eligible for PPC750CL Paired-Singles superblock lowering.
        Returns a descriptor dict or None. `core=True` counts toward >=2 core vector FP ops threshold.
        """
        op0 = bits(w, 25, 4)
        if (op0 & 0b0111) != 0b0111:
            return None
        # Folded .rodata TBL (Q==1)
        if rodata_tbl_swizzle is not None and pc in rodata_tbl_swizzle:
            d, _n, _ln, _m, _mpc, lanes_4 = rodata_tbl_swizzle[pc]
            reads = tuple(sorted({sp[1] for sp in lanes_4 if sp[0] == 'lane'}))
            return {'op': 'swizzle', 'core': False, 'q': 1, 'd': d, 'reads': reads, 'lanes': lanes_4}
        # MOVI Vd/Dd, #0
        if (w & 0xFFFFFFE0) in (0x2F00E400, 0x0F000400, 0x4F000400, 0x6F00E400,
                                0x0F00E400, 0x4F00E400, 0x0F008400, 0x4F008400):
            d = bits(w, 0, 5)
            return {'op': 'zero', 'core': False, 'q': 1, 'd': d, 'reads': ()}
        op0_hi, op1, op2, op3 = bits(w, 28, 4), bits(w, 23, 2), bits(w, 19, 4), bits(w, 10, 9)
        # PERMUTE: ZIP1/2, UZP1/2, TRN1/2 .2S/.4S (sz==2)
        if (op0_hi & 0b1011) == 0 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 2:
            Q, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 22, 2), bits(w, 16, 5),
                                   bits(w, 12, 3), bits(w, 5, 5), bits(w, 0, 5))
            if sz == 2 and opc in (1, 2, 3, 5, 6, 7):
                part, kind = opc >> 2, opc & 3
                if Q:
                    lmap = {
                        (1, 0): (('lane', n, 0), ('lane', n, 2), ('lane', m, 0), ('lane', m, 2)),
                        (1, 1): (('lane', n, 1), ('lane', n, 3), ('lane', m, 1), ('lane', m, 3)),
                        (2, 0): (('lane', n, 0), ('lane', m, 0), ('lane', n, 2), ('lane', m, 2)),
                        (2, 1): (('lane', n, 1), ('lane', m, 1), ('lane', n, 3), ('lane', m, 3)),
                        (3, 0): (('lane', n, 0), ('lane', m, 0), ('lane', n, 1), ('lane', m, 1)),
                        (3, 1): (('lane', n, 2), ('lane', m, 2), ('lane', n, 3), ('lane', m, 3)),
                    }[(kind, part)]
                else:
                    lmap = {
                        (1, 0): (('lane', n, 0), ('lane', m, 0)),
                        (1, 1): (('lane', n, 1), ('lane', m, 1)),
                        (2, 0): (('lane', n, 0), ('lane', m, 0)),
                        (2, 1): (('lane', n, 1), ('lane', m, 1)),
                        (3, 0): (('lane', n, 0), ('lane', m, 0)),
                        (3, 1): (('lane', n, 1), ('lane', m, 1)),
                    }[(kind, part)]
                return {'op': 'swizzle', 'core': False, 'q': Q, 'd': d, 'reads': tuple(sorted({n, m})), 'lanes': lmap}
            return None
        # EXT .8B/.16B with 4-byte aligned imm4
        if (op0_hi & 0b1011) == 0b0010 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100001) == 0:
            Q, m, imm4, n, d = bits(w, 30, 1), bits(w, 16, 5), bits(w, 11, 4), bits(w, 5, 5), bits(w, 0, 5)
            if bits(w, 22, 2) == 0 and (imm4 & 3) == 0 and (Q or imm4 < 8):
                nl = 4 if Q else 2
                sh = imm4 >> 2
                src_seq = [('lane', n, i) for i in range(nl)] + [('lane', m, i) for i in range(nl)]
                lmap = tuple(src_seq[sh:sh + nl])
                reads = tuple(sorted({sp[1] for sp in lmap}))
                return {'op': 'swizzle', 'core': False, 'q': Q, 'd': d, 'reads': reads, 'lanes': lmap}
            return None
        if (op0_hi & 0b1001) != 0:
            return None
        # AdvSIMD vector: copy (DUP elem .S, INS elem .S/.D)
        if op1 == 0 and not (op2 & 0b1100) and (op3 & 0b000100001) == 1:
            Q, op_b, imm5, imm4, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 16, 5),
                                         bits(w, 11, 4), bits(w, 5, 5), bits(w, 0, 5))
            if not (imm5 & 15):
                return None
            sz = (imm5 & -imm5).bit_length() - 1
            idx = imm5 >> (sz + 1)
            if op_b and Q and sz == 2:  # INS Vd.S[idx], Vn.S[idx2]
                idx2 = imm4 >> 2
                lmap = tuple(('lane', n, idx2) if j == idx else ('lane', d, j) for j in range(4))
                return {'op': 'swizzle', 'core': False, 'q': 1, 'd': d, 'reads': tuple(sorted({d, n})), 'lanes': lmap}
            if op_b and Q and sz == 3:  # INS Vd.D[idx], Vn.D[idx2]
                idx2 = imm4 >> 3
                lmap = tuple(('lane', n, idx2 * 2 + (j & 1)) if (j >> 1) == idx else ('lane', d, j) for j in range(4))
                return {'op': 'swizzle', 'core': False, 'q': 1, 'd': d, 'reads': tuple(sorted({d, n})), 'lanes': lmap}
            if not op_b and imm4 == 0 and sz == 2:  # DUP Vd.{2S,4S}, Vn.S[idx]
                nl = 4 if Q else 2
                lmap = tuple(('lane', n, idx) for _ in range(nl))
                return {'op': 'swizzle', 'core': False, 'q': Q, 'd': d, 'reads': (n,), 'lanes': lmap}
            return None
        # AdvSIMD vector: misc2_fp (FABS/FNEG, FRECPE/FRSQRTE .2S/.4S)
        if not (op1 & 2) and (op2 & 7) == 4 and (op3 & 0b110000011) == 0b10:
            Q, U, a_, sz, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 23, 1), bits(w, 22, 1),
                                       bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5))
            if not sz and a_:
                if opc == 0b01111:
                    return {'op': 'fneg' if U else 'fabs', 'core': False, 'q': Q, 'd': d, 'n': n, 'reads': (n,)}
                if opc == 0b11101:
                    return {'op': 'rsqrte' if U else 'recpe', 'core': True, 'q': Q, 'd': d, 'n': n, 'reads': (n,)}
            return None
        # AdvSIMD vector: three_same (MOV, FADD, FSUB, FMUL, FMLA, FMLS, FADDP, FRSQRTS, FRECPS)
        if not (op1 & 2) and (op2 & 4) and (op3 & 1):
            Q, U, a_, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 23, 1), bits(w, 22, 1),
                                          bits(w, 16, 5), bits(w, 11, 5), bits(w, 5, 5), bits(w, 0, 5))
            if opc == 3 and U == 0 and bits(w, 22, 2) == 2 and n == m:  # MOV Vd.{8B,16B}, Vn.{8B,16B}
                nl = 4 if Q else 2
                lmap = tuple(('lane', n, j) for j in range(nl))
                return {'op': 'swizzle', 'core': False, 'q': Q, 'd': d, 'reads': (n,), 'lanes': lmap}
            if opc >= 0b11000 and not sz:
                if U == 0 and opc == 0b11001:  # FMLA / FMLS
                    return {'op': 'fmls' if a_ else 'fmla', 'core': True, 'q': Q, 'd': d, 'n': n, 'm': m,
                            'reads': tuple(sorted({d, n, m}))}
                k_fp = (U, a_, opc)
                m_fp = {
                    (0, 0, 0b11010): 'fadd',
                    (0, 1, 0b11010): 'fsub',
                    (1, 0, 0b11011): 'fmul',
                    (1, 0, 0b11010): 'faddp',
                    (0, 1, 0b11111): 'rsqrts',
                    (0, 0, 0b11111): 'recps',
                }.get(k_fp)
                if m_fp is not None:
                    return {'op': m_fp, 'core': True, 'q': Q, 'd': d, 'n': n, 'm': m,
                            'reads': tuple(sorted({n, m}))}
            return None
        # AdvSIMD vector: indexed FP (FMUL/FMLA/FMLS by element .2S/.4S, sz==2, U==0)
        if (op1 & 2) and not (op3 & 1):
            Q, U, sz, L, M, rm, opc, H, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2),
                                                bits(w, 21, 1), bits(w, 20, 1), bits(w, 16, 4),
                                                bits(w, 12, 4), bits(w, 11, 1), bits(w, 5, 5), bits(w, 0, 5))
            if sz == 2 and U == 0 and opc in (1, 5, 9):
                m = (M << 4) | rm
                idx = (H << 1) | L
                op_name = {9: 'fmul_idx', 1: 'fmla_idx', 5: 'fmls_idx'}[opc]
                reads = tuple(sorted({n, m})) if opc == 9 else tuple(sorted({d, n, m}))
                return {'op': op_name, 'core': True, 'q': Q, 'd': d, 'n': n, 'm': m, 'idx': idx, 'reads': reads}
        return None

    def _plan_ps_superblocks(self, nbb, bb_pcs, adrp_fused, rodata_tbl_swizzle, rodata_mask_lds):
        """Plan contiguous per-BB Paired-Singles superblocks (each with >=2 core vector FP ops, <=12 V-regs).
        Returns (ps_sb_by_start, ps_sb_all_pcs) where:
          ps_sb_by_start[start_pc] = superblock descriptor dict
          ps_sb_all_pcs            = set of all PCs absorbed into any PS superblock
        """
        MAX_PS_VREGS = 12
        ps_sb_by_start = {}
        ps_sb_all_pcs = set()
        for bi in range(nbb):
            pcs = bb_pcs[bi]
            n = len(pcs)
            if n < 2:
                continue
            i = 0
            while i < n:
                # Try building a maximal candidate window starting at i
                # Allow deferring non-conflicting ADRP / adrp_fused('add') / .rodata TBL mask LDR Qt inside the window
                ops = []          # list of (pc, pop_dict)
                deferred = []     # list of (pc, kind, reg_written, reg_read_or_None)
                all_window = []   # list of (pc, is_ps, payload)
                ps_vregs = set()
                def_vregs = set()
                def_gprs = set()
                j = i
                while j < n:
                    pc_j = pcs[j]
                    if pc_j in adrp_fused:
                        fk, rd_a, _ = adrp_fused[pc_j]
                        if ops and fk == 'add' and rd_a not in def_gprs:
                            deferred.append((pc_j, 'adrp_fused', rd_a, None))
                            def_gprs.add(rd_a)
                            all_window.append((pc_j, False, None))
                            j += 1
                            continue
                        break
                    w_j = self.word(pc_j)
                    pop = self._decode_ps_vec_op(w_j, pc_j, rodata_tbl_swizzle)
                    if pop is not None:
                        v_touched = set(pop['reads']) | {pop['d']}
                        # Cannot use a deferred .rodata mask V-reg as PS data
                        if v_touched & def_vregs:
                            break
                        if len(ps_vregs | v_touched) > MAX_PS_VREGS:
                            break
                        ps_vregs |= v_touched
                        ops.append((pc_j, pop))
                        all_window.append((pc_j, True, pop))
                        j += 1
                        continue
                    # Defer non-conflicting ADRP or .rodata TBL mask LDR Qt only if we already started a chain
                    if ops:
                        if (w_j & 0x9F000000) == 0x90000000:  # ADRP
                            rd_a = w_j & 31
                            if rd_a < 31 and rd_a not in def_gprs:
                                deferred.append((pc_j, 'adrp', rd_a, None))
                                def_gprs.add(rd_a)
                                all_window.append((pc_j, False, None))
                                j += 1
                                continue
                        if pc_j in rodata_mask_lds:
                            rt_m = rodata_mask_lds[pc_j]
                            rn_m = bits(w_j, 5, 5) if (w_j & 0xFF000000) != 0x9C000000 else 31
                            if rt_m not in ps_vregs and rt_m not in def_vregs and rn_m not in def_gprs:
                                deferred.append((pc_j, 'mask_ld', rt_m, rn_m))
                                def_vregs.add(rt_m)
                                all_window.append((pc_j, False, None))
                                j += 1
                                continue
                    break

                # Trim trailing deferred ops (no reason to absorb them past the last PS op)
                while all_window and not all_window[-1][1]:
                    all_window.pop()
                # Also trim trailing/leading pure non-FP ops NOT connected to core FP (FTZ safety!)
                # Forward pass: mark which V-regs hold proven FP values produced by a core FP op
                # Backward pass: mark which V-regs are consumed by a core FP op
                ps_ops_only = [(idx_w, pc_w, pop_w) for idx_w, (pc_w, is_ps, pop_w) in enumerate(all_window) if is_ps]
                core_count = sum(1 for _, _, p in ps_ops_only if p['core'])
                if core_count < 2:
                    i = max(i + 1, j if not ops else i + 1)
                    continue

                # Trim leading non-core ops whose output is NOT read by any later op before overwrite
                # and trailing non-core ops whose input was NOT produced by an earlier core FP op in this window
                # First compute core-produced V-regs forward
                fp_produced = set()
                op_is_fp_out = []
                for _, _, p in ps_ops_only:
                    if p['core'] or p['op'] == 'zero':
                        fp_produced.add(p['d'])
                        op_is_fp_out.append(True)
                    elif all(r in fp_produced for r in p['reads']) and p['reads']:
                        fp_produced.add(p['d'])
                        op_is_fp_out.append(True)
                    else:
                        fp_produced.discard(p['d'])
                        op_is_fp_out.append(False)
                # Trim trailing non-core ops whose output wasn't FP-produced (protects raw integer copy!)
                while ps_ops_only and not ps_ops_only[-1][2]['core'] and not op_is_fp_out[-1]:
                    last_idx = ps_ops_only[-1][0]
                    all_window = all_window[:last_idx]
                    ps_ops_only.pop()
                    op_is_fp_out.pop()
                while all_window and not all_window[-1][1]:
                    all_window.pop()
                # Trim leading non-core ops that are completely dead / unused by the first core FP op
                first_core = next((k for k, (_, _, p) in enumerate(ps_ops_only) if p['core']), None)
                if first_core is None:
                    i += 1
                    continue
                if first_core > 0:
                    # Keep leading non-core ops ONLY if their dst is read by a later op in the window
                    # (and doesn't escape as an untyped raw copy)
                    needed_after = set()
                    for k in range(len(ps_ops_only) - 1, first_core - 1, -1):
                        p = ps_ops_only[k][2]
                        needed_after.discard(p['d'])
                        needed_after.update(p['reads'])
                    trim_start = first_core
                    for k in range(first_core - 1, -1, -1):
                        p = ps_ops_only[k][2]
                        if p['d'] in needed_after:
                            needed_after.discard(p['d'])
                            needed_after.update(p['reads'])
                            trim_start = k
                        else:
                            break
                    if trim_start > 0:
                        start_w_idx = ps_ops_only[trim_start][0]
                        all_window = all_window[start_w_idx:]
                        ps_ops_only = [(idx_w - start_w_idx, pc_w, pop_w) for idx_w, pc_w, pop_w in ps_ops_only[trim_start:]]
                        i = pcs.index(all_window[0][0])

                # Re-verify core count >= 2
                core_count = sum(1 for _, _, p in ps_ops_only if p['core'])
                if core_count < 2 or not all_window:
                    i += 1
                    continue

                # Determine stage-in V-regs, live-out V-regs, widths (2 vs 4), and deferred PCs
                sb_ops = [(pc_w, pop_w) for pc_w, is_ps, pop_w in all_window if is_ps]
                sb_deferred = [pc_w for pc_w, is_ps, _ in all_window if not is_ps]
                sb_all_pcs = [pc_w for pc_w, _, _ in all_window]

                # Width of each V-reg in this superblock: 4 if ANY op reads lane >= 2 or writes Q==1, else 2
                v_width = {}
                def _bump_w(v, w_need):
                    if w_need > v_width.get(v, 0):
                        v_width[v] = w_need
                written_so_far = set()
                stage_in = set()
                for _, p in sb_ops:
                    op = p['op']
                    q = p['q']
                    for r in p['reads']:
                        if r not in written_so_far:
                            stage_in.add(r)
                    if op == 'swizzle':
                        for sp in p['lanes']:
                            if sp[0] == 'lane':
                                _bump_w(sp[1], 4 if sp[2] >= 2 else 2)
                        _bump_w(p['d'], 4 if q else 2)
                    elif op in ('fmul_idx', 'fmla_idx', 'fmls_idx'):
                        _bump_w(p['n'], 4 if q else 2)
                        _bump_w(p['m'], 4 if p['idx'] >= 2 else 2)
                        _bump_w(p['d'], 4 if q else 2)
                    elif op == 'faddp':
                        _bump_w(p['n'], 4 if q else 2)
                        _bump_w(p['m'], 4 if q else 2)
                        _bump_w(p['d'], 4 if q else 2)
                    elif op == 'zero':
                        _bump_w(p['d'], 4)
                    else:
                        w_op = 4 if q else 2
                        for r in p['reads']:
                            _bump_w(r, w_op)
                        _bump_w(p['d'], w_op)
                    written_so_far.add(p['d'])

                # Live-out V-regs: any V-reg written in sb_ops that is NOT dead before end of BB
                # (conservative intra-BB liveness: assume all V-regs live at BB end, kill if overwritten before read)
                live_after_sb = set(range(32))
                end_idx_bb = pcs.index(sb_all_pcs[-1])
                for k_post in range(n - 1, end_idx_bb, -1):
                    pc_post = pcs[k_post]
                    if pc_post in adrp_fused:
                        continue
                    w_post = self.word(pc_post)
                    ins_post = self.lift(pc_post, turbo_mem=True)
                    if ins_post.kind in ('bl', 'blr', 'trap') or (ins_post.kind == 'op' and 'rt_svc(' in ins_post.code):
                        live_after_sb = set(range(32))
                        continue
                    df_post = self._decode_scalar_f32(w_post, pc_post)
                    if df_post is not None:
                        if df_post['op'] == 'v_mov128':
                            live_after_sb.discard(df_post['d'])
                            live_after_sb.add(df_post['n'])
                        else:
                            for rv in df_post.get('s_write', ()) + df_post.get('v_write', ()):
                                live_after_sb.discard(rv)
                            for rv in df_post.get('s_read', ()) + df_post.get('v_read', ()):
                                live_after_sb.add(rv)
                    elif self._touches_v_regs(w_post, ins_post.code):
                        live_after_sb = set(range(32))

                live_out = sorted(written_so_far & live_after_sb)
                # FTZ safety check: ensure every live-out was actually produced by a core FP op (or zero/FP-derived).
                # If any live-out is a pure non-FP copy of a stage-in, shrink window right before that op instead of dropping!
                fp_prod_final = set()
                bad_nonfp_widx = None
                for w_i, (pc_w, is_ps_w, p) in enumerate(all_window):
                    if not is_ps_w:
                        continue
                    if p['core'] or p['op'] == 'zero':
                        fp_prod_final.add(p['d'])
                    elif p['reads'] and all(r in fp_prod_final for r in p['reads']):
                        fp_prod_final.add(p['d'])
                    else:
                        fp_prod_final.discard(p['d'])
                        if p['d'] in live_out and bad_nonfp_widx is None:
                            bad_nonfp_widx = w_i
                if not live_out or any(v not in fp_prod_final for v in live_out):
                    if bad_nonfp_widx is not None and bad_nonfp_widx > 0:
                        # Retry prefix before the offending non-FP op if it has >=2 core FP ops
                        pref = [it for it in all_window[:bad_nonfp_widx]]
                        while pref and not pref[-1][1]:
                            pref.pop()
                        if sum(1 for _, is_p, pw in pref if is_p and pw['core']) >= 2:
                            all_window = pref
                            sb_ops = [(pc_w, pop_w) for pc_w, is_ps, pop_w in all_window if is_ps]
                            sb_deferred = [pc_w for pc_w, is_ps, _ in all_window if not is_ps]
                            sb_all_pcs = [pc_w for pc_w, _, _ in all_window]
                            v_width = {}
                            written_so_far = set()
                            stage_in = set()
                            for _, p in sb_ops:
                                op, q = p['op'], p['q']
                                for r in p['reads']:
                                    if r not in written_so_far:
                                        stage_in.add(r)
                                if op == 'swizzle':
                                    for sp in p['lanes']:
                                        if sp[0] == 'lane':
                                            _bump_w(sp[1], 4 if sp[2] >= 2 else 2)
                                    _bump_w(p['d'], 4 if q else 2)
                                elif op in ('fmul_idx', 'fmla_idx', 'fmls_idx'):
                                    _bump_w(p['n'], 4 if q else 2)
                                    _bump_w(p['m'], 4 if p['idx'] >= 2 else 2)
                                    _bump_w(p['d'], 4 if q else 2)
                                elif op == 'faddp':
                                    _bump_w(p['n'], 4 if q else 2); _bump_w(p['m'], 4 if q else 2); _bump_w(p['d'], 4 if q else 2)
                                elif op == 'zero':
                                    _bump_w(p['d'], 4)
                                else:
                                    w_op = 4 if q else 2
                                    for r in p['reads']:
                                        _bump_w(r, w_op)
                                    _bump_w(p['d'], w_op)
                                written_so_far.add(p['d'])
                            end_idx_bb = pcs.index(sb_all_pcs[-1])
                            live_after_sb = set(range(32))
                            for k_post in range(n - 1, end_idx_bb, -1):
                                pc_post = pcs[k_post]
                                if pc_post in adrp_fused:
                                    continue
                                w_post = self.word(pc_post)
                                ins_post = self.lift(pc_post, turbo_mem=True)
                                if ins_post.kind in ('bl', 'blr', 'trap') or (ins_post.kind == 'op' and 'rt_svc(' in ins_post.code):
                                    live_after_sb = set(range(32))
                                    continue
                                df_post = self._decode_scalar_f32(w_post, pc_post)
                                if df_post is not None:
                                    if df_post['op'] == 'v_mov128':
                                        live_after_sb.discard(df_post['d']); live_after_sb.add(df_post['n'])
                                    else:
                                        for rv in df_post.get('s_write', ()) + df_post.get('v_write', ()):
                                            live_after_sb.discard(rv)
                                        for rv in df_post.get('s_read', ()) + df_post.get('v_read', ()):
                                            live_after_sb.add(rv)
                                elif self._touches_v_regs(w_post, ins_post.code):
                                    live_after_sb = set(range(32))
                            live_out = sorted(written_so_far & live_after_sb)
                            fp_prod2 = set()
                            for _, p in sb_ops:
                                if p['core'] or p['op'] == 'zero':
                                    fp_prod2.add(p['d'])
                                elif p['reads'] and all(r in fp_prod2 for r in p['reads']):
                                    fp_prod2.add(p['d'])
                                else:
                                    fp_prod2.discard(p['d'])
                            if not live_out or any(v not in fp_prod2 for v in live_out):
                                i += 1
                                continue
                        else:
                            i += 1
                            continue
                    else:
                        i += 1
                        continue

                # Also collect all V-regs read/written by fallback (including TBL mask regs & deferred mask loads)
                fb_v_reads = set(stage_in)
                fb_v_writes = set(written_so_far)
                for pc_w in sb_all_pcs:
                    if pc_w in rodata_tbl_swizzle:
                        fb_v_reads.add(rodata_tbl_swizzle[pc_w][3])
                    if pc_w in rodata_mask_lds:
                        fb_v_writes.add(rodata_mask_lds[pc_w])
                # Note: stage_in only needs to be staged if a pair is actually read before write
                all_ps_v = sorted(v_width.keys())
                sb_desc = {
                    'start_pc': sb_all_pcs[0],
                    'all_pcs': sb_all_pcs,
                    'ops': sb_ops,
                    'deferred': sb_deferred,
                    'vregs': all_ps_v,
                    'v_width': v_width,
                    'stage_in': sorted(stage_in),
                    'live_out': live_out,
                    'fb_v_reads': fb_v_reads,
                    'fb_v_writes': fb_v_writes,
                }
                ps_sb_by_start[sb_all_pcs[0]] = sb_desc
                ps_sb_all_pcs.update(sb_all_pcs)
                i = end_idx_bb + 1
        return ps_sb_by_start, ps_sb_all_pcs

    def _emit_ps_superblock(self, sb, rw_fn, adrp_fused, rodata_tbl_swizzle):
        """Emit a single contiguous PPC750CL Paired-Singles __asm__ superblock with Belady FPR allocation,
        1-branch SWAR NaN/Inf check, and exact original fallback (plus portable #else fallback for host)."""
        ops = sb['ops']
        vregs = sb['vregs']
        v_width = sb['v_width']
        stage_in = sb['stage_in']
        live_out = sb['live_out']
        slot_of = {v: idx for idx, v in enumerate(vregs)}
        n_v = len(vregs)
        n_ops = len(ops)
        INF = 10**9

        def pair_off(v, h):
            return slot_of[v] * 16 + h * 8

        # Build exact pair reads/writes per op for Belady next-use table
        op_read_pairs = []
        op_write_pairs = []
        for _, p in ops:
            op, q, d = p['op'], p['q'], p['d']
            rp = set()
            wp = set()
            if op == 'swizzle':
                for sp in p['lanes']:
                    if sp[0] == 'lane':
                        rp.add((sp[1], sp[2] >> 1))
                wp.add((d, 0))
                if q or v_width[d] == 4:
                    wp.add((d, 1))
            elif op == 'zero':
                wp.add((d, 0))
                if v_width[d] == 4:
                    wp.add((d, 1))
            elif op in ('fmul_idx', 'fmla_idx', 'fmls_idx'):
                rp.add((p['n'], 0))
                if q:
                    rp.add((p['n'], 1))
                rp.add((p['m'], p['idx'] >> 1))
                if op != 'fmul_idx':
                    rp.add((d, 0))
                    if q:
                        rp.add((d, 1))
                wp.add((d, 0))
                if q or v_width[d] == 4:
                    wp.add((d, 1))
            elif op == 'faddp':
                rp.add((p['n'], 0))
                rp.add((p['m'], 0))
                if q:
                    rp.add((p['n'], 1))
                    rp.add((p['m'], 1))
                wp.add((d, 0))
                if q or v_width[d] == 4:
                    wp.add((d, 1))
            else:
                for r in p['reads']:
                    rp.add((r, 0))
                    if q:
                        rp.add((r, 1))
                wp.add((d, 0))
                if q or v_width[d] == 4:
                    wp.add((d, 1))
            op_read_pairs.append(rp)
            op_write_pairs.append(wp)

        live_out_pairs = set()
        for v in live_out:
            live_out_pairs.add((v, 0))
            if v_width[v] == 4:
                live_out_pairs.add((v, 1))

        # next_use[k][pair] = earliest instruction index >= k reading pair, or INF-1 if live-out, else INF
        next_use = [{} for _ in range(n_ops + 1)]
        cur_nu = {pr: (INF - 1) for pr in live_out_pairs}
        next_use[n_ops] = dict(cur_nu)
        for k in range(n_ops - 1, -1, -1):
            for pr in op_write_pairs[k]:
                if pr not in op_read_pairs[k]:
                    cur_nu.pop(pr, None)
            for pr in op_read_pairs[k]:
                cur_nu[pr] = k
            next_use[k] = dict(cur_nu)

        # Belady FPR allocator over volatile fr0..fr11 (SCR0=12, SCR1=13 reserved!)
        SCR0, SCR1 = 12, 13
        pair_to_fpr = {}
        fpr_to_pair = {}
        dirty_pair = set()
        touched_fprs = set()
        asm_lines = []
        uses_kz = False
        uses_krsq = False
        uses_krcp = False

        def emit_a(s):
            asm_lines.append(s)

        def alloc_fpr(pair, load_if_missing, k_cur, pinned, written_cur=()):
            if pair in pair_to_fpr:
                return pair_to_fpr[pair]
            # Pick free FPR in 0..11
            chosen = None
            for f in range(12):
                if f not in fpr_to_pair and f not in pinned:
                    chosen = f
                    break
            if chosen is None:
                nu_cur = next_use[k_cur]
                nu_nxt = next_use[k_cur + 1]
                best_score = -1
                for f in range(12):
                    if f in pinned:
                        continue
                    old_p = fpr_to_pair[f]
                    sc = (nu_nxt if old_p in written_cur else nu_cur).get(old_p, INF)
                    if sc > best_score:
                        best_score = sc
                        chosen = f
                old_p = fpr_to_pair[chosen]
                old_nu = (nu_nxt if old_p in written_cur else nu_cur).get(old_p, INF)
                if old_p in dirty_pair and old_nu < INF:
                    emit_a(f'psq_st {chosen}, {pair_off(*old_p)}(%[buf]), 0, 0')
                    dirty_pair.discard(old_p)
                del pair_to_fpr[old_p]
                del fpr_to_pair[chosen]
            pair_to_fpr[pair] = chosen
            fpr_to_pair[chosen] = pair
            touched_fprs.add(chosen)
            if load_if_missing:
                emit_a(f'psq_l {chosen}, {pair_off(*pair)}(%[buf]), 0, 0')
            return chosen

        def emit_lane_pair(out_f, sp0, sp1, src_map, tmp_f):
            nonlocal uses_kz
            if sp0[0] == 'zero' and sp1[0] == 'zero':
                uses_kz = True
                emit_a(f'psq_l {out_f}, 0(%[kz]), 0, 0')
                return
            if sp0[0] == 'zero':
                uses_kz = True
                z_f = out_f if out_f == tmp_f else tmp_f
                touched_fprs.add(z_f)
                emit_a(f'psq_l {z_f}, 0(%[kz]), 0, 0')
                r1, b1 = src_map[(sp1[1], sp1[2] >> 1)], sp1[2] & 1
                emit_a(f'ps_merge0{b1} {out_f}, {z_f}, {r1}')
                return
            if sp1[0] == 'zero':
                uses_kz = True
                z_f = out_f if out_f == tmp_f else tmp_f
                touched_fprs.add(z_f)
                emit_a(f'psq_l {z_f}, 0(%[kz]), 0, 0')
                r0, b0 = src_map[(sp0[1], sp0[2] >> 1)], sp0[2] & 1
                emit_a(f'ps_merge{b0}0 {out_f}, {r0}, {z_f}')
                return
            r0, b0 = src_map[(sp0[1], sp0[2] >> 1)], sp0[2] & 1
            r1, b1 = src_map[(sp1[1], sp1[2] >> 1)], sp1[2] & 1
            if r0 == r1 and b0 == 0 and b1 == 1:
                if out_f != r0:
                    emit_a(f'ps_mr {out_f}, {r0}')
            else:
                emit_a(f'ps_merge{b0}{b1} {out_f}, {r0}, {r1}')

        for k, (_, p) in enumerate(ops):
            op, q, d = p['op'], p['q'], p['d']
            pinned = set()
            if op == 'zero':
                uses_kz = True
                d0 = alloc_fpr((d, 0), False, k, pinned)
                pinned.add(d0)
                emit_a(f'psq_l {d0}, 0(%[kz]), 0, 0')
                dirty_pair.add((d, 0))
                if v_width[d] == 4:
                    d1 = alloc_fpr((d, 1), False, k, pinned)
                    emit_a(f'psq_l {d1}, 0(%[kz]), 0, 0')
                    dirty_pair.add((d, 1))
                continue

            if op == 'swizzle':
                src_map = {}
                for pr in sorted(op_read_pairs[k]):
                    f_s = alloc_fpr(pr, True, k, pinned)
                    src_map[pr] = f_s
                    pinned.add(f_s)
                lanes_p = p['lanes']
                aliases = any(pr[0] == d for pr in op_read_pairs[k])
                if aliases:
                    touched_fprs.add(SCR0)
                    emit_lane_pair(SCR0, lanes_p[0], lanes_p[1], src_map, SCR1)
                    if q:
                        touched_fprs.add(SCR1)
                        emit_lane_pair(SCR1, lanes_p[2], lanes_p[3], src_map, SCR1)
                    d0 = alloc_fpr((d, 0), False, k, pinned)
                    pinned.add(d0)
                    emit_a(f'ps_mr {d0}, {SCR0}')
                    dirty_pair.add((d, 0))
                    if q:
                        d1 = alloc_fpr((d, 1), False, k, pinned)
                        emit_a(f'ps_mr {d1}, {SCR1}')
                        dirty_pair.add((d, 1))
                    elif v_width[d] == 4:
                        uses_kz = True
                        d1 = alloc_fpr((d, 1), False, k, pinned)
                        emit_a(f'psq_l {d1}, 0(%[kz]), 0, 0')
                        dirty_pair.add((d, 1))
                else:
                    d0 = alloc_fpr((d, 0), False, k, pinned)
                    pinned.add(d0)
                    emit_lane_pair(d0, lanes_p[0], lanes_p[1], src_map, SCR0)
                    dirty_pair.add((d, 0))
                    if q:
                        d1 = alloc_fpr((d, 1), False, k, pinned)
                        emit_lane_pair(d1, lanes_p[2], lanes_p[3], src_map, SCR0)
                        dirty_pair.add((d, 1))
                    elif v_width[d] == 4:
                        uses_kz = True
                        d1 = alloc_fpr((d, 1), False, k, pinned)
                        emit_a(f'psq_l {d1}, 0(%[kz]), 0, 0')
                        dirty_pair.add((d, 1))
                continue

            if op == 'faddp':
                n_r, m_r = p['n'], p['m']
                n0 = alloc_fpr((n_r, 0), True, k, pinned); pinned.add(n0)
                m0 = alloc_fpr((m_r, 0), True, k, pinned); pinned.add(m0)
                if q:
                    n1 = alloc_fpr((n_r, 1), True, k, pinned); pinned.add(n1)
                    m1 = alloc_fpr((m_r, 1), True, k, pinned); pinned.add(m1)
                    d0 = alloc_fpr((d, 0), False, k, pinned); pinned.add(d0)
                    d1 = alloc_fpr((d, 1), False, k, pinned)
                    touched_fprs.add(SCR0); touched_fprs.add(SCR1)
                    emit_a(f'ps_sum0 {SCR0}, {m0}, {m0}, {m0}')
                    emit_a(f'ps_sum0 {SCR1}, {m1}, {m1}, {m1}')
                    emit_a(f'ps_merge00 {SCR1}, {SCR0}, {SCR1}')
                    emit_a(f'ps_sum0 {SCR0}, {n0}, {n0}, {n0}')
                    emit_a(f'ps_sum0 {d0}, {n1}, {n1}, {n1}')
                    emit_a(f'ps_merge00 {d0}, {SCR0}, {d0}')
                    emit_a(f'ps_mr {d1}, {SCR1}')
                    dirty_pair.add((d, 0)); dirty_pair.add((d, 1))
                else:
                    d0 = alloc_fpr((d, 0), False, k, pinned); pinned.add(d0)
                    touched_fprs.add(SCR0); touched_fprs.add(SCR1)
                    emit_a(f'ps_sum0 {SCR0}, {n0}, {n0}, {n0}')
                    emit_a(f'ps_sum0 {SCR1}, {m0}, {m0}, {m0}')
                    emit_a(f'ps_merge00 {d0}, {SCR0}, {SCR1}')
                    dirty_pair.add((d, 0))
                    if v_width[d] == 4:
                        uses_kz = True
                        d1 = alloc_fpr((d, 1), False, k, pinned)
                        emit_a(f'psq_l {d1}, 0(%[kz]), 0, 0')
                        dirty_pair.add((d, 1))
                continue

            if op in ('fmul_idx', 'fmla_idx', 'fmls_idx'):
                n_r, m_r, idx_e = p['n'], p['m'], p['idx']
                sbit = idx_e & 1
                m_f = alloc_fpr((m_r, idx_e >> 1), True, k, pinned); pinned.add(m_f)
                if d == m_r and q:
                    touched_fprs.add(SCR1)
                    emit_a(f'ps_mr {SCR1}, {m_f}')
                    m_use = SCR1
                else:
                    m_use = m_f
                halves = (0, 1) if q else (0,)
                w_cur = set()
                for h in halves:
                    h_pin = set(pinned)
                    nf = alloc_fpr((n_r, h), True, k, h_pin, w_cur); h_pin.add(nf)
                    df = alloc_fpr((d, h), op != 'fmul_idx', k, h_pin, w_cur)
                    if op == 'fmul_idx':
                        emit_a(f'ps_muls{sbit} {df}, {nf}, {m_use}')
                    elif op == 'fmla_idx':
                        emit_a(f'ps_madds{sbit} {df}, {nf}, {m_use}, {df}')
                    else:  # fmls_idx: ps_neg + ps_madds{0,1} for bit-exact -0.0
                        touched_fprs.add(SCR0)
                        emit_a(f'ps_neg {SCR0}, {nf}')
                        emit_a(f'ps_madds{sbit} {df}, {SCR0}, {m_use}, {df}')
                    dirty_pair.add((d, h))
                    w_cur.add((d, h))
                if not q and v_width[d] == 4:
                    uses_kz = True
                    d1 = alloc_fpr((d, 1), False, k, pinned, w_cur)
                    emit_a(f'psq_l {d1}, 0(%[kz]), 0, 0')
                    dirty_pair.add((d, 1))
                continue

            # Lane-wise unary/binary/ternary ops: fadd, fsub, fmul, fmla, fmls, fabs, fneg, rsqrte, recpe, rsqrts, recps
            halves = (0, 1) if q else (0,)
            w_cur = set()
            for h in halves:
                h_pin = set()
                if op in ('fabs', 'fneg', 'rsqrte', 'recpe'):
                    nf = alloc_fpr((p['n'], h), True, k, h_pin, w_cur); h_pin.add(nf)
                    df = alloc_fpr((d, h), False, k, h_pin, w_cur)
                    mnem = {'fabs': 'ps_abs', 'fneg': 'ps_neg', 'rsqrte': 'ps_rsqrte', 'recpe': 'ps_res'}[op]
                    emit_a(f'{mnem} {df}, {nf}')
                elif op in ('fadd', 'fsub', 'fmul'):
                    nf = alloc_fpr((p['n'], h), True, k, h_pin, w_cur); h_pin.add(nf)
                    mf = alloc_fpr((p['m'], h), True, k, h_pin, w_cur); h_pin.add(mf)
                    df = alloc_fpr((d, h), False, k, h_pin, w_cur)
                    mnem = {'fadd': 'ps_add', 'fsub': 'ps_sub', 'fmul': 'ps_mul'}[op]
                    emit_a(f'{mnem} {df}, {nf}, {mf}')
                elif op in ('fmla', 'fmls'):
                    nf = alloc_fpr((p['n'], h), True, k, h_pin, w_cur); h_pin.add(nf)
                    mf = alloc_fpr((p['m'], h), True, k, h_pin, w_cur); h_pin.add(mf)
                    df = alloc_fpr((d, h), True, k, h_pin, w_cur)
                    if op == 'fmla':
                        emit_a(f'ps_madd {df}, {nf}, {mf}, {df}')
                    else:  # fmls: ps_neg + ps_madd for bit-exact -0.0
                        touched_fprs.add(SCR0)
                        emit_a(f'ps_neg {SCR0}, {nf}')
                        emit_a(f'ps_madd {df}, {SCR0}, {mf}, {df}')
                elif op == 'rsqrts':
                    uses_krsq = True
                    touched_fprs.add(SCR0); touched_fprs.add(SCR1)
                    nf = alloc_fpr((p['n'], h), True, k, h_pin, w_cur); h_pin.add(nf)
                    mf = alloc_fpr((p['m'], h), True, k, h_pin, w_cur); h_pin.add(mf)
                    df = alloc_fpr((d, h), False, k, h_pin, w_cur)
                    emit_a(f'ps_mul {SCR0}, {nf}, {mf}')
                    emit_a(f'psq_l {SCR1}, 0(%[krsq]), 0, 0')
                    emit_a(f'ps_muls0 {SCR0}, {SCR0}, {SCR1}')
                    emit_a(f'ps_merge11 {SCR1}, {SCR1}, {SCR1}')
                    emit_a(f'ps_sub {df}, {SCR1}, {SCR0}')
                elif op == 'recps':
                    uses_krcp = True
                    touched_fprs.add(SCR0); touched_fprs.add(SCR1)
                    nf = alloc_fpr((p['n'], h), True, k, h_pin, w_cur); h_pin.add(nf)
                    mf = alloc_fpr((p['m'], h), True, k, h_pin, w_cur); h_pin.add(mf)
                    df = alloc_fpr((d, h), False, k, h_pin, w_cur)
                    emit_a(f'ps_mul {SCR0}, {nf}, {mf}')
                    emit_a(f'psq_l {SCR1}, 0(%[krcp]), 0, 0')
                    emit_a(f'ps_merge00 {SCR1}, {SCR1}, {SCR1}')
                    emit_a(f'ps_sub {df}, {SCR1}, {SCR0}')
                dirty_pair.add((d, h))
                w_cur.add((d, h))
            if not q and v_width[d] == 4:
                uses_kz = True
                d1 = alloc_fpr((d, 1), False, k, set(), w_cur)
                emit_a(f'psq_l {d1}, 0(%[kz]), 0, 0')
                dirty_pair.add((d, 1))

        # Store all live-out dirty pairs back into _psb.f
        for pr in sorted(live_out_pairs):
            if pr in dirty_pair and pr in pair_to_fpr:
                emit_a(f'psq_st {pair_to_fpr[pr]}, {pair_off(*pr)}(%[buf]), 0, 0')

        # Build deferred statements & exact original fallback statements
        def _emit_orig_pc(pc_o):
            if pc_o in adrp_fused:
                fk, d_a, val_a = adrp_fused[pc_o]
                assert fk == 'add'
                return rw_fn(f'c->x[{d_a}] = {hx(val_a)};')
            if pc_o in rodata_tbl_swizzle:
                return self._emit_folded_tbl_c(rodata_tbl_swizzle[pc_o])
            return rw_fn(self.lift(pc_o, turbo_mem=True).code)

        def_stmts = [_emit_orig_pc(pc_d) for pc_d in sb['deferred']]
        fb_stmts = [_emit_orig_pc(pc_o) for pc_o in sb['all_pcs']]

        # Assemble #if PPC32 PS superblock + #else clean fallback
        lines = []
        lines.append('#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE')
        lines.append('    {')
        lines.append(f'        union {{ float f[{n_v}][4]; uint32_t u[{n_v}][4]; }} _psb __attribute__((aligned(16)));')
        for v in stage_in:
            s = slot_of[v]
            if v_width[v] == 4:
                lines.append(f'        ps_stage4_le(_psb.f[{s}], c->v[{v}].b);')
            else:
                lines.append(f'        ps_stage2_le(_psb.f[{s}], c->v[{v}].b);')
        asm_body = '\\n\\t"\n            "'.join(asm_lines)
        in_ops = ['[buf] "b" (_psb.f)']
        if uses_kz:
            in_ops.append('[kz] "b" (k_ps_zero)')
        if uses_krsq:
            in_ops.append('[krsq] "b" (k_ps_rsqrt)')
        if uses_krcp:
            in_ops.append('[krcp] "b" (k_ps_recps)')
        clobs = [f'"fr{f}"' for f in sorted(touched_fprs)] + ['"memory"']
        lines.append('        __asm__ volatile(')
        lines.append(f'            "{asm_body}"')
        lines.append('            :')
        lines.append(f'            : {", ".join(in_ops)}')
        lines.append(f'            : {", ".join(clobs)}')
        lines.append('        );')
        nan_checks = []
        for v in live_out:
            s = slot_of[v]
            if v_width[v] == 4:
                nan_checks.append(f'ps_nan4_check_swar(_psb.u[{s}][0], _psb.u[{s}][1], _psb.u[{s}][2], _psb.u[{s}][3])')
            else:
                nan_checks.append(f'ps_nan2_check_swar(_psb.u[{s}][0], _psb.u[{s}][1])')
        lines.append(f'        uint32_t _ps_bad = {" | ".join(nan_checks)};')
        lines.append('        if (__builtin_expect(_ps_bad == 0u, 1)) {')
        for v in live_out:
            s = slot_of[v]
            if v_width[v] == 4:
                lines.append(f'            ps_unstage4_le(c->v[{v}].b, _psb.f[{s}]);')
            else:
                lines.append(f'            ps_unstage2_le(c->v[{v}].b, _psb.f[{s}]);')
        for ds in def_stmts:
            lines.append(f'            {ds}')
        lines.append('        } else {')
        for fs in fb_stmts:
            lines.append(f'            {fs}')
        lines.append('        }')
        lines.append('    }')
        lines.append('#else')
        for fs in fb_stmts:
            lines.append(f'    {fs}')
        lines.append('#endif')
        return lines

    def _emit_hot_turbo_function(self, entry, end, labels, tables, all_labels, direct_ok,
                                 jump, ext_jump, refs, is_split_chunk=False, chunk_header=None,
                                 split_large_jt=False, disp_fn=None, chunk_entry_pcs=None,
                                 allow_f32_fast=True, rtcache_targets=None, hot0_blr_mode=None,
                                 split_f32_ok=False, rtcache_got_targets=None):
        """Emit a Wave 2 Turbo hot function (or split chunk) with:
        1. Hoisted `uint8_t * __restrict const mem = c->mem;`
        2. Local GPR caching (`_x0.._x30`, `_sp`) with exact CFG liveness + call/tail/ret flush safety
        3. Entry-once FPCR==0 guard + native-BE `float _s0.._s31` scalar FP promotion (CFG dataflow!)
        4. Exact NZCV backward-liveness flag fusion (adjacent + small-gap)
        5. Direct PLT bypass (`hle_*` / `<math.h>` / 1-hop GOT `rt_call`)
        6. Unreachable `rt_udf` padding removal
        """
        disp_jump = f'TAIL_CALL({disp_fn}(c));' if (is_split_chunk and disp_fn) else (
            'goto L_dispatch;' if all_labels else 'TAIL_CALL(rt_dispatch(c));')

        # Step 0: Check whether scalar-f32 fast path is beneficial and safe
        has_msr_fpcr = False
        scalar_f32_count = 0
        has_fcmp_s = False
        decoded_f32 = {}
        for a in range(entry, end, 4):
            w = self.word(a)
            if (w & 0xFFFFFFE0) == 0xD51B4400:  # MSR FPCR, Xt
                has_msr_fpcr = True
            df = self._decode_scalar_f32(w, a)
            if df is not None:
                decoded_f32[a] = df
                if df['op'].startswith('f32_'):
                    scalar_f32_count += 1
                    if df['op'] == 'f32_cmp':
                        has_fcmp_s = True

        # Enable native-BE float promotion + entry FPCR guard on unsplit functions (>=4 ops) & split chunks (split_f32_ok, >=2 ops)
        use_f32_fast = (allow_f32_fast and (not all_labels) and (not has_msr_fpcr) and
                        (((not is_split_chunk) and (scalar_f32_count >= 4)) or
                         (is_split_chunk and split_f32_ok and (scalar_f32_count >= 2))))

        # Pre-check ADRP peephole pairs so all analyses agree on fused pairs
        adrp_fused = {}  # a -> (kind, d, val_or_addr)
        adrp_skip = set()
        a = entry
        while a < end:
            if a + 4 < end and (a + 4) not in labels:
                w0 = self.word(a)
                if (w0 & 0x9F000000) == 0x90000000:
                    d = w0 & 31
                    if d != 31:
                        imm = sext((bits(w0, 5, 19) << 2) | bits(w0, 29, 2), 21)
                        page = ((a & ~0xFFF) + (imm << 12)) & 0xFFFFFFFFFFFFFFFF
                        w1 = self.word(a + 4)
                        if (w1 & 0xFF800000) == 0x91000000 and (w1 & 31) == d and bits(w1, 5, 5) == d:
                            off = bits(w1, 10, 12) << (12 if bits(w1, 22, 1) else 0)
                            adrp_fused[a] = ('add', d, (page + off) & 0xFFFFFFFFFFFFFFFF)
                            adrp_skip.add(a + 4)
                            a += 8
                            continue
                        if (w1 & 0xFFC00000) == 0xF9400000 and (w1 & 31) == d and bits(w1, 5, 5) == d:
                            addr = (page + (bits(w1, 10, 12) << 3)) & 0xFFFFFFFF
                            adrp_fused[a] = ('ld64', d, addr)
                            adrp_skip.add(a + 4)
                            a += 8
                            continue
                        if (w1 & 0xFFC00000) == 0xB9400000 and (w1 & 31) == d and bits(w1, 5, 5) == d:
                            addr = (page + (bits(w1, 10, 12) << 2)) & 0xFFFFFFFF
                            adrp_fused[a] = ('ld32', d, addr)
                            adrp_skip.add(a + 4)
                            a += 8
                            continue
            a += 4

        # Identify unreachable trailing/padding rt_udf instructions
        unreachable_pcs = set()
        if not all_labels:
            unreach = False
            for a in range(entry, end, 4):
                if a in labels:
                    unreach = False
                if a in adrp_skip:
                    continue
                ins = self.lift(a, turbo_mem=True)
                if unreach and ins.kind == 'trap' and ins.code.startswith('rt_udf('):
                    unreachable_pcs.add(a)
                    continue
                if ins.kind in ('b', 'br', 'ret', 'trap'):
                    unreach = True

        # Step 1: Build exact Basic Blocks for CFG liveness (GPRs, NZCV, and V-reg states)
        bb_starts_set = {entry} | {l for l in labels if entry <= l < end}
        for a in range(entry, end, 4):
            if a in adrp_skip or a in unreachable_pcs:
                continue
            ins = self.lift(a, turbo_mem=True)
            if ins.kind in ('b', 'bcond', 'br', 'ret', 'trap') and a + 4 < end and (a + 4) not in unreachable_pcs:
                bb_starts_set.add(a + 4)
        bb_starts = sorted(a for a in bb_starts_set if a not in adrp_skip and a not in unreachable_pcs)
        bb_idx = {s: i for i, s in enumerate(bb_starts)}
        nbb = len(bb_starts)
        bb_pcs = [[] for _ in range(nbb)]
        bb_succ = [[] for _ in range(nbb)]
        bb_pred = [[] for _ in range(nbb)]
        for i, s in enumerate(bb_starts):
            hi_b = bb_starts[i + 1] if i + 1 < nbb else end
            pcs = [p for p in range(s, hi_b, 4) if p not in adrp_skip and p not in unreachable_pcs]
            bb_pcs[i] = pcs
            if not pcs:
                if i + 1 < nbb:
                    bb_succ[i].append(i + 1)
                continue
            last_pc = pcs[-1]
            lins = self.lift(last_pc, turbo_mem=True)
            k = lins.kind
            if k == 'b':
                if lins.target in bb_idx:
                    bb_succ[i].append(bb_idx[lins.target])
            elif k == 'bcond':
                if lins.target in bb_idx:
                    bb_succ[i].append(bb_idx[lins.target])
                if i + 1 < nbb:
                    bb_succ[i].append(i + 1)
            elif k == 'br':
                jt = tables.get(last_pc)
                if jt == 'all':
                    bb_succ[i].extend(range(nbb))
                elif jt:
                    for t in jt:
                        if t in bb_idx:
                            bb_succ[i].append(bb_idx[t])
            elif k not in ('ret', 'trap'):
                if i + 1 < nbb:
                    bb_succ[i].append(i + 1)
        for i in range(nbb):
            bb_succ[i] = sorted(set(bb_succ[i]))
            for s in bb_succ[i]:
                bb_pred[s].append(i)

        # Detect natural loop basic blocks via backward edges (s <= bi)
        in_loop = [False] * nbb
        for bi in range(nbb):
            for s in bb_succ[bi]:
                if s <= bi:
                    in_loop[s] = True
                    if not in_loop[bi]:
                        in_loop[bi] = True
                    stack_l = [bi]
                    seen_l = {s, bi}
                    while stack_l:
                        cur_l = stack_l.pop()
                        for pr in bb_pred[cur_l]:
                            if pr >= s and pr not in seen_l:
                                seen_l.add(pr)
                                in_loop[pr] = True
                                stack_l.append(pr)

        # A5: Extract .rodata 16-byte TBL swizzles (always safe) and plan Paired-Singles superblocks
        rodata_tbl_swizzle, rodata_mask_lds = self._extract_rodata_tbl_swizzles(bb_pcs, adrp_fused)
        ps_sb_by_start = {}
        ps_sb_all_pcs = set()
        if (not all_labels) and (not has_msr_fpcr) and ((not is_split_chunk) or split_f32_ok):
            ps_sb_by_start, ps_sb_all_pcs = self._plan_ps_superblocks(
                nbb, bb_pcs, adrp_fused, rodata_tbl_swizzle, rodata_mask_lds
            )
            for pc_s, sb_d in ps_sb_by_start.items():
                decoded_f32[pc_s] = {
                    'op': 'canon_v_rw',
                    'v_read': tuple(sorted(sb_d['fb_v_reads'])),
                    'v_write': tuple(sorted(sb_d['fb_v_writes'])),
                }
                for pc_p in sb_d['all_pcs'][1:]:
                    decoded_f32[pc_p] = {'op': 'canon_v_rw', 'v_read': (), 'v_write': ()}
        use_fp_fast = use_f32_fast or bool(ps_sb_by_start)

        # A4-B2: Uncapped 32-reg native-BE `float _s0.._s31` promotion (PPC750CL has 32 HW FPRs!)
        allowed_f32_regs = set()
        if use_f32_fast:
            f32_score = Counter()
            for bi in range(nbb):
                w_mul = 3 if in_loop[bi] else 1
                for pc in bb_pcs[bi]:
                    df = decoded_f32.get(pc)
                    if df is None:
                        continue
                    op = df['op']
                    if op.startswith('f32_'):
                        for r in df.get('s_read', ()):
                            f32_score[r] += w_mul
                        for r in df.get('s_write', ()):
                            f32_score[r] += w_mul
                    elif op == 'v_mov128':
                        f32_score[df['d']] += w_mul
                        f32_score[df['n']] += w_mul
            ranked_f32 = sorted(f32_score, key=lambda r: (-f32_score[r], r))
            allowed_f32_regs = set(ranked_f32[:32])
            # Downgrade any decoded_f32 op touching a non-promoted float reg to canonical V-reg op
            for pc in list(decoded_f32.keys()):
                df = decoded_f32[pc]
                op = df['op']
                if op == 'v_mov128':
                    if df['d'] not in allowed_f32_regs or df['n'] not in allowed_f32_regs:
                        decoded_f32[pc] = {'op': 'canon_v_rw', 'v_read': (df['n'],), 'v_write': (df['d'],)}
                elif op.startswith('f32_'):
                    sr = df.get('s_read', ())
                    sw = df.get('s_write', ())
                    if any(r not in allowed_f32_regs for r in sr) or any(r not in allowed_f32_regs for r in sw):
                        vr = tuple(sr) + tuple(df.get('v_read', ()))
                        vw = tuple(sw) + tuple(df.get('v_write', ()))
                        decoded_f32[pc] = {'op': 'canon_v_rw', 'v_read': vr, 'v_write': vw}

        # Helper: resolve SDK-internal Monotype nn::fontll PLT stubs to direct definitions
        def resolve_t(t):
            dt = self.sdk_fontll_plt_direct.get(t)
            return dt if (dt is not None and direct_ok(dt)) else t

        # Helper: classify PLT (or direct SDK TLS/libc) target for a BL / external B
        def classify_plt(t):
            if t in self.setjmp:
                return ('setjmp', None, None)
            info = self.plt_info.get(t)
            if not info:
                cb = self.cold_bypass.get(t)
                if cb is not None:
                    if cb[0] == 'sead_cs' and rtcache_targets is not None:
                        return None
                    return (cb[0], cb[1], None)
                return None
            sym, got = info
            if sym == '_ZN2nn2os11GetTlsValueENS0_7TlsSlotE':
                return ('tls_get', sym, got)
            if sym == '_ZN2nn2os11SetTlsValueENS0_7TlsSlotEm':
                return ('tls_set', sym, got)
            if sym == '__cxa_guard_acquire':
                return ('cxa_guard_acquire', sym, got)
            if sym in SYS_TICK_SYMS:
                return ('sys_tick', sym, got)
            if sym in CORE_NUM_SYMS:
                return ('core_num', sym, got)
            if sym in DIRECT_LIBC_HLE:
                return ('libc', sym, got)
            if sym in DIRECT_MATH_F1:
                return ('math_f1', DIRECT_MATH_F1[sym], got)
            if sym in DIRECT_MATH_F2:
                return ('math_f2', DIRECT_MATH_F2[sym], got)
            if sym in DIRECT_MATH_D1:
                return ('math_d1', DIRECT_MATH_D1[sym], got)
            if sym in DIRECT_MATH_D2:
                return ('math_d2', DIRECT_MATH_D2[sym], got)
            return ('got', sym, got)

        def classify_leaf(t):
            # A4-B5: Cross-shard tiny-leaf inlining, strictly excluding HLE-overridden / NO_DIRECT_CALL VAs!
            if t == entry or not self.in_text(t) or t in NO_DIRECT_CALL or t in EXCLUDE_FROM_HOT_EMIT or t in HOOKS:
                return None
            return self.tiny_leaves.get(t)

        # Step 2: Exact backward NZCV liveness & flag fusion planning
        nzcv_live_in = [False] * nbb
        nzcv_live_out = [False] * nbb
        def _bb_nzcv_rw(pc, ins):
            r_f, w_f = self._nzcv_rw(self.word(pc), ins.kind, resolve_t(ins.target) if ins.kind == 'bl' else None)
            if ins.kind == 'b' and not (entry <= ins.target < end):
                t_ext = resolve_t(ins.target)
                r_f = (t_ext in self.nzcv_in_targets) or (not self.in_text(t_ext))
                w_f = not r_f
            elif ins.kind == 'br' and self.indirect_nzcv_safe and tables.get(pc) is None:
                r_f, w_f = False, True
            return r_f, w_f

        # Precompute per-block NZCV gen/kill
        bb_nzcv_use = [False] * nbb
        bb_nzcv_def = [False] * nbb
        for i in range(nbb):
            u, d = False, False
            for pc in bb_pcs[i]:
                if pc in adrp_fused:
                    continue
                ins = self.lift(pc, turbo_mem=True)
                r_f, w_f = _bb_nzcv_rw(pc, ins)
                if r_f and not d:
                    u = True
                if w_f:
                    d = True
            bb_nzcv_use[i] = u
            bb_nzcv_def[i] = d
        # Fallthrough out of function end conservatively reads NZCV
        if nbb > 0 and bb_pcs[-1]:
            last_ins = self.lift(bb_pcs[-1][-1], turbo_mem=True)
            if last_ins.kind not in ('b', 'br', 'ret', 'trap'):
                nzcv_live_out[-1] = True
        changed = True
        while changed:
            changed = False
            for i in range(nbb - 1, -1, -1):
                out_v = nzcv_live_out[i] or any(nzcv_live_in[s] for s in bb_succ[i])
                in_v = bb_nzcv_use[i] or (out_v and not bb_nzcv_def[i])
                if out_v != nzcv_live_out[i] or in_v != nzcv_live_in[i]:
                    nzcv_live_out[i] = out_v
                    nzcv_live_in[i] = in_v
                    changed = True

        # Plan flag fusions per basic block (A4-B3: full-BB window, multi-consumer up to 4,
        # CMP + CCMP/CCMN chain fusion, cross-BB single-hop CMP; CBZ/TBZ; B.cond, and dead-flag stripping!)
        # fused_prod[prod_pc] = {'prod': prod, 'is_adj': bool, 'adj_cons': cons_or_None, 'adj_cons_pc': pc_or_None,
        #                        'evals': [(cond, fc_id), ...]}
        # fused_ccmp[cc_pc]   = {'ccmp': cc, 'in_fc': int, 'evals': [(cond, out_fc_id), ...]}
        # fused_cons[cons_pc] = {'cons': cons, 'fc_id': int}
        fused_prod = {}
        fused_ccmp = {}
        fused_cons = {}
        nzcv_dead_after_pc = set()
        fc_counter = 0
        seed_bbs_f = {bb_idx[e] for e in (chunk_entry_pcs or (entry,)) if e in bb_idx} | ({0} if nbb > 0 else set())
        bb_live_after = []
        for i in range(nbb):
            pcs = bb_pcs[i]
            n = len(pcs)
            la = [False] * n
            lv = nzcv_live_out[i]
            for idx in range(n - 1, -1, -1):
                la[idx] = lv
                if not lv:
                    nzcv_dead_after_pc.add(pcs[idx])
                pc = pcs[idx]
                if pc in adrp_fused or pc in ps_sb_all_pcs:
                    continue
                ins = self.lift(pc, turbo_mem=True)
                r_f, w_f = _bb_nzcv_rw(pc, ins)
                if w_f:
                    lv = False
                if r_f:
                    lv = True
            bb_live_after.append(la)

        def _alloc_evals_for_cons(prod_d, cons_list_in):
            """Allocate deduplicated (cond, fc_id) list for 1..4 consumers; returns (evals, cons_fc_ids) or None."""
            nonlocal fc_counter
            if not cons_list_in or len(cons_list_in) > 4:
                return None
            for _, _, c_d in cons_list_in:
                if self._fused_cond_expr(prod_d, c_d['cond'], 'A', 'B') is None:
                    return None
            cond_to_fc = {}
            evals = []
            cons_fcs = []
            for _, _, c_d in cons_list_in:
                ck = c_d['cond']
                if ck not in cond_to_fc:
                    fid = fc_counter
                    fc_counter += 1
                    cond_to_fc[ck] = fid
                    evals.append((ck, fid))
                cons_fcs.append(cond_to_fc[ck])
            return evals, cons_fcs

        for i in range(nbb):
            pcs = bb_pcs[i]
            n = len(pcs)
            if n == 0:
                continue
            live_after = bb_live_after[i]
            idx = 0
            while idx < n:
                pc = pcs[idx]
                if pc in adrp_fused or pc in ps_sb_all_pcs or pc in fused_cons or pc in fused_ccmp:
                    idx += 1
                    continue
                prod = self._decode_flag_producer(self.word(pc))
                if prod is None:
                    idx += 1
                    continue
                if prod['kind'] == 'fcmp_s':
                    if (not use_f32_fast or prod['rn'] not in allowed_f32_regs
                            or (not prod['zero'] and prod['rm'] not in allowed_f32_regs)):
                        idx += 1
                        continue
                # Scan entire remaining BB for consumers (1..4) or CCMP/CCMN chain -> consumers (1..4)
                cons_list = []
                ccmp_chain = []
                cur_prod = prod
                aborted = False
                hit_writer = False
                j = idx + 1
                while j < n:
                    pc2 = pcs[j]
                    if pc2 in adrp_fused or pc2 in ps_sb_all_pcs:
                        j += 1
                        continue
                    ins2 = self.lift(pc2, turbo_mem=True)
                    r2, w2 = _bb_nzcv_rw(pc2, ins2)
                    if r2 and w2:
                        # Potential CCMP/CCMN chain link (only if no prior consumers consumed cur_prod)
                        cc = self._decode_ccmp(self.word(pc2)) if (not cons_list and len(ccmp_chain) < 4) else None
                        if cc is not None and self._fused_cond_expr(cur_prod, cc['cond'], 'A', 'B') is not None:
                            ccmp_chain.append((j, pc2, cc))
                            cur_prod = cc
                            j += 1
                            continue
                        aborted = True
                        break
                    if r2:
                        cons = self._decode_flag_consumer(self.word(pc2), pc2)
                        if cons is None or self._fused_cond_expr(cur_prod, cons['cond'], 'A', 'B') is None:
                            aborted = True
                            break
                        cons_list.append((j, pc2, cons))
                        if len(cons_list) > 4:
                            aborted = True
                            break
                        if not live_after[j]:
                            break
                        j += 1
                        continue
                    if w2:
                        hit_writer = True
                        break
                    j += 1

                if not aborted and cons_list and not live_after[cons_list[-1][0]]:
                    j_last = cons_list[-1][0]
                    if not ccmp_chain and len(cons_list) == 1 and cons_list[0][0] == idx + 1:
                        # Adjacent 1-to-1 fast inline fusion (zero _fc temp!)
                        _, pc2, cons = cons_list[0]
                        fused_prod[pc] = {'prod': prod, 'is_adj': True, 'adj_cons': cons, 'adj_cons_pc': pc2, 'evals': []}
                        fused_cons[pc2] = {'cons': cons, 'fc_id': -1}
                        idx = j_last + 1
                        continue
                    if not ccmp_chain:
                        res = _alloc_evals_for_cons(prod, cons_list)
                        if res is not None:
                            evals, cons_fcs = res
                            fused_prod[pc] = {'prod': prod, 'is_adj': False, 'adj_cons': None, 'adj_cons_pc': None, 'evals': evals}
                            for (_, c_pc, c_d), fid in zip(cons_list, cons_fcs):
                                fused_cons[c_pc] = {'cons': c_d, 'fc_id': fid}
                            idx = j_last + 1
                            continue
                    else:
                        # CMP + CCMP/CCMN (+ ...) + 1..4 consumers chain fusion!
                        res = _alloc_evals_for_cons(cur_prod, cons_list)
                        if res is not None:
                            final_evals, cons_fcs = res
                            chain_fc = fc_counter
                            fc_counter += 1
                            fused_prod[pc] = {
                                'prod': prod, 'is_adj': False, 'adj_cons': None, 'adj_cons_pc': None,
                                'evals': [(ccmp_chain[0][2]['cond'], chain_fc)],
                            }
                            for ci_k, (_, cc_pc, cc_d) in enumerate(ccmp_chain):
                                if ci_k + 1 < len(ccmp_chain):
                                    fused_ccmp[cc_pc] = {
                                        'ccmp': cc_d, 'in_fc': chain_fc,
                                        'evals': [(ccmp_chain[ci_k + 1][2]['cond'], chain_fc)],
                                    }
                                else:
                                    fused_ccmp[cc_pc] = {
                                        'ccmp': cc_d, 'in_fc': chain_fc,
                                        'evals': final_evals,
                                    }
                            for (_, c_pc, c_d), fid in zip(cons_list, cons_fcs):
                                fused_cons[c_pc] = {'cons': c_d, 'fc_id': fid}
                            idx = j_last + 1
                            continue

                # Cross-BB single-hop fusion: CMP; ...; CBZ/CBNZ/TBZ/TBNZ (no NZCV); [BB i+1] ... B.cond/CSEL
                if (not aborted and not cons_list and not ccmp_chain and not hit_writer
                        and (not all_labels) and (i + 1 < nbb) and ((i + 1) not in seed_bbs_f)
                        and bb_pred[i + 1] == [i] and live_after[n - 1]):
                    last_pc_b = pcs[-1]
                    lins_b = self.lift(last_pc_b, turbo_mem=True)
                    r_lb, w_lb = _bb_nzcv_rw(last_pc_b, lins_b)
                    if (lins_b.kind == 'bcond' and not r_lb and not w_lb
                            and entry <= lins_b.target < end and lins_b.target in bb_idx
                            and not nzcv_live_in[bb_idx[lins_b.target]]):
                        pcs_n = bb_pcs[i + 1]
                        la_n = bb_live_after[i + 1]
                        c_next = []
                        ok_n = True
                        for jn, pcn in enumerate(pcs_n):
                            if pcn in adrp_fused or pcn in ps_sb_all_pcs:
                                continue
                            if pcn in fused_cons or pcn in fused_ccmp or pcn in fused_prod:
                                ok_n = False
                                break
                            insn = self.lift(pcn, turbo_mem=True)
                            rn, wn = _bb_nzcv_rw(pcn, insn)
                            if rn and wn:
                                ok_n = False
                                break
                            if rn:
                                cn = self._decode_flag_consumer(self.word(pcn), pcn)
                                if cn is None or self._fused_cond_expr(prod, cn['cond'], 'A', 'B') is None:
                                    ok_n = False
                                    break
                                c_next.append((jn, pcn, cn))
                                if len(c_next) > 4:
                                    ok_n = False
                                    break
                                if not la_n[jn]:
                                    break
                                continue
                            if wn:
                                break
                        if ok_n and c_next and not la_n[c_next[-1][0]]:
                            res_n = _alloc_evals_for_cons(prod, c_next)
                            if res_n is not None:
                                evals_n, fcs_n = res_n
                                fused_prod[pc] = {'prod': prod, 'is_adj': False, 'adj_cons': None, 'adj_cons_pc': None, 'evals': evals_n}
                                for (_, c_pc, c_d), fid in zip(c_next, fcs_n):
                                    fused_cons[c_pc] = {'cons': c_d, 'fc_id': fid}
                                idx = n
                                continue
                idx += 1

        # A4-B3: Dead-flag stripping (strip dead CMP/CMN/TST/FCMP/CCMP/FCCMP; flag-free ADDS/SUBS/ANDS/BICS)
        dead_strip_pcs = set()
        dead_arith_pcs = {}
        for pc in nzcv_dead_after_pc:
            if pc in fused_prod or pc in fused_ccmp or pc in fused_cons or pc in adrp_fused or pc in ps_sb_all_pcs:
                continue
            w_d = self.word(pc)
            pd = self._decode_flag_producer(w_d)
            if pd is not None:
                if pd['kind'] == 'fcmp_s' or pd['rd'] == 31:
                    dead_strip_pcs.add(pc)
                    if pd['kind'] == 'fcmp_s':
                        decoded_f32.pop(pc, None)
                else:
                    dead_arith_pcs[pc] = pd
            elif ((w_d & 0xFFE0FC07) == 0x1E602000 or    # FCMP double
                  (w_d & 0x3FE00410) == 0x3A400000 or    # CCMP / CCMN
                  (w_d & 0xFF200C00) == 0x1E200400):     # FCCMP s/d
                dead_strip_pcs.add(pc)

        # Step 3: Exact GPR read/write, 32-bit pointer narrowing proof, register-budgeted promotion & CFG liveness
        used_gprs = set()
        written_gprs = set()
        needs_64 = set()
        sp_ok_u32 = True
        has_arm_calls = False
        has_ppc_calls = False
        loop_uses = Counter()
        nonloop_uses = Counter()
        insn_gpr_rw = {}  # pc -> (reads, may_writes, is_call, must_writes)

        # Detect non-adjacent ADRP + LDR Xd, [Xn, #uimm] loads from immutable RELRO .got pointer slots
        nonadj_got_ld = {}  # pc -> (rd, got_addr)
        for bi in range(nbb):
            adrp_page = {}
            for pc in bb_pcs[bi]:
                if pc in adrp_fused:
                    _, rd_a, _ = adrp_fused[pc]
                    adrp_page.pop(rd_a, None)
                    continue
                w = self.word(pc)
                if (w & 0x9F000000) == 0x90000000:  # ADRP
                    d_a = w & 31
                    if d_a < 31:
                        imm_a = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
                        adrp_page[d_a] = ((pc & ~0xFFF) + (imm_a << 12)) & 0xFFFFFFFFFFFFFFFF
                    continue
                if (w & 0xFFC00000) == 0xF9400000:  # LDR Xd, [Xn, #uimm]
                    rn_l, rd_l = bits(w, 5, 5), w & 31
                    if rn_l in adrp_page and rd_l < 31:
                        ga = (adrp_page[rn_l] + (bits(w, 10, 12) << 3)) & 0xFFFFFFFF
                        if ga in self.got_ptr_slots:
                            nonadj_got_ld[pc] = (rd_l, ga)
                    adrp_page.pop(rd_l, None)
                    continue
                ins_g = self.lift(pc, turbo_mem=True)
                if ins_g.kind in ('bl', 'blr') or (ins_g.kind == 'op' and 'rt_svc(' in ins_g.code):
                    adrp_page.clear()
                elif ins_g.kind == 'op':
                    _, w_tmp = self._gpr_rw_from_code(ins_g.code)
                    for rw_r in w_tmp:
                        adrp_page.pop(rw_r, None)

        # Detect exact prologue callee-save stores (BB 0, before any write/call) and epilogue restores (exit BBs)
        # so saving/restoring caller's 64-bit x19..x30 uses c->x[r] directly and never pollutes needs_64!
        prologue_save_regs = {}    # pc -> set of r in 19..30
        epilogue_restore_regs = {} # pc -> set of r in 19..30
        if not is_split_chunk and not all_labels and nbb > 0:
            if not bb_pred[0]:
                written_p0 = set()
                for pc in bb_pcs[0]:
                    if pc in adrp_fused:
                        written_p0.add(adrp_fused[pc][1])
                        continue
                    ins_p = self.lift(pc, turbo_mem=True)
                    if ins_p.kind in ('bl', 'blr') or (ins_p.kind == 'op' and 'rt_svc(' in ins_p.code):
                        break
                    if ins_p.kind != 'op':
                        break
                    w = self.word(pc)
                    sl_p = self._decode_stp_ldp64(w)
                    if sl_p is not None and sl_p['L'] == 0 and sl_p['rn'] == 31:
                        sv = {r for r in (sl_p['rt'], sl_p['rt2']) if 19 <= r <= 30 and r not in written_p0}
                        if sv:
                            prologue_save_regs[pc] = sv
                    elif (bits(w, 27, 3) == 0b111 and bits(w, 26, 1) == 0 and
                          bits(w, 30, 2) == 3 and bits(w, 22, 2) == 0 and bits(w, 5, 5) == 31 and
                          (bits(w, 24, 2) == 1 or (bits(w, 21, 1) == 0 and bits(w, 10, 2) in (0, 1, 3)))):
                        rt_s = w & 31
                        if 19 <= rt_s <= 30 and rt_s not in written_p0:
                            prologue_save_regs[pc] = {rt_s}
                    _, w_tmp = self._gpr_rw_from_code(ins_p.code)
                    written_p0 |= w_tmp
            for bi in range(nbb):
                if bb_succ[bi] or not bb_pcs[bi]:
                    continue
                last_ins_e = self.lift(bb_pcs[bi][-1], turbo_mem=True)
                if not (last_ins_e.kind == 'ret' or (last_ins_e.kind == 'b' and not (entry <= last_ins_e.target < end))):
                    continue
                blocked_e = set()
                for pc in reversed(bb_pcs[bi][:-1]):
                    if pc in adrp_fused:
                        blocked_e.add(adrp_fused[pc][1])
                        continue
                    ins_e = self.lift(pc, turbo_mem=True)
                    if ins_e.kind in ('bl', 'blr') or (ins_e.kind == 'op' and 'rt_svc(' in ins_e.code):
                        break
                    if ins_e.kind != 'op':
                        break
                    w = self.word(pc)
                    r_tmp, w_tmp = self._gpr_rw_from_code(ins_e.code)
                    sl_e = self._decode_stp_ldp64(w)
                    if sl_e is not None and sl_e['L'] == 1 and sl_e['rn'] == 31:
                        rs = {r for r in (sl_e['rt'], sl_e['rt2']) if 19 <= r <= 30 and r not in blocked_e}
                        if rs:
                            epilogue_restore_regs[pc] = rs
                    elif (bits(w, 27, 3) == 0b111 and bits(w, 26, 1) == 0 and
                          bits(w, 30, 2) == 3 and bits(w, 22, 2) == 1 and bits(w, 5, 5) == 31 and
                          (bits(w, 24, 2) == 1 or (bits(w, 21, 1) == 0 and bits(w, 10, 2) in (0, 1, 3)))):
                        rt_l = w & 31
                        if 19 <= rt_l <= 30 and rt_l not in blocked_e:
                            epilogue_restore_regs[pc] = {rt_l}
                    blocked_e |= r_tmp | w_tmp

        # Out-of-line C helper substrings that turn a leaf ARM64 fn into a PPC32 non-leaf caller
        _PPC_CALL_TOKS = (
            'v_fop_', 'v_fma_', 'v_fpair_', 'v_fidx_', 'v_fcmp_', 'v_faux_', 'v_frint_',
            'v_ftoint_', 'v_ffromint_', 'v_bin_p(', 'v_un(', 'v_s3same64(', 'v_sun64(',
            'v_copy_', 'v_permute(', 'v_ext(', 'v_modimm(', 'v_shift_imm', 'v_mul_idx(',
            'v_ld(', 'v_st(', 'sl_', 'sv_', 'fp_', 'g_ld', 'g_st', 'g_add', 'g_mov', 'g_csel',
            'udiv64(', 'sdiv64(', 'smulh64(', 'umulh64(', 'rbit64(', 'ldx', 'stx', 'lda', 'stl',
            'adc', 'sbc', 'simd_crc32', 'rt_svc(', 'rt_ticks(', 'memset(', 'turbo_f32_sqrt(',
            'turbo_f32_toint_fast(', 'turbo_fp_',
        )

        for bi in range(nbb):
            is_lp = in_loop[bi]
            for pc in bb_pcs[bi]:
                if pc in dead_strip_pcs:
                    insn_gpr_rw[pc] = (set(), set(), False, set())
                    continue
                if pc in adrp_fused:
                    kind, d, addr = adrp_fused[pc]
                    r_s, w_s, must_w = set(), {d}, {d}
                    if kind == 'ld64' and addr in NO_INLINE_LD64_VAS:
                        has_ppc_calls = True
                    used_gprs.add(d)
                    written_gprs.add(d)
                    (loop_uses if is_lp else nonloop_uses)[d] += 1
                    insn_gpr_rw[pc] = (r_s, w_s, False, must_w)
                    continue
                ins = self.lift(pc, turbo_mem=True)
                k = ins.kind
                if k == 'op':
                    r_s, w_s = self._gpr_rw_from_code(ins.code)
                    must_w = set(w_s)
                    if 'g_ld64_r(' in ins.code:
                        m_g = re.search(r'g_ld64_r\(c,\s*(\d+),', ins.code)
                        if m_g:
                            rg = int(m_g.group(1))
                            w_s.add(rg)
                            must_w.add(rg)
                        has_ppc_calls = True
                    pr_skip = prologue_save_regs.get(pc)
                    if pr_skip:
                        r_s -= pr_skip
                    ep_skip = epilogue_restore_regs.get(pc)
                    if ep_skip:
                        w_s -= ep_skip
                        must_w -= ep_skip
                    is_c = 'rt_svc(' in ins.code
                    if is_c:
                        has_arm_calls = True
                        has_ppc_calls = True
                    elif not has_ppc_calls:
                        # Check if op emits an out-of-line C call (note: scalar f32 & PS superblocks don't!)
                        if pc in ps_sb_all_pcs or pc in rodata_tbl_swizzle:
                            pass
                        else:
                            df_chk = decoded_f32.get(pc) if use_f32_fast else None
                            if df_chk is not None and df_chk['op'].startswith('f32_'):
                                if (df_chk['op'] == 'f32_toint' and (df_chk['rm'] != 3 or df_chk['sf'] == 1)) or (df_chk['op'] == 'f32_dp1' and df_chk['opc'] == 3):
                                    has_ppc_calls = True
                            elif any(tok in ins.code for tok in _PPC_CALL_TOKS):
                                has_ppc_calls = True
                    if pc in fused_prod and fused_prod[pc]['prod']['kind'] != 'fcmp_s' and 'sp' in (r_s | w_s):
                        sp_ok_u32 = False
                    # Check sp 32-bit safety
                    if sp_ok_u32 and 'sp' in (r_s | w_s):
                        w_raw = self.word(pc)
                        op0_w = bits(w_raw, 25, 4)
                        is_addsub_sp = ((op0_w & 0b1110) == 0b1000 and bits(w_raw, 23, 3) == 2 and
                                        bits(w_raw, 29, 1) == 0 and bits(w_raw, 5, 5) == 31)
                        is_ldst_sp = ((op0_w & 0b0101) == 0b0100 and bits(w_raw, 5, 5) == 31 and
                                      not (bits(w_raw, 26, 1) == 1 and bits(w_raw, 31, 1) == 0 and
                                           bits(w_raw, 24, 6) in (0b001100, 0b001101)))
                        if not (is_addsub_sp or is_ldst_sp):
                            sp_ok_u32 = False
                elif k == 'bcond':
                    r_s, w_s = self._gpr_rw_from_code(ins.cond)
                    must_w = set()
                    if 'sp' in r_s:
                        sp_ok_u32 = False
                    is_c = False
                elif k == 'bl':
                    t_bl = resolve_t(ins.target)
                    plt_c = classify_plt(t_bl)
                    leaf = None if plt_c else classify_leaf(t_bl)
                    if plt_c and plt_c[0] in ('math_f1', 'math_f2', 'math_d1', 'math_d2'):
                        r_s, w_s, must_w, is_c = set(), {30}, {30}, False
                        has_ppc_calls = True
                        has_arm_calls = True
                    elif plt_c and plt_c[0] == 'libc':
                        r_s, w_s, must_w, is_c = set(), {0}, {0}, True
                        has_arm_calls = True
                        has_ppc_calls = True
                    elif plt_c and plt_c[0] in ('tls_get', 'hk_tls_get'):
                        r_s, w_s, must_w, is_c = {0}, {0}, {0}, False
                    elif plt_c and plt_c[0] == 'tls_set':
                        r_s, w_s, must_w, is_c = {0, 1}, set(), set(), False
                    elif plt_c and plt_c[0] == 'sys_tick':
                        r_s, w_s, must_w, is_c = set(), {0}, {0}, False
                        has_ppc_calls = True
                    elif plt_c and plt_c[0] == 'core_num':
                        r_s, w_s, must_w, is_c = set(), {0}, {0}, False
                        has_ppc_calls = True
                    elif plt_c and plt_c[0] == 'noop_ret':
                        r_s, w_s, must_w, is_c = set(), set(), set(), False
                    elif plt_c and plt_c[0] == 'add_x0_24':
                        r_s, w_s, must_w, is_c = {0}, {0}, {0}, False
                    elif plt_c and plt_c[0] in ('u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5'):
                        r_s, w_s, must_w, is_c = {0}, {0}, {0}, False
                    elif plt_c and plt_c[0] == 'safe_str_term':
                        r_s, w_s, must_w, is_c = {0}, set(), set(), False
                    elif plt_c and plt_c[0] == 'cxa_guard_acquire':
                        r_s, w_s, must_w, is_c = {0}, {0, 30}, {0, 30}, True
                        has_ppc_calls = True
                        has_arm_calls = True
                    elif leaf is not None:
                        r_s = set(leaf['r'])
                        w_s = set(leaf['w'])
                        must_w = set(leaf['must_w'])
                        is_c = False
                        if leaf['uses_sp']:
                            sp_ok_u32 = False
                    else:
                        r_s, w_s, must_w, is_c = set(), {30}, {30}, True
                        has_arm_calls = True
                        has_ppc_calls = True
                elif k == 'blr':
                    rn = bits(self.word(pc), 5, 5)
                    r_s = {rn} if rn != 31 else set()
                    w_s, must_w = {30}, {30}
                    is_c = True
                    has_arm_calls = True
                    has_ppc_calls = True
                elif k == 'br':
                    rn = bits(self.word(pc), 5, 5)
                    r_s = {rn} if rn != 31 else set()
                    w_s, must_w, is_c = set(), set(), False
                else:
                    r_s, w_s, must_w, is_c = set(), set(), set(), False
                used_gprs |= r_s | w_s
                written_gprs |= w_s
                # Count real register uses/defs (exclude implicit call x30 write)
                u_cnt = (r_s | (set() if is_c else w_s))
                for r_u in u_cnt:
                    (loop_uses if is_lp else nonloop_uses)[r_u] += 1
                insn_gpr_rw[pc] = (r_s, w_s, is_c, must_w)

        CALLER_SAVED_GPRS = set(range(19)) | {30}
        CALLEE_SAVED_GPRS = set(range(19, 30)) | {'sp'}
        CALL_INPUT_GPRS = set(range(9)) | CALLEE_SAVED_GPRS

        def _libc_in_mask(sym):
            if sym == 'strlen':
                return {0}
            if sym == 'strcmp':
                return {0, 1}
            return {0, 1, 2}

        def _call_input_mask(t, plt_c=None):
            """Exact conservative GPR input mask for BL/tail-B to target t (A4-B5 cross-shard & nn::os)."""
            if plt_c and plt_c[0] == 'libc':
                return _libc_in_mask(plt_c[1])
            if plt_c and plt_c[0] == 'sead_cs':
                return {0} | CALLEE_SAVED_GPRS
            if plt_c and plt_c[0] == 'got':
                sym = plt_c[1]
                if sym in NN_OS_NOARG_SYMS:
                    return CALLEE_SAVED_GPRS
                if sym in NN_OS_ARG0_SYMS:
                    return {0} | CALLEE_SAVED_GPRS
            if plt_c is None and t not in self.scratch_in_targets and t not in self.setjmp:
                c_args = self.callee_arg_reads.get(t)
                if c_args is not None:
                    return c_args | CALLEE_SAVED_GPRS
            return CALL_INPUT_GPRS

        def _call_use_gprs(pc, ins, reg_set):
            if ins.kind == 'op':  # rt_svc
                return set(reg_set)
            if ins.kind == 'bl':
                t = resolve_t(ins.target)
                plt_c = classify_plt(t)
                if plt_c and plt_c[0] == 'cxa_guard_acquire':
                    return reg_set & ({0} | CALLEE_SAVED_GPRS)
                if plt_c and plt_c[0] == 'libc':
                    return reg_set & _libc_in_mask(plt_c[1])
                if t in self.setjmp or t in self.scratch_in_targets:
                    return set(reg_set)
                return reg_set & _call_input_mask(t, plt_c)
            if ins.kind == 'blr':
                rn = bits(self.word(pc), 5, 5)
                res = reg_set & CALL_INPUT_GPRS
                if rn != 31 and rn in reg_set:
                    res = res | {rn}
                return res
            return set(reg_set)

        def _is_standard_call(ins):
            if ins.kind == 'blr':
                return True
            if ins.kind == 'bl':
                t = resolve_t(ins.target)
                if t in self.setjmp or t in self.scratch_in_targets:
                    return False
                plt_c = classify_plt(t)
                if plt_c and plt_c[0] in ('cxa_guard_acquire', 'libc'):
                    return False
                return True
            return False

        def _run_gpr_liveness(reg_set, rfa, call_flushes=None, exit_flushes=None):
            abi_ret = reg_set if rfa else (reg_set & (set(range(8)) | set(range(19, 31)) | {'sp'}))
            b_use = [set() for _ in range(nbb)]
            b_def = [set() for _ in range(nbb)]
            b_exit = [set() for _ in range(nbb)]
            for i in range(nbb):
                u, d = set(), set()
                for pc in bb_pcs[i]:
                    r_s, w_s, is_c, must_w = insn_gpr_rw[pc]
                    if is_c:
                        ins_c = self.lift(pc, turbo_mem=True)
                        if call_flushes is not None:
                            cu = call_flushes.get(pc, set()) & reg_set
                        else:
                            cu = _call_use_gprs(pc, ins_c, reg_set)
                        u |= (cu - d)
                        if _is_standard_call(ins_c):
                            d |= (CALLER_SAVED_GPRS & reg_set)
                        else:
                            d |= (must_w & reg_set)
                    else:
                        u |= ((r_s & reg_set) - d)
                        d |= (must_w & reg_set)
                b_use[i] = u
                b_def[i] = d
                if exit_flushes is not None:
                    b_exit[i] = exit_flushes[i] & reg_set
                elif bb_pcs[i]:
                    last_ins = self.lift(bb_pcs[i][-1], turbo_mem=True)
                    k = last_ins.kind
                    if k == 'ret':
                        b_exit[i] = set(abi_ret)
                    elif k == 'b' and not (entry <= last_ins.target < end):
                        t_e = resolve_t(last_ins.target)
                        plt_e = classify_plt(t_e)
                        if plt_e and plt_e[0] == 'libc':
                            b_exit[i] = reg_set & (abi_ret | _libc_in_mask(plt_e[1]))
                        elif t_e not in self.scratch_in_targets and t_e not in self.setjmp and not rfa:
                            b_exit[i] = reg_set & (_call_input_mask(t_e, plt_e) | {30})
                        else:
                            b_exit[i] = set(reg_set)
                    elif k == 'br':
                        b_exit[i] = set(reg_set)
                    elif k == 'bcond' and not (entry <= last_ins.target < end):
                        b_exit[i] = set(reg_set)
                    elif k == 'trap':
                        b_exit[i] = set(reg_set)
                    elif i == nbb - 1 and k not in ('b', 'br', 'ret', 'trap'):
                        b_exit[i] = set(reg_set)
            lv_in = [set() for _ in range(nbb)]
            lv_out = [set(b_exit[i]) for i in range(nbb)]
            ch = True
            while ch:
                ch = False
                for i in range(nbb - 1, -1, -1):
                    out_s = set(b_exit[i])
                    for s in bb_succ[i]:
                        out_s |= lv_in[s]
                    in_s = b_use[i] | (out_s - b_def[i])
                    if out_s != lv_out[i] or in_s != lv_in[i]:
                        lv_out[i] = out_s
                        lv_in[i] = in_s
                        ch = True
            c_la = {}
            for i in range(nbb):
                lv = set(lv_out[i])
                for pc in reversed(bb_pcs[i]):
                    r_s, w_s, is_c, must_w = insn_gpr_rw[pc]
                    if is_c:
                        ins_c = self.lift(pc, turbo_mem=True)
                        c_la[pc] = set(lv)
                        if call_flushes is not None:
                            cu = call_flushes.get(pc, set()) & reg_set
                        else:
                            cu = _call_use_gprs(pc, ins_c, reg_set)
                        if _is_standard_call(ins_c):
                            lv = (lv - CALLER_SAVED_GPRS) | cu
                        else:
                            lv = (lv - (must_w & reg_set)) | cu
                    else:
                        lv = (lv - (must_w & reg_set)) | (r_s & reg_set)
            return lv_in, lv_out, c_la, abi_ret

        # Preliminary liveness over ALL used GPRs to detect outlined ret_flush_all & call_crossings
        ret_flush_all = is_split_chunk or (entry in self.ret_flush_all_set)
        if not all_labels and used_gprs:
            raw_in, _, raw_cla, _ = _run_gpr_liveness(used_gprs, ret_flush_all)
            if not ret_flush_all and nbb > 0 and any(r in raw_in[0] for r in range(9, 19)):
                ret_flush_all = True
                raw_in, _, raw_cla, _ = _run_gpr_liveness(used_gprs, True)

            call_crossings = Counter()
            for pc, la_s in raw_cla.items():
                ins_c = self.lift(pc, turbo_mem=True)
                if ins_c.kind == 'bl':
                    plt_c = classify_plt(resolve_t(ins_c.target))
                    if plt_c and plt_c[0] == 'cxa_guard_acquire':
                        continue
                for r in la_s:
                    if r in CALLER_SAVED_GPRS:
                        call_crossings[r] += 1

            # A3 Leap #1A Exact 7-Level Pointer/32-Bit Value Lattice + Pass 2 Backward need_hi32 + Pass 3 cpu_hi0
            # Lattice: V_TOP=0 < V_ZERO=1 < V_SMALL=2 (<0x1000000) < V_NZPTR=3 ([0x1000,0x50000000))
            #          < V_PTR=4 ([0,0x50000000)) < V_U32=5 (<2^32) < V_UNK=6
            V_TOP, V_ZERO, V_SMALL, V_NZPTR, V_PTR, V_U32, V_UNK = 0, 1, 2, 3, 4, 5, 6

            def _vjoin(a_v, b_v):
                if a_v == V_TOP:
                    return b_v
                if b_v == V_TOP:
                    return a_v
                if a_v == b_v:
                    return a_v
                hi_v = a_v if a_v > b_v else b_v
                if hi_v == V_NZPTR:
                    return V_PTR  # V_ZERO/V_SMALL U V_NZPTR may be < 0x1000
                return hi_v

            def _classify_leap1a_ring(w_r, pc_r, ep_skip_r):
                """Shared Pass 2 / Pass 3 classifier for 64-bit ring ops narrowable to pure 32-bit."""
                if (pc_r in adrp_fused or pc_r in fused_prod or pc_r in fused_ccmp or pc_r in fused_cons
                        or pc_r in dead_strip_pcs or pc_r in ps_sb_all_pcs
                        or pc_r in prologue_save_regs or pc_r in epilogue_restore_regs):
                    return None
                if pc_r in dead_arith_pcs:
                    da_p = dead_arith_pcs[pc_r]
                    if not da_p['sf']:
                        return None
                    rd_r = da_p['rd']
                    if rd_r >= 31:
                        return None
                    if (w_r & 0xBF800000) == 0xB1000000:  # ADDS/SUBS Xd, Xn/SP, #imm12
                        rn_r = bits(w_r, 5, 5)
                        if rn_r == 31 and not sp_ok_u32:
                            return None
                        return {'kind': 'addsub_imm', 'rd': rd_r, 'rn': rn_r, 'is_sub': bits(w_r, 30, 1),
                                'imm': bits(w_r, 10, 12) << (12 if bits(w_r, 22, 1) else 0),
                                'srcs': () if rn_r == 31 else (rn_r,)}
                    if (w_r & 0xBFE00000) == 0xAB000000 and bits(w_r, 22, 2) == 0:  # ADDS/SUBS sh==0
                        rn_r, rm_r, amt_r = bits(w_r, 5, 5), bits(w_r, 16, 5), bits(w_r, 10, 6)
                        srcs_r = tuple(r for r in ((rn_r,) if amt_r >= 32 else (rn_r, rm_r)) if r < 31)
                        return {'kind': 'addsub_sh0', 'rd': rd_r, 'rn': rn_r, 'rm': rm_r,
                                'is_sub': bits(w_r, 30, 1), 'amt': amt_r, 'srcs': srcs_r}
                    if (w_r & 0xBFE00000) == 0xAB200000 and bits(w_r, 10, 3) <= 4:  # ADDS/SUBS ext
                        rn_r, rm_r = bits(w_r, 5, 5), bits(w_r, 16, 5)
                        if rn_r == 31 and not sp_ok_u32:
                            return None
                        return {'kind': 'addsub_ext', 'rd': rd_r, 'rn': rn_r, 'rm': rm_r,
                                'is_sub': bits(w_r, 30, 1), 'opt': bits(w_r, 13, 3), 'amt': bits(w_r, 10, 3),
                                'srcs': tuple(r for r in (rn_r, rm_r) if r < 31)}
                    if (w_r & 0xFF800000) == 0xF2000000:  # ANDS Xd, Xn, #imm
                        try:
                            imm_b, _ = decode_bit_masks(bits(w_r, 22, 1), bits(w_r, 10, 6), bits(w_r, 16, 6), 64, True)
                        except Unsupported:
                            return None
                        rn_r = bits(w_r, 5, 5)
                        return {'kind': 'bit_imm', 'rd': rd_r, 'rn': rn_r, 'opc': 0,
                                'imm32': imm_b & 0xFFFFFFFF, 'srcs': (rn_r,) if rn_r < 31 else ()}
                    if (w_r & 0xFF000000) == 0xEA000000 and bits(w_r, 22, 2) == 0:  # ANDS/BICS sh==0
                        rn_r, rm_r, amt_r = bits(w_r, 5, 5), bits(w_r, 16, 5), bits(w_r, 10, 6)
                        srcs_r = tuple(r for r in ((rn_r,) if amt_r >= 32 else (rn_r, rm_r)) if r < 31)
                        return {'kind': 'bit_sh0', 'rd': rd_r, 'rn': rn_r, 'rm': rm_r,
                                'opc': 0, 'N': bits(w_r, 21, 1), 'amt': amt_r, 'srcs': srcs_r}
                    return None
                # Non-WB LDR Xd, [ea]
                if (w_r & 0xFFC00000) == 0xF9400000 or (w_r & 0xFFE00C00) in (0xF8400000, 0xF8600800):
                    rd_r = w_r & 31
                    if rd_r < 31 and rd_r not in ep_skip_r:
                        return {'kind': 'ld64', 'rd': rd_r, 'srcs': ()}
                    return None
                # ADD/SUB Xd, Xn/SP, #imm12 (64-bit, non-flag)
                if (w_r & 0xBF800000) == 0x91000000:
                    rd_r, rn_r = w_r & 31, bits(w_r, 5, 5)
                    if rd_r < 31 and (rn_r < 31 or sp_ok_u32):
                        return {'kind': 'addsub_imm', 'rd': rd_r, 'rn': rn_r, 'is_sub': bits(w_r, 30, 1),
                                'imm': bits(w_r, 10, 12) << (12 if bits(w_r, 22, 1) else 0),
                                'srcs': () if rn_r == 31 else (rn_r,)}
                    return None
                # ADD/SUB Xd, Xn, Xm {, LSL #amt} (64-bit, sh==0)
                if (w_r & 0xBFE00000) == 0x8B000000 and bits(w_r, 22, 2) == 0:
                    rd_r, rn_r, rm_r, amt_r = w_r & 31, bits(w_r, 5, 5), bits(w_r, 16, 5), bits(w_r, 10, 6)
                    if rd_r < 31:
                        srcs_r = tuple(r for r in ((rn_r,) if amt_r >= 32 else (rn_r, rm_r)) if r < 31)
                        return {'kind': 'addsub_sh0', 'rd': rd_r, 'rn': rn_r, 'rm': rm_r,
                                'is_sub': bits(w_r, 30, 1), 'amt': amt_r, 'srcs': srcs_r}
                    return None
                # ADD/SUB Xd, Xn/SP, Rm, ext #amt (64-bit)
                if (w_r & 0xBFE00000) == 0x8B200000 and bits(w_r, 10, 3) <= 4:
                    rd_r, rn_r, rm_r = w_r & 31, bits(w_r, 5, 5), bits(w_r, 16, 5)
                    if rd_r < 31 and (rn_r < 31 or sp_ok_u32):
                        return {'kind': 'addsub_ext', 'rd': rd_r, 'rn': rn_r, 'rm': rm_r,
                                'is_sub': bits(w_r, 30, 1), 'opt': bits(w_r, 13, 3), 'amt': bits(w_r, 10, 3),
                                'srcs': tuple(r for r in (rn_r, rm_r) if r < 31)}
                    return None
                # MADD/MSUB/SMADDL/SMSUBL/UMADDL/UMSUBL (64-bit)
                if (w_r & 0xFF000000) == 0x9B000000 and bits(w_r, 21, 3) in (0, 1, 5):
                    rd_r, rn_r, rm_r, ra_r = w_r & 31, bits(w_r, 5, 5), bits(w_r, 16, 5), bits(w_r, 10, 5)
                    if rd_r < 31:
                        op31 = bits(w_r, 21, 3)
                        # Note: for SMADDL/UMADDL, rn/rm are 32-bit; ra is 64-bit. All 3 only need lo32 mod 2^32!
                        srcs_r = tuple(r for r in ((ra_r,) if op31 in (1, 5) else (rn_r, rm_r, ra_r)) if r < 31)
                        return {'kind': 'madd64', 'rd': rd_r, 'rn': rn_r, 'rm': rm_r, 'ra': ra_r,
                                'is_sub': bits(w_r, 15, 1), 'op31': op31, 'srcs': srcs_r}
                    return None
                # 64-bit bitwise shifted (AND/ORR/EOR/BIC/ORN/EON, sh==0)
                if (w_r & 0x9F000000) == 0x8A000000 and bits(w_r, 29, 2) in (0, 1, 2) and bits(w_r, 22, 2) == 0:
                    rd_r, rn_r, rm_r, amt_r = w_r & 31, bits(w_r, 5, 5), bits(w_r, 16, 5), bits(w_r, 10, 6)
                    if rd_r < 31:
                        srcs_r = tuple(r for r in ((rn_r,) if amt_r >= 32 else (rn_r, rm_r)) if r < 31)
                        return {'kind': 'bit_sh0', 'rd': rd_r, 'rn': rn_r, 'rm': rm_r,
                                'opc': bits(w_r, 29, 2), 'N': bits(w_r, 21, 1), 'amt': amt_r, 'srcs': srcs_r}
                    return None
                # 64-bit bitwise immediate (AND/ORR/EOR)
                if (w_r & 0x9F800000) == 0x92000000 and bits(w_r, 29, 2) in (0, 1, 2):
                    rd_r, rn_r = w_r & 31, bits(w_r, 5, 5)
                    if rd_r < 31:
                        try:
                            imm_b, _ = decode_bit_masks(bits(w_r, 22, 1), bits(w_r, 10, 6), bits(w_r, 16, 6), 64, True)
                        except Unsupported:
                            return None
                        return {'kind': 'bit_imm', 'rd': rd_r, 'rn': rn_r, 'opc': bits(w_r, 29, 2),
                                'imm32': imm_b & 0xFFFFFFFF, 'imm64': imm_b,
                                'srcs': (rn_r,) if rn_r < 31 else ()}
                    return None
                # 64-bit MOVZ / MOVN
                if (w_r & 0x9F800000) == 0x92800000 and bits(w_r, 29, 2) in (0, 2):
                    rd_r, hw_r, imm16_r = w_r & 31, bits(w_r, 21, 2), bits(w_r, 5, 16)
                    if rd_r < 31:
                        val64 = (imm16_r << (hw_r * 16)) if bits(w_r, 29, 2) == 2 else (~(imm16_r << (hw_r * 16)) & ones(64))
                        return {'kind': 'movz64', 'rd': rd_r, 'val32': val64 & 0xFFFFFFFF, 'val64': val64, 'srcs': ()}
                    return None
                # Unfused 64-bit CSEL / CSINC / CSINV / CSNEG
                if (w_r & 0xBFE00800) == 0x9A800000 and bits(w_r, 12, 4) < 14:
                    rd_r, rn_r, rm_r = w_r & 31, bits(w_r, 5, 5), bits(w_r, 16, 5)
                    if rd_r < 31:
                        return {'kind': 'csel64', 'rd': rd_r, 'rn': rn_r, 'rm': rm_r,
                                'cond': bits(w_r, 12, 4), 'op': bits(w_r, 30, 1), 'o2': bits(w_r, 10, 2),
                                'srcs': tuple(r for r in (rn_r, rm_r) if r < 31)}
                    return None
                return None

            pc_info = {}     # pc -> (deref_r, zero32_r, ptr_r, hard64_r, defs, prop_edges)
            leap1a_ring = {} # pc -> ring op descriptor (shared between Pass 2 & Pass 3!)
            null_chk_bb = {} # bi -> (reg, nz_target_bi)
            for bi in range(nbb):
                pcs_b = bb_pcs[bi]
                for p_i, pc in enumerate(pcs_b):
                    deref_r, zero32_r, ptr_r, hard64_r = set(), set(), set(), set()
                    defs = []        # (r, dkind, darg)
                    prop_edges = []  # (rd, src, kind)
                    if pc in dead_strip_pcs:
                        pc_info[pc] = (deref_r, zero32_r, ptr_r, hard64_r, defs, prop_edges)
                        continue
                    if pc in adrp_fused:
                        fk, d_a, addr_a = adrp_fused[pc]
                        if fk == 'add':
                            if 0x1000 <= addr_a < 0x50000000:
                                defs.append((d_a, 'nzptr', None))
                            elif addr_a < 0x50000000:
                                defs.append((d_a, 'ptr', None))
                            elif addr_a < 0x100000000:
                                defs.append((d_a, 'u32', None))
                            else:
                                defs.append((d_a, 'hard64_w', None))
                        elif fk == 'ld32':
                            defs.append((d_a, 'u32', None))
                        elif fk == 'ld64':
                            if addr_a in NO_INLINE_LD64_VAS:
                                defs.append((d_a, 'hard64_w', None))
                            elif addr_a in self.got_ptr_slots:
                                defs.append((d_a, 'ptr', None))
                            else:
                                defs.append((d_a, 'unknown_can_d1', None))
                        pc_info[pc] = (deref_r, zero32_r, ptr_r, hard64_r, defs, prop_edges)
                        continue
                    w = self.word(pc)
                    ins = self.lift(pc, turbo_mem=True)
                    k = ins.kind
                    r_s, w_s, is_c, _ = insn_gpr_rw[pc]
                    pr_skip = prologue_save_regs.get(pc, ())
                    ep_skip = epilogue_restore_regs.get(pc, ())

                    # Any load/store class instruction (non-literal) dereferences base rn!
                    op0_w = bits(w, 25, 4)
                    if k == 'op' and (op0_w & 0b0101) == 0b0100 and bits(w, 27, 3) != 0b011:
                        rn_ls = bits(w, 5, 5)
                        if rn_ls < 31:
                            deref_r.add(rn_ls)

                    if k == 'op':
                        ring_d = _classify_leap1a_ring(w, pc, ep_skip)
                        if ring_d is not None:
                            leap1a_ring[pc] = ring_d
                        bf_chk = self._decode_fast_bitfield(w)
                        sl_chk = self._decode_stp_ldp64(w)
                        if 'g_ld64_r(' in ins.code:
                            m_g = re.search(r'g_ld64_r\(c,\s*(\d+),', ins.code)
                            if m_g:
                                defs.append((int(m_g.group(1)), 'hard64_w', None))
                        elif pc in nonadj_got_ld:
                            rd_g, _ = nonadj_got_ld[pc]
                            if rd_g < 31:
                                defs.append((rd_g, 'ptr', None))
                        elif pc in fused_prod:
                            fp_d = fused_prod[pc]
                            prod = fp_d['prod']
                            if prod['kind'] != 'fcmp_s':
                                if prod['sf']:
                                    m_b32 = _RE_LIT64_CONST.match(prod['b']) if (prod['kind'] == 'ands' and not prod.get('inv_b')) else None
                                    if m_b32 is not None and int(m_b32.group(1), 16) < 0x100000000:
                                        if prod['rd'] < 31:
                                            defs.append((prod['rd'], 'u32', None))
                                    elif prod['kind'] == 'subs' and prod['rd'] == 31 and re.fullmatch(r'c->x\[\d+\]', prod['a'].strip()):
                                        ra = int(prod['a'].strip()[5:-1])
                                        pb_s = prod['b'].strip()
                                        m_pb_lit = _RE_LIT64_CONST.match(pb_s)
                                        m_pb_reg = re.fullmatch(r'c->x\[(\d+)\]', pb_s)
                                        if m_pb_lit is not None and int(m_pb_lit.group(1), 16) < 0x100000000:
                                            zero32_r.add(ra)
                                            if int(m_pb_lit.group(1), 16) == 0 and fp_d['is_adj']:
                                                cons_f = fp_d['adj_cons']
                                                cons_pc = fp_d['adj_cons_pc']
                                                if cons_f['kind'] == 'bcond' and cons_f['cond'] in (0, 1) and cons_pc == pcs_b[-1]:
                                                    tgt_bi = bb_idx.get(cons_f['target'])
                                                    nz_bi = (bi + 1) if cons_f['cond'] == 0 else tgt_bi
                                                    if nz_bi is not None and 0 <= nz_bi < nbb:
                                                        null_chk_bb[bi] = (ra, nz_bi)
                                        elif m_pb_reg is not None:
                                            zero32_r.add(ra)
                                            zero32_r.add(int(m_pb_reg.group(1)))
                                        else:
                                            self._check_code_gpr_64(prod['a'] + '; ' + prod['b'] + ';', hard64_r)
                                    else:
                                        self._check_code_gpr_64(prod['a'] + '; ' + prod['b'] + ';', hard64_r)
                                        if prod['rd'] < 31:
                                            defs.append((prod['rd'], 'hard64_w', None))
                                else:
                                    self._check_code_gpr_64(prod['a'] + '; ' + prod['b'] + ';', hard64_r)
                                    if prod['rd'] < 31:
                                        defs.append((prod['rd'], 'u32', None))
                        elif pc in fused_ccmp:
                            cc_p = fused_ccmp[pc]['ccmp']
                            if cc_p['sf']:
                                if cc_p['kind'] == 'subs' and re.fullmatch(r'c->x\[\d+\]', cc_p['a'].strip()):
                                    ra = int(cc_p['a'].strip()[5:-1])
                                    pb_s = cc_p['b'].strip()
                                    m_pb_lit = _RE_LIT64_CONST.match(pb_s)
                                    m_pb_reg = re.fullmatch(r'c->x\[(\d+)\]', pb_s)
                                    if m_pb_lit is not None and int(m_pb_lit.group(1), 16) < 0x100000000:
                                        zero32_r.add(ra)
                                    elif m_pb_reg is not None:
                                        zero32_r.add(ra)
                                        zero32_r.add(int(m_pb_reg.group(1)))
                                    else:
                                        self._check_code_gpr_64(cc_p['a'] + '; ' + cc_p['b'] + ';', hard64_r)
                                else:
                                    self._check_code_gpr_64(cc_p['a'] + '; ' + cc_p['b'] + ';', hard64_r)
                        elif pc in fused_cons:
                            cons = fused_cons[pc]['cons']
                            if cons['kind'] == 'csel':
                                if cons['sf']:
                                    rd_c, rn_c, rm_c = cons['rd'], cons['rn'], cons['rm']
                                    if cons['op'] == 0 and cons['o2'] == 0 and rd_c < 31:
                                        defs.append((rd_c, 'csel', (rn_c, rm_c)))
                                        if rn_c < 31:
                                            prop_edges.append((rd_c, rn_c, 'csel'))
                                        if rm_c < 31:
                                            prop_edges.append((rd_c, rm_c, 'csel'))
                                    else:
                                        for rx in (rd_c, rn_c, rm_c):
                                            if rx < 31:
                                                hard64_r.add(rx)
                                        if rd_c < 31:
                                            defs.append((rd_c, 'hard64_w', None))
                                elif cons['rd'] < 31:
                                    defs.append((cons['rd'], 'u32', None))
                        elif pc in dead_arith_pcs:
                            da_p = dead_arith_pcs[pc]
                            rd_da = da_p['rd']
                            if not da_p['sf']:
                                if rd_da < 31:
                                    defs.append((rd_da, 'u32', None))
                            else:
                                # Flag-free 64-bit arithmetic (ring op if classified above)
                                if rd_da < 31:
                                    m_b32 = _RE_LIT64_CONST.match(da_p['b']) if (da_p['kind'] == 'ands' and not da_p.get('inv_b')) else None
                                    if m_b32 is not None and int(m_b32.group(1), 16) < 0x100000000:
                                        defs.append((rd_da, 'u32', None))
                                    elif (w & 0xFF800000) == 0xB1000000:  # ADDS imm12
                                        rn_i = bits(w, 5, 5)
                                        if rn_i == 31:
                                            defs.append((rd_da, 'nzptr' if sp_ok_u32 else 'hard64_w', None))
                                        else:
                                            ptr_r.add(rn_i)
                                            defs.append((rd_da, 'add_ptr', rn_i))
                                            prop_edges.append((rd_da, rn_i, 'add_ptr'))
                                    elif (w & 0xFF800000) == 0xF1000000:  # SUBS imm12
                                        rn_i = bits(w, 5, 5)
                                        imm_s = bits(w, 10, 12) << (12 if bits(w, 22, 1) else 0)
                                        if rn_i == 31:
                                            defs.append((rd_da, ('nzptr' if imm_s <= 0xFFF else 'ptr') if sp_ok_u32 else 'hard64_w', None))
                                        else:
                                            defs.append((rd_da, 'sub_ptr_imm', (rn_i, imm_s)))
                                            prop_edges.append((rd_da, rn_i, 'sub_ptr_imm'))
                                    else:
                                        defs.append((rd_da, 'unknown_can_d1', None))
                        elif use_f32_fast and pc in decoded_f32 and decoded_f32[pc]['op'].startswith('f32_'):
                            df = decoded_f32[pc]
                            op = df['op']
                            if op in ('f32_ld_x', 'f32_st_x'):
                                pass  # A3: reg-offset index only uses (uint32_t)rm << sh, never hard64!
                            elif op in ('f32_ld_s', 'f32_st_s'):
                                if df['kind'] in (1, 3) and df['rn'] < 31:
                                    off_s = sext(df['imm9'], 9)
                                    rn_w = df['rn']
                                    if off_s >= 0:
                                        defs.append((rn_w, 'add_ptr', rn_w))
                                        prop_edges.append((rn_w, rn_w, 'add_ptr'))
                                    else:
                                        defs.append((rn_w, 'sub_ptr_imm', (rn_w, -off_s)))
                                        prop_edges.append((rn_w, rn_w, 'sub_ptr_imm'))
                            elif op in ('f32_ldp', 'f32_stp'):
                                if df['mode'] in (1, 3) and df['rn'] < 31:
                                    off_p = sext(df['imm7'], 7) << 2
                                    rn_w = df['rn']
                                    if off_p >= 0:
                                        defs.append((rn_w, 'add_ptr', rn_w))
                                        prop_edges.append((rn_w, rn_w, 'add_ptr'))
                                    else:
                                        defs.append((rn_w, 'sub_ptr_imm', (rn_w, -off_p)))
                                        prop_edges.append((rn_w, rn_w, 'sub_ptr_imm'))
                            elif op == 'f32_fromint' and df['sf'] and df['n'] < 31:
                                hard64_r.add(df['n'])
                            elif op == 'f32_toint' and df['d'] < 31:
                                defs.append((df['d'], 'hard64_w' if df['sf'] else 'u32', None))
                            elif op == 'f32_to_gpr' and df['d'] < 31:
                                defs.append((df['d'], 'u32', None))
                        elif sl_chk is not None:
                            if sl_chk['mode'] in (1, 3) and sl_chk['rn'] < 31:
                                rn_w = sl_chk['rn']
                                off_p = sl_chk['off']
                                if off_p >= 0:
                                    defs.append((rn_w, 'add_ptr', rn_w))
                                    prop_edges.append((rn_w, rn_w, 'add_ptr'))
                                else:
                                    defs.append((rn_w, 'sub_ptr_imm', (rn_w, -off_p)))
                                    prop_edges.append((rn_w, rn_w, 'sub_ptr_imm'))
                            if sl_chk['L'] == 0:
                                for rt_s in (sl_chk['rt'], sl_chk['rt2']):
                                    if rt_s < 31 and rt_s not in pr_skip:
                                        zero32_r.add(rt_s)
                            else:
                                for rt_l in (sl_chk['rt'], sl_chk['rt2']):
                                    if rt_l < 31 and rt_l not in ep_skip:
                                        defs.append((rt_l, 'unknown_can_d1', None))
                        elif (op0_w & 0b0101) == 0b0100 and bits(w, 26, 1) == 0 and bits(w, 24, 6) == 0b001000:
                            # A3: ldx/stx/lda/stl exclusive & acquire/release (base rn is dereferenced, NEVER hard64!)
                            sz_e, o2_e, L_e, rs_e, rt_e = (bits(w, 30, 2), bits(w, 23, 1), bits(w, 22, 1),
                                                           bits(w, 16, 5), bits(w, 0, 5))
                            if L_e:
                                if rt_e < 31:
                                    defs.append((rt_e, 'u32' if sz_e < 3 else 'unknown_can_d1', None))
                            else:
                                if sz_e == 3 and rt_e < 31:
                                    zero32_r.add(rt_e)
                                if o2_e == 0 and rs_e < 31:
                                    defs.append((rs_e, 'u32', None))
                        elif bf_chk is not None:
                            if bf_chk['rn_needs_64'] and bf_chk['rn'] < 31:
                                hard64_r.add(bf_chk['rn'])
                            if bf_chk['rd'] < 31:
                                defs.append((bf_chk['rd'], 'unknown_no_d1' if bf_chk['rd_needs_64'] else 'u32', None))
                        elif (w & 0x9F000000) in (0x90000000, 0x10000000):  # ADRP / ADR
                            rd_a = w & 31
                            if rd_a < 31:
                                imm_a = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
                                val_a = (((pc & ~0xFFF) + (imm_a << 12)) if (w & 0x80000000) else (pc + imm_a)) & 0xFFFFFFFFFFFFFFFF
                                defs.append((rd_a, 'nzptr' if 0x1000 <= val_a < 0x50000000 else ('ptr' if val_a < 0x50000000 else ('u32' if val_a < 0x100000000 else 'hard64_w')), None))
                        elif (w & 0x7FE0FFE0) == 0x2A0003E0 and (w & 31) < 31 and bits(w, 16, 5) == 31:  # MOV Wd/Xd, WZR/XZR -> V_ZERO
                            defs.append((w & 31, 'zero', None))
                        elif (w & 0xFFE0FFE0) == 0xAA0003E0 and (w & 31) < 31 and bits(w, 16, 5) < 31:  # MOV Xd, Xm
                            rd_m, rm_m = w & 31, bits(w, 16, 5)
                            defs.append((rd_m, 'mov', rm_m))
                            prop_edges.append((rd_m, rm_m, 'mov'))
                        elif (w & 0xFF800000) == 0x91000000 and (w & 31) < 31:  # ADD Xd, Xn/SP, #imm12
                            rd_i, rn_i = w & 31, bits(w, 5, 5)
                            if rn_i == 31:
                                defs.append((rd_i, 'nzptr' if sp_ok_u32 else 'hard64_w', None))
                            else:
                                ptr_r.add(rn_i)
                                defs.append((rd_i, 'add_ptr', rn_i))
                                prop_edges.append((rd_i, rn_i, 'add_ptr'))
                        elif (w & 0xFF800000) == 0xD1000000 and (w & 31) < 31:  # SUB Xd, Xn/SP, #imm12
                            rd_i, rn_i = w & 31, bits(w, 5, 5)
                            imm_s = bits(w, 10, 12) << (12 if bits(w, 22, 1) else 0)
                            if rn_i == 31:
                                defs.append((rd_i, ('nzptr' if imm_s <= 0xFFF else 'ptr') if sp_ok_u32 else 'hard64_w', None))
                            else:
                                defs.append((rd_i, 'sub_ptr_imm', (rn_i, imm_s)))
                                prop_edges.append((rd_i, rn_i, 'sub_ptr_imm'))
                        elif (w & 0xFFE0FC00) == 0x8B000000 and (w & 31) < 31 and bits(w, 5, 5) < 31 and bits(w, 16, 5) < 31:
                            # ADD Xd, Xn, Xm (unshifted 64-bit reg+reg ADD: exact 32-bit when V_PTR + V_SMALL!)
                            rd_a, rn_a, rm_a = w & 31, bits(w, 5, 5), bits(w, 16, 5)
                            defs.append((rd_a, 'add_reg_ptr', (rn_a, rm_a)))
                            prop_edges.append((rd_a, rn_a, 'add_reg_ptr'))
                            prop_edges.append((rd_a, rm_a, 'add_reg_ptr'))
                        elif (w & 0x7F800000) == 0x52800000 and (w & 31) < 31 and bits(w, 21, 2) == 0:  # MOVZ Wd/Xd, #imm16 (hw=0)
                            imm16_z = bits(w, 5, 16)
                            defs.append((w & 31, 'zero' if imm16_z == 0 else 'small', None))
                        elif (w & 0xFF800000) == 0x72800000 and (w & 31) < 31 and bits(w, 21, 2) == 1 and bits(w, 5, 16) < 0x100:  # MOVK Wd, #imm<0x100, LSL #16
                            defs.append((w & 31, 'movk_small', w & 31))
                        elif (w & 0xFFC00000) == 0xF9400000 or (w & 0xFFE00C00) in (0xF8400000, 0xF8600800):  # non-wb LDR Xd
                            rd_l = w & 31
                            if rd_l < 31 and rd_l not in ep_skip:
                                defs.append((rd_l, 'unknown_can_d1', None))
                        elif (w & 0xFFE00400) == 0xF8400400 and bits(w, 10, 2) in (1, 3):  # wb LDR Xd (A3: no hard64 on rn!)
                            rn_l, rd_l = bits(w, 5, 5), w & 31
                            off_l = sext(bits(w, 12, 9), 9)
                            if rn_l < 31:
                                if off_l >= 0:
                                    defs.append((rn_l, 'add_ptr', rn_l))
                                    prop_edges.append((rn_l, rn_l, 'add_ptr'))
                                else:
                                    defs.append((rn_l, 'sub_ptr_imm', (rn_l, -off_l)))
                                    prop_edges.append((rn_l, rn_l, 'sub_ptr_imm'))
                            if rd_l < 31 and rd_l not in ep_skip:
                                defs.append((rd_l, 'unknown_can_d1', None))
                        elif (w & 0xFFC00000) == 0xF9000000 or (w & 0xFFE00C00) in (0xF8000000, 0xF8200800):  # non-wb STR Xt
                            rt_s = w & 31
                            if rt_s < 31 and rt_s not in pr_skip:
                                zero32_r.add(rt_s)
                        elif (w & 0xFFE00400) == 0xF8000400 and bits(w, 10, 2) in (1, 3):  # wb STR Xt (A3: no hard64 on rn!)
                            rn_s, rt_s = bits(w, 5, 5), w & 31
                            off_s = sext(bits(w, 12, 9), 9)
                            if rn_s < 31:
                                if off_s >= 0:
                                    defs.append((rn_s, 'add_ptr', rn_s))
                                    prop_edges.append((rn_s, rn_s, 'add_ptr'))
                                else:
                                    defs.append((rn_s, 'sub_ptr_imm', (rn_s, -off_s)))
                                    prop_edges.append((rn_s, rn_s, 'sub_ptr_imm'))
                            if rt_s < 31 and rt_s not in pr_skip:
                                zero32_r.add(rt_s)
                        elif (op0_w & 0b0101) == 0b0100 and bits(w, 27, 3) == 0b111 and bits(w, 24, 2) == 0 and bits(w, 21, 1) == 0 and bits(w, 10, 2) in (1, 3):
                            # A3: Any other WB LDR/STR (8/16/32-bit GPR or SIMD B/H/S/D/Q) -> rn is pointer WB, NOT hard64!
                            rn_w = bits(w, 5, 5)
                            off_w = sext(bits(w, 12, 9), 9)
                            if rn_w < 31:
                                if off_w >= 0:
                                    defs.append((rn_w, 'add_ptr', rn_w))
                                    prop_edges.append((rn_w, rn_w, 'add_ptr'))
                                else:
                                    defs.append((rn_w, 'sub_ptr_imm', (rn_w, -off_w)))
                                    prop_edges.append((rn_w, rn_w, 'sub_ptr_imm'))
                            if bits(w, 26, 1) == 0:
                                opc_ls, sz_ls, rt_ls = bits(w, 22, 2), bits(w, 30, 2), w & 31
                                if opc_ls == 1 and rt_ls < 31:
                                    defs.append((rt_ls, 'u32', None))
                                elif opc_ls in (2, 3) and rt_ls < 31:
                                    defs.append((rt_ls, 'hard64_w' if opc_ls == 2 else 'u32', None))
                        elif (op0_w & 0b0101) == 0b0100 and bits(w, 27, 3) == 0b101 and bits(w, 23, 2) in (1, 3):
                            # A3: WB 32-bit/SIMD LDP/STP -> rn is pointer WB, NOT hard64!
                            rn_w = bits(w, 5, 5)
                            is_sim_p = bits(w, 26, 1)
                            opc_p = bits(w, 30, 2)
                            sc_p = (2 + opc_p) if is_sim_p else (3 if opc_p == 2 else 2)
                            off_p = sext(bits(w, 15, 7), 7) << sc_p
                            if rn_w < 31:
                                if off_p >= 0:
                                    defs.append((rn_w, 'add_ptr', rn_w))
                                    prop_edges.append((rn_w, rn_w, 'add_ptr'))
                                else:
                                    defs.append((rn_w, 'sub_ptr_imm', (rn_w, -off_p)))
                                    prop_edges.append((rn_w, rn_w, 'sub_ptr_imm'))
                            if not is_sim_p and bits(w, 22, 1) == 1:
                                dk_p = 'hard64_w' if opc_p == 1 else 'u32'
                                for rt_p in (w & 31, bits(w, 10, 5)):
                                    if rt_p < 31:
                                        defs.append((rt_p, dk_p, None))
                        elif _RE_TURBO_LDA.match(ins.code.strip()):
                            m_lda = _RE_TURBO_LDA.match(ins.code.strip())
                            rd_t = int(m_lda.group(1))
                            if rd_t < 31:
                                defs.append((rd_t, 'u32', None))
                            if m_lda.group(4) is not None:
                                deref_r.add(int(m_lda.group(4)))
                        elif (bits(w, 25, 4) & 0b0111) == 0b0101 and bits(w, 28, 1) == 1 and bits(w, 21, 4) == 4 and bits(w, 31, 1) == 1 and bits(w, 30, 1) == 0 and bits(w, 10, 2) == 0:
                            # Unfused CSEL Xd, Xn, Xm, cond (sf=1, op=0, o2=0)
                            rd_c, rn_c, rm_c = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
                            if rd_c < 31:
                                defs.append((rd_c, 'csel', (rn_c, rm_c)))
                                if rn_c < 31:
                                    prop_edges.append((rd_c, rn_c, 'csel'))
                                if rm_c < 31:
                                    prop_edges.append((rd_c, rm_c, 'csel'))
                        else:
                            tmp_n64 = set()
                            self._check_code_gpr_64(ins.code, tmp_n64)
                            for rr in r_s:
                                if isinstance(rr, int) and rr in tmp_n64:
                                    hard64_r.add(rr)
                            for ww in w_s:
                                if isinstance(ww, int):
                                    if ww in tmp_n64:
                                        can_d1 = (bits(w, 25, 4) & 0b0111) == 0b0101 and (bits(w, 24, 4) == 0b1011)
                                        defs.append((ww, 'unknown_can_d1' if can_d1 else 'unknown_no_d1', None))
                                    else:
                                        defs.append((ww, 'u32', None))
                    elif k == 'bcond':
                        m_cbz = _RE_CBZ64.match(ins.cond.strip())
                        if m_cbz:
                            rc = int(m_cbz.group(1))
                            zero32_r.add(rc)
                            if p_i == len(pcs_b) - 1:
                                tgt_bi = bb_idx.get(ins.target)
                                nz_bi = (bi + 1) if m_cbz.group(2) == '==' else tgt_bi
                                if nz_bi is not None and 0 <= nz_bi < nbb:
                                    null_chk_bb[bi] = (rc, nz_bi)
                        else:
                            self._check_code_gpr_64(ins.cond, hard64_r)
                    elif k == 'bl':
                        t_bl = resolve_t(ins.target)
                        plt_c = classify_plt(t_bl)
                        leaf = None if plt_c else classify_leaf(t_bl)
                        if plt_c:
                            pk = plt_c[0]
                            if pk in ('tls_get', 'hk_tls_get', 'sys_tick'):
                                defs.append((0, 'hard64_w', None))
                            elif pk == 'tls_set':
                                hard64_r.add(1)
                            elif pk in ('core_num', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5'):
                                if pk != 'core_num':
                                    deref_r.add(0)
                                defs.append((0, 'u32', None))
                            elif pk == 'safe_str_term':
                                deref_r.add(0)
                            elif pk == 'add_x0_24':
                                ptr_r.add(0)
                                defs.append((0, 'add_ptr', 0))
                                prop_edges.append((0, 0, 'add_ptr'))
                            elif pk == 'cxa_guard_acquire':
                                deref_r.add(0)
                                defs.append((0, 'u32', None))
                        elif leaf is not None:
                            hard64_r |= leaf['needs_64']
                            for ww in leaf['w']:
                                if isinstance(ww, int):
                                    defs.append((ww, 'hard64_w' if ww in leaf['needs_64'] else 'u32', None))
                    elif k in ('blr', 'br'):
                        rn_b = bits(w, 5, 5)
                        if rn_b < 31:
                            deref_r.add(rn_b)
                    pc_info[pc] = (deref_r, zero32_r, ptr_r, hard64_r, defs, prop_edges)

            # A3 Rules D1a (V_NZPTR), D1b (null-checked V_PTR), D1c (bounded ADD/SUB #imm<=0xFFF alias!)
            # Stops alias tracking on hard64_r reads (prevents mistaking tagged pointers for 32-bit ptrs!).
            def _is_d1_ptr(bi_start, idx_start, reg0):
                def _scan_bb(bi_s, i_s, aliases_in):
                    al = dict(aliases_in)  # reg -> bounded signed offset from reg0 (in [-0xFFF, +0xFFF])
                    pcs_s = bb_pcs[bi_s]
                    for j in range(i_s, len(pcs_s)):
                        pc_j = pcs_s[j]
                        dr_j, _, _, h64_j, defs_j, _ = pc_info[pc_j]
                        # Check dereference BEFORE killing on h64_j
                        for r_dr in dr_j:
                            if r_dr in al:
                                return (V_NZPTR if al[r_dr] == 0 else V_PTR), al
                        # Stop tracking any alias read as hard64 (e.g. bit-63 tag test / LSR #32)
                        if h64_j:
                            for r_h in h64_j:
                                al.pop(r_h, None)
                            if not al:
                                return 0, al
                        _, w_j, is_c_j, _ = insn_gpr_rw[pc_j]
                        if is_c_j:
                            ins_j = self.lift(pc_j, turbo_mem=True)
                            if _is_standard_call(ins_j):
                                for rc_s in CALLER_SAVED_GPRS:
                                    al.pop(rc_s, None)
                            elif ins_j.kind == 'bl':
                                plt_j = classify_plt(resolve_t(ins_j.target))
                                if plt_j and plt_j[0] == 'libc':
                                    if plt_j[1] not in ('memcpy', 'memmove', 'memset'):
                                        al.pop(0, None)
                                else:
                                    al.clear()
                            else:
                                al.clear()
                        else:
                            # Propagate MOV and D1c bounded ADD/SUB #imm12 <= 0xFFF aliases
                            new_al = {}
                            w_j_raw = self.word(pc_j)
                            for rd_d, dk_d, da_d in defs_j:
                                if dk_d == 'mov' and da_d in al:
                                    new_al[rd_d] = al[da_d]
                                elif dk_d == 'add_ptr' and da_d in al and (w_j_raw & 0xFF800000) == 0x91000000:
                                    imm_c = bits(w_j_raw, 10, 12) << (12 if bits(w_j_raw, 22, 1) else 0)
                                    no = al[da_d] + imm_c
                                    if -0xFFF <= no <= 0xFFF:
                                        new_al[rd_d] = no
                                elif dk_d == 'sub_ptr_imm' and da_d[0] in al:
                                    no = al[da_d[0]] - da_d[1]
                                    if -0xFFF <= no <= 0xFFF:
                                        new_al[rd_d] = no
                            for rw_r in w_j:
                                al.pop(rw_r, None)
                            for ep_r in epilogue_restore_regs.get(pc_j, ()):
                                al.pop(ep_r, None)
                            al.update(new_al)
                        if not al:
                            return 0, al
                    return 0, al
                hit, al_end = _scan_bb(bi_start, idx_start, {reg0: 0})
                if hit:
                    return hit
                if not is_split_chunk:
                    nc = null_chk_bb.get(bi_start)
                    if nc is not None and nc[0] in al_end and al_end[nc[0]] == 0:
                        hit2, _ = _scan_bb(nc[1], 0, al_end)
                        if hit2:
                            return V_PTR  # D1b: value may be 0 before null-check, so V_PTR (not V_NZPTR)
                return 0

            d1_entry_ptr = {}
            if nbb > 0 and not is_split_chunk:
                for r in range(31):
                    if r in raw_in[0]:
                        dv = _is_d1_ptr(0, 0, r)
                        if dv:
                            d1_entry_ptr[r] = dv
            d1_def_ptr = {}  # (pc, r) -> V_NZPTR or V_PTR
            for bi in range(nbb):
                pcs_b = bb_pcs[bi]
                for p_i, pc in enumerate(pcs_b):
                    _, _, _, _, defs_p, _ = pc_info[pc]
                    _, _, is_c_p, _ = insn_gpr_rw[pc]
                    if is_c_p:
                        ins_c = self.lift(pc, turbo_mem=True)
                        if _is_standard_call(ins_c):
                            dv = _is_d1_ptr(bi, p_i + 1, 0)
                            if dv:
                                d1_def_ptr[(pc, 0)] = dv
                    else:
                        for rd_d, dk_d, _ in defs_p:
                            if dk_d in ('unknown_can_d1', 'add_ptr', 'sub_ptr_imm', 'add_reg_ptr', 'csel'):
                                dv = _is_d1_ptr(bi, p_i + 1, rd_d)
                                if dv:
                                    d1_def_ptr[(pc, rd_d)] = dv

            # Forward lattice (val_in[bi][0..30], md_in[bi])
            def _step_ptr_pc(pc, st, md):
                _, _, _, _, defs_p, _ = pc_info[pc]
                _, w_s_p, is_c_p, _ = insn_gpr_rw[pc]
                if is_c_p:
                    ins_c = self.lift(pc, turbo_mem=True)
                    if ins_c.kind == 'bl':
                        t_c = resolve_t(ins_c.target)
                        plt_c = classify_plt(t_c)
                        if plt_c and plt_c[0] == 'cxa_guard_acquire':
                            st[0] = V_U32
                            md.add(0)
                            return
                        if plt_c and plt_c[0] == 'libc':
                            lm = _libc_in_mask(plt_c[1])
                            md -= (lm | {0})
                            if plt_c[1] not in ('memcpy', 'memmove', 'memset'):
                                st[0] = d1_def_ptr.get((pc, 0), V_UNK)
                            return
                        if t_c in self.setjmp or t_c in self.scratch_in_targets:
                            for r_i in range(31):
                                st[r_i] = V_UNK
                            md.clear()
                            return
                        md -= (CALL_INPUT_GPRS | CALLER_SAVED_GPRS)
                        for r_i in CALLER_SAVED_GPRS:
                            st[r_i] = V_UNK
                        if (pc, 0) in d1_def_ptr:
                            st[0] = d1_def_ptr[(pc, 0)]
                    elif ins_c.kind == 'blr':
                        md -= (CALL_INPUT_GPRS | CALLER_SAVED_GPRS)
                        for r_i in CALLER_SAVED_GPRS:
                            st[r_i] = V_UNK
                        if (pc, 0) in d1_def_ptr:
                            st[0] = d1_def_ptr[(pc, 0)]
                    else:  # rt_svc
                        for r_i in range(31):
                            st[r_i] = V_UNK
                        md.clear()
                    return
                new_vals = []
                for rd_d, dk_d, da_d in defs_p:
                    d1_v = d1_def_ptr.get((pc, rd_d), 0)
                    if dk_d == 'zero':
                        nv = V_ZERO
                    elif dk_d == 'small':
                        nv = V_SMALL
                    elif dk_d == 'movk_small':
                        nv = V_SMALL if st[da_d] <= V_SMALL else V_U32
                    elif dk_d == 'nzptr':
                        nv = V_NZPTR
                    elif dk_d == 'ptr':
                        nv = V_PTR
                    elif dk_d == 'u32':
                        nv = V_U32
                    elif dk_d == 'mov':
                        nv = st[da_d] if da_d < 31 else V_ZERO
                    elif dk_d == 'add_ptr':
                        if st[da_d] == V_NZPTR:
                            nv = V_NZPTR
                        elif st[da_d] <= V_PTR:
                            nv = V_PTR
                        elif d1_v:
                            nv = d1_v
                        else:
                            nv = V_UNK
                    elif dk_d == 'sub_ptr_imm':
                        src_r, imm_s = da_d
                        if st[src_r] == V_NZPTR and imm_s <= 0xFFF:
                            nv = V_PTR
                        elif d1_v:
                            nv = d1_v
                        else:
                            nv = V_UNK
                    elif dk_d == 'add_reg_ptr':
                        s1, s2 = st[da_d[0]], st[da_d[1]]
                        if (s1 <= V_PTR and s2 <= V_SMALL) or (s2 <= V_PTR and s1 <= V_SMALL):
                            nv = V_NZPTR if (s1 == V_NZPTR or s2 == V_NZPTR) else V_PTR
                        elif d1_v:
                            nv = d1_v
                        else:
                            nv = V_UNK
                    elif dk_d == 'csel':
                        s1 = V_ZERO if da_d[0] == 31 else st[da_d[0]]
                        s2 = V_ZERO if da_d[1] == 31 else st[da_d[1]]
                        sv = _vjoin(s1, s2)
                        nv = d1_v if (sv == V_UNK and d1_v) else sv
                    elif dk_d == 'unknown_can_d1':
                        nv = d1_v if d1_v else V_UNK
                    else:
                        nv = V_UNK
                    new_vals.append((rd_d, nv))
                for rd_d, nv in new_vals:
                    st[rd_d] = nv
                for ww in w_s_p:
                    if isinstance(ww, int):
                        md.add(ww)
                md -= epilogue_restore_regs.get(pc, set())

            val_in = [[V_TOP] * 31 for _ in range(nbb)]
            md_in = [set() for _ in range(nbb)]
            vis_p = [False] * nbb
            if nbb > 0:
                seed_p = sorted({bb_idx[e] for e in (chunk_entry_pcs or (entry,)) if e in bb_idx} | {0})
                q_p = list(seed_p)
                for sb in seed_p:
                    vis_p[sb] = True
                    val_in[sb] = [d1_entry_ptr.get(r, V_UNK) if sb == 0 else V_UNK for r in range(31)]
                    md_in[sb] = set(range(31)) if is_split_chunk else set()
                while q_p:
                    bi = q_p.pop(0)
                    st_b = list(val_in[bi])
                    md_b = set(md_in[bi])
                    for pc in bb_pcs[bi]:
                        _step_ptr_pc(pc, st_b, md_b)
                    for s in bb_succ[bi]:
                        if not vis_p[s]:
                            vis_p[s] = True
                            val_in[s] = list(st_b)
                            md_in[s] = set(md_b)
                            q_p.append(s)
                        else:
                            ch_p = False
                            vs = val_in[s]
                            for r_i in range(31):
                                jv = _vjoin(vs[r_i], st_b[r_i])
                                if jv != vs[r_i]:
                                    vs[r_i] = jv
                                    ch_p = True
                            if not md_b.issubset(md_in[s]):
                                md_in[s] |= md_b
                                ch_p = True
                            if ch_p and s not in q_p:
                                q_p.append(s)
                for bi in range(nbb):
                    if not vis_p[bi]:
                        val_in[bi] = [V_UNK] * 31
                        md_in[bi] = set(range(31))

            # Verify every use, call flush, and exit flush against val_in -> exact final needs_64!
            # Also record per-PC leap1a_val_before[pc] & leap1a_val_after[pc] for Pass 2 & Pass 3!
            leap1a_val_before = {}
            leap1a_val_after = {}
            abi_ret_int = set(range(31)) if ret_flush_all else (set(range(8)) | set(range(19, 31)))
            dep_if_rd_64 = []  # (rd, src)
            for bi in range(nbb):
                st_b = list(val_in[bi])
                md_b = set(md_in[bi])
                pcs_b = bb_pcs[bi]
                for pc in pcs_b:
                    leap1a_val_before[pc] = tuple(st_b)
                    dr_p, z32_p, ptr_p, h64_p, defs_p, pedges_p = pc_info[pc]
                    _, _, is_c_p, _ = insn_gpr_rw[pc]
                    needs_64 |= h64_p
                    for rd_d, dk_d, _ in defs_p:
                        if dk_d == 'hard64_w':
                            needs_64.add(rd_d)
                    for r_z in z32_p:
                        if st_b[r_z] == V_UNK:
                            needs_64.add(r_z)
                    for r_p in ptr_p:
                        if st_b[r_p] > V_PTR:
                            needs_64.add(r_p)
                    for rd_d, dk_d, da_d in defs_p:
                        if dk_d == 'add_reg_ptr':
                            s1, s2 = st_b[da_d[0]], st_b[da_d[1]]
                            if not ((s1 <= V_PTR and s2 <= V_SMALL) or (s2 <= V_PTR and s1 <= V_SMALL)):
                                needs_64.add(da_d[0])
                                needs_64.add(da_d[1])
                        elif dk_d == 'sub_ptr_imm':
                            src_r, imm_s = da_d
                            if not (st_b[src_r] == V_NZPTR and imm_s <= 0xFFF):
                                needs_64.add(src_r)
                    for rd_e, src_e, ek_e in pedges_p:
                        if (st_b[src_e] == V_UNK or (ek_e == 'add_ptr' and st_b[src_e] > V_PTR)
                                or (ek_e == 'sub_ptr_imm' and st_b[src_e] != V_NZPTR)):
                            dep_if_rd_64.append((rd_e, src_e))
                    if is_c_p:
                        ins_c = self.lift(pc, turbo_mem=True)
                        if ins_c.kind == 'bl':
                            t_c = resolve_t(ins_c.target)
                            plt_c = classify_plt(t_c)
                            if plt_c and plt_c[0] == 'cxa_guard_acquire':
                                fmask = md_b - {30}
                            elif plt_c and plt_c[0] == 'libc':
                                fmask = md_b & _libc_in_mask(plt_c[1])
                            elif t_c in self.setjmp or t_c in self.scratch_in_targets:
                                fmask = md_b - {30}
                            else:
                                fmask = (md_b & _call_input_mask(t_c, plt_c)) - {30}
                        elif ins_c.kind == 'blr':
                            rn_c = bits(self.word(pc), 5, 5)
                            if hot0_blr_mode in ('ic', 'local'):
                                fmask = (md_b & CALL_INPUT_GPRS) - {30}
                            else:
                                mask_b = CALL_INPUT_GPRS | ({rn_c} if rn_c < 31 else set())
                                fmask = (md_b & mask_b) - (set() if rn_c == 30 else {30})
                        else:  # rt_svc
                            fmask = set(md_b)
                        for r_f in fmask:
                            if isinstance(r_f, int) and st_b[r_f] == V_UNK:
                                needs_64.add(r_f)
                    _step_ptr_pc(pc, st_b, md_b)
                    leap1a_val_after[pc] = tuple(st_b)
                    # Check exit flushes at block-terminating or conditional-external-branch instructions
                    if not is_c_p and pc not in adrp_fused and pc not in dead_strip_pcs:
                        ins_e = self.lift(pc, turbo_mem=True)
                        ek = ins_e.kind
                        emask = None
                        if ek == 'ret':
                            emask = md_b & abi_ret_int
                        elif ek == 'b' and not (entry <= ins_e.target < end):
                            t_e = resolve_t(ins_e.target)
                            plt_e = classify_plt(t_e)
                            if plt_e and plt_e[0] in ('tls_get', 'hk_tls_get', 'sys_tick', 'tls_set'):
                                emask = md_b & abi_ret_int
                                if plt_e[0] == 'tls_set':
                                    needs_64.add(1)
                                else:
                                    needs_64.add(0)
                            elif plt_e and plt_e[0] in ('noop_ret', 'core_num', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5', 'safe_str_term'):
                                emask = md_b & abi_ret_int
                            elif plt_e and plt_e[0] == 'add_x0_24':
                                emask = md_b & abi_ret_int
                                if st_b[0] > V_PTR:
                                    needs_64.add(0)
                            elif plt_e and plt_e[0] == 'libc':
                                emask = md_b & (abi_ret_int | _libc_in_mask(plt_e[1]))
                            elif t_e not in self.scratch_in_targets and t_e not in self.setjmp and not ret_flush_all:
                                emask = md_b & (_call_input_mask(t_e, plt_e) | {30})
                            else:
                                emask = md_b
                        elif ek in ('br', 'trap'):
                            emask = md_b
                        elif ek == 'bcond' and not (entry <= ins_e.target < end):
                            emask = md_b
                        if emask:
                            for r_f in emask:
                                if isinstance(r_f, int) and st_b[r_f] == V_UNK:
                                    needs_64.add(r_f)
                if bi == nbb - 1 and pcs_b:
                    lk_e = self.lift(pcs_b[-1], turbo_mem=True).kind
                    if lk_e not in ('b', 'br', 'ret', 'trap'):
                        for r_f in md_b:
                            if isinstance(r_f, int) and st_b[r_f] == V_UNK:
                                needs_64.add(r_f)
            # Fixed-point backward propagation through MOV/CSEL/ADD/SUB where src was V_UNK and rd needs 64 bits
            ch_dep = True
            while ch_dep:
                ch_dep = False
                for rd_e, src_e in dep_if_rd_64:
                    if rd_e in needs_64 and src_e not in needs_64:
                        needs_64.add(src_e)
                        ch_dep = True

            # A3 Pass 2: Backward MAY-liveness `leap1a_need_hi32_after[pc]` (exact Ring Homomorphism Theorem!)
            # Consistency rule: a ring op omits reading hi32(srcs) IFF Pass 3 emits pure 32-bit for that op!
            need_hi32_in = [set() for _ in range(nbb)]
            need_hi32_out = [set() for _ in range(nbb)]
            leap1a_need_hi32_after = {}
            ALL_GPR31 = set(range(31))

            def _hi32_step_pc(pc, nh_after):
                nh = set(nh_after)
                if pc in dead_strip_pcs:
                    return nh
                if pc in adrp_fused:
                    nh.discard(adrp_fused[pc][1])
                    return nh
                r_s_p, w_s_p, is_c_p, must_w_p = insn_gpr_rw[pc]
                if is_c_p:
                    ins_c = self.lift(pc, turbo_mem=True)
                    if ins_c.kind == 'bl':
                        t_c = resolve_t(ins_c.target)
                        plt_c = classify_plt(t_c)
                        if plt_c and plt_c[0] == 'libc':
                            nh.discard(0)
                            nh |= _libc_in_mask(plt_c[1])
                        elif plt_c and plt_c[0] == 'cxa_guard_acquire':
                            nh.discard(0)
                            nh |= (ALL_GPR31 - {30})
                        elif t_c in self.setjmp or t_c in self.scratch_in_targets:
                            nh |= ALL_GPR31
                        else:
                            nh -= CALLER_SAVED_GPRS
                            nh |= (_call_input_mask(t_c, plt_c) & ALL_GPR31)
                    elif ins_c.kind == 'blr':
                        nh -= CALLER_SAVED_GPRS
                        nh |= (CALL_INPUT_GPRS & ALL_GPR31)
                    else:
                        nh |= ALL_GPR31
                    return nh
                vb_p = leap1a_val_before[pc]
                va_p = leap1a_val_after[pc]
                # Ring op shared with Pass 3!
                rg_p = leap1a_ring.get(pc)
                if rg_p is not None:
                    rd_p = rg_p['rd']
                    narrowed = (rd_p not in nh) or (va_p[rd_p] <= V_U32)
                    nh.discard(rd_p)
                    if not narrowed:
                        nh.update(rg_p['srcs'])
                    return nh
                ins_p = self.lift(pc, turbo_mem=True)
                kp = ins_p.kind
                if kp == 'bcond':
                    m_cbz = _RE_CBZ64.match(ins_p.cond.strip())
                    if m_cbz:
                        rc_p = int(m_cbz.group(1))
                        if vb_p[rc_p] == V_UNK:
                            nh.add(rc_p)
                    else:
                        tmp_h = set()
                        self._check_code_gpr_64(ins_p.cond, tmp_h)
                        nh |= tmp_h
                    return nh
                if kp == 'op':
                    # Non-WB / WB STR Xt (HST64): if val_before[rt] <= V_U32, Pass 3 uses HST64_LO32/HST64_ZERO -> no hi32!
                    w_p = self.word(pc)
                    if (w_p & 0xFFC00000) == 0xF9000000 or (w_p & 0xFFE00C00) in (0xF8000000, 0xF8200800):
                        rt_p = w_p & 31
                        if rt_p < 31 and rt_p not in prologue_save_regs.get(pc, ()) and vb_p[rt_p] == V_UNK:
                            nh.add(rt_p)
                        return nh
                    if pc in fused_prod:
                        prod = fused_prod[pc]['prod']
                        if prod['kind'] == 'subs' and prod['sf'] and prod['rd'] == 31 and re.fullmatch(r'c->x\[\d+\]', prod['a'].strip()):
                            ra = int(prod['a'].strip()[5:-1])
                            pb_s = prod['b'].strip()
                            m_lit = _RE_LIT64_CONST.match(pb_s)
                            m_reg = re.fullmatch(r'c->x\[(\d+)\]', pb_s)
                            if m_lit is not None and int(m_lit.group(1), 16) < 0x100000000:
                                if vb_p[ra] == V_UNK:
                                    nh.add(ra)
                                return nh
                            if m_reg is not None:
                                rb = int(m_reg.group(1))
                                if vb_p[ra] == V_UNK or vb_p[rb] == V_UNK:
                                    nh.add(ra); nh.add(rb)
                                return nh
                    if pc in fused_ccmp:
                        cc_p = fused_ccmp[pc]['ccmp']
                        if cc_p['kind'] == 'subs' and cc_p['sf'] and re.fullmatch(r'c->x\[\d+\]', cc_p['a'].strip()):
                            ra = int(cc_p['a'].strip()[5:-1])
                            pb_s = cc_p['b'].strip()
                            m_lit = _RE_LIT64_CONST.match(pb_s)
                            m_reg = re.fullmatch(r'c->x\[(\d+)\]', pb_s)
                            if m_lit is not None and int(m_lit.group(1), 16) < 0x100000000:
                                if vb_p[ra] == V_UNK:
                                    nh.add(ra)
                                return nh
                            if m_reg is not None:
                                rb = int(m_reg.group(1))
                                if vb_p[ra] == V_UNK or vb_p[rb] == V_UNK:
                                    nh.add(ra); nh.add(rb)
                                return nh
                    # Conservative fallback for all other ops (32-bit ops add 0 to nh; 64-bit ops add 64-bit reads!)
                    for ww in must_w_p:
                        if isinstance(ww, int):
                            nh.discard(ww)
                    nh |= (pc_info[pc][3] & ALL_GPR31)
                    # Also add any 64-bit read from z32_p/ptr_p/ins.code not handled above
                    tmp_h = set()
                    self._check_code_gpr_64(ins_p.code, tmp_h)
                    # Remove writes from tmp_h unless also read
                    nh |= (tmp_h & (r_s_p | prologue_save_regs.get(pc, set())) & ALL_GPR31)
                    return nh
                if kp == 'bl':
                    # Non-call inline bypass BLs (tls_get/set, leaf, etc.)
                    t_bl = resolve_t(ins_p.target)
                    plt_c = classify_plt(t_bl)
                    leaf = None if plt_c else classify_leaf(t_bl)
                    if plt_c:
                        pk = plt_c[0]
                        if pk == 'tls_set':
                            nh.add(1)
                        elif pk in ('tls_get', 'hk_tls_get', 'sys_tick', 'core_num', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5'):
                            nh.discard(0)
                        elif pk == 'add_x0_24':
                            if vb_p[0] > V_PTR and 0 in nh:
                                nh.add(0)
                    elif leaf is not None:
                        for ww in leaf['must_w']:
                            if isinstance(ww, int):
                                nh.discard(ww)
                        nh |= (leaf['needs_64'] & leaf['r'] & ALL_GPR31)
                return nh

            bb_hi32_exit = [set() for _ in range(nbb)]
            for bi in range(nbb):
                if not bb_pcs[bi]:
                    continue
                li_h = self.lift(bb_pcs[bi][-1], turbo_mem=True)
                lk_h = li_h.kind
                if lk_h == 'ret':
                    bb_hi32_exit[bi] = set(abi_ret_int)
                elif lk_h == 'b' and not (entry <= li_h.target < end):
                    t_e = resolve_t(li_h.target)
                    plt_e = classify_plt(t_e)
                    if plt_e and plt_e[0] == 'libc':
                        bb_hi32_exit[bi] = abi_ret_int | _libc_in_mask(plt_e[1])
                    elif t_e not in self.scratch_in_targets and t_e not in self.setjmp and not ret_flush_all:
                        bb_hi32_exit[bi] = (_call_input_mask(t_e, plt_e) | {30}) & ALL_GPR31
                    else:
                        bb_hi32_exit[bi] = set(ALL_GPR31)
                elif lk_h in ('br', 'trap') or (lk_h == 'bcond' and not (entry <= li_h.target < end)):
                    bb_hi32_exit[bi] = set(ALL_GPR31)
                elif bi == nbb - 1 and lk_h not in ('b', 'br', 'ret', 'trap'):
                    bb_hi32_exit[bi] = set(ALL_GPR31)

            ch_nh = True
            while ch_nh:
                ch_nh = False
                for bi in range(nbb - 1, -1, -1):
                    os_nh = set(bb_hi32_exit[bi])
                    for s in bb_succ[bi]:
                        os_nh |= need_hi32_in[s]
                    cur_nh = set(os_nh)
                    for pc in reversed(bb_pcs[bi]):
                        cur_nh = _hi32_step_pc(pc, cur_nh)
                    if os_nh != need_hi32_out[bi] or cur_nh != need_hi32_in[bi]:
                        need_hi32_out[bi] = os_nh
                        need_hi32_in[bi] = cur_nh
                        ch_nh = True
            for bi in range(nbb):
                cur_nh = set(need_hi32_out[bi])
                for pc in reversed(bb_pcs[bi]):
                    leap1a_need_hi32_after[pc] = frozenset(cur_nh)
                    cur_nh = _hi32_step_pc(pc, cur_nh)

            # A4-B4: Register-budgeted GPR promotion (PPC750CL: u32=1 unit, u64=2 units; budget=16 w/ calls, 24 leaf)
            budget = 16 if has_ppc_calls else 24
            candidates = []
            for r in used_gprs:
                if r == 30 and has_arm_calls:
                    continue
                is_u32 = (r == 'sp' and sp_ok_u32) or (r != 'sp' and r not in needs_64)
                cost = 1 if is_u32 else 2
                wt = 3 * loop_uses[r] + nonloop_uses[r] - 2 * call_crossings[r]
                if wt < 2 and loop_uses[r] == 0:
                    continue
                candidates.append((wt / cost, wt, -cost, 100 if r == 'sp' else r, r, cost))
            candidates.sort(reverse=True)
            promoted_gprs = set()
            used_budget = 0
            for _, _, _, _, r, cost in candidates:
                if used_budget + cost <= budget:
                    promoted_gprs.add(r)
                    used_budget += cost
        else:
            promoted_gprs = set()
            V_TOP, V_ZERO, V_SMALL, V_NZPTR, V_PTR, V_U32, V_UNK = 0, 1, 2, 3, 4, 5, 6
            leap1a_val_before = {}
            leap1a_val_after = {}
            leap1a_ring = {}
            leap1a_need_hi32_after = {}
            d1_def_ptr = {}
            need_hi32_in = [set(range(31)) for _ in range(nbb)]
            val_in = [[V_UNK] * 31 for _ in range(nbb)]
            raw_in = [set(range(31)) for _ in range(nbb)]

        written_gprs &= promoted_gprs
        narrow_u32_gprs = {r for r in promoted_gprs if r != 'sp' and r not in needs_64}
        sp_narrow = ('sp' in promoted_gprs and sp_ok_u32)

        # A3 Pass 3 prep: Forward MUST-analysis `leap1a_cpu_hi0_before[pc]` + loop preheader `c->x32[r].hi = 0u;` hoisting
        # Tracks which unpromoted GPRs are guaranteed to have `c->x32[r].hi == 0u` in Cpu memory.
        leap1a_cpu_hi0_before = {}
        edge_hi0_clear = {}  # (src_bi, dst_bi) -> set of unpromoted GPRs to clear `.hi = 0u` on loop entry edge
        if not all_labels and nbb > 0:
            unprom_gprs = set(range(31)) - {r for r in promoted_gprs if isinstance(r, int)}

            def _is_u32_unprom_write(pc):
                """Return (rd, is_pure_u32_write) if pc writes an unpromoted GPR via emit_u32_write (or None)."""
                if pc in dead_strip_pcs or pc in adrp_fused or pc in ps_sb_all_pcs:
                    return None
                if pc in prologue_save_regs or pc in epilogue_restore_regs:
                    return None
                rg_p = leap1a_ring.get(pc)
                if rg_p is not None:
                    rd_p = rg_p['rd']
                    if rd_p in unprom_gprs:
                        nh_p = leap1a_need_hi32_after.get(pc)
                        va_p = leap1a_val_after.get(pc)
                        if (nh_p is not None and rd_p not in nh_p) or (va_p is not None and va_p[rd_p] <= V_U32):
                            return (rd_p, True)
                    return None
                ins_p = self.lift(pc, turbo_mem=True)
                if ins_p.kind == 'op':
                    s_p = ins_p.code.strip()
                    m_u = re.match(r'^c->x\[(\d+)\] = \(uint32_t\)\(', s_p)
                    if m_u:
                        rd_p = int(m_u.group(1))
                        if rd_p in unprom_gprs:
                            return (rd_p, True)
                return None

            def _sim_hi0_block(bi, init_h, record=False):
                h = set(init_h)
                for pc in bb_pcs[bi]:
                    if record:
                        leap1a_cpu_hi0_before[pc] = frozenset(h)
                    if pc in dead_strip_pcs:
                        continue
                    if pc in adrp_fused:
                        fk, rd_a, val_a = adrp_fused[pc]
                        if rd_a in unprom_gprs:
                            if fk == 'add' and val_a < 0x100000000:
                                h.add(rd_a)
                            elif fk == 'ld32' or (fk == 'ld64' and val_a in self.got_ptr_slots):
                                h.add(rd_a)
                            else:
                                h.discard(rd_a)
                        continue
                    _, w_s_p, is_c_p, _ = insn_gpr_rw[pc]
                    if is_c_p:
                        ins_c = self.lift(pc, turbo_mem=True)
                        if ins_c.kind == 'bl':
                            t_c = resolve_t(ins_c.target)
                            plt_c = classify_plt(t_c)
                            if plt_c and plt_c[0] == 'libc':
                                h.discard(0)
                            elif plt_c and plt_c[0] == 'cxa_guard_acquire':
                                h.discard(0)
                            elif t_c in self.setjmp or t_c in self.scratch_in_targets:
                                h.clear()
                            else:
                                h -= CALLER_SAVED_GPRS
                        elif ins_c.kind == 'blr':
                            h -= CALLER_SAVED_GPRS
                        else:
                            h.clear()
                        continue
                    uw = _is_u32_unprom_write(pc)
                    if uw is not None:
                        rd_u, _ = uw
                        nh_p = leap1a_need_hi32_after.get(pc)
                        if nh_p is None or rd_u in nh_p:
                            h.add(rd_u)
                        # If rd_u not in nh_p, Pass 3 skips `.hi = 0u`, so h membership of rd_u is unchanged!
                        continue
                    for ww in w_s_p:
                        if isinstance(ww, int):
                            h.discard(ww)
                    for ep_r in epilogue_restore_regs.get(pc, ()):
                        h.discard(ep_r)
                return h

            seed_h = sorted({bb_idx[e] for e in (chunk_entry_pcs or (entry,)) if e in bb_idx} | {0})
            def _run_hi0_fp(clear_map=None):
                hin = [None] * nbb
                for sb in seed_h:
                    hin[sb] = set()
                q_h = list(seed_h)
                while q_h:
                    bi = q_h.pop(0)
                    out_h = _sim_hi0_block(bi, hin[bi])
                    for s in bb_succ[bi]:
                        edge_h = out_h | clear_map.get((bi, s), set()) if clear_map else out_h
                        if hin[s] is None:
                            hin[s] = set(edge_h)
                            q_h.append(s)
                        else:
                            new_h = hin[s] & edge_h
                            if new_h != hin[s]:
                                hin[s] = new_h
                                if s not in q_h:
                                    q_h.append(s)
                for bi in range(nbb):
                    if hin[bi] is None:
                        hin[bi] = set()
                return hin

            hi0_in = _run_hi0_fp()
            # Natural-loop preheader `c->x32[r].hi = 0u;` hoisting for unpromoted loop-written 32-bit GPRs
            if nbb > 1 and not is_split_chunk and unprom_gprs:
                seed_h_set = set(seed_h)
                for h_bi in range(1, nbb):
                    if h_bi in seed_h_set:
                        continue
                    back_preds = [p for p in bb_pred[h_bi] if p >= h_bi]
                    entry_preds = [p for p in bb_pred[h_bi] if p < h_bi]
                    if not back_preds or not entry_preds:
                        continue
                    loop_bbs_h = {h_bi}
                    stk_h = list(back_preds)
                    for p in back_preds:
                        loop_bbs_h.add(p)
                    while stk_h:
                        cur_h = stk_h.pop()
                        for p in bb_pred[cur_h]:
                            if p not in loop_bbs_h:
                                loop_bbs_h.add(p)
                                stk_h.append(p)
                    # Find unpromoted r written ONLY by u32 writes inside loop (never 64-bit/call clobbered)
                    u32_w_need = set()
                    clob_in_lp = set()
                    for lb in loop_bbs_h:
                        for pc in bb_pcs[lb]:
                            if pc in dead_strip_pcs:
                                continue
                            _, w_s_p, is_c_p, _ = insn_gpr_rw[pc]
                            if is_c_p:
                                ins_c = self.lift(pc, turbo_mem=True)
                                if ins_c.kind == 'bl':
                                    plt_c = classify_plt(resolve_t(ins_c.target))
                                    if plt_c and plt_c[0] in ('libc', 'cxa_guard_acquire'):
                                        clob_in_lp.add(0)
                                    elif resolve_t(ins_c.target) in self.setjmp or resolve_t(ins_c.target) in self.scratch_in_targets:
                                        clob_in_lp |= unprom_gprs
                                    else:
                                        clob_in_lp |= (CALLER_SAVED_GPRS & unprom_gprs)
                                else:
                                    clob_in_lp |= unprom_gprs
                                continue
                            uw = _is_u32_unprom_write(pc)
                            if uw is not None:
                                rd_u, _ = uw
                                nh_p = leap1a_need_hi32_after.get(pc)
                                if nh_p is None or rd_u in nh_p:
                                    u32_w_need.add(rd_u)
                                continue
                            for ww in w_s_p:
                                if isinstance(ww, int):
                                    clob_in_lp.add(ww)
                            clob_in_lp |= epilogue_restore_regs.get(pc, set())
                    hoist_hi0 = {
                        r for r in (u32_w_need - clob_in_lp - hi0_in[h_bi])
                        if (r not in raw_in[h_bi] or val_in[h_bi][r] <= V_U32 or r not in need_hi32_in[h_bi])
                    }
                    if hoist_hi0:
                        for ep in bb_pred[h_bi]:
                            if ep not in loop_bbs_h:
                                edge_hi0_clear.setdefault((ep, h_bi), set()).update(hoist_hi0)
                if edge_hi0_clear:
                    hi0_in = _run_hi0_fp(edge_hi0_clear)
            for bi in range(nbb):
                _sim_hi0_block(bi, hi0_in[bi], record=True)

        # Final exact GPR liveness over the selected promoted_gprs set
        gpr_live_in, gpr_live_out, call_live_after, abi_ret_gprs = _run_gpr_liveness(promoted_gprs, ret_flush_all)
        entry_live_gprs = gpr_live_in[0] if nbb > 0 else set()
        if is_split_chunk:
            entry_live_gprs = set(promoted_gprs)

        # Forward GPR dirty-set dataflow (eliminates redundant duplicate flushes & protects narrowed u32 upper bits!)
        gpr_dirty_in = [set() for _ in range(nbb)]
        edge_preflush = {}  # (src_bi, dst_bi) -> set of loop-invariant callee-saved GPRs to hoist onto entry edge
        if promoted_gprs and nbb > 0:
            def sim_block_dirty(bi, init_d):
                d = set(init_d)
                for pc in bb_pcs[bi]:
                    if pc in adrp_fused:
                        fk, rd_a, val_a = adrp_fused[pc]
                        if fk == 'ld64' and val_a in NO_INLINE_LD64_VAS:
                            d.discard(rd_a)
                        elif rd_a in promoted_gprs:
                            d.add(rd_a)
                        continue
                    r_s, w_s, is_c, _ = insn_gpr_rw[pc]
                    if is_c:
                        ins_c = self.lift(pc, turbo_mem=True)
                        if ins_c.kind == 'bl':
                            t_c = resolve_t(ins_c.target)
                            plt_c = classify_plt(t_c)
                            if plt_c and plt_c[0] == 'cxa_guard_acquire':
                                if 0 in promoted_gprs:
                                    d.add(0)
                            elif plt_c and plt_c[0] == 'libc':
                                d -= (_libc_in_mask(plt_c[1]) | {0})
                            elif t_c in self.setjmp or t_c in self.scratch_in_targets:
                                d.clear()
                            else:
                                d -= (CALL_INPUT_GPRS | CALLER_SAVED_GPRS)
                        elif ins_c.kind == 'blr':
                            d -= (CALL_INPUT_GPRS | CALLER_SAVED_GPRS)
                        else:  # rt_svc
                            d.clear()
                    else:
                        ins_n = self.lift(pc, turbo_mem=True)
                        if ins_n.kind == 'op' and 'g_ld64_r(' in ins_n.code:
                            m_g = re.search(r'g_ld64_r\(c,\s*(\d+),', ins_n.code)
                            if m_g:
                                d.discard(int(m_g.group(1)))
                        else:
                            d |= (w_s & promoted_gprs)
                            ep_r = epilogue_restore_regs.get(pc)
                            if ep_r:
                                d -= ep_r
                return d

            seed_bbs = sorted({bb_idx[e] for e in (chunk_entry_pcs or (entry,)) if e in bb_idx} | {0})

            def run_dirty_fp(preflush_map=None):
                din = [set() for _ in range(nbb)]
                q_d = list(seed_bbs)
                vis_d = [False] * nbb
                for sb in seed_bbs:
                    vis_d[sb] = True
                while q_d:
                    bi = q_d.pop(0)
                    out_d = sim_block_dirty(bi, din[bi])
                    for s in bb_succ[bi]:
                        edge_d = out_d - preflush_map.get((bi, s), set()) if preflush_map else out_d
                        if not vis_d[s]:
                            vis_d[s] = True
                            din[s] = set(edge_d)
                            q_d.append(s)
                        elif not edge_d.issubset(din[s]):
                            din[s] |= edge_d
                            if s not in q_d:
                                q_d.append(s)
                # Conservative fallback: any BB unreachable from seeds assumes all written GPRs may be dirty
                for bi in range(nbb):
                    if not vis_d[bi]:
                        din[bi] = set(written_gprs)
                return din, vis_d

            gpr_dirty_in, vis_d = run_dirty_fp()

            # Loop-header pre-flush hoisting (100% bit-exact): when a full-width callee-saved GPR (x19..x29, sp)
            # is dirty on entry to a loop header H, NEVER written in H's natural loop, and flushed by a call before
            # every back-edge to H, hoist its c->x[r]/c->sp sync onto non-loop entry edges into H so the loop body
            # executes ZERO redundant callee-saved stores per iteration!
            if nbb > 1 and not is_split_chunk:
                hoistable_pool = CALLEE_SAVED_GPRS & written_gprs
                if hoistable_pool:
                    bb_written = [set() for _ in range(nbb)]
                    for bi in range(nbb):
                        bw = set()
                        for pc in bb_pcs[bi]:
                            if pc in adrp_fused:
                                _, rd_a, _ = adrp_fused[pc]
                                if rd_a in promoted_gprs:
                                    bw.add(rd_a)
                            else:
                                bw |= (insn_gpr_rw[pc][1] & promoted_gprs)
                        bb_written[bi] = bw
                    gpr_dirty_out = [sim_block_dirty(bi, gpr_dirty_in[bi]) for bi in range(nbb)]
                    seed_set = set(seed_bbs)
                    for h in range(1, nbb):
                        if h in seed_set or not vis_d[h]:
                            continue
                        back_preds = [p for p in bb_pred[h] if p >= h and vis_d[p]]
                        entry_preds = [p for p in bb_pred[h] if p < h and vis_d[p]]
                        if not back_preds or not entry_preds:
                            continue
                        loop_bbs = {h}
                        stack_lb = []
                        for p in back_preds:
                            if p not in loop_bbs:
                                loop_bbs.add(p)
                                stack_lb.append(p)
                        while stack_lb:
                            cur_lb = stack_lb.pop()
                            for p in bb_pred[cur_lb]:
                                if p not in loop_bbs:
                                    loop_bbs.add(p)
                                    stack_lb.append(p)
                        loop_w = set()
                        for lb in loop_bbs:
                            loop_w |= bb_written[lb]
                        cands = (gpr_dirty_in[h] & hoistable_pool) - loop_w
                        hoist = {r for r in cands if all(r not in gpr_dirty_out[p] for p in back_preds)}
                        if hoist:
                            for ep in bb_pred[h]:
                                if ep not in loop_bbs:
                                    pf = hoist & gpr_dirty_out[ep]
                                    if pf:
                                        edge_preflush.setdefault((ep, h), set()).update(pf)
                    if edge_preflush:
                        gpr_dirty_in, vis_d = run_dirty_fp(edge_preflush)

            # Exact flush-aware reload liveness: a call/exit ONLY reads local _x{r} if _x{r} is actually
            # dirty (flushed) at that point! Eliminates dead `_x0 = c->x[0]; _x8 = c->x[8];` reloads between calls!
            call_flushes = {}
            exit_flushes = [set() for _ in range(nbb)]
            for bi in range(nbb):
                d = set(gpr_dirty_in[bi])
                for pc in bb_pcs[bi]:
                    if pc in adrp_fused:
                        fk, rd_a, val_a = adrp_fused[pc]
                        if fk == 'ld64' and val_a in NO_INLINE_LD64_VAS:
                            d.discard(rd_a)
                        elif rd_a in promoted_gprs:
                            d.add(rd_a)
                        continue
                    r_s, w_s, is_c, _ = insn_gpr_rw[pc]
                    if is_c:
                        ins_c = self.lift(pc, turbo_mem=True)
                        if ins_c.kind == 'bl':
                            t_c = resolve_t(ins_c.target)
                            plt_c = classify_plt(t_c)
                            if plt_c and plt_c[0] == 'cxa_guard_acquire':
                                call_flushes[pc] = (d - {30}) | ({0} & promoted_gprs)
                                if 0 in promoted_gprs:
                                    d.add(0)
                            elif plt_c and plt_c[0] == 'libc':
                                lm = _libc_in_mask(plt_c[1])
                                call_flushes[pc] = (d & lm)
                                d -= (lm | {0})
                            elif t_c in self.setjmp or t_c in self.scratch_in_targets:
                                call_flushes[pc] = set(d - {30})
                                d.clear()
                            else:
                                call_flushes[pc] = (d & _call_input_mask(t_c, plt_c)) - {30}
                                d -= (CALL_INPUT_GPRS | CALLER_SAVED_GPRS)
                        elif ins_c.kind == 'blr':
                            rn = bits(self.word(pc), 5, 5)
                            if hot0_blr_mode in ('ic', 'local'):
                                call_flushes[pc] = ((d & CALL_INPUT_GPRS) - {30}) | ({rn} & promoted_gprs)
                            else:
                                mask = CALL_INPUT_GPRS | ({rn} if rn < 31 else set())
                                skip = set() if rn == 30 else {30}
                                call_flushes[pc] = ((d & mask) - skip) | ({rn} & promoted_gprs)
                            d -= (CALL_INPUT_GPRS | CALLER_SAVED_GPRS)
                        else:  # rt_svc
                            call_flushes[pc] = set(d)
                            d.clear()
                    else:
                        ins_n = self.lift(pc, turbo_mem=True)
                        if ins_n.kind == 'op' and 'g_ld64_r(' in ins_n.code:
                            m_g = re.search(r'g_ld64_r\(c,\s*(\d+),', ins_n.code)
                            if m_g:
                                d.discard(int(m_g.group(1)))
                        else:
                            d |= (w_s & promoted_gprs)
                            ep_r = epilogue_restore_regs.get(pc)
                            if ep_r:
                                d -= ep_r
                        if ins_n.kind == 'ret':
                            exit_flushes[bi] |= (d & abi_ret_gprs)
                        elif ins_n.kind == 'b' and not (entry <= ins_n.target < end):
                            t_e = resolve_t(ins_n.target)
                            plt_e = classify_plt(t_e)
                            if plt_e and plt_e[0] in ('tls_get', 'hk_tls_get', 'add_x0_24', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5', 'safe_str_term'):
                                exit_flushes[bi] |= (d & abi_ret_gprs) | ({0} & promoted_gprs)
                            elif plt_e and plt_e[0] == 'noop_ret':
                                exit_flushes[bi] |= (d & abi_ret_gprs)
                            elif plt_e and plt_e[0] == 'tls_set':
                                exit_flushes[bi] |= (d & abi_ret_gprs) | ({0, 1} & promoted_gprs)
                            elif plt_e and plt_e[0] == 'libc':
                                exit_flushes[bi] |= (d & (abi_ret_gprs | _libc_in_mask(plt_e[1])))
                            elif t_e not in self.scratch_in_targets and t_e not in self.setjmp and not ret_flush_all:
                                exit_flushes[bi] |= (d & (_call_input_mask(t_e, plt_e) | {30}))
                            else:
                                exit_flushes[bi] |= set(d)
                        elif ins_n.kind in ('br', 'trap'):
                            exit_flushes[bi] |= set(d)
                        elif ins_n.kind == 'bcond' and not (entry <= ins_n.target < end):
                            t_e = resolve_t(ins_n.target)
                            plt_e = classify_plt(t_e)
                            if plt_e and plt_e[0] in ('tls_get', 'hk_tls_get', 'add_x0_24', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5', 'safe_str_term'):
                                exit_flushes[bi] |= (d & abi_ret_gprs) | ({0} & promoted_gprs)
                            elif plt_e and plt_e[0] == 'noop_ret':
                                exit_flushes[bi] |= (d & abi_ret_gprs)
                            elif plt_e and plt_e[0] == 'tls_set':
                                exit_flushes[bi] |= (d & abi_ret_gprs) | ({0, 1} & promoted_gprs)
                            else:
                                exit_flushes[bi] |= set(d)
                for s in bb_succ[bi]:
                    pf_e = edge_preflush.get((bi, s))
                    if pf_e:
                        exit_flushes[bi] |= (d & pf_e)
                if bi == nbb - 1 and bb_pcs[bi]:
                    lk = self.lift(bb_pcs[bi][-1], turbo_mem=True).kind
                    if lk not in ('b', 'br', 'ret', 'trap'):
                        exit_flushes[bi] |= set(d)
            gpr_live_in, gpr_live_out, call_live_after, abi_ret_gprs = _run_gpr_liveness(
                promoted_gprs, ret_flush_all, call_flushes=call_flushes, exit_flushes=exit_flushes
            )
            entry_live_gprs = gpr_live_in[0] if (nbb > 0 and not is_split_chunk) else set(promoted_gprs)

        # Step 4: FTZ-safe Native-BE `float _s0.._s31` CFG dataflow (V_CANON=0, V_F32_CLEAN=1, V_F32_DIRTY=2)
        # CRITICAL (PPC750CL FPSCR[NI]=1 / Cemu MXCSR FTZ=1):
        #   Untyped 32-bit values (e.g. int32 1..8,388,607 loaded by LDR Sd / FMOV Sd, Wn) look like float32 subnormals
        #   and get flushed to 0 by `lfs -> stfs`! We prove via exact CFG backward safety (`v_unsafe`) that:
        #   (a) f32_ld_* / f32_from_gpr ONLY enter float _s{d} when EVERY reachable use is pure FP arithmetic/compare/toint
        #       and NEVER reaches any store, bit-copy, canonical V-reg read, call, ret, or CFG join flush;
        #   (b) raw-bit ops (f32_st_*, f32_stp, f32_to_gpr, f32_dp1 MOV/ABS/NEG, f32_csel, f32_scalar_dup) ONLY read _s{r}
        #       when st[r] == V_DIRTY (proven true FP result) and stay pure integer when V_CANON/V_CLEAN!
        V_CANON, V_CLEAN, V_DIRTY = 0, 1, 2
        bb_v_in = [[V_CANON] * 32 for _ in range(nbb)]
        bb_v_out = [[V_CANON] * 32 for _ in range(nbb)]
        used_f32_regs = set()
        v_live_in = [set(range(32)) for _ in range(nbb)]
        f32_csel_safe_pcs = set()
        f32_dp1_safe_pcs = set()
        safe_f32_from_gpr_pcs = set()

        if use_f32_fast and nbb > 0:
            abi_ret_v = set(range(32)) if ret_flush_all else set(range(16))
            _UNTYPED_F32_LOAD_OPS = ('f32_ld_lit', 'f32_ld_u', 'f32_ld_x', 'f32_ld_s', 'f32_ldp', 'f32_from_gpr')

            # A4-B2: Track intra-BB constant MOVZ/MOVN/MOVK/ORR/MOV to exempt known non-subnormal FMOV Sd, Wn!
            for bi in range(nbb):
                gconst = {}  # r -> uint32_t constant
                for pc in bb_pcs[bi]:
                    if pc in adrp_fused:
                        gconst.pop(adrp_fused[pc][1], None)
                        continue
                    w_c = self.word(pc)
                    df_c = decoded_f32.get(pc)
                    if df_c is not None and df_c['op'] == 'f32_from_gpr':
                        rn_f = df_c['n']
                        if rn_f == 31:
                            safe_f32_from_gpr_pcs.add(pc)
                        elif rn_f in gconst:
                            val_f = gconst[rn_f]
                            exp_f = (val_f >> 23) & 0xFF
                            if (exp_f != 0 and exp_f != 0xFF) or (val_f & 0x7FFFFFFF) == 0:
                                safe_f32_from_gpr_pcs.add(pc)
                        continue
                    if (w_c & 0x7F800000) == 0x52800000:  # MOVZ Wd/Xd
                        rd_c, hw_c, imm_c = w_c & 31, bits(w_c, 21, 2), bits(w_c, 5, 16)
                        if rd_c < 31:
                            gconst[rd_c] = (imm_c << (hw_c * 16)) & 0xFFFFFFFF if hw_c < 2 else 0
                        continue
                    if (w_c & 0x7F800000) == 0x12800000:  # MOVN Wd/Xd
                        rd_c, hw_c, imm_c = w_c & 31, bits(w_c, 21, 2), bits(w_c, 5, 16)
                        if rd_c < 31:
                            gconst[rd_c] = (~(imm_c << (hw_c * 16))) & 0xFFFFFFFF if hw_c < 2 else 0xFFFFFFFF
                        continue
                    if (w_c & 0x7F800000) == 0x72800000:  # MOVK Wd/Xd
                        rd_c, hw_c, imm_c = w_c & 31, bits(w_c, 21, 2), bits(w_c, 5, 16)
                        if rd_c < 31 and rd_c in gconst and hw_c < 2:
                            mask_k = ~(0xFFFF << (hw_c * 16)) & 0xFFFFFFFF
                            gconst[rd_c] = (gconst[rd_c] & mask_k) | (imm_c << (hw_c * 16))
                        continue
                    if (w_c & 0xFF8003E0) == 0x320003E0:  # ORR Wd, WZR, #imm
                        rd_c = w_c & 31
                        if rd_c < 31 and not bits(w_c, 22, 1):
                            try:
                                imm_o, _ = decode_bit_masks(0, bits(w_c, 10, 6), bits(w_c, 16, 6), 32, False)
                                gconst[rd_c] = imm_o & 0xFFFFFFFF
                            except Unsupported:
                                gconst.pop(rd_c, None)
                        continue
                    if (w_c & 0x7FE0FFE0) == 0x2A0003E0:  # MOV Wd/Xd, Wm/Xm
                        rd_c, rm_c = w_c & 31, bits(w_c, 16, 5)
                        if rd_c < 31:
                            if rm_c == 31:
                                gconst[rd_c] = 0
                            elif rm_c in gconst:
                                gconst[rd_c] = gconst[rm_c]
                            else:
                                gconst.pop(rd_c, None)
                        continue
                    ins_c = self.lift(pc, turbo_mem=True)
                    if ins_c.kind in ('bl', 'blr') or (ins_c.kind == 'op' and 'rt_svc(' in ins_c.code):
                        gconst.clear()
                    elif ins_c.kind == 'op':
                        _, w_g = insn_gpr_rw[pc][0], insn_gpr_rw[pc][1]
                        for rg in w_g:
                            gconst.pop(rg, None)

            # A4-B2: Exact per-instruction backward FTZ transfer (propagates `d in un => src in un` for copy/csel/dp1!)
            def _v_unsafe_step_back(pc, un):
                if pc in adrp_fused or pc in dead_strip_pcs:
                    return un
                w = self.word(pc)
                ins = self.lift(pc, turbo_mem=True)
                if ins.kind == 'bl':
                    t_v = resolve_t(ins.target)
                    plt_c = classify_plt(t_v)
                    if plt_c and plt_c[0] in ('tls_get', 'hk_tls_get', 'tls_set', 'sys_tick', 'core_num', 'noop_ret', 'add_x0_24', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5', 'safe_str_term', 'libc'):
                        return un
                    if not plt_c and classify_leaf(t_v) is not None:
                        return un
                    if plt_c and plt_c[0] == 'cxa_guard_acquire':
                        return un | set(range(32))
                    if plt_c and plt_c[0] == 'math_f1':
                        return (un - {0}) if 0 in allowed_f32_regs else (un | {0})
                    if plt_c and plt_c[0] == 'math_f2':
                        return (un - {0}) if (0 in allowed_f32_regs and 1 in allowed_f32_regs) else (un | {0, 1})
                    if plt_c and plt_c[0] == 'math_d1':
                        return un | {0}
                    if plt_c and plt_c[0] == 'math_d2':
                        return un | {0, 1}
                    if plt_c and plt_c[0] == 'setjmp':
                        return un | set(range(32))
                    if t_v in self.scratch_in_targets:
                        return un | set(range(32))
                    return (un - (set(range(8)) | set(range(16, 32)))) | set(range(16))
                if ins.kind == 'blr':
                    return (un - (set(range(8)) | set(range(16, 32)))) | set(range(16))
                if ins.kind == 'trap' or (ins.kind == 'op' and 'rt_svc(' in ins.code):
                    return un | set(range(32))
                if ins.kind in ('b', 'bcond', 'br', 'ret'):
                    return un
                df = decoded_f32.get(pc)
                if df is not None:
                    op = df['op']
                    if op in ('f32_dp2', 'f32_fma', 'f32_imm', 'f32_fromint'):
                        return un - {df['d']}
                    if op == 'f32_dp1':
                        if df['opc'] == 3:  # FSQRT
                            return un - {df['d']}
                        # Exact conditional backward propagation: n is unsafe IFF d is unsafe!
                        d_r = df['d']
                        return ((un - {d_r}) | {df['n']}) if d_r in un else (un - {d_r})
                    if op in ('f32_cmp', 'f32_toint'):
                        return un
                    if op == 'f32_scalar_toint':
                        return un - {df['d']}
                    if op in ('f32_s2d', 'f32_d2s', 'f32_scalar_fromint'):
                        return (un - {df['d']}) | {df['n']}
                    if op == 'f32_scalar_idx':
                        return (un - {df['d']}) | {df['m']}
                    if op in ('f32_ld_lit', 'f32_ld_u', 'f32_ld_x', 'f32_ld_s'):
                        return un - {df['rt']}
                    if op == 'f32_from_gpr':
                        return un - {df['d']}
                    if op == 'f32_ldp':
                        return un - {df['rt'], df['rt2']}
                    if op in ('f32_st_u', 'f32_st_x', 'f32_st_s'):
                        return un | {df['rt']}
                    if op == 'f32_stp':
                        return un | {df['rt'], df['rt2']}
                    if op == 'f32_to_gpr':
                        return un | {df['n']}
                    if op == 'f32_csel':
                        d_r = df['d']
                        return ((un - {d_r}) | {df['n'], df['m']}) if d_r in un else (un - {d_r})
                    if op == 'v_mov128':
                        d_r = df['d']
                        return ((un - {d_r}) | {df['n']}) if d_r in un else (un - {d_r})
                    if op == 'f32_scalar_dup':
                        d_r = df['d']
                        if df['idx'] == 0:
                            return ((un - {d_r}) | {df['n']}) if d_r in un else (un - {d_r})
                        return (un - {d_r}) | {df['n']}
                    if op == 'canon_v_r':
                        return un | set(df['v_read'])
                    if op == 'canon_v_w':
                        return un - set(df['v_write'])
                    if op == 'canon_v_rw':
                        return (un - set(df['v_write'])) | set(df['v_read'])
                if self._touches_v_regs(w, ins.code):
                    return un | set(range(32))
                return un

            # Forward state transfer simulation for one basic block
            def sim_block_v(bi, init_st):
                st = list(init_st)
                for pc in bb_pcs[bi]:
                    if pc in adrp_fused or pc in dead_strip_pcs:
                        continue
                    w = self.word(pc)
                    ins = self.lift(pc, turbo_mem=True)
                    if ins.kind == 'bl':
                        t_sv = resolve_t(ins.target)
                        plt_c = classify_plt(t_sv)
                        if plt_c and plt_c[0] in ('tls_get', 'hk_tls_get', 'tls_set', 'sys_tick', 'core_num', 'cxa_guard_acquire', 'noop_ret', 'add_x0_24', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5', 'safe_str_term', 'libc'):
                            continue
                        if not plt_c and classify_leaf(t_sv) is not None:
                            continue
                        if plt_c and plt_c[0] in ('math_f1', 'math_f2'):
                            need_r = (0,) if plt_c[0] == 'math_f1' else (0, 1)
                            if all(r in allowed_f32_regs for r in need_r):
                                if plt_c[0] == 'math_f2' and st[1] == V_CANON:
                                    st[1] = V_CLEAN
                                st[0] = V_DIRTY
                            else:
                                for r in need_r:
                                    if st[r] == V_DIRTY:
                                        st[r] = V_CLEAN
                                st[0] = V_CANON
                            continue
                        if plt_c and plt_c[0] in ('math_d1', 'math_d2'):
                            if plt_c[0] == 'math_d2' and st[1] == V_DIRTY:
                                st[1] = V_CLEAN
                            st[0] = V_CANON
                            continue
                        if plt_c and plt_c[0] == 'setjmp':
                            st = [V_CANON] * 32
                            continue
                        is_sc = (t_sv in self.scratch_in_targets)
                        for r in range(32):
                            if not is_sc and 8 <= r <= 15:
                                if st[r] == V_DIRTY:
                                    st[r] = V_CLEAN
                            else:
                                st[r] = V_CANON
                        continue
                    if ins.kind == 'blr':
                        for r in range(32):
                            if 8 <= r <= 15:
                                if st[r] == V_DIRTY:
                                    st[r] = V_CLEAN
                            else:
                                st[r] = V_CANON
                        continue
                    if ins.kind == 'trap' or (ins.kind == 'op' and 'rt_svc(' in ins.code):
                        st = [V_CANON] * 32
                        continue
                    if ins.kind in ('b', 'bcond', 'br', 'ret'):
                        continue
                    df = decoded_f32.get(pc)
                    if df is not None:
                        op = df['op']
                        if op == 'v_mov128':
                            d, n = df['d'], df['n']
                            st[d] = V_DIRTY if st[n] == V_DIRTY else V_CANON
                            continue
                        if op == 'canon_v_r':
                            for r in df['v_read']:
                                if st[r] == V_DIRTY:
                                    st[r] = V_CLEAN
                            continue
                        if op == 'canon_v_w':
                            for r in df['v_write']:
                                st[r] = V_CANON
                            continue
                        if op == 'canon_v_rw':
                            for r in df['v_read']:
                                if st[r] == V_DIRTY:
                                    st[r] = V_CLEAN
                            for r in df['v_write']:
                                st[r] = V_CANON
                            continue
                        if op in ('f32_st_u', 'f32_st_x', 'f32_st_s', 'f32_stp', 'f32_to_gpr'):
                            continue
                        if op == 'f32_scalar_toint':
                            n, d = df['n'], df['d']
                            if st[n] == V_CANON:
                                st[n] = V_CLEAN
                            st[d] = V_CANON
                            continue
                        if op == 'f32_dp1':
                            opc, d, n = df['opc'], df['d'], df['n']
                            if opc == 3 or pc in f32_dp1_safe_pcs:
                                if st[n] == V_CANON:
                                    st[n] = V_CLEAN
                                st[d] = V_DIRTY
                            elif st[n] == V_DIRTY:
                                st[d] = V_DIRTY
                            else:
                                st[d] = V_CANON
                            continue
                        if op == 'f32_csel':
                            d, n, m = df['d'], df['n'], df['m']
                            if (st[n] == V_DIRTY and st[m] == V_DIRTY) or pc in f32_csel_safe_pcs:
                                if st[n] == V_CANON:
                                    st[n] = V_CLEAN
                                if st[m] == V_CANON:
                                    st[m] = V_CLEAN
                                st[d] = V_DIRTY
                            else:
                                if st[n] == V_DIRTY:
                                    st[n] = V_CLEAN
                                if st[m] == V_DIRTY:
                                    st[m] = V_CLEAN
                                st[d] = V_CANON
                            continue
                        if op == 'f32_scalar_dup':
                            n, d, idx_l = df['n'], df['d'], df['idx']
                            if idx_l == 0 and st[n] == V_DIRTY:
                                st[d] = V_DIRTY
                            else:
                                if st[n] == V_DIRTY:
                                    st[n] = V_CLEAN
                                st[d] = V_CANON
                            continue
                        if op == 'f32_scalar_fromint':
                            n, d = df['n'], df['d']
                            if st[n] == V_DIRTY:
                                st[n] = V_CLEAN
                            st[d] = V_DIRTY
                            continue
                        if op == 'f32_scalar_idx':
                            d, n, m, idx_l = df['d'], df['n'], df['m'], df['idx']
                            if idx_l == 0 and st[m] in (V_CLEAN, V_DIRTY):
                                pass
                            elif st[m] == V_DIRTY:
                                st[m] = V_CLEAN
                            for r in df['s_read']:
                                if st[r] == V_CANON:
                                    st[r] = V_CLEAN
                            st[d] = V_DIRTY
                            continue
                        if op == 'f32_s2d':
                            n, d = df['n'], df['d']
                            if st[n] == V_CANON:
                                st[n] = V_CLEAN
                            st[d] = V_CANON
                            continue
                        if op == 'f32_d2s':
                            n, d = df['n'], df['d']
                            if st[n] == V_DIRTY:
                                st[n] = V_CLEAN
                            st[d] = V_DIRTY
                            continue
                        # Pure scalar f32 op (dp2, fma, imm, fromint, toint, cmp, or proven-safe ld/from_gpr)
                        for r in df.get('s_read', ()):
                            if st[r] == V_CANON:
                                st[r] = V_CLEAN
                        for r in df.get('s_write', ()):
                            st[r] = V_DIRTY
                        continue
                    if self._touches_v_regs(w, ins.code):
                        st = [V_CANON] * 32
                return st

            # Backward V-register liveness (fixed across passes since downgraded loads still def same reg)
            bb_v_use = [set() for _ in range(nbb)]
            bb_v_def = [set() for _ in range(nbb)]
            bb_v_exit = [set() for _ in range(nbb)]
            for i in range(nbb):
                u, d = set(), set()
                for pc in bb_pcs[i]:
                    if pc in adrp_fused or pc in dead_strip_pcs:
                        continue
                    ins = self.lift(pc, turbo_mem=True)
                    if ins.kind == 'bl':
                        t_vu = resolve_t(ins.target)
                        plt_c = classify_plt(t_vu)
                        if plt_c and plt_c[0] in ('tls_get', 'hk_tls_get', 'tls_set', 'sys_tick', 'core_num', 'noop_ret', 'add_x0_24', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5', 'safe_str_term', 'libc'):
                            continue
                        if not plt_c and classify_leaf(t_vu) is not None:
                            continue
                        if plt_c and plt_c[0] in ('math_f1', 'math_d1'):
                            if 0 not in d: u.add(0)
                            d.add(0)
                            continue
                        if plt_c and plt_c[0] in ('math_f2', 'math_d2'):
                            for r in (0, 1):
                                if r not in d: u.add(r)
                            d.add(0)
                            continue
                        u |= (set(range(32)) - d)
                        continue
                    if ins.kind in ('blr', 'trap') or (ins.kind == 'op' and 'rt_svc(' in ins.code):
                        u |= (set(range(32)) - d)
                        continue
                    df = decoded_f32.get(pc)
                    if df is not None:
                        op = df['op']
                        if op == 'v_mov128':
                            if df['n'] not in d: u.add(df['n'])
                            d.add(df['d'])
                            continue
                        for r in df.get('s_read', ()) + df.get('v_read', ()):
                            if r not in d: u.add(r)
                        for r in df.get('s_write', ()) + df.get('v_write', ()):
                            d.add(r)
                        continue
                    if self._touches_v_regs(self.word(pc), ins.code):
                        u |= (set(range(32)) - d)
                bb_v_use[i] = u
                bb_v_def[i] = d
                if bb_pcs[i]:
                    lk = self.lift(bb_pcs[i][-1], turbo_mem=True).kind
                    if lk == 'ret':
                        bb_v_exit[i] = set(abi_ret_v)
                    elif lk in ('b', 'bcond') and not (entry <= self.lift(bb_pcs[i][-1], turbo_mem=True).target < end):
                        bb_v_exit[i] = set(range(32))
                    elif lk == 'br' or lk == 'trap' or (i == nbb - 1 and lk not in ('b', 'br', 'ret', 'trap')):
                        bb_v_exit[i] = set(range(32))

            v_live_in = [set() for _ in range(nbb)]
            v_live_out = [set(bb_v_exit[i]) for i in range(nbb)]
            changed = True
            while changed:
                changed = False
                for i in range(nbb - 1, -1, -1):
                    out_s = set(bb_v_exit[i])
                    for s in bb_succ[i]:
                        out_s |= v_live_in[s]
                    in_s = bb_v_use[i] | (out_s - bb_v_def[i])
                    if out_s != v_live_out[i] or in_s != v_live_in[i]:
                        v_live_out[i] = out_s
                        v_live_in[i] = in_s
                        changed = True

            # Iterative FTZ-safe proof + forward V state meet + loop-entry V-reg reload hoisting!
            v_unsafe_edge = [set() for _ in range(nbb)]
            loop_v_hoist = set()  # (header_bi, r) where bb_v_in[h][r] forced V_DIRTY & pre-loop entry reloads _s{r}
            seed_v_list = sorted(seed_bbs_f)
            for _ftz_pass in range(6):
                u_in = [set() for _ in range(nbb)]
                u_out = [set(bb_v_exit[i]) | v_unsafe_edge[i] for i in range(nbb)]
                ch_u = True
                while ch_u:
                    ch_u = False
                    for i in range(nbb - 1, -1, -1):
                        os_u = set(bb_v_exit[i]) | v_unsafe_edge[i]
                        for s in bb_succ[i]:
                            os_u |= u_in[s]
                        cur_u = set(os_u)
                        for pc in reversed(bb_pcs[i]):
                            cur_u = _v_unsafe_step_back(pc, cur_u)
                        if os_u != u_out[i] or cur_u != u_in[i]:
                            u_out[i] = os_u
                            u_in[i] = cur_u
                            ch_u = True

                # Downgrade untyped loads whose output reaches unsafe use; compute safe f32_csel / f32_dp1 sets!
                new_csel_safe = set()
                new_dp1_safe = set()
                for i in range(nbb):
                    un = set(u_out[i])
                    for pc in reversed(bb_pcs[i]):
                        df = decoded_f32.get(pc)
                        if df is not None:
                            op = df['op']
                            if op in _UNTYPED_F32_LOAD_OPS and pc not in safe_f32_from_gpr_pcs:
                                if any(r in un for r in df['s_write']):
                                    decoded_f32[pc] = {'op': 'canon_v_w', 'v_write': df['s_write'], 'v_read': ()}
                            elif op == 'f32_csel' and df['d'] not in un:
                                new_csel_safe.add(pc)
                            elif op == 'f32_dp1' and df['opc'] in (0, 1, 2) and df['d'] not in un:
                                new_dp1_safe.add(pc)
                        un = _v_unsafe_step_back(pc, un)
                f32_csel_safe_pcs = new_csel_safe
                f32_dp1_safe_pcs = new_dp1_safe
                # Revoke any loop_v_hoist that became unsafe
                loop_v_hoist = {(h, r) for (h, r) in loop_v_hoist if r not in u_in[h]}

                # Re-run forward V state meet seeded at ALL chunk/fn entry points
                def _run_v_fwd():
                    vin = [[V_CANON] * 32 for _ in range(nbb)]
                    vout = [[V_CANON] * 32 for _ in range(nbb)]
                    vis_v = [False] * nbb
                    q_v = list(seed_v_list)
                    for sb in seed_v_list:
                        vis_v[sb] = True
                    while q_v:
                        bi = q_v.pop(0)
                        out_st = sim_block_v(bi, vin[bi])
                        vout[bi] = out_st
                        for s in bb_succ[bi]:
                            if not vis_v[s]:
                                vis_v[s] = True
                                vin[s] = [V_DIRTY if (s, r) in loop_v_hoist else out_st[r] for r in range(32)]
                                q_v.append(s)
                            else:
                                new_in = list(vin[s])
                                diff = False
                                for r in range(32):
                                    if (s, r) in loop_v_hoist:
                                        if new_in[r] != V_DIRTY:
                                            new_in[r] = V_DIRTY
                                            diff = True
                                    elif new_in[r] != out_st[r] and new_in[r] != V_CANON:
                                        new_in[r] = V_CANON
                                        diff = True
                                if diff:
                                    vin[s] = new_in
                                    if s not in q_v:
                                        q_v.append(s)
                    return vin, vout, vis_v

                bb_v_in, bb_v_out, vis_v = _run_v_fwd()

                # A4-B2: Loop-entry V-reg reload hoisting (keep loop-carried float regs in FPR across back-edges!)
                added_hoist = False
                for h_bi in range(1, nbb):
                    if h_bi in seed_bbs_f or not vis_v[h_bi]:
                        continue
                    bpreds = [p for p in bb_pred[h_bi] if p >= h_bi and vis_v[p]]
                    epreds = [p for p in bb_pred[h_bi] if p < h_bi and vis_v[p]]
                    if not bpreds or not epreds:
                        continue
                    for r in allowed_f32_regs:
                        if (h_bi, r) in loop_v_hoist:
                            continue
                        if bb_v_in[h_bi][r] == V_CANON and r in v_live_in[h_bi] and r not in u_in[h_bi]:
                            if (all(bb_v_out[bp][r] in (V_DIRTY, V_CLEAN) for bp in bpreds)
                                    and any(bb_v_out[bp][r] == V_DIRTY for bp in bpreds)):
                                loop_v_hoist.add((h_bi, r))
                                added_hoist = True
                if added_hoist:
                    bb_v_in, bb_v_out, vis_v = _run_v_fwd()

                # Check if any V_DIRTY reg gets flushed on a CFG join edge; if so mark unsafe at that edge & repeat!
                added_edge = False
                for bi in range(nbb):
                    for s in bb_succ[bi]:
                        for r in range(32):
                            if bb_v_out[bi][r] == V_DIRTY and bb_v_in[s][r] == V_CANON and r in v_live_in[s]:
                                if r not in v_unsafe_edge[bi]:
                                    v_unsafe_edge[bi].add(r)
                                    added_edge = True
                if not added_edge and not added_hoist:
                    break

        # Step 5: Emit function body!
        body = []

        def gpr_var(r):
            if r == 'sp':
                if 'sp' in promoted_gprs:
                    return '_sp32' if sp_narrow else '_sp'
                return 'c->sp'
            if r in promoted_gprs:
                return f'_w{r}' if r in narrow_u32_gprs else f'_x{r}'
            return f'c->x[{r}]'

        def lo32_var(r):
            if r == 31:
                return '0u'
            if r == 'sp':
                if 'sp' in promoted_gprs:
                    return '_sp32' if sp_narrow else '(uint32_t)_sp'
                return 'c->sp32.lo'
            if r in promoted_gprs:
                return f'_w{r}' if r in narrow_u32_gprs else f'(uint32_t)_x{r}'
            return f'c->x32[{r}].lo'

        def emit_u32_write(pc_w, rd, expr32):
            if rd == 31:
                return f'(void)({expr32});'
            if rd in promoted_gprs:
                if rd in narrow_u32_gprs:
                    return f'_w{rd} = (uint32_t)({expr32});'
                return f'_x{rd} = (uint64_t)(uint32_t)({expr32});'
            nh = leap1a_need_hi32_after.get(pc_w)
            hi0 = leap1a_cpu_hi0_before.get(pc_w, ())
            if (nh is not None and rd not in nh) or (rd in hi0):
                return f'c->x32[{rd}].lo = (uint32_t)({expr32});'
            return f'c->x32[{rd}].hi = 0u; c->x32[{rd}].lo = (uint32_t)({expr32});'

        def rw(code):
            return self._rewrite_unpromoted_lo32(self._rewrite_gprs(code, promoted_gprs, narrow_u32_gprs, sp_narrow))

        def emit_cmp_cond_expr(pc_c, prod_c, cond_c):
            """Build exact C condition expression for integer CMP/CCMP, narrowing 64-bit u32-proven compares to cmplw!"""
            sf_c = prod_c['sf']
            pk_c = prod_c['kind']
            if sf_c and pk_c == 'subs' and prod_c['rd'] == 31 and cond_c in (0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13):
                vb_c = leap1a_val_before.get(pc_c)
                if vb_c is not None and re.fullmatch(r'c->x\[\d+\]', prod_c['a'].strip()):
                    ra_c = int(prod_c['a'].strip()[5:-1])
                    if vb_c[ra_c] <= V_U32:
                        pb_s = prod_c['b'].strip()
                        m_lit = _RE_LIT64_CONST.match(pb_s)
                        m_reg = re.fullmatch(r'c->x\[(\d+)\]', pb_s)
                        b32 = None
                        if m_lit is not None and int(m_lit.group(1), 16) < 0x100000000:
                            b32 = f'0x{int(m_lit.group(1), 16):x}u'
                        elif m_reg is not None and vb_c[int(m_reg.group(1))] <= V_U32:
                            b32 = lo32_var(int(m_reg.group(1)))
                        if b32 is not None:
                            a32 = lo32_var(ra_c)
                            # Exact for ALL 0 <= a, b < 2^32 (signed & unsigned comparisons are identical!)
                            op_u = {
                                0: '==', 1: '!=', 2: '>=', 3: '<', 4: '<', 5: '>=',
                                8: '>', 9: '<=', 10: '>=', 11: '<', 12: '>', 13: '<=',
                            }[cond_c]
                            return f'({a32} {op_u} {b32})'
            ut_c = f'uint{64 if sf_c else 32}_t'
            a_e = rw(prod_c['a'])
            b_e = rw(prod_c['b'])
            if pk_c == 'ands' and prod_c.get('inv_b'):
                b_e = f'({ut_c})~({b_e})'
            return self._fused_cond_expr(prod_c, cond_c, f'({ut_c})({a_e})', f'({ut_c})({b_e})')

        def rw_fp(code):
            c_rw = rw(code)
            if use_f32_fast:
                if 'hot_fp_op_s(' in c_rw:
                    c_rw = c_rw.replace('hot_fp_op_s(', 'hot_fp_op_s_fast(')
                if 'hot_fp_cmp_s(' in c_rw:
                    c_rw = c_rw.replace('hot_fp_cmp_s(', 'hot_fp_cmp_s_fast(')
                if 'hot_fp_fma_s(' in c_rw:
                    c_rw = c_rw.replace('hot_fp_fma_s(', 'hot_fp_fma_s_fast(')
                if 'hot_fp_op_d(' in c_rw:
                    c_rw = c_rw.replace('hot_fp_op_d(', 'hot_fp_op_d_fast(')
                if 'hot_fp_cmp_d(' in c_rw:
                    c_rw = c_rw.replace('hot_fp_cmp_d(', 'hot_fp_cmp_d_fast(')
            return c_rw

        def flush_gprs_code(regs, skip=()):
            stmts = []
            for r in sorted(regs, key=lambda x: (100 if x == 'sp' else x)):
                if r in skip or r not in promoted_gprs or r not in written_gprs:
                    continue
                if r == 'sp':
                    stmts.append('c->sp = (uint64_t)_sp32;' if sp_narrow else 'c->sp = _sp;')
                elif r in narrow_u32_gprs:
                    stmts.append(f'c->x[{r}] = (uint64_t)_w{r};')
                else:
                    stmts.append(f'c->x[{r}] = _x{r};')
            return ' '.join(stmts)

        def reload_gprs_code(regs):
            stmts = []
            for r in sorted(regs, key=lambda x: (100 if x == 'sp' else x)):
                if r not in promoted_gprs:
                    continue
                if r == 'sp':
                    stmts.append('_sp32 = c->sp32.lo;' if sp_narrow else '_sp = c->sp;')
                elif r in narrow_u32_gprs:
                    stmts.append(f'_w{r} = c->x32[{r}].lo;')
                else:
                    stmts.append(f'_x{r} = c->x[{r}];')
            return ' '.join(stmts)

        def ensure_s_read(st, r, stmts):
            used_f32_regs.add(r)
            if st[r] == V_CANON:
                stmts.append(f'_s{r} = v_getf32(&c->v[{r}], 0);')
                st[r] = V_CLEAN

        def flush_v_regs(st, regs, stmts, mark_clean=True):
            for r in sorted(regs):
                if st[r] == V_DIRTY:
                    stmts.append(f'hot_v_setf32(c, {r}, _s{r});')
                    if mark_clean:
                        st[r] = V_CLEAN

        def edge_sync_code(st, dirty_set, target_pc, is_ext=False, is_ret=False, ext_mask=None, from_bi=None):
            stmts = []
            if is_ret:
                if use_f32_fast:
                    ret_v = range(32) if ret_flush_all else range(16)
                    for r in ret_v:
                        if st[r] == V_DIRTY:
                            stmts.append(f'hot_v_setf32(c, {r}, _s{r});')
                fg = flush_gprs_code(dirty_set & abi_ret_gprs)
                if fg:
                    stmts.append(fg)
                return ' '.join(stmts)
            if is_ext:
                if use_f32_fast:
                    for r in range(32):
                        if st[r] == V_DIRTY:
                            stmts.append(f'hot_v_setf32(c, {r}, _s{r});')
                fg = flush_gprs_code(dirty_set if ext_mask is None else (dirty_set & ext_mask))
                if fg:
                    stmts.append(fg)
                return ' '.join(stmts)
            if target_pc in bb_idx:
                ti = bb_idx[target_pc]
                if from_bi is not None:
                    pf = edge_preflush.get((from_bi, ti))
                    if pf:
                        fg = flush_gprs_code(dirty_set & pf)
                        if fg:
                            stmts.append(fg)
                    hi0_c = edge_hi0_clear.get((from_bi, ti))
                    if hi0_c:
                        for r_h in sorted(hi0_c):
                            stmts.append(f'c->x32[{r_h}].hi = 0u;')
                if use_f32_fast:
                    tgt_in = bb_v_in[ti]
                    tgt_lv = v_live_in[ti]
                    for r in range(32):
                        if st[r] == V_DIRTY and tgt_in[r] == V_CANON and r in tgt_lv:
                            stmts.append(f'hot_v_setf32(c, {r}, _s{r});')
                        elif st[r] == V_CANON and tgt_in[r] == V_DIRTY:
                            used_f32_regs.add(r)
                            stmts.append(f'_s{r} = v_getf32(&c->v[{r}], 0);')
            return ' '.join(stmts)

        def emit_jump_stmt(st, dirty_set, t, from_pc=None, from_bi=None):
            if entry <= t < end:
                es = edge_sync_code(st, dirty_set, t, from_bi=from_bi)
                mb = '/*BE_BARRIER*/ ' if (from_pc is not None and t <= from_pc) else ''
                return (es + ' ' if es else '') + mb + jump(t)
            # External tail jump (check SDK fontll PLT direct + PLT bypass too!)
            dt = self.sdk_fontll_plt_direct.get(t)
            if dt is not None and direct_ok(dt):
                es = edge_sync_code(st, dirty_set, dt, is_ext=True)
                refs.add(dt)
                return (es + ' ' if es else '') + f'TAIL_CALL({fname(dt)}(c));'
            plt_c = classify_plt(t)
            if plt_c:
                pk, sym, got = plt_c
                if pk == 'tls_get':
                    self.stats['cold_tls_get'] += 1
                    d_copy = set(dirty_set)
                    x0_v = gpr_var(0)
                    s_pre = [f'{{ uint32_t _tp = HLD32((uint32_t)c->tpidrro + 0x1f8u); {x0_v} = HLD64(_tp + 0x80u + ((uint32_t){x0_v} << 3)); }}']
                    if 0 in promoted_gprs:
                        d_copy.add(0)
                    es = edge_sync_code(st, d_copy, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'hk_tls_get':
                    self.stats['cold_hk_tls_get'] += 1
                    d_copy = set(dirty_set)
                    x0_v = gpr_var(0)
                    s_pre = [f'{{ uint32_t _tp = HLD32((uint32_t)c->tpidrro + 0x1f8u); uint32_t _ha = HLD32(_tp + 0x80u + (HLD32(0x4aa4094u) << 3)); {x0_v} = HLD64(_ha + (((uint32_t){x0_v} & 0xffffu) << 3)); }}']
                    if 0 in promoted_gprs:
                        d_copy.add(0)
                    es = edge_sync_code(st, d_copy, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'tls_set':
                    self.stats['cold_tls_set'] += 1
                    x0_v, x1_v = gpr_var(0), gpr_var(1)
                    s_pre = [f'{{ uint32_t _tp = HLD32((uint32_t)c->tpidrro + 0x1f8u); HST64(_tp + 0x80u + ((uint32_t){x0_v} << 3), {x1_v}); }}']
                    es = edge_sync_code(st, dirty_set, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'sys_tick':
                    d_copy = set(dirty_set)
                    x0_v = gpr_var(0)
                    s_pre = [f'{x0_v} = rt_ticks();']
                    if 0 in promoted_gprs:
                        d_copy.add(0)
                    es = edge_sync_code(st, d_copy, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'core_num':
                    d_copy = set(dirty_set)
                    x0_v = gpr_var(0)
                    cast = '' if 0 in narrow_u32_gprs else '(uint64_t)'
                    s_pre = [f'{x0_v} = {cast}rt_current_core(c);']
                    if 0 in promoted_gprs:
                        d_copy.add(0)
                    es = edge_sync_code(st, d_copy, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'noop_ret':
                    self.stats['cold_noop_ret'] += 1
                    es = edge_sync_code(st, dirty_set, t, is_ret=True)
                    return (es + ' ' if es else '') + 'return;'
                if pk == 'add_x0_24':
                    self.stats['cold_add_x0_24'] += 1
                    d_copy = set(dirty_set)
                    x0_v = gpr_var(0)
                    s_pre = [f'{x0_v} = {x0_v} + 0x24u;' if 0 in narrow_u32_gprs else f'{x0_v} = (uint64_t)({x0_v} + 0x24ull);']
                    if 0 in promoted_gprs:
                        d_copy.add(0)
                    es = edge_sync_code(st, d_copy, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'u8_lt8':
                    self.stats['cold_u8_lt8'] += 1
                    d_copy = set(dirty_set)
                    x0_v = gpr_var(0)
                    cast = '' if 0 in narrow_u32_gprs else '(uint64_t)'
                    s_pre = [f'{x0_v} = {cast}(HLD8((uint32_t){x0_v}) < 8u);']
                    if 0 in promoted_gprs:
                        d_copy.add(0)
                    es = edge_sync_code(st, d_copy, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'u16_ne_glob_42d2598':
                    self.stats['cold_u16_ne_glob_42d2598'] += 1
                    d_copy = set(dirty_set)
                    x0_v = gpr_var(0)
                    cast = '' if 0 in narrow_u32_gprs else '(uint64_t)'
                    s_pre = [f'{x0_v} = {cast}(HLD16({lo32_var(0)}) != HLD16(HLD32(0x42d2598u)));']
                    if 0 in promoted_gprs:
                        d_copy.add(0)
                    es = edge_sync_code(st, d_copy, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'u32_eq5':
                    self.stats['cold_u32_eq5'] += 1
                    d_copy = set(dirty_set)
                    x0_v = gpr_var(0)
                    cast = '' if 0 in narrow_u32_gprs else '(uint64_t)'
                    s_pre = [f'{x0_v} = {cast}(HLD32((uint32_t){x0_v}) == 5u);']
                    if 0 in promoted_gprs:
                        d_copy.add(0)
                    es = edge_sync_code(st, d_copy, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'safe_str_term':
                    self.stats['cold_safe_str_term'] += 1
                    x0_v = gpr_var(0)
                    s_pre = [f'{{ uint32_t _s = (uint32_t){x0_v}; HST8(HLD32(_s + 8u) + HLD32(_s + 0x10u) - 1u, 0u); }}']
                    es = edge_sync_code(st, dirty_set, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'libc':
                    ext_m = (abi_ret_gprs | _libc_in_mask(sym)) if not ret_flush_all else None
                    es = edge_sync_code(st, dirty_set, t, is_ext=True, ext_mask=ext_m)
                    return (es + ' ' if es else '') + f'TAIL_CALL(hle_{sym}(c));'
                if pk == 'sead_cs':
                    self.stats[f'cold_sead_cs_{sym}'] += 1
                    es = edge_sync_code(st, dirty_set, t, is_ext=True)
                    return (es + ' ' if es else '') + f'TAIL_CALL(rt_sead_cs_{sym}(c));'
                if pk == 'math_f1':
                    st_copy = list(st)
                    s_pre = []
                    if use_f32_fast and 0 in allowed_f32_regs:
                        ensure_s_read(st_copy, 0, s_pre)
                        s_pre.append(f'_s0 = {sym}(_s0);')
                        st_copy[0] = V_DIRTY
                        es = edge_sync_code(st_copy, dirty_set, t, is_ret=True)
                    else:
                        if use_f32_fast:
                            flush_v_regs(st_copy, (0,), s_pre)
                            st_copy[0] = V_CANON
                        es = edge_sync_code(st_copy, dirty_set, t, is_ret=True)
                        s_pre.append(f'hot_v_setf32(c, 0, {sym}(v_getf32(&c->v[0], 0)));')
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk == 'math_f2':
                    st_copy = list(st)
                    s_pre = []
                    if use_f32_fast and 0 in allowed_f32_regs and 1 in allowed_f32_regs:
                        ensure_s_read(st_copy, 0, s_pre)
                        ensure_s_read(st_copy, 1, s_pre)
                        s_pre.append(f'_s0 = {sym}(_s0, _s1);')
                        st_copy[0] = V_DIRTY
                        es = edge_sync_code(st_copy, dirty_set, t, is_ret=True)
                    else:
                        if use_f32_fast:
                            flush_v_regs(st_copy, (0, 1), s_pre)
                            st_copy[0] = V_CANON
                        es = edge_sync_code(st_copy, dirty_set, t, is_ret=True)
                        s_pre.append(f'hot_v_setf32(c, 0, {sym}(v_getf32(&c->v[0], 0), v_getf32(&c->v[1], 0)));')
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk in ('math_d1', 'math_d2'):
                    st_copy = list(st)
                    s_pre = []
                    if use_f32_fast:
                        flush_v_regs(st_copy, (0,) if pk == 'math_d1' else (0, 1), s_pre)
                        st_copy[0] = V_CANON
                    if pk == 'math_d1':
                        s_pre.append(f'hot_v_setf64(c, 0, {sym}(v_getf64(&c->v[0], 0)));')
                    else:
                        s_pre.append(f'hot_v_setf64(c, 0, {sym}(v_getf64(&c->v[0], 0), v_getf64(&c->v[1], 0)));')
                    es = edge_sync_code(st_copy, dirty_set, t, is_ret=True)
                    return ' '.join(s_pre + ([es] if es else []) + ['return;'])
                if pk in ('got', 'cxa_guard_acquire'):
                    es = edge_sync_code(st, dirty_set, t, is_ext=True)
                    if got is not None:
                        if rtcache_got_targets is not None:
                            rtcache_got_targets.add(got)
                            self.stats['hot0_tc_got_tails'] += 1
                            return (es + ' ' if es else '') + f'TAIL_CALL(_tc_got_{got:08x}(c));'
                        return (es + ' ' if es else '') + f'TAIL_CALL(rt_tail(c, HLD32(0x{got:x}u)));'
                    if rtcache_targets is not None and _is_rtcache_target(t):
                        rtcache_targets.add(t)
                        self.stats['hot0_tc_tails'] += 1
                        return (es + ' ' if es else '') + f'TAIL_CALL(_tc_{t:08x}(c));'
                    return (es + ' ' if es else '') + f'TAIL_CALL(rt_tail(c, 0x{t:x}u));'
            t_ext = resolve_t(t)
            ext_m = (_call_input_mask(t_ext) | {30}) if (t_ext not in self.scratch_in_targets and t_ext not in self.setjmp and not ret_flush_all) else None
            es = edge_sync_code(st, dirty_set, t, is_ext=True, ext_mask=ext_m)
            return (es + ' ' if es else '') + jump(t)

        def f32_hex_lit(val):
            fval = struct.unpack('<f', struct.pack('<I', val))[0]
            return fval.hex() + 'f'

        def emit_scalar_f32_op(df, st, pc_f):
            op = df['op']
            stmts = []
            if op == 'f32_ld_lit':
                rt = df['rt']
                used_f32_regs.add(rt)
                stmts.append(f'_s{rt} = HLDF32(0x{df["addr"]:x}u);')
                st[rt] = V_DIRTY
                return ' '.join(stmts)
            if op in ('f32_ld_u', 'f32_st_u'):
                rt, rn, off = df['rt'], df['rn'], df['off']
                base32 = lo32_var('sp' if rn == 31 else rn)
                ea = f'{base32} + 0x{off:x}u' if off else base32
                if op == 'f32_ld_u':
                    used_f32_regs.add(rt)
                    stmts.append(f'_s{rt} = HLDF32({ea});')
                    st[rt] = V_DIRTY
                elif st[rt] == V_DIRTY:
                    used_f32_regs.add(rt)
                    stmts.append(f'HSTF32({ea}, _s{rt});')
                else:
                    stmts.append(f'turbo_v_st_m(c, mem, 2, {rt}, {ea});')
                return ' '.join(stmts)
            if op in ('f32_ld_x', 'f32_st_x'):
                rt, rn, rm, S = df['rt'], df['rn'], df['rm'], df['S']
                base32 = lo32_var('sp' if rn == 31 else rn)
                rm32 = lo32_var(rm)
                ea = f'({base32} + ({rm32} << 2))' if S else f'({base32} + {rm32})'
                if op == 'f32_ld_x':
                    used_f32_regs.add(rt)
                    stmts.append(f'_s{rt} = HLDF32({ea});')
                    st[rt] = V_DIRTY
                elif st[rt] == V_DIRTY:
                    used_f32_regs.add(rt)
                    stmts.append(f'HSTF32({ea}, _s{rt});')
                else:
                    stmts.append(f'turbo_v_st_m(c, mem, 2, {rt}, {ea});')
                return ' '.join(stmts)
            if op in ('f32_ld_s', 'f32_st_s'):
                rt, rn, kind, imm9_raw = df['rt'], df['rn'], df['kind'], df['imm9']
                imm9 = sext(imm9_raw, 9)
                imm9_u = imm9 & ones(64)
                imm9_32 = imm9 & 0xFFFFFFFF
                post = (kind == 1)
                wb = kind in (1, 3)
                base_r = 'sp' if rn == 31 else rn
                base = gpr_var(base_r)
                base32 = lo32_var(base_r)
                def _st_f32_lane(r_l, ea_l):
                    if st[r_l] == V_DIRTY:
                        used_f32_regs.add(r_l)
                        return f'HSTF32({ea_l}, _s{r_l});'
                    return f'turbo_v_st_m(c, mem, 2, {r_l}, {ea_l});'
                if not wb:
                    ea = f'{base32} + 0x{imm9_32:x}u' if imm9 else base32
                    if op == 'f32_ld_s':
                        used_f32_regs.add(rt)
                        stmts.append(f'_s{rt} = HLDF32({ea});')
                        st[rt] = V_DIRTY
                    else:
                        stmts.append(_st_f32_lane(rt, ea))
                    return ' '.join(stmts)
                if (rn == 31 and sp_narrow) or (rn < 31 and rn in narrow_u32_gprs):
                    ea_e = 'b_' if post else f'b_ + 0x{imm9_32:x}u'
                    nb_e = f'b_ + 0x{imm9_32:x}u' if post else 'ea_'
                    if op == 'f32_ld_s':
                        used_f32_regs.add(rt)
                        st[rt] = V_DIRTY
                        return f'{{ uint32_t b_ = {base}; uint32_t ea_ = {ea_e}; _s{rt} = HLDF32(ea_); {base} = {nb_e}; }}'
                    stmts.append(f'{{ uint32_t b_ = {base}; uint32_t ea_ = {ea_e}; {_st_f32_lane(rt, "ea_")} {base} = {nb_e}; }}')
                    return ' '.join(stmts)
                ea_e = 'b_' if post else f'b_ + {hx(imm9_u)}'
                nb_e = f'b_ + {hx(imm9_u)}' if post else 'ea_'
                if op == 'f32_ld_s':
                    used_f32_regs.add(rt)
                    st[rt] = V_DIRTY
                    return f'{{ uint64_t b_ = {base}; uint64_t ea_ = {ea_e}; _s{rt} = HLDF32(ea_); {base} = {nb_e}; }}'
                stmts.append(f'{{ uint64_t b_ = {base}; uint64_t ea_ = {ea_e}; {_st_f32_lane(rt, "(uint32_t)ea_")} {base} = {nb_e}; }}')
                return ' '.join(stmts)
            if op in ('f32_ldp', 'f32_stp'):
                rt, rt2, rn, mode, imm7_raw = df['rt'], df['rt2'], df['rn'], df['mode'], df['imm7']
                off = sext(imm7_raw, 7) << 2
                off_u = off & ones(64)
                off_32 = off & 0xFFFFFFFF
                post = (mode == 1)
                wb = mode in (1, 3)
                base_r = 'sp' if rn == 31 else rn
                base = gpr_var(base_r)
                base32 = lo32_var(base_r)
                def _st_pair_lanes(ea0, ea1):
                    s0 = (f'HSTF32({ea0}, _s{rt});' if (st[rt] == V_DIRTY and (used_f32_regs.add(rt) or True))
                          else f'turbo_v_st_m(c, mem, 2, {rt}, {ea0});')
                    s1 = (f'HSTF32({ea1}, _s{rt2});' if (st[rt2] == V_DIRTY and (used_f32_regs.add(rt2) or True))
                          else f'turbo_v_st_m(c, mem, 2, {rt2}, {ea1});')
                    return f'{s0} {s1}'
                if not wb:
                    ea_e = f'{base32} + 0x{off_32:x}u' if off else base32
                    if op == 'f32_ldp':
                        used_f32_regs.add(rt)
                        used_f32_regs.add(rt2)
                        st[rt] = V_DIRTY
                        st[rt2] = V_DIRTY
                        return f'{{ uint32_t ea_ = {ea_e}; float f0_ = HLDF32(ea_), f1_ = HLDF32(ea_ + 4u); _s{rt} = f0_; _s{rt2} = f1_; }}'
                    stmts.append(f'{{ uint32_t ea_ = {ea_e}; {_st_pair_lanes("ea_", "ea_ + 4u")} }}')
                    return ' '.join(stmts)
                if (rn == 31 and sp_narrow) or (rn < 31 and rn in narrow_u32_gprs):
                    ea_e = 'b_' if post else f'b_ + 0x{off_32:x}u'
                    nb_e = f'b_ + 0x{off_32:x}u' if post else 'ea_'
                    if op == 'f32_ldp':
                        used_f32_regs.add(rt)
                        used_f32_regs.add(rt2)
                        st[rt] = V_DIRTY
                        st[rt2] = V_DIRTY
                        return f'{{ uint32_t b_ = {base}; uint32_t ea_ = {ea_e}; float f0_ = HLDF32(ea_), f1_ = HLDF32(ea_ + 4u); _s{rt} = f0_; _s{rt2} = f1_; {base} = {nb_e}; }}'
                    stmts.append(f'{{ uint32_t b_ = {base}; uint32_t ea_ = {ea_e}; {_st_pair_lanes("ea_", "ea_ + 4u")} {base} = {nb_e}; }}')
                    return ' '.join(stmts)
                ea_e = 'b_' if post else (f'b_ + {hx(off_u)}' if off else 'b_')
                wb_s = f' {base} = {"ea_ + " + hx(off_u) if post else "ea_"};'
                if op == 'f32_ldp':
                    used_f32_regs.add(rt)
                    used_f32_regs.add(rt2)
                    st[rt] = V_DIRTY
                    st[rt2] = V_DIRTY
                    return f'{{ uint64_t b_ = {base}; uint64_t ea_ = {ea_e}; float f0_ = HLDF32(ea_), f1_ = HLDF32((uint32_t)ea_ + 4u); _s{rt} = f0_; _s{rt2} = f1_;{wb_s} }}'
                stmts.append(f'{{ uint64_t b_ = {base}; uint64_t ea_ = {ea_e}; {_st_pair_lanes("(uint32_t)ea_", "(uint32_t)ea_ + 4u")}{wb_s} }}')
                return ' '.join(stmts)
            if op == 'f32_dp2':
                opc, d, n, m = df['opc'], df['d'], df['n'], df['m']
                ensure_s_read(st, n, stmts)
                ensure_s_read(st, m, stmts)
                used_f32_regs.add(d)
                expr = {
                    0: f'_s{n} * _s{m}',
                    1: f'_s{n} / _s{m}',
                    2: f'_s{n} + _s{m}',
                    3: f'_s{n} - _s{m}',
                    4: f'turbo_f32_max(_s{n}, _s{m})',
                    5: f'turbo_f32_min(_s{n}, _s{m})',
                    6: f'turbo_f32_maxnm(_s{n}, _s{m})',
                    7: f'turbo_f32_minnm(_s{n}, _s{m})',
                    8: f'-(_s{n} * _s{m})',
                }[opc]
                stmts.append(f'_s{d} = {expr};')
                st[d] = V_DIRTY
                return ' '.join(stmts)
            if op == 'f32_fma':
                na, nn, d, n, m, a = df['na'], df['nn'], df['d'], df['n'], df['m'], df['a']
                ensure_s_read(st, n, stmts)
                ensure_s_read(st, m, stmts)
                ensure_s_read(st, a, stmts)
                used_f32_regs.add(d)
                xn = f'-_s{n}' if nn else f'_s{n}'
                xa = f'-_s{a}' if na else f'_s{a}'
                stmts.append(f'_s{d} = __builtin_fmaf({xn}, _s{m}, {xa});')
                st[d] = V_DIRTY
                return ' '.join(stmts)
            if op == 'f32_dp1':
                opc, d, n = df['opc'], df['d'], df['n']
                if opc == 3:
                    ensure_s_read(st, n, stmts)
                    used_f32_regs.add(d)
                    stmts.append(f'_s{d} = turbo_f32_sqrt(_s{n});')
                    st[d] = V_DIRTY
                elif st[n] == V_DIRTY or pc_f in f32_dp1_safe_pcs:
                    ensure_s_read(st, n, stmts)
                    used_f32_regs.add(d)
                    expr = {0: f'_s{n}', 1: f'fabsf(_s{n})', 2: f'-_s{n}'}[opc]
                    stmts.append(f'_s{d} = {expr};')
                    st[d] = V_DIRTY
                else:
                    stmts.append(f'hot_fp_un_s(c, {opc}, {d}, {n});')
                    st[d] = V_CANON
                return ' '.join(stmts)
            if op == 'f32_imm':
                d, val = df['d'], df['val']
                used_f32_regs.add(d)
                stmts.append(f'_s{d} = {f32_hex_lit(val)};')
                st[d] = V_DIRTY
                return ' '.join(stmts)
            if op == 'f32_from_gpr':
                d, n = df['d'], df['n']
                used_f32_regs.add(d)
                if n == 31:
                    stmts.append(f'_s{d} = 0.0f;')
                else:
                    stmts.append(f'_s{d} = turbo_u32_f32({lo32_var(n)});')
                st[d] = V_DIRTY
                return ' '.join(stmts)
            if op == 'f32_to_gpr':
                d, n = df['d'], df['n']
                if d != 31:
                    if st[n] == V_DIRTY:
                        used_f32_regs.add(n)
                        stmts.append(emit_u32_write(pc_f, d, f'turbo_f32_u32(_s{n})'))
                    else:
                        stmts.append(emit_u32_write(pc_f, d, f'v_get32(&c->v[{n}], 0)'))
                return ' '.join(stmts)
            if op == 'f32_fromint':
                sf, uns, d, n = df['sf'], df['uns'], df['d'], df['n']
                used_f32_regs.add(d)
                src = ('0ull' if n == 31 else gpr_var(n)) if sf else lo32_var(n)
                stmts.append(f'_s{d} = turbo_f32_fromint_fast({src}, {64 if sf else 32}, {uns});')
                st[d] = V_DIRTY
                return ' '.join(stmts)
            if op == 'f32_scalar_fromint':
                d, n, uns = df['d'], df['n'], df['uns']
                flush_v_regs(st, (n,), stmts)
                used_f32_regs.add(d)
                stmts.append(f'_s{d} = turbo_f32_fromint_fast(v_get32(&c->v[{n}], 0), 32, {uns});')
                st[d] = V_DIRTY
                return ' '.join(stmts)
            if op == 'f32_scalar_toint':
                d, n, uns = df['d'], df['n'], df['uns']
                ensure_s_read(st, n, stmts)
                stmts.append(f'v_set32(&c->v[{d}], (uint32_t)turbo_f32_toint_fast(_s{n}, 3, 32, {uns}));')
                st[d] = V_CANON
                return ' '.join(stmts)
            if op == 'f32_toint':
                sf, uns, rm, d, n = df['sf'], df['uns'], df['rm'], df['d'], df['n']
                ensure_s_read(st, n, stmts)
                if d != 31:
                    if sf:
                        stmts.append(f'{gpr_var(d)} = turbo_f32_toint_fast(_s{n}, {rm}, 64, {uns});')
                    else:
                        stmts.append(emit_u32_write(pc_f, d, f'turbo_f32_toint_fast(_s{n}, {rm}, 32, {uns})'))
                return ' '.join(stmts)
            if op == 'f32_cmp':
                n, m, zero = df['n'], df['m'], df['zero']
                ensure_s_read(st, n, stmts)
                if not zero:
                    ensure_s_read(st, m, stmts)
                b = '0.0f' if zero else f'_s{m}'
                stmts.append(f'c->nzcv = turbo_f32_cmp(_s{n}, {b});')
                return ' '.join(stmts)
            if op == 'f32_csel':
                d, n, m, cnd = df['d'], df['n'], df['m'], df['cond']
                ce = f'COND_{COND_NAMES[cnd].upper()}(c)' if cnd < 14 else '1'
                if (st[n] == V_DIRTY and st[m] == V_DIRTY) or pc_f in f32_csel_safe_pcs:
                    ensure_s_read(st, n, stmts)
                    ensure_s_read(st, m, stmts)
                    used_f32_regs.add(d)
                    stmts.append(f'_s{d} = ({ce}) ? _s{n} : _s{m};')
                    st[d] = V_DIRTY
                else:
                    flush_v_regs(st, (n, m), stmts)
                    stmts.append(f'hot_fp_csel_s(c, ({ce}), {d}, {n}, {m});')
                    st[d] = V_CANON
                return ' '.join(stmts)
            if op == 'f32_s2d':
                d, n = df['d'], df['n']
                was_dirty = (st[n] == V_DIRTY)
                ensure_s_read(st, n, stmts)
                nan_fb = f'hot_v_setf32(c, {n}, _s{n}); fp_dp1_s(c, 4, {d}, {n});' if was_dirty else f'fp_dp1_s(c, 4, {d}, {n});'
                stmts.append(
                    f'if (__builtin_expect(_s{n} == _s{n}, 1)) hot_v_setf64(c, {d}, (double)_s{n}); '
                    f'else {{ {nan_fb} }}'
                )
                st[d] = V_CANON
                return ' '.join(stmts)
            if op == 'f32_d2s':
                d, n = df['d'], df['n']
                flush_v_regs(st, (n,), stmts)
                used_f32_regs.add(d)
                stmts.append(
                    f'{{ double _d = v_getf64(&c->v[{n}], 0); '
                    f'if (__builtin_expect(_d == _d, 1)) _s{d} = (float)_d; '
                    f'else {{ fp_dp1_d(c, 4, {d}, {n}); _s{d} = v_getf32(&c->v[{d}], 0); }} }}'
                )
                st[d] = V_DIRTY
                return ' '.join(stmts)
            if op == 'f32_scalar_dup':
                d, n, idx_l = df['d'], df['n'], df['idx']
                if idx_l == 0 and st[n] == V_DIRTY:
                    used_f32_regs.add(d)
                    used_f32_regs.add(n)
                    stmts.append(f'_s{d} = _s{n};')
                    st[d] = V_DIRTY
                else:
                    flush_v_regs(st, (n,), stmts)
                    stmts.append(f'turbo_v_copy_scalar_dup(c, 2, {d}, {n}, {idx_l});')
                    st[d] = V_CANON
                return ' '.join(stmts)
            if op == 'f32_scalar_idx':
                opc, d, n, m, idx_l = df['opc'], df['d'], df['n'], df['m'], df['idx']
                if idx_l == 0 and st[m] in (V_CLEAN, V_DIRTY):
                    used_f32_regs.add(m)
                    el_e = f'_s{m}'
                else:
                    flush_v_regs(st, (m,), stmts)
                    el_e = f'v_getf32(&c->v[{m}], {idx_l})'
                ensure_s_read(st, n, stmts)
                if opc != 9:
                    ensure_s_read(st, d, stmts)
                used_f32_regs.add(d)
                if opc == 9:
                    stmts.append(f'_s{d} = _s{n} * {el_e};')
                else:
                    xn = f'-_s{n}' if opc != 1 else f'_s{n}'
                    stmts.append(f'_s{d} = __builtin_fmaf({xn}, {el_e}, _s{d});')
                st[d] = V_DIRTY
                return ' '.join(stmts)
            return None

        def emit_fused_consumer(cons, cond_expr_s, st, dirty_set, from_pc=None, from_bi=None):
            ck = cons['kind']
            if ck == 'bcond':
                ce_b = cond_expr_s
                if ce_b.startswith('(') and ce_b.endswith(')'):
                    dp = 0
                    wrap = True
                    for ci_p, ch_p in enumerate(ce_b):
                        dp += (1 if ch_p == '(' else (-1 if ch_p == ')' else 0))
                        if dp == 0 and ci_p < len(ce_b) - 1:
                            wrap = False
                            break
                    if wrap:
                        ce_b = ce_b[1:-1]
                return f'if ({ce_b}) {{ {emit_jump_stmt(st, dirty_set, cons["target"], from_pc=from_pc, from_bi=from_bi)} }}'
            if ck == 'csel':
                sf, op, o2, rd, rn, rm = cons['sf'], cons['op'], cons['o2'], cons['rd'], cons['rn'], cons['rm']
                if rd == 31:
                    return f'(void)({cond_expr_s});'
                a = ('0ull' if rn == 31 else gpr_var(rn)) if sf else ('0u' if rn == 31 else f'(uint32_t){gpr_var(rn)}')
                b = ('0ull' if rm == 31 else gpr_var(rm)) if sf else ('0u' if rm == 31 else f'(uint32_t){gpr_var(rm)}')
                if (op, o2) == (0, 1):
                    b = f'({b} + {"1ull" if sf else "1u"})'
                elif (op, o2) == (1, 0):
                    b = f'(~{b})'
                elif (op, o2) == (1, 1):
                    b = f'({"0ull" if sf else "0u"} - {b})'
                dst = gpr_var(rd)
                if sf and rd in narrow_u32_gprs:
                    if (op, o2) == (0, 0) and (rn == 31 or rn in narrow_u32_gprs) and (rm == 31 or rm in narrow_u32_gprs):
                        a32 = '0u' if rn == 31 else gpr_var(rn)
                        b32 = '0u' if rm == 31 else gpr_var(rm)
                        return f'{dst} = ({cond_expr_s}) ? {a32} : {b32};'
                    return f'{dst} = (uint32_t)(({cond_expr_s}) ? {a} : {b});'
                cast = '(uint64_t)' if sf else '(uint32_t)'
                return f'{dst} = {cast}(({cond_expr_s}) ? {a} : {b});'
            if ck == 'fcsel':
                t, rd, rn, rm = cons['t'], cons['rd'], cons['rn'], cons['rm']
                if (t == 0 and use_f32_fast and rd in allowed_f32_regs and rn in allowed_f32_regs
                        and rm in allowed_f32_regs and ((st[rn] == V_DIRTY and st[rm] == V_DIRTY) or from_pc in f32_csel_safe_pcs)):
                    stmts = []
                    ensure_s_read(st, rn, stmts)
                    ensure_s_read(st, rm, stmts)
                    used_f32_regs.add(rd)
                    stmts.append(f'_s{rd} = ({cond_expr_s}) ? _s{rn} : _s{rm};')
                    st[rd] = V_DIRTY
                    return ' '.join(stmts)
                stmts = []
                if use_f32_fast:
                    flush_v_regs(st, (rn, rm), stmts)
                    st[rd] = V_CANON
                stmts.append(f'hot_fp_csel_{"d" if t else "s"}(c, ({cond_expr_s}), {rd}, {rn}, {rm});')
                return ' '.join(stmts)
            raise RuntimeError(f'unexpected consumer {ck}')

        # Emit each basic block in order
        for bi in range(nbb):
            pcs = bb_pcs[bi]
            st = list(bb_v_in[bi])
            dirty = set(gpr_dirty_in[bi])
            if bb_starts[bi] in labels:
                body.append(f'L_{bb_starts[bi]:x}:;')
            idx = 0
            while idx < len(pcs):
                pc = pcs[idx]
                if pc != bb_starts[bi] and pc in labels:
                    body.append(f'L_{pc:x}:;')

                # 0. A4-B3 Dead-flag stripping (dead CMP/CMN/TST/FCMP/CCMP/FCCMP)
                if pc in dead_strip_pcs:
                    body.append('    /* dead flag op */')
                    idx += 1
                    continue

                # 0b. A5 Paired-Singles Superblock!
                if pc in ps_sb_by_start:
                    sb = ps_sb_by_start[pc]
                    assert pcs[idx:idx + len(sb['all_pcs'])] == sb['all_pcs']
                    if use_f32_fast:
                        fl_sb = []
                        flush_v_regs(st, sb['fb_v_reads'], fl_sb)
                        if fl_sb:
                            body.append('    ' + ' '.join(fl_sb))
                    body.extend(self._emit_ps_superblock(sb, rw, adrp_fused, rodata_tbl_swizzle))
                    if use_f32_fast:
                        for rv_w in sb['fb_v_writes']:
                            st[rv_w] = V_CANON
                    for pc_s in sb['all_pcs']:
                        dirty |= (insn_gpr_rw[pc_s][1] & promoted_gprs)
                    idx += len(sb['all_pcs'])
                    continue

                # 1. ADRP peephole
                if pc in adrp_fused:
                    fk, d, val = adrp_fused[pc]
                    dst = gpr_var(d)
                    if fk == 'add':
                        lit_v = f'0x{val:x}u' if d in narrow_u32_gprs else hx(val)
                        body.append(f'    {dst} = {lit_v};')
                        if d in promoted_gprs:
                            dirty.add(d)
                    elif fk == 'ld64':
                        if val not in NO_INLINE_LD64_VAS:
                            nh_a = leap1a_need_hi32_after.get(pc)
                            if (val in self.got_ptr_slots or d in narrow_u32_gprs
                                    or (pc, d) in d1_def_ptr or (nh_a is not None and d not in nh_a)):
                                cast = '' if d in narrow_u32_gprs else '(uint64_t)'
                                body.append(f'    {dst} = {cast}HLD32(0x{val:x}u);')
                            else:
                                body.append(f'    {dst} = HLD64(0x{val:x}u);')
                            if d in promoted_gprs:
                                dirty.add(d)
                        else:
                            if d in promoted_gprs:
                                body.append(f'    g_ld64_r(c, {d}, 0x{val:x}u); {dst} = c->x[{d}];')
                                dirty.discard(d)
                            else:
                                body.append(f'    g_ld64_r(c, {d}, 0x{val:x}u);')
                    else:
                        cast = '' if d in narrow_u32_gprs else '(uint64_t)'
                        body.append(f'    {dst} = {cast}HLD32(0x{val:x}u);')
                        if d in promoted_gprs:
                            dirty.add(d)
                    idx += 1
                    continue

                # 2. Fused flag producer (A4-B3: adjacent 1-to-1, multi-consumer 1-to-4, CCMP chain, cross-BB)!
                if pc in fused_prod:
                    fp_d = fused_prod[pc]
                    prod = fp_d['prod']
                    is_adj = fp_d['is_adj']
                    pk = prod['kind']
                    stmts = []
                    if pk == 'fcmp_s':
                        ensure_s_read(st, prod['rn'], stmts)
                        if not prod['zero']:
                            ensure_s_read(st, prod['rm'], stmts)
                        fa = f'_s{prod["rn"]}'
                        fb = '0.0f' if prod['zero'] else f'_s{prod["rm"]}'
                        if is_adj:
                            cons = fp_d['adj_cons']
                            cons_pc = fp_d['adj_cons_pc']
                            ce = self._fused_cond_expr(prod, cons['cond'], fa, fb)
                            stmts.append(emit_fused_consumer(cons, ce, st, dirty, from_pc=cons_pc, from_bi=bi))
                            body.append('    ' + ' '.join(stmts))
                            if cons['kind'] == 'csel' and cons['rd'] in promoted_gprs:
                                dirty.add(cons['rd'])
                            idx += 2
                            continue
                        for c_k, fid in fp_d['evals']:
                            ce = self._fused_cond_expr(prod, c_k, fa, fb)
                            stmts.append(f'_fc{fid} = ({ce});')
                        body.append('    ' + ' '.join(stmts))
                        idx += 1
                        continue
                    # Integer producer (subs / adds / ands)
                    sf, rd = prod['sf'], prod['rd']
                    ut = f'uint{64 if sf else 32}_t'
                    if rd == 31:
                        if is_adj:
                            cons = fp_d['adj_cons']
                            cons_pc = fp_d['adj_cons_pc']
                            ce = emit_cmp_cond_expr(pc, prod, cons['cond'])
                            body.append('    ' + emit_fused_consumer(cons, ce, st, dirty, from_pc=cons_pc, from_bi=bi))
                            if cons['kind'] == 'csel' and cons['rd'] in promoted_gprs:
                                dirty.add(cons['rd'])
                            idx += 2
                            continue
                        for c_k, fid in fp_d['evals']:
                            ce = emit_cmp_cond_expr(pc, prod, c_k)
                            stmts.append(f'_fc{fid} = ({ce});')
                        body.append('    ' + ' '.join(stmts))
                        idx += 1
                        continue
                    # Producer writes rd != 31: capture operands in locals before writing rd!
                    a_e = rw(prod['a'])
                    b_e = rw(prod['b'])
                    if pk == 'ands' and prod.get('inv_b'):
                        b_e = f'({ut})~({b_e})'
                    dst = gpr_var(rd)
                    op_sym = '-' if pk == 'subs' else ('+' if pk == 'adds' else '&')
                    if rd in promoted_gprs:
                        dirty.add(rd)
                    if is_adj:
                        cons = fp_d['adj_cons']
                        cons_pc = fp_d['adj_cons_pc']
                        ce = self._fused_cond_expr(prod, cons['cond'], '_fa', '_fb', '_fr')
                        body.append(
                            f'    {{ {ut} _fa = ({ut})({a_e}), _fb = ({ut})({b_e}), _fr = ({ut})(_fa {op_sym} _fb); '
                            f'{dst} = _fr; {emit_fused_consumer(cons, ce, st, dirty, from_pc=cons_pc, from_bi=bi)} }}'
                        )
                        if cons['kind'] == 'csel' and cons['rd'] in promoted_gprs:
                            dirty.add(cons['rd'])
                        idx += 2
                        continue
                    ev_s = ' '.join(
                        f'_fc{fid} = ({self._fused_cond_expr(prod, c_k, "_fa", "_fb", "_fr")});'
                        for c_k, fid in fp_d['evals']
                    )
                    body.append(
                        f'    {{ {ut} _fa = ({ut})({a_e}), _fb = ({ut})({b_e}), _fr = ({ut})(_fa {op_sym} _fb); '
                        f'{dst} = _fr; {ev_s} }}'
                    )
                    idx += 1
                    continue

                # 2b. Fused CCMP/CCMN link!
                if pc in fused_ccmp:
                    fc_d = fused_ccmp[pc]
                    cc_p = fc_d['ccmp']
                    in_fc = fc_d['in_fc']
                    evals_c = fc_d['evals']
                    stmts = [f'int _fcp = _fc{in_fc};']
                    for c_k, out_fid in evals_c:
                        cur_e = emit_cmp_cond_expr(pc, cc_p, c_k)
                        fb_val = self._eval_nzcv_cond(c_k, cc_p['nzcv'])
                        if fb_val:
                            stmts.append(f'_fc{out_fid} = (!_fcp) || ({cur_e});')
                        else:
                            stmts.append(f'_fc{out_fid} = _fcp && ({cur_e});')
                    body.append('    { ' + ' '.join(stmts) + ' }')
                    idx += 1
                    continue

                # 3. Deferred fused flag consumer!
                if pc in fused_cons:
                    fc_c = fused_cons[pc]
                    cons = fc_c['cons']
                    fc_id = fc_c['fc_id']
                    assert fc_id >= 0
                    body.append('    ' + emit_fused_consumer(cons, f'_fc{fc_id}', st, dirty, from_pc=pc, from_bi=bi))
                    if cons['kind'] == 'csel' and cons['rd'] in promoted_gprs:
                        dirty.add(cons['rd'])
                    idx += 1
                    continue

                ins = self.lift(pc, turbo_mem=True)
                k = ins.kind

                # 4. Control flow & calls
                if k == 'b':
                    if ins.target == pc:
                        es = edge_sync_code(st, dirty, 0, is_ext=True)
                        body.append(f'    {es + " " if es else ""}rt_udf(c, {hx(pc)}); /* literal b . */')
                    else:
                        body.append('    ' + emit_jump_stmt(st, dirty, ins.target, from_pc=pc, from_bi=bi))
                    idx += 1
                    continue
                if k == 'bcond':
                    # A3: 32-bit CBZ64 / CBNZ64 when proven <= V_U32!
                    m_cbz = _RE_CBZ64.match(ins.cond.strip())
                    vb_b = leap1a_val_before.get(pc)
                    if m_cbz and vb_b is not None and vb_b[int(m_cbz.group(1))] <= V_U32:
                        c_e = f'{lo32_var(int(m_cbz.group(1)))} {m_cbz.group(2)} 0u'
                    else:
                        c_e = rw(ins.cond)
                    body.append(f'    if ({c_e}) {{ {emit_jump_stmt(st, dirty, ins.target, from_pc=pc, from_bi=bi)} }}')
                    idx += 1
                    continue
                if k == 'ret':
                    es = edge_sync_code(st, dirty, 0, is_ret=True)
                    body.append('    ' + (es + ' ' if es else '') + 'return;')
                    idx += 1
                    continue
                if k == 'bl':
                    t = resolve_t(ins.target)
                    plt_c = classify_plt(t)
                    if plt_c and plt_c[0] == 'tls_get':
                        self.stats['cold_tls_get'] += 1
                        x0_v = gpr_var(0)
                        body.append(
                            f'    {{ uint32_t _tp = HLD32((uint32_t)c->tpidrro + 0x1f8u); '
                            f'{x0_v} = HLD64(_tp + 0x80u + ((uint32_t){x0_v} << 3)); }}'
                        )
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'hk_tls_get':
                        self.stats['cold_hk_tls_get'] += 1
                        x0_v = gpr_var(0)
                        body.append(
                            f'    {{ uint32_t _tp = HLD32((uint32_t)c->tpidrro + 0x1f8u); '
                            f'uint32_t _ha = HLD32(_tp + 0x80u + (HLD32(0x4aa4094u) << 3)); '
                            f'{x0_v} = HLD64(_ha + (((uint32_t){x0_v} & 0xffffu) << 3)); }}'
                        )
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'tls_set':
                        self.stats['cold_tls_set'] += 1
                        x0_v, x1_v = gpr_var(0), gpr_var(1)
                        body.append(
                            f'    {{ uint32_t _tp = HLD32((uint32_t)c->tpidrro + 0x1f8u); '
                            f'HST64(_tp + 0x80u + ((uint32_t){x0_v} << 3), {x1_v}); }}'
                        )
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'sys_tick':
                        x0_v = gpr_var(0)
                        body.append(f'    {x0_v} = rt_ticks();')
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'core_num':
                        x0_v = gpr_var(0)
                        cast = '' if 0 in narrow_u32_gprs else '(uint64_t)'
                        body.append(f'    {x0_v} = {cast}rt_current_core(c);')
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'noop_ret':
                        self.stats['cold_noop_ret'] += 1
                        body.append(f'    /* inline noop {plt_c[1]} */')
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'add_x0_24':
                        self.stats['cold_add_x0_24'] += 1
                        x0_v = gpr_var(0)
                        body.append(f'    {x0_v} = {x0_v} + 0x24u;' if 0 in narrow_u32_gprs else f'    {x0_v} = (uint64_t)({x0_v} + 0x24ull);')
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'u8_lt8':
                        self.stats['cold_u8_lt8'] += 1
                        x0_v = gpr_var(0)
                        cast = '' if 0 in narrow_u32_gprs else '(uint64_t)'
                        body.append(f'    {x0_v} = {cast}(HLD8((uint32_t){x0_v}) < 8u);')
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'u16_ne_glob_42d2598':
                        self.stats['cold_u16_ne_glob_42d2598'] += 1
                        x0_v = gpr_var(0)
                        cast = '' if 0 in narrow_u32_gprs else '(uint64_t)'
                        body.append(f'    {x0_v} = {cast}(HLD16({lo32_var(0)}) != HLD16(HLD32(0x42d2598u)));')
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'u32_eq5':
                        self.stats['cold_u32_eq5'] += 1
                        x0_v = gpr_var(0)
                        cast = '' if 0 in narrow_u32_gprs else '(uint64_t)'
                        body.append(f'    {x0_v} = {cast}(HLD32((uint32_t){x0_v}) == 5u);')
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'safe_str_term':
                        self.stats['cold_safe_str_term'] += 1
                        x0_v = gpr_var(0)
                        body.append(f'    {{ uint32_t _s = (uint32_t){x0_v}; HST8(HLD32(_s + 8u) + HLD32(_s + 0x10u) - 1u, 0u); }}')
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'cxa_guard_acquire':
                        _, _, got = plt_c
                        x0_v = gpr_var(0)
                        slow_stmts = []
                        if use_f32_fast:
                            flush_v_regs(st, range(32), slow_stmts, mark_clean=False)
                        fg = flush_gprs_code(dirty, skip=(30,))
                        if fg:
                            slow_stmts.append(fg)
                        if got is not None:
                            if rtcache_got_targets is not None and (pc + 4) < 0x100000000:
                                rtcache_got_targets.add(got)
                                self.stats['hot0_tc_got_calls'] += 1
                                slow_stmts.append(f'c->x[30] = 0x{pc + 4:x}u; _tc_got_{got:08x}(c);')
                            else:
                                slow_stmts.append(f'rt_call(c, HLD32(0x{got:x}u), 0x{pc + 4:x}u);')
                        elif rtcache_targets is not None and _is_rtcache_target(t):
                            rtcache_targets.add(t)
                            self.stats['hot0_tc_calls'] += 1
                            slow_stmts.append(f'c->x[30] = 0x{pc + 4:x}u; _tc_{t:08x}(c);')
                        else:
                            slow_stmts.append(f'rt_call(c, 0x{t:x}u, 0x{pc + 4:x}u);')
                        la = call_live_after.get(pc, promoted_gprs)
                        to_reload = (la & CALLER_SAVED_GPRS) | ({0} if 0 in promoted_gprs else set())
                        rl = reload_gprs_code(to_reload)
                        if rl:
                            slow_stmts.append(rl)
                        if use_f32_fast:
                            for r_v in range(32):
                                if st[r_v] != V_CANON:
                                    used_f32_regs.add(r_v)
                                    slow_stmts.append(f'_s{r_v} = v_getf32(&c->v[{r_v}], 0);')
                        zero_lit = '0u' if 0 in narrow_u32_gprs else '0ull'
                        body.append(
                            f'    if (__builtin_expect(HLD8((uint32_t){x0_v}) != 0u, 1)) {{ turbo_isync(); {x0_v} = {zero_lit}; }} '
                            f'else {{ {" ".join(slow_stmts)} }}'
                        )
                        if 0 in promoted_gprs:
                            dirty.add(0)
                        idx += 1
                        continue
                    if plt_c and plt_c[0] == 'setjmp':
                        stmts = []
                        if use_f32_fast:
                            flush_v_regs(st, range(32), stmts)
                            st = [V_CANON] * 32
                        fg = flush_gprs_code(dirty, skip=(30,))
                        if fg:
                            stmts.append(fg)
                        dirty.clear()
                        stmts.append(setjmp_call(pc))
                        rl = reload_gprs_code(call_live_after.get(pc, promoted_gprs))
                        if rl:
                            stmts.append(rl)
                        body.append('    ' + ' '.join(stmts))
                        idx += 1
                        continue
                    if plt_c and plt_c[0] in ('math_f1', 'math_f2', 'math_d1', 'math_d2'):
                        pk, sym, _ = plt_c
                        stmts = []
                        if 30 in promoted_gprs:
                            stmts.append(f'{gpr_var(30)} = {hx(pc + 4)};')
                            dirty.add(30)
                        else:
                            stmts.append(f'c->x[30] = {hx(pc + 4)};')
                        if pk == 'math_f1':
                            if use_f32_fast and 0 in allowed_f32_regs:
                                ensure_s_read(st, 0, stmts)
                                stmts.append(f'_s0 = {sym}(_s0);')
                                st[0] = V_DIRTY
                            else:
                                if use_f32_fast:
                                    flush_v_regs(st, (0,), stmts)
                                    st[0] = V_CANON
                                stmts.append(f'hot_v_setf32(c, 0, {sym}(v_getf32(&c->v[0], 0)));')
                        elif pk == 'math_f2':
                            if use_f32_fast and 0 in allowed_f32_regs and 1 in allowed_f32_regs:
                                ensure_s_read(st, 0, stmts)
                                ensure_s_read(st, 1, stmts)
                                stmts.append(f'_s0 = {sym}(_s0, _s1);')
                                st[0] = V_DIRTY
                            else:
                                if use_f32_fast:
                                    flush_v_regs(st, (0, 1), stmts)
                                    st[0] = V_CANON
                                stmts.append(f'hot_v_setf32(c, 0, {sym}(v_getf32(&c->v[0], 0), v_getf32(&c->v[1], 0)));')
                        elif pk == 'math_d1':
                            if use_f32_fast:
                                flush_v_regs(st, (0,), stmts)
                                st[0] = V_CANON
                            stmts.append(f'hot_v_setf64(c, 0, {sym}(v_getf64(&c->v[0], 0)));')
                        else:  # math_d2
                            if use_f32_fast:
                                flush_v_regs(st, (0, 1), stmts)
                                st[0] = V_CANON
                            stmts.append(f'hot_v_setf64(c, 0, {sym}(v_getf64(&c->v[0], 0), v_getf64(&c->v[1], 0)));')
                        body.append('    ' + ' '.join(stmts))
                        idx += 1
                        continue
                    leaf = None if plt_c else classify_leaf(t)
                    if leaf is not None:
                        lpcs = leaf['pcs']
                        llabs = leaf['labels']
                        lst = [f'/* inline f_{t:x} */']
                        can_fuse_leaf = (pc in nzcv_dead_after_pc)
                        li = 0
                        while li < len(lpcs):
                            lpc = lpcs[li]
                            if lpc != t and lpc in llabs:
                                lst.append(f'L_inl_{pc:x}_{lpc:x}:;')
                            lins = self.lift(lpc, turbo_mem=True)
                            # Fuse adjacent flag producer + bcond inside inlined tiny leaf when NZCV is dead after BL!
                            if (can_fuse_leaf and li + 1 < len(lpcs) and lpcs[li + 1] not in llabs
                                    and lins.kind == 'op'):
                                lprod = self._decode_flag_producer(self.word(lpc))
                                lcons = self._decode_flag_consumer(self.word(lpcs[li + 1]), lpcs[li + 1])
                                if (lprod is not None and lprod['kind'] != 'fcmp_s' and lprod['rd'] == 31
                                        and lcons is not None and lcons['kind'] == 'bcond'):
                                    # Verify no later insn in leaf reads NZCV
                                    later_reads_f = any(
                                        self._nzcv_rw(self.word(lpcs[k2]), self.lift(lpcs[k2], turbo_mem=True).kind)[0]
                                        for k2 in range(li + 2, len(lpcs))
                                    )
                                    if not later_reads_f:
                                        lut = f'uint{64 if lprod["sf"] else 32}_t'
                                        la_e = rw(lprod['a'])
                                        lb_e = rw(lprod['b'])
                                        if lprod['kind'] == 'ands' and lprod.get('inv_b'):
                                            lb_e = f'({lut})~({lb_e})'
                                        lce = self._fused_cond_expr(lprod, lcons['cond'], f'({lut})({la_e})', f'({lut})({lb_e})')
                                        if lce is not None:
                                            lst.append(f'if ({lce}) goto L_inl_{pc:x}_{lcons["target"]:x};')
                                            li += 2
                                            continue
                            if lins.kind == 'ret':
                                if li + 1 < len(lpcs):
                                    lst.append(f'goto L_inl_{pc:x}_ret;')
                            elif lins.kind == 'b':
                                lst.append(f'goto L_inl_{pc:x}_{lins.target:x};')
                            elif lins.kind == 'bcond':
                                lst.append(f'if ({rw(lins.cond)}) goto L_inl_{pc:x}_{lins.target:x};')
                            else:
                                lbf = self._decode_fast_bitfield(self.word(lpc))
                                if lbf is not None:
                                    lst.append(lbf['emit'](gpr_var, narrow_u32_gprs))
                                else:
                                    lst.append(rw(lins.code))
                            li += 1
                        if leaf['early_ret']:
                            lst.append(f'L_inl_{pc:x}_ret:;')
                        body.append('    { ' + ' '.join(lst) + ' }')
                        dirty |= (leaf['w'] & promoted_gprs)
                        idx += 1
                        continue
                    # A4-B5: Pure libc HLE calls — skip callee-saved flush, skip x30 write, preserve V-regs & x1..x18!
                    if plt_c and plt_c[0] == 'libc':
                        stmts = []
                        lm = _libc_in_mask(plt_c[1])
                        fg = flush_gprs_code(dirty & lm)
                        if fg:
                            stmts.append(fg)
                        dirty -= (lm | {0})
                        stmts.append(f'hle_{plt_c[1]}(c);')
                        la = call_live_after.get(pc, promoted_gprs)
                        to_reload = la & {0}
                        rl = reload_gprs_code(to_reload)
                        if rl:
                            stmts.append(rl)
                        dirty -= to_reload
                        body.append('    ' + ' '.join(stmts))
                        idx += 1
                        continue
                    # General call (direct, sead_cs, 1-hop PLT GOT _tc_got_, or rt_call)
                    stmts = []
                    is_scratch_callee = (t in self.scratch_in_targets)
                    if use_f32_fast:
                        flush_v_regs(st, range(32) if is_scratch_callee else range(16), stmts)
                        for r_v in range(32):
                            if not is_scratch_callee and 8 <= r_v <= 15:
                                if st[r_v] == V_DIRTY:
                                    st[r_v] = V_CLEAN
                            else:
                                st[r_v] = V_CANON
                    to_flush = dirty if is_scratch_callee else (dirty & _call_input_mask(t, plt_c))
                    fg = flush_gprs_code(to_flush, skip=(30,))
                    if fg:
                        stmts.append(fg)
                    if is_scratch_callee:
                        dirty.clear()
                    else:
                        dirty -= (CALL_INPUT_GPRS | CALLER_SAVED_GPRS)
                    if plt_c and plt_c[0] == 'sead_cs':
                        self.stats[f'cold_sead_cs_{plt_c[1]}'] += 1
                        stmts.append(f'c->x[30] = {hx(pc + 4)}; rt_sead_cs_{plt_c[1]}(c);')
                    elif plt_c and plt_c[0] == 'got':
                        if rtcache_got_targets is not None and (pc + 4) < 0x100000000:
                            rtcache_got_targets.add(plt_c[2])
                            self.stats['hot0_tc_got_calls'] += 1
                            stmts.append(f'c->x[30] = 0x{pc + 4:x}u; _tc_got_{plt_c[2]:08x}(c);')
                        else:
                            stmts.append(f'rt_call(c, HLD32(0x{plt_c[2]:x}u), 0x{pc + 4:x}u);')
                    elif direct_ok(t):
                        refs.add(t)
                        stmts.append(f'c->x[30] = {hx(pc + 4)}; {fname(t)}(c);')
                    elif rtcache_targets is not None and _is_rtcache_target(t) and (pc + 4) < 0x100000000:
                        rtcache_targets.add(t)
                        self.stats['hot0_tc_calls'] += 1
                        stmts.append(f'c->x[30] = 0x{pc + 4:x}u; _tc_{t:08x}(c);')
                    elif t < 0x100000000 and (pc + 4) < 0x100000000:
                        stmts.append(f'rt_call(c, 0x{t:x}u, 0x{pc + 4:x}u);')
                    else:
                        stmts.append(f'c->x[30] = {hx(pc + 4)}; c->pc = {hx(t)}; rt_dispatch(c);')
                    la = call_live_after.get(pc, promoted_gprs)
                    to_reload = la if is_scratch_callee else (la & CALLER_SAVED_GPRS)
                    rl = reload_gprs_code(to_reload)
                    if rl:
                        stmts.append(rl)
                    dirty -= to_reload
                    body.append('    ' + ' '.join(stmts))
                    idx += 1
                    continue
                if k == 'blr':
                    rn = bits(self.word(pc), 5, 5)
                    stmts = []
                    if use_f32_fast:
                        flush_v_regs(st, range(16), stmts)
                        for r_v in range(32):
                            if 8 <= r_v <= 15:
                                if st[r_v] == V_DIRTY:
                                    st[r_v] = V_CLEAN
                            else:
                                st[r_v] = V_CANON
                    if hot0_blr_mode in ('ic', 'local') and (pc + 4) < 0x100000000:
                        to_flush = dirty & CALL_INPUT_GPRS
                        fg = flush_gprs_code(to_flush, skip=(30,))
                    else:
                        to_flush = dirty & (CALL_INPUT_GPRS | ({rn} if rn < 31 else set()))
                        fg = flush_gprs_code(to_flush, skip=() if rn == 30 else (30,))
                    if fg:
                        stmts.append(fg)
                    dirty -= (CALL_INPUT_GPRS | CALLER_SAVED_GPRS)
                    if hot0_blr_mode == 'ic' and (pc + 4) < 0x100000000:
                        expr = '0u' if rn == 31 else gpr_var(rn)
                        ic_id = f'_ic_{pc:x}'
                        self.stats['hot0_blr_ic'] += 1
                        stmts.append(
                            f'{{ static HotIC {ic_id}; uint32_t _t = (uint32_t)({expr}); c->x[30] = 0x{pc + 4:x}u; '
                            f'if (__builtin_expect({ic_id}.pc == _t, 1)) {ic_id}.fn(c); '
                            f'else hot0_blr_ic(c, _t, &{ic_id}); }}'
                        )
                    elif hot0_blr_mode == 'local' and (pc + 4) < 0x100000000:
                        expr = '0u' if rn == 31 else gpr_var(rn)
                        self.stats['hot0_blr_local'] += 1
                        stmts.append(f'{{ uint32_t _t = (uint32_t)({expr}); c->x[30] = 0x{pc + 4:x}u; hot0_blr(c, _t); }}')
                    elif (pc + 4) < 0x100000000:
                        stmts.append(f'rt_blr(c, {rn}, 0x{pc + 4:x}u);')
                    else:
                        tgt = rw(ins.target)
                        stmts.append(f'c->pc = {tgt}; c->x[30] = {hx(pc + 4)}; rt_dispatch(c);')
                    la = call_live_after.get(pc, promoted_gprs)
                    to_reload = la & CALLER_SAVED_GPRS
                    rl = reload_gprs_code(to_reload)
                    if rl:
                        stmts.append(rl)
                    dirty -= to_reload
                    body.append('    ' + ' '.join(stmts))
                    idx += 1
                    continue
                if k == 'br':
                    jt = tables.get(pc)
                    tgt = rw(ins.target)
                    if jt == 'all':
                        es = edge_sync_code(st, dirty, 0, is_ext=True)
                        body.append(f'    {es + " " if es else ""}c->pc = {tgt}; {disp_jump}')
                        idx += 1
                        continue
                    if jt:
                        if split_large_jt and len(jt) > 200:
                            es = edge_sync_code(st, dirty, 0, is_ext=True)
                            body.append(f'    {es + " " if es else ""}c->pc = {tgt}; TAIL_CALL({disp_fn}(c));')
                        else:
                            cases = ' '.join(f'case 0x{t:x}u: {emit_jump_stmt(st, dirty, t, from_pc=pc, from_bi=bi)}' for t in jt)
                            es_fb = edge_sync_code(st, dirty, 0, is_ext=True)
                            fallback = disp_jump if all_labels else 'TAIL_CALL(rt_dispatch(c));'
                            body.append(f'    {{ uint64_t jt_ = {tgt}; '
                                        f'if (!(jt_ >> 32)) switch ((uint32_t)jt_) {{ {cases} default: break; }} '
                                        f'{es_fb + " " if es_fb else ""}c->pc = jt_; {fallback} }}')
                        idx += 1
                        continue
                    rn = bits(self.word(pc), 5, 5)
                    es = edge_sync_code(st, dirty, 0, is_ext=True)
                    if hot0_blr_mode == 'ic' and rn < 31:
                        expr = gpr_var(rn)
                        ic_id = f'_ic_{pc:x}'
                        self.stats['hot0_br_ic'] += 1
                        body.append(
                            f'    {es + " " if es else ""}{{ static HotIC {ic_id}; uint32_t _t = (uint32_t)({expr}); '
                            f'if (__builtin_expect({ic_id}.pc == _t, 1)) TAIL_CALL({ic_id}.fn(c)); '
                            f'TAIL_CALL(hot0_blr_ic(c, _t, &{ic_id})); }}'
                        )
                    elif hot0_blr_mode == 'local' and rn < 31:
                        expr = gpr_var(rn)
                        self.stats['hot0_br_local'] += 1
                        body.append(f'    {es + " " if es else ""}TAIL_CALL(hot0_blr(c, (uint32_t)({expr})));')
                    else:
                        body.append(f'    {es + " " if es else ""}TAIL_CALL(rt_br(c, {rn}));')
                    idx += 1
                    continue
                if k == 'trap':
                    es = edge_sync_code(st, dirty, 0, is_ext=True)
                    body.append(f'    {es + " " if es else ""}{ins.code}')
                    idx += 1
                    continue

                # Track GPR writes for dirty set
                _, w_ins, _, _ = insn_gpr_rw[pc]
                dirty |= (w_ins & promoted_gprs)
                ep_cur = epilogue_restore_regs.get(pc)
                if ep_cur:
                    dirty -= ep_cur

                # 5. Solo .rodata-folded TBL (outside PS superblocks -> zero-swap 4-word integer swizzle!)
                if pc in rodata_tbl_swizzle:
                    t_info = rodata_tbl_swizzle[pc]
                    stmts = []
                    if use_f32_fast:
                        t_reads = {sp[1] for sp in t_info[5] if sp[0] == 'lane'}
                        flush_v_regs(st, t_reads, stmts)
                        st[t_info[0]] = V_CANON
                    stmts.append(self._emit_folded_tbl_c(t_info))
                    body.append('    ' + ' '.join(stmts))
                    idx += 1
                    continue

                # 5b. Scalar f32 / canonical V-reg handling (when use_f32_fast)
                if use_f32_fast:
                    df = decoded_f32.get(pc)
                    if df is not None:
                        op = df['op']
                        if op == 'v_mov128':
                            d, n = df['d'], df['n']
                            if st[n] == V_DIRTY:
                                used_f32_regs.add(d)
                                used_f32_regs.add(n)
                                body.append(f'    _s{d} = _s{n};')
                                st[d] = V_DIRTY
                            else:
                                body.append(f'    hot_v_mov128(c, {d}, {n});')
                                st[d] = V_CANON
                            idx += 1
                            continue
                        if op == 'canon_v_r':
                            stmts = []
                            flush_v_regs(st, df['v_read'], stmts)
                            stmts.append(rw_fp(ins.code))
                            body.append('    ' + ' '.join(stmts))
                            idx += 1
                            continue
                        if op == 'canon_v_w':
                            body.append('    ' + rw_fp(ins.code))
                            for r in df['v_write']:
                                st[r] = V_CANON
                            idx += 1
                            continue
                        if op == 'canon_v_rw':
                            stmts = []
                            flush_v_regs(st, df['v_read'], stmts)
                            stmts.append(rw_fp(ins.code))
                            for r in df['v_write']:
                                st[r] = V_CANON
                            body.append('    ' + ' '.join(stmts))
                            idx += 1
                            continue
                        # Pure scalar f32 op!
                        body.append('    ' + emit_scalar_f32_op(df, st, pc))
                        idx += 1
                        continue
                    if self._touches_v_regs(self.word(pc), ins.code):
                        stmts = []
                        flush_v_regs(st, range(32), stmts)
                        st = [V_CANON] * 32
                        stmts.append(rw_fp(ins.code))
                        body.append('    ' + ' '.join(stmts))
                        idx += 1
                        continue

                # 6. Normal integer / memory / system op
                # 6a. Contiguous 64-bit GPR STP/LDP stepping chains (eliminates GCC -O2 address-CSE callee-save blowup!)
                sl0 = self._decode_stp_ldp64(self.word(pc))
                if sl0 is not None:
                    rn0 = sl0['rn']
                    base_r = 'sp' if rn0 == 31 else rn0
                    base_v = gpr_var(base_r)
                    if sl0['L'] == 0:  # STP64 chain
                        # Allow mode==3 (pre-index) on first only if rn0 is not stored; mode==2 on single/chain
                        if (sl0['mode'] == 2 or (sl0['mode'] == 3 and (rn0 == 31 or rn0 not in (sl0['rt'], sl0['rt2'])))):
                            chain = [(sl0, pc)]
                            eff_off0 = 0 if sl0['mode'] == 3 else sl0['off']
                            cur_off = eff_off0
                            j = idx + 1
                            while j < len(pcs):
                                pc_j = pcs[j]
                                if pc_j in labels or pc_j in adrp_fused or pc_j in fused_prod or pc_j in fused_cons:
                                    break
                                slj = self._decode_stp_ldp64(self.word(pc_j))
                                if slj is None or slj['L'] != 0 or slj['mode'] != 2 or slj['rn'] != rn0 or slj['off'] != cur_off + 16:
                                    break
                                chain.append((slj, pc_j))
                                cur_off = slj['off']
                                j += 1
                            stmts = []
                            if sl0['mode'] == 3:
                                off_u = sl0['off'] & ones(64)
                                off32 = sl0['off'] & 0xFFFFFFFF
                                if (rn0 == 31 and sp_narrow) or (rn0 < 31 and rn0 in narrow_u32_gprs):
                                    stmts.append(f'{base_v} = {base_v} + 0x{off32:x}u;')
                                else:
                                    stmts.append(f'{base_v} = (uint64_t)({base_v} + {hx(off_u)});')
                            off0_32 = eff_off0 & 0xFFFFFFFF
                            base32 = lo32_var(base_r)
                            ea0 = f'{base32} + 0x{off0_32:x}u' if off0_32 else base32
                            # Fast path: single non-WB STP of zero/u32 values -> HST64_ZERO / HST64_LO32!
                            vb_sl = leap1a_val_before.get(pc)
                            pr_sl = prologue_save_regs.get(pc, ())
                            if (len(chain) == 1 and sl0['mode'] == 2 and vb_sl is not None
                                    and all(r == 31 or (r not in pr_sl and vb_sl[r] <= V_U32) for r in (sl0['rt'], sl0['rt2']))):
                                def _hst64_u32(ea_s, r_s):
                                    if r_s == 31 or vb_sl[r_s] == V_ZERO:
                                        return f'HST64_ZERO({ea_s});'
                                    return f'HST64_LO32({ea_s}, {lo32_var(r_s)});'
                                body.append(f'    {{ uint32_t ea_ = {ea0}; {_hst64_u32("ea_", sl0["rt"])} {_hst64_u32("ea_ + 8u", sl0["rt2"])} }}')
                                idx += 1
                                continue
                            stmts.append(f'uint8_t *p_ = mem + ({ea0});')
                            vals = []
                            for slk, pc_slk in chain:
                                pr_s = prologue_save_regs.get(pc_slk, ())
                                for rt_s in (slk['rt'], slk['rt2']):
                                    if rt_s == 31:
                                        vals.append('0ull')
                                    elif rt_s in pr_s:
                                        vals.append(f'c->x[{rt_s}]')
                                    elif rt_s in narrow_u32_gprs:
                                        vals.append(f'(uint64_t){gpr_var(rt_s)}')
                                    else:
                                        vals.append(gpr_var(rt_s))
                            for vi, v_e in enumerate(vals):
                                if vi + 1 < len(vals):
                                    stmts.append(f'p_ = hot_st64_step(p_, {v_e});')
                                else:
                                    stmts.append(f'le_st64(p_, {v_e});')
                            body.append('    { ' + ' '.join(stmts) + ' }')
                            for _, pc_c in chain:
                                dirty |= (insn_gpr_rw[pc_c][1] & promoted_gprs)
                            idx += len(chain)
                            continue
                    else:  # LDP64 chain
                        if sl0['mode'] in (1, 2):
                            chain = [(sl0, pc)]
                            if sl0['mode'] == 2:
                                j = idx + 1
                                direction = 0  # +16 ascending, -16 descending
                                cur_off = sl0['off']
                                seen_dst = {r for r in (sl0['rt'], sl0['rt2']) if r != 31}
                                bad_rn = (rn0 != 31 and rn0 in seen_dst)
                                while not bad_rn and j < len(pcs):
                                    pc_j = pcs[j]
                                    if pc_j in labels or pc_j in adrp_fused or pc_j in fused_prod or pc_j in fused_cons:
                                        break
                                    slj = self._decode_stp_ldp64(self.word(pc_j))
                                    if slj is None or slj['L'] != 1 or slj['rn'] != rn0 or slj['mode'] not in (1, 2):
                                        break
                                    j_off = 0 if slj['mode'] == 1 else slj['off']
                                    diff = j_off - cur_off
                                    if direction == 0:
                                        if diff not in (16, -16):
                                            break
                                        direction = diff
                                    elif diff != direction:
                                        break
                                    jdst = [r for r in (slj['rt'], slj['rt2']) if r != 31]
                                    if rn0 != 31 and rn0 in jdst:
                                        break
                                    if direction == -16 and (len(jdst) != len(set(jdst)) or any(r in seen_dst for r in jdst)):
                                        break
                                    seen_dst.update(jdst)
                                    chain.append((slj, pc_j))
                                    cur_off = j_off
                                    j += 1
                                    if slj['mode'] == 1:
                                        break
                            # Order pairs ascending in memory address
                            ordered = list(reversed(chain)) if (len(chain) > 1 and (0 if chain[-1][0]['mode'] == 1 else chain[-1][0]['off']) < chain[0][0]['off']) else chain
                            min_off = 0 if ordered[0][0]['mode'] == 1 else ordered[0][0]['off']
                            min_off32 = min_off & 0xFFFFFFFF
                            ea0 = f'(uint32_t){base_v} + 0x{min_off32:x}u' if min_off32 else f'(uint32_t){base_v}'
                            stmts = [f'const uint8_t *p_ = mem + ({ea0});']
                            nv = len(ordered) * 2
                            stmts.append('uint64_t ' + ', '.join(f'v{vi}_' for vi in range(nv)) + ';')
                            for vi in range(nv):
                                if vi + 1 < nv:
                                    stmts.append(f'p_ = hot_ld64_step(p_, &v{vi}_);')
                                else:
                                    stmts.append(f'v{vi}_ = le_ld64(p_);')
                            if chain[-1][0]['mode'] == 1:
                                off_u = chain[-1][0]['off'] & ones(64)
                                off32 = chain[-1][0]['off'] & 0xFFFFFFFF
                                if (rn0 == 31 and sp_narrow) or (rn0 < 31 and rn0 in narrow_u32_gprs):
                                    stmts.append(f'{base_v} = {base_v} + 0x{off32:x}u;')
                                else:
                                    stmts.append(f'{base_v} = (uint64_t)({base_v} + {hx(off_u)});')
                            for pi, (slk, pc_slk) in enumerate(ordered):
                                ep_s = epilogue_restore_regs.get(pc_slk, ())
                                for off_v, rt_l in ((0, slk['rt']), (1, slk['rt2'])):
                                    if rt_l == 31:
                                        continue
                                    if rt_l in ep_s:
                                        stmts.append(f'c->x[{rt_l}] = v{pi * 2 + off_v}_;')
                                    elif rt_l in narrow_u32_gprs:
                                        stmts.append(f'{gpr_var(rt_l)} = (uint32_t)v{pi * 2 + off_v}_;')
                                    else:
                                        stmts.append(f'{gpr_var(rt_l)} = v{pi * 2 + off_v}_;')
                            body.append('    { ' + ' '.join(stmts) + ' }')
                            for _, pc_c in chain:
                                dirty |= (insn_gpr_rw[pc_c][1] & promoted_gprs)
                                ep_c = epilogue_restore_regs.get(pc_c)
                                if ep_c:
                                    dirty -= ep_c
                            idx += len(chain)
                            continue

                # 6b. Fast exact UBFM/SBFM bitfield lowering (LSL/LSR/ASR/SXTB/SXTH/SXTW/UBFX/SBFX/UBFIZ/SBFIZ)
                bf_op = self._decode_fast_bitfield(self.word(pc))
                if bf_op is not None:
                    body.append('    ' + self._rewrite_unpromoted_lo32(bf_op['emit'](gpr_var, narrow_u32_gprs)))
                    idx += 1
                    continue

                # 6c. A3 Leap #1A Pass 3 per-statement 32-bit emission & dead-flag arithmetic!
                w_cur = self.word(pc)
                rg_cur = leap1a_ring.get(pc)
                if rg_cur is not None:
                    rd_rg = rg_cur['rd']
                    nh_rg = leap1a_need_hi32_after.get(pc)
                    va_rg = leap1a_val_after.get(pc)
                    if (nh_rg is not None and rd_rg not in nh_rg) or (va_rg is not None and va_rg[rd_rg] <= V_U32):
                        rk = rg_cur['kind']
                        emitted_rg = None
                        if rk == 'ld64':
                            m_ld64 = _RE_LD64_SIMPLE.match(ins.code.strip())
                            if m_ld64:
                                emitted_rg = emit_u32_write(pc, rd_rg, f'HLD32({rw(m_ld64.group(2))})')
                        elif rk == 'addsub_imm':
                            b32 = lo32_var('sp' if rg_cur['rn'] == 31 else rg_cur['rn'])
                            imm32 = rg_cur['imm'] & 0xFFFFFFFF
                            op_s = '-' if rg_cur['is_sub'] else '+'
                            emitted_rg = emit_u32_write(pc, rd_rg, f'{b32} {op_s} 0x{imm32:x}u' if imm32 else b32)
                        elif rk == 'addsub_sh0':
                            a32 = lo32_var(rg_cur['rn'])
                            amt_r = rg_cur['amt']
                            b32 = '0u' if amt_r >= 32 else (f'({lo32_var(rg_cur["rm"])} << {amt_r})' if amt_r else lo32_var(rg_cur['rm']))
                            op_s = '-' if rg_cur['is_sub'] else '+'
                            emitted_rg = emit_u32_write(pc, rd_rg, f'{a32} {op_s} {b32}')
                        elif rk == 'addsub_ext':
                            a32 = lo32_var('sp' if rg_cur['rn'] == 31 else rg_cur['rn'])
                            rm32 = lo32_var(rg_cur['rm'])
                            opt_r, amt_r = rg_cur['opt'], rg_cur['amt']
                            ext_e = {
                                0: f'(uint32_t)(uint8_t){rm32}', 1: f'(uint32_t)(uint16_t){rm32}',
                                2: rm32, 3: rm32,
                                4: f'(uint32_t)(int32_t)(int8_t){rm32}', 5: f'(uint32_t)(int32_t)(int16_t){rm32}',
                                6: rm32, 7: rm32,
                            }[opt_r]
                            b32 = f'({ext_e} << {amt_r})' if amt_r else ext_e
                            op_s = '-' if rg_cur['is_sub'] else '+'
                            emitted_rg = emit_u32_write(pc, rd_rg, f'{a32} {op_s} {b32}')
                        elif rk == 'madd64':
                            n32, m32 = lo32_var(rg_cur['rn']), lo32_var(rg_cur['rm'])
                            if rg_cur['ra'] == 31 and not rg_cur['is_sub']:
                                expr32 = f'{n32} * {m32}'
                            else:
                                a32 = lo32_var(rg_cur['ra'])
                                op_s = '-' if rg_cur['is_sub'] else '+'
                                expr32 = f'{a32} {op_s} ({n32} * {m32})'
                            emitted_rg = emit_u32_write(pc, rd_rg, expr32)
                        elif rk == 'bit_sh0':
                            amt_r, opc_r, n_inv = rg_cur['amt'], rg_cur['opc'], rg_cur['N']
                            if opc_r == 1 and not n_inv and rg_cur['rn'] == 31 and amt_r == 0:
                                expr32 = lo32_var(rg_cur['rm'])
                            else:
                                a32 = lo32_var(rg_cur['rn'])
                                b32 = '0u' if amt_r >= 32 else (f'({lo32_var(rg_cur["rm"])} << {amt_r})' if amt_r else lo32_var(rg_cur['rm']))
                                if n_inv:
                                    b32 = f'(~{b32})'
                                op_s = ('&', '|', '^')[opc_r]
                                expr32 = f'{a32} {op_s} {b32}'
                            emitted_rg = emit_u32_write(pc, rd_rg, expr32)
                        elif rk == 'bit_imm':
                            opc_r, imm32 = rg_cur['opc'], rg_cur['imm32']
                            if opc_r == 1 and rg_cur['rn'] == 31:
                                expr32 = f'0x{imm32:x}u'
                            else:
                                op_s = ('&', '|', '^')[opc_r]
                                expr32 = f'{lo32_var(rg_cur["rn"])} {op_s} 0x{imm32:x}u'
                            emitted_rg = emit_u32_write(pc, rd_rg, expr32)
                        elif rk == 'movz64':
                            emitted_rg = emit_u32_write(pc, rd_rg, f'0x{rg_cur["val32"]:x}u')
                        elif rk == 'csel64':
                            ce = f'COND_{COND_NAMES[rg_cur["cond"]].upper()}(c)'
                            a32, b32 = lo32_var(rg_cur['rn']), lo32_var(rg_cur['rm'])
                            op_o2 = (rg_cur['op'], rg_cur['o2'])
                            if op_o2 == (0, 1):
                                b32 = f'({b32} + 1u)'
                            elif op_o2 == (1, 0):
                                b32 = f'(~{b32})'
                            elif op_o2 == (1, 1):
                                b32 = f'(0u - {b32})'
                            emitted_rg = emit_u32_write(pc, rd_rg, f'({ce}) ? {a32} : {b32}')
                        if emitted_rg is not None:
                            body.append('    ' + emitted_rg)
                            idx += 1
                            continue

                # A4-B3: Flag-free ADDS/SUBS/ANDS/BICS when NZCV is dead after pc (not already handled by leap1a_ring)
                if pc in dead_arith_pcs:
                    da_p = dead_arith_pcs[pc]
                    sf_d, rd_d, pk_d = da_p['sf'], da_p['rd'], da_p['kind']
                    ut_d = f'uint{64 if sf_d else 32}_t'
                    a_e = rw(da_p['a'])
                    b_e = rw(da_p['b'])
                    if pk_d == 'ands' and da_p.get('inv_b'):
                        b_e = f'({ut_d})~({b_e})'
                    op_s = '-' if pk_d == 'subs' else ('+' if pk_d == 'adds' else '&')
                    if not sf_d:
                        body.append('    ' + emit_u32_write(pc, rd_d, f'({ut_d})({a_e}) {op_s} ({ut_d})({b_e})'))
                    else:
                        body.append(f'    {gpr_var(rd_d)} = (uint64_t)((uint64_t)({a_e}) {op_s} (uint64_t)({b_e}));')
                    idx += 1
                    continue

                # A3: Narrow non-WB STR Xt (`HST64`) -> `HST64_ZERO` / `HST64_LO32` when value <= V_U32!
                if ((w_cur & 0xFFC00000) == 0xF9000000 or (w_cur & 0xFFE00C00) in (0xF8000000, 0xF8200800)):
                    rt_st = w_cur & 31
                    if rt_st not in prologue_save_regs.get(pc, ()):
                        vb_st = leap1a_val_before.get(pc)
                        if rt_st == 31 or (vb_st is not None and vb_st[rt_st] <= V_U32):
                            m_st = re.match(r'^HST64\((.+),\s*(?:0ull|c->x\[\d+\])\);$', ins.code.strip())
                            if m_st:
                                ea_st = rw(m_st.group(1))
                                if rt_st == 31 or vb_st[rt_st] == V_ZERO:
                                    body.append(f'    HST64_ZERO({ea_st});')
                                else:
                                    body.append(f'    HST64_LO32({ea_st}, {lo32_var(rt_st)});')
                                idx += 1
                                continue

                if 'rt_svc(' in ins.code:
                    stmts = []
                    if use_f32_fast:
                        flush_v_regs(st, range(32), stmts)
                        st = [V_CANON] * 32
                    fg = flush_gprs_code(dirty)
                    if fg:
                        stmts.append(fg)
                    dirty.clear()
                    stmts.append(ins.code)
                    rl = reload_gprs_code(call_live_after.get(pc, promoted_gprs))
                    if rl:
                        stmts.append(rl)
                    body.append('    ' + ' '.join(stmts))
                elif 'g_ld64_r(' in ins.code:
                    m_g = re.search(r'g_ld64_r\(c,\s*(\d+),', ins.code)
                    rt_g = int(m_g.group(1))
                    if rt_g in promoted_gprs:
                        body.append(f'    {ins.code} {gpr_var(rt_g)} = c->x[{rt_g}];')
                        dirty.discard(rt_g)
                    else:
                        body.append(f'    {ins.code}')
                elif pc in prologue_save_regs or pc in epilogue_restore_regs:
                    skip_pe = prologue_save_regs.get(pc, set()) | epilogue_restore_regs.get(pc, set())
                    body.append('    ' + self._rewrite_unpromoted_lo32(
                        self._rewrite_gprs(ins.code, promoted_gprs - skip_pe, narrow_u32_gprs - skip_pe, sp_narrow)
                    ))
                elif pc in nonadj_got_ld:
                    rd_g, _ = nonadj_got_ld[pc]
                    m_lg = _RE_LD64_SIMPLE.match(ins.code.strip())
                    if m_lg:
                        body.append('    ' + emit_u32_write(pc, rd_g, f'HLD32({rw(m_lg.group(2))})'))
                    else:
                        body.append('    ' + rw(ins.code.replace('HLD64(', 'HLD32(')))
                else:
                    s_ins = ins.code.strip()
                    # A3: Unpromoted `c->sp = c->sp ± imm` -> `c->sp32.lo = c->sp32.lo ± imm32;`
                    if 'sp' not in promoted_gprs and sp_ok_u32:
                        m_sp_s = _RE_SP_ADD_SELF.match(s_ins)
                        if m_sp_s:
                            imm32 = int(m_sp_s.group(2), 16) & 0xFFFFFFFF
                            body.append(f'    c->sp32.lo = c->sp32.lo {m_sp_s.group(1)} 0x{imm32:x}u;')
                            idx += 1
                            continue
                    # A3: Unpromoted 32-bit write `c->x[rd] = (uint32_t)(expr);` -> skip `.hi = 0u` when hi0 or dead!
                    m_u32_w = re.match(r'^c->x\[(\d+)\] = \(uint32_t\)\((.+)\);$', s_ins)
                    if m_u32_w and int(m_u32_w.group(1)) not in promoted_gprs:
                        body.append('    ' + emit_u32_write(pc, int(m_u32_w.group(1)), rw(m_u32_w.group(2))))
                    else:
                        body.append('    ' + rw(ins.code))
                idx += 1

            # Fallthrough sync to next block or out of function end
            last_k = self.lift(pcs[-1], turbo_mem=True).kind if pcs else None
            if last_k not in ('b', 'br', 'ret', 'trap'):
                if bi + 1 < nbb:
                    es = edge_sync_code(st, dirty, bb_starts[bi + 1], from_bi=bi)
                    if es:
                        body.append('    ' + es)
                else:
                    if end < self.hi:
                        body.append('    ' + emit_jump_stmt(st, dirty, end))
                    else:
                        es = edge_sync_code(st, dirty, 0, is_ext=True)
                        body.append(f'    {es + " " if es else ""}rt_udf(c, {hx(end)});')

        # Step 6: Assemble final C function (A4-B2: guard -> rt_bc_vm_exec when rtcache_targets is set, -5.05 MiB!)
        out = []
        emit_slow_copy = use_fp_fast and (not is_split_chunk) and (rtcache_targets is None)
        if emit_slow_copy:
            slow_lines = [f'void {fname(entry)}_slow(Cpu *c) {{']
            slow_refs = set()
            def slow_jump(t):
                if entry <= t < end:
                    return f'goto L_{t:x};'
                if direct_ok(t):
                    slow_refs.add(t)
                    return f'TAIL_CALL({fname(t)}(c));'
                if t < 0x100000000:
                    return f'TAIL_CALL(rt_tail(c, 0x{t:x}u));'
                return f'c->pc = {hx(t)}; TAIL_CALL(rt_dispatch(c));'
            slow_last = self._emit_range(entry, end, labels, tables, all_labels, direct_ok, slow_jump, disp_jump,
                                         slow_refs, slow_lines, split_large_jt=False, disp_fn=None, inline_mode=False)
            if slow_last not in ('b', 'br', 'ret', 'trap'):
                slow_lines.append('    ' + slow_jump(end) if end < self.hi else f'    rt_udf(c, {hx(end)});')
            if all_labels:
                slow_lines.append('L_dispatch:')
                cases = ' '.join(f'case 0x{t:x}u: goto L_{t:x};' for t in range(entry, end, 4))
                slow_lines.append(f'    if (!(c->pc >> 32)) switch ((uint32_t)c->pc) {{ {cases} default: break; }}')
                slow_lines.append('    TAIL_CALL(rt_dispatch(c));')
            slow_lines.append('}')
            if getattr(self, '_slow_sink', None) is not None:
                self._slow_sink.append((slow_lines, slow_refs))
                out.append(f'void {fname(entry)}_slow(Cpu *c);')
            else:
                refs |= slow_refs
                slow_lines[0] = f'static __attribute__((noinline, cold)) void {fname(entry)}_slow(Cpu *c) {{'
                out.extend(slow_lines)

        if chunk_header is not None:
            out.append(chunk_header[0])
        else:
            out.append(f'void {fname(entry)}(Cpu * __restrict c) {{')
            out.append(f'    FN_ENTER({hx(entry)});')
            if entry in HOOKS:
                out.append(f'    if (rt_hook(c, {hx(entry)})) return;')
        if use_fp_fast and not is_split_chunk:
            if rtcache_targets is not None:
                out.append(f'    if (__builtin_expect((c->fpcr & FPCR_HOT_GUARD_MASK) != 0ull, 0)) {{ TAIL_CALL(rt_bc_vm_exec(c, 0x{entry:x}ull)); }}')
            else:
                out.append(f'    if (__builtin_expect((c->fpcr & FPCR_HOT_GUARD_MASK) != 0ull, 0)) {{ {fname(entry)}_slow(c); return; }}')

        # Declare hoisted mem (if used in body) and scope A4-B4 back-edge barriers!
        need_mem = any(tok in line for line in body for tok in (
            'HLD', 'HST', 'HST64_LO32', 'HST64_ZERO', 'hot_st64_step', 'hot_ld64_step',
            'le_st64', 'le_ld64', 'turbo_v_ld_m', 'turbo_v_st_m', 'turbo_v_ld1_m', 'turbo_v_st1_m',
            'turbo_v_st2_2s', 'turbo_v_ld2_2s', 'turbo_v_ld1r_s', 'turbo_lda', 'memset(mem',
        ))
        be_barrier = '__asm__ volatile("" : "+m"(*(acnh_gmem_t (*)[])mem)); ' if need_mem else '__asm__ volatile("" ::: "memory"); '
        body = [line.replace('/*BE_BARRIER*/ ', be_barrier) if '/*BE_BARRIER*/ ' in line else line for line in body]
        if need_mem:
            out.append('    uint8_t * __restrict const mem = c->mem;')

        # Declare promoted 64-bit and narrowed 32-bit GPR locals
        gpr64_decls = []
        gpr32_decls = []
        for r in sorted(promoted_gprs, key=lambda x: (100 if x == 'sp' else x)):
            if r == 'sp':
                if sp_narrow:
                    gpr32_decls.append('_sp32 = c->sp32.lo' if 'sp' in entry_live_gprs else '_sp32 = 0u')
                else:
                    gpr64_decls.append('_sp = c->sp' if 'sp' in entry_live_gprs else '_sp = 0ull')
            elif r in narrow_u32_gprs:
                gpr32_decls.append(f'_w{r} = c->x32[{r}].lo' if r in entry_live_gprs else f'_w{r} = 0u')
            else:
                gpr64_decls.append(f'_x{r} = c->x[{r}]' if r in entry_live_gprs else f'_x{r} = 0ull')
        if gpr64_decls:
            out.append('    uint64_t ' + ', '.join(gpr64_decls) + ';')
        if gpr32_decls:
            out.append('    uint32_t ' + ', '.join(gpr32_decls) + ';')

        # Declare function-top fused condition flags (multi-consumer, CCMP chains, cross-BB)
        if fc_counter > 0:
            out.append('    int ' + ', '.join(f'_fc{i} = 0' for i in range(fc_counter)) + ';')

        # Declare promoted scalar float locals (uncapped up to 32!)
        if used_f32_regs:
            f_decls = [f'_s{r} = 0.0f' for r in sorted(used_f32_regs)]
            out.append('    float ' + ', '.join(f_decls) + ';')

        # Split-chunk entry switch/goto MUST come AFTER local mem/_x*/_s* initializations
        # so jumping into a mid-chunk label never skips initializing mem or GPR locals!
        if chunk_header is not None and len(chunk_header) > 1:
            out.extend(chunk_header[1:])

        out.extend(body)
        if not is_split_chunk and all_labels:
            out.append('L_dispatch:')
            cases = ' '.join(f'case 0x{t:x}u: goto L_{t:x};' for t in range(entry, end, 4))
            out.append(f'    if (!(c->pc >> 32)) switch ((uint32_t)c->pc) {{ {cases} default: break; }}')
            out.append('    TAIL_CALL(rt_dispatch(c));')
        out.append('}')
        return out

    def _emit_range(self, lo, hi, labels, tables, all_labels, direct_ok, jump, disp_jump,
                    refs, out, split_large_jt=False, disp_fn=None, inline_mode=False):
        last = None
        a = lo
        while a < hi:
            if a in labels:
                out.append(f'L_{a:x}:;')
            # Peephole fuse ADRP Xd, page + {ADD Xd, Xd, #imm | LDR Xd/Wd, [Xd, #uimm]} when next insn is unlabeled
            if a + 4 < hi and (a + 4) not in labels:
                w0 = self.word(a)
                if (w0 & 0x9F000000) == 0x90000000:  # ADRP
                    d = w0 & 31
                    if d != 31:
                        imm = sext((bits(w0, 5, 19) << 2) | bits(w0, 29, 2), 21)
                        page = ((a & ~0xFFF) + (imm << 12)) & 0xFFFFFFFFFFFFFFFF
                        w1 = self.word(a + 4)
                        if (w1 & 0xFF800000) == 0x91000000 and (w1 & 31) == d and bits(w1, 5, 5) == d:
                            off = bits(w1, 10, 12) << (12 if bits(w1, 22, 1) else 0)
                            val = (page + off) & 0xFFFFFFFFFFFFFFFF
                            out.append(f'    c->x[{d}] = {hx(val)};')
                            last = 'op'
                            a += 8
                            continue
                        if (w1 & 0xFFC00000) == 0xF9400000 and (w1 & 31) == d and bits(w1, 5, 5) == d:
                            addr = (page + (bits(w1, 10, 12) << 3)) & 0xFFFFFFFF
                            if inline_mode and addr not in NO_INLINE_LD64_VAS:
                                out.append(f'    c->x[{d}] = LD64(0x{addr:x}u);')
                            else:
                                out.append(f'    g_ld64_r(c, {d}, 0x{addr:x}u);')
                            last = 'op'
                            a += 8
                            continue
                        if (w1 & 0xFFC00000) == 0xB9400000 and (w1 & 31) == d and bits(w1, 5, 5) == d:
                            addr = (page + (bits(w1, 10, 12) << 2)) & 0xFFFFFFFF
                            if inline_mode:
                                out.append(f'    c->x[{d}] = (uint64_t)LD32(0x{addr:x}u);')
                            else:
                                out.append(f'    g_ld32_r(c, {d}, 0x{addr:x}u);')
                            last = 'op'
                            a += 8
                            continue
            ins = self.lift(a, inline_mode=inline_mode)
            k = ins.kind
            if k == 'op' or k == 'trap':
                out.append('    ' + ins.code)
            elif k == 'b':
                if ins.target == a:
                    out.append(f'    rt_udf(c, {hx(a)}); /* literal b . */')
                else:
                    mb = '__asm__ volatile("" ::: "memory"); ' if lo <= ins.target < a else ''
                    out.append('    ' + mb + jump(ins.target))
            elif k == 'bcond':
                mb = '__asm__ volatile("" ::: "memory"); ' if lo <= ins.target <= a else ''
                out.append(f'    if ({ins.cond}) {{ {mb}{jump(ins.target)} }}')
            elif k == 'bl' and ins.target in self.setjmp:
                out.append('    ' + setjmp_call(a))
            elif k == 'bl':
                t = ins.target
                cb = self.cold_bypass.get(t)
                if cb is not None:
                    ck, sym = cb
                    if ck == 'tls_get':
                        self.stats['cold_tls_get'] += 1
                        out.append('    { uint32_t _tp = LD32((uint32_t)c->tpidrro + 0x1f8u); c->x[0] = LD64(_tp + 0x80u + ((uint32_t)c->x[0] << 3)); }')
                    elif ck == 'hk_tls_get':
                        self.stats['cold_hk_tls_get'] += 1
                        out.append('    { uint32_t _tp = LD32((uint32_t)c->tpidrro + 0x1f8u); uint32_t _ha = LD32(_tp + 0x80u + (LD32(0x4aa4094u) << 3)); c->x[0] = LD64(_ha + (((uint32_t)c->x[0] & 0xffffu) << 3)); }')
                    elif ck == 'tls_set':
                        self.stats['cold_tls_set'] += 1
                        out.append('    { uint32_t _tp = LD32((uint32_t)c->tpidrro + 0x1f8u); ST64(_tp + 0x80u + ((uint32_t)c->x[0] << 3), c->x[1]); }')
                    elif ck == 'sys_tick':
                        self.stats['cold_sys_tick'] += 1
                        out.append('    c->x[0] = rt_ticks();')
                    elif ck == 'core_num':
                        self.stats['cold_core_num'] += 1
                        out.append('    c->x[0] = (uint64_t)rt_current_core(c);')
                    elif ck == 'noop_ret':
                        self.stats['cold_noop_ret'] += 1
                        out.append(f'    /* inline noop {sym} */')
                    elif ck == 'add_x0_24':
                        self.stats['cold_add_x0_24'] += 1
                        out.append('    c->x[0] = (uint64_t)(c->x[0] + 0x24ull);')
                    elif ck == 'u8_lt8':
                        self.stats['cold_u8_lt8'] += 1
                        out.append('    c->x[0] = (uint64_t)(LD8((uint32_t)c->x[0]) < 8u);')
                    elif ck == 'u16_ne_glob_42d2598':
                        self.stats['cold_u16_ne_glob_42d2598'] += 1
                        out.append('    c->x[0] = (uint64_t)(LD16((uint32_t)c->x[0]) != LD16(LD32(0x42d2598u)));')
                    elif ck == 'u32_eq5':
                        self.stats['cold_u32_eq5'] += 1
                        out.append('    c->x[0] = (uint64_t)(LD32((uint32_t)c->x[0]) == 5u);')
                    elif ck == 'safe_str_term':
                        self.stats['cold_safe_str_term'] += 1
                        out.append('    { uint32_t _s = (uint32_t)c->x[0]; ST8(LD32(_s + 8u) + LD32(_s + 0x10u) - 1u, 0u); }')
                    elif ck == 'cxa_guard_acquire':
                        self.stats['cold_cxa_guard'] += 1
                        if t < 0x100000000 and (a + 4) < 0x100000000:
                            slow_c = f'rt_call(c, 0x{t:x}u, 0x{a + 4:x}u);'
                        else:
                            slow_c = f'c->x[30] = {hx(a + 4)}; c->pc = {hx(t)}; rt_dispatch(c);'
                        out.append(f'    if (__builtin_expect(LD8((uint32_t)c->x[0]) != 0u, 1)) {{ cold_isync(); c->x[0] = 0ull; }} else {{ {slow_c} }}')
                    elif ck == 'libc':
                        self.stats[f'cold_libc_{sym}'] += 1
                        out.append(f'    hle_{sym}(c);')
                    elif ck == 'fast_math':
                        self.stats[f'cold_math_{sym}'] += 1
                        out.append(f'    rt_fast_{sym}(c);')
                    elif ck == 'sead_cs':
                        self.stats[f'cold_sead_cs_{sym}'] += 1
                        out.append(f'    rt_sead_cs_{sym}(c);')
                else:
                    dt = self.sdk_fontll_plt_direct.get(t)
                    if dt is not None and direct_ok(dt):
                        t = dt
                    if direct_ok(t):
                        refs.add(t)
                        out.append(f'    c->x[30] = {hx(a + 4)}; {fname(t)}(c);')
                    elif t < 0x100000000 and (a + 4) < 0x100000000:
                        out.append(f'    rt_call(c, 0x{t:x}u, 0x{a + 4:x}u);')
                    else:
                        out.append(f'    c->x[30] = {hx(a + 4)}; c->pc = {hx(t)}; rt_dispatch(c);')
            elif k == 'blr':
                rn = bits(self.word(a), 5, 5)
                if (a + 4) < 0x100000000:
                    out.append(f'    rt_blr(c, {rn}, 0x{a + 4:x}u);')
                else:
                    out.append(f'    c->pc = {ins.target}; c->x[30] = {hx(a + 4)}; rt_dispatch(c);')
            elif k == 'br':
                jt = tables.get(a)
                if jt == 'all':
                    out.append(f'    c->pc = {ins.target}; {disp_jump}')
                    last = k
                    a += 4
                    continue
                if jt:
                    if split_large_jt and len(jt) > 200:
                        out.append(f'    c->pc = {ins.target}; TAIL_CALL({disp_fn}(c));')
                    else:
                        cases = ' '.join(f'case 0x{t:x}u: {jump(t)}' for t in jt)
                        fallback = disp_jump if all_labels else 'TAIL_CALL(rt_dispatch(c));'
                        out.append(f'    {{ uint64_t jt_ = {ins.target}; '
                                   f'if (!(jt_ >> 32)) switch ((uint32_t)jt_) {{ {cases} default: break; }} '
                                   f'c->pc = jt_; {fallback} }}')
                    last = k
                    a += 4
                    continue
                rn = bits(self.word(a), 5, 5)
                out.append(f'    TAIL_CALL(rt_br(c, {rn}));')
            elif k == 'ret':
                out.append('    return;')
            last = k
            a += 4
        return last

    def _emit_split_function(self, entry, end, labels, tables, all_labels, direct_ok, ext_jump, refs,
                             inline_mode=False, rtcache_targets=None, hot0_blr_mode=None,
                             rtcache_got_targets=None):
        """Split a large CFG into tail-calling static noinline chunks (<= 600 insns, <= 220 labels each)."""
        # A4-B2: Enable native-BE scalar-f32 & Paired-Singles fast paths on split functions (guard FPCR once in wrapper!)
        split_f32_ok = False
        if inline_mode and not all_labels and rtcache_targets is not None:
            _has_msr_fpcr = False
            _sf32 = 0
            _vf32 = 0
            for _a in range(entry, end, 4):
                _w = self.word(_a)
                if (_w & 0xFFFFFFE0) == 0xD51B4400:
                    _has_msr_fpcr = True
                    break
                _df = self._decode_scalar_f32(_w, _a)
                if _df is not None and _df['op'].startswith('f32_'):
                    _sf32 += 1
                elif self._decode_ps_vec_op(_w, _a, None) is not None:
                    _vf32 += 1
            if not _has_msr_fpcr and (_sf32 >= 4 or _vf32 >= 2):
                split_f32_ok = True
        MAX_CHUNK_INSNS = 600
        MAX_CHUNK_LABELS = 220
        chunks = []
        cur_lo = entry
        cur_ins = 0
        cur_lbl = 0
        for a in range(entry, end, 4):
            is_lbl = a in labels
            if cur_ins > 0 and (cur_ins >= MAX_CHUNK_INSNS or (is_lbl and cur_lbl >= MAX_CHUNK_LABELS)):
                chunks.append((cur_lo, a))
                cur_lo = a
                cur_ins = 0
                cur_lbl = 0
            cur_ins += 1
            if is_lbl:
                cur_lbl += 1
            # Prefer clean break after unconditional terminator when close to limit
            if (a + 4) < end and (cur_ins >= MAX_CHUNK_INSNS - 32 or cur_lbl >= MAX_CHUNK_LABELS - 16):
                if self.lift(a).kind in ('b', 'br', 'ret', 'trap'):
                    chunks.append((cur_lo, a + 4))
                    cur_lo = a + 4
                    cur_ins = 0
                    cur_lbl = 0
        if cur_lo < end:
            chunks.append((cur_lo, end))

        chunk_starts = [lo for lo, _ in chunks]
        nchunks = len(chunks)
        base_fn = fname(entry)

        def cname(k):
            return f'{base_fn}_c{k}'

        def chunk_of(t):
            return bisect.bisect_right(chunk_starts, t) - 1

        need_disp = all_labels or any(v != 'all' and len(v) > 200 for v in tables.values())
        disp_fn = f'{base_fn}_disp'

        # Compute exact cross-chunk entry points for every chunk
        chunk_entries = [set() for _ in range(nchunks)]
        chunk_entries[0].add(entry)
        if all_labels:
            for k, (lo, hi) in enumerate(chunks):
                chunk_entries[k].update(range(lo, hi, 4))
        else:
            for m, (lo, hi) in enumerate(chunks):
                for a in range(lo, hi, 4):
                    ins = self.lift(a)
                    if ins.kind in ('b', 'bcond') and entry <= ins.target < end:
                        tk = chunk_of(ins.target)
                        if tk != m:
                            chunk_entries[tk].add(ins.target)
                    elif ins.kind == 'br':
                        jt = tables.get(a)
                        if jt and jt != 'all':
                            force_all = len(jt) > 200
                            for t in jt:
                                if entry <= t < end:
                                    tk = chunk_of(t)
                                    if force_all or tk != m:
                                        chunk_entries[tk].add(t)
                if m + 1 < nchunks and self.lift(hi - 4).kind not in ('b', 'br', 'ret', 'trap'):
                    chunk_entries[m + 1].add(chunks[m + 1][0])

        sorted_entries = [sorted(s) for s in chunk_entries]
        for s in sorted_entries:
            labels.update(s)

        use_u32 = end < 0x100000000
        pc_expr = '(uint32_t)c->pc' if use_u32 else 'c->pc'
        lit = (lambda t: f'0x{t:x}u') if use_u32 else hx
        chunk_needs_pc = [len(s) > 1 or (need_disp and len(s) == 1) for s in sorted_entries]

        out = []
        for k in range(nchunks):
            out.append(f'static __attribute__((noinline, unused)) void {cname(k)}(Cpu *c);')
        if need_disp:
            out.append(f'static __attribute__((noinline)) void {disp_fn}(Cpu *c);')

        if need_disp:
            out.append(f'static __attribute__((noinline)) void {disp_fn}(Cpu *c) {{')
            out.append('    uint64_t pc64 = c->pc;')
            out.append(f'    if (pc64 < {hx(entry)} || pc64 >= {hx(end)} || (pc64 & 3ull)) TAIL_CALL(rt_dispatch(c));')
            if use_u32:
                out.append('    uint32_t pc = (uint32_t)pc64;')
            else:
                out.append('    uint64_t pc = pc64;')

            def emit_disp_tree(lo_i, hi_i, indent):
                if lo_i == hi_i:
                    if not sorted_entries[lo_i]:
                        return [f'{indent}TAIL_CALL(rt_dispatch(c));']
                    return [f'{indent}TAIL_CALL({cname(lo_i)}(c));']
                mid = (lo_i + hi_i) // 2
                split_pc = chunks[mid + 1][0]
                lines = [f'{indent}if (pc < {lit(split_pc)}) {{']
                lines += emit_disp_tree(lo_i, mid, indent + '    ')
                lines.append(f'{indent}}} else {{')
                lines += emit_disp_tree(mid + 1, hi_i, indent + '    ')
                lines.append(f'{indent}}}')
                return lines

            out.extend(emit_disp_tree(0, nchunks - 1, '    '))
            out.append('}')

        disp_jump = f'TAIL_CALL({disp_fn}(c));' if need_disp else 'TAIL_CALL(rt_dispatch(c));'
        for m, (lo, hi) in enumerate(chunks):
            c_arg = 'Cpu * __restrict c' if inline_mode else 'Cpu *c'
            hdr = [f'static __attribute__((noinline, unused)) void {cname(m)}({c_arg}) {{']
            ents = sorted_entries[m]
            if chunk_needs_pc[m]:
                if len(ents) == 1:
                    t0 = ents[0]
                    hdr.append(f'    if ({pc_expr} != {lit(t0)}) TAIL_CALL(rt_dispatch(c));')
                    if t0 != lo:
                        hdr.append(f'    goto L_{t0:x};')
                elif ents[0] == lo:
                    cases = ' '.join(f'case {lit(t)}: goto L_{t:x};' for t in ents[1:])
                    hdr.append(f'    if ({pc_expr} != {lit(lo)}) {{ switch ({pc_expr}) {{ {cases} default: TAIL_CALL(rt_dispatch(c)); }} }}')
                else:
                    cases = ' '.join(f'case {lit(t)}: goto L_{t:x};' for t in ents)
                    hdr.append(f'    switch ({pc_expr}) {{ {cases} default: TAIL_CALL(rt_dispatch(c)); }}')
            elif len(ents) == 1 and ents[0] != lo:
                hdr.append(f'    goto L_{ents[0]:x};')

            def jump_from(t, _lo=lo, _hi=hi):
                if _lo <= t < _hi:
                    return f'goto L_{t:x};'
                if entry <= t < end:
                    tk = chunk_of(t)
                    if chunk_needs_pc[tk]:
                        return f'c->pc = {lit(t)}; TAIL_CALL({cname(tk)}(c));'
                    return f'TAIL_CALL({cname(tk)}(c));'
                return ext_jump(t)

            if inline_mode:
                chunk_out = self._emit_hot_turbo_function(
                    lo, hi, labels, tables, all_labels, direct_ok, jump_from, ext_jump, refs,
                    is_split_chunk=True, chunk_header=hdr, split_large_jt=True, disp_fn=disp_fn,
                    chunk_entry_pcs=ents, rtcache_targets=rtcache_targets, hot0_blr_mode=hot0_blr_mode,
                    split_f32_ok=split_f32_ok, rtcache_got_targets=rtcache_got_targets,
                )
                out.extend(chunk_out)
                continue

            out.extend(hdr)
            last = self._emit_range(lo, hi, labels, tables, all_labels, direct_ok, jump_from, disp_jump,
                                    refs, out, split_large_jt=True, disp_fn=disp_fn, inline_mode=inline_mode)
            if last not in ('b', 'br', 'ret', 'trap'):
                if m + 1 < nchunks:
                    out.append('    ' + jump_from(chunks[m + 1][0]))
                elif end < self.hi:
                    out.append('    ' + jump_from(end))
                else:
                    out.append(f'    rt_udf(c, {hx(end)});')
            out.append('}')

        out.append(f'void {base_fn}(Cpu *c) {{')
        out.append(f'    FN_ENTER({hx(entry)});')
        if entry in HOOKS:
            out.append(f'    if (rt_hook(c, {hx(entry)})) return;')
        if split_f32_ok:
            out.append(f'    if (__builtin_expect((c->fpcr & FPCR_HOT_GUARD_MASK) != 0ull, 0)) {{ TAIL_CALL(rt_bc_vm_exec(c, 0x{entry:x}ull)); }}')
        if chunk_needs_pc[0]:
            out.append(f'    c->pc = {lit(entry)};')
        out.append(f'    TAIL_CALL({cname(0)}(c));')
        out.append('}')
        return out


def discover_entries(m):
    starts = m.boundaries()
    start_set = set(starts)
    for i, w in enumerate(m.words):
        if (w & 0xFC000000) == 0x94000000:
            t = m.lo + i * 4 + sext26(w) * 4
            if m.in_text(t):
                start_set.add(t)
    fde = eh_frame_ranges(m.nso)
    fde_starts = sorted(fde)

    def inside_fde(t):
        i = bisect.bisect_right(fde_starts, t - m.base) - 1
        return i >= 0 and fde_starts[i] < t - m.base < fde[fde_starts[i]]

    def code_ref(t):
        if m.in_text(t) and not inside_fde(t):
            start_set.add(t)

    adrp_regs = {}
    for i, w in enumerate(m.words):
        pc = m.lo + i * 4
        if (w & 0x9F000000) == 0x10000000:  # ADR
            imm = ((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)
            if imm & (1 << 20):
                imm -= 1 << 21
            code_ref(pc + imm)
        elif (w & 0x9F000000) == 0x90000000:  # ADRP
            imm = ((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)
            if imm & (1 << 20):
                imm -= 1 << 21
            adrp_regs[w & 31] = ((pc & ~0xFFF) + (imm << 12), i)
        elif (w & 0xFFC00000) == 0x91000000:  # ADD (imm, 64-bit)
            rn = (w >> 5) & 31
            if rn in adrp_regs and i - adrp_regs[rn][1] <= 8:
                code_ref(adrp_regs[rn][0] + ((w >> 10) & 0xFFF))

    scanned = {}
    rounds = 0
    while True:
        rounds += 1
        order = sorted(start_set)
        new = set()
        for i, a in enumerate(order):
            end = order[i + 1] if i + 1 < len(order) else m.hi
            key = (a, end)
            if key not in scanned:
                scanned[key] = m.scan(a, end)
            new |= scanned[key][1] - start_set
        if not new:
            break
        start_set |= new
    entries = {}
    for i, a in enumerate(order):
        end = order[i + 1] if i + 1 < len(order) else m.hi
        labels, ext, tables = scanned[(a, end)]
        entries[a] = (end, labels, tables, ext)
    return entries, len(starts), len(fde), rounds


def _retry_win_io(fn, *args, retries=8, base_delay=0.05):
    for attempt in range(retries):
        try:
            return fn(*args)
        except OSError:
            if sys.platform != 'win32' or attempt + 1 >= retries:
                raise
            time.sleep(base_delay * (attempt + 1))


def _remove_file(path):
    try:
        _retry_win_io(os.remove, path)
    except FileNotFoundError:
        pass


def write_if_changed(path, text):
    try:
        with open(path, 'r', encoding='utf-8') as f:
            if f.read() == text:
                return
    except (FileNotFoundError, UnicodeDecodeError, OSError):
        pass
    tmp = f'{path}.{os.getpid()}.tmp'
    try:
        with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
            f.write(text)
        _retry_win_io(os.replace, tmp, path)
    except Exception:
        _remove_file(tmp)
        raise


def _is_rtcache_target(t):
    """Static rt_call/rt_tail target eligible for hot_0 direct pointer caching (_tc_XXXXXXXX)."""
    hle_lo, hle_hi = HLE_VA_RANGE
    return (
        t not in NO_RTCACHE_VAS
        and 0 < t < 0x10000000
        and not (hle_lo < hle_hi and hle_lo <= t < hle_hi)
    )


HOT_0_PS_C = r'''// Local intra-RPL Espresso PPC750CL Paired-Single fast-path helpers for hot_*.rpl.
// Eliminates .fimport_<rt_module> trampoline hops on all hot Q=1/Q=0 vector FP ops while tail-calling
// the runtime RPL's v_fop_s/v_fma_s/v_fidx_s on FPCR_SLOW != 0 or NaN/Inf edge cases (zero slow-path bloat!).
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "cpu.h"
#include "simd.h"
#include "rpl_shared.h"
typedef uint32_t __attribute__((aligned(1), may_alias)) _hot_u32u;

#ifdef __WIIU__
extern float __ieee754_sqrtf(float);
#define _hot0_ieee_sqrtf(x) __ieee754_sqrtf(x)
#else
#define _hot0_ieee_sqrtf(x) sqrtf(x)
#endif

static inline int32_t hot0_f32_ord_key(uint32_t u) {
    uint32_t m = (uint32_t)((int32_t)u >> 31) & 0x7FFFFFFFu;
    return (int32_t)(u ^ m);
}

#ifdef __WIIU__
static inline void hot0_ppc_stage4_le(uint32_t *dst, const uint8_t *src, uint32_t xor_mask) {
    if (__builtin_constant_p(xor_mask) && xor_mask == 0u) {
        ps_stage4_le((float *)dst, src);
    } else {
        uint32_t t0, t1, o;
        __asm__ (
            "lwbrx %[t0], 0, %[s]\n\t"
            "li    %[o], 4\n\t"
            "lwbrx %[t1], %[s], %[o]\n\t"
            "xor   %[t0], %[t0], %[x]\n\t"
            "xor   %[t1], %[t1], %[x]\n\t"
            "stw   %[t0], 0(%[d])\n\t"
            "li    %[o], 8\n\t"
            "stw   %[t1], 4(%[d])\n\t"
            "lwbrx %[t0], %[s], %[o]\n\t"
            "li    %[o], 12\n\t"
            "lwbrx %[t1], %[s], %[o]\n\t"
            "xor   %[t0], %[t0], %[x]\n\t"
            "xor   %[t1], %[t1], %[x]\n\t"
            "stw   %[t0], 8(%[d])\n\t"
            "stw   %[t1], 12(%[d])"
            : [t0]"=&r"(t0), [t1]"=&r"(t1), [o]"=&r"(o), "=m"(*(uint32_t (*)[4])dst)
            : [s]"b"(src), [d]"b"(dst), [x]"r"(xor_mask), "m"(*(const uint32_t (*)[4])src)
        );
    }
}

static inline void hot0_ppc_stage2_le(uint32_t *dst, const uint8_t *src, uint32_t xor_mask) {
    if (__builtin_constant_p(xor_mask) && xor_mask == 0u) {
        ps_stage2_le((float *)dst, src);
    } else {
        uint32_t t0, t1, o;
        __asm__ (
            "lwbrx %[t0], 0, %[s]\n\t"
            "li    %[o], 4\n\t"
            "lwbrx %[t1], %[s], %[o]\n\t"
            "xor   %[t0], %[t0], %[x]\n\t"
            "xor   %[t1], %[t1], %[x]\n\t"
            "stw   %[t0], 0(%[d])\n\t"
            "stw   %[t1], 4(%[d])"
            : [t0]"=&r"(t0), [t1]"=&r"(t1), [o]"=&r"(o), "=m"(*(uint32_t (*)[2])dst)
            : [s]"b"(src), [d]"b"(dst), [x]"r"(xor_mask), "m"(*(const uint32_t (*)[2])src)
        );
    }
}
#endif

void hot0_v_fsqrt_s(Cpu *c, int Q, int d, int n) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        const uint8_t *vn = c->v[n].b;
        float r0 = _hot0_ieee_sqrtf(le_ldf32(vn + 0));
        float r1 = _hot0_ieee_sqrtf(le_ldf32(vn + 4));
        uint32_t u0, u1;
        memcpy(&u0, &r0, 4);
        memcpy(&u1, &r1, 4);
        if (Q) {
            float r2 = _hot0_ieee_sqrtf(le_ldf32(vn + 8));
            float r3 = _hot0_ieee_sqrtf(le_ldf32(vn + 12));
            uint32_t u2, u3;
            memcpy(&u2, &r2, 4);
            memcpy(&u3, &r3, 4);
            if (__builtin_expect(!ps_nan4_check_swar(u0, u1, u2, u3), 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0,  u0); le_st32(vd + 4,  u1);
                le_st32(vd + 8,  u2); le_st32(vd + 12, u3);
                return;
            }
        } else {
            if (__builtin_expect(!ps_nan2_check_swar(u0, u1), 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0, u0); le_st32(vd + 4, u1);
                ((_hot_u32u *)vd)[2] = 0u;
                ((_hot_u32u *)vd)[3] = 0u;
                return;
            }
        }
    }
    TAIL_CALL(v_fop_s(c, FOP_SQRT, Q, d, n, n));
}

void hot0_v_fadd4(Cpu *c, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[12] __attribute__((aligned(16)));
        hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0u);
        hot0_ppc_stage4_le(buf + 4, c->v[m].b, 0u);
        double fa0, fa1, fb0, fb1;
        __asm__ (
            "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
            "psq_l  %[fa1],  8(%[p]), 0, 0\n\t"
            "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
            "psq_l  %[fb1], 24(%[p]), 0, 0\n\t"
            "ps_add %[fa0], %[fa0], %[fb0]\n\t"
            "ps_add %[fa1], %[fa1], %[fb1]\n\t"
            "psq_st %[fa0], 32(%[p]), 0, 0\n\t"
            "psq_st %[fa1], 40(%[p]), 0, 0"
            : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1), "+m"(buf)
            : [p]"b"(buf)
        );
        uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
        if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0,  r0);
            le_st32(vd + 4,  r1);
            le_st32(vd + 8,  r2);
            le_st32(vd + 12, r3);
            return;
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, FOP_ADD, 1, d, n, m));
}

void hot0_v_fsub4(Cpu *c, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[12] __attribute__((aligned(16)));
        hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0u);
        hot0_ppc_stage4_le(buf + 4, c->v[m].b, 0u);
        double fa0, fa1, fb0, fb1;
        __asm__ (
            "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
            "psq_l  %[fa1],  8(%[p]), 0, 0\n\t"
            "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
            "psq_l  %[fb1], 24(%[p]), 0, 0\n\t"
            "ps_sub %[fa0], %[fa0], %[fb0]\n\t"
            "ps_sub %[fa1], %[fa1], %[fb1]\n\t"
            "psq_st %[fa0], 32(%[p]), 0, 0\n\t"
            "psq_st %[fa1], 40(%[p]), 0, 0"
            : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1), "+m"(buf)
            : [p]"b"(buf)
        );
        uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
        if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0,  r0);
            le_st32(vd + 4,  r1);
            le_st32(vd + 8,  r2);
            le_st32(vd + 12, r3);
            return;
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, FOP_SUB, 1, d, n, m));
}

void hot0_v_fmul4(Cpu *c, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[12] __attribute__((aligned(16)));
        hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0u);
        hot0_ppc_stage4_le(buf + 4, c->v[m].b, 0u);
        double fa0, fa1, fb0, fb1;
        __asm__ (
            "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
            "psq_l  %[fa1],  8(%[p]), 0, 0\n\t"
            "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
            "psq_l  %[fb1], 24(%[p]), 0, 0\n\t"
            "ps_mul %[fa0], %[fa0], %[fb0]\n\t"
            "ps_mul %[fa1], %[fa1], %[fb1]\n\t"
            "psq_st %[fa0], 32(%[p]), 0, 0\n\t"
            "psq_st %[fa1], 40(%[p]), 0, 0"
            : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1), "+m"(buf)
            : [p]"b"(buf)
        );
        uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
        if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0,  r0);
            le_st32(vd + 4,  r1);
            le_st32(vd + 8,  r2);
            le_st32(vd + 12, r3);
            return;
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, FOP_MUL, 1, d, n, m));
}

void hot0_v_fadd2(Cpu *c, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[12] __attribute__((aligned(16)));
        hot0_ppc_stage2_le(buf + 0, c->v[n].b, 0u);
        hot0_ppc_stage2_le(buf + 4, c->v[m].b, 0u);
        double fa0, fb0;
        __asm__ (
            "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
            "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
            "ps_add %[fa0], %[fa0], %[fb0]\n\t"
            "psq_st %[fa0], 32(%[p]), 0, 0"
            : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), "+m"(buf)
            : [p]"b"(buf)
        );
        uint32_t r0 = buf[8], r1 = buf[9];
        if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0, r0);
            le_st32(vd + 4, r1);
            ((_hot_u32u *)vd)[2] = 0u;
            ((_hot_u32u *)vd)[3] = 0u;
            return;
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, FOP_ADD, 0, d, n, m));
}

void hot0_v_fsub2(Cpu *c, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[12] __attribute__((aligned(16)));
        hot0_ppc_stage2_le(buf + 0, c->v[n].b, 0u);
        hot0_ppc_stage2_le(buf + 4, c->v[m].b, 0u);
        double fa0, fb0;
        __asm__ (
            "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
            "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
            "ps_sub %[fa0], %[fa0], %[fb0]\n\t"
            "psq_st %[fa0], 32(%[p]), 0, 0"
            : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), "+m"(buf)
            : [p]"b"(buf)
        );
        uint32_t r0 = buf[8], r1 = buf[9];
        if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0, r0);
            le_st32(vd + 4, r1);
            ((_hot_u32u *)vd)[2] = 0u;
            ((_hot_u32u *)vd)[3] = 0u;
            return;
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, FOP_SUB, 0, d, n, m));
}

void hot0_v_fmul2(Cpu *c, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[12] __attribute__((aligned(16)));
        hot0_ppc_stage2_le(buf + 0, c->v[n].b, 0u);
        hot0_ppc_stage2_le(buf + 4, c->v[m].b, 0u);
        double fa0, fb0;
        __asm__ (
            "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
            "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
            "ps_mul %[fa0], %[fa0], %[fb0]\n\t"
            "psq_st %[fa0], 32(%[p]), 0, 0"
            : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), "+m"(buf)
            : [p]"b"(buf)
        );
        uint32_t r0 = buf[8], r1 = buf[9];
        if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0, r0);
            le_st32(vd + 4, r1);
            ((_hot_u32u *)vd)[2] = 0u;
            ((_hot_u32u *)vd)[3] = 0u;
            return;
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, FOP_MUL, 0, d, n, m));
}

static inline void hot0_v_fminmax4_impl(Cpu *c, int is_max, int d, int n, int m) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        const uint8_t *vn = c->v[n].b;
        const uint8_t *vm = c->v[m].b;
        uint32_t a0 = le_ld32(vn + 0),  b0 = le_ld32(vm + 0);
        uint32_t a1 = le_ld32(vn + 4),  b1 = le_ld32(vm + 4);
        uint32_t a2 = le_ld32(vn + 8),  b2 = le_ld32(vm + 8);
        uint32_t a3 = le_ld32(vn + 12), b3 = le_ld32(vm + 12);
        if (__builtin_expect(!(ps_nan4_check_swar(a0, a1, a2, a3) | ps_nan4_check_swar(b0, b1, b2, b3)), 1)) {
            uint32_t r0 = is_max ? (hot0_f32_ord_key(a0) >= hot0_f32_ord_key(b0) ? a0 : b0)
                                 : (hot0_f32_ord_key(a0) <= hot0_f32_ord_key(b0) ? a0 : b0);
            uint32_t r1 = is_max ? (hot0_f32_ord_key(a1) >= hot0_f32_ord_key(b1) ? a1 : b1)
                                 : (hot0_f32_ord_key(a1) <= hot0_f32_ord_key(b1) ? a1 : b1);
            uint32_t r2 = is_max ? (hot0_f32_ord_key(a2) >= hot0_f32_ord_key(b2) ? a2 : b2)
                                 : (hot0_f32_ord_key(a2) <= hot0_f32_ord_key(b2) ? a2 : b2);
            uint32_t r3 = is_max ? (hot0_f32_ord_key(a3) >= hot0_f32_ord_key(b3) ? a3 : b3)
                                 : (hot0_f32_ord_key(a3) <= hot0_f32_ord_key(b3) ? a3 : b3);
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
            le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
            return;
        }
    }
    TAIL_CALL(v_fop_s(c, is_max ? FOP_MAX : FOP_MIN, 1, d, n, m));
}

void hot0_v_fmin4(Cpu *c, int d, int n, int m) {
    hot0_v_fminmax4_impl(c, 0, d, n, m);
}

void hot0_v_fmax4(Cpu *c, int d, int n, int m) {
    hot0_v_fminmax4_impl(c, 1, d, n, m);
}

void hot0_v_frecps(Cpu *c, int Q, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[16] __attribute__((aligned(16)));
        buf[12] = 0x40000000u; // 2.0f
        buf[13] = 0x40000000u; // 2.0f
        if (Q) {
            hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0x80000000u);
            hot0_ppc_stage4_le(buf + 4, c->v[m].b, 0u);
            double fa0, fa1, fb0, fb1, fc;
            __asm__ (
                "psq_l   %[fa0],  0(%[p]), 0, 0\n\t"
                "psq_l   %[fa1],  8(%[p]), 0, 0\n\t"
                "psq_l   %[fb0], 16(%[p]), 0, 0\n\t"
                "psq_l   %[fb1], 24(%[p]), 0, 0\n\t"
                "psq_l   %[fc],  48(%[p]), 0, 0\n\t"
                "ps_madd %[fa0], %[fa0], %[fb0], %[fc]\n\t"
                "ps_madd %[fa1], %[fa1], %[fb1], %[fc]\n\t"
                "psq_st  %[fa0], 32(%[p]), 0, 0\n\t"
                "psq_st  %[fa1], 40(%[p]), 0, 0"
                : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1), [fc]"=&f"(fc), "+m"(buf)
                : [p]"b"(buf)
            );
            uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
            if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                return;
            }
        } else {
            hot0_ppc_stage2_le(buf + 0, c->v[n].b, 0x80000000u);
            hot0_ppc_stage2_le(buf + 4, c->v[m].b, 0u);
            double fa0, fb0, fc;
            __asm__ (
                "psq_l   %[fa0],  0(%[p]), 0, 0\n\t"
                "psq_l   %[fb0], 16(%[p]), 0, 0\n\t"
                "psq_l   %[fc],  48(%[p]), 0, 0\n\t"
                "ps_madd %[fa0], %[fa0], %[fb0], %[fc]\n\t"
                "psq_st  %[fa0], 32(%[p]), 0, 0"
                : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), [fc]"=&f"(fc), "+m"(buf)
                : [p]"b"(buf)
            );
            uint32_t r0 = buf[8], r1 = buf[9];
            if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                ((_hot_u32u *)vd)[2] = 0u;
                ((_hot_u32u *)vd)[3] = 0u;
                return;
            }
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, FOP_RECPS, Q, d, n, m));
}

void hot0_v_frsqrts(Cpu *c, int Q, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[16] __attribute__((aligned(16)));
        buf[12] = 0x40400000u; // 3.0f
        buf[13] = 0x40400000u; // 3.0f
        buf[14] = 0x3F000000u; // 0.5f
        buf[15] = 0x3F000000u; // 0.5f
        if (Q) {
            hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0x80000000u);
            hot0_ppc_stage4_le(buf + 4, c->v[m].b, 0u);
            double fa0, fa1, fb0, fb1, fc3, fh;
            __asm__ (
                "psq_l   %[fa0],  0(%[p]), 0, 0\n\t"
                "psq_l   %[fa1],  8(%[p]), 0, 0\n\t"
                "psq_l   %[fb0], 16(%[p]), 0, 0\n\t"
                "psq_l   %[fb1], 24(%[p]), 0, 0\n\t"
                "psq_l   %[fc3], 48(%[p]), 0, 0\n\t"
                "psq_l   %[fh],  56(%[p]), 0, 0\n\t"
                "ps_madd %[fa0], %[fa0], %[fb0], %[fc3]\n\t"
                "ps_madd %[fa1], %[fa1], %[fb1], %[fc3]\n\t"
                "ps_mul  %[fa0], %[fa0], %[fh]\n\t"
                "ps_mul  %[fa1], %[fa1], %[fh]\n\t"
                "psq_st  %[fa0], 32(%[p]), 0, 0\n\t"
                "psq_st  %[fa1], 40(%[p]), 0, 0"
                : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1),
                  [fc3]"=&f"(fc3), [fh]"=&f"(fh), "+m"(buf)
                : [p]"b"(buf)
            );
            uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
            if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                return;
            }
        } else {
            hot0_ppc_stage2_le(buf + 0, c->v[n].b, 0x80000000u);
            hot0_ppc_stage2_le(buf + 4, c->v[m].b, 0u);
            double fa0, fb0, fc3, fh;
            __asm__ (
                "psq_l   %[fa0],  0(%[p]), 0, 0\n\t"
                "psq_l   %[fb0], 16(%[p]), 0, 0\n\t"
                "psq_l   %[fc3], 48(%[p]), 0, 0\n\t"
                "psq_l   %[fh],  56(%[p]), 0, 0\n\t"
                "ps_madd %[fa0], %[fa0], %[fb0], %[fc3]\n\t"
                "ps_mul  %[fa0], %[fa0], %[fh]\n\t"
                "psq_st  %[fa0], 32(%[p]), 0, 0"
                : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), [fc3]"=&f"(fc3), [fh]"=&f"(fh), "+m"(buf)
                : [p]"b"(buf)
            );
            uint32_t r0 = buf[8], r1 = buf[9];
            if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                ((_hot_u32u *)vd)[2] = 0u;
                ((_hot_u32u *)vd)[3] = 0u;
                return;
            }
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, FOP_RSQRTS, Q, d, n, m));
}

void hot0_v_fidx_mul4(Cpu *c, int d, int n, int m, int idx) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[16] __attribute__((aligned(16)));
        buf[12] = le_ld32(c->v[m].b + (idx << 2));
        hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0u);
        double fa0, fa1, fel;
        __asm__ (
            "lfs      %[fel], 48(%[p])\n\t"
            "psq_l    %[fa0],  0(%[p]), 0, 0\n\t"
            "psq_l    %[fa1],  8(%[p]), 0, 0\n\t"
            "ps_muls0 %[fa0], %[fa0], %[fel]\n\t"
            "ps_muls0 %[fa1], %[fa1], %[fel]\n\t"
            "psq_st   %[fa0], 32(%[p]), 0, 0\n\t"
            "psq_st   %[fa1], 40(%[p]), 0, 0"
            : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fel]"=&f"(fel), "+m"(buf)
            : [p]"b"(buf)
        );
        uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
        if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0,  r0);
            le_st32(vd + 4,  r1);
            le_st32(vd + 8,  r2);
            le_st32(vd + 12, r3);
            return;
        }
    }
#endif
    TAIL_CALL(v_fidx_s(c, 9, 0, 1, d, n, m, idx));
}

void hot0_v_fidx_mla4(Cpu *c, int d, int n, int m, int idx) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[16] __attribute__((aligned(16)));
        buf[12] = le_ld32(c->v[m].b + (idx << 2));
        hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0u);
        hot0_ppc_stage4_le(buf + 4, c->v[d].b, 0u);
        double fa0, fa1, fc0, fc1, fel;
        __asm__ (
            "lfs       %[fel], 48(%[p])\n\t"
            "psq_l     %[fa0],  0(%[p]), 0, 0\n\t"
            "psq_l     %[fa1],  8(%[p]), 0, 0\n\t"
            "psq_l     %[fc0], 16(%[p]), 0, 0\n\t"
            "psq_l     %[fc1], 24(%[p]), 0, 0\n\t"
            "ps_madds0 %[fa0], %[fa0], %[fel], %[fc0]\n\t"
            "ps_madds0 %[fa1], %[fa1], %[fel], %[fc1]\n\t"
            "psq_st    %[fa0], 32(%[p]), 0, 0\n\t"
            "psq_st    %[fa1], 40(%[p]), 0, 0"
            : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1),
              [fc0]"=&f"(fc0), [fc1]"=&f"(fc1),
              [fel]"=&f"(fel), "+m"(buf)
            : [p]"b"(buf)
        );
        uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
        if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd + 0,  r0);
            le_st32(vd + 4,  r1);
            le_st32(vd + 8,  r2);
            le_st32(vd + 12, r3);
            return;
        }
    }
#endif
    TAIL_CALL(v_fidx_s(c, 1, 0, 1, d, n, m, idx));
}

void hot0_v_fop_s(Cpu *c, int op, int Q, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        if (op == FOP_ADD) {
            if (Q) { TAIL_CALL(hot0_v_fadd4(c, d, n, m)); }
            TAIL_CALL(hot0_v_fadd2(c, d, n, m));
        }
        if (op == FOP_SUB) {
            if (Q) { TAIL_CALL(hot0_v_fsub4(c, d, n, m)); }
            TAIL_CALL(hot0_v_fsub2(c, d, n, m));
        }
        if (op == FOP_MUL) {
            if (Q) { TAIL_CALL(hot0_v_fmul4(c, d, n, m)); }
            TAIL_CALL(hot0_v_fmul2(c, d, n, m));
        }
        if (op == FOP_SQRT) {
            TAIL_CALL(hot0_v_fsqrt_s(c, Q, d, n));
        }
        if (op == FOP_RECPS) {
            TAIL_CALL(hot0_v_frecps(c, Q, d, n, m));
        }
        if (op == FOP_RSQRTS) {
            TAIL_CALL(hot0_v_frsqrts(c, Q, d, n, m));
        }
        const uint8_t *vn = c->v[n].b;
        const uint8_t *vm = c->v[m].b;
        if (op == FOP_MAX || op == FOP_MIN || op == FOP_MAXNM || op == FOP_MINNM) {
            int is_max = (op == FOP_MAX || op == FOP_MAXNM);
            if (Q) {
                uint32_t a0 = le_ld32(vn + 0),  b0 = le_ld32(vm + 0);
                uint32_t a1 = le_ld32(vn + 4),  b1 = le_ld32(vm + 4);
                uint32_t a2 = le_ld32(vn + 8),  b2 = le_ld32(vm + 8);
                uint32_t a3 = le_ld32(vn + 12), b3 = le_ld32(vm + 12);
                if (__builtin_expect(!(ps_nan4_check_swar(a0, a1, a2, a3) | ps_nan4_check_swar(b0, b1, b2, b3)), 1)) {
                    uint32_t r0 = is_max ? (hot0_f32_ord_key(a0) >= hot0_f32_ord_key(b0) ? a0 : b0) : (hot0_f32_ord_key(a0) <= hot0_f32_ord_key(b0) ? a0 : b0);
                    uint32_t r1 = is_max ? (hot0_f32_ord_key(a1) >= hot0_f32_ord_key(b1) ? a1 : b1) : (hot0_f32_ord_key(a1) <= hot0_f32_ord_key(b1) ? a1 : b1);
                    uint32_t r2 = is_max ? (hot0_f32_ord_key(a2) >= hot0_f32_ord_key(b2) ? a2 : b2) : (hot0_f32_ord_key(a2) <= hot0_f32_ord_key(b2) ? a2 : b2);
                    uint32_t r3 = is_max ? (hot0_f32_ord_key(a3) >= hot0_f32_ord_key(b3) ? a3 : b3) : (hot0_f32_ord_key(a3) <= hot0_f32_ord_key(b3) ? a3 : b3);
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            } else {
                uint32_t a0 = le_ld32(vn + 0), b0 = le_ld32(vm + 0);
                uint32_t a1 = le_ld32(vn + 4), b1 = le_ld32(vm + 4);
                if (__builtin_expect(!(ps_nan2_check_swar(a0, a1) | ps_nan2_check_swar(b0, b1)), 1)) {
                    uint32_t r0 = is_max ? (hot0_f32_ord_key(a0) >= hot0_f32_ord_key(b0) ? a0 : b0) : (hot0_f32_ord_key(a0) <= hot0_f32_ord_key(b0) ? a0 : b0);
                    uint32_t r1 = is_max ? (hot0_f32_ord_key(a1) >= hot0_f32_ord_key(b1) ? a1 : b1) : (hot0_f32_ord_key(a1) <= hot0_f32_ord_key(b1) ? a1 : b1);
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((_hot_u32u *)vd)[2] = 0u;
                    ((_hot_u32u *)vd)[3] = 0u;
                    return;
                }
            }
        } else if (op == FOP_DIV) {
            uint32_t buf[12] __attribute__((aligned(16)));
            if (Q) {
                hot0_ppc_stage4_le(buf + 0, vn, 0u);
                hot0_ppc_stage4_le(buf + 4, vm, 0u);
                float f0, f1, f2, f3, g0, g1, g2, g3;
                __asm__ (
                    "lfs   %[f0],  0(%[p])\n\t"
                    "lfs   %[f1],  4(%[p])\n\t"
                    "lfs   %[f2],  8(%[p])\n\t"
                    "lfs   %[f3], 12(%[p])\n\t"
                    "lfs   %[g0], 16(%[p])\n\t"
                    "lfs   %[g1], 20(%[p])\n\t"
                    "lfs   %[g2], 24(%[p])\n\t"
                    "lfs   %[g3], 28(%[p])\n\t"
                    "fdivs %[f0], %[f0], %[g0]\n\t"
                    "fdivs %[f1], %[f1], %[g1]\n\t"
                    "fdivs %[f2], %[f2], %[g2]\n\t"
                    "fdivs %[f3], %[f3], %[g3]\n\t"
                    "stfs  %[f0], 32(%[p])\n\t"
                    "stfs  %[f1], 36(%[p])\n\t"
                    "stfs  %[f2], 40(%[p])\n\t"
                    "stfs  %[f3], 44(%[p])"
                    : [f0]"=&f"(f0), [f1]"=&f"(f1), [f2]"=&f"(f2), [f3]"=&f"(f3),
                      [g0]"=&f"(g0), [g1]"=&f"(g1), [g2]"=&f"(g2), [g3]"=&f"(g3),
                      "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
                if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            } else {
                hot0_ppc_stage2_le(buf + 0, vn, 0u);
                hot0_ppc_stage2_le(buf + 4, vm, 0u);
                float f0, f1, g0, g1;
                __asm__ (
                    "lfs   %[f0],  0(%[p])\n\t"
                    "lfs   %[f1],  4(%[p])\n\t"
                    "lfs   %[g0], 16(%[p])\n\t"
                    "lfs   %[g1], 20(%[p])\n\t"
                    "fdivs %[f0], %[f0], %[g0]\n\t"
                    "fdivs %[f1], %[f1], %[g1]\n\t"
                    "stfs  %[f0], 32(%[p])\n\t"
                    "stfs  %[f1], 36(%[p])"
                    : [f0]"=&f"(f0), [f1]"=&f"(f1), [g0]"=&f"(g0), [g1]"=&f"(g1), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9];
                if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((_hot_u32u *)vd)[2] = 0u;
                    ((_hot_u32u *)vd)[3] = 0u;
                    return;
                }
            }
        }
    }
#endif
    TAIL_CALL(v_fop_s(c, op, Q, d, n, m));
}

void hot0_v_fma_s(Cpu *c, int sub, int Q, int d, int n, int m) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[16] __attribute__((aligned(16)));
        uint32_t sgn = sub ? 0x80000000u : 0u;
        if (Q) {
            hot0_ppc_stage4_le(buf + 0, c->v[n].b, sgn);
            hot0_ppc_stage4_le(buf + 4, c->v[m].b, 0u);
            hot0_ppc_stage4_le(buf + 8, c->v[d].b, 0u);
            double fa0, fa1, fb0, fb1, fc0, fc1;
            __asm__ (
                "psq_l   %[fa0],  0(%[p]), 0, 0\n\t"
                "psq_l   %[fa1],  8(%[p]), 0, 0\n\t"
                "psq_l   %[fb0], 16(%[p]), 0, 0\n\t"
                "psq_l   %[fb1], 24(%[p]), 0, 0\n\t"
                "psq_l   %[fc0], 32(%[p]), 0, 0\n\t"
                "psq_l   %[fc1], 40(%[p]), 0, 0\n\t"
                "ps_madd %[fa0], %[fa0], %[fb0], %[fc0]\n\t"
                "ps_madd %[fa1], %[fa1], %[fb1], %[fc1]\n\t"
                "psq_st  %[fa0], 48(%[p]), 0, 0\n\t"
                "psq_st  %[fa1], 56(%[p]), 0, 0"
                : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1),
                  [fb0]"=&f"(fb0), [fb1]"=&f"(fb1),
                  [fc0]"=&f"(fc0), [fc1]"=&f"(fc1),
                  "+m"(buf)
                : [p]"b"(buf)
            );
            uint32_t r0 = buf[12], r1 = buf[13], r2 = buf[14], r3 = buf[15];
            if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                return;
            }
        } else {
            hot0_ppc_stage2_le(buf + 0, c->v[n].b, sgn);
            hot0_ppc_stage2_le(buf + 4, c->v[m].b, 0u);
            hot0_ppc_stage2_le(buf + 8, c->v[d].b, 0u);
            double fa0, fb0, fc0;
            __asm__ (
                "psq_l   %[fa0],  0(%[p]), 0, 0\n\t"
                "psq_l   %[fb0], 16(%[p]), 0, 0\n\t"
                "psq_l   %[fc0], 32(%[p]), 0, 0\n\t"
                "ps_madd %[fa0], %[fa0], %[fb0], %[fc0]\n\t"
                "psq_st  %[fa0], 48(%[p]), 0, 0"
                : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), [fc0]"=&f"(fc0), "+m"(buf)
                : [p]"b"(buf)
            );
            uint32_t r0 = buf[12], r1 = buf[13];
            if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                ((_hot_u32u *)vd)[2] = 0u;
                ((_hot_u32u *)vd)[3] = 0u;
                return;
            }
        }
    }
#endif
    TAIL_CALL(v_fma_s(c, sub, Q, d, n, m));
}

void hot0_v_fidx_s(Cpu *c, int opc, int u, int Q, int d, int n, int m, int idx) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        uint32_t buf[16] __attribute__((aligned(16)));
        uint32_t sel = le_ld32(c->v[m].b + (idx << 2));
        if (opc == 9) {
            buf[12] = sel;
            if (Q) {
                hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0u);
                double fa0, fa1, fel;
                __asm__ (
                    "lfs      %[fel], 48(%[p])\n\t"
                    "psq_l    %[fa0],  0(%[p]), 0, 0\n\t"
                    "psq_l    %[fa1],  8(%[p]), 0, 0\n\t"
                    "ps_muls0 %[fa0], %[fa0], %[fel]\n\t"
                    "ps_muls0 %[fa1], %[fa1], %[fel]\n\t"
                    "psq_st   %[fa0], 32(%[p]), 0, 0\n\t"
                    "psq_st   %[fa1], 40(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fel]"=&f"(fel), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
                if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            } else {
                hot0_ppc_stage2_le(buf + 0, c->v[n].b, 0u);
                double fa0, fel;
                __asm__ (
                    "lfs      %[fel], 48(%[p])\n\t"
                    "psq_l    %[fa0],  0(%[p]), 0, 0\n\t"
                    "ps_muls0 %[fa0], %[fa0], %[fel]\n\t"
                    "psq_st   %[fa0], 32(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fel]"=&f"(fel), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9];
                if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((_hot_u32u *)vd)[2] = 0u;
                    ((_hot_u32u *)vd)[3] = 0u;
                    return;
                }
            }
        } else {
            if (opc != 1) sel ^= 0x80000000u;
            buf[12] = sel;
            if (Q) {
                hot0_ppc_stage4_le(buf + 0, c->v[n].b, 0u);
                hot0_ppc_stage4_le(buf + 4, c->v[d].b, 0u);
                double fa0, fa1, fc0, fc1, fel;
                __asm__ (
                    "lfs       %[fel], 48(%[p])\n\t"
                    "psq_l     %[fa0],  0(%[p]), 0, 0\n\t"
                    "psq_l     %[fa1],  8(%[p]), 0, 0\n\t"
                    "psq_l     %[fc0], 16(%[p]), 0, 0\n\t"
                    "psq_l     %[fc1], 24(%[p]), 0, 0\n\t"
                    "ps_madds0 %[fa0], %[fa0], %[fel], %[fc0]\n\t"
                    "ps_madds0 %[fa1], %[fa1], %[fel], %[fc1]\n\t"
                    "psq_st    %[fa0], 32(%[p]), 0, 0\n\t"
                    "psq_st    %[fa1], 40(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1),
                      [fc0]"=&f"(fc0), [fc1]"=&f"(fc1),
                      [fel]"=&f"(fel), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
                if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            } else {
                hot0_ppc_stage2_le(buf + 0, c->v[n].b, 0u);
                hot0_ppc_stage2_le(buf + 4, c->v[d].b, 0u);
                double fa0, fc0, fel;
                __asm__ (
                    "lfs       %[fel], 48(%[p])\n\t"
                    "psq_l     %[fa0],  0(%[p]), 0, 0\n\t"
                    "psq_l     %[fc0], 16(%[p]), 0, 0\n\t"
                    "ps_madds0 %[fa0], %[fa0], %[fel], %[fc0]\n\t"
                    "psq_st    %[fa0], 32(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fc0]"=&f"(fc0), [fel]"=&f"(fel), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9];
                if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((_hot_u32u *)vd)[2] = 0u;
                    ((_hot_u32u *)vd)[3] = 0u;
                    return;
                }
            }
        }
    }
#endif
    TAIL_CALL(v_fidx_s(c, opc, u, Q, d, n, m, idx));
}

void hot0_v_fpair_s(Cpu *c, int op, int Q, int d, int n, int m) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        const uint8_t *vn = c->v[n].b;
        const uint8_t *vm = c->v[m].b;
        if (op == FOP_ADD) {
#ifdef __WIIU__
            uint32_t buf[12] __attribute__((aligned(16)));
            if (!Q) {
                hot0_ppc_stage2_le(buf + 0, vn, 0u);
                hot0_ppc_stage2_le(buf + 2, vm, 0u);
                double fa, fb, t0, t1;
                __asm__ (
                    "psq_l      %[fa], 0(%[p]), 0, 0\n\t"
                    "psq_l      %[fb], 8(%[p]), 0, 0\n\t"
                    "ps_merge00 %[t0], %[fa], %[fb]\n\t"
                    "ps_merge11 %[t1], %[fa], %[fb]\n\t"
                    "ps_add     %[t0], %[t0], %[t1]\n\t"
                    "psq_st     %[t0], 16(%[p]), 0, 0"
                    : [fa]"=&f"(fa), [fb]"=&f"(fb), [t0]"=&f"(t0), [t1]"=&f"(t1), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[4], r1 = buf[5];
                if (__builtin_expect(!ps_nan2_check_swar(r0, r1), 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((_hot_u32u *)vd)[2] = 0u;
                    ((_hot_u32u *)vd)[3] = 0u;
                    return;
                }
            } else {
                hot0_ppc_stage4_le(buf + 0, vn, 0u);
                hot0_ppc_stage4_le(buf + 4, vm, 0u);
                double fa0, fa1, fb0, fb1, t0, t1, t2, t3;
                __asm__ (
                    "psq_l      %[fa0],  0(%[p]), 0, 0\n\t"
                    "psq_l      %[fa1],  8(%[p]), 0, 0\n\t"
                    "psq_l      %[fb0], 16(%[p]), 0, 0\n\t"
                    "psq_l      %[fb1], 24(%[p]), 0, 0\n\t"
                    "ps_merge00 %[t0], %[fa0], %[fa1]\n\t"
                    "ps_merge11 %[t1], %[fa0], %[fa1]\n\t"
                    "ps_add     %[t0], %[t0], %[t1]\n\t"
                    "ps_merge00 %[t2], %[fb0], %[fb1]\n\t"
                    "ps_merge11 %[t3], %[fb0], %[fb1]\n\t"
                    "ps_add     %[t2], %[t2], %[t3]\n\t"
                    "psq_st     %[t0], 32(%[p]), 0, 0\n\t"
                    "psq_st     %[t2], 40(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1),
                      [t0]"=&f"(t0), [t1]"=&f"(t1), [t2]"=&f"(t2), [t3]"=&f"(t3), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
                if (__builtin_expect(!ps_nan4_check_swar(r0, r1, r2, r3), 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            }
#endif
        } else if (op == FOP_MAX || op == FOP_MIN || op == FOP_MAXNM || op == FOP_MINNM) {
            int is_max = (op == FOP_MAX || op == FOP_MAXNM);
            if (!Q) {
                uint32_t a0 = le_ld32(vn + 0), a1 = le_ld32(vn + 4);
                uint32_t b0 = le_ld32(vm + 0), b1 = le_ld32(vm + 4);
                if (__builtin_expect(!ps_nan4_check_swar(a0, a1, b0, b1), 1)) {
                    uint32_t r0 = is_max ? (hot0_f32_ord_key(a0) >= hot0_f32_ord_key(a1) ? a0 : a1)
                                         : (hot0_f32_ord_key(a0) <= hot0_f32_ord_key(a1) ? a0 : a1);
                    uint32_t r1 = is_max ? (hot0_f32_ord_key(b0) >= hot0_f32_ord_key(b1) ? b0 : b1)
                                         : (hot0_f32_ord_key(b0) <= hot0_f32_ord_key(b1) ? b0 : b1);
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((_hot_u32u *)vd)[2] = 0u;
                    ((_hot_u32u *)vd)[3] = 0u;
                    return;
                }
            } else {
                uint32_t a0 = le_ld32(vn + 0), a1 = le_ld32(vn + 4), a2 = le_ld32(vn + 8), a3 = le_ld32(vn + 12);
                uint32_t b0 = le_ld32(vm + 0), b1 = le_ld32(vm + 4), b2 = le_ld32(vm + 8), b3 = le_ld32(vm + 12);
                if (__builtin_expect(!(ps_nan4_check_swar(a0, a1, a2, a3) | ps_nan4_check_swar(b0, b1, b2, b3)), 1)) {
                    uint32_t r0 = is_max ? (hot0_f32_ord_key(a0) >= hot0_f32_ord_key(a1) ? a0 : a1)
                                         : (hot0_f32_ord_key(a0) <= hot0_f32_ord_key(a1) ? a0 : a1);
                    uint32_t r1 = is_max ? (hot0_f32_ord_key(a2) >= hot0_f32_ord_key(a3) ? a2 : a3)
                                         : (hot0_f32_ord_key(a2) <= hot0_f32_ord_key(a3) ? a2 : a3);
                    uint32_t r2 = is_max ? (hot0_f32_ord_key(b0) >= hot0_f32_ord_key(b1) ? b0 : b1)
                                         : (hot0_f32_ord_key(b0) <= hot0_f32_ord_key(b1) ? b0 : b1);
                    uint32_t r3 = is_max ? (hot0_f32_ord_key(b2) >= hot0_f32_ord_key(b3) ? b2 : b3)
                                         : (hot0_f32_ord_key(b2) <= hot0_f32_ord_key(b3) ? b2 : b3);
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            }
        }
    }
    TAIL_CALL(v_fpair_s(c, op, Q, d, n, m));
}

static inline uint32_t hot0_fcmp_lane(int cop, int swap, uint32_t ua, uint32_t ub) {
    if (swap) { uint32_t t = ua; ua = ub; ub = t; }
    uint32_t ma = ua & 0x7FFFFFFFu;
    uint32_t mb = ub & 0x7FFFFFFFu;
    if (__builtin_expect(ma > 0x7F800000u || mb > 0x7F800000u, 0)) return 0u;
    if (cop >= 3) { ua = ma; ub = mb; }
    if (ma == 0u) ua = 0u;
    if (mb == 0u) ub = 0u;
    int32_t ka = hot0_f32_ord_key(ua);
    int32_t kb = hot0_f32_ord_key(ub);
    int ok = (cop == 0) ? (ka == kb) : (cop == 1 || cop == 3) ? (ka >= kb) : (ka > kb);
    return ok ? 0xFFFFFFFFu : 0u;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("Os")))
#endif
void hot0_v_fcmp_s(Cpu *c, int cop, int swap, int Q, int d, int n, int m) {
    if (__builtin_expect((c->fpcr & FPCR_FZ_FAST_GUARD) == 0ull, 1)) {
        const uint8_t *vn = c->v[n].b;
        const uint8_t *vm = (m < 0) ? NULL : c->v[m].b;
        uint32_t r0 = hot0_fcmp_lane(cop, swap, le_ld32(vn + 0), vm ? le_ld32(vm + 0) : 0u);
        uint32_t r1 = hot0_fcmp_lane(cop, swap, le_ld32(vn + 4), vm ? le_ld32(vm + 4) : 0u);
        uint32_t r2 = 0u, r3 = 0u;
        if (Q) {
            r2 = hot0_fcmp_lane(cop, swap, le_ld32(vn + 8),  vm ? le_ld32(vm + 8)  : 0u);
            r3 = hot0_fcmp_lane(cop, swap, le_ld32(vn + 12), vm ? le_ld32(vm + 12) : 0u);
        }
        _hot_u32u *dst = (_hot_u32u *)c->v[d].b;
        dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
        return;
    }
    TAIL_CALL(v_fcmp_s(c, cop, swap, Q, d, n, m));
}

void hot0_v_faux_s(Cpu *c, int op, int Q, int d, int n) {
#ifdef __WIIU__
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        const uint8_t *vn = c->v[n].b;
        uint32_t buf[8] __attribute__((aligned(16)));
        if (op == VFAUX_RECPE) {
            uint32_t u0 = le_ld32(vn + 0), u1 = le_ld32(vn + 4);
            if (Q) {
                uint32_t u2 = le_ld32(vn + 8), u3 = le_ld32(vn + 12);
                if (__builtin_expect(((u0 & 0x7FFFFFFFu) - 0x00800000u) < 0x7E000000u &&
                                     ((u1 & 0x7FFFFFFFu) - 0x00800000u) < 0x7E000000u &&
                                     ((u2 & 0x7FFFFFFFu) - 0x00800000u) < 0x7E000000u &&
                                     ((u3 & 0x7FFFFFFFu) - 0x00800000u) < 0x7E000000u, 1)) {
                    buf[0] = u0; buf[1] = u1; buf[2] = u2; buf[3] = u3;
                    double f0, f1;
                    __asm__ (
                        "psq_l  %[f0],  0(%[p]), 0, 0\n\t"
                        "psq_l  %[f1],  8(%[p]), 0, 0\n\t"
                        "ps_res %[f0], %[f0]\n\t"
                        "ps_res %[f1], %[f1]\n\t"
                        "psq_st %[f0], 16(%[p]), 0, 0\n\t"
                        "psq_st %[f1], 24(%[p]), 0, 0"
                        : [f0]"=&f"(f0), [f1]"=&f"(f1), "+m"(buf)
                        : [p]"b"(buf)
                    );
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  buf[4]); le_st32(vd + 4,  buf[5]);
                    le_st32(vd + 8,  buf[6]); le_st32(vd + 12, buf[7]);
                    return;
                }
            } else if (__builtin_expect(((u0 & 0x7FFFFFFFu) - 0x00800000u) < 0x7E000000u &&
                                        ((u1 & 0x7FFFFFFFu) - 0x00800000u) < 0x7E000000u, 1)) {
                buf[0] = u0; buf[1] = u1;
                double f0;
                __asm__ (
                    "psq_l  %[f0],  0(%[p]), 0, 0\n\t"
                    "ps_res %[f0], %[f0]\n\t"
                    "psq_st %[f0], 16(%[p]), 0, 0"
                    : [f0]"=&f"(f0), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0, buf[4]); le_st32(vd + 4, buf[5]);
                ((_hot_u32u *)vd)[2] = 0u;
                ((_hot_u32u *)vd)[3] = 0u;
                return;
            }
        } else if (op == VFAUX_RSQRTE) {
            uint32_t u0 = le_ld32(vn + 0), u1 = le_ld32(vn + 4);
            if (Q) {
                uint32_t u2 = le_ld32(vn + 8), u3 = le_ld32(vn + 12);
                if (__builtin_expect((u0 - 0x00800000u) < 0x7F000000u &&
                                     (u1 - 0x00800000u) < 0x7F000000u &&
                                     (u2 - 0x00800000u) < 0x7F000000u &&
                                     (u3 - 0x00800000u) < 0x7F000000u, 1)) {
                    buf[0] = u0; buf[1] = u1; buf[2] = u2; buf[3] = u3;
                    double f0, f1;
                    __asm__ (
                        "psq_l     %[f0],  0(%[p]), 0, 0\n\t"
                        "psq_l     %[f1],  8(%[p]), 0, 0\n\t"
                        "ps_rsqrte %[f0], %[f0]\n\t"
                        "ps_rsqrte %[f1], %[f1]\n\t"
                        "psq_st    %[f0], 16(%[p]), 0, 0\n\t"
                        "psq_st    %[f1], 24(%[p]), 0, 0"
                        : [f0]"=&f"(f0), [f1]"=&f"(f1), "+m"(buf)
                        : [p]"b"(buf)
                    );
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  buf[4]); le_st32(vd + 4,  buf[5]);
                    le_st32(vd + 8,  buf[6]); le_st32(vd + 12, buf[7]);
                    return;
                }
            } else if (__builtin_expect((u0 - 0x00800000u) < 0x7F000000u &&
                                        (u1 - 0x00800000u) < 0x7F000000u, 1)) {
                buf[0] = u0; buf[1] = u1;
                double f0;
                __asm__ (
                    "psq_l     %[f0],  0(%[p]), 0, 0\n\t"
                    "ps_rsqrte %[f0], %[f0]\n\t"
                    "psq_st    %[f0], 16(%[p]), 0, 0"
                    : [f0]"=&f"(f0), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0, buf[4]); le_st32(vd + 4, buf[5]);
                ((_hot_u32u *)vd)[2] = 0u;
                ((_hot_u32u *)vd)[3] = 0u;
                return;
            }
        }
    }
#endif
    TAIL_CALL(v_faux_s(c, op, Q, d, n));
}

void hot0_sv_tbl(Cpu *c, int Q, int len, int tbx, int d, int n, int m) {
    if (__builtin_expect(len == 0 && tbx == 0, 1)) {
        uint8_t tab[16];
        uint8_t idx[16];
        int nb = Q ? 16 : 8;
        memcpy(tab, c->v[n].b, 16);
        memcpy(idx, c->v[m].b, (size_t)nb);
        uint8_t *dst = c->v[d].b;
        for (int i = 0; i < nb; i++) {
            unsigned k = idx[i];
            dst[i] = (k < 16u) ? tab[k] : 0u;
        }
        if (!Q) {
            ((_hot_u32u *)dst)[2] = 0u;
            ((_hot_u32u *)dst)[3] = 0u;
        }
        return;
    }
    TAIL_CALL(sv_tbl(c, Q, len, tbx, d, n, m));
}

// ============================================================================
// L2-local fast minimax sinf/cosf/acosf (<= 2 ULP, < 1.2 KiB in Core 1 L2!)
// Eliminates jumps to slow newlib libm.a at 4.6 MiB outside Core 1's 2 MiB L2.
// ============================================================================

static inline float hot0_fast_qnan_f32(void) {
    uint32_t u = 0x7FC00000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static inline float hot0_fast_copysign_mag_f32(float mag, float sign_src) {
    uint32_t um, us;
    memcpy(&um, &mag, 4);
    memcpy(&us, &sign_src, 4);
    um = (um & 0x7FFFFFFFu) | (us & 0x80000000u);
    float r;
    memcpy(&r, &um, 4);
    return r;
}

static inline float hot0_fast_sqrtf_pos(float z) {
#ifdef __WIIU__
    double zd = (double)z;
    double y;
    __asm__("frsqrte %0, %1" : "=f"(y) : "f"(zd));
    double hz = 0.5 * zd;
    y = y * (1.5 - hz * y * y);
    y = y * (1.5 - hz * y * y);
    y = y * (1.5 - hz * y * y);
    return (float)(zd * y);
#else
    return sqrtf(z);
#endif
}

static inline int32_t hot0_fast_trig_reduce(float x, float *out_r) {
    const double INV_PIO2 =  6.36619772367581382e-01;
    const double PIO2_HI  =  1.57079632673412561e+00;
    const double PIO2_LO  =  6.07710050650619225e-11;
    double xd = (double)x;
    double fn = xd * INV_PIO2;
    int32_t k = (int32_t)((fn >= 0.0) ? (fn + 0.5) : (fn - 0.5));
    double kd = (double)k;
    double rd = (xd - kd * PIO2_HI) - kd * PIO2_LO;
    *out_r = (float)rd;
    return k;
}

static inline float hot0_fast_sin_poly(float r, float r2) {
    const float S1 = -1.666666664e-01f;
    const float S2 =  8.333329309e-03f;
    const float S3 = -1.983931326e-04f;
    const float S4 =  2.718128930e-06f;
    float p = S1 + r2 * (S2 + r2 * (S3 + r2 * S4));
    return r + (r * r2) * p;
}

static inline float hot0_fast_cos_poly(float r2) {
    const float C1 =  4.166666662e-02f;
    const float C2 = -1.388888348e-03f;
    const float C3 =  2.479945481e-05f;
    const float C4 = -2.720535733e-07f;
    float p = C1 + r2 * (C2 + r2 * (C3 + r2 * C4));
    return (1.0f - 0.5f * r2) + (r2 * r2) * p;
}

static inline float hot0_fast_asin_poly(float x, float z) {
    const float P0 =  1.666666001e-01f;
    const float P1 =  7.500503129e-02f;
    const float P2 =  4.451711503e-02f;
    const float P3 =  3.180671002e-02f;
    const float P4 =  1.444144626e-02f;
    const float P5 =  3.751350529e-02f;
    float p = P0 + z * (P1 + z * (P2 + z * (P3 + z * (P4 + z * P5))));
    return x + (x * z) * p;
}

float hot0_fast_sinf(float x) {
    if (x == 0.0f) return x;
    if (__builtin_expect(fabsf(x) < 1048576.0f, 1)) {
        float r;
        int32_t k = hot0_fast_trig_reduce(x, &r);
        float r2 = r * r;
        float y = (k & 1) ? hot0_fast_cos_poly(r2) : hot0_fast_sin_poly(r, r2);
        return (k & 2) ? -y : y;
    }
    uint32_t ux;
    memcpy(&ux, &x, 4);
    if ((ux & 0x7F800000u) == 0x7F800000u) return hot0_fast_qnan_f32();
    return sinf(x);
}

float hot0_fast_cosf(float x) {
    if (x == 0.0f) return 1.0f;
    if (__builtin_expect(fabsf(x) < 1048576.0f, 1)) {
        float r;
        int32_t k = hot0_fast_trig_reduce(x, &r);
        float r2 = r * r;
        float y = (k & 1) ? hot0_fast_sin_poly(r, r2) : hot0_fast_cos_poly(r2);
        return ((k + 1) & 2) ? -y : y;
    }
    uint32_t ux;
    memcpy(&ux, &x, 4);
    if ((ux & 0x7F800000u) == 0x7F800000u) return hot0_fast_qnan_f32();
    return cosf(x);
}

static inline float hot0_fast_tan_poly(float r, float r2) {
    static const float k_tan_c[7] = {
        3.333334976e-01f,
        1.333266323e-01f,
        5.405992924e-02f,
        2.128209644e-02f,
        1.083611557e-02f,
        8.908531359e-05f,
        4.376521099e-03f,
    };
    const float *c = k_tan_c;
    float p = c[0] + r2 * (c[1] + r2 * (c[2] + r2 * (c[3] + r2 * (c[4] + r2 * (c[5] + r2 * c[6])))));
    return r + (r * r2) * p;
}

static __attribute__((noinline)) float hot0_fast_tanf_large_cold(float x) {
    uint32_t ux;
    memcpy(&ux, &x, 4);
    if ((ux & 0x7F800000u) == 0x7F800000u) return hot0_fast_qnan_f32();
    return tanf(x);
}

float hot0_fast_tanf(float x) {
    float ax = fabsf(x);
    if (__builtin_expect(ax < 0.7853981f, 1)) {
        return hot0_fast_tan_poly(x, x * x);
    }
    if (__builtin_expect(ax < 1048576.0f, 1)) {
        float r;
        int32_t k = hot0_fast_trig_reduce(x, &r);
        float y = hot0_fast_tan_poly(r, r * r);
        return (k & 1) ? (-1.0f / y) : y;
    }
    return hot0_fast_tanf_large_cold(x);
}

float hot0_fast_acosf(float x) {
    float ax = fabsf(x);
    if (__builtin_expect(!(ax <= 1.0f), 0)) {
        return hot0_fast_qnan_f32();
    }
    if (ax <= 0.5f) {
        float y = hot0_fast_asin_poly(ax, ax * ax);
        float sy = hot0_fast_copysign_mag_f32(y, x);
        return (float)(1.57079632679489661923 - (double)sy);
    }
    float z = 0.5f * (1.0f - ax);
    float s = (z > 0.0f) ? hot0_fast_sqrtf_pos(z) : 0.0f;
    float p = hot0_fast_asin_poly(s, z);
    if (x >= 0.0f) {
        return 2.0f * p;
    }
    return (float)(3.14159265358979323846 - 2.0 * (double)p);
}
'''


def emit_hot0_helper_files(outdir, part_name, rtcache_targets, rtcache_got_targets=None):
    """Emit <part>_rtcache.h, <part>_rtcache.c (B1 static call + GOT-PLT cache & B3 local blr/IC), and <part>_ps.c (B2)."""
    sorted_t = sorted(rtcache_targets)
    sorted_g = sorted(rtcache_got_targets or ())
    part_sym = re.sub(r'[^A-Za-z0-9_]', '_', part_name)

    # 1. Header: <part>_rtcache.h (part-prefixed symbols avoid any static-link collision across shards)
    hdr = io.StringIO()
    hdr.write('#pragma once\n')
    hdr.write('#include <stdint.h>\n')
    hdr.write('#include "cpu.h"\n\n')
    hdr.write('typedef struct HotIC {\n')
    hdr.write('    uint32_t pc;\n')
    hdr.write('    GuestFn  fn;\n')
    hdr.write('} HotIC;\n\n')
    hdr.write(f'void {part_sym}_blr(Cpu *c, uint32_t tgt32);\n')
    hdr.write(f'void {part_sym}_blr_ic(Cpu *c, uint32_t tgt32, HotIC *ic);\n')
    if part_sym != 'hot0':
        hdr.write(f'#define hot0_blr    {part_sym}_blr\n')
        hdr.write(f'#define hot0_blr_ic {part_sym}_blr_ic\n')
    hdr.write('\n')
    for t in sorted_t:
        hdr.write(f'void _{part_sym}_tc_{t:08x}(Cpu *c);\n')
        hdr.write(f'#define _tc_{t:08x} _{part_sym}_tc_{t:08x}\n')
    for g in sorted_g:
        hdr.write(f'void _{part_sym}_tc_got_{g:08x}(Cpu *c);\n')
        hdr.write(f'#define _tc_got_{g:08x} _{part_sym}_tc_got_{g:08x}\n')
    write_if_changed(os.path.join(outdir, f'{part_name}_rtcache.h'), hdr.getvalue())

    # 2. Implementation: <part>_rtcache.c
    no_rtcache_checks = ''.join(f'           tgt32 != 0x{va:x}u &&\n' for va in sorted(NO_RTCACHE_VAS))
    src = io.StringIO()
    src.write(f'''// Local static rt_call/rt_tail pointer cache (B1) + local 2-way dcache BLR / write-once IC (B3) for {part_name}.
// Eliminates .fimport_<rt_module> trampoline hops & dcache probes for cross-RPL/HLE/indirect calls.
#include <stddef.h>
#include <stdint.h>
#include "cpu.h"
#include "guest_mem.h"
#include "kernel.h"
#include "rt.h"
#include "simd.h"
#include "{part_name}_rtcache.h"

extern GuestFn rt_resolve_fn(Cpu *c, uint32_t pc);

// Sentinel cached in {part_sym}_tc_slots[idx] when rt_resolve_fn(c, pc) returns NULL
// (Cold bc_vm target or non-fast-cacheable HLE). Avoids repeating cross-RPL rt_resolve_fn()
// lookups on every subsequent cold call while keeping runtime .def imports unchanged (rt_tail).
#define BC_COLD_SENTINEL ((GuestFn)(uintptr_t)1u)

static inline GuestFn {part_sym}_dcache_lookup(Cpu *c, uint32_t a32) {{
    if (__builtin_expect(a32 != 0u, 1)) {{
#if CPU_HAS_INLINE_DCACHE
        CpuDcacheSlot *slot = cpu_dcache_slot(c);
        DispatchCacheEntry *dc = (DispatchCacheEntry *)slot->dcache;
        uint32_t mask = slot->dcache_mask;
        if (__builtin_expect(dc == NULL, 0)) {{
            KThread *kt = (KThread *)c->thread;
            if (__builtin_expect(kt == NULL || kt->dcache == NULL, 0)) {{
                return NULL;
            }}
            dc = kt->dcache;
            mask = kt->dcache_mask;
            slot->dcache = dc;
            slot->dcache_mask = mask;
        }}
        uint32_t h = dcache_hash(a32, mask);
        DispatchCacheEntry *e = &dc[h];
        if (__builtin_expect(e[0].addr == a32, 1)) {{
            return e[0].fn;
        }}
        if (__builtin_expect(e[1].addr == a32, 1)) {{
            return e[1].fn;
        }}
#else
        KThread *kt = (KThread *)c->thread;
        if (__builtin_expect(kt != NULL && kt->dcache != NULL, 1)) {{
            uint32_t h = dcache_hash(a32, kt->dcache_mask);
            DispatchCacheEntry *e = &kt->dcache[h];
            if (__builtin_expect(e[0].addr == a32, 1)) {{
                return e[0].fn;
            }}
            if (__builtin_expect(e[1].addr == a32, 1)) {{
                return e[1].fn;
            }}
        }}
#endif
    }}
    return NULL;
}}

static inline void {part_sym}_dcache_insert(Cpu *c, uint32_t a32, GuestFn fn) {{
    if (__builtin_expect(a32 == 0u || fn == NULL, 0)) {{
        return;
    }}
#if CPU_HAS_INLINE_DCACHE
    CpuDcacheSlot *slot = cpu_dcache_slot(c);
    DispatchCacheEntry *dc = (DispatchCacheEntry *)slot->dcache;
    uint32_t mask = slot->dcache_mask;
    if (__builtin_expect(dc == NULL, 0)) {{
        KThread *kt = (KThread *)c->thread;
        if (__builtin_expect(kt == NULL || kt->dcache == NULL, 0)) {{
            return;
        }}
        dc = kt->dcache;
        mask = kt->dcache_mask;
        slot->dcache = dc;
        slot->dcache_mask = mask;
    }}
#else
    KThread *kt = (KThread *)c->thread;
    if (__builtin_expect(kt == NULL || kt->dcache == NULL, 0)) {{
        return;
    }}
    DispatchCacheEntry *dc = kt->dcache;
    uint32_t mask = kt->dcache_mask;
#endif
    uint32_t h = dcache_hash(a32, mask);
    DispatchCacheEntry *e = &dc[h];
    if (e[0].addr == 0u || e[0].addr == a32) {{
        e[0].fn = fn;
        __asm__ volatile("" ::: "memory");
        e[0].addr = a32;
    }} else if (e[1].addr == 0u || e[1].addr == a32) {{
        e[1].fn = fn;
        __asm__ volatile("" ::: "memory");
        e[1].addr = a32;
    }} else {{
        e[1].fn = e[0].fn;
        __asm__ volatile("" ::: "memory");
        e[1].addr = e[0].addr;
        e[0].fn = fn;
        __asm__ volatile("" ::: "memory");
        e[0].addr = a32;
    }}
}}

static inline int {part_sym}_ic_cacheable(uint32_t tgt32) {{
    return tgt32 > 1u &&
{no_rtcache_checks}           tgt32 < 0x10000000u;
}}

static inline int {part_sym}_cas32_0_to_1(volatile uint32_t *ptr) {{
#ifdef __WIIU__
    uint32_t old, ok = 0u, one = 1u;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\\n\\t"
        "   cmpwi  %0, 0\\n\\t"
        "   bne-   2f\\n\\t"
        "   stwcx. %3, 0, %2\\n\\t"
        "   bne-   1b\\n\\t"
        "   li     %1, 1\\n"
        "2:"
        : "=&r"(old), "+r"(ok)
        : "r"(ptr), "r"(one)
        : "cr0", "memory"
    );
    return (int)ok;
#else
    uint32_t expected = 0u;
    return __atomic_compare_exchange_n(ptr, &expected, 1u, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
#endif
}}

static void __attribute__((noinline, cold)) {part_sym}_ic_slow(Cpu *c, uint32_t tgt32, HotIC *ic, GuestFn f) {{
    if (!f && {part_sym}_ic_cacheable(tgt32)) {{
        f = rt_resolve_fn(c, tgt32);
        if (f) {{
            {part_sym}_dcache_insert(c, tgt32, f);
        }}
    }}
    if (f && ic->pc == 0u && {part_sym}_ic_cacheable(tgt32)) {{
        if ({part_sym}_cas32_0_to_1(&ic->pc)) {{
            ic->fn = f;
#ifdef __WIIU__
            __asm__ __volatile__("lwsync" ::: "memory");
#else
            __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
            ic->pc = tgt32;
        }}
    }}
    if (f) {{
        TAIL_CALL(f(c));
    }}
    TAIL_CALL(rt_tail(c, tgt32));
}}

// Pure 2-way dcache + write-once IC indirect dispatch (zero Bloom / zero switch).
void {part_sym}_blr(Cpu *c, uint32_t tgt32) {{
    GuestFn f = {part_sym}_dcache_lookup(c, tgt32);
    if (__builtin_expect(f != NULL, 1)) {{
        TAIL_CALL(f(c));
    }}
    TAIL_CALL(rt_tail(c, tgt32));
}}

void {part_sym}_blr_ic(Cpu *c, uint32_t tgt32, HotIC *ic) {{
    GuestFn f = {part_sym}_dcache_lookup(c, tgt32);
    if (__builtin_expect(f != NULL && ic->pc != 0u, 1)) {{
        TAIL_CALL(f(c));
    }}
    TAIL_CALL({part_sym}_ic_slow(c, tgt32, ic, f));
}}

''')
    total_slots = len(sorted_t) + len(sorted_g)
    if total_slots:
        src.write(f'''static GuestFn {part_sym}_tc_slots[{total_slots}];

static void __attribute__((noinline, cold)) {part_sym}_tc_miss(Cpu *c, uint32_t pc, uint32_t idx) {{
    GuestFn cur = {part_sym}_tc_slots[idx];
    if (__builtin_expect(cur == BC_COLD_SENTINEL, 1)) {{
        TAIL_CALL(rt_tail(c, pc));
    }}
    GuestFn f = rt_resolve_fn(c, pc);
    if (f) {{
        {part_sym}_tc_slots[idx] = f;
        TAIL_CALL(f(c));
    }}
    {part_sym}_tc_slots[idx] = BC_COLD_SENTINEL;
    TAIL_CALL(rt_tail(c, pc));
}}

''')
        if sorted_g:
            src.write(f'''static void __attribute__((noinline, cold)) {part_sym}_tc_got_miss(Cpu *c, uint32_t got_va, uint32_t idx) {{
    uint32_t pc = le_ld32(c->mem + got_va);
    TAIL_CALL({part_sym}_tc_miss(c, pc, idx));
}}

''')
        for idx, t in enumerate(sorted_t):
            src.write(
                f'void _{part_sym}_tc_{t:08x}(Cpu *c) {{\n'
                f'    GuestFn f = {part_sym}_tc_slots[{idx}];\n'
                f'    if (__builtin_expect((uintptr_t)f > 1u, 1)) TAIL_CALL(f(c));\n'
                f'    TAIL_CALL({part_sym}_tc_miss(c, 0x{t:08x}u, {idx}u));\n'
                f'}}\n'
            )
        base_g = len(sorted_t)
        for gidx, g in enumerate(sorted_g):
            idx = base_g + gidx
            src.write(
                f'void _{part_sym}_tc_got_{g:08x}(Cpu *c) {{\n'
                f'    GuestFn f = {part_sym}_tc_slots[{idx}];\n'
                f'    if (__builtin_expect((uintptr_t)f > 1u, 1)) TAIL_CALL(f(c));\n'
                f'    TAIL_CALL({part_sym}_tc_got_miss(c, 0x{g:08x}u, {idx}u));\n'
                f'}}\n'
            )
    write_if_changed(os.path.join(outdir, f'{part_name}_rtcache.c'), src.getvalue())

    # 3. Local paired-single fast-path helpers: <part>_ps.c (local to this RPL; only EXPORT_SYM_NAME is exported)
    write_if_changed(os.path.join(outdir, f'{part_name}_ps.c'), HOT_0_PS_C)
    return [f'{part_name}_rtcache.c', f'{part_name}_ps.c']


def emit_part(m, part_name, part_order, entries, hle, outdir, chunk_limit, chunk_bytes, big_fn,
              restrict_direct=False, inline_addrs=None, tiered_hot=False,
              hot_o2_count=None, f32_fast_max_insns=800):
    os.makedirs(outdir, exist_ok=True)
    part_sym = re.sub(r'[^A-Za-z0-9_]', '_', part_name)
    part_set = set(part_order) if restrict_direct else None
    inline_set = (inline_addrs & set(part_order)) if inline_addrs else set()
    cold_o2_set = (COLD_O2_PROMOTE & set(part_order)) if (not tiered_hot and m.name == 'main') else set()
    cold_order = [a for a in part_order if a not in inline_set and a not in cold_o2_set]
    cold_o2_order = [a for a in part_order if a in cold_o2_set and a not in inline_set]
    hot_order = [a for a in part_order if a in inline_set]

    chunk_files = []
    arm_bytes = 0

    def emit_group(group_order, file_prefix, is_inline, g_chunk_limit, g_chunk_bytes, g_big_fn,
                   f32_fast_max_insns=None, rtcache_targets=None, hot0_blr_mode=None, rtcache_got_targets=None):
        nonlocal arm_bytes
        nchunks = 0
        ci = 0
        pending = None
        while ci < len(group_order) or pending:
            body, refs, size, fns = [], set(), 0, []
            while (pending or ci < len(group_order)) and len(fns) < g_chunk_limit and size < g_chunk_bytes:
                if pending:
                    a, lines, r, span = pending
                    pending = None
                else:
                    a = group_order[ci]
                    ci += 1
                    end, labels, tables, _ = entries[a]
                    span = end - a
                    allow_f32 = (f32_fast_max_insns is None) or ((span // 4) <= f32_fast_max_insns)
                    lines = m.emit_function(a, end, labels, tables, hle, part_funcs=part_set,
                                            inline_mode=is_inline, allow_f32_fast=allow_f32,
                                            rtcache_targets=rtcache_targets, hot0_blr_mode=hot0_blr_mode,
                                            rtcache_got_targets=rtcache_got_targets)
                    _assert_no_low_const_loads(a, lines)
                    r = getattr(m, '_refs', set())
                    m._refs = set()
                n = sum(len(l) + 1 for l in lines)
                if n > g_big_fn and fns:
                    pending = (a, lines, r, span)
                    break
                body += lines
                size += n
                arm_bytes += span
                fns.append(a)
                refs |= r
                if n > g_big_fn:
                    break
            cfile = f'{file_prefix}_{nchunks:03d}.c'
            path = os.path.join(outdir, cfile)
            rtcache_inc = f'#include "{part_name}_rtcache.h"\n' if rtcache_targets is not None else ''
            extra_cold_decl = (
                'void rt_fast_sqrtf(Cpu *c);\nvoid rt_fast_sinf(Cpu *c);\n'
                'void rt_fast_cosf(Cpu *c);\nvoid rt_fast_acosf(Cpu *c);\n'
                'void rt_sead_cs_lock(Cpu *c);\nvoid rt_sead_cs_unlock(Cpu *c);\n'
            ) if (is_inline and rtcache_targets is None) else ''
            hdr_inc = ('#include "cpu.h"\n#include "simd.h"\n#include "simd_hot.h"\n' + rtcache_inc + extra_cold_decl + HOT_STEP_HDR) if is_inline else ('#include "cpu.h"\n#include "simd.h"\n' + COLD_BYPASS_HDR)
            text = [hdr_inc]
            text += [f'void {fname(r)}(Cpu *c);\n' for r in sorted(refs)]
            text += [f'void {sanitize(hle[a])}(Cpu *c);\n' for a in sorted(set(hle) & set(fns))]
            text += ['\n'.join(body), '\n']
            write_if_changed(path, ''.join(text))
            chunk_files.append(cfile)
            nchunks += 1
        for fn in os.listdir(outdir):
            mm = re.fullmatch(re.escape(file_prefix) + r'_(\d{3})\.c', fn)
            if mm and int(mm.group(1)) >= nchunks:
                _remove_file(os.path.join(outdir, fn))

    emit_group(cold_order, part_name, False, chunk_limit, chunk_bytes, big_fn)
    m._slow_sink = []
    if tiered_hot:
        # Remove any stale legacy <part>_hot_*.c / <part>_slow_*.c / <part>_t2_cold_*.c files
        for fn in os.listdir(outdir):
            if re.fullmatch(re.escape(part_name) + r'_(?:hot|slow|t2_cold)_(\d{3})\.c', fn):
                _remove_file(os.path.join(outdir, fn))
        # Tiered L2 cache layout (ZERO compact t2_cold — every function runs full turbo!):
        #   - hot_o2_count is None: legacy hot_0 split (top 250 + next 100 -O2, rest -Os turbo)
        #   - hot_o2_count == 0:    100% -Os turbo t2 (ideal for secondary VA-disjoint shards hot_1..3 / main_0 / sdk_0)
        #   - hot_o2_count > 0:     top N in -O2 (small <=300 insns -> t0, large -> t1), remaining -> t2 (-Os turbo)
        if hot_o2_count is None:
            top_prof = hot_order[:250]
            t0_cand = [a for a in top_prof if (entries[a][0] - a) // 4 <= 300]
            t0_large = [a for a in top_prof if (entries[a][0] - a) // 4 > 300]
            t1_mid = hot_order[250:350]
            t2_tail = hot_order[350:]
            t0_cand_set = set(t0_cand)
            rescued_mid_small = [a for a in t1_mid if a in RESCUED_HOT_T0_T1_ADDRS and a not in t0_cand_set and (entries[a][0] - a) // 4 <= 300]
            rescued_small = [a for a in t2_tail if a in RESCUED_HOT_T0_T1_ADDRS and a not in t0_cand_set and (entries[a][0] - a) // 4 <= 300]
            t0_full = t0_cand + rescued_mid_small + rescued_small
            t0_order = t0_full[:450]
            t0_overflow = t0_full[450:]
            t0_taken = set(t0_order) | set(t0_overflow)
            t1_mid_rem = [a for a in t1_mid if a not in t0_taken]
            rescued_large = [a for a in t2_tail if a in RESCUED_HOT_T0_T1_ADDRS and a not in t0_taken]
            t1_order = t0_large + t0_overflow + t1_mid_rem + rescued_large
            t1_taken = set(t0_order) | set(t1_order)
            t2_order = [a for a in t2_tail if a not in t1_taken]
        elif hot_o2_count <= 0:
            t0_order = []
            t1_order = []
            t2_order = list(hot_order)
        else:
            top_o2 = hot_order[:hot_o2_count]
            t2_tail = hot_order[hot_o2_count:]
            t0_cand = [a for a in top_o2 if (entries[a][0] - a) // 4 <= 300]
            t0_large = [a for a in top_o2 if (entries[a][0] - a) // 4 > 300]
            t0_cand_set = set(t0_cand)
            rescued_small = [a for a in t2_tail if a in RESCUED_HOT_T0_T1_ADDRS and a not in t0_cand_set and (entries[a][0] - a) // 4 <= 300]
            t0_full = t0_cand + rescued_small
            t0_order = t0_full[:hot_o2_count]
            t0_overflow = t0_full[hot_o2_count:]
            t0_taken = set(t0_order) | set(t0_overflow)
            rescued_large = [a for a in t2_tail if a in RESCUED_HOT_T0_T1_ADDRS and a not in t0_taken]
            t1_order = t0_large + t0_overflow + rescued_large
            t1_taken = set(t0_order) | set(t1_order)
            t2_order = [a for a in t2_tail if a not in t1_taken]
        assert len(t0_order) + len(t1_order) + len(t2_order) == len(hot_order)
        assert len(set(t0_order) | set(t1_order) | set(t2_order)) == len(hot_order)
        print(f'  {part_name} tiers: t0={len(t0_order)} (-O2), t1={len(t1_order)} (-O2 turbo), t2={len(t2_order)} (-Os turbo), t2_cold=0', file=sys.stderr)
        st_before = {
            k: m.stats.get(k, 0)
            for k in ('hot0_tc_calls', 'hot0_tc_tails', 'hot0_tc_got_calls', 'hot0_tc_got_tails', 'hot0_blr_ic', 'hot0_blr_local', 'hot0_br_ic', 'hot0_br_local')
        }
        rtcache_targets = set()
        rtcache_got_targets = set()
        emit_group(t0_order, f'{part_name}_t0', True, 48, 300000, 100000, f32_fast_max_insns=None,
                   rtcache_targets=rtcache_targets, hot0_blr_mode='ic', rtcache_got_targets=rtcache_got_targets)
        emit_group(t1_order, f'{part_name}_t1', True, 64, 400000, 100000, f32_fast_max_insns=None,
                   rtcache_targets=rtcache_targets, hot0_blr_mode='ic', rtcache_got_targets=rtcache_got_targets)
        emit_group(t2_order, f'{part_name}_t2', True, 64, 400000, 100000, f32_fast_max_insns=f32_fast_max_insns,
                   rtcache_targets=rtcache_targets, hot0_blr_mode='ic', rtcache_got_targets=rtcache_got_targets)
        helper_files = emit_hot0_helper_files(outdir, part_name, rtcache_targets, rtcache_got_targets)
        chunk_files = helper_files + chunk_files
        st_delta = {k: m.stats.get(k, 0) - v for k, v in st_before.items()}
        print(f'  {part_name} rtcache: {len(rtcache_targets)} _tc_ + {len(rtcache_got_targets)} _tc_got_ thunks '
              f'(calls={st_delta["hot0_tc_calls"]}, tails={st_delta["hot0_tc_tails"]}, '
              f'got_calls={st_delta["hot0_tc_got_calls"]}, got_tails={st_delta["hot0_tc_got_tails"]}), '
              f'blr_ic={st_delta["hot0_blr_ic"]}, blr_local={st_delta["hot0_blr_local"]}, '
              f'br_ic={st_delta["hot0_br_ic"]}, br_local={st_delta["hot0_br_local"]}',
              file=sys.stderr)
        slow_prefix = f'{part_name}_zzz_slow'
    else:
        emit_group(hot_order, f'{part_name}_hot', True, 64, 400000, 100000)
        emit_group(cold_o2_order, f'{part_name}_t0', True, 64, 400000, 100000, f32_fast_max_insns=None)
        if cold_o2_order:
            print(f'  {part_name}: promoted {len(cold_o2_order)} COLD_O2_PROMOTE funcs to {part_name}_t0 (-O2 turbo): '
                  f'{", ".join(f"0x{a:08x}" for a in cold_o2_order)}', file=sys.stderr)
        slow_prefix = f'{part_name}_slow'
    slow_items = m._slow_sink
    m._slow_sink = None
    # Emit _slow FPCR fallback functions in separate -Os chunk(s) (linked STRICTLY LAST -> 0 L2 footprint!)
    nslow = 0
    if slow_items:
        sbody, srefs, ssize = [], set(), 0
        for slines, sref in slow_items:
            sn = sum(len(l) + 1 for l in slines)
            if sbody and ssize + sn > 600000:
                scfile = f'{slow_prefix}_{nslow:03d}.c'
                stext = ['#include "cpu.h"\n#include "simd.h"\n' + COLD_BYPASS_HDR]
                stext += [f'void {fname(r)}(Cpu *c);\n' for r in sorted(srefs)]
                stext += ['\n'.join(sbody), '\n']
                write_if_changed(os.path.join(outdir, scfile), ''.join(stext))
                chunk_files.append(scfile)
                nslow += 1
                sbody, srefs, ssize = [], set(), 0
            sbody.extend(slines)
            srefs |= sref
            ssize += sn
        if sbody:
            scfile = f'{slow_prefix}_{nslow:03d}.c'
            stext = ['#include "cpu.h"\n#include "simd.h"\n' + COLD_BYPASS_HDR]
            stext += [f'void {fname(r)}(Cpu *c);\n' for r in sorted(srefs)]
            stext += ['\n'.join(sbody), '\n']
            write_if_changed(os.path.join(outdir, scfile), ''.join(stext))
            chunk_files.append(scfile)
            nslow += 1
    for fn in os.listdir(outdir):
        mm = re.fullmatch(re.escape(slow_prefix) + r'_(\d{3})\.c', fn)
        if mm and int(mm.group(1)) >= nslow:
            _remove_file(os.path.join(outdir, fn))

    # CRITICAL: dispatch_lookup() binary-searches fn_addrs[], so table_order MUST be ascending-sorted!
    table_order = sorted(part_order)
    table_file = f'{part_name}_table.c'
    with io.StringIO() as f:
        f.write('#include "cpu.h"\n')
        f.write('#include "rt.h"\n')
        for a in table_order:
            f.write(f'void {fname(a)}(Cpu *c);\n')
        f.write(f'const uint32_t {part_sym}_fn_addrs[] = {{\n')
        f.write(',\n'.join(f'0x{a:x}u' for a in table_order))
        f.write('\n};\n')
        f.write(f'const GuestFn {part_sym}_fn_ptrs[] = {{\n')
        f.write(',\n'.join(fname(a) for a in table_order))
        f.write('\n};\n')
        f.write(f'const uint32_t {part_sym}_fn_count = {len(table_order)}u;\n')
        f.write(f'const GameLibModule {part_sym}_module = {{\n')
        f.write(f'    "{part_name}", 0x{m.base:x}ull, 0x{m.nso.size:x}ull,\n')
        f.write(f'    {part_sym}_fn_addrs, {part_sym}_fn_ptrs, {len(table_order)}u\n')
        f.write('};\n')
        f.write(f'const GameLibModule *{EXPORT_SYM_NAME}(void) {{ return &{part_sym}_module; }}\n')
        write_if_changed(os.path.join(outdir, table_file), f.getvalue())

    m.clear_caches()
    return {
        'part': part_name,
        'base': m.base,
        'size': m.nso.size,
        'fn_count': len(table_order),
        'va_lo': table_order[0] if table_order else 0,
        'va_hi': table_order[-1] if table_order else 0,
        'arm_bytes': arm_bytes,
        'chunks': chunk_files,
        'table': table_file,
    }


def compute_ret_flush_all(m, hot_set):
    """Scan all BL sites targeting hot_set; if any caller reads scratch x8..x18 after BL target before
    writing it, mark target as ret_flush_all (catches Clang machine-outlined helpers with 100% precision)."""
    flagged = set()
    if not hot_set:
        return flagged
    words = m.words
    lo = m.lo
    n = len(words)
    for i, w in enumerate(words):
        if (w & 0xFC000000) != 0x94000000:
            continue
        t = (lo + i * 4 + sext26(w) * 4) & 0xFFFFFFFFFFFFFFFF
        t = m.sdk_fontll_plt_direct.get(t, t)
        if t not in hot_set or t in flagged:
            continue
        written = set()
        for k in range(1, 17):
            if i + k >= n:
                break
            pc = lo + (i + k) * 4
            ins = m.lift(pc, inline_mode=True)
            if ins.kind in ('b', 'bl', 'blr', 'br', 'ret', 'trap'):
                break
            code = ins.cond if ins.kind == 'bcond' else ins.code
            r_s, w_s = m._gpr_rw_from_code(code)
            if any(r in range(8, 19) and r not in written for r in r_s):
                flagged.add(t)
                break
            written |= w_s
            if ins.kind == 'bcond':
                break
    return flagged


def compute_callee_entry_hazards(m, entries):
    """Scan entry BBs of all functions in module to find any non-AAPCS targets that read
    NZCV or scratch x9..x18 before writing them. Also proves whether indirect BR tail-calls
    can never reach any nzcv_in target (zero reloc/sym/ADR/ADRP address-taking)."""
    nzcv_in = set()
    scratch_in = set()
    for a, (end, labels, _, _) in entries.items():
        w_gpr = set()
        seen_nzcv_def = False
        for pc in range(a, end, 4):
            if pc != a and pc in labels:
                break
            ins = m.lift(pc, inline_mode=True)
            if ins.kind in ('b', 'bl', 'blr', 'br', 'ret', 'trap'):
                break
            if not seen_nzcv_def:
                r_f, w_f = m._nzcv_rw(m.word(pc), ins.kind)
                if r_f:
                    nzcv_in.add(a)
                    seen_nzcv_def = True
                elif w_f:
                    seen_nzcv_def = True
            code = ins.cond if ins.kind == 'bcond' else ins.code
            r_s, w_s = m._gpr_rw_from_code(code)
            if any(r in range(9, 19) and r not in w_gpr for r in r_s):
                scratch_in.add(a)
            w_gpr |= w_s
            if ins.kind == 'bcond':
                break
    indirect_nzcv_safe = True
    if nzcv_in:
        reloc_addrs = {m.base + add for _, typ, _, add in m.nso.relocs if typ == R_AARCH64_RELATIVE}
        sym_addrs = {m.base + val for _, _, shndx, val, _ in m.nso.syms if shndx}
        if nzcv_in & (reloc_addrs | sym_addrs):
            indirect_nzcv_safe = False
        else:
            adrp_regs = {}
            for i, w in enumerate(m.words):
                pc = m.lo + i * 4
                if (w & 0x9F000000) == 0x10000000:
                    imm = ((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)
                    if imm & (1 << 20):
                        imm -= 1 << 21
                    if (pc + imm) in nzcv_in:
                        indirect_nzcv_safe = False
                        break
                elif (w & 0x9F000000) == 0x90000000:
                    imm = ((w >> 5) & 0x7FFFF) << 2 | ((w >> 29) & 3)
                    if imm & (1 << 20):
                        imm -= 1 << 21
                    adrp_regs[w & 31] = ((pc & ~0xFFF) + (imm << 12), i)
                elif (w & 0xFFC00000) == 0x91000000:
                    rn = (w >> 5) & 31
                    if rn in adrp_regs and i - adrp_regs[rn][1] <= 8:
                        if (adrp_regs[rn][0] + ((w >> 10) & 0xFFF)) in nzcv_in:
                            indirect_nzcv_safe = False
                            break
    return nzcv_in, scratch_in, indirect_nzcv_safe


def compute_callee_arg_reads(m, entries, hot_set):
    """Interprocedural conservative analysis of argument registers x0..x8 read before def by each hot_set callee.
    Eliminates hundreds of dead `c->x[8] = _x8` flushes before direct BL/tail-B calls."""
    ALL_ARGS = frozenset(range(9))
    RET_ARGS = frozenset(range(8))
    if not hot_set:
        return {}
    # Pre-summarize each hot function's CFG over {0..8}
    # fn_info[a] = (nbb, bb_succ, bb_ops) where bb_ops[i] is list of ('op', u, d) | ('bl', t) | ('exit', kind, t)
    fn_info = {}
    arg_reads = {}
    blocked = NO_DIRECT_CALL | HOOKS | m.setjmp | m.scratch_in_targets | m.ret_flush_all_set
    for a in hot_set:
        if a not in entries or a in blocked:
            arg_reads[a] = ALL_ARGS
            continue
        end, labels, tables, _ = entries[a]
        if any(v == 'all' for v in tables.values()):
            arg_reads[a] = ALL_ARGS
            continue
        bb_starts_s = {a} | {l for l in labels if a <= l < end}
        for pc in range(a, end, 4):
            ins = m.lift(pc, turbo_mem=True)
            if ins.kind in ('b', 'bcond', 'br', 'ret', 'trap') and pc + 4 < end:
                bb_starts_s.add(pc + 4)
        bb_starts = sorted(bb_starts_s)
        bb_idx = {s: i for i, s in enumerate(bb_starts)}
        nbb = len(bb_starts)
        bb_succ = [[] for _ in range(nbb)]
        bb_ops = [[] for _ in range(nbb)]
        for i, s in enumerate(bb_starts):
            hi_b = bb_starts[i + 1] if i + 1 < nbb else end
            ops = bb_ops[i]
            last_k = None
            for pc in range(s, hi_b, 4):
                ins = m.lift(pc, turbo_mem=True)
                k = ins.kind
                last_k = k
                if k == 'op':
                    if 'rt_svc(' in ins.code:
                        ops.append(('all',))
                    else:
                        r_s, w_s = m._gpr_rw_from_code(ins.code)
                        if 'g_ld64_r(' in ins.code:
                            mg = re.search(r'g_ld64_r\(c,\s*(\d+),', ins.code)
                            if mg:
                                w_s.add(int(mg.group(1)))
                        u = r_s & ALL_ARGS
                        d = w_s & ALL_ARGS
                        if u or d:
                            ops.append(('op', u, d))
                elif k == 'bcond':
                    r_s, _ = m._gpr_rw_from_code(ins.cond)
                    u = r_s & ALL_ARGS
                    if u:
                        ops.append(('op', u, set()))
                    if a <= ins.target < end and ins.target in bb_idx:
                        bb_succ[i].append(bb_idx[ins.target])
                    else:
                        ops.append(('ext_cond', m.sdk_fontll_plt_direct.get(ins.target, ins.target)))
                elif k == 'bl':
                    t = m.sdk_fontll_plt_direct.get(ins.target, ins.target)
                    ops.append(('bl', t))
                elif k == 'blr':
                    ops.append(('blr',))
                elif k == 'b':
                    if a <= ins.target < end and ins.target in bb_idx:
                        bb_succ[i].append(bb_idx[ins.target])
                    else:
                        ops.append(('ext', m.sdk_fontll_plt_direct.get(ins.target, ins.target)))
                elif k == 'br':
                    jt = tables.get(pc)
                    if jt and jt != 'all':
                        for t in jt:
                            if t in bb_idx:
                                bb_succ[i].append(bb_idx[t])
                    else:
                        ops.append(('all',))
                elif k == 'ret':
                    ops.append(('ret',))
                elif k == 'trap':
                    ops.append(('all',))
            if last_k not in ('b', 'br', 'ret', 'trap'):
                if i + 1 < nbb:
                    bb_succ[i].append(i + 1)
                else:
                    ops.append(('all',))
            bb_succ[i] = sorted(set(bb_succ[i]))
        fn_info[a] = (nbb, bb_succ, bb_ops)
        arg_reads[a] = frozenset()

    def _plt_arg_rw(t):
        info = m.plt_info.get(t)
        cb = m.cold_bypass.get(t) if info is None else None
        if info is not None:
            sym = info[0]
            if sym == '_ZN2nn2os11GetTlsValueENS0_7TlsSlotE':
                return {0}, {0}
            if sym == '_ZN2nn2os11SetTlsValueENS0_7TlsSlotEm':
                return {0, 1}, set()
            if sym == '__cxa_guard_acquire':
                return {0}, {0}
            if sym in SYS_TICK_SYMS or sym in CORE_NUM_SYMS:
                return set(), {0}
            if sym in NN_OS_NOARG_SYMS:
                return set(), ALL_ARGS
            if sym in NN_OS_ARG0_SYMS:
                return {0}, ALL_ARGS
            if sym in DIRECT_LIBC_HLE:
                if sym == 'strlen':
                    return {0}, ALL_ARGS
                if sym == 'strcmp':
                    return {0, 1}, ALL_ARGS
                return {0, 1, 2}, ALL_ARGS
            if sym in DIRECT_MATH_F1 or sym in DIRECT_MATH_F2 or sym in DIRECT_MATH_D1 or sym in DIRECT_MATH_D2:
                return set(), set()
        elif cb is not None:
            ck = cb[0]
            if ck in ('tls_get', 'hk_tls_get'):
                return {0}, {0}
            if ck == 'tls_set':
                return {0, 1}, set()
            if ck == 'cxa_guard_acquire':
                return {0}, {0}
            if ck in ('sys_tick', 'core_num'):
                return set(), {0}
            if ck == 'noop_ret':
                return set(), set()
            if ck in ('add_x0_24', 'u8_lt8', 'u16_ne_glob_42d2598', 'u32_eq5'):
                return {0}, {0}
            if ck == 'safe_str_term':
                return {0}, set()
            if ck == 'libc':
                return {0, 1, 2}, ALL_ARGS
            if ck == 'fast_math':
                return set(), set()
            if ck == 'sead_cs':
                return {0}, ALL_ARGS
        return None

    # Fixed-point interprocedural backward liveness over hot_set (converges in ~4-8 iterations)
    for _ in range(16):
        any_changed = False
        for a, (nbb, bb_succ, bb_ops) in fn_info.items():
            lv_in = [set() for _ in range(nbb)]
            lv_out = [set() for _ in range(nbb)]
            ch = True
            while ch:
                ch = False
                for i in range(nbb - 1, -1, -1):
                    out_s = set()
                    for s in bb_succ[i]:
                        out_s |= lv_in[s]
                    lv = set(out_s)
                    for op in reversed(bb_ops[i]):
                        ok = op[0]
                        if ok == 'op':
                            lv = (lv - op[2]) | op[1]
                        elif ok == 'bl':
                            t = op[1]
                            prw = _plt_arg_rw(t)
                            if prw is not None:
                                lv = (lv - prw[1]) | prw[0]
                            elif t in arg_reads and t not in blocked:
                                lv = (lv - ALL_ARGS) | set(arg_reads[t])
                            else:
                                lv = set(ALL_ARGS)
                        elif ok == 'blr':
                            lv = set(ALL_ARGS)
                        elif ok == 'ret':
                            lv = set(RET_ARGS)
                        elif ok == 'ext':
                            t = op[1]
                            prw = _plt_arg_rw(t)
                            if prw is not None:
                                lv = set(prw[0])
                            elif t in arg_reads and t not in blocked:
                                lv = set(arg_reads[t])
                            else:
                                lv = set(ALL_ARGS)
                        elif ok == 'ext_cond':
                            t = op[1]
                            prw = _plt_arg_rw(t)
                            if prw is not None:
                                lv |= set(prw[0])
                            elif t in arg_reads and t not in blocked:
                                lv |= set(arg_reads[t])
                            else:
                                lv = set(ALL_ARGS)
                        else:  # 'all'
                            lv = set(ALL_ARGS)
                    if out_s != lv_out[i] or lv != lv_in[i]:
                        lv_out[i] = out_s
                        lv_in[i] = lv
                        ch = True
            new_r = frozenset(lv_in[0]) if nbb > 0 else frozenset()
            if new_r != arg_reads[a]:
                arg_reads[a] = new_r
                any_changed = True
        if not any_changed:
            break
    return arg_reads


def compute_tiny_leaves(m, entries, hot_set):
    """Identify safe pure-integer tiny leaf functions (<= 14 insns, <= 2 BBs, 0 calls, 0 indirect branches,
    forward internal branches only, no V-regs) for zero-overhead cross-shard BL inlining.
    Strictly excludes EXCLUDE_FROM_HOT_EMIT / NO_DIRECT_CALL / HOOKS so HLE overrides are NEVER inlined!"""
    leaves = {}
    for a in hot_set:
        if a not in entries or a in NO_DIRECT_CALL or a in EXCLUDE_FROM_HOT_EMIT or a in HOOKS or a in m.setjmp:
            continue
        if a in m.ret_flush_all_set or a in m.nzcv_in_targets or a in m.scratch_in_targets:
            continue
        end, labels, tables, _ = entries[a]
        if tables or len(labels) > 2:
            continue
        nins = (end - a) // 4
        if nins == 0 or nins > 20:
            continue
        # Collect reachable PCs, skipping trailing unreachable rt_udf padding
        pcs = []
        unreach = False
        ok = True
        r_all, w_all, n64 = set(), set(), set()
        uses_sp = False
        has_ret = False
        for pc in range(a, end, 4):
            if pc in labels:
                unreach = False
            ins = m.lift(pc, turbo_mem=True)
            if unreach and ins.kind == 'trap' and ins.code.startswith('rt_udf('):
                continue
            if ins.kind in ('bl', 'blr', 'br', 'trap'):
                ok = False
                break
            if ins.kind in ('b', 'bcond'):
                if not (pc < ins.target < end):  # strictly forward internal branch only!
                    ok = False
                    break
                r_s, w_s = m._gpr_rw_from_code(ins.cond) if ins.kind == 'bcond' else (set(), set())
                if ins.kind == 'bcond':
                    m._check_code_gpr_64(ins.cond, n64)
            elif ins.kind == 'op':
                if m._touches_v_regs(m.word(pc), ins.code):
                    ok = False
                    break
                if any(bad in ins.code for bad in ('rt_svc(', 'g_ld64_r(', 'c->fpcr', 'c->fpsr', 'c->excl_addr')):
                    ok = False
                    break
                r_s, w_s = m._gpr_rw_from_code(ins.code)
                m._check_code_gpr_64(ins.code, n64)
            else:  # ret
                r_s, w_s = set(), set()
                has_ret = True
            if 'sp' in (r_s | w_s):
                uses_sp = True
            r_all |= r_s
            w_all |= w_s
            pcs.append(pc)
            if ins.kind in ('b', 'ret'):
                unreach = True
        if not ok or not has_ret or not pcs or len(pcs) > 14:
            continue
        if m.lift(pcs[-1], turbo_mem=True).kind != 'ret':
            continue
        # Refine leaf n64 for pure pointer loads (ADRP + GOT + dereferenced HLD64 + CBZ)
        if n64:
            n64_ref = set()
            adrp_p = {}
            ptr_r = set()
            for pi_l, lpc in enumerate(pcs):
                lw = m.word(lpc)
                lins = m.lift(lpc, turbo_mem=True)
                if lins.kind == 'bcond':
                    m_cb = _RE_CBZ64.match(lins.cond.strip())
                    if m_cb and int(m_cb.group(1)) in ptr_r:
                        continue
                    m._check_code_gpr_64(lins.cond, n64_ref)
                    continue
                if lins.kind != 'op':
                    continue
                if (lw & 0x9F000000) in (0x90000000, 0x10000000):  # ADRP / ADR
                    dl = lw & 31
                    imm_l = sext((bits(lw, 5, 19) << 2) | bits(lw, 29, 2), 21)
                    val_l = (((lpc & ~0xFFF) + (imm_l << 12)) if (lw & 0x80000000) else (lpc + imm_l)) & 0xFFFFFFFFFFFFFFFF
                    if dl < 31 and val_l < 0x50000000:
                        if lw & 0x80000000:
                            adrp_p[dl] = val_l
                        ptr_r.add(dl)
                        continue
                if (lw & 0xFFC00000) == 0xF9400000:  # LDR Xd, [Xn, #uimm]
                    rn_l, rd_l = bits(lw, 5, 5), lw & 31
                    if rn_l in adrp_p and rd_l < 31:
                        ga = (adrp_p[rn_l] + (bits(lw, 10, 12) << 3)) & 0xFFFFFFFF
                        if ga in m.got_ptr_slots:
                            adrp_p.pop(rd_l, None)
                            ptr_r.add(rd_l)
                            continue
                    # Check if rd_l is dereferenced later in the tiny leaf before any write/ret
                    if rd_l < 31:
                        derefed = False
                        for lpc2 in pcs[pi_l + 1:]:
                            lw2 = m.word(lpc2)
                            lins2 = m.lift(lpc2, turbo_mem=True)
                            if lins2.kind == 'op':
                                if (bits(lw2, 25, 4) & 0b0101) == 0b0100 and bits(lw2, 27, 3) != 0b011 and bits(lw2, 5, 5) == rd_l:
                                    derefed = True
                                    break
                                _, w2 = m._gpr_rw_from_code(lins2.code)
                                if rd_l in w2:
                                    break
                            elif lins2.kind == 'bcond':
                                m_cb2 = _RE_CBZ64.match(lins2.cond.strip())
                                if not (m_cb2 and int(m_cb2.group(1)) == rd_l):
                                    break
                            else:
                                break
                        if derefed:
                            adrp_p.pop(rd_l, None)
                            ptr_r.add(rd_l)
                            continue
                _, wl_tmp = m._gpr_rw_from_code(lins.code)
                for wr in wl_tmp:
                    adrp_p.pop(wr, None)
                    ptr_r.discard(wr)
                m._check_code_gpr_64(lins.code, n64_ref)
            n64 = n64_ref
        early_ret = any(m.lift(p, turbo_mem=True).kind == 'ret' for p in pcs[:-1])
        leaves[a] = {
            'end': end,
            'labels': set(labels),
            'pcs': pcs,
            'r': r_all,
            'w': w_all,
            'must_w': set(w_all) if len(labels) == 1 else set(),
            'needs_64': n64,
            'uses_sp': uses_sp,
            'early_ret': early_ret,
        }
    return leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('nso')
    ap.add_argument('base', help='hex load address or "auto" (reads RTLD/MAIN/SUBSDK0/SDK_BASE from rt.h)')
    ap.add_argument('outdir')
    ap.add_argument('--hle', help='HLE symbol list file (default: hle_symbols_wiiu.txt for sdk)')
    ap.add_argument('--only-addrs', help='File with hex guest addresses (one per line) to emit')
    ap.add_argument('--inline-addrs', help='File with hex guest addresses to emit in fast full-inline mode (order preserved!)')
    ap.add_argument('--hot-rpl', action='store_true',
                    help='Route all --inline-addrs functions into ONE unified hot part (--hot-part-name) and exclude them from main_p0..N')
    ap.add_argument('--hot-part-name', default='hot_0',
                    help='Part name emitted by --hot-rpl (default: hot_0; e.g. hot_1, hot_2, hot_3, main_0, sdk_0)')
    ap.add_argument('--hot-o2-count', type=int, default=None,
                    help='Override -O2 (t0+t1) function count in tiered hot mode (0=all -Os turbo t2; default: legacy 250+100 split)')
    ap.add_argument('--hot-shards-spec', default=None,
                    help='JSON spec file describing multiple hot/turbo shards to emit in ONE discover_entries() pass')
    ap.add_argument('--hot-max-fns', type=int, default=0,
                    help='Cap total hot_0 functions for Espresso 2 MiB L2 residency (0=unlimited; preserves all RESCUED_HOT_T0_T1_ADDRS; requires rebuilding main_p0..N)')
    ap.add_argument('--hot-max-insns', type=int, default=0,
                    help='Exclude non-rescued functions > N ARM64 insns outside top --hot-protect-top eligible ranks from hot_0 (0=unlimited; requires rebuilding main_p0..N)')
    ap.add_argument('--hot-protect-top', type=int, default=50,
                    help='Top-N eligible --inline-addrs profile ranks exempt from --hot-max-insns giant filter (default: 50)')
    ap.add_argument('--only-parts', help='Comma-separated part indices to emit (e.g. 0,1,6 or hot)')
    ap.add_argument('--rpl-split', type=int, default=1, help='Partition module into N self-contained RPL parts')
    ap.add_argument('--max-funcs-per-rpl', type=int, default=0,
                    help='Max functions per RPL part (overrides --rpl-split if larger)')
    ap.add_argument('--chunk', type=int, default=500, help='Max functions per .c file')
    ap.add_argument('--chunk-bytes', type=int, default=1200000, help='Approx max C bytes per .c file')
    ap.add_argument('--big-fn', type=int, default=100000, help='C bytes above which a function gets its own file')
    ap.add_argument('--limit', type=int, default=0, help='Emit only first N functions (benchmarking)')
    ap.add_argument('--profile', default=None,
                    help='Optional JSON profile with game-specific VA tables (default: all empty)')
    ap.add_argument('--exclude-addrs', default=None,
                    help='Optional file of hex VAs (e.g. HLE overrides) strictly excluded from emission & inlining')
    ap.add_argument('--export-sym', default='acnh_rpl_get_module',
                    help='RPL module table getter symbol (default: acnh_rpl_get_module)')
    ap.add_argument('--rt-module', default='acnh_rt',
                    help='Runtime RPL module name (default: acnh_rt)')
    ap.add_argument('--rt-h', default=None,
                    help='Path to runtime/include/rt.h for base="auto" (default: $RECOMP_RT_H or repo runtime/include/rt.h)')
    args = ap.parse_args()

    global EXPORT_SYM_NAME, RT_MODULE_NAME, HLE_VA_RANGE, GUEST_LO_VA
    global EXCLUDE_FROM_HOT_EMIT, NO_DIRECT_CALL
    EXPORT_SYM_NAME = args.export_sym
    RT_MODULE_NAME = args.rt_module
    load_profile(args.profile)
    if args.exclude_addrs and os.path.exists(args.exclude_addrs):
        with open(args.exclude_addrs, 'r', encoding='utf-8') as f_ex:
            ex_vas = {int(l.strip().split()[0], 0) for l in f_ex if l.strip() and not l.strip().startswith('#')}
        EXCLUDE_FROM_HOT_EMIT |= ex_vas
        NO_DIRECT_CALL |= ex_vas
    try:
        _hle_lo = rt_const('HLE_BASE', args.rt_h)
        _hle_sz = rt_const('HLE_SIZE', args.rt_h)
        HLE_VA_RANGE = (_hle_lo, _hle_lo + _hle_sz)
    except Exception:
        HLE_VA_RANGE = (0, 0)
    try:
        GUEST_LO_VA = rt_const('GUEST_LO', args.rt_h)
    except Exception:
        GUEST_LO_VA = 0

    if args.base == 'auto':
        base_sym = {
            'rtld': 'RTLD_BASE',
            'main': 'MAIN_BASE',
            'subsdk0': 'SUBSDK0_BASE',
            'sdk': 'SDK_BASE',
        }.get(args.name, f'{args.name.upper()}_BASE')
        base = rt_const(base_sym, args.rt_h)
    else:
        base = int(args.base, 0)

    t0 = time.time()
    m = Module(args.name, args.nso, base)
    entries, nbounds, nfde, rounds = discover_entries(m)
    m.clear_caches()
    m.mu = None
    gc.collect()

    hle = {}
    if args.hle and os.path.exists(args.hle):
        with open(args.hle, 'r', encoding='utf-8') as f_hle:
            want = {l.strip() for l in f_hle if l.strip() and not l.startswith('#')}
        for name, info, shndx, value, size in m.nso.syms:
            if shndx and name in want:
                hle[base + value] = name

    order = sorted(entries)
    if args.only_addrs and os.path.exists(args.only_addrs):
        with open(args.only_addrs, 'r', encoding='utf-8') as f_only:
            keep = {int(l.strip(), 0) for l in f_only if l.strip() and not l.startswith('#')}
        order = [a for a in order if a in keep]
    if args.limit:
        order = order[:args.limit]

    print(f'{args.name}: {len(m.setjmp)} setjmp, {nfde} eh_frame ranges, {nbounds} boundaries, '
          f'{len(entries)} total funcs ({len(order)} emitted), {rounds} rounds, '
          f'hle={len(hle)}, stats={dict(m.stats)}, {time.time() - t0:.1f}s', file=sys.stderr)

    nparts = max(1, args.rpl_split)
    if args.max_funcs_per_rpl > 0 and len(order) > 0:
        nparts = max(nparts, math.ceil(len(order) / args.max_funcs_per_rpl))

    # Preserve exact input ordering from --inline-addrs (for profile-sorted L2 layout!) and exclude pure-replacement HLEs
    inline_order = []
    inline_addrs = set()
    if args.inline_addrs and os.path.exists(args.inline_addrs):
        raw_inline_order = []
        raw_inline_set = set()
        with open(args.inline_addrs, 'r', encoding='utf-8') as f_inl:
            for l in f_inl:
                ls = l.strip()
                if not ls or ls.startswith('#'):
                    continue
                a = int(ls.split()[0], 0)
                if a in entries and a not in EXCLUDE_FROM_HOT_EMIT and a not in raw_inline_set:
                    raw_inline_set.add(a)
                    raw_inline_order.append(a)
        rescued_elig = (
            [a for a in sorted(RESCUED_HOT_T0_T1_ADDRS) if a in entries and a not in EXCLUDE_FROM_HOT_EMIT]
            if args.name == 'main' else []
        )
        rescued_set = set(rescued_elig)
        if args.hot_max_fns > 0 or args.hot_max_insns > 0:
            non_resc_budget = max(0, args.hot_max_fns - len(rescued_elig)) if args.hot_max_fns > 0 else None
            non_resc_taken = 0
            kicked_giant = 0
            kicked_cold_o2 = 0
            kicked_cap = 0
            for rk, a in enumerate(raw_inline_order):
                if a in rescued_set:
                    if a not in inline_addrs:
                        inline_addrs.add(a)
                        inline_order.append(a)
                    continue
                if args.name == 'main' and a in COLD_O2_PROMOTE:
                    kicked_cold_o2 += 1
                    continue
                if args.hot_max_insns > 0 and rk >= args.hot_protect_top and ((entries[a][0] - a) // 4) > args.hot_max_insns:
                    kicked_giant += 1
                    continue
                if non_resc_budget is not None and non_resc_taken >= non_resc_budget:
                    kicked_cap += 1
                    continue
                inline_addrs.add(a)
                inline_order.append(a)
                non_resc_taken += 1
            for a in rescued_elig:
                if a not in inline_addrs:
                    inline_addrs.add(a)
                    inline_order.append(a)
            total_cand = len(raw_inline_order) + sum(1 for a in rescued_elig if a not in raw_inline_set)
            print(f'{args.name}: hot_0 L2 filter (max_fns={args.hot_max_fns}, max_insns={args.hot_max_insns}, '
                  f'protect_top={args.hot_protect_top}): kept {len(inline_order)}/{total_cand} '
                  f'(rescued={len(rescued_elig)}, kicked_giant={kicked_giant}, '
                  f'kicked_cold_o2={kicked_cold_o2}, kicked_cap={kicked_cap})', file=sys.stderr)
            if args.hot_rpl and args.only_parts:
                op_toks = {x.strip() for x in args.only_parts.split(',') if x.strip()}
                if 'hot' in op_toks and not all(str(i) in op_toks for i in range(nparts)):
                    print(f'  [WARN] hot_0 L2 filter changed the hot_0/main_p* partition! '
                          f'hot_0 and main_p0..{nparts - 1} are DISJOINT -- rebuild ALL main_p0..{nparts - 1} '
                          f'alongside hot_0 to preserve 100.000% vtable & dispatch coverage!', file=sys.stderr)
        else:
            inline_order = raw_inline_order
            inline_addrs = set(raw_inline_set)
            for a in rescued_elig:
                if a not in inline_addrs:
                    inline_addrs.add(a)
                    inline_order.append(a)
    cold_o2_addrs = (COLD_O2_PROMOTE & set(entries)) if args.name == 'main' else set()
    if inline_addrs or cold_o2_addrs:
        m.ret_flush_all_set = compute_ret_flush_all(m, inline_addrs | cold_o2_addrs)
        m.nzcv_in_targets, m.scratch_in_targets, m.indirect_nzcv_safe = compute_callee_entry_hazards(m, entries)
        m.clear_caches()
        if inline_addrs:
            m.callee_arg_reads = compute_callee_arg_reads(m, entries, inline_addrs)
            leaf_cands = set(entries.keys()) - (EXCLUDE_FROM_HOT_EMIT | NO_DIRECT_CALL | HOOKS)
            m.tiny_leaves = compute_tiny_leaves(m, entries, leaf_cands)
        no_x8 = sum(1 for v in m.callee_arg_reads.values() if 8 not in v)
        print(f'{args.name}: hot inline={len(inline_addrs)}, cold_o2={len(cold_o2_addrs)}, outlined ret_flush_all={len(m.ret_flush_all_set)}, '
              f'nzcv_in_targets={len(m.nzcv_in_targets)} (indirect_safe={m.indirect_nzcv_safe}), '
              f'scratch_in_targets={len(m.scratch_in_targets)}, no_x8_callees={no_x8}/{len(m.callee_arg_reads)}, '
              f'tiny_leaves={len(m.tiny_leaves)}',
              file=sys.stderr)

    only_parts_raw = None
    if args.only_parts:
        only_parts_raw = {x.strip() for x in args.only_parts.split(',') if x.strip()}

    os.makedirs(args.outdir, exist_ok=True)
    parts_meta = []

    if args.hot_shards_spec:
        spec_path = Path(args.hot_shards_spec).resolve()
        spec_raw = json.loads(spec_path.read_text(encoding='utf-8'))
        if isinstance(spec_raw, dict) and spec_raw.get('exclude_addrs'):
            spec_ex = _parse_va_set(spec_raw.get('exclude_addrs'))
            EXCLUDE_FROM_HOT_EMIT |= spec_ex
            NO_DIRECT_CALL |= spec_ex
        shard_defs = spec_raw.get('shards', spec_raw) if isinstance(spec_raw, dict) else spec_raw
        if not isinstance(shard_defs, list) or not shard_defs:
            sys.exit(f'{spec_path}: --hot-shards-spec must contain a non-empty "shards" list')

        seen_global = set()
        resolved_shards = []
        all_inline_addrs = set()
        for sd in shard_defs:
            sname = str(sd['name']).strip()
            if not sname:
                sys.exit(f'{spec_path}: shard entry missing non-empty "name"')
            raw_addrs = []
            if 'addrs' in sd and sd['addrs'] is not None:
                for v in sd['addrs']:
                    raw_addrs.append(int(v, 0) if isinstance(v, str) else int(v))
            elif sd.get('addrs_file'):
                af = Path(sd['addrs_file'])
                if not af.is_absolute():
                    af = (spec_path.parent / af).resolve()
                for l in af.read_text(encoding='utf-8').splitlines():
                    ls = l.strip()
                    if not ls or ls.startswith('#'):
                        continue
                    raw_addrs.append(int(ls.split()[0], 0))
            else:
                sys.exit(f'{spec_path}: shard "{sname}" must define "addrs" or "addrs_file"')

            s_order = []
            skipped_not_entry = 0
            skipped_excl = 0
            skipped_dup = 0
            for a in raw_addrs:
                if a in EXCLUDE_FROM_HOT_EMIT:
                    skipped_excl += 1
                    continue
                if a not in entries:
                    skipped_not_entry += 1
                    continue
                if a in seen_global:
                    skipped_dup += 1
                    continue
                seen_global.add(a)
                s_order.append(a)
            if skipped_dup or skipped_excl or skipped_not_entry:
                print(f'  {sname}: filtered {len(s_order)}/{len(raw_addrs)} addrs '
                      f'(not_entry={skipped_not_entry}, excl={skipped_excl}, dup={skipped_dup})',
                      file=sys.stderr)

            is_tiered = bool(sd.get('tiered_hot', True))
            is_inline = bool(sd.get('inline', True)) or is_tiered
            o2_cnt = sd.get('o2_count', args.hot_o2_count)
            if o2_cnt is not None:
                o2_cnt = int(o2_cnt)
            f32_max = sd.get('f32_fast_max_insns', None)
            if f32_max is not None:
                f32_max = int(f32_max)
            sout_rel = sd.get('outdir', sname)
            sdir = sout_rel if os.path.isabs(sout_rel) else os.path.join(args.outdir, sout_rel)
            if is_inline:
                all_inline_addrs.update(s_order)
            resolved_shards.append({
                'name': sname,
                'rpl_name': sd.get('rpl_name'),
                'order': s_order,
                'tiered_hot': is_tiered,
                'inline': is_inline,
                'o2_count': o2_cnt,
                'f32_fast_max_insns': f32_max,
                'dir_rel': sout_rel,
                'dir_abs': sdir,
            })

        if all_inline_addrs:
            t_ana = time.time()
            m.ret_flush_all_set = compute_ret_flush_all(m, all_inline_addrs)
            m.nzcv_in_targets, m.scratch_in_targets, m.indirect_nzcv_safe = compute_callee_entry_hazards(m, entries)
            m.clear_caches()
            m.callee_arg_reads = compute_callee_arg_reads(m, entries, all_inline_addrs)
            leaf_cands = set(entries.keys()) - (EXCLUDE_FROM_HOT_EMIT | NO_DIRECT_CALL | HOOKS)
            m.tiny_leaves = compute_tiny_leaves(m, entries, leaf_cands)
            no_x8 = sum(1 for v in m.callee_arg_reads.values() if 8 not in v)
            print(f'{args.name}: shards-spec analysis ({len(resolved_shards)} shards, {len(all_inline_addrs)} inline fns): '
                  f'outlined ret_flush_all={len(m.ret_flush_all_set)}, '
                  f'nzcv_in_targets={len(m.nzcv_in_targets)} (indirect_safe={m.indirect_nzcv_safe}), '
                  f'scratch_in_targets={len(m.scratch_in_targets)}, no_x8_callees={no_x8}/{len(m.callee_arg_reads)}, '
                  f'tiny_leaves={len(m.tiny_leaves)}, {time.time() - t_ana:.1f}s',
                  file=sys.stderr)

        for sd in resolved_shards:
            sname = sd['name']
            sorder = sd['order']
            if not sorder:
                print(f'  {sname}: 0 functions, skipping', file=sys.stderr)
                continue
            if only_parts_raw is not None and sname not in only_parts_raw and 'hot' not in only_parts_raw:
                continue
            print(f'  emitting {sname}: {len(sorder)} funcs '
                  f'(tiered={sd["tiered_hot"]}, o2={sd["o2_count"]}, '
                  f'VA 0x{min(sorder):08x}..0x{max(sorder):08x})', file=sys.stderr)
            meta = emit_part(
                m, sname, sorder, entries, hle, sd['dir_abs'],
                args.chunk, args.chunk_bytes, args.big_fn,
                restrict_direct=True,
                inline_addrs=set(sorder) if sd['inline'] else None,
                tiered_hot=sd['tiered_hot'],
                hot_o2_count=sd['o2_count'],
                f32_fast_max_insns=sd['f32_fast_max_insns'],
            )
            meta['dir'] = sd['dir_rel']
            if sd['rpl_name']:
                meta['rpl_name'] = sd['rpl_name']
            parts_meta.append(meta)

        manifest = {
            'module': args.name,
            'base': base,
            'nso_size': m.nso.size,
            'text_size': m.nso.text[1],
            'build_id': m.nso.build_id,
            'unsupported': m.stats.get('unsupported', 0),
            'total_funcs_discovered': len(entries),
            'total_funcs_emitted': sum(p['fn_count'] for p in parts_meta),
            'total_arm_bytes_emitted': sum(p['arm_bytes'] for p in parts_meta),
            'parts': parts_meta,
        }
        write_if_changed(os.path.join(args.outdir, f'{args.name}_rpl_manifest.json'),
                         json.dumps(manifest, indent=2) + '\n')
        cold_stats = {k: v for k, v in sorted(m.stats.items()) if k.startswith('cold_')}
        print(f'{args.name}: wrote {len(parts_meta)} shard(s), {manifest["total_funcs_emitted"]} fns, '
              f'{sum(len(p["chunks"]) for p in parts_meta)} chunks, '
              f'arm_bytes={manifest["total_arm_bytes_emitted"]}, cold_bypass={cold_stats}, {time.time() - t0:.1f}s total',
              file=sys.stderr)
        return

    if args.hot_rpl and inline_addrs:
        hot_part = args.hot_part_name or 'hot_0'
        order_set = set(order)
        hot_order = [a for a in inline_order if a in order_set]
        cold_order = [a for a in order if a not in inline_addrs]
        if hot_order and (only_parts_raw is None or 'hot' in only_parts_raw or hot_part in only_parts_raw):
            hdir = os.path.join(args.outdir, hot_part)
            print(f'  emitting {hot_part}: {len(hot_order)} tiered hot turbo funcs '
                  f'(o2={args.hot_o2_count if args.hot_o2_count is not None else "legacy"}, zero t2_cold)',
                  file=sys.stderr)
            meta = emit_part(m, hot_part, hot_order, entries, hle, hdir,
                             args.chunk, args.chunk_bytes, args.big_fn, restrict_direct=True,
                             inline_addrs=inline_addrs, tiered_hot=True,
                             hot_o2_count=args.hot_o2_count)
            meta['dir'] = hot_part
            parts_meta.append(meta)
        order = cold_order
        inline_addrs = set()

    only_parts = None
    if only_parts_raw is not None:
        only_parts = {int(x) for x in only_parts_raw if x.isdigit()}

    if nparts == 1:
        if only_parts_raw is None or '0' in only_parts_raw:
            restrict = bool(args.limit or args.only_addrs or args.hot_rpl)
            meta = emit_part(m, args.name, order, entries, hle, args.outdir,
                             args.chunk, args.chunk_bytes, args.big_fn, restrict_direct=restrict,
                             inline_addrs=inline_addrs)
            parts_meta.append(meta)
    else:
        # Partition by ARM64 byte weight so each RPL has nearly identical PPC32 .text size!
        weights = [entries[a][0] - a for a in order]
        total_w = sum(weights)
        target_w = total_w / nparts
        buckets = [[] for _ in range(nparts)]
        cur_p = 0
        cur_w = 0
        for a, w in zip(order, weights):
            if cur_p + 1 < nparts and buckets[cur_p] and cur_w >= target_w:
                cur_p += 1
                cur_w = 0
            buckets[cur_p].append(a)
            cur_w += w
        for idx, b_order in enumerate(buckets):
            if not b_order:
                continue
            if only_parts is not None and idx not in only_parts:
                continue
            pname = f'{args.name}_p{idx}'
            pdir = os.path.join(args.outdir, pname)
            nhot = len(inline_addrs & set(b_order))
            print(f'  emitting {pname}: {len(b_order)} funcs ({nhot} hot inline)', file=sys.stderr)
            meta = emit_part(m, pname, b_order, entries, hle, pdir,
                             args.chunk, args.chunk_bytes, args.big_fn, restrict_direct=True,
                             inline_addrs=inline_addrs)
            meta['dir'] = pname
            parts_meta.append(meta)

    manifest = {
        'module': args.name,
        'base': base,
        'nso_size': m.nso.size,
        'text_size': m.nso.text[1],
        'build_id': m.nso.build_id,
        'unsupported': m.stats.get('unsupported', 0),
        'total_funcs_discovered': len(entries),
        'total_funcs_emitted': sum(p['fn_count'] for p in parts_meta),
        'total_arm_bytes_emitted': sum(p['arm_bytes'] for p in parts_meta),
        'parts': parts_meta,
    }
    write_if_changed(os.path.join(args.outdir, f'{args.name}_rpl_manifest.json'),
                     json.dumps(manifest, indent=2) + '\n')
    cold_stats = {k: v for k, v in sorted(m.stats.items()) if k.startswith('cold_')}
    print(f'{args.name}: wrote {len(parts_meta)} part(s), {sum(len(p["chunks"]) for p in parts_meta)} chunks, '
          f'arm_bytes={manifest["total_arm_bytes_emitted"]}, cold_bypass={cold_stats}, {time.time() - t0:.1f}s total', file=sys.stderr)


if __name__ == '__main__':
    main()
