"""AArch64 -> portable C static recompiler targeting Wii U Espresso (PPC32-BE, GCC 15.2) and hosts.

Zero __uint128_t, zero Clang-only builtins, zero inline AArch64 assembly.
All FP/SIMD/Crypto/CRC32 instructions lower via simd_c.py to compact out-of-line helpers in
runtime/core/simd_ops.c, and 64-bit flags/mulh/div/rbit/atomics call runtime/core/cpu_atomics.c.
"""

COND_NAMES = ['eq', 'ne', 'cs', 'cc', 'mi', 'pl', 'vs', 'vc', 'hi', 'ls', 'ge', 'lt', 'gt', 'le', 'al', 'nv']


class Unsupported(Exception):
    pass


def bits(w, lo, n):
    return (w >> lo) & ((1 << n) - 1)


def sext(v, n):
    return v - (1 << n) if v & (1 << (n - 1)) else v


def ones(n):
    return (1 << n) - 1


def ror(v, r, size):
    r %= size
    return ((v >> r) | (v << (size - r))) & ones(size) if r else v


def replicate(v, esize, size):
    out = 0
    for i in range(0, size, esize):
        out |= v << i
    return out


def decode_bit_masks(N, imms, immr, size, immediate):
    x = (N << 6) | (~imms & 0x3F)
    if x == 0:
        raise Unsupported('reserved bitmask')
    length = x.bit_length() - 1
    if length < 1:
        raise Unsupported('reserved bitmask')
    levels = ones(length)
    if immediate and (imms & levels) == levels:
        raise Unsupported('reserved bitmask')
    S = imms & levels
    R = immr & levels
    diff = (S - R) & 0x3F
    esize = 1 << length
    d = diff & ones(length)
    welem = ones(S + 1)
    telem = ones(d + 1)
    wmask = replicate(ror(welem, R, esize), esize, size)
    tmask = replicate(telem, esize, size)
    return wmask, tmask


def hx(v):
    return f'0x{v:x}ull'


# ---------------------------------------------------------------- register helpers

def X(r):
    return '0ull' if r == 31 else f'c->x[{r}]'


def XS(r):
    return 'c->sp' if r == 31 else f'c->x[{r}]'


def W(r):
    return '0u' if r == 31 else f'(uint32_t)c->x[{r}]'


def WS(r):
    return '(uint32_t)c->sp' if r == 31 else f'(uint32_t)c->x[{r}]'


def R(sf, r, sp=False):
    if sf:
        return XS(r) if sp else X(r)
    return WS(r) if sp else W(r)


def set_reg(sf, r, expr, sp=False):
    """Statement writing expr to Rd (zero-extending 32-bit results)."""
    if r == 31 and not sp:
        return f'(void)({expr});'
    dst = 'c->sp' if r == 31 else f'c->x[{r}]'
    if sf:
        return f'{dst} = (uint64_t)({expr});'
    return f'{dst} = (uint32_t)({expr});'


def shift_expr(sf, val, typ, amt):
    if amt == 0 and typ != 3:
        return val
    if typ == 0:
        return f'({val} << {amt})'
    if typ == 1:
        return f'({val} >> {amt})'
    if typ == 2:
        return f'(uint64_t)((int64_t){val} >> {amt})' if sf else f'(uint32_t)((int32_t){val} >> {amt})'
    return f'ROR{64 if sf else 32}({val}, {amt})'


def extend_expr(r, option, shift):
    base = X(r)
    e = {
        0: f'(uint64_t)(uint8_t){base}',
        1: f'(uint64_t)(uint16_t){base}',
        2: f'(uint64_t)(uint32_t){base}',
        3: base,
        4: f'(uint64_t)(int64_t)(int8_t){base}',
        5: f'(uint64_t)(int64_t)(int16_t){base}',
        6: f'(uint64_t)(int64_t)(int32_t){base}',
        7: base,
    }[option]
    return f'({e} << {shift})' if shift else e


def cond_expr(cond):
    return f'COND_{COND_NAMES[cond].upper()}(c)' if cond < 14 else '1'


# ---------------------------------------------------------------- instruction classes

class Insn:
    """Result of lifting one instruction."""
    __slots__ = ('kind', 'code', 'target', 'cond')

    def __init__(self, kind, code='', target=None, cond=None):
        self.kind = kind      # 'op', 'b', 'bcond', 'bl', 'blr', 'br', 'ret', 'trap'
        self.code = code      # C statements (for 'op'/'trap')
        self.target = target  # branch target (int) or register expr
        self.cond = cond


class Lifter:
    def __init__(self, base, simd='c', inline_mode=False, turbo_mem=False,
                 text_bytes=None, text_lo=0, text_hi=0):
        self.base = base
        self.inline_mode = inline_mode
        self.turbo_mem = turbo_mem
        self.text_bytes = text_bytes
        self.text_lo = text_lo
        self.text_hi = text_hi
        self._ld = 'HLD' if turbo_mem else 'LD'
        self._st = 'HST' if turbo_mem else 'ST'
        if simd != 'c':
            raise ValueError(f'switch-wiiu-recomp only supports portable simd=c, got {simd!r}')
        from simd_c import SimdC
        self.sc = SimdC(inline_mode=inline_mode, turbo_mem=turbo_mem)

    def lift(self, w, pc):
        """pc is absolute guest address. Returns an Insn."""
        op0 = bits(w, 25, 4)
        if (op0 & 0b1110) == 0b1000:
            return self.dp_imm(w, pc)
        if (op0 & 0b1110) == 0b1010:
            return self.branch_sys(w, pc)
        if (op0 & 0b0101) == 0b0100:
            return self.ldst(w, pc)
        if (op0 & 0b0111) == 0b0101:
            return self.dp_reg(w, pc)
        if (op0 & 0b0111) == 0b0111:
            return self.fp_simd(w, pc)
        return Insn('trap', f'rt_udf(c, {hx(pc)});')

    # ------------------------------------------------------------ data processing (imm)

    def dp_imm(self, w, pc):
        op = bits(w, 23, 3)
        sf = bits(w, 31, 1)
        rd, rn = bits(w, 0, 5), bits(w, 5, 5)
        if op in (0, 1):  # PC-relative (ADR / ADRP)
            imm = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21)
            if bits(w, 31, 1):
                val = (pc & ~0xFFF) + (imm << 12)
            else:
                val = pc + imm
            return Insn('op', set_reg(1, rd, hx(val & ones(64))))
        if op == 2:  # add/sub imm
            opc, S, sh = bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 1)
            imm12 = bits(w, 10, 12)
            imm = imm12 << (12 if sh else 0)
            if self.inline_mode:
                a = R(sf, rn, sp=True)
                ilit = hx(imm) if sf else f'0x{imm:x}u'
                if S:
                    fn = ('hot_subs' if opc else 'hot_adds') + ('64' if sf else '32')
                    return Insn('op', set_reg(sf, rd, f'{fn}(c, {a}, {ilit})'))
                return Insn('op', set_reg(sf, rd, f'{a} {"-" if opc else "+"} {ilit}', sp=True))
            if S:
                desc = rd | (rn << 5) | (sf << 10) | (opc << 11) | (sh << 12) | (imm12 << 13)
                return Insn('op', f'g_addsub_is(c, 0x{desc:x}u);')
            if sf:
                desc = rd | (rn << 5) | (opc << 10) | (sh << 11) | (imm12 << 12)
                return Insn('op', f'g_addi64(c, 0x{desc:x}u);')
            a = R(sf, rn, sp=True)
            return Insn('op', set_reg(sf, rd, f'{a} {"-" if opc else "+"} 0x{imm:x}u', sp=True))
        if op == 4:  # logical imm
            opc, N = bits(w, 29, 2), bits(w, 22, 1)
            if not sf and N:
                raise Unsupported('logical imm N=1 32-bit')
            size = 64 if sf else 32
            imm, _ = decode_bit_masks(N, bits(w, 10, 6), bits(w, 16, 6), size, True)
            a = R(sf, rn)
            ilit = hx(imm) if sf else f'0x{imm:x}u'
            if opc == 0:
                return Insn('op', set_reg(sf, rd, f'{a} & {ilit}', sp=True))
            if opc == 1:
                return Insn('op', set_reg(sf, rd, f'{a} | {ilit}', sp=True))
            if opc == 2:
                return Insn('op', set_reg(sf, rd, f'{a} ^ {ilit}', sp=True))
            lfn = f'hot_logic{size}' if self.inline_mode else f'logic{size}'
            return Insn('op', set_reg(sf, rd, f'{lfn}(c, {a} & {ilit})'))
        if op == 5:  # move wide
            opc, hw = bits(w, 29, 2), bits(w, 21, 2)
            if not sf and hw > 1:
                raise Unsupported('movw hw')
            imm = bits(w, 5, 16) << (hw * 16)
            lit = (lambda v: hx(v)) if sf else (lambda v: f'0x{v:x}u')
            if opc == 0:
                return Insn('op', set_reg(sf, rd, lit(~imm & ones(64 if sf else 32))))
            if opc == 2:
                return Insn('op', set_reg(sf, rd, lit(imm)))
            if opc == 3:
                mask = ~(0xFFFF << (hw * 16)) & ones(64 if sf else 32)
                return Insn('op', set_reg(sf, rd, f'({R(sf, rd)} & {lit(mask)}) | {lit(imm)}'))
            raise Unsupported('movw opc')
        if op == 6:  # bitfield
            opc, N = bits(w, 29, 2), bits(w, 22, 1)
            immr, imms = bits(w, 16, 6), bits(w, 10, 6)
            size = 64 if sf else 32
            if N != sf:
                raise Unsupported('bitfield N')
            wmask, tmask = decode_bit_masks(N, imms, immr, size, False)
            src = R(sf, rn)
            rot = f'ROR{size}({src}, {immr})' if immr else src
            lit = (lambda v: hx(v)) if sf else (lambda v: f'0x{v:x}u')
            if opc == 2:  # UBFM
                return Insn('op', set_reg(sf, rd, f'{rot} & {lit(wmask & tmask)}'))
            if opc == 0:  # SBFM
                top = f'(uint{size}_t)(-(int{size}_t)(({src} >> {imms}) & 1))'
                return Insn('op', set_reg(
                    sf, rd, f'({top} & {lit(~tmask & ones(size))}) | ({rot} & {lit(wmask & tmask)})'))
            if opc == 1:  # BFM
                dst = R(sf, rd)
                bot = f'(({dst} & {lit(~wmask & ones(size))}) | ({rot} & {lit(wmask)}))'
                return Insn('op', set_reg(
                    sf, rd, f'({dst} & {lit(~tmask & ones(size))}) | ({bot} & {lit(tmask)})'))
            raise Unsupported('bitfield opc')
        if op == 7:  # EXTR
            rm, lsb = bits(w, 16, 5), bits(w, 10, 6)
            size = 64 if sf else 32
            if lsb == 0:
                return Insn('op', set_reg(sf, rd, R(sf, rm)))
            return Insn('op', set_reg(
                sf, rd, f'({R(sf, rm)} >> {lsb}) | ((uint{size}_t){R(sf, rn)} << {size - lsb})'))
        raise Unsupported(f'dp_imm {w:08x}')

    # ------------------------------------------------------------ branches / system

    def branch_sys(self, w, pc):
        if bits(w, 26, 5) == 0b00101:  # B / BL
            t = (pc + sext(bits(w, 0, 26), 26) * 4) & ones(64)
            return Insn('bl' if bits(w, 31, 1) else 'b', target=t)
        if bits(w, 25, 7) == 0b0101010 and not bits(w, 4, 1):  # B.cond
            t = pc + sext(bits(w, 5, 19), 19) * 4
            cond = bits(w, 0, 4)
            if cond >= 14:
                return Insn('b', target=t)
            return Insn('bcond', target=t, cond=f'COND_{COND_NAMES[cond].upper()}(c)')
        if bits(w, 25, 6) == 0b011010:  # CBZ/CBNZ
            sf, nz, rt = bits(w, 31, 1), bits(w, 24, 1), bits(w, 0, 5)
            t = pc + sext(bits(w, 5, 19), 19) * 4
            return Insn('bcond', target=t, cond=f'{R(sf, rt)} {"!=" if nz else "=="} 0')
        if bits(w, 25, 6) == 0b011011:  # TBZ/TBNZ
            b = (bits(w, 31, 1) << 5) | bits(w, 19, 5)
            nz, rt = bits(w, 24, 1), bits(w, 0, 5)
            t = pc + sext(bits(w, 5, 14), 14) * 4
            return Insn('bcond', target=t, cond=f'(({X(rt)} >> {b}) & 1) {"!=" if nz else "=="} 0')
        if bits(w, 25, 7) == 0b1101011:  # branch register
            opc, rn = bits(w, 21, 4), bits(w, 5, 5)
            if bits(w, 16, 5) != 31 or bits(w, 10, 6) or bits(w, 0, 5):
                raise Unsupported('branch reg variant')
            if opc == 0:
                return Insn('br', target=X(rn))
            if opc == 1:
                return Insn('blr', target=X(rn))
            if opc == 2:
                return Insn('ret')
            raise Unsupported('branch reg opc')
        if bits(w, 24, 8) == 0b11010100:  # exception generation
            opc, ll, imm = bits(w, 21, 3), bits(w, 0, 5), bits(w, 5, 16)
            if opc == 0 and ll == 1:
                return Insn('op', f'rt_svc(c, {imm}, {hx(pc)});')
            if opc == 1 and ll == 0:
                return Insn('trap', f'rt_brk(c, {imm}, {hx(pc)});')
            raise Unsupported('exception')
        if bits(w, 22, 10) == 0b1101010100:
            return self.system(w, pc)
        raise Unsupported(f'branch_sys {w:08x}')

    def system(self, w, pc):
        L = bits(w, 21, 1)
        op0, op1, crn, crm, op2, rt = (bits(w, 19, 2), bits(w, 16, 3), bits(w, 12, 4),
                                       bits(w, 8, 4), bits(w, 5, 3), bits(w, 0, 5))
        if op0 == 0 and not L:
            if crn == 2 and op1 == 3 and rt == 31:  # hints
                return Insn('op', '/* hint */')
            if crn == 3 and op1 == 3 and rt == 31:  # barriers
                if op2 == 2:
                    return Insn('op', 'c->excl_addr = ~0ull;')
                return Insn('op', '__atomic_thread_fence(__ATOMIC_SEQ_CST);')
            raise Unsupported(f'pstate/system {w:08x}')
        if op0 == 1:  # SYS
            if not L and op1 == 3 and crn == 7 and crm == 4 and op2 == 1:  # DC ZVA
                mbase = 'mem' if self.turbo_mem else 'c->mem'
                return Insn('op', f'memset({mbase} + (uint32_t)({X(rt)} & ~63ull), 0, 64);')
            return Insn('op', '/* cache maintenance */')
        key = (op0, op1, crn, crm, op2)
        if L:  # MRS
            src = {
                (3, 3, 13, 0, 3): 'c->tpidrro',
                (3, 3, 13, 0, 2): 'c->tpidr',
                (3, 3, 14, 0, 0): '19200000ull',
                (3, 3, 14, 0, 1): 'rt_ticks()',
                (3, 3, 14, 0, 2): 'rt_ticks()',
                (3, 3, 4, 2, 0): 'c->nzcv',
                (3, 3, 4, 4, 0): 'c->fpcr',
                (3, 3, 4, 4, 1): 'c->fpsr',
                (3, 3, 0, 0, 7): '4ull',
                (3, 3, 0, 0, 1): '0x8444c004ull',
            }.get(key)
            if src is None:
                raise Unsupported(f'mrs {key}')
            return Insn('op', set_reg(1, rt, src))
        dst = {
            (3, 3, 13, 0, 2): 'c->tpidr = {v};',
            (3, 3, 4, 2, 0): 'c->nzcv = {v} & 0xf0000000ull;',
            (3, 3, 4, 4, 0): 'c->fpcr = {v} & 0x7c00000ull;',
            (3, 3, 4, 4, 1): 'c->fpsr = {v} & 0xf800009full;',
        }.get(key)
        if dst is None:
            raise Unsupported(f'msr {key}')
        return Insn('op', dst.format(v=X(rt)))

    # ------------------------------------------------------------ loads / stores

    def ldst(self, w, pc):
        V = bits(w, 26, 1)
        if V:
            if bits(w, 27, 3) == 0b011 and bits(w, 24, 2) == 0 and self.text_bytes is not None:
                opc, rt = bits(w, 30, 2), bits(w, 0, 5)
                if opc in (0, 1, 2):
                    addr = (pc + sext(bits(w, 5, 19), 19) * 4) & ones(64)
                    nbytes = 4 << opc
                    if self.text_lo <= addr and addr + nbytes <= self.text_hi:
                        off = addr - self.text_lo
                        raw = bytes(self.text_bytes[off:off + nbytes]).ljust(16, b'\x00')
                        lo = int.from_bytes(raw[:8], 'little')
                        hi = int.from_bytes(raw[8:16], 'little')
                        return Insn('op', f'{{ uint8_t *_vd = c->v[{rt}].b; le_st64(_vd, {hx(lo)}); le_st64(_vd + 8, {hx(hi)}); }}')
            return Insn('op', self.sc.ldst(w, pc))
        if bits(w, 24, 6) == 0b001000:
            return self.ldst_excl(w, pc)
        if bits(w, 27, 3) == 0b011 and bits(w, 24, 2) == 0:  # literal
            opc, rt = bits(w, 30, 2), bits(w, 0, 5)
            addr = (pc + sext(bits(w, 5, 19), 19) * 4) & ones(64)
            if opc in (0, 1, 2) and self.text_bytes is not None:
                nbytes = 8 if opc == 1 else 4
                if self.text_lo <= addr and addr + nbytes <= self.text_hi:
                    off = addr - self.text_lo
                    val = int.from_bytes(self.text_bytes[off:off + nbytes], 'little')
                    if opc == 0:
                        return Insn('op', set_reg(0, rt, f'0x{val:x}u'))
                    if opc == 1:
                        return Insn('op', set_reg(1, rt, hx(val)))
                    sval = (val - (1 << 32)) if (val & 0x80000000) else val
                    return Insn('op', set_reg(1, rt, hx(sval & ones(64))))
            if opc == 0:
                return Insn('op', set_reg(0, rt, f'{self._ld}32({hx(addr)})'))
            if opc == 1:
                if self.inline_mode:
                    return Insn('op', set_reg(1, rt, f'{self._ld}64({hx(addr)})'))
                return Insn('op', f'g_ld64_r(c, {rt}, 0x{addr & 0xFFFFFFFF:x}u);')
            if opc == 2:
                return Insn('op', set_reg(1, rt, f'(int64_t)(int32_t){self._ld}32({hx(addr)})'))
            return Insn('op', '/* prfm */')
        if bits(w, 27, 3) == 0b101:
            return self.ldst_pair(w)
        if bits(w, 27, 3) == 0b111:
            return self.ldst_reg(w)
        raise Unsupported(f'ldst {w:08x}')

    def ldst_excl(self, w, pc):
        size, o2, L, o1, rs, o0, rn, rt = (bits(w, 30, 2), bits(w, 23, 1), bits(w, 22, 1), bits(w, 21, 1),
                                           bits(w, 16, 5), bits(w, 15, 1), bits(w, 5, 5), bits(w, 0, 5))
        nbits = 8 << size
        addr = XS(rn)
        if o1:
            raise Unsupported('exclusive pair / CAS')
        if o2 == 0:
            if L:
                return Insn('op', set_reg(1, rt, f'ldx{nbits}(c, {addr})'))
            return Insn('op', f'{{ uint32_t st = stx{nbits}(c, {addr}, {X(rt)}); {set_reg(0, rs, "st")} }}')
        if L:
            if self.inline_mode and nbits in (8, 32):
                if self.turbo_mem:
                    return Insn('op', set_reg(1, rt, f'turbo_lda{nbits}_m(mem, {addr})'))
                return Insn('op', set_reg(1, rt, f'hot_lda{nbits}(c, {addr})'))
            return Insn('op', set_reg(1, rt, f'lda{nbits}(c, {addr})'))
        return Insn('op', f'stl{nbits}(c, {addr}, {X(rt)});')

    def ldst_pair(self, w):
        opc, mode, L = bits(w, 30, 2), bits(w, 23, 2), bits(w, 22, 1)
        imm7_raw = bits(w, 15, 7)
        rt2, rn, rt = bits(w, 10, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc == 3:
            raise Unsupported('pair opc 3')
        if self.inline_mode:
            scale = 3 if opc == 2 else 2
            off = sext(imm7_raw, 7) << scale
            step = 1 << scale
            post = (mode == 1)
            wb = mode in (1, 3)
            off_u = off & ones(64)
            if self.turbo_mem and not wb:
                off32 = off & 0xFFFFFFFF
                ea_expr = f'(uint32_t){XS(rn)} + 0x{off32:x}u' if off32 else f'(uint32_t){XS(rn)}'
                parts = [f'uint32_t ea_ = {ea_expr};']
            elif self.turbo_mem and wb:
                parts = [f'uint64_t b_ = {XS(rn)};', f'uint64_t nb_ = b_ + {hx(off_u)};',
                         f'uint32_t ea_ = (uint32_t)({"b_" if post else "nb_"});']
            else:
                parts = [f'uint64_t b_ = {XS(rn)};']
                ea_expr = 'b_' if post else (f'b_ + {hx(off_u)}' if off else 'b_')
                parts.append(f'uint64_t ea_ = {ea_expr};')
            if L:
                if opc == 2:
                    parts.append(f'uint64_t v0_ = {self._ld}64(ea_), v1_ = {self._ld}64(ea_ + 8u);')
                elif opc == 1:
                    parts.append(f'uint64_t v0_ = (uint64_t)(int64_t)(int32_t){self._ld}32(ea_), v1_ = (uint64_t)(int64_t)(int32_t){self._ld}32(ea_ + 4u);')
                else:
                    parts.append(f'uint64_t v0_ = (uint64_t){self._ld}32(ea_), v1_ = (uint64_t){self._ld}32(ea_ + 4u);')
                if wb:
                    nb = 'nb_' if self.turbo_mem else (f'ea_ + {hx(off_u)}' if post else 'ea_')
                    parts.append(f'{XS(rn)} = {nb};')
                if rt != 31:
                    parts.append(f'c->x[{rt}] = v0_;')
                if rt2 != 31:
                    parts.append(f'c->x[{rt2}] = v1_;')
            else:
                if opc == 2:
                    parts.append(f'{self._st}64(ea_, {X(rt)}); {self._st}64(ea_ + 8u, {X(rt2)});')
                else:
                    parts.append(f'{self._st}32(ea_, {W(rt)}); {self._st}32(ea_ + {step}u, {W(rt2)});')
                if wb:
                    nb = 'nb_' if self.turbo_mem else (f'ea_ + {hx(off_u)}' if post else 'ea_')
                    parts.append(f'{XS(rn)} = {nb};')
            return Insn('op', '{ ' + ' '.join(parts) + ' }')
        desc = rt | (rt2 << 5) | (rn << 10) | (mode << 15) | (imm7_raw << 17)
        if opc == 2:
            fn = 'g_ldp64_d' if L else 'g_stp64_d'
            return Insn('op', f'{fn}(c, 0x{desc:x}u);')
        if L:
            if opc == 1:
                desc |= 1 << 24
            return Insn('op', f'g_ldp32_d(c, 0x{desc:x}u);')
        return Insn('op', f'g_stp32_d(c, 0x{desc:x}u);')

    def _emit_inline_ldst(self, rt, size, opc, ea_expr):
        nbits = 8 << size
        if opc == 0:
            val = X(rt) if size == 3 else W(rt)
            return f'{self._st}{nbits}({ea_expr}, {val});'
        if opc == 1:
            return set_reg(size == 3, rt, f'{self._ld}{nbits}({ea_expr})')
        return set_reg(opc == 2, rt, f'(int64_t)(int{nbits}_t){self._ld}{nbits}({ea_expr})')

    def ldst_reg(self, w):
        size, opc, rn, rt = bits(w, 30, 2), bits(w, 22, 2), bits(w, 5, 5), bits(w, 0, 5)
        if size == 3 and opc >= 2:
            return Insn('op', '/* prfm */')
        if size == 2 and opc == 3:
            raise Unsupported('ldst size2 opc3')
        if bits(w, 24, 2) == 1:  # unsigned immediate offset
            imm12 = bits(w, 10, 12)
            if self.inline_mode:
                off = imm12 << size
                ea = f'(uint32_t){XS(rn)} + 0x{off:x}u' if off else f'(uint32_t){XS(rn)}'
                return Insn('op', self._emit_inline_ldst(rt, size, opc, ea))
            desc = rt | (rn << 5) | (imm12 << 10)
            if opc == 0:
                fn = ('g_st8_u', 'g_st16_u', 'g_st32_u', 'g_st64_u')[size]
                return Insn('op', f'{fn}(c, 0x{desc:x}u);')
            if opc == 1:
                fn = ('g_ld8_u', 'g_ld16_u', 'g_ld32_u', 'g_ld64_u')[size]
                return Insn('op', f'{fn}(c, 0x{desc:x}u);')
            desc |= (size << 22) | ((1 if opc == 2 else 0) << 24)
            return Insn('op', f'g_lds_u(c, 0x{desc:x}u);')
        kind = bits(w, 10, 2)
        if bits(w, 21, 1):  # register offset
            if kind != 2:
                raise Unsupported('ldst reg atomic/pac')
            rm, option, S = bits(w, 16, 5), bits(w, 13, 3), bits(w, 12, 1)
            if option not in (2, 3, 6, 7):
                raise Unsupported('ldst reg option')
            if self.inline_mode:
                sh = size if S else 0
                idx_e = f'({W(rm)} << {sh})' if sh else W(rm)
                ea = f'({WS(rn)} + {idx_e})'
                return Insn('op', self._emit_inline_ldst(rt, size, opc, ea))
            desc = rt | (rn << 5) | (rm << 10) | (size << 15) | (opc << 17) | (option << 19) | (S << 22)
            return Insn('op', f'g_ldst_x(c, 0x{desc:x}u);')
        imm9_raw = bits(w, 12, 9)
        if self.inline_mode:
            imm9 = sext(imm9_raw, 9)
            imm9_u = imm9 & ones(64)
            post = (kind == 1)
            wb = kind in (1, 3)
            if not wb:
                imm9_32 = imm9 & 0xFFFFFFFF
                ea = f'(uint32_t){XS(rn)} + 0x{imm9_32:x}u' if imm9 else f'(uint32_t){XS(rn)}'
                return Insn('op', self._emit_inline_ldst(rt, size, opc, ea))
            parts = [f'uint64_t b_ = {XS(rn)};']
            ea_expr = 'b_' if post else f'b_ + {hx(imm9_u)}'
            nb_expr = f'b_ + {hx(imm9_u)}' if post else 'ea_'
            parts.append(f'uint64_t ea_ = {ea_expr};')
            if opc == 0:
                parts.append(self._emit_inline_ldst(rt, size, opc, 'ea_'))
                parts.append(f'{XS(rn)} = {nb_expr};')
            else:
                nbits = 8 << size
                if opc == 1:
                    parts.append(f'uint64_t v_ = (uint64_t){self._ld}{nbits}(ea_);')
                else:
                    raw = f'(uint64_t)(int64_t)(int{nbits}_t){self._ld}{nbits}(ea_)'
                    parts.append(f'uint64_t v_ = {raw if opc == 2 else f"(uint64_t)(uint32_t)({raw})"};')
                parts.append(f'{XS(rn)} = {nb_expr};')
                if rt != 31:
                    parts.append(f'c->x[{rt}] = v_;')
            return Insn('op', '{ ' + ' '.join(parts) + ' }')
        desc = rt | (rn << 5) | (size << 10) | (opc << 12) | (kind << 14) | (imm9_raw << 16)
        return Insn('op', f'g_ldst_s(c, 0x{desc:x}u);')

    # ------------------------------------------------------------ data processing (reg)

    def dp_reg(self, w, pc):
        sf = bits(w, 31, 1)
        rd, rn, rm = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
        size = 64 if sf else 32
        op1 = bits(w, 28, 1)
        if not op1:
            if bits(w, 24, 4) == 0b1010:  # logical shifted
                opc, sh, N, amt = bits(w, 29, 2), bits(w, 22, 2), bits(w, 21, 1), bits(w, 10, 6)
                if not sf and amt >= 32:
                    raise Unsupported('logical shift amount')
                if sf and opc == 1 and sh == 0 and N == 0 and amt == 0 and rn == 31 and rd != 31 and rm != 31:
                    if self.inline_mode:
                        return Insn('op', set_reg(1, rd, X(rm)))
                    desc = rd | (rm << 5)
                    return Insn('op', f'g_mov64(c, 0x{desc:x}u);')
                b = shift_expr(sf, R(sf, rm), sh, amt)
                if N:
                    b = f'(uint{size}_t)~{b}'
                a = R(sf, rn)
                expr = {0: f'{a} & {b}', 1: f'{a} | {b}', 2: f'{a} ^ {b}', 3: f'{a} & {b}'}[opc]
                if opc == 3:
                    lfn = f'hot_logic{size}' if self.inline_mode else f'logic{size}'
                    return Insn('op', set_reg(sf, rd, f'{lfn}(c, (uint{size}_t)({expr}))'))
                return Insn('op', set_reg(sf, rd, expr))
            if bits(w, 24, 4) == 0b1011:  # add/sub shifted or extended
                op, S = bits(w, 30, 1), bits(w, 29, 1)
                if bits(w, 21, 1) == 0:
                    sh, amt = bits(w, 22, 2), bits(w, 10, 6)
                    if sh == 3:
                        raise Unsupported('add shift ror')
                    if S and not self.inline_mode:
                        desc = rd | (rn << 5) | (rm << 10) | (sf << 15) | (op << 16) | (sh << 17) | (amt << 19)
                        return Insn('op', f'g_addsub_rs(c, 0x{desc:x}u);')
                    a = R(sf, rn)
                    b = shift_expr(sf, R(sf, rm), sh, amt)
                    sp_ok = False
                else:
                    if bits(w, 22, 2):
                        raise Unsupported('add ext opt')
                    option, amt = bits(w, 13, 3), bits(w, 10, 3)
                    a = R(sf, rn, sp=True)
                    b = extend_expr(rm, option, amt)
                    if not sf:
                        b = f'(uint32_t)({b})'
                    sp_ok = not S
                if S:
                    pfx = 'hot_' if self.inline_mode else ''
                    fn = pfx + ('subs' if op else 'adds') + str(size)
                    return Insn('op', set_reg(sf, rd, f'{fn}(c, {a}, (uint{size}_t)({b}))'))
                return Insn('op', set_reg(sf, rd, f'{a} {"-" if op else "+"} {b}', sp=sp_ok))
            raise Unsupported(f'dp_reg {w:08x}')
        op2 = bits(w, 21, 4)
        if bits(w, 24, 4) == 0b1011:  # 3-source
            op54, op31, o0, ra = bits(w, 29, 2), bits(w, 21, 3), bits(w, 15, 1), bits(w, 10, 5)
            if op54:
                raise Unsupported('dp3 op54')
            sgn = '-' if o0 else '+'
            if op31 == 0:
                return Insn('op', set_reg(sf, rd, f'{R(sf, ra)} {sgn} {R(sf, rn)} * {R(sf, rm)}'))
            if op31 == 1:
                return Insn('op', set_reg(1, rd, f'{X(ra)} {sgn} (uint64_t)((int64_t)(int32_t){W(rn)} * (int64_t)(int32_t){W(rm)})'))
            if op31 == 5:
                return Insn('op', set_reg(1, rd, f'{X(ra)} {sgn} (uint64_t){W(rn)} * (uint64_t){W(rm)}'))
            if op31 == 2:  # SMULH (portable out-of-line, zero __int128)
                return Insn('op', set_reg(1, rd, f'smulh64({X(rn)}, {X(rm)})'))
            if op31 == 6:  # UMULH (portable out-of-line, zero __uint128_t)
                return Insn('op', set_reg(1, rd, f'umulh64({X(rn)}, {X(rm)})'))
            raise Unsupported('dp3')
        if op2 == 0:  # add/sub with carry
            op, S = bits(w, 30, 1), bits(w, 29, 1)
            fn = ('sbc' if op else 'adc') + ('s' if S else '') + str(size)
            return Insn('op', set_reg(sf, rd, f'{fn}(c, {R(sf, rn)}, {R(sf, rm)})'))
        if op2 == 2:  # conditional compare
            op, imm_form, cond, nzcv = bits(w, 30, 1), bits(w, 11, 1), bits(w, 12, 4), bits(w, 0, 4)
            b = (hx(rm) if sf else f'0x{rm:x}u') if imm_form else R(sf, rm)
            pfx = 'hot_' if self.inline_mode else ''
            fn = pfx + ('subs' if op else 'adds') + str(size)
            return Insn('op', f'if ({cond_expr(cond)}) (void){fn}(c, {R(sf, rn)}, {b}); '
                              f'else c->nzcv = {hx(nzcv << 28)};')
        if op2 == 4:  # conditional select
            op, o2, cond = bits(w, 30, 1), bits(w, 10, 2), bits(w, 12, 4)
            if (op, o2) not in ((0, 0), (0, 1), (1, 0), (1, 1)):
                raise Unsupported('csel variant')
            if self.inline_mode:
                a = R(sf, rn)
                b = R(sf, rm)
                if (op, o2) == (0, 1):
                    b = f'({b} + {"1ull" if sf else "1u"})'
                elif (op, o2) == (1, 0):
                    b = f'(~{b})'
                elif (op, o2) == (1, 1):
                    b = f'({"0ull" if sf else "0u"} - {b})'
                return Insn('op', set_reg(sf, rd, f'({cond_expr(cond)} ? {a} : {b})'))
            desc = rd | (rn << 5) | (rm << 10) | (cond << 15) | (sf << 19) | (op << 20) | (o2 << 21)
            return Insn('op', f'g_csel(c, 0x{desc:x}u);')
        if op2 == 6:
            opcode = bits(w, 10, 6)
            if bits(w, 30, 1):  # 1-source
                if bits(w, 16, 5):
                    raise Unsupported('dp1 opcode2')
                a = R(sf, rn)
                expr = {
                    0: f'rbit{size}({a})',
                    1: f'rev16_{size}({a})',
                    2: f'__builtin_bswap32({a})' if not sf else f'rev32_64({a})',
                    3: f'__builtin_bswap64({a})' if sf else None,
                    4: f'clz{size}({a})',
                    5: f'cls{size}({a})',
                }.get(opcode)
                if expr is None:
                    raise Unsupported('dp1')
                return Insn('op', set_reg(sf, rd, expr))
            if 16 <= opcode <= 23:  # CRC32 / CRC32C
                return Insn('op', self.sc.crc(w))
            a, b = R(sf, rn), R(sf, rm)
            expr = {
                2: f'udiv{size}({a}, {b})',
                3: f'sdiv{size}({a}, {b})',
                8: f'{a} << ({b} & {size - 1})',
                9: f'{a} >> ({b} & {size - 1})',
                10: f'(uint{size}_t)((int{size}_t){a} >> ({b} & {size - 1}))',
                11: f'ROR{size}({a}, {b} & {size - 1})',
            }.get(opcode)
            if expr is None:
                raise Unsupported('dp2')
            return Insn('op', set_reg(sf, rd, expr))
        raise Unsupported(f'dp_reg {w:08x}')

    # ------------------------------------------------------------ FP / SIMD data processing

    def fp_simd(self, w, pc):
        return Insn('op', self.sc.dp(w, pc))
