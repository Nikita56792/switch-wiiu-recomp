"""Portable C lowering of AArch64 FP / AdvSIMD / Crypto / CRC32 for PPC32-BE (Wii U Espresso) & hosts.

Every encoding is decoded at lift time and lowered to a compact out-of-line helper call declared in
runtime/include/simd.h and implemented in runtime/core/simd_ops.c.
Zero __uint128_t, zero Clang-only builtins, 100% canonical-LE V128 safe on Big-Endian and Little-Endian.
Covers ARMv8.0-A + Crypto + CRC32 (Switch Cortex-A57).
"""
from lifter import COND_NAMES, Unsupported, W, WS, X, XS, bits, extend_expr, hx, set_reg, sext


def lop(name, u=0):
    """C name of a lane op (enum in runtime/include/simd.h), with the unsigned flag."""
    return f'LOP_{name}' + (' | LOP_U' if u else '')


def cond(c):
    return f'COND_{COND_NAMES[c].upper()}(c)' if c < 14 else '1'


def gen(op, sz, ne, d, szd, offd, keep, n, szn, offn, m=-1, szm=0, offm=0, bidx=-1, bimm=0):
    return (f'sl_gen(c, {op}, {sz}, {ne}, {d}, {szd}, {offd}, {keep}, {n}, {szn}, {offn}, {m}, {szm}, {offm}, '
            f'{bidx}, {hx(bimm)});')


def same(op, sz, ne, d, n, m=-1, bimm=0, bidx=-1):
    """Lane-wise op, all operands the same size."""
    return gen(op, sz, ne, d, sz, 0, 0, n, sz, 0, m, sz, 0, bidx, bimm)


def vbin(vop, Q, sz, d, n, m):
    base = d | (n << 5) | (m << 10) | (sz << 15) | (Q << 17)
    return f'v_bin_p(c, 0x{base:x}u | ((uint32_t){vop} << 18));'


def lanes(Q, sz):
    return (8 << Q) >> sz


FOP3 = {  # vector three-same FP: (U, a, opcode) -> FOP
    (0, 0, 0b11000): 'FOP_MAXNM', (0, 0, 0b11010): 'FOP_ADD', (0, 0, 0b11011): 'FOP_MULX',
    (0, 0, 0b11110): 'FOP_MAX', (0, 0, 0b11111): 'FOP_RECPS',
    (0, 1, 0b11000): 'FOP_MINNM', (0, 1, 0b11010): 'FOP_SUB', (0, 1, 0b11110): 'FOP_MIN', (0, 1, 0b11111): 'FOP_RSQRTS',
    (1, 0, 0b11011): 'FOP_MUL', (1, 0, 0b11111): 'FOP_DIV', (1, 1, 0b11010): 'FOP_ABD',
}
FPAIRV = {
    (1, 0, 0b11000): 'FOP_MAXNM', (1, 1, 0b11000): 'FOP_MINNM', (1, 0, 0b11010): 'FOP_ADD',
    (1, 0, 0b11110): 'FOP_MAX', (1, 1, 0b11110): 'FOP_MIN',
}
FCMP3 = {
    (0, 0, 0b11100): 0, (1, 0, 0b11100): 1, (1, 1, 0b11100): 2,
    (1, 0, 0b11101): 3, (1, 1, 0b11101): 4,
}


def vfp_expand_imm(imm8, N):
    E = 8 if N == 32 else 11
    F = N - E - 1
    sign = imm8 >> 7
    b6 = (imm8 >> 6) & 1
    exp = ((b6 ^ 1) << (E - 1)) | ((((1 << (E - 3)) - 1) if b6 else 0) << 2) | ((imm8 >> 4) & 3)
    frac = (imm8 & 15) << (F - 4)
    return (sign << (N - 1)) | (exp << F) | frac


def simd_expand_imm(op, cmode, imm8):
    c = cmode >> 1
    if c == 0:
        imm = (imm8 << 32) | imm8
    elif c == 1:
        imm = ((imm8 << 8) << 32) | (imm8 << 8)
    elif c == 2:
        imm = ((imm8 << 16) << 32) | (imm8 << 16)
    elif c == 3:
        imm = ((imm8 << 24) << 32) | (imm8 << 24)
    elif c == 4:
        imm = sum(imm8 << s for s in range(0, 64, 16))
    elif c == 5:
        imm = sum((imm8 << 8) << s for s in range(0, 64, 16))
    elif c == 6:
        v = ((imm8 << 8) | 0xFF) if not (cmode & 1) else ((imm8 << 16) | 0xFFFF)
        imm = (v << 32) | v
    else:
        if not (cmode & 1) and not op:
            imm = sum(imm8 << s for s in range(0, 64, 8))
        elif not (cmode & 1) and op:
            imm = 0
            for i in range(8):
                if (imm8 >> i) & 1:
                    imm |= 0xFF << (8 * i)
        elif (cmode & 1) and not op:
            v = vfp_expand_imm(imm8, 32)
            imm = (v << 32) | v
        else:
            imm = vfp_expand_imm(imm8, 64)
    return imm


class SimdC:
    """FP/SIMD decoder emitting compact out-of-line C calls (or fast inline ops when inline_mode=True)."""

    def __init__(self, inline_mode=False, turbo_mem=False):
        self.inline_mode = inline_mode
        self.turbo_mem = turbo_mem
        self.turbo_simd = inline_mode

    # ------------------------------------------------------------ top level

    def dp(self, w, pc):
        op0, op1, op2, op3 = bits(w, 28, 4), bits(w, 23, 2), bits(w, 19, 4), bits(w, 10, 9)
        if op0 == 0b0100 and not (op1 & 2) and (op2 & 7) == 5 and (op3 & 0b110000011) == 0b10:
            return self.crypto_aes(w)
        if op0 == 0b0101 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 0:
            return self.crypto_sha3(w)
        if op0 == 0b0101 and not (op1 & 2) and (op2 & 7) == 5 and (op3 & 0b110000011) == 0b10:
            return self.crypto_sha2(w)
        if (op0 & 0b1101) == 0b0101:  # AdvSIMD scalar
            if op1 == 0 and not (op2 & 0b1100) and (op3 & 0b000100001) == 1:
                return self.scalar_copy(w)
            if not (op1 & 2) and (op2 & 7) == 4 and (op3 & 0b110000011) == 0b10:
                return self.misc2(w, scalar=True)
            if not (op1 & 2) and (op2 & 7) == 6 and (op3 & 0b110000011) == 0b10:
                return self.scalar_pairwise(w)
            if not (op1 & 2) and (op2 & 4) and (op3 & 3) == 0:
                return self.three_diff(w, scalar=True)
            if not (op1 & 2) and (op2 & 4) and (op3 & 1):
                return self.three_same(w, scalar=True)
            if op1 == 2 and (op3 & 1):
                return self.shift_imm(w, scalar=True)
            if (op1 & 2) and not (op3 & 1):
                return self.indexed(w, scalar=True)
            raise Unsupported(f'simd scalar {w:08x}')
        if (op0 & 0b1011) == 0 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 0:
            return self.tbl(w)
        if (op0 & 0b1011) == 0 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100011) == 2:
            return self.permute(w)
        if (op0 & 0b1011) == 0b0010 and not (op1 & 2) and not (op2 & 4) and (op3 & 0b000100001) == 0:
            return self.ext(w)
        if (op0 & 0b1001) == 0:  # AdvSIMD vector
            if op1 == 0 and not (op2 & 0b1100) and (op3 & 0b000100001) == 1:
                return self.copy(w)
            if not (op1 & 2) and (op2 & 4) and (op3 & 1):
                return self.three_same(w)
            if not (op1 & 2) and (op2 & 4) and (op3 & 3) == 0:
                return self.three_diff(w)
            if not (op1 & 2) and (op2 & 7) == 4 and (op3 & 0b110000011) == 0b10:
                return self.misc2(w)
            if not (op1 & 2) and (op2 & 7) == 6 and (op3 & 0b110000011) == 0b10:
                return self.across(w)
            if op1 == 2 and op2 == 0 and (op3 & 1):
                return self.modimm(w)
            if op1 == 2 and op2 and (op3 & 1):
                return self.shift_imm(w)
            if (op1 & 2) and not (op3 & 1):
                return self.indexed(w)
            raise Unsupported(f'simd vector {w:08x}')
        if (op0 & 0b0101) == 0b0001:  # scalar FP
            if bits(w, 29, 1) or (bits(w, 31, 1) and (op1 & 2 or (op2 & 4 and op3 & 0b111111))):
                raise Unsupported('fp M/S')
            if op1 & 2:
                return self.fp_dp3(w)
            if not (op2 & 4):
                return self.fp_fixed(w)
            if (op3 & 0b111111) == 0:
                return self.fp_int(w)
            if (op3 & 0b11111) == 0b10000:
                return self.fp_dp1(w)
            if (op3 & 0b1111) == 0b1000:
                return self.fp_cmp(w)
            if (op3 & 0b111) == 0b100:
                return self.fp_imm(w)
            if (op3 & 3) == 1:
                return self.fp_ccmp(w)
            if (op3 & 3) == 2:
                return self.fp_dp2(w)
            if (op3 & 3) == 3:
                return self.fp_csel(w)
            raise Unsupported('fp op3')
        raise Unsupported(f'fp/simd {w:08x}')

    # ------------------------------------------------------------ crypto

    def crypto_aes(self, w):
        if bits(w, 22, 2):
            raise Unsupported('aes size')
        opc = bits(w, 12, 5)
        if opc not in (4, 5, 6, 7):
            raise Unsupported('aes opcode')
        return f'sv_aes(c, {opc - 4}, {bits(w, 0, 5)}, {bits(w, 5, 5)});'

    def crypto_sha3(self, w):
        if bits(w, 22, 2):
            raise Unsupported('sha size')
        opc, d, n, m = bits(w, 12, 3), bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
        if opc < 3:
            return f'sv_sha1hash(c, {opc}, {d}, {n}, {m});'
        if opc == 3:
            return f'sv_sha_misc(c, 0, {d}, {n}, {m});'
        if opc in (4, 5):
            return f'sv_sha256hash(c, {int(opc == 4)}, {d}, {n}, {m});'
        if opc == 6:
            return f'sv_sha_misc(c, 3, {d}, {n}, {m});'
        raise Unsupported('sha3 opcode')

    def crypto_sha2(self, w):
        if bits(w, 22, 2):
            raise Unsupported('sha size')
        opc, d, n = bits(w, 12, 5), bits(w, 0, 5), bits(w, 5, 5)
        op = {0: 4, 1: 1, 2: 2}.get(opc)
        if op is None:
            raise Unsupported('sha2 opcode')
        return f'sv_sha_misc(c, {op}, {d}, {n}, 0);'

    # ------------------------------------------------------------ copy / permute / table

    @staticmethod
    def _imm5(imm5):
        if not imm5 & 15:
            raise Unsupported('copy imm5')
        sz = (imm5 & -imm5).bit_length() - 1
        return sz, imm5 >> (sz + 1)

    def scalar_copy(self, w):
        if bits(w, 29, 1) or bits(w, 11, 4):
            raise Unsupported('scalar copy')
        sz, idx = self._imm5(bits(w, 16, 5))
        if sz > 3:
            raise Unsupported('scalar dup size')
        d, n = bits(w, 0, 5), bits(w, 5, 5)
        if self.turbo_simd:
            return f'turbo_v_copy_scalar_dup(c, {sz}, {d}, {n}, {idx});'
        return f'v_copy_scalar_dup(c, {sz}, {d}, {n}, {idx});'

    def copy(self, w):
        Q, op, imm5, imm4 = bits(w, 30, 1), bits(w, 29, 1), bits(w, 16, 5), bits(w, 11, 4)
        d, n = bits(w, 0, 5), bits(w, 5, 5)
        sz, idx = self._imm5(imm5)
        if sz > 3:
            raise Unsupported('copy size')
        if op:
            if not Q:
                raise Unsupported('ins elem Q')
            idx2 = imm4 >> sz
            if self.turbo_simd:
                return f'turbo_v_copy_ins_elem(c, {sz}, {d}, {idx}, {n}, {idx2});'
            return f'v_copy_ins_elem(c, {sz}, {d}, {idx}, {n}, {idx2});'
        if imm4 == 0:  # DUP (element)
            if sz == 3 and not Q:
                raise Unsupported('dup 1d')
            if self.turbo_simd:
                return f'turbo_v_copy_dup_elem(c, {Q}, {sz}, {d}, {n}, {idx});'
            return f'v_copy_dup_elem(c, {Q}, {sz}, {d}, {n}, {idx});'
        if imm4 == 1:  # DUP (general)
            if sz == 3 and not Q:
                raise Unsupported('dup 1d')
            if self.inline_mode and sz == 2:
                return f'turbo_v_copy_dup_gen_s(&c->v[{d}], {W(n)}, {Q});'
            return f'v_copy_dup_gen(c, {Q}, {sz}, {d}, {X(n)});'
        if imm4 == 3:  # INS (general)
            if not Q:
                raise Unsupported('ins Q')
            if self.inline_mode and sz == 2:
                return f'turbo_v_copy_ins_gen_s(&c->v[{d}], {W(n)}, {idx});'
            return f'v_copy_ins_gen(c, {sz}, {d}, {idx}, {X(n)});'
        if imm4 == 5:  # SMOV
            if sz >= 2 + Q:
                raise Unsupported('smov size')
            st = ('int8_t', 'int16_t', 'int32_t')[sz]
            return set_reg(Q, d, f'(uint64_t)(int64_t)({st})v_get{8 << sz}(&c->v[{n}], {idx})')
        if imm4 == 7:  # UMOV
            if (Q and sz != 3) or (not Q and sz == 3):
                raise Unsupported('umov size')
            return set_reg(Q, d, f'v_get{8 << sz}(&c->v[{n}], {idx})')
        raise Unsupported('copy imm4')

    def permute(self, w):
        Q, sz, m, opc, n, d = bits(w, 30, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 12, 3), bits(w, 5, 5), bits(w, 0, 5)
        if opc in (0, 4) or (sz == 3 and not Q):
            raise Unsupported('permute')
        part = opc >> 2
        kind = opc & 3
        if self.turbo_simd and sz == 2:
            return f'turbo_v_permute(c, {kind}, {part}, {Q}, {d}, {n}, {m});'
        return f'v_permute(c, {kind}, {part}, {Q}, {sz}, {d}, {n}, {m});'

    def ext(self, w):
        Q, m, imm4, n, d = bits(w, 30, 1), bits(w, 16, 5), bits(w, 11, 4), bits(w, 5, 5), bits(w, 0, 5)
        if bits(w, 22, 2) or (not Q and imm4 >= 8):
            raise Unsupported('ext')
        if self.turbo_simd and (imm4 & 3) == 0:
            return f'turbo_v_ext(c, {Q}, {imm4}, {d}, {n}, {m});'
        return f'v_ext(c, {Q}, {imm4}, {d}, {n}, {m});'

    def tbl(self, w):
        Q, m, ln, op, n, d = bits(w, 30, 1), bits(w, 16, 5), bits(w, 13, 2), bits(w, 12, 1), bits(w, 5, 5), bits(w, 0, 5)
        if bits(w, 22, 2):
            raise Unsupported('tbl op2')
        if self.inline_mode:
            return f'hot_sv_tbl(c, {Q}, {ln}, {op}, {d}, {n}, {m});'
        return f'sv_tbl(c, {Q}, {ln}, {op}, {d}, {n}, {m});'

    # ------------------------------------------------------------ three same

    def three_same(self, w, scalar=False):
        Q, U, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 11, 5),
                                  bits(w, 5, 5), bits(w, 0, 5))
        if opc >= 0b11000:
            return self.three_same_fp(w, scalar)
        if scalar:
            return self.three_same_scalar(U, sz, opc, d, n, m)
        if sz == 3 and not Q and opc != 3:
            raise Unsupported('3same 1d')
        ne = lanes(Q, sz)
        if opc in (0, 2, 4, 14, 15, 12, 13) and sz == 3:
            raise Unsupported('3same size')
        if opc == 0:
            return same(lop('HADD', U), sz, ne, d, n, m)
        if opc == 1:
            return vbin("VOP_UQADD" if U else "VOP_SQADD", Q, sz, d, n, m)
        if opc == 2:
            return same(lop('RHADD', U), sz, ne, d, n, m)
        if opc == 3:
            if self.inline_mode and U == 0 and sz == 2 and n == m:
                return f'hot_v_mov{128 if Q else 64}(c, {d}, {n});'
            bop = (('VOP_AND', 'VOP_BIC', 'VOP_ORR', 'VOP_ORN'),
                   ('VOP_EOR', 'VOP_BSL', 'VOP_BIT', 'VOP_BIF'))[U][sz]
            if self.turbo_simd:
                return f'turbo_v_bin_logic(c, {bop}, {Q}, {d}, {n}, {m});'
            return vbin(bop, Q, 3, d, n, m)
        if opc == 4:
            return same(lop('HSUB', U), sz, ne, d, n, m)
        if opc == 5:
            return vbin("VOP_UQSUB" if U else "VOP_SQSUB", Q, sz, d, n, m)
        if opc == 6:
            return vbin("VOP_CMGT_U" if U else "VOP_CMGT_S", Q, sz, d, n, m)
        if opc == 7:
            return vbin("VOP_CMGE_U" if U else "VOP_CMGE_S", Q, sz, d, n, m)
        if 8 <= opc <= 11:
            return same(lop(('SHL', 'QSHL', 'RSHL', 'QRSHL')[opc - 8], U), sz, ne, d, n, m)
        if opc == 12:
            return vbin("VOP_UMAX" if U else "VOP_SMAX", Q, sz, d, n, m)
        if opc == 13:
            return vbin("VOP_UMIN" if U else "VOP_SMIN", Q, sz, d, n, m)
        if opc == 14:
            return vbin("VOP_UABD" if U else "VOP_SABD", Q, sz, d, n, m)
        if opc == 15:
            return vbin("VOP_UABA" if U else "VOP_SABA", Q, sz, d, n, m)
        if opc == 16:
            return vbin("VOP_SUB" if U else "VOP_ADD", Q, sz, d, n, m)
        if opc == 17:
            return vbin("VOP_CMEQ" if U else "VOP_CMTST", Q, sz, d, n, m)
        if sz == 3 and opc != 23:
            raise Unsupported('3same size')
        if opc == 18:
            return vbin("VOP_MLS" if U else "VOP_MLA", Q, sz, d, n, m)
        if opc == 19:
            if U:
                if sz:
                    raise Unsupported('pmul size')
                return same(lop('PMUL'), 0, ne, d, n, m)
            return vbin('VOP_MUL', Q, sz, d, n, m)
        if opc in (20, 21, 23):
            if opc == 23 and U:
                raise Unsupported('addp U')
            if opc == 23:
                pop = 'VOP_ADDP'
            elif opc == 20:
                pop = 'VOP_UMAXP' if U else 'VOP_SMAXP'
            else:
                pop = 'VOP_UMINP' if U else 'VOP_SMINP'
            return vbin(pop, Q, sz, d, n, m)
        if opc == 22:
            if sz not in (1, 2):
                raise Unsupported('sqdmulh size')
            return same(lop('SQRDMULH' if U else 'SQDMULH'), sz, ne, d, n, m)
        raise Unsupported('3same opcode')

    def three_same_scalar(self, U, sz, opc, d, n, m):
        if opc in (1, 5):
            return same(lop('UQADD' if U else 'SQADD') if opc == 1 else lop('UQSUB' if U else 'SQSUB'), sz, 1, d, n, m)
        if opc in (9, 11):
            return same(lop('QSHL' if opc == 9 else 'QRSHL', U), sz, 1, d, n, m)
        if opc == 22:
            if sz not in (1, 2):
                raise Unsupported('sqdmulh size')
            return same(lop('SQRDMULH' if U else 'SQDMULH'), sz, 1, d, n, m)
        if sz != 3:
            raise Unsupported('scalar 3same size')
        if opc == 6:
            return f'v_s3same64(c, {"VOP_CMGT_U" if U else "VOP_CMGT_S"}, {d}, {n}, {m});'
        if opc == 7:
            return f'v_s3same64(c, {"VOP_CMGE_U" if U else "VOP_CMGE_S"}, {d}, {n}, {m});'
        if opc in (8, 10):
            return same(lop('SHL' if opc == 8 else 'RSHL', U), 3, 1, d, n, m)
        if opc == 16:
            return f'v_s3same64(c, {"VOP_SUB" if U else "VOP_ADD"}, {d}, {n}, {m});'
        if opc == 17:
            return f'v_s3same64(c, {"VOP_CMEQ" if U else "VOP_CMTST"}, {d}, {n}, {m});'
        raise Unsupported('scalar 3same opcode')

    def three_same_fp(self, w, scalar):
        Q, U, a_, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 23, 1), bits(w, 22, 1), bits(w, 16, 5),
                                      bits(w, 11, 5), bits(w, 5, 5), bits(w, 0, 5))
        if not scalar and sz and not Q:
            raise Unsupported('fp 2d Q')
        F = 'd' if sz else 's'
        key = (U, a_, opc)
        if key in FCMP3:
            cop = FCMP3[key]
            if scalar:
                return f'fp_scalar_cmp_{F}(c, {cop}, 0, {d}, {n}, {m});'
            if self.inline_mode and not sz:
                return f'hot_v_fcmp_s(c, {cop}, 0, {Q}, {d}, {n}, {m});'
            return f'v_fcmp_{F}(c, {cop}, 0, {Q}, {d}, {n}, {m});'
        if scalar:
            if key not in ((0, 0, 0b11011), (0, 0, 0b11111), (0, 1, 0b11111), (1, 1, 0b11010)):
                raise Unsupported('scalar fp 3same')
            return f'fp_scalar_op_{F}(c, {FOP3[key]}, {d}, {n}, {m});'
        if key in FPAIRV:
            if self.inline_mode and not sz:
                return f'hot_v_fpair_s(c, {FPAIRV[key]}, {Q}, {d}, {n}, {m});'
            return f'v_fpair_{F}(c, {FPAIRV[key]}, {Q}, {d}, {n}, {m});'
        if U == 0 and opc == 0b11001:  # FMLA / FMLS
            if self.inline_mode and not sz:
                return f'hot_v_fma_s(c, {a_}, {Q}, {d}, {n}, {m});'
            return f'v_fma_{F}(c, {a_}, {Q}, {d}, {n}, {m});'
        fop = FOP3.get(key)
        if fop is None:
            raise Unsupported('fp 3same opcode')
        if self.inline_mode and not sz and fop in (
            'FOP_ADD', 'FOP_SUB', 'FOP_MUL', 'FOP_DIV',
            'FOP_MAX', 'FOP_MIN', 'FOP_MAXNM', 'FOP_MINNM',
            'FOP_RECPS', 'FOP_RSQRTS',
        ):
            return f'hot_v_fop_s(c, {fop}, {Q}, {d}, {n}, {m});'
        return f'v_fop_{F}(c, {fop}, {Q}, {d}, {n}, {m});'

    # ------------------------------------------------------------ three different

    def three_diff(self, w, scalar=False):
        Q, U, sz, m, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 12, 4),
                                  bits(w, 5, 5), bits(w, 0, 5))
        if scalar:
            if U or opc not in (9, 11, 13) or sz not in (1, 2):
                raise Unsupported('scalar 3diff')
            op = {9: 'SQDMLAL', 11: 'SQDMLSL', 13: 'SQDMULL'}[opc]
            return gen(lop(op), sz, 1, d, sz + 1, 0, 0, n, sz, 0, m, sz, 0)
        if opc == 14:  # PMULL
            if U:
                raise Unsupported('pmull U')
            if sz == 3:
                return f'sl_pmull64(c, {Q}, {d}, {n}, {m});'
            if sz:
                raise Unsupported('pmull size')
        if sz == 3 or opc == 15:
            raise Unsupported('3diff size')
        ne = 8 >> sz
        off = Q * ne
        if opc in (4, 6):
            op = ('ADDHN', 'RADDHN', 'SUBHN', 'RSUBHN')[(opc == 6) * 2 + U]
            return gen(lop(op), sz, ne, d, sz, off, Q, n, sz + 1, 0, m, sz + 1, 0)
        if opc in (1, 3):
            op = 'ADDW' if opc == 1 else 'SUBW'
            return gen(lop(op, U), sz, ne, d, sz + 1, 0, 0, n, sz + 1, 0, m, sz, off)
        op = {0: 'ADDL', 2: 'SUBL', 5: 'ABAL', 7: 'ABDL', 8: 'MLAL', 10: 'MLSL', 12: 'MULL',
              9: 'SQDMLAL', 11: 'SQDMLSL', 13: 'SQDMULL', 14: 'PMULL'}[opc]
        if op.startswith('SQD'):
            if U or sz not in (1, 2):
                raise Unsupported('sqdmull')
        return gen(lop(op, U if not op.startswith(('SQD', 'PM')) else 0), sz, ne, d, sz + 1, 0, 0, n, sz, off,
                   m, sz, off)

    # ------------------------------------------------------------ two-register misc

    def misc2(self, w, scalar=False):
        Q, U, sz, opc, n, d = bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc >= 0b11000 or opc in (0b10110, 0b10111) or 0b01100 <= opc <= 0b01111:
            return self.misc2_fp(w, scalar)
        if scalar:
            return self.misc2_scalar(U, sz, opc, d, n)
        ne = lanes(Q, sz)
        if opc == 0 or (opc == 1 and not U):  # REV64 / REV32 / REV16
            rev = {(0, 0): (3, 'VUN_REV64'), (1, 0): (2, 'VUN_REV32'), (0, 1): (1, 'VUN_REV16')}.get((U, opc))
            if rev is None or sz >= rev[0]:
                raise Unsupported('rev')
            if self.inline_mode and rev[1] == 'VUN_REV64' and sz == 2:
                return f'turbo_v_un_rev64_32(&c->v[{d}], &c->v[{n}], {Q});'
            return f'v_un(c, {rev[1]}, {Q}, {sz}, {d}, {n});'
        if sz == 3 and not Q and opc not in (0b10010, 0b10100, 0b10011):
            raise Unsupported('misc 1d')
        if opc in (2, 6):
            if sz == 3:
                raise Unsupported('addlp size')
            return f'sl_addlp(c, {U}, {int(opc == 6)}, {Q}, {sz}, {d}, {n});'
        if opc == 3:
            return same(lop('USQADD' if U else 'SUQADD'), sz, ne, d, n)
        if opc == 4:
            if sz == 3:
                raise Unsupported('clz size')
            return same(lop('CLZ' if U else 'CLS'), sz, ne, d, n)
        if opc == 5:
            if not U:
                if sz:
                    raise Unsupported('cnt size')
                return same(lop('CNT'), 0, ne, d, n)
            if sz == 0:
                if self.inline_mode:
                    return f'turbo_v_un_not(&c->v[{d}], &c->v[{n}], {Q});'
                return f'v_un(c, VUN_NOT, {Q}, 3, {d}, {n});'
            if sz == 1:
                return same(lop('RBIT'), 0, lanes(Q, 0), d, n)
            raise Unsupported('not/rbit size')
        if opc == 7:
            return same(lop('SQNEG' if U else 'SQABS'), sz, ne, d, n)
        if opc == 8:
            return f'v_un(c, {"VUN_CMGE0" if U else "VUN_CMGT0"}, {Q}, {sz}, {d}, {n});'
        if opc == 9:
            return f'v_un(c, {"VUN_CMLE0" if U else "VUN_CMEQ0"}, {Q}, {sz}, {d}, {n});'
        if opc == 10 and not U:
            return f'v_un(c, VUN_CMLT0, {Q}, {sz}, {d}, {n});'
        if opc == 11:
            return f'v_un(c, {"VUN_NEG" if U else "VUN_ABS"}, {Q}, {sz}, {d}, {n});'
        if opc in (0b10010, 0b10100):  # XTN / SQXTUN / SQXTN / UQXTN
            if sz == 3:
                raise Unsupported('xtn size')
            op = {(0b10010, 0): 'XTN', (0b10010, 1): 'SQXTUN', (0b10100, 0): 'SQXTN', (0b10100, 1): 'UQXTN'}[(opc, U)]
            ne = 8 >> sz
            return gen(lop(op), sz, ne, d, sz, Q * ne, Q, n, sz + 1, 0)
        if opc == 0b10011 and U:  # SHLL
            if sz == 3:
                raise Unsupported('shll size')
            ne = 8 >> sz
            return gen(lop('SHLL'), sz, ne, d, sz + 1, 0, 0, n, sz, Q * ne)
        raise Unsupported('misc2 opcode')

    def misc2_scalar(self, U, sz, opc, d, n):
        if opc == 3:
            return same(lop('USQADD' if U else 'SUQADD'), sz, 1, d, n)
        if opc == 7:
            return same(lop('SQNEG' if U else 'SQABS'), sz, 1, d, n)
        if opc in (0b10010, 0b10100):
            if sz == 3 or (opc == 0b10010 and not U):
                raise Unsupported('scalar xtn')
            op = {(0b10010, 1): 'SQXTUN', (0b10100, 0): 'SQXTN', (0b10100, 1): 'UQXTN'}[(opc, U)]
            return gen(lop(op), sz, 1, d, sz, 0, 0, n, sz + 1, 0)
        if sz != 3:
            raise Unsupported('scalar misc size')
        if opc == 8:
            return f'v_sun64(c, {"VUN_CMGE0" if U else "VUN_CMGT0"}, {d}, {n});'
        if opc == 9:
            return f'v_sun64(c, {"VUN_CMLE0" if U else "VUN_CMEQ0"}, {d}, {n});'
        if opc == 10 and not U:
            return f'v_sun64(c, VUN_CMLT0, {d}, {n});'
        if opc == 11:
            return f'v_sun64(c, {"VUN_NEG" if U else "VUN_ABS"}, {d}, {n});'
        raise Unsupported('scalar misc opcode')

    def misc2_fp(self, w, scalar):
        Q, U, a_, sz, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 23, 1), bits(w, 22, 1), bits(w, 12, 5),
                                   bits(w, 5, 5), bits(w, 0, 5))
        F = 'd' if sz else 's'
        if opc in (0b10110, 0b10111):  # FCVTN / FCVTL / FCVTXN
            if a_:
                raise Unsupported('fcvtn a')
            if opc == 0b10110 and U:
                if not sz:
                    raise Unsupported('fcvtxn size')
                if scalar:
                    return f'fp_d2s_odd(c, {d}, {n});'
                return f'sv_fcvtn(c, 1, {Q}, 1, {d}, {n});'
            if scalar or U:
                raise Unsupported('fcvtn/l')
            if opc == 0b10110:
                return f'sv_fcvtn(c, {sz}, {Q}, 0, {d}, {n});'
            return f'sv_fcvtl(c, {sz}, {Q}, {d}, {n});'
        if not scalar and sz and not Q:
            raise Unsupported('fp misc 2d Q')
        if 0b01100 <= opc <= 0b01111:
            if not a_:
                raise Unsupported('fp16 misc')
            if opc == 0b01111:  # FABS / FNEG
                if scalar:
                    raise Unsupported('scalar fabs')
                if self.turbo_simd and not sz:
                    return f'turbo_v_faux_absneg(c, {U}, {Q}, {d}, {n});'
                return f'v_faux_{F}(c, {"VFAUX_NEG" if U else "VFAUX_ABS"}, {Q}, {d}, {n});'
            cop = {(0b01100, 0): (2, 0), (0b01100, 1): (1, 0), (0b01101, 0): (0, 0), (0b01101, 1): (1, 1),
                   (0b01110, 0): (2, 1)}.get((opc, U))
            if cop is None:
                raise Unsupported('fcm zero')
            op, swap = cop
            if scalar:
                return f'fp_scalar_cmp_{F}(c, {op}, {swap}, {d}, {n}, -1);'
            if self.inline_mode and not sz:
                return f'hot_v_fcmp_s(c, {op}, {swap}, {Q}, {d}, {n}, -1);'
            return f'v_fcmp_{F}(c, {op}, {swap}, {Q}, {d}, {n}, -1);'
        if opc == 0b11111:
            if not a_:
                raise Unsupported('fp misc 11111')
            if U:
                if scalar:
                    raise Unsupported('scalar fsqrt')
                if self.inline_mode and not sz:
                    return f'hot_v_fsqrt_s(c, {Q}, {d}, {n});'
                return f'v_fop_{F}(c, FOP_SQRT, {Q}, {d}, {n}, {n});'
            if not scalar:
                raise Unsupported('vector frecpx')
            return f'fp_recpx_{F}(c, {d}, {n});'
        if opc in (0b11000, 0b11001):  # FRINT*
            if scalar:
                raise Unsupported('scalar frint')
            rm = {(0, 0, 0): 0, (0, 0, 1): 2, (0, 1, 0): 1, (0, 1, 1): 3,
                  (1, 0, 0): 4, (1, 0, 1): 5, (1, 1, 1): 6}.get((U, a_, opc & 1))
            if rm is None:
                raise Unsupported('frint')
            return f'v_frint_{F}(c, {rm}, {Q}, {d}, {n});'
        if opc in (0b11010, 0b11011) or (opc == 0b11100 and not a_):  # FCVT[NPMZA][SU]
            rm = {(0b11010, 0): 0, (0b11010, 1): 1, (0b11011, 0): 2, (0b11011, 1): 3, (0b11100, 0): 4}[(opc, a_)]
            if scalar:
                if self.inline_mode and not sz and rm == 3:
                    return f'v_set32(&c->v[{d}], (uint32_t)turbo_f32_toint_fast(v_getf32(&c->v[{n}], 0), 3, 32, {U}));'
                return f'fp_scalar_toint_{F}(c, {rm}, 0, {U}, {d}, {n});'
            return f'v_ftoint_{F}(c, {rm}, 0, {U}, {Q}, {d}, {n});'
        if opc == 0b11100:  # URECPE / URSQRTE
            if scalar or sz:
                raise Unsupported('urecpe')
            return same(lop('URSQRTE' if U else 'URECPE'), 2, lanes(Q, 2), d, n)
        if opc == 0b11101:
            if not a_:  # SCVTF / UCVTF
                if scalar:
                    return f'fp_scalar_fromint_{F}(c, 0, {U}, {d}, {n});'
                return f'v_ffromint_{F}(c, 0, {U}, {Q}, {d}, {n});'
            if scalar:  # FRECPE / FRSQRTE
                return f'fp_{"rsqrte" if U else "recpe"}_{F}(c, {d}, {n});'
            if self.inline_mode and not sz:
                return f'hot_v_faux_s(c, {"VFAUX_RSQRTE" if U else "VFAUX_RECPE"}, {Q}, {d}, {n});'
            return f'v_faux_{F}(c, {"VFAUX_RSQRTE" if U else "VFAUX_RECPE"}, {Q}, {d}, {n});'
        raise Unsupported('fp misc opcode')

    # ------------------------------------------------------------ across lanes / pairwise

    def across(self, w):
        Q, U, sz, opc, n, d = bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc in (0b01100, 0b01111):
            if not U:
                raise Unsupported('fp16 across')
            if not Q or (sz & 1):
                raise Unsupported('fp across size')
            fop = {(0b01100, 0): 'FOP_MAXNM', (0b01100, 1): 'FOP_MINNM', (0b01111, 0): 'FOP_MAX',
                   (0b01111, 1): 'FOP_MIN'}[(opc, sz >> 1)]
            return f'sv_fred_s(c, {fop}, {d}, {n});'
        op = {0b00011: 1, 0b01010: 2, 0b11010: 3, 0b11011: 0}.get(opc)
        if op is None or (op == 0 and U) or sz == 3 or (sz == 2 and not Q):
            raise Unsupported('across')
        return f'sl_across(c, {op}, {U}, {Q}, {sz}, {d}, {n});'

    def scalar_pairwise(self, w):
        U, sz, opc, n, d = bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5)
        if not U:
            if opc == 0b11011 and sz == 3:
                return f'v_sun64(c, VUN_ADDP_SCALAR, {d}, {n});'
            raise Unsupported('scalar pairwise')
        fop = {(0b01100, 0): 'FOP_MAXNM', (0b01100, 1): 'FOP_MINNM', (0b01101, 0): 'FOP_ADD',
               (0b01111, 0): 'FOP_MAX', (0b01111, 1): 'FOP_MIN'}.get((opc, sz >> 1))
        if fop is None:
            raise Unsupported('scalar fp pairwise')
        F = 'd' if (sz & 1) else 's'
        return f'fp_scalar_pair_{F}(c, {fop}, {d}, {n});'

    # ------------------------------------------------------------ modified immediate

    def modimm(self, w):
        Q, op, cmode, o2, d = bits(w, 30, 1), bits(w, 29, 1), bits(w, 12, 4), bits(w, 11, 1), bits(w, 0, 5)
        imm8 = (bits(w, 16, 3) << 5) | bits(w, 5, 5)
        if o2:
            raise Unsupported('fmov half imm')
        if cmode == 15 and op and not Q:
            raise Unsupported('fmov 1d')
        imm = simd_expand_imm(op, cmode, imm8)
        c4 = cmode
        mfn = 'turbo_v_modimm' if self.turbo_simd else 'v_modimm'
        if (c4 < 8 and c4 & 1) or (8 <= c4 < 12 and c4 & 1):  # ORR / BIC
            mode = 2 if op else 1
            return f'{mfn}(c, {mode}, {Q}, {d}, {hx(imm)});'
        if op and not (c4 == 14 or c4 == 15):  # MVNI
            imm = ~imm & ((1 << 64) - 1)
        return f'{mfn}(c, 0, {Q}, {d}, {hx(imm)});'

    # ------------------------------------------------------------ shift by immediate

    def shift_imm(self, w, scalar=False):
        Q, U, immh, immb, opc, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 19, 4), bits(w, 16, 3), bits(w, 11, 5),
                                       bits(w, 5, 5), bits(w, 0, 5))
        if not immh:
            raise Unsupported('shift immh')
        sz = immh.bit_length() - 1
        es = 8 << sz
        ih = (immh << 3) | immb
        rsh, lsh = 2 * es - ih, ih - es
        if scalar:
            Q = 1
        ne = 1 if scalar else lanes(Q, sz)
        narrow = 0b10000 <= opc <= 0b10011
        if opc in (0b11100, 0b11111):  # fixed-point conversions
            if sz < 2:
                raise Unsupported('fp16 fixed')
            if sz == 3 and not Q:
                raise Unsupported('fixed 1d')
            F = 'd' if (sz - 2) else 's'
            fb = rsh
            if opc == 0b11100:
                if scalar:
                    return f'fp_scalar_fromint_{F}(c, {fb}, {U}, {d}, {n});'
                return f'v_ffromint_{F}(c, {fb}, {U}, {Q}, {d}, {n});'
            if scalar:
                return f'fp_scalar_toint_{F}(c, 3, {fb}, {U}, {d}, {n});'
            return f'v_ftoint_{F}(c, 3, {fb}, {U}, {Q}, {d}, {n});'
        if narrow:
            if sz == 3:
                raise Unsupported('narrow shift size')
            ne = 1 if scalar else 8 >> sz
            op = {(0b10000, 0): ('SHRN', 0), (0b10001, 0): ('RSHRN', 0), (0b10000, 1): ('QSHRUN', 0),
                  (0b10001, 1): ('QRSHRUN', 0), (0b10010, 0): ('QSHRN', 0), (0b10010, 1): ('QSHRN', 1),
                  (0b10011, 0): ('QRSHRN', 0), (0b10011, 1): ('QRSHRN', 1)}[(opc, U)]
            if scalar and op[0] in ('SHRN', 'RSHRN'):
                raise Unsupported('scalar shrn')
            part = 0 if scalar else Q
            return gen(lop(*op), sz, ne, d, sz, part * ne, part, n, sz + 1, 0, -1, 0, 0, -1, rsh)
        if opc == 0b10100:  # SSHLL / USHLL
            if scalar or sz == 3:
                raise Unsupported('sshll')
            ne = 8 >> sz
            return gen(lop('SHLLI', U), sz, ne, d, sz + 1, 0, 0, n, sz, Q * ne, -1, 0, 0, -1, lsh)
        if sz == 3 and not Q:
            raise Unsupported('shift 1d')
        if scalar and sz != 3 and opc not in (0b01100, 0b01110):
            raise Unsupported('scalar shift size')
        qarg = 2 if scalar else Q
        if opc in (0, 2):  # SSHR/USHR, SSRA/USRA
            sop = (2 if opc == 2 else 0) + U
            return f'v_shift_imm_simple(c, {sop}, {qarg}, {sz}, {d}, {n}, {rsh});'
        if opc in (4, 6):
            return same(lop('RSHRI' if opc == 4 else 'RSRAI', U), sz, ne, d, n, -1, rsh)
        if opc == 8:
            if not U:
                raise Unsupported('sri U')
            return same(lop('SRI'), sz, ne, d, n, -1, rsh)
        if opc == 10:
            if U:
                return same(lop('SLI'), sz, ne, d, n, -1, lsh)
            return f'v_shift_imm_simple(c, 4, {qarg}, {sz}, {d}, {n}, {lsh});'
        if opc == 12:
            if not U:
                raise Unsupported('sqshlu U')
            return same(lop('QSHLUI'), sz, ne, d, n, -1, lsh)
        if opc == 14:
            return same(lop('QSHLI', U), sz, ne, d, n, -1, lsh)
        raise Unsupported('shift imm opcode')

    # ------------------------------------------------------------ indexed element

    def indexed(self, w, scalar=False):
        Q, U, sz, L, M, rm, opc, H, n, d = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 21, 1),
                                           bits(w, 20, 1), bits(w, 16, 4), bits(w, 12, 4), bits(w, 11, 1),
                                           bits(w, 5, 5), bits(w, 0, 5))
        fp = opc in (1, 5, 9) and not (U and opc != 9)
        if fp:
            if sz < 2:
                raise Unsupported('fp16 indexed')
            fsz = sz & 1
            if fsz:
                if L:
                    raise Unsupported('indexed L')
                idx = H
            else:
                idx = (H << 1) | L
            m = (M << 4) | rm
            if not scalar and fsz and not Q:
                raise Unsupported('indexed 2d Q')
            F = 'd' if fsz else 's'
            if scalar:
                if self.turbo_simd and not fsz:
                    return f'turbo_fp_scalar_idx_s(c, {opc}, {U}, {d}, {n}, {m}, {idx});'
                return f'fp_scalar_idx_{F}(c, {opc}, {U}, {d}, {n}, {m}, {idx});'
            if self.inline_mode and not fsz and U == 0:
                return f'hot_v_fidx_s(c, {opc}, {Q}, {d}, {n}, {m}, {idx});'
            return f'v_fidx_{F}(c, {opc}, {U}, {Q}, {d}, {n}, {m}, {idx});'
        if sz == 1:
            idx, m = (H << 2) | (L << 1) | M, rm
        elif sz == 2:
            idx, m = (H << 1) | L, (M << 4) | rm
        else:
            raise Unsupported('indexed size')
        if scalar:
            op = {(0, 3): 'SQDMLAL', (0, 7): 'SQDMLSL', (0, 11): 'SQDMULL', (0, 12): 'SQDMULH',
                  (0, 13): 'SQRDMULH'}.get((U, opc))
            if op is None:
                raise Unsupported('scalar indexed')
            if op in ('SQDMULH', 'SQRDMULH'):
                return gen(lop(op), sz, 1, d, sz, 0, 0, n, sz, 0, m, sz, 0, idx)
            return gen(lop(op), sz, 1, d, sz + 1, 0, 0, n, sz, 0, m, sz, 0, idx)
        ne = lanes(Q, sz)
        if (U, opc) == (0, 8):
            return f'v_mul_idx(c, 0, {Q}, {sz}, {d}, {n}, {m}, {idx});'
        if (U, opc) in ((1, 0), (1, 4)):
            return f'v_mul_idx(c, {1 if opc == 0 else 2}, {Q}, {sz}, {d}, {n}, {m}, {idx});'
        if (U, opc) in ((0, 12), (0, 13)):
            return same(lop('SQDMULH' if opc == 12 else 'SQRDMULH'), sz, ne, d, n, m, 0, idx)
        lng = {2: 'MLAL', 6: 'MLSL', 10: 'MULL', 3: 'SQDMLAL', 7: 'SQDMLSL', 11: 'SQDMULL'}.get(opc)
        if lng is None or (U and lng.startswith('SQ')):
            raise Unsupported('indexed opcode')
        ne = 8 >> sz
        return gen(lop(lng, U if not lng.startswith('SQ') else 0), sz, ne, d, sz + 1, 0, 0, n, sz, Q * ne, m, sz, 0, idx)

    # ------------------------------------------------------------ scalar FP

    @staticmethod
    def _ftype(w):
        t = bits(w, 22, 2)
        if t > 1:
            raise Unsupported('fp type')
        return t

    def fp_dp3(self, w):
        t = self._ftype(w)
        o1, o0 = bits(w, 21, 1), bits(w, 15, 1)
        d, n, m, a = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 10, 5)
        F = 'd' if t else 's'
        na, nn = o1, o1 ^ o0
        if self.inline_mode and not t:
            return f'hot_fp_fma_s(c, {na}, {nn}, {d}, {n}, {m}, {a});'
        return f'fp_fma_{F}(c, {na}, {nn}, {d}, {n}, {m}, {a});'

    def fp_dp2(self, w):
        t = self._ftype(w)
        opc, d, n, m = bits(w, 12, 4), bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5)
        fop = ('FOP_MUL', 'FOP_DIV', 'FOP_ADD', 'FOP_SUB', 'FOP_MAX', 'FOP_MIN', 'FOP_MAXNM', 'FOP_MINNM',
               'FOP_NMUL')[opc] if opc <= 8 else None
        if fop is None:
            raise Unsupported('fp dp2')
        if self.inline_mode and fop in ('FOP_ADD', 'FOP_SUB', 'FOP_MUL', 'FOP_DIV'):
            return f'hot_fp_op_{"d" if t else "s"}(c, {fop}, {d}, {n}, {m});'
        if self.turbo_simd and not t and fop in ('FOP_MAX', 'FOP_MIN', 'FOP_MAXNM', 'FOP_MINNM', 'FOP_NMUL'):
            return f'turbo_fp_op_s_ext(c, {fop}, {d}, {n}, {m});'
        base = d | (n << 5) | (m << 10) | (t << 20)
        return f'fp_op_p(c, 0x{base:x}u | ((uint32_t){fop} << 15));'

    def fp_dp1(self, w):
        t = bits(w, 22, 2)
        opc, d, n = bits(w, 15, 6), bits(w, 0, 5), bits(w, 5, 5)
        if t == 3:
            if opc in (4, 5):
                return f'fp_h2f(c, {int(opc == 5)}, {d}, {n});'
            raise Unsupported('fp16 dp1')
        if t == 2:
            raise Unsupported('fp type')
        if self.inline_mode and opc in (0, 1, 2):
            return f'hot_fp_un_{"d" if t else "s"}(c, {opc}, {d}, {n});'
        if opc <= 3:
            op_id = opc
        elif opc in (4, 5, 7):
            to = {4: 0, 5: 1, 7: 3}[opc]
            if to == t:
                raise Unsupported('fcvt same')
            op_id = 5 if to == 3 else 4
        else:
            rm = {8: 0, 9: 1, 10: 2, 11: 3, 12: 4, 14: 5, 15: 6}.get(opc)
            if rm is None:
                raise Unsupported('fp dp1 opcode')
            op_id = 8 + rm
        desc = d | (n << 5) | (op_id << 10) | (t << 14)
        return f'fp_dp1_p(c, 0x{desc:x}u);'

    def fp_cmp(self, w):
        t = self._ftype(w)
        if bits(w, 14, 2) or bits(w, 0, 3):
            raise Unsupported('fcmp op')
        n, m, zero = bits(w, 5, 5), bits(w, 16, 5), bits(w, 3, 1)
        if self.inline_mode:
            return f'hot_fp_cmp_{"d" if t else "s"}(c, {n}, {m}, {zero});'
        desc = n | (m << 5) | (zero << 10) | (t << 11)
        return f'fp_cmp_p(c, 0x{desc:x}u);'

    def fp_ccmp(self, w):
        t = self._ftype(w)
        F = 'd' if t else 's'
        n, m, cnd, nzcv = bits(w, 5, 5), bits(w, 16, 5), bits(w, 12, 4), bits(w, 0, 4)
        if self.turbo_simd and not t:
            return f'turbo_fp_ccmp_s(c, {cond(cnd)}, {n}, {m}, 0x{nzcv << 28:x}u);'
        return f'fp_ccmp_{F}(c, {cond(cnd)}, {n}, {m}, 0x{nzcv << 28:x}u);'

    def fp_csel(self, w):
        t = self._ftype(w)
        F = 'd' if t else 's'
        d, n, m, cnd = bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 12, 4)
        if self.inline_mode:
            return f'hot_fp_csel_{F}(c, {cond(cnd)}, {d}, {n}, {m});'
        return f'fp_csel_{F}(c, {cond(cnd)}, {d}, {n}, {m});'

    def fp_imm(self, w):
        t = self._ftype(w)
        if bits(w, 5, 5):
            raise Unsupported('fmov imm5')
        imm8, d = bits(w, 13, 8), bits(w, 0, 5)
        val = vfp_expand_imm(imm8, 32 << t)
        if self.inline_mode:
            if t:
                return f'v_set64(&c->v[{d}], {hx(val)});'
            return f'v_set32(&c->v[{d}], 0x{val:x}u);'
        if t:
            return f'fp_imm_d(c, {d}, {hx(val)});'
        return f'fp_imm_s(c, {d}, 0x{val:x}u);'

    def fp_fixed(self, w):
        sf, t, rmode, opc, scale, n, d = (bits(w, 31, 1), bits(w, 22, 2), bits(w, 19, 2), bits(w, 16, 3), bits(w, 10, 6),
                                          bits(w, 5, 5), bits(w, 0, 5))
        if t > 1:
            raise Unsupported('fixed type')
        if not sf and scale < 32:
            raise Unsupported('fixed scale')
        F = 'd' if t else 's'
        fb, ib = 64 - scale, 64 if sf else 32
        if rmode == 0 and opc in (2, 3):
            src = X(n) if sf else W(n)
            return f'fp_fromint_{F}(c, {d}, {src}, {ib}, {opc & 1}, {fb});'
        if rmode == 3 and opc in (0, 1):
            return set_reg(sf, d, f'fp_toint_{F}(c, 3, {fb}, {ib}, {opc}, {n})')
        raise Unsupported('fixed opcode')

    def fp_int(self, w):
        sf, t, rmode, opc, n, d = bits(w, 31, 1), bits(w, 22, 2), bits(w, 19, 2), bits(w, 16, 3), bits(w, 5, 5), bits(w, 0, 5)
        if opc in (6, 7):  # FMOV
            if t == 2 and sf and rmode == 1:
                return set_reg(1, d, f'v_get64(&c->v[{n}], 1)') if opc == 6 else f'v_put64(&c->v[{d}], 1, {X(n)});'
            if rmode or t != sf or t > 1:
                raise Unsupported('fmov general')
            if opc == 6:
                return set_reg(sf, d, f'v_get{64 if sf else 32}(&c->v[{n}], 0)')
            if self.inline_mode:
                if sf:
                    return f'v_set64(&c->v[{d}], {X(n)});'
                return f'v_set32(&c->v[{d}], {W(n)});'
            if sf:
                return f'fp_imm_d(c, {d}, {X(n)});'
            return f'fp_imm_s(c, {d}, {W(n)});'
        if t > 1:
            raise Unsupported('fp int type')
        F = 'd' if t else 's'
        ib = 64 if sf else 32
        if opc in (2, 3):
            if rmode:
                raise Unsupported('cvtf rmode')
            if self.turbo_simd and not t:
                return f'turbo_fp_fromint_s(c, {d}, {X(n) if sf else W(n)}, {ib}, {opc & 1}, 0);'
            return f'fp_fromint_{F}(c, {d}, {X(n) if sf else W(n)}, {ib}, {opc & 1}, 0);'
        if opc in (4, 5):
            if rmode:
                raise Unsupported('fcvta rmode')
            rm = 4
        else:
            rm = (0, 1, 2, 3)[rmode]
        if self.inline_mode and not t and rm == 3:
            return set_reg(sf, d, f'turbo_f32_toint_fast(v_getf32(&c->v[{n}], 0), 3, {ib}, {opc & 1})')
        return set_reg(sf, d, f'fp_toint_{F}(c, {rm}, 0, {ib}, {opc & 1}, {n})')

    # ------------------------------------------------------------ loads / stores

    def _vld(self, sc, rt, ea):
        if self.turbo_mem:
            return f'turbo_v_ld_m(c, mem, {sc}, {rt}, {ea});'
        return f'hot_v_ld(c, {sc}, {rt}, {ea});'

    def _vst(self, sc, rt, ea):
        if self.turbo_mem:
            return f'turbo_v_st_m(c, mem, {sc}, {rt}, {ea});'
        return f'hot_v_st(c, {sc}, {rt}, {ea});'

    def ldst(self, w, pc):
        rt = bits(w, 0, 5)
        if bits(w, 27, 3) == 0b011 and bits(w, 24, 2) == 0:  # literal
            opc = bits(w, 30, 2)
            if opc == 3:
                raise Unsupported('ldr literal opc')
            addr = (pc + sext(bits(w, 5, 19), 19) * 4) & ((1 << 64) - 1)
            if self.inline_mode:
                return self._vld(2 + opc, rt, f'0x{addr & 0xFFFFFFFF:x}u')
            return f'v_ld(c, {2 + opc}, {rt}, {hx(addr)});'
        if bits(w, 31, 1) == 0 and bits(w, 24, 6) in (0b001100, 0b001101):
            return self.ldst_struct(w)
        if bits(w, 27, 3) == 0b101:
            return self.ldst_pair(w)
        if bits(w, 27, 3) == 0b111:
            return self.ldst_reg(w)
        raise Unsupported(f'ldst simd {w:08x}')

    def ldst_pair(self, w):
        opc, mode, L = bits(w, 30, 2), bits(w, 23, 2), bits(w, 22, 1)
        imm7_raw, rt2, rn, rt = bits(w, 15, 7), bits(w, 10, 5), bits(w, 5, 5), bits(w, 0, 5)
        if opc == 3:
            raise Unsupported('pair opc 3')
        if self.inline_mode:
            sc = opc + 2
            step = 1 << sc
            off = sext(imm7_raw, 7) << sc
            off_u = off & ((1 << 64) - 1)
            post = (mode == 1)
            wb = mode in (1, 3)
            emit_m = self._vld if L else self._vst
            if self.turbo_mem and not wb:
                off32 = off & 0xFFFFFFFF
                ea_expr = f'(uint32_t){XS(rn)} + 0x{off32:x}u' if off32 else f'(uint32_t){XS(rn)}'
                parts = [f'uint32_t ea_ = {ea_expr};']
                parts.append(emit_m(sc, rt, 'ea_'))
                parts.append(emit_m(sc, rt2, f'ea_ + {step}u'))
            elif self.turbo_mem and wb:
                parts = [f'uint64_t b_ = {XS(rn)};', f'uint64_t nb_ = b_ + {hx(off_u)};',
                         f'uint32_t ea_ = (uint32_t)({"b_" if post else "nb_"});']
                parts.append(emit_m(sc, rt, 'ea_'))
                parts.append(emit_m(sc, rt2, f'ea_ + {step}u'))
                parts.append(f'{XS(rn)} = nb_;')
            else:
                parts = [f'uint64_t b_ = {XS(rn)};']
                ea_expr = 'b_' if post else (f'b_ + {hx(off_u)}' if off else 'b_')
                parts.append(f'uint64_t ea_ = {ea_expr};')
                parts.append(emit_m(sc, rt, '(uint32_t)ea_'))
                parts.append(emit_m(sc, rt2, f'(uint32_t)ea_ + {step}u'))
                if wb:
                    nb = f'ea_ + {hx(off_u)}' if post else 'ea_'
                    parts.append(f'{XS(rn)} = {nb};')
            return '{ ' + ' '.join(parts) + ' }'
        desc = rt | (rt2 << 5) | (rn << 10) | (mode << 15) | (opc << 17) | (imm7_raw << 19)
        return f'v_{"ldp" if L else "stp"}_p(c, 0x{desc:x}u);'

    def ldst_reg(self, w):
        size, opc, rn, rt = bits(w, 30, 2), bits(w, 22, 2), bits(w, 5, 5), bits(w, 0, 5)
        if opc & 2:
            if size:
                raise Unsupported('ldst simd size')
            scale = 4
        else:
            scale = size
        L = opc & 1
        if bits(w, 24, 2) == 1:
            imm12 = bits(w, 10, 12)
            if self.inline_mode:
                off = imm12 << scale
                ea = f'(uint32_t){XS(rn)} + 0x{off:x}u' if off else f'(uint32_t){XS(rn)}'
                return (self._vld if L else self._vst)(scale, rt, ea)
            desc = rt | (rn << 5) | (scale << 10) | (imm12 << 13)
            return f'v_{"ld" if L else "st"}_u(c, 0x{desc:x}u);'
        elif bits(w, 24, 2) == 0:
            kind = bits(w, 10, 2)
            if bits(w, 21, 1):
                if kind != 2:
                    raise Unsupported('ldst simd reg kind')
                rm, option, S = bits(w, 16, 5), bits(w, 13, 3), bits(w, 12, 1)
                if option not in (2, 3, 6, 7):
                    raise Unsupported('ldst simd reg option')
                if self.inline_mode:
                    sh = scale if S else 0
                    idx_e = f'({W(rm)} << {sh})' if sh else W(rm)
                    ea = f'({WS(rn)} + {idx_e})'
                    return (self._vld if L else self._vst)(scale, rt, ea)
                ea64 = f'{XS(rn)} + {extend_expr(rm, option, scale if S else 0)}'
                return f'v_{"ld" if L else "st"}(c, {scale}, {rt}, {ea64});'
            if kind == 2:
                raise Unsupported('ldst simd unprivileged')
            imm9_raw = bits(w, 12, 9)
            if self.inline_mode:
                imm9 = sext(imm9_raw, 9)
                imm9_u = imm9 & ((1 << 64) - 1)
                post = (kind == 1)
                wb = kind in (1, 3)
                emit_m = self._vld if L else self._vst
                if not wb:
                    imm9_32 = imm9 & 0xFFFFFFFF
                    ea = f'(uint32_t){XS(rn)} + 0x{imm9_32:x}u' if imm9 else f'(uint32_t){XS(rn)}'
                    return emit_m(scale, rt, ea)
                parts = [f'uint64_t b_ = {XS(rn)};']
                ea_expr = 'b_' if post else f'b_ + {hx(imm9_u)}'
                nb_expr = f'b_ + {hx(imm9_u)}' if post else 'ea_'
                parts.append(f'uint64_t ea_ = {ea_expr};')
                parts.append(emit_m(scale, rt, '(uint32_t)ea_'))
                parts.append(f'{XS(rn)} = {nb_expr};')
                return '{ ' + ' '.join(parts) + ' }'
            desc = rt | (rn << 5) | (scale << 10) | (kind << 13) | (imm9_raw << 15)
            return f'v_{"ld" if L else "st"}_s(c, 0x{desc:x}u);'
        raise Unsupported('ldst simd')

    def ldst_struct(self, w):
        Q, L, post, rm, rn, rt, sz = (bits(w, 30, 1), bits(w, 22, 1), bits(w, 23, 1), bits(w, 16, 5), bits(w, 5, 5),
                                      bits(w, 0, 5), bits(w, 10, 2))
        if not post and rm:
            raise Unsupported('ldst struct rm')
        base = XS(rn)
        if bits(w, 24, 1) == 0:  # multiple structures
            if bits(w, 21, 1):
                raise Unsupported('ldst multiple bit21')
            opc = bits(w, 12, 4)
            sel = {0: (4, 1), 2: (1, 4), 4: (3, 1), 6: (1, 3), 7: (1, 1), 8: (2, 1), 10: (1, 2)}.get(opc)
            if sel is None:
                raise Unsupported('ldst multiple opcode')
            selem, rpt = sel
            if sz == 3 and not Q and selem > 1:
                raise Unsupported('ldst multiple 1d')
            total = (8 << Q) * selem * rpt
            if selem == 1:
                regs = [(rt + i) % 32 for i in range(rpt)]
                step = 16 if Q else 8
                scale = 4 if Q else 3
                if self.inline_mode:
                    emit_m = self._vld if L else self._vst
                    acc = ' '.join(
                        emit_m(scale, r, f'(uint32_t)ea + {i * step}u' if i else '(uint32_t)ea')
                        for i, r in enumerate(regs)
                    )
                else:
                    fn = 'v_ld' if L else 'v_st'
                    acc = ' '.join(f'{fn}(c, {scale}, {r}, ea + {i * step});' for i, r in enumerate(regs))
            elif self.inline_mode and selem == 2 and rpt == 1 and Q == 0 and sz == 2:
                mem_e = 'mem' if self.turbo_mem else 'c->mem'
                rt2 = (rt + 1) & 31
                acc = f'turbo_v_{"ld" if L else "st"}2_2s({mem_e}, (uint32_t)ea, &c->v[{rt}], &c->v[{rt2}]);'
            else:
                acc = f'sl_{"ldm" if L else "stm"}(c, {Q}, {sz}, {selem}, {rpt}, {rt}, ea);'
        else:  # single structure
            opc, S, R = bits(w, 13, 3), bits(w, 12, 1), bits(w, 21, 1)
            scale = opc >> 1
            selem = ((opc & 1) << 1 | R) + 1
            if scale == 3:
                if not L or S:
                    raise Unsupported('ldnr')
                total = selem << sz
                if self.inline_mode and selem == 1 and sz == 2:
                    mem_e = 'mem' if self.turbo_mem else 'c->mem'
                    acc = f'turbo_v_ld1r_s({mem_e}, (uint32_t)ea, &c->v[{rt}], {Q});'
                else:
                    acc = f'sl_ldr(c, {Q}, {sz}, {selem}, {rt}, ea);'
            else:
                if scale == 0:
                    idx = (Q << 3) | (S << 2) | sz
                elif scale == 1:
                    if sz & 1:
                        raise Unsupported('ld1 h size')
                    idx = (Q << 2) | (S << 1) | (sz >> 1)
                else:
                    if sz & 2:
                        raise Unsupported('ld1 s size')
                    if sz & 1:
                        if S:
                            raise Unsupported('ld1 d S')
                        idx, scale = Q, 3
                    else:
                        idx = (Q << 1) | S
                total = selem << scale
                if self.inline_mode and selem == 1:
                    if self.turbo_mem:
                        acc = f'turbo_v_{"ld" if L else "st"}1_m(c, mem, {scale}, {idx}, {rt}, (uint32_t)ea);'
                    else:
                        acc = f'hot_v_{"ld" if L else "st"}1(c, {scale}, {idx}, {rt}, (uint32_t)ea);'
                else:
                    acc = f'sl_{"lds" if L else "sts"}(c, {scale}, {selem}, {idx}, {rt}, ea);'
        if self.turbo_mem and not post:
            parts = [f'uint32_t ea = (uint32_t){base};', acc]
        else:
            parts = [f'uint64_t ea = {base};', acc]
        if post:
            dst = 'c->sp' if rn == 31 else f'c->x[{rn}]'
            parts.append(f'{dst} = ea + {total};' if rm == 31 else f'{dst} = ea + {X(rm)};')
        return '{ ' + ' '.join(parts) + ' }'

    # ------------------------------------------------------------ CRC32

    @staticmethod
    def crc(w):
        sf, rm, C, sz, rn, rd = bits(w, 31, 1), bits(w, 16, 5), bits(w, 12, 1), bits(w, 10, 2), bits(w, 5, 5), bits(w, 0, 5)
        if (sz == 3) != bool(sf):
            raise Unsupported('crc size')
        val = X(rm) if sz == 3 else W(rm)
        return set_reg(0, rd, f'{"CRC32C" if C else "CRC32"}({W(rn)}, {val}, {1 << sz})')
