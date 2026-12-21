// Out-of-line portable C lowering of AArch64 FP / AdvSIMD / crypto / CRC32 for PPC32-BE (Wii U Espresso) & hosts.
// Zero __uint128_t, zero Clang-only builtins, 100% canonical-LE V128 safe on Big-Endian and Little-Endian.
// All implementations live out-of-line in runtime/core/simd_ops.c to keep lifted PPC32 code size minimal.
#pragma once
#include <stdint.h>

#include "cpu.h"

#define FPCR_AHP (1u << 26)
#define FPCR_DN  (1u << 25)
#define FPCR_FZ  (1u << 24)
#define FPCR_RM  (3u << 22)
#ifdef __WIIU__
// Espresso PPC750CL (and Cemu) runs hardware FP with FPSCR[NI]=1 (Flush-to-Zero + Default-NaN).
// Many Switch titles (e.g. Havok physics/worker threads) permanently set FPCR.FZ=1 or FPCR.DN|FZ=1,
// so native hardware float & Paired-Singles paths match FPCR.FZ/DN directly; only non-default rounding
// mode (FPCR_RM) requires slow-path software rounding / bc_vm fallback.
#define FPCR_SLOW           FPCR_RM
#define FPCR_FZ_FAST_GUARD  0u
#define FPCR_HOT_GUARD_MASK FPCR_RM
#else
#define FPCR_SLOW           (FPCR_FZ | FPCR_RM)
#define FPCR_FZ_FAST_GUARD  FPCR_FZ
#define FPCR_HOT_GUARD_MASK 0x07C00000ull
#endif

// Floating-point operation codes
enum {
    FOP_ADD,
    FOP_SUB,
    FOP_MUL,
    FOP_MULX,
    FOP_NMUL,
    FOP_DIV,
    FOP_ABD,
    FOP_SQRT,
    FOP_MADD,
    FOP_RECPS,
    FOP_RSQRTS,
    FOP_MAX,
    FOP_MIN,
    FOP_MAXNM,
    FOP_MINNM,
};

// Vector integer/bitwise 3-same binary operations
enum {
    VOP_ADD,
    VOP_SUB,
    VOP_MUL,
    VOP_MLA,
    VOP_MLS,
    VOP_SQADD,
    VOP_UQADD,
    VOP_SQSUB,
    VOP_UQSUB,
    VOP_CMGT_S,
    VOP_CMGT_U,
    VOP_CMGE_S,
    VOP_CMGE_U,
    VOP_CMEQ,
    VOP_CMTST,
    VOP_SMAX,
    VOP_UMAX,
    VOP_SMIN,
    VOP_UMIN,
    VOP_SABD,
    VOP_UABD,
    VOP_SABA,
    VOP_UABA,
    VOP_ADDP,
    VOP_SMAXP,
    VOP_UMAXP,
    VOP_SMINP,
    VOP_UMINP,
    VOP_AND,
    VOP_BIC,
    VOP_ORR,
    VOP_ORN,
    VOP_EOR,
    VOP_BSL,
    VOP_BIT,
    VOP_BIF,
};

// Vector unary integer/bitwise/rev operations
enum {
    VUN_NOT,
    VUN_NEG,
    VUN_ABS,
    VUN_CMGT0,
    VUN_CMGE0,
    VUN_CMEQ0,
    VUN_CMLE0,
    VUN_CMLT0,
    VUN_REV64,
    VUN_REV32,
    VUN_REV16,
    VUN_ADDP_SCALAR, // ADDP Dd, Vn.2D
};

// Vector FP unary auxiliary operations
enum {
    VFAUX_ABS,
    VFAUX_NEG,
    VFAUX_RECPE,
    VFAUX_RSQRTE,
};

// Generic lane-wise integer operations (sl_gen)
enum {
    LOP_SQADD, LOP_UQADD, LOP_SQSUB, LOP_UQSUB, LOP_SUQADD, LOP_USQADD,
    LOP_SHL, LOP_RSHL, LOP_QSHL, LOP_QRSHL,
    LOP_SHLI, LOP_QSHLI, LOP_QSHLUI, LOP_SHRI, LOP_RSHRI, LOP_SRAI, LOP_RSRAI, LOP_SRI, LOP_SLI,
    LOP_SQDMULH, LOP_SQRDMULH, LOP_PMUL,
    LOP_SQABS, LOP_SQNEG, LOP_ABS, LOP_NEG, LOP_CLS, LOP_CLZ, LOP_CNT, LOP_RBIT, LOP_URECPE, LOP_URSQRTE,
    LOP_HADD, LOP_RHADD, LOP_HSUB, LOP_ABD, LOP_ABA,
    // long: result lanes sz+1
    LOP_ADDL, LOP_SUBL, LOP_ABDL, LOP_ABAL, LOP_MLAL, LOP_MLSL, LOP_MULL, LOP_ADDW, LOP_SUBW,
    LOP_SQDMULL, LOP_SQDMLAL, LOP_SQDMLSL, LOP_PMULL, LOP_SHLL,
    // narrow: sz = destination lane size, a/b are sz+1
    LOP_XTN, LOP_SQXTN, LOP_UQXTN, LOP_SQXTUN, LOP_SHRN, LOP_RSHRN, LOP_QSHRN, LOP_QRSHRN, LOP_QSHRUN,
    LOP_QRSHRUN, LOP_ADDHN, LOP_RADDHN, LOP_SUBHN, LOP_RSUBHN,
    LOP_SHLLI,
};
#define LOP_U 256

// ---- Scalar FP helpers
void     fp_op_s(Cpu *c, int op, int d, int n, int m);
void     fp_op_d(Cpu *c, int op, int d, int n, int m);
void     fp_scalar_op_s(Cpu *c, int op, int d, int n, int m); // handles RECPS/RSQRTS first-arg negation
void     fp_scalar_op_d(Cpu *c, int op, int d, int n, int m);
void     fp_fma_s(Cpu *c, int na, int nn, int d, int n, int m, int a);
void     fp_fma_d(Cpu *c, int na, int nn, int d, int n, int m, int a);
void     fp_dp1_s(Cpu *c, int opc, int d, int n); // 0=MOV,1=ABS,2=NEG,3=SQRT,4=S2D,5=S2H,8..14=FRINT(rm=opc-8)
void     fp_dp1_d(Cpu *c, int opc, int d, int n); // 0=MOV,1=ABS,2=NEG,3=SQRT,4=D2S,5=D2H,8..14=FRINT(rm=opc-8)
void     fp_h2f(Cpu *c, int to_d, int d, int n);
void     fp_d2s_odd(Cpu *c, int d, int n);
void     fp_cmp_s(Cpu *c, int n, int m, int zero);
void     fp_cmp_d(Cpu *c, int n, int m, int zero);
void     fp_ccmp_s(Cpu *c, int cond_true, int n, int m, uint32_t nzcv_imm);
void     fp_ccmp_d(Cpu *c, int cond_true, int n, int m, uint32_t nzcv_imm);
void     fp_csel_s(Cpu *c, int cond_true, int d, int n, int m);
void     fp_csel_d(Cpu *c, int cond_true, int d, int n, int m);
void     fp_imm_s(Cpu *c, int d, uint32_t bits);
void     fp_imm_d(Cpu *c, int d, uint64_t bits);
uint64_t fp_toint_s(Cpu *c, int rm, int fbits, int ib, int uns, int n);
uint64_t fp_toint_d(Cpu *c, int rm, int fbits, int ib, int uns, int n);
void     fp_fromint_s(Cpu *c, int d, uint64_t v, int ib, int uns, int fbits);
void     fp_fromint_d(Cpu *c, int d, uint64_t v, int ib, int uns, int fbits);
void     fp_scalar_cmp_s(Cpu *c, int cop, int swap, int d, int n, int m); // m < 0 => compare with 0.0
void     fp_scalar_cmp_d(Cpu *c, int cop, int swap, int d, int n, int m);
void     fp_scalar_toint_s(Cpu *c, int rm, int fbits, int uns, int d, int n);
void     fp_scalar_toint_d(Cpu *c, int rm, int fbits, int uns, int d, int n);
void     fp_scalar_fromint_s(Cpu *c, int fbits, int uns, int d, int n);
void     fp_scalar_fromint_d(Cpu *c, int fbits, int uns, int d, int n);
void     fp_recpx_s(Cpu *c, int d, int n);
void     fp_recpx_d(Cpu *c, int d, int n);
void     fp_recpe_s(Cpu *c, int d, int n);
void     fp_recpe_d(Cpu *c, int d, int n);
void     fp_rsqrte_s(Cpu *c, int d, int n);
void     fp_rsqrte_d(Cpu *c, int d, int n);
void     fp_scalar_idx_s(Cpu *c, int opc, int u, int d, int n, int m, int idx);
void     fp_scalar_idx_d(Cpu *c, int opc, int u, int d, int n, int m, int idx);
void     fp_scalar_pair_s(Cpu *c, int op, int d, int n);
void     fp_scalar_pair_d(Cpu *c, int op, int d, int n);

// ---- Vector FP helpers
void v_fop_s(Cpu *c, int op, int Q, int d, int n, int m);
void v_fop_d(Cpu *c, int op, int Q, int d, int n, int m);
void v_fma_s(Cpu *c, int sub, int Q, int d, int n, int m);
void v_fma_d(Cpu *c, int sub, int Q, int d, int n, int m);
void v_fpair_s(Cpu *c, int op, int Q, int d, int n, int m);
void v_fpair_d(Cpu *c, int op, int Q, int d, int n, int m);
void v_fidx_s(Cpu *c, int opc, int u, int Q, int d, int n, int m, int idx);
void v_fidx_d(Cpu *c, int opc, int u, int Q, int d, int n, int m, int idx);
void v_fcmp_s(Cpu *c, int cop, int swap, int Q, int d, int n, int m); // m < 0 => 0.0
void v_fcmp_d(Cpu *c, int cop, int swap, int Q, int d, int n, int m);
void v_faux_s(Cpu *c, int op, int Q, int d, int n);
void v_faux_d(Cpu *c, int op, int Q, int d, int n);
void v_frint_s(Cpu *c, int rm, int Q, int d, int n);
void v_frint_d(Cpu *c, int rm, int Q, int d, int n);
void v_ftoint_s(Cpu *c, int rm, int fbits, int uns, int Q, int d, int n);
void v_ftoint_d(Cpu *c, int rm, int fbits, int uns, int Q, int d, int n);
void v_ffromint_s(Cpu *c, int fbits, int uns, int Q, int d, int n);
void v_ffromint_d(Cpu *c, int fbits, int uns, int Q, int d, int n);
void sv_fred_s(Cpu *c, int op, int d, int n);
void sv_fcvtl(Cpu *c, int sz, int part, int d, int n);
void sv_fcvtn(Cpu *c, int sz, int part, int odd, int d, int n);

// ---- Vector & scalar integer / bitwise / copy / permute / shift helpers
void v_bin(Cpu *c, int op, int Q, int sz, int d, int n, int m);
void v_un(Cpu *c, int op, int Q, int sz, int d, int n);
void v_s3same64(Cpu *c, int op, int d, int n, int m);
void v_sun64(Cpu *c, int op, int d, int n);
void v_copy_scalar_dup(Cpu *c, int sz, int d, int n, int idx);
void v_copy_dup_elem(Cpu *c, int Q, int sz, int d, int n, int idx);
void v_copy_dup_gen(Cpu *c, int Q, int sz, int d, uint64_t val);
void v_copy_ins_elem(Cpu *c, int sz, int d, int idx, int n, int idx2);
void v_copy_ins_gen(Cpu *c, int sz, int d, int idx, uint64_t val);
void v_permute(Cpu *c, int kind, int part, int Q, int sz, int d, int n, int m); // 1=UZP, 2=TRN, 3=ZIP
void v_ext(Cpu *c, int Q, int imm4, int d, int n, int m);
void v_modimm(Cpu *c, int mode, int Q, int d, uint64_t imm); // 0=MOVI, 1=ORRI, 2=BICI
void v_shift_imm_simple(Cpu *c, int op, int Q, int sz, int d, int n, int amt); // op: 0=SSHR,1=USHR,2=SSRA,3=USRA,4=SHL; Q=2 scalar
void v_mul_idx(Cpu *c, int op, int Q, int sz, int d, int n, int m, int idx); // 0=MUL, 1=MLA, 2=MLS
void sl_gen(Cpu *c, int op, int sz, int ne, int d, int szd, int offd, int keep,
            int n, int szn, int offn, int m, int szm, int offm, int bidx, uint64_t bimm);
void sl_addlp(Cpu *c, int u, int acc, int Q, int sz, int d, int n);
void sl_across(Cpu *c, int op, int u, int Q, int sz, int d, int n);
void sl_pmull64(Cpu *c, int part, int d, int n, int m);
void sv_tbl(Cpu *c, int Q, int len, int tbx, int d, int n, int m);

// ---- Crypto & CRC32
void     sv_aes(Cpu *c, int op, int d, int n);
void     sv_sha1hash(Cpu *c, int op, int d, int n, int m);
void     sv_sha256hash(Cpu *c, int part1, int d, int n, int m);
void     sv_sha_misc(Cpu *c, int op, int d, int n, int m);
uint32_t simd_crc32(uint32_t acc, uint64_t v, int bytes);
uint32_t simd_crc32c(uint32_t acc, uint64_t v, int bytes);
#define CRC32(acc, v, n)  simd_crc32((uint32_t)(acc), (uint64_t)(v), (n))
#define CRC32C(acc, v, n) simd_crc32c((uint32_t)(acc), (uint64_t)(v), (n))

// ---- Vector / FP memory loads & stores (canonical-LE direct byte transfers)
void v_ld(Cpu *c, int scale, int rt, uint64_t ea);
void v_st(Cpu *c, int scale, int rt, uint64_t ea);
void v_ldp(Cpu *c, int scale, int rt, int rt2, uint64_t ea);
void v_stp(Cpu *c, int scale, int rt, int rt2, uint64_t ea);
void sl_ldm(Cpu *c, int Q, int sz, int selem, int rpt, int t, uint64_t ea);
void sl_stm(Cpu *c, int Q, int sz, int selem, int rpt, int t, uint64_t ea);
void sl_lds(Cpu *c, int sz, int selem, int idx, int t, uint64_t ea);
void sl_sts(Cpu *c, int sz, int selem, int idx, int t, uint64_t ea);
void sl_ldr(Cpu *c, int Q, int sz, int selem, int t, uint64_t ea);

// ---- Compact out-of-line 64-bit GPR load/store/pair helpers (slashes PPC32 code bloat!)
void g_ld64_r(Cpu *c, int rt, uint32_t ea);
void g_st64_r(Cpu *c, int rt, uint32_t ea);
void g_ld32_r(Cpu *c, int rt, uint32_t ea);
void g_ld64_wb(Cpu *c, int rt, int rn, int32_t imm9, int pre);
void g_st64_wb(Cpu *c, int rt, int rn, int32_t imm9, int pre);
void g_ldp64(Cpu *c, int rt, int rt2, int rn, int32_t off, int mode);
void g_stp64(Cpu *c, int rt, int rt2, int rn, int32_t off, int mode);

// ---- Packed single-word descriptor helpers (1-arg desc = 3-4 PPC32 insns per AArch64 insn!)
void g_ld64_u(Cpu *c, uint32_t desc);
void g_st64_u(Cpu *c, uint32_t desc);
void g_ld32_u(Cpu *c, uint32_t desc);
void g_st32_u(Cpu *c, uint32_t desc);
void g_ld16_u(Cpu *c, uint32_t desc);
void g_st16_u(Cpu *c, uint32_t desc);
void g_ld8_u(Cpu *c, uint32_t desc);
void g_st8_u(Cpu *c, uint32_t desc);
void g_lds_u(Cpu *c, uint32_t desc);
void g_ldst_s(Cpu *c, uint32_t desc);
void g_ldst_x(Cpu *c, uint32_t desc);
void g_ldp64_d(Cpu *c, uint32_t desc);
void g_stp64_d(Cpu *c, uint32_t desc);
void g_ldp32_d(Cpu *c, uint32_t desc);
void g_stp32_d(Cpu *c, uint32_t desc);

void g_addsub_is(Cpu *c, uint32_t desc);
void g_addsub_rs(Cpu *c, uint32_t desc);
void g_addi64(Cpu *c, uint32_t desc);
void g_mov64(Cpu *c, uint32_t desc);
void g_csel(Cpu *c, uint32_t desc);

void v_ld_u(Cpu *c, uint32_t desc);
void v_st_u(Cpu *c, uint32_t desc);
void v_ld_s(Cpu *c, uint32_t desc);
void v_st_s(Cpu *c, uint32_t desc);
void v_ldp_p(Cpu *c, uint32_t desc);
void v_stp_p(Cpu *c, uint32_t desc);
void fp_op_p(Cpu *c, uint32_t desc);
void fp_cmp_p(Cpu *c, uint32_t desc);
void fp_dp1_p(Cpu *c, uint32_t desc);
void v_bin_p(Cpu *c, uint32_t desc);

// ---- Compact cross-RPL / indirect branch & call dispatch helpers
void rt_call(Cpu *c, uint32_t target, uint32_t lr);
void rt_blr(Cpu *c, int rn, uint32_t lr);
void rt_tail(Cpu *c, uint32_t target);
void rt_br(Cpu *c, int rn);
uint32_t rt_current_core(const Cpu *c);

// ---- Direct acnh_rt.rpl leaf math & sead::CriticalSection fast-paths (zero dcache lookup!)
void rt_fast_sqrtf(Cpu *c);
void rt_fast_sinf(Cpu *c);
void rt_fast_cosf(Cpu *c);
void rt_fast_acosf(Cpu *c);
void rt_sead_cs_lock(Cpu *c);
void rt_sead_cs_unlock(Cpu *c);

// ---- Fast always-inline helpers for selectively inlined hot functions (0 bytes in cold files)
ACNH_ALWAYS_INLINE uint64_t hot_adds64(Cpu *c, uint64_t a, uint64_t b) {
    uint64_t r = a + b;
    c->nzcv = MKFLAGS((uint32_t)(r >> 63), r == 0ull, r < a, (uint32_t)(((a ^ r) & (b ^ r)) >> 63));
    return r;
}
ACNH_ALWAYS_INLINE uint64_t hot_subs64(Cpu *c, uint64_t a, uint64_t b) {
    uint64_t r = a - b;
    c->nzcv = MKFLAGS((uint32_t)(r >> 63), r == 0ull, a >= b, (uint32_t)(((a ^ b) & (a ^ r)) >> 63));
    return r;
}
ACNH_ALWAYS_INLINE uint32_t hot_adds32(Cpu *c, uint32_t a, uint32_t b) {
    uint32_t r = a + b;
    c->nzcv = MKFLAGS(r >> 31, r == 0u, r < a, ((a ^ r) & (b ^ r)) >> 31);
    return r;
}
ACNH_ALWAYS_INLINE uint32_t hot_subs32(Cpu *c, uint32_t a, uint32_t b) {
    uint32_t r = a - b;
    c->nzcv = MKFLAGS(r >> 31, r == 0u, a >= b, ((a ^ b) & (a ^ r)) >> 31);
    return r;
}
ACNH_ALWAYS_INLINE uint64_t hot_logic64(Cpu *c, uint64_t r) {
    c->nzcv = MKFLAGS((uint32_t)(r >> 63), r == 0ull, 0u, 0u);
    return r;
}
ACNH_ALWAYS_INLINE uint32_t hot_logic32(Cpu *c, uint32_t r) {
    c->nzcv = MKFLAGS(r >> 31, r == 0u, 0u, 0u);
    return r;
}

ACNH_ALWAYS_INLINE void hot_v_ld(Cpu *c, int sc, int rt, uint32_t ea) {
    acnh_u32u *dst = (acnh_u32u *)c->v[rt].b;
    const uint8_t *src = c->mem + ea;
    if (sc == 2) {
        dst[0] = *(const acnh_u32u *)src;
        dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
    } else if (sc == 3) {
        dst[0] = *(const acnh_u32u *)src;
        dst[1] = *(const acnh_u32u *)(src + 4);
        dst[2] = 0u; dst[3] = 0u;
    } else if (sc == 4) {
        dst[0] = *(const acnh_u32u *)src;
        dst[1] = *(const acnh_u32u *)(src + 4);
        dst[2] = *(const acnh_u32u *)(src + 8);
        dst[3] = *(const acnh_u32u *)(src + 12);
    } else if (sc == 1) {
        dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
        *(acnh_u16u *)c->v[rt].b = *(const acnh_u16u *)src;
    } else {
        dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
        c->v[rt].b[0] = *src;
    }
}

ACNH_ALWAYS_INLINE void hot_v_st(Cpu *c, int sc, int rt, uint32_t ea) {
    const acnh_u32u *src = (const acnh_u32u *)c->v[rt].b;
    uint8_t *dst = c->mem + ea;
    if (sc == 2) {
        *(acnh_u32u *)dst = src[0];
    } else if (sc == 3) {
        *(acnh_u32u *)dst       = src[0];
        *(acnh_u32u *)(dst + 4) = src[1];
    } else if (sc == 4) {
        *(acnh_u32u *)dst        = src[0];
        *(acnh_u32u *)(dst + 4)  = src[1];
        *(acnh_u32u *)(dst + 8)  = src[2];
        *(acnh_u32u *)(dst + 12) = src[3];
    } else if (sc == 1) {
        *(acnh_u16u *)dst = *(const acnh_u16u *)c->v[rt].b;
    } else {
        *dst = c->v[rt].b[0];
    }
}

ACNH_ALWAYS_INLINE void hot_v_ld1(Cpu *c, int sz, int idx, int rt, uint32_t ea) {
    const uint8_t *src = c->mem + ea;
    uint8_t *dst = c->v[rt].b;
    if (sz == 2) {
        ((acnh_u32u *)dst)[idx] = *(const acnh_u32u *)src;
    } else if (sz == 3) {
        acnh_u32u *d32 = (acnh_u32u *)dst + (idx << 1);
        d32[0] = *(const acnh_u32u *)src;
        d32[1] = *(const acnh_u32u *)(src + 4);
    } else if (sz == 1) {
        ((acnh_u16u *)dst)[idx] = *(const acnh_u16u *)src;
    } else {
        dst[idx] = *src;
    }
}

ACNH_ALWAYS_INLINE void hot_v_st1(Cpu *c, int sz, int idx, int rt, uint32_t ea) {
    uint8_t *dst = c->mem + ea;
    const uint8_t *src = c->v[rt].b;
    if (sz == 2) {
        *(acnh_u32u *)dst = ((const acnh_u32u *)src)[idx];
    } else if (sz == 3) {
        const acnh_u32u *s32 = (const acnh_u32u *)src + (idx << 1);
        *(acnh_u32u *)dst       = s32[0];
        *(acnh_u32u *)(dst + 4) = s32[1];
    } else if (sz == 1) {
        *(acnh_u16u *)dst = ((const acnh_u16u *)src)[idx];
    } else {
        *dst = src[idx];
    }
}

ACNH_ALWAYS_INLINE void hot_v_setf32(Cpu *c, int d, float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[0] = ACNH_HOST_BE ? __builtin_bswap32(u) : u;
    dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
}

ACNH_ALWAYS_INLINE void hot_v_setf64(Cpu *c, int d, double f) {
    uint64_t u;
    memcpy(&u, &f, 8);
    le_st64(c->v[d].b, u);
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[2] = 0u; dst[3] = 0u;
}

ACNH_ALWAYS_INLINE void hot_fp_op_s(Cpu *c, int op, int d, int n, int m) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        float a = v_getf32(&c->v[n], 0);
        float b = v_getf32(&c->v[m], 0);
        float r = (op == FOP_ADD) ? (a + b)
                : (op == FOP_SUB) ? (a - b)
                : (op == FOP_MUL) ? (a * b)
                                  : (a / b);
        if (__builtin_expect(r == r, 1)) {
            hot_v_setf32(c, d, r);
            return;
        }
    }
    fp_op_s(c, op, d, n, m);
}

ACNH_ALWAYS_INLINE void hot_fp_op_d(Cpu *c, int op, int d, int n, int m) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        double a = v_getf64(&c->v[n], 0);
        double b = v_getf64(&c->v[m], 0);
        double r = (op == FOP_ADD) ? (a + b)
                 : (op == FOP_SUB) ? (a - b)
                 : (op == FOP_MUL) ? (a * b)
                                   : (a / b);
        if (__builtin_expect(r == r, 1)) {
            hot_v_setf64(c, d, r);
            return;
        }
    }
    fp_op_d(c, op, d, n, m);
}

ACNH_ALWAYS_INLINE void hot_fp_cmp_s(Cpu *c, int n, int m, int zero) {
    if (__builtin_expect((c->fpcr & FPCR_FZ_FAST_GUARD) == 0ull, 1)) {
        float a = v_getf32(&c->v[n], 0);
        float b = zero ? 0.0f : v_getf32(&c->v[m], 0);
        c->nzcv = (a == b) ? 0x60000000ull
                : (a <  b) ? 0x80000000ull
                : (a >  b) ? 0x20000000ull
                           : 0x30000000ull;
        return;
    }
    fp_cmp_s(c, n, m, zero);
}

ACNH_ALWAYS_INLINE void hot_fp_cmp_d(Cpu *c, int n, int m, int zero) {
    if (__builtin_expect((c->fpcr & FPCR_FZ_FAST_GUARD) == 0ull, 1)) {
        double a = v_getf64(&c->v[n], 0);
        double b = zero ? 0.0 : v_getf64(&c->v[m], 0);
        c->nzcv = (a == b) ? 0x60000000ull
                : (a <  b) ? 0x80000000ull
                : (a >  b) ? 0x20000000ull
                           : 0x30000000ull;
        return;
    }
    fp_cmp_d(c, n, m, zero);
}

ACNH_ALWAYS_INLINE void hot_fp_un_s(Cpu *c, int opc, int d, int n) {
    uint32_t u = v_get32(&c->v[n], 0);
    if (opc == 1)      u &= 0x7FFFFFFFu;
    else if (opc == 2) u ^= 0x80000000u;
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[0] = ACNH_HOST_BE ? __builtin_bswap32(u) : u;
    dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
}

ACNH_ALWAYS_INLINE void hot_fp_un_d(Cpu *c, int opc, int d, int n) {
    uint64_t u = v_get64(&c->v[n], 0);
    if (opc == 1)      u &= 0x7FFFFFFFFFFFFFFFull;
    else if (opc == 2) u ^= 0x8000000000000000ull;
    le_st64(c->v[d].b, u);
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[2] = 0u; dst[3] = 0u;
}

ACNH_ALWAYS_INLINE void hot_fp_csel_s(Cpu *c, int cond_true, int d, int n, int m) {
    uint32_t w = *(const acnh_u32u *)c->v[cond_true ? n : m].b;
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[0] = w; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
}

ACNH_ALWAYS_INLINE void hot_fp_csel_d(Cpu *c, int cond_true, int d, int n, int m) {
    const acnh_u32u *src = (const acnh_u32u *)c->v[cond_true ? n : m].b;
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = 0u; dst[3] = 0u;
}

ACNH_ALWAYS_INLINE void hot_v_mov128(Cpu *c, int d, int n) {
    const acnh_u32u *src = (const acnh_u32u *)c->v[n].b;
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
}

ACNH_ALWAYS_INLINE void hot_v_mov64(Cpu *c, int d, int n) {
    const acnh_u32u *src = (const acnh_u32u *)c->v[n].b;
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[0] = src[0]; dst[1] = src[1]; dst[2] = 0u; dst[3] = 0u;
}

ACNH_ALWAYS_INLINE uint64_t hot_lda8(const Cpu *c, uint64_t a) {
    uint8_t v = *(const volatile uint8_t *)(c->mem + (uint32_t)a);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return (uint64_t)v;
}

ACNH_ALWAYS_INLINE uint64_t hot_lda32(const Cpu *c, uint64_t a) {
    uint32_t v = le_ld32(c->mem + (uint32_t)a);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    return (uint64_t)v;
}

ACNH_ALWAYS_INLINE void hot_v_mov(Cpu *c, int Q, int d, int n) {
    const acnh_u32u *src = (const acnh_u32u *)c->v[n].b;
    acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
    dst[0] = src[0];
    dst[1] = src[1];
    if (Q) {
        dst[2] = src[2];
        dst[3] = src[3];
    } else {
        dst[2] = 0u;
        dst[3] = 0u;
    }
}

#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)
// Local intra-RPL Espresso paired-single & minimax math fast-path helpers (hot_0_ps.c) — zero .fimport_acnh_rt hops!
void  hot0_v_fop_s(Cpu *c, int op, int Q, int d, int n, int m);
void  hot0_v_fma_s(Cpu *c, int sub, int Q, int d, int n, int m);
void  hot0_v_fidx_s(Cpu *c, int opc, int u, int Q, int d, int n, int m, int idx);
void  hot0_v_fadd4(Cpu *c, int d, int n, int m);
void  hot0_v_fsub4(Cpu *c, int d, int n, int m);
void  hot0_v_fmul4(Cpu *c, int d, int n, int m);
void  hot0_v_fadd2(Cpu *c, int d, int n, int m);
void  hot0_v_fsub2(Cpu *c, int d, int n, int m);
void  hot0_v_fmul2(Cpu *c, int d, int n, int m);
void  hot0_v_fmin4(Cpu *c, int d, int n, int m);
void  hot0_v_fmax4(Cpu *c, int d, int n, int m);
void  hot0_v_frecps(Cpu *c, int Q, int d, int n, int m);
void  hot0_v_frsqrts(Cpu *c, int Q, int d, int n, int m);
void  hot0_v_fpair_s(Cpu *c, int op, int Q, int d, int n, int m);
void  hot0_v_fcmp_s(Cpu *c, int cop, int swap, int Q, int d, int n, int m);
void  hot0_v_faux_s(Cpu *c, int op, int Q, int d, int n);
void  hot0_sv_tbl(Cpu *c, int Q, int len, int tbx, int d, int n, int m);
void  hot0_v_fidx_mul4(Cpu *c, int d, int n, int m, int idx);
void  hot0_v_fidx_mla4(Cpu *c, int d, int n, int m, int idx);
float hot0_fast_sinf(float x);
float hot0_fast_cosf(float x);
float hot0_fast_tanf(float x);
float hot0_fast_acosf(float x);
#else
#define hot0_fast_sinf(x)  sinf(x)
#define hot0_fast_cosf(x)  cosf(x)
#define hot0_fast_tanf(x)  tanf(x)
#define hot0_fast_acosf(x) acosf(x)
#endif

ACNH_ALWAYS_INLINE void hot_v_fop_s(Cpu *c, int op, int Q, int d, int n, int m) {
#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)
    if (__builtin_constant_p(op) && __builtin_constant_p(Q)) {
        if (Q == 1) {
            if (op == FOP_ADD) { hot0_v_fadd4(c, d, n, m); return; }
            if (op == FOP_SUB) { hot0_v_fsub4(c, d, n, m); return; }
            if (op == FOP_MUL) { hot0_v_fmul4(c, d, n, m); return; }
            if (op == FOP_MIN) { hot0_v_fmin4(c, d, n, m); return; }
            if (op == FOP_MAX) { hot0_v_fmax4(c, d, n, m); return; }
        } else {
            if (op == FOP_ADD) { hot0_v_fadd2(c, d, n, m); return; }
            if (op == FOP_SUB) { hot0_v_fsub2(c, d, n, m); return; }
            if (op == FOP_MUL) { hot0_v_fmul2(c, d, n, m); return; }
        }
        if (op == FOP_RECPS)  { hot0_v_frecps(c, Q, d, n, m); return; }
        if (op == FOP_RSQRTS) { hot0_v_frsqrts(c, Q, d, n, m); return; }
    }
    hot0_v_fop_s(c, op, Q, d, n, m);
#elif defined(__WIIU__)
    v_fop_s(c, op, Q, d, n, m);
#else
    if ((op == FOP_ADD || op == FOP_SUB || op == FOP_MUL) &&
        __builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        float a0 = v_getf32(&c->v[n], 0), b0 = v_getf32(&c->v[m], 0);
        float a1 = v_getf32(&c->v[n], 1), b1 = v_getf32(&c->v[m], 1);
        float r0 = (op == FOP_ADD) ? (a0 + b0) : (op == FOP_SUB) ? (a0 - b0) : (a0 * b0);
        float r1 = (op == FOP_ADD) ? (a1 + b1) : (op == FOP_SUB) ? (a1 - b1) : (a1 * b1);
        if (Q) {
            float a2 = v_getf32(&c->v[n], 2), b2 = v_getf32(&c->v[m], 2);
            float a3 = v_getf32(&c->v[n], 3), b3 = v_getf32(&c->v[m], 3);
            float r2 = (op == FOP_ADD) ? (a2 + b2) : (op == FOP_SUB) ? (a2 - b2) : (a2 * b2);
            float r3 = (op == FOP_ADD) ? (a3 + b3) : (op == FOP_SUB) ? (a3 - b3) : (a3 * b3);
            if (__builtin_expect(r0 == r0 && r1 == r1 && r2 == r2 && r3 == r3, 1)) {
                v_putf32(&c->v[d], 0, r0);
                v_putf32(&c->v[d], 1, r1);
                v_putf32(&c->v[d], 2, r2);
                v_putf32(&c->v[d], 3, r3);
                return;
            }
        } else {
            if (__builtin_expect(r0 == r0 && r1 == r1, 1)) {
                v_putf32(&c->v[d], 0, r0);
                v_putf32(&c->v[d], 1, r1);
                acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
                dst[2] = 0u; dst[3] = 0u;
                return;
            }
        }
    }
    v_fop_s(c, op, Q, d, n, m);
#endif
}

ACNH_ALWAYS_INLINE void hot_v_fma_s(Cpu *c, int sub, int Q, int d, int n, int m) {
#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)
    hot0_v_fma_s(c, sub, Q, d, n, m);
#elif defined(__WIIU__)
    v_fma_s(c, sub, Q, d, n, m);
#else
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        float acc0 = v_getf32(&c->v[d], 0), a0 = v_getf32(&c->v[n], 0), b0 = v_getf32(&c->v[m], 0);
        float acc1 = v_getf32(&c->v[d], 1), a1 = v_getf32(&c->v[n], 1), b1 = v_getf32(&c->v[m], 1);
        float r0 = __builtin_fmaf(sub ? -a0 : a0, b0, acc0);
        float r1 = __builtin_fmaf(sub ? -a1 : a1, b1, acc1);
        if (Q) {
            float acc2 = v_getf32(&c->v[d], 2), a2 = v_getf32(&c->v[n], 2), b2 = v_getf32(&c->v[m], 2);
            float acc3 = v_getf32(&c->v[d], 3), a3 = v_getf32(&c->v[n], 3), b3 = v_getf32(&c->v[m], 3);
            float r2 = __builtin_fmaf(sub ? -a2 : a2, b2, acc2);
            float r3 = __builtin_fmaf(sub ? -a3 : a3, b3, acc3);
            if (__builtin_expect(r0 == r0 && r1 == r1 && r2 == r2 && r3 == r3, 1)) {
                v_putf32(&c->v[d], 0, r0);
                v_putf32(&c->v[d], 1, r1);
                v_putf32(&c->v[d], 2, r2);
                v_putf32(&c->v[d], 3, r3);
                return;
            }
        } else {
            if (__builtin_expect(r0 == r0 && r1 == r1, 1)) {
                v_putf32(&c->v[d], 0, r0);
                v_putf32(&c->v[d], 1, r1);
                acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
                dst[2] = 0u; dst[3] = 0u;
                return;
            }
        }
    }
    v_fma_s(c, sub, Q, d, n, m);
#endif
}

ACNH_ALWAYS_INLINE void hot_v_fidx_s(Cpu *c, int opc, int Q, int d, int n, int m, int idx) {
#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)
    if (__builtin_constant_p(opc) && __builtin_constant_p(Q) && Q == 1) {
        if (opc == 9) { hot0_v_fidx_mul4(c, d, n, m, idx); return; }
        if (opc == 1) { hot0_v_fidx_mla4(c, d, n, m, idx); return; }
    }
    hot0_v_fidx_s(c, opc, 0, Q, d, n, m, idx);
#elif defined(__WIIU__)
    v_fidx_s(c, opc, 0, Q, d, n, m, idx);
#else
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        float b  = v_getf32(&c->v[m], idx);
        float a0 = v_getf32(&c->v[n], 0);
        float a1 = v_getf32(&c->v[n], 1);
        float r0, r1;
        if (opc == 9) {
            r0 = a0 * b;
            r1 = a1 * b;
        } else {
            float acc0 = v_getf32(&c->v[d], 0);
            float acc1 = v_getf32(&c->v[d], 1);
            r0 = __builtin_fmaf((opc == 5) ? -a0 : a0, b, acc0);
            r1 = __builtin_fmaf((opc == 5) ? -a1 : a1, b, acc1);
        }
        if (Q) {
            float a2 = v_getf32(&c->v[n], 2);
            float a3 = v_getf32(&c->v[n], 3);
            float r2, r3;
            if (opc == 9) {
                r2 = a2 * b;
                r3 = a3 * b;
            } else {
                float acc2 = v_getf32(&c->v[d], 2);
                float acc3 = v_getf32(&c->v[d], 3);
                r2 = __builtin_fmaf((opc == 5) ? -a2 : a2, b, acc2);
                r3 = __builtin_fmaf((opc == 5) ? -a3 : a3, b, acc3);
            }
            if (__builtin_expect(r0 == r0 && r1 == r1 && r2 == r2 && r3 == r3, 1)) {
                v_putf32(&c->v[d], 0, r0);
                v_putf32(&c->v[d], 1, r1);
                v_putf32(&c->v[d], 2, r2);
                v_putf32(&c->v[d], 3, r3);
                return;
            }
        } else {
            if (__builtin_expect(r0 == r0 && r1 == r1, 1)) {
                v_putf32(&c->v[d], 0, r0);
                v_putf32(&c->v[d], 1, r1);
                acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
                dst[2] = 0u; dst[3] = 0u;
                return;
            }
        }
    }
    v_fidx_s(c, opc, 0, Q, d, n, m, idx);
#endif
}

ACNH_ALWAYS_INLINE void hot_fp_fma_s(Cpu *c, int na, int nn, int d, int n, int m, int a) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        float x = v_getf32(&c->v[n], 0);
        float y = v_getf32(&c->v[m], 0);
        float z = v_getf32(&c->v[a], 0);
        if (nn) x = -x;
        if (na) z = -z;
        float r = __builtin_fmaf(x, y, z);
        if (__builtin_expect(r == r, 1)) {
            hot_v_setf32(c, d, r);
            return;
        }
    }
    fp_fma_s(c, na, nn, d, n, m, a);
}

ACNH_ALWAYS_INLINE void hot_v_fpair_s(Cpu *c, int op, int Q, int d, int n, int m) {
#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)
    hot0_v_fpair_s(c, op, Q, d, n, m);
#else
    v_fpair_s(c, op, Q, d, n, m);
#endif
}

ACNH_ALWAYS_INLINE void hot_v_fcmp_s(Cpu *c, int cop, int swap, int Q, int d, int n, int m) {
#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)
    hot0_v_fcmp_s(c, cop, swap, Q, d, n, m);
#else
    v_fcmp_s(c, cop, swap, Q, d, n, m);
#endif
}

ACNH_ALWAYS_INLINE void hot_v_faux_s(Cpu *c, int op, int Q, int d, int n) {
#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)
    hot0_v_faux_s(c, op, Q, d, n);
#else
    v_faux_s(c, op, Q, d, n);
#endif
}

ACNH_ALWAYS_INLINE void hot_v_faux_est_s(Cpu *c, int op, int Q, int d, int n) {
    hot_v_faux_s(c, op, Q, d, n);
}

ACNH_ALWAYS_INLINE void hot_sv_tbl(Cpu *c, int Q, int len, int tbx, int d, int n, int m) {
#if defined(__WIIU__) && defined(ACNH_HOT0_LOCAL_HELPERS)
    hot0_sv_tbl(c, Q, len, tbx, d, n, m);
#else
    sv_tbl(c, Q, len, tbx, d, n, m);
#endif
}

