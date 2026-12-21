// Shared Espresso PPC750CL Paired-Singles & zero-swap NEON inline helpers.
// Included by simd_hot.h (and optionally <part>_ps.c) for Wave B13c lifter lowering.
#pragma once
#include <stdint.h>
#include <string.h>

#include "cpu.h"

// ============================================================================
// Constant aligned float32 pairs for Paired-Singles superblocks (zero ODR)
// ============================================================================
static const float k_ps_zero[2]  __attribute__((aligned(8), unused)) = { 0.0f, 0.0f };
static const float k_ps_rsqrt[2] __attribute__((aligned(8), unused)) = { 0.5f, 1.5f };
static const float k_ps_recps[2] __attribute__((aligned(8), unused)) = { 2.0f, 3.0f };

// ============================================================================
// Interleaved LE <-> BE vector staging helpers for Paired-Singles superblocks
// ============================================================================

static __inline__ __attribute__((always_inline)) void ps_stage4_le(
    float dst_be[4], const uint8_t *src_le) {
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    uint32_t t0, t1, o;
    __asm__ (
        "lwbrx %[t0], 0, %[s]\n\t"
        "li    %[o], 4\n\t"
        "lwbrx %[t1], %[s], %[o]\n\t"
        "stw   %[t0],  0(%[d])\n\t"
        "li    %[o], 8\n\t"
        "stw   %[t1],  4(%[d])\n\t"
        "lwbrx %[t0], %[s], %[o]\n\t"
        "li    %[o], 12\n\t"
        "lwbrx %[t1], %[s], %[o]\n\t"
        "stw   %[t0],  8(%[d])\n\t"
        "stw   %[t1], 12(%[d])"
        : [t0]"=&r"(t0), [t1]"=&r"(t1), [o]"=&r"(o), "=m"(*(float (*)[4])dst_be)
        : [s]"b"(src_le), [d]"b"(dst_be), "m"(*(const char (*)[16])src_le)
    );
#elif ACNH_HOST_BE
    for (int i = 0; i < 4; i++) {
        uint32_t u = le_ld32(src_le + (i << 2));
        memcpy(&dst_be[i], &u, 4);
    }
#else
    memcpy(dst_be, src_le, 16);
#endif
}

static __inline__ __attribute__((always_inline)) void ps_stage2_le(
    float dst_be[4], const uint8_t *src_le) {
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    uint32_t t0, t1, o;
    uint32_t z = 0u;
    __asm__ (
        "lwbrx %[t0], 0, %[s]\n\t"
        "li    %[o], 4\n\t"
        "lwbrx %[t1], %[s], %[o]\n\t"
        "stw   %[t0],  0(%[d])\n\t"
        "stw   %[t1],  4(%[d])\n\t"
        "stw   %[z],   8(%[d])\n\t"
        "stw   %[z],  12(%[d])"
        : [t0]"=&r"(t0), [t1]"=&r"(t1), [o]"=&r"(o), "=m"(*(float (*)[4])dst_be)
        : [s]"b"(src_le), [d]"b"(dst_be), [z]"r"(z), "m"(*(const char (*)[8])src_le)
    );
#elif ACNH_HOST_BE
    uint32_t u0 = le_ld32(src_le + 0);
    uint32_t u1 = le_ld32(src_le + 4);
    memcpy(&dst_be[0], &u0, 4);
    memcpy(&dst_be[1], &u1, 4);
    dst_be[2] = 0.0f;
    dst_be[3] = 0.0f;
#else
    memcpy(dst_be, src_le, 8);
    dst_be[2] = 0.0f;
    dst_be[3] = 0.0f;
#endif
}

static __inline__ __attribute__((always_inline)) void ps_unstage4_le(
    uint8_t *dst_le, const float src_be[4]) {
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    uint32_t t0, t1, o;
    __asm__ (
        "lwz    %[t0],  0(%[s])\n\t"
        "li     %[o], 4\n\t"
        "lwz    %[t1],  4(%[s])\n\t"
        "stwbrx %[t0], 0, %[d]\n\t"
        "stwbrx %[t1], %[d], %[o]\n\t"
        "lwz    %[t0],  8(%[s])\n\t"
        "li     %[o], 8\n\t"
        "lwz    %[t1], 12(%[s])\n\t"
        "stwbrx %[t0], %[d], %[o]\n\t"
        "li     %[o], 12\n\t"
        "stwbrx %[t1], %[d], %[o]"
        : [t0]"=&r"(t0), [t1]"=&r"(t1), [o]"=&r"(o), "=m"(*(char (*)[16])dst_le)
        : [s]"b"(src_be), [d]"b"(dst_le), "m"(*(const float (*)[4])src_be)
    );
#elif ACNH_HOST_BE
    for (int i = 0; i < 4; i++) {
        uint32_t u;
        memcpy(&u, &src_be[i], 4);
        le_st32(dst_le + (i << 2), u);
    }
#else
    memcpy(dst_le, src_be, 16);
#endif
}

static __inline__ __attribute__((always_inline)) void ps_unstage2_le(
    uint8_t *dst_le, const float src_be[4]) {
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    uint32_t t0, t1, o;
    uint32_t z = 0u;
    __asm__ (
        "lwz    %[t0], 0(%[s])\n\t"
        "li     %[o], 4\n\t"
        "lwz    %[t1], 4(%[s])\n\t"
        "stwbrx %[t0], 0, %[d]\n\t"
        "stwbrx %[t1], %[d], %[o]\n\t"
        "stw    %[z],  8(%[d])\n\t"
        "stw    %[z], 12(%[d])"
        : [t0]"=&r"(t0), [t1]"=&r"(t1), [o]"=&r"(o), "=m"(*(char (*)[16])dst_le)
        : [s]"b"(src_be), [d]"b"(dst_le), [z]"r"(z), "m"(*(const float (*)[2])src_be)
    );
#elif ACNH_HOST_BE
    uint32_t u0, u1;
    memcpy(&u0, &src_be[0], 4);
    memcpy(&u1, &src_be[1], 4);
    le_st32(dst_le + 0, u0);
    le_st32(dst_le + 4, u1);
    memset(dst_le + 8, 0, 8);
#else
    memcpy(dst_le, src_be, 8);
    memset(dst_le + 8, 0, 8);
#endif
}

// Single-branch SWAR NaN/Inf check: bit 31 of ((r & 0x7FFFFFFFu) + 0x00800000u) is 1 iff
// exponent == 0xFF (i.e. lane is +/-Inf or NaN). Returns non-zero if ANY lane is NaN/Inf.
static __inline__ __attribute__((always_inline)) int ps_nan4_check_swar(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    uint32_t chk = ((r0 & 0x7FFFFFFFu) + 0x00800000u) |
                   ((r1 & 0x7FFFFFFFu) + 0x00800000u) |
                   ((r2 & 0x7FFFFFFFu) + 0x00800000u) |
                   ((r3 & 0x7FFFFFFFu) + 0x00800000u);
    return (int32_t)chk < 0;
}

static __inline__ __attribute__((always_inline)) int ps_nan2_check_swar(
    uint32_t r0, uint32_t r1) {
    uint32_t chk = ((r0 & 0x7FFFFFFFu) + 0x00800000u) |
                   ((r1 & 0x7FFFFFFFu) + 0x00800000u);
    return (int32_t)chk < 0;
}

// ============================================================================
// Inline zero-swap / minimal-swap NEON helpers for simd_c.py hot routes
// ============================================================================

// Zero-swap interleaved ST2 {Vt0.2S, Vt1.2S}, [mem + ea]
static __inline__ __attribute__((always_inline)) void turbo_v_st2_2s(
    uint8_t *mem, uint32_t ea, const V128 *vt0, const V128 *vt1) {
    RECOMP_GUARD_GUEST_VA(ea);
    const acnh_u32u *s0 = (const acnh_u32u *)vt0->b;
    const acnh_u32u *s1 = (const acnh_u32u *)vt1->b;
    uint8_t *dst = mem + ea;
    *(acnh_u32u *)(dst +  0) = s0[0];
    *(acnh_u32u *)(dst +  4) = s1[0];
    *(acnh_u32u *)(dst +  8) = s0[1];
    *(acnh_u32u *)(dst + 12) = s1[1];
}

// Zero-swap de-interleaved LD2 {Vt0.2S, Vt1.2S}, [mem + ea] (zeroes hi64 of both V128s)
static __inline__ __attribute__((always_inline)) void turbo_v_ld2_2s(
    const uint8_t *mem, uint32_t ea, V128 *vt0, V128 *vt1) {
    RECOMP_GUARD_GUEST_VA(ea);
    const uint8_t *src = mem + ea;
    uint32_t a0 = *(const acnh_u32u *)(src +  0);
    uint32_t b0 = *(const acnh_u32u *)(src +  4);
    uint32_t a1 = *(const acnh_u32u *)(src +  8);
    uint32_t b1 = *(const acnh_u32u *)(src + 12);
    acnh_u32u *d0 = (acnh_u32u *)vt0->b;
    acnh_u32u *d1 = (acnh_u32u *)vt1->b;
    d0[0] = a0; d0[1] = a1; d0[2] = 0u; d0[3] = 0u;
    d1[0] = b0; d1[1] = b1; d1[2] = 0u; d1[3] = 0u;
}

// DUP Vd.4S/.2S, Wn: 1 bswap + 2 or 4 stores, zeroes hi64 when q == 0
static __inline__ __attribute__((always_inline)) void turbo_v_copy_dup_gen_s(
    V128 *vd, uint32_t w_val, int q) {
    uint32_t le = ACNH_HOST_BE ? __builtin_bswap32(w_val) : w_val;
    acnh_u32u *dst = (acnh_u32u *)vd->b;
    dst[0] = le;
    dst[1] = le;
    if (q) {
        dst[2] = le;
        dst[3] = le;
    } else {
        dst[2] = 0u;
        dst[3] = 0u;
    }
}

// INS Vd.S[idx], Wn: 1 bswap + 1 store (leaves other lanes untouched)
static __inline__ __attribute__((always_inline)) void turbo_v_copy_ins_gen_s(
    V128 *vd, uint32_t w_val, int idx) {
    le_st32(vd->b + ((uint32_t)idx << 2), w_val);
}

// Zero-swap LD1R {Vd.2S/.4S}, [mem + ea]: 1 raw 32-bit load broadcast to 2 or 4 lanes
static __inline__ __attribute__((always_inline)) void turbo_v_ld1r_s(
    const uint8_t *mem, uint32_t ea, V128 *vd, int q) {
    RECOMP_GUARD_GUEST_VA(ea);
    uint32_t w = *(const acnh_u32u *)(mem + ea);
    acnh_u32u *dst = (acnh_u32u *)vd->b;
    dst[0] = w;
    dst[1] = w;
    if (q) {
        dst[2] = w;
        dst[3] = w;
    } else {
        dst[2] = 0u;
        dst[3] = 0u;
    }
}

// Zero-swap bitwise NOT (Vd.8B/.16B = ~Vn, zeroes hi64 when q == 0)
static __inline__ __attribute__((always_inline)) void turbo_v_un_not(
    V128 *vd, const V128 *vn, int q) {
    const acnh_u32u *src = (const acnh_u32u *)vn->b;
    acnh_u32u *dst = (acnh_u32u *)vd->b;
    uint32_t w0 = ~src[0];
    uint32_t w1 = ~src[1];
    if (q) {
        uint32_t w2 = ~src[2];
        uint32_t w3 = ~src[3];
        dst[0] = w0;
        dst[1] = w1;
        dst[2] = w2;
        dst[3] = w3;
    } else {
        dst[0] = w0;
        dst[1] = w1;
        dst[2] = 0u;
        dst[3] = 0u;
    }
}

// Zero-swap REV64 Vd.2S/.4S, Vn (swaps 32-bit lane pairs within 64-bit halves, zeroes hi64 when q == 0)
static __inline__ __attribute__((always_inline)) void turbo_v_un_rev64_32(
    V128 *vd, const V128 *vn, int q) {
    const acnh_u32u *src = (const acnh_u32u *)vn->b;
    acnh_u32u *dst = (acnh_u32u *)vd->b;
    uint32_t w0 = src[0];
    uint32_t w1 = src[1];
    if (q) {
        uint32_t w2 = src[2];
        uint32_t w3 = src[3];
        dst[0] = w1;
        dst[1] = w0;
        dst[2] = w3;
        dst[3] = w2;
    } else {
        dst[0] = w1;
        dst[1] = w0;
        dst[2] = 0u;
        dst[3] = 0u;
    }
}
