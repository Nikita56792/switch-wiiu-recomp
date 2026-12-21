// Endian-safe guest memory accessors and 32-bit compact VA translation.
// Works identically on Big-Endian PowerPC 32-bit (Wii U Espresso) and Little-Endian 64-bit hosts (macOS/Linux tests).
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Base pointer such that host_ptr = g_guest_base + (uint32_t)guest_addr.
// Initialized at startup to (arena_ptr - GUEST_LO).
extern uint8_t *g_guest_base;
extern uint8_t *g_guest_arena;
extern size_t   g_guest_arena_size;

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
#define ACNH_HOST_BE 1
#else
#define ACNH_HOST_BE 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define ACNH_ALWAYS_INLINE static __inline__ __attribute__((always_inline))
#else
#define ACNH_ALWAYS_INLINE static inline
#endif

// Dedicated non-character, non-integer TBAA tag for indexed guest-memory inline asm.
// Disjoint from Cpu (x/x32/sp/sp32/mem/v) under GCC strict aliasing, while still aliasing
// itself, all may_alias guest types (acnh_u8a/acnh_u16u/acnh_u32u/acnh_u64u), and memcpy/memset.
#ifdef __cplusplus
typedef struct { bool _g; } acnh_gmem_t;
#else
typedef struct { _Bool _g; } acnh_gmem_t;
#endif

// Optional guest VA bounds guard for bisection/debugging (zero overhead when undefined).
#if defined(RECOMP_CHECK_GUEST_VA) || defined(TOTK_CHECK_GUEST_VA)
#ifndef RECOMP_CHECK_VA_LO
#ifdef HLE_BASE
#define RECOMP_CHECK_VA_LO ((uint32_t)(HLE_BASE))
#else
#define RECOMP_CHECK_VA_LO 0x00400000u
#endif
#endif
#ifndef RECOMP_CHECK_VA_HI
#ifdef GUEST_HI
#define RECOMP_CHECK_VA_HI ((uint32_t)(GUEST_HI))
#else
#define RECOMP_CHECK_VA_HI 0x38000000u
#endif
#endif
void rt_mem_trap(uint32_t ea);
static __inline__ __attribute__((always_inline)) void recomp_check_guest_va(uint32_t ea) {
    if (__builtin_expect((uint32_t)(ea - RECOMP_CHECK_VA_LO) >= (uint32_t)(RECOMP_CHECK_VA_HI - RECOMP_CHECK_VA_LO), 0)) {
        rt_mem_trap(ea);
    }
}
#define RECOMP_GUARD_GUEST_VA(ea) recomp_check_guest_va((uint32_t)(ea))
#else
#define RECOMP_GUARD_GUEST_VA(ea) ((void)0)
#endif

ACNH_ALWAYS_INLINE void *g_ptr(uint64_t ga) {
    return (void *)(g_guest_base + (uint32_t)ga);
}

ACNH_ALWAYS_INLINE const void *g_cptr(uint64_t ga) {
    return (const void *)(g_guest_base + (uint32_t)ga);
}

ACNH_ALWAYS_INLINE uint64_t g_to_guest(const void *hp) {
    return (uint64_t)(uintptr_t)((const uint8_t *)hp - g_guest_base);
}

typedef uint16_t __attribute__((aligned(1), may_alias)) acnh_u16u;
typedef uint32_t __attribute__((aligned(1), may_alias)) acnh_u32u;
typedef uint64_t __attribute__((aligned(1), may_alias)) acnh_u64u;
typedef uint8_t  __attribute__((may_alias)) acnh_u8a;

// Raw pointer little-endian load/store helpers (for runtime/HLE/loader/NVN structs).
ACNH_ALWAYS_INLINE uint8_t  le_ld8(const void *p)  { return *(const acnh_u8a *)p; }
ACNH_ALWAYS_INLINE uint16_t le_ld16(const void *p) {
    uint16_t v = *(const acnh_u16u *)p;
    return ACNH_HOST_BE ? __builtin_bswap16(v) : v;
}
ACNH_ALWAYS_INLINE uint32_t le_ld32(const void *p) {
    uint32_t v = *(const acnh_u32u *)p;
    return ACNH_HOST_BE ? __builtin_bswap32(v) : v;
}
ACNH_ALWAYS_INLINE uint64_t le_ld64(const void *p) {
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    const uint8_t *src = (const uint8_t *)p;
    uint32_t lo, hi;
    uint32_t off4 = 4u;
    __asm__ (
        "lwbrx %0, 0, %2\n\t"
        "lwbrx %1, %2, %3"
        : "=&r"(lo), "=r"(hi)
        : "b"(src), "r"(off4), "m"(*(const acnh_u64u *)src)
    );
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#else
    uint64_t v = *(const acnh_u64u *)p;
    return ACNH_HOST_BE ? __builtin_bswap64(v) : v;
#endif
}
ACNH_ALWAYS_INLINE float le_ldf32(const void *p) {
    uint32_t u = le_ld32(p);
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}
ACNH_ALWAYS_INLINE double le_ldf64(const void *p) {
    uint64_t u = le_ld64(p);
    double d;
    memcpy(&d, &u, sizeof d);
    return d;
}

ACNH_ALWAYS_INLINE void le_st8(void *p, uint8_t v)   { *(acnh_u8a *)p = v; }
ACNH_ALWAYS_INLINE void le_st16(void *p, uint16_t v) { *(acnh_u16u *)p = ACNH_HOST_BE ? __builtin_bswap16(v) : v; }
ACNH_ALWAYS_INLINE void le_st32(void *p, uint32_t v) { *(acnh_u32u *)p = ACNH_HOST_BE ? __builtin_bswap32(v) : v; }
ACNH_ALWAYS_INLINE void le_st64(void *p, uint64_t v) {
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    uint8_t *dst = (uint8_t *)p;
    uint32_t lo = (uint32_t)v;
    uint32_t hi = (uint32_t)(v >> 32);
    uint32_t off4 = 4u;
    __asm__ (
        "stwbrx %2, 0, %1\n\t"
        "stwbrx %3, %1, %4"
        : "=m"(*(acnh_u64u *)dst)
        : "b"(dst), "r"(lo), "r"(hi), "r"(off4)
    );
#else
    *(acnh_u64u *)p = ACNH_HOST_BE ? __builtin_bswap64(v) : v;
#endif
}
ACNH_ALWAYS_INLINE void le_stf32(void *p, float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    le_st32(p, u);
}
ACNH_ALWAYS_INLINE void le_stf64(void *p, double d) {
    uint64_t u;
    memcpy(&u, &d, sizeof u);
    le_st64(p, u);
}

// ============================================================================
// Indexed base+offset Little-Endian guest memory helpers (TBAA-disjoint from Cpu)
// ============================================================================
// - Mandatory `always_inline` prevents `-Os` outlining into `bl` calls.
// - `__builtin_constant_p(ea)` fast path folds constant VAs (GOT/globals).
// - `acnh_gmem_t` keeps Cpu loads/stores TBAA-disjoint while aliasing may_alias guest types + memcpy.
// - `"b"` on `mem` always (forbids r0 as rA); `"b"` on BOTH `mem` and `ea` for all 64-bit helpers
//   so `addi %[ea4], %[ea], 4` NEVER emits `addi rX, r0, 4`.

static __inline__ __attribute__((always_inline)) uint16_t le_ld16_off(const uint8_t *mem, uint32_t ea) {
    RECOMP_GUARD_GUEST_VA(ea);
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    if (__builtin_constant_p(ea)) {
        return le_ld16(mem + ea);
    }
    uint32_t val;
    __asm__ (
        "lhbrx %[val], %[mem], %[ea]"
        : [val]"=r"(val)
        : [mem]"b"(mem), [ea]"r"(ea), "m"(*(const acnh_gmem_t (*)[])mem)
    );
    return (uint16_t)val;
#else
    return le_ld16(mem + ea);
#endif
}

static __inline__ __attribute__((always_inline)) void le_st16_off(uint8_t *mem, uint32_t ea, uint16_t v) {
    RECOMP_GUARD_GUEST_VA(ea);
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    if (__builtin_constant_p(ea)) {
        le_st16(mem + ea, v);
        return;
    }
    __asm__ (
        "sthbrx %[val], %[mem], %[ea]"
        : "+m"(*(acnh_gmem_t (*)[])mem)
        : [mem]"b"(mem), [ea]"r"(ea), [val]"r"(v)
    );
#else
    le_st16(mem + ea, v);
#endif
}

static __inline__ __attribute__((always_inline)) uint32_t le_ld32_off(const uint8_t *mem, uint32_t ea) {
    RECOMP_GUARD_GUEST_VA(ea);
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    if (__builtin_constant_p(ea)) {
        return le_ld32(mem + ea);
    }
    uint32_t val;
    __asm__ (
        "lwbrx %[val], %[mem], %[ea]"
        : [val]"=r"(val)
        : [mem]"b"(mem), [ea]"r"(ea), "m"(*(const acnh_gmem_t (*)[])mem)
    );
    return val;
#else
    return le_ld32(mem + ea);
#endif
}

static __inline__ __attribute__((always_inline)) void le_st32_off(uint8_t *mem, uint32_t ea, uint32_t v) {
    RECOMP_GUARD_GUEST_VA(ea);
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    if (__builtin_constant_p(ea)) {
        le_st32(mem + ea, v);
        return;
    }
    __asm__ (
        "stwbrx %[val], %[mem], %[ea]"
        : "+m"(*(acnh_gmem_t (*)[])mem)
        : [mem]"b"(mem), [ea]"r"(ea), [val]"r"(v)
    );
#else
    le_st32(mem + ea, v);
#endif
}

static __inline__ __attribute__((always_inline)) float le_ldf32_off(const uint8_t *mem, uint32_t ea) {
    uint32_t u = le_ld32_off(mem, ea);
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static __inline__ __attribute__((always_inline)) void le_stf32_off(uint8_t *mem, uint32_t ea, float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    le_st32_off(mem, ea, u);
}

static __inline__ __attribute__((always_inline)) uint64_t le_ld64_off(const uint8_t *mem, uint32_t ea) {
    RECOMP_GUARD_GUEST_VA(ea);
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    if (__builtin_constant_p(ea)) {
        return le_ld64(mem + ea);
    }
    uint32_t lo, hi, ea4;
    __asm__ (
        "lwbrx %[lo], %[mem], %[ea]\n\t"
        "addi  %[ea4], %[ea], 4\n\t"
        "lwbrx %[hi], %[mem], %[ea4]"
        : [lo]"=&r"(lo), [hi]"=r"(hi), [ea4]"=&r"(ea4)
        : [mem]"b"(mem), [ea]"b"(ea), "m"(*(const acnh_gmem_t (*)[])mem)
    );
    return ((uint64_t)hi << 32) | (uint64_t)lo;
#else
    return le_ld64(mem + ea);
#endif
}

static __inline__ __attribute__((always_inline)) void le_st64_off(uint8_t *mem, uint32_t ea, uint64_t v) {
    RECOMP_GUARD_GUEST_VA(ea);
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    if (__builtin_constant_p(ea)) {
        le_st64(mem + ea, v);
        return;
    }
    uint32_t lo = (uint32_t)v;
    uint32_t hi = (uint32_t)(v >> 32);
    uint32_t ea4;
    __asm__ (
        "stwbrx %[lo], %[mem], %[ea]\n\t"
        "addi   %[ea4], %[ea], 4\n\t"
        "stwbrx %[hi], %[mem], %[ea4]"
        : [ea4]"=&r"(ea4), "+m"(*(acnh_gmem_t (*)[])mem)
        : [mem]"b"(mem), [ea]"b"(ea), [lo]"r"(lo), [hi]"r"(hi)
    );
#else
    le_st64(mem + ea, v);
#endif
}

static __inline__ __attribute__((always_inline)) void le_st64_lo32_off(uint8_t *mem, uint32_t ea, uint32_t lo) {
    RECOMP_GUARD_GUEST_VA(ea);
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    if (__builtin_constant_p(ea)) {
        le_st32(mem + ea, lo);
        *(acnh_u32u *)(mem + ea + 4u) = 0u;
        return;
    }
    uint32_t ea4;
    uint32_t z = 0u;
    __asm__ (
        "stwbrx %[lo], %[mem], %[ea]\n\t"
        "addi   %[ea4], %[ea], 4\n\t"
        "stwx   %[z], %[mem], %[ea4]"
        : [ea4]"=&r"(ea4), "+m"(*(acnh_gmem_t (*)[])mem)
        : [mem]"b"(mem), [ea]"b"(ea), [lo]"r"(lo), [z]"r"(z)
    );
#else
    le_st64(mem + ea, (uint64_t)lo);
#endif
}

static __inline__ __attribute__((always_inline)) void le_st64_zero_off(uint8_t *mem, uint32_t ea) {
    RECOMP_GUARD_GUEST_VA(ea);
#if defined(__PPC__) && !defined(__PPC64__) && ACNH_HOST_BE
    if (__builtin_constant_p(ea)) {
        *(acnh_u32u *)(mem + ea)      = 0u;
        *(acnh_u32u *)(mem + ea + 4u) = 0u;
        return;
    }
    uint32_t ea4;
    uint32_t z = 0u;
    __asm__ (
        "stwx %[z], %[mem], %[ea]\n\t"
        "addi %[ea4], %[ea], 4\n\t"
        "stwx %[z], %[mem], %[ea4]"
        : [ea4]"=&r"(ea4), "+m"(*(acnh_gmem_t (*)[])mem)
        : [mem]"b"(mem), [ea]"b"(ea), [z]"r"(z)
    );
#else
    le_st64(mem + ea, 0ull);
#endif
}

// Guest-address load/store helpers (for runtime C code).
ACNH_ALWAYS_INLINE uint8_t  g_ld8(uint64_t ga)  { return le_ld8(g_cptr(ga)); }
ACNH_ALWAYS_INLINE uint16_t g_ld16(uint64_t ga) { return le_ld16(g_cptr(ga)); }
ACNH_ALWAYS_INLINE uint32_t g_ld32(uint64_t ga) { return le_ld32(g_cptr(ga)); }
ACNH_ALWAYS_INLINE uint64_t g_ld64(uint64_t ga) { return le_ld64(g_cptr(ga)); }
ACNH_ALWAYS_INLINE float    g_ldf32(uint64_t ga){ return le_ldf32(g_cptr(ga)); }

ACNH_ALWAYS_INLINE void g_st8(uint64_t ga, uint8_t v)   { le_st8(g_ptr(ga), v); }
ACNH_ALWAYS_INLINE void g_st16(uint64_t ga, uint16_t v) { le_st16(g_ptr(ga), v); }
ACNH_ALWAYS_INLINE void g_st32(uint64_t ga, uint32_t v) { le_st32(g_ptr(ga), v); }
ACNH_ALWAYS_INLINE void g_st64(uint64_t ga, uint64_t v) { le_st64(g_ptr(ga), v); }
ACNH_ALWAYS_INLINE void g_stf32(uint64_t ga, float v)   { le_stf32(g_ptr(ga), v); }

ACNH_ALWAYS_INLINE void g_read(void *dst, uint64_t ga, size_t n) { memcpy(dst, g_cptr(ga), n); }
ACNH_ALWAYS_INLINE void g_write(uint64_t ga, const void *src, size_t n) { memcpy(g_ptr(ga), src, n); }
ACNH_ALWAYS_INLINE void g_zero(uint64_t ga, size_t n) { memset(g_ptr(ga), 0, n); }
