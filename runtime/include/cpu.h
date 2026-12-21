// Guest AArch64 CPU state and PPC32-BE / GCC 15.2 portable helpers for switch-wiiu-recomp.
// Zero __uint128_t, zero Clang-only builtins, 100% Big-Endian safe V128 canonical-LE representation.
#pragma once
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "guest_mem.h"

// Canonical Little-Endian 128-bit vector register: b[0] is bits 7..0, b[15] is bits 127..120.
// This eliminates all cross-width union aliasing bugs on Big-Endian PowerPC while making LD128/ST128 zero-swap.
typedef struct __attribute__((aligned(16))) V128 {
    uint8_t b[16];
} V128;

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
typedef struct { uint32_t hi, lo; } CpuReg32;
#else
typedef struct { uint32_t lo, hi; } CpuReg32;
#endif

typedef struct __attribute__((aligned(16))) Cpu {
    __extension__ union {
        uint64_t x[32];      // x0-x30 (x[31] unused; sp is separate)
        CpuReg32 x32[32];    // 32-bit half-word views (zero-UB union access)
    };
    __extension__ union {
        uint64_t sp;         // 256
        CpuReg32 sp32;       // 256: 32-bit half-word view of sp
    };
    uint64_t pc;             // 264: target for indirect dispatch
    uint64_t nzcv;           // 272: flags in bits 31..28
    uint64_t tpidr;          // 280
    uint64_t tpidrro;        // 288
    uint64_t excl_addr;      // 296
    uint64_t excl_val;       // 304
    uint8_t *mem;            // 312: cached g_guest_base (single-cycle indexed lwbrx/lhbrx/lbzx on PPC750!)
    void    *thread;         // 316 (PPC32) / 320 (64-bit)
    uint64_t fpcr;
    uint64_t fpsr;
    V128     v[32];          // 512 bytes
    uint64_t excl_val_hi;    // 848 (PPC32) / 864 (64-bit): per-CPU LDXP/STXP upper word (appended to preserve hot_0 ABI)
} Cpu;

#if !defined(__cplusplus)
_Static_assert(sizeof(CpuReg32)         == 8u,   "CpuReg32 size mismatch");
_Static_assert(offsetof(Cpu, x)         == 0u,   "Cpu.x offset changed");
_Static_assert(offsetof(Cpu, x32)       == 0u,   "Cpu.x32 offset changed");
_Static_assert(offsetof(Cpu, sp)        == 256u, "Cpu.sp offset changed");
_Static_assert(offsetof(Cpu, sp32)      == 256u, "Cpu.sp32 offset changed");
_Static_assert(offsetof(Cpu, pc)        == 264u, "Cpu.pc offset changed");
_Static_assert(offsetof(Cpu, nzcv)      == 272u, "Cpu.nzcv offset changed");
_Static_assert(offsetof(Cpu, tpidr)     == 280u, "Cpu.tpidr offset changed");
_Static_assert(offsetof(Cpu, tpidrro)   == 288u, "Cpu.tpidrro offset changed");
_Static_assert(offsetof(Cpu, excl_addr) == 296u, "Cpu.excl_addr offset changed");
_Static_assert(offsetof(Cpu, excl_val)  == 304u, "Cpu.excl_val offset changed");
_Static_assert(offsetof(Cpu, mem)       == 312u, "Cpu.mem offset changed");
#if defined(UINTPTR_MAX) && (UINTPTR_MAX == 0xFFFFFFFFu)
_Static_assert(offsetof(Cpu, thread)      == 316u, "Cpu.thread PPC32 offset changed");
_Static_assert(offsetof(Cpu, fpcr)        == 320u, "Cpu.fpcr PPC32 offset changed");
_Static_assert(offsetof(Cpu, fpsr)        == 328u, "Cpu.fpsr PPC32 offset changed");
_Static_assert(offsetof(Cpu, v)           == 336u, "Cpu.v PPC32 offset changed");
_Static_assert(offsetof(Cpu, excl_val_hi) == 848u, "Cpu.excl_val_hi PPC32 offset mismatch");
_Static_assert(sizeof(Cpu)                == 864u, "sizeof(Cpu) PPC32 mismatch");
#elif defined(UINTPTR_MAX) && (UINTPTR_MAX == 0xFFFFFFFFFFFFFFFFull)
_Static_assert(offsetof(Cpu, thread)      == 320u, "Cpu.thread 64-bit offset changed");
_Static_assert(offsetof(Cpu, fpcr)        == 328u, "Cpu.fpcr 64-bit offset changed");
_Static_assert(offsetof(Cpu, fpsr)        == 336u, "Cpu.fpsr 64-bit offset changed");
_Static_assert(offsetof(Cpu, v)           == 352u, "Cpu.v 64-bit offset changed");
_Static_assert(offsetof(Cpu, excl_val_hi) == 864u, "Cpu.excl_val_hi 64-bit offset mismatch");
_Static_assert(sizeof(Cpu)                == 880u, "sizeof(Cpu) 64-bit mismatch");
#endif
#endif

typedef void (*GuestFn)(Cpu *);

// ---- setjmp across recompiled code
void *rt_setjmp_slot(Cpu *c, uint64_t guest_jmp_buf);
void  rt_setjmp_save(Cpu *c, uint64_t guest_jmp_buf);

// ---- runtime services
void     rt_dispatch(Cpu *c);
int      rt_hook(Cpu *c, uint64_t site);
void     rt_svc(Cpu *c, uint32_t imm, uint64_t pc);
void     rt_brk(Cpu *c, uint32_t imm, uint64_t pc) __attribute__((noreturn));
void     rt_udf(Cpu *c, uint64_t pc) __attribute__((noreturn));
uint64_t rt_ticks(void);

// No-op profiler hook in release builds (keeps PPC code compact)
#if defined(RECOMP_ENABLE_FNPROF) || defined(TOTK_ENABLE_FNPROF) || defined(ACNH_ENABLE_FNPROF)
extern volatile int g_fnprof;
void fnprof_hit(uint64_t addr, Cpu *c);
#define FN_ENTER(a) do { if (__builtin_expect(g_fnprof, 0)) fnprof_hit((a), c); } while (0)
#else
#define FN_ENTER(a) ((void)0)
#endif

// ---- fast indexed Little-Endian guest memory loads/stores using c->mem
#define LD8(a)     (*(const acnh_u8a *)(c->mem + (uint32_t)(a)))
#define LD16(a)    le_ld16_off(c->mem, (uint32_t)(a))
#define LD32(a)    le_ld32_off(c->mem, (uint32_t)(a))
#define LD64(a)    le_ld64_off(c->mem, (uint32_t)(a))
#define ST8(a, v)  (*(acnh_u8a *)(c->mem + (uint32_t)(a)) = (uint8_t)(v))
#define ST16(a, v) le_st16_off(c->mem, (uint32_t)(a), (uint16_t)(v))
#define ST32(a, v) le_st32_off(c->mem, (uint32_t)(a), (uint32_t)(v))
#define ST64(a, v) le_st64_off(c->mem, (uint32_t)(a), (uint64_t)(v))

static inline V128 ld128_c(const Cpu *c, uint64_t a) {
    V128 r;
    memcpy(r.b, c->mem + (uint32_t)a, 16);
    return r;
}
static inline void st128_c(const Cpu *c, uint64_t a, V128 v) {
    memcpy(c->mem + (uint32_t)a, v.b, 16);
}
#define LD128(a)    ld128_c(c, (a))
#define ST128(a, v) st128_c(c, (a), (v))

// ---- out-of-line exclusive monitor / acquire-release atomics (runtime/core/cpu_atomics.c)
// Out-of-line keeps PPC32 code compact and handles 64-bit LE CAS cleanly on 32-bit Espresso.
uint64_t ldx8(Cpu *c, uint64_t a);
uint64_t ldx16(Cpu *c, uint64_t a);
uint64_t ldx32(Cpu *c, uint64_t a);
uint64_t ldx64(Cpu *c, uint64_t a);
uint32_t stx8(Cpu *c, uint64_t a, uint64_t v);
uint32_t stx16(Cpu *c, uint64_t a, uint64_t v);
uint32_t stx32(Cpu *c, uint64_t a, uint64_t v);
uint32_t stx64(Cpu *c, uint64_t a, uint64_t v);
uint64_t lda8(Cpu *c, uint64_t a);
uint64_t lda16(Cpu *c, uint64_t a);
uint64_t lda32(Cpu *c, uint64_t a);
uint64_t lda64(Cpu *c, uint64_t a);
void     stl8(Cpu *c, uint64_t a, uint64_t v);
void     stl16(Cpu *c, uint64_t a, uint64_t v);
void     stl32(Cpu *c, uint64_t a, uint64_t v);
void     stl64(Cpu *c, uint64_t a, uint64_t v);

// ---- flags (packed NZCV in bits 31..28)
#define FLAG_N(c) (((uint32_t)(c)->nzcv >> 31) & 1u)
#define FLAG_Z(c) (((uint32_t)(c)->nzcv >> 30) & 1u)
#define FLAG_C(c) (((uint32_t)(c)->nzcv >> 29) & 1u)
#define FLAG_V(c) (((uint32_t)(c)->nzcv >> 28) & 1u)
#define COND_EQ(c) (FLAG_Z(c))
#define COND_NE(c) (!FLAG_Z(c))
#define COND_CS(c) (FLAG_C(c))
#define COND_CC(c) (!FLAG_C(c))
#define COND_MI(c) (FLAG_N(c))
#define COND_PL(c) (!FLAG_N(c))
#define COND_VS(c) (FLAG_V(c))
#define COND_VC(c) (!FLAG_V(c))
#define COND_HI(c) (FLAG_C(c) && !FLAG_Z(c))
#define COND_LS(c) (!(FLAG_C(c) && !FLAG_Z(c)))
#define COND_GE(c) (FLAG_N(c) == FLAG_V(c))
#define COND_LT(c) (FLAG_N(c) != FLAG_V(c))
#define COND_GT(c) (!FLAG_Z(c) && FLAG_N(c) == FLAG_V(c))
#define COND_LE(c) (!(!FLAG_Z(c) && FLAG_N(c) == FLAG_V(c)))

#define MKFLAGS(n, z, cy, v) \
    (((uint32_t)(n) << 31) | ((uint32_t)(z) << 30) | ((uint32_t)(cy) << 29) | ((uint32_t)(v) << 28))

// Out-of-line 64-bit flag/multiply/divide helpers save massive PPC32 code bloat across 8.9M ARM64 insns!
uint64_t adds64(Cpu *c, uint64_t a, uint64_t b);
uint64_t subs64(Cpu *c, uint64_t a, uint64_t b);
uint32_t adds32(Cpu *c, uint32_t a, uint32_t b);
uint32_t subs32(Cpu *c, uint32_t a, uint32_t b);
uint64_t logic64(Cpu *c, uint64_t r);
uint32_t logic32(Cpu *c, uint32_t r);
uint64_t adc64(Cpu *c, uint64_t a, uint64_t b);
uint64_t sbc64(Cpu *c, uint64_t a, uint64_t b);
uint64_t adcs64(Cpu *c, uint64_t a, uint64_t b);
uint64_t sbcs64(Cpu *c, uint64_t a, uint64_t b);
uint32_t adc32(Cpu *c, uint32_t a, uint32_t b);
uint32_t sbc32(Cpu *c, uint32_t a, uint32_t b);
uint32_t adcs32(Cpu *c, uint32_t a, uint32_t b);
uint32_t sbcs32(Cpu *c, uint32_t a, uint32_t b);

// 64x64->128 high-half multiply (portable, no __int128)
uint64_t umulh64(uint64_t a, uint64_t b);
uint64_t smulh64(uint64_t a, uint64_t b);

// ---- bit ops
#define ROR64(v, r) ((uint64_t)(v) >> ((r) & 63) | (uint64_t)(v) << ((64 - ((r) & 63)) & 63))
#define ROR32(v, r) ((uint32_t)(v) >> ((r) & 31) | (uint32_t)(v) << ((32 - ((r) & 31)) & 31))
static inline uint64_t clz64(uint64_t v) { return v ? (uint64_t)__builtin_clzll(v) : 64ull; }
static inline uint32_t clz32(uint32_t v) { return v ? (uint32_t)__builtin_clz(v) : 32u; }
static inline uint64_t cls64(uint64_t v) { return clz64(v ^ (uint64_t)((int64_t)v >> 1)) - 1; }
static inline uint32_t cls32(uint32_t v) { return clz32(v ^ (uint32_t)((int32_t)v >> 1)) - 1; }
uint64_t rbit64(uint64_t v);
uint32_t rbit32(uint32_t v);
static inline uint32_t rev16_32(uint32_t v) { return ((v & 0x00ff00ffu) << 8) | ((v >> 8) & 0x00ff00ffu); }
static inline uint64_t rev16_64(uint64_t v) {
    return ((v & 0x00ff00ff00ff00ffull) << 8) | ((v >> 8) & 0x00ff00ff00ff00ffull);
}
static inline uint64_t rev32_64(uint64_t v) {
    return ((uint64_t)__builtin_bswap32((uint32_t)v)) | ((uint64_t)__builtin_bswap32((uint32_t)(v >> 32)) << 32);
}
uint64_t udiv64(uint64_t a, uint64_t b);
uint32_t udiv32(uint32_t a, uint32_t b);
uint64_t sdiv64(uint64_t a, uint64_t b);
uint32_t sdiv32(uint32_t a, uint32_t b);

// Tail-call hint: GCC on PPC32 emits sibling tail `b fn` automatically at -Os/-O2 for `void(Cpu*)`
#define TAIL_CALL(fn_call) return (fn_call)

// Vector register zero-extending scalar writers (canonical LE bytes)
ACNH_ALWAYS_INLINE void v_set8(V128 *v, uint8_t x)   { memset(v->b, 0, 16); v->b[0] = x; }
ACNH_ALWAYS_INLINE void v_set16(V128 *v, uint16_t x) { memset(v->b, 0, 16); le_st16(v->b, x); }
ACNH_ALWAYS_INLINE void v_set32(V128 *v, uint32_t x) { memset(v->b, 0, 16); le_st32(v->b, x); }
ACNH_ALWAYS_INLINE void v_set64(V128 *v, uint64_t x) { le_st64(v->b, x); memset(v->b + 8, 0, 8); }
ACNH_ALWAYS_INLINE void v_set128(V128 *v, uint64_t lo, uint64_t hi) { le_st64(v->b, lo); le_st64(v->b + 8, hi); }
ACNH_ALWAYS_INLINE uint8_t  v_get8(const V128 *v, int i)  { return v->b[i]; }
ACNH_ALWAYS_INLINE uint16_t v_get16(const V128 *v, int i) { return le_ld16(v->b + (i << 1)); }
ACNH_ALWAYS_INLINE uint32_t v_get32(const V128 *v, int i) { return le_ld32(v->b + (i << 2)); }
ACNH_ALWAYS_INLINE uint64_t v_get64(const V128 *v, int i) { return le_ld64(v->b + (i << 3)); }
ACNH_ALWAYS_INLINE float    v_getf32(const V128 *v, int i){ return le_ldf32(v->b + (i << 2)); }
ACNH_ALWAYS_INLINE double   v_getf64(const V128 *v, int i){ return le_ldf64(v->b + (i << 3)); }
ACNH_ALWAYS_INLINE void v_put8(V128 *v, int i, uint8_t x)   { v->b[i] = x; }
ACNH_ALWAYS_INLINE void v_put16(V128 *v, int i, uint16_t x) { le_st16(v->b + (i << 1), x); }
ACNH_ALWAYS_INLINE void v_put32(V128 *v, int i, uint32_t x) { le_st32(v->b + (i << 2), x); }
ACNH_ALWAYS_INLINE void v_put64(V128 *v, int i, uint64_t x) { le_st64(v->b + (i << 3), x); }
ACNH_ALWAYS_INLINE void v_putf32(V128 *v, int i, float f)   { le_stf32(v->b + (i << 2), f); }
ACNH_ALWAYS_INLINE void v_putf64(V128 *v, int i, double d)  { le_stf64(v->b + (i << 3), d); }
