// Shared runtime helper RPL (`acnh_rt.rpl`) entrypoint & fast-path stub bridge.
// Compiled ONLY into `acnh_rt.rpl` (alongside `simd_ops.c` and `cpu_atomics.c`) — NEVER linked into `acnh.rpx`.
//
// `acnh.rpx` acquires `acnh_rt.rpl` at boot and calls `acnh_rt_set_hooks(&hooks)`, populating
// the callback table below. Split game RPLs (`acnh_main_*.rpl`, `acnh_sdk_*.rpl`) import ONLY
// from `acnh_rt.rpl`, completely eliminating circular RPX <-> RPL imports on Cafe OS.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "kernel.h"
#include "rpl_hooks.h"

static AcnhRtHooks g_hooks;
uint32_t g_simd_arena_size = (uint32_t)GUEST_SIZE;
void (*g_simd_oob_log)(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr) = NULL;

#ifdef __WIIU__
// Exact 64-bit fixed-point multiplier: floor(2^64 * 1024 / 3315) = 0x4f14004f14004f14.
// Converts 62,156,250 Hz Cafe OS ticks to 19.2 MHz Switch ticks with <= 1 tick error over >10 years.
#define TB_TO_SW192_MULH 0x4f14004f14004f14ull

static inline uint64_t ppc_read_tb(void) {
    uint32_t hi, lo, hi2;
    do {
        __asm__ volatile("mftbu %0" : "=r"(hi));
        __asm__ volatile("mftb  %0" : "=r"(lo));
        __asm__ volatile("mftbu %0" : "=r"(hi2));
    } while (__builtin_expect(hi != hi2, 0));
    return ((uint64_t)hi << 32) | (uint64_t)lo;
}

static inline uint64_t tb_mulh64(uint64_t a, uint64_t b) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static inline uint64_t ppc_tb_to_switch_ticks(uint64_t tb) {
    return tb_mulh64(tb, TB_TO_SW192_MULH);
}
#endif

// Minimal Cafe OS RPL entrypoint (called by OSDynLoad on load/unload)
int __rpl_start(int reason, void *handle) {
    (void)reason;
    (void)handle;
    return 0;
}

void acnh_rt_set_hooks(const AcnhRtHooks *h) {
    if (!h) {
        memset(&g_hooks, 0, sizeof(g_hooks));
        return;
    }
    g_hooks = *h;
    if (h->guest_arena_size >= (128u << 20)) {
        g_simd_arena_size = h->guest_arena_size;
    }
    g_simd_oob_log = h->rt_oob_log;
}

// ============================================================================
// Core runtime forwarding stubs (inline 2-way dcache & zero-hop TB fast-paths!)
// ============================================================================

// Direct miss-path forwarder used by simd_ops.o inside acnh_rt.rpl (1 dcache probe total!)
ACNH_HOT void rt_dispatch_miss(Cpu *c) {
    if (__builtin_expect(g_hooks.rt_dispatch_miss != NULL, 1)) {
        TAIL_CALL(g_hooks.rt_dispatch_miss(c));
    }
    if (g_hooks.rt_dispatch) TAIL_CALL(g_hooks.rt_dispatch(c));
}

ACNH_HOT void rt_dispatch(Cpu *c) {
    uint64_t pc = c->pc;
    uint32_t a32 = (uint32_t)pc;
    if (__builtin_expect((uint32_t)(pc >> 32) == 0u && a32 != 0u, 1)) {
#if CPU_HAS_INLINE_DCACHE
        CpuDcacheSlot *slot = cpu_dcache_slot(c);
        DispatchCacheEntry *dc = (DispatchCacheEntry *)slot->dcache;
        uint32_t mask = slot->dcache_mask;
        if (__builtin_expect(dc == NULL, 0)) {
            KThread *kt = (KThread *)c->thread;
            if (__builtin_expect(kt != NULL && kt->dcache != NULL, 1)) {
                dc = kt->dcache;
                mask = kt->dcache_mask;
                slot->dcache = dc;
                slot->dcache_mask = mask;
            }
        }
        if (__builtin_expect(dc != NULL, 1)) {
            uint32_t h = dcache_hash(a32, mask);
            DispatchCacheEntry *e = &dc[h];
            if (__builtin_expect(e[0].addr == a32, 1)) {
                TAIL_CALL(e[0].fn(c));
            }
            if (__builtin_expect(e[1].addr == a32, 1)) {
                TAIL_CALL(e[1].fn(c));
            }
        }
#else
        KThread *kt = (KThread *)c->thread;
        if (__builtin_expect(kt != NULL && kt->dcache != NULL, 1)) {
            uint32_t h = dcache_hash(a32, kt->dcache_mask);
            DispatchCacheEntry *e = &kt->dcache[h];
            if (__builtin_expect(e[0].addr == a32, 1)) {
                TAIL_CALL(e[0].fn(c));
            }
            if (__builtin_expect(e[1].addr == a32, 1)) {
                TAIL_CALL(e[1].fn(c));
            }
        }
#endif
    }
    if (__builtin_expect(g_hooks.rt_dispatch_miss != NULL, 1)) {
        TAIL_CALL(g_hooks.rt_dispatch_miss(c));
    }
    if (g_hooks.rt_dispatch) TAIL_CALL(g_hooks.rt_dispatch(c));
}

void rt_svc(Cpu *c, uint32_t imm, uint64_t pc) {
    if (g_hooks.rt_svc) g_hooks.rt_svc(c, imm, pc);
}

void rt_udf(Cpu *c, uint64_t pc) {
    if (g_hooks.rt_udf) g_hooks.rt_udf(c, pc);
    for (;;) {}
}

void rt_brk(Cpu *c, uint32_t imm, uint64_t pc) {
    if (g_hooks.rt_brk) g_hooks.rt_brk(c, imm, pc);
    for (;;) {}
}

ACNH_HOT uint64_t rt_ticks(void) {
#ifdef __WIIU__
    if (__builtin_expect(g_hooks.tb_delta_valid != 0, 1)) {
        int64_t st = (int64_t)ppc_read_tb() + g_hooks.tb_to_systime_delta;
        if (__builtin_expect(st >= 0, 1)) {
            return ppc_tb_to_switch_ticks((uint64_t)st);
        }
        g_hooks.tb_delta_valid = 0;
    }
#endif
    return g_hooks.rt_ticks ? g_hooks.rt_ticks() : 0ull;
}

int rt_hook(Cpu *c, uint64_t site) {
    return g_hooks.rt_hook ? g_hooks.rt_hook(c, site) : 0;
}

GuestFn rt_resolve_fn(Cpu *c, uint32_t pc) {
    (void)c;
    return g_hooks.resolve_fn ? g_hooks.resolve_fn(pc) : NULL;
}

void *rt_setjmp_slot(Cpu *c, uint64_t guest_jmp_buf) {
    return g_hooks.rt_setjmp_slot ? g_hooks.rt_setjmp_slot(c, guest_jmp_buf) : NULL;
}

void rt_setjmp_save(Cpu *c, uint64_t guest_jmp_buf) {
    if (g_hooks.rt_setjmp_save) g_hooks.rt_setjmp_save(c, guest_jmp_buf);
}

// ============================================================================
// Espresso PPC750CL memory primitives (zero RPL->RPX hops for all valid guest ranges!)
// ============================================================================

// Overflow-free 32-bit-fast guest range validation matching exact runtime arena size.
static inline int guest_range_ok(uint64_t ga, uint64_t n) {
    if (__builtin_expect(((uint32_t)(ga >> 32) | (uint32_t)(n >> 32)) != 0u, 0)) return 0;
    uint32_t lim = g_simd_arena_size;
    uint32_t off = (uint32_t)ga - (uint32_t)GUEST_LO;
    return off < lim && (uint32_t)n <= lim - off;
}

static inline int guest_addr_ok(uint64_t ga) {
    if (__builtin_expect((uint32_t)(ga >> 32) != 0u, 0)) return 0;
    return ((uint32_t)ga - (uint32_t)GUEST_LO) < g_simd_arena_size;
}

static inline void fill_small(uint8_t *p, uint8_t val, size_t n) {
    if (n >= 8u) {
        uint32_t v32 = (uint32_t)val * 0x01010101u;
        while (((uintptr_t)p & 3u) != 0u) {
            *p++ = val;
            n--;
        }
        uint32_t *w = (uint32_t *)p;
        while (n >= 16u) {
            w[0] = v32;
            w[1] = v32;
            w[2] = v32;
            w[3] = v32;
            w += 4;
            n -= 16u;
        }
        while (n >= 4u) {
            *w++ = v32;
            n -= 4u;
        }
        p = (uint8_t *)w;
    }
    while (n--) *p++ = val;
}

#ifdef __WIIU__
// Espresso PPC750CL L1 D-cache line zeroing (dcbz = 32 bytes/line, avoids DDR3 read-for-ownership).
// Caller guarantees n >= 64 and dst is in cacheable MEM2 guest arena.
static void espresso_memset_zero(uint8_t *p, size_t n) {
    uintptr_t mis = (uintptr_t)p & 31u;
    if (mis) {
        size_t head = 32u - (size_t)mis;
        fill_small(p, 0u, head);
        p += head;
        n -= head;
    }
    const uint32_t o32 = 32u, o64 = 64u, o96 = 96u;
    while (n >= 128u) {
        __asm__ volatile(
            "dcbz 0, %0\n\t"
            "dcbz %0, %1\n\t"
            "dcbz %0, %2\n\t"
            "dcbz %0, %3"
            :
            : "b"(p), "r"(o32), "r"(o64), "r"(o96)
            : "memory");
        p += 128u;
        n -= 128u;
    }
    while (n >= 32u) {
        __asm__ volatile("dcbz 0, %0" : : "r"(p) : "memory");
        p += 32u;
        n -= 32u;
    }
    if (n) fill_small(p, 0u, n);
}

// Espresso PPC750CL 64-bit stfd fill for non-zero memset (n >= 64, strictly 8-byte aligned).
static void espresso_memset_nonzero(uint8_t *p, uint8_t val, size_t n) {
    uintptr_t mis = (uintptr_t)p & 7u;
    if (mis) {
        size_t head = 8u - (size_t)mis;
        for (size_t i = 0; i < head; i++) p[i] = val;
        p += head;
        n -= head;
    }
    uint32_t v32 = (uint32_t)val * 0x01010101u;
    uint64_t v64 = ((uint64_t)v32 << 32) | (uint64_t)v32;
    double dv;
    memcpy(&dv, &v64, sizeof dv);
    while (n >= 32u) {
        __asm__ volatile(
            "stfd %0,  0(%1)\n\t"
            "stfd %0,  8(%1)\n\t"
            "stfd %0, 16(%1)\n\t"
            "stfd %0, 24(%1)"
            :
            : "f"(dv), "b"(p)
            : "memory");
        p += 32u;
        n -= 32u;
    }
    while (n >= 8u) {
        __asm__ volatile("stfd %0, 0(%1)" : : "f"(dv), "b"(p) : "memory");
        p += 8u;
        n -= 8u;
    }
    while (n--) *p++ = val;
}

// Espresso PPC750CL non-overlapping fast copy using 64-bit lfd/stfd (8-byte aligned)
// and 32-bit unrolled copy for 4-byte mutually aligned pointers (no dcbt: Cemu 2.6 JIT rejects dcbt).
static void espresso_memcpy_fast(uint8_t *d, const uint8_t *s, size_t n) {
    uintptr_t xor_al = (uintptr_t)d ^ (uintptr_t)s;
    if (__builtin_expect((xor_al & 7u) == 0u && n >= 8u, 1)) {
        uintptr_t mis = (uintptr_t)d & 7u;
        if (mis) {
            size_t head = 8u - (size_t)mis;
            for (size_t i = 0; i < head; i++) d[i] = s[i];
            d += head;
            s += head;
            n -= head;
        }
        while (n >= 32u) {
            double v0, v1, v2, v3;
            __asm__ volatile(
                "lfd  %0,  0(%4)\n\t"
                "lfd  %1,  8(%4)\n\t"
                "lfd  %2, 16(%4)\n\t"
                "lfd  %3, 24(%4)\n\t"
                "stfd %0,  0(%5)\n\t"
                "stfd %1,  8(%5)\n\t"
                "stfd %2, 16(%5)\n\t"
                "stfd %3, 24(%5)"
                : "=&f"(v0), "=&f"(v1), "=&f"(v2), "=&f"(v3)
                : "b"(s), "b"(d)
                : "memory");
            s += 32u;
            d += 32u;
            n -= 32u;
        }
        while (n >= 8u) {
            double v0;
            __asm__ volatile(
                "lfd  %0, 0(%1)\n\t"
                "stfd %0, 0(%2)"
                : "=&f"(v0)
                : "b"(s), "b"(d)
                : "memory");
            s += 8u;
            d += 8u;
            n -= 8u;
        }
        if (n >= 4u) {
            *(uint32_t *)d = *(const uint32_t *)s;
            s += 4u;
            d += 4u;
            n -= 4u;
        }
        while (n--) *d++ = *s++;
        return;
    }
    if ((xor_al & 3u) == 0u && n >= 8u) {
        uintptr_t mis = (uintptr_t)d & 3u;
        if (mis) {
            size_t head = 4u - (size_t)mis;
            for (size_t i = 0; i < head; i++) d[i] = s[i];
            d += head;
            s += head;
            n -= head;
        }
        uint32_t *dw = (uint32_t *)d;
        const uint32_t *sw = (const uint32_t *)s;
        while (n >= 32u) {
            uint32_t w0 = sw[0], w1 = sw[1], w2 = sw[2], w3 = sw[3];
            dw[0] = w0; dw[1] = w1; dw[2] = w2; dw[3] = w3;
            uint32_t w4 = sw[4], w5 = sw[5], w6 = sw[6], w7 = sw[7];
            dw[4] = w4; dw[5] = w5; dw[6] = w6; dw[7] = w7;
            sw += 8;
            dw += 8;
            n -= 32u;
        }
        while (n >= 16u) {
            uint32_t w0 = sw[0], w1 = sw[1], w2 = sw[2], w3 = sw[3];
            dw[0] = w0; dw[1] = w1; dw[2] = w2; dw[3] = w3;
            sw += 4;
            dw += 4;
            n -= 16u;
        }
        while (n >= 4u) {
            *dw++ = *sw++;
            n -= 4u;
        }
        d = (uint8_t *)dw;
        s = (const uint8_t *)sw;
        while (n--) *d++ = *s++;
        return;
    }
    if (n < 16u) {
        while (n--) *d++ = *s++;
        return;
    }
    memcpy(d, s, n);
}
#endif

static inline int64_t fast_memcmp_small(const uint8_t *a, const uint8_t *b, size_t n) {
    if ((((uintptr_t)a | (uintptr_t)b) & 3u) == 0u) {
        while (n >= 4u) {
            uint32_t wa = *(const uint32_t *)a;
            uint32_t wb = *(const uint32_t *)b;
            if (wa != wb) break;
            a += 4u;
            b += 4u;
            n -= 4u;
        }
    }
    while (n--) {
        if (*a != *b) return (int64_t)*a - (int64_t)*b;
        a++;
        b++;
    }
    return 0;
}

static inline uint64_t fast_bcmp_small(const uint8_t *a, const uint8_t *b, size_t n) {
    if ((((uintptr_t)a | (uintptr_t)b) & 3u) == 0u) {
        while (n >= 4u) {
            if (*(const uint32_t *)a != *(const uint32_t *)b) return 1ull;
            a += 4u;
            b += 4u;
            n -= 4u;
        }
    }
    while (n--) {
        if (*a++ != *b++) return 1ull;
    }
    return 0ull;
}

// Overlap-safe small copy (1 <= n <= 16): reads all source bytes into GPRs before storing.
static inline void copy_small_16(uint8_t *dst, const uint8_t *src, size_t n) {
    if (n >= 8u) {
        uint32_t w0 = *(const acnh_u32u *)(src + 0);
        uint32_t w1 = *(const acnh_u32u *)(src + 4);
        uint32_t w2 = *(const acnh_u32u *)(src + n - 8u);
        uint32_t w3 = *(const acnh_u32u *)(src + n - 4u);
        *(acnh_u32u *)(dst + 0)      = w0;
        *(acnh_u32u *)(dst + 4)      = w1;
        *(acnh_u32u *)(dst + n - 8u) = w2;
        *(acnh_u32u *)(dst + n - 4u) = w3;
    } else if (n >= 4u) {
        uint32_t w0 = *(const acnh_u32u *)(src + 0);
        uint32_t w1 = *(const acnh_u32u *)(src + n - 4u);
        *(acnh_u32u *)(dst + 0)      = w0;
        *(acnh_u32u *)(dst + n - 4u) = w1;
    } else if (n >= 2u) {
        uint16_t h0 = *(const acnh_u16u *)(src + 0);
        uint16_t h1 = *(const acnh_u16u *)(src + n - 2u);
        *(acnh_u16u *)(dst + 0)      = h0;
        *(acnh_u16u *)(dst + n - 2u) = h1;
    } else {
        dst[0] = src[0];
    }
}

// ============================================================================
// Hot libc / setjmp HLE stubs (executed directly in acnh_rt.rpl; RPX fallback on OOB)
// ============================================================================

ACNH_HOT void hle_memcpy(Cpu *c) {
    uint64_t n64 = c->x[2];
    if (__builtin_expect(n64 == 0ull || c->x[0] == c->x[1], 0)) return;
    uint64_t dst_ga = c->x[0], src_ga = c->x[1];
    if (__builtin_expect(guest_range_ok(dst_ga, n64) && guest_range_ok(src_ga, n64), 1)) {
        uint8_t *dst = c->mem + (uint32_t)dst_ga;
        const uint8_t *src = c->mem + (uint32_t)src_ga;
        size_t n = (size_t)n64;
        if (__builtin_expect(n <= 16u, 1)) {
            copy_small_16(dst, src, n);
            return;
        }
#ifdef __WIIU__
        uintptr_t da = (uintptr_t)dst, sa = (uintptr_t)src;
        if (__builtin_expect(da >= sa + n || sa >= da + n, 1)) {
            espresso_memcpy_fast(dst, src, n);
            return;
        }
#endif
        memmove(dst, src, n);
        return;
    }
    if (g_hooks.hle_memcpy) TAIL_CALL(g_hooks.hle_memcpy(c));
}

ACNH_HOT void hle_memmove(Cpu *c) {
    uint64_t n64 = c->x[2];
    if (__builtin_expect(n64 == 0ull || c->x[0] == c->x[1], 0)) return;
    uint64_t dst_ga = c->x[0], src_ga = c->x[1];
    if (__builtin_expect(guest_range_ok(dst_ga, n64) && guest_range_ok(src_ga, n64), 1)) {
        uint8_t *dst = c->mem + (uint32_t)dst_ga;
        const uint8_t *src = c->mem + (uint32_t)src_ga;
        size_t n = (size_t)n64;
        if (__builtin_expect(n <= 16u, 1)) {
            copy_small_16(dst, src, n);
            return;
        }
#ifdef __WIIU__
        uintptr_t da = (uintptr_t)dst, sa = (uintptr_t)src;
        if (__builtin_expect(da >= sa + n || sa >= da + n, 1)) {
            espresso_memcpy_fast(dst, src, n);
            return;
        }
#endif
        memmove(dst, src, n);
        return;
    }
    if (g_hooks.hle_memmove) TAIL_CALL(g_hooks.hle_memmove(c));
}

ACNH_HOT void hle_memset(Cpu *c) {
    uint64_t n64 = c->x[2];
    if (__builtin_expect(n64 == 0ull, 0)) return;
    uint64_t dst_ga = c->x[0];
    if (__builtin_expect(guest_range_ok(dst_ga, n64), 1)) {
        uint8_t *dst = c->mem + (uint32_t)dst_ga;
        uint8_t val = (uint8_t)c->x[1];
        size_t n = (size_t)n64;
#ifdef __WIIU__
        if (n < 64u) {
            fill_small(dst, val, n);
            return;
        }
        if (__builtin_expect(val == 0u, 1)) {
            espresso_memset_zero(dst, n);
            return;
        }
        espresso_memset_nonzero(dst, val, n);
        return;
#else
        memset(dst, (int)val, n);
        return;
#endif
    }
    if (g_hooks.hle_memset) TAIL_CALL(g_hooks.hle_memset(c));
}

ACNH_HOT void hle_memcmp(Cpu *c) {
    uint64_t n64 = c->x[2];
    if (__builtin_expect(n64 == 0ull || c->x[0] == c->x[1], 0)) {
        c->x[0] = 0ull;
        return;
    }
    uint64_t a_ga = c->x[0], b_ga = c->x[1];
    if (__builtin_expect(guest_range_ok(a_ga, n64) && guest_range_ok(b_ga, n64), 1)) {
        const uint8_t *a = c->mem + (uint32_t)a_ga;
        const uint8_t *b = c->mem + (uint32_t)b_ga;
        size_t n = (size_t)n64;
        if (__builtin_expect(n <= 256u, 1)) {
            c->x[0] = (uint64_t)fast_memcmp_small(a, b, n);
            return;
        }
        if (memcmp(a, b, n) == 0) {
            c->x[0] = 0ull;
            return;
        }
        while (*a == *b) {
            a++;
            b++;
        }
        c->x[0] = (uint64_t)((int64_t)*a - (int64_t)*b);
        return;
    }
    if (g_hooks.hle_memcmp) TAIL_CALL(g_hooks.hle_memcmp(c));
}

void hle_bcmp(Cpu *c) {
    uint64_t n64 = c->x[2];
    if (__builtin_expect(n64 == 0ull || c->x[0] == c->x[1], 0)) {
        c->x[0] = 0ull;
        return;
    }
    uint64_t a_ga = c->x[0], b_ga = c->x[1];
    if (__builtin_expect(guest_range_ok(a_ga, n64) && guest_range_ok(b_ga, n64), 1)) {
        const uint8_t *a = c->mem + (uint32_t)a_ga;
        const uint8_t *b = c->mem + (uint32_t)b_ga;
        size_t n = (size_t)n64;
        if (__builtin_expect(n <= 256u, 1)) {
            c->x[0] = fast_bcmp_small(a, b, n);
            return;
        }
        c->x[0] = (uint64_t)(memcmp(a, b, n) != 0);
        return;
    }
    if (g_hooks.hle_bcmp) TAIL_CALL(g_hooks.hle_bcmp(c));
}

void hle_strlen(Cpu *c) {
    uint64_t ga = c->x[0];
    if (__builtin_expect(guest_addr_ok(ga), 1)) {
        c->x[0] = (uint64_t)strlen((const char *)(c->mem + (uint32_t)ga));
        return;
    }
    if (g_hooks.hle_strlen) TAIL_CALL(g_hooks.hle_strlen(c));
}

ACNH_HOT void hle_strcmp(Cpu *c) {
    uint64_t a_ga = c->x[0], b_ga = c->x[1];
    if (__builtin_expect(a_ga == b_ga, 0)) {
        c->x[0] = 0ull;
        return;
    }
    if (__builtin_expect(guest_addr_ok(a_ga) && guest_addr_ok(b_ga), 1)) {
        const uint8_t *a = c->mem + (uint32_t)a_ga;
        const uint8_t *b = c->mem + (uint32_t)b_ga;
        // Word-at-a-time SWAR zero-byte loop whenever a & b are mutually 4-byte aligned
        if (__builtin_expect((((uintptr_t)a ^ (uintptr_t)b) & 3u) == 0u, 1)) {
            while (((uintptr_t)a & 3u) != 0u) {
                uint8_t ca = *a, cb = *b;
                if (ca == 0u || ca != cb) {
                    c->x[0] = (uint64_t)((int64_t)ca - (int64_t)cb);
                    return;
                }
                a++;
                b++;
            }
            for (;;) {
                uint32_t wa = *(const uint32_t *)a;
                uint32_t wb = *(const uint32_t *)b;
                if (wa != wb || (((wa - 0x01010101u) & ~wa & 0x80808080u) != 0u)) break;
                a += 4u;
                b += 4u;
            }
        }
        while (*a && *a == *b) {
            a++;
            b++;
        }
        c->x[0] = (uint64_t)((int64_t)*a - (int64_t)*b);
        return;
    }
    if (g_hooks.hle_strcmp) TAIL_CALL(g_hooks.hle_strcmp(c));
}

void hle_strncmp(Cpu *c) {
    uint64_t n = c->x[2];
    if (__builtin_expect(n == 0ull || c->x[0] == c->x[1], 0)) {
        c->x[0] = 0ull;
        return;
    }
    uint64_t a_ga = c->x[0], b_ga = c->x[1];
    if (__builtin_expect(guest_addr_ok(a_ga) && guest_addr_ok(b_ga), 1)) {
        const uint8_t *a = c->mem + (uint32_t)a_ga;
        const uint8_t *b = c->mem + (uint32_t)b_ga;
        if (n >= 4u && (((uintptr_t)a | (uintptr_t)b) & 3u) == 0u) {
            while (n >= 4u) {
                uint32_t wa = *(const uint32_t *)a;
                uint32_t wb = *(const uint32_t *)b;
                if (wa != wb || (((wa - 0x01010101u) & ~wa & 0x80808080u) != 0u)) break;
                a += 4u;
                b += 4u;
                n -= 4u;
            }
            if (n == 0ull) {
                c->x[0] = 0ull;
                return;
            }
        }
        while (--n && *a && *a == *b) {
            a++;
            b++;
        }
        c->x[0] = (uint64_t)((int64_t)*a - (int64_t)*b);
        return;
    }
    if (g_hooks.hle_strncmp) TAIL_CALL(g_hooks.hle_strncmp(c));
}

void hle_memchr(Cpu *c) {
    uint64_t n64 = c->x[2];
    if (__builtin_expect(n64 == 0ull, 0)) {
        c->x[0] = 0ull;
        return;
    }
    uint64_t ga = c->x[0];
    if (__builtin_expect(guest_range_ok(ga, n64), 1)) {
        const void *hit = memchr(c->mem + (uint32_t)ga, (int)(uint8_t)c->x[1], (size_t)n64);
        c->x[0] = hit ? (uint64_t)(uintptr_t)((const uint8_t *)hit - c->mem) : 0ull;
        return;
    }
    if (g_hooks.hle_memchr) TAIL_CALL(g_hooks.hle_memchr(c));
}

void hle_longjmp(Cpu *c) {
    if (g_hooks.hle_longjmp) g_hooks.hle_longjmp(c);
}

void hle__longjmp(Cpu *c) {
    if (g_hooks.hle__longjmp) g_hooks.hle__longjmp(c);
}

void rt_atomic_lock(uint32_t bucket) {
    if (g_hooks.rt_atomic_lock) g_hooks.rt_atomic_lock(bucket);
}

void rt_atomic_unlock(uint32_t bucket) {
    if (g_hooks.rt_atomic_unlock) g_hooks.rt_atomic_unlock(bucket);
}

// Direct sead::CriticalSection lock/unlock forwarders (eliminates 4,025+ cold dcache lookups!)
ACNH_HOT void rt_sead_cs_lock(Cpu *c) {
    if (__builtin_expect(g_hooks.sead_cs_lock != NULL, 1)) {
        TAIL_CALL(g_hooks.sead_cs_lock(c));
    }
}

ACNH_HOT void rt_sead_cs_unlock(Cpu *c) {
    if (__builtin_expect(g_hooks.sead_cs_unlock != NULL, 1)) {
        TAIL_CALL(g_hooks.sead_cs_unlock(c));
    }
}
