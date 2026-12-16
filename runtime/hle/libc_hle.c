// Native PowerPC HLE implementations of hot C library routines, zlib decompression,
// and AES-128 block cipher (nn::crypto::detail::AesImpl<16>) for acnh-wiiu.
// 100% Big-Endian safe: every guest pointer goes through g_ptr()/g_cptr()/g_to_guest().
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <zlib.h>

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"

// ============================================================================
// 1. Standard C library HLE (byte-accurate return semantics matching Horizon SDK)
// ============================================================================

static inline int64_t word_diff(uint32_t wa, uint32_t wb) {
    uint32_t diff = wa ^ wb;
#if ACNH_HOST_BE
    unsigned shift = 24u - (unsigned)(__builtin_clz(diff) & ~7u);
#else
    unsigned shift = (unsigned)(__builtin_ctz(diff) & ~7u);
#endif
    return (int64_t)((wa >> shift) & 0xFFu) - (int64_t)((wb >> shift) & 0xFFu);
}

static ACNH_HOT int64_t fast_memcmp_exact(const uint8_t *a, const uint8_t *b, size_t n) {
    while (n >= 8u) {
        uint32_t wa0 = *(const acnh_u32u *)(a + 0);
        uint32_t wb0 = *(const acnh_u32u *)(b + 0);
        if (wa0 != wb0) return word_diff(wa0, wb0);
        uint32_t wa1 = *(const acnh_u32u *)(a + 4);
        uint32_t wb1 = *(const acnh_u32u *)(b + 4);
        if (wa1 != wb1) return word_diff(wa1, wb1);
        a += 8u;
        b += 8u;
        n -= 8u;
    }
    if (n >= 4u) {
        uint32_t wa = *(const acnh_u32u *)a;
        uint32_t wb = *(const acnh_u32u *)b;
        if (wa != wb) return word_diff(wa, wb);
        a += 4u;
        b += 4u;
        n -= 4u;
    }
    while (n--) {
        if (*a != *b) return (int64_t)*a - (int64_t)*b;
        a++;
        b++;
    }
    return 0;
}

static inline void small_memcpy_inline(uint8_t *dst, const uint8_t *src, size_t n) {
    while (n >= 8u) {
        acnh_u32u w0 = *(const acnh_u32u *)(src + 0);
        acnh_u32u w1 = *(const acnh_u32u *)(src + 4);
        *(acnh_u32u *)(dst + 0) = w0;
        *(acnh_u32u *)(dst + 4) = w1;
        dst += 8u;
        src += 8u;
        n -= 8u;
    }
    if (n >= 4u) {
        *(acnh_u32u *)dst = *(const acnh_u32u *)src;
        dst += 4u;
        src += 4u;
        n -= 4u;
    }
    while (n--) *dst++ = *src++;
}

static inline void small_memset_inline(uint8_t *dst, uint8_t val, size_t n) {
    if (n >= 4u) {
        uint32_t v = (uint32_t)val;
        v |= v << 8;
        v |= v << 16;
        while (n >= 8u) {
            *(acnh_u32u *)(dst + 0) = v;
            *(acnh_u32u *)(dst + 4) = v;
            dst += 8u;
            n -= 8u;
        }
        if (n >= 4u) {
            *(acnh_u32u *)dst = v;
            dst += 4u;
            n -= 4u;
        }
    }
    while (n--) *dst++ = val;
}

static inline uint64_t guest_arena_hi(void) {
    return g_guest_arena_size ? (GUEST_LO + (uint64_t)g_guest_arena_size) : GUEST_HI;
}

static inline bool guest_ptr_in_arena(uint64_t ga, uint64_t n) {
    uint64_t hi = guest_arena_hi();
    return ga >= GUEST_LO && ga < hi && n <= hi - ga;
}

static inline void check_guest_range(const char *op, uint64_t ga, uint64_t n, uint64_t lr) {
    if (!guest_ptr_in_arena(ga, n)) {
        FATAL("%s out-of-bounds guest ptr=0x%llx len=0x%llx lr=0x%llx",
              op, (unsigned long long)ga, (unsigned long long)n, (unsigned long long)lr);
    }
}

#ifdef __WIIU__
// Espresso PPC750CL L1 D-cache line zeroing (dcbz = 32 bytes/line, avoids read-allocate from MEM2)
static ACNH_HOT void espresso_memset_zero(void *dst, size_t n) {
    uint8_t *p = (uint8_t *)dst;
    // Align up to 32-byte cache line boundary
    uintptr_t mis = (uintptr_t)p & 31u;
    if (mis) {
        size_t head = 32u - (size_t)mis;
        if (head > n) head = n;
        memset(p, 0, head);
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
    if (n) memset(p, 0, n);
}

// Espresso PPC750CL non-overlapping fast copy using 64-bit lfd/stfd (8-byte aligned!;
// no dcbt prefetch because Cemu 2.6 PPC JIT does not decode dcbt)
static ACNH_HOT void espresso_memcpy_fast(void *dst, const void *src, size_t n) {
    uint8_t *d = (uint8_t *)dst;
    const uint8_t *s = (const uint8_t *)src;
    if ((((uintptr_t)d ^ (uintptr_t)s) & 7u) != 0u) {
        memcpy(d, s, n);
        return;
    }
    // Align both pointers to 8-byte boundary (strict PPC750CL lfd/stfd alignment safety!)
    uintptr_t mis = (uintptr_t)d & 7u;
    if (mis) {
        size_t head = 8u - (size_t)mis;
        if (head > n) head = n;
        for (size_t i = 0; i < head; i++) d[i] = s[i];
        d += head;
        s += head;
        n -= head;
    }
    while (n >= 32u) {
        double v0, v1, v2, v3;
        __asm__ volatile(
            "lfd %0,  0(%4)\n\t"
            "lfd %1,  8(%4)\n\t"
            "lfd %2, 16(%4)\n\t"
            "lfd %3, 24(%4)\n\t"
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
    while (n--) *d++ = *s++;
}
#endif

ACNH_HOT void hle_memcpy(Cpu *c) {
    size_t n = (size_t)c->x[2];
    if (!n || c->x[0] == c->x[1]) return;
    check_guest_range("memcpy.dst", c->x[0], c->x[2], c->x[30]);
    check_guest_range("memcpy.src", c->x[1], c->x[2], c->x[30]);
    uint8_t *dst = (uint8_t *)g_ptr(c->x[0]);
    const uint8_t *src = (const uint8_t *)g_cptr(c->x[1]);
    uintptr_t da = (uintptr_t)dst, sa = (uintptr_t)src;
    if (da + n <= sa || sa + n <= da) {
        if (n <= 64u) {
            small_memcpy_inline(dst, src, n);
            return;
        }
#ifdef __WIIU__
        if (n >= 128u) {
            espresso_memcpy_fast(dst, src, n);
            return;
        }
#endif
        memcpy(dst, src, n);
        return;
    }
    memmove(dst, src, n);
}

ACNH_HOT void hle_memmove(Cpu *c) {
    size_t n = (size_t)c->x[2];
    if (!n || c->x[0] == c->x[1]) return;
    check_guest_range("memmove.dst", c->x[0], c->x[2], c->x[30]);
    check_guest_range("memmove.src", c->x[1], c->x[2], c->x[30]);
    uint8_t *dst = (uint8_t *)g_ptr(c->x[0]);
    const uint8_t *src = (const uint8_t *)g_cptr(c->x[1]);
    uintptr_t da = (uintptr_t)dst, sa = (uintptr_t)src;
    if (da + n <= sa || sa + n <= da) {
        if (n <= 64u) {
            small_memcpy_inline(dst, src, n);
            return;
        }
#ifdef __WIIU__
        if (n >= 128u) {
            espresso_memcpy_fast(dst, src, n);
            return;
        }
#endif
        memcpy(dst, src, n);
        return;
    }
    memmove(dst, src, n);
}

ACNH_HOT void hle_memset(Cpu *c) {
    size_t n = (size_t)c->x[2];
    if (!n) return;
    check_guest_range("memset.dst", c->x[0], c->x[2], c->x[30]);
    uint8_t val = (uint8_t)c->x[1];
    uint8_t *dst = (uint8_t *)g_ptr(c->x[0]);
    if (n < 64u) {
        small_memset_inline(dst, val, n);
        return;
    }
#ifdef __WIIU__
    if (val == 0u) {
        espresso_memset_zero(dst, n);
        return;
    }
#endif
    memset(dst, (int)val, n);
}

ACNH_HOT void hle_memcmp(Cpu *c) {
    size_t n = (size_t)c->x[2];
    if (!n || c->x[0] == c->x[1]) {
        c->x[0] = 0;
        return;
    }
    if (!guest_ptr_in_arena(c->x[0], c->x[2]) || !guest_ptr_in_arena(c->x[1], c->x[2])) {
        LOG("[oob-guard] memcmp OOB a=0x%llx b=0x%llx n=0x%llx lr=0x%llx\n",
            (unsigned long long)c->x[0], (unsigned long long)c->x[1],
            (unsigned long long)c->x[2], (unsigned long long)c->x[30]);
        c->x[0] = 0;
        return;
    }
    const uint8_t *a = (const uint8_t *)g_cptr(c->x[0]);
    const uint8_t *b = (const uint8_t *)g_cptr(c->x[1]);
    c->x[0] = (uint64_t)fast_memcmp_exact(a, b, n);
}

void hle_bcmp(Cpu *c) {
    size_t n = (size_t)c->x[2];
    if (!n || c->x[0] == c->x[1]) {
        c->x[0] = 0;
        return;
    }
    if (!guest_ptr_in_arena(c->x[0], c->x[2]) || !guest_ptr_in_arena(c->x[1], c->x[2])) {
        LOG("[oob-guard] bcmp OOB a=0x%llx b=0x%llx n=0x%llx lr=0x%llx\n",
            (unsigned long long)c->x[0], (unsigned long long)c->x[1],
            (unsigned long long)c->x[2], (unsigned long long)c->x[30]);
        c->x[0] = 0;
        return;
    }
    c->x[0] = (uint64_t)(memcmp(g_cptr(c->x[0]), g_cptr(c->x[1]), n) != 0);
}

ACNH_HOT void hle_strlen(Cpu *c) {
    if (!guest_ptr_in_arena(c->x[0], 1ull)) {
        LOG("[oob-guard] strlen OOB ptr=0x%llx lr=0x%llx\n",
            (unsigned long long)c->x[0], (unsigned long long)c->x[30]);
        c->x[0] = 0;
        return;
    }
    c->x[0] = (uint64_t)strlen((const char *)g_cptr(c->x[0]));
}

ACNH_HOT void hle_strcmp(Cpu *c) {
    if (c->x[0] == c->x[1]) { c->x[0] = 0; return; }
    if (!guest_ptr_in_arena(c->x[0], 1ull) || !guest_ptr_in_arena(c->x[1], 1ull)) {
        LOG("[oob-guard] strcmp OOB a=0x%llx b=0x%llx lr=0x%llx\n",
            (unsigned long long)c->x[0], (unsigned long long)c->x[1], (unsigned long long)c->x[30]);
        c->x[0] = 0;
        return;
    }
    const uint8_t *a = (const uint8_t *)g_cptr(c->x[0]);
    const uint8_t *b = (const uint8_t *)g_cptr(c->x[1]);
    while (*a && *a == *b) {
        a++;
        b++;
    }
    c->x[0] = (uint64_t)((int64_t)*a - (int64_t)*b);
}

void hle_strncmp(Cpu *c) {
    uint64_t n = c->x[2];
    if (!n || c->x[0] == c->x[1]) {
        c->x[0] = 0;
        return;
    }
    if (!guest_ptr_in_arena(c->x[0], 1ull) || !guest_ptr_in_arena(c->x[1], 1ull)) {
        LOG("[oob-guard] strncmp OOB a=0x%llx b=0x%llx n=0x%llx lr=0x%llx\n",
            (unsigned long long)c->x[0], (unsigned long long)c->x[1],
            (unsigned long long)n, (unsigned long long)c->x[30]);
        c->x[0] = 0;
        return;
    }
    const uint8_t *a = (const uint8_t *)g_cptr(c->x[0]);
    const uint8_t *b = (const uint8_t *)g_cptr(c->x[1]);
    while (--n && *a && *a == *b) {
        a++;
        b++;
    }
    c->x[0] = (uint64_t)((int64_t)*a - (int64_t)*b);
}

void hle_memchr(Cpu *c) {
    uint64_t ga = c->x[0];
    uint64_t req = c->x[2];
    if (!req || !guest_ptr_in_arena(ga, 1ull)) {
        c->x[0] = 0;
        return;
    }
    uint64_t avail = guest_arena_hi() - ga;
    if (req > avail) req = avail;
    const void *hit = memchr(g_cptr(ga), (int)(uint8_t)c->x[1], (size_t)req);
    c->x[0] = hit ? g_to_guest(hit) : 0;
}

// ============================================================================
// 2. Native PowerPC zlib HLE (AArch64 64-bit LE z_stream <-> host PPC32 z_stream)
// ============================================================================
// AArch64 LP64 z_stream layout (112 bytes, Little-Endian):
//   0x00: next_in   (u64 ptr)
//   0x08: avail_in  (u32)
//   0x10: total_in  (u64 ulong)
//   0x18: next_out  (u64 ptr)
//   0x20: avail_out (u32)
//   0x28: total_out (u64 ulong)
//   0x30: msg       (u64 ptr)
//   0x38: state     (u64 ptr) -> we store (ZLIB_SLOT_MAGIC | slot_index) here
//   0x40: zalloc    (u64 ptr)
//   0x48: zfree     (u64 ptr)
//   0x50: opaque    (u64 ptr)
//   0x58: data_type (i32)
//   0x60: adler     (u64 ulong)
//   0x68: reserved  (u64 ulong)

#define ZLIB_MAX_STREAMS 64
#define ZLIB_SLOT_MAGIC  0x5A4C494200000000ull

typedef struct {
    bool     used;
    z_stream zs;
} ZlibSlot;

static ZlibSlot   g_zlib_slots[ZLIB_MAX_STREAMS];
static WiiuMutex *g_zlib_lock;

static void zlib_ensure_lock(void) {
    if (!g_zlib_lock) g_zlib_lock = wiiu_mutex_create();
}

static int zlib_alloc_slot(void) {
    zlib_ensure_lock();
    wiiu_mutex_lock(g_zlib_lock);
    for (int i = 0; i < ZLIB_MAX_STREAMS; i++) {
        if (!g_zlib_slots[i].used) {
            memset(&g_zlib_slots[i], 0, sizeof g_zlib_slots[i]);
            g_zlib_slots[i].used = true;
            wiiu_mutex_unlock(g_zlib_lock);
            return i;
        }
    }
    wiiu_mutex_unlock(g_zlib_lock);
    return -1;
}

static int zlib_get_slot(uint64_t guest_strm) {
    uint64_t tag = g_ld64(guest_strm + 0x38);
    if ((tag & 0xFFFFFFFF00000000ull) != ZLIB_SLOT_MAGIC) return -1;
    uint32_t idx = (uint32_t)(tag & 0xFFFFFFFFu);
    if (idx >= ZLIB_MAX_STREAMS || !g_zlib_slots[idx].used) return -1;
    return (int)idx;
}

static void zlib_sync_in(uint64_t guest_strm, z_stream *zs) {
    uint64_t next_in  = g_ld64(guest_strm + 0x00);
    uint32_t avail_in = g_ld32(guest_strm + 0x08);
    uint64_t next_out = g_ld64(guest_strm + 0x18);
    uint32_t avail_out = g_ld32(guest_strm + 0x20);
    zs->next_in   = next_in  ? (Bytef *)g_ptr(next_in)  : NULL;
    zs->avail_in  = (uInt)avail_in;
    zs->next_out  = next_out ? (Bytef *)g_ptr(next_out) : NULL;
    zs->avail_out = (uInt)avail_out;
}

static void zlib_sync_out(uint64_t guest_strm, const z_stream *zs) {
    g_st64(guest_strm + 0x00, zs->next_in  ? g_to_guest(zs->next_in)  : 0);
    g_st32(guest_strm + 0x08, (uint32_t)zs->avail_in);
    g_st64(guest_strm + 0x10, (uint64_t)zs->total_in);
    g_st64(guest_strm + 0x18, zs->next_out ? g_to_guest(zs->next_out) : 0);
    g_st32(guest_strm + 0x20, (uint32_t)zs->avail_out);
    g_st64(guest_strm + 0x28, (uint64_t)zs->total_out);
    g_st64(guest_strm + 0x30, 0);
    g_st32(guest_strm + 0x58, (uint32_t)zs->data_type);
    g_st64(guest_strm + 0x60, (uint64_t)zs->adler);
}

static void hle_zlib_inflate_init2_common(Cpu *c, int window_bits) {
    uint64_t gstrm = c->x[0];
    if (!gstrm) {
        c->x[0] = (uint64_t)(int64_t)Z_STREAM_ERROR;
        return;
    }
    int slot = zlib_alloc_slot();
    if (slot < 0) {
        c->x[0] = (uint64_t)(int64_t)Z_MEM_ERROR;
        return;
    }
    z_stream *zs = &g_zlib_slots[slot].zs;
    memset(zs, 0, sizeof *zs);
    zlib_sync_in(gstrm, zs);
    int rc = inflateInit2(zs, window_bits);
    if (rc != Z_OK) {
        wiiu_mutex_lock(g_zlib_lock);
        g_zlib_slots[slot].used = false;
        wiiu_mutex_unlock(g_zlib_lock);
        g_st64(gstrm + 0x38, 0);
    } else {
        g_st64(gstrm + 0x38, ZLIB_SLOT_MAGIC | (uint64_t)(uint32_t)slot);
        zlib_sync_out(gstrm, zs);
    }
    c->x[0] = (uint64_t)(int64_t)rc;
}

static void hle_inflateInit_(Cpu *c) {
    hle_zlib_inflate_init2_common(c, MAX_WBITS);
}

static void hle_inflateInit2_(Cpu *c) {
    int window_bits = (int)(int32_t)c->x[1];
    hle_zlib_inflate_init2_common(c, window_bits);
}

static void hle_inflate(Cpu *c) {
    uint64_t gstrm = c->x[0];
    int flush = (int)(int32_t)c->x[1];
    int slot = gstrm ? zlib_get_slot(gstrm) : -1;
    if (slot < 0) {
        c->x[0] = (uint64_t)(int64_t)Z_STREAM_ERROR;
        return;
    }
    z_stream *zs = &g_zlib_slots[slot].zs;
    zlib_sync_in(gstrm, zs);
    int rc = inflate(zs, flush);
    zlib_sync_out(gstrm, zs);
    c->x[0] = (uint64_t)(int64_t)rc;
}

static void hle_inflateEnd(Cpu *c) {
    uint64_t gstrm = c->x[0];
    int slot = gstrm ? zlib_get_slot(gstrm) : -1;
    if (slot < 0) {
        c->x[0] = (uint64_t)(int64_t)Z_STREAM_ERROR;
        return;
    }
    z_stream *zs = &g_zlib_slots[slot].zs;
    int rc = inflateEnd(zs);
    g_st64(gstrm + 0x38, 0);
    wiiu_mutex_lock(g_zlib_lock);
    g_zlib_slots[slot].used = false;
    wiiu_mutex_unlock(g_zlib_lock);
    c->x[0] = (uint64_t)(int64_t)rc;
}

static void hle_crc32(Cpu *c) {
    uLong crc = (uLong)c->x[0];
    uint64_t buf = c->x[1];
    uInt len = (uInt)c->x[2];
    if (!buf) {
        c->x[0] = (uint64_t)crc32(0L, Z_NULL, 0);
        return;
    }
    c->x[0] = (uint64_t)crc32(crc, (const Bytef *)g_cptr(buf), len);
}

static void hle_adler32(Cpu *c) {
    uLong adl = (uLong)c->x[0];
    uint64_t buf = c->x[1];
    uInt len = (uInt)c->x[2];
    if (!buf) {
        c->x[0] = (uint64_t)adler32(0L, Z_NULL, 0);
        return;
    }
    c->x[0] = (uint64_t)adler32(adl, (const Bytef *)g_cptr(buf), len);
}

// ============================================================================
// 3. Fast Native AES-128 (nn::crypto::detail::AesImpl<16>)
// ============================================================================

static const uint8_t kAesSbox[256] = {
    0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
    0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
    0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
    0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
    0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
    0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
    0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
    0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
    0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
    0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
    0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
    0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
    0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
    0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
    0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
    0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
};

static const uint8_t kAesInvSbox[256] = {
    0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
    0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
    0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
    0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
    0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
    0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
    0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
    0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
    0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
    0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
    0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
    0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
    0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
    0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
    0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
    0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d
};

static const uint8_t kAesRcon[10] = {0x01,0x02,0x04,0x08,0x10,0x20,0x40,0x80,0x1b,0x36};

static inline uint8_t xtime(uint8_t x) {
    return (uint8_t)((x << 1) ^ (((x >> 7) & 1u) * 0x1bu));
}

static void aes128_expand_key(const uint8_t key[16], uint8_t rk[176]) {
    memcpy(rk, key, 16);
    for (int r = 0; r < 10; r++) {
        const uint8_t *prev = rk + r * 16;
        uint8_t *cur = rk + (r + 1) * 16;
        cur[0] = (uint8_t)(prev[0] ^ kAesSbox[prev[13]] ^ kAesRcon[r]);
        cur[1] = (uint8_t)(prev[1] ^ kAesSbox[prev[14]]);
        cur[2] = (uint8_t)(prev[2] ^ kAesSbox[prev[15]]);
        cur[3] = (uint8_t)(prev[3] ^ kAesSbox[prev[12]]);
        for (int i = 4; i < 16; i++) {
            cur[i] = (uint8_t)(prev[i] ^ cur[i - 4]);
        }
    }
}

static uint32_t s_aes_te0[256];
static uint32_t s_aes_te1[256];
static uint32_t s_aes_te2[256];
static uint32_t s_aes_te3[256];
static volatile uint32_t s_aes_tables_state = 0u; // 0=uninit, 1=initializing, 2=ready (SMP-safe)

static __attribute__((noinline)) void aes128_init_tables(void) {
    if (__builtin_expect(__atomic_load_n(&s_aes_tables_state, __ATOMIC_ACQUIRE) == 2u, 1)) return;
    uint32_t expected = 0u;
    if (__atomic_compare_exchange_n(&s_aes_tables_state, &expected, 1u,
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        for (int i = 0; i < 256; i++) {
            uint32_t s  = kAesSbox[i];
            uint32_t s2 = xtime((uint8_t)s);
            uint32_t s3 = s2 ^ s;
            uint32_t t0 = (s2 << 24) | (s << 16) | (s << 8) | s3;
            s_aes_te0[i] = t0;
            s_aes_te1[i] = (t0 >> 8)  | (t0 << 24);
            s_aes_te2[i] = (t0 >> 16) | (t0 << 16);
            s_aes_te3[i] = (t0 >> 24) | (t0 << 8);
        }
        __atomic_store_n(&s_aes_tables_state, 2u, __ATOMIC_RELEASE);
        return;
    }
    while (__atomic_load_n(&s_aes_tables_state, __ATOMIC_ACQUIRE) != 2u) {
        /* brief spin (~2 us) while winner populates 4 KiB AES T-tables */
    }
}

static inline uint32_t aes_ld_be32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return ACNH_HOST_BE ? v : __builtin_bswap32(v);
}

static inline void aes_st_be32(uint8_t *p, uint32_t v) {
    uint32_t o = ACNH_HOST_BE ? v : __builtin_bswap32(v);
    memcpy(p, &o, 4);
}

static inline void aes128_unpack_rk(const uint8_t rk[176], uint32_t rkw[44]) {
    for (int i = 0; i < 44; i++) {
        rkw[i] = aes_ld_be32(rk + i * 4);
    }
}

// Fast 4 KiB T-table AES-128 block encryption (~6-8x faster than scalar xtime on PPC750,
// fits comfortably in Espresso's 32 KiB L1D cache; 100% BE & LE portable).
// Caller MUST have called aes128_init_tables() at least once on this thread prior to entry.
static inline __attribute__((always_inline)) void
aes128_encrypt_block_rkw_inited(const uint32_t rk[44], const uint8_t in[16], uint8_t out[16]) {
    const uint32_t *te0 = s_aes_te0;
    const uint32_t *te1 = s_aes_te1;
    const uint32_t *te2 = s_aes_te2;
    const uint32_t *te3 = s_aes_te3;

    uint32_t s0 = aes_ld_be32(in +  0) ^ rk[0];
    uint32_t s1 = aes_ld_be32(in +  4) ^ rk[1];
    uint32_t s2 = aes_ld_be32(in +  8) ^ rk[2];
    uint32_t s3 = aes_ld_be32(in + 12) ^ rk[3];
    uint32_t t0, t1, t2, t3;

    // Rounds 1..8 (2 rounds per iteration, zero temporary array copies)
    for (int r = 1; r <= 7; r += 2) {
        const uint32_t *k = rk + r * 4;
        t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFFu] ^ te2[(s2 >> 8) & 0xFFu] ^ te3[s3 & 0xFFu] ^ k[0];
        t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFFu] ^ te2[(s3 >> 8) & 0xFFu] ^ te3[s0 & 0xFFu] ^ k[1];
        t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFFu] ^ te2[(s0 >> 8) & 0xFFu] ^ te3[s1 & 0xFFu] ^ k[2];
        t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFFu] ^ te2[(s1 >> 8) & 0xFFu] ^ te3[s2 & 0xFFu] ^ k[3];

        s0 = te0[t0 >> 24] ^ te1[(t1 >> 16) & 0xFFu] ^ te2[(t2 >> 8) & 0xFFu] ^ te3[t3 & 0xFFu] ^ k[4];
        s1 = te0[t1 >> 24] ^ te1[(t2 >> 16) & 0xFFu] ^ te2[(t3 >> 8) & 0xFFu] ^ te3[t0 & 0xFFu] ^ k[5];
        s2 = te0[t2 >> 24] ^ te1[(t3 >> 16) & 0xFFu] ^ te2[(t0 >> 8) & 0xFFu] ^ te3[t1 & 0xFFu] ^ k[6];
        s3 = te0[t3 >> 24] ^ te1[(t0 >> 16) & 0xFFu] ^ te2[(t1 >> 8) & 0xFFu] ^ te3[t2 & 0xFFu] ^ k[7];
    }

    // Round 9
    t0 = te0[s0 >> 24] ^ te1[(s1 >> 16) & 0xFFu] ^ te2[(s2 >> 8) & 0xFFu] ^ te3[s3 & 0xFFu] ^ rk[36];
    t1 = te0[s1 >> 24] ^ te1[(s2 >> 16) & 0xFFu] ^ te2[(s3 >> 8) & 0xFFu] ^ te3[s0 & 0xFFu] ^ rk[37];
    t2 = te0[s2 >> 24] ^ te1[(s3 >> 16) & 0xFFu] ^ te2[(s0 >> 8) & 0xFFu] ^ te3[s1 & 0xFFu] ^ rk[38];
    t3 = te0[s3 >> 24] ^ te1[(s0 >> 16) & 0xFFu] ^ te2[(s1 >> 8) & 0xFFu] ^ te3[s2 & 0xFFu] ^ rk[39];

    // Round 10 (SubBytes + ShiftRows + AddRoundKey, no MixColumns)
    s0 = ((uint32_t)kAesSbox[t0 >> 24] << 24) | ((uint32_t)kAesSbox[(t1 >> 16) & 0xFFu] << 16) |
         ((uint32_t)kAesSbox[(t2 >> 8) & 0xFFu] << 8) | (uint32_t)kAesSbox[t3 & 0xFFu];
    s1 = ((uint32_t)kAesSbox[t1 >> 24] << 24) | ((uint32_t)kAesSbox[(t2 >> 16) & 0xFFu] << 16) |
         ((uint32_t)kAesSbox[(t3 >> 8) & 0xFFu] << 8) | (uint32_t)kAesSbox[t0 & 0xFFu];
    s2 = ((uint32_t)kAesSbox[t2 >> 24] << 24) | ((uint32_t)kAesSbox[(t3 >> 16) & 0xFFu] << 16) |
         ((uint32_t)kAesSbox[(t0 >> 8) & 0xFFu] << 8) | (uint32_t)kAesSbox[t1 & 0xFFu];
    s3 = ((uint32_t)kAesSbox[t3 >> 24] << 24) | ((uint32_t)kAesSbox[(t0 >> 16) & 0xFFu] << 16) |
         ((uint32_t)kAesSbox[(t1 >> 8) & 0xFFu] << 8) | (uint32_t)kAesSbox[t2 & 0xFFu];

    aes_st_be32(out +  0, s0 ^ rk[40]);
    aes_st_be32(out +  4, s1 ^ rk[41]);
    aes_st_be32(out +  8, s2 ^ rk[42]);
    aes_st_be32(out + 12, s3 ^ rk[43]);
}

static __attribute__((noinline)) void
aes128_encrypt_block_rkw(const uint32_t rk[44], const uint8_t in[16], uint8_t out[16]) {
    aes128_init_tables();
    aes128_encrypt_block_rkw_inited(rk, in, out);
}

static void aes128_encrypt_block(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16]) {
    uint32_t rkw[44];
    aes128_unpack_rk(rk, rkw);
    aes128_encrypt_block_rkw(rkw, in, out);
}

static void aes128_decrypt_block(const uint8_t rk[176], const uint8_t in[16], uint8_t out[16]) {
    uint8_t s[16], t[16];
    for (int i = 0; i < 16; i++) s[i] = (uint8_t)(in[i] ^ rk[160 + i]);

    for (int round = 9; round >= 0; round--) {
        const uint8_t *k = rk + round * 16;
        // InvShiftRows + InvSubBytes
        t[0]  = kAesInvSbox[s[0]];  t[1]  = kAesInvSbox[s[13]]; t[2]  = kAesInvSbox[s[10]]; t[3]  = kAesInvSbox[s[7]];
        t[4]  = kAesInvSbox[s[4]];  t[5]  = kAesInvSbox[s[1]];  t[6]  = kAesInvSbox[s[14]]; t[7]  = kAesInvSbox[s[11]];
        t[8]  = kAesInvSbox[s[8]];  t[9]  = kAesInvSbox[s[5]];  t[10] = kAesInvSbox[s[2]];  t[11] = kAesInvSbox[s[15]];
        t[12] = kAesInvSbox[s[12]]; t[13] = kAesInvSbox[s[9]];  t[14] = kAesInvSbox[s[6]];  t[15] = kAesInvSbox[s[3]];

        for (int i = 0; i < 16; i++) t[i] ^= k[i];

        if (round > 0) {
            // Standard Rijndael InvMixColumns decomposition:
            // InvMixColumns(a) == MixColumns(a0^u, a1^v, a2^u, a3^v) where u=4*(a0^a2), v=4*(a1^a3).
            for (int col = 0; col < 16; col += 4) {
                uint8_t a0 = t[col], a1 = t[col + 1], a2 = t[col + 2], a3 = t[col + 3];
                uint8_t u = xtime(xtime((uint8_t)(a0 ^ a2)));
                uint8_t v = xtime(xtime((uint8_t)(a1 ^ a3)));
                a0 ^= u; a1 ^= v; a2 ^= u; a3 ^= v;
                uint8_t xr = (uint8_t)(a0 ^ a1 ^ a2 ^ a3);
                s[col + 0] = (uint8_t)(a0 ^ xr ^ xtime((uint8_t)(a0 ^ a1)));
                s[col + 1] = (uint8_t)(a1 ^ xr ^ xtime((uint8_t)(a1 ^ a2)));
                s[col + 2] = (uint8_t)(a2 ^ xr ^ xtime((uint8_t)(a2 ^ a3)));
                s[col + 3] = (uint8_t)(a3 ^ xr ^ xtime((uint8_t)(a3 ^ a0)));
            }
        } else {
            memcpy(out, t, 16);
        }
    }
}

// nn::crypto::detail::AesImpl<16>::Initialize(const void *key, size_t keySize, bool isEncrypt)
// Guest AesImpl<16> holds 11 x 16-byte round keys (176 bytes) at offset 0.
static void hle_aes128_init(Cpu *c) {
    uint64_t self = c->x[0];
    uint64_t key_ga = c->x[1];
    uint64_t key_sz = c->x[2];
    if (!self || !key_ga || key_sz < 16) return;
    uint8_t key[16];
    g_read(key, key_ga, 16);
    uint8_t rk[176];
    aes128_expand_key(key, rk);
    g_write(self, rk, 176);
}

// nn::crypto::detail::AesImpl<16>::~AesImpl()
static void hle_aes128_dtor(Cpu *c) {
    if (c->x[0]) g_zero(c->x[0], 176);
}

// nn::crypto::detail::AesImpl<16>::EncryptBlock(void *dst, size_t dstSize, const void *src, size_t srcSize) const
static void hle_aes128_encrypt_block(Cpu *c) {
    uint64_t self = c->x[0];
    uint64_t dst_ga = c->x[1];
    uint64_t src_ga = c->x[3];
    if (!self || !dst_ga || !src_ga) return;
    const uint8_t *rk = (const uint8_t *)g_cptr(self);
    uint8_t in[16], out[16];
    g_read(in, src_ga, 16);
    aes128_encrypt_block(rk, in, out);
    g_write(dst_ga, out, 16);
}

// nn::crypto::detail::AesImpl<16>::DecryptBlock(void *dst, size_t dstSize, const void *src, size_t srcSize) const
static void hle_aes128_decrypt_block(Cpu *c) {
    uint64_t self = c->x[0];
    uint64_t dst_ga = c->x[1];
    uint64_t src_ga = c->x[3];
    if (!self || !dst_ga || !src_ga) return;
    const uint8_t *rk = (const uint8_t *)g_cptr(self);
    uint8_t in[16], out[16];
    g_read(in, src_ga, 16);
    aes128_decrypt_block(rk, in, out);
    g_write(dst_ga, out, 16);
}

static inline void ctr128_inc_be(uint8_t ctr[16]) {
    uint32_t lo = aes_ld_be32(ctr + 12) + 1u;
    aes_st_be32(ctr + 12, lo);
    if (__builtin_expect(lo == 0u, 0)) {
        uint32_t w2 = aes_ld_be32(ctr + 8) + 1u;
        aes_st_be32(ctr + 8, w2);
        if (w2 == 0u) {
            uint32_t w1 = aes_ld_be32(ctr + 4) + 1u;
            aes_st_be32(ctr + 4, w1);
            if (w1 == 0u) {
                uint32_t w0 = aes_ld_be32(ctr + 0) + 1u;
                aes_st_be32(ctr + 0, w0);
            }
        }
    }
}

static inline void ctr128_add_u64_be(uint8_t ctr[16], uint64_t add) {
    uint32_t carry = 0;
    for (int i = 15; i >= 8; i--) {
        uint32_t sum = (uint32_t)ctr[i] + (uint32_t)(add & 0xFFu) + carry;
        ctr[i] = (uint8_t)sum;
        carry  = sum >> 8;
        add  >>= 8;
    }
    for (int i = 7; i >= 0 && carry; i--) {
        uint32_t sum = (uint32_t)ctr[i] + carry;
        ctr[i] = (uint8_t)sum;
        carry  = sum >> 8;
    }
}

static __attribute__((noinline)) void aes128_cbcmac_blocks(const uint32_t rkw[44], uint8_t mac[16],
                                                           const uint8_t *src, uint64_t nblocks) {
    if (nblocks == 0) return;
    aes128_init_tables();
    const int aligned4 = ((((uintptr_t)mac | (uintptr_t)src) & 3u) == 0u);
    uint8_t tmp[16] __attribute__((aligned(4)));
    for (uint64_t b = 0; b < nblocks; b++) {
        if (__builtin_expect(aligned4, 1)) {
            const uint8_t *m_al = (const uint8_t *)__builtin_assume_aligned(mac, 4);
            const uint8_t *s_al = (const uint8_t *)__builtin_assume_aligned(src, 4);
            uint32_t m0, m1, m2, m3, s0, s1, s2, s3;
            memcpy(&m0, m_al +  0, 4); memcpy(&s0, s_al +  0, 4);
            memcpy(&m1, m_al +  4, 4); memcpy(&s1, s_al +  4, 4);
            memcpy(&m2, m_al +  8, 4); memcpy(&s2, s_al +  8, 4);
            memcpy(&m3, m_al + 12, 4); memcpy(&s3, s_al + 12, 4);
            m0 ^= s0; m1 ^= s1; m2 ^= s2; m3 ^= s3;
            memcpy(tmp +  0, &m0, 4);
            memcpy(tmp +  4, &m1, 4);
            memcpy(tmp +  8, &m2, 4);
            memcpy(tmp + 12, &m3, 4);
        } else {
            for (int i = 0; i < 16; i++) {
                tmp[i] = (uint8_t)(mac[i] ^ src[i]);
            }
        }
        aes128_encrypt_block_rkw_inited(rkw, tmp, mac);
        src += 16;
    }
}

// nn::crypto::detail::CbcMacImpl::Update<nn::crypto::AesEncryptor<16>>(const void *data, size_t dataSize)
// Struct layout (verified against exefs/sdk 0x0500d810 / 0x050092e0 / 0x05009580):
//   +0x00: uint8_t m_Mac[16]
//   +0x10: uint8_t m_BufferedData[16]  (defers final full 16B block so CMAC MaskBufferedData works)
//   +0x20: size_t  m_BufferedDataSize  (0..16 inclusive)
//   +0x28: const AesEncryptor<16> *m_pCipher (176-byte expanded AES-128 round keys at +0)
//   +0x30: EncryptBlockFunction m_EncryptBlockFunc
//   +0x38: uint32_t m_State
void hle_cbcmac_aes128_update(Cpu *c) {
    uint64_t self    = c->x[0];
    uint64_t data_ga = c->x[1];
    uint64_t data_sz = c->x[2];
    if (!self || data_sz == 0) return;
    // Guard against hashing unmapped main .text (PlayReport / code-integrity check at 0x01000000..0x03211a60).
    if (data_ga < GUEST_LO || data_ga >= GUEST_HI || data_sz > GUEST_HI - data_ga) {
        LOG("[crypto] skipping CbcMac::Update over unmapped 0x%08llx len=0x%llx (lr=0x%08llx)\n",
            (unsigned long long)data_ga, (unsigned long long)data_sz, (unsigned long long)c->x[30]);
        return;
    }
    uint64_t cipher_ga = g_ld64(self + 0x28ull);
    if (!cipher_ga) return;

    uint8_t       *mac = (uint8_t *)g_ptr(self + 0x00ull);
    uint8_t       *buf = (uint8_t *)g_ptr(self + 0x10ull);
    uint64_t       bsz = g_ld64(self + 0x20ull);
    const uint8_t *rk  = (const uint8_t *)g_cptr(cipher_ga);
    const uint8_t *src = (const uint8_t *)g_cptr(data_ga);
    uint64_t       rem = data_sz;

    uint32_t rkw[44];
    bool     rkw_ready = false;

    if (bsz > 0 && bsz < 16) {
        uint64_t space = 16u - bsz;
        uint64_t take  = (rem < space) ? rem : space;
        memcpy(buf + bsz, src, (size_t)take);
        bsz += take;
        src += take;
        rem -= take;
    }

    if (rem >= 16) {
        if (bsz == 16) {
            if (!rkw_ready) { aes128_unpack_rk(rk, rkw); rkw_ready = true; }
            aes128_cbcmac_blocks(rkw, mac, buf, 1);
            bsz = 0;
        }
        uint64_t nblocks = rem >> 4;
        if (nblocks >= 2) {
            if (!rkw_ready) { aes128_unpack_rk(rk, rkw); rkw_ready = true; }
            uint64_t enc_blocks = nblocks - 1;
            aes128_cbcmac_blocks(rkw, mac, src, enc_blocks);
            src += enc_blocks * 16u;
        }
        // Keep the last full 16B block buffered until more data arrives or GetMac() is called.
        memcpy(buf, src, 16);
        bsz = 16;
        src += 16;
        rem &= 15u;
    }

    if (rem > 0) {
        if (bsz == 16) {
            if (!rkw_ready) { aes128_unpack_rk(rk, rkw); rkw_ready = true; }
            aes128_cbcmac_blocks(rkw, mac, buf, 1);
        }
        memcpy(buf, src, (size_t)rem);
        bsz = rem;
    }

    g_st64(self + 0x20ull, bsz);
}

// nn::crypto::detail::CbcMacImpl::ProcessBlocks<nn::crypto::AesEncryptor<16>>(const void *data, int numBlocks)
void hle_cbcmac_aes128_process_blocks(Cpu *c) {
    uint64_t self    = c->x[0];
    uint64_t data_ga = c->x[1];
    int32_t  nblk    = (int32_t)(uint32_t)c->x[2];
    if (!self || nblk <= 0) return;
    uint64_t bytes = (uint64_t)(uint32_t)nblk * 16ull;
    if (data_ga < GUEST_LO || data_ga >= GUEST_HI || bytes > GUEST_HI - data_ga) {
        LOG("[crypto] skipping CbcMac::ProcessBlocks over unmapped 0x%08llx nblk=%d (lr=0x%08llx)\n",
            (unsigned long long)data_ga, (int)nblk, (unsigned long long)c->x[30]);
        return;
    }
    uint64_t cipher_ga = g_ld64(self + 0x28ull);
    if (!cipher_ga) return;

    uint8_t       *mac = (uint8_t *)g_ptr(self + 0x00ull);
    uint8_t       *buf = (uint8_t *)g_ptr(self + 0x10ull);
    uint64_t       bsz = g_ld64(self + 0x20ull);
    const uint8_t *rk  = (const uint8_t *)g_cptr(cipher_ga);
    const uint8_t *src = (const uint8_t *)g_cptr(data_ga);

    uint32_t rkw[44];
    bool     rkw_ready = false;

    if (bsz == 16) {
        aes128_unpack_rk(rk, rkw);
        rkw_ready = true;
        aes128_cbcmac_blocks(rkw, mac, buf, 1);
    }
    if (nblk >= 2) {
        if (!rkw_ready) { aes128_unpack_rk(rk, rkw); rkw_ready = true; }
        uint64_t enc_blocks = (uint64_t)(uint32_t)(nblk - 1);
        aes128_cbcmac_blocks(rkw, mac, src, enc_blocks);
        src += enc_blocks * 16u;
    }
    memcpy(buf, src, 16);
    g_st64(self + 0x20ull, 16ull);
}

static __attribute__((noinline)) void
aes128_ctr_xor_stream(const uint32_t rkw[44], uint8_t ctr[16], uint8_t buf[16],
                      uint64_t bof, uint8_t *dst, const uint8_t *src, uint64_t rem) {
    if (bof > 0 && bof < 16) {
        uint64_t n = 16u - bof;
        if (n > rem) n = rem;
        for (uint64_t i = 0; i < n; i++) {
            dst[i] = (uint8_t)(src[i] ^ buf[bof + i]);
        }
        src += n;
        dst += n;
        rem -= n;
    }
    if (rem == 0) return;

    aes128_init_tables();

    uint8_t ks[16] __attribute__((aligned(4)));
    const int aligned4 = ((((uintptr_t)src | (uintptr_t)dst) & 3u) == 0u);
    while (rem >= 16) {
        aes128_encrypt_block_rkw_inited(rkw, ctr, ks);
        ctr128_inc_be(ctr);
        if (__builtin_expect(aligned4, 1)) {
            const uint8_t *s_al = (const uint8_t *)__builtin_assume_aligned(src, 4);
            uint8_t       *d_al = (uint8_t *)__builtin_assume_aligned(dst, 4);
            uint32_t s0, s1, s2, s3, k0, k1, k2, k3;
            memcpy(&s0, s_al +  0, 4); memcpy(&k0, ks +  0, 4);
            memcpy(&s1, s_al +  4, 4); memcpy(&k1, ks +  4, 4);
            memcpy(&s2, s_al +  8, 4); memcpy(&k2, ks +  8, 4);
            memcpy(&s3, s_al + 12, 4); memcpy(&k3, ks + 12, 4);
            s0 ^= k0; s1 ^= k1; s2 ^= k2; s3 ^= k3;
            memcpy(d_al +  0, &s0, 4);
            memcpy(d_al +  4, &s1, 4);
            memcpy(d_al +  8, &s2, 4);
            memcpy(d_al + 12, &s3, 4);
        } else {
            for (int i = 0; i < 16; i++) {
                dst[i] = (uint8_t)(src[i] ^ ks[i]);
            }
        }
        src += 16;
        dst += 16;
        rem -= 16;
    }
    if (rem > 0) {
        aes128_encrypt_block_rkw_inited(rkw, ctr, buf);
        for (uint64_t i = 0; i < rem; i++) {
            dst[i] = (uint8_t)(src[i] ^ buf[i]);
        }
    }
}

// nn::crypto::DecryptAes128Ctr / EncryptAes128Ctr
// (void *dst, size_t dstSize, const void *key, size_t keySize, const void *iv, size_t ivSize,
//  const void *src, size_t srcSize) -> size_t
void hle_aes128_ctr_oneshot(Cpu *c) {
    uint64_t dst_ga = c->x[0];
    uint64_t key_ga = c->x[2];
    uint64_t key_sz = c->x[3];
    uint64_t iv_ga  = c->x[4];
    uint64_t iv_sz  = c->x[5];
    uint64_t src_ga = c->x[6];
    uint64_t src_sz = c->x[7];
    c->x[0] = src_sz;
    if (!dst_ga || !key_ga || !iv_ga || !src_ga || key_sz < 16 || src_sz == 0) return;

    uint8_t key[16], rk[176], ctr[16], buf[16];
    uint32_t rkw[44];
    g_read(key, key_ga, 16);
    aes128_expand_key(key, rk);
    aes128_unpack_rk(rk, rkw);

    memset(ctr, 0, sizeof(ctr));
    size_t iv_copy = (iv_sz > 16) ? 16u : (size_t)iv_sz;
    if (iv_copy) g_read(ctr, iv_ga, iv_copy);

    aes128_ctr_xor_stream(rkw, ctr, buf, 0, (uint8_t *)g_ptr(dst_ga), (const uint8_t *)g_cptr(src_ga), src_sz);
}

// Zero-in-place-ciphertext streaming AES-128-CTR for SaveDataFile writes (main 0x01f29600):
// Guest 0x01f29740 calls EncryptAes128CtrPartial(dst=shadow, ..., srcOffset=0, src=shadow) [lr=0x01f29744],
// then 0x01f29758 calls SaveDataFile::write -> IFile::Write(shadow + off, chunk_sz) [fs_wiiu.c],
// then 0x01f2979c unconditionally calls DecryptAes128CtrPartial(dst=shadow, ..., src=shadow) [lr=0x01f297a0].
// Keeping shadow plaintext in guest RAM and streaming AES-CTR directly into IFile::Write's buffer
// eliminates live-RAM ciphertext exposure (zero SaveData hash corruption hazard) and halves AES CPU cost!
typedef struct SaveStreamCrypt {
    volatile int active;
    uint32_t     tid;
    uint64_t     buf_ga;
    uint64_t     buf_sz;
    uint32_t     rkw[44];
    uint8_t      iv[16];
} SaveStreamCrypt;

static SaveStreamCrypt s_save_stream_crypt;

int save_stream_crypt_read(uint8_t *dst, uint64_t src_ga, size_t len) {
    if (!s_save_stream_crypt.active) return 0;
    if (s_save_stream_crypt.tid != kernel_current_thread_handle()) return 0;
    uint64_t base = s_save_stream_crypt.buf_ga;
    uint64_t bsz  = s_save_stream_crypt.buf_sz;
    if (src_ga < base || (uint64_t)len > bsz || (src_ga - base) > (bsz - (uint64_t)len)) {
        return 0;
    }
    if (len == 0) return 1;

    uint64_t byte_off  = src_ga - base;
    uint64_t block_off = byte_off >> 4;
    uint64_t intra_off = byte_off & 0xFull;

    uint8_t ctr[16], buf[16];
    memcpy(ctr, s_save_stream_crypt.iv, 16);
    if (block_off != 0) ctr128_add_u64_be(ctr, block_off);

    uint64_t bof = 0;
    if (intra_off != 0) {
        aes128_encrypt_block_rkw(s_save_stream_crypt.rkw, ctr, buf);
        ctr128_inc_be(ctr);
        bof = intra_off;
    }

    aes128_ctr_xor_stream(s_save_stream_crypt.rkw, ctr, buf, bof,
                          dst, (const uint8_t *)g_cptr(src_ga), (uint64_t)len);
    return 1;
}

int save_stream_crypt_query(uint64_t src_ga, size_t len, SaveCryptParams *out) {
    if (!s_save_stream_crypt.active) return 0;
    if (s_save_stream_crypt.tid != kernel_current_thread_handle()) return 0;
    uint64_t base = s_save_stream_crypt.buf_ga;
    uint64_t bsz  = s_save_stream_crypt.buf_sz;
    if (src_ga < base || (uint64_t)len > bsz || (src_ga - base) > (bsz - (uint64_t)len)) {
        return 0;
    }
    if (out) {
        aes128_init_tables();
        memcpy(out->rkw, s_save_stream_crypt.rkw, sizeof(out->rkw));
        memcpy(out->iv,  s_save_stream_crypt.iv,  sizeof(out->iv));
        out->base_byte_off = src_ga - base;
    }
    return 1;
}

void save_stream_crypt_apply(const SaveCryptParams *p, uint64_t rel_off,
                             uint8_t *dst, const uint8_t *src, size_t len) {
    if (!p || !dst || !src || len == 0) return;

    uint64_t byte_off  = p->base_byte_off + rel_off;
    uint64_t block_off = byte_off >> 4;
    uint64_t intra_off = byte_off & 0xFull;

    uint8_t ctr[16], buf[16];
    memcpy(ctr, p->iv, 16);
    if (block_off != 0) ctr128_add_u64_be(ctr, block_off);

    uint64_t bof = 0;
    if (intra_off != 0) {
        aes128_encrypt_block_rkw(p->rkw, ctr, buf);
        ctr128_inc_be(ctr);
        bof = intra_off;
    }

    aes128_ctr_xor_stream(p->rkw, ctr, buf, bof, dst, src, (uint64_t)len);
}

// nn::crypto::DecryptAes128CtrPartial / EncryptAes128CtrPartial
// (void *dst, size_t dstSize, const void *key, size_t keySize, const void *iv, size_t ivSize,
//  int64_t srcOffset, const void *src, size_t srcSize [sp+0]) -> size_t
// Verified bit-exact against exefs/sdk 0x050012f0 & 0x05001700.
void hle_aes128_ctr_partial(Cpu *c) {
    uint64_t dst_ga  = c->x[0];
    uint64_t key_ga  = c->x[2];
    uint64_t key_sz  = c->x[3];
    uint64_t iv_ga   = c->x[4];
    uint64_t iv_sz   = c->x[5];
    int64_t  src_off = (int64_t)c->x[6];
    uint64_t src_ga  = c->x[7];
    uint64_t src_sz  = g_ld64(c->sp);
    uint64_t lr      = c->x[30];
    c->x[0] = src_sz;

    if (lr == 0x01f297a0ull) {
        uint32_t tid = kernel_current_thread_handle();
        if (s_save_stream_crypt.active && s_save_stream_crypt.tid == tid) {
            int matched = (dst_ga == src_ga && src_ga == s_save_stream_crypt.buf_ga &&
                           src_sz == s_save_stream_crypt.buf_sz && src_off == 0);
            s_save_stream_crypt.active = 0;
            if (matched) return;
        }
    }

    if (!dst_ga || !key_ga || !iv_ga || !src_ga || key_sz < 16 || src_sz == 0) {
        if (lr == 0x01f29744ull && s_save_stream_crypt.active &&
            s_save_stream_crypt.tid == kernel_current_thread_handle()) {
            s_save_stream_crypt.active = 0;
        }
        return;
    }

    uint8_t key[16], rk[176], ctr[16], buf[16];
    uint32_t rkw[44];
    g_read(key, key_ga, 16);
    aes128_expand_key(key, rk);
    aes128_unpack_rk(rk, rkw);

    memset(ctr, 0, sizeof(ctr));
    size_t iv_copy = (iv_sz > 16) ? 16u : (size_t)iv_sz;
    if (iv_copy) g_read(ctr, iv_ga, iv_copy);

    if (lr == 0x01f29744ull) {
        uint32_t tid = kernel_current_thread_handle();
        if (dst_ga == src_ga && src_off == 0) {
            if (!s_save_stream_crypt.active || s_save_stream_crypt.tid == tid) {
                s_save_stream_crypt.active = 0;
                s_save_stream_crypt.tid    = tid;
                s_save_stream_crypt.buf_ga = src_ga;
                s_save_stream_crypt.buf_sz = src_sz;
                memcpy(s_save_stream_crypt.rkw, rkw, sizeof(rkw));
                memcpy(s_save_stream_crypt.iv,  ctr, sizeof(ctr));
                s_save_stream_crypt.active = 1;
                return;
            }
        } else if (s_save_stream_crypt.active && s_save_stream_crypt.tid == tid) {
            s_save_stream_crypt.active = 0;
        }
    }

    uint64_t bof = 0;
    if (src_off >= 0) {
        uint64_t block_off = (uint64_t)src_off >> 4;
        uint64_t byte_off  = (uint64_t)src_off & 0xFull;
        if (block_off != 0) ctr128_add_u64_be(ctr, block_off);
        if (byte_off != 0) {
            aes128_encrypt_block_rkw(rkw, ctr, buf);
            ctr128_inc_be(ctr);
            bof = byte_off;
        }
    }

    aes128_ctr_xor_stream(rkw, ctr, buf, bof, (uint8_t *)g_ptr(dst_ga), (const uint8_t *)g_cptr(src_ga), src_sz);
}

// nn::crypto::detail::CtrModeImpl<AesEncryptor<16>>::ProcessBlocks(uint8_t *dst, const uint8_t *src, int numBlocks)
// Struct layout (verified from sdk 0x05000d00 / 0x0500dd10 / 0x05000ba0):
//   +0x00: const AesEncryptor<16> *m_pCipher (176-byte expanded AES-128 round keys at +0)
//   +0x08: uint8_t m_Counter[16] (big-endian 128-bit counter)
//   +0x18: uint8_t m_CounterBuffer[16]
//   +0x28: size_t  m_BufferedBytes (0..15)
void hle_aes128_ctr_process_blocks(Cpu *c) {
    uint64_t self   = c->x[0];
    uint64_t dst_ga = c->x[1];
    uint64_t src_ga = c->x[2];
    int32_t  nblk   = (int32_t)(uint32_t)c->x[3];
    if (!self || !dst_ga || !src_ga || nblk <= 0) return;
    uint64_t cipher_ga = g_ld64(self);
    if (!cipher_ga) return;
    const uint8_t *rk  = (const uint8_t *)g_cptr(cipher_ga);
    uint8_t       *ctr = (uint8_t *)g_ptr(self + 0x08ull);
    uint8_t       *dst = (uint8_t *)g_ptr(dst_ga);
    const uint8_t *src = (const uint8_t *)g_cptr(src_ga);
    uint32_t rkw[44];
    aes128_unpack_rk(rk, rkw);
    uint8_t dummy_buf[16];
    aes128_ctr_xor_stream(rkw, ctr, dummy_buf, 0, dst, src, (uint64_t)(uint32_t)nblk * 16ull);
}

// nn::crypto::detail::CtrModeImpl<AesEncryptor<16>>::Update(void *dst, size_t dstSize, const void *src, size_t srcSize)
void hle_aes128_ctr_update(Cpu *c) {
    uint64_t self   = c->x[0];
    uint64_t dst_ga = c->x[1];
    uint64_t src_ga = c->x[3];
    uint64_t src_sz = c->x[4];
    c->x[0] = src_sz;
    if (!self || !dst_ga || !src_ga || src_sz == 0) return;
    uint64_t cipher_ga = g_ld64(self);
    if (!cipher_ga) return;
    const uint8_t *rk  = (const uint8_t *)g_cptr(cipher_ga);
    uint8_t       *ctr = (uint8_t *)g_ptr(self + 0x08ull);
    uint8_t       *buf = (uint8_t *)g_ptr(self + 0x18ull);
    uint64_t       bof = g_ld64(self + 0x28ull);
    uint8_t       *dst = (uint8_t *)g_ptr(dst_ga);
    const uint8_t *src = (const uint8_t *)g_cptr(src_ga);
    uint64_t       rem = src_sz;

    if (bof > 0 && bof < 16) {
        uint64_t n = 16 - bof;
        if (n > rem) n = rem;
        for (uint64_t i = 0; i < n; i++) {
            dst[i] = (uint8_t)(src[i] ^ buf[bof + i]);
        }
        src += n;
        dst += n;
        rem -= n;
        bof += n;
        if (bof == 16) bof = 0;
        g_st64(self + 0x28ull, bof);
    }

    if (rem > 0) {
        uint32_t rkw[44];
        aes128_unpack_rk(rk, rkw);
        uint64_t full = rem & ~15ull;
        if (full > 0) {
            aes128_ctr_xor_stream(rkw, ctr, buf, 0, dst, src, full);
            src += full;
            dst += full;
            rem -= full;
        }

        if (rem > 0) {
            aes128_encrypt_block_rkw(rkw, ctr, buf);
            ctr128_inc_be(ctr);
            for (uint64_t i = 0; i < rem; i++) {
                dst[i] = (uint8_t)(src[i] ^ buf[i]);
            }
            g_st64(self + 0x28ull, rem);
        }
    }
}

// ============================================================================
// 3b. Native MurmurHash3_x86_32 HLE (main 0x01025220 & 0x01025230)
//     Verified 100% bit-exact against ARM64 disassembly of 0x01025220..0x0102532c:
//       - 0x01025220: (const void *data [x0], uint32_t len [w1]) -> uint32_t [w0] (seed = 0)
//       - 0x01025230: (const void *data [x0], uint32_t len [w1], uint32_t seed [w2]) -> uint32_t [w0]
//     100% Big-Endian safe: uses le_ld32() for 4-byte LE guest words and unsigned byte loads for tail.
// ============================================================================
static inline uint32_t murmur3_rotl32(uint32_t x, unsigned r) {
    return (x << r) | (x >> (32u - r));
}

static uint32_t murmur3_x86_32_host(const uint8_t *data, uint32_t len, uint32_t seed) {
    const uint32_t c1 = 0xcc9e2d51u;
    const uint32_t c2 = 0x1b873593u;
    uint32_t h = seed;

    uint32_t nblocks = len >> 2;
    const uint8_t *p = data;
    for (uint32_t i = 0; i < nblocks; i++) {
        uint32_t k = le_ld32(p);
        p += 4;
        k *= c1;
        k = murmur3_rotl32(k, 15u);
        k *= c2;
        h ^= k;
        h = murmur3_rotl32(h, 13u);
        h = h * 5u + 0xe6546b64u;
    }

    uint32_t rem = len & 3u;
    if (rem != 0u) {
        uint32_t k1 = (uint32_t)p[0];
        if (rem >= 2u) k1 |= (uint32_t)p[1] << 8;
        if (rem >= 3u) k1 |= (uint32_t)p[2] << 16;
        k1 *= c1;
        k1 = murmur3_rotl32(k1, 15u);
        k1 *= c2;
        h ^= k1;
    }

    h ^= len;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

void hle_murmur3_32_seed0(Cpu *c) {
    uint64_t data_ga = c->x[0];
    uint32_t len     = (uint32_t)c->x[1];
    const uint8_t *p = (len != 0u) ? (const uint8_t *)g_cptr(data_ga) : NULL;
    c->x[0] = (uint64_t)murmur3_x86_32_host(p, len, 0u);
}

void hle_murmur3_32(Cpu *c) {
    uint64_t data_ga = c->x[0];
    uint32_t len     = (uint32_t)c->x[1];
    uint32_t seed    = (uint32_t)c->x[2];
    const uint8_t *p = (len != 0u) ? (const uint8_t *)g_cptr(data_ga) : NULL;
    c->x[0] = (uint64_t)murmur3_x86_32_host(p, len, seed);
}

// ============================================================================
// 4. Fast native PPC32 <math.h> HLE (eliminates ~12-15% of AcnhMain CPU spent
//    in recompiled sdk sinf/cosf/tanf/atan2f/powf/expf/logf; hot trig routines
//    use native PPC32 float minimax polynomials with <= 1-2 ULP accuracy and
//    zero libm double-precision fallback overhead!)
// ============================================================================
static inline void ret_f32(Cpu *c, float r) {
    uint32_t u;
    memcpy(&u, &r, 4);
    v_set32(&c->v[0], u);
}
static inline void ret_f64(Cpu *c, double r) {
    uint64_t u;
    memcpy(&u, &r, 8);
    v_set64(&c->v[0], u);
}

static inline float fast_qnan_f32(void) {
    uint32_t u = 0x7FC00000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static inline float fast_copysign_mag_f32(float mag, float sign_src) {
    uint32_t um, us;
    memcpy(&um, &mag, 4);
    memcpy(&us, &sign_src, 4);
    um = (um & 0x7FFFFFFFu) | (us & 0x80000000u);
    float r;
    memcpy(&r, &um, 4);
    return r;
}

static inline float fast_sqrtf_pos(float z) {
#ifdef __WIIU__
    // PPC750CL hardware frsqrte (5-bit est) + 3 double NR steps -> < 0.51 ULP, zero libm call!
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

// 86-bit Cody-Waite range reduction by pi/2 for |x| < 1048576.0f (|k| < 2^20):
// PIO2_HI has 33 exact mantissa bits so kd * PIO2_HI is bit-exact for all |k| < 2^20.
static inline int32_t fast_trig_reduce(float x, float *out_r) {
    const double INV_PIO2 =  6.36619772367581382e-01; // 2 / pi
    const double PIO2_HI  =  1.57079632673412561e+00; // 0x1.921fb54400000p+0
    const double PIO2_LO  =  6.07710050650619225e-11; // 0x1.0b4611a626331p-34
    double xd = (double)x;
    double fn = xd * INV_PIO2;
    int32_t k = (int32_t)((fn >= 0.0) ? (fn + 0.5) : (fn - 0.5));
    double kd = (double)k;
    double rd = (xd - kd * PIO2_HI) - kd * PIO2_LO;
    *out_r = (float)rd;
    return k;
}

// Degree-9 odd minimax sin(r) on [-pi/4, pi/4]: max rel err 5.2e-12 (< 1 ULP)
static inline float fast_sin_poly(float r, float r2) {
    const float S1 = -1.666666664e-01f;
    const float S2 =  8.333329309e-03f;
    const float S3 = -1.983931326e-04f;
    const float S4 =  2.718128930e-06f;
    float p = S1 + r2 * (S2 + r2 * (S3 + r2 * S4));
    return r + (r * r2) * p;
}

// Degree-10 even minimax cos(r) on [-pi/4, pi/4]: max rel err 1.2e-13 (< 1 ULP)
static inline float fast_cos_poly(float r2) {
    const float C1 =  4.166666662e-02f;
    const float C2 = -1.388888348e-03f;
    const float C3 =  2.479945481e-05f;
    const float C4 = -2.720535733e-07f;
    float p = C1 + r2 * (C2 + r2 * (C3 + r2 * C4));
    return (1.0f - 0.5f * r2) + (r2 * r2) * p;
}

// Degree-15 odd minimax tan(r) on [-pi/4, pi/4]: max rel err 1.3e-9 (<= 1 ULP on [-pi/4, pi/4])
// Single contiguous 28B .rodata array enables 1 base-pointer load + 7 offset lfs on PPC750!
static inline float fast_tan_poly(float r, float r2) {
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

// Degree-13 odd minimax asin(x) = x + x*z*R(z) for x in [0, 0.5], z = x^2 in [0, 0.25]:
// max rel err 2.8e-10 (< 1 ULP)
static inline float fast_asin_poly(float x, float z) {
    const float P0 =  1.666666001e-01f;
    const float P1 =  7.500503129e-02f;
    const float P2 =  4.451711503e-02f;
    const float P3 =  3.180671002e-02f;
    const float P4 =  1.444144626e-02f;
    const float P5 =  3.751350529e-02f;
    float p = P0 + z * (P1 + z * (P2 + z * (P3 + z * (P4 + z * P5))));
    return x + (x * z) * p;
}

static inline float fast_sinf(float x) {
    if (x == 0.0f) return x;
    if (__builtin_expect(fabsf(x) < 1048576.0f, 1)) {
        float r;
        int32_t k = fast_trig_reduce(x, &r);
        float r2 = r * r;
        float y = (k & 1) ? fast_cos_poly(r2) : fast_sin_poly(r, r2);
        return (k & 2) ? -y : y;
    }
    uint32_t ux;
    memcpy(&ux, &x, 4);
    if ((ux & 0x7F800000u) == 0x7F800000u) return fast_qnan_f32();
    return sinf(x);
}

static inline float fast_cosf(float x) {
    if (x == 0.0f) return 1.0f;
    if (__builtin_expect(fabsf(x) < 1048576.0f, 1)) {
        float r;
        int32_t k = fast_trig_reduce(x, &r);
        float r2 = r * r;
        float y = (k & 1) ? fast_sin_poly(r, r2) : fast_cos_poly(r2);
        return ((k + 1) & 2) ? -y : y;
    }
    uint32_t ux;
    memcpy(&ux, &x, 4);
    if ((ux & 0x7F800000u) == 0x7F800000u) return fast_qnan_f32();
    return cosf(x);
}

static inline void fast_sincosf(float x, float *out_s, float *out_c) {
    if (x == 0.0f) {
        *out_s = x;
        *out_c = 1.0f;
        return;
    }
    if (__builtin_expect(fabsf(x) < 1048576.0f, 1)) {
        float r;
        int32_t k = fast_trig_reduce(x, &r);
        float r2 = r * r;
        float sv = fast_sin_poly(r, r2);
        float cv = fast_cos_poly(r2);
        int32_t q = k & 3;
        if (q == 0) {
            *out_s =  sv; *out_c =  cv;
        } else if (q == 1) {
            *out_s =  cv; *out_c = -sv;
        } else if (q == 2) {
            *out_s = -sv; *out_c = -cv;
        } else {
            *out_s = -cv; *out_c =  sv;
        }
        return;
    }
    uint32_t ux;
    memcpy(&ux, &x, 4);
    if ((ux & 0x7F800000u) == 0x7F800000u) {
        float qn = fast_qnan_f32();
        *out_s = qn;
        *out_c = qn;
        return;
    }
    *out_s = sinf(x);
    *out_c = cosf(x);
}

static __attribute__((noinline)) float fast_tanf_large_cold(float x) {
    uint32_t ux;
    memcpy(&ux, &x, 4);
    if ((ux & 0x7F800000u) == 0x7F800000u) return fast_qnan_f32();
    return tanf(x);
}

static inline float fast_tanf(float x) {
    float ax = fabsf(x);
    // Pure float32 leaf fast path for |x| < pi/4 (e.g. camera FOV / small angles):
    // skips Cody-Waite double reduction, fctiwz stack round-trip, and fdivs!
    // Preserves +/-0.0f sign and subnormals with <= 1 ULP max error.
    if (__builtin_expect(ax < 0.7853981f, 1)) {
        return fast_tan_poly(x, x * x);
    }
    if (__builtin_expect(ax < 1048576.0f, 1)) {
        float r;
        int32_t k = fast_trig_reduce(x, &r);
        float y = fast_tan_poly(r, r * r);
        return (k & 1) ? (-1.0f / y) : y;
    }
    return fast_tanf_large_cold(x);
}

#ifdef hot0_fast_tanf
#undef hot0_fast_tanf
#endif
float hot0_fast_tanf(float x) {
    return fast_tanf(x);
}

float acnh_fast_tanf(float x) {
    return fast_tanf(x);
}

static inline float fast_asinf(float x) {
    float ax = fabsf(x);
    if (__builtin_expect(!(ax <= 1.0f), 0)) {
        return fast_qnan_f32();
    }
    if (ax <= 0.5f) {
        float y = fast_asin_poly(ax, ax * ax);
        return fast_copysign_mag_f32(y, x);
    }
    float z = 0.5f * (1.0f - ax);
    float s = (z > 0.0f) ? fast_sqrtf_pos(z) : 0.0f;
    float p = fast_asin_poly(s, z);
    float y = (float)(1.57079632679489661923 - 2.0 * (double)p);
    return fast_copysign_mag_f32(y, x);
}

static inline float fast_acosf(float x) {
    float ax = fabsf(x);
    if (__builtin_expect(!(ax <= 1.0f), 0)) {
        return fast_qnan_f32();
    }
    if (ax <= 0.5f) {
        float y = fast_asin_poly(ax, ax * ax);
        float sy = fast_copysign_mag_f32(y, x);
        return (float)(1.57079632679489661923 - (double)sy);
    }
    float z = 0.5f * (1.0f - ax);
    float s = (z > 0.0f) ? fast_sqrtf_pos(z) : 0.0f;
    float p = fast_asin_poly(s, z);
    if (x >= 0.0f) {
        return 2.0f * p;
    }
    return (float)(3.14159265358979323846 - 2.0 * (double)p);
}

#define MATH_F1(name, fn) static void hle_##name(Cpu *c) { ret_f32(c, fn(v_getf32(&c->v[0], 0))); }
#define MATH_F2(name, fn) static void hle_##name(Cpu *c) { ret_f32(c, fn(v_getf32(&c->v[0], 0), v_getf32(&c->v[1], 0))); }
#define MATH_D1(name, fn) static void hle_##name(Cpu *c) { ret_f64(c, fn(v_getf64(&c->v[0], 0))); }
#define MATH_D2(name, fn) static void hle_##name(Cpu *c) { ret_f64(c, fn(v_getf64(&c->v[0], 0), v_getf64(&c->v[1], 0))); }

MATH_F1(sinf,   fast_sinf)
MATH_F1(cosf,   fast_cosf)
MATH_F1(tanf,   fast_tanf)
MATH_F1(asinf,  fast_asinf)
MATH_F1(acosf,  fast_acosf)
MATH_F1(atanf,  atanf)
MATH_F2(atan2f, atan2f)
MATH_F1(sqrtf,  sqrtf)
MATH_F2(powf,   powf)
MATH_F1(expf,   expf)
MATH_F1(logf,   logf)
MATH_F2(fmodf,  fmodf)
MATH_F1(floorf, floorf)
MATH_F1(ceilf,  ceilf)

static void hle_sincosf(Cpu *c) {
    float x = v_getf32(&c->v[0], 0);
    float sv, cv;
    fast_sincosf(x, &sv, &cv);
    if (c->x[0]) g_stf32(c->x[0], sv);
    if (c->x[1]) g_stf32(c->x[1], cv);
}

MATH_D1(sin,   sin)
MATH_D1(cos,   cos)
MATH_D1(tan,   tan)
MATH_D1(asin,  asin)
MATH_D1(acos,  acos)
MATH_D1(atan,  atan)
MATH_D2(atan2, atan2)
MATH_D1(sqrt,  sqrt)
MATH_D2(pow,   pow)
MATH_D1(exp,   exp)
MATH_D1(log,   log)
MATH_D2(fmod,  fmod)
MATH_D1(floor, floor)
MATH_D1(ceil,  ceil)

// ============================================================================
// 5. Native AAPCS64 nn::util::{SNPrintf, VSNPrintf, TSNPrintf, TVSNPrintf} HLE
//    Eliminates sdk's char-by-char callback formatter at 0x0504dae0 (~1.0% self).
//    Verified against exefs/sdk:
//      - 0x0504e8c0: nn::util::VSNPrintf(char*, size_t, const char*, va_list)
//      - 0x0504e9a0: nn::util::SNPrintf(char*, size_t, const char*, ...)
//      - 0x0504eb70: nn::util::TVSNPrintf(char*, size_t, const char*, va_list)
//      - 0x0504ebe0: nn::util::TSNPrintf(char*, size_t, const char*, ...)
//    All 4 return the full would-be length (unclamped int32_t in w0), NUL-terminate
//    dst when dst_size > 0, and write nothing when dst_size == 0.
//    TSNPrintf / TVSNPrintf ("Tiny") skip float formatting (consume the arg from
//    va_list and emit the literal format specifier characters, matching 0x0504f830).
// ============================================================================
typedef struct {
    const Cpu *cpu;     // non-NULL for direct varargs (SNPrintf / TSNPrintf)
    int        gr_idx;  // next GP reg (3..8) for direct varargs
    int        vr_idx;  // next FP reg (0..8) for direct varargs
    uint64_t   stack;   // guest stack overflow pointer
    uint64_t   gr_top;  // guest va_list.__gr_top
    uint64_t   vr_top;  // guest va_list.__vr_top
    int32_t    gr_offs; // guest va_list.__gr_offs
    int32_t    vr_offs; // guest va_list.__vr_offs
} Aapcs64Va;

static inline uint64_t aapcs64_va_u64(Aapcs64Va *va) {
    if (va->cpu) {
        if (va->gr_idx < 8) {
            return va->cpu->x[va->gr_idx++];
        }
        uint64_t addr = va->stack;
        va->stack += 8ull;
        return guest_ptr_in_arena(addr, 8ull) ? g_ld64(addr) : 0ull;
    }
    int32_t offs = va->gr_offs;
    if (offs < 0) {
        int32_t next = offs + 8;
        va->gr_offs = next;
        if (next <= 0) {
            uint64_t addr = (uint64_t)((int64_t)va->gr_top + (int64_t)offs);
            return guest_ptr_in_arena(addr, 8ull) ? g_ld64(addr) : 0ull;
        }
    }
    uint64_t addr = va->stack;
    va->stack += 8ull;
    return guest_ptr_in_arena(addr, 8ull) ? g_ld64(addr) : 0ull;
}

static inline double aapcs64_va_f64(Aapcs64Va *va) {
    if (va->cpu) {
        if (va->vr_idx < 8) {
            return v_getf64(&va->cpu->v[va->vr_idx++], 0);
        }
        uint64_t addr = va->stack;
        va->stack += 8ull;
        return guest_ptr_in_arena(addr, 8ull) ? le_ldf64(g_cptr(addr)) : 0.0;
    }
    int32_t offs = va->vr_offs;
    if (offs < 0) {
        int32_t next = offs + 16;
        va->vr_offs = next;
        if (next <= 0) {
            uint64_t addr = (uint64_t)((int64_t)va->vr_top + (int64_t)offs);
            return guest_ptr_in_arena(addr, 8ull) ? le_ldf64(g_cptr(addr)) : 0.0;
        }
    }
    uint64_t addr = va->stack;
    va->stack += 8ull;
    return guest_ptr_in_arena(addr, 8ull) ? le_ldf64(g_cptr(addr)) : 0.0;
}

static inline void aapcs64_va_skip_float(Aapcs64Va *va, bool is_long_double) {
    if (va->cpu) {
        if (va->vr_idx < 8) {
            va->vr_idx++;
            return;
        }
        if (is_long_double) {
            va->stack = ((va->stack + 15ull) & ~15ull) + 16ull;
        } else {
            va->stack += 8ull;
        }
        return;
    }
    int32_t offs = va->vr_offs;
    if (offs < 0) {
        int32_t next = offs + 16;
        va->vr_offs = next;
        if (next <= 0) return;
    }
    if (is_long_double) {
        va->stack = ((va->stack + 15ull) & ~15ull) + 16ull;
    } else {
        va->stack += 8ull;
    }
}

static inline double nn_f128_to_f64(uint64_t lo, uint64_t hi) {
    uint64_t sign   = hi >> 63;
    uint32_t exp128 = (uint32_t)((hi >> 48) & 0x7FFFu);
    uint64_t fhi    = hi & 0x0000FFFFFFFFFFFFull;
    uint64_t bits;

    if (exp128 == 0x7FFFu) {
        uint64_t nan_bit = ((fhi | lo) != 0ull) ? (1ull << 51) : 0ull;
        bits = (sign << 63) | (0x7FFull << 52) | nan_bit;
    } else if (exp128 == 0u) {
        bits = sign << 63;
    } else {
        int exp64 = (int)exp128 - 16383 + 1023;
        if (exp64 >= 0x7FF) {
            bits = (sign << 63) | (0x7FFull << 52);
        } else if (exp64 <= 0) {
            if (exp64 <= -53) {
                bits = sign << 63;
            } else {
                uint64_t sig53 = (1ull << 52) | (fhi << 4) | (lo >> 60);
                unsigned sh = (unsigned)(1 - exp64);
                uint64_t mant = sig53 >> sh;
                uint64_t half = 1ull << (sh - 1u);
                uint64_t rem  = sig53 & ((1ull << sh) - 1ull);
                if (rem > half || (rem == half && (((lo & ((1ull << 60) - 1ull)) != 0ull) || (mant & 1ull)))) {
                    mant++;
                }
                bits = (sign << 63) | mant;
            }
        } else {
            uint64_t mant   = (fhi << 4) | (lo >> 60);
            uint64_t rbit   = (lo >> 59) & 1ull;
            uint64_t sticky = (lo & ((1ull << 59) - 1ull)) != 0ull;
            if (rbit && (sticky || (mant & 1ull))) {
                mant++;
                if (mant == (1ull << 52)) {
                    mant = 0ull;
                    exp64++;
                }
            }
            if (exp64 >= 0x7FF) {
                bits = (sign << 63) | (0x7FFull << 52);
            } else {
                bits = (sign << 63) | ((uint64_t)exp64 << 52) | mant;
            }
        }
    }
    double r;
    memcpy(&r, &bits, 8);
    return r;
}

static inline double aapcs64_va_f128_as_f64(Aapcs64Va *va) {
    uint64_t lo = 0ull, hi = 0ull;
    if (va->cpu) {
        if (va->vr_idx < 8) {
            lo = le_ld64(va->cpu->v[va->vr_idx].b + 0u);
            hi = le_ld64(va->cpu->v[va->vr_idx].b + 8u);
        } else {
            uint64_t addr = (va->stack + 15ull) & ~15ull;
            if (guest_ptr_in_arena(addr, 16ull)) {
                lo = g_ld64(addr);
                hi = g_ld64(addr + 8ull);
            }
        }
    } else {
        int32_t offs = va->vr_offs;
        if (offs < 0 && offs + 16 <= 0) {
            uint64_t addr = (uint64_t)((int64_t)va->vr_top + (int64_t)offs);
            if (guest_ptr_in_arena(addr, 16ull)) {
                lo = g_ld64(addr);
                hi = g_ld64(addr + 8ull);
            }
        } else {
            uint64_t addr = (va->stack + 15ull) & ~15ull;
            if (guest_ptr_in_arena(addr, 16ull)) {
                lo = g_ld64(addr);
                hi = g_ld64(addr + 8ull);
            }
        }
    }
    aapcs64_va_skip_float(va, true);
    return nn_f128_to_f64(lo, hi);
}

typedef struct {
    char   *dst;
    size_t  cap;   // writable bytes excluding NUL terminator
    size_t  pos;
    int32_t total;
} NnFmtOut;

static inline void nn_fmt_bytes(NnFmtOut *o, const char *s, size_t n) {
    o->total += (int32_t)n;
    if (o->pos < o->cap) {
        size_t avail = o->cap - o->pos;
        size_t take  = (n < avail) ? n : avail;
        if (take) {
            char *d = o->dst + o->pos;
            if (take <= 8u && ((uintptr_t)d + take <= (uintptr_t)s || (uintptr_t)s + take <= (uintptr_t)d)) {
                for (size_t i = 0; i < take; i++) d[i] = s[i];
            } else {
                memmove(d, s, take);
            }
            o->pos += take;
        }
    }
}

static inline void nn_fmt_char(NnFmtOut *o, char ch) {
    o->total += 1;
    if (o->pos < o->cap) {
        o->dst[o->pos++] = ch;
    }
}

static inline void nn_fmt_pad(NnFmtOut *o, char ch, int count) {
    if (count <= 0) return;
    o->total += count;
    if (o->pos < o->cap) {
        size_t avail = o->cap - o->pos;
        size_t take  = ((size_t)count < avail) ? (size_t)count : avail;
        if (take) {
            memset(o->dst + o->pos, (unsigned char)ch, take);
            o->pos += take;
        }
    }
}

enum {
    NN_F_ALT   = 1u << 0, // '#'
    NN_F_SPACE = 1u << 1, // ' '
    NN_F_PLUS  = 1u << 2, // '+'
    NN_F_LEFT  = 1u << 3, // '-'
    NN_F_ZERO  = 1u << 4, // '0'
};

// Lock-free stack-only IEEE-754 double decimal splitter (zero newlib _dtoa_r / __malloc_lock!)
static void nn_f64_split(double aval, uint8_t raw[18], int *out_exp10, bool *out_tail) {
    if (aval == 0.0) {
        memset(raw, 0, 18);
        *out_exp10 = 0;
        *out_tail  = false;
        return;
    }
    int exp10 = 0;
    double m = aval;
    if (m >= 1e256) { m *= 1e-256; exp10 += 256; }
    if (m >= 1e128) { m *= 1e-128; exp10 += 128; }
    if (m >= 1e64)  { m *= 1e-64;  exp10 += 64;  }
    if (m >= 1e32)  { m *= 1e-32;  exp10 += 32;  }
    if (m >= 1e16)  { m /= 1e16;   exp10 += 16;  }
    if (m >= 1e8)   { m /= 1e8;    exp10 += 8;   }
    if (m >= 1e4)   { m /= 1e4;    exp10 += 4;   }
    if (m >= 1e2)   { m /= 1e2;    exp10 += 2;   }
    if (m >= 1e1)   { m /= 1e1;    exp10 += 1;   }

    if (m < 1e-255) { m *= 1e256;  exp10 -= 256; }
    if (m < 1e-127) { m *= 1e128;  exp10 -= 128; }
    if (m < 1e-63)  { m *= 1e64;   exp10 -= 64;  }
    if (m < 1e-31)  { m *= 1e32;   exp10 -= 32;  }
    if (m < 1e-15)  { m *= 1e16;   exp10 -= 16;  }
    if (m < 1e-7)   { m *= 1e8;    exp10 -= 8;   }
    if (m < 1e-3)   { m *= 1e4;    exp10 -= 4;   }
    if (m < 1e-1)   { m *= 1e2;    exp10 -= 2;   }
    if (m < 1.0)    { m *= 1e1;    exp10 -= 1;   }
    if (m >= 10.0)  { m /= 10.0;   exp10 += 1;   }
    if (m < 1.0)    { m *= 10.0;   exp10 -= 1;   }

    double scaled_hi = m * 1e8;
    uint32_t hi9 = (uint32_t)scaled_hi;
    if (hi9 >= 1000000000u) {
        memset(raw, 0, 18);
        raw[0] = 1u;
        *out_exp10 = exp10 + 1;
        *out_tail  = false;
        return;
    }
    double rem1 = scaled_hi - (double)hi9;
    double scaled_lo = rem1 * 1e9;
    uint32_t lo9 = (uint32_t)scaled_lo;
    if (lo9 >= 1000000000u) lo9 = 999999999u;
    double rem2 = scaled_lo - (double)lo9;

    for (int i = 8; i >= 0; i--) {
        uint32_t q = hi9 / 10u;
        raw[i] = (uint8_t)(hi9 - q * 10u);
        hi9 = q;
    }
    for (int i = 17; i >= 9; i--) {
        uint32_t q = lo9 / 10u;
        raw[i] = (uint8_t)(lo9 - q * 10u);
        lo9 = q;
    }
    *out_exp10 = exp10;
    *out_tail  = (rem2 > 0.0);
}

static bool nn_f64_round(uint8_t raw[18], bool tail, int nd, int *exp10) {
    if (nd >= 18) return true;
    if (nd < 0) {
        memset(raw, 0, 18);
        return false;
    }
    if (nd == 0) {
        bool any_after = tail;
        for (int i = 1; i < 18 && !any_after; i++) {
            if (raw[i] != 0u) any_after = true;
        }
        bool up = (raw[0] > 5u) || (raw[0] == 5u && any_after);
        memset(raw, 0, 18);
        if (up) {
            raw[0] = 1u;
            (*exp10)++;
            return true;
        }
        return false;
    }
    bool any_after = tail;
    for (int i = nd + 1; i < 18 && !any_after; i++) {
        if (raw[i] != 0u) any_after = true;
    }
    bool up = (raw[nd] > 5u) || (raw[nd] == 5u && (any_after || ((raw[nd - 1] & 1u) != 0u)));
    for (int i = nd; i < 18; i++) raw[i] = 0u;
    if (up) {
        int i = nd - 1;
        while (i >= 0 && raw[i] == 9u) {
            raw[i] = 0u;
            i--;
        }
        if (i >= 0) {
            raw[i]++;
        } else {
            raw[0] = 1u;
            (*exp10)++;
        }
    }
    return true;
}

static void nn_fmt_float(NnFmtOut *out, double val, char spec, unsigned flags, int width, int prec) {
    uint64_t bits;
    memcpy(&bits, &val, 8);
    bool     neg   = (bits >> 63) != 0ull;
    uint32_t exp   = (uint32_t)((bits >> 52) & 0x7FFu);
    uint64_t frac  = bits & 0x000FFFFFFFFFFFFFull;
    bool     upper = (spec == 'F' || spec == 'E' || spec == 'G');
    char     lc    = upper ? (char)(spec + ('a' - 'A')) : spec;
    char     sign  = neg ? '-' : ((flags & NN_F_PLUS) ? '+' : ((flags & NN_F_SPACE) ? ' ' : 0));

    if (exp == 0x7FFu) {
        const char *tok = (frac != 0ull) ? (upper ? "NAN" : "nan") : (upper ? "INF" : "inf");
        int clen = (sign ? 1 : 0) + 3;
        int wpad = (width > clen) ? (width - clen) : 0;
        if (!(flags & NN_F_LEFT)) nn_fmt_pad(out, ' ', wpad);
        if (sign) nn_fmt_char(out, sign);
        nn_fmt_bytes(out, tok, 3u);
        if (flags & NN_F_LEFT) nn_fmt_pad(out, ' ', wpad);
        return;
    }

    if (flags & NN_F_LEFT) flags &= ~NN_F_ZERO;

    double aval = neg ? -val : val;
    int p = (prec < 0) ? 6 : prec;
    if (p > 200) p = 200;

    uint8_t raw[18];
    int     exp10 = 0;
    bool    tail  = false;
    nn_f64_split(aval, raw, &exp10, &tail);

    bool use_exp = false;
    int  frac_digits = p;
    if (lc == 'f') {
        use_exp = false;
        frac_digits = p;
        if (aval != 0.0) {
            if (!nn_f64_round(raw, tail, exp10 + 1 + frac_digits, &exp10)) {
                exp10 = 0;
            }
        }
    } else if (lc == 'e') {
        use_exp = true;
        frac_digits = p;
        if (aval != 0.0) {
            nn_f64_round(raw, tail, 1 + frac_digits, &exp10);
        }
    } else {
        // %g / %G
        int sig = (p == 0) ? 1 : p;
        if (aval != 0.0) {
            nn_f64_round(raw, tail, sig, &exp10);
        }
        if (aval != 0.0 && (exp10 < -4 || exp10 >= sig)) {
            use_exp = true;
            frac_digits = sig - 1;
        } else {
            use_exp = false;
            frac_digits = (aval == 0.0) ? (sig - 1) : (sig - 1 - exp10);
            if (frac_digits < 0) frac_digits = 0;
        }
        if (!(flags & NN_F_ALT)) {
            if (use_exp) {
                while (frac_digits > 0 && (frac_digits >= 18 || raw[frac_digits] == 0u)) {
                    frac_digits--;
                }
            } else if (aval == 0.0) {
                frac_digits = 0;
            } else {
                while (frac_digits > 0) {
                    int idx = exp10 + frac_digits;
                    if (idx < 0 || idx >= 18 || raw[idx] == 0u) frac_digits--;
                    else break;
                }
            }
        }
    }

    bool has_dot = (frac_digits > 0) || ((flags & NN_F_ALT) != 0u);

    if (use_exp) {
        char ebuf[8];
        int  elen = 0;
        ebuf[elen++] = upper ? 'E' : 'e';
        ebuf[elen++] = (exp10 < 0) ? '-' : '+';
        int aexp = (exp10 < 0) ? -exp10 : exp10;
        if (aexp >= 100) {
            int h = aexp / 100;
            aexp -= h * 100;
            ebuf[elen++] = (char)('0' + h);
        }
        int tens = aexp / 10;
        ebuf[elen++] = (char)('0' + tens);
        ebuf[elen++] = (char)('0' + (aexp - tens * 10));

        int clen = (sign ? 1 : 0) + 1 + (has_dot ? 1 : 0) + frac_digits + elen;
        int wpad = (width > clen) ? (width - clen) : 0;
        if (!(flags & NN_F_LEFT) && !(flags & NN_F_ZERO)) nn_fmt_pad(out, ' ', wpad);
        if (sign) nn_fmt_char(out, sign);
        if (!(flags & NN_F_LEFT) && (flags & NN_F_ZERO))  nn_fmt_pad(out, '0', wpad);

        nn_fmt_char(out, (char)('0' + raw[0]));
        if (has_dot) nn_fmt_char(out, '.');
        int fraw = (frac_digits < 17) ? frac_digits : 17;
        for (int i = 1; i <= fraw; i++) nn_fmt_char(out, (char)('0' + raw[i]));
        if (frac_digits > 17) nn_fmt_pad(out, '0', frac_digits - 17);
        nn_fmt_bytes(out, ebuf, (size_t)elen);
        if (flags & NN_F_LEFT) nn_fmt_pad(out, ' ', wpad);
        return;
    }

    int int_digits = (exp10 >= 0) ? (exp10 + 1) : 1;
    int clen = (sign ? 1 : 0) + int_digits + (has_dot ? 1 : 0) + frac_digits;
    int wpad = (width > clen) ? (width - clen) : 0;

    if (!(flags & NN_F_LEFT) && !(flags & NN_F_ZERO)) nn_fmt_pad(out, ' ', wpad);
    if (sign) nn_fmt_char(out, sign);
    if (!(flags & NN_F_LEFT) && (flags & NN_F_ZERO))  nn_fmt_pad(out, '0', wpad);

    if (exp10 < 0) {
        nn_fmt_char(out, '0');
    } else {
        int nraw = (int_digits < 18) ? int_digits : 18;
        for (int i = 0; i < nraw; i++) nn_fmt_char(out, (char)('0' + raw[i]));
        if (int_digits > 18) nn_fmt_pad(out, '0', int_digits - 18);
    }
    if (has_dot) nn_fmt_char(out, '.');
    if (frac_digits > 0) {
        int lz = (exp10 < -1) ? (-exp10 - 1) : 0;
        if (lz > frac_digits) lz = frac_digits;
        if (lz > 0) nn_fmt_pad(out, '0', lz);
        int rem_f  = frac_digits - lz;
        int rstart = (exp10 < -1) ? 0 : (exp10 + 1);
        while (rem_f > 0 && rstart < 18) {
            nn_fmt_char(out, (char)('0' + raw[rstart++]));
            rem_f--;
        }
        if (rem_f > 0) nn_fmt_pad(out, '0', rem_f);
    }
    if (flags & NN_F_LEFT) nn_fmt_pad(out, ' ', wpad);
}

static inline char *nn_util_resolve_dst(uint64_t buf_ga, uint64_t buf_sz, size_t *eff_sz) {
    if (!buf_ga || buf_sz == 0ull) {
        *eff_sz = 0u;
        return NULL;
    }
    uint64_t hi = guest_arena_hi();
    if (buf_ga < GUEST_LO || buf_ga >= hi) {
        *eff_sz = 0u;
        return NULL;
    }
    uint64_t avail = hi - buf_ga;
    uint64_t eff   = (buf_sz < avail) ? buf_sz : avail;
    if (eff > (uint64_t)SIZE_MAX) eff = (uint64_t)SIZE_MAX;
    *eff_sz = (size_t)eff;
    return (char *)g_ptr(buf_ga);
}

static int32_t nn_util_format_core(char *dst, size_t dst_size, const char *fmt,
                                   Aapcs64Va *va, bool allow_float) {
    NnFmtOut out;
    out.dst   = (dst && dst_size > 0u) ? dst : NULL;
    out.cap   = (out.dst) ? (dst_size - 1u) : 0u;
    out.pos   = 0u;
    out.total = 0;

    if (!fmt) {
        if (out.dst) out.dst[0] = '\0';
        return 0;
    }

    enum {
        L_NONE = 0,
        L_HH,
        L_H,
        L_L,
        L_LL,
        L_BIGL,
    };

    const char *p = fmt;
    while (*p) {
        if (*p != '%') {
            const char *start = p;
            do { p++; } while (*p && *p != '%');
            nn_fmt_bytes(&out, start, (size_t)(p - start));
            continue;
        }

        const char *spec_start = p++; // points to '%'
        unsigned flags = 0u;
        for (;;) {
            char ch = *p;
            if      (ch == '#') flags |= NN_F_ALT;
            else if (ch == ' ') flags |= NN_F_SPACE;
            else if (ch == '+') flags |= NN_F_PLUS;
            else if (ch == '-') flags |= NN_F_LEFT;
            else if (ch == '0') flags |= NN_F_ZERO;
            else break;
            p++;
        }

        int width = 0;
        if (*p == '*') {
            p++;
            int w = (int)(int32_t)aapcs64_va_u64(va);
            if (w < 0) {
                flags |= NN_F_LEFT;
                width = (w == INT_MIN) ? 0 : -w;
            } else {
                width = w;
            }
        } else {
            while (*p >= '0' && *p <= '9') {
                width = width * 10 + (*p - '0');
                p++;
            }
        }

        int prec = -1;
        if (*p == '.') {
            p++;
            if (*p == '*') {
                p++;
                int pr = (int)(int32_t)aapcs64_va_u64(va);
                prec = (pr < 0) ? -1 : pr;
            } else {
                prec = 0;
                while (*p >= '0' && *p <= '9') {
                    prec = prec * 10 + (*p - '0');
                    p++;
                }
            }
        }

        int len_mod = L_NONE;
        if (*p == 'h') {
            p++;
            if (*p == 'h') { p++; len_mod = L_HH; }
            else           { len_mod = L_H; }
        } else if (*p == 'l') {
            p++;
            if (*p == 'l') { p++; len_mod = L_LL; }
            else           { len_mod = L_L; }
        } else if (*p == 'j' || *p == 't' || *p == 'z') {
            p++;
            len_mod = L_LL;
        } else if (*p == 'L') {
            p++;
            len_mod = L_BIGL;
        }

        char spec = *p;
        if (spec == '\0') {
            nn_fmt_bytes(&out, spec_start, (size_t)(p - spec_start));
            break;
        }
        p++;

        if (spec == '%') {
            if (p == spec_start + 2) {
                nn_fmt_char(&out, '%');
            } else {
                p--;
                nn_fmt_bytes(&out, spec_start, (size_t)(p - spec_start));
            }
            continue;
        }

        if (spec == 'c' || spec == 'C') {
            if (prec >= 0) {
                p--;
                nn_fmt_bytes(&out, spec_start, (size_t)(p - spec_start));
                continue;
            }
            char ch = (char)(uint8_t)aapcs64_va_u64(va);
            int pad = (width > 1) ? (width - 1) : 0;
            if (!(flags & NN_F_LEFT)) nn_fmt_pad(&out, (flags & NN_F_ZERO) ? '0' : ' ', pad);
            nn_fmt_char(&out, ch);
            if (flags & NN_F_LEFT) nn_fmt_pad(&out, ' ', pad);
            continue;
        }

        if (spec == 's' || spec == 'S') {
            uint64_t str_ga = aapcs64_va_u64(va);
            if (len_mod == L_L) {
                // %ls: AArch64 32-bit wchar_t (UTF-32 LE) string matching sdk 0x0504dfbc..0x0504e720:
                // pad by wchar_t count, guard guest_ptr_in_arena, emit ASCII (wc <= 0x7Fu) only.
                const uint8_t *wp = (str_ga && guest_ptr_in_arena(str_ga, 4ull))
                                    ? (const uint8_t *)g_cptr(str_ga) : NULL;
                if (!wp) {
                    const char *ns = "(null)";
                    size_t slen = 6u;
                    if (prec >= 0 && (size_t)prec < slen) slen = (size_t)prec;
                    int pad = (width > (int)slen) ? (width - (int)slen) : 0;
                    if (!(flags & NN_F_LEFT)) nn_fmt_pad(&out, (flags & NN_F_ZERO) ? '0' : ' ', pad);
                    nn_fmt_bytes(&out, ns, slen);
                    if (flags & NN_F_LEFT) nn_fmt_pad(&out, ' ', pad);
                    continue;
                }
                size_t max_wchars = (size_t)((guest_arena_hi() - str_ga) >> 2);
                size_t limit = max_wchars;
                if (prec >= 0 && (size_t)prec < limit) limit = (size_t)prec;
                size_t nchars = 0u;
                while (nchars < limit) {
                    uint32_t wc = le_ld32(wp + nchars * 4u);
                    if (wc == 0u) break;
                    nchars++;
                }
                int pad = (width > (int)nchars) ? (width - (int)nchars) : 0;
                if (!(flags & NN_F_LEFT)) nn_fmt_pad(&out, (flags & NN_F_ZERO) ? '0' : ' ', pad);
                for (size_t i = 0; i < nchars; i++) {
                    uint32_t wc = le_ld32(wp + i * 4u);
                    if (wc <= 0x7Fu) {
                        nn_fmt_char(&out, (char)wc);
                    }
                }
                if (flags & NN_F_LEFT) nn_fmt_pad(&out, ' ', pad);
                continue;
            }
            const char *s;
            size_t max_chars;
            if (str_ga && guest_ptr_in_arena(str_ga, 1ull)) {
                s = (const char *)g_cptr(str_ga);
                max_chars = (size_t)(guest_arena_hi() - str_ga);
            } else {
                s = "(null)";
                max_chars = 6u;
            }
            size_t limit = max_chars;
            if (prec >= 0 && (size_t)prec < limit) limit = (size_t)prec;
            size_t slen = 0u;
            while (slen < limit && s[slen] != '\0') slen++;
            int pad = (width > (int)slen) ? (width - (int)slen) : 0;
            if (!(flags & NN_F_LEFT)) nn_fmt_pad(&out, (flags & NN_F_ZERO) ? '0' : ' ', pad);
            nn_fmt_bytes(&out, s, slen);
            if (flags & NN_F_LEFT) nn_fmt_pad(&out, ' ', pad);
            continue;
        }

        if (spec == 'f' || spec == 'F' || spec == 'e' || spec == 'E' ||
            spec == 'g' || spec == 'G') {
            if (!allow_float) {
                aapcs64_va_skip_float(va, len_mod == L_BIGL);
                p--;
                nn_fmt_bytes(&out, spec_start, (size_t)(p - spec_start));
                continue;
            }
            double val = (len_mod == L_BIGL) ? aapcs64_va_f128_as_f64(va) : aapcs64_va_f64(va);
            nn_fmt_float(&out, val, spec, flags, width, prec);
            continue;
        }

        // Integer & pointer conversions: d/D/i/I, u/U, o/O, x/X, p/P
        bool is_signed = false;
        bool upper     = false;
        unsigned base  = 0u;
        if      (spec == 'd' || spec == 'D' || spec == 'i' || spec == 'I') { is_signed = true;  base = 10u; }
        else if (spec == 'u' || spec == 'U')                               { is_signed = false; base = 10u; }
        else if (spec == 'o' || spec == 'O')                               { is_signed = false; base = 8u;  }
        else if (spec == 'x')                                              { is_signed = false; base = 16u; }
        else if (spec == 'X')                                              { is_signed = false; base = 16u; upper = true; }
        else if (spec == 'p' || spec == 'P') {
            is_signed = false;
            base      = 16u;
            upper     = (spec == 'P');
            len_mod   = L_LL;
            prec      = 16;
        } else {
            // Unknown specifier: match sdk (0x0504df68) by emitting literal up to bad char
            p--;
            nn_fmt_bytes(&out, spec_start, (size_t)(p - spec_start));
            continue;
        }

        if ((flags & NN_F_LEFT) || prec >= 0) {
            flags &= ~NN_F_ZERO;
        }

        uint64_t raw = aapcs64_va_u64(va);
        uint64_t uval;
        char sign = 0;
        if (is_signed) {
            int64_t sval;
            if      (len_mod == L_L || len_mod == L_LL) sval = (int64_t)raw;
            else if (len_mod == L_HH)                   sval = (int64_t)(int8_t)raw;
            else if (len_mod == L_H)                    sval = (int64_t)(int16_t)raw;
            else                                        sval = (int64_t)(int32_t)raw;
            if (sval < 0) {
                sign = '-';
                uval = (uint64_t)(-(sval + 1)) + 1ull;
            } else {
                uval = (uint64_t)sval;
                if (sval != 0 || prec != 0) {
                    if      (flags & NN_F_PLUS)  sign = '+';
                    else if (flags & NN_F_SPACE) sign = ' ';
                }
            }
        } else {
            if      (len_mod == L_L || len_mod == L_LL) uval = raw;
            else if (len_mod == L_HH)                   uval = (uint64_t)(uint8_t)raw;
            else if (len_mod == L_H)                    uval = (uint64_t)(uint16_t)raw;
            else                                        uval = (uint64_t)(uint32_t)raw;
        }

        bool orig_nonzero = (uval != 0ull);
        char rdigs[32];
        int ndigs = 0;
        if (!orig_nonzero) {
            if (prec != 0 || (base == 8u && (flags & NN_F_ALT))) {
                rdigs[ndigs++] = '0';
            }
        } else if (base == 16u) {
            const char *hex = upper ? "0123456789ABCDEF" : "0123456789abcdef";
            while (uval != 0ull) {
                rdigs[ndigs++] = hex[uval & 0xFu];
                uval >>= 4;
            }
        } else if (base == 8u) {
            while (uval != 0ull) {
                rdigs[ndigs++] = (char)('0' + (uval & 7u));
                uval >>= 3;
            }
        } else {
            // Fast 32-bit path avoids slow 64-bit software division on PPC32 Espresso
            if (uval <= 0xFFFFFFFFull) {
                uint32_t v32 = (uint32_t)uval;
                while (v32 != 0u) {
                    uint32_t q = v32 / 10u;
                    rdigs[ndigs++] = (char)('0' + (v32 - q * 10u));
                    v32 = q;
                }
            } else {
                while (uval != 0ull) {
                    uint64_t q = uval / 10ull;
                    rdigs[ndigs++] = (char)('0' + (uint32_t)(uval - q * 10ull));
                    uval = q;
                }
            }
        }

        int zpad = (prec > ndigs) ? (prec - ndigs) : 0;
        char prefix[2];
        int plen = 0;
        if (flags & NN_F_ALT) {
            if (base == 16u && orig_nonzero) {
                prefix[0] = '0';
                prefix[1] = upper ? 'X' : 'x';
                plen = 2;
            } else if (base == 8u && zpad == 0 && ndigs > 0 && rdigs[ndigs - 1] != '0') {
                prefix[0] = '0';
                plen = 1;
            }
        }

        int content_len = (sign ? 1 : 0) + plen + zpad + ndigs;
        int wpad = (width > content_len) ? (width - content_len) : 0;

        if (!(flags & NN_F_LEFT) && !(flags & NN_F_ZERO)) nn_fmt_pad(&out, ' ', wpad);
        if (sign) nn_fmt_char(&out, sign);
        if (plen) nn_fmt_bytes(&out, prefix, (size_t)plen);
        if (!(flags & NN_F_LEFT) && (flags & NN_F_ZERO))  nn_fmt_pad(&out, '0', wpad);
        if (zpad) nn_fmt_pad(&out, '0', zpad);
        if (ndigs > 0) {
            char fdigs[32];
            for (int i = 0; i < ndigs; i++) fdigs[i] = rdigs[ndigs - 1 - i];
            nn_fmt_bytes(&out, fdigs, (size_t)ndigs);
        }
        if (flags & NN_F_LEFT) nn_fmt_pad(&out, ' ', wpad);
    }

    if (out.dst) out.dst[out.pos] = '\0';
    return out.total;
}

static void hle_nn_util_snprintf_impl(Cpu *c, bool allow_float) {
    uint64_t buf_ga = c->x[0];
    uint64_t buf_sz = c->x[1];
    uint64_t fmt_ga = c->x[2];
    size_t eff_sz = 0u;
    char *dst = nn_util_resolve_dst(buf_ga, buf_sz, &eff_sz);
    const char *fmt = (fmt_ga && guest_ptr_in_arena(fmt_ga, 1ull))
                      ? (const char *)g_cptr(fmt_ga) : NULL;

    Aapcs64Va va;
    va.cpu     = c;
    va.gr_idx  = 3;
    va.vr_idx  = 0;
    va.stack   = c->sp;
    va.gr_top  = 0;
    va.vr_top  = 0;
    va.gr_offs = 0;
    va.vr_offs = 0;

    int32_t ret = nn_util_format_core(dst, eff_sz, fmt, &va, allow_float);
    c->x[0] = (uint64_t)(uint32_t)ret;
}

static void hle_nn_util_vsnprintf_impl(Cpu *c, bool allow_float) {
    uint64_t buf_ga = c->x[0];
    uint64_t buf_sz = c->x[1];
    uint64_t fmt_ga = c->x[2];
    uint64_t ap_ga  = c->x[3];
    size_t eff_sz = 0u;
    char *dst = nn_util_resolve_dst(buf_ga, buf_sz, &eff_sz);
    const char *fmt = (fmt_ga && guest_ptr_in_arena(fmt_ga, 1ull))
                      ? (const char *)g_cptr(fmt_ga) : NULL;

    Aapcs64Va va;
    va.cpu    = NULL;
    va.gr_idx = 8;
    va.vr_idx = 8;
    if (ap_ga && guest_ptr_in_arena(ap_ga, 32ull)) {
        const uint8_t *ap = (const uint8_t *)g_cptr(ap_ga);
        va.stack   = le_ld64(ap + 0x00u);
        va.gr_top  = le_ld64(ap + 0x08u);
        va.vr_top  = le_ld64(ap + 0x10u);
        va.gr_offs = (int32_t)le_ld32(ap + 0x18u);
        va.vr_offs = (int32_t)le_ld32(ap + 0x1Cu);
    } else {
        va.stack   = 0;
        va.gr_top  = 0;
        va.vr_top  = 0;
        va.gr_offs = 0;
        va.vr_offs = 0;
    }

    int32_t ret = nn_util_format_core(dst, eff_sz, fmt, &va, allow_float);
    c->x[0] = (uint64_t)(uint32_t)ret;
}

void hle_nn_util_snprintf(Cpu *c)   { hle_nn_util_snprintf_impl(c, true);  }
void hle_nn_util_vsnprintf(Cpu *c)  { hle_nn_util_vsnprintf_impl(c, true); }
void hle_nn_util_tsnprintf(Cpu *c)  { hle_nn_util_snprintf_impl(c, false); }
void hle_nn_util_tvsnprintf(Cpu *c) { hle_nn_util_vsnprintf_impl(c, false); }

// ============================================================================
// 5b. Native nn::util::VFormatString (0x0504da90) & FormatStringImpl (0x0504dae0)
//     Exact verified SDK signatures (exefs/sdk):
//       0x0504da90: void nn::util::VFormatString(cb, user_param, fmt, va_list *args)
//                   Copies 32-byte va_list by value (never mutates *args), constructs
//                   FormatContext { cb, user_param, 0x0504ecb0 }, calls 0x0504dae0.
//       0x0504dae0: void FormatStringImpl(FormatContext *ctx, const char *fmt, va_list *va)
//                   Called by all 8 SDK formatters (SNPrintf, VSNPrintf, VFormatString, ...).
//     Fast-path accelerates the 100% bit-exact verified specifier subset directly:
//       - When cb == 0x0504e930 (VSNPrintf/SNPrintf buffer sink): writes directly into
//         BufState { char *cur (+0), char *end (+8), int32_t total (+16) } with ZERO
//         char-by-char callback dispatches!
//       - When cb != 0x0504e930 (custom callback): emits bytes through cb(user_param, ptr, 1)
//         preserving exact SDK 1-byte callback semantics.
//     Any float (%f/%e/%g), %ls, %hh, '#', '*', unknown/truncated specifier, or overlapping
//     buffer cleanly falls back to original lifted dispatch_lookup(0x0504dae0ull) so edge cases
//     (including System_GrowUp USen->EUru mail migration) are 100% identical to stock SDK.
// ============================================================================
#define NN_UTIL_ADDR_VFORMAT_STRING      0x0504da90ull
#define NN_UTIL_ADDR_FORMAT_STRING_IMPL  0x0504dae0ull
#define NN_UTIL_ADDR_BUF_CALLBACK        0x0504e930ull
#define NN_UTIL_ADDR_FLOAT_CALLBACK      0x0504ecb0ull

static bool nn_util_fmt_is_fast_safe(const char *fmt, size_t max_len, size_t *out_len) {
    enum { FL_NONE = 0, FL_H, FL_L, FL_LL };
    const char *p = fmt;
    const char *lim = fmt + max_len;
    while (p < lim && *p != '\0') {
        if (*p != '%') {
            p++;
            continue;
        }
        p++;
        if (p >= lim) return false;
        if (*p == '%') {
            p++;
            continue;
        }
        // Flags: ONLY '-', '+', ' ', '0' (reject '#', '*')
        while (p < lim && (*p == '-' || *p == '+' || *p == ' ' || *p == '0')) p++;
        if (p >= lim) return false;
        // Width: optional decimal digits <= 1024 (reject '*')
        int width = 0;
        while (p < lim && *p >= '0' && *p <= '9') {
            width = width * 10 + (*p - '0');
            if (width > 1024) return false;
            p++;
        }
        if (p >= lim) return false;
        // Precision: optional '.' + digits <= 1024 (reject '.*')
        int prec = -1;
        if (*p == '.') {
            p++;
            if (p >= lim) return false;
            prec = 0;
            while (p < lim && *p >= '0' && *p <= '9') {
                prec = prec * 10 + (*p - '0');
                if (prec > 1024) return false;
                p++;
            }
            if (p >= lim) return false;
        }
        // Length modifier: none, 'h' (not 'hh'), 'l', 'll', 'j', 't', 'z' (not 'L')
        int lmod = FL_NONE;
        if (*p == 'h') {
            p++;
            if (p >= lim || *p == 'h') return false;
            lmod = FL_H;
        } else if (*p == 'l') {
            p++;
            if (p >= lim) return false;
            if (*p == 'l') { p++; lmod = FL_LL; }
            else           { lmod = FL_L; }
        } else if (*p == 'j' || *p == 't' || *p == 'z') {
            p++;
            lmod = FL_LL;
        } else if (*p == 'L') {
            return false;
        }
        if (p >= lim) return false;
        char spec = *p++;
        switch (spec) {
            case 'd': case 'D': case 'i': case 'I':
            case 'u': case 'U': case 'o': case 'O':
            case 'x': case 'X':
                break;
            case 'p': case 'P':
                if (lmod != FL_NONE) return false;
                break;
            case 's': case 'S':
                if (lmod != FL_NONE) return false;
                break;
            case 'c': case 'C':
                if (lmod != FL_NONE || prec >= 0) return false;
                break;
            default:
                return false;
        }
    }
    if (p >= lim) return false; // hit arena limit without NUL
    *out_len = (size_t)(p - fmt);
    return true;
}

typedef struct {
    bool     is_buf;
    // Direct BufState (cb == 0x0504e930)
    char    *dst;
    size_t   cap;         // writable bytes excluding NUL (end - cur - 1 when cur < end)
    size_t   pos;
    int32_t  total_delta;
    bool     has_room_nul; // cur < end (so *cur = '\0' whenever emitted_any)
    bool     emitted_any;
    // Custom callback sink (cb != 0x0504e930)
    Cpu     *cpu;
    uint64_t cb;
    uint64_t user_param;
    uint64_t ch_ga;
    uint64_t cb_lr;
} NnVfmtSink;

static inline void nn_vfmt_emit_bytes(NnVfmtSink *sk, const char *s, size_t n) {
    if (n == 0u) return;
    if (sk->is_buf) {
        sk->emitted_any = true;
        sk->total_delta += (int32_t)n;
        if (sk->pos < sk->cap) {
            size_t avail = sk->cap - sk->pos;
            size_t take  = (n < avail) ? n : avail;
            if (take) {
                char *d = sk->dst + sk->pos;
                if (take <= 8u && ((uintptr_t)d + take <= (uintptr_t)s || (uintptr_t)s + take <= (uintptr_t)d)) {
                    for (size_t i = 0; i < take; i++) d[i] = s[i];
                } else {
                    memmove(d, s, take);
                }
                sk->pos += take;
            }
        }
    } else {
        Cpu *c = sk->cpu;
        for (size_t i = 0; i < n; i++) {
            g_st8(sk->ch_ga, (uint8_t)s[i]);
            c->x[0] = sk->user_param;
            c->x[1] = sk->ch_ga;
            c->x[2] = 1ull;
            c->x[30] = sk->cb_lr;
            c->pc = sk->cb;
            rt_dispatch(c);
        }
    }
}

static inline void nn_vfmt_emit_char(NnVfmtSink *sk, char ch) {
    nn_vfmt_emit_bytes(sk, &ch, 1u);
}

static inline void nn_vfmt_emit_pad(NnVfmtSink *sk, char ch, int count) {
    if (count <= 0) return;
    if (sk->is_buf) {
        sk->emitted_any = true;
        sk->total_delta += count;
        if (sk->pos < sk->cap) {
            size_t avail = sk->cap - sk->pos;
            size_t take  = ((size_t)count < avail) ? (size_t)count : avail;
            if (take) {
                memset(sk->dst + sk->pos, (unsigned char)ch, take);
                sk->pos += take;
            }
        }
    } else {
        Cpu *c = sk->cpu;
        g_st8(sk->ch_ga, (uint8_t)ch);
        for (int i = 0; i < count; i++) {
            c->x[0] = sk->user_param;
            c->x[1] = sk->ch_ga;
            c->x[2] = 1ull;
            c->x[30] = sk->cb_lr;
            c->pc = sk->cb;
            rt_dispatch(c);
        }
    }
}

static void nn_util_vfmt_fast_run(NnVfmtSink *sk, const char *fmt, Aapcs64Va *va) {
    enum { FL_NONE = 0, FL_H, FL_L, FL_LL };
    const char *p = fmt;
    while (*p) {
        if (*p != '%') {
            const char *start = p;
            do { p++; } while (*p && *p != '%');
            nn_vfmt_emit_bytes(sk, start, (size_t)(p - start));
            continue;
        }
        p++; // skip '%'
        if (*p == '%') {
            p++;
            nn_vfmt_emit_char(sk, '%');
            continue;
        }
        unsigned flags = 0u;
        for (;;) {
            char ch = *p;
            if      (ch == ' ') flags |= NN_F_SPACE;
            else if (ch == '+') flags |= NN_F_PLUS;
            else if (ch == '-') flags |= NN_F_LEFT;
            else if (ch == '0') flags |= NN_F_ZERO;
            else break;
            p++;
        }
        int width = 0;
        while (*p >= '0' && *p <= '9') {
            width = width * 10 + (*p - '0');
            p++;
        }
        int prec = -1;
        if (*p == '.') {
            p++;
            prec = 0;
            while (*p >= '0' && *p <= '9') {
                prec = prec * 10 + (*p - '0');
                p++;
            }
        }
        int lmod = FL_NONE;
        if (*p == 'h') {
            p++;
            lmod = FL_H;
        } else if (*p == 'l') {
            p++;
            if (*p == 'l') { p++; lmod = FL_LL; }
            else           { lmod = FL_L; }
        } else if (*p == 'j' || *p == 't' || *p == 'z') {
            p++;
            lmod = FL_LL;
        }
        char spec = *p++;

        if (spec == 'c' || spec == 'C') {
            char ch = (char)(uint8_t)aapcs64_va_u64(va);
            int pad = (width > 1) ? (width - 1) : 0;
            if (!(flags & NN_F_LEFT)) nn_vfmt_emit_pad(sk, (flags & NN_F_ZERO) ? '0' : ' ', pad);
            nn_vfmt_emit_char(sk, ch);
            if (flags & NN_F_LEFT) nn_vfmt_emit_pad(sk, ' ', pad);
            continue;
        }

        if (spec == 's' || spec == 'S') {
            uint64_t str_ga = aapcs64_va_u64(va);
            const char *s;
            size_t max_chars;
            if (str_ga && guest_ptr_in_arena(str_ga, 1ull)) {
                s = (const char *)g_cptr(str_ga);
                max_chars = (size_t)(guest_arena_hi() - str_ga);
            } else {
                s = "(null)";
                max_chars = 6u;
            }
            size_t slen = 0u;
            if (prec != 0) {
                size_t limit = max_chars;
                if (prec > 0 && (size_t)prec < limit) limit = (size_t)prec;
                while (slen < limit && s[slen] != '\0') slen++;
            }
            int pad = (width > (int)slen) ? (width - (int)slen) : 0;
            if (!(flags & NN_F_LEFT)) {
                nn_vfmt_emit_pad(sk, (flags & NN_F_ZERO) ? '0' : ' ', pad);
                nn_vfmt_emit_bytes(sk, s, slen);
            } else {
                nn_vfmt_emit_bytes(sk, s, slen);
                nn_vfmt_emit_pad(sk, ' ', pad);
            }
            continue;
        }

        bool is_signed = false;
        bool upper     = false;
        unsigned base  = 10u;
        if      (spec == 'd' || spec == 'D' || spec == 'i' || spec == 'I') { is_signed = true;  base = 10u; }
        else if (spec == 'u' || spec == 'U')                               { is_signed = false; base = 10u; }
        else if (spec == 'o' || spec == 'O')                               { is_signed = false; base = 8u;  }
        else if (spec == 'x')                                              { is_signed = false; base = 16u; }
        else if (spec == 'X')                                              { is_signed = false; base = 16u; upper = true; }
        else { // 'p' or 'P'
            is_signed = false;
            base      = 16u;
            upper     = (spec == 'P');
            lmod      = FL_LL;
            prec      = 16;
        }

        if ((flags & NN_F_LEFT) || prec >= 0) {
            flags &= ~NN_F_ZERO;
        }
        int eff_prec = (prec < 0) ? 1 : prec;

        uint64_t raw = aapcs64_va_u64(va);
        uint64_t uval;
        char sign = 0;
        if (is_signed) {
            int64_t sval;
            if      (lmod == FL_L || lmod == FL_LL) sval = (int64_t)raw;
            else if (lmod == FL_H)                  sval = (int64_t)(int16_t)raw;
            else                                    sval = (int64_t)(int32_t)raw;
            if (sval < 0) {
                sign = '-';
                uval = (uint64_t)(-(sval + 1)) + 1ull;
            } else {
                uval = (uint64_t)sval;
                if (sval != 0 || eff_prec != 0) {
                    if      (flags & NN_F_PLUS)  sign = '+';
                    else if (flags & NN_F_SPACE) sign = ' ';
                }
            }
        } else {
            if      (lmod == FL_L || lmod == FL_LL) uval = raw;
            else if (lmod == FL_H)                  uval = (uint64_t)(uint16_t)raw;
            else                                    uval = (uint64_t)(uint32_t)raw;
        }

        char rdigs[32];
        int ndigs = 0;
        if (uval != 0ull) {
            if (base == 16u) {
                const char *hex = upper ? "0123456789ABCDEF" : "0123456789abcdef";
                while (uval != 0ull) {
                    rdigs[ndigs++] = hex[uval & 0xFu];
                    uval >>= 4;
                }
            } else if (base == 8u) {
                while (uval != 0ull) {
                    rdigs[ndigs++] = (char)('0' + (uval & 7u));
                    uval >>= 3;
                }
            } else if (uval <= 0xFFFFFFFFull) {
                uint32_t v32 = (uint32_t)uval;
                while (v32 != 0u) {
                    uint32_t q = v32 / 10u;
                    rdigs[ndigs++] = (char)('0' + (v32 - q * 10u));
                    v32 = q;
                }
            } else {
                while (uval != 0ull) {
                    uint64_t q = uval / 10ull;
                    rdigs[ndigs++] = (char)('0' + (uint32_t)(uval - q * 10ull));
                    uval = q;
                }
            }
        }

        int plen = sign ? 1 : 0;
        int zpad = eff_prec - ndigs;
        if (flags & NN_F_ZERO) {
            int w_z = width - ndigs - plen;
            if (zpad < w_z) zpad = w_z;
        }
        int zpad_pos = (zpad > 0) ? zpad : 0;
        int wpad = width - zpad_pos - (plen + ndigs);

        if (!(flags & NN_F_LEFT) && wpad > 0) nn_vfmt_emit_pad(sk, ' ', wpad);
        if (sign) nn_vfmt_emit_char(sk, sign);
        if (zpad_pos > 0) nn_vfmt_emit_pad(sk, '0', zpad_pos);
        if (ndigs > 0) {
            char fdigs[32];
            for (int i = 0; i < ndigs; i++) fdigs[i] = rdigs[ndigs - 1 - i];
            nn_vfmt_emit_bytes(sk, fdigs, (size_t)ndigs);
        }
        if ((flags & NN_F_LEFT) && wpad > 0) nn_vfmt_emit_pad(sk, ' ', wpad);
    }
}

static bool nn_util_try_fast_format(Cpu *c, uint64_t cb, uint64_t user_param,
                                    uint64_t fmt_ga, uint64_t ap_ga, bool writeback_va) {
    if (!cb || (cb & 3ull) != 0ull) return false;
    if (!fmt_ga || !guest_ptr_in_arena(fmt_ga, 1ull)) return false;
    if (!ap_ga || !guest_ptr_in_arena(ap_ga, 32ull)) return false;

    const char *fmt = (const char *)g_cptr(fmt_ga);
    size_t max_fmt = (size_t)(guest_arena_hi() - fmt_ga);
    size_t fmt_len = 0u;
    if (!nn_util_fmt_is_fast_safe(fmt, max_fmt, &fmt_len)) return false;

    Aapcs64Va va;
    va.cpu    = NULL;
    va.gr_idx = 8;
    va.vr_idx = 8;
    const uint8_t *ap = (const uint8_t *)g_cptr(ap_ga);
    va.stack   = le_ld64(ap + 0x00u);
    va.gr_top  = le_ld64(ap + 0x08u);
    va.vr_top  = le_ld64(ap + 0x10u);
    va.gr_offs = (int32_t)le_ld32(ap + 0x18u);
    va.vr_offs = (int32_t)le_ld32(ap + 0x1Cu);

    NnVfmtSink sk;
    memset(&sk, 0, sizeof(sk));

    if (cb == NN_UTIL_ADDR_BUF_CALLBACK) {
        if (!user_param || !guest_ptr_in_arena(user_param, 20ull)) return false;
        uint64_t cur   = g_ld64(user_param + 0x00ull);
        uint64_t end   = g_ld64(user_param + 0x08ull);
        int32_t  total = (int32_t)g_ld32(user_param + 0x10ull);
        if (cur > end) return false;
        if (cur < end) {
            if (!guest_ptr_in_arena(cur, 1ull) || end > guest_arena_hi()) return false;
            // Reject if output range overlaps fmt string (preserve exact char-by-char aliasing)
            uint64_t fmt_end = fmt_ga + (uint64_t)fmt_len + 1ull;
            if (cur < fmt_end && end > fmt_ga) return false;
            sk.dst          = (char *)g_ptr(cur);
            sk.cap          = (size_t)((end - cur) - 1ull);
            sk.has_room_nul = true;
        } else {
            sk.dst          = NULL;
            sk.cap          = 0u;
            sk.has_room_nul = false;
        }
        sk.is_buf = true;
        nn_util_vfmt_fast_run(&sk, fmt, &va);
        if (sk.emitted_any) {
            if (sk.has_room_nul) {
                sk.dst[sk.pos] = '\0';
                g_st64(user_param + 0x00ull, cur + (uint64_t)sk.pos);
            }
            g_st32(user_param + 0x10ull, (uint32_t)(total + sk.total_delta));
        }
    } else {
        // Custom callback path: reserve 16B on guest stack for 1-byte scratch, preserve SP & LR
        uint64_t orig_sp = c->sp;
        uint64_t orig_lr = c->x[30];
        if (orig_sp < GUEST_LO + 16ull || !guest_ptr_in_arena(orig_sp - 16ull, 16ull)) return false;
        uint64_t ch_ga = orig_sp - 16ull;
        c->sp         = ch_ga;
        sk.is_buf     = false;
        sk.cpu        = c;
        sk.cb         = cb;
        sk.user_param = user_param;
        sk.ch_ga      = ch_ga;
        sk.cb_lr      = 0x0504db54ull;
        nn_util_vfmt_fast_run(&sk, fmt, &va);
        c->sp    = orig_sp;
        c->x[30] = orig_lr;
    }

    if (writeback_va) {
        uint8_t *ap_w = (uint8_t *)g_ptr(ap_ga);
        le_st64(ap_w + 0x00u, va.stack);
        le_st32(ap_w + 0x18u, (uint32_t)va.gr_offs);
        le_st32(ap_w + 0x1Cu, (uint32_t)va.vr_offs);
    }
    return true;
}

void hle_nn_util_format_string_impl(Cpu *c) {
    uint64_t ctx_ga = c->x[0];
    uint64_t fmt_ga = c->x[1];
    uint64_t ap_ga  = c->x[2];
    if (ctx_ga && guest_ptr_in_arena(ctx_ga, 24ull)) {
        uint64_t cb         = g_ld64(ctx_ga + 0x00ull);
        uint64_t user_param = g_ld64(ctx_ga + 0x08ull);
        if (nn_util_try_fast_format(c, cb, user_param, fmt_ga, ap_ga, true)) {
            return;
        }
    }
    GuestFn orig = dispatch_lookup(NN_UTIL_ADDR_FORMAT_STRING_IMPL);
    if (orig) {
        c->pc = NN_UTIL_ADDR_FORMAT_STRING_IMPL;
        orig(c);
    }
}

void hle_nn_util_vformat_string(Cpu *c) {
    uint64_t cb         = c->x[0];
    uint64_t user_param = c->x[1];
    uint64_t fmt_ga     = c->x[2];
    uint64_t ap_ga      = c->x[3];
    if (nn_util_try_fast_format(c, cb, user_param, fmt_ga, ap_ga, false)) {
        return;
    }
    // Exact stock 0x0504da90 fallback: copy va_list + build FormatContext on stack, call 0x0504dae0
    GuestFn orig_impl = dispatch_lookup(NN_UTIL_ADDR_FORMAT_STRING_IMPL);
    if (orig_impl && ap_ga && guest_ptr_in_arena(ap_ga, 32ull) &&
        c->sp >= GUEST_LO + 0x80ull && guest_ptr_in_arena(c->sp - 0x80ull, 0x80ull)) {
        uint64_t orig_sp = c->sp;
        uint64_t orig_lr = c->x[30];
        uint64_t sp_new  = orig_sp - 0x80ull;
        uint64_t ctx_ga  = sp_new + 0x08ull;
        uint64_t va_copy = sp_new + 0x50ull;
        g_st64(ctx_ga + 0x00ull, cb);
        g_st64(ctx_ga + 0x08ull, user_param);
        g_st64(ctx_ga + 0x10ull, NN_UTIL_ADDR_FLOAT_CALLBACK);
        memcpy(g_ptr(va_copy), g_cptr(ap_ga), 32u);
        c->sp    = sp_new;
        c->x[0]  = ctx_ga;
        c->x[1]  = fmt_ga;
        c->x[2]  = va_copy;
        c->x[30] = 0x0504dad0ull;
        c->pc    = NN_UTIL_ADDR_FORMAT_STRING_IMPL;
        orig_impl(c);
        c->sp    = orig_sp;
        c->x[30] = orig_lr;
    }
}

void hle_libc_register(void) {
    // Pre-build 4 KiB AES-128 T-tables once single-threaded at boot
    aes128_init_tables();

    // C library
    hle_register("memcpy",  hle_memcpy);
    hle_register("memmove", hle_memmove);
    hle_register("memset",  hle_memset);
    hle_register("memcmp",  hle_memcmp);
    hle_register("bcmp",    hle_bcmp);
    hle_register("strlen",  hle_strlen);
    hle_register("strcmp",  hle_strcmp);
    hle_register("strncmp", hle_strncmp);
    hle_register("memchr",  hle_memchr);

    // Native <math.h> (fast-cached in per-thread dcache)
    hle_register("sinf",    hle_sinf);
    hle_register("cosf",    hle_cosf);
    hle_register("sincosf", hle_sincosf);
    hle_register("tanf",    hle_tanf);
    hle_register("asinf",   hle_asinf);
    hle_register("acosf",   hle_acosf);
    hle_register("atanf",   hle_atanf);
    hle_register("atan2f",  hle_atan2f);
    hle_register("sqrtf",   hle_sqrtf);
    hle_register("powf",    hle_powf);
    hle_register("expf",    hle_expf);
    hle_register("logf",    hle_logf);
    hle_register("fmodf",   hle_fmodf);
    hle_register("floorf",  hle_floorf);
    hle_register("ceilf",   hle_ceilf);
    hle_register("sin",     hle_sin);
    hle_register("cos",     hle_cos);
    hle_register("tan",     hle_tan);
    hle_register("asin",    hle_asin);
    hle_register("acos",    hle_acos);
    hle_register("atan",    hle_atan);
    hle_register("atan2",   hle_atan2);
    hle_register("sqrt",    hle_sqrt);
    hle_register("pow",     hle_pow);
    hle_register("exp",     hle_exp);
    hle_register("log",     hle_log);
    hle_register("fmod",    hle_fmod);
    hle_register("floor",   hle_floor);
    hle_register("ceil",    hle_ceil);

    // zlib (standard + Horizon SDK nnutilZlib_* aliases)
    hle_register("inflateInit_",           hle_inflateInit_);
    hle_register("inflateInit2_",          hle_inflateInit2_);
    hle_register("inflate",                hle_inflate);
    hle_register("inflateEnd",             hle_inflateEnd);
    hle_register("crc32",                  hle_crc32);
    hle_register("adler32",                hle_adler32);
    hle_register("nnutilZlib_inflateInit_",  hle_inflateInit_);
    hle_register("nnutilZlib_inflateInit2_", hle_inflateInit2_);
    hle_register("nnutilZlib_inflate",       hle_inflate);
    hle_register("nnutilZlib_inflateEnd",    hle_inflateEnd);
    hle_register("nnutilZlib_crc32",         hle_crc32);
    hle_register("nnutilZlib_adler32",       hle_adler32);

    // Fast native AES-128 block cipher, CBC-MAC & AES-128-CTR bulk/partial streams
    hle_register("_ZN2nn6crypto6detail7AesImplILm16EE10InitializeEPKvmb",       hle_aes128_init);
    hle_register("_ZN2nn6crypto6detail7AesImplILm16EED1Ev",                     hle_aes128_dtor);
    hle_register("_ZN2nn6crypto6detail7AesImplILm16EED2Ev",                     hle_aes128_dtor);
    hle_register("_ZNK2nn6crypto6detail7AesImplILm16EE12EncryptBlockEPvmPKvm",  hle_aes128_encrypt_block);
    hle_register("_ZNK2nn6crypto6detail7AesImplILm16EE12DecryptBlockEPvmPKvm",  hle_aes128_decrypt_block);
    hle_register("_ZN2nn6crypto6detail11CtrModeImplINS0_12AesEncryptorILm16EEEE6UpdateEPvmPKvm",        hle_aes128_ctr_update);
    hle_register("_ZN2nn6crypto6detail11CtrModeImplINS0_12AesEncryptorILm16EEEE13ProcessBlocksEPhPKhi", hle_aes128_ctr_process_blocks);
    hle_register("_ZN2nn6crypto6detail10CbcMacImpl6UpdateINS0_12AesEncryptorILm16EEEEEvPKvm",           hle_cbcmac_aes128_update);
    hle_register("_ZN2nn6crypto6detail10CbcMacImpl13ProcessBlocksINS0_12AesEncryptorILm16EEEEEvPKvi",   hle_cbcmac_aes128_process_blocks);
    hle_register("_ZN2nn6crypto16DecryptAes128CtrEPvmPKvmS3_mS3_m",                                    hle_aes128_ctr_oneshot);
    hle_register("_ZN2nn6crypto16EncryptAes128CtrEPvmPKvmS3_mS3_m",                                    hle_aes128_ctr_oneshot);
    hle_register("_ZN2nn6crypto23DecryptAes128CtrPartialEPvmPKvmS3_mlS3_m",                            hle_aes128_ctr_partial);
    hle_register("_ZN2nn6crypto23EncryptAes128CtrPartialEPvmPKvmS3_mlS3_m",                            hle_aes128_ctr_partial);
    hle_register("nncryptoDecryptAes128Ctr",                                                           hle_aes128_ctr_oneshot);
    hle_register("nncryptoEncryptAes128Ctr",                                                           hle_aes128_ctr_oneshot);
    hle_register("nncryptoDecryptAes128CtrPartial",                                                    hle_aes128_ctr_partial);
    hle_register("nncryptoEncryptAes128CtrPartial",                                                    hle_aes128_ctr_partial);

    // Disabled: subtle formatting/ABI mismatch in System_GrowUp USen->EUru mail migration
    // hle_register("_ZN2nn4util8SNPrintfEPcmPKcz",                                                       hle_nn_util_snprintf);
    // hle_register("_ZN2nn4util9VSNPrintfEPcmPKcSt9__va_list",                                           hle_nn_util_vsnprintf);
    // hle_register("_ZN2nn4util9TSNPrintfEPcmPKcz",                                                      hle_nn_util_tsnprintf);
    // hle_register("_ZN2nn4util10TVSNPrintfEPcmPKcSt9__va_list",                                         hle_nn_util_tvsnprintf);

    // Wave M (OTH-6): Safe fast-path for nn::util::VFormatString (0x0504da90) and
    // FormatStringImpl (0x0504dae0) with 100% stock SDK fallback on floats/%ls/%hh/#/*/aliasing.
    hle_register("_ZN2nn4util13VFormatStringEPFvmPKciEmS2_St9__va_list", hle_nn_util_vformat_string);
    hle_override(NN_UTIL_ADDR_VFORMAT_STRING,     hle_nn_util_vformat_string,     "nn::util::VFormatString");
    hle_override(NN_UTIL_ADDR_FORMAT_STRING_IMPL, hle_nn_util_format_string_impl, "nn::util::FormatStringImpl");
}
