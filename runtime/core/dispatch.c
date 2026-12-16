// Indirect call dispatcher (multi-part split-RPL compact 32-bit tables + per-thread 2048-entry cache),
// explicit HLE function registry (zero linker-section fragility on PPC32), and guest memory helpers.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __WIIU__
#include <coreinit/debug.h>
#include <coreinit/thread.h>
#endif

#include "acnh_telemetry.h"
#include "guest_mem.h"
#include "kernel.h"
#include "rpl_hooks.h"
#include "rt.h"

// ============================================================================
// Split-RPL GameLib registry (up to MAX_GAMELIB_PARTS = 16 parts)
// ============================================================================

typedef struct FnTable {
    const uint32_t *addrs;
    const GuestFn  *fns;
    uint32_t        count;
    uint32_t        lo;
    uint32_t        hi;
} FnTable;

static GameLibModule g_parts[MAX_GAMELIB_PARTS];
static uint32_t      g_nparts = 0;

static FnTable g_tables[MAX_GAMELIB_PARTS];
static uint32_t g_ntables = 0;

static FnTable g_overlap_tables[MAX_GAMELIB_PARTS];
static uint32_t g_noverlap_tables = 0;

void gamelib_register_part(const GameLibModule *part) {
    if (!part || !part->fn_addrs || !part->fn_ptrs || part->fn_count == 0) return;
    for (uint32_t i = 0; i < g_nparts; i++) {
        if (g_parts[i].base == part->base && g_parts[i].fn_addrs == part->fn_addrs) {
            return;  // already registered
        }
    }
    if (g_nparts >= MAX_GAMELIB_PARTS) {
        FATAL("gamelib_register_part: exceeded MAX_GAMELIB_PARTS (%d)", MAX_GAMELIB_PARTS);
    }
    g_parts[g_nparts++] = *part;
    LOG("[dispatch] registered gamelib part '%s' (base=0x%08llx, %u fns: 0x%08x..0x%08x)\n",
        part->name ? part->name : "?",
        (unsigned long long)part->base,
        part->fn_count,
        part->fn_addrs[0],
        part->fn_addrs[part->fn_count - 1]);
}

const GameLibModule *gamelib_get_parts(uint32_t *out_count) {
    if (out_count) *out_count = g_nparts;
    return g_parts;
}

static inline GuestFn fntable_bsearch(const FnTable *ft, uint32_t a32) {
    uint32_t lo = 0, hi = ft->count;
    const uint32_t *addrs = ft->addrs;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (addrs[mid] < a32) lo = mid + 1;
        else hi = mid;
    }
    if (lo < ft->count && addrs[lo] == a32) {
        return ft->fns[lo];
    }
    return NULL;
}

void dispatch_init(void) {
    FnTable tmp[MAX_GAMELIB_PARTS];
    uint32_t ntmp = 0;
    uint32_t total_fns = 0;
    for (uint32_t i = 0; i < g_nparts && ntmp < MAX_GAMELIB_PARTS; i++) {
        const GameLibModule *p = &g_parts[i];
        if (!p->fn_count || !p->fn_addrs || !p->fn_ptrs) continue;
        FnTable *ft = &tmp[ntmp++];
        ft->addrs = p->fn_addrs;
        ft->fns   = p->fn_ptrs;
        ft->count = p->fn_count;
        ft->lo    = p->fn_addrs[0];
        ft->hi    = p->fn_addrs[p->fn_count - 1];
        total_fns += p->fn_count;
    }
    // Sort by (lo asc, span asc) so narrow contiguous split-RPL ranges precede wide spanning tables (e.g. acnh_hot)
    for (uint32_t i = 1; i < ntmp; i++) {
        FnTable key = tmp[i];
        uint32_t key_span = key.hi - key.lo;
        uint32_t j = i;
        while (j > 0) {
            uint32_t prev_span = tmp[j - 1].hi - tmp[j - 1].lo;
            if (tmp[j - 1].lo > key.lo || (tmp[j - 1].lo == key.lo && prev_span > key_span)) {
                tmp[j] = tmp[j - 1];
                j--;
            } else {
                break;
            }
        }
        tmp[j] = key;
    }
    // Partition into strictly disjoint sorted g_tables[] (O(log N) binary search) + g_overlap_tables[] (e.g. acnh_hot)
    g_ntables = 0;
    g_noverlap_tables = 0;
    for (uint32_t i = 0; i < ntmp; i++) {
        FnTable cur = tmp[i];
        bool placed_overlap = false;
        while (g_ntables > 0 && cur.lo <= g_tables[g_ntables - 1].hi) {
            uint32_t cur_span  = cur.hi - cur.lo;
            uint32_t prev_span = g_tables[g_ntables - 1].hi - g_tables[g_ntables - 1].lo;
            if (cur_span < prev_span) {
                g_overlap_tables[g_noverlap_tables++] = g_tables[--g_ntables];
            } else {
                g_overlap_tables[g_noverlap_tables++] = cur;
                placed_overlap = true;
                break;
            }
        }
        if (!placed_overlap) {
            g_tables[g_ntables++] = cur;
        }
    }
    LOG("[dispatch] initialized %u sorted disjoint + %u overlap tables (%u recompiled functions)\n",
        g_ntables, g_noverlap_tables, total_fns);
}

GuestFn dispatch_lookup(uint64_t addr) {
    // Never silently truncate 64-bit targets with non-zero upper32 (or NULL).
    if (__builtin_expect((addr >> 32) != 0ull || addr == 0ull, 0)) return NULL;
    uint32_t a32 = (uint32_t)addr;
    // Check spanning hot-function tables first (0..2 entries, e.g. acnh_hot)
    for (uint32_t t = 0; t < g_noverlap_tables; t++) {
        const FnTable *ft = &g_overlap_tables[t];
        if (a32 >= ft->lo && a32 <= ft->hi) {
            GuestFn f = fntable_bsearch(ft, a32);
            if (f) return f;
        }
    }
    // O(log N) binary search over strictly disjoint sorted g_tables[]
    uint32_t tlo = 0, thi = g_ntables;
    while (tlo < thi) {
        uint32_t mid = tlo + ((thi - tlo) >> 1);
        if (g_tables[mid].hi < a32) tlo = mid + 1;
        else thi = mid;
    }
    if (tlo < g_ntables) {
        const FnTable *ft = &g_tables[tlo];
        if (a32 >= ft->lo && a32 <= ft->hi) {
            return fntable_bsearch(ft, a32);
        }
    }
    return NULL;
}

// ============================================================================
// Explicit HLE implementation registry & HLE stub table (HLE_BASE + 16*i)
// ============================================================================

#define MAX_HLE_IMPLS    1024
#define MAX_HLE_SLOTS    4096
#define HLE_IMPL_HT_SIZE 2048u
#define HLE_IMPL_HT_MASK (HLE_IMPL_HT_SIZE - 1u)
#define HLE_SLOT_HT_SIZE 8192u
#define HLE_SLOT_HT_MASK (HLE_SLOT_HT_SIZE - 1u)
#define OVERRIDE_HT_SIZE 8192u
#define OVERRIDE_HT_MASK (OVERRIDE_HT_SIZE - 1u)
#define MAX_HOOKS        256

typedef struct HleSlot {
    const char *name;
    HostFn      fn;
    uint32_t    name_hash;
    bool        fast_cacheable;
} HleSlot;

static inline uint32_t hle_name_hash(const char *name) {
    uint32_t h = 2166136261u;
    for (const unsigned char *p = (const unsigned char *)name; *p; p++) {
        h ^= (uint32_t)*p;
        h *= 16777619u;
    }
    return h;
}

// Non-blocking hot HLEs safe to cache directly in per-thread dcache (bypasses dispatch_slow + unwind/sched check)
static bool hle_is_fast_cacheable(const char *name) {
    if (!name) return false;
    if (strncmp(name, "nvn", 3) == 0) {
        // Keep rare blocking/frame-boundary NVN calls going through unwind/sched points
        if (strcmp(name, "nvnSyncWait") == 0 ||
            strcmp(name, "nvnQueueFinish") == 0 ||
            strcmp(name, "nvnQueuePresentTexture") == 0 ||
            strcmp(name, "nvnWindowAcquireTexture") == 0) {
            return false;
        }
        return true;
    }
    // Fast libc / math / zlib / crypto HLEs (all strictly non-blocking)
    if (strcmp(name, "memcpy")  == 0 || strcmp(name, "memmove") == 0 ||
        strcmp(name, "memset")  == 0 || strcmp(name, "memcmp")  == 0 ||
        strcmp(name, "bcmp")    == 0 || strcmp(name, "strlen")  == 0 ||
        strcmp(name, "strnlen") == 0 || strcmp(name, "strcmp")  == 0 ||
        strcmp(name, "strncmp") == 0 || strcmp(name, "memchr")  == 0 ||
        strcmp(name, "strchr")  == 0 || strcmp(name, "strrchr") == 0 ||
        strcmp(name, "strstr")  == 0 || strcmp(name, "strcpy")  == 0 ||
        strcmp(name, "strncpy") == 0 || strcmp(name, "qsort")   == 0 ||
        strcmp(name, "bsearch") == 0 ||
        strcmp(name, "sinf")    == 0 || strcmp(name, "cosf")    == 0 ||
        strcmp(name, "sincosf") == 0 || strcmp(name, "tanf")    == 0 ||
        strcmp(name, "asinf")   == 0 || strcmp(name, "acosf")   == 0 ||
        strcmp(name, "atanf")   == 0 || strcmp(name, "atan2f")  == 0 ||
        strcmp(name, "sqrtf")   == 0 || strcmp(name, "powf")    == 0 ||
        strcmp(name, "expf")    == 0 || strcmp(name, "logf")    == 0 ||
        strcmp(name, "fmodf")   == 0 || strcmp(name, "floorf")  == 0 ||
        strcmp(name, "ceilf")   == 0 || strcmp(name, "fabsf")   == 0 ||
        strcmp(name, "roundf")  == 0 || strcmp(name, "truncf")  == 0 ||
        strcmp(name, "rintf")   == 0 || strcmp(name, "fmaf")    == 0 ||
        strcmp(name, "sin")     == 0 || strcmp(name, "cos")     == 0 ||
        strcmp(name, "tan")     == 0 || strcmp(name, "asin")    == 0 ||
        strcmp(name, "acos")    == 0 || strcmp(name, "atan")    == 0 ||
        strcmp(name, "atan2")   == 0 || strcmp(name, "sqrt")    == 0 ||
        strcmp(name, "pow")     == 0 || strcmp(name, "exp")     == 0 ||
        strcmp(name, "log")     == 0 || strcmp(name, "fmod")    == 0 ||
        strcmp(name, "floor")   == 0 || strcmp(name, "ceil")    == 0 ||
        strcmp(name, "fabs")    == 0 || strcmp(name, "fma")     == 0 ||
        strcmp(name, "crc32")   == 0 || strcmp(name, "adler32") == 0 ||
        strcmp(name, "inflate") == 0 || strcmp(name, "inflateEnd") == 0 ||
        strcmp(name, "inflateInit_")  == 0 || strcmp(name, "inflateInit2_") == 0) {
        return true;
    }
    if (strncmp(name, "nnutilZlib_", 11) == 0 ||
        strncmp(name, "nncrypto", 8) == 0 ||
        strstr(name, "6crypto") != NULL) {
        return true;
    }
    // Non-blocking nn::os getters / TLS / atomics / try-ops, nn::time, nn::hid, nn::pl, fontll, game_hot_hle
    if (strstr(name, "GetSystemTick") != NULL ||
        strstr(name, "ConvertToTimeSpan") != NULL ||
        strstr(name, "ConvertToTick") != NULL ||
        strstr(name, "GetCurrentThread") != NULL ||
        strstr(name, "GetTlsValue") != NULL ||
        strstr(name, "SetTlsValue") != NULL ||
        strstr(name, "IsLockedByCurrentThread") != NULL ||
        strstr(name, "GetThreadPriority") != NULL ||
        strstr(name, "GetCurrentCoreNumber") != NULL ||
        strstr(name, "TryLock") != NULL ||
        strstr(name, "TryEnter") != NULL ||
        strstr(name, "TryWait") != NULL ||
        strstr(name, "ClearEvent") != NULL ||
        strstr(name, "ClearLightEvent") != NULL ||
        strstr(name, "TrySendMessageQueue") != NULL ||
        strstr(name, "TryReceiveMessageQueue") != NULL ||
        strstr(name, "TryPeekMessageQueue") != NULL ||
        strstr(name, "GetCurrentTime") != NULL ||
        strstr(name, "ToCalendarTime") != NULL ||
        strstr(name, "ToPosixTime") != NULL ||
        strstr(name, "GetNpad") != NULL ||
        strstr(name, "GetTouchScreenStates") != NULL ||
        strstr(name, "GetSixAxisSensorStates") != NULL ||
        strstr(name, "GetSharedFont") != NULL ||
        strstr(name, "ScalableFont") != NULL ||
        strstr(name, "GlyphTreeMap") != NULL ||
        strstr(name, "TextureCache::") != NULL) {
        return true;
    }
    return false;
}

static HleSlot  g_hle_impls[MAX_HLE_IMPLS];
static int      g_hle_impl_count = 0;
static uint16_t g_hle_impl_ht[HLE_IMPL_HT_SIZE]; // 1-based index into g_hle_impls (0 = empty)

static HleSlot  g_hle_slots[MAX_HLE_SLOTS];
static int      g_hle_slot_count = 0;
static uint16_t g_hle_slot_ht[HLE_SLOT_HT_SIZE]; // 1-based index into g_hle_slots (0 = empty)
static int      g_unimpl_counts[MAX_HLE_SLOTS];

typedef struct OverrideSlot {
    uint64_t    addr;   // 0 = empty slot
    HostFn      fn;
    const char *name;
} OverrideSlot;

static OverrideSlot      g_override_ht[OVERRIDE_HT_SIZE];
static uint32_t          g_override_count = 0u;
static uint32_t          g_override_sorted[OVERRIDE_HT_SIZE];
static uint32_t          g_override_sorted_count = 0u;
static volatile uint32_t g_override_sorted_seq   = 0u;

static void override_sorted_insert(uint32_t a32) {
    uint32_t n = g_override_sorted_count;
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (g_override_sorted[mid] < a32) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < n && g_override_sorted[lo] == a32) return;
    if (n >= OVERRIDE_HT_SIZE) return;
    uint32_t seq = g_override_sorted_seq;
    __atomic_store_n(&g_override_sorted_seq, seq + 1u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (lo < n) {
        memmove(&g_override_sorted[lo + 1u], &g_override_sorted[lo],
                (size_t)(n - lo) * sizeof(uint32_t));
    }
    g_override_sorted[lo] = a32;
    g_override_sorted_count = n + 1u;
    __atomic_store_n(&g_override_sorted_seq, seq + 2u, __ATOMIC_RELEASE);
}

static void override_sorted_remove(uint32_t a32) {
    uint32_t n = g_override_sorted_count;
    uint32_t lo = 0u, hi = n;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (g_override_sorted[mid] < a32) lo = mid + 1u;
        else hi = mid;
    }
    if (lo >= n || g_override_sorted[lo] != a32) return;
    uint32_t seq = g_override_sorted_seq;
    __atomic_store_n(&g_override_sorted_seq, seq + 1u, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    if (lo + 1u < n) {
        memmove(&g_override_sorted[lo], &g_override_sorted[lo + 1u],
                (size_t)(n - lo - 1u) * sizeof(uint32_t));
    }
    g_override_sorted_count = n - 1u;
    __atomic_store_n(&g_override_sorted_seq, seq + 2u, __ATOMIC_RELEASE);
}

#ifdef ACNH_SHADOW_ORACLE
__thread int g_oracle_bypass_hle = 0;

typedef struct OracleMockSlot {
    uint64_t addr;
    HostFn   fn;
} OracleMockSlot;

#define ORACLE_MAX_MOCKS 16
static OracleMockSlot g_oracle_mocks[ORACLE_MAX_MOCKS];
static int            g_oracle_mock_count = 0;

void oracle_mock_set(uint64_t guest_addr, HostFn fn) {
    if (!guest_addr || !fn) return;
    for (int i = 0; i < g_oracle_mock_count; i++) {
        if (g_oracle_mocks[i].addr == guest_addr) {
            g_oracle_mocks[i].fn = fn;
            return;
        }
    }
    if (g_oracle_mock_count < ORACLE_MAX_MOCKS) {
        g_oracle_mocks[g_oracle_mock_count].addr = guest_addr;
        g_oracle_mocks[g_oracle_mock_count].fn   = fn;
        g_oracle_mock_count++;
    }
}

void oracle_mock_clear_all(void) {
    g_oracle_mock_count = 0;
}

static inline HostFn oracle_mock_find(uint64_t pc) {
    if (__builtin_expect(g_oracle_mock_count == 0, 1)) return NULL;
    for (int i = 0; i < g_oracle_mock_count; i++) {
        if (g_oracle_mocks[i].addr == pc) return g_oracle_mocks[i].fn;
    }
    return NULL;
}
#endif

static inline uint32_t override_hash(uint64_t addr) {
    uint32_t x = (uint32_t)(addr >> 2) ^ (uint32_t)(addr >> 32);
    return (x * 2654435761u) >> 19; // top 13 bits -> 0..8191 (OVERRIDE_HT_SIZE = 8192)
}

static inline HostFn override_ht_find(uint64_t pc) {
    if (__builtin_expect(__atomic_load_n(&g_override_count, __ATOMIC_RELAXED) == 0u || pc == 0ull, 0)) return NULL;
    uint32_t idx = override_hash(pc);
    for (uint32_t probe = 0u; probe < OVERRIDE_HT_SIZE; probe++) {
        uint64_t a = g_override_ht[idx].addr;
        if (a == pc)   return g_override_ht[idx].fn;
        if (a == 0ull) return NULL;
        idx = (idx + 1u) & OVERRIDE_HT_MASK;
    }
    return NULL;
}

#ifdef ACNH_SHADOW_ORACLE
HostFn dispatch_lookup_override(uint64_t guest_addr) {
    return override_ht_find(guest_addr);
}

uint32_t dispatch_override_count(void) {
    return g_override_count;
}
#endif

uint32_t dispatch_enclosing_fn(uint32_t addr) {
    if (addr >= (uint32_t)HLE_BASE && addr < (uint32_t)(HLE_BASE + HLE_SIZE)) return addr;
    // Lock-free read-only check of g_override_ht[] FIRST: HLE overrides excluded from hot_0
    // are not in g_tables[], so without this exact check they would snap backwards to a
    // preceding unrelated recompiled function in Core 2's 500 Hz [cpuprof] sampler.
    if (override_ht_find((uint64_t)addr) != NULL) return addr;
    uint32_t best = 0u;
    for (uint32_t t = 0; t < g_noverlap_tables; t++) {
        const FnTable *ft = &g_overlap_tables[t];
        if (addr < ft->lo || addr > ft->hi + 0x10000u) continue;
        uint32_t lo = 0, hi = ft->count;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (ft->addrs[mid] <= addr) lo = mid + 1;
            else hi = mid;
        }
        if (lo > 0 && ft->addrs[lo - 1] > best) best = ft->addrs[lo - 1];
    }
    for (uint32_t t = 0; t < g_ntables; t++) {
        const FnTable *ft = &g_tables[t];
        if (addr < ft->lo || addr > ft->hi + 0x10000u) continue;
        uint32_t lo = 0, hi = ft->count;
        while (lo < hi) {
            uint32_t mid = lo + ((hi - lo) >> 1);
            if (ft->addrs[mid] <= addr) lo = mid + 1;
            else hi = mid;
        }
        if (lo > 0 && ft->addrs[lo - 1] > best) best = ft->addrs[lo - 1];
    }
    // Also check sorted override PCs (wait-free seqlock for Core 2's 500 Hz [cpuprof] sampler)
    // so interior PCs/LRs inside excluded/reclaimed HLE'd functions (e.g., 0x02977f20 + off)
    // attribute to their exact enclosing HLE function rather than snapping backwards to e.g. 0x02977e80.
    uint32_t s1 = __atomic_load_n(&g_override_sorted_seq, __ATOMIC_ACQUIRE);
    if ((s1 & 1u) == 0u) {
        uint32_t n = g_override_sorted_count;
        if (n > 0u) {
            uint32_t lo = 0u, hi = n;
            while (lo < hi) {
                uint32_t mid = lo + ((hi - lo) >> 1);
                if (g_override_sorted[mid] <= addr) lo = mid + 1u;
                else hi = mid;
            }
            uint32_t cand = (lo > 0u) ? g_override_sorted[lo - 1u] : 0u;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            uint32_t s2 = __atomic_load_n(&g_override_sorted_seq, __ATOMIC_RELAXED);
            if (s1 == s2 && cand != 0u && addr - cand <= 0x10000u && cand > best) {
                best = cand;
            }
        }
    }
    return best ? best : addr;
}

static struct {
    uint64_t site;
    RtHookFn fn;
} g_hooks[MAX_HOOKS];
static int g_hook_count = 0;

// Registered explicitly by Agent 3's HLE files (no fragile linker sections across PPC32 RPLs)
void hle_register_impl(const char *name, HostFn fn) {
    if (!name || !fn) return;
    uint32_t h   = hle_name_hash(name);
    uint32_t pos = h & HLE_IMPL_HT_MASK;
    for (uint32_t probe = 0u; probe < HLE_IMPL_HT_SIZE; probe++) {
        uint16_t ent = g_hle_impl_ht[pos];
        if (ent == 0u) {
            if (g_hle_impl_count >= MAX_HLE_IMPLS) {
                FATAL("hle_register_impl: exceeded MAX_HLE_IMPLS (%d)", MAX_HLE_IMPLS);
            }
            int idx = g_hle_impl_count++;
            g_hle_impls[idx].name      = name;
            g_hle_impls[idx].fn        = fn;
            g_hle_impls[idx].name_hash = h;
            g_hle_impl_ht[pos]         = (uint16_t)(idx + 1);
            return;
        }
        int idx = (int)(ent - 1u);
        if (g_hle_impls[idx].name_hash == h && strcmp(g_hle_impls[idx].name, name) == 0) {
            g_hle_impls[idx].fn = fn;
            return;
        }
        pos = (pos + 1u) & HLE_IMPL_HT_MASK;
    }
    FATAL("hle_register_impl: hash table full (%u)", HLE_IMPL_HT_SIZE);
}

HostFn hle_lookup_impl(const char *name) {
    if (!name) return NULL;
    uint32_t h = hle_name_hash(name);
    if (g_hle_impl_count > 0) {
        uint32_t pos = h & HLE_IMPL_HT_MASK;
        for (uint32_t probe = 0u; probe < HLE_IMPL_HT_SIZE; probe++) {
            uint16_t ent = g_hle_impl_ht[pos];
            if (ent == 0u) break;
            int idx = (int)(ent - 1u);
            if (g_hle_impls[idx].name_hash == h && strcmp(g_hle_impls[idx].name, name) == 0) {
                return g_hle_impls[idx].fn;
            }
            pos = (pos + 1u) & HLE_IMPL_HT_MASK;
        }
    }
    if (g_hle_slot_count > 0) {
        uint32_t pos = h & HLE_SLOT_HT_MASK;
        for (uint32_t probe = 0u; probe < HLE_SLOT_HT_SIZE; probe++) {
            uint16_t ent = g_hle_slot_ht[pos];
            if (ent == 0u) break;
            int idx = (int)(ent - 1u);
            if (g_hle_slots[idx].name_hash == h && strcmp(g_hle_slots[idx].name, name) == 0) {
                return g_hle_slots[idx].fn;
            }
            pos = (pos + 1u) & HLE_SLOT_HT_MASK;
        }
    }
    return NULL;
}

uint64_t hle_register(const char *name, HostFn fn) {
    if (!name) name = "<anon>";
    uint32_t h   = hle_name_hash(name);
    uint32_t pos = h & HLE_SLOT_HT_MASK;
    for (uint32_t probe = 0u; probe < HLE_SLOT_HT_SIZE; probe++) {
        uint16_t ent = g_hle_slot_ht[pos];
        if (ent == 0u) {
            if (g_hle_slot_count >= MAX_HLE_SLOTS) {
                FATAL("hle_register: exceeded MAX_HLE_SLOTS (%d)", MAX_HLE_SLOTS);
            }
            int idx = g_hle_slot_count++;
            size_t nlen = strlen(name) + 1;
            char *copy = (char *)wiiu_mem2_alloc(nlen, 4);
            if (copy) memcpy(copy, name, nlen);
            g_hle_slots[idx].name           = copy ? copy : name;
            g_hle_slots[idx].fn             = fn;
            g_hle_slots[idx].name_hash      = h;
            g_hle_slots[idx].fast_cacheable = fn ? hle_is_fast_cacheable(name) : false;
            g_hle_slot_ht[pos]              = (uint16_t)(idx + 1);
            return HLE_BASE + 16ull * (uint64_t)idx;
        }
        int idx = (int)(ent - 1u);
        if (g_hle_slots[idx].name_hash == h && strcmp(g_hle_slots[idx].name, name) == 0) {
            if (fn && !g_hle_slots[idx].fn) {
                g_hle_slots[idx].fn             = fn;
                g_hle_slots[idx].fast_cacheable = hle_is_fast_cacheable(name);
            }
            return HLE_BASE + 16ull * (uint64_t)idx;
        }
        pos = (pos + 1u) & HLE_SLOT_HT_MASK;
    }
    FATAL("hle_register: hash table full (%u)", HLE_SLOT_HT_SIZE);
}

const char *hle_name_at(uint64_t pc) {
    if (pc < HLE_BASE || pc >= HLE_BASE + HLE_SIZE) return NULL;
    int idx = (int)((pc - HLE_BASE) / 16ull);
    return (idx >= 0 && idx < g_hle_slot_count) ? g_hle_slots[idx].name : NULL;
}

static DispatchCacheEntry g_fallback_dcache[DISPATCH_CACHE_SIZE];

static inline void fallback_dcache_invalidate(uint32_t a32) {
    uint32_t h = dcache_hash(a32, DISPATCH_CACHE_MASK);
    if (g_fallback_dcache[h].addr == a32) {
        g_fallback_dcache[h].addr = 0u;
        g_fallback_dcache[h].fn   = NULL;
    }
    if (g_fallback_dcache[h + 1u].addr == a32) {
        g_fallback_dcache[h + 1u].addr = 0u;
        g_fallback_dcache[h + 1u].fn   = NULL;
    }
}

void hle_override(uint64_t guest_addr, HostFn fn, const char *name) {
    if (!fn || !guest_addr || (guest_addr >> 32) != 0ull) return;
    uint32_t a32 = (uint32_t)guest_addr;
    fallback_dcache_invalidate(a32);
    uint32_t idx = override_hash(guest_addr);
    for (uint32_t probe = 0u; probe < OVERRIDE_HT_SIZE; probe++) {
        uint64_t a = g_override_ht[idx].addr;
        if (a == guest_addr) {
            g_override_ht[idx].fn   = fn;
            g_override_ht[idx].name = name;
            kernel_invalidate_dcache_addr(a32);
            return;
        }
        if (a == 0ull) {
            if (g_override_count >= OVERRIDE_HT_SIZE - 1u) {
                FATAL("hle_override: exceeded OVERRIDE_HT_SIZE (%u)", OVERRIDE_HT_SIZE - 1u);
            }
            // Publish fn/name before addr so concurrent dispatch_slow readers never see NULL fn
            g_override_ht[idx].fn   = fn;
            g_override_ht[idx].name = name;
            __atomic_thread_fence(__ATOMIC_RELEASE);
            g_override_ht[idx].addr = guest_addr;
            g_override_count++;
            if ((uint32_t)(guest_addr >> 32) == 0u) {
                override_sorted_insert(a32);
            }
            kernel_invalidate_dcache_addr(a32);
            return;
        }
        idx = (idx + 1u) & OVERRIDE_HT_MASK;
    }
    FATAL("hle_override: override hash table full (%u)", OVERRIDE_HT_SIZE);
}

void hle_unoverride(uint64_t guest_addr) {
    if (guest_addr) {
        uint32_t idx = override_hash(guest_addr);
        for (uint32_t probe = 0u; probe < OVERRIDE_HT_SIZE; probe++) {
            uint64_t a = g_override_ht[idx].addr;
            if (a == 0ull) break;
            if (a == guest_addr) {
                // Backward-shift deletion preserves open-addressing probe invariants with zero tombstones
                uint32_t hole = idx;
                uint32_t cur  = (hole + 1u) & OVERRIDE_HT_MASK;
                while (g_override_ht[cur].addr != 0ull) {
                    uint32_t home   = override_hash(g_override_ht[cur].addr);
                    uint32_t d_hole = (hole - home) & OVERRIDE_HT_MASK;
                    uint32_t d_cur  = (cur  - home) & OVERRIDE_HT_MASK;
                    if (d_hole < d_cur) {
                        g_override_ht[hole] = g_override_ht[cur];
                        hole = cur;
                    }
                    cur = (cur + 1u) & OVERRIDE_HT_MASK;
                }
                g_override_ht[hole].addr = 0ull;
                g_override_ht[hole].fn   = NULL;
                g_override_ht[hole].name = NULL;
                g_override_count--;
                if ((uint32_t)(guest_addr >> 32) == 0u) {
                    override_sorted_remove((uint32_t)guest_addr);
                }
                break;
            }
            idx = (idx + 1u) & OVERRIDE_HT_MASK;
        }
    }
    uint32_t a32 = (uint32_t)guest_addr;
    fallback_dcache_invalidate(a32);
    kernel_invalidate_dcache_addr(a32);
}

void rt_register_hook(uint64_t site, RtHookFn fn) {
    if (!fn) return;
    for (int i = 0; i < g_hook_count; i++) {
        if (g_hooks[i].site == site) {
            g_hooks[i].fn = fn;
            return;
        }
    }
    if (g_hook_count >= MAX_HOOKS) {
        FATAL("rt_register_hook: exceeded MAX_HOOKS (%d)", MAX_HOOKS);
    }
    g_hooks[g_hook_count].site = site;
    g_hooks[g_hook_count].fn   = fn;
    g_hook_count++;
}

int rt_hook(Cpu *c, uint64_t site) {
#ifdef ACNH_SHADOW_ORACLE
    if (__builtin_expect(g_oracle_bypass_hle != 0, 0)) {
        return 0;
    }
#endif
    for (int i = 0; i < g_hook_count; i++) {
        if (g_hooks[i].site == site) {
            return g_hooks[i].fn(c);
        }
    }
    return 0;
}

static GuestFn dispatch_handle_invalid(Cpu *c, uint64_t pc);

static void diag_sdk_mutex_lock(Cpu *c) {
    uint64_t m = c->x[0];
    GuestFn orig = dispatch_lookup(0x050CCA20ull);
    if (__builtin_expect(orig != NULL, 1)) {
        orig(c);
    } else {
        // Never re-enter rt_dispatch_miss(0x050CCA20) (would recurse into this override).
        GuestFn fb = dispatch_handle_invalid(c, 0x050CCA20ull);
        fb(c);
        return;
    }
    if (m >= GUEST_LO && m + 4 <= GUEST_HI && g_ld32(m) == 0) {
        LOG("[diag-mtx] ANOMALY Lock(0x%llx) thr=0x%x left 0! lr=0x%llx\n",
            (unsigned long long)m, kernel_current_thread_handle(), (unsigned long long)c->x[30]);
    }
}

static void diag_sdk_mutex_unlock(Cpu *c) {
    uint64_t m = c->x[0];
    if (m >= GUEST_LO && m + 4 <= GUEST_HI && g_ld32(m) == 0) {
        LOG("[diag-mtx] ANOMALY Unlock(0x%llx) thr=0x%x saw 0! lr=0x%llx\n",
            (unsigned long long)m, kernel_current_thread_handle(), (unsigned long long)c->x[30]);
    }
    GuestFn orig = dispatch_lookup(0x050CCAA0ull);
    if (__builtin_expect(orig != NULL, 1)) {
        orig(c);
    } else {
        GuestFn fb = dispatch_handle_invalid(c, 0x050CCAA0ull);
        fb(c);
    }
}

void acnh_install_diag_overrides(void) {
    hle_override(0x050CCA20ull, diag_sdk_mutex_lock, "diag_SdkMutexType::Lock");
    hle_override(0x050CCAA0ull, diag_sdk_mutex_unlock, "diag_SdkMutexType::Unlock");
}

// Weak default so standalone builds link even before Agent 3's HLE files are linked.
__attribute__((weak)) void hle_register_all(void) {}

// Thread-safe unimplemented stub (reads stub index directly from c->pc, zero TLS needed!)
static void hle_unimplemented(Cpu *c) {
    uint64_t pc = c->pc;
    if (pc >= HLE_BASE && pc < HLE_BASE + HLE_SIZE) {
        int idx = (int)((pc - HLE_BASE) / 16ull);
        if (idx >= 0 && idx < g_hle_slot_count && g_unimpl_counts[idx]++ < 3) {
            LOG("[hle] UNIMPLEMENTED %s (x0=0x%llx x1=0x%llx lr=0x%llx) -> 0\n",
                g_hle_slots[idx].name,
                (unsigned long long)c->x[0],
                (unsigned long long)c->x[1],
                (unsigned long long)c->x[30]);
        }
    }
    c->x[0] = 0;
}

// ============================================================================
// Indirect dispatch (per-thread cache + GCC sibling tail call)
// ============================================================================

static inline DispatchCacheEntry *get_dcache(Cpu *c, uint32_t *out_mask) {
#if CPU_HAS_INLINE_DCACHE
    CpuDcacheSlot *slot = cpu_dcache_slot(c);
    DispatchCacheEntry *dc = (DispatchCacheEntry *)slot->dcache;
    if (__builtin_expect(dc != NULL, 1)) {
        *out_mask = slot->dcache_mask;
        return dc;
    }
    KThread *kt = (KThread *)c->thread;
    if (__builtin_expect(kt != NULL && kt->dcache != NULL, 1)) {
        dc = kt->dcache;
        uint32_t mask = kt->dcache_mask;
        slot->dcache = dc;
        slot->dcache_mask = mask;
        *out_mask = mask;
        return dc;
    }
    *out_mask = DISPATCH_CACHE_MASK;
    return g_fallback_dcache;
#else
    KThread *kt = (KThread *)c->thread;
    if (kt && kt->dcache) {
        *out_mask = kt->dcache_mask;
        return kt->dcache;
    }
    *out_mask = DISPATCH_CACHE_MASK;
    return g_fallback_dcache;
#endif
}

// Populate 2-way set-associative per-thread dcache (always writes fn before addr; never caches addr==0).
static inline void dcache_insert(Cpu *c, uint32_t a32, GuestFn fn) {
    if (__builtin_expect(a32 == 0u || fn == NULL, 0)) return;
    uint32_t mask = 0u;
    DispatchCacheEntry *dc = get_dcache(c, &mask);
    uint32_t h = dcache_hash(a32, mask);
    DispatchCacheEntry *e = &dc[h];
    if (e[0].addr == 0u || e[0].addr == a32) {
        e[0].fn = fn;
        __asm__ volatile("" ::: "memory");
        e[0].addr = a32;
    } else if (e[1].addr == 0u || e[1].addr == a32) {
        e[1].fn = fn;
        __asm__ volatile("" ::: "memory");
        e[1].addr = a32;
    } else {
        // Move prior way-0 to way-1 and place newest target in way-0 (hits first check on repeat calls)
        e[1].fn = e[0].fn;
        __asm__ volatile("" ::: "memory");
        e[1].addr = e[0].addr;
        e[0].fn = fn;
        __asm__ volatile("" ::: "memory");
        e[0].addr = a32;
    }
}

// ============================================================================
// Global Anti-FATAL Layer: 64-bit BLR truncation guard & 2-layer circuit-breaker
//   Layer 1 (Host / ACNH_STRICT_DEV / Cemu !g_gx2_is_real_wiiu / acnh_strict.cfg /
//            SaveProcThread): ALWAYS fail-fast FATAL (catches 100% of dev/CI bugs
//            and guarantees save data can never be corrupted).
//   Layer 2 (Retail Wii U hardware, non-save threads): bounded circuit-breaker
//            (logs diagnostic + records FDR + returns x0=0, with >64/1s runaway FATAL).
// ============================================================================

static inline uint32_t dispatch_cur_epoch(void) {
#ifdef ACNH_SHADOW_ORACLE
    return 0u;
#else
    return rt_heap_destroy_epoch();
#endif
}

#if defined(__WIIU__) && !defined(ACNH_STRICT_DEV)
#define DISPATCH_GUARD_SLOTS       16u
#define DISPATCH_GUARD_BURST_LIMIT 64u
#define DISPATCH_GUARD_WINDOW_NS   1000000000ull

typedef struct DispatchInvalidBurst {
    uint64_t tid;
    uint64_t win_start;
    uint32_t win_count;
    uint32_t total;
} DispatchInvalidBurst;

static DispatchInvalidBurst s_invalid_burst[DISPATCH_GUARD_SLOTS];
static uint32_t             s_invalid_total_count = 0u;

static void dispatch_invalid_noop(Cpu *c) {
    if (c) c->x[0] = 0ull;
}

static bool dispatch_str_has_save_ci(const char *s) {
    if (!s) return false;
    for (; *s; s++) {
        if (((unsigned char)s[0] | 0x20u) == 's' &&
            ((unsigned char)s[1] | 0x20u) == 'a' &&
            ((unsigned char)s[2] | 0x20u) == 'v' &&
            ((unsigned char)s[3] | 0x20u) == 'e') {
            return true;
        }
    }
    return false;
}

// Safely extract current thread name from Horizon nn::os::ThreadType+0x1A0 and/or Cafe OS.
// Returns true iff the thread name contains "save" (case-insensitive, e.g. SaveProcThread).
static bool dispatch_current_thread_info(const Cpu *c, char *out_name, size_t out_cap) {
    if (out_name && out_cap > 0u) out_name[0] = '\0';
    bool is_save = false;

    if (c && g_guest_base && g_guest_arena_size > 0u) {
        uint64_t guest_hi = GUEST_LO + (uint64_t)g_guest_arena_size;
        if (guest_hi > GUEST_HI) guest_hi = GUEST_HI;

        const KThread *kt = (const KThread *)c->thread;
        uint64_t ttype = (kt && kt->nn_ttype_ga) ? kt->nn_ttype_ga : 0ull;
        if (ttype == 0ull && c->tpidrro >= GUEST_LO &&
            c->tpidrro <= guest_hi - 0x200ull && (c->tpidrro & 7ull) == 0ull) {
            ttype = g_ld64(c->tpidrro + 0x1F8ull);
        }
        if (ttype >= GUEST_LO && ttype <= guest_hi - 0x1A8ull && (ttype & 7ull) == 0ull) {
            uint64_t name_ga = g_ld64(ttype + 0x1A0ull);
            if (name_ga >= GUEST_LO && name_ga < guest_hi) {
                const char *gname = (const char *)g_cptr(name_ga);
                uint64_t avail = guest_hi - name_ga;
                size_t lim = (avail < 63ull) ? (size_t)avail : 63u;
                char tmp[64];
                size_t n = 0u;
                while (n < lim && gname[n] != '\0') {
                    tmp[n] = gname[n];
                    n++;
                }
                tmp[n] = '\0';
                if (n > 0u) {
                    if (dispatch_str_has_save_ci(tmp)) is_save = true;
                    if (out_name && out_cap > 1u) {
                        size_t copy_n = (n < out_cap - 1u) ? n : (out_cap - 1u);
                        memcpy(out_name, tmp, copy_n);
                        out_name[copy_n] = '\0';
                    }
                }
            }
        }
    }

    {
        OSThread *cur_th = OSGetCurrentThread();
        const char *os_name = cur_th ? OSGetThreadName(cur_th) : NULL;
        if (os_name && os_name[0] != '\0') {
            if (dispatch_str_has_save_ci(os_name)) is_save = true;
            if (out_name && out_cap > 1u && out_name[0] == '\0') {
                snprintf(out_name, out_cap, "%s", os_name);
            }
        }
    }

    return is_save;
}
#endif

__attribute__((noinline, cold))
static GuestFn dispatch_handle_invalid(Cpu *c, uint64_t pc) {
    uint64_t lr    = c ? c->x[30] : 0ull;
    uint64_t x0    = c ? c->x[0]  : 0ull;
    uint32_t epoch = dispatch_cur_epoch();
    uint64_t off   = 0ull;
    const char *sym = loader_symbol_at(lr, &off);
    bool upper32_bad = ((pc >> 32) != 0ull);

#if defined(ACNH_STRICT_DEV) || !defined(__WIIU__)
    FATAL("no function at 0x%llx%s (lr=0x%llx %s+0x%llx, x0=0x%llx, epoch=%u)",
          (unsigned long long)pc,
          upper32_bad ? " [hi32!=0]" : "",
          (unsigned long long)lr,
          sym ? sym : "?",
          (unsigned long long)off,
          (unsigned long long)x0,
          (unsigned)epoch);
#else
    char tname[64];
    bool is_save_thr = dispatch_current_thread_info(c, tname, sizeof(tname));

    if (is_save_thr || !g_gx2_is_real_wiiu || acnh_strict_dev_enabled()) {
        FATAL("no function at 0x%llx%s (lr=0x%llx %s+0x%llx, x0=0x%llx, epoch=%u, thr=%s%s)",
              (unsigned long long)pc,
              upper32_bad ? " [hi32!=0]" : "",
              (unsigned long long)lr,
              sym ? sym : "?",
              (unsigned long long)off,
              (unsigned long long)x0,
              (unsigned)epoch,
              tname[0] ? tname : "?",
              is_save_thr ? " [SAVE-THREAD]" : "");
    }

    int core = wiiu_current_core();
    uint64_t now_ns = wiiu_time_ns();
    const KThread *kt = c ? (const KThread *)c->thread : NULL;
    uint64_t tid = kt ? (kt->id ? kt->id : (uint64_t)(uintptr_t)kt)
                      : (uint64_t)(uint32_t)(core + 1);
    uint32_t total_cnt = 0u;
    uint32_t burst_cnt = 0u;

    wiiu_atomic_lock(55u);
    s_invalid_total_count++;
    total_cnt = s_invalid_total_count;
    DispatchInvalidBurst *slot = NULL;
    DispatchInvalidBurst *oldest = &s_invalid_burst[0];
    for (uint32_t i = 0u; i < DISPATCH_GUARD_SLOTS; i++) {
        if (s_invalid_burst[i].tid == tid) {
            slot = &s_invalid_burst[i];
            break;
        }
        if (s_invalid_burst[i].tid == 0ull && !slot) {
            slot = &s_invalid_burst[i];
        }
        if (s_invalid_burst[i].win_start < oldest->win_start) {
            oldest = &s_invalid_burst[i];
        }
    }
    if (!slot) slot = oldest;
    if (slot->tid == tid && now_ns >= slot->win_start &&
        (now_ns - slot->win_start) < DISPATCH_GUARD_WINDOW_NS) {
        slot->win_count++;
    } else {
        slot->tid       = tid;
        slot->win_start = now_ns;
        slot->win_count = 1u;
    }
    slot->total++;
    burst_cnt = slot->win_count;
    wiiu_atomic_unlock(55u);

    if (burst_cnt > DISPATCH_GUARD_BURST_LIMIT) {
        FATAL("invalid BLR runaway (%u in <1s, total=%u) at 0x%llx%s (lr=0x%llx %s+0x%llx, x0=0x%llx, epoch=%u, thr=%s)",
              (unsigned)burst_cnt,
              (unsigned)total_cnt,
              (unsigned long long)pc,
              upper32_bad ? " [hi32!=0]" : "",
              (unsigned long long)lr,
              sym ? sym : "?",
              (unsigned long long)off,
              (unsigned long long)x0,
              (unsigned)epoch,
              tname[0] ? tname : "?");
    }

    acnh_fdr_record(FDR_CRASH_RECOVERY, FDR_SEV_ERROR,
                    (uint32_t)pc, (uint32_t)lr, pc);
    LOG("[fatal-guard] invalid BLR pc=0x%llx lr=0x%llx x0=0x%llx core=%d epoch=%u count=%u (%s+0x%llx thr=%s burst=%u%s)\n",
        (unsigned long long)pc,
        (unsigned long long)lr,
        (unsigned long long)x0,
        core,
        (unsigned)epoch,
        (unsigned)total_cnt,
        sym ? sym : "?",
        (unsigned long long)off,
        tname[0] ? tname : "?",
        (unsigned)burst_cnt,
        upper32_bad ? " hi32!=0" : "");
    if (lr == 0x2ce30b4ull && c && c->mem) {
        uint64_t pva = c->x[28];
        uint64_t pvt = (pva >= 0x05000000ull && pva < 0x34000000ull) ? le_ld64(c->mem + (uint32_t)pva) : 0ull;
        uint64_t pc9 = (pva >= 0x05000000ull && pva < 0x34000000ull) ? le_ld64(c->mem + (uint32_t)pva + 0xc9u) : 0ull;
        LOG("[fatal-guard/pane] x28=0x%llx vt=0x%llx +0xc9=0x%llx x27=0x%llx\n",
            (unsigned long long)pva, (unsigned long long)pvt, (unsigned long long)pc9, (unsigned long long)c->x[27]);
    }

    return dispatch_invalid_noop;
#endif
}

// Branchless 64-bit multiplicative Bloom membership probe: bit = (mask >> ((a32 * magic) >> 26)) & 1.
static inline uint32_t dispatch_bloom64_test(uint32_t a32, uint32_t magic, uint64_t mask) {
    uint32_t prod = a32 * magic;
#if defined(__PPC__) && !defined(__PPC64__)
    uint32_t sel = (uint32_t)((int32_t)prod >> 31);
    uint32_t w   = ((uint32_t)(mask >> 32) & sel) | ((uint32_t)mask & ~sel);
    return (w >> ((prod >> 26) & 31u)) & 1u;
#else
    return (uint32_t)((mask & (1ull << (prod >> 26))) != 0ull);
#endif
}

// Compact native PPC32 leaf GuestFns for the 23 NSO-verified tiny pure vtable leaves.
// Resolved on dcache miss (and hot_0 static call-cache) and inserted into the 2-way per-thread
// dcache, so BOTH hot non-leaf AND hot tiny-leaf calls hit dcache directly with ZERO Bloom,
// ZERO mullw, ZERO stack frame, and ZERO duplicated dcache probe on the hot path!
static ACNH_HOT void dispatch_leaf_noop(Cpu *c) {
    (void)c;
}
static ACNH_HOT void dispatch_leaf_add24(Cpu *c) {
    c->x[0] += 0x24ull;
}
static ACNH_HOT void dispatch_leaf_const1(Cpu *c) {
    c->x[0] = 1ull;
}
static ACNH_HOT void dispatch_leaf_const100(Cpu *c) {
    c->x[0] = 0x100ull;
}
static ACNH_HOT void dispatch_leaf_const0(Cpu *c) {
    c->x[0] = 0ull;
}
static ACNH_HOT void dispatch_leaf_029da180(Cpu *c) {
    uint32_t ea = 0x03a57180u + (((uint32_t)c->x[1]) << 2) + 2u;
    c->x[0] = (uint64_t)le_ld8(c->mem + ea);
}
static ACNH_HOT void dispatch_leaf_02904810(Cpu *c) {
    uint32_t ea = (uint32_t)c->x[0] + 0x28u;
    c->x[0] = (uint64_t)le_ld32_off(c->mem, ea);
}
static ACNH_HOT void dispatch_leaf_029a30d0(Cpu *c) {
    uint32_t ea = (uint32_t)c->x[0] + 0x100u;
    c->x[0] = (uint64_t)le_ld32_off(c->mem, ea);
}
static ACNH_HOT void dispatch_leaf_02935010(Cpu *c) {
    uint32_t ea = (uint32_t)c->x[0] + 0xd8u;
    c->x[0] = (le_ld64_off(c->mem, ea) != 0ull) ? 1ull : 0ull;
}
static ACNH_HOT void dispatch_leaf_02d9f220(Cpu *c) {
    // eui::getCurrentCoreSlot (exact t12_sys.c:10621 + main NSO 0x02d9f220)
    const uint8_t *m = c->mem;
    uint32_t slot_ptr = le_ld32_off(m, 0x042d2198u);
    uint32_t slot     = le_ld32_off(m, slot_ptr);
    const KThread *kt = (const KThread *)c->thread;
    uint32_t ttype    = (kt && kt->nn_ttype_ga)
                            ? (uint32_t)kt->nn_ttype_ga
                            : le_ld32_off(m, (uint32_t)c->tpidrro + 0x1f8u);
    uint64_t tls_val  = le_ld64_off(m, ttype + 0x80u + (slot << 3));
    uint32_t cid      = (tls_val != 0ull)
                            ? ((uint32_t)tls_val - 1u)
                            : (kt ? (uint32_t)kt->core : 0u);
    uint32_t tbl      = le_ld32_off(m, 0x04321de8u);
    uint32_t idx      = (cid < 3u) ? cid : 0u;
    c->x[0]           = (uint64_t)le_ld32_off(m, tbl + (idx << 2));
}

static ACNH_HOT void dispatch_leaf_02ad9cb0(Cpu *c) {
    // ldrh w0, [x0, #0x10a]; ret (unsigned 16-bit LE zero-extended to x0)
    uint32_t ea = (uint32_t)c->x[0] + 0x10au;
    c->x[0] = (uint64_t)le_ld16(c->mem + ea);
}
static ACNH_HOT void dispatch_leaf_0100a8a0(Cpu *c) {
    // SceneFactory::getSceneEntry: adrp+add x8,#0x0401c950; mov w9,#0x18; smaddl x0,w1,w9,x8; ret
    c->x[0] = 0x0401c950ull + (uint64_t)((int64_t)(int32_t)(uint32_t)c->x[1] * 24ll);
}

// Unified tiny pure vtable leaf resolver (23 NSO-verified leaves; invoked ONLY on cold dcache miss
// and static call-cache resolution so hot hits pay zero Bloom/mullw overhead).
// Keeps function name `dispatch_try_tiny_leaf` and literal `case 0x...u:` labels for verify_vtable_coverage.py.
static __attribute__((noinline)) GuestFn dispatch_try_tiny_leaf(uint32_t a32) {
    if (__builtin_expect(dispatch_bloom64_test(a32, 0xcbe7da2du, 0x542281004001c023ull) == 0u, 1)) {
        return NULL;
    }
    if (__builtin_expect(dispatch_bloom64_test(a32, 0x40000295u, 0x4401c7e000800000ull) == 0u, 1)) {
        return NULL;
    }
    switch (a32) {
    // Pure 1-insn `ret` no-ops (verified in main NSO)
    case 0x010019c0u:
    case 0x01026120u:
    case 0x01040900u:
    case 0x01078100u:
    case 0x01660e80u:
    case 0x0173b8b0u:
    case 0x02b44b80u:
    case 0x02da5e60u:
    case 0x02da5e70u:
        return dispatch_leaf_noop;
    // Pure `add x0, x0, #0x24; ret` leaves (verified in main NSO)
    case 0x01050110u:
    case 0x01037a50u:
    case 0x01050d90u:
    case 0x0102cfd0u:
        return dispatch_leaf_add24;
    // Constant returners (verified in main NSO)
    case 0x01660e60u:
        return dispatch_leaf_const1;
    case 0x029dad00u:
        return dispatch_leaf_const100;
    case 0x02ae3bf0u:
        return dispatch_leaf_const0;
    // Tiny pure getters (verified in main NSO)
    case 0x0100a8a0u:
        return dispatch_leaf_0100a8a0;
    case 0x029da180u:
        return dispatch_leaf_029da180;
    case 0x02904810u:
        return dispatch_leaf_02904810;
    case 0x029a30d0u:
        return dispatch_leaf_029a30d0;
    case 0x02935010u:
        return dispatch_leaf_02935010;
    case 0x02ad9cb0u:
        return dispatch_leaf_02ad9cb0;
    case 0x02d9f220u:
        return dispatch_leaf_02d9f220;
    default:
        return NULL;
    }
}

__attribute__((noinline)) static GuestFn dispatch_slow(Cpu *c) {
    uint64_t pc = c->pc;
    // Reject corrupted 64-bit BLR targets (upper32 != 0) or NULL immediately:
    // NEVER silently truncate to (uint32_t)pc!
    if (__builtin_expect((pc >> 32) != 0ull || pc == 0ull, 0)) {
        return dispatch_handle_invalid(c, pc);
    }
#ifdef ACNH_SHADOW_ORACLE
    HostFn mock_fn = oracle_mock_find(pc);
    if (__builtin_expect(mock_fn != NULL, 0)) {
        return mock_fn;
    }
#endif
    if (pc >= HLE_BASE && pc < HLE_BASE + HLE_SIZE) {
        int idx = (int)((pc - HLE_BASE) / 16ull);
        if (idx >= 0 && idx < g_hle_slot_count && g_hle_slots[idx].fn) {
            if (g_hle_slots[idx].fast_cacheable) {
#ifdef ACNH_SHADOW_ORACLE
                if (__builtin_expect(g_oracle_bypass_hle == 0 && g_oracle_mock_count == 0, 1))
#endif
                    dcache_insert(c, (uint32_t)pc, g_hle_slots[idx].fn);
                return g_hle_slots[idx].fn;
            }
            rt_unwind_point();
            kernel_sched_point();
            return g_hle_slots[idx].fn;
        }
        rt_unwind_point();
        kernel_sched_point();
        if (idx >= 0 && idx < g_hle_slot_count) {
            return hle_unimplemented;
        }
    }
#ifdef ACNH_SHADOW_ORACLE
    if (__builtin_expect(g_oracle_bypass_hle == 0, 1))
#endif
    {
        GuestFn leaf = dispatch_try_tiny_leaf((uint32_t)pc);
        if (__builtin_expect(leaf != NULL, 0)) {
#ifdef ACNH_SHADOW_ORACLE
            if (__builtin_expect(g_oracle_mock_count == 0, 1))
#endif
                dcache_insert(c, (uint32_t)pc, leaf);
            return leaf;
        }
        HostFn ov = override_ht_find(pc);
        if (ov) {
#ifdef ACNH_SHADOW_ORACLE
            if (__builtin_expect(g_oracle_mock_count == 0, 1))
#endif
                dcache_insert(c, (uint32_t)pc, ov);
            return ov;
        }
    }
    GuestFn f = dispatch_lookup(pc);
#ifdef ACNH_SHADOW_ORACLE
    if (!f && __builtin_expect(g_oracle_bypass_hle != 0, 0)) {
        // Callee was L2-reclaimed (no recompiled body in gen_turbo); fall back to its override.
        HostFn ov_fb = override_ht_find(pc);
        if (ov_fb) return ov_fb;
    }
#endif
    if (!f) {
        return dispatch_handle_invalid(c, pc);
    }
#ifdef ACNH_SHADOW_ORACLE
    if (__builtin_expect(g_oracle_bypass_hle == 0 && g_oracle_mock_count == 0, 1))
#endif
        dcache_insert(c, (uint32_t)pc, f);
    return f;
}

__attribute__((noinline)) static void dispatch_miss(Cpu *c) {
    GuestFn f = dispatch_slow(c);
    TAIL_CALL(f(c));
}

// Direct miss-path entrypoint for acnh_rt.rpl (eliminates redundant 2nd/3rd dcache probe!)
ACNH_HOT void rt_dispatch_miss(Cpu *c) {
    TAIL_CALL(dispatch_miss(c));
}

// Static call-cache resolver for hot_0 direct function pointer cache.
// Returns NULL for dynamically unoverridden sites (0x02967710, 0x02967940) and non-fast-cacheable
// HLE stub slots so those continue routing through dispatch_slow (unwind/sched points).
GuestFn dispatch_resolve_static(uint32_t pc) {
    if (pc == 0u || pc == 0x02967710u || pc == 0x02967940u) {
        return NULL;
    }
#ifdef ACNH_SHADOW_ORACLE
    if (__builtin_expect(g_oracle_bypass_hle != 0 || g_oracle_mock_count != 0, 0)) {
        return NULL;
    }
#endif
    if (pc >= (uint32_t)HLE_BASE && pc < (uint32_t)(HLE_BASE + HLE_SIZE)) {
        int idx = (int)((pc - (uint32_t)HLE_BASE) / 16u);
        if (idx >= 0 && idx < g_hle_slot_count && g_hle_slots[idx].fn && g_hle_slots[idx].fast_cacheable) {
            return g_hle_slots[idx].fn;
        }
        return NULL;
    }
    GuestFn leaf = dispatch_try_tiny_leaf(pc);
    if (leaf) return leaf;
    HostFn ov = override_ht_find((uint64_t)pc);
    if (ov) return ov;
    return dispatch_lookup((uint64_t)pc);
}

GuestFn rt_resolve_fn(Cpu *c, uint32_t pc) {
    (void)c;
    return dispatch_resolve_static(pc);
}

// Pure 2-way inline dcache-first indirect dispatcher (zero Bloom / zero mullw / zero stack frame).
// All 23 tiny leaves are resolved on cold miss in dispatch_slow and cached directly as compact
// `.text.hot` leaf GuestFns, so both non-leaf and tiny-leaf hot calls hit dcache in ~20 insns.
ACNH_HOT void rt_dispatch(Cpu *c) {
#ifdef ACNH_SHADOW_ORACLE
    if (__builtin_expect(g_oracle_bypass_hle != 0 || g_oracle_mock_count != 0, 0)) {
        TAIL_CALL(dispatch_miss(c));
    }
#endif
    uint64_t pc = c->pc;
    if (__builtin_expect((pc >> 32) == 0ull && pc != 0ull, 1)) {
        uint32_t a32 = (uint32_t)pc;
        if (__builtin_expect(a32 == 0x010019c0u, 0)) {
            return;
        }
        uint32_t mask = 0u;
        DispatchCacheEntry *dc = get_dcache(c, &mask);
        uint32_t h = dcache_hash(a32, mask);
        DispatchCacheEntry *e = &dc[h];
        if (__builtin_expect(e[0].addr == a32, 1)) {
            TAIL_CALL(e[0].fn(c));
        }
        if (__builtin_expect(e[1].addr == a32, 1)) {
            TAIL_CALL(e[1].fn(c));
        }
    }
    TAIL_CALL(dispatch_miss(c));
}

void guest_call(Cpu *c, uint64_t addr) {
    uint64_t saved_lr = c->x[30];
    c->x[30] = 0;
    c->pc = addr;
    rt_dispatch(c);
    c->x[30] = saved_lr;
}

// ============================================================================
// Guest symbol cache & HLE guest-visible bump allocator
// ============================================================================

static WiiuMutex *g_sym_mtx = NULL;
static WiiuMutex *g_hle_heap_mtx = NULL;
static uint64_t   g_hle_heap_next = HLE_HEAP;

static void ensure_dispatch_locks(void) {
    if (!g_sym_mtx)      g_sym_mtx      = wiiu_mutex_create();
    if (!g_hle_heap_mtx) g_hle_heap_mtx = wiiu_mutex_create();
}

uint64_t guest_sym(const char *name) {
    static struct {
        const char *name;
        uint64_t    addr;
    } cache[64];

    ensure_dispatch_locks();
    wiiu_mutex_lock(g_sym_mtx);
    for (int i = 0; i < 64 && cache[i].name; i++) {
        if (cache[i].name == name || strcmp(cache[i].name, name) == 0) {
            uint64_t a = cache[i].addr;
            wiiu_mutex_unlock(g_sym_mtx);
            return a;
        }
    }
    wiiu_mutex_unlock(g_sym_mtx);

    uint64_t a = loader_find_symbol(name);
    if (!a) FATAL("guest symbol '%s' not found", name);

    wiiu_mutex_lock(g_sym_mtx);
    for (int i = 0; i < 64; i++) {
        if (!cache[i].name) {
            cache[i].name = name;
            cache[i].addr = a;
            break;
        }
    }
    wiiu_mutex_unlock(g_sym_mtx);
    return a;
}

uint64_t hle_try_alloc_guest(uint64_t size, uint64_t min_reserve) {
    ensure_dispatch_locks();
    wiiu_mutex_lock(g_hle_heap_mtx);
    uint64_t a = g_hle_heap_next;
    uint64_t aligned = (size + 63ull) & ~63ull;
    if (aligned == 0) aligned = 64ull;
    uint64_t limit = (min_reserve < HLE_HEAP_SIZE) ? (HLE_HEAP + HLE_HEAP_SIZE - min_reserve) : HLE_HEAP;
    if (aligned > limit || g_hle_heap_next > limit - aligned) {
        wiiu_mutex_unlock(g_hle_heap_mtx);
        return 0ull;
    }
    g_hle_heap_next += aligned;
    wiiu_mutex_unlock(g_hle_heap_mtx);
    g_zero(a, (size_t)aligned);
    return a;
}

uint64_t hle_alloc_guest(uint64_t size) {
    uint64_t a = hle_try_alloc_guest(size, 0ull);
    if (!a) {
        FATAL("HLE_HEAP exhausted (requested 0x%llx)", (unsigned long long)size);
    }
    return a;
}

void *hle_alloc(uint64_t size) {
    return g_ptr(hle_alloc_guest(size));
}

// ============================================================================
// Fatal diagnostics & traps
// ============================================================================

void rt_fatal_trace(void) {
    Cpu *c = kernel_current_cpu();
#ifndef ACNH_SHADOW_ORACLE
    acnh_fdr_record(FDR_FATAL_TRACE, FDR_SEV_FATAL,
                    c ? (uint32_t)c->pc : 0u,
                    (uint32_t)wiiu_current_core(),
                    c ? c->x[30] : 0ull);
#endif
    if (c) {
        LOG("[fatal] guest pc=0x%llx sp=0x%llx lr=0x%llx core=%d\n",
            (unsigned long long)c->pc, (unsigned long long)c->sp,
            (unsigned long long)c->x[30], wiiu_current_core());
        for (int i = 0; i < 28; i += 4) {
            LOG("  x%-2d %016llx  x%-2d %016llx  x%-2d %016llx  x%-2d %016llx\n",
                i,     (unsigned long long)c->x[i],
                i + 1, (unsigned long long)c->x[i + 1],
                i + 2, (unsigned long long)c->x[i + 2],
                i + 3, (unsigned long long)c->x[i + 3]);
        }
        LOG("  x28 %016llx  x29 %016llx  x30 %016llx\n",
            (unsigned long long)c->x[28], (unsigned long long)c->x[29],
            (unsigned long long)c->x[30]);
        // Walk AArch64 frame pointer chain (x29 -> [fp]=prev_fp, [fp+8]=saved_lr)
        uint64_t fp = c->x[29];
        LOG("[fatal] backtrace:\n");
        for (int depth = 0; depth < 32 && fp >= GUEST_LO && fp + 16 <= GUEST_HI && (fp & 7ull) == 0; depth++) {
            uint64_t next_fp = g_ld64(fp);
            uint64_t lr      = g_ld64(fp + 8);
            uint64_t off     = 0;
            const char *sym  = loader_symbol_at(lr, &off);
            LOG("  #%d lr=0x%08llx (%s+0x%llx) fp=0x%08llx\n",
                depth, (unsigned long long)lr, sym ? sym : "?",
                (unsigned long long)off, (unsigned long long)fp);
            if (next_fp <= fp || next_fp - fp > 0x100000ull) break;
            fp = next_fp;
        }
        // Dump caller frame saved x19 and heap table 0x47178c8..0x4717a00
        if (c->x[29] >= GUEST_LO + 0x20 && c->x[29] + 0x20 <= GUEST_HI) {
            uint64_t f0 = c->x[29];
            uint64_t saved_x20 = g_ld64(f0 - 0x10);
            uint64_t saved_x19 = g_ld64(f0 - 0x08);
            LOG("[fatal] caller saved_x20=0x%08llx saved_x19=0x%08llx\n",
                (unsigned long long)saved_x20, (unsigned long long)saved_x19);
            if (saved_x19 >= GUEST_LO && saved_x19 + 0x60 <= GUEST_HI) {
                LOG("[fatal] [saved_x19+0..0x58]:\n");
                for (uint64_t o = 0; o < 0x60; o += 16) {
                    LOG("  +0x%02llx: %016llx %016llx\n",
                        (unsigned long long)o,
                        (unsigned long long)g_ld64(saved_x19 + o),
                        (unsigned long long)g_ld64(saved_x19 + o + 8));
                }
            }
        }
    }
#ifndef ACNH_SHADOW_ORACLE
    acnh_fdr_dump_tail(24);
#endif
    wiiu_log_flush_sync();
#ifdef __WIIU__
    {
        extern const char *wiiu_log_last_fatal(void);
        static char fatal_buf[256];
        const char *reason = wiiu_log_last_fatal();
        uint64_t pc = c ? c->pc : 0ull;
        uint64_t lr = c ? c->x[30] : 0ull;
        snprintf(fatal_buf, sizeof(fatal_buf),
                 "ACNH Wii U FATAL (C%d):\n"
                 "%.128s\n"
                 "pc=0x%08llx lr=0x%08llx\n"
                 "Full trace: SD:/acnh_wiiu.log",
                 wiiu_current_core(),
                 reason ? reason : "unknown",
                 (unsigned long long)pc,
                 (unsigned long long)lr);
        OSFatal(fatal_buf);
    }
    for (;;) wiiu_sleep_ns(1000000000ull);
#else
    abort();
#endif
}

void rt_udf(Cpu *c, uint64_t pc) {
    (void)c;
    FATAL("undefined instruction / trap at 0x%llx", (unsigned long long)pc);
}

void rt_brk(Cpu *c, uint32_t imm, uint64_t pc) {
    (void)c;
    FATAL("brk #%u at 0x%llx", imm, (unsigned long long)pc);
}
