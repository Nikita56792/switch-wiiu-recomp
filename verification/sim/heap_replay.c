/*
 * heap_replay.c — Offline faithful sead::ExpHeap + ACNH Wii U retail spill/eviction simulator.
 *
 * Mirrors acnh-wiiu/runtime/core/loader.c retail memory architecture:
 *   - sead::ExpHeap allocator: 0x20-byte MemBlock headers, 0x108-byte ExpHeap header,
 *     head (dir=0) & reverse tail (dir=1) first-fit, power-of-2 alignment,
 *     coalescing on free, adjust() tail shrink, exact free_bytes & max_alloc_bytes.
 *   - Retail heap hierarchy: AppStaticHeap, ResUnitMgr, StaticResUnitMgr, UIIconResMgr,
 *     UIHeap, UIStageHeap, MsgHeap, MsgHeapTextRes, MsgARes, ForXLinkAsset,
 *     ResMgr_CompWeak (+ eagerly reserved 12.00 MiB CharactorAnimation tail arena),
 *     Scene, XLink::Objects.
 *   - Spill/eviction cascade:
 *       1) Pre-alloc filters (StaticResUnitMgr Fence/FldUnitRoad; ResUnitMgr FldOutSea/_pbc)
 *       2) ares::HeapMgr::tryEvictUnused (LRU unused eviction + retry parent)
 *       3) ResMgr_CompWeak spill (CharactorAnimation -> 12 MiB tail arena)
 *       4) CompWeak priority eviction (Shader[4] > Effect[3] > Sound[2] > Other[1],
 *          protecting unpacked Shader/Park_UBER_All.Nin_NX_NVN)
 *       5) Cross-pool sibling LRU eviction (ResUnitMgr/StaticResUnitMgr/ForXLinkAsset/UIIconResMgr)
 *       6) StaticResUnitMgr PltTree/PltWeed/UnitIcon -> ResUnitMgr fallback
 *       7) ResUnitMgr <=1 MiB -> ForXLinkAsset reverse-tail fallback
 *       8) XLink::Objects 24K cap + 32K->16K->Scene fallback
 *       9) Actor/Scene -> UIStageHeap spill + scene-boundary drain
 *
 * Build: clang -std=c11 -O2 -Wall -Wextra -Werror heap_replay.c -o heap_replay
 * Usage:
 *   heap_replay <trace.bin>       Single binary HTRC stream -> JSON object
 *   heap_replay -                 Single binary HTRC stream from stdin -> JSON object
 *   heap_replay --batch           Multiple length-prefixed HTRC streams from stdin -> JSON array
 *   heap_replay --self-test       Run built-in allocator & cascade unit tests
 */

#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HEAP_TRACE_MAGIC 0x48545243u /* "HTRC" */
#define HEAP_TRACE_VER   1u

#define SEAD_MEMBLOCK_HDR 0x20ull
#define SEAD_EXPHEAP_HDR  0x108ull
#define SEAD_MIN_SPLIT    0x28ull /* 0x20 header + 8 bytes min free payload */
#define CHAR_ANIM_ARENA_SZ (12ull << 20)

enum HeapSimOp {
    OP_HEAP_CREATE  = 1,
    OP_ALLOC        = 2,
    OP_FREE         = 3,
    OP_ADJUST       = 4,
    OP_HEAP_DESTROY = 5,
    OP_STAGE        = 6,
    OP_EVICT        = 7,
    OP_RESET_HEAP   = 8,
};

enum HeapSimFlags {
    EV_FLAG_WEAK_EVICTABLE = 1u << 0,
    EV_FLAG_ARES_LRU       = 1u << 1,
    EV_FLAG_ARES_UNUSED    = 1u << 2,
    EV_FLAG_ALLOW_SPILL    = 1u << 3,
    EV_FLAG_ACTOR_SPILL    = 1u << 4,
    EV_FLAG_EAGER_CHARANIM = 1u << 5,
};

enum StageFlags {
    STAGE_FLAG_SCENE_BOUNDARY = 1u << 0,
    STAGE_FLAG_SNAPSHOT       = 1u << 1,
};

enum EvictOpFlags {
    EVICT_MARK_UNUSED    = 0u,
    EVICT_FORCE_LRU      = 1u,
    EVICT_COMPWEAK_SWEEP = 2u,
};

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t event_count; /* 0 = read until EOF (single-stream mode) */
} HeapTraceHeader;

typedef struct {
    uint8_t  op;
    uint8_t  dir;       /* 0 = head, 1 = tail (reverse) */
    uint16_t flags;
    uint32_t align;     /* power-of-2 alignment (0 -> 8) */
    uint64_t obj_id;    /* block or heap ID */
    uint64_t parent_id; /* parent heap ID (0 = virtual root) */
    uint64_t size;      /* requested bytes (0 = auto-max for OP_HEAP_CREATE) */
    char     name[48];
} HeapSimEvent;

_Static_assert(sizeof(HeapTraceHeader) == 16, "HeapTraceHeader must be 16 bytes");
_Static_assert(sizeof(HeapSimEvent) == 80, "HeapSimEvent must be 80 bytes");

/* -------------------------------------------------------------------------- */
/* Helpers                                                                    */
/* -------------------------------------------------------------------------- */

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + (a - 1ull)) & ~(a - 1ull);
}

static inline uint64_t align_down(uint64_t v, uint64_t a) {
    return v & ~(a - 1ull);
}

static inline uint64_t norm_align(uint32_t a) {
    if (a < 8u) return 8ull;
    uint64_t p = 8ull;
    while (p < (uint64_t)a && p < (1ull << 24)) p <<= 1;
    return p;
}

static bool starts_with(const char *s, const char *pfx) {
    size_t n = strlen(pfx);
    return strncmp(s, pfx, n) == 0;
}

static bool weak_name_evictable(const char *nm) {
    if (!nm || !nm[0]) return false;
    /* W22 (loader.c:4647): never evict unpacked live Park_UBER_All shader archive */
    if (strcmp(nm, "Shader/Park_UBER_All.Nin_NX_NVN") == 0) return false;
    return true;
}

static uint8_t weak_evict_prio(const char *nm) {
    if (!weak_name_evictable(nm)) return 0u;
    if (starts_with(nm, "Shader/")) return 4u;
    if (starts_with(nm, "Effect/")) return 3u;
    if (starts_with(nm, "Sound/"))  return 2u;
    return 1u;
}

/* -------------------------------------------------------------------------- */
/* Data Structures                                                            */
/* -------------------------------------------------------------------------- */

typedef struct {
    uint64_t start;
    uint64_t end;
} FreeSpan;

typedef struct {
    uint64_t obj_id;
    int32_t  heap_idx;      /* hosting heap */
    int32_t  orig_heap_idx; /* requesting pool */
    uint64_t raw_start;
    uint64_t raw_end;
    uint64_t user_ptr;
    uint64_t req_size;
    uint32_t lru_seq;
    uint16_t flags;
    uint8_t  dir;
    uint8_t  alive;
    uint8_t  spilled;
    uint8_t  weak_prio;
    uint8_t  is_scene_spill;
    uint8_t  _pad;
    int32_t  child_heap_idx; /* >=0 if backing a child ExpHeap */
    char     name[48];
} UsedBlock;

typedef enum {
    ROLE_GENERIC = 0,
    ROLE_APP_STATIC,
    ROLE_RES_UNIT,
    ROLE_STATIC_RES_UNIT,
    ROLE_UI_ICON,
    ROLE_UI_HEAP,
    ROLE_UI_STAGE,
    ROLE_MSG_HEAP,
    ROLE_MSG_TEXT_RES,
    ROLE_MSG_ARES,
    ROLE_FOR_XLINK,
    ROLE_COMP_WEAK,
    ROLE_CHAR_ANIM_ARENA,
    ROLE_SCENE,
    ROLE_XLINK_OBJECTS,
    ROLE_CONTAINER,
} HeapRole;

typedef struct {
    uint64_t obj_id;
    int32_t  parent_idx;
    int32_t  parent_blk_idx;
    uint64_t base_addr;
    uint64_t total_size;
    uint64_t usable_start;
    uint64_t usable_end;
    FreeSpan *free_spans;
    uint32_t nfree;
    uint32_t cap_free;
    uint64_t cur_used_bytes; /* sum of (raw_end - raw_start) */
    uint64_t peak_used_bytes;
    uint64_t min_free_bytes;
    uint64_t min_maxalloc_bytes;
    uint32_t spills_in;
    uint32_t spills_out;
    uint32_t evicts;
    uint32_t ooms;
    HeapRole role;
    uint8_t  alive;
    uint8_t  is_ares_pool;
    uint8_t  monitored;
    uint8_t  _pad;
    char     name[48];
} SimHeap;

typedef struct {
    uint64_t key;
    int32_t  val; /* index into blocks or heaps */
    uint8_t  state; /* 0=empty, 1=used, 2=tombstone */
} U64MapSlot;

typedef struct {
    U64MapSlot *slots;
    uint32_t    cap;
    uint32_t    count;
    uint32_t    used_or_tomb;
} U64Map;

typedef struct {
    SimHeap   *heaps;
    uint32_t   nheaps;
    uint32_t   cap_heaps;

    UsedBlock *blocks;
    uint32_t   nblocks;
    uint32_t   cap_blocks;

    U64Map     heap_map;
    U64Map     block_map;

    /* Named retail heap indices (-1 if not created) */
    int32_t    idx_app_static;
    int32_t    idx_res_unit;
    int32_t    idx_static_res_unit;
    int32_t    idx_ui_icon;
    int32_t    idx_ui_heap;
    int32_t    idx_ui_stage;
    int32_t    idx_msg_heap;
    int32_t    idx_msg_text_res;
    int32_t    idx_msg_ares;
    int32_t    idx_for_xlink;
    int32_t    idx_comp_weak;
    int32_t    idx_char_anim_arena;
    int32_t    idx_scene;
    int32_t    idx_xlink_objects;

    uint64_t   next_virtual_base;
    uint64_t   next_internal_id;
    uint32_t   lru_clock;

    uint32_t   total_spills;
    uint32_t   total_evicts;
    uint32_t   total_ooms;
    uint32_t   stage_count;
    char       cur_stage[48];
} SimState;

/* -------------------------------------------------------------------------- */
/* Open-Addressed u64 -> int32 Map                                            */
/* -------------------------------------------------------------------------- */

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

static void u64map_init(U64Map *m, uint32_t cap) {
    uint32_t p = 64u;
    while (p < cap) p <<= 1;
    m->slots = (U64MapSlot *)calloc(p, sizeof(U64MapSlot));
    m->cap = p;
    m->count = 0u;
    m->used_or_tomb = 0u;
}

static void u64map_free(U64Map *m) {
    free(m->slots);
    m->slots = NULL;
    m->cap = m->count = m->used_or_tomb = 0u;
}

static void u64map_rehash(U64Map *m, uint32_t new_cap) {
    U64MapSlot *old_slots = m->slots;
    uint32_t old_cap = m->cap;
    m->slots = (U64MapSlot *)calloc(new_cap, sizeof(U64MapSlot));
    m->cap = new_cap;
    m->count = 0u;
    m->used_or_tomb = 0u;
    uint32_t mask = new_cap - 1u;
    for (uint32_t i = 0; i < old_cap; i++) {
        if (old_slots[i].state == 1u) {
            uint32_t pos = (uint32_t)hash_u64(old_slots[i].key) & mask;
            while (m->slots[pos].state == 1u) pos = (pos + 1u) & mask;
            m->slots[pos] = old_slots[i];
            m->count++;
            m->used_or_tomb++;
        }
    }
    free(old_slots);
}

static void u64map_put(U64Map *m, uint64_t key, int32_t val) {
    if ((m->used_or_tomb + 1u) * 10u >= m->cap * 7u) {
        uint32_t next_cap = (m->count * 2u >= m->cap) ? (m->cap * 2u) : m->cap;
        u64map_rehash(m, next_cap);
    }
    uint32_t mask = m->cap - 1u;
    uint32_t pos = (uint32_t)hash_u64(key) & mask;
    uint32_t first_tomb = UINT32_MAX;
    for (;;) {
        uint8_t st = m->slots[pos].state;
        if (st == 0u) {
            uint32_t dst = (first_tomb != UINT32_MAX) ? first_tomb : pos;
            if (m->slots[dst].state == 0u) m->used_or_tomb++;
            m->slots[dst].key = key;
            m->slots[dst].val = val;
            m->slots[dst].state = 1u;
            m->count++;
            return;
        }
        if (st == 1u && m->slots[pos].key == key) {
            m->slots[pos].val = val;
            return;
        }
        if (st == 2u && first_tomb == UINT32_MAX) first_tomb = pos;
        pos = (pos + 1u) & mask;
    }
}

static int32_t u64map_get(const U64Map *m, uint64_t key) {
    if (!m->cap) return -1;
    uint32_t mask = m->cap - 1u;
    uint32_t pos = (uint32_t)hash_u64(key) & mask;
    for (;;) {
        uint8_t st = m->slots[pos].state;
        if (st == 0u) return -1;
        if (st == 1u && m->slots[pos].key == key) return m->slots[pos].val;
        pos = (pos + 1u) & mask;
    }
}

static void u64map_del(U64Map *m, uint64_t key) {
    if (!m->cap) return;
    uint32_t mask = m->cap - 1u;
    uint32_t pos = (uint32_t)hash_u64(key) & mask;
    for (;;) {
        uint8_t st = m->slots[pos].state;
        if (st == 0u) return;
        if (st == 1u && m->slots[pos].key == key) {
            m->slots[pos].state = 2u;
            m->count--;
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

/* -------------------------------------------------------------------------- */
/* Faithful sead::ExpHeap Core                                                */
/* -------------------------------------------------------------------------- */

static void free_spans_reserve(SimHeap *h, uint32_t need) {
    if (need <= h->cap_free) return;
    uint32_t ncap = h->cap_free ? h->cap_free * 2u : 16u;
    while (ncap < need) ncap *= 2u;
    h->free_spans = (FreeSpan *)realloc(h->free_spans, (size_t)ncap * sizeof(FreeSpan));
    h->cap_free = ncap;
}

static uint64_t exp_free_bytes(const SimHeap *h) {
    uint64_t sum = 0ull;
    for (uint32_t i = 0; i < h->nfree; i++) {
        uint64_t len = h->free_spans[i].end - h->free_spans[i].start;
        if (len > SEAD_MEMBLOCK_HDR) sum += (len - SEAD_MEMBLOCK_HDR);
    }
    return sum;
}

static uint64_t exp_max_alloc_bytes(const SimHeap *h, uint64_t align) {
    if (align < 8ull) align = 8ull;
    uint64_t best = 0ull;
    for (uint32_t i = 0; i < h->nfree; i++) {
        uint64_t s = h->free_spans[i].start;
        uint64_t e = h->free_spans[i].end;
        if (e <= s + SEAD_MEMBLOCK_HDR) continue;
        uint64_t u = align_up(s + SEAD_MEMBLOCK_HDR, align);
        if (u < e) {
            uint64_t avail = e - u;
            if (avail > best) best = avail;
        }
    }
    return best;
}

static void exp_update_watermarks(SimHeap *h) {
    if (!h->alive) return;
    uint64_t fb = exp_free_bytes(h);
    uint64_t ma = exp_max_alloc_bytes(h, 8ull);
    if (fb < h->min_free_bytes) h->min_free_bytes = fb;
    if (ma < h->min_maxalloc_bytes) h->min_maxalloc_bytes = ma;
    if (h->cur_used_bytes > h->peak_used_bytes) h->peak_used_bytes = h->cur_used_bytes;
}

static void exp_free_span(SimHeap *h, uint64_t start, uint64_t end) {
    if (end <= start) return;
    /* Binary search for first free span with span.start >= start */
    uint32_t lo = 0u, hi = h->nfree;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        if (h->free_spans[mid].start < start) lo = mid + 1u;
        else hi = mid;
    }
    bool merge_prev = (lo > 0u && h->free_spans[lo - 1u].end == start);
    bool merge_next = (lo < h->nfree && end == h->free_spans[lo].start);
    if (merge_prev && merge_next) {
        h->free_spans[lo - 1u].end = h->free_spans[lo].end;
        if (lo + 1u < h->nfree) {
            memmove(&h->free_spans[lo], &h->free_spans[lo + 1u],
                    (size_t)(h->nfree - lo - 1u) * sizeof(FreeSpan));
        }
        h->nfree--;
    } else if (merge_prev) {
        h->free_spans[lo - 1u].end = end;
    } else if (merge_next) {
        h->free_spans[lo].start = start;
    } else {
        free_spans_reserve(h, h->nfree + 1u);
        if (lo < h->nfree) {
            memmove(&h->free_spans[lo + 1u], &h->free_spans[lo],
                    (size_t)(h->nfree - lo) * sizeof(FreeSpan));
        }
        h->free_spans[lo].start = start;
        h->free_spans[lo].end = end;
        h->nfree++;
    }
}

static bool exp_alloc_span(SimHeap *h, uint64_t req_size, uint64_t align, uint8_t dir,
                           uint64_t *out_raw_start, uint64_t *out_raw_end, uint64_t *out_user) {
    if (!h->alive || h->nfree == 0u) return false;
    align = (align < 8ull) ? 8ull : align;
    uint64_t sz = (req_size == 0ull) ? 8ull : align_up(req_size, 8ull);

    if (dir == 0u) {
        /* Head first-fit (low to high) */
        for (uint32_t i = 0; i < h->nfree; i++) {
            uint64_t s = h->free_spans[i].start;
            uint64_t e = h->free_spans[i].end;
            if (e <= s + SEAD_MEMBLOCK_HDR) continue;
            uint64_t u = align_up(s + SEAD_MEMBLOCK_HDR, align);
            if (u > e || e - u < sz) continue;
            uint64_t b_start = u - SEAD_MEMBLOCK_HDR;
            uint64_t b_end   = u + sz;
            uint64_t raw_start = s;
            uint64_t raw_end   = e;
            bool keep_pfx = (b_start >= s + SEAD_MIN_SPLIT);
            bool keep_sfx = (e >= b_end + SEAD_MIN_SPLIT);
            if (keep_pfx) raw_start = b_start;
            if (keep_sfx) raw_end   = b_end;

            if (keep_pfx && keep_sfx) {
                free_spans_reserve(h, h->nfree + 1u);
                if (i + 1u < h->nfree) {
                    memmove(&h->free_spans[i + 2u], &h->free_spans[i + 1u],
                            (size_t)(h->nfree - i - 1u) * sizeof(FreeSpan));
                }
                h->free_spans[i].start = s;
                h->free_spans[i].end   = b_start;
                h->free_spans[i + 1u].start = b_end;
                h->free_spans[i + 1u].end   = e;
                h->nfree++;
            } else if (keep_pfx) {
                h->free_spans[i].end = b_start;
            } else if (keep_sfx) {
                h->free_spans[i].start = b_end;
            } else {
                if (i + 1u < h->nfree) {
                    memmove(&h->free_spans[i], &h->free_spans[i + 1u],
                            (size_t)(h->nfree - i - 1u) * sizeof(FreeSpan));
                }
                h->nfree--;
            }
            *out_raw_start = raw_start;
            *out_raw_end   = raw_end;
            *out_user      = u;
            h->cur_used_bytes += (raw_end - raw_start);
            return true;
        }
    } else {
        /* Reverse tail first-fit (high to low) */
        for (uint32_t rev = h->nfree; rev > 0u; rev--) {
            uint32_t i = rev - 1u;
            uint64_t s = h->free_spans[i].start;
            uint64_t e = h->free_spans[i].end;
            if (e < s + SEAD_MEMBLOCK_HDR + sz) continue;
            uint64_t u = align_down(e - sz, align);
            if (u < s + SEAD_MEMBLOCK_HDR) continue;
            uint64_t b_start = u - SEAD_MEMBLOCK_HDR;
            uint64_t b_end   = u + sz;
            uint64_t raw_start = s;
            uint64_t raw_end   = e;
            bool keep_pfx = (b_start >= s + SEAD_MIN_SPLIT);
            bool keep_sfx = (e >= b_end + SEAD_MIN_SPLIT);
            if (keep_pfx) raw_start = b_start;
            if (keep_sfx) raw_end   = b_end;

            if (keep_pfx && keep_sfx) {
                free_spans_reserve(h, h->nfree + 1u);
                if (i + 1u < h->nfree) {
                    memmove(&h->free_spans[i + 2u], &h->free_spans[i + 1u],
                            (size_t)(h->nfree - i - 1u) * sizeof(FreeSpan));
                }
                h->free_spans[i].start = s;
                h->free_spans[i].end   = b_start;
                h->free_spans[i + 1u].start = b_end;
                h->free_spans[i + 1u].end   = e;
                h->nfree++;
            } else if (keep_pfx) {
                h->free_spans[i].end = b_start;
            } else if (keep_sfx) {
                h->free_spans[i].start = b_end;
            } else {
                if (i + 1u < h->nfree) {
                    memmove(&h->free_spans[i], &h->free_spans[i + 1u],
                            (size_t)(h->nfree - i - 1u) * sizeof(FreeSpan));
                }
                h->nfree--;
            }
            *out_raw_start = raw_start;
            *out_raw_end   = raw_end;
            *out_user      = u;
            h->cur_used_bytes += (raw_end - raw_start);
            return true;
        }
    }
    return false;
}

/* -------------------------------------------------------------------------- */
/* Simulator State Management                                                 */
/* -------------------------------------------------------------------------- */

static void sim_init(SimState *st) {
    memset(st, 0, sizeof(*st));
    u64map_init(&st->heap_map, 256u);
    u64map_init(&st->block_map, 4096u);
    st->idx_app_static = -1;
    st->idx_res_unit = -1;
    st->idx_static_res_unit = -1;
    st->idx_ui_icon = -1;
    st->idx_ui_heap = -1;
    st->idx_ui_stage = -1;
    st->idx_msg_heap = -1;
    st->idx_msg_text_res = -1;
    st->idx_msg_ares = -1;
    st->idx_for_xlink = -1;
    st->idx_comp_weak = -1;
    st->idx_char_anim_arena = -1;
    st->idx_scene = -1;
    st->idx_xlink_objects = -1;
    st->next_virtual_base = 0x10000000ull;
    st->next_internal_id = 0x9000000000000000ull;
    snprintf(st->cur_stage, sizeof(st->cur_stage), "BOOT");
}

static void sim_destroy(SimState *st) {
    for (uint32_t i = 0; i < st->nheaps; i++) {
        free(st->heaps[i].free_spans);
    }
    free(st->heaps);
    free(st->blocks);
    u64map_free(&st->heap_map);
    u64map_free(&st->block_map);
}

static int32_t alloc_block_slot(SimState *st) {
    if (st->nblocks >= st->cap_blocks) {
        uint32_t ncap = st->cap_blocks ? st->cap_blocks * 2u : 2048u;
        st->blocks = (UsedBlock *)realloc(st->blocks, (size_t)ncap * sizeof(UsedBlock));
        st->cap_blocks = ncap;
    }
    int32_t idx = (int32_t)st->nblocks++;
    memset(&st->blocks[idx], 0, sizeof(UsedBlock));
    st->blocks[idx].child_heap_idx = -1;
    return idx;
}

static int32_t alloc_heap_slot(SimState *st) {
    if (st->nheaps >= st->cap_heaps) {
        uint32_t ncap = st->cap_heaps ? st->cap_heaps * 2u : 64u;
        st->heaps = (SimHeap *)realloc(st->heaps, (size_t)ncap * sizeof(SimHeap));
        st->cap_heaps = ncap;
    }
    int32_t idx = (int32_t)st->nheaps++;
    memset(&st->heaps[idx], 0, sizeof(SimHeap));
    st->heaps[idx].parent_idx = -1;
    st->heaps[idx].parent_blk_idx = -1;
    return idx;
}

static HeapRole classify_heap_role(const char *nm, uint8_t *out_ares, uint8_t *out_monitored) {
    *out_ares = 0u;
    *out_monitored = 0u;
    if (strcmp(nm, "AppStaticHeap") == 0)       { *out_monitored = 1u; return ROLE_APP_STATIC; }
    if (strcmp(nm, "ResUnitMgr") == 0)          { *out_ares = 1u; *out_monitored = 1u; return ROLE_RES_UNIT; }
    if (strcmp(nm, "StaticResUnitMgr") == 0)    { *out_ares = 1u; *out_monitored = 1u; return ROLE_STATIC_RES_UNIT; }
    if (strcmp(nm, "UIIconResMgr") == 0)        { *out_ares = 1u; *out_monitored = 1u; return ROLE_UI_ICON; }
    if (strcmp(nm, "UIHeap") == 0)              { return ROLE_UI_HEAP; }
    if (strcmp(nm, "UIStageHeap") == 0)         { *out_monitored = 1u; return ROLE_UI_STAGE; }
    if (strcmp(nm, "MsgHeap") == 0)             { *out_monitored = 1u; return ROLE_MSG_HEAP; }
    if (strcmp(nm, "MsgHeapTextRes") == 0)      { return ROLE_MSG_TEXT_RES; }
    if (strcmp(nm, "MsgARes") == 0)             { *out_monitored = 1u; return ROLE_MSG_ARES; }
    if (strcmp(nm, "ForXLinkAsset") == 0)       { *out_ares = 1u; *out_monitored = 1u; return ROLE_FOR_XLINK; }
    if (strcmp(nm, "ResMgr_CompWeak") == 0)     { *out_monitored = 1u; return ROLE_COMP_WEAK; }
    if (strcmp(nm, "CharAnimArena") == 0)       { *out_monitored = 1u; return ROLE_CHAR_ANIM_ARENA; }
    if (strcmp(nm, "Scene") == 0)               { return ROLE_SCENE; }
    if (strcmp(nm, "XLink::Objects") == 0)      { *out_monitored = 1u; return ROLE_XLINK_OBJECTS; }
    if (strcmp(nm, "cSys") == 0 || strcmp(nm, "cGfx") == 0 || strcmp(nm, "cRes") == 0 ||
        strcmp(nm, "cSnd") == 0 || strcmp(nm, "cScene") == 0 || strcmp(nm, "cOthers") == 0 ||
        strcmp(nm, "RootHeap") == 0) {
        return ROLE_CONTAINER;
    }
    return ROLE_GENERIC;
}

static bool sim_free_block_idx(SimState *st, int32_t bidx);

static void sim_destroy_heap_idx(SimState *st, int32_t hidx) {
    if (hidx < 0 || (uint32_t)hidx >= st->nheaps) return;
    SimHeap *h = &st->heaps[hidx];
    if (!h->alive) return;

    /* Destroy any live child heaps first */
    for (uint32_t i = 0; i < st->nheaps; i++) {
        if (st->heaps[i].alive && st->heaps[i].parent_idx == hidx) {
            sim_destroy_heap_idx(st, (int32_t)i);
        }
    }
    /* Mark all blocks belonging to this heap dead */
    for (uint32_t i = 0; i < st->nblocks; i++) {
        UsedBlock *b = &st->blocks[i];
        if (b->alive && b->heap_idx == hidx) {
            b->alive = 0u;
            u64map_del(&st->block_map, b->obj_id);
        }
    }
    /* If this was UIStageHeap or Scene, also drain scene spills hosted elsewhere */
    if (h->role == ROLE_SCENE && st->idx_ui_stage >= 0) {
        for (uint32_t i = 0; i < st->nblocks; i++) {
            UsedBlock *b = &st->blocks[i];
            if (b->alive && b->is_scene_spill && b->heap_idx == st->idx_ui_stage) {
                sim_free_block_idx(st, (int32_t)i);
            }
        }
    }

    int32_t pblk = h->parent_blk_idx;
    uint64_t hid = h->obj_id;
    h->alive = 0u;
    h->nfree = 0u;
    h->cur_used_bytes = 0ull;
    u64map_del(&st->heap_map, hid);

    if (st->idx_ui_stage == hidx) st->idx_ui_stage = -1;
    if (st->idx_scene == hidx)    st->idx_scene = -1;

    if (pblk >= 0 && (uint32_t)pblk < st->nblocks && st->blocks[pblk].alive) {
        st->blocks[pblk].child_heap_idx = -1;
        sim_free_block_idx(st, pblk);
    }
}

static bool sim_free_block_idx(SimState *st, int32_t bidx) {
    if (bidx < 0 || (uint32_t)bidx >= st->nblocks) return false;
    UsedBlock *b = &st->blocks[bidx];
    if (!b->alive) return false;

    if (b->child_heap_idx >= 0) {
        int32_t ch = b->child_heap_idx;
        b->child_heap_idx = -1;
        sim_destroy_heap_idx(st, ch);
        if (!b->alive) return true;
    }

    int32_t hidx = b->heap_idx;
    uint64_t rstart = b->raw_start;
    uint64_t rend   = b->raw_end;
    uint64_t oid    = b->obj_id;

    b->alive = 0u;
    u64map_del(&st->block_map, oid);

    if (hidx >= 0 && (uint32_t)hidx < st->nheaps && st->heaps[hidx].alive) {
        SimHeap *h = &st->heaps[hidx];
        uint64_t span_len = rend - rstart;
        if (h->cur_used_bytes >= span_len) h->cur_used_bytes -= span_len;
        else h->cur_used_bytes = 0ull;
        exp_free_span(h, rstart, rend);
    }
    return true;
}

static int32_t sim_create_heap_internal(SimState *st, uint64_t obj_id, int32_t parent_idx,
                                        uint64_t req_size, uint64_t align, uint8_t dir,
                                        const char *name, bool eager_charanim);

static int32_t sim_create_heap_internal(SimState *st, uint64_t obj_id, int32_t parent_idx,
                                        uint64_t req_size, uint64_t align, uint8_t dir,
                                        const char *name, bool eager_charanim) {
    uint64_t base = 0ull;
    uint64_t total_sz = req_size;
    int32_t parent_blk_idx = -1;

    if (parent_idx >= 0) {
        SimHeap *ph = &st->heaps[parent_idx];
        if (!ph->alive) return -1;
        uint64_t al = (align < 8ull) ? 8ull : align;
        if (total_sz == 0ull) {
            /* Auto-max: take largest allocatable block in parent */
            uint64_t ma = exp_max_alloc_bytes(ph, al);
            if (ma <= SEAD_EXPHEAP_HDR + SEAD_MEMBLOCK_HDR) return -1;
            total_sz = align_down(ma, 8ull);
        }
        uint64_t rstart = 0ull, rend = 0ull, uptr = 0ull;
        if (!exp_alloc_span(ph, total_sz, al, dir, &rstart, &rend, &uptr)) {
            return -1;
        }
        exp_update_watermarks(ph);
        parent_blk_idx = alloc_block_slot(st);
        UsedBlock *pb = &st->blocks[parent_blk_idx];
        pb->obj_id        = st->next_internal_id++;
        pb->heap_idx      = parent_idx;
        pb->orig_heap_idx = parent_idx;
        pb->raw_start     = rstart;
        pb->raw_end       = rend;
        pb->user_ptr      = uptr;
        pb->req_size      = total_sz;
        pb->dir           = dir;
        pb->alive         = 1u;
        snprintf(pb->name, sizeof(pb->name), "%s", name);
        u64map_put(&st->block_map, pb->obj_id, parent_blk_idx);
        base = uptr;
    } else {
        if (total_sz < SEAD_EXPHEAP_HDR + 64ull) total_sz = SEAD_EXPHEAP_HDR + 64ull;
        base = align_up(st->next_virtual_base, 0x1000ull);
        st->next_virtual_base = align_up(base + total_sz + 0x1000ull, 0x1000ull);
    }

    int32_t hidx = alloc_heap_slot(st);
    SimHeap *h = &st->heaps[hidx];
    h->obj_id         = obj_id;
    h->parent_idx     = parent_idx;
    h->parent_blk_idx = parent_blk_idx;
    h->base_addr      = base;
    h->total_size     = total_sz;
    h->usable_start   = align_up(base + SEAD_EXPHEAP_HDR, 8ull);
    h->usable_end     = base + total_sz;
    if (h->usable_end < h->usable_start) h->usable_end = h->usable_start;
    h->alive          = 1u;
    snprintf(h->name, sizeof(h->name), "%s", name);
    h->role = classify_heap_role(h->name, &h->is_ares_pool, &h->monitored);

    if (h->usable_end > h->usable_start) {
        exp_free_span(h, h->usable_start, h->usable_end);
    }
    h->min_free_bytes     = exp_free_bytes(h);
    h->min_maxalloc_bytes = exp_max_alloc_bytes(h, 8ull);
    h->peak_used_bytes    = 0ull;

    if (parent_blk_idx >= 0) {
        st->blocks[parent_blk_idx].child_heap_idx = hidx;
    }
    u64map_put(&st->heap_map, obj_id, hidx);

    switch (h->role) {
        case ROLE_APP_STATIC:      st->idx_app_static = hidx; break;
        case ROLE_RES_UNIT:        st->idx_res_unit = hidx; break;
        case ROLE_STATIC_RES_UNIT: st->idx_static_res_unit = hidx; break;
        case ROLE_UI_ICON:         st->idx_ui_icon = hidx; break;
        case ROLE_UI_HEAP:         st->idx_ui_heap = hidx; break;
        case ROLE_UI_STAGE:        st->idx_ui_stage = hidx; break;
        case ROLE_MSG_HEAP:        st->idx_msg_heap = hidx; break;
        case ROLE_MSG_TEXT_RES:    st->idx_msg_text_res = hidx; break;
        case ROLE_MSG_ARES:        st->idx_msg_ares = hidx; break;
        case ROLE_FOR_XLINK:       st->idx_for_xlink = hidx; break;
        case ROLE_COMP_WEAK:       st->idx_comp_weak = hidx; break;
        case ROLE_CHAR_ANIM_ARENA: st->idx_char_anim_arena = hidx; break;
        case ROLE_SCENE:           st->idx_scene = hidx; break;
        case ROLE_XLINK_OBJECTS:   st->idx_xlink_objects = hidx; break;
        default: break;
    }

    /* Eagerly reserve 12.00 MiB CharactorAnimation tail arena in ResMgr_CompWeak (loader.c:4919) */
    if (h->role == ROLE_COMP_WEAK && eager_charanim && st->idx_char_anim_arena < 0) {
        uint64_t arena_id = st->next_internal_id++;
        int32_t aidx = sim_create_heap_internal(st, arena_id, hidx, CHAR_ANIM_ARENA_SZ,
                                                8ull, 1u, "CharAnimArena", false);
        if (aidx >= 0) {
            st->idx_char_anim_arena = aidx;
        }
    }

    return hidx;
}

static void sim_adjust_heap(SimState *st, int32_t hidx) {
    if (hidx < 0 || (uint32_t)hidx >= st->nheaps) return;
    SimHeap *h = &st->heaps[hidx];
    if (!h->alive) return;

    uint64_t max_end = h->usable_start;
    for (uint32_t i = 0; i < st->nblocks; i++) {
        const UsedBlock *b = &st->blocks[i];
        if (b->alive && b->heap_idx == hidx && b->raw_end > max_end) {
            max_end = b->raw_end;
        }
    }
    max_end = align_up(max_end, 8ull);
    if (max_end >= h->usable_end) return;

    /* Trim trailing free span */
    if (h->nfree > 0u && h->free_spans[h->nfree - 1u].end == h->usable_end) {
        FreeSpan *tail = &h->free_spans[h->nfree - 1u];
        if (tail->start >= max_end) {
            h->nfree--;
        } else {
            tail->end = max_end;
        }
    }
    uint64_t freed_tail = h->usable_end - max_end;
    h->usable_end = max_end;
    h->total_size = (h->usable_end > h->base_addr) ? (h->usable_end - h->base_addr) : 0ull;

    /* Return freed tail span to parent heap if >= SEAD_MIN_SPLIT */
    if (h->parent_idx >= 0 && h->parent_blk_idx >= 0 && freed_tail >= SEAD_MIN_SPLIT) {
        SimHeap *ph = &st->heaps[h->parent_idx];
        UsedBlock *pb = &st->blocks[h->parent_blk_idx];
        if (ph->alive && pb->alive && pb->raw_end > max_end) {
            uint64_t old_pend = pb->raw_end;
            uint64_t new_pend = align_up(max_end, 8ull);
            if (old_pend >= new_pend + SEAD_MIN_SPLIT) {
                uint64_t delta = old_pend - new_pend;
                pb->raw_end = new_pend;
                if (ph->cur_used_bytes >= delta) ph->cur_used_bytes -= delta;
                else ph->cur_used_bytes = 0ull;
                exp_free_span(ph, new_pend, old_pend);
            }
        }
    }
}

static void sim_reset_heap(SimState *st, int32_t hidx) {
    if (hidx < 0 || (uint32_t)hidx >= st->nheaps) return;
    SimHeap *h = &st->heaps[hidx];
    if (!h->alive) return;
    /* Free all non-child-heap blocks hosted in hidx */
    for (uint32_t i = 0; i < st->nblocks; i++) {
        UsedBlock *b = &st->blocks[i];
        if (b->alive && b->heap_idx == hidx && b->child_heap_idx < 0) {
            sim_free_block_idx(st, (int32_t)i);
        }
    }
}

/* -------------------------------------------------------------------------- */
/* Eviction & Spill Cascade (mirrors loader.c:3736-3778, 4219-4882)           */
/* -------------------------------------------------------------------------- */

static bool try_place_block(SimState *st, int32_t dst_hidx, int32_t orig_hidx,
                            uint64_t obj_id, uint64_t size, uint64_t align, uint8_t dir,
                            uint16_t flags, const char *name, bool spilled, bool is_scene_spill) {
    if (dst_hidx < 0 || (uint32_t)dst_hidx >= st->nheaps) return false;
    SimHeap *dh = &st->heaps[dst_hidx];
    if (!dh->alive) return false;

    uint64_t rstart = 0ull, rend = 0ull, uptr = 0ull;
    if (!exp_alloc_span(dh, size, align, dir, &rstart, &rend, &uptr)) {
        return false;
    }

    int32_t bidx = alloc_block_slot(st);
    UsedBlock *b = &st->blocks[bidx];
    b->obj_id         = obj_id;
    b->heap_idx       = dst_hidx;
    b->orig_heap_idx  = orig_hidx;
    b->raw_start      = rstart;
    b->raw_end        = rend;
    b->user_ptr       = uptr;
    b->req_size       = size;
    b->lru_seq        = ++st->lru_clock;
    b->flags          = flags;
    b->dir            = dir;
    b->alive          = 1u;
    b->spilled        = spilled ? 1u : 0u;
    b->is_scene_spill = is_scene_spill ? 1u : 0u;
    b->weak_prio      = (flags & EV_FLAG_WEAK_EVICTABLE) ? weak_evict_prio(name) : 0u;
    snprintf(b->name, sizeof(b->name), "%s", name);
    u64map_put(&st->block_map, obj_id, bidx);

    if (spilled) {
        st->total_spills++;
        dh->spills_in++;
        if (orig_hidx >= 0 && (uint32_t)orig_hidx < st->nheaps) {
            st->heaps[orig_hidx].spills_out++;
        }
    }
    exp_update_watermarks(dh);
    return true;
}

/* Evict oldest unused ares LRU block belonging to orig_pool_idx (whether in pool or spilled in CompWeak) */
static bool evict_one_ares_lru(SimState *st, int32_t orig_pool_idx) {
    int32_t best_idx = -1;
    uint32_t best_seq = UINT32_MAX;
    for (uint32_t i = 0; i < st->nblocks; i++) {
        const UsedBlock *b = &st->blocks[i];
        if (!b->alive || b->child_heap_idx >= 0) continue;
        if (b->orig_heap_idx != orig_pool_idx) continue;
        if ((b->flags & EV_FLAG_ARES_UNUSED) == 0u) continue;
        if (b->lru_seq < best_seq) {
            best_seq = b->lru_seq;
            best_idx = (int32_t)i;
        }
    }
    if (best_idx < 0) return false;
    int32_t host = st->blocks[best_idx].heap_idx;
    sim_free_block_idx(st, best_idx);
    st->total_evicts++;
    if (host >= 0 && (uint32_t)host < st->nheaps) st->heaps[host].evicts++;
    return true;
}

/* Evict highest-priority weak cache victim from ResMgr_CompWeak (loader.c:4249-4254) */
static bool evict_one_compweak_victim(SimState *st, uint8_t min_prio) {
    if (st->idx_comp_weak < 0) return false;
    int32_t best_idx = -1;
    uint8_t best_prio = 0u;
    uint32_t best_seq = UINT32_MAX;

    for (uint32_t i = 0; i < st->nblocks; i++) {
        const UsedBlock *b = &st->blocks[i];
        if (!b->alive || b->child_heap_idx >= 0) continue;
        if (b->heap_idx != st->idx_comp_weak) continue;
        if (b->weak_prio < min_prio) continue;
        if (b->weak_prio > best_prio ||
            (b->weak_prio == best_prio && b->lru_seq < best_seq)) {
            best_prio = b->weak_prio;
            best_seq  = b->lru_seq;
            best_idx  = (int32_t)i;
        }
    }
    if (best_idx < 0) return false;
    sim_free_block_idx(st, best_idx);
    st->total_evicts++;
    st->heaps[st->idx_comp_weak].evicts++;
    return true;
}

static bool ares_allow_spill(HeapRole prole, const char *nm, uint64_t req) {
    if (prole == ROLE_UI_ICON) return true;
    if (prole == ROLE_FOR_XLINK) return req <= (3328ull << 10); /* <= 3.25 MiB (loader.c:6137) */
    bool is_fence    = starts_with(nm, "Model/Fence") &&
                       (strcmp(nm, "Model/FenceShareTexture.Nin_NX_NVN") != 0);
    bool is_road     = starts_with(nm, "Model/FldUnitRoad");
    bool is_fldout   = starts_with(nm, "Model/FldOutSea");
    bool is_insect   = starts_with(nm, "Model/Insect");
    return (!is_fence && !is_road && !is_fldout &&
            (!is_insect || req <= (320ull << 10)));
}

static bool is_heap_or_descendant(const SimState *st, int32_t hidx, int32_t ancestor) {
    int32_t cur = hidx;
    int guard = 0;
    while (cur >= 0 && guard++ < 16) {
        if (cur == ancestor) return true;
        cur = st->heaps[cur].parent_idx;
    }
    return false;
}

static void handle_alloc(SimState *st, const HeapSimEvent *ev) {
    int32_t hidx = u64map_get(&st->heap_map, ev->parent_id);
    if (hidx < 0 || !st->heaps[hidx].alive) {
        st->total_ooms++;
        return;
    }
    SimHeap *ph = &st->heaps[hidx];
    uint64_t req = ev->size;
    uint64_t al  = norm_align(ev->align);
    uint8_t  dir = ev->dir ? 1u : 0u;
    const char *nm = ev->name;

    /* Retail pre-allocation filters (loader.c:5895-5913) */
    if (ph->role == ROLE_STATIC_RES_UNIT) {
        if (starts_with(nm, "Model/Fence") ||
            starts_with(nm, "Model/FldUnitRoad")) {
            return; /* intentionally skipped on retail */
        }
    } else if (ph->role == ROLE_RES_UNIT) {
        if (starts_with(nm, "Model/FldOutSea") ||
            (starts_with(nm, "Model/FldOut") && strstr(nm, "_pbc") != NULL)) {
            return; /* intentionally skipped on retail */
        }
    }

    /* XLink::Objects small-object burst cap (loader.c:4356-4369) */
    if (ph->role == ROLE_XLINK_OBJECTS && req > (24ull << 10)) {
        if (strcmp(nm, "FieldOutsideObject") == 0 ||
            strcmp(nm, "AmbientOutdoorObject") == 0 ||
            strcmp(nm, "BbsBirdObject") == 0 ||
            strcmp(nm, "SimpleObject") == 0 ||
            strcmp(nm, "FenceObject") == 0 ||
            strcmp(nm, "InsectObject") == 0 ||
            strcmp(nm, "TreeWindObject") == 0 ||
            strcmp(nm, "ShootingStarObject") == 0 ||
            strcmp(nm, "ChimeObject") == 0) {
            req = 24ull << 10;
        }
    }

    /* Direct allocation attempt in target heap */
    if (try_place_block(st, hidx, hidx, ev->obj_id, req, al, dir, ev->flags, nm, false, false)) {
        return;
    }

    /* XLink::Objects fallback: 32K -> 16K -> Scene -> UIStageHeap (loader.c:4375-4397) */
    if (ph->role == ROLE_XLINK_OBJECTS) {
        static const uint64_t k_fb[2] = { 32ull << 10, 16ull << 10 };
        for (int k = 0; k < 2; k++) {
            if (k_fb[k] < req &&
                try_place_block(st, hidx, hidx, ev->obj_id, k_fb[k], al, dir, ev->flags, nm, false, false)) {
                return;
            }
        }
        uint64_t sp_sz = (req > (24ull << 10)) ? (24ull << 10) : req;
        if (st->idx_scene >= 0 &&
            try_place_block(st, st->idx_scene, hidx, ev->obj_id, sp_sz, al, 0u, ev->flags, nm, true, true)) {
            return;
        }
        if (st->idx_ui_stage >= 0 &&
            try_place_block(st, st->idx_ui_stage, hidx, ev->obj_id, sp_sz, al, 0u, ev->flags, nm, true, true)) {
            return;
        }
        ph->ooms++;
        st->total_ooms++;
        return;
    }

    /* ares pool eviction & ResMgr_CompWeak spill cascade (loader.c:4488-4806) */
    if (ph->is_ares_pool || (ev->flags & EV_FLAG_ALLOW_SPILL)) {
        bool is_char_anim = (strcmp(nm, "Model/CharactorAnimation.Nin_NX_NVN") == 0);
        bool can_spill = ares_allow_spill(ph->role, nm, req);

        /* Step 1 & 2: ares LRU eviction on parent pool + retry */
        for (int tries = 0; tries < 64; tries++) {
            if (!evict_one_ares_lru(st, hidx)) break;
            if (try_place_block(st, hidx, hidx, ev->obj_id, req, al, dir, ev->flags, nm, false, false)) {
                return;
            }
            if (can_spill && !is_char_anim && (tries & 3) == 3 && st->idx_comp_weak >= 0) {
                if (try_place_block(st, st->idx_comp_weak, hidx, ev->obj_id, req, al, 0u,
                                    ev->flags, nm, true, false)) {
                    return;
                }
            }
        }

        /* Step 3: Post-eviction spill */
        if (can_spill && st->idx_comp_weak >= 0) {
            if (is_char_anim) {
                /* Dedicated 12.00 MiB CharactorAnimation tail arena */
                if (st->idx_char_anim_arena >= 0 &&
                    try_place_block(st, st->idx_char_anim_arena, hidx, ev->obj_id, req, al, 0u,
                                    ev->flags, nm, true, false)) {
                    return;
                }
                if (try_place_block(st, st->idx_comp_weak, hidx, ev->obj_id, req, al, 1u,
                                    ev->flags, nm, true, false)) {
                    return;
                }
                if (st->idx_res_unit >= 0 && st->idx_res_unit != hidx &&
                    try_place_block(st, st->idx_res_unit, hidx, ev->obj_id, req, al, 0u,
                                    ev->flags, nm, true, false)) {
                    return;
                }
            } else {
                /* Try ResMgr_CompWeak directly */
                if (try_place_block(st, st->idx_comp_weak, hidx, ev->obj_id, req, al, 0u,
                                    ev->flags, nm, true, false)) {
                    return;
                }
                /* Step 4: CompWeak priority eviction (Shader[4] > Effect[3] > Sound[2] > Other[1]) */
                for (int ev_i = 0; ev_i < 512; ev_i++) {
                    if (!evict_one_compweak_victim(st, 1u)) break;
                    if (try_place_block(st, st->idx_comp_weak, hidx, ev->obj_id, req, al, 0u,
                                        ev->flags, nm, true, false)) {
                        return;
                    }
                }
                /* Step 5: Cross-pool sibling LRU eviction (loader.c:4696-4749) */
                int32_t sibs[4] = {
                    st->idx_res_unit,
                    st->idx_static_res_unit,
                    st->idx_for_xlink,
                    st->idx_ui_icon,
                };
                for (int si = 0; si < 4; si++) {
                    int32_t sib = sibs[si];
                    if (sib < 0 || sib == hidx) continue;
                    for (int t = 0; t < 32; t++) {
                        if (!evict_one_ares_lru(st, sib)) break;
                        if (try_place_block(st, st->idx_comp_weak, hidx, ev->obj_id, req, al, 0u,
                                            ev->flags, nm, true, false)) {
                            return;
                        }
                        if (ph->role == ROLE_FOR_XLINK && sib == st->idx_res_unit) {
                            if (try_place_block(st, hidx, hidx, ev->obj_id, req, al, dir,
                                                ev->flags, nm, false, false)) {
                                return;
                            }
                        }
                    }
                }
                /* Step 6: Tree/Weed/UnitIcon fallback StaticResUnitMgr -> ResUnitMgr (loader.c:6439) */
                if (ph->role == ROLE_STATIC_RES_UNIT && st->idx_res_unit >= 0 &&
                    (starts_with(nm, "Model/PltTree") || starts_with(nm, "Model/PltWeed") ||
                     starts_with(nm, "Model/UnitIcon"))) {
                    if (try_place_block(st, st->idx_res_unit, hidx, ev->obj_id, req, al, 0u,
                                        ev->flags, nm, true, false)) {
                        return;
                    }
                }
                /* Step 7: Small ResUnitMgr <=1 MiB -> ForXLinkAsset tail (dir=1) (loader.c:4771) */
                if (ph->role == ROLE_RES_UNIT && st->idx_for_xlink >= 0 &&
                    req <= (1024ull << 10)) {
                    if (try_place_block(st, st->idx_for_xlink, hidx, ev->obj_id, req, al, 1u,
                                        ev->flags, nm, true, false)) {
                        return;
                    }
                }
            }
        }
        ph->ooms++;
        st->total_ooms++;
        return;
    }

    /* Scene / Actor -> UIStageHeap spill cascade (loader.c:3736-3778) */
    if (st->idx_scene >= 0 &&
        ((ev->flags & EV_FLAG_ACTOR_SPILL) || is_heap_or_descendant(st, hidx, st->idx_scene))) {
        if (hidx != st->idx_scene &&
            try_place_block(st, st->idx_scene, hidx, ev->obj_id, req, al, dir, ev->flags, nm, true, true)) {
            return;
        }
        if (st->idx_ui_stage >= 0 && hidx != st->idx_ui_stage &&
            try_place_block(st, st->idx_ui_stage, hidx, ev->obj_id, req, al, dir, ev->flags, nm, true, true)) {
            return;
        }
        ph->ooms++;
        st->total_ooms++;
        return;
    }

    /* CompWeak direct alloc: allow CompWeak priority eviction before failing */
    if (ph->role == ROLE_COMP_WEAK) {
        for (int ev_i = 0; ev_i < 256; ev_i++) {
            if (!evict_one_compweak_victim(st, 1u)) break;
            if (try_place_block(st, hidx, hidx, ev->obj_id, req, al, dir, ev->flags, nm, false, false)) {
                return;
            }
        }
    }

    ph->ooms++;
    st->total_ooms++;
}

static void handle_scene_boundary(SimState *st) {
    /* 1) Drain Scene -> UIStageHeap spills (loader.c:4836) */
    if (st->idx_ui_stage >= 0) {
        for (uint32_t i = 0; i < st->nblocks; i++) {
            UsedBlock *b = &st->blocks[i];
            if (b->alive && b->is_scene_spill && b->heap_idx == st->idx_ui_stage) {
                sim_free_block_idx(st, (int32_t)i);
            }
        }
    }
    /* 2) Drain unused ares LRU entries across all 4 pools (up to 64 each, loader.c:4844) */
    int32_t pools[4] = {
        st->idx_res_unit,
        st->idx_static_res_unit,
        st->idx_for_xlink,
        st->idx_ui_icon,
    };
    for (int pi = 0; pi < 4; pi++) {
        if (pools[pi] < 0) continue;
        for (int k = 0; k < 64; k++) {
            if (!evict_one_ares_lru(st, pools[pi])) break;
        }
    }
    /* 3) Evict up to 32 stale Shader/Effect/Sound weak entries from CompWeak (loader.c:4862) */
    for (int k = 0; k < 32; k++) {
        if (!evict_one_compweak_victim(st, 2u)) break;
    }
}

static void handle_event(SimState *st, const HeapSimEvent *ev) {
    switch (ev->op) {
        case OP_HEAP_CREATE: {
            int32_t pidx = (ev->parent_id == 0ull) ? -1 : u64map_get(&st->heap_map, ev->parent_id);
            if (ev->parent_id != 0ull && pidx < 0) {
                st->total_ooms++;
                return;
            }
            bool eager = (ev->flags & EV_FLAG_EAGER_CHARANIM) != 0u ||
                         (strcmp(ev->name, "ResMgr_CompWeak") == 0);
            int32_t hidx = sim_create_heap_internal(st, ev->obj_id, pidx, ev->size,
                                                    norm_align(ev->align), ev->dir ? 1u : 0u,
                                                    ev->name, eager);
            if (hidx < 0) {
                if (pidx >= 0) st->heaps[pidx].ooms++;
                st->total_ooms++;
            }
            break;
        }
        case OP_ALLOC:
            handle_alloc(st, ev);
            break;
        case OP_FREE: {
            int32_t bidx = u64map_get(&st->block_map, ev->obj_id);
            if (bidx >= 0) sim_free_block_idx(st, bidx);
            break;
        }
        case OP_ADJUST: {
            int32_t hidx = u64map_get(&st->heap_map, ev->obj_id);
            if (hidx >= 0) sim_adjust_heap(st, hidx);
            break;
        }
        case OP_HEAP_DESTROY: {
            int32_t hidx = u64map_get(&st->heap_map, ev->obj_id);
            if (hidx >= 0) sim_destroy_heap_idx(st, hidx);
            break;
        }
        case OP_STAGE: {
            st->stage_count++;
            if (ev->name[0]) snprintf(st->cur_stage, sizeof(st->cur_stage), "%s", ev->name);
            if (ev->flags & STAGE_FLAG_SCENE_BOUNDARY) {
                handle_scene_boundary(st);
            }
            if (ev->flags & STAGE_FLAG_SNAPSHOT) {
                for (uint32_t i = 0; i < st->nheaps; i++) {
                    if (st->heaps[i].alive) exp_update_watermarks(&st->heaps[i]);
                }
            }
            break;
        }
        case OP_EVICT: {
            if (ev->flags == EVICT_MARK_UNUSED) {
                int32_t bidx = u64map_get(&st->block_map, ev->obj_id);
                if (bidx >= 0 && st->blocks[bidx].alive) {
                    st->blocks[bidx].flags |= EV_FLAG_ARES_UNUSED;
                }
            } else if (ev->flags == EVICT_FORCE_LRU) {
                int32_t hidx = u64map_get(&st->heap_map, ev->obj_id);
                uint32_t limit = (ev->size > 0ull && ev->size < 1024ull) ? (uint32_t)ev->size : 64u;
                if (hidx >= 0) {
                    for (uint32_t k = 0; k < limit; k++) {
                        if (!evict_one_ares_lru(st, hidx)) break;
                    }
                }
            } else if (ev->flags == EVICT_COMPWEAK_SWEEP) {
                uint32_t limit = (ev->size > 0ull && ev->size < 1024ull) ? (uint32_t)ev->size : 32u;
                for (uint32_t k = 0; k < limit; k++) {
                    if (!evict_one_compweak_victim(st, 1u)) break;
                }
            }
            break;
        }
        case OP_RESET_HEAP: {
            int32_t hidx = u64map_get(&st->heap_map, ev->obj_id);
            if (hidx >= 0) sim_reset_heap(st, hidx);
            break;
        }
        default:
            break;
    }
}

/* -------------------------------------------------------------------------- */
/* JSON Reporting                                                             */
/* -------------------------------------------------------------------------- */

static void emit_json_escaped(FILE *out, const char *s) {
    fputc('"', out);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') {
            fputc('\\', out);
            fputc((int)*p, out);
        } else if (*p < 0x20u) {
            fprintf(out, "\\u%04x", (unsigned)*p);
        } else {
            fputc((int)*p, out);
        }
    }
    fputc('"', out);
}

static uint64_t safety_floor_kib(HeapRole role) {
    switch (role) {
        case ROLE_APP_STATIC:      return 128ull;
        case ROLE_MSG_ARES:        return 256ull;
        case ROLE_COMP_WEAK:       return 256ull;
        case ROLE_UI_STAGE:        return 256ull;
        case ROLE_FOR_XLINK:       return 64ull;
        case ROLE_XLINK_OBJECTS:   return 32ull;
        case ROLE_CHAR_ANIM_ARENA: return 64ull;
        default:                   return 0ull;
    }
}

static void emit_result_json(FILE *out, const SimState *st) {
    uint64_t global_min_free = UINT64_MAX;
    uint64_t global_min_maxa = UINT64_MAX;
    bool floors_ok = true;

    for (uint32_t i = 0; i < st->nheaps; i++) {
        const SimHeap *h = &st->heaps[i];
        if (!h->monitored) continue;
        /* Exclude MsgHeap/ResUnitMgr/StaticResUnitMgr/UIIconResMgr from global_min
           if they intentionally pack tightly (MsgHeap has 11K fixed free; ResUnit pools spill cleanly). */
        uint64_t floor_k = safety_floor_kib(h->role);
        uint64_t mf_k = h->min_free_bytes >> 10;
        uint64_t ma_k = h->min_maxalloc_bytes >> 10;
        if (floor_k > 0ull) {
            if (mf_k < global_min_free) global_min_free = mf_k;
            if (ma_k < global_min_maxa) global_min_maxa = ma_k;
            if (mf_k < floor_k) floors_ok = false;
        }
    }
    if (global_min_free == UINT64_MAX) {
        /* Fallback for standalone/custom traces without retail named heaps */
        for (uint32_t i = 0; i < st->nheaps; i++) {
            const SimHeap *h = &st->heaps[i];
            uint64_t mf_k = h->min_free_bytes >> 10;
            uint64_t ma_k = h->min_maxalloc_bytes >> 10;
            if (mf_k < global_min_free) global_min_free = mf_k;
            if (ma_k < global_min_maxa) global_min_maxa = ma_k;
        }
        if (global_min_free == UINT64_MAX) {
            global_min_free = 0ull;
            global_min_maxa = 0ull;
        }
    }

    bool pass = (st->total_ooms == 0u) && floors_ok;

    fprintf(out,
            "{\"min_free_kib\":%" PRIu64 ",\"min_maxalloc_kib\":%" PRIu64
            ",\"spills\":%u,\"evicts\":%u,\"oom_count\":%u,\"pass\":%s,\"heaps\":{",
            global_min_free, global_min_maxa,
            st->total_spills, st->total_evicts, st->total_ooms,
            pass ? "true" : "false");

    bool first = true;
    for (uint32_t i = 0; i < st->nheaps; i++) {
        const SimHeap *h = &st->heaps[i];
        if (!h->monitored && h->role != ROLE_SCENE && h->role != ROLE_UI_HEAP &&
            h->role != ROLE_MSG_TEXT_RES && st->nheaps > 24u) {
            continue;
        }
        if (!first) fputc(',', out);
        first = false;
        emit_json_escaped(out, h->name);
        uint64_t cur_free = h->alive ? (exp_free_bytes(h) >> 10) : 0ull;
        uint64_t cur_maxa = h->alive ? (exp_max_alloc_bytes(h, 8ull) >> 10) : 0ull;
        fprintf(out,
                ":{\"total_kib\":%" PRIu64 ",\"peak_used_kib\":%" PRIu64
                ",\"min_free_kib\":%" PRIu64 ",\"min_maxalloc_kib\":%" PRIu64
                ",\"final_free_kib\":%" PRIu64 ",\"final_maxalloc_kib\":%" PRIu64
                ",\"spills_in\":%u,\"spills_out\":%u,\"evicts\":%u,\"ooms\":%u}",
                h->total_size >> 10,
                h->peak_used_bytes >> 10,
                h->min_free_bytes >> 10,
                h->min_maxalloc_bytes >> 10,
                cur_free,
                cur_maxa,
                h->spills_in,
                h->spills_out,
                h->evicts,
                h->ooms);
    }
    fputs("}}", out);
}

/* -------------------------------------------------------------------------- */
/* Stream Reader                                                              */
/* -------------------------------------------------------------------------- */

static bool run_stream(FILE *in, SimState *st) {
    HeapTraceHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, in) != 1) return false;
    if (hdr.magic != HEAP_TRACE_MAGIC || hdr.version != HEAP_TRACE_VER) {
        fprintf(stderr, "heap_replay: invalid HTRC header (magic=0x%08x ver=%u)\n",
                hdr.magic, hdr.version);
        return false;
    }

    HeapSimEvent buf[256];
    uint32_t remaining = hdr.event_count;
    bool bounded = (hdr.event_count != 0u);

    for (;;) {
        size_t want = 256u;
        if (bounded) {
            if (remaining == 0u) break;
            if (want > remaining) want = remaining;
        }
        size_t got = fread(buf, sizeof(HeapSimEvent), want, in);
        if (got == 0u) {
            if (bounded && remaining > 0u) {
                fprintf(stderr, "heap_replay: truncated stream (%u events remaining)\n", remaining);
                return false;
            }
            break;
        }
        for (size_t i = 0; i < got; i++) {
            handle_event(st, &buf[i]);
        }
        if (bounded) remaining -= (uint32_t)got;
    }
    return true;
}

/* -------------------------------------------------------------------------- */
/* Built-in Self-Test (--self-test)                                           */
/* -------------------------------------------------------------------------- */

static int run_self_test(void) {
    SimState st;
    sim_init(&st);

    /* 1. Test head/tail allocation, alignment, 0x20 MemBlock header, coalescing, adjust() */
    HeapSimEvent e = {0};
    e.op = OP_HEAP_CREATE; e.obj_id = 1; e.parent_id = 0; e.size = 64ull << 10;
    snprintf(e.name, sizeof(e.name), "TestRoot");
    handle_event(&st, &e);
    int32_t ridx = u64map_get(&st.heap_map, 1);
    assert(ridx >= 0);
    uint64_t init_free = exp_free_bytes(&st.heaps[ridx]);
    assert(init_free == (64ull << 10) - align_up(SEAD_EXPHEAP_HDR, 8ull) - SEAD_MEMBLOCK_HDR);

    /* Head aligned alloc + tail aligned alloc */
    memset(&e, 0, sizeof(e));
    e.op = OP_ALLOC; e.obj_id = 10; e.parent_id = 1; e.size = 4096; e.align = 256; e.dir = 0;
    handle_event(&st, &e);
    int32_t b10 = u64map_get(&st.block_map, 10);
    assert(b10 >= 0 && (st.blocks[b10].user_ptr & 255ull) == 0ull);

    e.obj_id = 11; e.size = 8192; e.align = 4096; e.dir = 1;
    handle_event(&st, &e);
    int32_t b11 = u64map_get(&st.block_map, 11);
    assert(b11 >= 0 && (st.blocks[b11].user_ptr & 4095ull) == 0ull);
    assert(st.blocks[b11].user_ptr > st.blocks[b10].user_ptr);

    /* Free both -> must coalesce back to single span & exact init_free */
    memset(&e, 0, sizeof(e));
    e.op = OP_FREE; e.obj_id = 10; handle_event(&st, &e);
    e.op = OP_FREE; e.obj_id = 11; handle_event(&st, &e);
    assert(st.heaps[ridx].nfree == 1u);
    assert(exp_free_bytes(&st.heaps[ridx]) == init_free);

    /* Test child heap adjust() returning tail to parent */
    memset(&e, 0, sizeof(e));
    e.op = OP_HEAP_CREATE; e.obj_id = 2; e.parent_id = 1; e.size = 32ull << 10;
    snprintf(e.name, sizeof(e.name), "Child");
    handle_event(&st, &e);
    uint64_t parent_free_before_adj = exp_free_bytes(&st.heaps[ridx]);
    e.op = OP_ALLOC; e.obj_id = 20; e.parent_id = 2; e.size = 4096; e.align = 8; e.dir = 0;
    handle_event(&st, &e);
    memset(&e, 0, sizeof(e));
    e.op = OP_ADJUST; e.obj_id = 2;
    handle_event(&st, &e);
    assert(exp_free_bytes(&st.heaps[ridx]) > parent_free_before_adj + (24ull << 10));

    sim_destroy(&st);

    /* 2. Test CompWeak eager 12M CharAnimArena + priority eviction + Scene->UIStageHeap spill */
    sim_init(&st);
    memset(&e, 0, sizeof(e));
    e.op = OP_HEAP_CREATE; e.obj_id = 100; e.size = 16ull << 20;
    snprintf(e.name, sizeof(e.name), "ResMgr_CompWeak");
    handle_event(&st, &e);
    assert(st.idx_char_anim_arena >= 0);

    e.op = OP_HEAP_CREATE; e.obj_id = 101; e.size = 1ull << 20;
    snprintf(e.name, sizeof(e.name), "ResUnitMgr");
    handle_event(&st, &e);

    /* Fill CompWeak with evictable Shader/.szs (prio 4) + protected unpacked Park_UBER + Effect (prio 3) */
    memset(&e, 0, sizeof(e));
    e.op = OP_ALLOC; e.parent_id = 100; e.flags = EV_FLAG_WEAK_EVICTABLE;
    e.obj_id = 200; e.size = 2ull << 20; snprintf(e.name, sizeof(e.name), "Shader/Park_UBER_All.Nin_NX_NVN.szs");
    handle_event(&st, &e);
    e.obj_id = 201; e.size = 1ull << 20; snprintf(e.name, sizeof(e.name), "Shader/Park_UBER_All.Nin_NX_NVN");
    handle_event(&st, &e);
    e.obj_id = 202; e.size = 512ull << 10; snprintf(e.name, sizeof(e.name), "Effect/Test.ptcl");
    handle_event(&st, &e);

    /* Spill 1.5 MiB model from ResUnitMgr -> must evict .szs (prio 4) and preserve unpacked Park_UBER */
    memset(&e, 0, sizeof(e));
    e.op = OP_ALLOC; e.parent_id = 101; e.obj_id = 210; e.size = 1536ull << 10;
    e.flags = EV_FLAG_ALLOW_SPILL;
    snprintf(e.name, sizeof(e.name), "Model/PltTreeOak.Nin_NX_NVN");
    handle_event(&st, &e);
    assert(st.total_ooms == 0u);
    assert(st.total_spills == 1u);
    assert(st.total_evicts == 1u);
    assert(u64map_get(&st.block_map, 200) < 0);  /* .szs evicted */
    assert(u64map_get(&st.block_map, 201) >= 0); /* unpacked Park_UBER protected */

    /* CharactorAnimation 11.89 MiB spill -> lands inside 12 MiB tail arena */
    e.obj_id = 211; e.size = 12171ull << 10;
    snprintf(e.name, sizeof(e.name), "Model/CharactorAnimation.Nin_NX_NVN");
    handle_event(&st, &e);
    assert(st.total_ooms == 0u);
    int32_t bca = u64map_get(&st.block_map, 211);
    assert(bca >= 0 && st.blocks[bca].heap_idx == st.idx_char_anim_arena);

    /* Scene -> UIStageHeap spill & scene-boundary drain */
    memset(&e, 0, sizeof(e));
    e.op = OP_HEAP_CREATE; e.obj_id = 300; e.size = 256ull << 10; snprintf(e.name, sizeof(e.name), "Scene");
    handle_event(&st, &e);
    e.op = OP_HEAP_CREATE; e.obj_id = 301; e.size = 1024ull << 10; snprintf(e.name, sizeof(e.name), "UIStageHeap");
    handle_event(&st, &e);
    e.op = OP_ALLOC; e.parent_id = 300; e.obj_id = 310; e.size = 512ull << 10; e.flags = EV_FLAG_ACTOR_SPILL;
    snprintf(e.name, sizeof(e.name), "ActorOverflow");
    handle_event(&st, &e);
    int32_t bsp = u64map_get(&st.block_map, 310);
    assert(bsp >= 0 && st.blocks[bsp].heap_idx == st.idx_ui_stage);
    memset(&e, 0, sizeof(e));
    e.op = OP_STAGE; e.flags = STAGE_FLAG_SCENE_BOUNDARY; snprintf(e.name, sizeof(e.name), "NextStage");
    handle_event(&st, &e);
    assert(u64map_get(&st.block_map, 310) < 0); /* drained cleanly on scene boundary */

    sim_destroy(&st);
    puts("heap_replay self-test: PASS");
    return 0;
}

/* -------------------------------------------------------------------------- */
/* Main                                                                       */
/* -------------------------------------------------------------------------- */

int main(int argc, char **argv) {
    bool batch_mode = false;
    const char *path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            return run_self_test();
        } else if (strcmp(argv[i], "--batch") == 0) {
            batch_mode = true;
        } else {
            path = argv[i];
        }
    }

    FILE *in = stdin;
    if (path && strcmp(path, "-") != 0) {
        in = fopen(path, "rb");
        if (!in) {
            perror("heap_replay: fopen");
            return 1;
        }
    }

    if (batch_mode) {
        fputc('[', stdout);
        bool first = true;
        for (;;) {
            int c = fgetc(in);
            if (c == EOF) break;
            ungetc(c, in);
            SimState st;
            sim_init(&st);
            if (!run_stream(in, &st)) {
                sim_destroy(&st);
                if (in != stdin) fclose(in);
                return 2;
            }
            if (!first) fputc(',', stdout);
            first = false;
            emit_result_json(stdout, &st);
            sim_destroy(&st);
        }
        fputs("]\n", stdout);
    } else {
        SimState st;
        sim_init(&st);
        if (!run_stream(in, &st)) {
            sim_destroy(&st);
            if (in != stdin) fclose(in);
            return 2;
        }
        emit_result_json(stdout, &st);
        fputc('\n', stdout);
        sim_destroy(&st);
    }

    if (in != stdin) fclose(in);
    return 0;
}
