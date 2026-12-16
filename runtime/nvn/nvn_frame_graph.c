// Canonical NVN Logical Frame Graph (AFG1) & Zero-Screenshot Diff Oracle (host-only).
// Wrapped in #ifndef __WIIU__ so Wii U Makefile's $(wildcard runtime/nvn/*.c) ignores it cleanly.
#ifndef __WIIU__

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvn.h"
#include "nvn_frame_graph.h"
#include "rt.h"
#include "wiiu_platform.h"

#ifndef CMD_NOP
#define CMD_NOP ((uint32_t)CMD_COUNT + 1u)
#endif

#define FG_MAX_CALL_DEPTH         8u
#define FG_MAX_RECORDS_PER_BATCH  500000u
#define FG_MAX_JUMP_VISITED       64u
#define FG_MAX_FRAME_RTS          512u
#define FG_MAX_BUCKETS_PER_PASS   512u
#define FG_UBO_SCAN_CAP           4096u
#define FG_UBO_CACHE_SIZE         64u
#define FG_UBO_SHADOW_SIZE        64u

uint32_t g_nvn_fg_active = 0u;

// ---- FNV-1a 64-bit hashing helpers (pointer-free, deterministic LE)
static inline uint64_t fnv_init(void) {
    return 0xcbf29ce484222325ull;
}

static inline uint64_t fnv_mix_bytes(uint64_t h, const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

static inline uint64_t fnv_u8(uint64_t h, uint8_t v) {
    h ^= (uint64_t)v;
    return h * 0x100000001b3ull;
}

static inline uint64_t fnv_u16(uint64_t h, uint16_t v) {
    h = fnv_u8(h, (uint8_t)(v & 0xFFu));
    return fnv_u8(h, (uint8_t)(v >> 8));
}

static inline uint64_t fnv_u32(uint64_t h, uint32_t v) {
    h = fnv_u8(h, (uint8_t)(v & 0xFFu));
    h = fnv_u8(h, (uint8_t)((v >> 8) & 0xFFu));
    h = fnv_u8(h, (uint8_t)((v >> 16) & 0xFFu));
    return fnv_u8(h, (uint8_t)(v >> 24));
}

static inline uint64_t fnv_u64(uint64_t h, uint64_t v) {
    h = fnv_u32(h, (uint32_t)(v & 0xFFFFFFFFull));
    return fnv_u32(h, (uint32_t)(v >> 32));
}

static inline bool fg_guest_range_valid(uint64_t addr, uint64_t sz) {
    if (!g_guest_base || g_guest_arena_size == 0u || sz == 0ull) return false;
    uint64_t hi = GUEST_LO + (uint64_t)g_guest_arena_size;
    if (addr < GUEST_LO || addr >= hi) return false;
    return sz <= hi - addr;
}

// ---- UBO inspection cache & UpdateUniformBuffer shadow ring
enum {
    UBO_FLAG_ZERO = 1u << 0,
    UBO_FLAG_NAN  = 1u << 1,
    UBO_FLAG_INF  = 1u << 2,
};

typedef struct FgUboDigest {
    uint64_t addr;
    uint32_t size;
    uint32_t gen;
    uint64_t hash;
    uint8_t  flags;
} FgUboDigest;

typedef struct FgPassBuf {
    AfgPassRec       rec;
    AfgShaderBucket *buckets;
    uint32_t         buckets_cap;
    bool             active;
} FgPassBuf;

typedef struct FgState {
    WiiuMutex       *lock;
    FILE            *fp;
    char             out_path[512];

    // Persistent logical NVN pipeline state (survives across batches / frames)
    NvnProgram      *program;
    uint32_t         bound_stages;
    uint64_t         stage_hash[6];
    NvnDescPool     *tex_pool;
    uint64_t         tex_handles[2][32];
    uint32_t         tex_bound_mask[2];
    NvnBufRange      ubos[2][16];
    uint32_t         ubo_bound_mask[2];
    bool             render_enable;

    // Persistent bound RT pointers for implicit pass continuation across submits
    int              rt_count;
    const NvnTexture *rt_color[8];
    NvnTextureView   rt_cview[8];
    uint8_t          rt_has_cview[8];
    const NvnTexture *rt_depth;
    NvnTextureView   rt_dview;
    uint8_t          rt_has_dview;

    // Per-frame canonical RT ordinal map (reset every present; pointer-free output)
    const NvnTexture *frame_rts[FG_MAX_FRAME_RTS];
    uint32_t         frame_rt_count;

    // Per-frame pass list
    FgPassBuf       *passes;
    uint32_t         pass_count;
    uint32_t         pass_cap;
    FgPassBuf        cur_pass;

    // UBO content digest cache & UpdateUniformBuffer shadow (non-mutating observer)
    FgUboDigest      ubo_cache[FG_UBO_CACHE_SIZE];
    uint32_t         ubo_cache_gen;
    FgUboDigest      ubo_shadow[FG_UBO_SHADOW_SIZE];
    uint32_t         ubo_shadow_next;
    uint32_t         ubo_shadow_gen;

    // Frame counters & W=8 sliding-window Period-2 (A-B-A-B) temporal flicker detector
    uint32_t         frame_index;
    uint32_t         total_flicker_events;
    uint64_t         win_topo[AFG_FLICKER_WINDOW];
    uint64_t         win_tex[AFG_FLICKER_WINDOW];
    uint64_t         win_sem[AFG_FLICKER_WINDOW];
    uint32_t         win_count;

    // Diagnostics
    uint64_t         total_draws_captured;
    uint64_t         total_passes_captured;
    uint64_t         total_dead_slot_draws;
    uint64_t         total_nan_ubo_draws;
} FgState;

static FgState s_fg;

// ---- Canonical RT ID assignment (first-touch order within current frame)
static uint16_t fg_rt_logical_id(const NvnTexture *t) {
    if (!t) return 0u;
    for (uint32_t i = 0u; i < s_fg.frame_rt_count; i++) {
        if (s_fg.frame_rts[i] == t) return (uint16_t)(i + 1u);
    }
    if (s_fg.frame_rt_count < FG_MAX_FRAME_RTS) {
        s_fg.frame_rts[s_fg.frame_rt_count++] = t;
        return (uint16_t)s_fg.frame_rt_count;
    }
    return 0xFFFFu;
}

static void fg_fill_rt_attach(AfgRtAttach *out, const NvnTexture *t,
                              bool has_view, const NvnTextureView *v) {
    memset(out, 0, sizeof *out);
    if (!t) return;
    uint32_t fmt   = (has_view && (v->setmask & 4u)) ? v->format : t->format;
    uint32_t mip   = (has_view && (v->setmask & 1u)) ? (uint32_t)v->base_level : 0u;
    uint32_t mlay  = (has_view && (v->setmask & 2u)) ? (uint32_t)v->min_layer : 0u;
    uint32_t slice = (has_view && (v->setmask & 2u) && v->num_layers > 0u)
                   ? (uint32_t)v->num_layers
                   : (t->depth > 1u ? t->depth : 1u);
    uint32_t w = (mip < 16u) ? (t->width >> mip) : 1u;
    uint32_t h = (mip < 16u) ? (t->height >> mip) : 1u;
    if (w == 0u) w = 1u;
    if (h == 0u) h = 1u;

    out->rt_logical_id = fg_rt_logical_id(t);
    out->width         = (uint16_t)(w > 0xFFFFu ? 0xFFFFu : w);
    out->height        = (uint16_t)(h > 0xFFFFu ? 0xFFFFu : h);
    out->slices        = (uint16_t)(slice > 0xFFFFu ? 0xFFFFu : slice);
    out->nvn_fmt       = fmt;
    out->mip           = (uint8_t)(mip > 0xFFu ? 0xFFu : mip);
    out->min_layer     = (uint8_t)(mlay > 0xFFu ? 0xFFu : mlay);
    out->pad           = 0u;
}

static uint64_t fg_hash_attach(uint64_t h, const AfgRtAttach *a) {
    h = fnv_u16(h, a->rt_logical_id);
    h = fnv_u32(h, a->nvn_fmt);
    h = fnv_u16(h, a->width);
    h = fnv_u16(h, a->height);
    h = fnv_u8(h, a->mip);
    h = fnv_u16(h, a->slices);
    h = fnv_u8(h, a->min_layer);
    return h;
}

static void fg_pass_reset_buf(FgPassBuf *p) {
    memset(&p->rec, 0, sizeof p->rec);
    p->rec.tex_digest = fnv_init();
    p->rec.ubo_digest = fnv_init();
    p->active = false;
}

static void fg_open_cur_pass_from_state(void) {
    fg_pass_reset_buf(&s_fg.cur_pass);
    AfgPassRec *rec = &s_fg.cur_pass.rec;
    uint8_t n = (s_fg.rt_count < 0) ? 0u : (s_fg.rt_count > 8 ? 8u : (uint8_t)s_fg.rt_count);
    rec->rt_count  = n;
    rec->has_depth = (s_fg.rt_depth != NULL) ? 1u : 0u;

    uint64_t h = fnv_init();
    h = fnv_u8(h, rec->rt_count);
    h = fnv_u8(h, rec->has_depth);
    for (uint8_t i = 0u; i < n; i++) {
        fg_fill_rt_attach(&rec->color[i], s_fg.rt_color[i],
                          s_fg.rt_has_cview[i] != 0u, &s_fg.rt_cview[i]);
        h = fg_hash_attach(h, &rec->color[i]);
    }
    if (rec->has_depth) {
        fg_fill_rt_attach(&rec->depth, s_fg.rt_depth,
                          s_fg.rt_has_dview != 0u, &s_fg.rt_dview);
        h = fg_hash_attach(h, &rec->depth);
    }
    rec->pass_rt_hash = h;
    s_fg.cur_pass.active = true;
}

static int fg_cmp_shader_bucket(const void *a, const void *b) {
    const AfgShaderBucket *ba = (const AfgShaderBucket *)a;
    const AfgShaderBucket *bb = (const AfgShaderBucket *)b;
    if (ba->vs_hash < bb->vs_hash) return -1;
    if (ba->vs_hash > bb->vs_hash) return  1;
    if (ba->fs_hash < bb->fs_hash) return -1;
    if (ba->fs_hash > bb->fs_hash) return  1;
    return 0;
}

static void fg_commit_cur_pass(void) {
    FgPassBuf *cur = &s_fg.cur_pass;
    if (!cur->active) return;
    if (cur->rec.draw_count == 0u && cur->rec.clear_mask == 0u) {
        cur->active = false;
        return;
    }

    uint32_t nb = cur->rec.shader_bucket_count;
    if (nb > 1u) {
        qsort(cur->buckets, nb, sizeof(AfgShaderBucket), fg_cmp_shader_bucket);
    }
    uint64_t sh = fnv_init();
    sh = fnv_u32(sh, nb);
    for (uint32_t i = 0u; i < nb; i++) {
        const AfgShaderBucket *b = &cur->buckets[i];
        sh = fnv_u64(sh, b->vs_hash);
        sh = fnv_u64(sh, b->fs_hash);
        sh = fnv_u32(sh, b->draws);
        sh = fnv_u64(sh, b->verts);
        sh = fnv_u32(sh, b->prim_mask);
    }
    cur->rec.shader_hist_hash = sh;

    if (s_fg.pass_count == s_fg.pass_cap) {
        uint32_t ncap = s_fg.pass_cap ? s_fg.pass_cap * 2u : 32u;
        FgPassBuf *np = (FgPassBuf *)realloc(s_fg.passes, (size_t)ncap * sizeof(FgPassBuf));
        if (!np) {
            cur->active = false;
            return;
        }
        memset(np + s_fg.pass_cap, 0, (size_t)(ncap - s_fg.pass_cap) * sizeof(FgPassBuf));
        s_fg.passes   = np;
        s_fg.pass_cap = ncap;
    }

    FgPassBuf *dst = &s_fg.passes[s_fg.pass_count++];
    dst->rec = cur->rec;
    dst->active = true;
    if (nb > 0u) {
        if (dst->buckets_cap < nb) {
            uint32_t ncap = dst->buckets_cap ? dst->buckets_cap * 2u : 16u;
            while (ncap < nb) ncap *= 2u;
            AfgShaderBucket *nbuf = (AfgShaderBucket *)realloc(dst->buckets, (size_t)ncap * sizeof(AfgShaderBucket));
            if (!nbuf) {
                dst->rec.shader_bucket_count = 0u;
                cur->active = false;
                return;
            }
            dst->buckets     = nbuf;
            dst->buckets_cap = ncap;
        }
        memcpy(dst->buckets, cur->buckets, (size_t)nb * sizeof(AfgShaderBucket));
    }
    cur->active = false;
}

// ---- UBO scanning & caching
static void fg_ubo_cache_inval(void) {
    s_fg.ubo_cache_gen++;
    if (s_fg.ubo_cache_gen == 0u) {
        memset(s_fg.ubo_cache, 0, sizeof s_fg.ubo_cache);
        s_fg.ubo_cache_gen = 1u;
    }
}

static void fg_scan_ubo_bytes(const uint8_t *data, uint32_t scan_len,
                              uint64_t *out_hash, uint8_t *out_flags) {
    uint64_t h = fnv_init();
    uint32_t or_all = 0u;
    uint8_t flags = 0u;
    uint32_t nwords = scan_len >> 2;
    for (uint32_t i = 0u; i < nwords; i++) {
        uint32_t w = le_ld32(data + i * 4u);
        or_all |= w;
        h = fnv_u32(h, w);
        uint32_t exp = w & 0x7F800000u;
        if (__builtin_expect(exp == 0x7F800000u, 0)) {
            uint32_t frac = w & 0x007FFFFFu;
            if (frac == 0u) {
                flags |= UBO_FLAG_INF;
            } else if (w != 0xFFFFFFFFu) {
                // Exclude 0xFFFFFFFF (-1 int32 / all-1s bitmask sentinel) to avoid false positives;
                // catches all real AArch64 quiet/signaling NaNs (0x7FC00000, 0xFFC00000, etc.).
                flags |= UBO_FLAG_NAN;
            }
        }
    }
    uint32_t rem = scan_len & 3u;
    for (uint32_t i = 0u; i < rem; i++) {
        uint8_t b = data[nwords * 4u + i];
        or_all |= (uint32_t)b;
        h = fnv_u8(h, b);
    }
    if (or_all == 0u && scan_len > 0u) {
        flags |= UBO_FLAG_ZERO;
    }
    *out_hash  = h;
    *out_flags = flags;
}

static void fg_record_ubo_update(uint64_t addr, uint32_t sz, const uint8_t *payload) {
    fg_ubo_cache_inval();
    if (!addr || !sz || !payload) return;
    uint32_t scan_len = (sz > FG_UBO_SCAN_CAP) ? FG_UBO_SCAN_CAP : sz;
    uint64_t h = 0ull;
    uint8_t flags = 0u;
    fg_scan_ubo_bytes(payload, scan_len, &h, &flags);

    // Update existing matching slot or insert into ring
    for (uint32_t i = 0u; i < FG_UBO_SHADOW_SIZE; i++) {
        FgUboDigest *e = &s_fg.ubo_shadow[i];
        if (e->gen == s_fg.ubo_shadow_gen && e->addr == addr && e->size == sz) {
            e->hash  = h;
            e->flags = flags;
            return;
        }
    }
    FgUboDigest *e = &s_fg.ubo_shadow[s_fg.ubo_shadow_next++ & (FG_UBO_SHADOW_SIZE - 1u)];
    e->addr  = addr;
    e->size  = sz;
    e->gen   = s_fg.ubo_shadow_gen;
    e->hash  = h;
    e->flags = flags;
}

static bool fg_inspect_ubo(uint64_t addr, uint64_t size64, uint64_t *out_hash, uint8_t *out_flags) {
    if (!addr || !size64) return false;
    uint32_t sz = (size64 > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)size64;

    // 1. Check UpdateUniformBuffer shadow (pure observer: no guest memory mutation)
    for (uint32_t i = 0u; i < FG_UBO_SHADOW_SIZE; i++) {
        const FgUboDigest *se = &s_fg.ubo_shadow[i];
        if (se->gen == s_fg.ubo_shadow_gen && se->addr == addr && se->size == sz) {
            *out_hash  = se->hash;
            *out_flags = se->flags;
            return true;
        }
    }

    // 2. Check direct-mapped per-batch UBO cache
    uint32_t idx = (uint32_t)((addr >> 6) ^ (addr >> 14)) & (FG_UBO_CACHE_SIZE - 1u);
    FgUboDigest *ce = &s_fg.ubo_cache[idx];
    if (ce->gen == s_fg.ubo_cache_gen && ce->addr == addr && ce->size == sz) {
        *out_hash  = ce->hash;
        *out_flags = ce->flags;
        return true;
    }

    uint32_t scan_len = (sz > FG_UBO_SCAN_CAP) ? FG_UBO_SCAN_CAP : sz;
    if (!fg_guest_range_valid(addr, scan_len)) return false;

    const uint8_t *ptr = (const uint8_t *)g_cptr(addr);
    uint64_t h = 0ull;
    uint8_t flags = 0u;
    fg_scan_ubo_bytes(ptr, scan_len, &h, &flags);

    ce->addr  = addr;
    ce->size  = sz;
    ce->gen   = s_fg.ubo_cache_gen;
    ce->hash  = h;
    ce->flags = flags;
    *out_hash  = h;
    *out_flags = flags;
    return true;
}

// ---- Texture slot snapshot (seqlock-safe)
static void fg_inspect_tex_handle(uint64_t h, uint32_t *out_fmt, uint32_t *out_swz, uint8_t *out_dead) {
    *out_fmt  = 0u;
    *out_swz  = 0u;
    *out_dead = 0u;
    if (!h || !s_fg.tex_pool || !s_fg.tex_pool->entries) return;
    uint32_t tid = (uint32_t)(h & 0xFFFFFull);
    if ((int)tid >= s_fg.tex_pool->count) return;

    const NvnTexEntry *te = &((const NvnTexEntry *)s_fg.tex_pool->entries)[tid];
    const NvnTexture *tex = NULL;
    NvnTextureView view;
    bool has_view = false;
    uint32_t dead_fmt = 0u;

    for (int tries = 0; tries < 4; tries++) {
        uint32_t g0 = __atomic_load_n(&te->view_gen, __ATOMIC_ACQUIRE);
        if (g0 & 1u) continue;
        tex      = te->tex;
        has_view = te->has_view;
        if (has_view) view = te->view;
        dead_fmt = te->dead_format;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t g1 = __atomic_load_n(&te->view_gen, __ATOMIC_RELAXED);
        if (g0 == g1) break;
    }

    if (tex != NULL) {
        uint32_t fmt = (has_view && (view.setmask & 4u)) ? view.format : tex->format;
        const uint8_t *sw = (has_view && (view.setmask & 8u)) ? view.swizzle : tex->swizzle;
        *out_fmt  = fmt;
        *out_swz  = (uint32_t)sw[0] | ((uint32_t)sw[1] << 8) |
                    ((uint32_t)sw[2] << 16) | ((uint32_t)sw[3] << 24);
        *out_dead = 0u;
    } else if (dead_fmt != 0u) {
        *out_fmt  = dead_fmt - 1u;
        *out_swz  = 0u;
        *out_dead = 1u;
    }
}

// ---- Draw accounting
static void fg_record_draw(uint32_t prim, uint64_t verts) {
    if (!s_fg.render_enable) return;
    if (!s_fg.cur_pass.active) {
        fg_open_cur_pass_from_state();
    }
    FgPassBuf *pass = &s_fg.cur_pass;
    pass->rec.draw_count++;
    pass->rec.total_verts += verts;

    uint64_t vs_hash = (s_fg.bound_stages & 1u) ? s_fg.stage_hash[0] : 0ull;
    uint64_t fs_hash = ((s_fg.bound_stages & 2u) && pass->rec.rt_count > 0u)
                     ? s_fg.stage_hash[1] : 0ull;
    uint32_t pbit = (prim < 31u) ? (1u << prim) : (1u << 31);

    // Update or append shader bucket in current pass
    uint32_t nb = pass->rec.shader_bucket_count;
    bool found = false;
    for (uint32_t i = 0u; i < nb; i++) {
        AfgShaderBucket *b = &pass->buckets[i];
        if (b->vs_hash == vs_hash && b->fs_hash == fs_hash) {
            b->draws++;
            b->verts     += verts;
            b->prim_mask |= pbit;
            found = true;
            break;
        }
    }
    if (!found && nb < FG_MAX_BUCKETS_PER_PASS) {
        if (nb == pass->buckets_cap) {
            uint32_t ncap = pass->buckets_cap ? pass->buckets_cap * 2u : 16u;
            AfgShaderBucket *nbuf = (AfgShaderBucket *)realloc(
                pass->buckets, (size_t)ncap * sizeof(AfgShaderBucket));
            if (nbuf) {
                pass->buckets     = nbuf;
                pass->buckets_cap = ncap;
            }
        }
        if (nb < pass->buckets_cap) {
            AfgShaderBucket *b = &pass->buckets[nb];
            b->vs_hash   = vs_hash;
            b->fs_hash   = fs_hash;
            b->verts     = verts;
            b->draws     = 1u;
            b->prim_mask = pbit;
            pass->rec.shader_bucket_count = (uint16_t)(nb + 1u);
        }
    }

    // Sampled texture digest + dead-slot detection
    bool draw_dead = false;
    uint64_t th = pass->rec.tex_digest;
    for (uint32_t stg = 0u; stg < 2u; stg++) {
        if (!(s_fg.bound_stages & (1u << stg))) continue;
        uint32_t mask = s_fg.tex_bound_mask[stg];
        while (mask) {
            uint32_t sl = (uint32_t)__builtin_ctz(mask);
            mask &= mask - 1u;
            uint64_t h = s_fg.tex_handles[stg][sl];
            if (!h) continue;
            uint32_t fmt = 0u, swz = 0u;
            uint8_t dead = 0u;
            fg_inspect_tex_handle(h, &fmt, &swz, &dead);
            th = fnv_u8(th, (uint8_t)stg);
            th = fnv_u8(th, (uint8_t)sl);
            th = fnv_u32(th, fmt);
            th = fnv_u32(th, swz);
            th = fnv_u8(th, dead);
            if (dead) draw_dead = true;
        }
    }
    pass->rec.tex_digest = th;
    if (draw_dead) pass->rec.dead_slot_draws++;

    // Active UBO content digest + zero/NaN/Inf detection
    bool draw_nan = false, draw_inf = false, draw_zero = false;
    uint64_t uh = pass->rec.ubo_digest;
    for (uint32_t stg = 0u; stg < 2u; stg++) {
        if (!(s_fg.bound_stages & (1u << stg))) continue;
        uint32_t mask = s_fg.ubo_bound_mask[stg];
        while (mask) {
            uint32_t sl = (uint32_t)__builtin_ctz(mask);
            mask &= mask - 1u;
            NvnBufRange br = s_fg.ubos[stg][sl];
            uint64_t uhash = 0ull;
            uint8_t uflags = 0u;
            if (fg_inspect_ubo(br.address, br.size, &uhash, &uflags)) {
                uh = fnv_u8(uh, (uint8_t)stg);
                uh = fnv_u8(uh, (uint8_t)sl);
                uh = fnv_u32(uh, (uint32_t)br.size);
                uh = fnv_u64(uh, uhash);
                uh = fnv_u8(uh, uflags);
                if (uflags & UBO_FLAG_NAN)  draw_nan  = true;
                if (uflags & UBO_FLAG_INF)  draw_inf  = true;
                if (uflags & UBO_FLAG_ZERO) draw_zero = true;
            }
        }
    }
    pass->rec.ubo_digest = uh;
    if (draw_nan)  pass->rec.nan_ubo_draws++;
    if (draw_inf)  pass->rec.inf_ubo_draws++;
    if (draw_zero) pass->rec.zero_ubo_draws++;
}

// ---- CmdRec stream walker (bounded recursion + cycle/corruption guards)
typedef struct FgWalkCtx {
    uint32_t records;
    uint64_t call_path[FG_MAX_CALL_DEPTH + 1u];
} FgWalkCtx;

static void fg_walk_list(uint64_t handle, uint32_t depth, FgWalkCtx *ctx) {
    if (!handle || depth > FG_MAX_CALL_DEPTH) return;
    if ((handle & 7ull) != 0ull) return;
    for (uint32_t i = 0u; i < depth; i++) {
        if (ctx->call_path[i] == handle) return;
    }
    ctx->call_path[depth] = handle;

    uint64_t jump_seen[FG_MAX_JUMP_VISITED];
    uint32_t jump_seen_n = 0u;

    const uint8_t *p = (const uint8_t *)(uintptr_t)handle;
    while (p) {
        if (++ctx->records > FG_MAX_RECORDS_PER_BATCH) return;
        const CmdHdr *h = (const CmdHdr *)p;
        uint32_t op = h->op;

        if (op == CMD_END) return;

        if (op == CMD_JUMP) {
            if (h->size < sizeof(CmdRec1)) return;
            uint64_t target = ((const CmdRec1 *)p)->x[0];
            if (!target || (target & 7ull) != 0ull) return;
            for (uint32_t j = 0u; j < jump_seen_n; j++) {
                if (jump_seen[j] == target) return; // cyclic CMD_JUMP guard
            }
            if (jump_seen_n < FG_MAX_JUMP_VISITED) {
                jump_seen[jump_seen_n++] = target;
            }
            p = (const uint8_t *)(uintptr_t)target;
            continue;
        }

        uint32_t sz     = h->size;
        uint32_t hdr_sz = h->hdr_sz;
        if (sz < sizeof(CmdHdr) || hdr_sz < sizeof(CmdHdr) || hdr_sz > sz ||
            (sz & 7u) != 0u || sz > (16u << 20)) {
            return; // corrupt CmdHdr guard
        }
        uint32_t       extra_sz = sz - hdr_sz;
        const uint8_t *extra    = p + hdr_sz;

        switch (op) {
        case CMD_NOP:
            break;

        case CMD_CALL: {
            if (sz < sizeof(CmdRec1)) break;
            uint64_t count = ((const CmdRec1 *)p)->x[0];
            uint32_t max_n = extra_sz / (uint32_t)sizeof(uint64_t);
            if (count > max_n) count = max_n;
            const uint64_t *sub = (const uint64_t *)extra;
            for (uint32_t i = 0u; i < (uint32_t)count; i++) {
                fg_walk_list(sub[i], depth + 1u, ctx);
                if (ctx->records > FG_MAX_RECORDS_PER_BATCH) return;
            }
            break;
        }

        case CMD_SET_RENDER_TARGETS: {
            NvnRtRec rt;
            int n = 0;
            if (!nvn_rt_unpack(p, sz, &rt, &n)) break;
            fg_commit_cur_pass();
            s_fg.rt_count = n;
            for (int i = 0; i < 8; i++) {
                if (i < n) {
                    s_fg.rt_color[i]     = rt.tex[i];
                    s_fg.rt_has_cview[i] = rt.has_view[i];
                    if (rt.has_view[i]) s_fg.rt_cview[i] = rt.views[i];
                } else {
                    s_fg.rt_color[i]     = NULL;
                    s_fg.rt_has_cview[i] = 0u;
                }
            }
            s_fg.rt_depth     = rt.depth;
            s_fg.rt_has_dview = rt.has_dview;
            if (rt.has_dview) s_fg.rt_dview = rt.dview;
            fg_open_cur_pass_from_state();
            break;
        }

        case CMD_CLEAR_COLOR: {
            if (sz < sizeof(CmdRec) || !s_fg.render_enable) break;
            const CmdRec *r = (const CmdRec *)p;
            int idx = (int)r->x[0];
            uint32_t cmask = (uint32_t)r->x[2] & 0xFu;
            if (cmask != 0u && idx >= 0 && idx < 8) {
                if (!s_fg.cur_pass.active) fg_open_cur_pass_from_state();
                if (idx < (int)s_fg.cur_pass.rec.rt_count) {
                    s_fg.cur_pass.rec.clear_mask |= (1u << (uint32_t)idx);
                }
            }
            break;
        }

        case CMD_CLEAR_DEPTH_STENCIL: {
            if (sz < sizeof(CmdRec) || !s_fg.render_enable) break;
            const CmdRec *r = (const CmdRec *)p;
            bool clr_d = (r->x[0] != 0ull);
            uint8_t st_mask = (uint8_t)r->x[2];
            if (!s_fg.cur_pass.active) fg_open_cur_pass_from_state();
            if (s_fg.cur_pass.rec.has_depth) {
                if (clr_d)        s_fg.cur_pass.rec.clear_mask |= AFG_CLEAR_DEPTH_BIT;
                if (st_mask != 0) s_fg.cur_pass.rec.clear_mask |= AFG_CLEAR_STENCIL_BIT;
            }
            break;
        }

        case CMD_BIND_PROGRAM: {
            if (sz < sizeof(CmdRec2)) break;
            const CmdRec2 *rp = (const CmdRec2 *)p;
            NvnProgram *prog = (NvnProgram *)(uintptr_t)rp->x[0];
            uint32_t bits    = (uint32_t)rp->x[1];
            s_fg.program = nvn_bind_program(s_fg.program, &s_fg.bound_stages, prog, bits);
            for (uint32_t s = 0u; s < 6u; s++) {
                if (!(bits & (1u << s))) continue;
                if (prog && (prog->stage_mask & (1u << s))) {
                    uint64_t sh = prog->stages[s].hash;
                    if (!sh) sh = nvn_shader_stage_hash(&prog->stages[s]);
                    s_fg.stage_hash[s] = sh;
                } else {
                    s_fg.stage_hash[s] = 0ull;
                }
            }
            break;
        }

        case CMD_SET_TEXTURE_POOL:
            if (sz >= sizeof(CmdRec1)) {
                s_fg.tex_pool = (NvnDescPool *)(uintptr_t)((const CmdRec1 *)p)->x[0];
            }
            break;

        case CMD_BIND_TEXTURES: {
            if (sz < sizeof(CmdBindRec)) break;
            const CmdBindRec *rb = (const CmdBindRec *)p;
            uint32_t stg   = rb->a;
            uint32_t first = rb->b;
            uint32_t count = rb->c;
            uint32_t max_n = extra_sz / (uint32_t)sizeof(uint64_t);
            if (count > max_n) count = max_n;
            if (stg < 2u) {
                const uint64_t *hs = (const uint64_t *)extra;
                for (uint32_t i = 0u; i < count && (first + i) < 32u; i++) {
                    uint32_t sl = first + i;
                    s_fg.tex_handles[stg][sl] = hs[i];
                    if (hs[i] != 0ull) s_fg.tex_bound_mask[stg] |=  (1u << sl);
                    else               s_fg.tex_bound_mask[stg] &= ~(1u << sl);
                }
            }
            break;
        }

        case CMD_BIND_UNIFORM_BUFFERS: {
            if (sz < sizeof(CmdBindRec)) break;
            const CmdBindRec *rb = (const CmdBindRec *)p;
            uint32_t stg   = rb->a;
            uint32_t first = rb->b;
            uint32_t count = rb->c;
            uint32_t max_n = extra_sz / (uint32_t)sizeof(NvnBufRange);
            if (count > max_n) count = max_n;
            if (stg < 2u) {
                const NvnBufRange *br = (const NvnBufRange *)extra;
                for (uint32_t i = 0u; i < count && (first + i) < 16u; i++) {
                    uint32_t sl = first + i;
                    s_fg.ubos[stg][sl] = br[i];
                    if (br[i].address != 0ull && br[i].size != 0ull) {
                        s_fg.ubo_bound_mask[stg] |=  (1u << sl);
                    } else {
                        s_fg.ubo_bound_mask[stg] &= ~(1u << sl);
                    }
                }
            }
            break;
        }

        case CMD_UPDATE_UNIFORM_BUFFER: {
            if (sz < sizeof(CmdRec2)) break;
            const CmdRec2 *ru = (const CmdRec2 *)p;
            uint64_t addr = ru->x[0];
            uint64_t usz  = ru->x[1];
            if (usz > extra_sz) usz = extra_sz;
            fg_record_ubo_update(addr, (uint32_t)usz, extra);
            break;
        }

        case CMD_CLEAR_BUFFER:
        case CMD_COPY_BUFFER_TO_BUFFER:
        case CMD_COPY_TEXTURE_TO_BUFFER:
            fg_ubo_cache_inval();
            break;

        case CMD_BARRIER:
            fg_ubo_cache_inval();
            if (s_fg.cur_pass.active) {
                s_fg.cur_pass.rec.barrier_count++;
            }
            break;

        case CMD_SET_RENDER_ENABLE:
            s_fg.render_enable = (h->flags != 0u);
            break;

        case CMD_SET_RENDER_ENABLE_CONDITIONAL: {
            if (sz < sizeof(CmdRec1)) break;
            uint32_t mode = h->flags;
            uint64_t addr = ((const CmdRec1 *)p)->x[0];
            if (fg_guest_range_valid(addr, 32ull)) {
                uint64_t a0 = g_ld64(addr + 0ull);
                uint64_t b0 = g_ld64(addr + 16ull);
                bool eq = (a0 == b0);
                s_fg.render_enable = (mode == 0u) ? eq : !eq;
            } else {
                s_fg.render_enable = true;
            }
            break;
        }

        case CMD_DRAW_ARRAYS: {
            if (sz < sizeof(CmdDrawArraysRec)) break;
            const CmdDrawArraysRec *da = (const CmdDrawArraysRec *)p;
            uint32_t prim  = da->flags & 0xFu;
            uint32_t count = da->count;
            uint32_t inst  = da->inst_cnt ? da->inst_cnt : 1u;
            if (count > 0u) {
                fg_record_draw(prim, (uint64_t)count * (uint64_t)inst);
            }
            break;
        }

        case CMD_DRAW_ELEMENTS: {
            if (sz < sizeof(CmdDrawElemRec)) break;
            const CmdDrawElemRec *de = (const CmdDrawElemRec *)p;
            uint32_t prim     = de->flags & 0xFu;
            uint32_t count    = de->count;
            uint64_t idx_addr = de->idx_addr;
            uint32_t inst     = de->inst_cnt ? de->inst_cnt : 1u;
            if (count > 0u && idx_addr != 0ull) {
                fg_record_draw(prim, (uint64_t)count * (uint64_t)inst);
            }
            break;
        }

        case CMD_DRAW_ARRAYS_INDIRECT:
        case CMD_DRAW_ELEMENTS_INDIRECT: {
            if (sz < sizeof(CmdRec)) break;
            const CmdRec *r = (const CmdRec *)p;
            uint32_t prim = (uint32_t)r->x[0];
            uint64_t ind  = (op == CMD_DRAW_ELEMENTS_INDIRECT) ? r->x[3] : r->x[1];
            uint64_t verts = 0ull;
            if (fg_guest_range_valid(ind, 8ull)) {
                uint32_t cnt  = g_ld32(ind + 0ull);
                uint32_t inst = g_ld32(ind + 4ull);
                verts = (uint64_t)cnt * (uint64_t)(inst ? inst : 1u);
            }
            fg_record_draw(prim, verts);
            break;
        }

        default:
            break;
        }

        p += sz;
    }
}

// ---- W=8 sliding-window Period-2 (A-B-A-B) detector
static uint8_t fg_detect_p2_run(const uint64_t *seq, uint32_t n) {
    if (n < 4u) return 0u;
    uint64_t a = seq[n - 1u];
    uint64_t b = seq[n - 2u];
    if (a == b) return 0u;
    if (seq[n - 3u] != a || seq[n - 4u] != b) return 0u;
    uint32_t len = 4u;
    while (len < n && seq[n - 1u - len] == seq[n + 1u - len]) {
        len++;
    }
    return (uint8_t)len;
}

static void fg_win_push(uint64_t topo, uint64_t tex_h, uint64_t sem) {
    if (s_fg.win_count < AFG_FLICKER_WINDOW) {
        uint32_t i = s_fg.win_count++;
        s_fg.win_topo[i] = topo;
        s_fg.win_tex[i]  = tex_h;
        s_fg.win_sem[i]  = sem;
    } else {
        memmove(&s_fg.win_topo[0], &s_fg.win_topo[1], (AFG_FLICKER_WINDOW - 1u) * sizeof(uint64_t));
        memmove(&s_fg.win_tex[0],  &s_fg.win_tex[1],  (AFG_FLICKER_WINDOW - 1u) * sizeof(uint64_t));
        memmove(&s_fg.win_sem[0],  &s_fg.win_sem[1],  (AFG_FLICKER_WINDOW - 1u) * sizeof(uint64_t));
        s_fg.win_topo[AFG_FLICKER_WINDOW - 1u] = topo;
        s_fg.win_tex[AFG_FLICKER_WINDOW - 1u]  = tex_h;
        s_fg.win_sem[AFG_FLICKER_WINDOW - 1u]  = sem;
    }
}

// ---- Public lifecycle & hooks
void nvn_frame_graph_init(void) {
    const char *env = getenv("ACNH_AFG_OUT");
    if (!env || env[0] == '\0') {
        __atomic_store_n(&g_nvn_fg_active, 0u, __ATOMIC_RELEASE);
        return;
    }

    memset(&s_fg, 0, sizeof s_fg);
    s_fg.lock = wiiu_mutex_create();
    s_fg.render_enable  = true;
    s_fg.ubo_cache_gen  = 1u;
    s_fg.ubo_shadow_gen = 1u;

    FILE *fp = fopen(env, "wb");
    if (!fp) {
        LOG("[afg1] failed to open ACNH_AFG_OUT='%s' for writing\n", env);
        __atomic_store_n(&g_nvn_fg_active, 0u, __ATOMIC_RELEASE);
        return;
    }

    AfgFileHdr hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.magic       = AFG_FILE_MAGIC;
    hdr.version     = AFG_VERSION;
    hdr.flags       = 0u;
    hdr.header_size = (uint32_t)sizeof(AfgFileHdr);
    if (fwrite(&hdr, sizeof hdr, 1u, fp) != 1u) {
        fclose(fp);
        LOG("[afg1] failed to write AFG1 header to '%s'\n", env);
        __atomic_store_n(&g_nvn_fg_active, 0u, __ATOMIC_RELEASE);
        return;
    }
    fflush(fp);

    s_fg.fp = fp;
    strncpy(s_fg.out_path, env, sizeof(s_fg.out_path) - 1u);
    s_fg.out_path[sizeof(s_fg.out_path) - 1u] = '\0';
    __atomic_store_n(&g_nvn_fg_active, 1u, __ATOMIC_RELEASE);
    LOG("[afg1] canonical frame graph capture enabled -> %s\n", s_fg.out_path);
}

void nvn_frame_graph_exec_batch(const uint64_t *handles, int count) {
    if (!nvn_frame_graph_active() || !handles || count <= 0) return;
    wiiu_mutex_lock(s_fg.lock);
    if (s_fg.fp) {
        fg_ubo_cache_inval();
        FgWalkCtx ctx;
        ctx.records = 0u;
        for (int i = 0; i < count; i++) {
            if (handles[i]) {
                fg_walk_list(handles[i], 0u, &ctx);
            }
        }
    }
    wiiu_mutex_unlock(s_fg.lock);
}

void nvn_frame_graph_present(const NvnTexture *tex) {
    if (!nvn_frame_graph_active()) return;
    wiiu_mutex_lock(s_fg.lock);
    if (!s_fg.fp) {
        wiiu_mutex_unlock(s_fg.lock);
        return;
    }

    fg_commit_cur_pass();

    uint32_t fidx = ++s_fg.frame_index;
    uint32_t npass = s_fg.pass_count;

    uint32_t total_draws = 0u;
    uint32_t dead_draws  = 0u;
    uint32_t nan_draws   = 0u;
    uint32_t inf_draws   = 0u;
    uint32_t zero_draws  = 0u;
    uint64_t topo_h = fnv_init();
    uint64_t tex_h  = fnv_init();
    uint64_t sem_h  = fnv_init();
    uint32_t rec_bytes = (uint32_t)sizeof(AfgFrameHdr);

    topo_h = fnv_u32(topo_h, npass);
    for (uint32_t i = 0u; i < npass; i++) {
        const AfgPassRec *pr = &s_fg.passes[i].rec;
        total_draws += pr->draw_count;
        dead_draws  += pr->dead_slot_draws;
        nan_draws   += pr->nan_ubo_draws;
        inf_draws   += pr->inf_ubo_draws;
        zero_draws  += pr->zero_ubo_draws;

        topo_h = fnv_u64(topo_h, pr->pass_rt_hash);
        topo_h = fnv_u8(topo_h, pr->rt_count);
        topo_h = fnv_u8(topo_h, pr->has_depth);
        topo_h = fnv_u32(topo_h, pr->clear_mask);
        topo_h = fnv_u32(topo_h, pr->draw_count);
        topo_h = fnv_u64(topo_h, pr->total_verts);
        topo_h = fnv_u64(topo_h, pr->shader_hist_hash);

        rec_bytes += (uint32_t)sizeof(AfgPassRec) +
                     (uint32_t)pr->shader_bucket_count * (uint32_t)sizeof(AfgShaderBucket);
    }

    tex_h = fnv_u64(tex_h, topo_h);
    for (uint32_t i = 0u; i < npass; i++) {
        const AfgPassRec *pr = &s_fg.passes[i].rec;
        tex_h = fnv_u64(tex_h, pr->tex_digest);
        tex_h = fnv_u32(tex_h, pr->dead_slot_draws);
    }

    sem_h = fnv_u64(sem_h, tex_h);
    for (uint32_t i = 0u; i < npass; i++) {
        const AfgPassRec *pr = &s_fg.passes[i].rec;
        sem_h = fnv_u64(sem_h, pr->ubo_digest);
        sem_h = fnv_u32(sem_h, pr->nan_ubo_draws);
        sem_h = fnv_u32(sem_h, pr->inf_ubo_draws);
        sem_h = fnv_u32(sem_h, pr->zero_ubo_draws);
        sem_h = fnv_u32(sem_h, pr->barrier_count);
    }

    // W=8 sliding-window Period-2 (A-B-A-B) temporal flicker detection
    fg_win_push(topo_h, tex_h, sem_h);
    uint8_t p2_topo = fg_detect_p2_run(s_fg.win_topo, s_fg.win_count);
    uint8_t p2_tex  = fg_detect_p2_run(s_fg.win_tex,  s_fg.win_count);
    uint8_t p2_ubo  = fg_detect_p2_run(s_fg.win_sem,  s_fg.win_count);
    uint8_t fflags  = 0u;
    if (p2_topo >= 4u) fflags |= AFG_FLICKER_TOPO;
    if (p2_tex  >= 4u) fflags |= AFG_FLICKER_TEX;
    if (p2_ubo  >= 4u) fflags |= AFG_FLICKER_UBO;
    uint8_t p2_len = (p2_topo > p2_tex) ? p2_topo : p2_tex;
    if (p2_len == 0u) p2_len = p2_ubo;
    if ((fflags & (AFG_FLICKER_TOPO | AFG_FLICKER_TEX)) != 0u) {
        s_fg.total_flicker_events++;
    }

    AfgFrameHdr fhdr;
    memset(&fhdr, 0, sizeof fhdr);
    fhdr.rec_magic       = AFG_FRAME_MAGIC;
    fhdr.rec_bytes       = rec_bytes;
    fhdr.frame_index     = fidx;
    fhdr.pass_count      = npass;
    fhdr.total_draws     = total_draws;
    fhdr.dead_slot_draws = dead_draws;
    fhdr.nan_ubo_draws   = nan_draws;
    fhdr.inf_ubo_draws   = inf_draws;
    fhdr.zero_ubo_draws  = zero_draws;
    fhdr.flicker_events  = s_fg.total_flicker_events;
    fhdr.flicker_flags   = fflags;
    fhdr.flicker_p2_len  = p2_len;
    fhdr.present_rt_id   = fg_rt_logical_id(tex);
    fhdr.present_fmt     = tex ? tex->format : 0u;
    fhdr.present_width   = tex ? (uint16_t)(tex->width > 0xFFFFu ? 0xFFFFu : tex->width) : 0u;
    fhdr.present_height  = tex ? (uint16_t)(tex->height > 0xFFFFu ? 0xFFFFu : tex->height) : 0u;
    fhdr.topology_hash   = topo_h;
    fhdr.semantic_hash   = sem_h;
    fhdr.tex_frame_hash  = tex_h;

    fwrite(&fhdr, sizeof fhdr, 1u, s_fg.fp);
    for (uint32_t i = 0u; i < npass; i++) {
        const FgPassBuf *pb = &s_fg.passes[i];
        fwrite(&pb->rec, sizeof pb->rec, 1u, s_fg.fp);
        if (pb->rec.shader_bucket_count > 0u) {
            fwrite(pb->buckets, sizeof(AfgShaderBucket), pb->rec.shader_bucket_count, s_fg.fp);
        }
    }
    fflush(s_fg.fp);

    s_fg.total_draws_captured  += total_draws;
    s_fg.total_passes_captured += npass;
    s_fg.total_dead_slot_draws += dead_draws;
    s_fg.total_nan_ubo_draws   += nan_draws;

    // Reset per-frame state (canonical RT table & pass list)
    s_fg.pass_count      = 0u;
    s_fg.frame_rt_count  = 0u;
    s_fg.cur_pass.active = false;
    s_fg.ubo_shadow_gen++;
    if (s_fg.ubo_shadow_gen == 0u) {
        memset(s_fg.ubo_shadow, 0, sizeof s_fg.ubo_shadow);
        s_fg.ubo_shadow_gen = 1u;
    }
    fg_ubo_cache_inval();

    wiiu_mutex_unlock(s_fg.lock);
}

void nvn_frame_graph_forget_tex(const NvnTexture *tex) {
    if (!nvn_frame_graph_active() || !tex) return;
    wiiu_mutex_lock(s_fg.lock);
    for (int i = 0; i < 8; i++) {
        if (s_fg.rt_color[i] == tex) s_fg.rt_color[i] = NULL;
    }
    if (s_fg.rt_depth == tex) s_fg.rt_depth = NULL;
    wiiu_mutex_unlock(s_fg.lock);
}

void nvn_frame_graph_forget_tex_pool(const NvnDescPool *pool) {
    if (!nvn_frame_graph_active() || !pool) return;
    wiiu_mutex_lock(s_fg.lock);
    if (s_fg.tex_pool == pool) s_fg.tex_pool = NULL;
    wiiu_mutex_unlock(s_fg.lock);
}

void nvn_frame_graph_shutdown(void) {
    if (!nvn_frame_graph_active()) return;
    __atomic_store_n(&g_nvn_fg_active, 0u, __ATOMIC_RELEASE);

    wiiu_mutex_lock(s_fg.lock);
    if (s_fg.fp) {
        fflush(s_fg.fp);
        fclose(s_fg.fp);
        s_fg.fp = NULL;
    }
    LOG("[afg1] closed '%s': frames=%u passes=%llu draws=%llu dead_slot_draws=%llu nan_ubo_draws=%llu flicker_events=%u\n",
        s_fg.out_path,
        (unsigned)s_fg.frame_index,
        (unsigned long long)s_fg.total_passes_captured,
        (unsigned long long)s_fg.total_draws_captured,
        (unsigned long long)s_fg.total_dead_slot_draws,
        (unsigned long long)s_fg.total_nan_ubo_draws,
        (unsigned)s_fg.total_flicker_events);

    for (uint32_t i = 0u; i < s_fg.pass_cap; i++) {
        free(s_fg.passes[i].buckets);
    }
    free(s_fg.passes);
    free(s_fg.cur_pass.buckets);
    s_fg.passes           = NULL;
    s_fg.pass_cap         = 0u;
    s_fg.pass_count       = 0u;
    s_fg.cur_pass.buckets = NULL;
    s_fg.cur_pass.buckets_cap = 0u;
    wiiu_mutex_unlock(s_fg.lock);
}

#else
typedef int acnh_nvn_frame_graph_wiiu_unused_t;
#endif
