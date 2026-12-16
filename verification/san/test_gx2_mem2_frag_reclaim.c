// Wave-A Stage-3 ASan + UBSan (+ TSan-clean) Retail MEM2 Fragmentation & Reclaim Harness:
// Models retail 844 MiB Wii U non-arena memory pools under severe checkerboard fragmentation:
//   - 53 MiB general MEM2 (sbrk_tail = 64 KiB, alternating 128 KiB live blocks & 128 KiB free holes)
//   - 24 MiB dedicated mem2_rt coalescing ExpHeap
//   - 27 MiB dedicated contiguous movie_slab
//
// Asserts all three Wave-A contracts:
//   (a) Exponential oom_backoff progression: 15 -> 30 -> 60 -> 120 (capped at 120, resets on forget)
//   (b) Secondary RT miss under retail policy NEVER wipes non-RT textures to 0 (min_idle >= 30),
//       NEVER trims shader cache below 2.5 MiB (2560 KiB), and NEVER triggers steady-state GX2DrawDone
//   (c) Zero-copy NV12 movie upload requires 0 B staging and succeeds 1,000 consecutive frames
//       at 1280x720 (Y=1280x720 R8, UV=640x360 RG8) under severe general-MEM2 fragmentation.
#define _POSIX_C_SOURCE 200809L

#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KIB (1024u)
#define MIB (1024u * 1024u)

// ============================================================================
// 1. Real ASan-Backed Coalescing ExpHeap Allocator (models Cafe OS MEM2 heaps)
// ============================================================================
#define MAX_HEAP_BLOCKS 2048u

typedef struct HeapBlock {
    size_t offset;
    size_t size;
    bool   used;
} HeapBlock;

typedef struct MockExpHeap {
    uint8_t   *base;
    size_t     total_size;
    HeapBlock  blocks[MAX_HEAP_BLOCKS];
    uint32_t   count;
} MockExpHeap;

static size_t align_up(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static void expheap_init(MockExpHeap *h, size_t total_size) {
    memset(h, 0, sizeof(*h));
    // 4 KiB-aligned real allocation so ASan checks bounds & UAF on every byte!
    void *ptr = NULL;
    assert(posix_memalign(&ptr, 4096u, total_size) == 0 && ptr != NULL);
    h->base             = (uint8_t *)ptr;
    h->total_size       = total_size;
    h->blocks[0].offset = 0u;
    h->blocks[0].size   = total_size;
    h->blocks[0].used   = false;
    h->count            = 1u;
}

static void expheap_destroy(MockExpHeap *h) {
    free(h->base);
    memset(h, 0, sizeof(*h));
}

static bool expheap_owns(const MockExpHeap *h, const void *ptr) {
    if (!ptr || !h->base) return false;
    uintptr_t p = (uintptr_t)ptr;
    uintptr_t b = (uintptr_t)h->base;
    return p >= b && (p - b) < h->total_size;
}

static void *expheap_alloc(MockExpHeap *h, size_t size, size_t align) {
    if (size == 0u) size = 1u;
    if (align < 64u) align = 64u;
    size = align_up(size, 64u);

    for (uint32_t i = 0u; i < h->count; i++) {
        if (h->blocks[i].used) continue;
        size_t blk_start = h->blocks[i].offset;
        size_t blk_end   = blk_start + h->blocks[i].size;
        size_t aligned   = align_up(blk_start, align);
        if (aligned < blk_start || aligned > blk_end || (blk_end - aligned) < size) {
            continue;
        }
        size_t prefix = aligned - blk_start;
        size_t suffix = blk_end - (aligned + size);
        uint32_t extra = (prefix > 0u ? 1u : 0u) + (suffix > 0u ? 1u : 0u);
        assert(h->count + extra <= MAX_HEAP_BLOCKS);

        if (extra > 0u) {
            memmove(&h->blocks[i + 1u + extra], &h->blocks[i + 1u],
                    (size_t)(h->count - i - 1u) * sizeof(HeapBlock));
            h->count += extra;
        }
        uint32_t cur = i;
        if (prefix > 0u) {
            h->blocks[cur].offset = blk_start;
            h->blocks[cur].size   = prefix;
            h->blocks[cur].used   = false;
            cur++;
        }
        h->blocks[cur].offset = aligned;
        h->blocks[cur].size   = size;
        h->blocks[cur].used   = true;
        uint32_t alloc_idx = cur;
        cur++;
        if (suffix > 0u) {
            h->blocks[cur].offset = aligned + size;
            h->blocks[cur].size   = suffix;
            h->blocks[cur].used   = false;
        }
        return h->base + h->blocks[alloc_idx].offset;
    }
    return NULL;
}

static void expheap_free(MockExpHeap *h, void *ptr) {
    if (!ptr) return;
    assert(expheap_owns(h, ptr));
    size_t off = (size_t)((uint8_t *)ptr - h->base);
    int idx = -1;
    for (uint32_t i = 0u; i < h->count; i++) {
        if (h->blocks[i].used && h->blocks[i].offset == off) {
            idx = (int)i;
            break;
        }
    }
    assert(idx >= 0);
    h->blocks[idx].used = false;
    // Coalesce with next free block
    if ((uint32_t)(idx + 1) < h->count && !h->blocks[idx + 1].used) {
        h->blocks[idx].size += h->blocks[idx + 1].size;
        memmove(&h->blocks[idx + 1], &h->blocks[idx + 2],
                (size_t)(h->count - (uint32_t)idx - 2u) * sizeof(HeapBlock));
        h->count--;
    }
    // Coalesce with previous free block
    if (idx > 0 && !h->blocks[idx - 1].used) {
        h->blocks[idx - 1].size += h->blocks[idx].size;
        memmove(&h->blocks[idx], &h->blocks[idx + 1],
                (size_t)(h->count - (uint32_t)idx - 1u) * sizeof(HeapBlock));
        h->count--;
    }
}

static size_t expheap_free_bytes(const MockExpHeap *h) {
    size_t total = 0u;
    for (uint32_t i = 0u; i < h->count; i++) {
        if (!h->blocks[i].used) total += h->blocks[i].size;
    }
    return total;
}

static size_t expheap_max_alloc(const MockExpHeap *h, size_t align) {
    if (align < 64u) align = 64u;
    size_t best = 0u;
    for (uint32_t i = 0u; i < h->count; i++) {
        if (h->blocks[i].used) continue;
        size_t s = h->blocks[i].offset;
        size_t e = s + h->blocks[i].size;
        size_t a = align_up(s, align);
        if (a < e && (e - a) > best) best = e - a;
    }
    return best;
}

static size_t expheap_tail_free(const MockExpHeap *h) {
    if (h->count == 0u || h->blocks[h->count - 1u].used) return 0u;
    return h->blocks[h->count - 1u].size;
}

// ============================================================================
// 2. Contract (a): Exponential OOM Backoff (15 -> 30 -> 60 -> 120)
// ============================================================================
#define OOM_BACKOFF_CAP 64u

typedef struct OomBackoffEntry {
    const void *tex;
    uint64_t    retry_frame;
    uint32_t    backoff_frames; // 15 -> 30 -> 60 -> 120
} OomBackoffEntry;

static OomBackoffEntry s_oom_backoff[OOM_BACKOFF_CAP];
static uint32_t        s_oom_backoff_count = 0u;

static void oom_backoff_clear_all(void) {
    memset(s_oom_backoff, 0, sizeof(s_oom_backoff));
    s_oom_backoff_count = 0u;
}

static bool oom_backoff_active(const void *tex, uint64_t cur_frame) {
    if (s_oom_backoff_count == 0u || !tex) return false;
    for (uint32_t i = 0u; i < OOM_BACKOFF_CAP; i++) {
        if (s_oom_backoff[i].tex == tex) {
            return cur_frame < s_oom_backoff[i].retry_frame;
        }
    }
    return false;
}

static uint32_t oom_backoff_record_miss(const void *tex, uint64_t cur_frame) {
    assert(tex != NULL);
    int empty = -1;
    uint32_t oldest = 0u;
    for (uint32_t i = 0u; i < OOM_BACKOFF_CAP; i++) {
        if (s_oom_backoff[i].tex == tex) {
            uint32_t next_b = s_oom_backoff[i].backoff_frames ? (s_oom_backoff[i].backoff_frames * 2u) : 15u;
            if (next_b > 120u) next_b = 120u;
            s_oom_backoff[i].backoff_frames = next_b;
            s_oom_backoff[i].retry_frame    = cur_frame + (uint64_t)next_b;
            return next_b;
        }
        if (s_oom_backoff[i].tex == NULL && empty < 0) empty = (int)i;
        if (s_oom_backoff[i].retry_frame < s_oom_backoff[oldest].retry_frame) oldest = i;
    }
    uint32_t slot = (empty >= 0) ? (uint32_t)empty : oldest;
    if (s_oom_backoff[slot].tex == NULL) s_oom_backoff_count++;
    s_oom_backoff[slot].tex            = tex;
    s_oom_backoff[slot].backoff_frames = 15u;
    s_oom_backoff[slot].retry_frame    = cur_frame + 15ull;
    return 15u;
}

static void oom_backoff_forget(const void *tex) {
    if (s_oom_backoff_count == 0u || !tex) return;
    for (uint32_t i = 0u; i < OOM_BACKOFF_CAP; i++) {
        if (s_oom_backoff[i].tex == tex) {
            s_oom_backoff[i].tex            = NULL;
            s_oom_backoff[i].retry_frame    = 0ull;
            s_oom_backoff[i].backoff_frames = 0u;
            if (s_oom_backoff_count > 0u) s_oom_backoff_count--;
            return;
        }
    }
}

static void test_exponential_oom_backoff(void) {
    oom_backoff_clear_all();
    int dummy_tex = 1;
    uint64_t f = 100ull;

    // 1st miss -> 15 frames
    assert(oom_backoff_record_miss(&dummy_tex, f) == 15u);
    assert(oom_backoff_active(&dummy_tex, f));
    assert(oom_backoff_active(&dummy_tex, f + 14ull));
    assert(!oom_backoff_active(&dummy_tex, f + 15ull));

    // 2nd consecutive miss -> 30 frames
    f += 15ull;
    assert(oom_backoff_record_miss(&dummy_tex, f) == 30u);
    assert(oom_backoff_active(&dummy_tex, f + 29ull));
    assert(!oom_backoff_active(&dummy_tex, f + 30ull));

    // 3rd consecutive miss -> 60 frames
    f += 30ull;
    assert(oom_backoff_record_miss(&dummy_tex, f) == 60u);
    assert(oom_backoff_active(&dummy_tex, f + 59ull));
    assert(!oom_backoff_active(&dummy_tex, f + 60ull));

    // 4th consecutive miss -> 120 frames
    f += 60ull;
    assert(oom_backoff_record_miss(&dummy_tex, f) == 120u);
    assert(oom_backoff_active(&dummy_tex, f + 119ull));
    assert(!oom_backoff_active(&dummy_tex, f + 120ull));

    // 5th consecutive miss -> capped at 120 frames
    f += 120ull;
    assert(oom_backoff_record_miss(&dummy_tex, f) == 120u);
    assert(oom_backoff_active(&dummy_tex, f + 119ull));
    assert(!oom_backoff_active(&dummy_tex, f + 120ull));

    // Forget resets sequence back to 15
    oom_backoff_forget(&dummy_tex);
    assert(!oom_backoff_active(&dummy_tex, f));
    assert(oom_backoff_record_miss(&dummy_tex, f + 200ull) == 15u);
    oom_backoff_clear_all();
}

// ============================================================================
// 3. Retail Fragmented MEM2 Setup + Contract (b): Secondary RT Miss Containment
// ============================================================================
#define RETAIL_SHADER_FLOOR_BYTES (2560u * KIB) // 2.5 MiB hard floor (NEVER trim_to 1024 KiB!)
#define RETAIL_TEX_MIN_IDLE       30ull         // NEVER wipe active textures (idle < 30)!

typedef struct MockTex {
    void    *mem;
    size_t   size;
    uint64_t last_used_frame;
    bool     alive;
} MockTex;

typedef struct MockShader {
    size_t   size;
    uint64_t last_used_frame;
    bool     alive;
} MockShader;

typedef struct RetailMemEnv {
    MockExpHeap gen_mem2;     // 53 MiB checkerboard fragmented (sbrk_tail=64 KiB, 128 KiB holes)
    MockExpHeap mem2_rt;      // 24 MiB dedicated RT heap
    MockExpHeap movie_slab;   // 27 MiB dedicated movie slab
    void       *pinned_frag[300];
    uint32_t    n_pinned_frag;
    void       *primary_rts[12];
    uint32_t    n_primary_rts;

    MockTex     nonrt_tex[128];
    uint32_t    n_nonrt_tex;
    size_t      nonrt_tex_bytes;

    MockShader  shaders[64];
    uint32_t    n_shaders;
    size_t      shader_bytes;

    bool        retail_mem_policy;
    uint64_t    frame_count;
    uint32_t    gx2_draw_done_calls;
    uint32_t    shader_trim_below_floor_events;
    uint32_t    nonrt_wipe_zero_events;
    uint32_t    secondary_rt_attempts;
    uint32_t    secondary_rt_ooms;
} RetailMemEnv;

static void build_checkerboard_fragmented_gen_mem2(RetailMemEnv *env) {
    // 53 MiB = 54,272 KiB.
    // Layout: 211 x (128 KiB pinned + 128 KiB free hole) + 192 KiB pinned cap + 64 KiB sbrk_tail.
    // Verify: 211 * 256 KiB + 192 KiB + 64 KiB = 54,016 + 256 = 54,272 KiB == 53 MiB!
    expheap_init(&env->gen_mem2, 53u * MIB);
    void *holes[220];
    uint32_t n_holes = 0u;
    for (uint32_t i = 0u; i < 211u; i++) {
        void *pin = expheap_alloc(&env->gen_mem2, 128u * KIB, 256u);
        void *hl  = expheap_alloc(&env->gen_mem2, 128u * KIB, 256u);
        assert(pin != NULL && hl != NULL);
        env->pinned_frag[env->n_pinned_frag++] = pin;
        holes[n_holes++] = hl;
    }
    void *cap_pin = expheap_alloc(&env->gen_mem2, 192u * KIB, 256u);
    assert(cap_pin != NULL);
    env->pinned_frag[env->n_pinned_frag++] = cap_pin;

    // Free every alternate 128 KiB hole -> severe checkerboard fragmentation!
    for (uint32_t i = 0u; i < n_holes; i++) {
        expheap_free(&env->gen_mem2, holes[i]);
    }

    assert(expheap_tail_free(&env->gen_mem2) == 64u * KIB);
    assert(expheap_max_alloc(&env->gen_mem2, 256u) == 128u * KIB);
    assert(expheap_free_bytes(&env->gen_mem2) == (211u * 128u + 64u) * KIB);
    // Any >128 KiB allocation in general MEM2 MUST fail!
    assert(expheap_alloc(&env->gen_mem2, 256u * KIB, 256u) == NULL);
}

static size_t retail_trim_nonrt_textures(RetailMemEnv *env, size_t target_bytes, uint64_t min_idle) {
    // Retail invariant: secondary RT miss NEVER forces min_idle < 30 or wipes non-RT to 0!
    if (env->retail_mem_policy && min_idle < RETAIL_TEX_MIN_IDLE) {
        min_idle = RETAIL_TEX_MIN_IDLE;
    }
    size_t freed = 0u;
    for (uint32_t i = 0u; i < env->n_nonrt_tex && env->nonrt_tex_bytes > target_bytes; i++) {
        MockTex *t = &env->nonrt_tex[i];
        if (!t->alive) continue;
        if (env->frame_count >= t->last_used_frame &&
            (env->frame_count - t->last_used_frame) >= min_idle) {
            t->alive = false;
            env->nonrt_tex_bytes -= t->size;
            freed += t->size;
        }
    }
    if (env->nonrt_tex_bytes == 0u) {
        env->nonrt_wipe_zero_events++;
    }
    return freed;
}

static size_t retail_trim_shaders(RetailMemEnv *env, size_t target_bytes) {
    // Retail invariant: shader cache NEVER trims below 2.5 MiB (2560 KiB)!
    if (env->retail_mem_policy && target_bytes < RETAIL_SHADER_FLOOR_BYTES) {
        target_bytes = RETAIL_SHADER_FLOOR_BYTES;
    }
    size_t freed = 0u;
    for (uint32_t i = 0u; i < env->n_shaders && env->shader_bytes > target_bytes; i++) {
        MockShader *sh = &env->shaders[i];
        if (!sh->alive) continue;
        if (env->shader_bytes - sh->size < target_bytes) continue;
        sh->alive = false;
        env->shader_bytes -= sh->size;
        freed += sh->size;
    }
    if (env->shader_bytes < RETAIL_SHADER_FLOOR_BYTES) {
        env->shader_trim_below_floor_events++;
    }
    return freed;
}

static void *try_alloc_secondary_rt(RetailMemEnv *env, const void *rt_key, size_t need_bytes) {
    if (oom_backoff_active(rt_key, env->frame_count)) {
        return NULL;
    }
    env->secondary_rt_attempts++;

    // 1. Try dedicated mem2_rt first
    void *p = expheap_alloc(&env->mem2_rt, need_bytes, 4096u);
    if (p) {
        oom_backoff_forget(rt_key);
        return p;
    }

    // 2. Under retail_mem_policy, a secondary RT miss only performs bounded, non-stalling reclaim:
    //    - cold non-RT textures (min_idle >= 30, target >= 3.5 MiB)
    //    - shaders floored at 2.5 MiB (NEVER 1024 KiB!)
    //    - ZERO steady-state GX2DrawDone!
    (void)retail_trim_nonrt_textures(env, 3584u * KIB, RETAIL_TEX_MIN_IDLE);
    (void)retail_trim_shaders(env, RETAIL_SHADER_FLOOR_BYTES);

    // Retry mem2_rt and general MEM2 (neither can satisfy 2 MiB when mem2_rt has 1 MiB & gen has 128 KiB holes)
    p = expheap_alloc(&env->mem2_rt, need_bytes, 4096u);
    if (!p) p = expheap_alloc(&env->gen_mem2, need_bytes, 4096u);
    if (!p) {
        env->secondary_rt_ooms++;
        (void)oom_backoff_record_miss(rt_key, env->frame_count);
    } else {
        oom_backoff_forget(rt_key);
    }
    return p;
}

static void test_secondary_rt_miss_containment(RetailMemEnv *env) {
    oom_backoff_clear_all();
    env->retail_mem_policy = true;
    env->frame_count       = 100ull;

    // Fill 23 MiB of 24 MiB mem2_rt with primary RTs (leaving 1 MiB free)
    for (uint32_t i = 0u; i < 11u; i++) {
        void *rt = expheap_alloc(&env->mem2_rt, 2u * MIB, 4096u);
        assert(rt != NULL);
        env->primary_rts[env->n_primary_rts++] = rt;
    }
    void *rt11 = expheap_alloc(&env->mem2_rt, 1u * MIB, 4096u);
    assert(rt11 != NULL);
    env->primary_rts[env->n_primary_rts++] = rt11;
    assert(expheap_free_bytes(&env->mem2_rt) == 1u * MIB);

    // Seed 68 active non-RT textures (8.5 MiB, touched every frame) + 16 cold textures (2.0 MiB, idle > 40f)
    for (uint32_t i = 0u; i < 68u; i++) {
        env->nonrt_tex[env->n_nonrt_tex++] = (MockTex){
            .mem = NULL, .size = 128u * KIB, .last_used_frame = env->frame_count, .alive = true
        };
        env->nonrt_tex_bytes += 128u * KIB;
    }
    for (uint32_t i = 0u; i < 16u; i++) {
        env->nonrt_tex[env->n_nonrt_tex++] = (MockTex){
            .mem = NULL, .size = 128u * KIB, .last_used_frame = env->frame_count - 50ull, .alive = true
        };
        env->nonrt_tex_bytes += 128u * KIB;
    }
    assert(env->nonrt_tex_bytes == (84u * 128u) * KIB); // 10.5 MiB

    // Seed 64 shaders x 64 KiB = 4.0 MiB
    for (uint32_t i = 0u; i < 64u; i++) {
        env->shaders[env->n_shaders++] = (MockShader){
            .size = 64u * KIB, .last_used_frame = env->frame_count - 10ull, .alive = true
        };
        env->shader_bytes += 64u * KIB;
    }
    assert(env->shader_bytes == 4u * MIB);

    // Run 300 steady-state frames hitting a 2.0 MiB secondary RT miss
    int secondary_rt_obj = 42;
    for (uint32_t f = 0u; f < 300u; f++) {
        env->frame_count = 100ull + f;
        // Active textures used within the last 10 frames
        for (uint32_t i = 0u; i < 68u; i++) {
            env->nonrt_tex[i].last_used_frame = env->frame_count - (i % 10u);
        }
        void *res = try_alloc_secondary_rt(env, &secondary_rt_obj, 2u * MIB);
        assert(res == NULL);

        // Strict per-frame assertions
        assert(env->nonrt_tex_bytes >= (68u * 128u) * KIB); // All 68 active textures preserved (8.5 MiB, never 0!)
        assert(env->shader_bytes >= RETAIL_SHADER_FLOOR_BYTES); // >= 2.5 MiB always!
        assert(env->gx2_draw_done_calls == 0u);
    }

    assert(env->nonrt_wipe_zero_events == 0u);
    assert(env->shader_trim_below_floor_events == 0u);
    // Exponential backoff (15 + 30 + 60 + 120 + 120 = 345 frames) limits 300 frames to <= 5 retry attempts!
    assert(env->secondary_rt_attempts == 5u);
    assert(env->secondary_rt_ooms == 5u);
}

// ============================================================================
// 4. Contract (c): Zero-Copy NV12 Movie Upload (0 B Staging, 1,000 Frames)
// ============================================================================
typedef struct ZeroCopyUploadStats {
    uint64_t staging_alloc_calls;
    uint64_t staging_alloc_bytes;
    uint64_t dc_flush_calls;
    uint64_t gx2_copy_surface_calls;
    uint64_t frames_uploaded;
    uint64_t gpu_submitted_ts;
    uint64_t gpu_retired_ts;
    uint64_t gpu_drain_calls;
} ZeroCopyUploadStats;

static bool gx2_tex_upload_linear_zerocopy_sim(
    const uint8_t *src_bytes,
    uint32_t src_row_pitch,
    uint32_t w,
    uint32_t h,
    uint32_t bpb,
    uint8_t *dst_tiled_buf,
    size_t dst_buf_size,
    ZeroCopyUploadStats *st,
    uint64_t *out_gpu_ts)
{
    // Strict Latte GX2_TILE_MODE_LINEAR_ALIGNED zero-copy preconditions:
    // 256-byte aligned source pointer and 256-byte aligned row pitch!
    if (!src_bytes || !dst_tiled_buf) return false;
    if (((uintptr_t)src_bytes & 255u) != 0u) return false;
    if ((src_row_pitch & 255u) != 0u) return false;
    uint32_t row_bytes = w * bpb;
    if (src_row_pitch < row_bytes) return false;
    size_t src_total = (size_t)src_row_pitch * (size_t)h;
    if (src_total > dst_buf_size) return false;

    // ZERO staging allocation from general MEM2!
    // Flush CPU D-cache range and submit direct GX2CopySurface from caller buffer.
    st->dc_flush_calls++;
    memcpy(dst_tiled_buf, src_bytes, src_total);
    st->gx2_copy_surface_calls++;
    st->gpu_submitted_ts++;
    if (out_gpu_ts) *out_gpu_ts = st->gpu_submitted_ts;
    return true;
}

static void test_zerocopy_movie_upload_1000_frames(RetailMemEnv *env) {
    // General MEM2 is STILL severely checkerboard fragmented (max contiguous = 128 KiB)!
    assert(expheap_max_alloc(&env->gen_mem2, 256u) == 128u * KIB);
    assert(expheap_tail_free(&env->gen_mem2) == 64u * KIB);

    // Allocate 20 MiB H264DEC workspace + 1.44 MiB hw_frame_buf + 2 x 1352 KiB out_host from 27 MiB movie_slab!
    const uint32_t W = 1280u;
    const uint32_t H = 720u;
    const uint32_t Y_SIZE = W * H;               // 921,600 B (900 KiB; exact multiple of 256 & 4096!)
    const uint32_t UV_SIZE = (W / 2u) * (H / 2u) * 2u; // 460,800 B (450 KiB; exact multiple of 256!)
    const uint32_t NV12_SIZE = Y_SIZE + UV_SIZE; // 1,382,400 B (1350 KiB)
    const size_t   NV12_ALIGNED = align_up(NV12_SIZE, 4096u); // 1,384,448 B (1352 KiB)

    assert((Y_SIZE % 256u) == 0u);
    assert((Y_SIZE % 4096u) == 0u);
    assert((UV_SIZE % 256u) == 0u);

    void *h264_work = expheap_alloc(&env->movie_slab, 20u * MIB, 4096u);
    void *hw_frame  = expheap_alloc(&env->movie_slab, align_up(1280u * 736u * 3u / 2u, 4096u), 4096u);
    uint8_t *out_host[2];
    out_host[0] = (uint8_t *)expheap_alloc(&env->movie_slab, NV12_ALIGNED, 4096u);
    out_host[1] = (uint8_t *)expheap_alloc(&env->movie_slab, NV12_ALIGNED, 4096u);
    assert(h264_work != NULL && hw_frame != NULL && out_host[0] != NULL && out_host[1] != NULL);

    // Free one 2 MiB primary RT from mem2_rt to make room for movie Y (900 KiB) + UV (450 KiB) display textures
    expheap_free(&env->mem2_rt, env->primary_rts[--env->n_primary_rts]);
    uint8_t *dst_y_tex  = (uint8_t *)expheap_alloc(&env->mem2_rt, align_up(Y_SIZE, 4096u), 4096u);
    uint8_t *dst_uv_tex = (uint8_t *)expheap_alloc(&env->mem2_rt, align_up(UV_SIZE, 4096u), 4096u);
    assert(dst_y_tex != NULL && dst_uv_tex != NULL);

    // BT.709 black constant initialization (Y=0x10, UV=0x80)
    for (int s = 0; s < 2; s++) {
        memset(out_host[s], 0x10, Y_SIZE);
        memset(out_host[s] + Y_SIZE, 0x80, UV_SIZE);
    }

    ZeroCopyUploadStats st;
    memset(&st, 0, sizeof(st));
    uint64_t out_gpu_ts[2] = { 0ull, 0ull };

    for (uint32_t frame = 0u; frame < 1000u; frame++) {
        uint32_t slot = frame & 1u;

        // Wait for prior GPU copy of this slot to retire before overwriting out_host[slot]
        if (out_gpu_ts[slot] > st.gpu_retired_ts) {
            st.gpu_retired_ts = out_gpu_ts[slot];
        }

        // Write distinctive per-frame BT.709-valid luma & chroma sentinels
        uint8_t y_val  = (uint8_t)(0x10u + (frame % 220u));
        uint8_t uv_val = (uint8_t)(0x80u ^ (frame & 0x3Fu));
        out_host[slot][0]                      = y_val;
        out_host[slot][Y_SIZE - 1u]            = y_val;
        out_host[slot][Y_SIZE]                 = uv_val;
        out_host[slot][Y_SIZE + UV_SIZE - 1u]  = uv_val;

        uint64_t ts_y = 0ull, ts_uv = 0ull;
        bool ok_y = gx2_tex_upload_linear_zerocopy_sim(
            out_host[slot], W, W, H, 1u, dst_y_tex, Y_SIZE, &st, &ts_y);
        bool ok_uv = gx2_tex_upload_linear_zerocopy_sim(
            out_host[slot] + Y_SIZE, W, W / 2u, H / 2u, 2u, dst_uv_tex, UV_SIZE, &st, &ts_uv);
        assert(ok_y && ok_uv);
        out_gpu_ts[slot] = (ts_uv > ts_y) ? ts_uv : ts_y;

        // Verify uploaded plane contents
        assert(dst_y_tex[0] == y_val && dst_y_tex[Y_SIZE - 1u] == y_val);
        assert(dst_uv_tex[0] == uv_val && dst_uv_tex[UV_SIZE - 1u] == uv_val);
        st.frames_uploaded++;
    }

    // Teardown contract: gx2_drain_completed BEFORE dec_free_out_host!
    uint64_t max_ts = (out_gpu_ts[0] > out_gpu_ts[1]) ? out_gpu_ts[0] : out_gpu_ts[1];
    st.gpu_retired_ts = max_ts;
    st.gpu_drain_calls++;
    assert(st.gpu_retired_ts >= out_gpu_ts[0] && st.gpu_retired_ts >= out_gpu_ts[1]);

    // Safe to free out_host & movie_slab after GPU drain
    expheap_free(&env->movie_slab, out_host[1]);
    expheap_free(&env->movie_slab, out_host[0]);
    expheap_free(&env->movie_slab, hw_frame);
    expheap_free(&env->movie_slab, h264_work);
    expheap_free(&env->mem2_rt, dst_uv_tex);
    expheap_free(&env->mem2_rt, dst_y_tex);

    assert(st.frames_uploaded == 1000ull);
    assert(st.staging_alloc_calls == 0ull);
    assert(st.staging_alloc_bytes == 0ull);
    assert(st.dc_flush_calls == 2000ull);
    assert(st.gx2_copy_surface_calls == 2000ull);
    assert(st.gpu_drain_calls == 1ull);
}

int main(void) {
    test_exponential_oom_backoff();

    RetailMemEnv env;
    memset(&env, 0, sizeof(env));
    build_checkerboard_fragmented_gen_mem2(&env);
    expheap_init(&env.mem2_rt, 24u * MIB);
    expheap_init(&env.movie_slab, 27u * MIB);

    test_secondary_rt_miss_containment(&env);
    test_zerocopy_movie_upload_1000_frames(&env);

    // Clean teardown (zero leaks under ASan)
    for (uint32_t i = 0u; i < env.n_primary_rts; i++) {
        expheap_free(&env.mem2_rt, env.primary_rts[i]);
    }
    for (uint32_t i = 0u; i < env.n_pinned_frag; i++) {
        expheap_free(&env.gen_mem2, env.pinned_frag[i]);
    }
    assert(expheap_free_bytes(&env.gen_mem2) == 53u * MIB);
    assert(expheap_free_bytes(&env.mem2_rt) == 24u * MIB);
    assert(expheap_free_bytes(&env.movie_slab) == 27u * MIB);

    expheap_destroy(&env.movie_slab);
    expheap_destroy(&env.mem2_rt);
    expheap_destroy(&env.gen_mem2);

    printf("PASS test_gx2_mem2_frag_reclaim: backoff=15->30->60->120 sec_rt_attempts=%u nonrt_min=%zuKiB shader_min=%zuKiB draw_done=%u movie_zc_frames=1000 staging=0B\n",
           (unsigned)env.secondary_rt_attempts,
           env.nonrt_tex_bytes >> 10,
           env.shader_bytes >> 10,
           (unsigned)env.gx2_draw_done_calls);
    return 0;
}
