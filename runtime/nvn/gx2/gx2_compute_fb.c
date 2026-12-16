// Compute shader fallback dispatcher for Wii U Latte (which lacks OpenGL/NVN CS).
// Routes Maxwell compute shaders by 64-bit FNV-1a hash to either:
//   1. Fullscreen GX2 pixel shader passes compiled in wiiu_shaders.pak
//   2. Core 0 (WIIU_CORE_AUX) CPU worker threads for culling / Hi-Z / indirect-arg compute
// Unrecognized compute hashes are logged once cleanly without stalling or crashing.
#include <stdlib.h>
#include <string.h>

#include "gx2/gx2_backend.h"

typedef enum ComputeRouteKind {
    ROUTE_NONE    = 0,
    ROUTE_CPU     = 1,
    ROUTE_PS_PASS = 2,
} ComputeRouteKind;

typedef struct ComputeRoute {
    uint64_t         cs_hash;
    const char      *name;
    ComputeRouteKind kind;
    Gx2CpuComputeFn  cpu_fn;
    uint64_t         ps_hash;
} ComputeRoute;

#define MAX_COMPUTE_ROUTES 64u
static ComputeRoute s_routes[MAX_COMPUTE_ROUTES];
static uint32_t     s_route_count = 0;

// Deduplicated unknown-compute-hash log
#define MAX_UNKNOWN_CS 128u
static uint64_t s_unknown_cs[MAX_UNKNOWN_CS];
static uint32_t s_unknown_cs_count = 0;

// Core 0 CPU worker state
typedef struct ComputeJob {
    Gx2CpuComputeFn    fn;
    uint32_t           gx, gy, gz;
    Gx2ComputeBindings bindings;
    bool               pending;
    bool               done;
} ComputeJob;

static WiiuThread *s_worker_thread      = NULL;
static WiiuMutex  *s_worker_lock        = NULL;
static WiiuCond   *s_worker_cv          = NULL;
static WiiuCond   *s_done_cv            = NULL;
static volatile bool     s_worker_stop  = false;
static volatile uint32_t s_worker_exited = 0u;
static ComputeJob  s_job;

// 256-byte aligned 16-slot (4 KiB) UBO ring buffer for fullscreen PS compute passes
// so back-to-back compute-replacement PS passes never overwrite in-flight UBO data.
#define CS_UBO_RING_SLOTS  16u
#define CS_UBO_SLOT_SIZE   GX2_UNIFORM_BLOCK_ALIGNMENT
#define CS_UBO_STAGE_SIZE  (CS_UBO_RING_SLOTS * CS_UBO_SLOT_SIZE)
static uint8_t *s_cs_ubo_buf = NULL;
static uint32_t s_cs_ubo_pos = 0u;

static void compute_worker_main(void *arg) {
    (void)arg;
    for (;;) {
        wiiu_mutex_lock(s_worker_lock);
        while (!s_job.pending && !__atomic_load_n(&s_worker_stop, __ATOMIC_ACQUIRE)) {
            wiiu_cond_wait(s_worker_cv, s_worker_lock);
        }
        if (__atomic_load_n(&s_worker_stop, __ATOMIC_ACQUIRE)) {
            if (s_job.pending) {
                s_job.pending = false;
                s_job.done    = true;
                wiiu_cond_broadcast(s_done_cv);
            }
            wiiu_mutex_unlock(s_worker_lock);
            break;
        }
        ComputeJob local = s_job;
        s_job.pending = false;
        wiiu_mutex_unlock(s_worker_lock);

        if (local.fn && !__atomic_load_n(&s_worker_stop, __ATOMIC_ACQUIRE)) {
            local.fn(local.gx, local.gy, local.gz, &local.bindings);
        }

        wiiu_mutex_lock(s_worker_lock);
        s_job.done = true;
        wiiu_cond_broadcast(s_done_cv);
        wiiu_mutex_unlock(s_worker_lock);
    }
    __atomic_store_n(&s_worker_exited, 1u, __ATOMIC_RELEASE);
}

void gx2_compute_init(void) {
    s_route_count      = 0;
    s_unknown_cs_count = 0;
    __atomic_store_n(&s_worker_stop,   false, __ATOMIC_RELEASE);
    __atomic_store_n(&s_worker_exited, 0u,    __ATOMIC_RELEASE);
    s_cs_ubo_pos       = 0u;
    memset(&s_job, 0, sizeof s_job);
    // Lazily spawn Gx2ComputeAux inside gx2_compute_register_cpu() and allocate s_cs_ubo_buf
    // on first fullscreen PS pass (saves 64 KiB stack + 4 KiB UBO ring + 1 OSThread when unused).
}

void gx2_compute_signal_stop(void) {
    __atomic_store_n(&s_worker_stop, true, __ATOMIC_RELEASE);
    if (s_worker_lock) {
        if (wiiu_mutex_trylock(s_worker_lock)) {
            if (s_worker_cv) wiiu_cond_broadcast(s_worker_cv);
            if (s_done_cv)   wiiu_cond_broadcast(s_done_cv);
            wiiu_mutex_unlock(s_worker_lock);
        } else {
            if (s_worker_cv) wiiu_cond_broadcast(s_worker_cv);
            if (s_done_cv)   wiiu_cond_broadcast(s_done_cv);
        }
    }
}

bool gx2_compute_is_exited(void) {
    if (!s_worker_thread) return true;
    return __atomic_load_n(&s_worker_exited, __ATOMIC_ACQUIRE) != 0u;
}

void gx2_compute_shutdown_bounded(uint64_t timeout_ns) {
    gx2_compute_signal_stop();
    bool joined = true;
    if (s_worker_thread) {
        uint64_t t0 = wiiu_time_ns();
        while (__atomic_load_n(&s_worker_exited, __ATOMIC_ACQUIRE) == 0u) {
            uint64_t now = wiiu_time_ns();
            if (timeout_ns == 0ull || (now > t0 && (now - t0) >= timeout_ns)) {
                break;
            }
            wiiu_sleep_ns(2000000ull);
        }
        if (__atomic_load_n(&s_worker_exited, __ATOMIC_ACQUIRE) != 0u) {
            wiiu_thread_join(s_worker_thread);
            s_worker_thread = NULL;
        } else {
            joined = false;
        }
    }
    if (joined) {
        if (s_worker_cv)   { wiiu_cond_destroy(s_worker_cv);   s_worker_cv   = NULL; }
        if (s_done_cv)     { wiiu_cond_destroy(s_done_cv);     s_done_cv     = NULL; }
        if (s_worker_lock) { wiiu_mutex_destroy(s_worker_lock); s_worker_lock = NULL; }
        if (s_cs_ubo_buf)  { wiiu_mem2_free(s_cs_ubo_buf);      s_cs_ubo_buf  = NULL; }
    }
    s_cs_ubo_pos = 0u;
}

void gx2_compute_shutdown(void) {
#ifdef __WIIU__
    gx2_compute_shutdown_bounded(150000000ull);
#else
    if (s_worker_thread && s_worker_lock && s_worker_cv) {
        wiiu_mutex_lock(s_worker_lock);
        __atomic_store_n(&s_worker_stop, true, __ATOMIC_RELEASE);
        wiiu_cond_broadcast(s_worker_cv);
        wiiu_cond_broadcast(s_done_cv);
        wiiu_mutex_unlock(s_worker_lock);
        wiiu_thread_join(s_worker_thread);
        s_worker_thread = NULL;
    }
    if (s_worker_cv)   { wiiu_cond_destroy(s_worker_cv);   s_worker_cv   = NULL; }
    if (s_done_cv)     { wiiu_cond_destroy(s_done_cv);     s_done_cv     = NULL; }
    if (s_worker_lock) { wiiu_mutex_destroy(s_worker_lock); s_worker_lock = NULL; }
    if (s_cs_ubo_buf)  { wiiu_mem2_free(s_cs_ubo_buf);      s_cs_ubo_buf  = NULL; }
    s_cs_ubo_pos = 0u;
#endif
}

void gx2_compute_register_cpu(uint64_t cs_hash, const char *name, Gx2CpuComputeFn fn) {
    if (!cs_hash || !fn || s_route_count >= MAX_COMPUTE_ROUTES) return;
    if (!s_worker_thread) {
        if (!s_worker_lock) s_worker_lock = wiiu_mutex_create();
        if (!s_worker_cv)   s_worker_cv   = wiiu_cond_create();
        if (!s_done_cv)     s_done_cv     = wiiu_cond_create();
        if (s_worker_lock && s_worker_cv && s_done_cv) {
            __atomic_store_n(&s_worker_stop,   false, __ATOMIC_RELEASE);
            __atomic_store_n(&s_worker_exited, 0u,    __ATOMIC_RELEASE);
            s_worker_thread = wiiu_thread_create("Gx2ComputeAux", compute_worker_main, NULL,
                                                 64u * 1024u, 18, WIIU_CORE_IO);
        }
    }
    ComputeRoute *r = &s_routes[s_route_count++];
    r->cs_hash = cs_hash;
    r->name    = name;
    r->kind    = ROUTE_CPU;
    r->cpu_fn  = fn;
    r->ps_hash = 0;
}

void gx2_compute_register_ps_pass(uint64_t cs_hash, const char *name, uint64_t ps_hash) {
    if (!cs_hash || !ps_hash || s_route_count >= MAX_COMPUTE_ROUTES) return;
    ComputeRoute *r = &s_routes[s_route_count++];
    r->cs_hash = cs_hash;
    r->name    = name;
    r->kind    = ROUTE_PS_PASS;
    r->cpu_fn  = NULL;
    r->ps_hash = ps_hash;
}

static void run_fullscreen_ps_pass(uint64_t ps_hash, const Gx2ComputeBindings *b) {
    Gx2ShaderProg *sp = gx2_shader_lookup_hashes(WSHP_HASH_CAS_VS, ps_hash);
    if (!sp || !sp->vs || !sp->ps || !g_gx2.cas_vbo) return;

    // Bind output image 0 as color render target
    if (!b || !b->tex_pool || !b->images[0]) return;
    uint32_t out_id = (uint32_t)(b->images[0] & 0xFFFFFull);
    if ((int)out_id >= b->tex_pool->count) return;
    NvnTexEntry *out_ent = &((NvnTexEntry *)b->tex_pool->entries)[out_id];
    if (!out_ent->tex) return;

    GX2ColorBuffer *cb = gx2_tex_ensure_color_target(out_ent->tex,
                                                     out_ent->has_view ? &out_ent->view : NULL);
    if (!cb) return;

    if (g_gx2.ctx_dirty) {
        gx2_restore_context_state();
    } else {
        // Ensure Tier-0 SQ GPR partition (0x30/0xC8) before running compute-replacement PS
        // in case the preceding graphics draw left Latte in Tier-1 high-VS mode.
        gx2_set_default_shader_mode();
    }
    GX2SetColorBuffer(cb, GX2_RENDER_TARGET_0);
    GX2SetViewport(0.0f, 0.0f, (float)cb->surface.width, (float)cb->surface.height, 0.0f, 1.0f);
    GX2SetScissor(0, 0, cb->surface.width, cb->surface.height);
    GX2SetDepthOnlyControl(GX2_DISABLE, GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS);
    GX2SetCullOnlyControl(GX2_FRONT_FACE_CCW, GX2_DISABLE, GX2_DISABLE);
    GX2SetAlphaTest(GX2_DISABLE, GX2_COMPARE_FUNC_ALWAYS, 0.0f);
    GX2SetColorControl(GX2_LOGIC_OP_COPY, 0, GX2_DISABLE, GX2_ENABLE);
    GX2SetTargetChannelMasks(GX2_CHANNEL_MASK_RGBA, GX2_CHANNEL_MASK_RGBA,
                             GX2_CHANNEL_MASK_RGBA, GX2_CHANNEL_MASK_RGBA,
                             GX2_CHANNEL_MASK_RGBA, GX2_CHANNEL_MASK_RGBA,
                             GX2_CHANNEL_MASK_RGBA, GX2_CHANNEL_MASK_RGBA);
    GX2SetFetchShader(gx2_fetch_shader_get_fs_tri());
    GX2SetVertexShader(sp->vs);
    GX2SetPixelShader(sp->ps);
    GX2SetAttribBuffer(0, 12u * sizeof(float), 4u * sizeof(float), g_gx2.cas_vbo);

    if (!s_cs_ubo_buf) {
        s_cs_ubo_buf = (uint8_t *)wiiu_mem2_alloc(CS_UBO_STAGE_SIZE, GX2_UNIFORM_BLOCK_ALIGNMENT);
        s_cs_ubo_pos = 0u;
    }

    for (uint32_t i = 0; i < 8u; i++) {
        if (b->ubos[i].address && b->ubos[i].size && s_cs_ubo_buf) {
            uint32_t sz = (uint32_t)((b->ubos[i].size + 255ull) & ~255ull);
            if (sz > CS_UBO_STAGE_SIZE) sz = CS_UBO_STAGE_SIZE;
            if (s_cs_ubo_pos + sz > CS_UBO_STAGE_SIZE) {
                s_cs_ubo_pos = 0u;
            }
            uint8_t *dst = s_cs_ubo_buf + s_cs_ubo_pos;
            s_cs_ubo_pos += sz;
            if (s_cs_ubo_pos >= CS_UBO_STAGE_SIZE) s_cs_ubo_pos = 0u;
            const uint8_t *src = (const uint8_t *)g_cptr(b->ubos[i].address);
            uint32_t copy_sz = (b->ubos[i].size < sz) ? (uint32_t)b->ubos[i].size : sz;
            memcpy(dst, src, copy_sz);
            if (copy_sz < sz) memset(dst + copy_sz, 0, sz - copy_sz);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK, dst, sz);
            GX2SetPixelUniformBlock(i, sz, dst);
        }
    }
    for (uint32_t i = 0; i < 8u; i++) {
        if (!b->textures[i]) continue;
        GX2Texture *gtex = gx2_default_texture();
        uint32_t tid = (uint32_t)(b->textures[i] & 0xFFFFFull);
        if ((int)tid < b->tex_pool->count) {
            NvnTexEntry *te = &((NvnTexEntry *)b->tex_pool->entries)[tid];
            if (te->tex) {
                Gx2TexBackend *tb = gx2_tex_get_or_create(te->tex, false);
                if (tb && tb->ready) gtex = &tb->tex;
            }
        }
        if (gtex) GX2SetPixelTexture(gtex, i);
        GX2SetPixelSampler(gx2_default_sampler(true), i);
    }

    GX2DrawEx(GX2_PRIMITIVE_MODE_TRIANGLES, 3, 0, 1);
    GX2Invalidate(GX2_INVALIDATE_MODE_COLOR_BUFFER | GX2_INVALIDATE_MODE_TEXTURE,
                  cb->surface.image, cb->surface.imageSize);
    g_gx2.ctx_dirty = true;
    gx2_replay_invalidate_state_cache();
    gx2_replay_mark_targets_dirty();
}

static void dispatch_cpu_worker(Gx2CpuComputeFn fn, uint32_t gx, uint32_t gy, uint32_t gz,
                                const Gx2ComputeBindings *b) {
    if (s_worker_thread && s_worker_lock && s_worker_cv && s_done_cv) {
        wiiu_mutex_lock(s_worker_lock);
        s_job.fn      = fn;
        s_job.gx      = gx;
        s_job.gy      = gy;
        s_job.gz      = gz;
        s_job.done    = false;
        s_job.pending = true;
        if (b) s_job.bindings = *b;
        else   memset(&s_job.bindings, 0, sizeof s_job.bindings);
        wiiu_cond_signal(s_worker_cv);
        while (!s_job.done && !__atomic_load_n(&s_worker_stop, __ATOMIC_ACQUIRE)) {
            wiiu_cond_timedwait_ns(s_done_cv, s_worker_lock, 50000000ull);
        }
        wiiu_mutex_unlock(s_worker_lock);
    } else {
        fn(gx, gy, gz, b);
    }
}

static void log_unknown_compute_once(uint64_t hash, uint32_t gx, uint32_t gy, uint32_t gz,
                                     const Gx2ComputeBindings *b) {
    for (uint32_t i = 0; i < s_unknown_cs_count; i++) {
        if (s_unknown_cs[i] == hash) return;
    }
    if (s_unknown_cs_count < MAX_UNKNOWN_CS) {
        s_unknown_cs[s_unknown_cs_count++] = hash;
    }
    int nubos = 0, nssbos = 0, nimgs = 0;
    if (b) {
        for (int i = 0; i < 16; i++) {
            if (b->ubos[i].address)  nubos++;
            if (b->ssbos[i].address) nssbos++;
        }
        for (int i = 0; i < 8; i++) if (b->images[i]) nimgs++;
    }
    LOG("[gx2/compute] unrecognized compute hash %016llx grid=%ux%ux%u (ubos=%d ssbos=%d imgs=%d) - skipped\n",
        (unsigned long long)hash, gx, gy, gz, nubos, nssbos, nimgs);
}

void gx2_compute_dispatch(NvnProgram *prog, uint32_t gx, uint32_t gy, uint32_t gz,
                          const Gx2ComputeBindings *bindings) {
    if (!prog || !(prog->stage_mask & (1u << 5))) return;
    uint64_t hash = prog->stages[5].hash;
    if (!hash) return;

    // 1. Check explicit registered CPU or PS-pass routes
    for (uint32_t i = 0; i < s_route_count; i++) {
        if (s_routes[i].cs_hash == hash) {
            if (s_routes[i].kind == ROUTE_PS_PASS) {
                run_fullscreen_ps_pass(s_routes[i].ps_hash, bindings);
            } else if (s_routes[i].kind == ROUTE_CPU && s_routes[i].cpu_fn) {
                dispatch_cpu_worker(s_routes[i].cpu_fn, gx, gy, gz, bindings);
            }
            return;
        }
    }

    // 2. Check if wiiu_shaders.pak directly provides a fullscreen PS replacement (vs_hash=CAS_VS, fs_hash=cs_hash)
    if (gx2_shader_lookup_hashes(WSHP_HASH_CAS_VS, hash) != NULL) {
        run_fullscreen_ps_pass(hash, bindings);
        return;
    }

    // 3. Log unrecognized compute hash once cleanly
    log_unknown_compute_once(hash, gx, gy, gz, bindings);
}
