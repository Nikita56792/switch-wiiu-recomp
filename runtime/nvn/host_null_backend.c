// Headless null NVN renderer backend for native macOS/POSIX host boot runner (build/acnh_host).
// Wrapped in #ifndef __WIIU__ so Wii U Makefile's $(wildcard runtime/nvn/*.c) ignores it cleanly.
#ifndef __WIIU__

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "acnh_bot.h"
#include "acnh_render_trace.h"
#include "nvn.h"
#include "nvn_frame_graph.h"
#include "rt.h"
#include "wiiu_platform.h"

static volatile uint64_t g_host_fence_seq = 1;
static volatile uint32_t g_host_frame_num = 0;
static volatile int      g_host_swap_interval = 1;
static uint64_t          g_host_backend_t0_ns = 0;
static int               g_host_turbo_cached = -1;

// GX2 symbols referenced by portable runtime TUs (loader.c, fs_wiiu.c, game_hot_hle_t12/t22)
volatile uint32_t g_gx2_replaying = 0u;
bool              g_gx2_is_real_wiiu = false;

void gx2_tex_notify_font_atlas_updated(void) {
}

void gx2_tex_set_font_atlas_hook_active(void) {
}

void gx2_tex_mark_font_atlas_dirty_noflush(void) {
}

bool gx2_tex_reclaim_mem2_for_alloc(size_t need) {
    (void)need;
    return false;
}

void gx2_guest_mark_dirty(uint64_t guest_addr, uint64_t size) {
    (void)guest_addr;
    (void)size;
}

void gx2_guest_pool_changed(uint64_t guest_addr, uint64_t size) {
    (void)guest_addr;
    (void)size;
}

static bool host_backend_turbo(void) {
    int v = __atomic_load_n(&g_host_turbo_cached, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) {
        const char *env = getenv("ACNH_HOST_TURBO");
        v = (!env || env[0] == '\0' || strcmp(env, "0") != 0) ? 1 : 0;
        __atomic_store_n(&g_host_turbo_cached, v, __ATOMIC_RELAXED);
    }
    return v != 0;
}

void backend_init(void) {
    g_host_backend_t0_ns = wiiu_time_ns();
    g_host_fence_seq = 1;
    g_host_frame_num = 0;
    nvn_frame_graph_init();
    LOG("[nvn/host] null headless backend initialized\n");
}

void backend_shutdown(void) {
    nvn_frame_graph_shutdown();
    LOG("[nvn/host] null headless backend shutdown (frames=%u)\n",
        (unsigned)g_host_frame_num);
}

void backend_execute(uint64_t handle) {
    if (nvn_frame_graph_active() && handle) {
        nvn_frame_graph_exec_batch(&handle, 1);
    }
}

void backend_execute_batch(const uint64_t *handles, int count) {
    if (nvn_frame_graph_active() && handles && count > 0) {
        nvn_frame_graph_exec_batch(handles, count);
    }
}

void backend_present(NvnTexture *tex, const int crop[4]) {
    (void)crop;
    if (nvn_frame_graph_active()) {
        nvn_frame_graph_present(tex);
    }
    extern void vi_notify_vsync(void);
    uint32_t f = __atomic_add_fetch(&g_host_frame_num, 1u, __ATOMIC_RELAXED);
    acnh_render_trace_frame(g_nvn_last_frame_draws);
    uint64_t now = wiiu_time_ns();
    double elapsed_s = g_host_backend_t0_ns ? (double)(now - g_host_backend_t0_ns) * 1e-9 : 0.0;
    if (!acnh_bot_enabled() || f <= 5u || (f % 60u) == 0u) {
        LOG("[ACNH] HOST frame=%u draws=%u (+%.3fs)%s%s\n",
            (unsigned)f, (unsigned)g_nvn_last_frame_draws, elapsed_s,
            acnh_bot_enabled() ? " phase=" : "",
            acnh_bot_enabled() ? acnh_bot_phase_name() : "");
    }
    if (f == 1u) {
        Cpu *c = kernel_current_cpu();
        if (c) acnh_dump_heap_watermarks(c);
    }
    vi_notify_vsync();
    wiiu_log_flush();
    if (!host_backend_turbo()) {
        wiiu_sleep_ns(1000000ull);
    }
}

void backend_texture_destroyed(NvnTexture *tex) {
    if (tex) {
        tex->backend = NULL;
        tex->tracked = false;
    }
}

void backend_sampler_destroyed(void *sampler_backend) {
    free(sampler_backend);
}

void backend_program_destroyed(NvnProgram *prog) {
    free(prog);
}

void backend_desc_reg_tex(NvnDescPool *pool, int id, NvnTexture *tex,
                          const NvnTextureView *view, bool has_view) {
    nvn_desc_apply_reg_tex(pool, id, tex, view, has_view);
}

void backend_desc_reg_smp(NvnDescPool *pool, int id, const NvnSamplerDesc *src) {
    nvn_desc_apply_reg_smp(pool, id, src);
}

void backend_desc_finalize_tex(NvnTexture *tex) {
    nvn_desc_apply_finalize_tex(tex);
}

void backend_desc_finalize_tex_pool(NvnDescPool *pool) {
    nvn_desc_apply_finalize_tex_pool(pool);
}

void backend_desc_finalize_smp_pool(NvnDescPool *pool) {
    nvn_desc_apply_finalize_smp_pool(pool);
}

void backend_forget_nvn_tex(const NvnTexture *tex) {
    if (nvn_frame_graph_active()) {
        nvn_frame_graph_forget_tex(tex);
    }
}

void backend_forget_tex_pool(const NvnDescPool *pool) {
    if (nvn_frame_graph_active()) {
        nvn_frame_graph_forget_tex_pool(pool);
    }
}

void backend_forget_smp_pool(const NvnDescPool *pool) {
    (void)pool;
}

void backend_texture_view_format(NvnTexture *tex, uint32_t format) {
    (void)tex;
    (void)format;
}

void backend_pool_written(uint64_t addr, uint64_t size) {
    (void)addr;
    (void)size;
}

void backend_texture_written(NvnTexture *tex) {
    (void)tex;
}

void backend_sync(void) {
}

void backend_drain_fifo(void) {
}

void backend_flush(void) {
}

uint64_t backend_fence_seq(void) {
    return __atomic_fetch_add(&g_host_fence_seq, 1ull, __ATOMIC_RELAXED);
}

bool backend_seq_is_done(uint64_t seq) {
    (void)seq;
    return true;
}

void backend_wait_seq(uint64_t seq) {
    (void)seq;
}

uint64_t backend_batch_submit_seq(void) {
    return 0ull;
}

uint64_t backend_batch_done_seq(void) {
    return 0ull;
}

void backend_wait_batch_seq(uint64_t seq) {
    (void)seq;
}

void backend_set_swap_interval(int interval) {
    g_host_swap_interval = interval;
}

#else
typedef int acnh_host_null_backend_wiiu_unused_t;
#endif
