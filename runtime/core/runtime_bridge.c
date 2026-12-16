// Master integration bridge wiring:
//  1. ipc.c (Service / IpcReq / IpcResp) <-> Agent 3 services (HleService / HleIpcReq / HleIpcResp)
//  2. Agent 3 kernel bridge hooks (hle_event_create/signal/clear, hle_shmem_create) <-> kernel.c
//  3. Agent 3 NVN bridge hooks (hle_nvn_sync_signal, hle_nvn_upload_nv12) <-> nvn/objects.c + gx2_textures.c
//  4. main_wiiu.c subsystem lifecycle hooks (nvn_wiiu_init, nvn_wiiu_frame_pump, nvn_wiiu_shutdown)
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "ipc.h"
#include "kernel.h"
#include "rt.h"
#include "wiiu_platform.h"

#include "nvn.h"
#ifdef __WIIU__
#include "gx2/gx2_backend.h"
#endif

// ============================================================================
// 1. IPC <-> HleService Bridge (fsp-srv, audren:u, audout:u, time:*, acc:u0,
//    appletOE, apm, lm, hid, hid:sys, set, set:sys, caps:su, aoc:u, nifm:*,
//    friend:*, bcat:*, prepo:*, pctl*, nfp:user, and all nested sub-objects!)
// ============================================================================

static void hle_bridge_handler(Service *s, IpcReq *req, IpcResp *resp);

static void hle_bridge_on_close(Service *s) {
    if (s && s->state) {
        HleService *hs = (HleService *)s->state;
        s->state = NULL;
        hle_service_release(hs);
    }
}

static Service *wrap_hle_service(HleService *hs) {
    if (!hs) return NULL;
    hs->refs++;
    Service *s = service_new(hs->name ? hs->name : "hle", hle_bridge_handler, hs);
    s->on_close = hle_bridge_on_close;
    return s;
}

static void hle_bridge_handler(Service *s, IpcReq *req, IpcResp *resp) {
    HleService *hs = s ? (HleService *)s->state : NULL;
    if (!hs || !hs->handler) {
        resp->result = RES_OK;
        memset(resp->data, 0, 0x40);
        resp_size(resp, 0x40);
        return;
    }

    HleIpcReq hreq;
    HleIpcResp hresp;

    // Zero only scalar headers + compact 64B data prefix (avoids 1.3 KiB memset on 200 Hz IPC!)
    hresp.result    = 0u;
    hresp.data_size = 0u;
    hresp.ncopy     = 0;
    hresp.nmove     = 0;
    hresp.nobjects  = 0;
    memset(hresp.data, 0, 0x40);

    hreq.type      = req->type;
    hreq.cmd       = req->cmd;
    hreq.data      = req->data;
    hreq.data_size = req->data_size;
    hreq.pid       = req->pid;

    hreq.ncopy = req->ncopy < 8 ? req->ncopy : 8;
    for (int i = 0; i < hreq.ncopy; i++) hreq.copy_handles[i] = req->copy_handles[i];

    hreq.nmove = req->nmove < 8 ? req->nmove : 8;
    for (int i = 0; i < hreq.nmove; i++) hreq.move_handles[i] = req->move_handles[i];

    hreq.nx = req->nx < 8 ? req->nx : 8;
    for (int i = 0; i < hreq.nx; i++) { hreq.x[i].addr = req->x[i].addr; hreq.x[i].size = req->x[i].size; }

    hreq.na = req->na < 8 ? req->na : 8;
    for (int i = 0; i < hreq.na; i++) { hreq.a[i].addr = req->a[i].addr; hreq.a[i].size = req->a[i].size; }

    hreq.nb = req->nb < 8 ? req->nb : 8;
    for (int i = 0; i < hreq.nb; i++) { hreq.b[i].addr = req->b[i].addr; hreq.b[i].size = req->b[i].size; }

    hreq.nc = req->nc < 8 ? req->nc : 8;
    for (int i = 0; i < hreq.nc; i++) { hreq.c[i].addr = req->c[i].addr; hreq.c[i].size = req->c[i].size; }

    hreq.domain_obj = req->domain_obj;
    hreq.ndomain_in = req->ndomain_in < 8 ? req->ndomain_in : 8;
    for (int i = 0; i < hreq.ndomain_in; i++) hreq.domain_in_objs[i] = req->domain_in_objs[i];

    hreq.nin_objects = req->nin_objects < 8 ? req->nin_objects : 8;
    for (int i = 0; i < hreq.nin_objects; i++) {
        Service *in_s = req->in_objects[i];
        hreq.in_objects[i] = (in_s && in_s->handler == hle_bridge_handler)
                             ? (HleService *)in_s->state
                             : NULL;
    }

    hs->handler(hs, &hreq, &hresp);

    resp->result = hresp.result;
    uint32_t dsz = hresp.data_size <= sizeof(resp->data) ? hresp.data_size : (uint32_t)sizeof(resp->data);
    if (dsz > 0) {
        memcpy(resp->data, hresp.data, dsz);
        resp_size(resp, dsz);
    }

    int ncopy = hresp.ncopy < 8 ? hresp.ncopy : 8;
    for (int i = 0; i < ncopy && resp->ncopy < 8; i++) {
        resp->copy_handles[resp->ncopy++] = hresp.copy_handles[i];
    }
    int nmove = hresp.nmove < 8 ? hresp.nmove : 8;
    for (int i = 0; i < nmove && resp->nmove < 8; i++) {
        resp->move_handles[resp->nmove++] = hresp.move_handles[i];
    }

    int nobjs = hresp.nobjects < 8 ? hresp.nobjects : 8;
    for (int i = 0; i < nobjs; i++) {
        if (hresp.objects[i]) {
            ipc_return_object(resp, wrap_hle_service(hresp.objects[i]));
        }
    }
}

// Called by ipc.c:service_lookup() when a service is not in ipc.c's built-in table (e.g. anything other than "sm:")
Service *ipc_bridge_lookup_hle_service(const char *name) {
    HleService *hs = hle_service_lookup(name);
    if (!hs) return NULL;
    return wrap_hle_service(hs);
}

// ============================================================================
// 2. Kernel Event & SharedMemory Bridge Hooks (hle_registry.h <-> kernel.c)
// ============================================================================

uint32_t hle_event_create(bool initially_signaled) {
    KObject *ev = (KObject *)wiiu_mem2_alloc(sizeof(KObject), 8);
    if (!ev) FATAL("hle_event_create: OOM");
    memset(ev, 0, sizeof(*ev));
    ev->type     = KOBJ_EVENT;
    ev->signaled = initially_signaled;
    return kernel_new_handle(ev);
}

void hle_event_signal(uint32_t handle) {
    KObject *o = handle_get(handle);
    if (o && o->type == KOBJ_EVENT) {
        kernel_signal_locked(o);
    }
}

void hle_event_clear(uint32_t handle) {
    if (!g_klock) return;
    wiiu_mutex_lock(g_klock);
    KObject *o = handle_get(handle);
    if (o && o->type == KOBJ_EVENT) {
        o->signaled = false;
    }
    wiiu_mutex_unlock(g_klock);
}

static void shmem_copy_backing_on_map(KSharedMem *s) {
    if (!s || !s->guest_addr || !s->size || !s->owner) return;
    uint64_t backing_ga = (uint64_t)(uintptr_t)s->owner;
    if (backing_ga != s->guest_addr) {
        memcpy(g_ptr(s->guest_addr), g_cptr(backing_ga), (size_t)s->size);
    }
}

uint32_t hle_shmem_create(uint64_t size, uint64_t *out_guest_addr) {
    uint64_t aligned_sz = (size + 0xFFFull) & ~0xFFFull;
    if (aligned_sz == 0) aligned_sz = 0x1000ull;

    uint64_t backing_ga = hle_alloc_guest(aligned_sz);
    if (out_guest_addr) *out_guest_addr = backing_ga;

    uint32_t handle = 0;
    KSharedMem *s = kernel_create_shared_memory(aligned_sz, shmem_copy_backing_on_map, &handle);
    if (s) {
        s->owner = (void *)(uintptr_t)backing_ga;
    }
    return handle;
}

// ============================================================================
// 3. NVN / GX2 Bridge Hooks (movie_wiiu.c <-> nvn/objects.c + gx2_textures.c)
// ============================================================================

void hle_nvn_sync_signal(uint64_t guest_sync) {
    nvn_sync_signal(guest_sync);
}

static inline uint8_t clamp_u8(int32_t v) {
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

#ifdef __WIIU__
typedef struct Nv12UploadArgs {
    NvnTexture    *tex;
    const uint8_t *src;
    size_t         avail_bytes;
    uint32_t       pitch;
    uint32_t       w;
    uint32_t       h;
    uint64_t       out_ts;
} Nv12UploadArgs;

static void nv12_upload_on_owner(void *arg) {
    Nv12UploadArgs *a = (Nv12UploadArgs *)arg;
    a->out_ts = gx2_tex_upload_linear_zerocopy(a->tex, a->src, a->avail_bytes, a->pitch, a->w, a->h);
}

static uint8_t *s_nv12_rgba_buf        = NULL;
static size_t   s_nv12_rgba_cap        = 0u;
static bool     s_nv12_rgba_in_mem1    = false;
static uint32_t s_nv12_rgba_mem1_epoch = 0u;
#endif

void hle_nvn_release_nv12_scratch(void) {
#ifdef __WIIU__
    if (s_nv12_rgba_buf) {
        if (s_nv12_rgba_in_mem1) {
            if (s_nv12_rgba_mem1_epoch == wiiu_mem1_epoch()) {
                wiiu_mem1_free(s_nv12_rgba_buf);
            }
        } else {
            wiiu_mem2_free(s_nv12_rgba_buf);
        }
        s_nv12_rgba_buf        = NULL;
        s_nv12_rgba_cap        = 0u;
        s_nv12_rgba_in_mem1    = false;
        s_nv12_rgba_mem1_epoch = 0u;
    }
#endif
}

uint64_t hle_nvn_upload_nv12_ts(uint64_t guest_tex, const uint8_t *nv12, size_t avail_bytes,
                                uint32_t w, uint32_t h, uint32_t stride, uint32_t uv_off) {
    if (!guest_tex || !nv12 || w == 0 || h == 0) return 0ull;
    NvnTexture *t = NVN_HOST(NvnTexture, guest_tex);
    if (!t) return 0ull;
    if (stride < w) stride = w;

#ifdef __WIIU__
    // Single-plane R8 (luma Y) or RG8 (chroma UV) NVN texture targets:
    // Zero-copy GX2CopySurface directly from the 256B/4KiB-aligned NV12 frame buffer!
    if (t->format == 0x01u) {
        Nv12UploadArgs a = { t, nv12, avail_bytes, stride, w, h, 0ull };
        gx2_exec_on_owner(nv12_upload_on_owner, &a);
        return a.out_ts;
    }
    if (t->format == 0x0Du) {
        // NV12 interleaved UV chroma plane is half-width x half-height in RG8 texels (stride bytes/row)
        uint32_t cw = (w + 1u) >> 1;
        uint32_t ch = (h + 1u) >> 1;
        size_t uv_avail = (avail_bytes > (size_t)uv_off) ? (avail_bytes - (size_t)uv_off) : 0u;
        Nv12UploadArgs a = { t, nv12 + uv_off, uv_avail, stride, cw, ch, 0ull };
        gx2_exec_on_owner(nv12_upload_on_owner, &a);
        return a.out_ts;
    }

    // Full RGBA8 software YUV420 (NV12) -> RGBA8 upload (BT.709 fast integer path).
    // Reuse a persistent 256B-aligned scratch buffer instead of per-frame malloc/free (3.69 MiB @ 720p).
    if (!wiiu_platform_in_foreground()) return 0ull;
    if (s_nv12_rgba_buf && s_nv12_rgba_in_mem1 &&
        s_nv12_rgba_mem1_epoch != wiiu_mem1_epoch()) {
        // MEM1 heap was torn down across a HOME Menu release/acquire cycle.
        s_nv12_rgba_buf        = NULL;
        s_nv12_rgba_cap        = 0u;
        s_nv12_rgba_in_mem1    = false;
        s_nv12_rgba_mem1_epoch = 0u;
    }
    size_t rgba_sz = (size_t)w * (size_t)h * 4u;
    if (s_nv12_rgba_cap < rgba_sz) {
        hle_nvn_release_nv12_scratch();
        s_nv12_rgba_buf = (uint8_t *)wiiu_mem2_alloc(rgba_sz, 256u);
        if (s_nv12_rgba_buf) {
            s_nv12_rgba_in_mem1    = false;
            s_nv12_rgba_mem1_epoch = 0u;
        } else {
            s_nv12_rgba_buf = (uint8_t *)wiiu_mem1_alloc(rgba_sz, 256u);
            if (s_nv12_rgba_buf) {
                s_nv12_rgba_in_mem1    = true;
                s_nv12_rgba_mem1_epoch = wiiu_mem1_epoch();
            } else {
                // Coalescing RT heap fallback (wiiu_mem2_free routes rt_owns automatically)
                s_nv12_rgba_buf        = (uint8_t *)wiiu_mem2_rt_alloc(rgba_sz, 256u);
                s_nv12_rgba_in_mem1    = false;
                s_nv12_rgba_mem1_epoch = 0u;
            }
        }
        if (!s_nv12_rgba_buf) return 0ull;
        s_nv12_rgba_cap = rgba_sz;
    }
    uint8_t *rgba = s_nv12_rgba_buf;

    const uint8_t *y_plane  = nv12;
    const uint8_t *uv_plane = nv12 + uv_off;

    for (uint32_t y = 0; y < h; y++) {
        const uint8_t *yrow  = y_plane  + (size_t)y * stride;
        const uint8_t *uvrow = uv_plane + (size_t)(y >> 1) * stride;
        uint8_t *dst         = rgba + (size_t)y * w * 4u;
        for (uint32_t x = 0; x < w; x++) {
            int32_t Y = (int32_t)yrow[x] - 16;
            int32_t U = (int32_t)uvrow[(x & ~1u) + 0] - 128;
            int32_t V = (int32_t)uvrow[(x & ~1u) + 1] - 128;
            if (Y < 0) Y = 0;
            int32_t c298 = 298 * Y + 128;
            dst[0] = clamp_u8((c298 + 459 * V) >> 8);
            dst[1] = clamp_u8((c298 - 55 * U - 136 * V) >> 8);
            dst[2] = clamp_u8((c298 + 541 * U) >> 8);
            dst[3] = 255u;
            dst += 4;
        }
    }
    DCFlushRange(rgba, (uint32_t)rgba_sz);
    __atomic_thread_fence(__ATOMIC_RELEASE);

    Nv12UploadArgs a = { t, rgba, rgba_sz, w * 4u, w, h, 0ull };
    gx2_exec_on_owner(nv12_upload_on_owner, &a);
    return a.out_ts;
#else
    (void)avail_bytes;
    (void)uv_off;
    return 0ull;
#endif
}

bool hle_nvn_upload_nv12(uint64_t guest_tex, const uint8_t *nv12,
                         uint32_t w, uint32_t h, uint32_t stride, uint32_t uv_off) {
    if (!guest_tex || !nv12 || w == 0 || h == 0) return false;
    NvnTexture *t = NVN_HOST(NvnTexture, guest_tex);
    if (!t) return false;
    uint32_t eff_stride = (stride < w) ? w : stride;
    size_t avail = (size_t)uv_off + (size_t)((h + 1u) >> 1) * (size_t)eff_stride;
    (void)hle_nvn_upload_nv12_ts(guest_tex, nv12, avail, w, h, eff_stride, uv_off);
    return true;
}

// ============================================================================
// 4. main_wiiu.c Subsystem Lifecycle Hooks (overrides weak stubs in main_wiiu.c)
// ============================================================================

void nvn_wiiu_init(void) {
    nvn_register_all();
#ifdef __WIIU__
    gx2_device_init();
#endif
}

void nvn_wiiu_frame_pump(void) {
    if (!wiiu_platform_in_foreground()) return;
    wiiu_input_poll();
#ifdef __WIIU__
    gx2_pump_owner_queue(16000000ull);
#endif
}

extern void vi_wiiu_shutdown(void);

void nvn_wiiu_shutdown(void) {
    hle_nvn_release_nv12_scratch();
    fs_wiiu_shutdown();
    audio_wiiu_shutdown();
    vi_wiiu_shutdown();
#ifdef __WIIU__
    gx2_device_shutdown();
#endif
}
