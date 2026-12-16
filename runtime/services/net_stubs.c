// Offline Horizon OS service stubs (nifm, friend, bcat, prepo, pctl, nfp)
// plus the explicit HLE service registry & services_register_all() master hub for acnh-wiiu.
// 100% Big-Endian safe guest/IPC serialization.
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"

// ============================================================================
// 1. Explicit Service Registry (replaces custom linker sections on PowerPC/WUT)
// ============================================================================
#define MAX_REGISTERED_SERVICES 64

typedef struct {
    const char        *name;
    HleServiceHandler  handler;
} RegisteredService;

typedef struct {
    const char        *name;
    IpcServiceHandler  handler;
} FlatServiceEntry;

static RegisteredService g_services[MAX_REGISTERED_SERVICES];
static int               g_nservices;

static FlatServiceEntry  g_flat_services[MAX_REGISTERED_SERVICES];
static int               g_nflat_services;

static void fallback_stub_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    LOG("[ipc] STUB %s cmd %u -> ok\n", s ? s->name : "?", req->cmd);
    resp->result = RES_OK;
    ipc_resp_size(resp, 0x40);
}

void hle_register_ipc_service(const char *name, HleServiceHandler fn) {
    if (!name || !fn) return;
    for (int i = 0; i < g_nservices; i++) {
        if (strcmp(g_services[i].name, name) == 0) {
            g_services[i].handler = fn;
            return;
        }
    }
    if (g_nservices < MAX_REGISTERED_SERVICES) {
        g_services[g_nservices].name = name;
        g_services[g_nservices].handler = fn;
        g_nservices++;
    }
}

void hle_register_flat_service(const char *name, IpcServiceHandler fn) {
    if (!name || !fn) return;
    for (int i = 0; i < g_nflat_services; i++) {
        if (strcmp(g_flat_services[i].name, name) == 0) {
            g_flat_services[i].handler = fn;
            return;
        }
    }
    if (g_nflat_services < MAX_REGISTERED_SERVICES) {
        g_flat_services[g_nflat_services].name = name;
        g_flat_services[g_nflat_services].handler = fn;
        g_nflat_services++;
    }
}

HleService *hle_service_new(const char *name, HleServiceHandler fn, void *state) {
    HleService *s = (HleService *)calloc(1, sizeof *s);
    if (!s) return NULL;
    s->name = name ? strdup(name) : strdup("unnamed");
    s->handler = fn ? fn : fallback_stub_handler;
    s->state = state;
    s->refs = 0;
    return s;
}

void hle_service_retain(HleService *s) {
    if (!s) return;
    __atomic_add_fetch(&s->refs, 1, __ATOMIC_RELAXED);
}

void hle_service_release(HleService *s) {
    if (!s) return;
    if (__atomic_sub_fetch(&s->refs, 1, __ATOMIC_ACQ_REL) <= 0) {
        if (s->on_close) s->on_close(s);
        free((void *)s->name);
        free(s);
    }
}

void hle_ipc_return_object(HleIpcResp *resp, HleService *s) {
    if (resp && s && resp->nobjects < 8) {
        resp->objects[resp->nobjects++] = s;
    }
}

HleService *hle_service_lookup(const char *name) {
    if (name) {
        for (int i = 0; i < g_nservices; i++) {
            if (strcmp(g_services[i].name, name) == 0) {
                return hle_service_new(name, g_services[i].handler, NULL);
            }
        }
    }
    LOG("[ipc] no HLE service '%s', returning ok stub\n", name ? name : "?");
    return hle_service_new(name ? name : "unknown", fallback_stub_handler, NULL);
}

// ============================================================================
// 2. nifm:u / nifm:a / nifm:s (offline — cleanly takes game's offline paths)
// ============================================================================
#define RESULT_NIFM_NOT_CONNECTED MAKE_RESULT(110, 300)

typedef struct { bool submitted; } NifmReqState;

static uint32_t g_nifm_req_ev[2];

static void nifm_request_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    NifmReqState *st = (NifmReqState *)s->state;
    switch (req->cmd) {
    case 0: ipc_out_u32(resp, 0, 1u); break; // Not submitted / invalid
    case 1: resp->result = (st && st->submitted) ? RESULT_NIFM_NOT_CONNECTED : RES_OK; break;
    case 2:
        if (!g_nifm_req_ev[0]) g_nifm_req_ev[0] = hle_event_create(true);
        if (!g_nifm_req_ev[1]) g_nifm_req_ev[1] = hle_event_create(true);
        resp->copy_handles[resp->ncopy++] = g_nifm_req_ev[0];
        resp->copy_handles[resp->ncopy++] = g_nifm_req_ev[1];
        break;
    case 4: if (st) st->submitted = true; break;
    default: break;
    }
}

static void nifm_req_close(HleService *s) {
    free(s->state);
    s->state = NULL;
}

static void nifm_general_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 1: { // GetClientId
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 4) g_st32(b->addr, 1u);
        break;
    }
    case 4: { // CreateRequest
        HleService *r = hle_service_new("nifm:IRequest", nifm_request_handler, calloc(1, sizeof(NifmReqState)));
        r->on_close = nifm_req_close;
        hle_ipc_return_object(resp, r);
        break;
    }
    case 5: case 12: case 15: case 18:
        resp->result = RESULT_NIFM_NOT_CONNECTED;
        break;
    case 21: case 22: case 23: case 24:
        ipc_out_u8(resp, 0, 0u);
        break;
    default:
        ipc_resp_size(resp, 0x10);
        break;
    }
}

static void nifm_root_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 4 || req->cmd == 5) {
        hle_ipc_return_object(resp, hle_service_new("nifm:IGeneralService", nifm_general_handler, NULL));
    }
}

// ============================================================================
// 3. friend:u / friend:a / friend:v (offline: empty friend lists)
// ============================================================================
static uint32_t g_friend_notif_ev;
static uint32_t g_friend_svc_ev;

static void friend_notif_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0:
        if (!g_friend_notif_ev) g_friend_notif_ev = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_friend_notif_ev;
        break;
    case 2: resp->result = MAKE_RESULT(121, 304); break; // No notification
    default: break;
    }
}

static void friend_svc_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0:
        if (!g_friend_svc_ev) g_friend_svc_ev = hle_event_create(true);
        resp->copy_handles[resp->ncopy++] = g_friend_svc_ev;
        break;
    case 10100: case 10101: case 10400: case 10500:
    case 20100: case 20101: case 20102: case 20103: case 20110:
        ipc_out_u32(resp, 0, 0u);
        ipc_resp_size(resp, 8);
        break;
    default:
        ipc_resp_size(resp, 0x10);
        break;
    }
}

static void friend_root_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0) hle_ipc_return_object(resp, hle_service_new("friend:IFriendService", friend_svc_handler, NULL));
    else if (req->cmd == 1) hle_ipc_return_object(resp, hle_service_new("friend:INotificationService", friend_notif_handler, NULL));
}

// ============================================================================
// 4. bcat:u / bcat:a / bcat:m / bcat:s (delivery cache: offline empty)
// ============================================================================
#define RESULT_BCAT_NOT_FOUND MAKE_RESULT(122, 2)

static uint32_t g_bcat_prog_ev;

static void bcat_progress_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0:
        if (!g_bcat_prog_ev) g_bcat_prog_ev = hle_event_create(true);
        resp->copy_handles[resp->ncopy++] = g_bcat_prog_ev;
        break;
    case 1: {
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 0x10) {
            g_zero(b->addr, (size_t)b->size);
            g_st32(b->addr + 0, 9u);
            g_st32(b->addr + 4, RESULT_NIFM_NOT_CONNECTED);
        }
        break;
    }
    default: break;
    }
}

static void bcat_child_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0) resp->result = RESULT_BCAT_NOT_FOUND;
    else ipc_out_u64(resp, 0, 0ull);
}

static void bcat_storage_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: hle_ipc_return_object(resp, hle_service_new("bcat:IDeliveryCacheFileService", bcat_child_handler, NULL)); break;
    case 1: hle_ipc_return_object(resp, hle_service_new("bcat:IDeliveryCacheDirectoryService", bcat_child_handler, NULL)); break;
    case 10: ipc_out_u32(resp, 0, 0u); break;
    default: break;
    }
}

static void bcat_service_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 10100 || req->cmd == 10101) {
        hle_ipc_return_object(resp, hle_service_new("bcat:IDeliveryCacheProgressService", bcat_progress_handler, NULL));
    }
}

static void bcat_root_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0) hle_ipc_return_object(resp, hle_service_new("bcat:IBcatService", bcat_service_handler, NULL));
    else if (req->cmd == 1 || req->cmd == 2) hle_ipc_return_object(resp, hle_service_new("bcat:IDeliveryCacheStorageService", bcat_storage_handler, NULL));
}

// ============================================================================
// 5. prepo, pctl, nfp:user (offline telemetry / parental / amiibo)
// ============================================================================
static void prepo_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s; (void)req;
    ipc_resp_size(resp, 0x10);
}

static void pctl_service_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 1018: case 1031: case 1035: ipc_out_u8(resp, 0, 0u); break;
    case 1032: ipc_out_u32(resp, 0, 0u); break;
    default: ipc_resp_size(resp, 0x10); break;
    }
}

static void pctl_root_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    if (req->cmd == 0 || req->cmd == 1) {
        hle_ipc_return_object(resp, hle_service_new("IParentalControlService", pctl_service_handler, NULL));
    }
}

void svc_net_stubs_register(void) {
    hle_register_ipc_service("nifm:u",   nifm_root_handler);
    hle_register_ipc_service("nifm:a",   nifm_root_handler);
    hle_register_ipc_service("nifm:s",   nifm_root_handler);
    hle_register_ipc_service("friend:u", friend_root_handler);
    hle_register_ipc_service("friend:a", friend_root_handler);
    hle_register_ipc_service("friend:v", friend_root_handler);
    hle_register_ipc_service("bcat:u",   bcat_root_handler);
    hle_register_ipc_service("bcat:a",   bcat_root_handler);
    hle_register_ipc_service("bcat:m",   bcat_root_handler);
    hle_register_ipc_service("bcat:s",   bcat_root_handler);
    hle_register_ipc_service("prepo:u",  prepo_handler);
    hle_register_ipc_service("prepo:a",  prepo_handler);
    hle_register_ipc_service("prepo:a2", prepo_handler);
    hle_register_ipc_service("prepo:s",  prepo_handler);
    hle_register_ipc_service("pctl",     pctl_root_handler);
    hle_register_ipc_service("pctl:s",   pctl_root_handler);
    hle_register_ipc_service("pctl:a",   pctl_root_handler);
    hle_register_ipc_service("pctl:r",   pctl_root_handler);
}

void services_register_all(void) {
    svc_fs_register();
    svc_audio_register();
    svc_time_acc_am_register();
    svc_nfc_register();
    svc_net_stubs_register();
    LOG("[services] registered %d Horizon OS services\n", g_nservices);
}
