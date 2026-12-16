// 100% Big-Endian safe HIPC/CMIF IPC message router, domain object manager,
// and explicit service registry (zero linker-section/constructor ordering issues on PPC32).
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "guest_mem.h"
#include "ipc.h"
#include "rt.h"

extern uint32_t kernel_dup_handle(uint32_t h);

typedef struct DomainEx {
    Domain base;
    int    refs;
} DomainEx;

_Static_assert(offsetof(DomainEx, base) == 0, "DomainEx.base must be at offset 0");

// ============================================================================
// Explicit Service Registry
// ============================================================================
#define MAX_SERVICES 128

typedef struct ServiceEntry {
    const char    *name;
    ServiceHandler handler;
} ServiceEntry;

static ServiceEntry g_services[MAX_SERVICES];
static int          g_nservices = 0;
static WiiuMutex   *g_ipc_mtx   = NULL;

static inline void ensure_ipc_lock(void) {
    if (!g_ipc_mtx) g_ipc_mtx = wiiu_mutex_create();
}

void ipc_register_service(const char *name, ServiceHandler handler) {
    if (!name || !handler) return;
    for (int i = 0; i < g_nservices; i++) {
        if (strcmp(g_services[i].name, name) == 0) {
            g_services[i].handler = handler;
            return;
        }
    }
    if (g_nservices >= MAX_SERVICES) {
        FATAL("ipc_register_service: exceeded MAX_SERVICES (%d)", MAX_SERVICES);
    }
    g_services[g_nservices].name    = name;
    g_services[g_nservices].handler = handler;
    g_nservices++;
}

static void stub_handler(Service *s, IpcReq *req, IpcResp *resp) {
    LOG("[ipc] STUB %s cmd=%u (in %uB, x=%d a=%d b=%d c=%d) -> 0\n",
        s->name, req->cmd, req->data_size, req->nx, req->na, req->nb, req->nc);
    resp->result = 0;
    memset(resp->data, 0, 0x40);
    resp_size(resp, 0x40);
}

Service *service_new(const char *name, ServiceHandler h, void *state) {
    if (!name) name = "";
    size_t nlen = strlen(name) + 1;
    Service *s = (Service *)wiiu_mem2_alloc(sizeof(Service) + nlen, 16);
    if (!s) FATAL("service_new: OOM");
    memset(s, 0, sizeof(*s));
    char *copy = (char *)(s + 1);
    memcpy(copy, name, nlen);
    s->name    = copy;
    s->handler = h;
    s->state   = state;
    return s;
}

// Bridge hook implemented in runtime_bridge.c to delegate to Agent 3's HleService registry
__attribute__((weak)) Service *ipc_bridge_lookup_hle_service(const char *name) {
    (void)name;
    return NULL;
}

Service *service_lookup(const char *name) {
    if (!name) name = "";
    for (int i = 0; i < g_nservices; i++) {
        if (strcmp(g_services[i].name, name) == 0) {
            return service_new(name, g_services[i].handler, NULL);
        }
    }
    Service *bridged = ipc_bridge_lookup_hle_service(name);
    if (bridged) return bridged;
    LOG("[ipc] no HLE service for '%s', using logging stub\n", name);
    return service_new(name, stub_handler, NULL);
}

void ipc_return_object(IpcResp *resp, Service *s) {
    if (resp && s && resp->nobjects < 8) {
        resp->objects[resp->nobjects++] = s;
    }
}

static uint32_t session_new_ex(Service *s, Domain *dom) {
    ensure_ipc_lock();
    KSession *k = (KSession *)wiiu_mem2_alloc(sizeof(KSession), 16);
    if (!k) FATAL("session_new: OOM");
    memset(k, 0, sizeof(*k));
    k->obj.type = KOBJ_SESSION;
    k->svc      = s;
    k->domain   = dom;
    wiiu_mutex_lock(g_ipc_mtx);
    if (s) s->refs++;
    if (dom) ((DomainEx *)dom)->refs++;
    wiiu_mutex_unlock(g_ipc_mtx);
    return kernel_new_handle(&k->obj);
}

static uint32_t session_new(Service *s) {
    return session_new_ex(s, NULL);
}

void service_release(Service *s) {
    if (!s) return;
    ensure_ipc_lock();
    wiiu_mutex_lock(g_ipc_mtx);
    if (s->refs <= 0) {
        wiiu_mutex_unlock(g_ipc_mtx);
        return;
    }
    int r = --s->refs;
    wiiu_mutex_unlock(g_ipc_mtx);
    if (r == 0) {
        if (s->on_close) {
            s->on_close(s);
        }
        wiiu_mem2_free(s);
    }
}

static void domain_release(Domain *dom) {
    if (!dom) return;
    DomainEx *dex = (DomainEx *)dom;
    Service *to_release[256];
    int nrel = 0;
    ensure_ipc_lock();
    wiiu_mutex_lock(g_ipc_mtx);
    if (dex->refs <= 0) {
        wiiu_mutex_unlock(g_ipc_mtx);
        return;
    }
    int r = --dex->refs;
    if (r == 0) {
        for (int i = 1; i < 256; i++) {
            if (dex->base.objs[i]) {
                to_release[nrel++] = dex->base.objs[i];
                dex->base.objs[i] = NULL;
            }
        }
    }
    wiiu_mutex_unlock(g_ipc_mtx);
    if (r == 0) {
        for (int i = 0; i < nrel; i++) {
            service_release(to_release[i]);
        }
        wiiu_mem2_free(dex);
    }
}

void ipc_session_destroy(void *sess_obj) {
    KSession *sess = (KSession *)sess_obj;
    if (!sess) return;
    ensure_ipc_lock();
    wiiu_mutex_lock(g_ipc_mtx);
    Service *s   = sess->svc;
    Domain  *dom = sess->domain;
    sess->svc    = NULL;
    sess->domain = NULL;
    wiiu_mutex_unlock(g_ipc_mtx);
    if (dom) domain_release(dom);
    if (s)   service_release(s);
    wiiu_mem2_free(sess);
}

uint32_t ipc_connect_named_port(const char *name) {
    if (name && strcmp(name, "sm:") == 0) {
        return session_new(service_lookup("sm:"));
    }
    LOG("[ipc] ConnectToNamedPort('%s') unsupported\n", name ? name : "<null>");
    return 0;
}

// ============================================================================
// Built-in `sm:` Service Manager
// ============================================================================
static void sm_handler(Service *s, IpcReq *req, IpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0:  // RegisterClient
        break;
    case 1: {  // GetServiceHandle(char name[8])
        char name[9] = { 0 };
        if (req->data) memcpy(name, req->data, 8);
        LOG("[sm] GetService '%s'\n", name);
        ipc_return_object(resp, service_lookup(name));
        break;
    }
    default:
        LOG("[sm] unknown cmd %u\n", req->cmd);
        break;
    }
}

void ipc_init(void) {
    SERVICE_REGISTER("sm:", sm_handler);
}

// Weak hook implemented by Agent 3 (runtime/services/*.c)
__attribute__((weak)) void services_register_all(void) {}

// ============================================================================
// Endian-safe HIPC/CMIF Message Codec
// ============================================================================
static inline uint64_t decode_ab_addr(uint32_t w1, uint32_t w2) {
    return (uint64_t)w1
         | ((uint64_t)(w2 >> 28) << 32)
         | ((uint64_t)((w2 >> 2) & 7u) << 36);
}

int ipc_handle_request(Cpu *c, uint32_t handle) {
    if (!g_klock) return 0xE401;
    wiiu_mutex_lock(g_klock);
    KObject *o = handle_get(handle);
    if (!o || o->type != KOBJ_SESSION) {
        wiiu_mutex_unlock(g_klock);
        LOG("[ipc] SendSyncRequest on bad handle 0x%x\n", handle);
        return 0xE401;
    }
    o->refs++;
    wiiu_mutex_unlock(g_klock);
    KSession *sess     = (KSession *)o;
    Service  *sess_svc = NULL;
    Domain   *sess_dom = NULL;
    int       ret      = 0;
    uint64_t  msg_ga   = c->tpidrro;
    uint8_t  *msg      = (uint8_t *)g_ptr(msg_ga);

    IpcReq req;
    IpcResp resp;
    req.cmd         = 0u;
    req.data        = NULL;
    req.data_size   = 0u;
    req.pid         = 0ull;
    req.ncopy       = 0;
    req.nmove       = 0;
    req.nx          = 0;
    req.na          = 0;
    req.nb          = 0;
    req.nc          = 0;
    req.domain_obj  = 0u;
    req.ndomain_in  = 0;
    req.nin_objects = 0;

    resp.result     = 0u;
    resp.data_size  = 0u;
    resp.ncopy      = 0;
    resp.nmove      = 0;
    resp.nobjects   = 0;

    uint32_t w0 = le_ld32(msg + 0);
    uint32_t w1 = le_ld32(msg + 4);
    req.type = w0 & 0xFFFFu;
    int nx = (int)((w0 >> 16) & 0xFu);
    int na = (int)((w0 >> 20) & 0xFu);
    int nb = (int)((w0 >> 24) & 0xFu);
    uint32_t raw_words = w1 & 0x3FFu;
    uint32_t cflags    = (w1 >> 10) & 0xFu;

    uint32_t off = 8u;
    if (w1 & 0x80000000u) {
        uint32_t hd = le_ld32(msg + off);
        off += 4u;
        if (hd & 1u) {
            req.pid = (uint64_t)le_ld32(msg + off)
                    | ((uint64_t)le_ld32(msg + off + 4u) << 32);
            off += 8u;
        }
        int ncopy = (int)((hd >> 1) & 0xFu);
        int nmove = (int)((hd >> 5) & 0xFu);
        for (int i = 0; i < ncopy; i++) {
            uint32_t h = le_ld32(msg + off);
            off += 4u;
            if (i < 8) req.copy_handles[req.ncopy++] = h;
        }
        for (int i = 0; i < nmove; i++) {
            uint32_t h = le_ld32(msg + off);
            off += 4u;
            if (i < 8) req.move_handles[req.nmove++] = h;
        }
    }

    for (int i = 0; i < nx; i++) {
        uint32_t p0 = le_ld32(msg + off);
        uint32_t p1 = le_ld32(msg + off + 4u);
        off += 8u;
        if (i < 8) {
            req.x[i].addr = (uint64_t)p1
                          | ((uint64_t)((p0 >> 12) & 0xFu) << 32)
                          | ((uint64_t)((p0 >> 6) & 0x7u) << 36);
            req.x[i].size = (uint64_t)(p0 >> 16);
            req.nx = i + 1;
        }
    }
    for (int i = 0; i < na; i++) {
        uint32_t p0 = le_ld32(msg + off);
        uint32_t p1 = le_ld32(msg + off + 4u);
        uint32_t p2 = le_ld32(msg + off + 8u);
        off += 12u;
        if (i < 8) {
            req.a[i].size = (uint64_t)p0 | ((uint64_t)((p2 >> 24) & 0xFu) << 32);
            req.a[i].addr = decode_ab_addr(p1, p2);
            req.na = i + 1;
        }
    }
    for (int i = 0; i < nb; i++) {
        uint32_t p0 = le_ld32(msg + off);
        uint32_t p1 = le_ld32(msg + off + 4u);
        uint32_t p2 = le_ld32(msg + off + 8u);
        off += 12u;
        if (i < 8) {
            req.b[i].size = (uint64_t)p0 | ((uint64_t)((p2 >> 24) & 0xFu) << 32);
            req.b[i].addr = decode_ab_addr(p1, p2);
            req.nb = i + 1;
        }
    }

    uint32_t raw_off     = off;
    uint32_t aligned_off = (raw_off + 15u) & ~15u;

    if (cflags >= 2u) {
        uint32_t c_off = raw_off + raw_words * 4u;
        int ncd = (cflags == 2u) ? 1 : (int)cflags - 2;
        for (int i = 0; i < ncd; i++) {
            uint32_t c0 = le_ld32(msg + c_off + (uint32_t)i * 8u);
            uint32_t c1 = le_ld32(msg + c_off + (uint32_t)i * 8u + 4u);
            if (i < 8) {
                req.c[i].addr = (uint64_t)c0 | ((uint64_t)(c1 & 0xFFFFu) << 32);
                req.c[i].size = (uint64_t)(c1 >> 16);
                req.nc = i + 1;
            }
        }
    }

    if (req.type == 2u) {  // Close session
        ensure_ipc_lock();
        wiiu_mutex_lock(g_ipc_mtx);
        Service *s   = sess->svc;
        Domain  *dom = sess->domain;
        sess->svc    = NULL;
        sess->domain = NULL;
        wiiu_mutex_unlock(g_ipc_mtx);
        LOG("[ipc] close session %s (h=0x%x)\n", (s && s->name) ? s->name : "<closed>", handle);
        if (dom) domain_release(dom);
        if (s)   service_release(s);
        ret = 0;
        goto out;
    }

    ensure_ipc_lock();
    wiiu_mutex_lock(g_ipc_mtx);
    sess_svc = sess->svc;
    sess_dom = sess->domain;
    if (sess_svc) sess_svc->refs++;
    if (sess_dom) ((DomainEx *)sess_dom)->refs++;
    wiiu_mutex_unlock(g_ipc_mtx);
    if (!sess_svc) {
        ret = 0xE401;
        goto out;
    }

    uint32_t pay_off = aligned_off;
    bool dom = false;

    if (req.type == 4u || req.type == 6u) {
        if (sess_dom) {
            dom = true;
            uint8_t  dcmd  = msg[pay_off + 0u];
            uint8_t  nin   = msg[pay_off + 1u];
            uint16_t dsize = le_ld16(msg + pay_off + 2u);
            req.domain_obj = le_ld32(msg + pay_off + 4u);
            if (dcmd == 2u) {  // Close domain object
                Service *obj = NULL;
                if (req.domain_obj < 256u) {
                    wiiu_mutex_lock(g_ipc_mtx);
                    obj = sess_dom->objs[req.domain_obj];
                    sess_dom->objs[req.domain_obj] = NULL;
                    wiiu_mutex_unlock(g_ipc_mtx);
                }
                if (obj) service_release(obj);
                goto write_response;
            }
            for (int i = 0; i < (int)nin && i < 8; i++) {
                req.domain_in_objs[req.ndomain_in++] =
                    le_ld32(msg + pay_off + 16u + (uint32_t)dsize + 4u * (uint32_t)i);
            }
            pay_off += 16u;
        }

        if (memcmp(msg + pay_off, "SFCI", 4) != 0) {
            LOG("[ipc] bad SFCI magic on %s (domain=%d, pay_off=0x%x)\n",
                sess_svc->name, sess_dom != NULL, pay_off);
        }
        req.cmd       = le_ld32(msg + pay_off + 8u);
        req.data      = msg + pay_off + 16u;
        req.data_size = (raw_words * 4u > 32u) ? (raw_words * 4u - 32u) : 0u;

        Service *target = sess_svc;
        if (sess_dom) {
            wiiu_mutex_lock(g_ipc_mtx);
            target = (req.domain_obj < 256u) ? sess_dom->objs[req.domain_obj] : NULL;
            if (target) {
                target->refs++;
                for (int i = 0; i < req.ndomain_in && i < 8; i++) {
                    uint32_t oid = req.domain_in_objs[i];
                    Service *in_s = (oid < 256u) ? sess_dom->objs[oid] : NULL;
                    if (in_s) in_s->refs++;
                    req.in_objects[req.nin_objects++] = in_s;
                }
            }
            wiiu_mutex_unlock(g_ipc_mtx);
            if (!target) {
                LOG("[ipc] domain object %u missing on %s\n", req.domain_obj, sess_svc->name);
                ret = 0xE401;
                goto out;
            }
            target->handler(target, &req, &resp);
            for (int i = 0; i < req.nin_objects; i++) {
                if (req.in_objects[i]) service_release(req.in_objects[i]);
            }
            service_release(target);
        } else {
            for (int i = 0; i < req.ncopy && i < 8; i++) {
                Service *in_s = NULL;
                wiiu_mutex_lock(g_klock);
                KObject *co = handle_get(req.copy_handles[i]);
                if (co && co->type == KOBJ_SESSION) {
                    co->refs++;
                } else {
                    co = NULL;
                }
                wiiu_mutex_unlock(g_klock);
                if (co) {
                    KSession *ks = (KSession *)co;
                    wiiu_mutex_lock(g_ipc_mtx);
                    in_s = ks->svc;
                    if (in_s) in_s->refs++;
                    wiiu_mutex_unlock(g_ipc_mtx);
                    wiiu_mutex_lock(g_klock);
                    int crefs = --co->refs;
                    wiiu_mutex_unlock(g_klock);
                    if (crefs <= 0) ipc_session_destroy(ks);
                }
                req.in_objects[req.nin_objects++] = in_s;
            }
            target->handler(target, &req, &resp);
            for (int i = 0; i < req.nin_objects; i++) {
                if (req.in_objects[i]) service_release(req.in_objects[i]);
            }
        }
    } else if (req.type == 5u || req.type == 7u) {  // Control message
        req.cmd = le_ld32(msg + pay_off + 8u);
        switch (req.cmd) {
        case 0:  // ConvertCurrentObjectToDomain
            if (!sess_dom) {
                DomainEx *dex = (DomainEx *)wiiu_mem2_alloc(sizeof(DomainEx), 16);
                if (!dex) FATAL("ipc: OOM allocating Domain");
                memset(dex, 0, sizeof(*dex));
                dex->refs = 1;
                wiiu_mutex_lock(g_ipc_mtx);
                if (!sess->domain && sess->svc) {
                    dex->base.objs[1] = sess->svc;
                    sess->svc->refs++;
                    sess->domain = &dex->base;
                    dex = NULL;
                }
                wiiu_mutex_unlock(g_ipc_mtx);
                if (dex) wiiu_mem2_free(dex);
            }
            ipc_out32(&resp, 0, 1u);
            break;
        case 2:
        case 4: {  // CloneCurrentObject / CloneCurrentObjectEx
            uint32_t h = session_new_ex(sess_svc, sess_dom);
            if (resp.nmove < 8) resp.move_handles[resp.nmove++] = h;
            break;
        }
        case 3:  // QueryPointerBufferSize
            ipc_out32(&resp, 0, 0x8000u);
            break;
        default:
            LOG("[ipc] unhandled control cmd %u on %s\n", req.cmd, sess_svc->name);
            break;
        }
    } else {
        LOG("[ipc] unhandled message type %u on %s\n", req.type, sess_svc->name);
    }

write_response:;
    uint32_t domain_out[8];
    int ndomain_out = 0;
    for (int i = 0; i < resp.nobjects && i < 8; i++) {
        if (dom) {
            wiiu_mutex_lock(g_ipc_mtx);
            int id = 1;
            while (id < 256 && sess_dom->objs[id]) id++;
            if (id < 256) {
                sess_dom->objs[id] = resp.objects[i];
                resp.objects[i]->refs++;
                domain_out[ndomain_out++] = (uint32_t)id;
            }
            wiiu_mutex_unlock(g_ipc_mtx);
            if (id >= 256) {
                resp.objects[i]->refs = 1;
                service_release(resp.objects[i]);
            }
        } else {
            if (resp.nmove < 8) {
                resp.move_handles[resp.nmove++] = session_new(resp.objects[i]);
            } else {
                resp.objects[i]->refs = 1;
                service_release(resp.objects[i]);
            }
        }
    }

    int has_handles = (resp.ncopy > 0 || resp.nmove > 0);
    uint32_t data_words = (resp.data_size + 3u) / 4u;
    uint32_t payload_words = 4u + data_words;
    if (dom) payload_words += 4u + (uint32_t)ndomain_out;
    uint32_t raw_size = payload_words + 4u;  // + 16B alignment slack

    le_st32(msg + 0u, 0u);  // type 0 response (0 X/A/B/W descriptors)
    le_st32(msg + 4u, raw_size | (has_handles ? 0x80000000u : 0u));

    uint32_t q_off = 8u;
    if (has_handles) {
        uint32_t hd = ((uint32_t)resp.ncopy << 1) | ((uint32_t)resp.nmove << 5);
        le_st32(msg + q_off, hd);
        q_off += 4u;
        for (int i = 0; i < resp.ncopy; i++) {
            uint32_t ch = resp.copy_handles[i];
            if (ch != 0u) ch = kernel_dup_handle(ch);
            le_st32(msg + q_off, ch);
            q_off += 4u;
        }
        for (int i = 0; i < resp.nmove; i++) {
            le_st32(msg + q_off, resp.move_handles[i]);
            q_off += 4u;
        }
    }

    uint32_t out_off = (q_off + 15u) & ~15u;
    if (out_off > q_off) {
        memset(msg + q_off, 0, out_off - q_off);
    }
    if (dom) {
        le_st32(msg + out_off + 0u, (uint32_t)ndomain_out);
        le_st32(msg + out_off + 4u, 0u);
        le_st64(msg + out_off + 8u, 0ull);
        out_off += 16u;
    }

    memcpy(msg + out_off, "SFCO", 4);
    le_st32(msg + out_off + 4u, 0u);
    le_st32(msg + out_off + 8u, resp.result);
    le_st32(msg + out_off + 12u, 0u);
    if (resp.data_size > 0u) {
        memcpy(msg + out_off + 16u, resp.data, resp.data_size);
        uint32_t tail = data_words * 4u - resp.data_size;
        if (tail > 0u) {
            memset(msg + out_off + 16u + resp.data_size, 0, tail);
        }
    }
    uint32_t end_off = out_off + 16u + data_words * 4u;
    if (dom) {
        for (int i = 0; i < ndomain_out; i++) {
            le_st32(msg + end_off + (uint32_t)i * 4u, domain_out[i]);
        }
        end_off += (uint32_t)ndomain_out * 4u;
    }
    uint32_t msg_end = q_off + raw_size * 4u;
    if (msg_end > end_off) {
        memset(msg + end_off, 0, msg_end - end_off);
    }

out:
    if (sess_dom) domain_release(sess_dom);
    if (sess_svc) service_release(sess_svc);
    wiiu_mutex_lock(g_klock);
    int krefs = --o->refs;
    wiiu_mutex_unlock(g_klock);
    if (krefs <= 0) {
        ipc_session_destroy(sess);
    }
    return ret;
}
