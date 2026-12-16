// Endian-safe HIPC/CMIF message router and explicit service registry for Wii U Cafe OS & host builds.
// All guest payload helpers use le_ld*/le_st* so Big-Endian PowerPC 32-bit never aliases guest buffers.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "guest_mem.h"
#include "kernel.h"

typedef struct IpcBuf {
    uint64_t addr;  // guest virtual address (use g_ptr / g_cptr / g_read / g_write)
    uint64_t size;
} IpcBuf;

typedef struct Service Service;

typedef struct IpcReq {
    uint32_t       type;             // 4 = request, 5 = control, 2 = close, 6/7 = with context
    uint32_t       cmd;
    const uint8_t *data;             // host pointer to guest LE payload after SFCI header
    uint32_t       data_size;
    uint64_t       pid;
    uint32_t       copy_handles[8];
    uint32_t       move_handles[8];
    int            ncopy, nmove;
    IpcBuf         x[8], a[8], b[8], c[8];
    int            nx, na, nb, nc;
    uint32_t       domain_obj;       // 0 if not a domain message
    uint32_t       domain_in_objs[8];
    int            ndomain_in;
    Service       *in_objects[8];    // resolved domain IDs or copied session handles
    int            nin_objects;
} IpcReq;

typedef struct IpcResp {
    uint32_t result;
    uint8_t  data[0x200];            // Little-Endian payload written back after SFCO header
    uint32_t data_size;
    uint32_t copy_handles[8];
    uint32_t move_handles[8];
    int      ncopy, nmove;
    Service *objects[8];             // new service objects to return (move handle or domain object)
    int      nobjects;
} IpcResp;

typedef void (*ServiceHandler)(Service *s, IpcReq *req, IpcResp *resp);

struct Service {
    const char    *name;
    ServiceHandler handler;
    void          *state;
    int            refs;             // sessions + domain slots holding it
    void         (*on_close)(Service *s);
};

typedef struct Domain {
    Service *objs[256];
} Domain;

typedef struct KSession {
    KObject  obj;
    Service *svc;
    Domain  *domain;                 // shared by clones of a domain session
} KSession;

// ---- Endian-safe IPC payload helpers (100% safe on Big-Endian PowerPC 32-bit!)
static inline void resp_size(IpcResp *resp, uint32_t n) {
    if (n > resp->data_size && n <= sizeof(resp->data)) resp->data_size = n;
}

static inline uint8_t  ipc_in8(const IpcReq *req, uint32_t off)  { return le_ld8(req->data + off); }
static inline uint16_t ipc_in16(const IpcReq *req, uint32_t off) { return le_ld16(req->data + off); }
static inline uint32_t ipc_in32(const IpcReq *req, uint32_t off) { return le_ld32(req->data + off); }
static inline uint64_t ipc_in64(const IpcReq *req, uint32_t off) { return le_ld64(req->data + off); }
static inline float    ipc_inf32(const IpcReq *req, uint32_t off){ return le_ldf32(req->data + off); }

static inline void ipc_out8(IpcResp *resp, uint32_t off, uint8_t v) {
    if (off + 1 <= sizeof(resp->data)) { le_st8(resp->data + off, v); resp_size(resp, off + 1); }
}
static inline void ipc_out16(IpcResp *resp, uint32_t off, uint16_t v) {
    if (off + 2 <= sizeof(resp->data)) { le_st16(resp->data + off, v); resp_size(resp, off + 2); }
}
static inline void ipc_out32(IpcResp *resp, uint32_t off, uint32_t v) {
    if (off + 4 <= sizeof(resp->data)) { le_st32(resp->data + off, v); resp_size(resp, off + 4); }
}
static inline void ipc_out64(IpcResp *resp, uint32_t off, uint64_t v) {
    if (off + 8 <= sizeof(resp->data)) { le_st64(resp->data + off, v); resp_size(resp, off + 8); }
}
static inline void ipc_outf32(IpcResp *resp, uint32_t off, float v) {
    if (off + 4 <= sizeof(resp->data)) { le_stf32(resp->data + off, v); resp_size(resp, off + 4); }
}

// Convenience macros for services/*.c
#define IPC_IN_U8(req, off)       ipc_in8((req), (off))
#define IPC_IN_U16(req, off)      ipc_in16((req), (off))
#define IPC_IN_U32(req, off)      ipc_in32((req), (off))
#define IPC_IN_S32(req, off)      ((int32_t)ipc_in32((req), (off)))
#define IPC_IN_U64(req, off)      ipc_in64((req), (off))
#define IPC_IN_S64(req, off)      ((int64_t)ipc_in64((req), (off)))
#define IPC_OUT_U8(resp, off, v)  ipc_out8((resp), (off), (uint8_t)(v))
#define IPC_OUT_U16(resp, off, v) ipc_out16((resp), (off), (uint16_t)(v))
#define IPC_OUT_U32(resp, off, v) ipc_out32((resp), (off), (uint32_t)(v))
#define IPC_OUT_U64(resp, off, v) ipc_out64((resp), (off), (uint64_t)(v))

// Auto-select buffers (B/C for out, A/X for in)
static inline IpcBuf *out_buf(IpcReq *req, int i) {
    if (i < req->nb && req->b[i].size) return &req->b[i];
    if (i < req->nc && req->c[i].size) return &req->c[i];
    return i < req->nb ? &req->b[i] : (i < req->nc ? &req->c[i] : NULL);
}
static inline IpcBuf *in_buf(IpcReq *req, int i) {
    if (i < req->na && req->a[i].size) return &req->a[i];
    if (i < req->nx && req->x[i].size) return &req->x[i];
    return i < req->na ? &req->a[i] : (i < req->nx ? &req->x[i] : NULL);
}

// ---- Service registry & lifecycle
// Explicit registration avoids fragile __attribute__((constructor)) / custom section ordering across PPC32 RPLs.
void     ipc_init(void);
void     ipc_register_service(const char *name, ServiceHandler handler);
#define  SERVICE_REGISTER(sname, fn) ipc_register_service((sname), (fn))

Service *service_new(const char *name, ServiceHandler h, void *state);
Service *service_lookup(const char *name);
void     ipc_return_object(IpcResp *resp, Service *s);
void     service_release(Service *s);

// Hook implemented by Agent 3 (runtime/services/*.c); weak stub in ipc.c allows standalone linking.
void     services_register_all(void);
