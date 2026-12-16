// HLE & Horizon OS Service Registry for acnh-wiiu (Wii U Cafe OS / WUT).
// Explicit registration (zero custom linker section hacks) + 100% Big-Endian safe IPC payload helpers.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "cpu.h"
#include "guest_mem.h"
#include "rt.h"

#ifdef __cplusplus
extern "C" {
#endif

// ---- Horizon OS Result codes
#define RES_OK 0u
#define MAKE_RESULT(module, desc) ((uint32_t)(module) | ((uint32_t)(desc) << 9))

// ---- Minimal flat IPC callback signature (optional flat registry, distinct from ipc.h::ipc_register_service)
typedef int (*IpcServiceHandler)(Cpu *c, uint32_t handle, uint32_t cmd_id,
                                 const uint32_t *in_raw, uint32_t in_words,
                                 uint32_t *out_raw, uint32_t *out_words);
void hle_register_flat_service(const char *name, IpcServiceHandler fn);

// ---- Rich Horizon OS CMIF / HIPC service interface (sub-objects, A/B/C/X buffers, handles)
typedef struct HleIpcBuf {
    uint64_t addr;
    uint64_t size;
} HleIpcBuf;

typedef struct HleService HleService;

typedef struct HleIpcReq {
    uint32_t        type;        // 4 = request, 5 = control, 2 = close, 6/7 = with context
    uint32_t        cmd;
    const uint8_t  *data;        // little-endian raw SFCI payload bytes
    uint32_t        data_size;
    uint64_t        pid;
    uint32_t        copy_handles[8];
    uint32_t        move_handles[8];
    int             ncopy;
    int             nmove;
    HleIpcBuf       x[8];
    HleIpcBuf       a[8];
    HleIpcBuf       b[8];
    HleIpcBuf       c[8];
    int             nx;
    int             na;
    int             nb;
    int             nc;
    uint32_t        domain_obj;
    uint32_t        domain_in_objs[8];
    int             ndomain_in;
    HleService     *in_objects[8];
    int             nin_objects;
} HleIpcReq;

typedef struct HleIpcResp {
    uint32_t    result;
    uint8_t     data[0x200];     // little-endian raw SFCO payload bytes
    uint32_t    data_size;
    uint32_t    copy_handles[8];
    uint32_t    move_handles[8];
    int         ncopy;
    int         nmove;
    HleService *objects[8];
    int         nobjects;
} HleIpcResp;

typedef void (*HleServiceHandler)(HleService *s, HleIpcReq *req, HleIpcResp *resp);

struct HleService {
    const char        *name;
    HleServiceHandler  handler;
    void              *state;
    int                refs;
    void             (*on_close)(HleService *s);
};

// ---- Endian-safe IPC payload accessors (Horizon wire format is ALWAYS Little-Endian)
static inline uint8_t  ipc_in_u8(const HleIpcReq *r, uint32_t off)  { return le_ld8(r->data + off); }
static inline uint16_t ipc_in_u16(const HleIpcReq *r, uint32_t off) { return le_ld16(r->data + off); }
static inline uint32_t ipc_in_u32(const HleIpcReq *r, uint32_t off) { return le_ld32(r->data + off); }
static inline uint64_t ipc_in_u64(const HleIpcReq *r, uint32_t off) { return le_ld64(r->data + off); }
static inline int32_t  ipc_in_i32(const HleIpcReq *r, uint32_t off) { return (int32_t)le_ld32(r->data + off); }
static inline int64_t  ipc_in_i64(const HleIpcReq *r, uint32_t off) { return (int64_t)le_ld64(r->data + off); }
static inline float    ipc_in_f32(const HleIpcReq *r, uint32_t off) { return le_ldf32(r->data + off); }

static inline void ipc_resp_size(HleIpcResp *resp, uint32_t n) {
    if (n > resp->data_size) resp->data_size = n;
}
static inline void ipc_out_u8(HleIpcResp *r, uint32_t off, uint8_t v)   { le_st8(r->data + off, v); ipc_resp_size(r, off + 1); }
static inline void ipc_out_u16(HleIpcResp *r, uint32_t off, uint16_t v) { le_st16(r->data + off, v); ipc_resp_size(r, off + 2); }
static inline void ipc_out_u32(HleIpcResp *r, uint32_t off, uint32_t v) { le_st32(r->data + off, v); ipc_resp_size(r, off + 4); }
static inline void ipc_out_u64(HleIpcResp *r, uint32_t off, uint64_t v) { le_st64(r->data + off, v); ipc_resp_size(r, off + 8); }
static inline void ipc_out_i32(HleIpcResp *r, uint32_t off, int32_t v)  { le_st32(r->data + off, (uint32_t)v); ipc_resp_size(r, off + 4); }
static inline void ipc_out_i64(HleIpcResp *r, uint32_t off, int64_t v)  { le_st64(r->data + off, (uint64_t)v); ipc_resp_size(r, off + 8); }
static inline void ipc_out_f32(HleIpcResp *r, uint32_t off, float v)    { le_stf32(r->data + off, v); ipc_resp_size(r, off + 4); }

static inline HleIpcBuf *ipc_out_buf(HleIpcReq *req, int i) {
    if (i < req->nb && req->b[i].size) return &req->b[i];
    if (i < req->nc && req->c[i].size) return &req->c[i];
    return i < req->nb ? &req->b[i] : i < req->nc ? &req->c[i] : NULL;
}
static inline HleIpcBuf *ipc_in_buf(HleIpcReq *req, int i) {
    if (i < req->na && req->a[i].size) return &req->a[i];
    if (i < req->nx && req->x[i].size) return &req->x[i];
    return i < req->na ? &req->a[i] : i < req->nx ? &req->x[i] : NULL;
}

// ---- Rich service registry (implemented in runtime/services/net_stubs.c, wired by ipc.c)
void        hle_register_ipc_service(const char *name, HleServiceHandler fn);
HleService *hle_service_lookup(const char *name);
HleService *hle_service_new(const char *name, HleServiceHandler fn, void *state);
void        hle_service_release(HleService *s);
void        hle_ipc_return_object(HleIpcResp *resp, HleService *s);

// ---- Top-level explicit registration entry points (call once at boot after dispatch_init/kernel_init)
void hle_register_all(void);
void services_register_all(void);

// ---- Per-module explicit registrars
void hle_libc_register(void);
void hle_setjmp_register(void);
void hle_input_register(void);
void hle_vi_register(void);
void hle_movie_register(void);
void hle_swkbd_pl_ngc_register(void);
void hle_nvn_boot_register(void);

void svc_fs_register(void);
void svc_audio_register(void);
void svc_time_acc_am_register(void);
void svc_nfc_register(void);
void svc_net_stubs_register(void);

// ---- Kernel & NVN bridge hooks (wired in runtime/core/kernel.c and runtime/nvn/)
uint32_t hle_event_create(bool initially_signaled);
void     hle_event_signal(uint32_t handle);
void     hle_event_clear(uint32_t handle);
uint32_t hle_shmem_create(uint64_t size, uint64_t *out_guest_addr);

void     hle_nvn_sync_signal(uint64_t guest_sync);
bool     hle_nvn_upload_nv12(uint64_t guest_tex, const uint8_t *nv12,
                             uint32_t w, uint32_t h, uint32_t stride, uint32_t uv_off);

// ---- Cross-subsystem HLE hooks
typedef struct WiiuRumbleValue {
    float low_amp;
    float low_hz;
    float high_amp;
    float high_hz;
} WiiuRumbleValue;

void            wiiu_input_poll(void);
uint64_t        wiiu_input_buttons_now(void);
void            wiiu_rumble_send(uint32_t handle, const WiiuRumbleValue *val);
WiiuRumbleValue wiiu_rumble_get(uint32_t handle);
void            wiiu_rumble_permit(bool allowed);
bool            wiiu_rumble_permitted(void);
int             wiiu_rumble_side(uint32_t handle);

void            vi_notify_vsync(void);
uint32_t        vi_vsync_handle(void);

void            fs_wiiu_flush_saves(void);
void            fs_wiiu_flush_saves_bounded(uint64_t timeout_ns);
void            fs_wiiu_reclaim_cache(void);
void            fs_wiiu_shutdown(void);
void            fs_wiiu_shutdown_bounded(uint64_t timeout_ns);

// ---- Deferred AES-128-CTR streaming save crypto (libc_hle.c -> fs_wiiu.c)
typedef struct SaveCryptParams {
    uint32_t rkw[44];
    uint8_t  iv[16];
    uint64_t base_byte_off;
} SaveCryptParams;

int  save_stream_crypt_read(uint8_t *dst, uint64_t src_ga, size_t len);
int  save_stream_crypt_query(uint64_t src_ga, size_t len, SaveCryptParams *out);
void save_stream_crypt_apply(const SaveCryptParams *p, uint64_t rel_off,
                             uint8_t *dst, const uint8_t *src, size_t len);
void            audio_wiiu_signal_stop(void);
void            audio_wiiu_shutdown(void);
void            audio_wiiu_shutdown_bounded(uint64_t timeout_ns);
void            nfc_wiiu_release_foreground(void);
void            nfc_wiiu_shutdown(void);
void            wiiu_input_release_foreground(void);
void            wiiu_rumble_release_foreground(void);
void            wiiu_rumble_shutdown(void);
void            movie_wiiu_shutdown(void);
void            vi_wiiu_signal_stop(void);
void            vi_wiiu_shutdown(void);
void            vi_wiiu_shutdown_bounded(uint64_t timeout_ns);
void            game_hot_hle_t12_sys_signal_stop(void);
void            game_hot_hle_t12_sys_shutdown_bounded(uint64_t timeout_ns);
void            game_hot_hle_t51_audbg_signal_stop(void);
void            game_hot_hle_t51_audbg_shutdown_bounded(uint64_t timeout_ns);
void            game_hot_hle_t22_render_smp_signal_stop(void);
void            game_hot_hle_t22_render_smp_shutdown_bounded(uint64_t timeout_ns);

const char     *svc_get_desired_language_code(void);

extern uint8_t  g_user_id[16];

#ifdef __cplusplus
}
#endif
