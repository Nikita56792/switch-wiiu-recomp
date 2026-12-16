// Full HLE replacement for subsdk0 (nn::movie: Extractor, Decoder, Buffer, MediaData).
// Completely eliminates lifting subsdk0!
// On Wii U (__WIIU__), integrates Cafe OS hardware H.264 decoder (h264.rpl / <h264/decode.h>)
// to play pre-transcoded /vol/content/romfs_wiiu/Movie/OpeningMovie.h264 into NV12 frames,
// with graceful instant EOF if the movie file is absent or the player presses A / Plus to skip.
// 100% Big-Endian safe guest memory access.
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#ifdef __WIIU__
#include <coreinit/cache.h>
#include <coreinit/time.h>
#include <gx2/event.h>
#include <h264/decode.h>
#include <malloc.h>
#endif

#include "acnh_telemetry.h"
#include "../services/audio_wiiu.h"
#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"

extern bool fs_rom_locate_raw(const char *rel_path, char *out_pak_path, size_t cap,
                              uint32_t *out_offset, uint32_t *out_size);
extern void wiiu_mem2_prepare_for_movie(void);
extern void wiiu_mem2_free_breakdown(size_t *sbrk_tail, size_t *fordblks, size_t *exp_free);
extern void wiiu_mem2_finish_movie(void);
extern void hle_nvn_release_nv12_scratch(void);
extern void backend_pool_written(uint64_t addr, uint64_t size);
extern uint64_t hle_nvn_upload_nv12_ts(uint64_t guest_tex, const uint8_t *nv12, size_t avail_bytes,
                                       uint32_t w, uint32_t h, uint32_t stride, uint32_t uv_off);
#ifdef __WIIU__
extern bool gx2_wait_timestamp_bounded(uint64_t ts, uint64_t timeout_ns, uint32_t site);
extern void gx2_movie_drain_on_owner(void);
#endif

#define MOVIE_STATUS_OK            0u
#define MOVIE_STATUS_EOS           1u
#define MOVIE_STATUS_ERR           0x100bu
#define MOVIE_STATUS_NO_OUT_BUF    0x100eu
#define MOVIE_STATUS_NO_IN_BUF     0x1011u
#define MOVIE_EOS_FLAG             4u

// ============================================================================
// 1. movie::MediaData (host-side key/value store referenced by slot id at self+0)
// ============================================================================
#define MD_MAX_OBJS    64
#define MD_MAX_ENTRIES 24

enum { MD_INT32 = 1, MD_INT64 = 2, MD_STRING = 3, MD_RECT = 4, MD_BUFFER = 5 };

typedef struct {
    char     key[32];
    int      kind;
    int32_t  i32;
    int64_t  i64;
    char     str[64];
    int32_t  rect[4];
    uint64_t buf_ga;
    uint64_t str_ga; // cached guest VA for FindString return pointer
} MdEntry;

typedef struct {
    bool    used;
    int     count;
    MdEntry entries[MD_MAX_ENTRIES];
} MediaDataObj;

static MediaDataObj g_md_pool[MD_MAX_OBJS];
static WiiuMutex   *g_md_lock;

static void md_ensure_lock(void) {
    if (!g_md_lock) g_md_lock = wiiu_mutex_create();
}

static MediaDataObj *md_from_guest(uint64_t ga, bool create) {
    if (!ga) return NULL;
    md_ensure_lock();
    uint32_t id = g_ld32(ga);
    if (id >= 1 && id <= MD_MAX_OBJS && g_md_pool[id - 1].used) {
        return &g_md_pool[id - 1];
    }
    if (!create) return NULL;
    wiiu_mutex_lock(g_md_lock);
    for (uint32_t i = 0; i < MD_MAX_OBJS; i++) {
        if (!g_md_pool[i].used) {
            memset(&g_md_pool[i], 0, sizeof g_md_pool[i]);
            g_md_pool[i].used = true;
            g_st32(ga, i + 1);
            wiiu_mutex_unlock(g_md_lock);
            return &g_md_pool[i];
        }
    }
    wiiu_mutex_unlock(g_md_lock);
    return NULL;
}

static MdEntry *md_find_or_add(MediaDataObj *m, const char *key, bool add) {
    if (!m || !key) return NULL;
    for (int i = 0; i < m->count; i++) {
        if (strcmp(m->entries[i].key, key) == 0) return &m->entries[i];
    }
    if (!add || m->count >= MD_MAX_ENTRIES) return NULL;
    MdEntry *e = &m->entries[m->count++];
    memset(e, 0, sizeof *e);
    snprintf(e->key, sizeof e->key, "%s", key);
    return e;
}

static void md_set_int32_host(uint64_t ga, const char *key, int32_t v) {
    MediaDataObj *m = md_from_guest(ga, true);
    MdEntry *e = md_find_or_add(m, key, true);
    if (e) { e->kind = MD_INT32; e->i32 = v; }
}

static void md_set_int64_host(uint64_t ga, const char *key, int64_t v) {
    MediaDataObj *m = md_from_guest(ga, true);
    MdEntry *e = md_find_or_add(m, key, true);
    if (e) { e->kind = MD_INT64; e->i64 = v; }
}

static void md_set_str_host(uint64_t ga, const char *key, const char *v) {
    MediaDataObj *m = md_from_guest(ga, true);
    MdEntry *e = md_find_or_add(m, key, true);
    if (e && v) {
        e->kind = MD_STRING;
        snprintf(e->str, sizeof e->str, "%s", v);
        if (!e->str_ga) {
            e->str_ga = hle_try_alloc_guest(64, 0ull);
            if (!e->str_ga) {
                acnh_anomaly_report(FDR_MOVIE_OOM_EOS, FDR_SEV_WARN, ANOM_MOVIE_FALLBACK_EOS,
                                    0x4D445354u, 64u, ga, false);
            }
        }
        if (e->str_ga) g_write(e->str_ga, e->str, strlen(e->str) + 1);
    }
}

static void md_set_rect_host(uint64_t ga, const char *key, int32_t l, int32_t t, int32_t r, int32_t b) {
    MediaDataObj *m = md_from_guest(ga, true);
    MdEntry *e = md_find_or_add(m, key, true);
    if (e) {
        e->kind = MD_RECT;
        e->rect[0] = l; e->rect[1] = t; e->rect[2] = r; e->rect[3] = b;
    }
}

static bool md_get_int32_host(uint64_t ga, const char *key, int32_t *out) {
    MediaDataObj *m = md_from_guest(ga, false);
    MdEntry *e = md_find_or_add(m, key, false);
    if (!e || e->kind != MD_INT32) return false;
    if (out) *out = e->i32;
    return true;
}

static void hle_md_ctor(Cpu *c) { md_from_guest(c->x[0], true); }
static void hle_md_dtor(Cpu *c) {
    if (!c->x[0]) return;
    uint32_t id = g_ld32(c->x[0]);
    if (id >= 1 && id <= MD_MAX_OBJS) {
        md_ensure_lock();
        wiiu_mutex_lock(g_md_lock);
        g_md_pool[id - 1].used = false;
        g_md_pool[id - 1].count = 0;
        wiiu_mutex_unlock(g_md_lock);
        g_st32(c->x[0], 0);
    }
}
static void hle_md_clear(Cpu *c) {
    MediaDataObj *m = md_from_guest(c->x[0], false);
    if (m) m->count = 0;
}
static void hle_md_find_int32(Cpu *c) {
    const char *key = c->x[1] ? (const char *)g_cptr(c->x[1]) : NULL;
    int32_t v = 0;
    if (md_get_int32_host(c->x[0], key, &v)) {
        if (c->x[2]) g_st32(c->x[2], (uint32_t)v);
        c->x[0] = 1;
    } else {
        c->x[0] = 0;
    }
}
static void hle_md_find_int64(Cpu *c) {
    MediaDataObj *m = md_from_guest(c->x[0], false);
    const char *key = c->x[1] ? (const char *)g_cptr(c->x[1]) : NULL;
    MdEntry *e = md_find_or_add(m, key, false);
    if (e && (e->kind == MD_INT64 || e->kind == MD_INT32)) {
        if (c->x[2]) g_st64(c->x[2], (uint64_t)(e->kind == MD_INT64 ? e->i64 : (int64_t)e->i32));
        c->x[0] = 1;
    } else {
        c->x[0] = 0;
    }
}
static void hle_md_find_str(Cpu *c) {
    MediaDataObj *m = md_from_guest(c->x[0], false);
    const char *key = c->x[1] ? (const char *)g_cptr(c->x[1]) : NULL;
    MdEntry *e = md_find_or_add(m, key, false);
    if (e && e->kind == MD_STRING && e->str_ga) {
        if (c->x[2]) g_st64(c->x[2], e->str_ga);
        c->x[0] = 1;
    } else {
        c->x[0] = 0;
    }
}
static void hle_md_find_rect(Cpu *c) {
    MediaDataObj *m = md_from_guest(c->x[0], false);
    const char *key = c->x[1] ? (const char *)g_cptr(c->x[1]) : NULL;
    MdEntry *e = md_find_or_add(m, key, false);
    if (e && e->kind == MD_RECT) {
        if (c->x[2]) g_st32(c->x[2], (uint32_t)e->rect[0]);
        if (c->x[3]) g_st32(c->x[3], (uint32_t)e->rect[1]);
        if (c->x[4]) g_st32(c->x[4], (uint32_t)e->rect[2]);
        if (c->x[5]) g_st32(c->x[5], (uint32_t)e->rect[3]);
        c->x[0] = 1;
    } else {
        c->x[0] = 0;
    }
}
static void hle_md_find_buf(Cpu *c) {
    MediaDataObj *m = md_from_guest(c->x[0], false);
    const char *key = c->x[1] ? (const char *)g_cptr(c->x[1]) : NULL;
    MdEntry *e = md_find_or_add(m, key, false);
    if (e && e->kind == MD_BUFFER && e->buf_ga) {
        if (c->x[2]) g_st64(c->x[2], e->buf_ga);
        c->x[0] = 1;
    } else {
        c->x[0] = 0;
    }
}
static void hle_md_set_int32(Cpu *c) {
    const char *key = c->x[1] ? (const char *)g_cptr(c->x[1]) : NULL;
    md_set_int32_host(c->x[0], key, (int32_t)c->x[2]);
}
static void hle_md_set_str(Cpu *c) {
    const char *key = c->x[1] ? (const char *)g_cptr(c->x[1]) : NULL;
    const char *val = c->x[2] ? (const char *)g_cptr(c->x[2]) : NULL;
    md_set_str_host(c->x[0], key, val);
}

// ============================================================================
// 2. movie::Buffer (guest struct layout: 0x40 bytes, LE)
//   +0x00 int32 offset, +0x04 int32 size, +0x10 u8 owned,
//   +0x18 u64 capacity, +0x28 u64 base, +0x30 u64 nvn_dev, +0x38 u64 nvn_sync
// ============================================================================
static void hle_buf_ctor(Cpu *c) { if (c->x[0]) g_zero(c->x[0], 0x40); }
static void hle_buf_dtor(Cpu *c) { (void)c; }
static void hle_buf_set_data_cap(Cpu *c) {
    uint64_t b = c->x[0];
    if (!b) return;
    g_st64(b + 0x28, c->x[1]);
    g_st64(b + 0x18, c->x[2]);
    g_st32(b + 0x00, 0);
    g_st32(b + 0x04, (uint32_t)c->x[2]);
    g_st8(b + 0x10, 0);
}
static void hle_buf_set_range(Cpu *c) {
    uint64_t b = c->x[0];
    if (!b) return;
    g_st32(b + 0x00, (uint32_t)c->x[1]);
    g_st32(b + 0x04, (uint32_t)c->x[2]);
}
static void hle_buf_size(Cpu *c)   { c->x[0] = c->x[0] ? (uint64_t)(int64_t)(int32_t)g_ld32(c->x[0] + 0x04) : 0; }
static void hle_buf_offset(Cpu *c) { c->x[0] = c->x[0] ? (uint64_t)(int64_t)(int32_t)g_ld32(c->x[0] + 0x00) : 0; }
static void hle_buf_data(Cpu *c)   { c->x[0] = c->x[0] ? g_ld64(c->x[0] + 0x28) : 0; }
static void hle_buf_cap(Cpu *c)    { c->x[0] = c->x[0] ? g_ld64(c->x[0] + 0x18) : 0; }

// ============================================================================
// 3. movie::Extractor (streams pre-transcoded Annex-B OpeningMovie.h264 on Wii U)
// ============================================================================
#define MOVIE_RING_CAP (512u * 1024u)

typedef struct {
    bool     used;
    FILE    *fp;
    uint64_t stream_base_off; // byte offset in fp (0 for loose file, pak_off for romfs_*.pak)
    uint64_t stream_size;     // exact byte length of the H.264 stream
    uint64_t stream_pos;      // logical read position in [0, stream_size]
    uint8_t *ring_buf;        // 512 KiB rolling read buffer (avoids 34 MiB MEM2 malloc!)
    uint8_t  ring_pool;       // 0=libc, 1=mem1, 2=mem2_rt, 3=mem2_exp
    size_t   ring_len;        // valid bytes currently in ring_buf
    size_t   ring_pos;        // read cursor inside ring_buf
    bool     file_eof;
    int32_t  width;
    int32_t  height;
    uint8_t  sps_profile;              // parsed H.264 profile_idc (fallback 77 = Main)
    uint8_t  sps_level;                // parsed H.264 level_idc (fallback 40 = L4.0)
    uint32_t sps_max_ref_frames;       // parsed SPS max_num_ref_frames
    uint32_t sps_max_dec_frame_buf;    // parsed VUI max_dec_frame_buffering
    int64_t  sample_time_us;
    uint32_t frame_index;
    bool     eos;
    bool     selected;
    uint64_t prev_skip_btns;  // edge-triggered skip (ignore A held from prior dialog)
    bool     skip_armed;
#ifdef __WIIU__
    bool     mem2_prepared;
#endif
} WiiuExtractor;

// ============================================================================
// Lightweight Annex-B H.264 SPS (NAL type 7) parser for dynamic H264DEC query
// ============================================================================
typedef struct {
    const uint8_t *data;
    size_t         size_bits;
    size_t         bit_pos;
    bool           err;
} H264BitReader;

static uint32_t h264_br_read_bits(H264BitReader *br, int n) {
    if (n <= 0 || n > 32 || br->err || br->bit_pos + (size_t)n > br->size_bits) {
        br->err = true;
        return 0u;
    }
    uint32_t v = 0u;
    for (int i = 0; i < n; i++) {
        size_t pos = br->bit_pos++;
        v = (v << 1) | ((br->data[pos >> 3] >> (7u - (pos & 7u))) & 1u);
    }
    return v;
}

static uint32_t h264_br_read_ue(H264BitReader *br) {
    int zeros = 0;
    while (!br->err && br->bit_pos < br->size_bits && zeros < 31) {
        if (h264_br_read_bits(br, 1) != 0u) break;
        zeros++;
    }
    if (br->err || zeros >= 31) {
        br->err = true;
        return 0u;
    }
    if (zeros == 0) return 0u;
    uint32_t suffix = h264_br_read_bits(br, zeros);
    return ((1u << zeros) - 1u) + suffix;
}

static int32_t h264_br_read_se(H264BitReader *br) {
    uint32_t code = h264_br_read_ue(br);
    int32_t mag = (int32_t)((code + 1u) >> 1);
    return (code & 1u) ? mag : -mag;
}

static void h264_skip_scaling_list(H264BitReader *br, int list_size) {
    int last_scale = 8;
    int next_scale = 8;
    for (int j = 0; j < list_size && !br->err; j++) {
        if (next_scale != 0) {
            int32_t delta = h264_br_read_se(br);
            next_scale = (last_scale + delta + 256) & 255;
        }
        last_scale = (next_scale == 0) ? last_scale : next_scale;
    }
}

static void h264_skip_hrd_parameters(H264BitReader *br) {
    uint32_t cpb_cnt_minus1 = h264_br_read_ue(br);
    if (br->err || cpb_cnt_minus1 > 31u) {
        br->err = true;
        return;
    }
    (void)h264_br_read_bits(br, 4); // bit_rate_scale
    (void)h264_br_read_bits(br, 4); // cpb_size_scale
    for (uint32_t i = 0u; i <= cpb_cnt_minus1 && !br->err; i++) {
        (void)h264_br_read_ue(br);      // bit_rate_value_minus1[i]
        (void)h264_br_read_ue(br);      // cpb_size_value_minus1[i]
        (void)h264_br_read_bits(br, 1); // cbr_flag[i]
    }
    (void)h264_br_read_bits(br, 5); // initial_cpb_removal_delay_length_minus1
    (void)h264_br_read_bits(br, 5); // cpb_removal_delay_length_minus1
    (void)h264_br_read_bits(br, 5); // dpb_output_delay_length_minus1
    (void)h264_br_read_bits(br, 5); // time_offset_length
}

static bool h264_parse_sps_from_annexb(const uint8_t *buf, size_t len,
                                       uint8_t *out_profile, uint8_t *out_level,
                                       int32_t *out_w, int32_t *out_h,
                                       uint32_t *out_max_ref_frames,
                                       uint32_t *out_max_dec_frame_buf) {
    if (!buf || len < 8u) return false;
    size_t sps_start = 0u, sps_end = 0u;
    bool found = false;
    for (size_t i = 0u; i + 4u < len; ) {
        size_t sc_len = 0u;
        if (buf[i] == 0u && buf[i + 1u] == 0u && buf[i + 2u] == 1u) sc_len = 3u;
        else if (buf[i] == 0u && buf[i + 1u] == 0u && buf[i + 2u] == 0u && buf[i + 3u] == 1u) sc_len = 4u;
        if (sc_len) {
            uint8_t nal_type = buf[i + sc_len] & 0x1Fu;
            if (nal_type == 7u) {
                sps_start = i + sc_len + 1u; // payload right after NAL header
                found = true;
                size_t j = sps_start;
                while (j + 3u < len) {
                    if (buf[j] == 0u && buf[j + 1u] == 0u &&
                        (buf[j + 2u] == 1u || (j + 3u < len && buf[j + 2u] == 0u && buf[j + 3u] == 1u))) {
                        break;
                    }
                    j++;
                }
                sps_end = (j + 3u < len) ? j : len;
                break;
            }
            i += sc_len + 1u;
            continue;
        }
        i++;
    }
    if (!found || sps_end <= sps_start + 3u) return false;

    // Strip H.264 emulation prevention bytes (00 00 03 -> 00 00) into RBSP
    uint8_t rbsp[256];
    size_t rbsp_len = 0u;
    int zeros = 0;
    for (size_t i = sps_start; i < sps_end && rbsp_len < sizeof rbsp; i++) {
        uint8_t b = buf[i];
        if (zeros == 2 && b == 3u) {
            zeros = 0;
            continue;
        }
        rbsp[rbsp_len++] = b;
        zeros = (b == 0u) ? (zeros + 1) : 0;
    }
    if (rbsp_len < 4u) return false;

    uint8_t profile_idc = rbsp[0];
    uint8_t level_idc   = rbsp[2];
    H264BitReader br = { rbsp + 3u, (rbsp_len - 3u) * 8u, 0u, false };

    (void)h264_br_read_ue(&br); // seq_parameter_set_id
    uint32_t chroma_format_idc = 1u;
    if (profile_idc == 100u || profile_idc == 110u || profile_idc == 122u ||
        profile_idc == 244u || profile_idc == 44u  || profile_idc == 83u  ||
        profile_idc == 86u  || profile_idc == 118u || profile_idc == 128u ||
        profile_idc == 138u || profile_idc == 139u || profile_idc == 134u ||
        profile_idc == 135u) {
        chroma_format_idc = h264_br_read_ue(&br);
        if (chroma_format_idc == 3u) (void)h264_br_read_bits(&br, 1); // separate_colour_plane_flag
        (void)h264_br_read_ue(&br); // bit_depth_luma_minus8
        (void)h264_br_read_ue(&br); // bit_depth_chroma_minus8
        (void)h264_br_read_bits(&br, 1); // qpprime_y_zero_transform_bypass_flag
        if (h264_br_read_bits(&br, 1) != 0u) { // seq_scaling_matrix_present_flag
            int nlists = (chroma_format_idc != 3u) ? 8 : 12;
            for (int i = 0; i < nlists && !br.err; i++) {
                if (h264_br_read_bits(&br, 1) != 0u) {
                    h264_skip_scaling_list(&br, i < 6 ? 16 : 64);
                }
            }
        }
    }
    (void)h264_br_read_ue(&br); // log2_max_frame_num_minus4
    uint32_t poc_type = h264_br_read_ue(&br);
    if (poc_type == 0u) {
        (void)h264_br_read_ue(&br); // log2_max_pic_order_cnt_lsb_minus4
    } else if (poc_type == 1u) {
        (void)h264_br_read_bits(&br, 1); // delta_pic_order_always_zero_flag
        (void)h264_br_read_se(&br);      // offset_for_non_ref_pic
        (void)h264_br_read_se(&br);      // offset_for_top_to_bottom_field
        uint32_t ncycle = h264_br_read_ue(&br);
        if (ncycle > 256u) return false;
        for (uint32_t i = 0u; i < ncycle && !br.err; i++) (void)h264_br_read_se(&br);
    } else if (poc_type != 2u) {
        return false;
    }
    uint32_t max_ref_frames = h264_br_read_ue(&br); // max_num_ref_frames
    (void)h264_br_read_bits(&br, 1); // gaps_in_frame_num_value_allowed_flag
    uint32_t w_mbs = h264_br_read_ue(&br) + 1u;
    uint32_t h_map = h264_br_read_ue(&br) + 1u;
    uint32_t frame_mbs_only = h264_br_read_bits(&br, 1);
    if (!frame_mbs_only) (void)h264_br_read_bits(&br, 1); // mb_adaptive_frame_field_flag
    (void)h264_br_read_bits(&br, 1); // direct_8x8_inference_flag
    uint32_t crop_l = 0u, crop_r = 0u, crop_t = 0u, crop_b = 0u;
    if (h264_br_read_bits(&br, 1) != 0u) { // frame_cropping_flag
        crop_l = h264_br_read_ue(&br);
        crop_r = h264_br_read_ue(&br);
        crop_t = h264_br_read_ue(&br);
        crop_b = h264_br_read_ue(&br);
    }
    if (br.err) return false;

    // Parse optional VUI parameters to extract max_dec_frame_buffering
    uint32_t max_dec_frame_buf = (poc_type == 2u) ? max_ref_frames : 16u;
    if (br.bit_pos < br.size_bits && h264_br_read_bits(&br, 1) != 0u) { // vui_parameters_present_flag
        if (h264_br_read_bits(&br, 1) != 0u) { // aspect_ratio_info_present_flag
            uint32_t ar_idc = h264_br_read_bits(&br, 8);
            if (ar_idc == 255u) { // Extended_SAR
                (void)h264_br_read_bits(&br, 16);
                (void)h264_br_read_bits(&br, 16);
            }
        }
        if (h264_br_read_bits(&br, 1) != 0u) { // overscan_info_present_flag
            (void)h264_br_read_bits(&br, 1);
        }
        if (h264_br_read_bits(&br, 1) != 0u) { // video_signal_type_present_flag
            (void)h264_br_read_bits(&br, 3);
            (void)h264_br_read_bits(&br, 1);
            if (h264_br_read_bits(&br, 1) != 0u) { // colour_description_present_flag
                (void)h264_br_read_bits(&br, 8);
                (void)h264_br_read_bits(&br, 8);
                (void)h264_br_read_bits(&br, 8);
            }
        }
        if (h264_br_read_bits(&br, 1) != 0u) { // chroma_loc_info_present_flag
            (void)h264_br_read_ue(&br);
            (void)h264_br_read_ue(&br);
        }
        if (h264_br_read_bits(&br, 1) != 0u) { // timing_info_present_flag
            (void)h264_br_read_bits(&br, 32);
            (void)h264_br_read_bits(&br, 32);
            (void)h264_br_read_bits(&br, 1);
        }
        uint32_t nal_hrd = h264_br_read_bits(&br, 1);
        if (nal_hrd != 0u) h264_skip_hrd_parameters(&br);
        uint32_t vcl_hrd = h264_br_read_bits(&br, 1);
        if (vcl_hrd != 0u) h264_skip_hrd_parameters(&br);
        if (nal_hrd != 0u || vcl_hrd != 0u) {
            (void)h264_br_read_bits(&br, 1); // low_delay_hrd_flag
        }
        (void)h264_br_read_bits(&br, 1); // pic_struct_present_flag
        if (!br.err && h264_br_read_bits(&br, 1) != 0u) { // bitstream_restriction_flag
            (void)h264_br_read_bits(&br, 1); // motion_vectors_over_pic_boundaries_flag
            (void)h264_br_read_ue(&br);      // max_bytes_per_pic_denom
            (void)h264_br_read_ue(&br);      // max_bits_per_mb_denom
            (void)h264_br_read_ue(&br);      // log2_max_mv_length_horizontal
            (void)h264_br_read_ue(&br);      // log2_max_mv_length_vertical
            (void)h264_br_read_ue(&br);      // max_num_reorder_frames
            uint32_t dec_buf = h264_br_read_ue(&br); // max_dec_frame_buffering
            if (!br.err) {
                max_dec_frame_buf = dec_buf;
            }
        }
    }

    uint32_t sub_w = (chroma_format_idc == 1u || chroma_format_idc == 2u) ? 2u : 1u;
    uint32_t sub_h = (chroma_format_idc == 1u) ? 2u : 1u;
    uint32_t crop_ux = (chroma_format_idc == 0u) ? 1u : sub_w;
    uint32_t crop_uy = ((chroma_format_idc == 0u) ? 1u : sub_h) * (2u - frame_mbs_only);
    int32_t raw_w = (int32_t)(w_mbs * 16u);
    int32_t raw_h = (int32_t)((2u - frame_mbs_only) * h_map * 16u);
    int32_t w = raw_w - (int32_t)((crop_l + crop_r) * crop_ux);
    int32_t h = raw_h - (int32_t)((crop_t + crop_b) * crop_uy);
    if (profile_idc < 66u || level_idc < 10u || w < 64 || w > 1920 || h < 64 || h > 1088) {
        return false;
    }
    if (out_profile)           *out_profile = profile_idc;
    if (out_level)             *out_level = level_idc;
    if (out_w)                 *out_w = w;
    if (out_h)                 *out_h = h;
    if (out_max_ref_frames)    *out_max_ref_frames = max_ref_frames;
    if (out_max_dec_frame_buf) *out_max_dec_frame_buf = max_dec_frame_buf;
    return true;
}

// Patch SPS level_idc byte (nal[3]) in-place on every SPS NAL unit (type 7) inside an Annex-B AU.
// Safe against H.264 00 00 03 emulation prevention: nal[1] is profile_idc (>= 66 != 0) and
// target_level (31 = 0x1F) > 3, so patching nal[3] (e.g. 0x28 -> 0x1F) never creates or alters 00 00 0x.
static uint32_t h264_patch_sps_level_inplace(uint8_t *buf, size_t len, uint8_t target_level) {
    if (!buf || len < 7u || target_level <= 3u) return 0u;
    uint32_t patched = 0u;
    for (size_t i = 0u; i + 4u < len; ) {
        size_t sc_len = 0u;
        if (buf[i] == 0u && buf[i + 1u] == 0u && buf[i + 2u] == 1u) sc_len = 3u;
        else if (buf[i] == 0u && buf[i + 1u] == 0u && buf[i + 2u] == 0u && buf[i + 3u] == 1u) sc_len = 4u;
        if (sc_len) {
            size_t nal_off = i + sc_len;
            if (nal_off < len) {
                uint8_t *nal = buf + nal_off;
                if ((nal[0] & 0x1Fu) == 7u && nal_off + 4u <= len) {
                    if (nal[1] != 0u && nal[3] > target_level && nal[3] != 3u) {
                        nal[3] = target_level;
                        patched++;
                    }
                    i = nal_off + 4u;
                    continue;
                }
                i = nal_off + 1u;
                continue;
            }
            break;
        }
        i++;
    }
    return patched;
}

#define MAX_EXTRACTORS 8
static WiiuExtractor g_extractors[MAX_EXTRACTORS];
static uint64_t      g_ext_vt_ga;

static WiiuExtractor *ext_from_self(uint64_t self_ga) {
    if (!self_ga) return NULL;
    uint32_t id = g_ld32(self_ga + 8);
    if (id >= 1 && id <= MAX_EXTRACTORS && g_extractors[id - 1].used) {
        return &g_extractors[id - 1];
    }
    return NULL;
}

static bool ext_user_requested_skip(WiiuExtractor *ex) {
    const uint64_t mask = (1ull << 0) | (1ull << 10); // A or Plus
    uint64_t cur = wiiu_input_buttons_now() & mask;
    if (!ex) return false;
    if (!ex->skip_armed) {
        // Wait until A/Plus is released at least once and frame >= 60 (~2.0s) before arming skip
        // so Skip can never fire while cOpeningMovie's scene-entry fade-in is still active.
        if (cur == 0 && ex->frame_index >= 60u) ex->skip_armed = true;
        ex->prev_skip_btns = cur;
        return false;
    }
    uint64_t rising = cur & ~ex->prev_skip_btns;
    ex->prev_skip_btns = cur;
    return rising != 0;
}

static const char *ext_ring_pool_name(uint8_t pool) {
    switch (pool) {
    case 1u: return "mem1";
    case 2u: return "mem2_rt";
    case 3u: return "mem2_exp";
    default: return "libc";
    }
}

static uint8_t *ext_alloc_ring_buf(WiiuExtractor *ex) {
    uint8_t *ring = NULL;
    ex->ring_pool = 0u;
#ifdef __WIIU__
    // Tier 1: coalescing MEM2 RT ExpHeap (100% IOS-FS DMA-safe, zero bounce!)
    ring = (uint8_t *)wiiu_mem2_rt_alloc(MOVIE_RING_CAP, 64u);
    if (ring) {
        ex->ring_pool = 2u;
        return ring;
    }
    // Tier 2: MEM1 eDRAM (15+ MiB free once pinned depth RTs unpin; uses 32 KiB MEM2 bounce on fread)
    ring = (uint8_t *)wiiu_mem1_alloc(MOVIE_RING_CAP, 64u);
    if (ring) {
        ex->ring_pool = 1u;
        return ring;
    }
    // Tier 3: general MEM2 default ExpHeap (reject movie_slab spill so H264DEC slab reaches live=0!)
    ring = (uint8_t *)wiiu_mem2_alloc(MOVIE_RING_CAP, 64u);
    if (ring && wiiu_mem2_movie_owns(ring)) {
        wiiu_mem2_free(ring);
        ring = NULL;
    }
    if (ring) {
        ex->ring_pool = 3u;
        return ring;
    }
#endif
    // Tier 4: libc malloc
    ring = (uint8_t *)malloc(MOVIE_RING_CAP);
    if (ring) {
        ex->ring_pool = 0u;
        return ring;
    }
    return NULL;
}

static void ext_free_ring_buf(WiiuExtractor *ex) {
    if (!ex || !ex->ring_buf) {
        if (ex) ex->ring_pool = 0u;
        return;
    }
#ifdef __WIIU__
    switch (ex->ring_pool) {
    case 1u: wiiu_mem1_free(ex->ring_buf);    break;
    case 2u: wiiu_mem2_rt_free(ex->ring_buf); break;
    case 3u: wiiu_mem2_free(ex->ring_buf);    break;
    default: free(ex->ring_buf);              break;
    }
#else
    free(ex->ring_buf);
#endif
    ex->ring_buf  = NULL;
    ex->ring_pool = 0u;
}

static void ext_refill_ring(WiiuExtractor *ex) {
    if (!ex || !ex->fp || !ex->ring_buf || ex->file_eof) return;
    if (ex->ring_pos > 0) {
        size_t rem = ex->ring_len - ex->ring_pos;
        if (rem > 0) memmove(ex->ring_buf, ex->ring_buf + ex->ring_pos, rem);
        ex->ring_len = rem;
        ex->ring_pos = 0;
    }
    size_t space = MOVIE_RING_CAP - ex->ring_len;
    if (space == 0) return;
    if (ex->stream_pos >= ex->stream_size) {
        ex->file_eof = true;
        return;
    }
    uint64_t left = ex->stream_size - ex->stream_pos;
    size_t want = (left < (uint64_t)space) ? (size_t)left : space;
    size_t got = 0u;
#ifdef __WIIU__
    if (ex->ring_pool == 1u) {
        // Cafe OS FSAReadFile IOS-FS DMA cannot target MEM1 (0xF4000000); read via
        // 32 KiB 64B-aligned static .bss (MEM2) bounce buffer.
        static uint8_t s_ring_io_bounce[32768] __attribute__((aligned(64)));
        while (got < want) {
            size_t chunk = want - got;
            if (chunk > sizeof(s_ring_io_bounce)) chunk = sizeof(s_ring_io_bounce);
            size_t n = fread(s_ring_io_bounce, 1, chunk, ex->fp);
            if (n == 0u) break;
            memcpy(ex->ring_buf + ex->ring_len + got, s_ring_io_bounce, n);
            got += n;
            if (n < chunk) break;
        }
    } else
#endif
    {
        got = fread(ex->ring_buf + ex->ring_len, 1, want, ex->fp);
    }
    ex->ring_len += got;
    ex->stream_pos += (uint64_t)got;
    if (got < want || ex->stream_pos >= ex->stream_size) ex->file_eof = true;
}

static bool ext_attach_stream(WiiuExtractor *ex, FILE *f, uint64_t base_off, uint64_t sz) {
    setvbuf(f, NULL, _IONBF, 0);
    if (fseeko(f, (off_t)base_off, SEEK_SET) != 0) return false;
    ext_free_ring_buf(ex);
    uint8_t *ring = ext_alloc_ring_buf(ex);
#ifdef __WIIU__
    if (!ring) {
        bool movie_prep_active = false;
        if (!ex->mem2_prepared && !wiiu_mem2_movie_is_draining()) {
            wiiu_mem2_prepare_for_movie();
            movie_prep_active = true;
        }
        ring = ext_alloc_ring_buf(ex);
        if (!ring) {
            if (movie_prep_active) {
                wiiu_mem2_finish_movie();
            }
        } else if (movie_prep_active) {
            ex->mem2_prepared = true;
        }
    }
#endif
    if (!ring) {
        acnh_anomaly_report(FDR_MOVIE_OOM_EOS, FDR_SEV_WARN, ANOM_MOVIE_FALLBACK_EOS,
                            0x45585452u, MOVIE_RING_CAP, sz, false);
        LOG("[movie] OOM allocating %u KiB H.264 ring buffer — graceful EOF to title screen\n",
            (unsigned)(MOVIE_RING_CAP >> 10));
        return false;
    }
    LOG("[movie] H.264 ring buffer %u KiB ready (pool=%s)\n",
        (unsigned)(MOVIE_RING_CAP >> 10), ext_ring_pool_name(ex->ring_pool));
    ex->fp = f;
    ex->stream_base_off = base_off;
    ex->stream_size = sz;
    ex->stream_pos = 0;
    ex->ring_buf = ring;
    ex->ring_len = 0;
    ex->ring_pos = 0;
    ex->file_eof = false;
    ex->eos = false;
    ext_refill_ring(ex);

    uint8_t prof = 77u, lvl = 40u;
    int32_t sps_w = 1280, sps_h = 720;
    uint32_t max_ref = 16u, max_dec_buf = 16u;
    if (h264_parse_sps_from_annexb(ex->ring_buf, ex->ring_len, &prof, &lvl, &sps_w, &sps_h,
                                   &max_ref, &max_dec_buf)) {
        ex->sps_profile           = prof;
        ex->sps_level             = lvl;
        ex->sps_max_ref_frames    = max_ref;
        ex->sps_max_dec_frame_buf = max_dec_buf;
        ex->width                 = sps_w;
        ex->height                = sps_h;
    }
    return true;
}

static void ext_try_open_h264(WiiuExtractor *ex) {
    static const char *const kCandidates[] = {
        "/vol/content/romfs_wiiu/Movie/OpeningMovie.h264",
        "/vol/content/Movie/OpeningMovie.h264",
        "romfs_wiiu/Movie/OpeningMovie.h264",
        "Movie/OpeningMovie.h264",
        NULL
    };
    ex->width = 1280;
    ex->height = 720;
    ex->sps_profile = 77u;
    ex->sps_level = 40u;
    ex->sps_max_ref_frames = 16u;
    ex->sps_max_dec_frame_buf = 16u;
    ex->stream_base_off = 0;
    ex->stream_size = 0;
    ex->stream_pos = 0;
    ex->eos = true;
    ex->skip_armed = false;
    ex->prev_skip_btns = wiiu_input_buttons_now();

    // 1. Loose override file (dev / SD override)
    for (int i = 0; kCandidates[i]; i++) {
        FILE *f = fopen(kCandidates[i], "rb");
        if (!f) continue;
        if (fseeko(f, 0, SEEK_END) == 0) {
            off_t sz = ftello(f);
            if (sz > 16) {
                if (ext_attach_stream(ex, f, 0ull, (uint64_t)sz)) {
                    LOG("[movie] streaming H.264 %s (%llu bytes, 512 KiB ring, profile=%u level=%u %dx%d)\n",
                        kCandidates[i], (unsigned long long)sz,
                        (unsigned)ex->sps_profile, (unsigned)ex->sps_level,
                        ex->width, ex->height);
                    return;
                }
            }
        }
        fclose(f);
    }

    // 2. Direct RAW stream inside WRFX v2 romfs_*.pak container (zero loose files on retail SD!)
    char pak_path[600];
    uint32_t pak_off = 0u, pak_sz = 0u;
    if (fs_rom_locate_raw("Movie/OpeningMovie.h264", pak_path, sizeof pak_path, &pak_off, &pak_sz) &&
        pak_sz > 16u) {
        FILE *f = fopen(pak_path, "rb");
        if (f) {
            if (ext_attach_stream(ex, f, (uint64_t)pak_off, (uint64_t)pak_sz)) {
                LOG("[movie] opened %s from pak=%s off=0x%x size=%u "
                    "(profile=%u level=%u %dx%d refs=%u dec_buf=%u)\n",
                    "Movie/OpeningMovie.h264", pak_path, (unsigned)pak_off, (unsigned)pak_sz,
                    (unsigned)ex->sps_profile, (unsigned)ex->sps_level,
                    ex->width, ex->height,
                    (unsigned)ex->sps_max_ref_frames, (unsigned)ex->sps_max_dec_frame_buf);
                return;
            }
            fclose(f);
        }
    }

    LOG("[movie] OpeningMovie.h264 not present — graceful EOF to title screen\n");
}

// Find next Annex-B access unit boundary (start code 00 00 01 or 00 00 00 01 for VCL/AUD/SPS)
static size_t find_next_au(const uint8_t *buf, size_t len, size_t pos) {
    bool seen_vcl = false;
    size_t i = pos;
    while (i + 4 < len) {
        size_t sc_len = 0;
        if (buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1) sc_len = 3;
        else if (buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 0 && buf[i + 3] == 1) sc_len = 4;
        if (sc_len) {
            uint8_t nalu = buf[i + sc_len] & 0x1Fu;
            if (i > pos && seen_vcl && (nalu == 1 || nalu == 5 || nalu == 7 || nalu == 9)) {
                return i;
            }
            if (nalu == 1 || nalu == 5) seen_vcl = true;
            i += sc_len + 1;
            continue;
        }
        i++;
    }
    return len;
}

static void ext_dtor(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    if (ex) {
#ifdef __WIIU__
        bool need_finish = ex->mem2_prepared;
        ex->mem2_prepared = false;
#endif
        ext_free_ring_buf(ex);
        if (ex->fp) fclose(ex->fp);
        memset(ex, 0, sizeof *ex);
        g_st32(c->x[0] + 8, 0);
#ifdef __WIIU__
        if (need_finish) {
            wiiu_mem2_finish_movie();
        }
#endif
    }
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_dtor_del(Cpu *c) {
    uint64_t self = c->x[0];
    ext_dtor(c);
    uint64_t del_fn = guest_sym("_ZdlPv");
    if (del_fn && self) {
        c->x[0] = self;
        guest_call(c, del_fn);
    }
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_set_source(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    if (ex && !ex->fp) ext_try_open_h264(ex);
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_get_track_count(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    // Always expose 1 video track even when OpeningMovie.h264 is absent so MovieMgr
    // configures the Decoder and receives a clean EndOfStream instead of hanging forever!
    int32_t cnt = ex ? 1 : 0;
    if (c->x[1]) g_st32(c->x[1], (uint32_t)cnt);
    LOG("[movie] Extractor::GetTrackCount -> %d (has_fp=%d)\n", (int)cnt, (ex && ex->fp) ? 1 : 0);
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_get_track_cfg(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    uint64_t md_ga = c->x[2];
    if (!ex || !md_ga) {
        c->x[0] = MOVIE_STATUS_ERR;
        return;
    }
    md_set_str_host(md_ga, "mime", "video/avc");
    md_set_int32_host(md_ga, "width", ex->width);
    md_set_int32_host(md_ga, "height", ex->height);
    md_set_int32_host(md_ga, "frame-rate", 30);
    md_set_int32_host(md_ga, "max-input-size", 262144);
    md_set_int64_host(md_ga, "durationUs", 65303000ll);
    md_set_int32_host(md_ga, "wiiu-has-h264", ex->fp ? 1 : 0);
    md_set_int32_host(md_ga, "wiiu-sps-profile", ex->sps_profile ? (int32_t)ex->sps_profile : 77);
    md_set_int32_host(md_ga, "wiiu-sps-level", ex->sps_level ? (int32_t)ex->sps_level : 40);
    md_set_int32_host(md_ga, "wiiu-sps-max-ref", (int32_t)ex->sps_max_ref_frames);
    md_set_int32_host(md_ga, "wiiu-sps-max-dec-buf", (int32_t)ex->sps_max_dec_frame_buf);
    md_set_rect_host(md_ga, "crop", 0, 0, ex->width - 1, ex->height - 1);
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_select_track(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    if (ex) {
        ex->selected = true;
        if (!ex->fp) {
            ex->eos = false;
            ex->frame_index = 0;
            ex->sample_time_us = 0;
        }
    }
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_unselect_track(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    if (ex) ex->selected = false;
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_seek_to(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    if (ex) {
        if (ex->fp) {
            fseeko(ex->fp, (off_t)ex->stream_base_off, SEEK_SET);
            ex->stream_pos = 0;
            ex->ring_len = 0;
            ex->ring_pos = 0;
            ex->file_eof = (ex->stream_size == 0);
            ext_refill_ring(ex);
            ex->eos = false;
        } else {
            ex->eos = false;
        }
        ex->frame_index = 0;
        ex->sample_time_us = 0;
    }
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_get_track_idx(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    if (c->x[1]) g_st64(c->x[1], 0);
    c->x[0] = (ex && !ex->eos) ? MOVIE_STATUS_OK : MOVIE_STATUS_EOS;
}
static void ext_read(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    uint64_t buf_ga = c->x[1];
    if (!ex || !buf_ga) {
        c->x[0] = MOVIE_STATUS_ERR;
        return;
    }
    // Absent OpeningMovie.h264: emit 60 dummy frames (paced at 30 fps = 2.0s), then clean EndOfStream!
    if (!ex->fp) {
        if (ex->eos || ex->frame_index >= 60u) {
            ex->eos = true;
            g_st32(buf_ga + 0x04, 0);
            c->x[0] = MOVIE_STATUS_EOS;
            return;
        }
        uint64_t base = g_ld64(buf_ga + 0x28);
        uint64_t cap  = g_ld64(buf_ga + 0x18);
        if (base && cap >= 4u) {
            static const uint8_t dummy_au[4] = { 0, 0, 0, 1 };
            g_write(base, dummy_au, 4);
            g_st32(buf_ga + 0x00, 0);
            g_st32(buf_ga + 0x04, 4u);
            ex->sample_time_us = (int64_t)ex->frame_index * 33333ll;
            c->x[0] = MOVIE_STATUS_OK;
            return;
        }
        ex->eos = true;
        g_st32(buf_ga + 0x04, 0);
        c->x[0] = MOVIE_STATUS_EOS;
        return;
    }
    if (ex->eos || !ex->ring_buf || ext_user_requested_skip(ex)) {
        ex->eos = true;
        g_st32(buf_ga + 0x04, 0);
        c->x[0] = MOVIE_STATUS_EOS; // EndOfStream
        return;
    }
    if (ex->ring_len - ex->ring_pos < (MOVIE_RING_CAP / 2u) && !ex->file_eof) {
        ext_refill_ring(ex);
    }
    if (ex->ring_pos >= ex->ring_len) {
        ex->eos = true;
        g_st32(buf_ga + 0x04, 0);
        c->x[0] = MOVIE_STATUS_EOS;
        return;
    }
    size_t next = find_next_au(ex->ring_buf, ex->ring_len, ex->ring_pos);
    size_t n = next - ex->ring_pos;
    uint64_t base = g_ld64(buf_ga + 0x28);
    uint64_t cap  = g_ld64(buf_ga + 0x18);
    if (!base || n > cap) {
        if (cap && base) n = (size_t)cap;
        else { c->x[0] = MOVIE_STATUS_ERR; return; }
    }
    g_write(base, ex->ring_buf + ex->ring_pos, n);
    g_st32(buf_ga + 0x00, 0);
    g_st32(buf_ga + 0x04, (uint32_t)n);
    ex->sample_time_us = (int64_t)ex->frame_index * 33333ll;
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_advance(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    if (!ex) { c->x[0] = MOVIE_STATUS_ERR; return; }
    if (!ex->fp) {
        ex->frame_index++;
        if (ex->frame_index >= 60u) {
            ex->eos = true;
            c->x[0] = MOVIE_STATUS_EOS;
        } else {
            c->x[0] = MOVIE_STATUS_OK;
        }
        return;
    }
    if (ex->eos || !ex->ring_buf || ext_user_requested_skip(ex)) {
        ex->eos = true;
        c->x[0] = MOVIE_STATUS_EOS;
        return;
    }
    ex->ring_pos = find_next_au(ex->ring_buf, ex->ring_len, ex->ring_pos);
    ex->frame_index++;
    if (ex->ring_len - ex->ring_pos < (MOVIE_RING_CAP / 2u) && !ex->file_eof) {
        ext_refill_ring(ex);
    }
    if (ex->ring_pos >= ex->ring_len && ex->file_eof) {
        ex->eos = true;
        c->x[0] = MOVIE_STATUS_EOS;
        return;
    }
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_get_sample_time(Cpu *c) {
    WiiuExtractor *ex = ext_from_self(c->x[0]);
    if (c->x[1]) g_st64(c->x[1], ex ? (uint64_t)ex->sample_time_us : 0);
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_get_sample_meta(Cpu *c) {
    // Flag sample 0 as keyframe (is-sync-frame = 1)
    if (c->x[1]) {
        md_set_int32_host(c->x[1], "is-sync-frame", 1);
    }
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_get_buffered_range(Cpu *c) {
    // Always report > 5,000,000 us even when !ex->fp so MovieMgr::calc always transitions state 3 -> 4 -> 5.
    if (c->x[1]) g_st64(c->x[1], 0);
    if (c->x[2]) g_st64(c->x[2], 65303000ull);
    c->x[0] = MOVIE_STATUS_OK;
}
static void ext_ok(Cpu *c) { c->x[0] = MOVIE_STATUS_OK; }

static void ext_construct(Cpu *c) {
    if (!g_ext_vt_ga) {
        // Exact _ZTVN5movie9ExtractorE slot order verified from ACNH subsdk0:
        //  0: ~Extractor(D2), 1: ~Extractor(D0),
        //  2: SetDataSource(const char*), 3: SetDataSource(const void*, int),
        //  4: GetTrackCount(int*), 5: GetTrackConfiguration(int, MediaData*),
        //  6: SelectTrack(int), 7: UnselectTrack(int), 8: SeekTo(int64_t),
        //  9: GetTrackIndexForAvailableData(size_t*), 10: Read(Buffer*),
        // 11: Advance(), 12: GetSampleTime(int64_t*),
        // 13: GetSampleMetaData(MediaData*), 14: GetBufferedRange(int64_t*, int64_t*),
        // 15: SetDataSource(ClientStreamReader*, const char*)
        static const HostFn vt[18] = {
            ext_dtor, ext_dtor_del, ext_set_source, ext_set_source,
            ext_get_track_count, ext_get_track_cfg, ext_select_track, ext_unselect_track,
            ext_seek_to, ext_get_track_idx, ext_read, ext_advance, ext_get_sample_time,
            ext_get_sample_meta, ext_get_buffered_range, ext_set_source, ext_ok, ext_ok
        };
        g_ext_vt_ga = hle_try_alloc_guest(24 * 8, 0ull);
        if (g_ext_vt_ga) {
            for (int i = 0; i < 18; i++) {
                char nm[48];
                snprintf(nm, sizeof nm, "<movie::Extractor#%d>", i);
                g_st64(g_ext_vt_ga + (uint64_t)i * 8u, hle_register(nm, vt[i]));
            }
        } else {
            acnh_anomaly_report(FDR_MOVIE_OOM_EOS, FDR_SEV_ERROR, ANOM_MOVIE_FALLBACK_EOS,
                                0x45585456u, 24u * 8u, c->x[0], false);
            LOG("[movie] HLE_HEAP OOM allocating Extractor vtable — graceful EOS fallback\n");
        }
    }
    uint64_t self = c->x[0];
    uint32_t slot = 0;
    for (uint32_t i = 0; i < MAX_EXTRACTORS; i++) {
        if (!g_extractors[i].used) {
            memset(&g_extractors[i], 0, sizeof g_extractors[i]);
            g_extractors[i].used = true;
            g_extractors[i].eos = true;
            slot = i + 1;
            break;
        }
    }
    if (self) {
        g_st64(self + 0, g_ext_vt_ga);
        g_st32(self + 8, slot);
    }
}

// ============================================================================
// 4. movie::Decoder (Cafe OS hardware H.264 decoder via <h264/decode.h>)
// ============================================================================
// Keep DEC_NIN/DEC_NOUT compact and store NV12 frames in host MEM2 (freed on dtor)
// so movie playback NEVER exhausts the 3 MiB HLE_HEAP!
#define DEC_NIN  2
#define DEC_NOUT 2
#define MAX_DECODERS 4

typedef struct {
    int      idx;
    int64_t  time_us;
    uint32_t flags;
} DecReady;

typedef struct {
    bool      used;
    bool      stopped;
    bool      hw_open;
    bool      has_video;
    bool      format_sent;
    bool      force_eos;
    bool      patch_sps_level_31;
    uint32_t  hw_consec_errors;
    int32_t   width;
    int32_t   height;
    int32_t   stride;
    uint64_t  events_ptr;
    uint64_t  events[4];
    uint64_t  in_ga[DEC_NIN];
    uint32_t  in_cap;
    bool      in_busy[DEC_NIN];
    uint8_t  *out_host[DEC_NOUT];
    size_t    out_alloc_cap[DEC_NOUT];
    bool      out_host_from_slab[DEC_NOUT];
    bool      out_host_from_mem1[DEC_NOUT];
    bool      out_host_from_mem2_rt[DEC_NOUT];
    bool      out_host_from_mem2_exp[DEC_NOUT];
    void     *movie_slab_base;
    size_t    movie_slab_size;
    size_t    movie_slab_used;
    uint32_t  out_cap;
    uint32_t  out_size[DEC_NOUT];
    bool      out_busy[DEC_NOUT];
    DecReady  ready[DEC_NOUT];
    int       nready;
    WiiuMutex *lock;
    bool      pace_started;
    uint64_t  pace_start_ns;
    int64_t   pace_base_pts_us;
    uint64_t  start_ns;
    uint32_t  eos_dummy_frames;
#ifdef __WIIU__
    OSTime    out_gpu_ts[DEC_NOUT];
    bool      gpu_needs_close_drain;
    void     *h264_mem;
    uint32_t  h264_mem_sz;
    bool      h264_from_movie_slab;
    uint8_t  *hw_frame_buf; // 256-byte aligned NV12 decode target
    uint32_t  hw_frame_sz;
    bool      hw_frame_from_rt;
    bool      hw_frame_from_movie_slab;
    bool      mem2_movie_prepared;
    bool      hw_got_frame;
    bool      hw_submitted; // true only after >= 1 real H.264 AU was submitted to H264DECExecute
    int64_t   hw_last_pts;
#endif
} WiiuDecoder;

static uint64_t g_movie_shared_in_ga[DEC_NIN];
static uint32_t g_movie_shared_in_cap;

static WiiuDecoder g_decoders[MAX_DECODERS];
static uint64_t    g_dec_vt_ga;

static WiiuDecoder *dec_from_self(uint64_t self_ga) {
    if (!self_ga) return NULL;
    uint32_t id = g_ld32(self_ga + 8);
    if (id >= 1 && id <= MAX_DECODERS && g_decoders[id - 1].used) {
        return &g_decoders[id - 1];
    }
    return NULL;
}

static void dec_signal_guest_event(Cpu *c, WiiuDecoder *d, int which) {
    if (!d || d->stopped) return;
    uint64_t ev = d->events[which];
    if (d->events_ptr) {
        uint64_t cur = g_ld64(d->events_ptr + (uint64_t)which * 8u);
        if (cur >= GUEST_LO && cur < GUEST_HI && !(cur & 7u)) ev = cur;
    }
    if (!ev) return;
    uint64_t sig_fn = guest_sym("_ZN2nn2os11SignalEventEPNS0_9EventTypeE");
    if (!sig_fn) return;
    uint64_t saved[4];
    memcpy(saved, c->x, sizeof saved);
    c->x[0] = ev;
    guest_call(c, sig_fn);
    memcpy(c->x, saved, sizeof saved);
}

static void movie_fill_nv12_black(uint8_t *dst, uint32_t total_len, int32_t w, int32_t h) {
    if (!dst || total_len == 0u || w <= 0 || h <= 0) return;
    uint32_t y_bytes = (uint32_t)w * (uint32_t)h;
    uint32_t y_len = (y_bytes < total_len) ? y_bytes : total_len;
    uint32_t uv_len = total_len - y_len;
    memset(dst, 16, y_len);
    if (uv_len > 0u) memset(dst + y_len, 128, uv_len);
}

static void dec_emit_slot_nv12(WiiuDecoder *d, const uint8_t *src, int32_t w, int32_t h,
                               int32_t pitch, int32_t aligned_h, int64_t pts, uint32_t flags) {
    int slot = -1;
    for (int i = 0; i < DEC_NOUT; i++) {
        if (!d->out_busy[i]) { slot = i; break; }
    }
    if (slot < 0 || d->nready >= DEC_NOUT) return;
#ifdef __WIIU__
    // Zero-copy NV12 safety: never overwrite out_host[slot] while Latte GX2CopySurface is still reading it!
    if (d->out_host[slot] && d->out_gpu_ts[slot] > 0 &&
        GX2GetRetiredTimeStamp() < d->out_gpu_ts[slot]) {
        (void)gx2_wait_timestamp_bounded((uint64_t)d->out_gpu_ts[slot], 2000000000ULL, 0x47580030u);
    }
#endif
    uint32_t sz = 0;
    if (src && w > 0 && h > 0 && d->out_host[slot] && !(flags & MOVIE_EOS_FLAG)) {
        if (pitch < w) pitch = w;
        if (aligned_h < h) aligned_h = h;
        uint32_t tight_y = (uint32_t)w * (uint32_t)h;
        uint32_t tight_uv = (uint32_t)w * (uint32_t)(h / 2);
        uint32_t tight_total = tight_y + tight_uv;
        uint8_t *dst = d->out_host[slot];
        if (tight_total <= d->out_cap) {
            if (pitch == w && aligned_h == h) {
                memcpy(dst, src, tight_total);
            } else {
                // Tightly repack NV12 so stride == width and sliceHeight == height
                for (int32_t y = 0; y < h; y++) {
                    memcpy(dst + (size_t)y * (size_t)w,
                           src + (size_t)y * (size_t)pitch,
                           (size_t)w);
                }
                const uint8_t *src_uv = src + (size_t)pitch * (size_t)aligned_h;
                uint8_t *dst_uv = dst + tight_y;
                int32_t uv_h = h / 2;
                for (int32_t y = 0; y < uv_h; y++) {
                    memcpy(dst_uv + (size_t)y * (size_t)w,
                           src_uv + (size_t)y * (size_t)pitch,
                           (size_t)w);
                }
            }
            sz = tight_total;
        } else {
            uint32_t copy = tight_total < d->out_cap ? tight_total : d->out_cap;
            memcpy(dst, src, copy);
            sz = copy;
        }
    } else if (!src && !(flags & MOVIE_EOS_FLAG)) {
        // Emit NV12 black (Y=16, UV=128) rather than all-zeros (U=0, V=0 -> solid green).
        int32_t fw = (w > 0) ? w : d->width;
        int32_t fh = (h > 0) ? h : d->height;
        if (fw > 0 && fh > 0) {
            uint32_t tight_total = (uint32_t)fw * (uint32_t)fh + (uint32_t)fw * (uint32_t)(fh / 2);
            if (tight_total > d->out_cap) tight_total = d->out_cap;
            if (d->out_host[slot]) {
                movie_fill_nv12_black(d->out_host[slot], tight_total, fw, fh);
            }
            sz = tight_total;
        }
    }
#ifdef __WIIU__
    if (sz > 0u && d->out_host[slot]) {
        // Flush repacked NV12 bytes out of Espresso D-cache + release barrier BEFORE publishing
        // to ready[] so Core 0 zero-copy GX2CopySurface always reads committed DRAM bytes.
        DCFlushRange(d->out_host[slot], sz);
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
#endif
    d->out_busy[slot] = true;
    d->out_size[slot] = sz;
    d->ready[d->nready++] = (DecReady){slot, pts, flags};
}

static void dec_emit_slot(WiiuDecoder *d, const uint8_t *nv12, uint32_t nv12_sz, int64_t pts, uint32_t flags) {
    (void)nv12;
    (void)nv12_sz;
    dec_emit_slot_nv12(d, NULL, 0, 0, 0, 0, pts, flags);
}

static bool movie_try_start_audio(void) {
    static const char *const kPcmCandidates[] = {
        "/vol/content/romfs_wiiu/Movie/OpeningMovie.s16be.pcm",
        "/vol/content/Movie/OpeningMovie.s16be.pcm",
        "romfs_wiiu/Movie/OpeningMovie.s16be.pcm",
        "Movie/OpeningMovie.s16be.pcm",
        NULL
    };
    // 1. Loose override file (dev / SD override)
    for (int i = 0; kPcmCandidates[i]; i++) {
        FILE *f = fopen(kPcmCandidates[i], "rb");
        if (!f) continue;
        off_t sz = 0;
        if (fseeko(f, 0, SEEK_END) == 0) sz = ftello(f);
        fclose(f);
        if (sz >= 4) {
            if (audio_movie_pcm_start(kPcmCandidates[i], 0ull, (uint64_t)sz)) {
                return true;
            }
        }
    }
    // 2. Direct RAW stream inside WRFX v2 romfs_*.pak container
    char pak_path[600];
    uint32_t pak_off = 0u, pak_sz = 0u;
    if (fs_rom_locate_raw("Movie/OpeningMovie.s16be.pcm", pak_path, sizeof pak_path, &pak_off, &pak_sz) &&
        pak_sz >= 4u) {
        if (audio_movie_pcm_start(pak_path, (uint64_t)pak_off, (uint64_t)pak_sz)) {
            LOG("[movie] opened %s from pak=%s off=0x%x size=%u\n",
                "Movie/OpeningMovie.s16be.pcm", pak_path, (unsigned)pak_off, (unsigned)pak_sz);
            return true;
        }
    }
    LOG("[movie] OpeningMovie.s16be.pcm not present — using wall-clock video pacing\n");
    return false;
}

static void dec_gpu_drain_before_teardown(WiiuDecoder *d) {
#ifdef __WIIU__
    if (!d) return;
    bool need_drain = d->gpu_needs_close_drain || d->movie_slab_base != NULL || d->h264_from_movie_slab;
    for (int i = 0; i < DEC_NOUT; i++) {
        if (d->out_gpu_ts[i] > 0) need_drain = true;
    }
    if (need_drain) {
        gx2_movie_drain_on_owner();
        for (int i = 0; i < DEC_NOUT; i++) {
            d->out_gpu_ts[i] = 0;
        }
        d->gpu_needs_close_drain = false;
    }
#else
    (void)d;
#endif
}

static void dec_free_out_host(WiiuDecoder *d) {
    if (!d) return;
    // Mandatory GPU drain barrier BEFORE freeing out_host[] so Latte is 100% done reading
    // zero-copy NV12 buffers before any memory is returned or movie_slab dissolves.
    dec_gpu_drain_before_teardown(d);
    for (int i = 0; i < DEC_NOUT; i++) {
        if (d->out_host[i]) {
            if (d->out_host_from_slab[i]) {
                // Carved from movie_slab tail; released when the slab is released in dec_hw_close().
            } else if (d->out_host_from_mem1[i]) {
#ifdef __WIIU__
                wiiu_mem1_free(d->out_host[i]);
#else
                free(d->out_host[i]);
#endif
            } else if (d->out_host_from_mem2_rt[i]) {
#ifdef __WIIU__
                wiiu_mem2_rt_free(d->out_host[i]);
#else
                free(d->out_host[i]);
#endif
            } else if (d->out_host_from_mem2_exp[i]) {
#ifdef __WIIU__
                wiiu_mem2_free(d->out_host[i]);
#else
                free(d->out_host[i]);
#endif
            } else {
                free(d->out_host[i]);
            }
            d->out_host[i] = NULL;
        }
        d->out_alloc_cap[i] = 0u;
        d->out_host_from_slab[i] = false;
        d->out_host_from_mem1[i] = false;
        d->out_host_from_mem2_rt[i] = false;
        d->out_host_from_mem2_exp[i] = false;
#ifdef __WIIU__
        d->out_gpu_ts[i] = 0;
#endif
    }
}

#ifdef __WIIU__
static void *h264_alloc_unsegmented(uint32_t size) {
    void *held[8] = {0};
    int nheld = 0;
    void *res = NULL;
    for (int attempt = 0; attempt < 8; attempt++) {
        void *p = wiiu_mem2_alloc(size, 256u);
        if (!p) break;
        if (H264DECCheckMemSegmentation(p, size) == H264_ERROR_OK) {
            res = p;
            break;
        }
        held[nheld++] = p;
    }
    for (int i = 0; i < nheld; i++) wiiu_mem2_free(held[i]);
    return res;
}

static void *h264_alloc_unsegmented_rt(uint32_t size) {
    void *held[8] = {0};
    int nheld = 0;
    void *res = NULL;
    for (int attempt = 0; attempt < 8; attempt++) {
        void *p = wiiu_mem2_rt_alloc(size, 256u);
        if (!p) break;
        if (H264DECCheckMemSegmentation(p, size) == H264_ERROR_OK) {
            res = p;
            break;
        }
        held[nheld++] = p;
    }
    for (int i = 0; i < nheld; i++) wiiu_mem2_rt_free(held[i]);
    return res;
}

static void h264_output_callback(H264DecodeOutput *out) {
    if (!out || !out->userMemory || out->frameCount <= 0) return;
    WiiuDecoder *d = (WiiuDecoder *)out->userMemory;
    for (int32_t i = 0; i < out->frameCount; i++) {
        H264DecodeResult *r = out->decodeResults[i];
        if (!r || !r->framebuffer || r->status < 0) continue;
        int32_t w = r->width > 0 ? r->width : d->width;
        int32_t h = r->height > 0 ? r->height : d->height;
        int32_t pitch = r->nextLine > 0 ? r->nextLine : ((w + 255) & ~255);
        int32_t aligned_h = (h + 15) & ~15;
        static bool s_logged_first_frame = false;
        if (!s_logged_first_frame) {
            s_logged_first_frame = true;
            LOG("[movie] H264DEC first frame: w=%d h=%d nextLine=%d cropEnableFlag=%u status=%d\n",
                (int)w, (int)h, (int)r->nextLine, (unsigned)r->cropEnableFlag, (int)r->status);
        }
        uint32_t src_total = (uint32_t)(pitch * aligned_h) + (uint32_t)(pitch * (aligned_h / 2));
        DCInvalidateRange(r->framebuffer, src_total);
        d->width = w;
        d->height = h;
        d->stride = w; // Tightly repacked stride == width
        int64_t out_pts = (r->timestamp > 0.0 || d->hw_last_pts == 0)
                              ? (int64_t)r->timestamp
                              : d->hw_last_pts;
        dec_emit_slot_nv12(d, (const uint8_t *)r->framebuffer, w, h, pitch, aligned_h, out_pts, 0u);
        d->hw_got_frame = true;
    }
}

static void dec_hw_close(WiiuDecoder *d) {
    if (d->hw_open && d->h264_mem) {
        if (d->hw_submitted) H264DECFlush(d->h264_mem);
        H264DECEnd(d->h264_mem);
        H264DECClose(d->h264_mem);
    }
    d->hw_open = false;
    d->hw_submitted = false;
    d->patch_sps_level_31 = false;
    // Mandatory GPU drain barrier + clear/free out_host BEFORE releasing movie_slab
    // so Latte is 100% done reading movie_slab before dissolution.
    dec_gpu_drain_before_teardown(d);
    dec_free_out_host(d);
    bool had_hw = d->mem2_movie_prepared || d->h264_mem != NULL || d->hw_frame_buf != NULL;
    if (d->hw_frame_buf) {
        if (!d->hw_frame_from_movie_slab) {
            if (d->hw_frame_from_rt) wiiu_mem2_rt_free(d->hw_frame_buf);
            else wiiu_mem2_free(d->hw_frame_buf);
        }
        d->hw_frame_buf = NULL;
    }
    d->hw_frame_from_rt = false;
    d->hw_frame_from_movie_slab = false;
    d->hw_frame_sz = 0;
    if (d->h264_mem) {
        if (d->h264_from_movie_slab) wiiu_mem2_movie_release_slab(d->h264_mem);
        else wiiu_mem2_free(d->h264_mem);
        d->h264_mem = NULL;
    }
    d->h264_from_movie_slab = false;
    d->h264_mem_sz = 0;
    d->movie_slab_base = NULL;
    d->movie_slab_size = 0u;
    d->movie_slab_used = 0u;
    hle_nvn_release_nv12_scratch();
    if (had_hw) {
        d->mem2_movie_prepared = false;
        wiiu_mem2_finish_movie();
    }
}

static bool dec_hw_open(WiiuDecoder *d, int32_t profile, int32_t level, int32_t w, int32_t h,
                        uint32_t max_ref_frames, uint32_t max_dec_frame_buf) {
    d->hw_consec_errors = 0u;
    d->patch_sps_level_31 = false;
    if (profile != 66 && profile != 77 && profile != 100) profile = 77;
    if (level < 10 || level > 51) level = 40;

    int32_t orig_level = level;
    int32_t effective_level = orig_level;
    uint32_t mb_count = (uint32_t)((w + 15) / 16) * (uint32_t)((h + 15) / 16);
    if (orig_level > 31 && mb_count <= 3600u && max_ref_frames <= 5u && max_dec_frame_buf <= 5u) {
        effective_level = 31;
        d->patch_sps_level_31 = true;
        LOG("[movie] H264DEC Level-3.1 clamp active: orig_level=%d -> effective_level=31 "
            "(mbs=%u<=3600 refs=%u<=5 dec_buf=%u<=5)\n",
            orig_level, (unsigned)mb_count, (unsigned)max_ref_frames, (unsigned)max_dec_frame_buf);
    }

    uint32_t req = 0;
    if (H264DECMemoryRequirement(profile, effective_level, w, h, &req) != H264_ERROR_OK || req == 0) {
        LOG("[movie] H264DECMemoryRequirement failed for profile=%d level=%d %dx%d\n",
            profile, effective_level, w, h);
        dec_hw_close(d);
        return false;
    }
    size_t sbrk_tail = 0u, fordblks = 0u, exp_free = 0u;
    wiiu_mem2_free_breakdown(&sbrk_tail, &fordblks, &exp_free);
    LOG("[movie] H264DEC req=%u KiB (profile=%u level=%u orig=%u %ux%u) "
        "mem1_free=%u KiB mem2_rt_free=%u KiB mem2_free=%u KiB "
        "(sbrk_tail=%u KiB fordblks=%u KiB exp_free=%u KiB)\n",
        (unsigned)(req >> 10), (unsigned)profile, (unsigned)effective_level, (unsigned)orig_level,
        (unsigned)w, (unsigned)h,
        (unsigned)(wiiu_mem1_free_bytes() >> 10),
        (unsigned)(wiiu_mem2_rt_free_bytes() >> 10),
        (unsigned)(wiiu_mem2_free_bytes() >> 10),
        (unsigned)(sbrk_tail >> 10),
        (unsigned)(fordblks >> 10),
        (unsigned)(exp_free >> 10));

    int32_t hw_pitch = (w + 255) & ~255;
    d->hw_frame_sz = (uint32_t)(hw_pitch * ((h + 15) & ~15) * 3 / 2);
    d->h264_mem = NULL;
    d->h264_mem_sz = req;
    d->h264_from_movie_slab = false;
    d->hw_frame_buf = NULL;
    d->hw_frame_from_rt = false;
    d->hw_frame_from_movie_slab = false;

    d->movie_slab_base = NULL;
    d->movie_slab_size = 0u;
    d->movie_slab_used = 0u;

    size_t slab_sz = 0u;
    void *slab = wiiu_mem2_movie_acquire_slab((size_t)req, &slab_sz);
    if (slab != NULL && H264DECCheckMemSegmentation(slab, req) != H264_ERROR_OK) {
        wiiu_mem2_movie_release_slab(slab);
        slab = NULL;
        slab_sz = 0u;
    }
    if (slab != NULL) {
        d->h264_mem = slab;
        d->h264_from_movie_slab = true;
        size_t req_aligned = ((size_t)req + 4095u) & ~(size_t)4095u;
        d->movie_slab_base = slab;
        d->movie_slab_size = slab_sz;
        d->movie_slab_used = (req_aligned <= slab_sz) ? req_aligned : slab_sz;
        size_t hw_frame_aligned = ((size_t)d->hw_frame_sz + 4095u) & ~(size_t)4095u;
        if (d->movie_slab_used <= slab_sz && (size_t)d->hw_frame_sz <= slab_sz - d->movie_slab_used) {
            uint8_t *cand_frame = (uint8_t *)slab + d->movie_slab_used;
            if (H264DECCheckMemSegmentation(cand_frame, d->hw_frame_sz) == H264_ERROR_OK) {
                d->hw_frame_buf = cand_frame;
                d->hw_frame_from_movie_slab = true;
                d->movie_slab_used += (hw_frame_aligned <= slab_sz - d->movie_slab_used)
                                          ? hw_frame_aligned
                                          : (slab_sz - d->movie_slab_used);
            }
        }
        LOG("[movie] acquired contiguous movie_slab (%zu KiB, req=%zu KiB, frame_in_slab=%d, tail_free=%zu KiB)\n",
            slab_sz >> 10, (size_t)req >> 10, d->hw_frame_from_movie_slab ? 1 : 0,
            (slab_sz > d->movie_slab_used ? (slab_sz - d->movie_slab_used) : 0u) >> 10);
    } else {
        d->h264_mem = h264_alloc_unsegmented(req);
    }

    if (!d->hw_frame_buf && d->h264_mem) {
        d->hw_frame_buf = (uint8_t *)h264_alloc_unsegmented(d->hw_frame_sz);
        if (!d->hw_frame_buf) {
            d->hw_frame_buf = (uint8_t *)h264_alloc_unsegmented_rt(d->hw_frame_sz);
            if (d->hw_frame_buf) {
                d->hw_frame_from_rt = true;
                LOG("[movie] H264DEC hw_frame_buf (%u KiB) allocated from mem2-rt fallback\n",
                    (unsigned)(d->hw_frame_sz >> 10));
            }
        }
    }
    if (!d->h264_mem || !d->hw_frame_buf) {
        LOG("[movie] H264DEC unsegmented alloc failed (req=%u frame=%u h264_ok=%d frame_ok=%d)\n",
            req, d->hw_frame_sz, d->h264_mem != NULL, d->hw_frame_buf != NULL);
        dec_hw_close(d);
        return false;
    }
    DCFlushRange(d->hw_frame_buf, d->hw_frame_sz);
    void *user_ptr = d;
    if (H264DECInitParam((int32_t)req, d->h264_mem) != H264_ERROR_OK ||
        H264DECSetParam_FPTR_OUTPUT(d->h264_mem, h264_output_callback) != H264_ERROR_OK ||
        H264DECSetParam_OUTPUT_PER_FRAME(d->h264_mem, 1u) != H264_ERROR_OK ||
        H264DECSetParam_USER_MEMORY(d->h264_mem, &user_ptr) != H264_ERROR_OK ||
        H264DECOpen(d->h264_mem) != H264_ERROR_OK ||
        H264DECBegin(d->h264_mem) != H264_ERROR_OK) {
        LOG("[movie] Cafe OS H264DEC init/open failed\n");
        dec_hw_close(d);
        return false;
    }
    d->hw_open = true;
    LOG("[movie] Wii U hardware H.264 decoder opened (%dx%d profile=%d level=%d, mem=%u KB (%s), frame=%s)\n",
        w, h, profile, effective_level, req >> 10,
        d->h264_from_movie_slab ? "movie-slab" : "mem2",
        d->hw_frame_from_movie_slab ? "movie-slab" : (d->hw_frame_from_rt ? "mem2-rt" : "mem2"));
    return true;
}
#endif

static void dec_configure(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (!d) { c->x[0] = MOVIE_STATUS_ERR; return; }
    int32_t w = 1280, h = 720;
    int32_t sps_profile = 0, sps_level = 0;
    int32_t sps_max_ref = -1, sps_max_dec_buf = -1;
    md_get_int32_host(c->x[1], "width", &w);
    md_get_int32_host(c->x[1], "height", &h);
    md_get_int32_host(c->x[1], "wiiu-sps-profile", &sps_profile);
    md_get_int32_host(c->x[1], "wiiu-sps-level", &sps_level);
    md_get_int32_host(c->x[1], "wiiu-sps-max-ref", &sps_max_ref);
    md_get_int32_host(c->x[1], "wiiu-sps-max-dec-buf", &sps_max_dec_buf);
    if (sps_profile <= 0 || sps_level <= 0 || sps_max_ref < 0 || sps_max_dec_buf < 0) {
        for (int i = 0; i < MAX_EXTRACTORS; i++) {
            if (g_extractors[i].used && g_extractors[i].fp && g_extractors[i].sps_profile > 0u) {
                if (sps_profile <= 0) sps_profile = (int32_t)g_extractors[i].sps_profile;
                if (sps_level <= 0)   sps_level   = (int32_t)g_extractors[i].sps_level;
                if (sps_max_ref < 0)  sps_max_ref = (int32_t)g_extractors[i].sps_max_ref_frames;
                if (sps_max_dec_buf < 0) sps_max_dec_buf = (int32_t)g_extractors[i].sps_max_dec_frame_buf;
                if (w <= 0) w = g_extractors[i].width;
                if (h <= 0) h = g_extractors[i].height;
                break;
            }
        }
    }
    if (sps_profile <= 0) sps_profile = 77;
    if (sps_level <= 0) sps_level = 40;
    uint32_t max_ref_u = (sps_max_ref >= 0) ? (uint32_t)sps_max_ref : 16u;
    uint32_t max_dec_u = (sps_max_dec_buf >= 0) ? (uint32_t)sps_max_dec_buf : 16u;
    if (w <= 0) w = 1280;
    if (h <= 0) h = 720;
    d->width = w;
    d->height = h;
    d->stride = w; // Tightly repacked NV12 stride == width
    d->in_cap = 256u * 1024u; // 2 x 256 KiB = 512 KiB total reusable HLE_HEAP!
    d->out_cap = (uint32_t)(w * h * 3 / 2);
    d->force_eos = false;
    d->hw_consec_errors = 0u;
    d->pace_started = false;
    d->pace_start_ns = 0;
    d->pace_base_pts_us = 0;
    d->start_ns = 0;
    d->eos_dummy_frames = 0u;
    if (g_movie_shared_in_cap < d->in_cap) {
        bool in_oom = false;
        for (int i = 0; i < DEC_NIN; i++) {
            if (!g_movie_shared_in_ga[i]) {
                g_movie_shared_in_ga[i] = hle_try_alloc_guest(d->in_cap, 0ull);
            }
            if (!g_movie_shared_in_ga[i]) {
                in_oom = true;
                if (i == 0) {
                    acnh_anomaly_report(FDR_MOVIE_OOM_EOS, FDR_SEV_WARN, ANOM_MOVIE_FALLBACK_EOS,
                                        0x44454349u, d->in_cap, (uint64_t)i, false);
                    LOG("[movie] HLE_HEAP OOM allocating input buf #%d (%u KiB) — graceful skip to EOS\n",
                        i, (unsigned)(d->in_cap >> 10));
                } else {
                    LOG("[movie] WARN: HLE_HEAP OOM allocating input buf #%d (%u KiB) — proceeding in 1-input-buffer mode\n",
                        i, (unsigned)(d->in_cap >> 10));
                }
                break;
            }
        }
        if (!in_oom) {
            g_movie_shared_in_cap = d->in_cap;
        }
    }
    for (int i = 0; i < DEC_NIN; i++) {
        d->in_ga[i] = g_movie_shared_in_ga[i];
    }
    if (!d->in_ga[0]) {
        d->force_eos = true;
    }
    int32_t has_h264 = 0;
    md_get_int32_host(c->x[1], "wiiu-has-h264", &has_h264);
    if (d->force_eos) has_h264 = 0;

    d->has_video = false;
    // Release any prior decoder buffers BEFORE releasing movie_slab / reclaiming MEM2 for H264DEC
    dec_free_out_host(d);
#ifdef __WIIU__
    dec_hw_close(d);
    if (has_h264) {
        for (int i = 0; i < MAX_EXTRACTORS; i++) {
            if (g_extractors[i].used) g_extractors[i].mem2_prepared = false;
        }
        wiiu_mem2_prepare_for_movie();
        d->mem2_movie_prepared = true;
        if (!dec_hw_open(d, sps_profile, sps_level, w, h, max_ref_u, max_dec_u)) {
            acnh_anomaly_report(FDR_MOVIE_OOM_EOS, FDR_SEV_WARN, ANOM_MOVIE_FALLBACK_EOS,
                                0x48323634u, (uint32_t)w, (uint64_t)h, false);
            LOG("[movie] H264DEC unavailable under current MEM2 headroom — graceful skip to EOS\n");
            d->force_eos = true;
            has_h264 = 0;
        }
    } else {
        LOG("[movie] skipping H264DEC open (no H.264 stream — saves 22-36 MiB MEM2 & avoids flush stall)\n");
    }
#else
    (void)sps_profile;
    (void)sps_level;
    (void)max_ref_u;
    (void)max_dec_u;
#endif

    // Multi-tier zero-fragmentation allocator for pure-CPU NV12 output staging buffers:
    //   Tier 1: movie_slab tail bump (4 KiB aligned)
    //   Tier 2: MEM1 on Wii U (keeping >= 4 MiB MEM1 headroom for GX2 RTs)
    //   Tier 3: mem2_rt coalescing fallback on Wii U
    //   Tier 4: Cafe OS default MEM2 ExpHeap (wiiu_mem2_alloc) on Wii U
    //   Tier 5: libc malloc fallback
    //   Tier 6: unconditional MEM1 last-resort on Wii U before giving up to EOS
    bool out_oom = false;
    const char *out_pool[DEC_NOUT];
    size_t out_aligned = ((size_t)d->out_cap + 4095u) & ~(size_t)4095u;
    for (int i = 0; i < DEC_NOUT; i++) {
        d->out_host[i] = NULL;
        d->out_alloc_cap[i] = 0u;
        d->out_host_from_slab[i] = false;
        d->out_host_from_mem1[i] = false;
        d->out_host_from_mem2_rt[i] = false;
        d->out_host_from_mem2_exp[i] = false;
#ifdef __WIIU__
        d->out_gpu_ts[i] = 0;
#endif
        out_pool[i] = "none";
        if (!has_h264) continue;

        if (d->movie_slab_base &&
            d->movie_slab_used <= d->movie_slab_size &&
            out_aligned <= d->movie_slab_size - d->movie_slab_used) {
            d->out_host[i] = (uint8_t *)d->movie_slab_base + d->movie_slab_used;
            d->out_alloc_cap[i] = out_aligned;
            d->movie_slab_used += out_aligned;
            d->out_host_from_slab[i] = true;
            out_pool[i] = "movie-slab";
        }
#ifdef __WIIU__
        if (!d->out_host[i] &&
            wiiu_mem1_free_bytes() >= out_aligned + (4u << 20)) {
            d->out_host[i] = (uint8_t *)wiiu_mem1_alloc(out_aligned, 256u);
            if (d->out_host[i]) {
                d->out_alloc_cap[i] = out_aligned;
                d->out_host_from_mem1[i] = true;
                out_pool[i] = "mem1";
            }
        }
        if (!d->out_host[i]) {
            d->out_host[i] = (uint8_t *)wiiu_mem2_rt_alloc(out_aligned, 256u);
            if (d->out_host[i]) {
                d->out_alloc_cap[i] = out_aligned;
                d->out_host_from_mem2_rt[i] = true;
                out_pool[i] = "mem2-rt";
            }
        }
        if (!d->out_host[i]) {
            d->out_host[i] = (uint8_t *)wiiu_mem2_alloc(out_aligned, 256u);
            if (d->out_host[i]) {
                d->out_alloc_cap[i] = out_aligned;
                d->out_host_from_mem2_exp[i] = true;
                out_pool[i] = "mem2-exp";
            }
        }
#endif
        if (!d->out_host[i]) {
            d->out_host[i] = (uint8_t *)malloc(out_aligned);
            if (d->out_host[i]) {
                d->out_alloc_cap[i] = out_aligned;
                out_pool[i] = "mem2-libc";
            }
        }
#ifdef __WIIU__
        if (!d->out_host[i]) {
            d->out_host[i] = (uint8_t *)wiiu_mem1_alloc(out_aligned, 256u);
            if (d->out_host[i]) {
                d->out_alloc_cap[i] = out_aligned;
                d->out_host_from_mem1[i] = true;
                out_pool[i] = "mem1-last";
            }
        }
#endif
        if (!d->out_host[i]) {
            out_oom = true;
            acnh_anomaly_report(FDR_MOVIE_OOM_EOS, FDR_SEV_WARN, ANOM_MOVIE_FALLBACK_EOS,
                                0x4445434Fu, d->out_cap, (uint64_t)i, false);
        }
    }
    if (out_oom) {
        LOG("[movie] OOM allocating NV12 output buffers (%u KiB x %d) — graceful skip to EOS\n",
            (unsigned)(d->out_cap >> 10), DEC_NOUT);
        dec_free_out_host(d);
#ifdef __WIIU__
        dec_hw_close(d);
#endif
        d->force_eos = true;
    } else if (has_h264 && !d->force_eos) {
        d->has_video = true;
        LOG("[movie] NV12 output buffers ready (%u KiB x %d: out_host=%s/%s, slab_used=%zu/%zu KiB)\n",
            (unsigned)(d->out_cap >> 10), DEC_NOUT, out_pool[0],
            (DEC_NOUT > 1) ? out_pool[1] : "none",
            d->movie_slab_used >> 10, d->movie_slab_size >> 10);
    }
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_register_events(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (d && c->x[1]) {
        d->events_ptr = c->x[1];
        for (int i = 0; i < 4; i++) d->events[i] = g_ld64(c->x[1] + (uint64_t)i * 8u);
    }
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_write_format(WiiuDecoder *d, uint64_t md_ga) {
    if (!d || !md_ga) return;
    MediaDataObj *m = md_from_guest(md_ga, true);
    if (m) m->count = 0;
    md_set_str_host(md_ga, "mime", "video/raw");
    md_set_int32_host(md_ga, "width", d->width);
    md_set_int32_host(md_ga, "height", d->height);
    md_set_int32_host(md_ga, "stride", d->width);
    md_set_int32_host(md_ga, "slice-height", d->height);
    md_set_int32_host(md_ga, "crop-left", 0);
    md_set_int32_host(md_ga, "crop-top", 0);
    md_set_int32_host(md_ga, "crop-right", d->width - 1);
    md_set_int32_host(md_ga, "crop-bottom", d->height - 1);
    md_set_rect_host(md_ga, "crop", 0, 0, d->width - 1, d->height - 1);
}

static void dec_get_out_format(Cpu *c)     { dec_write_format(dec_from_self(c->x[0]), c->x[1]); c->x[0] = MOVIE_STATUS_OK; }
static void dec_get_out_buf_format(Cpu *c) { dec_write_format(dec_from_self(c->x[0]), c->x[2]); c->x[0] = MOVIE_STATUS_OK; }

static void dec_start(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (d) {
        bool start_audio = false;
        wiiu_mutex_lock(d->lock);
        d->stopped = false;
        d->format_sent = false;
        d->hw_consec_errors = 0u;
        d->pace_started = false;
        d->pace_start_ns = 0;
        d->pace_base_pts_us = 0;
        d->start_ns = wiiu_time_ns();
        d->eos_dummy_frames = 0u;
        start_audio = (d->has_video && !d->force_eos);
        wiiu_mutex_unlock(d->lock);
        if (start_audio) {
            movie_try_start_audio();
        }
        LOG("[movie] Decoder::Start (%dx%d audio=%d)\n", d->width, d->height, start_audio ? 1 : 0);
        dec_signal_guest_event(c, d, 0);
    }
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_clear_guest_event(Cpu *c, WiiuDecoder *d, int which) {
    if (!d) return;
    uint64_t ev = d->events[which];
    if (d->events_ptr >= GUEST_LO && d->events_ptr + 32ull <= GUEST_HI && !(d->events_ptr & 7u)) {
        uint64_t cur = g_ld64(d->events_ptr + (uint64_t)which * 8u);
        if (cur >= GUEST_LO && cur + 0x28ull <= GUEST_HI && !(cur & 7u)) ev = cur;
    }
    if (ev < GUEST_LO || ev + 0x28ull > GUEST_HI || (ev & 7u)) return;
    uint64_t clr_fn = guest_sym("_ZN2nn2os10ClearEventEPNS0_9EventTypeE");
    if (!clr_fn) return;
    uint64_t saved[4];
    memcpy(saved, c->x, sizeof saved);
    c->x[0] = ev;
    guest_call(c, clr_fn);
    memcpy(c->x, saved, sizeof saved);
}

static void dec_stop(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (d) {
        audio_movie_pcm_stop();
        wiiu_mutex_lock(d->lock);
        d->stopped = true;
        d->nready = 0;
        d->hw_consec_errors = 0u;
        d->pace_started = false;
        d->pace_start_ns = 0;
        d->pace_base_pts_us = 0;
        for (int i = 0; i < DEC_NIN; i++) d->in_busy[i] = false;
        for (int i = 0; i < DEC_NOUT; i++) d->out_busy[i] = false;
#ifdef __WIIU__
        if (d->hw_open && d->hw_submitted && d->h264_mem) H264DECFlush(d->h264_mem);
#endif
        wiiu_mutex_unlock(d->lock);
        for (int i = 0; i < 4; i++) dec_clear_guest_event(c, d, i);
    }
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_flush(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (d) {
        audio_movie_pcm_stop();
        wiiu_mutex_lock(d->lock);
        d->nready = 0;
        d->hw_consec_errors = 0u;
        d->pace_started = false;
        d->pace_start_ns = 0;
        d->pace_base_pts_us = 0;
        for (int i = 0; i < DEC_NIN; i++) d->in_busy[i] = false;
        for (int i = 0; i < DEC_NOUT; i++) d->out_busy[i] = false;
#ifdef __WIIU__
        if (d->hw_open && d->hw_submitted && d->h264_mem) H264DECFlush(d->h264_mem);
#endif
        wiiu_mutex_unlock(d->lock);
        dec_signal_guest_event(c, d, 0);
    }
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_acquire_input(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (!d) { c->x[0] = MOVIE_STATUS_ERR; return; }
    wiiu_mutex_lock(d->lock);
    if (d->stopped) {
        wiiu_mutex_unlock(d->lock);
        if (c->x[1]) g_st32(c->x[1], (uint32_t)-1);
        if (c->x[2]) g_st32(c->x[2], 0);
        c->x[0] = MOVIE_STATUS_NO_IN_BUF;
        return;
    }
    int out_busy_cnt = 0;
    for (int i = 0; i < DEC_NOUT; i++) {
        if (d->out_busy[i]) out_busy_cnt++;
    }
    int in_busy_cnt = 0;
    int idx = -1, rem = 0;
    for (int i = 0; i < DEC_NIN; i++) {
        if (!d->in_ga[i]) continue;
        if (d->in_busy[i]) {
            in_busy_cnt++;
        } else {
            if (idx < 0) idx = i;
            else rem++;
        }
    }
    // Backpressure: refuse new input AUs while DEC_NOUT output slots are saturated so
    // the UVD hardware decoder never races ahead of presentation and drops frames.
    if (d->nready >= DEC_NOUT || (out_busy_cnt + in_busy_cnt) >= DEC_NOUT) {
        idx = -1;
        rem = 0;
    } else {
        int free_out = DEC_NOUT - (out_busy_cnt + in_busy_cnt) - 1;
        if (rem > free_out) rem = free_out > 0 ? free_out : 0;
    }
    if (idx >= 0) d->in_busy[idx] = true;
    wiiu_mutex_unlock(d->lock);
    if (idx < 0) {
        if (c->x[1]) g_st32(c->x[1], (uint32_t)-1);
        if (c->x[2]) g_st32(c->x[2], 0);
        c->x[0] = MOVIE_STATUS_NO_IN_BUF;
        return;
    }
    if (c->x[1]) g_st32(c->x[1], (uint32_t)idx);
    if (c->x[2]) g_st32(c->x[2], (uint32_t)rem);
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_get_input_buf(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    int idx = (int)(int32_t)c->x[1];
    uint64_t b = c->x[2];
    if (!d || idx < 0 || idx >= DEC_NIN || !d->in_ga[idx] || !b) { c->x[0] = MOVIE_STATUS_ERR; return; }
    g_st32(b + 0x00, 0);
    g_st32(b + 0x04, 0);
    g_st8(b + 0x10, 0);
    g_st64(b + 0x18, d->in_cap);
    g_st64(b + 0x28, d->in_ga[idx]);
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_send_input(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    int idx = (int)(int32_t)c->x[1];
    int off = (int)(int32_t)c->x[2];
    int sz  = (int)(int32_t)c->x[3];
    int64_t pts = (int64_t)c->x[4];
    uint32_t flags = (uint32_t)c->x[5];
    if (!d) { c->x[0] = MOVIE_STATUS_ERR; return; }

    wiiu_mutex_lock(d->lock);
    bool produced = false;
    uint64_t now_ns = wiiu_time_ns();
    if (d->start_ns == 0ull) d->start_ns = now_ns;
    uint64_t elapsed_ns = (now_ns >= d->start_ns) ? (now_ns - d->start_ns) : 0ull;
    bool eos_ready = (elapsed_ns >= 2000000000ull && d->eos_dummy_frames >= 60u);

    if (d->force_eos) {
        if ((flags & MOVIE_EOS_FLAG) || sz == 0 || eos_ready) {
            dec_emit_slot(d, NULL, 0, pts, MOVIE_EOS_FLAG);
        } else {
            int64_t dummy_pts = (int64_t)d->eos_dummy_frames * 33333ll;
            d->eos_dummy_frames++;
            dec_emit_slot(d, NULL, 0, dummy_pts, 0u);
        }
        produced = true;
    } else if (!(flags & MOVIE_EOS_FLAG) && sz != 0) {
        // Strict bounds validation before touching guest memory or Cafe OS H264DEC
        bool bad_bounds = (idx < 0 || idx >= DEC_NIN || off < 0 || sz < 0 ||
                           (uint64_t)off > (uint64_t)d->in_cap ||
                           (uint64_t)sz > (uint64_t)d->in_cap - (uint64_t)off ||
                           d->in_ga[idx] < GUEST_LO ||
                           d->in_ga[idx] + (uint64_t)off + (uint64_t)sz > GUEST_HI);
        if (bad_bounds) {
            static uint32_t s_bounds_drop_logs = 0u;
            uint64_t meta = ((uint64_t)(uint32_t)idx << 32) | (uint64_t)(uint32_t)off;
            acnh_fdr_record(FDR_MOVIE_BOUNDS_DROP, FDR_SEV_WARN, 0x44534E44u, (uint32_t)sz, meta);
            if (s_bounds_drop_logs < 8u) {
                s_bounds_drop_logs++;
                LOG("[movie] dec_send_input dropped malformed packet (idx=%d off=%d sz=%d cap=%u in_ga=0x%llx)\n",
                    idx, off, sz, (unsigned)d->in_cap,
                    (idx >= 0 && idx < DEC_NIN) ? (unsigned long long)d->in_ga[idx] : 0ull);
            }
            if (idx >= 0 && idx < DEC_NIN) d->in_busy[idx] = false;
            wiiu_mutex_unlock(d->lock);
            dec_signal_guest_event(c, d, 0);
            c->x[0] = MOVIE_STATUS_OK;
            return;
        }
#ifdef __WIIU__
        if (d->hw_open && d->h264_mem && d->hw_frame_buf) {
            uint8_t *bs = (uint8_t *)g_ptr(d->in_ga[idx] + (uint64_t)off);
            if (d->patch_sps_level_31) {
                (void)h264_patch_sps_level_inplace(bs, (size_t)sz, 31u);
            }
            DCFlushRange(bs, (uint32_t)sz);
            d->hw_got_frame = false;
            d->hw_last_pts = pts;
            H264Error bs_rc = H264DECSetBitstream(d->h264_mem, bs, (uint32_t)sz, (double)pts);
            bool hw_err = false;
            H264Error last_rc = bs_rc;
            if (bs_rc == H264_ERROR_OK) {
                d->hw_submitted = true;
                H264Error exec_rc = H264DECExecute(d->h264_mem, d->hw_frame_buf);
                last_rc = exec_rc;
                if (d->hw_got_frame) produced = true;
                // Cafe OS H264DECExecute returns status flags (e.g. 0x80 / frame count) on success;
                // errors are negative, >= H264_ERROR_GENERIC (0x01000000), or non-zero without output bit.
                if ((int32_t)exec_rc < 0 ||
                    (uint32_t)exec_rc >= (uint32_t)H264_ERROR_GENERIC ||
                    (!d->hw_got_frame && exec_rc != H264_ERROR_OK && ((uint32_t)exec_rc & 0x80u) == 0u)) {
                    hw_err = true;
                }
            } else {
                hw_err = true;
            }
            if (hw_err) {
                d->hw_consec_errors++;
                if (d->hw_consec_errors >= 3u) {
                    uint32_t freed_bytes = d->h264_mem_sz;
                    audio_movie_pcm_stop();
                    dec_free_out_host(d);
                    dec_hw_close(d);
                    d->force_eos = true;
                    acnh_anomaly_report(FDR_MOVIE_H264_CIRCUIT, FDR_SEV_ERROR, ANOM_MOVIE_H264_CIRCUIT,
                                        (uint32_t)last_rc, d->hw_consec_errors, (uint64_t)freed_bytes, false);
                    LOG("[movie] H264DEC circuit breaker tripped after %u consecutive errors (rc=0x%x) — "
                        "freed %u KiB H264 mem & transitioning to clean EOS\n",
                        (unsigned)d->hw_consec_errors, (unsigned)last_rc, (unsigned)(freed_bytes >> 10));
                    if (eos_ready) {
                        dec_emit_slot(d, NULL, 0, pts, MOVIE_EOS_FLAG);
                    } else {
                        int64_t dummy_pts = (int64_t)d->eos_dummy_frames * 33333ll;
                        d->eos_dummy_frames++;
                        dec_emit_slot(d, NULL, 0, dummy_pts, 0u);
                    }
                    produced = true;
                }
            } else {
                d->hw_consec_errors = 0u;
            }
        }
#endif
    }

    if (!produced && (flags & MOVIE_EOS_FLAG)) {
        dec_emit_slot(d, NULL, 0, pts, MOVIE_EOS_FLAG);
        produced = true;
    } else if (!produced && sz == 0) {
        dec_emit_slot(d, NULL, 0, pts, MOVIE_EOS_FLAG);
        produced = true;
    } else if (!produced && sz > 0 && !d->hw_open) {
        // Non-Wii U host, absent H.264 file, or SW fallback without H264DEC:
        // emit paced black NV12 frames until >= 2.0s && >= 60 frames before EOS.
        if (eos_ready) {
            dec_emit_slot(d, NULL, 0, pts, MOVIE_EOS_FLAG);
        } else {
            int64_t dummy_pts = (int64_t)d->eos_dummy_frames * 33333ll;
            d->eos_dummy_frames++;
            dec_emit_slot(d, NULL, 0, dummy_pts, 0u);
        }
        produced = true;
    }
    if (idx >= 0 && idx < DEC_NIN) d->in_busy[idx] = false;
    bool sig_fmt = false;
    if (produced && !d->format_sent) {
        d->format_sent = true;
        sig_fmt = true;
    }
    int out_busy_cnt = 0;
    for (int i = 0; i < DEC_NOUT; i++) {
        if (d->out_busy[i]) out_busy_cnt++;
    }
    int in_busy_cnt = 0;
    for (int i = 0; i < DEC_NIN; i++) {
        if (d->in_busy[i]) in_busy_cnt++;
    }
    bool sig_in = (d->nready < DEC_NOUT && (out_busy_cnt + in_busy_cnt) < DEC_NOUT);
    wiiu_mutex_unlock(d->lock);

    if (sig_fmt) dec_signal_guest_event(c, d, 2);
    if (produced) dec_signal_guest_event(c, d, 1);
    if (sig_in) dec_signal_guest_event(c, d, 0);
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_acquire_output(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (!d) { c->x[0] = MOVIE_STATUS_ERR; return; }
    wiiu_mutex_lock(d->lock);
    if (d->stopped || d->nready == 0) {
        wiiu_mutex_unlock(d->lock);
        if (c->x[1]) g_st32(c->x[1], (uint32_t)-1);
        if (c->x[4]) g_st32(c->x[4], 0);
        c->x[0] = MOVIE_STATUS_NO_OUT_BUF;
        return;
    }

    // Drift-free A/V sync pacing:
    // - When hw_open and AX movie PCM is active, pace against the 48 kHz audio sample clock.
    // - For all non-EOS frames (including !hw_open / force_eos / absent-file fallback), pace
    //   via monotonic wiiu_time_ns() at 30 fps so MovieMgr advances 3 -> 4 -> 5 smoothly.
    // - Release d->lock across sleep so Stop/Flush/SendInput are never blocked.
    if (!(d->ready[0].flags & MOVIE_EOS_FLAG)) {
        int64_t pts_us = d->ready[0].time_us;
        uint64_t aud_us = 0ull;
        if (d->hw_open && audio_movie_pcm_get_clock_us(&aud_us)) {
            if (pts_us > (int64_t)aud_us) {
                uint64_t wait_us = (uint64_t)(pts_us - (int64_t)aud_us);
                if (wait_us > 66666ull) wait_us = 66666ull;
                wiiu_mutex_unlock(d->lock);
                wiiu_sleep_ns(wait_us * 1000ull);
                wiiu_mutex_lock(d->lock);
                if (d->stopped || d->nready == 0) {
                    wiiu_mutex_unlock(d->lock);
                    if (c->x[1]) g_st32(c->x[1], (uint32_t)-1);
                    if (c->x[4]) g_st32(c->x[4], 0);
                    c->x[0] = MOVIE_STATUS_NO_OUT_BUF;
                    return;
                }
            }
            // Keep wall-clock anchor tracking current PTS for seamless fallback on audio EOF/pause
            d->pace_started = true;
            d->pace_start_ns = wiiu_time_ns();
            d->pace_base_pts_us = pts_us;
        } else {
            uint64_t now_ns = wiiu_time_ns();
            if (!d->pace_started || pts_us < d->pace_base_pts_us) {
                d->pace_started = true;
                d->pace_start_ns = now_ns;
                d->pace_base_pts_us = pts_us;
            } else {
                uint64_t target_ns = d->pace_start_ns + (uint64_t)(pts_us - d->pace_base_pts_us) * 1000ull;
                if (now_ns < target_ns) {
                    uint64_t wait_ns = target_ns - now_ns;
                    if (wait_ns > 66666666ull) wait_ns = 66666666ull;
                    wiiu_mutex_unlock(d->lock);
                    wiiu_sleep_ns(wait_ns);
                    wiiu_mutex_lock(d->lock);
                    if (d->stopped || d->nready == 0) {
                        wiiu_mutex_unlock(d->lock);
                        if (c->x[1]) g_st32(c->x[1], (uint32_t)-1);
                        if (c->x[4]) g_st32(c->x[4], 0);
                        c->x[0] = MOVIE_STATUS_NO_OUT_BUF;
                        return;
                    }
                } else if (now_ns > target_ns + 200000000ull) {
                    // Re-anchor after a large stall so playback resumes smoothly at 30 fps
                    d->pace_start_ns = now_ns;
                    d->pace_base_pts_us = pts_us;
                }
            }
        }
    } else if (d->start_ns != 0ull) {
        // Never deliver EOS before 2.0s after Decoder::Start so cOpeningMovie's
        // scene-entry fade-in finishes and RequestSceneChange("GrowUp") succeeds.
        while (!d->stopped && d->nready > 0 && (d->ready[0].flags & MOVIE_EOS_FLAG)) {
            uint64_t now_ns = wiiu_time_ns();
            uint64_t elapsed_ns = (now_ns >= d->start_ns) ? (now_ns - d->start_ns) : 0ull;
            if (elapsed_ns >= 2000000000ull) break;
            uint64_t wait_ns = 2000000000ull - elapsed_ns;
            if (wait_ns > 33333333ull) wait_ns = 33333333ull;
            wiiu_mutex_unlock(d->lock);
            wiiu_sleep_ns(wait_ns);
            wiiu_mutex_lock(d->lock);
        }
        if (d->stopped || d->nready == 0) {
            wiiu_mutex_unlock(d->lock);
            if (c->x[1]) g_st32(c->x[1], (uint32_t)-1);
            if (c->x[4]) g_st32(c->x[4], 0);
            c->x[0] = MOVIE_STATUS_NO_OUT_BUF;
            return;
        }
    }

    DecReady r = d->ready[0];
    memmove(&d->ready[0], &d->ready[1], (size_t)(--d->nready) * sizeof(DecReady));
    int rem = d->nready;
    wiiu_mutex_unlock(d->lock);

    if (r.flags & MOVIE_EOS_FLAG) {
        audio_movie_pcm_stop();
    }

    if (c->x[1]) g_st32(c->x[1], (uint32_t)r.idx);
    if (c->x[2]) g_st64(c->x[2], (uint64_t)r.time_us);
    if (c->x[3]) g_st32(c->x[3], r.flags);
    if (c->x[4]) g_st32(c->x[4], (uint32_t)rem);
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_get_output_buf(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    int idx = (int)(int32_t)c->x[1];
    uint64_t b = c->x[2];
    if (!d || idx < 0 || idx >= DEC_NOUT || !b) { c->x[0] = MOVIE_STATUS_ERR; return; }

    uint64_t base = g_ld64(b + 0x28);
    uint64_t cap  = g_ld64(b + 0x18);
    uint64_t sync = g_ld64(b + 0x38);
    if (base && cap == 8) {
        // Native NVN texture output mode (tightly repacked NV12: stride == width, slice == height)
        if (d->out_size[idx] && d->out_host[idx]) {
            uint32_t uv_off = (uint32_t)(d->width * d->height);
            size_t avail = (d->out_alloc_cap[idx] >= (size_t)d->out_cap)
                         ? d->out_alloc_cap[idx] : (size_t)d->out_cap;
            uint64_t ts = hle_nvn_upload_nv12_ts(base, d->out_host[idx], avail,
                                                 (uint32_t)d->width, (uint32_t)d->height,
                                                 (uint32_t)d->width, uv_off);
#ifdef __WIIU__
            if (ts > 0ull) {
                if ((OSTime)ts > d->out_gpu_ts[idx]) {
                    d->out_gpu_ts[idx] = (OSTime)ts;
                }
                d->gpu_needs_close_drain = true;
            }
#else
            (void)ts;
#endif
        }
        if (sync) hle_nvn_sync_signal(sync);
        c->x[0] = MOVIE_STATUS_OK;
        return;
    }
    if (base && cap) {
        uint32_t n = d->out_size[idx] < cap ? d->out_size[idx] : (uint32_t)cap;
        if (n && d->out_host[idx]) {
            g_write(base, d->out_host[idx], n);
#ifdef __WIIU__
            if (base >= GUEST_LO && base + (uint64_t)n <= GUEST_HI) {
                DCFlushRange(g_ptr(base), n);
                __atomic_thread_fence(__ATOMIC_RELEASE);
            }
#endif
            backend_pool_written(base, (uint64_t)n);
        } else if (((n && !d->out_host[idx]) || (n == 0u && d->force_eos)) &&
                   base >= GUEST_LO && base < GUEST_HI) {
            uint32_t fill = n ? n : (d->out_cap < cap ? d->out_cap : (uint32_t)cap);
            uint64_t avail = GUEST_HI - base;
            if ((uint64_t)fill > avail) fill = (uint32_t)avail;
            if (fill > 0u) {
                movie_fill_nv12_black((uint8_t *)g_ptr(base), fill, d->width, d->height);
#ifdef __WIIU__
                DCFlushRange(g_ptr(base), fill);
                __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
                backend_pool_written(base, (uint64_t)fill);
            }
        }
        g_st32(b + 0x00, 0);
        g_st32(b + 0x04, n);
        c->x[0] = MOVIE_STATUS_OK;
        return;
    }
    g_st32(b + 0x00, 0);
    g_st32(b + 0x04, d->out_size[idx]);
    g_st8(b + 0x10, 0);
    g_st64(b + 0x18, d->out_cap);
    g_st64(b + 0x28, 0);
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_get_out_buf_size(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (c->x[1]) g_st32(c->x[1], d ? d->out_cap : (1280u * 720u * 3u / 2u));
    if (c->x[2]) g_st32(c->x[2], DEC_NOUT);
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_release_output(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    int idx = (int)(int32_t)c->x[1];
    if (d) {
        wiiu_mutex_lock(d->lock);
        if (idx >= 0 && idx < DEC_NOUT) d->out_busy[idx] = false;
        wiiu_mutex_unlock(d->lock);
        dec_signal_guest_event(c, d, 0);
    }
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_dtor(Cpu *c) {
    WiiuDecoder *d = dec_from_self(c->x[0]);
    if (d) {
        audio_movie_pcm_stop();
        // Always free/clear out_host BEFORE releasing movie_slab or finishing movie session.
        dec_free_out_host(d);
#ifdef __WIIU__
        bool had_hw = d->mem2_movie_prepared || d->h264_mem != NULL || d->hw_frame_buf != NULL;
        bool finished_session = had_hw || d->force_eos || d->has_video || d->start_ns != 0ull;
        dec_hw_close(d);
        if (finished_session && !had_hw) {
            // Ensure Opening Movie dissolution runs even after force_eos / absent-H.264 playback.
            wiiu_mem2_finish_movie();
        }
#endif
        if (d->lock) wiiu_mutex_destroy(d->lock);
        memset(d, 0, sizeof *d);
        g_st32(c->x[0] + 8, 0);
    }
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_dtor_del(Cpu *c) {
    uint64_t self = c->x[0];
    dec_dtor(c);
    uint64_t del_fn = guest_sym("_ZdlPv");
    if (del_fn && self) {
        c->x[0] = self;
        guest_call(c, del_fn);
    }
    c->x[0] = MOVIE_STATUS_OK;
}

static void dec_ok(Cpu *c) { c->x[0] = MOVIE_STATUS_OK; }

static void dec_construct(Cpu *c) {
    if (!g_dec_vt_ga) {
        static const HostFn vt[19] = {
            dec_dtor, dec_dtor_del, dec_configure, dec_register_events,
            dec_get_out_format, dec_start, dec_stop, dec_ok, dec_flush,
            dec_acquire_input, dec_get_input_buf, dec_send_input, dec_acquire_output,
            dec_get_output_buf, dec_get_out_buf_size, dec_release_output, dec_ok,
            dec_get_output_buf, dec_get_out_buf_format
        };
        g_dec_vt_ga = hle_try_alloc_guest(24 * 8, 0ull);
        if (g_dec_vt_ga) {
            for (int i = 0; i < 19; i++) {
                char nm[48];
                snprintf(nm, sizeof nm, "<movie::Decoder#%d>", i);
                g_st64(g_dec_vt_ga + (uint64_t)i * 8u, hle_register(nm, vt[i]));
            }
        } else {
            acnh_anomaly_report(FDR_MOVIE_OOM_EOS, FDR_SEV_ERROR, ANOM_MOVIE_FALLBACK_EOS,
                                0x44454356u, 24u * 8u, c->x[0], false);
            LOG("[movie] HLE_HEAP OOM allocating Decoder vtable — graceful EOS fallback\n");
        }
    }
    uint64_t self = c->x[0];
    uint32_t slot = 0;
    for (uint32_t i = 0; i < MAX_DECODERS; i++) {
        if (!g_decoders[i].used) {
            memset(&g_decoders[i], 0, sizeof g_decoders[i]);
            g_decoders[i].used = true;
            g_decoders[i].stopped = true;
            g_decoders[i].lock = wiiu_mutex_create();
            slot = i + 1;
            break;
        }
    }
    if (self) {
        g_st64(self + 0, g_dec_vt_ga);
        g_st32(self + 8, slot);
    }
}

void movie_wiiu_shutdown(void) {
#ifdef __WIIU__
    for (int i = 0; i < MAX_DECODERS; i++) {
        WiiuDecoder *d = &g_decoders[i];
        if (!d->used || !d->hw_open || !d->h264_mem) continue;
        bool locked = false;
        if (d->lock) {
            uint64_t deadline = wiiu_time_ns() + 25000000ull; // <= 25 ms bounded wait for in-flight frame
            while (!(locked = wiiu_mutex_trylock(d->lock))) {
                if (wiiu_time_ns() >= deadline) break;
                wiiu_sleep_ns(1000000ull);
            }
        }
        d->stopped = true;
        if (d->hw_open && d->h264_mem) {
            // Fast exit path: skip H264DECFlush and GPU drain so H264DEC closes in ~5 ms without blocking.
            void *mem = d->h264_mem;
            d->hw_open = false;
            d->hw_submitted = false;
            H264DECEnd(mem);
            H264DECClose(mem);
            LOG("[movie] shutdown closed active H264DEC[%d]\n", i);
        }
        if (locked) wiiu_mutex_unlock(d->lock);
    }
#endif
}

// Global movie:: configuration helpers
static int32_t g_movie_prio = 16;
static void hle_movie_set_core_mask(Cpu *c)    { (void)c; }
static void hle_movie_set_allocator(Cpu *c)    { (void)c; }
static void hle_movie_get_thread_prio(Cpu *c)  { c->x[0] = (uint64_t)(int64_t)g_movie_prio; }
static void hle_movie_set_thread_prio(Cpu *c)  { g_movie_prio = (int32_t)c->x[0]; }

void hle_movie_register(void) {
    md_ensure_lock();
    // Global movie:: utilities
    hle_register("_ZN5movie11SetCoreMaskEm", hle_movie_set_core_mask);
    hle_register("_ZN5movie12SetAllocatorEPFPvmmS0_EPFvS0_S0_EPFS0_S0_mS0_ES0_", hle_movie_set_allocator);
    hle_register("_ZN5movie17GetThreadPriorityEv", hle_movie_get_thread_prio);
    hle_register("_ZN5movie17SetThreadPriorityEi", hle_movie_set_thread_prio);

    // movie::Buffer
    hle_register("_ZN5movie6BufferC1Ev",                     hle_buf_ctor);
    hle_register("_ZN5movie6BufferC2Ev",                     hle_buf_ctor);
    hle_register("_ZN5movie6BufferD1Ev",                     hle_buf_dtor);
    hle_register("_ZN5movie6BufferD2Ev",                     hle_buf_dtor);
    hle_register("_ZN5movie6Buffer18SetDataAndCapacityEPvm", hle_buf_set_data_cap);
    hle_register("_ZN5movie6Buffer8SetRangeEii",             hle_buf_set_range);
    hle_register("_ZNK5movie6Buffer4SizeEv",                 hle_buf_size);
    hle_register("_ZNK5movie6Buffer6OffsetEv",               hle_buf_offset);
    hle_register("_ZNK5movie6Buffer4DataEv",                 hle_buf_data);
    hle_register("_ZNK5movie6Buffer4BaseEv",                 hle_buf_data);
    hle_register("_ZNK5movie6Buffer8CapacityEv",             hle_buf_cap);

    // movie::MediaData
    hle_register("_ZN5movie9MediaDataC1Ev",                         hle_md_ctor);
    hle_register("_ZN5movie9MediaDataC2Ev",                         hle_md_ctor);
    hle_register("_ZN5movie9MediaDataD1Ev",                         hle_md_dtor);
    hle_register("_ZN5movie9MediaDataD2Ev",                         hle_md_dtor);
    hle_register("_ZN5movie9MediaData5ClearEv",                     hle_md_clear);
    hle_register("_ZNK5movie9MediaData9FindInt32EPKcPi",            hle_md_find_int32);
    hle_register("_ZNK5movie9MediaData9FindInt64EPKcPl",            hle_md_find_int64);
    hle_register("_ZNK5movie9MediaData10FindStringEPKcPS2_",        hle_md_find_str);
    hle_register("_ZNK5movie9MediaData8FindRectEPKcPiS3_S3_S3_",    hle_md_find_rect);
    hle_register("_ZNK5movie9MediaData10FindBufferEPKcPPNS_6BufferE", hle_md_find_buf);
    hle_register("_ZN5movie9MediaData8SetInt32EPKci",               hle_md_set_int32);
    hle_register("_ZN5movie9MediaData9SetStringEPKcS2_",            hle_md_set_str);

    // movie::Extractor
    hle_register("_ZN5movie9ExtractorC1ENS_13ContainerTypeENS_9CacheSizeE", ext_construct);
    hle_register("_ZN5movie9ExtractorC2ENS_13ContainerTypeENS_9CacheSizeE", ext_construct);
    hle_register("_ZN5movie9ExtractorD1Ev", ext_dtor);
    hle_register("_ZN5movie9ExtractorD2Ev", ext_dtor);
    hle_register("_ZN5movie9ExtractorD0Ev", ext_dtor_del);

    // movie::Decoder (direct + vtable)
    hle_register("_ZN5movie7DecoderC1ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi", dec_construct);
    hle_register("_ZN5movie7DecoderC2ENS_11DecoderTypeENS_19DecoderOutputFormatENS_11DecoderModeEi", dec_construct);
    hle_register("_ZN5movie7DecoderD1Ev", dec_dtor);
    hle_register("_ZN5movie7DecoderD2Ev", dec_dtor);
    hle_register("_ZN5movie7DecoderD0Ev", dec_dtor_del);
    hle_register("_ZN5movie7Decoder9ConfigureEPNS_9MediaDataE", dec_configure);
    hle_register("_ZN5movie7Decoder20RegisterClientEventsEPNS_13DecoderEventsE", dec_register_events);
    hle_register("_ZN5movie7Decoder15GetOutputFormatEPNS_9MediaDataE", dec_get_out_format);
    hle_register("_ZN5movie7Decoder5StartEv", dec_start);
    hle_register("_ZN5movie7Decoder4StopEv", dec_stop);
    hle_register("_ZN5movie7Decoder5ResetEv", dec_ok);
    hle_register("_ZN5movie7Decoder5FlushEv", dec_flush);
    hle_register("_ZN5movie7Decoder23AcquireInputBufferIndexEPiS1_", dec_acquire_input);
    hle_register("_ZN5movie7Decoder14GetInputBufferEiPNS_6BufferE", dec_get_input_buf);
    hle_register("_ZN5movie7Decoder24SendInputBufferForDecodeEiiilj", dec_send_input);
    hle_register("_ZN5movie7Decoder24AcquireOutputBufferIndexEPiPlPjS1_", dec_acquire_output);
    hle_register("_ZN5movie7Decoder15GetOutputBufferEiPNS_6BufferE", dec_get_output_buf);
    hle_register("_ZN5movie7Decoder15GetOutputBufferEiPNS_6BufferEPNS_9MediaDataE", dec_get_output_buf);
    hle_register("_ZN5movie7Decoder19GetOutputBufferSizeEPiS1_", dec_get_out_buf_size);
    hle_register("_ZN5movie7Decoder24ReleaseOutputBufferIndexEi", dec_release_output);
    hle_register("_ZN5movie7Decoder12GetLastErrorEv", dec_ok);
    hle_register("_ZN5movie7Decoder21GetOutputBufferFormatEiPNS_9MediaDataE", dec_get_out_buf_format);
}
