// Wii U Latte GX2 offline shader pack ('WSPK' v1, shader_pak.h) loader, GFD (.gsh) parser via WUT gfd.h,
// sorted (vs_hash, fs_hash, key_flags) binary search, FetchShader cache, and safe bring-up fallbacks.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __WIIU__
#include <coreinit/filesystem.h>
#endif

#include "gx2/gx2_backend.h"

// ================================================================== Big-Endian helpers for 'WSPK'
static inline uint16_t pak_be16(uint16_t v) { return ACNH_HOST_BE ? v : __builtin_bswap16(v); }
static inline uint32_t pak_be32(uint32_t v) { return ACNH_HOST_BE ? v : __builtin_bswap32(v); }
static inline uint64_t pak_be64(uint64_t v) { return ACNH_HOST_BE ? v : __builtin_bswap64(v); }

static void bswap_pak_header(ShaderPakHeader *h) {
    if (ACNH_HOST_BE) return;
    h->magic       = pak_be32(h->magic);
    h->version     = pak_be32(h->version);
    h->entry_count = pak_be32(h->entry_count);
    h->entry_size  = pak_be32(h->entry_size);
    h->data_offset = pak_be32(h->data_offset);
    h->total_size  = pak_be32(h->total_size);
    h->reserved[0] = pak_be32(h->reserved[0]);
    h->reserved[1] = pak_be32(h->reserved[1]);
}

static void bswap_pak_entry(ShaderPakEntry *e) {
    if (ACNH_HOST_BE) return;
    e->vs_hash        = pak_be64(e->vs_hash);
    e->fs_hash        = pak_be64(e->fs_hash);
    e->gsh_offset     = pak_be32(e->gsh_offset);
    e->gsh_size       = pak_be32(e->gsh_size);
    e->key_flags      = pak_be32(e->key_flags);
    e->vs_attr_mask   = pak_be32(e->vs_attr_mask);
    e->vs_cbuf_mask   = pak_be32(e->vs_cbuf_mask);
    e->fs_cbuf_mask   = pak_be32(e->fs_cbuf_mask);
    e->fs_omap_target = pak_be32(e->fs_omap_target);
    e->vs_ssbo_read   = pak_be32(e->vs_ssbo_read);
    /* vs_rscale_bind_plus1 and vs_tex_slot_plus1[3] are single-byte fields (no byte-swap). */
    for (uint32_t i = 0; i < SHADER_PAK_MAX_TEX; i++) {
        e->fs_tex_handle_off[i] = pak_be16(e->fs_tex_handle_off[i]);
    }
}

// ================================================================== WSPK pack table
typedef struct PakSlot {
    ShaderPakEntry meta;
    Gx2ShaderProg *prog;
    uint32_t       mem_bytes;
    bool           loaded;
    bool           pinned;
} PakSlot;

#define SHADER_MEM_BUDGET_RETAIL_BYTES (3328u << 10)
#define SHADER_MEM_BUDGET_BYTES        (12u * 1024u * 1024u)

static FILE        *s_pak_file         = NULL;
#ifdef __WIIU__
#define PAK_FS_BOUNCE_SIZE 65536u
typedef struct __attribute__((aligned(64))) PakFsReader {
    FSClient     client;
    FSCmdBlock   cmd;
    FSFileHandle fh;
    uint8_t     *bounce;
    bool         client_ready;
    bool         ready;
} PakFsReader;
static PakFsReader  s_pak_fs;
#endif
#define PAK_GSH_SCRATCH_SIZE 65536u
static PakSlot     *s_pak_slots        = NULL;
static uint8_t     *s_pak_gsh_scratch  = NULL;

static inline bool pak_is_open(void) {
#ifdef __WIIU__
    if (s_pak_fs.ready) return true;
#endif
    return s_pak_file != NULL;
}

static void pak_close_all(void) {
#ifdef __WIIU__
    if (s_pak_fs.fh && s_pak_fs.client_ready) {
        FSCloseFile(&s_pak_fs.client, &s_pak_fs.cmd, s_pak_fs.fh, FS_ERROR_FLAG_ALL);
        s_pak_fs.fh = 0;
    }
    if (s_pak_fs.client_ready) {
        FSDelClient(&s_pak_fs.client, FS_ERROR_FLAG_ALL);
        s_pak_fs.client_ready = false;
    }
    if (s_pak_fs.bounce) {
        wiiu_mem2_free(s_pak_fs.bounce);
        s_pak_fs.bounce = NULL;
    }
    s_pak_fs.ready = false;
#endif
    if (s_pak_file) {
        fclose(s_pak_file);
        s_pak_file = NULL;
    }
}

#ifdef __WIIU__
#define PAK_FS_DIRECT_MAX (1024u * 1024u)

static bool pak_fs_open_handle(const char *path, FSFileHandle *out_fh) {
    if (!path || !*path || !out_fh || !s_pak_fs.client_ready) return false;
    FSFileHandle fh = 0;
    FSStatus rc = FSOpenFile(&s_pak_fs.client, &s_pak_fs.cmd, path, "r", &fh, FS_ERROR_FLAG_ALL);
    if ((rc != FS_STATUS_OK || !fh) && strncmp(path, "sd:/", 4) == 0) {
        char fsa_path[256];
        int n = snprintf(fsa_path, sizeof fsa_path, "/vol/external01/%s", path + 4);
        if (n > 0 && (size_t)n < sizeof fsa_path) {
            rc = FSOpenFile(&s_pak_fs.client, &s_pak_fs.cmd, fsa_path, "r", &fh, FS_ERROR_FLAG_ALL);
        }
    }
    if (rc != FS_STATUS_OK || !fh) return false;
    *out_fh = fh;
    return true;
}

static bool pak_fs_read_direct(FSFileHandle fh, uint32_t offset, void *dst_aligned64, uint32_t size) {
    if (!dst_aligned64 || size == 0u) return true;
    if (!s_pak_fs.client_ready || !fh) return false;
    uint8_t *out  = (uint8_t *)dst_aligned64;
    uint32_t done = 0u;
    while (done < size) {
        uint32_t rem = size - done;
        if ((((uintptr_t)(out + done)) & 63u) == 0u) {
            uint32_t chunk = (rem > PAK_FS_DIRECT_MAX) ? PAK_FS_DIRECT_MAX : rem;
            FSStatus rc    = FSReadFileWithPos(&s_pak_fs.client, &s_pak_fs.cmd,
                                               out + done, 1u, chunk, offset + done,
                                               fh, 0u, FS_ERROR_FLAG_ALL);
            if (rc <= 0) return false;
            uint32_t got = (uint32_t)rc;
            if (got > chunk) got = chunk;
            done += got;
        } else if (s_pak_fs.bounce) {
            uint32_t chunk = (rem > PAK_FS_BOUNCE_SIZE) ? PAK_FS_BOUNCE_SIZE : rem;
            FSStatus rc    = FSReadFileWithPos(&s_pak_fs.client, &s_pak_fs.cmd,
                                               s_pak_fs.bounce, 1u, chunk, offset + done,
                                               fh, 0u, FS_ERROR_FLAG_ALL);
            if (rc <= 0) return false;
            uint32_t got = (uint32_t)rc;
            if (got > chunk) got = chunk;
            memcpy(out + done, s_pak_fs.bounce, got);
            done += got;
        } else {
            return false;
        }
    }
    return done == size;
}

static bool pak_fs_open(const char *pak_path) {
    if (!pak_path || !*pak_path) return false;
    memset(&s_pak_fs, 0, sizeof s_pak_fs);
    FSInit();
    if (FSAddClient(&s_pak_fs.client, FS_ERROR_FLAG_ALL) != FS_STATUS_OK) {
        return false;
    }
    FSInitCmdBlock(&s_pak_fs.cmd);
    s_pak_fs.client_ready = true;

    FSFileHandle fh = 0;
    if (!pak_fs_open_handle(pak_path, &fh)) {
        FSDelClient(&s_pak_fs.client, FS_ERROR_FLAG_ALL);
        s_pak_fs.client_ready = false;
        return false;
    }
    uint8_t *bounce = (uint8_t *)wiiu_mem2_alloc(PAK_FS_BOUNCE_SIZE, 64u);
    if (!bounce) {
        FSCloseFile(&s_pak_fs.client, &s_pak_fs.cmd, fh, FS_ERROR_FLAG_ALL);
        FSDelClient(&s_pak_fs.client, FS_ERROR_FLAG_ALL);
        s_pak_fs.client_ready = false;
        return false;
    }
    s_pak_fs.fh     = fh;
    s_pak_fs.bounce = bounce;
    s_pak_fs.ready  = true;
    return true;
}
#endif

static bool pak_read_at(uint32_t offset, void *dst, uint32_t size) {
    if (!dst || size == 0u) return true;
#ifdef __WIIU__
    if (s_pak_fs.ready && s_pak_fs.fh && s_pak_fs.bounce) {
        uint8_t *out = (uint8_t *)dst;
        uint32_t done = 0u;
        while (done < size) {
            uint32_t rem   = size - done;
            uint32_t chunk = (rem > PAK_FS_BOUNCE_SIZE) ? PAK_FS_BOUNCE_SIZE : rem;
            FSStatus rc    = FSReadFileWithPos(&s_pak_fs.client, &s_pak_fs.cmd,
                                               s_pak_fs.bounce, 1u, chunk, offset + done,
                                               s_pak_fs.fh, 0u, FS_ERROR_FLAG_ALL);
            if (rc <= 0) return false;
            uint32_t got = (uint32_t)rc;
            if (got > chunk) got = chunk;
            memcpy(out + done, s_pak_fs.bounce, got);
            done += got;
            if (got < chunk) break;
        }
        return done == size;
    }
#endif
    if (!s_pak_file) return false;
    return (fseek(s_pak_file, (long)offset, SEEK_SET) == 0 &&
            fread(dst, 1u, size, s_pak_file) == size);
}
static uint32_t     s_pak_count        = 0;
static uint32_t     s_shader_mem_bytes = 0;
uint32_t            g_gx2_shader_lru_clock = 0;
static uint32_t     s_shader_evicts    = 0;
static NvnProgram **s_tracked_progs     = NULL;
static uint32_t     s_tracked_progs_n   = 0;
static uint32_t     s_tracked_progs_cap = 0;

// ================================================================== WCB1 compiler-constant sidecar
#define WCB1_MAGIC   0x57434231u  // "WCB1"
#define WCB1_VERSION 1u

typedef struct Wcb1Header {
    uint32_t magic;
    uint32_t version;
    uint32_t count;
    uint32_t data_bytes;
} Wcb1Header;

typedef struct Wcb1Entry {
    uint64_t hash;
    uint32_t data_off;
    uint32_t raw_size;
} Wcb1Entry;

static Wcb1Entry *s_cb1_entries    = NULL;
static uint8_t   *s_cb1_data       = NULL;
static uint32_t   s_cb1_count      = 0;
static uint32_t   s_cb1_data_bytes = 0;

static void load_cb1_sidecar(const char *pak_path) {
    char cb1_path[256];
    const char *slash = strrchr(pak_path, '/');
    if (slash) {
        size_t dir_len = (size_t)(slash - pak_path) + 1u;
        if (dir_len + sizeof("wiiu_shader_cb1.bin") > sizeof cb1_path) return;
        memcpy(cb1_path, pak_path, dir_len);
        memcpy(cb1_path + dir_len, "wiiu_shader_cb1.bin", sizeof("wiiu_shader_cb1.bin"));
    } else {
        snprintf(cb1_path, sizeof cb1_path, "wiiu_shader_cb1.bin");
    }

    Wcb1Header hdr;
    Wcb1Entry *entries      = NULL;
    uint8_t   *raw_data     = NULL;
    uint8_t   *fsa_file_buf = NULL;
    bool       loaded_raw   = false;

#ifdef __WIIU__
    if (s_pak_fs.client_ready) {
        FSFileHandle cb1_fh = 0;
        if (pak_fs_open_handle(cb1_path, &cb1_fh)) {
            FSStat st __attribute__((aligned(64)));
            memset(&st, 0, sizeof st);
            if (FSGetStatFile(&s_pak_fs.client, &s_pak_fs.cmd, cb1_fh, &st, FS_ERROR_FLAG_ALL) == FS_STATUS_OK &&
                st.size >= (uint32_t)sizeof(Wcb1Header) && st.size <= (17u * 1024u * 1024u)) {
                size_t alloc_sz = ((size_t)st.size + 63u) & ~63u;
                fsa_file_buf = (uint8_t *)wiiu_mem2_alloc(alloc_sz, 64u);
                if (fsa_file_buf && pak_fs_read_direct(cb1_fh, 0u, fsa_file_buf, st.size)) {
                    memcpy(&hdr, fsa_file_buf, sizeof hdr);
                    hdr.magic      = pak_be32(hdr.magic);
                    hdr.version    = pak_be32(hdr.version);
                    hdr.count      = pak_be32(hdr.count);
                    hdr.data_bytes = pak_be32(hdr.data_bytes);
                    uint64_t need_bytes = (uint64_t)sizeof(Wcb1Header) +
                                          (uint64_t)hdr.count * (uint64_t)sizeof(Wcb1Entry) +
                                          (uint64_t)hdr.data_bytes;
                    if (hdr.magic != WCB1_MAGIC || hdr.version != WCB1_VERSION ||
                        hdr.count == 0u || hdr.count > 65536u ||
                        hdr.data_bytes == 0u || hdr.data_bytes > 16u * 1024u * 1024u) {
                        LOG("[gx2/shader] invalid WCB1 header in '%s' (magic=0x%08x ver=%u cnt=%u bytes=%u)\n",
                            cb1_path, hdr.magic, hdr.version, hdr.count, hdr.data_bytes);
                        FSCloseFile(&s_pak_fs.client, &s_pak_fs.cmd, cb1_fh, FS_ERROR_FLAG_ALL);
                        wiiu_mem2_free(fsa_file_buf);
                        return;
                    }
                    if (need_bytes > (uint64_t)st.size) {
                        LOG("[gx2/shader] truncated WCB1 sidecar '%s'\n", cb1_path);
                        FSCloseFile(&s_pak_fs.client, &s_pak_fs.cmd, cb1_fh, FS_ERROR_FLAG_ALL);
                        wiiu_mem2_free(fsa_file_buf);
                        return;
                    }
                    entries = (Wcb1Entry *)wiiu_mem2_alloc(hdr.count * sizeof(Wcb1Entry), 64u);
                    if (!entries) {
                        FSCloseFile(&s_pak_fs.client, &s_pak_fs.cmd, cb1_fh, FS_ERROR_FLAG_ALL);
                        wiiu_mem2_free(fsa_file_buf);
                        return;
                    }
                    memcpy(entries, fsa_file_buf + sizeof(Wcb1Header), hdr.count * sizeof(Wcb1Entry));
                    raw_data   = fsa_file_buf + sizeof(Wcb1Header) + hdr.count * sizeof(Wcb1Entry);
                    loaded_raw = true;
                } else {
                    wiiu_mem2_free(fsa_file_buf);
                    fsa_file_buf = NULL;
                }
            }
            FSCloseFile(&s_pak_fs.client, &s_pak_fs.cmd, cb1_fh, FS_ERROR_FLAG_ALL);
        }
    }
#endif

    if (!loaded_raw) {
        FILE *f = fopen(cb1_path, "rb");
        if (!f) {
            LOG("[gx2/shader] CB1 sidecar '%s' not found (WUSH shaders will bind zero CB1)\n", cb1_path);
            return;
        }

        if (fread(&hdr, 1, sizeof hdr, f) != sizeof hdr) {
            fclose(f);
            return;
        }
        hdr.magic      = pak_be32(hdr.magic);
        hdr.version    = pak_be32(hdr.version);
        hdr.count      = pak_be32(hdr.count);
        hdr.data_bytes = pak_be32(hdr.data_bytes);

        if (hdr.magic != WCB1_MAGIC || hdr.version != WCB1_VERSION ||
            hdr.count == 0u || hdr.count > 65536u || hdr.data_bytes == 0u || hdr.data_bytes > 16u * 1024u * 1024u) {
            LOG("[gx2/shader] invalid WCB1 header in '%s' (magic=0x%08x ver=%u cnt=%u bytes=%u)\n",
                cb1_path, hdr.magic, hdr.version, hdr.count, hdr.data_bytes);
            fclose(f);
            return;
        }

        entries  = (Wcb1Entry *)wiiu_mem2_alloc(hdr.count * sizeof(Wcb1Entry), 64u);
        raw_data = (uint8_t *)wiiu_mem2_alloc(hdr.data_bytes, 64u);
        if (!entries || !raw_data) {
            wiiu_mem2_free(entries);
            wiiu_mem2_free(raw_data);
            fclose(f);
            return;
        }

        bool ok = (fread(entries, sizeof(Wcb1Entry), hdr.count, f) == hdr.count) &&
                  (fread(raw_data, 1, hdr.data_bytes, f) == hdr.data_bytes);
        fclose(f);
        if (!ok) {
            wiiu_mem2_free(entries);
            wiiu_mem2_free(raw_data);
            LOG("[gx2/shader] truncated WCB1 sidecar '%s'\n", cb1_path);
            return;
        }
    }

    if (!ACNH_HOST_BE) {
        for (uint32_t i = 0; i < hdr.count; i++) {
            entries[i].hash     = pak_be64(entries[i].hash);
            entries[i].data_off = pak_be32(entries[i].data_off);
            entries[i].raw_size = pak_be32(entries[i].raw_size);
        }
    }

    // Pad/align every CB1 entry to 256 bytes once at load so gx2_replay binds CB1 zero-copy
    uint64_t aligned_total = 0ull;
    for (uint32_t i = 0; i < hdr.count; i++) {
        uint32_t off = entries[i].data_off;
        uint32_t sz  = entries[i].raw_size;
        if (sz == 0u || off > hdr.data_bytes || sz > hdr.data_bytes - off) {
            entries[i].data_off = 0u;
            entries[i].raw_size = 0u;
            continue;
        }
        uint32_t padded = (sz + 255u) & ~255u;
        if (padded == 0u) padded = 256u;
        aligned_total += (uint64_t)padded;
    }
    if (aligned_total == 0ull || aligned_total > 32ull * 1024ull * 1024ull) {
        wiiu_mem2_free(entries);
        if (fsa_file_buf) wiiu_mem2_free(fsa_file_buf);
        else              wiiu_mem2_free(raw_data);
        LOG("[gx2/shader] invalid aligned WCB1 size (%llu B) in '%s'\n",
            (unsigned long long)aligned_total, cb1_path);
        return;
    }

    uint8_t *aligned_data = (uint8_t *)wiiu_mem2_alloc((size_t)aligned_total, GX2_UNIFORM_BLOCK_ALIGNMENT);
    if (!aligned_data) {
        wiiu_mem2_free(entries);
        if (fsa_file_buf) wiiu_mem2_free(fsa_file_buf);
        else              wiiu_mem2_free(raw_data);
        return;
    }
    memset(aligned_data, 0, (size_t)aligned_total);

    uint32_t cur_off = 0u;
    for (uint32_t i = 0; i < hdr.count; i++) {
        uint32_t off = entries[i].data_off;
        uint32_t sz  = entries[i].raw_size;
        if (sz == 0u) continue;
        uint32_t padded = (sz + 255u) & ~255u;
        if (padded == 0u) padded = 256u;
        memcpy(aligned_data + cur_off, raw_data + off, sz);
        entries[i].data_off = cur_off;
        entries[i].raw_size = padded;
        cur_off += padded;
    }
    if (fsa_file_buf) wiiu_mem2_free(fsa_file_buf);
    else              wiiu_mem2_free(raw_data);

    GX2Invalidate(GX2_INVALIDATE_MODE_CPU | GX2_INVALIDATE_MODE_UNIFORM_BLOCK,
                  aligned_data, (uint32_t)aligned_total);

    s_cb1_entries    = entries;
    s_cb1_data       = aligned_data;
    s_cb1_count      = hdr.count;
    s_cb1_data_bytes = (uint32_t)aligned_total;

    uint32_t total_kib = (uint32_t)((hdr.count * sizeof(Wcb1Entry) + aligned_total + 1023ull) >> 10);
    LOG("[gx2/shader] loaded CB1 sidecar '%s': %u entries, %u B 256B-aligned (%u KiB MEM2, zero-copy)\n",
        cb1_path, s_cb1_count, s_cb1_data_bytes, total_kib);
}

const uint8_t *gx2_shader_cb1_lookup(uint64_t hash, uint32_t *out_size) {
    if (out_size) *out_size = 0u;
    if (!s_cb1_entries || !s_cb1_data || s_cb1_count == 0u || !hash) return NULL;
    uint32_t lo = 0u, hi = s_cb1_count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        uint64_t mh = s_cb1_entries[mid].hash;
        if (mh == hash) {
            uint32_t off = s_cb1_entries[mid].data_off;
            uint32_t sz  = s_cb1_entries[mid].raw_size;
            if (sz == 0u || off > s_cb1_data_bytes || sz > s_cb1_data_bytes - off) return NULL;
            if (out_size) *out_size = sz;
            return s_cb1_data + off;
        }
        if (mh < hash) lo = mid + 1u;
        else           hi = mid;
    }
    return NULL;
}

// Built-in minimal fallback & fullscreen-triangle clear shaders so bring-up NEVER crashes
// and color clears avoid GX2ClearColor SQ pipeline drains on real Latte hardware
static GX2VertexShader s_fallback_vs;
static GX2PixelShader  s_fallback_solid_ps;
static GX2PixelShader  s_fallback_tex_ps;
static Gx2ShaderProg   s_fallback_solid_prog;
static Gx2ShaderProg   s_fallback_tex_prog;
static GX2VertexShader s_clear_vs;
static GX2PixelShader  s_clear_ps;
static Gx2ShaderProg   s_clear_color_prog;
static GX2UniformBlock s_clear_ps_ub = { "ClearUbo", 14u, 16u };
static Gx2ShaderProg  *s_cas_prog = NULL;
static Gx2ShaderProg   s_fxaa_prog;
static void           *s_fallback_vs_code = NULL;
static void           *s_fallback_ps_code = NULL;
static void           *s_clear_vs_code    = NULL;
static void           *s_clear_ps_code    = NULL;
static bool            s_shader_alloc_pinned = false;

static inline void *shader_mem2_alloc(size_t size, size_t align) {
    if (!s_shader_alloc_pinned) {
        void *p = wiiu_mem2_movie_alloc(size, align);
        if (p) return p;
    }
    return wiiu_mem2_alloc(size, align);
}

static inline void shader_mem2_free(void *ptr) {
    wiiu_mem2_free(ptr);
}

// Deduplicated missing-shader hash logger
#define MAX_MISSING_LOG 256u
static struct { uint64_t vs, fs; } s_missing_hashes[MAX_MISSING_LOG];
static uint32_t s_missing_count        = 0;
static uint32_t s_materialize_err_logs = 0;

static void log_missing_once(uint64_t vs, uint64_t fs) {
    for (uint32_t i = 0; i < s_missing_count; i++) {
        if (s_missing_hashes[i].vs == vs && s_missing_hashes[i].fs == fs) return;
    }
    if (s_missing_count < MAX_MISSING_LOG) {
        s_missing_hashes[s_missing_count].vs = vs;
        s_missing_hashes[s_missing_count].fs = fs;
        s_missing_count++;
    }
    LOG("[gx2/shader] uncached Maxwell pair vs=%016llx fs=%016llx -> fallback\n",
        (unsigned long long)vs, (unsigned long long)fs);
}

static void log_materialize_error(uint64_t vs, uint64_t fs, uint32_t gsh_size) {
    s_materialize_err_logs++;
    if (s_materialize_err_logs <= 32u || (s_materialize_err_logs % 64u) == 0u) {
        LOG("[gx2/shader] ERROR: failed to materialize cached pair vs=%016llx fs=%016llx (gsh=%u B, mem2_free=%zu KiB, movie_free=%zu KiB)\n",
            (unsigned long long)vs, (unsigned long long)fs,
            (unsigned)gsh_size,
            wiiu_mem2_free_bytes() >> 10,
            wiiu_mem2_movie_free_bytes() >> 10);
    }
}

// ================================================================== GFD (.gsh) loader via WUT gfd.h
static bool load_gsh_into_prog(const void *gsh_blob, Gx2ShaderProg *out, uint32_t *out_mem_bytes) {
    if (!gsh_blob || !out) return false;
    if (out_mem_bytes) *out_mem_bytes = 0u;

    GX2VertexShader *vs = NULL;
    GX2PixelShader  *ps = NULL;
    uint32_t has_vs = GFDGetVertexShaderCount(gsh_blob);
    uint32_t has_ps = GFDGetPixelShaderCount(gsh_blob);
    uint32_t mem_bytes = 0u;

    if (has_vs > 0) {
        uint32_t hdr_sz = GFDGetVertexShaderHeaderSize(0, gsh_blob);
        uint32_t prg_sz = GFDGetVertexShaderProgramSize(0, gsh_blob);
        if (hdr_sz && prg_sz) {
            vs = (GX2VertexShader *)shader_mem2_alloc(hdr_sz, 64u);
            void *prog = shader_mem2_alloc(prg_sz, GX2_SHADER_PROGRAM_ALIGNMENT);
            if (vs && prog && GFDGetVertexShader(vs, prog, 0, gsh_blob)) {
                vs->mode = GX2_SHADER_MODE_UNIFORM_BLOCK;
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, vs->program, vs->size);
                mem_bytes += hdr_sz + prg_sz;
            } else {
                wiiu_mem2_free(vs);
                wiiu_mem2_free(prog);
                vs = NULL;
            }
        }
    }

    if (has_ps > 0) {
        uint32_t hdr_sz = GFDGetPixelShaderHeaderSize(0, gsh_blob);
        uint32_t prg_sz = GFDGetPixelShaderProgramSize(0, gsh_blob);
        if (hdr_sz && prg_sz) {
            ps = (GX2PixelShader *)shader_mem2_alloc(hdr_sz, 64u);
            void *prog = shader_mem2_alloc(prg_sz, GX2_SHADER_PROGRAM_ALIGNMENT);
            if (ps && prog && GFDGetPixelShader(ps, prog, 0, gsh_blob)) {
                ps->mode = GX2_SHADER_MODE_UNIFORM_BLOCK;
                // Hardware-aware Latte R700 vs Cemu 2.6 fixup for gl_FrontFacing (FRONT_FACE_ENA=1):
                // - Real Wii U (Latte R700): SPI requires NUM_INTERP > ff_addr, num_spi_ps_input_cntl > ff_addr,
                //   ps_gprs > ff_addr, and spi_ps_input_cntls[ff_addr] = 0x780 (SEMANTIC=0x80 | DEFAULT_VAL=3 | FLAT_SHADE=1)
                //   so R[ff_addr].x is populated for gl_FrontFacing (fixes white clothing / two-sided washout).
                // - Cemu 2.6 + MoltenVK: LatteDecompiler ALWAYS injects `R[ff_addr].x = gl_FrontFacing ? 1.0 : 0.0`
                //   from FRONT_FACE_ENA=1 alone, and ALSO emits an unmatched `in vec4 passParameterSem128` (user(locnN))
                //   when NUM_INTERP includes the SEMANTIC=0x80 slot, causing MoltenVK pipeline compile Error -3
                //   (black trees/roofs) whenever R[ff_addr].y/z/w isn't dead-code-eliminated. Strip ONLY on Cemu!
                if (ps->regs.spi_ps_in_control_1 & 0x100u) {
                    uint32_t ff_addr = (ps->regs.spi_ps_in_control_1 >> 12) & 0x1Fu;
                    uint32_t need_nin = ff_addr + 1u;
                    uint32_t cur_nin = ps->regs.spi_ps_in_control_0 & 0x3Fu;
                    if ((ps->regs.sq_pgm_resources_ps & 0xFFu) < need_nin) {
                        ps->regs.sq_pgm_resources_ps = (ps->regs.sq_pgm_resources_ps & ~0xFFu) | need_nin;
                    }
                    if (g_gx2_is_real_wiiu) {
                        if (cur_nin < need_nin) {
                            ps->regs.spi_ps_in_control_0 = (ps->regs.spi_ps_in_control_0 & ~0x3Fu) | need_nin;
                        }
                        if (ps->regs.num_spi_ps_input_cntl < need_nin) {
                            ps->regs.num_spi_ps_input_cntl = need_nin;
                        }
                        uint32_t fc = ps->regs.spi_ps_input_cntls[ff_addr];
                        if (fc == 0u || fc == 0x480u) {
                            ps->regs.spi_ps_input_cntls[ff_addr] = 0x780u;
                        }
                    } else if (cur_nin == need_nin && ps->regs.num_spi_ps_input_cntl == need_nin) {
                        uint32_t fc = ps->regs.spi_ps_input_cntls[ff_addr];
                        if (fc == 0x780u || fc == 0x480u) {
                            ps->regs.spi_ps_in_control_0 = (ps->regs.spi_ps_in_control_0 & ~0x3Fu) | ff_addr;
                            ps->regs.num_spi_ps_input_cntl = ff_addr;
                            ps->regs.spi_ps_input_cntls[ff_addr] = 0u;
                        }
                    }
                }
                GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, ps->program, ps->size);
                mem_bytes += hdr_sz + prg_sz;
            } else {
                wiiu_mem2_free(ps);
                wiiu_mem2_free(prog);
                ps = NULL;
            }
        }
    }

    if ((has_vs && !vs) || (has_ps && !ps) || (!vs && !ps)) {
        if (vs) { wiiu_mem2_free(vs->program); wiiu_mem2_free(vs); }
        if (ps) { wiiu_mem2_free(ps->program); wiiu_mem2_free(ps); }
        return false;
    }
    out->vs           = vs;
    out->ps           = ps;
    out->is_fallback  = false;
    out->owns_shaders = true;
    if (out_mem_bytes) *out_mem_bytes = mem_bytes;
    return true;
}

// Scan R700/Latte CF microcode (LE32 words) for CF_ALU KCACHE_MODE0/1 byte bounds per bank [0..15].
// Returns true ONLY when zero KCACHE_LOCK_LOOP_INDEX (mode==3), zero CF_ALU_EXTENDED / ALT_CONST,
// and zero constant-buffer VFETCH (RID >= 128) instructions are present.
// Any bank accessed via relative KCache indexing (src0_rel/src1_rel/src2_rel with sel in 128..191)
// leaves kc_max[bank] == 0 so precompute_prog_tables() conservatively retains full GX2UniformBlock size.
static bool scan_r700_kcache_bounds(const void *program, uint32_t prog_size, uint32_t kc_max[16]) {
    memset(kc_max, 0, 16u * sizeof(uint32_t));
    if (!program || prog_size < 8u) return false;
    const uint8_t *code = (const uint8_t *)program;
    uint32_t n_qwords     = prog_size >> 3;
    uint32_t clause_limit = n_qwords;
    uint32_t rel_mask     = 0u;
    for (uint32_t i = 0u; i < clause_limit; i++) {
        uint32_t w0 = le_ld32(code + i * 8u);
        uint32_t w1 = le_ld32(code + i * 8u + 4u);
        if ((w1 >> 29) & 1u) {
            uint32_t cf_inst = (w1 >> 26) & 0xFu;
            if (cf_inst == 0xCu || ((w1 >> 25) & 1u)) {
                return false; // conservative bail on CF_ALU_EXTENDED or ALT_CONST
            }
            uint32_t addr = w0 & 0x3FFFFFu;
            if (addr > i && addr < clause_limit) clause_limit = addr;
            uint32_t b0 = (w0 >> 22) & 0xFu;
            uint32_t b1 = (w0 >> 26) & 0xFu;
            uint32_t m0 = (w0 >> 30) & 0x3u;
            uint32_t m1 = w1 & 0x3u;
            uint32_t a0 = (w1 >> 2) & 0xFFu;
            uint32_t a1 = (w1 >> 10) & 0xFFu;
            if (m0 == 3u || m1 == 3u) return false; // KCACHE_LOCK_LOOP_INDEX
            if (m0 == 1u || m0 == 2u) {
                uint32_t end0 = (a0 + m0) << 8;
                if (end0 > kc_max[b0]) kc_max[b0] = end0;
            }
            if (m1 == 1u || m1 == 2u) {
                uint32_t end1 = (a1 + m1) << 8;
                if (end1 > kc_max[b1]) kc_max[b1] = end1;
            }
            if (m0 != 0u || m1 != 0u) {
                uint32_t alu_cnt = ((w1 >> 18) & 0x7Fu) + 1u;
                uint32_t q       = addr;
                uint32_t end_q   = addr + alu_cnt;
                if (end_q > n_qwords) end_q = n_qwords;
                while (q < end_q) {
                    int max_lit = -1;
                    while (q < end_q) {
                        uint32_t aw0 = le_ld32(code + q * 8u);
                        uint32_t aw1 = le_ld32(code + q * 8u + 4u);
                        uint32_t s0_sel = aw0 & 0x1FFu;
                        uint32_t s0_rel = (aw0 >> 9) & 1u;
                        uint32_t s0_ch  = (aw0 >> 10) & 3u;
                        uint32_t s1_sel = (aw0 >> 13) & 0x1FFu;
                        uint32_t s1_rel = (aw0 >> 22) & 1u;
                        uint32_t s1_ch  = (aw0 >> 23) & 3u;
                        uint32_t last   = (aw0 >> 31) & 1u;
                        bool     is_op3 = (((aw1 >> 15) & 7u) != 0u);
                        if (s0_sel == 253u && (int)s0_ch > max_lit) max_lit = (int)s0_ch;
                        if (s1_sel == 253u && (int)s1_ch > max_lit) max_lit = (int)s1_ch;
                        if (s0_rel) {
                            if (s0_sel >= 128u && s0_sel < 160u)      rel_mask |= (1u << b0);
                            else if (s0_sel >= 160u && s0_sel < 192u) rel_mask |= (1u << b1);
                        }
                        if (s1_rel) {
                            if (s1_sel >= 128u && s1_sel < 160u)      rel_mask |= (1u << b0);
                            else if (s1_sel >= 160u && s1_sel < 192u) rel_mask |= (1u << b1);
                        }
                        if (is_op3) {
                            uint32_t s2_sel = aw1 & 0x1FFu;
                            uint32_t s2_rel = (aw1 >> 9) & 1u;
                            uint32_t s2_ch  = (aw1 >> 10) & 3u;
                            if (s2_sel == 253u && (int)s2_ch > max_lit) max_lit = (int)s2_ch;
                            if (s2_rel) {
                                if (s2_sel >= 128u && s2_sel < 160u)      rel_mask |= (1u << b0);
                                else if (s2_sel >= 160u && s2_sel < 192u) rel_mask |= (1u << b1);
                            }
                        }
                        q++;
                        if (last) break;
                    }
                    if (max_lit >= 0) {
                        q += (uint32_t)((max_lit >> 1) + 1);
                    }
                }
            }
        } else {
            uint32_t inst = (w1 >> 23) & 0x7Fu;
            if (inst == 0x01u || inst == 0x02u || inst == 0x03u) {
                uint32_t addr = w0 & 0xFFFFFFu;
                if (addr > i && addr < clause_limit) clause_limit = addr;
                uint32_t cnt = (((w1 >> 10) & 0x7u) | (((w1 >> 19) & 0x1u) << 3)) + 1u;
                for (uint32_t t = 0u; t < cnt; t++) {
                    uint32_t off = addr * 8u + t * 16u;
                    if (off + 4u > prog_size) break;
                    uint32_t vw0 = le_ld32(code + off);
                    uint32_t op  = vw0 & 0x1Fu;
                    uint32_t rid = (vw0 >> 8) & 0xFFu;
                    if ((op == 0u || op == 1u) && rid >= 128u) {
                        return false; // VFETCH constant buffer RID >= 128
                    }
                }
            }
            if (((w1 >> 21) & 1u) && (inst == 0x00u || inst == 0x27u || inst == 0x28u || inst == 0x29u)) {
                break; // END_OF_PROGRAM
            }
        }
    }
    if (rel_mask != 0u) {
        for (uint32_t b = 0u; b < 16u; b++) {
            if (rel_mask & (1u << b)) kc_max[b] = 0u;
        }
    }
    return true;
}

static bool precompute_prog_tables(Gx2ShaderProg *p) {
    ShaderPakEntry *pak = &p->pak;
    if (pak->vs_tex_count > SHADER_PAK_MAX_TEX) {
        LOG("[gx2/shader] WARNING: clamped vs_tex_count %u -> %u (vs=%016llx)\n",
            (unsigned)pak->vs_tex_count, (unsigned)SHADER_PAK_MAX_TEX, (unsigned long long)p->vs_hash);
        pak->vs_tex_count = (uint8_t)SHADER_PAK_MAX_TEX;
    }
    if (pak->fs_tex_count > SHADER_PAK_MAX_TEX) {
        LOG("[gx2/shader] WARNING: clamped fs_tex_count %u -> %u (fs=%016llx)\n",
            (unsigned)pak->fs_tex_count, (unsigned)SHADER_PAK_MAX_TEX, (unsigned long long)p->fs_hash);
        pak->fs_tex_count = (uint8_t)SHADER_PAK_MAX_TEX;
    }
    if (pak->fs_rscale_bind != SHADER_PAK_BIND_NONE && pak->fs_rscale_bind >= 16u) {
        LOG("[gx2/shader] WARNING: invalid fs_rscale_bind=%u rejected (vs=%016llx fs=%016llx)\n",
            (unsigned)pak->fs_rscale_bind, (unsigned long long)p->vs_hash, (unsigned long long)p->fs_hash);
        pak->fs_rscale_bind = SHADER_PAK_BIND_NONE;
    }
    {
        uint8_t vs_rscale_bind = shader_pak_vs_rscale_bind(pak);
        if (vs_rscale_bind != SHADER_PAK_BIND_NONE && vs_rscale_bind >= 16u) {
            LOG("[gx2/shader] WARNING: invalid vs_rscale_bind=%u rejected (vs=%016llx fs=%016llx)\n",
                (unsigned)vs_rscale_bind, (unsigned long long)p->vs_hash, (unsigned long long)p->fs_hash);
            pak->vs_rscale_bind_plus1 = 0u;
        }
    }
    for (int stage = 0; stage < 2; stage++) {
        p->used_ubo_mask[stage] = 0u;
        p->used_tex_mask[stage] = 0u;
        memset(p->ubo_to_bind[stage], SHADER_PAK_BIND_NONE, sizeof p->ubo_to_bind[stage]);

        const uint8_t *cbuf_map = (stage == 0) ? pak->vs_cbuf_map : pak->fs_cbuf_map;
        uint8_t cn = 0u;
        for (uint32_t k = 0; k < SHADER_PAK_MAX_CBUFS; k++) {
            uint8_t bind = cbuf_map[k];
            if (bind != SHADER_PAK_BIND_NONE) {
                if ((bind & SHADER_PAK_BIND_TEX_FLAG) ? ((bind & 0x7Fu) >= 16u) : (bind >= 16u)) {
                    LOG("[gx2/shader] WARNING: invalid cbuf bind=0x%02x ignored (stage=%d k=%u)\n",
                        (unsigned)bind, stage, (unsigned)k);
                    continue;
                }
                p->cbuf_k[stage][cn]    = (uint8_t)k;
                p->cbuf_bind[stage][cn] = bind;
                cn++;
                if (k >= 3u) {
                    uint32_t ubo_idx = k - 3u;
                    p->used_ubo_mask[stage]        |= (1u << ubo_idx);
                    p->ubo_to_bind[stage][ubo_idx]  = bind;
                }
            }
        }
        p->cbuf_cnt[stage] = cn;

        const uint8_t *tex_map = (stage == 0) ? pak->vs_tex_map : pak->fs_tex_map;
        memset(p->tex_slot_to_unit[stage], 0xFF, sizeof p->tex_slot_to_unit[stage]);
        p->tex_slot_unique[stage] = true;
        uint8_t tn = 0u;
        for (uint32_t i = 0; i < SHADER_PAK_MAX_TEX; i++) {
            uint8_t unit = tex_map[i];
            if (unit != SHADER_PAK_BIND_NONE) {
                if (unit >= 16u) {
                    LOG("[gx2/shader] WARNING: invalid tex unit=%u ignored (stage=%d i=%u)\n",
                        (unsigned)unit, stage, (unsigned)i);
                    continue;
                }
                uint32_t nvn_slot = i;
                if (stage == 0) {
                    nvn_slot = shader_pak_vs_tex_slot(pak, i);
                } else if (stage == 1 && pak->fs_tex_handle_off[i] >= 0x20u) {
                    nvn_slot = (uint32_t)((pak->fs_tex_handle_off[i] - 0x20u) >> 3);
                }
                p->tex_slot[stage][tn]  = (uint8_t)(nvn_slot < 32u ? nvn_slot : 32u);
                p->tex_unit[stage][tn]  = unit;
                p->tex_tslot[stage][tn] = (uint8_t)i;
                if (nvn_slot < 32u) {
                    p->used_tex_mask[stage] |= (1u << nvn_slot);
                    if (p->tex_slot_to_unit[stage][nvn_slot] == 0xFFu) {
                        p->tex_slot_to_unit[stage][nvn_slot] = unit;
                    } else if (p->tex_slot_to_unit[stage][nvn_slot] != unit) {
                        p->tex_slot_unique[stage] = false;
                    }
                } else {
                    p->tex_slot_unique[stage] = false;
                }
                tn++;
            }
        }
        p->tex_cnt[stage] = tn;
    }
    p->cb1_ptr[0] = gx2_shader_cb1_lookup(p->vs_hash, &p->cb1_sz[0]);
    p->cb1_ptr[1] = gx2_shader_cb1_lookup(p->fs_hash, &p->cb1_sz[1]);
    p->cb1_tex[0] = NULL;
    p->cb1_tex[1] = NULL;

    // Populate per-stage/bind clamped UBO sizes from GX2UniformBlock + R700 CF_ALU KCache scan
    // (0 = fallback 65536u). Cuts 64 KiB over-staging down to exact shader read bounds (256..2560 B)!
    memset(p->ubo_max_sz, 0, sizeof p->ubo_max_sz);
    for (int stage = 0; stage < 2; stage++) {
        uint32_t ub_cnt = (stage == 0) ? (p->vs ? p->vs->uniformBlockCount : 0u)
                                       : (p->ps ? p->ps->uniformBlockCount : 0u);
        const GX2UniformBlock *ubs = (stage == 0) ? (p->vs ? p->vs->uniformBlocks : NULL)
                                                  : (p->ps ? p->ps->uniformBlocks : NULL);
        if (ubs) {
            for (uint32_t i = 0u; i < ub_cnt; i++) {
                uint32_t loc = ubs[i].offset;
                uint32_t raw = ubs[i].size;
                if (loc < 16u && raw > 0u) {
                    uint32_t aligned = (raw + 255u) & ~255u;
                    if (aligned > 0u && aligned < 65536u) {
                        p->ubo_max_sz[stage][loc] = (uint16_t)aligned;
                    }
                }
            }
        }
        const void *prog_ptr = (stage == 0) ? (p->vs ? p->vs->program : NULL)
                                            : (p->ps ? p->ps->program : NULL);
        uint32_t    prog_sz  = (stage == 0) ? (p->vs ? p->vs->size : 0u)
                                            : (p->ps ? p->ps->size : 0u);
        uint32_t kc_max[16];
        if (prog_ptr && prog_sz >= 8u && scan_r700_kcache_bounds(prog_ptr, prog_sz, kc_max)) {
            for (uint32_t b = 0u; b < 16u; b++) {
                if (kc_max[b] > 0u && kc_max[b] < 65536u) {
                    uint32_t cur = p->ubo_max_sz[stage][b];
                    if (cur == 0u || kc_max[b] < cur) {
                        p->ubo_max_sz[stage][b] = (uint16_t)kc_max[b];
                    }
                }
            }
        }
    }

    uint16_t vs_amask = 0u;
    if (p->vs) {
        uint32_t nsem = p->vs->regs.num_sq_vtx_semantic;
        if (nsem > 32u) nsem = 32u;
        for (uint32_t i = 0u; i < nsem; i++) {
            uint32_t sem = p->vs->regs.sq_vtx_semantic[i];
            if (sem < 16u) vs_amask |= (uint16_t)(1u << sem);
        }
    }
    p->vs_attrib_mask = vs_amask;

    uint32_t vs_gprs = p->vs ? (p->vs->regs.sq_pgm_resources_vs & 0xFFu) : 0u;
    // Static 0x30/0xC8 (48 VS / 200 PS) covers every shader <= 48 VS GPRs (max in ACNH is 42)
    // with ZERO mode switches; escalate to 0x50/0xA8 (80 VS / 168 PS) for 49..80 VS GPRs.
    // Hardware SQ partition caps VS at 0x50 (80) GPRs: reject > 80 to prevent Latte SQ hang!
    if (vs_gprs > 80u) {
        LOG("[gx2/shader] WARNING: rejecting vs=%016llx fs=%016llx with vs_gprs=%u (>80) to prevent Latte SQ hang\n",
            (unsigned long long)p->vs_hash, (unsigned long long)p->fs_hash, (unsigned)vs_gprs);
        return false;
    }
    p->gpr_tier = (vs_gprs > 48u) ? 1 : 0;
    return true;
}

static bool track_nvn_program(NvnProgram *prog) {
    if (!prog) return false;
    for (uint32_t i = 0; i < s_tracked_progs_n; i++) {
        if (s_tracked_progs[i] == prog) return true;
    }
    if (s_tracked_progs_n == s_tracked_progs_cap) {
        uint32_t ncap = s_tracked_progs_cap ? (s_tracked_progs_cap * 2u) : 128u;
        NvnProgram **np = (NvnProgram **)realloc(s_tracked_progs, (size_t)ncap * sizeof(NvnProgram *));
        if (!np) return false;
        s_tracked_progs     = np;
        s_tracked_progs_cap = ncap;
    }
    s_tracked_progs[s_tracked_progs_n++] = prog;
    return true;
}

void gx2_shaders_forget_program(const NvnProgram *prog) {
    if (!prog || !s_tracked_progs || s_tracked_progs_n == 0u) return;
    for (uint32_t i = 0; i < s_tracked_progs_n; i++) {
        if (s_tracked_progs[i] == prog) {
            s_tracked_progs[i] = s_tracked_progs[s_tracked_progs_n - 1u];
            s_tracked_progs_n--;
            return;
        }
    }
}

static void untrack_shader_prog_from_nvn_progs(const Gx2ShaderProg *sp) {
    if (!sp || !s_tracked_progs) return;
    for (uint32_t i = 0; i < s_tracked_progs_n; i++) {
        NvnProgram *np = s_tracked_progs[i];
        if (np->backend == (void *)sp) {
            np->backend           = NULL;
            np->stages[0].backend = NULL;
        }
        if (np->stages[1].backend == (void *)sp) {
            np->stages[1].backend = NULL;
            np->stages[2].backend = NULL;
        }
    }
}

static uint32_t shader_mem_budget_bytes(void) {
    uint32_t mem2_mb = wiiu_platform_mem2_total_mb();
    if (g_gx2_retail_mem_policy || g_gx2_is_real_wiiu || (mem2_mb > 0u && mem2_mb <= 900u)) {
        return SHADER_MEM_BUDGET_RETAIL_BYTES;
    }
    if (wiiu_mem2_free_bytes() < (24u * 1024u * 1024u)) {
        return SHADER_MEM_BUDGET_RETAIL_BYTES;
    }
    return SHADER_MEM_BUDGET_BYTES;
}

static void evict_pak_slot(PakSlot *v) {
    Gx2ShaderProg *p = v->prog;
    if (p) {
        gx2_replay_forget_shader_prog(p);
        untrack_shader_prog_from_nvn_progs(p);
        if (p->owns_shaders) {
            if (p->vs) { shader_mem2_free(p->vs->program); shader_mem2_free(p->vs); p->vs = NULL; }
            if (p->ps) { shader_mem2_free(p->ps->program); shader_mem2_free(p->ps); p->ps = NULL; }
        }
        p->cb1_tex[0]   = NULL;
        p->cb1_tex[1]   = NULL;
        p->owns_shaders = false;
        shader_mem2_free(p);
        v->prog = NULL;
    }
    v->loaded = false;
    if (s_shader_mem_bytes >= v->mem_bytes) s_shader_mem_bytes -= v->mem_bytes;
    else                                    s_shader_mem_bytes = 0u;
    v->mem_bytes = 0u;
    s_shader_evicts++;
}

static size_t shader_trim_to_on_owner_impl(size_t target_bytes, uint64_t min_frame_age,
                                           bool gpu_drained, uint32_t *out_evicted) {
    if (out_evicted) *out_evicted = 0u;
    if (!s_pak_slots || s_pak_count == 0u) return 0u;
    uint32_t target = (target_bytes >= (size_t)0xFFFFFFFFu) ? 0xFFFFFFFFu : (uint32_t)target_bytes;
    if (s_shader_mem_bytes <= target) return 0u;

    uint32_t mem_before = s_shader_mem_bytes;
    uint32_t ev_before  = s_shader_evicts;
    OSTime   retired    = g_gx2.initialized ? GX2GetRetiredTimeStamp() : 0;
    uint64_t cur_frame  = g_gx2.frame_count;

    while (s_shader_mem_bytes > target) {
        int victim = -1;
        for (uint32_t i = 0; i < s_pak_count; i++) {
            PakSlot *s = &s_pak_slots[i];
            Gx2ShaderProg *sp = s->prog;
            if (!s->loaded || s->pinned || !sp || !sp->owns_shaders || s->mem_bytes == 0u) continue;
            if (min_frame_age > 0ull &&
                (cur_frame <= min_frame_age || sp->last_used_frame >= cur_frame - min_frame_age)) continue;
            if (!gpu_drained && g_gx2.initialized && sp->last_used_ts > retired) continue;
            if (victim < 0 || (int32_t)(sp->lru_tick - s_pak_slots[victim].prog->lru_tick) < 0) {
                victim = (int)i;
            }
        }
        if (victim < 0) break;
        evict_pak_slot(&s_pak_slots[victim]);
    }
    if (out_evicted) *out_evicted = s_shader_evicts - ev_before;
    return (mem_before > s_shader_mem_bytes) ? (size_t)(mem_before - s_shader_mem_bytes) : 0u;
}

typedef struct ShaderTrimReq {
    size_t   target_bytes;
    uint64_t min_frame_age;
    size_t   freed_bytes;
    uint32_t evicted;
} ShaderTrimReq;

static void shader_trim_to_owner_cb(void *arg) {
    ShaderTrimReq *req = (ShaderTrimReq *)arg;
    bool gpu_drained = false;
    if (req->target_bytes == 0u) {
        gpu_drained = gx2_drain_completed();
    }
    req->freed_bytes = shader_trim_to_on_owner_impl(req->target_bytes, req->min_frame_age, gpu_drained, &req->evicted);
}

static size_t gx2_shader_trim_to_ex(size_t target_bytes, uint64_t min_frame_age) {
    if (!s_pak_slots || s_pak_count == 0u) return 0u;
    ShaderTrimReq req = {
        .target_bytes  = target_bytes,
        .min_frame_age = min_frame_age,
        .freed_bytes   = 0u,
        .evicted       = 0u,
    };
    if (!g_gx2.initialized || !g_gx2.owner_thread ||
        __atomic_load_n(&g_gx2.rpc_shutdown, __ATOMIC_ACQUIRE)) {
        return 0u;
    }
    if (OSGetCurrentThread() == g_gx2.owner_thread) {
        shader_trim_to_owner_cb(&req);
    } else {
        gx2_exec_on_owner(shader_trim_to_owner_cb, &req);
    }
    if (req.evicted > 0u) {
        wiiu_mem2_free_cache_invalidate();
        LOG("[gx2/shader] trim_to(%zu KiB, age>=%llu): evicted %u shaders (-%zu KiB, now %u KiB)\n",
            target_bytes >> 10, (unsigned long long)min_frame_age,
            req.evicted, req.freed_bytes >> 10, s_shader_mem_bytes >> 10);
    }
    return req.freed_bytes;
}

size_t gx2_shader_trim_to(size_t target_bytes) {
    return gx2_shader_trim_to_ex(target_bytes, (target_bytes == 0u) ? 0ull : 300ull);
}

static void gx2_shader_reclaim_cb(void) {
    if (wiiu_mem2_movie_is_draining()) {
        // Movie slab drain: MUST guarantee full 22.6 MiB contiguous movie_slab for H264DEC.
        gx2_shader_trim_to(0u);
        return;
    }
    // Tier-1 gentle reclaim: evict only cold shaders (age >= 180 frames) down to 1024 KiB target
    // so hot scene shaders stay cached instead of nuking all ~142 shaders and stalling on SD reload.
    gx2_shader_trim_to_ex(1024u << 10, 180ull);
}

static void gx2_shader_reclaim_aggressive_cb(void) {
    // Tier-2 aggressive fallback (priority 50): only runs when gentle trim + cmdbuf + fs cache
    // still could not satisfy a MEM2 allocation (skip during movie drain already handled at prio 20).
    if (wiiu_mem2_movie_is_draining()) return;
    gx2_shader_trim_to(0u);
}

void gx2_shaders_clear_cb1_tex_ptrs(void) {
    if (!s_pak_slots || s_pak_count == 0u) return;
    for (uint32_t i = 0u; i < s_pak_count; i++) {
        Gx2ShaderProg *p = s_pak_slots[i].prog;
        if (p) {
            p->cb1_tex[0] = NULL;
            p->cb1_tex[1] = NULL;
        }
    }
}

static void shader_cache_trim_lru(uint32_t incoming_bytes) {
    if (!s_pak_slots || s_pak_count == 0u) return;
    uint32_t budget = shader_mem_budget_bytes();
    if (s_shader_mem_bytes + incoming_bytes <= budget) return;
    uint32_t target = (budget * 3u) / 4u;
    if (target + incoming_bytes > budget) {
        target = (budget > incoming_bytes) ? (budget - incoming_bytes) : 0u;
    }
    if (budget >= (2560u << 10) && target < (2560u << 10)) {
        target = (2560u << 10);
    }
    uint32_t evicted = 0u;
    shader_trim_to_on_owner_impl(target, 30ull, false, &evicted);
    if (s_shader_mem_bytes + incoming_bytes > budget) {
        uint32_t evicted_hot = 0u;
        shader_trim_to_on_owner_impl(target, 4ull, false, &evicted_hot);
        evicted += evicted_hot;
    }
    if (evicted > 0u && (s_shader_evicts <= 8u || (s_shader_evicts % 32u) == 0u)) {
        LOG("[gx2/shader] LRU evicted %u (total=%u, mem=%u KiB, budget=%u KiB)\n",
            evicted, s_shader_evicts, s_shader_mem_bytes >> 10, budget >> 10);
    }
}

static bool pak_slot_materialize(PakSlot *slot) {
    if (slot->loaded) {
        Gx2ShaderProg *p = slot->prog;
        bool ok = (p != NULL && (p->vs != NULL || p->ps != NULL));
        if (ok && p->last_used_frame != g_gx2.frame_count) {
            p->lru_tick        = ++g_gx2_shader_lru_clock;
            p->last_used_frame = g_gx2.frame_count;
            p->last_used_ts    = g_gx2.submit_ts_cache;
        }
        return ok;
    }
    if (!pak_is_open() || slot->meta.gsh_size == 0u) {
        slot->loaded = false;
        slot->prog   = NULL;
        return false;
    }
    shader_cache_trim_lru(slot->meta.gsh_size + (uint32_t)sizeof(Gx2ShaderProg));

    // Use the dedicated 64B-aligned 64 KiB scratch buffer (separate from s_pak_fs.bounce)
    // for 99.83% of shaders (zero heap allocations on AcnhGx2Owner); route oversized .gsh
    // blobs through shader_mem2_alloc (movie slab -> MEM2, never raw malloc).
    bool  blob_heap = !(s_pak_gsh_scratch != NULL && slot->meta.gsh_size <= PAK_GSH_SCRATCH_SIZE);
    void *blob      = blob_heap ? shader_mem2_alloc(slot->meta.gsh_size, 64u)
                                : (void *)s_pak_gsh_scratch;
    if (!blob) {
        slot->loaded = false;
        slot->prog   = NULL;
        return false;
    }
    if (!pak_read_at(slot->meta.gsh_offset, blob, slot->meta.gsh_size)) {
        if (blob_heap) shader_mem2_free(blob);
        slot->loaded = false;
        slot->prog   = NULL;
        return false;
    }
    Gx2ShaderProg *p = (Gx2ShaderProg *)shader_mem2_alloc(sizeof(Gx2ShaderProg), 16u);
    if (!p) {
        if (blob_heap) shader_mem2_free(blob);
        slot->loaded = false;
        slot->prog   = NULL;
        return false;
    }
    memset(p, 0, sizeof(*p));
    p->vs_hash      = slot->meta.vs_hash;
    p->fs_hash      = slot->meta.fs_hash;
    p->pak          = slot->meta;
    p->has_pak_meta = true;
    uint32_t mem_bytes = 0u;
    bool ok = load_gsh_into_prog(blob, p, &mem_bytes);
    if (blob_heap) shader_mem2_free(blob);
    if (ok && precompute_prog_tables(p)) {
        uint32_t total_mem  = mem_bytes + (uint32_t)sizeof(Gx2ShaderProg);
        slot->prog          = p;
        slot->mem_bytes     = total_mem;
        slot->loaded        = true;
        s_shader_mem_bytes += total_mem;
        p->lru_tick         = ++g_gx2_shader_lru_clock;
        p->last_used_frame  = g_gx2.frame_count;
        p->last_used_ts     = g_gx2.submit_ts_cache;
        return true;
    }
    if (ok) {
        if (p->owns_shaders) {
            if (p->vs) { shader_mem2_free(p->vs->program); shader_mem2_free(p->vs); }
            if (p->ps) { shader_mem2_free(p->ps->program); shader_mem2_free(p->ps); }
        }
    }
    shader_mem2_free(p);
    slot->loaded = false;
    slot->prog   = NULL;
    return false;
}

// Wave U3/W.10: Embedded CafeGLSL + r600_audit.py verified 1-pass Luma-FXAA 3.11 Console present GFD (.gsh).
// Generated & audited by tools/shaders/gen_fxaa_present_gsh.py (vs=3 GPR/1 stack, ps=9 GPR/0 stack,
// 2 TEX clauses [5 luma + 4 +-0.5/+-2.0 inner/outer span], 0.0312 floor + smoothstep, 0 errors/warnings/hazards;
// shares CasUbo binding 0 & fs_tri VS with CAS present).
static const uint8_t s_fxaa_present_gsh[2600] __attribute__((aligned(64))) = {
    0x47u, 0x66u, 0x78u, 0x32u, 0x00u, 0x00u, 0x00u, 0x20u, 0x00u, 0x00u, 0x00u, 0x07u, 0x00u, 0x00u, 0x00u, 0x01u,
    0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x42u, 0x4Cu, 0x4Bu, 0x7Bu, 0x00u, 0x00u, 0x00u, 0x20u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x03u, 0x00u, 0x00u, 0x01u, 0xA4u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x01u, 0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u,
    0xFFu, 0xFFu, 0xFFu, 0x8Au, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
    0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
    0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x00u, 0x00u, 0x00u, 0x00u, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
    0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0xFFu,
    0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu,
    0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu,
    0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu,
    0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu,
    0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu,
    0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu,
    0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0xFFu,
    0x00u, 0x00u, 0x00u, 0xFFu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x0Eu, 0x00u, 0x00u, 0x00u, 0x10u,
    0x00u, 0x00u, 0x00u, 0x18u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0xD0u, 0x60u, 0x01u, 0x34u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x02u, 0xD0u, 0x60u, 0x01u, 0x3Cu, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x0Fu, 0xFFu, 0xCAu, 0x70u, 0x01u, 0x5Cu,
    0x00u, 0x00u, 0x00u, 0x09u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xCAu, 0x70u, 0x01u, 0x64u,
    0x00u, 0x00u, 0x00u, 0x09u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x69u, 0x6Eu, 0x5Fu, 0x70u,
    0x6Fu, 0x73u, 0x00u, 0x00u, 0x69u, 0x6Eu, 0x5Fu, 0x75u, 0x76u, 0x00u, 0x00u, 0x00u, 0xD0u, 0x60u, 0x00u, 0xF8u,
    0xD0u, 0x60u, 0x01u, 0x08u, 0xCAu, 0x70u, 0x01u, 0x3Cu, 0xCAu, 0x70u, 0x01u, 0x4Cu, 0x7Du, 0x42u, 0x4Cu, 0x4Bu,
    0x00u, 0x00u, 0x00u, 0x28u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x6Cu, 0xD0u, 0x60u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x10u, 0xD0u, 0x60u, 0x01u, 0x5Cu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x04u,
    0xD0u, 0x60u, 0x01u, 0x6Cu, 0x42u, 0x4Cu, 0x4Bu, 0x7Bu, 0x00u, 0x00u, 0x00u, 0x20u, 0x00u, 0x00u, 0x00u, 0x01u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x05u, 0x00u, 0x00u, 0x00u, 0x18u, 0x00u, 0x00u, 0x00u, 0x01u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x80u, 0x89u, 0x00u, 0x40u, 0x01u, 0xC0u,
    0x08u, 0x0Bu, 0x00u, 0x94u, 0x3Cu, 0xA0u, 0x00u, 0xC0u, 0x08u, 0x0Bu, 0x20u, 0x94u, 0x42u, 0x4Cu, 0x4Bu, 0x7Bu,
    0x00u, 0x00u, 0x00u, 0x20u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x06u,
    0x00u, 0x00u, 0x01u, 0xACu, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x20u, 0x00u, 0x09u,
    0x00u, 0x00u, 0x00u, 0x02u, 0x10u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u,
    0x00u, 0x00u, 0x00u, 0x8Au, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x0Fu, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x06u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x01u,
    0xD0u, 0x60u, 0x00u, 0xE8u, 0x00u, 0x00u, 0x00u, 0x02u, 0xD0u, 0x60u, 0x00u, 0xF4u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0xD0u, 0x60u, 0x01u, 0x1Cu, 0x00u, 0x00u, 0x00u, 0x01u,
    0xD0u, 0x60u, 0x01u, 0x24u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x00u, 0xCAu, 0x70u, 0x01u, 0x30u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x20u,
    0xCAu, 0x70u, 0x01u, 0x38u, 0x00u, 0x00u, 0x00u, 0x0Bu, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x04u,
    0x00u, 0x00u, 0x00u, 0x00u, 0xCAu, 0x70u, 0x01u, 0x44u, 0x00u, 0x00u, 0x00u, 0x0Bu, 0x00u, 0x00u, 0x00u, 0x01u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x0Fu, 0xFFu,
    0xCAu, 0x70u, 0x01u, 0x58u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x43u, 0x61u, 0x73u, 0x55u,
    0x62u, 0x6Fu, 0x00u, 0x00u, 0x5Fu, 0x43u, 0x61u, 0x73u, 0x50u, 0x61u, 0x72u, 0x61u, 0x6Du, 0x73u, 0x00u, 0x00u,
    0x5Fu, 0x4Du, 0x61u, 0x69u, 0x6Eu, 0x54u, 0x65u, 0x78u, 0x5Fu, 0x54u, 0x65u, 0x78u, 0x65u, 0x6Cu, 0x53u, 0x69u,
    0x7Au, 0x65u, 0x00u, 0x00u, 0x5Fu, 0x4Du, 0x61u, 0x69u, 0x6Eu, 0x54u, 0x65u, 0x78u, 0x00u, 0x00u, 0x00u, 0x00u,
    0xD0u, 0x60u, 0x00u, 0xB4u, 0xD0u, 0x60u, 0x00u, 0xBCu, 0xD0u, 0x60u, 0x00u, 0xCCu, 0xD0u, 0x60u, 0x00u, 0xD4u,
    0xCAu, 0x70u, 0x00u, 0xE8u, 0xCAu, 0x70u, 0x00u, 0xF4u, 0xCAu, 0x70u, 0x01u, 0x08u, 0xCAu, 0x70u, 0x01u, 0x24u,
    0x7Du, 0x42u, 0x4Cu, 0x4Bu, 0x00u, 0x00u, 0x00u, 0x28u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x64u,
    0xD0u, 0x60u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x34u, 0xD0u, 0x60u, 0x01u, 0x30u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x08u, 0xD0u, 0x60u, 0x01u, 0x64u, 0x42u, 0x4Cu, 0x4Bu, 0x7Bu, 0x00u, 0x00u, 0x00u, 0x20u,
    0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x07u, 0x00u, 0x00u, 0x06u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x03u, 0x00u, 0x00u, 0x00u, 0x00u, 0x06u, 0x00u, 0x00u, 0x40u, 0x00u, 0x00u, 0x70u, 0xA0u,
    0x24u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x80u, 0x80u, 0x2Eu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x98u, 0xA1u,
    0x96u, 0x00u, 0x00u, 0x00u, 0x00u, 0x0Cu, 0x80u, 0x80u, 0x9Eu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x84u, 0xA0u,
    0x00u, 0x80u, 0x02u, 0xC0u, 0x88u, 0x0Au, 0x20u, 0x94u, 0x81u, 0xA4u, 0x1Fu, 0x00u, 0x00u, 0x07u, 0x00u, 0x40u,
    0x81u, 0xA8u, 0x1Fu, 0x80u, 0x00u, 0x07u, 0x00u, 0x60u, 0x0Au, 0xD7u, 0x23u, 0x3Cu, 0x00u, 0x00u, 0x00u, 0x00u,
    0xFEu, 0x28u, 0x1Fu, 0x00u, 0x81u, 0x84u, 0x23u, 0x00u, 0xFEu, 0x2Cu, 0x1Fu, 0x80u, 0x81u, 0x88u, 0x23u, 0x20u,
    0xFCu, 0x00u, 0x90u, 0x00u, 0x10u, 0x01u, 0xC0u, 0x00u, 0xFCu, 0x00u, 0x10u, 0x00u, 0x10u, 0x01u, 0xC0u, 0x20u,
    0x00u, 0xC0u, 0x1Fu, 0x00u, 0x10u, 0x01u, 0x00u, 0x40u, 0x00u, 0xC4u, 0x9Fu, 0x80u, 0x10u, 0x01u, 0x00u, 0x60u,
    0x01u, 0xC0u, 0x9Fu, 0x02u, 0x10u, 0x00u, 0xE0u, 0x00u, 0x01u, 0xC4u, 0x1Fu, 0x82u, 0x10u, 0x00u, 0xE0u, 0x20u,
    0x00u, 0xC8u, 0x1Fu, 0x00u, 0x10u, 0x03u, 0xA0u, 0x00u, 0x00u, 0xCCu, 0x9Fu, 0x80u, 0x10u, 0x03u, 0xA0u, 0x20u,
    0xFEu, 0xC0u, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xFEu, 0xC4u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x20u,
    0xFEu, 0xC4u, 0x00u, 0x02u, 0x00u, 0x00u, 0x00u, 0x40u, 0xFEu, 0xC0u, 0x80u, 0x82u, 0x00u, 0x00u, 0x00u, 0x60u,
    0xFEu, 0x08u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x00u, 0xFEu, 0x00u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x20u,
    0xFEu, 0x04u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x40u, 0xFEu, 0x0Cu, 0x1Fu, 0x80u, 0x80u, 0x02u, 0x00u, 0x60u,
    0xFEu, 0xE0u, 0x80u, 0x00u, 0x10u, 0x03u, 0x20u, 0x00u, 0xFEu, 0xECu, 0x00u, 0x00u, 0x10u, 0x03u, 0x20u, 0x20u,
    0xFEu, 0xE4u, 0x00u, 0x00u, 0x10u, 0x03u, 0x20u, 0x40u, 0xFEu, 0xE8u, 0x80u, 0x80u, 0x10u, 0x03u, 0x20u, 0x60u,
    0xFEu, 0x08u, 0x00u, 0x00u, 0x90u, 0x0Cu, 0x00u, 0x00u, 0xFEu, 0x00u, 0x00u, 0x00u, 0x90u, 0x0Cu, 0x00u, 0x20u,
    0xFEu, 0x04u, 0x00u, 0x00u, 0x90u, 0x0Cu, 0x00u, 0x40u, 0xFEu, 0x0Cu, 0x00u, 0x80u, 0x90u, 0x0Cu, 0x00u, 0x60u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x05u, 0x00u, 0x04u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x01u, 0x00u, 0x03u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0x10u, 0x24u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x01u, 0x00u, 0x02u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0xA0u, 0x49u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x01u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0xA0u, 0x49u, 0x00u, 0x00u, 0x00u, 0x00u, 0x04u, 0xA0u, 0x1Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x00u,
    0x04u, 0xA4u, 0x9Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x20u, 0x04u, 0xA8u, 0x1Fu, 0x01u, 0x90u, 0x28u, 0xC0u, 0x4Fu,
    0xF8u, 0x00u, 0x1Fu, 0x80u, 0x80u, 0x28u, 0x00u, 0x60u, 0x87u, 0x16u, 0x99u, 0x3Eu, 0xA2u, 0x45u, 0x16u, 0x3Fu,
    0xD5u, 0x78u, 0xE9u, 0x3Du, 0x00u, 0x00u, 0x00u, 0x00u, 0x03u, 0xA0u, 0x1Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x00u,
    0x03u, 0xA4u, 0x9Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x20u, 0x03u, 0xA8u, 0x1Fu, 0x01u, 0x80u, 0x28u, 0x00u, 0x40u,
    0xF8u, 0x00u, 0x1Fu, 0x80u, 0x90u, 0x28u, 0xC0u, 0x6Fu, 0x87u, 0x16u, 0x99u, 0x3Eu, 0xA2u, 0x45u, 0x16u, 0x3Fu,
    0xD5u, 0x78u, 0xE9u, 0x3Du, 0x00u, 0x00u, 0x00u, 0x00u, 0x02u, 0xA0u, 0x1Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x00u,
    0x02u, 0xA4u, 0x9Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x20u, 0x02u, 0xA8u, 0x1Fu, 0x01u, 0x90u, 0x28u, 0xA0u, 0x4Fu,
    0xF8u, 0x00u, 0x1Fu, 0x80u, 0x80u, 0x28u, 0x00u, 0x60u, 0x87u, 0x16u, 0x99u, 0x3Eu, 0xA2u, 0x45u, 0x16u, 0x3Fu,
    0xD5u, 0x78u, 0xE9u, 0x3Du, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0xA0u, 0x1Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x00u,
    0x01u, 0xA4u, 0x9Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x20u, 0x01u, 0xA8u, 0x1Fu, 0x01u, 0x90u, 0x28u, 0x80u, 0x4Fu,
    0xF8u, 0x00u, 0x1Fu, 0x80u, 0x80u, 0x28u, 0x00u, 0x60u, 0x87u, 0x16u, 0x99u, 0x3Eu, 0xA2u, 0x45u, 0x16u, 0x3Fu,
    0xD5u, 0x78u, 0xE9u, 0x3Du, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0xA0u, 0x1Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x00u,
    0x00u, 0xA4u, 0x9Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x20u, 0x00u, 0xA8u, 0x1Fu, 0x01u, 0x80u, 0x28u, 0x00u, 0x40u,
    0xF8u, 0x00u, 0x1Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x60u, 0x7Eu, 0xCCu, 0x1Fu, 0x80u, 0x10u, 0x03u, 0xA0u, 0x6Fu,
    0x87u, 0x16u, 0x99u, 0x3Eu, 0xA2u, 0x45u, 0x16u, 0x3Fu, 0xD5u, 0x78u, 0xE9u, 0x3Du, 0x00u, 0x00u, 0x00u, 0x00u,
    0xFEu, 0xA0u, 0x0Fu, 0x01u, 0x80u, 0x02u, 0x04u, 0x00u, 0x7Eu, 0xCCu, 0x1Fu, 0x00u, 0x10u, 0x00u, 0x80u, 0x2Fu,
    0xFEu, 0xA0u, 0x0Fu, 0x01u, 0x00u, 0x03u, 0x04u, 0x40u, 0xFEu, 0xA0u, 0x0Fu, 0x01u, 0x10u, 0x00u, 0x84u, 0x6Fu,
    0x7Eu, 0x8Cu, 0x0Fu, 0x81u, 0x80u, 0x02u, 0x00u, 0x20u, 0xFFu, 0xC0u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x00u,
    0x7Cu, 0xA8u, 0x0Fu, 0x01u, 0x00u, 0x00u, 0x00u, 0x20u, 0x7Eu, 0x8Cu, 0x0Fu, 0x01u, 0x00u, 0x00u, 0x08u, 0x40u,
    0x7Du, 0xCCu, 0x1Fu, 0x81u, 0x00u, 0x03u, 0x00u, 0x60u, 0x7Cu, 0xC4u, 0x9Fu, 0x02u, 0x10u, 0x00u, 0xA0u, 0x0Fu,
    0x7Eu, 0xC8u, 0x9Fu, 0x01u, 0x10u, 0x03u, 0x00u, 0x21u, 0x7Eu, 0xC8u, 0x1Fu, 0x00u, 0x90u, 0x02u, 0xA0u, 0x40u,
    0xFEu, 0x88u, 0x8Fu, 0x03u, 0x10u, 0x00u, 0xA0u, 0x6Fu, 0xFEu, 0x88u, 0x8Fu, 0x81u, 0x00u, 0x00u, 0x00u, 0x60u,
    0xFFu, 0xA0u, 0x1Fu, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0xFEu, 0xA8u, 0x9Fu, 0x00u, 0x00u, 0x01u, 0x00u, 0x20u,
    0xFEu, 0xCCu, 0x1Fu, 0x00u, 0x13u, 0x03u, 0x80u, 0x4Fu, 0xFEu, 0xC8u, 0x9Fu, 0x82u, 0x10u, 0x00u, 0x80u, 0x6Fu,
    0x00u, 0x00u, 0x00u, 0x3Du, 0x00u, 0x00u, 0x00u, 0x3Eu, 0xFEu, 0xA0u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x20u,
    0xFDu, 0xC4u, 0x9Fu, 0x80u, 0x80u, 0x02u, 0x00u, 0x40u, 0x00u, 0x00u, 0x00u, 0x3Cu, 0x24u, 0x97u, 0xFFu, 0x3Cu,
    0xFEu, 0xA8u, 0x1Fu, 0x00u, 0xFEu, 0x98u, 0x62u, 0x0Fu, 0x7Cu, 0xCCu, 0x1Fu, 0x03u, 0x10u, 0x00u, 0x80u, 0x2Fu,
    0x7Cu, 0xC8u, 0x9Fu, 0x80u, 0x10u, 0x00u, 0x80u, 0x4Fu, 0x00u, 0x00u, 0xC0u, 0x3Fu, 0x00u, 0x00u, 0x00u, 0x00u,
    0xFEu, 0x00u, 0x00u, 0x80u, 0x00u, 0x33u, 0x00u, 0x60u, 0x7Cu, 0xE4u, 0x1Fu, 0x00u, 0x10u, 0x01u, 0x80u, 0x8Fu,
    0x7Cu, 0x08u, 0x00u, 0x80u, 0x00u, 0x33u, 0x00u, 0x60u, 0x7Du, 0xECu, 0x1Fu, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u,
    0xFEu, 0xA0u, 0x1Fu, 0x00u, 0x10u, 0x01u, 0x80u, 0x2Fu, 0x7Du, 0xE0u, 0x1Fu, 0x00u, 0x00u, 0x01u, 0x00u, 0x40u,
    0xFDu, 0xC4u, 0x1Fu, 0x80u, 0xFDu, 0x88u, 0x62u, 0x6Fu, 0x66u, 0x66u, 0x66u, 0x3Fu, 0x00u, 0x00u, 0x00u, 0xC0u,
    0x00u, 0x00u, 0x40u, 0x40u, 0x00u, 0x00u, 0x00u, 0x00u, 0x7Cu, 0xC0u, 0x9Fu, 0x01u, 0x00u, 0x01u, 0x00u, 0x00u,
    0xFEu, 0xA8u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x20u, 0xFEu, 0xB0u, 0x1Fu, 0x80u, 0x80u, 0x02u, 0x00u, 0x60u,
    0x00u, 0x00u, 0x00u, 0xC0u, 0x00u, 0x00u, 0x00u, 0x00u, 0xFEu, 0xA4u, 0x1Fu, 0x00u, 0x00u, 0x03u, 0x00u, 0x00u,
    0xFEu, 0xACu, 0x1Fu, 0x00u, 0x00u, 0x03u, 0x00u, 0x20u, 0x7Cu, 0xC4u, 0x1Fu, 0x80u, 0x10u, 0x01u, 0xC0u, 0x40u,
    0x00u, 0x00u, 0x00u, 0x40u, 0x00u, 0x00u, 0x00u, 0x00u, 0xFEu, 0xC0u, 0x00u, 0x00u, 0x10u, 0x01u, 0xA0u, 0x0Fu,
    0xFEu, 0xC4u, 0x80u, 0x80u, 0x10u, 0x01u, 0x80u, 0x6Fu, 0xFCu, 0xC0u, 0x9Fu, 0x01u, 0x05u, 0x80u, 0x62u, 0x0Fu,
    0xFCu, 0xC0u, 0x1Fu, 0x00u, 0x05u, 0x84u, 0x62u, 0x2Fu, 0xFDu, 0xC0u, 0x9Fu, 0x01u, 0x05u, 0x80u, 0x62u, 0x4Fu,
    0xFDu, 0xC0u, 0x1Fu, 0x00u, 0x05u, 0x84u, 0x62u, 0x6Fu, 0xFDu, 0xC4u, 0x9Fu, 0x81u, 0x05u, 0x80u, 0x86u, 0x0Fu,
    0x00u, 0x00u, 0x00u, 0xBFu, 0x00u, 0x00u, 0x00u, 0xC0u, 0xFEu, 0x08u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x00u,
    0xFEu, 0x0Cu, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x20u, 0xFDu, 0x80u, 0x8Fu, 0x01u, 0x05u, 0x80u, 0x82u, 0x4Fu,
    0xFEu, 0x00u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x60u, 0xFEu, 0x04u, 0x1Fu, 0x80u, 0x80u, 0x02u, 0x00u, 0x20u,
    0x00u, 0x00u, 0x00u, 0x40u, 0x00u, 0x00u, 0x00u, 0x00u, 0xFEu, 0xE4u, 0x80u, 0x00u, 0x10u, 0x03u, 0x40u, 0x00u,
    0xFEu, 0xECu, 0x00u, 0x00u, 0x10u, 0x03u, 0x00u, 0x20u, 0xFEu, 0xE0u, 0x00u, 0x00u, 0x10u, 0x03u, 0x40u, 0x40u,
    0xFFu, 0xE0u, 0x80u, 0x00u, 0x10u, 0x03u, 0x00u, 0x60u, 0x7Cu, 0x00u, 0x1Fu, 0x80u, 0x80u, 0x02u, 0x00u, 0x40u,
    0xFFu, 0xE0u, 0x00u, 0x00u, 0x10u, 0x03u, 0x24u, 0x00u, 0xFDu, 0xA0u, 0x0Fu, 0x00u, 0x05u, 0x84u, 0x62u, 0x2Fu,
    0x7Cu, 0x08u, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x40u, 0xFDu, 0xA4u, 0x0Fu, 0x80u, 0x05u, 0x84u, 0x62u, 0x6Fu,
    0x00u, 0x00u, 0x00u, 0xC0u, 0x00u, 0x00u, 0x00u, 0x40u, 0xFEu, 0xE8u, 0x00u, 0x00u, 0x10u, 0x03u, 0x00u, 0x00u,
    0xFEu, 0x0Cu, 0x1Fu, 0x00u, 0x80u, 0x02u, 0x00u, 0x20u, 0xFEu, 0x04u, 0x1Fu, 0x80u, 0x80u, 0x02u, 0x00u, 0x60u,
    0xFEu, 0xECu, 0x80u, 0x00u, 0x10u, 0x03u, 0x20u, 0x20u, 0xFEu, 0xE4u, 0x80u, 0x80u, 0x10u, 0x03u, 0x00u, 0x40u,
    0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x02u, 0x00u, 0x03u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0x20u, 0x48u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x02u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0x90u, 0x25u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x01u, 0x00u, 0x01u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x00u, 0x00u, 0x00u, 0x00u, 0x10u, 0x1Du, 0xF0u,
    0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x03u, 0x48u, 0x00u, 0x01u, 0x10u, 0x00u, 0x80u, 0x0Fu,
    0x03u, 0x40u, 0x00u, 0x00u, 0x10u, 0x00u, 0x80u, 0x4Fu, 0x03u, 0x44u, 0x80u, 0x80u, 0x10u, 0x00u, 0x80u, 0x6Fu,
    0x01u, 0x04u, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x08u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x20u,
    0xFCu, 0xC0u, 0x1Fu, 0x01u, 0x10u, 0x01u, 0xA0u, 0x4Fu, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x60u,
    0xFCu, 0xC0u, 0x9Fu, 0x81u, 0x10u, 0x01u, 0xE0u, 0x4Fu, 0x7Cu, 0xC0u, 0x9Fu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x7Cu, 0xCCu, 0x1Fu, 0x00u, 0x00u, 0x00u, 0x00u, 0x20u, 0xFCu, 0x80u, 0x0Fu, 0x00u, 0x10u, 0x01u, 0xC0u, 0x4Fu,
    0x7Cu, 0xC8u, 0x9Fu, 0x81u, 0x00u, 0x00u, 0x00u, 0x60u, 0xFDu, 0xC0u, 0x9Fu, 0x01u, 0x10u, 0x01u, 0x80u, 0x0Fu,
    0xFDu, 0xC0u, 0x1Fu, 0x00u, 0x10u, 0x01u, 0x80u, 0x2Fu, 0xFDu, 0xC0u, 0x9Fu, 0x80u, 0x10u, 0x01u, 0x80u, 0x4Fu,
    0x00u, 0x00u, 0x80u, 0x3Eu, 0x00u, 0x00u, 0x00u, 0x00u, 0xFEu, 0xA0u, 0x1Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x00u,
    0xFEu, 0xA8u, 0x9Fu, 0x00u, 0x80u, 0x28u, 0x00u, 0x20u, 0xFEu, 0xA4u, 0x1Fu, 0x01u, 0x80u, 0x28u, 0x00u, 0x40u,
    0xF8u, 0x00u, 0x1Fu, 0x80u, 0x80u, 0x28u, 0x00u, 0x60u, 0x87u, 0x16u, 0x99u, 0x3Eu, 0xA2u, 0x45u, 0x16u, 0x3Fu,
    0xD5u, 0x78u, 0xE9u, 0x3Du, 0x00u, 0x00u, 0x00u, 0x00u, 0xFEu, 0x00u, 0x81u, 0x00u, 0x00u, 0x07u, 0x00u, 0x20u,
    0x05u, 0xC8u, 0x1Fu, 0x80u, 0x00u, 0x07u, 0x00u, 0x40u, 0xFEu, 0xC4u, 0x1Fu, 0x81u, 0x10u, 0x18u, 0x80u, 0x6Fu,
    0xFEu, 0xACu, 0x0Fu, 0x01u, 0x7Cu, 0x80u, 0x6Fu, 0x0Fu, 0xFEu, 0xECu, 0x0Fu, 0x81u, 0x7Cu, 0x88u, 0x63u, 0x2Fu,
    0xFEu, 0x84u, 0x80u, 0x02u, 0x00u, 0x00u, 0x00u, 0x00u, 0x7Cu, 0xCCu, 0x0Fu, 0x01u, 0x7Cu, 0x84u, 0x63u, 0x2Fu,
    0xFEu, 0x80u, 0x00u, 0x82u, 0x00u, 0x00u, 0x00u, 0x60u, 0x06u, 0xC8u, 0x9Fu, 0x01u, 0x04u, 0x80u, 0xA2u, 0x00u,
    0x06u, 0xC8u, 0x1Fu, 0x00u, 0x04u, 0x84u, 0xA2u, 0x20u, 0xFEu, 0x84u, 0x00u, 0x83u, 0x00u, 0x00u, 0x00u, 0x60u,
    0x06u, 0xC8u, 0x9Fu, 0x81u, 0x04u, 0x88u, 0xA2u, 0x40u, 0x42u, 0x4Cu, 0x4Bu, 0x7Bu, 0x00u, 0x00u, 0x00u, 0x20u,
    0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x01u, 0x00u, 0x00u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x00u, 0x04u, 0x00u, 0x00u, 0x00u, 0x00u,
};

// ================================================================== Built-in fallback shaders
static void init_builtin_fallbacks(void) {
    // Minimal valid R700/Latte CF microcode (stored as Little-Endian 32-bit words in GPU memory),
    // matching CafeGLSL builtin_fallback_solid.gsh hardware invariants (mandatory EXP_DONE: PARAM0,
    // ELEM_SIZE=3, VPM=0, DX10_CLAMP=1, valid VGT reuse regs).
    // VS: CALL_FS, EXP_DONE POS0 R1.xyzw (ELEM_SIZE=3), EXP_DONE PARAM0 R0.0001 (ELEM_SIZE=3, EOP=1)
    static const uint32_t s_minimal_vs_cf[6] = {
        0x00000000u, 0x89800000u, // 00 CALL_FS (BARRIER=1, CF_INST=0x13)
        0xC000A03Cu, 0x94000688u, // 01 EXP_DONE: POS0, R1.xyzw (ELEM_SIZE=3, EOP=0, CF_INST=0x28, BARRIER=1)
        0xC0004000u, 0x94200B24u, // 02 EXP_DONE: PARAM0, R0.0001 (ELEM_SIZE=3, EOP=1, CF_INST=0x28, BARRIER=1)
    };
    // PS: EXP_DONE PIX0 (ARRAY_BASE=0, TYPE=0 PIX, RW_GPR=0 R0, .xyzw, ELEM_SIZE=3, VPM=0, EOP=1)
    static const uint32_t s_minimal_ps_cf[2] = {
        0xC0000000u, 0x94200688u, // 00 EXP_DONE: PIX0, R0.xyzw (ELEM_SIZE=3, VPM=0, EOP=1, CF_INST=0x28, BARRIER=1)
    };

    s_fallback_vs_code = wiiu_mem2_alloc(256u, GX2_SHADER_PROGRAM_ALIGNMENT);
    s_fallback_ps_code = wiiu_mem2_alloc(256u, GX2_SHADER_PROGRAM_ALIGNMENT);
    if (s_fallback_vs_code) {
        memset(s_fallback_vs_code, 0, 256u);
        for (uint32_t i = 0; i < 6u; i++) {
            le_st32((uint8_t *)s_fallback_vs_code + i * 4u, s_minimal_vs_cf[i]);
        }
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, s_fallback_vs_code, 256u);
    }
    if (s_fallback_ps_code) {
        memset(s_fallback_ps_code, 0, 256u);
        for (uint32_t i = 0; i < 2u; i++) {
            le_st32((uint8_t *)s_fallback_ps_code + i * 4u, s_minimal_ps_cf[i]);
        }
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, s_fallback_ps_code, 256u);
    }

    memset(&s_fallback_vs, 0, sizeof s_fallback_vs);
    s_fallback_vs.regs.sq_pgm_resources_vs         = 0x00000102u; // 2 GPRs (R0, R1), stack=1 for CALL_FS
    s_fallback_vs.regs.vgt_vertex_reuse_block_cntl = 0x0000000Eu;
    s_fallback_vs.regs.vgt_hos_reuse_depth         = 0x00000010u;
    s_fallback_vs.regs.num_spi_vs_out_id           = 1u;
    s_fallback_vs.regs.spi_vs_out_id[0]            = 0xFFFFFFFFu;
    s_fallback_vs.regs.sq_vtx_semantic_clear       = 0xFFFFFFFFu;
    s_fallback_vs.regs.num_sq_vtx_semantic         = 1u;
    s_fallback_vs.regs.sq_vtx_semantic[0]          = 0u;
    for (uint32_t i = 1u; i < 32u; i++) s_fallback_vs.regs.sq_vtx_semantic[i] = 0xFFu;
    s_fallback_vs.size                             = 256u;
    s_fallback_vs.program                          = s_fallback_vs_code;
    s_fallback_vs.mode                             = GX2_SHADER_MODE_UNIFORM_BLOCK;

    memset(&s_fallback_solid_ps, 0, sizeof s_fallback_solid_ps);
    s_fallback_solid_ps.regs.sq_pgm_resources_ps = 0x00200002u; // DX10_CLAMP=1, 2 GPRs
    s_fallback_solid_ps.regs.sq_pgm_exports_ps   = 0x00000002u;
    s_fallback_solid_ps.regs.spi_ps_in_control_0 = 0x10000000u;
    s_fallback_solid_ps.regs.cb_shader_mask      = 0x0000000Fu;
    s_fallback_solid_ps.regs.cb_shader_control   = 0x00000001u;
    s_fallback_solid_ps.regs.db_shader_control   = 0x00000010u;
    s_fallback_solid_ps.size                     = 256u;
    s_fallback_solid_ps.program                  = s_fallback_ps_code;
    s_fallback_solid_ps.mode                     = GX2_SHADER_MODE_UNIFORM_BLOCK;

    s_fallback_tex_ps = s_fallback_solid_ps;

    uint16_t fb_amask = 0u;
    {
        uint32_t nsem = s_fallback_vs.regs.num_sq_vtx_semantic;
        if (nsem > 32u) nsem = 32u;
        for (uint32_t i = 0u; i < nsem; i++) {
            uint32_t sem = s_fallback_vs.regs.sq_vtx_semantic[i];
            if (sem < 16u) fb_amask |= (uint16_t)(1u << sem);
        }
    }

    memset(&s_fallback_solid_prog, 0, sizeof s_fallback_solid_prog);
    s_fallback_solid_prog.vs             = &s_fallback_vs;
    s_fallback_solid_prog.ps             = &s_fallback_solid_ps;
    s_fallback_solid_prog.is_fallback    = true;
    s_fallback_solid_prog.has_pak_meta   = false;
    s_fallback_solid_prog.vs_attrib_mask = fb_amask;

    memset(&s_fallback_tex_prog, 0, sizeof s_fallback_tex_prog);
    s_fallback_tex_prog.vs               = &s_fallback_vs;
    s_fallback_tex_prog.ps               = &s_fallback_tex_ps;
    s_fallback_tex_prog.is_fallback      = true;
    s_fallback_tex_prog.has_pak_meta     = false;
    s_fallback_tex_prog.vs_attrib_mask   = fb_amask;

    // Boot-pinned fullscreen-triangle color clear shader matching CafeGLSL real-Latte R700 invariants:
    // - VS MUST emit EXP_DONE: PARAM0 (R700 VS_EXPORT_COUNT=0 encodes 1 param export; omitting PARAM0
    //   leaks SPI parameter cache credits and wedges real Latte silicon!), plus ELEM_SIZE=3,
    //   vgt_vertex_reuse_block_cntl=0xE, vgt_hos_reuse_depth=0x10, and 2 semantics matching fs_tri.
    // - PS uses DX10_CLAMP=1, spi_ps_in_control_0=0x10000000, ELEM_SIZE=3, VPM=0.
    static const uint32_t s_clear_vs_cf[6] = {
        0x00000000u, 0x89800000u, // 00 CALL_FS (BARRIER=1, CF_INST=0x13)
        0xC000A03Cu, 0x94000B08u, // 01 EXP_DONE: POS0, R1.xy01 (ELEM_SIZE=3, EOP=0, CF_INST=0x28, BARRIER=1)
        0xC0004000u, 0x94200B24u, // 02 EXP_DONE: PARAM0, R0.0001 (ELEM_SIZE=3, EOP=1, CF_INST=0x28, BARRIER=1)
    };
    static const uint32_t s_clear_ps_cf[4] = {
        0x43800020u, 0xA00C0000u, // 00 ALU: ADDR(32) CNT(4) KCACHE0(CB14:0-15) (b0=14 << 22 = 0x03800000)
        0xC0000000u, 0x94200688u, // 01 EXP_DONE: PIX0, R0.xyzw (ELEM_SIZE=3, VPM=0, EOP=1, CF_INST=0x28, BARRIER=1)
    };
    static const uint32_t s_clear_ps_alu[8] = {
        0x00000080u, 0x00000C90u, // x: MOV R0.x, KC0[0].x
        0x00000480u, 0x20000C90u, // y: MOV R0.y, KC0[0].y
        0x00000880u, 0x40000C90u, // z: MOV R0.z, KC0[0].z
        0x80000C80u, 0x60000C90u, // w: MOV R0.w, KC0[0].w (LAST=1)
    };

    s_clear_vs_code = wiiu_mem2_alloc(256u, GX2_SHADER_PROGRAM_ALIGNMENT);
    s_clear_ps_code = wiiu_mem2_alloc(512u, GX2_SHADER_PROGRAM_ALIGNMENT);
    if (s_clear_vs_code) {
        memset(s_clear_vs_code, 0, 256u);
        for (uint32_t i = 0u; i < 6u; i++) {
            le_st32((uint8_t *)s_clear_vs_code + i * 4u, s_clear_vs_cf[i]);
        }
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, s_clear_vs_code, 256u);
    }
    if (s_clear_ps_code) {
        memset(s_clear_ps_code, 0, 512u);
        for (uint32_t i = 0u; i < 4u; i++) {
            le_st32((uint8_t *)s_clear_ps_code + i * 4u, s_clear_ps_cf[i]);
        }
        for (uint32_t i = 0u; i < 8u; i++) {
            le_st32((uint8_t *)s_clear_ps_code + 256u + i * 4u, s_clear_ps_alu[i]);
        }
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, s_clear_ps_code, 512u);
    }

    memset(&s_clear_vs, 0, sizeof s_clear_vs);
    s_clear_vs.regs.sq_pgm_resources_vs         = 0x00000103u; // 3 GPRs (R0, R1, R2), stack=1 (matches 2-attrib fs_tri)
    s_clear_vs.regs.vgt_vertex_reuse_block_cntl = 0x0000000Eu;
    s_clear_vs.regs.vgt_hos_reuse_depth         = 0x00000010u;
    s_clear_vs.regs.num_spi_vs_out_id           = 1u;
    s_clear_vs.regs.spi_vs_out_id[0]            = 0xFFFFFFFFu;
    s_clear_vs.regs.sq_vtx_semantic_clear       = 0xFFFFFFFFu;
    s_clear_vs.regs.num_sq_vtx_semantic         = 2u;
    s_clear_vs.regs.sq_vtx_semantic[0]          = 0u;
    s_clear_vs.regs.sq_vtx_semantic[1]          = 1u;
    for (uint32_t i = 2u; i < 32u; i++) s_clear_vs.regs.sq_vtx_semantic[i] = 0xFFu;
    s_clear_vs.size                             = 256u;
    s_clear_vs.program                          = s_clear_vs_code;
    s_clear_vs.mode                             = GX2_SHADER_MODE_UNIFORM_BLOCK;

    memset(&s_clear_ps, 0, sizeof s_clear_ps);
    s_clear_ps.regs.sq_pgm_resources_ps   = 0x00200001u; // DX10_CLAMP=1, 1 GPR (R0), stack=0
    s_clear_ps.regs.sq_pgm_exports_ps     = 0x00000002u;
    s_clear_ps.regs.spi_ps_in_control_0   = 0x10000000u;
    s_clear_ps.regs.cb_shader_mask        = 0x0000000Fu;
    s_clear_ps.regs.cb_shader_control     = 0x00000001u;
    s_clear_ps.regs.db_shader_control     = 0x00000010u;
    s_clear_ps.uniformBlockCount          = 1u;
    s_clear_ps.uniformBlocks              = &s_clear_ps_ub;
    s_clear_ps.size                       = 288u;
    s_clear_ps.program                    = s_clear_ps_code;
    s_clear_ps.mode                       = GX2_SHADER_MODE_UNIFORM_BLOCK;

    memset(&s_clear_color_prog, 0, sizeof s_clear_color_prog);
    s_clear_color_prog.vs             = s_clear_vs_code ? &s_clear_vs : NULL;
    s_clear_color_prog.ps             = s_clear_ps_code ? &s_clear_ps : NULL;
    s_clear_color_prog.is_fallback    = true;
    s_clear_color_prog.has_pak_meta   = false;
    s_clear_color_prog.vs_attrib_mask = 0x0003u;

    // Boot-pinned 1-pass Luma-FXAA present shader in permanent MEM2 (never movie slab!).
    memset(&s_fxaa_prog, 0, sizeof s_fxaa_prog);
    s_shader_alloc_pinned = true;
    if (load_gsh_into_prog(s_fxaa_present_gsh, &s_fxaa_prog, NULL)) {
        s_fxaa_prog.is_fallback    = true;
        s_fxaa_prog.has_pak_meta   = false;
        s_fxaa_prog.vs_attrib_mask = 0x0003u;
    }
    s_shader_alloc_pinned = false;
}

// ================================================================== FetchShader cache
typedef struct FetchCacheEntry {
    uint32_t       key_hash;
    int            nattrib;
    uint16_t       missing_mask;
    uint32_t       attribs[16];
    uint32_t       divisors[16];
    uint32_t       used_streams;
    uint16_t       swap_streams_mask;
    StreamSwapInfo stream_swap[16];
    GX2FetchShader fs;
    void          *prog_buf;
    bool           used;
} FetchCacheEntry;

#define FETCH_CACHE_CAP 512u
static FetchCacheEntry      s_fetch_cache[FETCH_CACHE_CAP];
static const StreamSwapInfo s_empty_stream_swap[16];
static GX2FetchShader       s_fs_tri_fetch;
static void                *s_fs_tri_buf      = NULL;
static bool                 s_fs_tri_ready    = false;
static GX2FetchShader       s_clear_tri_fetch;
static void                *s_clear_tri_buf   = NULL;
static bool                 s_clear_tri_ready = false;

static inline uint64_t fetch_fnv64_u32(uint64_t h, uint32_t v) {
    return (h ^ (uint64_t)v) * 0x100000001B3ull;
}

GX2FetchShader *gx2_fetch_shader_get_ex(uint16_t vs_attrib_mask, const uint32_t *attribs, int nattrib,
                                        const uint32_t streams[][2], int nstream,
                                        const StreamSwapInfo **out_swap,
                                        uint32_t *out_used_streams,
                                        uint16_t *out_swap_mask) {
    if (nattrib < 0)  nattrib = 0;
    if (nattrib > 16) nattrib = 16;
    if (nstream < 0)  nstream = 0;
    if (nstream > 16) nstream = 16;

    uint32_t norm_attribs[16];
    uint32_t norm_divs[16];
    uint16_t bound_mask = 0u;
    // Fast 32-bit multiplicative hash (single mullw per word on PPC32 Espresso)
    uint32_t key = (2166136261u ^ (uint32_t)nattrib) * 0x9e3779b1u;
    for (int i = 0; i < nattrib; i++) {
        uint32_t a      = attribs[i];
        uint32_t fmt    = a & 0xFFu;
        uint32_t stream = (a >> 8) & 0x1Fu;
        uint32_t na     = 0u;
        uint32_t nd     = 0u;
        if (fmt != 0u && stream < 16u) {
            na = a;
            nd = ((int)stream < nstream) ? streams[stream][1] : 0u;
            bound_mask |= (uint16_t)(1u << i);
        }
        norm_attribs[i] = na;
        norm_divs[i]    = nd;
        key = (key ^ na) * 0x9e3779b1u;
        key = (key ^ nd) * 0x9e3779b1u;
    }
    uint16_t missing_mask = (uint16_t)(vs_attrib_mask & (uint16_t)~bound_mask);
    key = (key ^ (uint32_t)missing_mask) * 0x9e3779b1u;
    key ^= key >> 16;
    key *= 0x85ebca6bu;
    key ^= key >> 13;
    if (!key) key = 1u;
    uint32_t mask = FETCH_CACHE_CAP - 1u;
    uint32_t slot = key & mask;

    for (uint32_t probe = 0; probe < FETCH_CACHE_CAP; probe++) {
        FetchCacheEntry *e = &s_fetch_cache[(slot + probe) & mask];
        if (!e->used) {
            GX2AttribStream gx2_attribs[16];
            uint32_t count = 0;
            uint32_t used_streams = 0u;
            int      first_per_vtx_stream = -1;
            int      first_any_stream     = -1;
            uint32_t first_any_div        = 0u;
            VboSwapField tmp_fields[16][16];
            uint8_t      tmp_n[16];
            memset(tmp_n, 0, sizeof tmp_n);
            memset(e->stream_swap, 0, sizeof e->stream_swap);

            for (int i = 0; i < nattrib; i++) {
                uint32_t a      = norm_attribs[i];
                uint32_t fmt    = a & 0xFFu;
                uint32_t stream = (a >> 8) & 0x1Fu;
                uint32_t off    = a >> 13;
                if (fmt == 0u || stream >= 16u) continue;
                used_streams |= (1u << stream);

                GX2EndianSwapMode swap = GX2_ENDIAN_SWAP_NONE;
                uint32_t comp_mask = GX2_SEL_MASK(0, 1, 2, 3);
                GX2AttribFormat gx2_fmt = gx2_attrib_format_from_nvn(fmt, &swap, &comp_mask);
                uint32_t div = norm_divs[i];
                if (first_any_stream < 0) {
                    first_any_stream = (int)stream;
                    first_any_div    = div;
                }
                if (div == 0u && first_per_vtx_stream < 0) {
                    first_per_vtx_stream = (int)stream;
                }

                GX2AttribStream *as = &gx2_attribs[count++];
                memset(as, 0, sizeof *as);
                as->location   = (uint32_t)i;
                as->buffer     = stream;
                as->offset     = off;
                as->format     = gx2_fmt;
                as->type       = div ? GX2_ATTRIB_INDEX_PER_INSTANCE : GX2_ATTRIB_INDEX_PER_VERTEX;
                as->aluDivisor = div;
                as->mask       = comp_mask;
                as->endianSwap = swap;

                // Precompute per-stream swap metadata once per FetchCacheEntry (eliminates rebuild_stream_swap_info!)
                uint32_t nbytes   = gx2_attrib_byte_size(fmt);
                uint32_t hw_width = (nbytes == 3u) ? 4u : (nbytes == 6u) ? 8u : nbytes;
                StreamSwapInfo *si = &e->stream_swap[stream];
                if (off + hw_width > si->max_end) si->max_end = off + hw_width;
                if (swap != GX2_ENDIAN_SWAP_NONE && nbytes >= 2u) {
                    bool dup = false;
                    uint8_t tn = tmp_n[stream];
                    for (uint32_t fi = 0; fi < tn; fi++) {
                        if (tmp_fields[stream][fi].off == (uint16_t)off &&
                            tmp_fields[stream][fi].nbytes == (uint16_t)nbytes &&
                            tmp_fields[stream][fi].swap == (uint8_t)swap) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup && tn < 16u) {
                        VboSwapField *f = &tmp_fields[stream][tmp_n[stream]++];
                        f->off    = (uint16_t)off;
                        f->nbytes = (uint16_t)nbytes;
                        f->swap   = (uint8_t)swap;
                    }
                }
            }
            // Synthesize constant (0,0,0,1) fetches for VS semantic locations not bound by VAO
            // (real Latte SQ leaves unbound vertex input GPRs undefined/uninitialized instead of (0,0,0,1),
            // causing washed-out white island grass when vertex color/weight streams are omitted!).
            if (missing_mask != 0u) {
                uint32_t fb_stream = 0u;
                uint32_t fb_div    = 0u;
                if (first_per_vtx_stream >= 0) {
                    fb_stream = (uint32_t)first_per_vtx_stream;
                    fb_div    = 0u;
                } else if (first_any_stream >= 0) {
                    fb_stream = (uint32_t)first_any_stream;
                    fb_div    = first_any_div;
                } else {
                    fb_stream     = 0u;
                    fb_div        = 0u;
                    used_streams |= 1u;
                }
                if (e->stream_swap[fb_stream].max_end < 1u) {
                    e->stream_swap[fb_stream].max_end = 1u;
                }
                uint32_t mm = (uint32_t)missing_mask;
                while (mm && count < 16u) {
                    uint32_t loc = (uint32_t)__builtin_ctz(mm);
                    mm &= mm - 1u;
                    GX2AttribStream *as = &gx2_attribs[count++];
                    memset(as, 0, sizeof *as);
                    as->location   = loc;
                    as->buffer     = fb_stream;
                    as->offset     = 0u;
                    as->format     = GX2_ATTRIB_FORMAT_UNORM_8;
                    as->type       = fb_div ? GX2_ATTRIB_INDEX_PER_INSTANCE : GX2_ATTRIB_INDEX_PER_VERTEX;
                    as->aluDivisor = fb_div;
                    as->mask       = GX2_SEL_MASK(GX2_SQ_SEL_0, GX2_SQ_SEL_0, GX2_SQ_SEL_0, GX2_SQ_SEL_1);
                    as->endianSwap = GX2_ENDIAN_SWAP_NONE;
                }
            }
            if (nattrib > 0 && used_streams == 0u) used_streams = 1u;

            uint16_t swap_mask = 0u;
            for (int s = 0; s < 16; s++) {
                uint32_t tn = tmp_n[s];
                if (tn == 0u) continue;
                VboSwapField *tf = tmp_fields[s];
                for (uint32_t i = 1u; i < tn; i++) {
                    VboSwapField key_f = tf[i];
                    uint32_t j = i;
                    while (j > 0u) {
                        VboSwapField prev = tf[j - 1u];
                        if (prev.off < key_f.off ||
                            (prev.off == key_f.off && (prev.nbytes < key_f.nbytes ||
                            (prev.nbytes == key_f.nbytes && prev.swap <= key_f.swap)))) {
                            break;
                        }
                        tf[j] = prev;
                        j--;
                    }
                    tf[j] = key_f;
                }
                // Coalesce adjacent fields with the same swap granularity (e.g. consecutive 8in16/8in32 fields)
                // so dense streams stay comfortably within VBO_SWAP_FIELDS_MAX (8) fields.
                uint32_t merged = 0u;
                for (uint32_t i = 0u; i < tn; i++) {
                    uint32_t gran = (tf[i].swap == (uint8_t)GX2_ENDIAN_SWAP_8_IN_16) ? 2u : 4u;
                    if (merged > 0u &&
                        tf[merged - 1u].swap == tf[i].swap &&
                        (tf[merged - 1u].nbytes % gran) == 0u &&
                        (tf[i].nbytes % gran) == 0u &&
                        (uint32_t)tf[merged - 1u].off + (uint32_t)tf[merged - 1u].nbytes == (uint32_t)tf[i].off &&
                        (uint32_t)tf[merged - 1u].nbytes + (uint32_t)tf[i].nbytes <= 0xFFFFu) {
                        tf[merged - 1u].nbytes = (uint16_t)(tf[merged - 1u].nbytes + tf[i].nbytes);
                    } else {
                        tf[merged++] = tf[i];
                    }
                }
                StreamSwapInfo *si = &e->stream_swap[s];
                uint32_t keep = merged;
                if (keep > VBO_SWAP_FIELDS_MAX) {
                    static uint32_t s_swap_ovf_logs = 0u;
                    if (s_swap_ovf_logs < 8u) {
                        s_swap_ovf_logs++;
                        LOG("[gx2/fetch] WARNING: stream %d has %u swapped fields (>%u); clamping\n",
                            s, (unsigned)merged, (unsigned)VBO_SWAP_FIELDS_MAX);
                    }
                    keep = VBO_SWAP_FIELDS_MAX;
                }
                si->num_fields = (uint8_t)keep;
                for (uint32_t i = 0u; i < keep; i++) {
                    si->fields[i] = tf[i];
                }
                swap_mask |= (uint16_t)(1u << s);
                uint64_t sig = 0xcbf29ce484222325ull;
                sig = fetch_fnv64_u32(sig, si->num_fields);
                for (uint32_t i = 0; i < si->num_fields; i++) {
                    uint32_t packed = ((uint32_t)si->fields[i].off << 16)
                                    | ((uint32_t)si->fields[i].nbytes << 4)
                                    | (uint32_t)(si->fields[i].swap & 0xFu);
                    sig = fetch_fnv64_u32(sig, packed);
                }
                si->swap_sig = sig ? sig : 1ull;
            }

            if (count == 0) {
                // Ensure a valid 1-attrib fetch shader even for attribute-less draws
                GX2AttribStream *as = &gx2_attribs[count++];
                memset(as, 0, sizeof *as);
                as->location   = 0;
                as->buffer     = 0;
                as->offset     = 0;
                as->format     = GX2_ATTRIB_FORMAT_FLOAT_32_32_32;
                as->type       = GX2_ATTRIB_INDEX_PER_VERTEX;
                as->mask       = GX2_SEL_MASK(0, 1, 2, 5);
                as->endianSwap = GX2_ENDIAN_SWAP_NONE;
            }
            uint32_t sz = GX2CalcFetchShaderSizeEx(count, GX2_FETCH_SHADER_TESSELLATION_NONE,
                                                   GX2_TESSELLATION_MODE_DISCRETE);
            e->prog_buf = wiiu_mem2_alloc(sz, GX2_SHADER_PROGRAM_ALIGNMENT);
            if (!e->prog_buf) {
                if (out_swap)         *out_swap         = s_empty_stream_swap;
                if (out_used_streams) *out_used_streams = (nattrib > 0) ? 1u : 0u;
                if (out_swap_mask)    *out_swap_mask    = 0u;
                return gx2_fetch_shader_get_fs_tri();
            }
            GX2InitFetchShaderEx(&e->fs, (uint8_t *)e->prog_buf, count, gx2_attribs,
                                 GX2_FETCH_SHADER_TESSELLATION_NONE, GX2_TESSELLATION_MODE_DISCRETE);
            GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, e->prog_buf, sz);
            e->key_hash          = key;
            e->nattrib           = nattrib;
            e->missing_mask      = missing_mask;
            e->used_streams      = used_streams;
            e->swap_streams_mask = swap_mask;
            if (nattrib > 0) {
                memcpy(e->attribs,  norm_attribs, (size_t)nattrib * sizeof(uint32_t));
                memcpy(e->divisors, norm_divs,    (size_t)nattrib * sizeof(uint32_t));
            }
            e->used = true;
            if (out_swap)         *out_swap         = e->stream_swap;
            if (out_used_streams) *out_used_streams = e->used_streams;
            if (out_swap_mask)    *out_swap_mask    = e->swap_streams_mask;
            return &e->fs;
        }
        if (e->key_hash == key && e->nattrib == nattrib && e->missing_mask == missing_mask &&
            (nattrib == 0 ||
             (memcmp(e->attribs,  norm_attribs, (size_t)nattrib * sizeof(uint32_t)) == 0 &&
              memcmp(e->divisors, norm_divs,    (size_t)nattrib * sizeof(uint32_t)) == 0))) {
            if (out_swap)         *out_swap         = e->stream_swap;
            if (out_used_streams) *out_used_streams = e->used_streams;
            if (out_swap_mask)    *out_swap_mask    = e->swap_streams_mask;
            return &e->fs;
        }
    }
    if (out_swap)         *out_swap         = s_empty_stream_swap;
    if (out_used_streams) *out_used_streams = (nattrib > 0) ? 1u : 0u;
    if (out_swap_mask)    *out_swap_mask    = 0u;
    return gx2_fetch_shader_get_fs_tri();
}

GX2FetchShader *gx2_fetch_shader_get(uint16_t vs_attrib_mask, const uint32_t *attribs, int nattrib,
                                     const uint32_t streams[][2], int nstream) {
    return gx2_fetch_shader_get_ex(vs_attrib_mask, attribs, nattrib, streams, nstream, NULL, NULL, NULL);
}

GX2FetchShader *gx2_fetch_shader_get_fs_tri(void) {
    if (s_fs_tri_ready) return &s_fs_tri_fetch;
    GX2AttribStream attrs[2];
    memset(attrs, 0, sizeof attrs);
    // location 0: vec2 pos (host BE floats in cas_vbo -> GX2_ENDIAN_SWAP_DEFAULT)
    attrs[0].location   = 0;
    attrs[0].buffer     = 0;
    attrs[0].offset     = 0;
    attrs[0].format     = GX2_ATTRIB_FORMAT_FLOAT_32_32;
    attrs[0].type       = GX2_ATTRIB_INDEX_PER_VERTEX;
    attrs[0].mask       = GX2_SEL_MASK(0, 1, 4, 5);
    attrs[0].endianSwap = GX2_ENDIAN_SWAP_DEFAULT;
    // location 1: vec2 uv
    attrs[1].location   = 1;
    attrs[1].buffer     = 0;
    attrs[1].offset     = 8;
    attrs[1].format     = GX2_ATTRIB_FORMAT_FLOAT_32_32;
    attrs[1].type       = GX2_ATTRIB_INDEX_PER_VERTEX;
    attrs[1].mask       = GX2_SEL_MASK(0, 1, 4, 5);
    attrs[1].endianSwap = GX2_ENDIAN_SWAP_DEFAULT;

    uint32_t sz = GX2CalcFetchShaderSizeEx(2, GX2_FETCH_SHADER_TESSELLATION_NONE,
                                           GX2_TESSELLATION_MODE_DISCRETE);
    s_fs_tri_buf = wiiu_mem2_alloc(sz, GX2_SHADER_PROGRAM_ALIGNMENT);
    if (s_fs_tri_buf) {
        GX2InitFetchShaderEx(&s_fs_tri_fetch, (uint8_t *)s_fs_tri_buf, 2, attrs,
                             GX2_FETCH_SHADER_TESSELLATION_NONE, GX2_TESSELLATION_MODE_DISCRETE);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, s_fs_tri_buf, sz);
        s_fs_tri_ready = true;
    }
    return &s_fs_tri_fetch;
}

// Dedicated fullscreen-triangle clear fetch shader bound to VBO slot 15 so clears
// never clobber game vertex buffer slot 0 (s_st.last_vbo[0])!
GX2FetchShader *gx2_fetch_shader_get_clear_tri(void) {
    if (s_clear_tri_ready) return &s_clear_tri_fetch;
    GX2AttribStream attrs[2];
    memset(attrs, 0, sizeof attrs);
    attrs[0].location   = 0;
    attrs[0].buffer     = 15;
    attrs[0].offset     = 0;
    attrs[0].format     = GX2_ATTRIB_FORMAT_FLOAT_32_32;
    attrs[0].type       = GX2_ATTRIB_INDEX_PER_VERTEX;
    attrs[0].mask       = GX2_SEL_MASK(0, 1, 4, 5);
    attrs[0].endianSwap = GX2_ENDIAN_SWAP_DEFAULT;
    attrs[1].location   = 1;
    attrs[1].buffer     = 15;
    attrs[1].offset     = 8;
    attrs[1].format     = GX2_ATTRIB_FORMAT_FLOAT_32_32;
    attrs[1].type       = GX2_ATTRIB_INDEX_PER_VERTEX;
    attrs[1].mask       = GX2_SEL_MASK(0, 1, 4, 5);
    attrs[1].endianSwap = GX2_ENDIAN_SWAP_DEFAULT;

    uint32_t sz = GX2CalcFetchShaderSizeEx(2, GX2_FETCH_SHADER_TESSELLATION_NONE,
                                           GX2_TESSELLATION_MODE_DISCRETE);
    s_clear_tri_buf = wiiu_mem2_alloc(sz, GX2_SHADER_PROGRAM_ALIGNMENT);
    if (s_clear_tri_buf) {
        GX2InitFetchShaderEx(&s_clear_tri_fetch, (uint8_t *)s_clear_tri_buf, 2, attrs,
                             GX2_FETCH_SHADER_TESSELLATION_NONE, GX2_TESSELLATION_MODE_DISCRETE);
        GX2Invalidate(GX2_INVALIDATE_MODE_CPU_SHADER, s_clear_tri_buf, sz);
        s_clear_tri_ready = true;
    }
    return &s_clear_tri_fetch;
}

// ================================================================== Sorted binary search on (vs_hash, fs_hash, key_flags)
static int cmp_entry_key(const ShaderPakEntry *e, uint64_t vs_hash, uint64_t fs_hash, uint32_t key_flags) {
    if (e->vs_hash != vs_hash) return (e->vs_hash < vs_hash) ? -1 : 1;
    if (e->fs_hash != fs_hash) return (e->fs_hash < fs_hash) ? -1 : 1;
    if (e->key_flags != key_flags) return (e->key_flags < key_flags) ? -1 : 1;
    return 0;
}

static uint32_t lower_bound_pair(uint64_t vs_hash, uint64_t fs_hash) {
    uint32_t lo = 0, hi = s_pak_count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        const ShaderPakEntry *e = &s_pak_slots[mid].meta;
        if (e->vs_hash < vs_hash || (e->vs_hash == vs_hash && e->fs_hash < fs_hash)) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static PakSlot *find_pak_slot_key(uint64_t vs_hash, uint64_t fs_hash, uint32_t key_flags) {
    if (!s_pak_slots || s_pak_count == 0) return NULL;

    // 1. Exact binary search on (vs_hash, fs_hash, key_flags)
    uint32_t lo = 0, hi = s_pak_count;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        int c = cmp_entry_key(&s_pak_slots[mid].meta, vs_hash, fs_hash, key_flags);
        if (c == 0) {
            return &s_pak_slots[mid];
        }
        if (c < 0) lo = mid + 1u;
        else       hi = mid;
    }

    // 2. Fallback: binary search for matching (vs_hash, fs_hash), preferring matching state bits
    const uint32_t state_mask = SHADER_PAK_FLAG_FLIP_Y | SHADER_PAK_FLAG_DEPTH_MINUS_ONE | SHADER_PAK_FLAG_FLIP_X;
    uint32_t idx = lower_bound_pair(vs_hash, fs_hash);
    PakSlot *best = NULL;
    for (uint32_t i = idx; i < s_pak_count; i++) {
        const ShaderPakEntry *e = &s_pak_slots[i].meta;
        if (e->vs_hash != vs_hash || e->fs_hash != fs_hash) break;
        if (!best) best = &s_pak_slots[i];
        if ((e->key_flags & state_mask) == (key_flags & state_mask)) {
            best = &s_pak_slots[i];
            break;
        }
    }
    return best;
}

static PakSlot *find_pak_slot_vs_only(uint64_t vs_hash, uint32_t key_flags) {
    if (!s_pak_slots || s_pak_count == 0 || !vs_hash) return NULL;
    const uint32_t state_mask = SHADER_PAK_FLAG_FLIP_Y | SHADER_PAK_FLAG_DEPTH_MINUS_ONE | SHADER_PAK_FLAG_FLIP_X;
    const uint32_t side_fx    = SHADER_PAK_FLAG_USES_DISCARD | SHADER_PAK_FLAG_WRITES_DEPTH;
    uint32_t idx = lower_bound_pair(vs_hash, 0ull);
    PakSlot *best = NULL;
    int best_score = -1;
    for (uint32_t i = idx; i < s_pak_count; i++) {
        const ShaderPakEntry *e = &s_pak_slots[i].meta;
        if (e->vs_hash != vs_hash) break;
        int score = 0;
        if ((e->key_flags & state_mask) == (key_flags & state_mask)) score += 2;
        if ((e->key_flags & side_fx) == 0u)                          score += 1;
        if (score > best_score) {
            best_score = score;
            best = &s_pak_slots[i];
            if (score == 3) break;
        }
    }
    return best;
}

Gx2ShaderProg *gx2_shader_lookup_key(uint64_t vs_hash, uint64_t fs_hash, uint32_t key_flags) {
    PakSlot *slot = find_pak_slot_key(vs_hash, fs_hash, key_flags);
    if (!slot) return NULL;
    return pak_slot_materialize(slot) ? slot->prog : NULL;
}

Gx2ShaderProg *gx2_shader_lookup_vs_only(uint64_t vs_hash, uint32_t key_flags) {
    PakSlot *slot = find_pak_slot_vs_only(vs_hash, key_flags);
    if (!slot) return NULL;
    return pak_slot_materialize(slot) ? slot->prog : NULL;
}

Gx2ShaderProg *gx2_shader_lookup_hashes(uint64_t vs_hash, uint64_t fs_hash) {
    return gx2_shader_lookup_key(vs_hash, fs_hash, 0u);
}

// ================================================================== Init / lookup / shutdown
void gx2_shaders_init(const char *pak_path) {
    init_builtin_fallbacks();
    memset(s_fetch_cache, 0, sizeof s_fetch_cache);
    s_missing_count        = 0;
    s_materialize_err_logs = 0;
    wiiu_register_mem2_reclaim_cb(20, gx2_shader_reclaim_cb);
    wiiu_register_mem2_reclaim_cb(50, gx2_shader_reclaim_aggressive_cb);

    if (!pak_path || !*pak_path) return;
    bool opened_fsa = false;
#ifdef __WIIU__
    opened_fsa = pak_fs_open(pak_path);
#endif
    if (!opened_fsa) {
        FILE *f = fopen(pak_path, "rb");
        if (!f) {
            LOG("[gx2/shader] '%s' not found; using built-in bring-up fallbacks\n", pak_path);
            return;
        }
        setvbuf(f, NULL, _IOFBF, 32768);
        s_pak_file = f;
    }

    ShaderPakHeader hdr;
    if (!pak_read_at(0u, &hdr, (uint32_t)sizeof hdr)) {
        pak_close_all();
        return;
    }
    bswap_pak_header(&hdr);

    if (hdr.magic != SHADER_PAK_MAGIC || hdr.version != SHADER_PAK_VERSION ||
        hdr.entry_size != sizeof(ShaderPakEntry) || hdr.entry_count > 65536u) {
        LOG("[gx2/shader] invalid WSPK header in '%s' (magic=0x%08x ver=%u cnt=%u esz=%u)\n",
            pak_path, hdr.magic, hdr.version, hdr.entry_count, hdr.entry_size);
        pak_close_all();
        return;
    }

    uint32_t count = hdr.entry_count;
    size_t slot_bytes = (size_t)(count ? count : 1u) * sizeof(PakSlot);
    s_pak_slots = (PakSlot *)wiiu_mem2_alloc(slot_bytes, 64u);
    if (!s_pak_slots) {
        pak_close_all();
        return;
    }
    memset(s_pak_slots, 0, slot_bytes);

    if (count > 0u) {
        const uint32_t tbl_off      = (uint32_t)sizeof(ShaderPakHeader);
        const uint32_t entry_sz     = (uint32_t)sizeof(ShaderPakEntry);
        uint32_t       done_entries = 0u;
#ifdef __WIIU__
        if (s_pak_fs.ready && s_pak_fs.fh && s_pak_fs.bounce) {
            // Stream the directory table in <=64 KiB chunks directly through the already-allocated
            // 64B-aligned FSA bounce buffer (eliminates +1.28 MiB transient duplicate bulk alloc!).
            const uint32_t chunk_cap = (PAK_FS_BOUNCE_SIZE / entry_sz) ? (PAK_FS_BOUNCE_SIZE / entry_sz) : 1u;
            while (done_entries < count) {
                uint32_t batch = count - done_entries;
                if (batch > chunk_cap) batch = chunk_cap;
                uint32_t req_bytes = batch * entry_sz;
                uint32_t file_off  = tbl_off + done_entries * entry_sz;
                FSStatus rc = FSReadFileWithPos(&s_pak_fs.client, &s_pak_fs.cmd,
                                                s_pak_fs.bounce, 1u, req_bytes, file_off,
                                                s_pak_fs.fh, 0u, FS_ERROR_FLAG_ALL);
                if (rc <= 0) break;
                uint32_t got = (uint32_t)rc;
                if (got > req_bytes) got = req_bytes;
                uint32_t got_entries = got / entry_sz;
                if (got_entries == 0u) break;
                for (uint32_t k = 0u; k < got_entries; k++) {
                    memcpy(&s_pak_slots[done_entries + k].meta,
                           s_pak_fs.bounce + (size_t)k * entry_sz, entry_sz);
                    bswap_pak_entry(&s_pak_slots[done_entries + k].meta);
                }
                done_entries += got_entries;
            }
        }
#endif
        if (done_entries < count) {
            const uint32_t chunk_cap = (65536u / entry_sz) ? (65536u / entry_sz) : 1u;
            size_t chunk_alloc       = ((size_t)chunk_cap * entry_sz + 63u) & ~63u;
            uint8_t *chunk_buf       = (uint8_t *)wiiu_mem2_alloc(chunk_alloc, 64u);
            if (chunk_buf) {
                while (done_entries < count) {
                    uint32_t batch = count - done_entries;
                    if (batch > chunk_cap) batch = chunk_cap;
                    uint32_t req_bytes = batch * entry_sz;
                    if (!pak_read_at(tbl_off + done_entries * entry_sz, chunk_buf, req_bytes)) {
                        break;
                    }
                    for (uint32_t k = 0u; k < batch; k++) {
                        memcpy(&s_pak_slots[done_entries + k].meta,
                               chunk_buf + (size_t)k * entry_sz, entry_sz);
                        bswap_pak_entry(&s_pak_slots[done_entries + k].meta);
                    }
                    done_entries += batch;
                }
                wiiu_mem2_free(chunk_buf);
            }
            for (uint32_t i = done_entries; i < count; i++) {
                if (!pak_read_at(tbl_off + i * entry_sz,
                                 &s_pak_slots[i].meta, entry_sz)) {
                    count = i;
                    break;
                }
                bswap_pak_entry(&s_pak_slots[i].meta);
            }
        }
    }
    s_pak_count = count;

    // Load CB1 sidecar BEFORE materializing any shader slots so cb1_ptr[2] pre-resolves cleanly
    load_cb1_sidecar(pak_path);

    // Pre-allocate dedicated 64 KiB 64B-aligned .gsh materialization scratch buffer on permanent
    // MEM2 (never movie slab, separate from s_pak_fs.bounce) and eagerly materialize/pin reserved
    // CAS / fallback entries so LRU never evicts them and movie reclaim stays 100% clean.
    s_shader_alloc_pinned = true;
    if (!s_pak_gsh_scratch) {
        s_pak_gsh_scratch = (uint8_t *)shader_mem2_alloc(PAK_GSH_SCRATCH_SIZE, 64u);
    }
    s_cas_prog = gx2_shader_lookup_hashes(WSHP_HASH_CAS_VS, WSHP_HASH_CAS_FS);
    if (s_cas_prog && s_pak_slots) {
        for (uint32_t i = 0; i < s_pak_count; i++) {
            if (s_pak_slots[i].prog == s_cas_prog) { s_pak_slots[i].pinned = true; break; }
        }
    }
    Gx2ShaderProg *pak_fb_solid = gx2_shader_lookup_hashes(WSHP_HASH_FALLBACK_VS, WSHP_HASH_FALLBACK_SOLID);
    if (pak_fb_solid && pak_fb_solid->vs && pak_fb_solid->ps) {
        for (uint32_t i = 0; i < s_pak_count; i++) {
            if (s_pak_slots[i].prog == pak_fb_solid) { s_pak_slots[i].pinned = true; break; }
        }
        s_fallback_solid_prog = *pak_fb_solid;
        s_fallback_solid_prog.is_fallback = true;
    }
    Gx2ShaderProg *pak_fb_tex = gx2_shader_lookup_hashes(WSHP_HASH_FALLBACK_VS, WSHP_HASH_FALLBACK_TEX);
    if (pak_fb_tex && pak_fb_tex->vs && pak_fb_tex->ps) {
        for (uint32_t i = 0; i < s_pak_count; i++) {
            if (s_pak_slots[i].prog == pak_fb_tex) { s_pak_slots[i].pinned = true; break; }
        }
        s_fallback_tex_prog = *pak_fb_tex;
        s_fallback_tex_prog.is_fallback = true;
    }
    s_shader_alloc_pinned = false;

    LOG("[gx2/shader] loaded '%s': %u WSPK v%u shader entries (io=%s, slot_tbl=%u KiB, budget=%u KiB, CAS=%s, FXAA=%s)\n",
        pak_path, s_pak_count, hdr.version,
        opened_fsa ? "fsa" : "stdio",
        (unsigned)(((size_t)s_pak_count * sizeof(PakSlot)) >> 10),
        (unsigned)(shader_mem_budget_bytes() >> 10),
        s_cas_prog ? "ready" : "copy-fallback",
        (s_fxaa_prog.vs && s_fxaa_prog.ps) ? "ready" : "off");
}

void gx2_shaders_shutdown(void) {
    if (s_cb1_entries) { wiiu_mem2_free(s_cb1_entries); s_cb1_entries = NULL; }
    if (s_cb1_data)    { wiiu_mem2_free(s_cb1_data);    s_cb1_data    = NULL; }
    s_cb1_count      = 0;
    s_cb1_data_bytes = 0;

    if (s_pak_slots) {
        for (uint32_t i = 0; i < s_pak_count; i++) {
            Gx2ShaderProg *p = s_pak_slots[i].prog;
            if (p) {
                if (p->owns_shaders) {
                    if (p->vs) { shader_mem2_free(p->vs->program); shader_mem2_free(p->vs); }
                    if (p->ps) { shader_mem2_free(p->ps->program); shader_mem2_free(p->ps); }
                }
                shader_mem2_free(p);
                s_pak_slots[i].prog = NULL;
            }
        }
        wiiu_mem2_free(s_pak_slots);
        s_pak_slots = NULL;
    }
    if (s_pak_gsh_scratch) {
        shader_mem2_free(s_pak_gsh_scratch);
        s_pak_gsh_scratch = NULL;
    }
    free(s_tracked_progs);
    s_tracked_progs     = NULL;
    s_tracked_progs_n   = 0;
    s_tracked_progs_cap = 0;
    pak_close_all();
    s_pak_count        = 0;
    s_shader_mem_bytes = 0;
    g_gx2_shader_lru_clock = 0;
    s_shader_evicts    = 0;
    s_cas_prog         = NULL;

    for (uint32_t i = 0; i < FETCH_CACHE_CAP; i++) {
        if (s_fetch_cache[i].used && s_fetch_cache[i].prog_buf) {
            wiiu_mem2_free(s_fetch_cache[i].prog_buf);
        }
    }
    memset(s_fetch_cache, 0, sizeof s_fetch_cache);
    if (s_fs_tri_buf) { wiiu_mem2_free(s_fs_tri_buf); s_fs_tri_buf = NULL; s_fs_tri_ready = false; }
    if (s_clear_tri_buf) { wiiu_mem2_free(s_clear_tri_buf); s_clear_tri_buf = NULL; s_clear_tri_ready = false; }
    wiiu_mem2_free(s_fallback_vs_code); s_fallback_vs_code = NULL;
    wiiu_mem2_free(s_fallback_ps_code); s_fallback_ps_code = NULL;
    wiiu_mem2_free(s_clear_vs_code);    s_clear_vs_code    = NULL;
    wiiu_mem2_free(s_clear_ps_code);    s_clear_ps_code    = NULL;
    memset(&s_clear_color_prog, 0, sizeof s_clear_color_prog);
    if (s_fxaa_prog.owns_shaders) {
        if (s_fxaa_prog.vs) { wiiu_mem2_free(s_fxaa_prog.vs->program); wiiu_mem2_free(s_fxaa_prog.vs); }
        if (s_fxaa_prog.ps) { wiiu_mem2_free(s_fxaa_prog.ps->program); wiiu_mem2_free(s_fxaa_prog.ps); }
    }
    memset(&s_fxaa_prog, 0, sizeof s_fxaa_prog);
}

Gx2ShaderProg *gx2_shader_resolve(NvnProgram *prog, bool depth_only) {
    if (!prog) return &s_fallback_solid_prog;

    uint32_t key_flags = 0u;
    // GX2/Latte NDC has y=+1 at top (matching NVN UPPER_LEFT == 1); only LOWER_LEFT (0) needs FLIP_Y.
    if (g_nvn_window_origin == 0u) key_flags |= SHADER_PAK_FLAG_FLIP_Y;
    if (g_nvn_depth_mode == 0u)    key_flags |= SHADER_PAK_FLAG_DEPTH_MINUS_ONE;

    uintptr_t want_tag = (uintptr_t)(key_flags | 0x80000000u);
    if (!depth_only) {
        if (prog->backend && (uintptr_t)prog->stages[0].backend == want_tag) {
            Gx2ShaderProg *cached = (Gx2ShaderProg *)prog->backend;
            if (cached->vs != NULL) {
                if (cached->last_used_frame != g_gx2.frame_count) {
                    cached->lru_tick        = ++g_gx2_shader_lru_clock;
                    cached->last_used_frame = g_gx2.frame_count;
                    cached->last_used_ts    = g_gx2.submit_ts_cache;
                }
                return cached;
            }
            // Was LRU-evicted -> clear tag and re-materialize below
            prog->backend           = NULL;
            prog->stages[0].backend = NULL;
        }
    } else {
        if (prog->stages[1].backend && (uintptr_t)prog->stages[2].backend == want_tag) {
            Gx2ShaderProg *cached = (Gx2ShaderProg *)prog->stages[1].backend;
            if (cached->vs != NULL) {
                if (cached->last_used_frame != g_gx2.frame_count) {
                    cached->lru_tick        = ++g_gx2_shader_lru_clock;
                    cached->last_used_frame = g_gx2.frame_count;
                    cached->last_used_ts    = g_gx2.submit_ts_cache;
                }
                return cached;
            }
            prog->stages[1].backend = NULL;
            prog->stages[2].backend = NULL;
        }
    }

    uint64_t vh = (prog->stage_mask & 1u) ? prog->stages[0].hash : 0ull;
    uint64_t fh = (prog->stage_mask & 2u) ? prog->stages[1].hash : 0ull;

    PakSlot       *slot  = NULL;
    Gx2ShaderProg *found = NULL;
    if (prog->stage_mask & 2u) {
        // Look up full (vs_hash, fs_hash) even when depth_only == true
        slot = find_pak_slot_key(vh, fh, key_flags);
        if (slot && pak_slot_materialize(slot)) {
            found = slot->prog;
        }
        if (!found && depth_only && vh) {
            PakSlot *vs_slot = find_pak_slot_vs_only(vh, key_flags);
            if (vs_slot && vs_slot != slot) {
                if (!slot) slot = vs_slot;
                if (pak_slot_materialize(vs_slot)) {
                    found = vs_slot->prog;
                }
            }
        }
    } else if (vh) {
        slot = find_pak_slot_key(vh, 0ull, key_flags);
        if (slot && pak_slot_materialize(slot)) {
            found = slot->prog;
        }
        if (!found) {
            PakSlot *vs_slot = find_pak_slot_vs_only(vh, key_flags);
            if (vs_slot && vs_slot != slot) {
                if (!slot) slot = vs_slot;
                if (pak_slot_materialize(vs_slot)) {
                    found = vs_slot->prog;
                }
            }
        }
    }
    if (found) {
        if (track_nvn_program(prog)) {
            if (!depth_only) {
                prog->backend           = found;
                prog->stages[0].backend = (void *)want_tag;
            } else {
                prog->stages[1].backend = found;
                prog->stages[2].backend = (void *)want_tag;
            }
        }
        return found;
    }

    g_gx2.total_shader_misses++;
    if (slot) {
        log_materialize_error(vh, fh, slot->meta.gsh_size);
    } else {
        log_missing_once(vh, fh);
    }
    return &s_fallback_solid_prog;
}

Gx2ShaderProg *gx2_shader_get_cas(void) {
    return s_cas_prog;
}

Gx2ShaderProg *gx2_shader_get_fxaa(void) {
    return (s_fxaa_prog.vs && s_fxaa_prog.ps) ? &s_fxaa_prog : NULL;
}

Gx2ShaderProg *gx2_shader_get_fallback(bool textured) {
    return textured ? &s_fallback_tex_prog : &s_fallback_solid_prog;
}

Gx2ShaderProg *gx2_shader_get_clear_color(void) {
    return (s_clear_color_prog.vs && s_clear_color_prog.ps) ? &s_clear_color_prog : NULL;
}
