// Native macOS ARM64 Maxwell -> GLSL CLI & fast Yaz0/BNSH/NVN shader scanner.
// Wraps nx-main/runtime/nvn/maxwell/translate.c and nx-main/runtime/nvn/yaz0.h.
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#endif

#include "shader.h"
#include "yaz0.h"

static uint64_t fnv1a_64(const uint8_t *data, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        h ^= data[i];
        h *= 0x100000001B3ull;
    }
    return h;
}

static uint32_t rd32(const uint8_t *d, size_t o) {
    uint32_t v;
    memcpy(&v, d + o, 4);
    return v;
}

static uint64_t rd64(const uint8_t *d, size_t o) {
    uint64_t v;
    memcpy(&v, d + o, 8);
    return v;
}

static void json_escape(FILE *f, const char *s) {
    fputc('"', f);
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') {
            fputc('\\', f);
            fputc(c, f);
        } else if (c == '\n') {
            fputs("\\n", f);
        } else if (c == '\r') {
            fputs("\\r", f);
        } else if (c == '\t') {
            fputs("\\t", f);
        } else if (c < 0x20) {
            fprintf(f, "\\u%04x", c);
        } else {
            fputc(c, f);
        }
    }
    fputc('"', f);
}

static const char *stage_name(int stage) {
    switch (stage) {
    case STAGE_VERTEX: return "vs";
    case STAGE_FRAGMENT: return "fs";
    case STAGE_GEOMETRY: return "gs";
    case STAGE_TESS_CTRL: return "tcs";
    case STAGE_TESS_EVAL: return "tes";
    case STAGE_COMPUTE: return "cs";
    default: return "unknown";
    }
}

static int parse_stage(const char *s) {
    if (!s) return -1;
    if (!strcasecmp(s, "vs") || !strcasecmp(s, "vertex") || !strcmp(s, "0")) return STAGE_VERTEX;
    if (!strcasecmp(s, "fs") || !strcasecmp(s, "ps") || !strcasecmp(s, "fragment") || !strcmp(s, "1")) return STAGE_FRAGMENT;
    if (!strcasecmp(s, "gs") || !strcasecmp(s, "geometry") || !strcmp(s, "2")) return STAGE_GEOMETRY;
    if (!strcasecmp(s, "tcs") || !strcmp(s, "3")) return STAGE_TESS_CTRL;
    if (!strcasecmp(s, "tes") || !strcmp(s, "4")) return STAGE_TESS_EVAL;
    if (!strcasecmp(s, "cs") || !strcasecmp(s, "compute") || !strcmp(s, "5")) return STAGE_COMPUTE;
    return -1;
}

static const char *textype_name(uint8_t t) {
    switch (t) {
    case TEXTYPE_1D: return "1D";
    case TEXTYPE_2D: return "2D";
    case TEXTYPE_3D: return "3D";
    case TEXTYPE_CUBE: return "Cube";
    case TEXTYPE_2D_ARRAY: return "2DArray";
    case TEXTYPE_CUBE_ARRAY: return "CubeArray";
    case TEXTYPE_1D_ARRAY: return "1DArray";
    case TEXTYPE_BUFFER: return "Buffer";
    case TEXTYPE_2D_MS: return "2DMS";
    default: return "Unknown";
    }
}

static uint8_t *read_file_padded(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long n = ftell(f);
    if (n <= 0 || n > 0x10000000) {
        fclose(f);
        return NULL;
    }
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = calloc(1, (size_t)n + 0x200);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)n;
    return buf;
}

static void init_maxwell_globals(void) {
    maxwell_gmem_base = 0x100000000ull;
    maxwell_gmem_size = 0x80000000ull;
    maxwell_gmem_chunk_shift = 0;
    maxwell_gmem_lazy = false;
    maxwell_gmem_fs_miss = false;
    maxwell_dbg_code = NULL;
    maxwell_dbg_vs = NULL;
}

static int translate_one(const char *bin_path, int stage, size_t const_offset, const ShaderKey *key,
                         const char *out_glsl_path, FILE *out_json) {
    size_t len = 0;
    uint8_t *buf = read_file_padded(bin_path, &len);
    if (!buf) {
        fprintf(out_json, "{\"ok\":false,\"bin\":");
        json_escape(out_json, bin_path);
        fprintf(out_json, ",\"stage\":\"%s\",\"error\":\"failed to read file\"}\n", stage_name(stage));
        return 1;
    }
    size_t max_size = (const_offset > 0 && const_offset <= len) ? const_offset : len;
    if (stage != STAGE_COMPUTE && max_size < 0x88) {
        free(buf);
        fprintf(out_json, "{\"ok\":false,\"bin\":");
        json_escape(out_json, bin_path);
        fprintf(out_json, ",\"stage\":\"%s\",\"error\":\"binary too small for graphics header\"}\n", stage_name(stage));
        return 1;
    }

    init_maxwell_globals();
    ShaderInfo *info = maxwell_translate(buf, max_size, stage, key);
    bool ok = (info && info->msl != NULL && info->error[0] == '\0');
    const char *main_body = ok ? strstr(info->msl, "void main()") : NULL;
    if (!main_body && ok) main_body = info->msl;
    bool uses_shared = (ok && strstr(info->msl, "shared uint smem") != NULL);
    bool uses_subgroup = (ok && (strstr(main_body, "subgroup") != NULL || strstr(main_body, "gl_Subgroup") != NULL));
    bool uses_int64 = (ok && (strstr(main_body, "uint64_t") != NULL || strstr(main_body, "int64_t") != NULL));
    bool uses_switch = (ok && strstr(main_body, "switch (pc)") != NULL);
    bool uses_local = (ok && strstr(main_body, "uint lmem[") != NULL);
    uint32_t omap_target = 0;
    if (stage == STAGE_FRAGMENT && len >= 0x80) {
        omap_target = rd32(buf, 0x30 + 0x48);
    }

    if (ok && out_glsl_path && *out_glsl_path) {
        FILE *gf = fopen(out_glsl_path, "wb");
        if (gf) {
            fwrite(info->msl, 1, strlen(info->msl), gf);
            fclose(gf);
        } else {
            ok = false;
            snprintf(info->error, sizeof(info->error), "failed to write glsl: %s", strerror(errno));
        }
    }

    fprintf(out_json, "{\"ok\":%s,\"bin\":", ok ? "true" : "false");
    json_escape(out_json, bin_path);
    fprintf(out_json, ",\"stage\":\"%s\",\"size\":%zu,\"const_offset\":%zu", stage_name(stage), len, max_size);
    if (info) {
        fprintf(out_json, ",\"cbuf_mask\":%u,\"cbuf_dynamic\":%u,\"cbuf_size\":[",
                info->cbuf_mask, info->cbuf_dynamic);
        for (int i = 0; i < 18; i++) {
            fprintf(out_json, "%s%u", i ? "," : "", info->cbuf_size[i]);
        }
        fprintf(out_json, "],\"ssbo_read\":%u,\"tex_count\":%d,\"tex_types\":[",
                (unsigned)info->ssbo_read, info->ntex);
        for (int i = 0; i < info->ntex; i++) {
            fprintf(out_json, "%s\"%s%s\"", i ? "," : "", textype_name(info->tex[i].type),
                    info->tex[i].shadow ? "Shadow" : "");
        }
        fprintf(out_json, "],\"textures\":[");
        for (int i = 0; i < info->ntex; i++) {
            const ShaderTexture *t = &info->tex[i];
            fprintf(out_json,
                    "%s{\"slot\":%d,\"handle_offset\":%u,\"type\":%u,\"type_name\":\"%s\","
                    "\"shadow\":%s,\"is_array\":%s,\"is_image\":%s,\"bindless\":%s,"
                    "\"bindless_cbuf\":%u,\"bindless_offset\":%u}",
                    i ? "," : "", i, t->handle_offset, (unsigned)t->type, textype_name(t->type),
                    t->shadow ? "true" : "false", t->is_array ? "true" : "false",
                    t->is_image ? "true" : "false", t->bindless ? "true" : "false",
                    t->bindless_cbuf, t->bindless_offset);
        }
        fprintf(out_json,
                "],\"uses_gmem\":%s,\"uses_gmem_store\":%s,\"uses_gmem_map\":%s,"
                "\"uses_shared\":%s,\"uses_local\":%s,\"uses_rscale\":%s,\"uses_tint\":%s,"
                "\"uses_discard\":%s,\"writes_depth\":%s,\"writes_point_size\":%s,"
                "\"uses_subgroup\":%s,\"uses_int64\":%s,\"uses_switch\":%s,"
                "\"in_attr_mask\":%u,\"out_attr_mask\":%u,\"omap_target\":%u,"
                "\"local_mem\":%u,\"num_insts\":%u,\"error\":",
                info->uses_gmem ? "true" : "false",
                info->uses_gmem_store ? "true" : "false",
                info->uses_gmem_map ? "true" : "false",
                uses_shared ? "true" : "false",
                uses_local ? "true" : "false",
                info->uses_rscale ? "true" : "false",
                info->uses_tint ? "true" : "false",
                info->uses_discard ? "true" : "false",
                info->writes_depth ? "true" : "false",
                info->writes_point_size ? "true" : "false",
                uses_subgroup ? "true" : "false",
                uses_int64 ? "true" : "false",
                uses_switch ? "true" : "false",
                info->attr_mask, info->out_mask, omap_target,
                info->local_mem, info->num_insts);
        json_escape(out_json, info->error);
        fprintf(out_json, "}\n");
        maxwell_free(info);
    } else {
        fprintf(out_json, ",\"error\":\"maxwell_translate returned NULL\"}\n");
    }
    free(buf);
    return ok ? 0 : 1;
}

static void parse_csv_u8(const char *s, uint8_t *out, int max_n) {
    int i = 0;
    while (s && *s && i < max_n) {
        char *e = NULL;
        unsigned long v = strtoul(s, &e, 10);
        if (e == s) break;
        out[i++] = (uint8_t)v;
        s = (*e == ',') ? e + 1 : e;
    }
}

static int cmd_translate(int argc, char **argv) {
    int stage = -1;
    size_t const_offset = 0;
    ShaderKey key;
    memset(&key, 0, sizeof(key));
    key.glsl = 1;
    const char *out_glsl = NULL;
    const char *bin_path = NULL;

    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--stage") && i + 1 < argc) {
            stage = parse_stage(argv[++i]);
        } else if (!strcmp(argv[i], "--const-offset") && i + 1 < argc) {
            const_offset = (size_t)strtoull(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--flip-y")) {
            key.flip_y = true;
        } else if (!strcmp(argv[i], "--flip-x")) {
            key.flip_x = true;
        } else if (!strcmp(argv[i], "--depth-minus-one")) {
            key.depth_minus_one = true;
        } else if (!strcmp(argv[i], "--vs-out-mask") && i + 1 < argc) {
            key.vs_out_mask = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (!strcmp(argv[i], "--attr-kinds") && i + 1 < argc) {
            parse_csv_u8(argv[++i], key.attr_kind, 32);
        } else if (!strcmp(argv[i], "--rt-kinds") && i + 1 < argc) {
            parse_csv_u8(argv[++i], key.rt_kind, 8);
        } else if (!strcmp(argv[i], "--out-glsl") && i + 1 < argc) {
            out_glsl = argv[++i];
        } else if (!strcmp(argv[i], "--msl")) {
            key.glsl = 0;
        } else if (argv[i][0] != '-') {
            bin_path = argv[i];
        }
    }
    if (!bin_path || stage < 0) {
        fprintf(stderr, "Usage: maxwell_cli translate --stage vs|fs|cs [opts] <bin_path>\n");
        return 2;
    }
    return translate_one(bin_path, stage, const_offset, &key, out_glsl, stdout);
}

static int cmd_batch(int argc, char **argv) {
    if (argc < 1) {
        fprintf(stderr, "Usage: maxwell_cli batch <requests.tsv>\n");
        return 2;
    }
    FILE *f = (!strcmp(argv[0], "-")) ? stdin : fopen(argv[0], "r");
    if (!f) {
        perror(argv[0]);
        return 2;
    }
    char line[8192];
    int failures = 0;
    while (fgets(line, sizeof(line), f)) {
        line[strcspn(line, "\r\n")] = 0;
        if (!line[0] || line[0] == '#') continue;
        // Format: bin_path\tstage\tconst_offset_hex\tflags_hex\tvs_out_mask_hex\tattr_kinds_csv\trt_kinds_csv\tout_glsl
        char *cols[8] = {0};
        int nc = 0;
        char *p = line;
        while (nc < 8) {
            cols[nc++] = p;
            char *tab = strchr(p, '\t');
            if (!tab) break;
            *tab = 0;
            p = tab + 1;
        }
        if (nc < 2) continue;
        int stage = parse_stage(cols[1]);
        size_t coff = (nc > 2 && cols[2][0]) ? (size_t)strtoull(cols[2], NULL, 16) : 0;
        unsigned flags = (nc > 3 && cols[3][0]) ? (unsigned)strtoul(cols[3], NULL, 16) : 0;
        ShaderKey key;
        memset(&key, 0, sizeof(key));
        key.glsl = 1;
        key.flip_y = (flags & 1u) != 0;
        key.depth_minus_one = (flags & 2u) != 0;
        key.flip_x = (flags & 4u) != 0;
        if (nc > 4 && cols[4][0]) key.vs_out_mask = (uint32_t)strtoul(cols[4], NULL, 16);
        if (nc > 5 && cols[5][0]) parse_csv_u8(cols[5], key.attr_kind, 32);
        if (nc > 6 && cols[6][0]) parse_csv_u8(cols[6], key.rt_kind, 8);
        const char *out_glsl = (nc > 7 && cols[7][0]) ? cols[7] : NULL;
        if (translate_one(cols[0], stage, coff, &key, out_glsl, stdout) != 0) failures++;
    }
    if (f != stdin) fclose(f);
    return failures ? 1 : 0;
}

static int cmd_yaz0(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: maxwell_cli yaz0 <in> <out>\n");
        return 2;
    }
    size_t len = 0;
    uint8_t *raw = read_file_padded(argv[0], &len);
    if (!raw) {
        perror(argv[0]);
        return 1;
    }
    size_t out_n = 0;
    uint8_t *dec = yaz0_decompress(raw, len, &out_n);
    free(raw);
    if (!dec) {
        fprintf(stderr, "Not valid Yaz0: %s\n", argv[0]);
        return 1;
    }
    FILE *out = fopen(argv[1], "wb");
    if (!out) {
        perror(argv[1]);
        free(dec);
        return 1;
    }
    fwrite(dec, 1, out_n, out);
    fclose(out);
    free(dec);
    return 0;
}

// ------------------------------------------------------------------ Fast RomFS BNSH + NVN scanner
typedef struct {
    uint64_t prefix;
    uint64_t full_hash;
    uint32_t const_offset;
    uint32_t const_size;
    int stage;
    bool found;
} TargetEnt;

static TargetEnt *g_targets = NULL;
static size_t g_ntargets = 0;

static void load_targets(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return;
    size_t cap = 1024;
    g_targets = calloc(cap, sizeof(*g_targets));
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        uint64_t pre = 0, full = 0;
        uint32_t coff = 0, csz = 0;
        char stg[16] = {0};
        if (sscanf(line, "%llx %llx %x %x %15s", (unsigned long long *)&pre,
                   (unsigned long long *)&full, &coff, &csz, stg) == 5) {
            if (g_ntargets == cap) {
                cap *= 2;
                g_targets = realloc(g_targets, cap * sizeof(*g_targets));
            }
            g_targets[g_ntargets++] = (TargetEnt){pre, full, coff, csz, parse_stage(stg), false};
        }
    }
    fclose(f);
}

// Simple hash set of extracted (hash, stage) pairs so we don't write duplicates
typedef struct {
    uint64_t key;
} SeenSlot;
static SeenSlot *g_seen = NULL;
static size_t g_seen_cap = 0, g_seen_n = 0;

static bool mark_seen(uint64_t hash, int stage) {
    uint64_t k = hash ^ ((uint64_t)(stage + 1) * 0x9E3779B97F4A7C15ull);
    if (!k) k = 1;
    if (g_seen_n * 2 >= g_seen_cap) {
        size_t ncap = g_seen_cap ? g_seen_cap * 2 : 16384;
        SeenSlot *t = calloc(ncap, sizeof(*t));
        for (size_t i = 0; i < g_seen_cap; i++) {
            if (!g_seen[i].key) continue;
            size_t j = g_seen[i].key & (ncap - 1);
            while (t[j].key) j = (j + 1) & (ncap - 1);
            t[j].key = g_seen[i].key;
        }
        free(g_seen);
        g_seen = t;
        g_seen_cap = ncap;
    }
    size_t j = k & (g_seen_cap - 1);
    while (g_seen[j].key) {
        if (g_seen[j].key == k) return false;
        j = (j + 1) & (g_seen_cap - 1);
    }
    g_seen[j].key = k;
    g_seen_n++;
    return true;
}

static void mkdir_p(const char *path) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    while (len > 1 && (tmp[len - 1] == '/' || tmp[len - 1] == '\\')) {
        if (len == 3 && tmp[1] == ':') break;
        tmp[--len] = 0;
    }
    char *start = tmp;
    if (isalpha((unsigned char)start[0]) && start[1] == ':') {
        start += 2;
    }
    if (*start == '/' || *start == '\\') {
        start++;
    }
    for (char *p = start; *p; p++) {
        if (*p == '/' || *p == '\\') {
            char saved = *p;
            *p = 0;
            if (tmp[0]) {
#ifdef _WIN32
                _mkdir(tmp);
#else
                mkdir(tmp, 0755);
#endif
            }
            *p = saved;
        }
    }
    if (tmp[0]) {
#ifdef _WIN32
        _mkdir(tmp);
#else
        mkdir(tmp, 0755);
#endif
    }
}

static const char *g_scan_outdir = NULL;
static FILE *g_scan_index = NULL;

static void emit_blob(const uint8_t *code, uint32_t len, uint32_t coff, uint32_t csz,
                      int stage, const char *rel_file, size_t off, const char *source_kind,
                      const uint8_t *pctl, size_t pctl_len) {
    uint64_t h = fnv1a_64(code, len);
    uint64_t pre = (len >= 0x100) ? fnv1a_64(code, 0x100) : h;
    bool fresh = mark_seen(h, stage);
    if (fresh && g_scan_outdir) {
        char bpath[2048];
        snprintf(bpath, sizeof(bpath), "%s/blobs/%s_%016" PRIx64 ".bin", g_scan_outdir, stage_name(stage), h);
        FILE *bf = fopen(bpath, "wb");
        if (bf) {
            fwrite(code, 1, len, bf);
            fclose(bf);
        }
    }
    // Note: in BNSH NVN control header (pctl), compute local_size / shared_mem / regs may appear;
    // dump a few key control words for compute shaders so Python can inspect them if needed.
    uint32_t ctl_w0 = 0, ctl_w1 = 0, ctl_w2 = 0;
    if (pctl && pctl_len >= 0x750) {
        // NVN shader control section: local memory / scratch / workgroup info
        ctl_w0 = rd32(pctl, 0x6F0);
        ctl_w1 = rd32(pctl, 0x6F4);
        ctl_w2 = rd32(pctl, 0x6F8);
    }
    if (fresh && g_scan_index) {
        fprintf(g_scan_index,
                "{\"hash\":\"%016" PRIx64 "\",\"prefix\":\"%016" PRIx64 "\","
                "\"stage\":\"%s\",\"size\":%u,\"const_offset\":%u,\"const_size\":%u,"
                "\"source\":",
                h, pre, stage_name(stage), len, coff, csz);
        json_escape(g_scan_index, source_kind);
        fprintf(g_scan_index, ",\"file\":");
        json_escape(g_scan_index, rel_file);
        fprintf(g_scan_index, ",\"offset\":%zu,\"ctl\":[%u,%u,%u]}\n", off, ctl_w0, ctl_w1, ctl_w2);
    }
}

static void scan_bnsh_at(const uint8_t *d, size_t n, size_t b, const char *rel_file) {
    if (b + 0x20 > n || memcmp(d + b + 0xC, "\xff\xfe", 2) != 0) return;
    size_t fsz = rd32(d, b + 0x1C);
    if (fsz < 0x40 || b + fsz > n) return;
    size_t first = (size_t)d[b + 0x16] | ((size_t)d[b + 0x17] << 8);
    if (first + 0x28 > fsz || memcmp(d + b + first, "grsc", 4) != 0) return;
    size_t c = first + 0x10;
    uint32_t nvar = rd32(d, b + c + 0xC);
    uint64_t pvar = rd64(d, b + c + 0x10);
    if (pvar >= fsz || nvar > (fsz - pvar) / 0x40) return;
    // BNSH stage slots: 0=VS, 1=TCS, 2=TES, 3=GS, 4=FS, 5=CS
    static const int bnsh_stage_map[6] = {
        STAGE_VERTEX, STAGE_TESS_CTRL, STAGE_TESS_EVAL, STAGE_GEOMETRY, STAGE_FRAGMENT, STAGE_COMPUTE
    };
    for (uint32_t v = 0; v < nvar; v++) {
        uint64_t pbin = rd64(d, b + pvar + (uint64_t)v * 0x40 + 0x10);
        if (!pbin || pbin + 0x38 > fsz) continue;
        for (int s = 0; s < 6; s++) {
            uint64_t pc = rd64(d, b + pbin + 8 + 8 * (uint64_t)s);
            if (!pc || pc + 0x20 > fsz) continue;
            uint64_t pctl = rd64(d, b + pc + 8);
            uint64_t pcode = rd64(d, b + pc + 0x10);
            uint32_t csz_buf = rd32(d, b + pc + 0x18);
            if (pctl + 0x750 > fsz || pcode >= fsz || csz_buf > fsz - pcode) continue;
            uint32_t coff = rd32(d, b + pctl + 0x700);
            uint32_t cs = rd32(d, b + pctl + 0x6FC);
            if (!coff || coff > csz_buf || cs > csz_buf - coff) continue;
            uint32_t len = coff + cs;
            emit_blob(d + b + pcode, len, coff, cs, bnsh_stage_map[s], rel_file, b + pcode,
                      "bnsh", d + b + pctl, fsz - pctl);
        }
    }
}

static void scan_bahs_at(const uint8_t *d, size_t n, size_t b, const char *rel_file) {
    // Nintendo agl BAHS v9 (.sharcb) archive:
    //   +0x00: "BAHS", +0x04: ver (9), +0x08: fileSize, +0x14: binBase, +0x18: gpuPoolSize, +0x1C: gpuPoolOffset
    //   +(binBase + 0x150): binary section header (sec_sz, sec_cnt), entries starting at +(binBase + 0x158)
    if (b + 0x20 > n || rd32(d, b + 4) != 9u) return;
    size_t fsz = rd32(d, b + 8);
    size_t bin_base = rd32(d, b + 0x14);
    size_t gpu_sz = rd32(d, b + 0x18);
    size_t gpu_off = rd32(d, b + 0x1C);
    if (fsz < 0x100 || b + fsz > n) return;
    if (bin_base > fsz || fsz - bin_base < 0x158) return;
    size_t sec_off = bin_base + 0x150;
    if (gpu_off < sec_off + 8 || gpu_off > fsz || gpu_sz > fsz - gpu_off) return;

    size_t sec_sz = rd32(d, b + sec_off);
    uint32_t sec_cnt = rd32(d, b + sec_off + 4);
    if (sec_sz < 8 || sec_off + sec_sz > gpu_off) return;

    // BAHS v9 (agl::ShaderType): 0=VS, 1=FS, 2=GS, 3=CS, 4=TCS, 5=TES
    static const int bahs_stage_map[6] = {
        STAGE_VERTEX, STAGE_FRAGMENT, STAGE_GEOMETRY, STAGE_COMPUTE, STAGE_TESS_CTRL, STAGE_TESS_EVAL
    };

    size_t sec_end = sec_off + sec_sz;
    size_t pos = sec_off + 8;
    for (uint32_t idx = 0; idx < sec_cnt; idx++) {
        if (pos + 0x20 > sec_end) break;
        uint32_t ent_sz = rd32(d, b + pos);
        uint32_t raw_stage = rd32(d, b + pos + 4);
        if (ent_sz < 0x20 || ent_sz > sec_end - pos) break;
        uint32_t gpu_rel = rd32(d, b + pos + 0x10);
        uint32_t unk_hi = rd32(d, b + pos + 0x14);
        uint32_t ctl_sz = rd32(d, b + pos + 0x18);
        int32_t ctl_off = (int32_t)rd32(d, b + pos + 0x1C);
        pos += ent_sz;

        if (unk_hi != 0 || raw_stage >= 6u) continue;
        int64_t ctl_rel_s = (int64_t)(pos - ent_sz + 0x10) + (int64_t)ctl_off;
        if (ctl_rel_s < 0 || (uint64_t)ctl_rel_s + 0x750 > (uint64_t)fsz) continue;
        size_t ctl_abs = (size_t)ctl_rel_s;
        if (rd32(d, b + ctl_abs) != 0x98761234u) continue;

        uint32_t cs = rd32(d, b + ctl_abs + 0x6FC);
        uint32_t coff = rd32(d, b + ctl_abs + 0x700);
        if (coff == 0 || (uint64_t)gpu_rel + (uint64_t)coff + (uint64_t)cs > (uint64_t)gpu_sz) continue;

        uint32_t len = coff + cs;
        size_t code_off = gpu_off + gpu_rel;
        size_t pctl_len = (ctl_sz && ctl_abs + ctl_sz <= fsz) ? (size_t)ctl_sz : (fsz - ctl_abs);
        emit_blob(d + b + code_off, len, coff, cs, bahs_stage_map[raw_stage], rel_file, b + code_off,
                  "bahs", d + b + ctl_abs, pctl_len);
    }
}

static void scan_buffer(const uint8_t *d, size_t n, const char *rel_file) {
    // 1. Scan for BNSH and BAHS v9 containers (4-byte aligned to be safe)
    for (size_t i = 0; i + 8 <= n; i += 4) {
        if (d[i] == 'B' && d[i + 1] == 'N' && d[i + 2] == 'S' && d[i + 3] == 'H' &&
            d[i + 4] == 0 && d[i + 5] == 0 && d[i + 6] == 0 && d[i + 7] == 0) {
            scan_bnsh_at(d, n, i, rel_file);
        } else if (d[i] == 'B' && d[i + 1] == 'A' && d[i + 2] == 'H' && d[i + 3] == 'S' &&
                   rd32(d, i + 4) == 9u) {
            scan_bahs_at(d, n, i, rel_file);
        }
    }
    // 2. Scan for raw NVN graphics shader magic (0x12345678) matching target prefix hashes
    if (g_ntargets > 0) {
        for (size_t i = 0; i + 0x100 <= n; i += 4) {
            if (rd32(d, i) != 0x12345678u) continue;
            uint64_t pre = fnv1a_64(d + i, 0x100);
            for (size_t t = 0; t < g_ntargets; t++) {
                if (g_targets[t].prefix != pre) continue;
                uint32_t len = g_targets[t].const_offset + g_targets[t].const_size;
                if (len < 0x80 || i + len > n) continue;
                if (fnv1a_64(d + i, len) == g_targets[t].full_hash) {
                    g_targets[t].found = true;
                    emit_blob(d + i, len, g_targets[t].const_offset, g_targets[t].const_size,
                              g_targets[t].stage, rel_file, i, "nvn_magic", NULL, 0);
                }
            }
        }
    }
}

static bool interesting_ext(const char *name) {
    static const char *const exts[] = {
        ".szs", ".sarc", ".bfsha", ".bshdat", ".sharcb", ".ptcl", ".arc", ".pack", ".bnsh", ".bin", ".bfres", NULL
    };
    size_t l = strlen(name);
    for (int i = 0; exts[i]; i++) {
        size_t e = strlen(exts[i]);
        if (l > e && !strcasecmp(name + l - e, exts[i])) return true;
    }
    return false;
}

static void scan_one_file(const char *full_path, const char *rel_file) {
    FILE *f = fopen(full_path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (len <= 0x40 || len > 0x3FFFFFFF) {
        fclose(f);
        return;
    }
    uint8_t *raw = malloc((size_t)len);
    if (!raw) {
        fclose(f);
        return;
    }
    if (fread(raw, 1, (size_t)len, f) != (size_t)len) {
        free(raw);
        fclose(f);
        return;
    }
    fclose(f);

    if (yaz0_size(raw, (size_t)len)) {
        size_t dec_n = 0;
        uint8_t *dec = yaz0_decompress(raw, (size_t)len, &dec_n);
        free(raw);
        if (dec) {
            scan_buffer(dec, dec_n, rel_file);
            free(dec);
        }
        return;
    }
    scan_buffer(raw, (size_t)len, rel_file);
    free(raw);
}

static void walk_dir(const char *root, const char *rel, int depth) {
    if (depth > 10) return;
    char dirpath[2048];
    if (*rel) snprintf(dirpath, sizeof(dirpath), "%s/%s", root, rel);
    else snprintf(dirpath, sizeof(dirpath), "%s", root);
    DIR *dd = opendir(dirpath);
    if (!dd) return;
    struct dirent *e;
    while ((e = readdir(dd))) {
        if (e->d_name[0] == '.') continue;
        char next_rel[2048], full[4096];
        if (*rel) snprintf(next_rel, sizeof(next_rel), "%s/%s", rel, e->d_name);
        else snprintf(next_rel, sizeof(next_rel), "%s", e->d_name);
        snprintf(full, sizeof(full), "%s/%s", root, next_rel);
        struct stat sb;
        if (stat(full, &sb) != 0) continue;
        if (S_ISDIR(sb.st_mode)) {
            walk_dir(root, next_rel, depth + 1);
        } else if (interesting_ext(e->d_name)) {
            scan_one_file(full, next_rel);
        }
    }
    closedir(dd);
}

static int cmd_scan(int argc, char **argv) {
    const char *out_dir = NULL;
    const char *targets_path = NULL;
    const char *dirs[64];
    int ndirs = 0;
    for (int i = 0; i < argc; i++) {
        if (!strcmp(argv[i], "--out") && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--targets") && i + 1 < argc) targets_path = argv[++i];
        else if (ndirs < 64) dirs[ndirs++] = argv[i];
    }
    if (!out_dir || ndirs == 0) {
        fprintf(stderr, "Usage: maxwell_cli scan --out <out_dir> [--targets <targets.tsv>] <dir_or_file>...\n");
        return 2;
    }
    if (targets_path) load_targets(targets_path);
    g_scan_outdir = out_dir;
    char blobs_dir[1024], idx_path[1024];
    snprintf(blobs_dir, sizeof(blobs_dir), "%s/blobs", out_dir);
    mkdir_p(blobs_dir);
    snprintf(idx_path, sizeof(idx_path), "%s/extracted_index.jsonl", out_dir);
    g_scan_index = fopen(idx_path, "wb");
    if (!g_scan_index) {
        perror(idx_path);
        return 1;
    }
    for (int i = 0; i < ndirs; i++) {
        struct stat sb;
        if (stat(dirs[i], &sb) != 0) continue;
        if (S_ISDIR(sb.st_mode)) {
            walk_dir(dirs[i], "", 0);
        } else {
            scan_one_file(dirs[i], dirs[i]);
        }
    }
    fclose(g_scan_index);
    fprintf(stdout, "{\"extracted_unique\":%zu,\"index\":", g_seen_n);
    json_escape(stdout, idx_path);
    fprintf(stdout, "}\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage:\n"
                "  maxwell_cli translate --stage vs|fs|cs [opts] <bin_path>\n"
                "  maxwell_cli batch <requests.tsv>\n"
                "  maxwell_cli yaz0 <in> <out>\n"
                "  maxwell_cli scan --out <out_dir> [--targets <targets.tsv>] <dir_or_file>...\n");
        return 2;
    }
    if (!strcmp(argv[1], "translate")) return cmd_translate(argc - 2, argv + 2);
    if (!strcmp(argv[1], "batch")) return cmd_batch(argc - 2, argv + 2);
    if (!strcmp(argv[1], "yaz0")) return cmd_yaz0(argc - 2, argv + 2);
    if (!strcmp(argv[1], "scan")) return cmd_scan(argc - 2, argv + 2);
    // Convenience: allow flags directly for translate
    if (argv[1][0] == '-') return cmd_translate(argc - 1, argv + 1);
    fprintf(stderr, "Unknown subcommand: %s\n", argv[1]);
    return 2;
}
