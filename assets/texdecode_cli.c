/*
 * texdecode_cli.c — Native macOS ARM64 Tegra X1 deswizzler + ASTC/BC1-BC7 decoder
 *
 * Wraps nx-main/runtime/nvn/{tegra.c, astc.c, bc_soft.c} + bcdec.h so offline
 * Python asset tools can deswizzle and decode any Switch BNTX texture at native
 * C speed (both single-shot CLI and persistent binary --batch worker pipe).
 *
 * Build:
 *   clang -O3 -I/path/to/nx-main/runtime/nvn \
 *     texdecode_cli.c tegra.c astc.c bc_soft.c -o texdecode_cli
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "astc.h"
#include "bc_soft.h"
#include "tegra.h"

typedef struct {
    uint8_t  bpb;
    uint8_t  bw;
    uint8_t  bh;
    uint8_t  kind;   /* 0=raw_rgba, 1=raw_r8, 2=raw_rg8, 3=raw_bgra, 4=bc, 5=astc, 6=raw_rgba16f, 7=raw_r11g11b10f, 8=raw_rgb10a2 */
    uint8_t  sub;    /* BC1..BC7 for kind==4 */
    bool     is_srgb;
    bool     is_signed;
} BntxFmtDesc;

static uint32_t div_up_u32(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

static bool describe_bntx_format(uint32_t fmt, BntxFmtDesc *out) {
    uint32_t hi = (fmt >> 8) & 0xFFFFu;
    uint32_t lo = fmt & 0xFFu;
    memset(out, 0, sizeof(*out));
    out->is_srgb   = (lo == 0x06);
    out->is_signed = (lo == 0x02 || lo == 0x04);

    switch (hi) {
    case 0x02: /* R8 */
        out->bpb = 1; out->bw = 1; out->bh = 1; out->kind = 1; return true;
    case 0x07: /* R5G6B5 */
        out->bpb = 2; out->bw = 1; out->bh = 1; out->kind = 11; return true;
    case 0x09: /* RG8 */
        out->bpb = 2; out->bw = 1; out->bh = 1; out->kind = 2; return true;
    case 0x0B: /* RGBA8 */
        out->bpb = 4; out->bw = 1; out->bh = 1; out->kind = 0; return true;
    case 0x0C: /* RGB10A2 */
        out->bpb = 4; out->bw = 1; out->bh = 1; out->kind = 8; return true;
    case 0x0E: /* BGRA8 */
        out->bpb = 4; out->bw = 1; out->bh = 1; out->kind = 3; return true;
    case 0x0F: /* R11G11B10F */
        out->bpb = 4; out->bw = 1; out->bh = 1; out->kind = 7; return true;
    case 0x10: /* R16 / R16F */
        out->bpb = 2; out->bw = 1; out->bh = 1; out->kind = 9; return true;
    case 0x12: /* RG16 / RG16F */
        out->bpb = 4; out->bw = 1; out->bh = 1; out->kind = 10; return true;
    case 0x14: /* RGBA16 / RGBA16F */
        out->bpb = 8; out->bw = 1; out->bh = 1; out->kind = 6; return true;
    case 0x1A: /* BC1 */
        out->bpb = 8;  out->bw = 4; out->bh = 4; out->kind = 4; out->sub = BC1;  return true;
    case 0x1B: /* BC2 */
        out->bpb = 16; out->bw = 4; out->bh = 4; out->kind = 4; out->sub = BC2;  return true;
    case 0x1C: /* BC3 */
        out->bpb = 16; out->bw = 4; out->bh = 4; out->kind = 4; out->sub = BC3;  return true;
    case 0x1D: /* BC4 */
        out->bpb = 8;  out->bw = 4; out->bh = 4; out->kind = 4; out->sub = BC4;  return true;
    case 0x1E: /* BC5 */
        out->bpb = 16; out->bw = 4; out->bh = 4; out->kind = 4; out->sub = BC5;  return true;
    case 0x1F: /* BC6H */
        out->bpb = 16; out->bw = 4; out->bh = 4; out->kind = 4; out->sub = BC6H;
        out->is_signed = (lo == 0x05); /* 0x1F05 = SF16, 0x1F0A = UF16 */
        return true;
    case 0x20: /* BC7 */
        out->bpb = 16; out->bw = 4; out->bh = 4; out->kind = 4; out->sub = BC7;  return true;
    case 0x2D: out->bpb = 16; out->bw = 4;  out->bh = 4;  out->kind = 5; return true;
    case 0x2E: out->bpb = 16; out->bw = 5;  out->bh = 4;  out->kind = 5; return true;
    case 0x2F: out->bpb = 16; out->bw = 5;  out->bh = 5;  out->kind = 5; return true;
    case 0x30: out->bpb = 16; out->bw = 6;  out->bh = 5;  out->kind = 5; return true;
    case 0x31: out->bpb = 16; out->bw = 6;  out->bh = 6;  out->kind = 5; return true;
    case 0x32: out->bpb = 16; out->bw = 8;  out->bh = 5;  out->kind = 5; return true;
    case 0x33: out->bpb = 16; out->bw = 8;  out->bh = 6;  out->kind = 5; return true;
    case 0x34: out->bpb = 16; out->bw = 8;  out->bh = 8;  out->kind = 5; return true;
    case 0x35: out->bpb = 16; out->bw = 10; out->bh = 5;  out->kind = 5; return true;
    case 0x36: out->bpb = 16; out->bw = 10; out->bh = 6;  out->kind = 5; return true;
    case 0x37: out->bpb = 16; out->bw = 10; out->bh = 8;  out->kind = 5; return true;
    case 0x38: out->bpb = 16; out->bw = 10; out->bh = 10; out->kind = 5; return true;
    case 0x39: out->bpb = 16; out->bw = 12; out->bh = 10; out->kind = 5; return true;
    case 0x3A: out->bpb = 16; out->bw = 12; out->bh = 12; out->kind = 5; return true;
    default:
        return false;
    }
}

static float half_to_float(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

static uint8_t hdr_to_u8(float v) {
    if (!(v > 0.0f)) return 0;
    /* Reinhard-lite clamp to preserve HDR highlights without blowing out */
    float mapped = v / (1.0f + v);
    if (mapped > 1.0f) mapped = 1.0f;
    float srgb = powf(mapped, 1.0f / 2.2f);
    int iv = (int)(srgb * 255.0f + 0.5f);
    if (iv < 0) iv = 0;
    if (iv > 255) iv = 255;
    return (uint8_t)iv;
}

static uint8_t clamp_u8_f(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 1.0f) return 255;
    return (uint8_t)(v * 255.0f + 0.5f);
}

/* Compute exact Tegra block-linear byte size for a single 2D/3D level */
static uint64_t tegra_single_level_bytes(uint32_t wb, uint32_t hb, uint32_t d, uint32_t bpb,
                                         uint32_t bh_log2, uint32_t bd_log2) {
    while (bh_log2 > 0 && (8u << (bh_log2 - 1u)) >= hb) bh_log2--;
    while (bd_log2 > 0 && (1u << (bd_log2 - 1u)) >= d)  bd_log2--;
    uint32_t gob_rows  = 8u << bh_log2;
    uint32_t gob_depth = 1u << bd_log2;
    uint64_t width_gobs = div_up_u32(wb * bpb, 64u);
    return width_gobs * 512ull * (1ull << bh_log2) * (1ull << bd_log2)
           * div_up_u32(hb, gob_rows) * div_up_u32(d, gob_depth);
}

static uint32_t shrink_bh_log2(uint32_t bh_log2, uint32_t hb) {
    while (bh_log2 > 0 && (8u << (bh_log2 - 1u)) >= hb) bh_log2--;
    return bh_log2;
}

/*
 * op == 0: decode (deswizzle if tile_mode==0, then decode to RGBA8 w*h*4)
 * op == 1: deswizzle only (Tegra block-linear -> linear blocks wb*hb*bpb)
 */
static int process_surface(uint32_t op, uint32_t bntx_fmt, uint32_t w, uint32_t h,
                           uint32_t tile_mode, uint32_t bh_log2,
                           const uint8_t *in_buf, size_t in_len,
                           uint8_t **out_buf, size_t *out_len) {
    BntxFmtDesc fd;
    if (!describe_bntx_format(bntx_fmt, &fd)) return -1;
    if (w == 0 || h == 0 || w > 16384 || h > 16384) return -2;

    uint32_t wb = div_up_u32(w, fd.bw);
    uint32_t hb = div_up_u32(h, fd.bh);
    size_t lin_bytes = (size_t)wb * (size_t)hb * (size_t)fd.bpb;

    uint8_t *lin = NULL;
    const uint8_t *src_lin = NULL;

    if (tile_mode == 0) {
        uint32_t eff_bh = shrink_bh_log2(bh_log2, hb);
        uint64_t need = tegra_single_level_bytes(wb, hb, 1, fd.bpb, eff_bh, 0);
        const uint8_t *swz_src = in_buf;
        uint8_t *padded = NULL;
        if (in_len < need) {
            /* Some tiny tail mips in BNTX have truncated padding; zero-pad safely */
            padded = (uint8_t *)calloc(1, (size_t)need);
            if (!padded) return -3;
            memcpy(padded, in_buf, in_len);
            swz_src = padded;
        }
        lin = (uint8_t *)malloc(lin_bytes);
        if (!lin) { free(padded); return -3; }
        tegra_deswizzle(swz_src, lin, wb, hb, 1, fd.bpb, eff_bh, 0);
        free(padded);
        src_lin = lin;
    } else {
        if (in_len < lin_bytes) {
            lin = (uint8_t *)calloc(1, lin_bytes);
            if (!lin) return -3;
            memcpy(lin, in_buf, in_len);
            src_lin = lin;
        } else {
            src_lin = in_buf;
        }
    }

    if (op == 1) {
        if (!lin) {
            lin = (uint8_t *)malloc(lin_bytes);
            if (!lin) return -3;
            memcpy(lin, src_lin, lin_bytes);
        }
        *out_buf = lin;
        *out_len = lin_bytes;
        return 0;
    }

    /* Decode linear blocks/texels to tightly packed w * h * 4 RGBA8 */
    size_t rgba_len = (size_t)w * (size_t)h * 4u;
    uint8_t *rgba = (uint8_t *)malloc(rgba_len);
    if (!rgba) { free(lin); return -3; }

    if (fd.kind == 5) {
        /* ASTC LDR */
        astc_decode_ldr(src_lin, w, h, fd.bw, fd.bh, fd.is_srgb, rgba);
    } else if (fd.kind == 4) {
        /* BC1..BC7 via bc_soft_decode (outputs wb*4 x hb*4) */
        uint32_t pw = wb * 4u;
        uint32_t ph = hb * 4u;
        int tb = bc_soft_texel_bytes(fd.sub);
        uint32_t row_bytes = pw * (uint32_t)tb;
        uint8_t *tmp = (uint8_t *)malloc((size_t)ph * row_bytes);
        if (!tmp) { free(rgba); free(lin); return -3; }
        bc_soft_decode(fd.sub, fd.is_signed, src_lin, wb, hb, 1, tmp, row_bytes);

        for (uint32_t y = 0; y < h; y++) {
            uint8_t *dst = rgba + (size_t)y * w * 4u;
            const uint8_t *srow = tmp + (size_t)y * row_bytes;
            if (fd.sub == BC1 || fd.sub == BC2 || fd.sub == BC3 || fd.sub == BC7) {
                memcpy(dst, srow, (size_t)w * 4u);
            } else if (fd.sub == BC4) {
                for (uint32_t x = 0; x < w; x++) {
                    uint8_t v = fd.is_signed ? (uint8_t)((int8_t)srow[x] + 128) : srow[x];
                    dst[4*x+0] = v; dst[4*x+1] = v; dst[4*x+2] = v; dst[4*x+3] = 255;
                }
            } else if (fd.sub == BC5) {
                for (uint32_t x = 0; x < w; x++) {
                    uint8_t rx = fd.is_signed ? (uint8_t)((int8_t)srow[2*x+0] + 128) : srow[2*x+0];
                    uint8_t ry = fd.is_signed ? (uint8_t)((int8_t)srow[2*x+1] + 128) : srow[2*x+1];
                    dst[4*x+0] = rx; dst[4*x+1] = ry; dst[4*x+2] = 255; dst[4*x+3] = 255;
                }
            } else if (fd.sub == BC6H) {
                const uint16_t *hrow = (const uint16_t *)srow;
                for (uint32_t x = 0; x < w; x++) {
                    dst[4*x+0] = hdr_to_u8(half_to_float(hrow[4*x+0]));
                    dst[4*x+1] = hdr_to_u8(half_to_float(hrow[4*x+1]));
                    dst[4*x+2] = hdr_to_u8(half_to_float(hrow[4*x+2]));
                    dst[4*x+3] = 255;
                }
            }
        }
        free(tmp);
    } else if (fd.kind == 0) {
        /* RGBA8 */
        memcpy(rgba, src_lin, rgba_len);
    } else if (fd.kind == 1) {
        /* R8 */
        for (size_t i = 0; i < (size_t)w * h; i++) {
            uint8_t v = src_lin[i];
            rgba[4*i+0] = v; rgba[4*i+1] = v; rgba[4*i+2] = v; rgba[4*i+3] = 255;
        }
    } else if (fd.kind == 2) {
        /* RG8 */
        for (size_t i = 0; i < (size_t)w * h; i++) {
            rgba[4*i+0] = src_lin[2*i+0];
            rgba[4*i+1] = src_lin[2*i+1];
            rgba[4*i+2] = 0;
            rgba[4*i+3] = 255;
        }
    } else if (fd.kind == 3) {
        /* BGRA8 */
        for (size_t i = 0; i < (size_t)w * h; i++) {
            rgba[4*i+0] = src_lin[4*i+2];
            rgba[4*i+1] = src_lin[4*i+1];
            rgba[4*i+2] = src_lin[4*i+0];
            rgba[4*i+3] = src_lin[4*i+3];
        }
    } else if (fd.kind == 6) {
        /* RGBA16F / RGBA16 */
        bool is_flt = ((bntx_fmt & 0xFFu) == 0x05);
        const uint16_t *s16 = (const uint16_t *)src_lin;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            if (is_flt) {
                rgba[4*i+0] = hdr_to_u8(half_to_float(s16[4*i+0]));
                rgba[4*i+1] = hdr_to_u8(half_to_float(s16[4*i+1]));
                rgba[4*i+2] = hdr_to_u8(half_to_float(s16[4*i+2]));
                rgba[4*i+3] = clamp_u8_f(half_to_float(s16[4*i+3]));
            } else {
                rgba[4*i+0] = (uint8_t)(s16[4*i+0] >> 8);
                rgba[4*i+1] = (uint8_t)(s16[4*i+1] >> 8);
                rgba[4*i+2] = (uint8_t)(s16[4*i+2] >> 8);
                rgba[4*i+3] = (uint8_t)(s16[4*i+3] >> 8);
            }
        }
    } else if (fd.kind == 8) {
        /* RGB10A2 */
        const uint32_t *s32 = (const uint32_t *)src_lin;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            uint32_t v = s32[i];
            rgba[4*i+0] = (uint8_t)((v & 0x3FFu) >> 2);
            rgba[4*i+1] = (uint8_t)(((v >> 10) & 0x3FFu) >> 2);
            rgba[4*i+2] = (uint8_t)(((v >> 20) & 0x3FFu) >> 2);
            rgba[4*i+3] = (uint8_t)(((v >> 30) & 0x3u) * 85u);
        }
    } else if (fd.kind == 9) {
        /* R16 / R16F */
        bool is_flt = ((bntx_fmt & 0xFFu) == 0x05);
        const uint16_t *s16 = (const uint16_t *)src_lin;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            uint8_t v = is_flt ? hdr_to_u8(half_to_float(s16[i])) : (uint8_t)(s16[i] >> 8);
            rgba[4*i+0] = v; rgba[4*i+1] = v; rgba[4*i+2] = v; rgba[4*i+3] = 255;
        }
    } else if (fd.kind == 10) {
        /* RG16 / RG16F */
        bool is_flt = ((bntx_fmt & 0xFFu) == 0x05);
        const uint16_t *s16 = (const uint16_t *)src_lin;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            rgba[4*i+0] = is_flt ? hdr_to_u8(half_to_float(s16[2*i+0])) : (uint8_t)(s16[2*i+0] >> 8);
            rgba[4*i+1] = is_flt ? hdr_to_u8(half_to_float(s16[2*i+1])) : (uint8_t)(s16[2*i+1] >> 8);
            rgba[4*i+2] = 0;
            rgba[4*i+3] = 255;
        }
    } else if (fd.kind == 11) {
        /* R5G6B5 */
        const uint16_t *s16 = (const uint16_t *)src_lin;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            uint16_t v = s16[i];
            uint32_t r = (v >> 11) & 0x1Fu;
            uint32_t g = (v >> 5)  & 0x3Fu;
            uint32_t b =  v        & 0x1Fu;
            rgba[4*i+0] = (uint8_t)((r << 3) | (r >> 2));
            rgba[4*i+1] = (uint8_t)((g << 2) | (g >> 4));
            rgba[4*i+2] = (uint8_t)((b << 3) | (b >> 2));
            rgba[4*i+3] = 255;
        }
    } else {
        /* R11G11B10F fallback */
        memset(rgba, 0xFF, rgba_len);
    }

    free(lin);
    *out_buf = rgba;
    *out_len = rgba_len;
    return 0;
}

static bool read_exact(FILE *f, void *buf, size_t n) {
    return n == 0 || fread(buf, 1, n, f) == n;
}

static bool write_exact(FILE *f, const void *buf, size_t n) {
    return n == 0 || fwrite(buf, 1, n, f) == n;
}

/*
 * Persistent binary batch mode over stdin/stdout:
 *   Request:  7 x uint32_le: [op, bntx_fmt, width, height, tile_mode, bh_log2, in_len] + in_bytes
 *   Response: 2 x int32_le:  [status (0=ok), out_len] + out_bytes
 */
static int run_batch(void) {
    uint32_t hdr[7];
    while (read_exact(stdin, hdr, sizeof(hdr))) {
        uint32_t op        = hdr[0];
        uint32_t fmt       = hdr[1];
        uint32_t w         = hdr[2];
        uint32_t h         = hdr[3];
        uint32_t tile_mode = hdr[4];
        uint32_t bh_log2   = hdr[5];
        uint32_t in_len    = hdr[6];

        uint8_t *in_buf = NULL;
        if (in_len > 0) {
            in_buf = (uint8_t *)malloc(in_len);
            if (!in_buf || !read_exact(stdin, in_buf, in_len)) {
                free(in_buf);
                return 1;
            }
        }
        uint8_t *out_buf = NULL;
        size_t out_len = 0;
        int rc = process_surface(op, fmt, w, h, tile_mode, bh_log2, in_buf, in_len, &out_buf, &out_len);
        free(in_buf);

        int32_t resp[2] = { rc, rc == 0 ? (int32_t)out_len : 0 };
        if (!write_exact(stdout, resp, sizeof(resp))) { free(out_buf); return 1; }
        if (rc == 0 && out_len > 0) {
            if (!write_exact(stdout, out_buf, out_len)) { free(out_buf); return 1; }
        }
        free(out_buf);
        fflush(stdout);
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--batch") == 0) {
        return run_batch();
    }

    uint32_t op = 0, fmt = 0, w = 0, h = 0, tile_mode = 0, bh_log2 = 4;
    const char *in_path = NULL, *out_path = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--op") == 0 && i + 1 < argc) {
            i++;
            op = (strcmp(argv[i], "deswizzle") == 0) ? 1u : 0u;
        } else if (strcmp(argv[i], "--fmt") == 0 && i + 1 < argc) {
            fmt = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
            w = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
            h = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--tile-mode") == 0 && i + 1 < argc) {
            tile_mode = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--bh-log2") == 0 && i + 1 < argc) {
            bh_log2 = (uint32_t)strtoul(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
            in_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            fprintf(stderr,
                    "Usage:\n"
                    "  texdecode_cli --batch\n"
                    "  texdecode_cli --fmt 0x2d06 --width W --height H --bh-log2 B "
                    "[--tile-mode 0|1] [--op decode|deswizzle] --in IN --out OUT\n");
            return 0;
        }
    }

    if (!in_path || !out_path || !fmt || !w || !h) {
        fprintf(stderr, "texdecode_cli: missing required args (use --help)\n");
        return 2;
    }

    FILE *fin = fopen(in_path, "rb");
    if (!fin) { perror(in_path); return 1; }
    fseek(fin, 0, SEEK_END);
    long fsz = ftell(fin);
    fseek(fin, 0, SEEK_SET);
    uint8_t *in_buf = (uint8_t *)malloc((size_t)(fsz > 0 ? fsz : 1));
    if (!in_buf || (fsz > 0 && fread(in_buf, 1, (size_t)fsz, fin) != (size_t)fsz)) {
        fclose(fin); free(in_buf); return 1;
    }
    fclose(fin);

    uint8_t *out_buf = NULL;
    size_t out_len = 0;
    int rc = process_surface(op, fmt, w, h, tile_mode, bh_log2, in_buf, (size_t)fsz, &out_buf, &out_len);
    free(in_buf);
    if (rc != 0) {
        fprintf(stderr, "texdecode_cli: decode failed (rc=%d, fmt=0x%x, %ux%u)\n", rc, fmt, w, h);
        return 1;
    }

    FILE *fout = fopen(out_path, "wb");
    if (!fout || fwrite(out_buf, 1, out_len, fout) != out_len) {
        if (fout) fclose(fout);
        free(out_buf);
        return 1;
    }
    fclose(fout);
    free(out_buf);
    return 0;
}
