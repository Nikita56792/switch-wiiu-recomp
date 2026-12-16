// Tegra X1 block-linear (GOB) texture layout and deswizzle/swizzle routines.
// Endian-independent byte-level 16-byte sector transfers.
#include "nvn.h"
#include <string.h>

static uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }
static uint64_t align_up(uint64_t a, uint64_t b) { return (a + b - 1ull) / b * b; }

uint32_t tegra_default_block_height_log2(uint32_t height_in_blocks) {
    uint32_t gobs = div_up(height_in_blocks, 8u);
    uint32_t log2 = 0;
    while ((1u << log2) < gobs && log2 < 4u) log2++;
    return log2;
}

static uint32_t block_depth_for(uint32_t depth) {
    uint32_t log2 = 0;
    while ((1u << log2) < depth && log2 < 5u) log2++;
    return log2;
}

void tegra_layout_init(TexLayout *t) {
    uint32_t bh = (t->fmt && t->fmt->bh) ? t->fmt->bh : 1u;
    uint32_t hb = div_up(t->height ? t->height : 1u, bh);
    t->block_height_log2 = tegra_default_block_height_log2(hb);
    t->block_depth_log2  = t->depth > 1u ? block_depth_for(t->depth) : 0u;
}

static uint32_t level_block_height(uint32_t bh_log2, uint32_t hb) {
    while (bh_log2 > 0u && (8u << (bh_log2 - 1u)) >= hb) bh_log2--;
    return bh_log2;
}

static uint32_t level_block_depth(uint32_t bd_log2, uint32_t d) {
    while (bd_log2 > 0u && (1u << (bd_log2 - 1u)) >= d) bd_log2--;
    return bd_log2;
}

static uint64_t level_size(const TexLayout *t, uint32_t level, LevelLayout *out) {
    uint32_t w = t->width >> level;
    uint32_t h = t->height >> level;
    uint32_t d = t->depth >> level;
    if (!w) w = 1u;
    if (!h) h = 1u;
    if (!d) d = 1u;
    uint32_t bw  = (t->fmt && t->fmt->bw) ? t->fmt->bw : 1u;
    uint32_t bhf = (t->fmt && t->fmt->bh) ? t->fmt->bh : 1u;
    uint32_t bpb = (t->fmt && t->fmt->bpb) ? t->fmt->bpb : 4u;
    uint32_t wb  = div_up(w, bw);
    uint32_t hb  = div_up(h, bhf);
    uint32_t bh  = level_block_height(t->block_height_log2, hb);
    uint32_t bd  = level_block_depth(t->block_depth_log2, d);
    uint32_t gob_rows  = 8u << bh;
    uint32_t gob_depth = 1u << bd;
    uint64_t width_gobs = div_up(wb * bpb, 64u);
    uint64_t size = width_gobs * 512ull * (1ull << bh) * (1ull << bd)
                  * div_up(hb, gob_rows) * div_up(d, gob_depth);
    if (out) {
        out->w = w; out->h = h; out->d = d;
        out->wb = wb; out->hb = hb;
        out->block_height_log2 = bh;
        out->block_depth_log2  = bd;
    }
    return size;
}

LevelLayout tegra_level(const TexLayout *t, uint32_t level) {
    LevelLayout l;
    memset(&l, 0, sizeof l);
    uint64_t off = 0;
    for (uint32_t i = 0; i < level; i++) off += level_size(t, i, NULL);
    level_size(t, level, &l);
    l.offset = off;
    return l;
}

uint64_t tegra_layer_size(const TexLayout *t) {
    uint64_t size = 0;
    uint32_t levels = t->levels ? t->levels : 1u;
    for (uint32_t i = 0; i < levels; i++) size += level_size(t, i, NULL);
    if (t->layers > 1u) {
        size = align_up(size, 512ull << t->block_height_log2);
    }
    return size;
}

uint64_t tegra_total_size(const TexLayout *t) {
    return tegra_layer_size(t) * (t->layers ? t->layers : 1u);
}

static inline uint64_t gob_offset(uint32_t xb, uint32_t y, uint32_t z, uint32_t width_gobs,
                                  uint32_t bh_log2, uint32_t bd_log2, uint64_t slice_blocks_rows) {
    uint32_t gob_x = xb >> 6;
    uint32_t gob_y = y >> 3;
    uint32_t block_y = gob_y >> bh_log2;
    uint32_t gob_in_block_y = gob_y & ((1u << bh_log2) - 1u);
    uint32_t block_z = z >> bd_log2;
    uint32_t z_in_block = z & ((1u << bd_log2) - 1u);
    uint64_t block_size = 512ull << (bh_log2 + bd_log2);
    uint64_t off = ((uint64_t)block_z * slice_blocks_rows + block_y) * width_gobs * block_size;
    off += (uint64_t)gob_x * block_size;
    off += (((uint64_t)z_in_block << bh_log2) | gob_in_block_y) * 512ull;
    uint32_t xi = xb & 63u;
    uint32_t yi = y & 7u;
    off += ((xi >> 5) << 8) | ((yi >> 1) << 6) | (((xi >> 4) & 1u) << 5) | ((yi & 1u) << 4) | (xi & 0x0Fu);
    return off;
}

static void copy_surface(const uint8_t *src, uint8_t *dst, uint32_t wb, uint32_t hb, uint32_t d,
                         uint32_t bpb, uint32_t bh_log2, uint32_t bd_log2, bool to_linear) {
    uint32_t row_bytes  = wb * bpb;
    uint32_t width_gobs = (row_bytes + 63u) / 64u;
    uint32_t gob_rows   = 8u << bh_log2;
    uint64_t blocks_rows = (hb + gob_rows - 1u) / gob_rows;
    for (uint32_t z = 0; z < d; z++) {
        for (uint32_t y = 0; y < hb; y++) {
            uint64_t row_off = ((uint64_t)z * hb + y) * row_bytes;
            uint8_t       *lin_dst = dst + row_off;
            const uint8_t *lin_src = src + row_off;
            for (uint32_t x = 0; x < row_bytes; x += 16u) {
                uint32_t n = (row_bytes - x < 16u) ? (row_bytes - x) : 16u;
                uint64_t o = gob_offset(x, y, z, width_gobs, bh_log2, bd_log2, blocks_rows);
                if (to_linear) memcpy(lin_dst + x, src + o, n);
                else           memcpy(dst + o, lin_src + x, n);
            }
        }
    }
}

void tegra_deswizzle(const uint8_t *src, uint8_t *dst, uint32_t wb, uint32_t hb, uint32_t d,
                     uint32_t bpb, uint32_t bh_log2, uint32_t bd_log2) {
    copy_surface(src, dst, wb, hb, d, bpb, bh_log2, bd_log2, true);
}

void tegra_deswizzle_strided(const uint8_t *src, uint8_t *dst, uint32_t wb, uint32_t hb, uint32_t d,
                             uint32_t bpb, uint32_t bh_log2, uint32_t bd_log2,
                             size_t dst_row_stride, size_t dst_slice_stride) {
    if (!src || !dst || wb == 0u || hb == 0u || d == 0u || bpb == 0u) return;
    if (bh_log2 > 5u) bh_log2 = 5u;
    if (bd_log2 > 5u) bd_log2 = 5u;
    uint32_t row_bytes   = wb * bpb;
    size_t   row_stride  = dst_row_stride ? dst_row_stride : (size_t)row_bytes;
    size_t   slice_stride = dst_slice_stride ? dst_slice_stride : (row_stride * (size_t)hb);
    uint32_t copy_bytes  = ((size_t)row_bytes <= row_stride) ? row_bytes : (uint32_t)row_stride;
    uint32_t width_gobs  = (row_bytes + 63u) / 64u;
    uint32_t gob_rows    = 8u << bh_log2;
    uint64_t blocks_rows = (hb + gob_rows - 1u) / gob_rows;
    for (uint32_t z = 0u; z < d; z++) {
        uint8_t *slice_dst = dst + (size_t)z * slice_stride;
        for (uint32_t y = 0u; y < hb; y++) {
            uint8_t *lin_dst = slice_dst + (size_t)y * row_stride;
            for (uint32_t x = 0u; x < copy_bytes; x += 16u) {
                uint32_t n = (copy_bytes - x < 16u) ? (copy_bytes - x) : 16u;
                uint64_t o = gob_offset(x, y, z, width_gobs, bh_log2, bd_log2, blocks_rows);
                memcpy(lin_dst + x, src + o, n);
            }
        }
    }
}

void tegra_deswizzle_region(const uint8_t *src, uint8_t *dst, uint32_t wb, uint32_t hb,
                            uint32_t bpb, uint32_t bh_log2, uint32_t bd_log2,
                            uint32_t x0, uint32_t y0, uint32_t z0,
                            uint32_t rw, uint32_t rh, uint32_t rd,
                            size_t dst_row_stride) {
    if (!src || !dst || wb == 0u || hb == 0u || bpb == 0u || rw == 0u || rh == 0u || rd == 0u) return;
    if (x0 >= wb || y0 >= hb) return;
    if (bh_log2 > 5u) bh_log2 = 5u;
    if (bd_log2 > 5u) bd_log2 = 5u;
    uint32_t cw = (rw > wb - x0) ? (wb - x0) : rw;
    uint32_t ch = (rh > hb - y0) ? (hb - y0) : rh;
    uint32_t width_gobs  = (wb * bpb + 63u) / 64u;
    uint32_t gob_rows    = 8u << bh_log2;
    uint64_t blocks_rows = (hb + gob_rows - 1u) / gob_rows;
    uint32_t row_bytes   = cw * bpb;
    size_t   row_stride  = dst_row_stride ? dst_row_stride : ((size_t)rw * (size_t)bpb);
    uint32_t copy_bytes  = ((size_t)row_bytes <= row_stride) ? row_bytes : (uint32_t)row_stride;
    uint32_t xb          = x0 * bpb;
    for (uint32_t z = 0u; z < rd; z++) {
        uint8_t *slice_dst = dst + ((size_t)z * (size_t)rh) * row_stride;
        for (uint32_t y = 0u; y < ch; y++) {
            uint8_t *lin = slice_dst + (size_t)y * row_stride;
            for (uint32_t x = 0u; x < copy_bytes;) {
                uint32_t col = xb + x;
                uint32_t n   = 16u - (col & 15u);
                if (n > copy_bytes - x) n = copy_bytes - x;
                memcpy(lin + x,
                       src + gob_offset(col, y0 + y, z0 + z, width_gobs, bh_log2, bd_log2, blocks_rows),
                       n);
                x += n;
            }
        }
    }
}

void tegra_swizzle(const uint8_t *src, uint8_t *dst, uint32_t wb, uint32_t hb, uint32_t d,
                   uint32_t bpb, uint32_t bh_log2, uint32_t bd_log2) {
    copy_surface(src, dst, wb, hb, d, bpb, bh_log2, bd_log2, false);
}

void tegra_swizzle_region(const uint8_t *src, uint8_t *dst, uint32_t wb, uint32_t hb,
                          uint32_t bpb, uint32_t bh_log2, uint32_t bd_log2,
                          uint32_t x0, uint32_t y0, uint32_t z0,
                          uint32_t w, uint32_t h, uint32_t d) {
    uint32_t width_gobs  = (wb * bpb + 63u) / 64u;
    uint32_t gob_rows    = 8u << bh_log2;
    uint64_t blocks_rows = (hb + gob_rows - 1u) / gob_rows;
    uint32_t row_bytes   = w * bpb;
    for (uint32_t z = 0; z < d; z++) {
        for (uint32_t y = 0; y < h; y++) {
            const uint8_t *lin = src + ((uint64_t)z * h + y) * row_bytes;
            uint32_t xb = x0 * bpb;
            for (uint32_t x = 0; x < row_bytes;) {
                uint32_t col = xb + x;
                uint32_t n   = 16u - (col & 15u);
                if (n > row_bytes - x) n = row_bytes - x;
                memcpy(dst + gob_offset(col, y0 + y, z0 + z, width_gobs, bh_log2, bd_log2, blocks_rows),
                       lin + x, n);
                x += n;
            }
        }
    }
}
