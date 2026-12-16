/*
 * Bit-Exact Offline .bars IMA-ADPCM Pre-Baker for acnh-wiiu.
 *
 * Copies the EXACT, UNMODIFIED bars_compress_ima_adpcm() algorithm and all its
 * helpers (IMA tables, GC-ADPCM decoder, 48->24 kHz boxcar resampler, BWAV
 * header rewriter, BARS offset patcher) from runtime/services/fs_wiiu.c:2261-2716.
 *
 * Build:
 *   cc -O3 -Wall -Wextra -o build/bars_ima_baker tools/assets/bars_ima_baker.c
 *
 * Usage:
 *   1. Single-file CLI:
 *        bars_ima_baker <in.bars> <out.bars> <mode> <virt_size>
 *      Exits 0 on success (writes exactly <virt_size> bytes), non-zero on error.
 *
 *   2. Persistent binary batch mode (stdin -> stdout, zero temp files):
 *        bars_ima_baker --batch-stdio
 *      Loop reading 12-byte LE header: [u32 orig_sz, u32 virt_sz, u32 mode]
 *      followed by orig_sz bytes (orig_sz == 0 terminates cleanly).
 *      Writes 8-byte LE response: [u32 ok (1 or 0), u32 final_sz]
 *      followed by virt_sz bytes when ok == 1.
 */

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t le_ld16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t le_ld32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline void le_st16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void le_st32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

// ============================================================================
// EXACT, UNMODIFIED ALGORITHM COPIED FROM runtime/services/fs_wiiu.c:2261-2716
// ============================================================================
#define BARS_IMA_MODE_DOUBUTSUGO  0u
#define BARS_IMA_MODE_ADPCM       1u
#define BARS_IMA_CODEC_DOUB       0x494Eu
#define BARS_IMA_SENTINEL_C0      ((int16_t)0x7F01)
#define BARS_IMA_SENTINEL_C1      ((int16_t)(-0x7F01))

static const int16_t k_fs_ima_step_table[89] = {
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
    19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
    130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
    337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
    2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
    5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
    15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
};

static const int8_t k_fs_ima_index_table[16] = {
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8
};

static inline uint8_t fs_ima_step_encode(int16_t sample, int32_t *predictor, int32_t *step_idx) {
    int32_t step = (int32_t)k_fs_ima_step_table[*step_idx];
    int32_t diff = (int32_t)sample - *predictor;
    uint8_t nibble = 0u;
    if (diff < 0) {
        nibble = 8u;
        diff = -diff;
    }
    int32_t vpdiff = step >> 3;
    if (diff >= step) {
        nibble |= 4u;
        diff -= step;
        vpdiff += step;
    }
    int32_t step2 = step >> 1;
    if (diff >= step2) {
        nibble |= 2u;
        diff -= step2;
        vpdiff += step2;
    }
    int32_t step4 = step >> 2;
    if (diff >= step4) {
        nibble |= 1u;
        vpdiff += step4;
    }
    int32_t pred = *predictor;
    if (nibble & 8u) pred -= vpdiff;
    else             pred += vpdiff;
    if (pred > 32767)       pred = 32767;
    else if (pred < -32768) pred = -32768;
    *predictor = pred;
    int32_t idx = *step_idx + (int32_t)k_fs_ima_index_table[nibble];
    if (idx < 0)       idx = 0;
    else if (idx > 88) idx = 88;
    *step_idx = idx;
    return nibble;
}

static int cmp_u32_asc(const void *a, const void *b) {
    uint32_t va = *(const uint32_t *)a;
    uint32_t vb = *(const uint32_t *)b;
    return (va < vb) ? -1 : (va > vb ? 1 : 0);
}

static uint32_t bars_find_orig_span(const uint32_t *sorted_bo, uint32_t n_uniq, uint32_t bo, uint32_t src_sz) {
    uint32_t lo = 0u, hi = n_uniq;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2u;
        if (sorted_bo[mid] < bo) lo = mid + 1u;
        else                     hi = mid;
    }
    if (lo + 1u < n_uniq && sorted_bo[lo + 1u] > bo) {
        return sorted_bo[lo + 1u] - bo;
    }
    return (bo < src_sz) ? (src_sz - bo) : 0u;
}

static void bars_gc_adpcm_to_ima24(const uint8_t *adp_src, uint32_t nsamp,
                                   const int16_t coefs[16], int16_t init_h0, int16_t init_h1,
                                   uint8_t *ima_dst,
                                   uint32_t loop_start_24,
                                   int16_t *out_loop_pred, uint16_t *out_loop_step,
                                   bool *out_has_loop_ctx) {
    if (out_has_loop_ctx) *out_has_loop_ctx = false;
    uint32_t n24 = (nsamp + 1u) / 2u;
    int32_t h0 = (int32_t)init_h0;
    int32_t h1 = (int32_t)init_h1;
    int32_t ima_pred = 0;
    int32_t ima_step = 0;
    uint32_t out_idx = 0u;
    uint8_t *nib_out = ima_dst + 8u;
    const uint8_t *fp = adp_src;

    uint32_t done = 0u;
    while (done < nsamp) {
        uint8_t ps = fp[0];
        int32_t scale = 2048 << (ps & 15u);
        int32_t ci = (ps >> 4) & 7;
        int32_t c0 = (int32_t)coefs[ci * 2];
        int32_t c1 = (int32_t)coefs[ci * 2 + 1];

        uint32_t rem = nsamp - done;
        uint32_t take = (rem < 14u) ? rem : 14u;
        int16_t f_smp[14];
        for (uint32_t j = 0u; j < take; j++) {
            uint8_t b = fp[1u + (j >> 1)];
            int32_t nib = (j & 1u) ? (int32_t)(b & 0x0Fu) : (int32_t)(b >> 4);
            if (nib >= 8) nib -= 16;
            int32_t v = (nib * scale + c0 * h0 + c1 * h1 + 1024) >> 11;
            if (v > 32767)       v = 32767;
            else if (v < -32768) v = -32768;
            h1 = h0;
            h0 = v;
            f_smp[j] = (int16_t)v;
        }
        // Every full 14-sample frame produces exactly 7 decimated pairs (14 is even!)
        for (uint32_t p = 0u; p < take; p += 2u) {
            int32_t a = (int32_t)f_smp[p];
            int32_t b = (p + 1u < take) ? (int32_t)f_smp[p + 1u] : a;
            int16_t s24 = (int16_t)((a + b) >> 1);
            if (out_idx == 0u) {
                le_st16(ima_dst + 0u, (uint16_t)s24);
                ima_dst[2] = 0u; // init_step_idx = 0
                ima_dst[3] = 0u; // flags = 0
                le_st32(ima_dst + 4u, n24);
                ima_pred = (int32_t)s24;
                ima_step = 0;
            } else {
                if (loop_start_24 > 0u && out_idx == loop_start_24 && out_has_loop_ctx) {
                    *out_loop_pred    = (int16_t)ima_pred;
                    *out_loop_step    = (uint16_t)ima_step;
                    *out_has_loop_ctx = true;
                }
                uint8_t nib = fs_ima_step_encode(s24, &ima_pred, &ima_step);
                uint32_t ni = out_idx - 1u;
                if ((ni & 1u) == 0u) nib_out[ni >> 1] = nib;
                else                 nib_out[ni >> 1] |= (uint8_t)(nib << 4);
            }
            out_idx++;
        }
        done += take;
        fp += 8;
    }
}

static uint32_t bars_mode_a_check_bwav(const uint8_t *hdr, uint32_t hdr_avail, uint32_t orig_span) {
    if (!hdr || hdr_avail < 0x5Cu || orig_span < 0x5Cu || memcmp(hdr, "BWAV", 4) != 0) return 0u;
    uint16_t is_pref = le_ld16(hdr + 0x0Cu);
    uint16_t ch_cnt  = le_ld16(hdr + 0x0Eu);
    if (is_pref != 0u || ch_cnt != 1u) return 0u;
    uint16_t codec       = le_ld16(hdr + 0x10u);
    uint32_t nsamp       = le_ld32(hdr + 0x18u);
    uint32_t nonpref_off = le_ld32(hdr + 0x40u);
    if (codec != 0u || nsamp == 0u || nonpref_off < 0x5Cu ||
        (uint64_t)nonpref_off + (uint64_t)nsamp * 2ull > (uint64_t)orig_span) {
        return 0u;
    }
    uint32_t new_np_off = (nonpref_off + 63u) & ~63u;
    return new_np_off + 8u + (nsamp >> 1);
}

static uint32_t bars_mode_b_check_bwav(const uint8_t *hdr, uint32_t hdr_avail, uint32_t orig_span) {
    if (!hdr || hdr_avail < 0x10u || orig_span < 0x10u || memcmp(hdr, "BWAV", 4) != 0) return 0u;
    uint16_t is_pref = le_ld16(hdr + 0x0Cu);
    uint16_t ch_cnt  = le_ld16(hdr + 0x0Eu);
    if (is_pref != 0u || ch_cnt < 1u || ch_cnt > 2u) return 0u;
    uint32_t hdr_min = 0x10u + (uint32_t)ch_cnt * 0x4Cu;
    if (hdr_avail < hdr_min || orig_span < hdr_min) return 0u;
    uint32_t ch_rel = (hdr_min + 63u) & ~63u;
    for (uint32_t c = 0u; c < (uint32_t)ch_cnt; c++) {
        const uint8_t *sc = hdr + 0x10u + c * 0x4Cu;
        uint16_t codec    = le_ld16(sc + 0x00u);
        uint32_t sr       = le_ld32(sc + 0x04u);
        uint32_t nsamp    = le_ld32(sc + 0x08u);
        uint32_t np_nsamp = le_ld32(sc + 0x0Cu);
        uint32_t np_off   = le_ld32(sc + 0x30u);
        uint32_t full_f   = nsamp / 14u;
        uint32_t rem_s    = nsamp % 14u;
        uint64_t adp_b    = (uint64_t)full_f * 8ull + (rem_s ? (1ull + (rem_s + 1u) / 2u) : 0ull);
        if (codec != 1u || sr < 44100u || nsamp < 224u || np_nsamp != nsamp ||
            np_off < hdr_min || (uint64_t)np_off + adp_b > (uint64_t)orig_span) {
            return 0u;
        }
        ch_rel = (ch_rel + 63u) & ~63u;
        uint32_t n24       = (nsamp + 1u) / 2u;
        uint32_t ima_bytes = 8u + (n24 / 2u);
        ch_rel += ima_bytes;
    }
    return ch_rel;
}

static bool bars_compress_ima_adpcm(const uint8_t *src, uint32_t src_sz,
                                    uint8_t *dst, uint32_t dst_cap, uint8_t mode) {
    if (!src || !dst || src_sz < 16u || dst_cap < 16u) return false;
    if (memcmp(src, "BARS", 4) != 0) return false;
    uint32_t cnt = le_ld32(src + 12u);
    if (cnt == 0u || cnt > 4096u) return false;
    uint32_t off_tbl = 16u + cnt * 4u;
    if ((uint64_t)off_tbl + (uint64_t)cnt * 8ull > (uint64_t)src_sz) return false;

    uint32_t first_bwav = src_sz;
    uint32_t *sorted_bo = (uint32_t *)malloc(sizeof(uint32_t) * cnt);
    uint32_t *old_offs  = (uint32_t *)malloc(sizeof(uint32_t) * cnt);
    uint32_t *new_offs  = (uint32_t *)malloc(sizeof(uint32_t) * cnt);
    if (!sorted_bo || !old_offs || !new_offs) {
        free(sorted_bo);
        free(old_offs);
        free(new_offs);
        return false;
    }

    uint32_t n_bo = 0u;
    for (uint32_t i = 0u; i < cnt; i++) {
        uint32_t bo = le_ld32(src + off_tbl + i * 8u + 4u);
        if (bo != 0xFFFFFFFFu) {
            if (bo < first_bwav) first_bwav = bo;
            sorted_bo[n_bo++] = bo;
        }
    }
    if (first_bwav > dst_cap) {
        free(sorted_bo);
        free(old_offs);
        free(new_offs);
        return false;
    }
    memcpy(dst, src, first_bwav);

    // Sort & deduplicate asset offsets so verbatim passthrough knows exact original spans
    uint32_t n_uniq = 0u;
    if (n_bo > 0u) {
        qsort(sorted_bo, n_bo, sizeof(uint32_t), cmp_u32_asc);
        for (uint32_t i = 0u; i < n_bo; i++) {
            if (n_uniq == 0u || sorted_bo[i] != sorted_bo[n_uniq - 1u]) {
                sorted_bo[n_uniq++] = sorted_bo[i];
            }
        }
    }

    uint32_t n_mapped = 0u;
    uint32_t out_pos = first_bwav;

    for (uint32_t i = 0u; i < cnt; i++) {
        uint32_t bo = le_ld32(src + off_tbl + i * 8u + 4u);
        if (bo == 0xFFFFFFFFu) continue;

        // Reuse already-converted offset for shared BWAV entries
        bool found = false;
        for (uint32_t m = 0u; m < n_mapped; m++) {
            if (old_offs[m] == bo) {
                le_st32(dst + off_tbl + i * 8u + 4u, new_offs[m]);
                found = true;
                break;
            }
        }
        if (found) continue;

        out_pos = (out_pos + 63u) & ~63u;
        uint32_t orig_span = bars_find_orig_span(sorted_bo, n_uniq, bo, src_sz);
        uint32_t written = 0u;
        bool compressed = false;

        if ((uint64_t)bo + 0x10ull <= (uint64_t)src_sz && memcmp(src + bo, "BWAV", 4) == 0) {
            uint16_t ch_cnt = le_ld16(src + bo + 0x0Eu);

            if (mode == BARS_IMA_MODE_DOUBUTSUGO) {
                // Mode A: Mono 48 kHz PCM16 (codec=0, ch_count=1, is_prefetch=0) -> native 48 kHz 4-bit IMA-ADPCM
                uint32_t bwav_sz = ((uint64_t)bo + (uint64_t)orig_span <= (uint64_t)src_sz)
                    ? bars_mode_a_check_bwav(src + bo, orig_span, orig_span) : 0u;
                if (bwav_sz > 0u) {
                    uint32_t nsamp       = le_ld32(src + bo + 0x18u);
                    uint32_t nonpref_off = le_ld32(src + bo + 0x40u);
                    uint32_t new_np_off  = (nonpref_off + 63u) & ~63u;
                    if ((uint64_t)out_pos + (uint64_t)bwav_sz > (uint64_t)dst_cap) {
                        free(sorted_bo); free(old_offs); free(new_offs);
                        return false;
                    }
                    uint8_t *db = dst + out_pos;
                    memcpy(db, src + bo, nonpref_off);
                    if (new_np_off > nonpref_off) {
                        memset(db + nonpref_off, 0, new_np_off - nonpref_off);
                    }
                    // Keep BWAV magic, sample_rate (48000), num_samples & nonpref_nsamp (orig 48k);
                    // tag channel 0 codec = 0x494E with flags=1 for native 48 kHz 1:1 IMA decode in loader.c.
                    le_st16(db + 0x10u, BARS_IMA_CODEC_DOUB);
                    le_st32(db + 0x40u, new_np_off);
                    le_st32(db + 0x44u, new_np_off);

                    const uint8_t *sp = src + bo + nonpref_off;
                    uint8_t       *dp = db + new_np_off;
                    int16_t init_s = (int16_t)le_ld16(sp + 0u);
                    le_st16(dp + 0u, (uint16_t)init_s);
                    dp[2] = 0u; // init_step_idx = 0
                    dp[3] = 1u; // flags = 1 (native 48 kHz 1:1 IMA-ADPCM)
                    le_st32(dp + 4u, nsamp);

                    int32_t pred = (int32_t)init_s;
                    int32_t step_idx = 0;
                    uint8_t *nib_out = dp + 8u;
                    for (uint32_t k = 1u; k < nsamp; k++) {
                        int16_t s48 = (int16_t)le_ld16(sp + k * 2u);
                        uint8_t nib = fs_ima_step_encode(s48, &pred, &step_idx);
                        uint32_t ni = k - 1u;
                        if ((ni & 1u) == 0u) nib_out[ni >> 1] = nib;
                        else                 nib_out[ni >> 1] |= (uint8_t)(nib << 4);
                    }
                    written = bwav_sz;
                    compressed = true;
                }
            } else {
                // Mode B: Mono or Stereo embedded GC-ADPCM (codec=1, ch_count=1..2, is_prefetch=0,
                // sr>=44100, np_nsamp==nsamp, bounds within orig_span)
                uint32_t expect_sz = ((uint64_t)bo + (uint64_t)orig_span <= (uint64_t)src_sz)
                    ? bars_mode_b_check_bwav(src + bo, orig_span, orig_span) : 0u;
                if (expect_sz > 0u) {
                    if ((uint64_t)out_pos + (uint64_t)expect_sz > (uint64_t)dst_cap) {
                        free(sorted_bo); free(old_offs); free(new_offs);
                        return false;
                    }
                    uint32_t hdr_min = 0x10u + (uint32_t)ch_cnt * 0x4Cu;
                    uint32_t hdr_end = (hdr_min + 63u) & ~63u;
                    uint8_t *db = dst + out_pos;
                    memcpy(db, src + bo, hdr_min);
                    if (hdr_end > hdr_min) {
                        memset(db + hdr_min, 0, hdr_end - hdr_min);
                    }

                    uint32_t ch_rel = hdr_end;
                    for (uint32_t c = 0u; c < (uint32_t)ch_cnt; c++) {
                        uint32_t next_rel = (ch_rel + 63u) & ~63u;
                        if (next_rel > ch_rel) {
                            memset(db + ch_rel, 0, next_rel - ch_rel);
                        }
                        ch_rel = next_rel;
                        const uint8_t *sc = src + bo + 0x10u + c * 0x4Cu;
                        uint8_t       *dc = db  + 0x10u + c * 0x4Cu;

                        uint32_t sr         = le_ld32(sc + 0x04u);
                        uint32_t nsamp      = le_ld32(sc + 0x08u);
                        uint32_t np_off     = le_ld32(sc + 0x30u);
                        uint32_t loop_end   = le_ld32(sc + 0x3Cu);
                        uint32_t loop_start = le_ld32(sc + 0x40u);
                        int16_t  coefs[16];
                        for (int k = 0; k < 16; k++) {
                            coefs[k] = (int16_t)le_ld16(sc + 0x10u + (uint32_t)k * 2u);
                        }

                        uint32_t n24       = (nsamp + 1u) / 2u;
                        uint32_t ima_bytes = 8u + (n24 / 2u);

                        // Keep codec=1; halve sample_rate & counts; set sentinel IMA coefs
                        le_st32(dc + 0x04u, sr / 2u);
                        le_st32(dc + 0x08u, n24);
                        le_st32(dc + 0x0Cu, n24);
                        le_st16(dc + 0x10u, (uint16_t)BARS_IMA_SENTINEL_C0);
                        le_st16(dc + 0x12u, (uint16_t)BARS_IMA_SENTINEL_C1);
                        memset(dc + 0x14u, 0, 28u);
                        le_st32(dc + 0x30u, ch_rel);
                        le_st32(dc + 0x34u, ch_rel);
                        uint32_t new_lstart = 0u;
                        if (loop_end != 0xFFFFFFFFu) {
                            new_lstart = loop_start / 2u;
                            uint32_t new_lend = loop_end / 2u;
                            if (new_lend > n24) new_lend = n24;
                            if (new_lstart > new_lend) new_lstart = new_lend;
                            le_st32(dc + 0x3Cu, new_lend);
                            le_st32(dc + 0x40u, new_lstart);
                        }
                        memset(dc + 0x44u, 0, 6u); // clear pred_scale/h0/h1

                        // Always decode GC-ADPCM from sample 0 with init_h0=0, init_h1=0 (sc+0x46/+0x48
                        // hold loop_hist1/2 for loop_start, NOT sample 0 — fixes 407-channel sample-0 click!).
                        int16_t  loop_pred = 0;
                        uint16_t loop_step = 0u;
                        bool     has_loop_ctx = false;
                        bars_gc_adpcm_to_ima24(src + bo + np_off, nsamp, coefs, 0, 0, db + ch_rel,
                                               (loop_end != 0xFFFFFFFFu) ? new_lstart : 0u,
                                               &loop_pred, &loop_step, &has_loop_ctx);
                        if (has_loop_ctx) {
                            // Store O(1) IMA loop context sentinel (0x494C, loop_pred, loop_step) into dc+0x44..0x49
                            le_st16(dc + 0x44u, 0x494Cu);
                            le_st16(dc + 0x46u, (uint16_t)loop_pred);
                            le_st16(dc + 0x48u, loop_step);
                        }
                        ch_rel += ima_bytes;
                    }
                    written = ch_rel;
                    compressed = true;
                }
            }
        }

        if (!compressed) {
            // Safe verbatim passthrough for any non-matching/unexpected asset
            if (orig_span == 0u || (uint64_t)out_pos + (uint64_t)orig_span > (uint64_t)dst_cap) {
                free(sorted_bo); free(old_offs); free(new_offs);
                return false;
            }
            memcpy(dst + out_pos, src + bo, orig_span);
            written = orig_span;
        }

        old_offs[n_mapped] = bo;
        new_offs[n_mapped] = out_pos;
        n_mapped++;
        le_st32(dst + off_tbl + i * 8u + 4u, out_pos);
        out_pos += written;
    }

    uint32_t final_sz = (out_pos + 63u) & ~63u;
    if (final_sz > dst_cap) final_sz = dst_cap;
    le_st32(dst + 4u, final_sz);
    free(sorted_bo);
    free(old_offs);
    free(new_offs);
    return true;
}

// ============================================================================
// Host CLI & Persistent Batch Stdin/Stdout Driver
// ============================================================================

static bool read_exact(FILE *fp, uint8_t *buf, size_t n) {
    size_t got = 0;
    while (got < n) {
        size_t r = fread(buf + got, 1, n - got, fp);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

static bool write_exact(FILE *fp, const uint8_t *buf, size_t n) {
    size_t put = 0;
    while (put < n) {
        size_t w = fwrite(buf + put, 1, n - put, fp);
        if (w == 0) return false;
        put += w;
    }
    return true;
}

static int run_batch_stdio(void) {
    for (;;) {
        uint8_t req[12];
        size_t r = fread(req, 1, sizeof req, stdin);
        if (r == 0) {
            return 0; // clean EOF
        }
        if (r != sizeof req) {
            fprintf(stderr, "bars_ima_baker: truncated batch request header (%zu bytes)\n", r);
            return 2;
        }
        uint32_t orig_sz = le_ld32(req + 0u);
        uint32_t virt_sz = le_ld32(req + 4u);
        uint32_t mode_u  = le_ld32(req + 8u);
        if (orig_sz == 0u) {
            return 0; // clean sentinel shutdown
        }
        uint8_t *orig = (uint8_t *)malloc(orig_sz);
        if (!orig) {
            fprintf(stderr, "bars_ima_baker: malloc(%u) failed\n", orig_sz);
            return 3;
        }
        if (!read_exact(stdin, orig, orig_sz)) {
            fprintf(stderr, "bars_ima_baker: short read for orig payload (%u bytes)\n", orig_sz);
            free(orig);
            return 2;
        }
        uint8_t *out = (uint8_t *)calloc(1, virt_sz ? virt_sz : 1u);
        if (!out) {
            fprintf(stderr, "bars_ima_baker: calloc(%u) failed\n", virt_sz);
            free(orig);
            return 3;
        }
        bool ok = (mode_u <= 1u && virt_sz >= 16u &&
                   bars_compress_ima_adpcm(orig, orig_sz, out, virt_sz, (uint8_t)mode_u));
        free(orig);

        uint8_t resp[8];
        le_st32(resp + 0u, ok ? 1u : 0u);
        le_st32(resp + 4u, ok ? le_ld32(out + 4u) : 0u);
        if (!write_exact(stdout, resp, sizeof resp)) {
            free(out);
            return 4;
        }
        if (ok && virt_sz > 0u) {
            if (!write_exact(stdout, out, virt_sz)) {
                free(out);
                return 4;
            }
        }
        fflush(stdout);
        free(out);
    }
}

static int run_single_file(const char *in_path, const char *out_path,
                           uint8_t mode, uint32_t virt_size) {
    FILE *fin = fopen(in_path, "rb");
    if (!fin) {
        fprintf(stderr, "bars_ima_baker: failed to open '%s': %s\n", in_path, strerror(errno));
        return 1;
    }
    if (fseek(fin, 0, SEEK_END) != 0) {
        fprintf(stderr, "bars_ima_baker: fseek failed on '%s'\n", in_path);
        fclose(fin);
        return 1;
    }
    long fsz_l = ftell(fin);
    if (fsz_l <= 0 || (uint64_t)fsz_l > 0xFFFFFFFFull || fseek(fin, 0, SEEK_SET) != 0) {
        fprintf(stderr, "bars_ima_baker: invalid input size %ld for '%s'\n", fsz_l, in_path);
        fclose(fin);
        return 1;
    }
    uint32_t orig_sz = (uint32_t)fsz_l;
    uint8_t *orig = (uint8_t *)malloc(orig_sz);
    if (!orig) {
        fprintf(stderr, "bars_ima_baker: malloc(%u) failed\n", orig_sz);
        fclose(fin);
        return 1;
    }
    if (!read_exact(fin, orig, orig_sz)) {
        fprintf(stderr, "bars_ima_baker: short read on '%s'\n", in_path);
        free(orig);
        fclose(fin);
        return 1;
    }
    fclose(fin);

    uint8_t *out = (uint8_t *)calloc(1, virt_size ? virt_size : 1u);
    if (!out) {
        fprintf(stderr, "bars_ima_baker: calloc(%u) failed\n", virt_size);
        free(orig);
        return 1;
    }

    bool ok = bars_compress_ima_adpcm(orig, orig_sz, out, virt_size, mode);
    free(orig);
    if (!ok) {
        fprintf(stderr, "bars_ima_baker: bars_compress_ima_adpcm failed for '%s' (orig=%u virt=%u mode=%u)\n",
                in_path, orig_sz, virt_size, (unsigned)mode);
        free(out);
        return 1;
    }

    FILE *fout = fopen(out_path, "wb");
    if (!fout) {
        fprintf(stderr, "bars_ima_baker: failed to create '%s': %s\n", out_path, strerror(errno));
        free(out);
        return 1;
    }
    if (!write_exact(fout, out, virt_size)) {
        fprintf(stderr, "bars_ima_baker: write failed on '%s'\n", out_path);
        fclose(fout);
        free(out);
        return 1;
    }
    fclose(fout);
    free(out);
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--batch-stdio") == 0) {
        return run_batch_stdio();
    }
    if (argc != 5) {
        fprintf(stderr,
                "Usage:\n"
                "  %s <in.bars> <out.bars> <mode> <virt_size>\n"
                "  %s --batch-stdio\n",
                argv[0], argv[0]);
        return 2;
    }
    char *endp = NULL;
    unsigned long mode_ul = strtoul(argv[3], &endp, 0);
    if (!endp || *endp != '\0' || mode_ul > 1ul) {
        fprintf(stderr, "bars_ima_baker: invalid mode '%s' (expected 0 or 1)\n", argv[3]);
        return 2;
    }
    endp = NULL;
    unsigned long virt_ul = strtoul(argv[4], &endp, 0);
    if (!endp || *endp != '\0' || virt_ul < 16ul || virt_ul > 0xFFFFFFFFul) {
        fprintf(stderr, "bars_ima_baker: invalid virt_size '%s'\n", argv[4]);
        return 2;
    }
    return run_single_file(argv[1], argv[2], (uint8_t)mode_ul, (uint32_t)virt_ul);
}
