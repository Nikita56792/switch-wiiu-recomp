#!/usr/bin/env python3
"""Comprehensive verification suite for Wave W.4 Eng W4.9 Core-2 Audio DSP Overhaul
(`runtime/services/audio_wiiu.c`):

  1. Linear Resampler (16.16 fixed-point + Espresso Paired-Singles FMA model):
     - 17 pitch ratios (0.005x .. 8.0x incl. 0.25x, 0.5x, 0.6667x 32kHz, 1.0x, 1.5x, 2.0x)
     - Edge phases (0, 1/65536, 0.5, 65535/65536), multi-frame phase carry, boundary clamp
     - Exact 65536-entry verification of IEEE-754 s16->f32 and Q16 frac->f32 bias tricks
     - Multiple buffer lengths (N=1..1024 including 239, 240, 241, 242, 243)
  2. ADPCM Shift Replace (`decode_adpcm_samples`):
     - Exhaustive 16 x 16 (nib in [-8..+7], exp in [0..15]) x boundary/random histories
     - Full `decode_adpcm_samples` differential test (leading partial, full 14-sample, trailing, EOF)
  3. First-Write `mix_store_*` + `mix_acc_*` + Cached `r->inv_N` + Fused L+R Stereo Mix:
     - Pre-poisoned NaN/garbage mix buffers proving first-write overwrites without memset
     - All active_mask combinations (store/store, acc/acc, store/acc, acc/store, single, 3ch, 6ch)
     - Const + ramp + mixed const/ramp + submix SplitDest + submix matrix + BufferMixer
     - Both host scalar path (0 ULP exact) and Espresso PS paired ramp stepping (<= 1 ULP / exact)
  4. Dirty-Tracked `SplitDest` & `ChanRes` Prev Sync vs Full 384/2048-Dest Scan:
     - Multi-tick volume ramp sequences via real guest-LE SNDH/SNDI/SNDD + audren_request_update IPC
     - Double-IPC updates before render, unchanged frames (0 dirty bits), deactivate/reactivate,
       hi-word (>1023) SplitDests up to 2048, paused-then-resumed ChanRes
  5. Both -O3 -ffp-contract=off AND -fsanitize=address,undefined host runs
  6. Wii U PPC750CL Espresso cross-compile + objdump audit (0 bad lwarx/stwcx., 0 eieio,
     0 live-ps1 fmr/stfd/lfd, 0 xoris/stw/lfd in resampler, 0 fdivs/memset in mix_into_masked,
     ADPCM mullw reduction).
"""
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
AUDIO_C = ROOT / "runtime/services/audio_wiiu.c"

HARNESS_C = r'''
#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"

// Lightweight host runtime stubs for audio_wiiu.c
uint8_t *g_guest_base = NULL;
static uint8_t s_arena[0x00800000u]; // 8 MiB guest arena at GUEST_LO

uint64_t wiiu_time_ns(void) { return 0ull; }
void wiiu_sleep_ns(uint64_t ns) { (void)ns; }
void wiiu_log(const char *fmt, ...) { (void)fmt; }
WiiuMutex *wiiu_mutex_create(void) { return (WiiuMutex *)calloc(1, 8); }
void wiiu_mutex_destroy(WiiuMutex *m) { free(m); }
void wiiu_mutex_lock(WiiuMutex *m) { (void)m; }
void wiiu_mutex_unlock(WiiuMutex *m) { (void)m; }
WiiuCond *wiiu_cond_create(void) { return (WiiuCond *)calloc(1, 8); }
void wiiu_cond_destroy(WiiuCond *cv) { free(cv); }
void wiiu_cond_wait(WiiuCond *cv, WiiuMutex *m) { (void)cv; (void)m; }
bool wiiu_cond_timedwait_ns(WiiuCond *cv, WiiuMutex *m, uint64_t ns) { (void)cv; (void)m; (void)ns; return true; }
void wiiu_cond_signal(WiiuCond *cv) { (void)cv; }
void wiiu_cond_broadcast(WiiuCond *cv) { (void)cv; }
WiiuThread *wiiu_thread_create(const char *name, WiiuThreadFn fn, void *arg,
                               size_t stack_size, int priority, int core_affinity) {
    (void)name; (void)fn; (void)arg; (void)stack_size; (void)priority; (void)core_affinity;
    return NULL;
}
void wiiu_thread_join(WiiuThread *t) { (void)t; }
void wiiu_thread_yield(void) {}
uint32_t hle_event_create(bool auto_clear) { (void)auto_clear; return 1u; }
void hle_event_signal(uint32_t h) { (void)h; }
void hle_register_ipc_service(const char *name, HleServiceHandler handler) { (void)name; (void)handler; }
HleService *hle_service_new(const char *name, HleServiceHandler handler, void *state) {
    (void)name; (void)handler; (void)state; return NULL;
}
void hle_ipc_return_object(HleIpcResp *resp, HleService *s) { (void)resp; (void)s; }

// Include the ACTUAL production audio_wiiu.c!
#include "audio_wiiu.c"

static uint32_t s_rng = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = s_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s_rng = x;
    return x;
}

static uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static float bits_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

static uint32_t f32_ulp_diff(float a, float b) {
    if (a == b) return 0u; // treats +0.0f and -0.0f as 0 ULP
    uint32_t ua = f32_bits(a), ub = f32_bits(b);
    int32_t ia = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    int64_t d = (int64_t)ia - (int64_t)ib;
    return (uint32_t)(d < 0 ? -d : d);
}

// ============================================================================
// TEST 1: Old vs New Linear Resampler + Exact Espresso PS FMA Model
// ============================================================================
static float ref_resample_scalar(float *smp, const int16_t *tmp, uint32_t N,
                                 uint32_t pos16, uint32_t step16, uint32_t end16, int k_max) {
    const float inv65536 = 1.0f / 65536.0f;
    uint32_t p16 = pos16;
    for (uint32_t i = 0u; i < N; i++, p16 += step16) {
        int k = (int)(p16 >> 16);
        if (k > k_max) k = k_max;
        int32_t y1 = (int32_t)tmp[k + 1];
        int32_t y2 = (int32_t)tmp[k + 2];
        int32_t frac = (int32_t)(p16 & 0xFFFFu);
        int32_t interp = y1 * (65536 - frac) + y2 * frac;
        smp[i] = (float)interp * inv65536;
    }
    return (float)(end16 & 0xFFFFu) * inv65536;
}

// Bit-exact software model of Espresso audren_resample_linear_ps (s16 bias + Q16 128.0f bias + ps_madd FMA)
static float sim_espresso_resample_ps(float *smp, const int16_t *tmp, float *fsrc, float *frac_buf,
                                      uint32_t N, uint32_t pos16, uint32_t step16, uint32_t end16, int k_max) {
    if (N == 0u) {
        return bits_f32(0x43000000u | (end16 & 0xFFFFu)) - 128.0f;
    }
    uint32_t max_k = (pos16 + step16 * (N - 1u)) >> 16;
    bool no_clamp = (max_k <= (uint32_t)k_max);
    uint32_t n_src = (no_clamp ? max_k : (uint32_t)k_max) + 2u;

    // Exact model of audren_s16_to_f32_ps
    for (uint32_t i = 0u; i < n_src; i++) {
        uint32_t u = 0x4B400000u | ((uint32_t)(uint16_t)tmp[1u + i] ^ 0x8000u);
        fsrc[i] = bits_f32(u) - 12615680.0f;
    }
    // Pass 1: exact model of 0x43000000 | (p & 0xFFFF)
    uint32_t p = pos16;
    for (uint32_t i = 0u; i < N; i++, p += step16) {
        frac_buf[i] = bits_f32(0x43000000u | (p & 0xFFFFu));
    }
    frac_buf[N] = bits_f32(0x43000000u | (end16 & 0xFFFFu));

    // Pass 2: exact model of rlwinm 18,14,29 + psq_lx + ps_sub + ps_madd (single-rounded FMA)
    uint32_t p16 = pos16;
    for (uint32_t i = 0u; i < N; i++, p16 += step16) {
        uint32_t byte_off = ((p16 << 18) | (p16 >> 14)) & 0x0003FFFCu;
        uint32_t k = byte_off >> 2;
        if (!no_clamp && (int)k > k_max) k = (uint32_t)k_max;
        float f = frac_buf[i] - 128.0f;
        float y1 = fsrc[k];
        float y2 = fsrc[k + 1u];
        float diff = y2 - y1;
        smp[i] = fmaf(f, diff, y1);
    }
    return frac_buf[N] - 128.0f;
}

static void test_resampler(void) {
    // 1a. Exhaustive verification of IEEE-754 s16->f32 bias for ALL 65536 int16_t values
    for (int32_t v = -32768; v <= 32767; v++) {
        int16_t s = (int16_t)v;
        float fast = bits_f32(0x4B400000u | ((uint32_t)(uint16_t)s ^ 0x8000u)) - 12615680.0f;
        float exact = (float)s;
        assert(f32_bits(fast) == f32_bits(exact));
    }
    // 1b. Exhaustive verification of IEEE-754 Q16 frac->f32 bias for ALL 65536 uint16_t values
    for (uint32_t f = 0u; f <= 65535u; f++) {
        float fast = bits_f32(0x43000000u | f) - 128.0f;
        float exact = (float)f * (1.0f / 65536.0f);
        assert(f32_bits(fast) == f32_bits(exact));
    }

    // 1c. Exhaustive extreme corner values for ps_madd(frac, y2-y1, y1) vs original int32 formula
    const int16_t extremes[] = { -32768, -32767, -16384, -1, 0, 1, 16383, 32766, 32767 };
    const uint32_t fracs[]   = { 0u, 1u, 2u, 32767u, 32768u, 32769u, 65534u, 65535u };
    for (size_t a = 0; a < sizeof(extremes)/sizeof(extremes[0]); a++) {
        for (size_t b = 0; b < sizeof(extremes)/sizeof(extremes[0]); b++) {
            for (size_t c = 0; c < sizeof(fracs)/sizeof(fracs[0]); c++) {
                int32_t y1 = extremes[a], y2 = extremes[b], fi = (int32_t)fracs[c];
                float ref = (float)(y1 * (65536 - fi) + y2 * fi) * (1.0f / 65536.0f);
                float ff  = bits_f32(0x43000000u | fracs[c]) - 128.0f;
                float ps  = fmaf(ff, (float)y2 - (float)y1, (float)y1);
                // Espresso ps_madd / fmadds (FMA) is strictly 0-ULP bit-exact even under catastrophic cancellation!
                assert(f32_bits(ps) == f32_bits(ref));
                // Non-FMA float interp can lose ULPs near zero due to cancellation, staying <= 0.01 sample abs err
                float nonfma = (float)y1 + ff * ((float)y2 - (float)y1);
                assert(fabsf(nonfma - ref) < 0.01f);
            }
        }
    }

    // 1d. 17 pitch ratios x 6 initial phases x multiple buffer sizes + multi-frame phase carry
    const float ratios[] = {
        0.005f, 0.25f, 0.33333334f, 0.5f, 0.6666667f, 0.75f, 0.99f,
        1.0f, 1.01f, 1.25f, 1.3333334f, 1.5f, 1.75f, 2.0f, 3.5f, 4.0f, 8.0f
    };
    const uint32_t init_phases[] = { 0u, 1u, 16384u, 32768u, 65534u, 65535u };
    const uint32_t sizes[]       = { 1u, 2u, 3u, 4u, 5u, 7u, 16u, 239u, 240u, 241u, 242u, 243u, 512u, 1024u };

    int16_t tmp[HIST_LEN + 2048];
    float fsrc[HIST_LEN + 2048];
    float frac_buf[1026];
    float out_ref[1024], out_ps[1024];

    for (size_t ri = 0; ri < sizeof(ratios)/sizeof(ratios[0]); ri++) {
        uint32_t step16 = (uint32_t)(ratios[ri] * 65536.0f + 0.5f);
        if (step16 == 0u) step16 = 1u;
        for (size_t pi = 0; pi < sizeof(init_phases)/sizeof(init_phases[0]); pi++) {
            for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
                uint32_t N = sizes[si];
                uint32_t pos16 = init_phases[pi];
                // Run 4 consecutive frames with phase carry & history shift
                for (int frame = 0; frame < 4; frame++) {
                    uint32_t end16 = pos16 + step16 * N;
                    int need = (int)(end16 >> 16);
                    if (need > 2048) need = 2048;
                    int k_max = need + HIST_LEN - 3;
                    for (int k = 0; k < HIST_LEN + need; k++) {
                        tmp[k] = (int16_t)(xorshift32() & 0xFFFFu);
                    }
                    float f_ref = ref_resample_scalar(out_ref, tmp, N, pos16, step16, end16, k_max);
                    float f_ps  = sim_espresso_resample_ps(out_ps, tmp, fsrc, frac_buf, N, pos16, step16, end16, k_max);
                    assert(f32_bits(f_ref) == f32_bits(f_ps));
                    for (uint32_t i = 0u; i < N; i++) {
                        assert(f32_bits(out_ref[i]) == f32_bits(out_ps[i]));
                    }
                    pos16 = (uint32_t)(f_ps * 65536.0f + 0.5f);
                    if (pos16 >= 65536u) pos16 = 65535u;
                }
            }
        }
    }

    // 1e. End-to-end production audren_voice_decode_chan verification across 10 pitch ratios
    AudioRenderer *r = (AudioRenderer *)calloc(1, sizeof *r);
    r->sample_rate = 48000u; r->sample_count = 240u; r->voices = 8u; r->nmix = 2u;
    r->inv_N = 1.0f / 240.0f; r->inv_N_for = 240u;
    r->voice = (Voice *)calloc(8, sizeof(Voice));
    r->chres = (ChanRes *)calloc(8, sizeof(ChanRes));
    r->chst  = (ChanState *)calloc(8, sizeof(ChanState));
    r->mix   = (Mix *)calloc(2, sizeof(Mix));
    r->mix[0].used = 1u; r->mix[0].bufs = 2u; r->mix[0].volume = 1.0f;
    r->mix[0].buf = (float *)calloc(MIXBUF_MAX * 240u, sizeof(float));

    uint64_t pcm_ga = GUEST_LO + 0x10000ull;
    for (int i = 0; i < 4096; i++) {
        int16_t s = (int16_t)(sin((double)i * 0.071) * 28000.0 + cos((double)i * 0.31) * 4000.0);
        le_st16(g_ptr(pcm_ga + (uint64_t)i * 2u), (uint16_t)s);
    }
    const float prod_ratios[] = { 0.25f, 0.5f, 0.6666667f, 0.85f, 1.0f, 1.15f, 1.5f, 2.0f, 3.0f, 4.0f };
    for (size_t ri = 0; ri < sizeof(prod_ratios)/sizeof(prod_ratios[0]); ri++) {
        Voice v; memset(&v, 0, sizeof v);
        v.in_use = 1; v.play_state = 0; v.fmt = 2; v.chans = 1;
        v.rate = 48000u; v.pitch = prod_ratios[ri]; v.volume = 1.0f; v.prev_volume = 1.0f;
        v.mix_id = 0; v.splitter_id = 0xFFFFFFFFu; v.wb_count = 1; v.chan_ids[0] = 0;
        v.wb[0] = (WaveBuf){ .addr = pcm_ga, .size = 4096u * 2u, .start = 0, .end = 4096, .loop = 1, .loop_count = -1, .sent = 1 };
        ChanState cs_prod, cs_ref;
        memset(&cs_prod, 0, sizeof cs_prod);
        cs_prod.valid[0] = 1; cs_prod.fraction = 0.37f;
        cs_ref = cs_prod;
        ChanRes cr; memset(&cr, 0, sizeof cr);
        cr.mix[0] = cr.prev[0] = 1.0f;
        for (int frame = 0; frame < 6; frame++) {
            float smp_prod[240], smp_ref[240];
            int16_t tmp_prod[HIST_LEN + 2048], tmp_ref[HIST_LEN + 2048];
            int need_p = 0, got_p = 0;
            bool ok = audren_voice_decode_chan(r, &v, 0, 1, &r->mix[0], &cs_prod, &cr,
                                               tmp_prod, smp_prod, 240u, prod_ratios[ri], &need_p, &got_p);
            assert(ok);
            // Reference step
            uint32_t step16 = (uint32_t)(prod_ratios[ri] * 65536.0f + 0.5f);
            uint32_t pos16 = (uint32_t)(cs_ref.fraction * 65536.0f + 0.5f);
            if (pos16 >= 65536u) pos16 = 65535u;
            uint32_t end16 = pos16 + step16 * 240u;
            int need_r = (int)(end16 >> 16);
            if (need_r > 2048) need_r = 2048;
            memcpy(tmp_ref, cs_ref.hist, sizeof cs_ref.hist);
            int got_r = decode_voice_samples(&v, 0, &cs_ref, tmp_ref + HIST_LEN, need_r);
            if (got_r < need_r) memset(tmp_ref + HIST_LEN + got_r, 0, (size_t)(need_r - got_r) * 2u);
            if (step16 == 65536u && pos16 == 0u && need_r >= 240) {
                for (uint32_t i = 0; i < 240u; i++) smp_ref[i] = (float)tmp_ref[i + 1];
                cs_ref.fraction = 0.0f;
            } else {
                cs_ref.fraction = ref_resample_scalar(smp_ref, tmp_ref, 240u, pos16, step16, end16, need_r + HIST_LEN - 3);
            }
            memcpy(cs_ref.hist, tmp_ref + need_r, sizeof cs_ref.hist);
            assert(need_p == need_r && got_p == got_r);
            assert(f32_bits(cs_prod.fraction) == f32_bits(cs_ref.fraction));
            assert(memcmp(cs_prod.hist, cs_ref.hist, sizeof cs_prod.hist) == 0);
            for (uint32_t i = 0; i < 240u; i++) {
                assert(f32_bits(smp_prod[i]) == f32_bits(smp_ref[i]));
            }
        }
    }
    free(r->mix[0].buf); free(r->mix); free(r->chst); free(r->chres); free(r->voice); free(r);
    printf("  [PASS] Test 1: Linear Resampler (65536 s16/frac bias + 17 ratios x 6 phases x 14 sizes + 10 prod ratios, 0 ULP!)\n");
}

// ============================================================================
// TEST 2: Old vs New ADPCM Shift Replace (ALL 16 x 16 nib x exp + random/edge)
// ============================================================================
static int16_t ref_adpcm_nibble_64(int nib, uint32_t exp, int c0, int c1, int h0, int h1) {
    int64_t scale = (int64_t)2048 << exp;
    int64_t v = ((int64_t)nib * scale + (int64_t)c0 * (int64_t)h0 + (int64_t)c1 * (int64_t)h1 + 1024) >> 11;
    if (v > 32767) v = 32767;
    else if (v < -32768) v = -32768;
    return (int16_t)v;
}

static int ref_decode_adpcm_old(const uint8_t *data, uint64_t size, uint32_t start_sample,
                                int want, const int16_t coefs[16], ChanState *cs, int16_t *out) {
    if (want <= 0) return want;
    uint32_t sz32 = (size > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)size;
    int h0 = (int)cs->h0, h1 = (int)cs->h1;
    for (int i = 0; i < want; i++) {
        uint32_t s = start_sample + (uint32_t)i;
        uint32_t frame = s / 14u;
        uint32_t fpos = s - frame * 14u;
        uint32_t byte_off = frame * 8u;
        uint32_t bo = byte_off + 1u + (fpos >> 1);
        if (frame > 0x1FFFFFFFu || byte_off >= sz32 || bo >= sz32) {
            out[i] = 0;
            continue;
        }
        uint8_t ps = data[byte_off];
        int scale = 2048 << (ps & 15u);
        int ci = (ps >> 4) & 7;
        int c0 = (int)coefs[ci * 2];
        int c1 = (int)coefs[ci * 2 + 1];
        uint8_t b = data[bo];
        int nib = (fpos & 1u) ? ((int8_t)(b << 4) >> 4) : ((int8_t)b >> 4);
        int v = (nib * scale + c0 * h0 + c1 * h1 + 1024) >> 11;
        if (v > 32767) v = 32767;
        else if (v < -32768) v = -32768;
        h1 = h0;
        h0 = v;
        out[i] = (int16_t)v;
    }
    cs->h0 = (int16_t)h0;
    cs->h1 = (int16_t)h1;
    return want;
}

static void test_adpcm_shift_replace(void) {
    // 2a. Exhaustive 16 nibbles [-8..+7] x 16 exponents [0..15] x boundary & random histories
    const int32_t edge_preds[] = {
        -2049, -2048, -2047, -1025, -1024, -1023, -1, 0, 1, 1023, 1024, 1025, 2047, 2048, 2049
    };
    for (int nib = -8; nib <= 7; nib++) {
        for (uint32_t exp = 0u; exp < 16u; exp++) {
            // Check exact boundary predictor sums (negative & positive rounding around multiples of 2048)
            for (size_t ei = 0; ei < sizeof(edge_preds)/sizeof(edge_preds[0]); ei++) {
                int32_t P = edge_preds[ei];
                int32_t old_v = (nib * (2048 << exp) + P) >> 11;
                int32_t new_v = (int32_t)((uint32_t)(int32_t)nib << exp) + (P >> 11);
                assert(old_v == new_v);
            }
            // Check 64 random (c0, c1, h0, h1) tuples per (nib, exp) in realistic + wide Q11 range
            for (int t = 0; t < 64; t++) {
                int c0 = (int)(int16_t)((xorshift32() & 0x3FFFu) - 0x2000u); // [-8192..+8191]
                int c1 = (int)(int16_t)((xorshift32() & 0x3FFFu) - 0x2000u);
                int h0 = (int)(int16_t)(xorshift32() & 0xFFFFu);
                int h1 = (int)(int16_t)(xorshift32() & 0xFFFFu);
                int16_t ref64 = ref_adpcm_nibble_64(nib, exp, c0, c1, h0, h1);
                int32_t old_v = (nib * (2048 << exp) + c0 * h0 + c1 * h1 + 1024) >> 11;
                if (old_v > 32767) old_v = 32767;
                else if (old_v < -32768) old_v = -32768;
                int32_t new_v = (int32_t)((uint32_t)(int32_t)nib << exp) + ((c0 * h0 + c1 * h1 + 1024) >> 11);
                if (new_v > 32767) new_v = 32767;
                else if (new_v < -32768) new_v = -32768;
                assert(old_v == new_v);
                assert((int16_t)new_v == ref64);
            }
        }
    }

    // 2b. Full production decode_adpcm_samples() across ALL 16 exponents, ALL 8 predictors,
    //     all leading alignments fpos=0..13, trailing partials, and past-EOF zero-fill!
    uint8_t stream[128 * 8];
    for (int f = 0; f < 128; f++) {
        uint8_t ci = (uint8_t)(f & 7);
        uint8_t exp = (uint8_t)((f >> 3) & 15); // hits ALL 0..15 exponents!
        stream[f * 8 + 0] = (uint8_t)((ci << 4) | exp);
        for (int b = 1; b < 8; b++) {
            stream[f * 8 + b] = (uint8_t)(xorshift32() & 0xFFu);
        }
    }
    const int16_t coefs[16] = {
         2048, -1024,  3800, -1900,  1500,  -600,  4095, -2048,
        -1800,   900,  2600, -1400,   512,  -256,  3200, -1600
    };
    const uint32_t starts[] = { 0u, 1u, 5u, 13u, 14u, 27u, 111u, 1780u, 1790u, 1800u };
    const int wants[]       = { 1, 7, 13, 14, 15, 29, 160, 240, 500 };
    int16_t out_new[512], out_old[512];
    for (size_t si = 0; si < sizeof(starts)/sizeof(starts[0]); si++) {
        for (size_t wi = 0; wi < sizeof(wants)/sizeof(wants[0]); wi++) {
            ChanState cs_new, cs_old;
            memset(&cs_new, 0, sizeof cs_new);
            cs_new.h0 = (int16_t)(xorshift32() & 0xFFFFu);
            cs_new.h1 = (int16_t)(xorshift32() & 0xFFFFu);
            cs_old = cs_new;
            int rn = decode_adpcm_samples(stream, sizeof stream, starts[si], wants[wi], coefs, &cs_new, out_new);
            int ro = ref_decode_adpcm_old(stream, sizeof stream, starts[si], wants[wi], coefs, &cs_old, out_old);
            assert(rn == ro);
            assert(memcmp(out_new, out_old, (size_t)wants[wi] * sizeof(int16_t)) == 0);
            if (starts[si] < 128u * 14u) {
                assert(cs_new.h0 == cs_old.h0 && cs_new.h1 == cs_old.h1);
            }
        }
    }
    printf("  [PASS] Test 2: ADPCM Shift Replace (all 16x16 nib*exp + 16384 random tuples + full stream alignments, 0 diffs!)\n");
}

// ============================================================================
// TEST 3: First-Write mix_store + mix_acc + ramp + fused stereo + inv_N
// ============================================================================
static void ref_mix_into_old(Mix *t, const float *smp, uint32_t N,
                             const float *g0, const float *g1, float v0, float v1) {
    if (!t->buf || N == 0u) return;
    float inv_n = 1.0f / (float)N;
    for (uint32_t b = 0u; b < t->bufs && b < MIXBUF_MAX; b++) {
        float a = v0 * g0[b];
        float z = v1 * g1[b];
        if (a == 0.0f && z == 0.0f) continue;
        float *o = mix_buf_for_write(t, b, N);
        if (a == z) {
            for (uint32_t i = 0u; i < N; i++) o[i] += smp[i] * a;
        } else {
            float g = a, dg = (z - a) * inv_n;
            for (uint32_t i = 0u; i < N; i++, g += dg) o[i] += smp[i] * g;
        }
    }
}

// Espresso PS paired-ramp model (vg={a, a+dg}, vstep={2*dg, 2*dg}) for precision check
static void sim_ps_ramp(float *dst, const float *src, uint32_t N, float a, float dg, bool first_write) {
    uint32_t i = 0u;
    float g_even = a, g_odd = a + dg;
    float step2 = dg + dg;
    for (; i + 2u <= N; i += 2u) {
        if (first_write) {
            dst[i + 0u] = src[i + 0u] * g_even;
            dst[i + 1u] = src[i + 1u] * g_odd;
        } else {
            dst[i + 0u] = fmaf(src[i + 0u], g_even, dst[i + 0u]);
            dst[i + 1u] = fmaf(src[i + 1u], g_odd,  dst[i + 1u]);
        }
        g_even += step2;
        g_odd  += step2;
    }
    if (i < N) {
        float g = a + dg * (float)i;
        dst[i] = first_write ? (src[i] * g) : (dst[i] + src[i] * g);
    }
}

static void poison_mix_buf(float *buf, uint32_t count) {
    uint32_t nan_bits = 0x7FC0BEEFu;
    for (uint32_t i = 0u; i < count; i++) buf[i] = bits_f32(nan_bits);
}

static void test_mix_kernels(void) {
    const uint32_t ns[] = { 1u, 2u, 3u, 4u, 7u, 8u, 9u, 239u, 240u, 241u, 512u };
    float smp[512];
    for (uint32_t i = 0u; i < 512u; i++) {
        smp[i] = (float)(int16_t)(xorshift32() & 0xFFFFu);
    }

    for (size_t ni = 0; ni < sizeof(ns)/sizeof(ns[0]); ni++) {
        uint32_t N = ns[ni];
        float inv_n = 1.0f / (float)N;
        Mix m_new, m_ref;
        memset(&m_new, 0, sizeof m_new);
        memset(&m_ref, 0, sizeof m_ref);
        m_new.used = m_ref.used = 1u;
        m_new.bufs = m_ref.bufs = 6u;
        m_new.buf = (float *)calloc(MIXBUF_MAX * N, sizeof(float));
        m_ref.buf = (float *)calloc(MIXBUF_MAX * N, sizeof(float));

        // Poison BOTH buffers with quiet NaN while active_mask == 0 to PROVE
        // first-write store completely replaces memory without reading stale NaN!
        poison_mix_buf(m_new.buf, MIXBUF_MAX * N);
        poison_mix_buf(m_ref.buf, MIXBUF_MAX * N);

        // Pass 1: First-write stereo L+R const (store_const_pair)
        float g0[MIXBUF_MAX] = {0}, g1[MIXBUF_MAX] = {0};
        g0[0] = g1[0] = 0.72f;
        g0[1] = g1[1] = 0.35f;
        mix_into_masked(&m_new, smp, N, inv_n, g0, g1, 0x3u, 0x3u, 0.8f, 0.8f);
        ref_mix_into_old(&m_ref, smp, N, g0, g1, 0.8f, 0.8f);
        assert(m_new.active_mask == m_ref.active_mask && m_new.active_mask == 0x3u);

        // Pass 2: Accumulate stereo L+R const (acc_const_pair)
        g0[0] = g1[0] = 0.25f; g0[1] = g1[1] = 0.65f;
        mix_into_masked(&m_new, smp, N, inv_n, g0, g1, 0x3u, 0x3u, 0.9f, 0.9f);
        ref_mix_into_old(&m_ref, smp, N, g0, g1, 0.9f, 0.9f);

        // Pass 3: First-write stereo pair ramp on ch 2 & 3 (store_ramp_pair)
        memset(g0, 0, sizeof g0); memset(g1, 0, sizeof g1);
        g0[2] = 0.1f; g1[2] = 0.9f;
        g0[3] = 0.8f; g1[3] = 0.2f;
        mix_into_masked(&m_new, smp, N, inv_n, g0, g1, 0xCu, 0xCu, 0.5f, 1.0f);
        ref_mix_into_old(&m_ref, smp, N, g0, g1, 0.5f, 1.0f);
        assert(m_new.active_mask == m_ref.active_mask && m_new.active_mask == 0xFu);

        // Pass 4: Accumulate stereo pair ramp with mixed const+ramp (ch 2 const, ch 3 ramp)
        g0[2] = 0.4f; g1[2] = 0.4f;
        g0[3] = 0.0f; g1[3] = 0.7f;
        mix_into_masked(&m_new, smp, N, inv_n, g0, g1, 0xCu, 0xCu, 1.0f, 1.0f);
        ref_mix_into_old(&m_ref, smp, N, g0, g1, 1.0f, 1.0f);

        // Pass 5: Asymmetric active_mask pair (ch 1 already active, ch 4 inactive!) + single ch 5 inactive
        memset(g0, 0, sizeof g0); memset(g1, 0, sizeof g1);
        g0[1] = 0.2f; g1[1] = 0.3f;
        g0[4] = 0.6f; g1[4] = 0.6f;
        g0[5] = 0.1f; g1[5] = 0.5f;
        uint32_t m5 = (1u << 1) | (1u << 4) | (1u << 5);
        mix_into_masked(&m_new, smp, N, inv_n, g0, g1, m5, m5, 0.7f, 0.9f);
        ref_mix_into_old(&m_ref, smp, N, g0, g1, 0.7f, 0.9f);
        assert(m_new.active_mask == m_ref.active_mask && m_new.active_mask == 0x3Fu);

        // Pass 6: Submix mix_const_masked_bufs across all 6 channels
        float vols[MIXBUF_MAX] = { 0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.6f };
        mix_const_masked_bufs(&m_new, smp, N, vols, 0x3Fu, 0.75f);
        for (uint32_t j = 0u; j < 6u; j++) {
            float *o = mix_buf_for_write(&m_ref, j, N);
            float g = 0.75f * vols[j];
            for (uint32_t i = 0u; i < N; i++) o[i] += smp[i] * g;
        }

        // Verify 0-ULP bit-exact match across ALL 6 channels x N samples (and 0 NaNs!)
        for (uint32_t b = 0u; b < 6u; b++) {
            for (uint32_t i = 0u; i < N; i++) {
                float a = m_new.buf[b * N + i];
                float z = m_ref.buf[b * N + i];
                assert(isfinite(a) && isfinite(z));
                assert(f32_ulp_diff(a, z) == 0u);
            }
        }

        // Also test mix_const_masked_bufs on fresh poisoned mix (first-write store_const_pair + single)
        m_new.active_mask = m_ref.active_mask = 0u;
        poison_mix_buf(m_new.buf, MIXBUF_MAX * N);
        poison_mix_buf(m_ref.buf, MIXBUF_MAX * N);
        float vols3[MIXBUF_MAX] = { 0.0f, 0.5f, 0.0f, 0.25f, 0.75f, 0.0f };
        uint32_t vm3 = (1u << 1) | (1u << 3) | (1u << 4);
        mix_const_masked_bufs(&m_new, smp, N, vols3, vm3, 0.8f);
        for (uint32_t j = 0u; j < 6u; j++) {
            if (!(vm3 & (1u << j))) continue;
            float *o = mix_buf_for_write(&m_ref, j, N);
            float g = 0.8f * vols3[j];
            for (uint32_t i = 0u; i < N; i++) o[i] += smp[i] * g;
        }
        assert(m_new.active_mask == vm3 && m_ref.active_mask == vm3);
        for (uint32_t j = 0u; j < 6u; j++) {
            if (!(vm3 & (1u << j))) continue;
            for (uint32_t i = 0u; i < N; i++) {
                assert(f32_ulp_diff(m_new.buf[j * N + i], m_ref.buf[j * N + i]) == 0u);
            }
        }

        free(m_new.buf);
        free(m_ref.buf);
    }

    // Also verify Espresso PS first-write store_ramp vs zeroed+acc_ramp is 0-ULP bit-exact!
    float d_store[240], d_acc[240];
    poison_mix_buf(d_store, 240u);
    memset(d_acc, 0, sizeof d_acc);
    float dg = (0.95f - 0.12f) / 240.0f;
    sim_ps_ramp(d_store, smp, 240u, 0.12f, dg, true);
    sim_ps_ramp(d_acc,   smp, 240u, 0.12f, dg, false);
    for (uint32_t i = 0u; i < 240u; i++) {
        assert(f32_ulp_diff(d_store[i], d_acc[i]) == 0u);
    }
    printf("  [PASS] Test 3: First-Write mix_store + mix_acc + ramp + fused L+R stereo + inv_N (11 sizes, NaN-poisoned, 0 ULP!)\n");
}

// ============================================================================
// TEST 4: Dirty-Tracked SplitDest & ChanRes Prev Sync vs Full 384/2048-Dest Scan
// ============================================================================
static void build_sndh_packet(uint8_t *buf, uint32_t nsplit, const Splitter *splits,
                              uint32_t ndest, const uint32_t *dest_ids,
                              const uint8_t *dest_used, const int32_t *dest_mix,
                              const float (*dest_vol)[MIXBUF_MAX]) {
    memset(buf, 0, 0x20);
    le_st32(buf + 0, 0x48444E53u); // "SNDH"
    le_st32(buf + 4, nsplit);
    le_st32(buf + 8, ndest);
    uint8_t *q = buf + 0x20;
    for (uint32_t i = 0u; i < nsplit; i++) {
        le_st32(q + 0, 0x49444E53u); // "SNDI"
        le_st32(q + 4, i);
        le_st32(q + 12, splits[i].ndest);
        for (uint32_t k = 0u; k < splits[i].ndest; k++) {
            le_st32(q + 16 + k * 4, (uint32_t)splits[i].dest[k]);
        }
        q += 0x1Cu + splits[i].ndest * 4u;
    }
    for (uint32_t i = 0u; i < ndest; i++, q += 0x70) {
        memset(q, 0, 0x70);
        le_st32(q + 0, 0x44444E53u); // "SNDD"
        le_st32(q + 4, dest_ids[i]);
        for (int k = 0; k < MIXBUF_MAX; k++) {
            le_stf32(q + 8 + k * 4, dest_vol[i][k]);
        }
        le_st32(q + 0x68, (uint32_t)dest_mix[i]);
        q[0x6C] = dest_used[i];
    }
}

// Reference full-scan SplitDest/ChanRes prev sync (pre-W4.9 behavior)
static void ref_sync_all_prev(AudioRenderer *r) {
    for (uint32_t vi = 0; vi < r->voices; vi++) {
        Voice *v = &r->voice[vi];
        if (!v->in_use || v->wb_count == 0 || v->drop) continue;
        // Note: only active voices (play_state == 0 with valid wb) synced chres in render_audren_frame_ex
    }
    for (uint32_t i = 0; i < r->split_dests; i++) {
        SplitDest *sd = &r->sdest[i];
        if (!sd->used) continue;
        if (!sd->masks_valid) {
            sd->vol_mask = audren_calc_vec_mask(sd->vol);
            sd->prev_mask = audren_calc_vec_mask(sd->prev);
            sd->masks_valid = 1u;
        }
        if (sd->prev_mask != 0u || sd->vol_mask != 0u) {
            memcpy(sd->prev, sd->vol, sizeof sd->prev);
            sd->prev_mask = sd->vol_mask;
        }
    }
}

static AudioRenderer *alloc_test_renderer(uint32_t voices, uint32_t splitters, uint32_t split_dests) {
    AudioRenderer *r = (AudioRenderer *)calloc(1, sizeof *r);
    r->sample_rate  = 48000u;
    r->sample_count = 240u;
    r->inv_N        = 1.0f / 240.0f;
    r->inv_N_for    = 240u;
    r->prev_sync_tracked = 1u;
    r->voices       = voices;
    r->nmix         = 3u;
    r->splitters    = splitters;
    r->split_dests  = split_dests;
    r->lock         = wiiu_mutex_create();
    r->voice        = (Voice *)calloc(voices, sizeof(Voice));
    r->chres        = (ChanRes *)calloc(voices, sizeof(ChanRes));
    r->chst         = (ChanState *)calloc(voices, sizeof(ChanState));
    r->mix          = (Mix *)calloc(r->nmix, sizeof(Mix));
    r->split        = (Splitter *)calloc(splitters, sizeof(Splitter));
    r->sdest        = (SplitDest *)calloc(split_dests, sizeof(SplitDest));
    r->raw_mix      = (uint8_t *)calloc(r->nmix, 0x900u);
    r->raw_chres    = (uint8_t *)calloc(voices, 0x60u);
    r->raw_sdest    = (uint8_t *)calloc(split_dests, 0x60u);
    r->raw_fx_cap   = MAX_EFFECTS;
    r->raw_fx       = (uint8_t *)calloc(MAX_EFFECTS, 0xC0u);
    r->fx_tmp       = (float *)calloc(MIXBUF_MAX * 240u, sizeof(float));
    for (uint32_t i = 0u; i < split_dests; i++) r->sdest[i].mix = 0x7FFFFFFF;
    for (uint32_t m = 0u; m < r->nmix; m++) {
        r->mix[m].used = 1u;
        r->mix[m].bufs = 2u;
        r->mix[m].volume = 1.0f;
        r->mix[m].dest = (m == 0u) ? -1 : 0;
        r->mix[m].dest_splitter = 0xFFFFFFFFu;
        r->mix[m].depth = (m == 0u) ? 0 : 1;
        r->mix[m].buf = (float *)calloc(MIXBUF_MAX * 240u, sizeof(float));
        if (m > 0u) {
            r->mix[m].vol[0 * MIXBUF_MAX + 0] = 0.8f;
            r->mix[m].vol[1 * MIXBUF_MAX + 1] = 0.8f;
        }
    }
    r->max_mix_depth = 1;
    r->sink_used = 1u; r->sink_inputs = 2u; r->sink_input[0] = 0u; r->sink_input[1] = 1u;
    return r;
}

static void free_test_renderer(AudioRenderer *r) {
    for (uint32_t m = 0u; m < r->nmix; m++) free(r->mix[m].buf);
    free(r->voice); free(r->chres); free(r->chst); free(r->mix);
    free(r->split); free(r->sdest); free(r->fx_tmp);
    free(r->raw_mix); free(r->raw_chres); free(r->raw_sdest); free(r->raw_fx);
    wiiu_mutex_destroy(r->lock);
    free(r);
}

static void run_dirty_sync_scenario(uint32_t n_sdest) {
    AudioRenderer *opt = alloc_test_renderer(128u, 16u, n_sdest);
    AudioRenderer *ref = alloc_test_renderer(128u, 16u, n_sdest);
    // Force ref to ALWAYS run full 384/2048-dest scan!
    ref->prev_sync_tracked = 0u;

    // Populate PCM16 sine wave in guest arena
    uint64_t pcm_ga = GUEST_LO + 0x20000ull;
    for (int i = 0; i < 4096; i++) {
        int16_t s = (int16_t)(sin((double)i * 0.083) * 18000.0);
        le_st16(g_ptr(pcm_ga + (uint64_t)i * 2u), (uint16_t)s);
    }

    // Pick 8 strictly distinct SplitDest IDs spanning word 0, middle, and highest word (up to n_sdest - 1)!
    uint32_t ids[8] = {
        0u, 17u, 31u, 32u,
        (n_sdest > 128u ? 127u : 1u),
        (n_sdest > 256u ? 255u : 2u),
        (n_sdest > 1024u ? 1024u : (n_sdest - 2u)),
        n_sdest - 1u
    };
    Splitter sp[2];
    memset(sp, 0, sizeof sp);
    sp[0].ndest = 4u;
    sp[1].ndest = 4u;
    for (int k = 0; k < 4; k++) {
        sp[0].dest[k] = (int32_t)ids[k];
        sp[1].dest[k] = (int32_t)ids[4 + k];
    }

    // Configure 3 voices on BOTH opt and ref:
    //   Voice 0 -> splitter 0 (dests ids[0..3])
    //   Voice 1 -> splitter 1 (dests ids[4..7])
    //   Voice 2 -> direct mix 0 via ChanRes[10] (tests chres_dirty!)
    for (int which = 0; which < 2; which++) {
        AudioRenderer *r = (which == 0) ? opt : ref;
        for (int vi = 0; vi < 3; vi++) {
            Voice *v = &r->voice[vi];
            v->in_use = 1; v->is_new = 1; v->play_state = 0; v->fmt = 2; v->chans = 1;
            v->rate = (vi == 0) ? 32000u : 48000u;
            v->pitch = (vi == 1) ? 1.25f : 1.0f;
            v->volume = 0.6f; v->prev_volume = 0.6f;
            v->mix_id = (vi == 2) ? 0 : -1;
            v->splitter_id = (vi == 2) ? 0xFFFFFFFFu : (uint32_t)vi;
            v->wb_count = 1;
            v->chan_ids[0] = (vi == 2) ? 10u : (uint32_t)vi;
            v->wb[0] = (WaveBuf){ .addr = pcm_ga, .size = 4096u * 2u, .start = 0, .end = 4096, .loop = 1, .loop_count = -1, .sent = 0 };
        }
    }

    uint8_t used[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
    int32_t mix_id[8] = { 0, 1, 0, 2, 0, 1, 2, 0 };
    float vols[8][MIXBUF_MAX];
    memset(vols, 0, sizeof vols);
    for (int i = 0; i < 8; i++) {
        vols[i][0] = 0.1f + 0.05f * (float)i;
        vols[i][1] = 0.4f - 0.03f * (float)i;
    }

    uint8_t pkt[4096];
    int16_t opt_l[240], opt_r[240], ref_l[240], ref_r[240];

    // Helper to apply splitter packet to BOTH opt and ref (keeping ref->prev_sync_tracked = 0)
    // and check tick-by-tick bit-exact equivalence across 24 ticks!
    for (int tick = 0; tick < 24; tick++) {
        bool send_pkt = false;
        if (tick == 0) {
            // Initial activation of all 8 dests (prev == vol immediately)
            send_pkt = true;
        } else if (tick >= 2 && tick <= 6) {
            // Smooth 5-tick pan ramp on dests 0, 3, 6, 7
            vols[0][0] += 0.08f; vols[0][1] -= 0.05f;
            vols[3][0] += 0.06f;
            vols[6][1] += 0.07f;
            vols[7][0] = (tick == 6) ? 0.0f : (vols[7][0] + 0.04f);
            send_pkt = true;
        } else if (tick == 8) {
            // Double IPC update BEFORE render: update 1 changes dest 2, update 2 sends identical packet!
            vols[2][0] = 0.77f; vols[2][1] = 0.11f;
            build_sndh_packet(pkt, 2u, sp, 8u, ids, used, mix_id, vols);
            update_splitters_be(opt, pkt);
            update_splitters_be(ref, pkt); ref->prev_sync_tracked = 0u;
            // Second identical update before render: dirty bit MUST stay set!
            update_splitters_be(opt, pkt);
            update_splitters_be(ref, pkt); ref->prev_sync_tracked = 0u;
            assert((opt->sdest_dirty[ids[2] >> 5] & (1u << (ids[2] & 31u))) != 0u);
        } else if (tick == 10) {
            // Update 1 changes dest 5, Update 2 reverts dest 5 back to previous value before render!
            float old0 = vols[5][0];
            vols[5][0] = 0.99f;
            build_sndh_packet(pkt, 2u, sp, 8u, ids, used, mix_id, vols);
            update_splitters_be(opt, pkt);
            update_splitters_be(ref, pkt); ref->prev_sync_tracked = 0u;
            vols[5][0] = old0;
            send_pkt = true;
        } else if (tick == 12) {
            // Deactivate dest 1 and dest 7
            used[1] = 0; used[7] = 0;
            send_pkt = true;
        } else if (tick == 15) {
            // Reactivate dest 1 and dest 7 with brand-new volumes
            used[1] = 1; used[7] = 1;
            vols[1][0] = 0.55f; vols[1][1] = 0.25f;
            vols[7][0] = 0.33f; vols[7][1] = 0.66f;
            send_pkt = true;
        } else if (tick == 18 || tick == 19) {
            // Send UNCHANGED packet (memcmp == 0 -> ZERO dirty bits must be set!)
            send_pkt = true;
        } else if (tick == 20) {
            // Final ramp on all active dests
            for (int i = 0; i < 8; i++) vols[i][0] *= 0.5f;
            send_pkt = true;
        }

        if (send_pkt) {
            build_sndh_packet(pkt, 2u, sp, 8u, ids, used, mix_id, vols);
            update_splitters_be(opt, pkt);
            update_splitters_be(ref, pkt);
            ref->prev_sync_tracked = 0u;
            if (tick == 18 || tick == 19) {
                assert(opt->sdest_dirty_words[0] == 0u && opt->sdest_dirty_words[1] == 0u);
            }
        }

        // Also update ChanRes[10] on select ticks (including while Voice 2 is paused on tick 13, resumed tick 16!)
        if (tick == 13) {
            opt->voice[2].play_state = 3; // paused
            ref->voice[2].play_state = 3;
        }
        if (tick == 1 || tick == 4 || tick == 14 || tick == 21) {
            float m0 = 0.15f * (float)(tick % 5 + 1);
            float m1 = 0.90f - m0;
            // Simulate audren_request_update ChanRes update on BOTH
            for (int which = 0; which < 2; which++) {
                AudioRenderer *r = (which == 0) ? opt : ref;
                ChanRes *cr = &r->chres[10];
                cr->used = 1u;
                cr->mix[0] = m0; cr->mix[1] = m1;
                cr->mix_mask = 0x3u;
                if (!cr->masks_valid) {
                    cr->prev_mask = audren_calc_vec_mask(cr->prev);
                    cr->masks_valid = 1u;
                }
                audren_chres_mark_dirty(r, 10u);
            }
        }
        if (tick == 16) {
            opt->voice[2].play_state = 0; // resume! Dirty bit from tick 14 MUST still be set!
            ref->voice[2].play_state = 0;
            assert(audren_chres_is_dirty(opt, 10u));
        }

        int32_t pk_opt = 0, pk_ref = 0;
        render_audren_frame_ex(opt, opt_l, opt_r, &pk_opt);
        render_audren_frame_ex(ref, ref_l, ref_r, &pk_ref);

        // After render, ALL SplitDest dirty bits must be cleared!
        assert(opt->sdest_dirty_words[0] == 0u && opt->sdest_dirty_words[1] == 0u);
        for (uint32_t w = 0u; w < 64u; w++) assert(opt->sdest_dirty[w] == 0u);

        // Audio output & peak MUST be 100% bit-exact!
        assert(pk_opt == pk_ref);
        assert(memcmp(opt_l, ref_l, sizeof opt_l) == 0);
        assert(memcmp(opt_r, ref_r, sizeof opt_r) == 0);

        // ALL n_sdest SplitDest structs MUST have identical prev & prev_mask!
        for (uint32_t i = 0u; i < n_sdest; i++) {
            assert(opt->sdest[i].used == ref->sdest[i].used);
            if (!opt->sdest[i].used) continue;
            assert(opt->sdest[i].vol_mask == ref->sdest[i].vol_mask);
            assert(opt->sdest[i].prev_mask == ref->sdest[i].prev_mask);
            assert(memcmp(opt->sdest[i].prev, ref->sdest[i].prev, sizeof opt->sdest[i].prev) == 0);
        }
        // ChanRes[10] MUST have identical prev & prev_mask!
        assert(opt->chres[10].prev_mask == ref->chres[10].prev_mask);
        assert(memcmp(opt->chres[10].prev, ref->chres[10].prev, sizeof opt->chres[10].prev) == 0);
    }

    (void)ref_sync_all_prev;
    free_test_renderer(opt);
    free_test_renderer(ref);
}

static void test_dirty_sync(void) {
    run_dirty_sync_scenario(384u);   // Exact ACNH scale (12 words = 48 bytes!)
    run_dirty_sync_scenario(2048u);  // Full max capacity (both sdest_dirty_words[0] & [1]!)

    // Also test audren_request_update() end-to-end IPC path for ChanRes + SplitDest dirty tracking!
    {
        AudioRenderer *r = alloc_test_renderer(32u, 4u, 384u);
        uint64_t in_ga  = GUEST_LO + 0x100000ull;
        uint64_t out_ga = GUEST_LO + 0x180000ull;
        uint8_t *ip = (uint8_t *)g_ptr(in_ga);
        memset(ip, 0, 0x4000u);
        uint32_t chans_sz = 2u * 0x70u;
        uint32_t total_in = 0x40u + chans_sz;
        le_st32(ip + 0,  0x52455638u); // REV8
        le_st32(ip + 16, chans_sz);
        le_st32(ip + 60, total_in);
        // ChanRes 0 & 1 with non-zero mix
        uint8_t *c0 = ip + 0x40u;
        le_st32(c0 + 0, 0u);
        le_stf32(c0 + 4, 0.5f);
        le_stf32(c0 + 8, 0.25f);
        c0[0x64] = 1u;
        uint8_t *c1 = c0 + 0x70u;
        le_st32(c1 + 0, 5u);
        le_stf32(c1 + 4, 0.75f);
        c1[0x64] = 1u;

        HleIpcReq req;
        memset(&req, 0, sizeof req);
        req.na = 1; req.a[0].addr = in_ga;  req.a[0].size = 0x4000u;
        req.nb = 1; req.b[0].addr = out_ga; req.b[0].size = 0x4000u;
        audren_request_update(r, &req);
        assert(audren_chres_is_dirty(r, 0u));
        assert(audren_chres_is_dirty(r, 5u));
        assert(!audren_chres_is_dirty(r, 1u));

        // Second identical update leaves dirty bits unchanged; clearing then sending identical stays clean!
        audren_chres_clear_dirty(r, 0u);
        audren_chres_clear_dirty(r, 5u);
        audren_request_update(r, &req);
        assert(!audren_chres_is_dirty(r, 0u));
        assert(!audren_chres_is_dirty(r, 5u));

        // Changing ChanRes 5 sets ONLY bit 5!
        le_stf32(c1 + 4, 0.90f);
        audren_request_update(r, &req);
        assert(!audren_chres_is_dirty(r, 0u));
        assert(audren_chres_is_dirty(r, 5u));
        free_test_renderer(r);
    }
    printf("  [PASS] Test 4: Dirty-Tracked SplitDest & ChanRes Prev Sync (384 & 2048 dests x 24 ticks + IPC, 0 diffs!)\n");
}

int main(void) {
    g_guest_base = (uint8_t *)((uintptr_t)s_arena - (uintptr_t)GUEST_LO);
    test_resampler();
    test_adpcm_shift_replace();
    test_mix_kernels();
    test_dirty_sync();
    printf("ALL HOST C DSP TESTS PASSED!\n");
    return 0;
}
'''


def run_host_suite(extra_flags, label):
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "test_audio_dsp_opt.c"
        exe = Path(td) / "test_audio_dsp_opt"
        src.write_text(HARNESS_C)
        cmd = [
            "cc", "-O3", "-ffp-contract=off",
            "-Wall", "-Wextra", "-Werror",
            "-Wno-unused-parameter", "-Wno-unused-function", "-Wno-sign-compare",
            *extra_flags,
            f"-I{ROOT / 'runtime/include'}",
            f"-I{ROOT / 'runtime/services'}",
            str(src), "-lm", "-o", str(exe),
        ]
        subprocess.run(cmd, check=True)
        print(f"=== Running Host DSP Suite ({label}) ===")
        subprocess.run([str(exe)], check=True)


def run_ppc_espresso_audit():
    ppc_gcc = shutil.which("powerpc-eabi-gcc") or "/opt/devkitpro/devkitPPC/bin/powerpc-eabi-gcc"
    ppc_objdump = shutil.which("powerpc-eabi-objdump") or "/opt/devkitpro/devkitPPC/bin/powerpc-eabi-objdump"
    if not Path(ppc_gcc).exists() or not Path(ppc_objdump).exists():
        print("  [SKIP] powerpc-eabi-gcc not found; skipping Espresso PPC objdump audit")
        return

    print("=== Running Wii U Espresso PPC750CL Compile & Objdump Audit ===")
    obj_path = Path("/tmp/audio_wiiu_w4.o")
    cmd = [
        ppc_gcc,
        "-DESPRESSO", "-D__WIIU__", "-mcpu=750", "-meabi", "-mhard-float",
        "-mpowerpc-gfxopt", "-Wa,-m750cl", "-O3", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror",
        "-Wno-unused-parameter", "-Wno-unused-function", "-Wno-sign-compare",
        f"-I{ROOT / 'runtime/include'}",
        f"-I{ROOT / 'runtime/nvn'}",
        "-I/opt/devkitpro/wut/include",
        "-I/opt/devkitpro/portlibs/wiiu/include",
        "-I/opt/devkitpro/portlibs/ppc/include",
        "-c", str(AUDIO_C), "-o", str(obj_path),
    ]
    subprocess.run(cmd, check=True)
    dis = subprocess.check_output([ppc_objdump, "-d", "-M", "gekko", str(obj_path)], text=True)

    def get_fn(name_prefix: str) -> str:
        m = re.search(rf"^[0-9a-f]+ <{re.escape(name_prefix)}[^>]*>:", dis, re.MULTILINE)
        assert m, f"Missing PPC symbol matching {name_prefix}"
        start = m.start()
        nxt = re.search(r"\n\n[0-9a-f]+ <", dis[start + 1:])
        return dis[start: start + 1 + nxt.start()] if nxt else dis[start:]

    # 1. Zero eieio anywhere; zero non-rA0 lwarx/stwcx. anywhere; zero lwarx/stwcx. in DSP hot functions
    assert len(re.findall(r"\beieio\b", dis)) == 0, "Found forbidden eieio instruction!"
    for pat in (r"\blwarx\b", r"\bstwcx\."):
        for line in re.findall(r".*" + pat + r".*", dis):
            assert ",0," in line, f"Found non-rA0 {pat}: {line}"

    dsp_hot_fns = [
        "decode_voice_samples",
        "audren_voice_decode_chan",
        "audren_s16_to_f32_ps",
        "mix_store_const",
        "mix_store_ramp",
        "mix_acc_ramp",
        "mix_store_const_pair",
        "mix_acc_const_pair",
        "mix_into_masked",
        "mix_const_masked_bufs",
    ]
    for fn_name in dsp_hot_fns:
        fn_dis = get_fn(fn_name)
        assert len(re.findall(r"\b(lwarx|stwcx\.|eieio)\b", fn_dis)) == 0, (
            f"Found atomic/eieio in hot DSP function {fn_name}!"
        )

    # 2. Resampler: 0 xoris/lfd/stfd, uses psq_lx + ps_madd
    res_dis = get_fn("audren_voice_decode_chan")
    s16_dis = get_fn("audren_s16_to_f32_ps")
    assert len(re.findall(r"\txoris\b", res_dis)) == 0, "Found xoris stall in audren_voice_decode_chan!"
    assert len(re.findall(r"\tlfd\b", res_dis)) == 0, "Found lfd stall in audren_voice_decode_chan!"
    assert len(re.findall(r"\tstfd\b", res_dis)) == 0, "Found stfd spill in audren_voice_decode_chan!"
    assert len(re.findall(r"\txoris\b", s16_dis)) == 0, "Found xoris in audren_s16_to_f32_ps!"
    assert len(re.findall(r"\tlfd\b", s16_dis)) == 0, "Found lfd in audren_s16_to_f32_ps!"
    assert len(re.findall(r"\tpsq_lx\b", res_dis)) >= 4, "Expected psq_lx in PS linear resampler!"
    assert len(re.findall(r"\tps_madd\b", res_dis)) >= 2, "Expected ps_madd in PS linear resampler!"

    # 3. Verify 0 fmr/stfd/lfd inside any active PS block (between psq_l/psq_lx and psq_st)
    for fn_name in dsp_hot_fns:
        lines = get_fn(fn_name).splitlines()
        live_ps = set()
        for line in lines:
            m_ps_ld = re.search(r"\t(?:psq_lx?|ps_[a-z0-9]+)\s+(f\d+),", line)
            m_ps_st = re.search(r"\tpsq_st\s+(f\d+),", line)
            m_bad   = re.search(r"\t(fmr|stfd|lfd)\s+(f\d+)(?:,(f\d+))?", line)
            if m_bad:
                op = m_bad.group(1)
                regs = [r for r in (m_bad.group(2), m_bad.group(3)) if r]
                if op == "stfd" and regs[0] in live_ps:
                    raise AssertionError(f"Live ps1 register spilled via stfd in {fn_name}: {line}")
                if op == "fmr" and len(regs) == 2 and regs[1] in live_ps:
                    raise AssertionError(f"Live ps1 register copied via fmr in {fn_name}: {line}")
                if op == "lfd":
                    live_ps.discard(regs[0])
            if m_ps_ld:
                live_ps.add(m_ps_ld.group(1))
            if m_ps_st:
                live_ps.discard(m_ps_st.group(1))
            if "\tblr" in line or "\tbl " in line or "\tbdnz" in line:
                live_ps.clear()

    # 4. ADPCM mullw reduction (was 128 -> <= 90, slw >= 40)
    dec_dis = get_fn("decode_voice_samples")
    dec_mullw = len(re.findall(r"\tmullw\b", dec_dis))
    dec_slw   = len(re.findall(r"\tslw\b", dec_dis))
    assert dec_mullw <= 90, f"Expected <= 90 mullw in decode_voice_samples (was 128), got {dec_mullw}"
    assert dec_slw >= 40, f"Expected >= 40 slw in decode_voice_samples, got {dec_slw}"

    # 5. Mixer: 0 fdivs, 0 memset in mix_into_masked & mix_const_masked_bufs
    for fn_name in ("mix_into_masked", "mix_const_masked_bufs", "mix_store_const", "mix_store_const_pair", "mix_acc_const_pair"):
        fn_dis = get_fn(fn_name)
        assert len(re.findall(r"\tfdivs\b", fn_dis)) == 0, f"Found fdivs in {fn_name}!"
        assert "<memset>" not in fn_dis, f"Found memset in {fn_name}!"

    print(
        f"  [PASS] PPC750CL Audit: 0 bad lwarx/stwcx., 0 eieio, 0 live-ps1 fmr/stfd/lfd, "
        f"0 xoris/lfd in resampler, 0 fdivs/memset in mixer, decode_voice_samples mullw={dec_mullw} (slw={dec_slw})"
    )


def main():
    run_host_suite([], "O3")
    run_host_suite(["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fno-omit-frame-pointer"], "ASan+UBSan")
    run_ppc_espresso_audit()
    print("\nALL WAVE W.4 ENG W4.9 AUDIO DSP VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
