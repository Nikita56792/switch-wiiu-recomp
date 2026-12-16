// audren:u and audout:u Horizon Audio Services backed by Wii U sndcore2 (AX DSP 48 kHz, TV + DRC GamePad).
// Runs on Core 2 (WIIU_CORE_IO): decodes PCM16, PCM float32, and 4-bit Nintendo DSP-ADPCM with hardware-compatible
// coefficients, supports splitters/submixes/voice biquads, and omits heavy software I3DL2/reverb to keep Espresso fast!
// 100% Big-Endian safe guest parsing; 32-byte aligned AX buffers + DCFlushRange + 512 MiB bank boundary guard.
#if !defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

#ifdef __WIIU__
#include <coreinit/cache.h>
#include <coreinit/core.h>
#include <coreinit/memorymap.h>
#include <malloc.h>
#include <sndcore2/core.h>
#include <sndcore2/device.h>
#include <sndcore2/voice.h>
extern void AXUserBegin(void);
extern void AXUserEnd(void);
#endif

#include "acnh_perf_hooks.h"
#include "audio_wiiu.h"
#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "rt.h"
#include "wiiu_platform.h"

#ifndef __WIIU__
// Weak host fallback for standalone unit tests (e.g. test_wave_k_eng1.py) that
// #include audio_wiiu.c with minimal stubs and omit wiiu_mutex_trylock / g_guest_arena_size;
// overridden by strong definitions when linked with wiiu_platform.c / main_wiiu.c.
__attribute__((weak)) bool wiiu_mutex_trylock(WiiuMutex *m) {
    if (!m) return false;
    wiiu_mutex_lock(m);
    return true;
}
__attribute__((weak)) size_t g_guest_arena_size = 0u;
#endif

static inline uint64_t audio_guest_hi(void) {
    size_t arena_sz = g_guest_arena_size;
    if (arena_sz > 0u && (uint64_t)GUEST_LO + (uint64_t)arena_sz < (uint64_t)GUEST_HI) {
        return (uint64_t)GUEST_LO + (uint64_t)arena_sz;
    }
    return (uint64_t)GUEST_HI;
}

static inline bool audio_guest_range_ok(uint64_t addr, uint64_t size) {
    uint64_t hi = audio_guest_hi();
    return addr >= (uint64_t)GUEST_LO && addr <= hi && size <= (hi - addr);
}

#ifdef __WIIU__
// Strict rA == 0 lwarx/stwcx. pointer exchange & CAS on PPC32 (0 BAD_LWARX on Cemu 2.6 / Espresso).
static inline void *audio_xchg_ptr_wiiu(void *slot_addr, void *desired) {
    _Static_assert(sizeof(void *) == 4u, "PPC32 pointers must be 32-bit");
    void *old;
    __asm__ __volatile__(
        "   sync\n\t"
        "1: lwarx  %0, 0, %1\n\t"
        "   stwcx. %2, 0, %1\n\t"
        "   bne-   1b\n\t"
        "   isync"
        : "=&r"(old)
        : "b"(slot_addr), "r"(desired)
        : "cc", "memory"
    );
    return old;
}

static inline bool audio_cas_ptr_wiiu(void *slot_addr, void *expected, void *desired) {
    _Static_assert(sizeof(void *) == 4u, "PPC32 pointers must be 32-bit");
    void *prev;
    __asm__ __volatile__(
        "   sync\n\t"
        "1: lwarx  %0, 0, %1\n\t"
        "   cmpw   %0, %2\n\t"
        "   bne-   2f\n\t"
        "   stwcx. %3, 0, %1\n\t"
        "   bne-   1b\n\t"
        "   isync\n\t"
        "2:"
        : "=&r"(prev)
        : "b"(slot_addr), "r"(expected), "r"(desired)
        : "cc", "memory"
    );
    return prev == expected;
}
#define AUDIO_XCHG_PTR(slot_ptr, val) \
    ((__typeof__(*(slot_ptr)))audio_xchg_ptr_wiiu((void *)(slot_ptr), (void *)(val)))
#define AUDIO_CAS_PTR(slot_ptr, exp, des) \
    audio_cas_ptr_wiiu((void *)(slot_ptr), (void *)(exp), (void *)(des))
#else
#define AUDIO_XCHG_PTR(slot_ptr, val) \
    __atomic_exchange_n((slot_ptr), (val), __ATOMIC_ACQ_REL)
#define AUDIO_CAS_PTR(slot_ptr, exp, des) \
    __extension__({ \
        __typeof__(*(slot_ptr)) _e = (exp); \
        __atomic_compare_exchange_n((slot_ptr), &_e, (des), false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE); \
    })
#endif

#define WB_COUNT         4
#define MIXBUF_MAX       24
#define SPLIT_DESTS_MAX  32
#define MAX_EFFECTS      64u
#define HIST_LEN         4
#define AX_RING_SAMPLES          8192u // ~170.7 ms at 48 kHz (power of 2)
#define AX_RING_MASK             (AX_RING_SAMPLES - 1u)
#define AX_UNDERRUN_RAMP_SAMPLES 64u   // ~1.33 ms linear fade-out/in ramp on underrun resync
#define AX_FULL_VOL              0x8000u

// ============================================================================
// 1. Wii U sndcore2 (AX) Stereo Streamer (48 kHz, TV + DRC GamePad output)
// ============================================================================
typedef struct {
    int16_t *ring_l; // 32-byte aligned planar Left ring (native BE int16_t on Wii U)
    int16_t *ring_r; // 32-byte aligned planar Right ring
    uint32_t write_pos;
    uint32_t fade_in_rem;
    bool     started;
#ifdef __WIIU__
    AXVoice *voice_l;
    AXVoice *voice_r;
#endif
} AxStereoStream;

static bool      g_ax_inited;
static WiiuMutex *g_ax_lock;
static WiiuMutex *g_active_audio_lock;

// Forward declaration so render_audren_frame() can route movie PCM to the primary 48 kHz renderer
typedef struct AudioRenderer AudioRenderer;
static AudioRenderer *g_active_renderers[4];

// Exported Core-2 audio-render active indicator (1 during render_audren_frame mix pass, else 0)
// and PPC timebase low-32 stamp recorded at the end of every 5 ms ACNHAudrenC2 render tick.
// Read lock-free by Core 1 dispatchers (e.g. FieldRenderCache) to avoid contending with prio-8 audren.
volatile uint32_t g_audren_active = 0u;
volatile uint32_t g_audren_last_end_tb32 = 0u;

// Cemu-2.6-safe & Espresso-safe Dekker SEQ_CST 32-bit exchange:
//   - On Cemu 2.6, standalone `sync`/`lwsync` are JIT'd to NOPs; rA==0 lwarx/stwcx.
//     lowers to host LOCK CMPXCHG / CASAL so g_audren_active=0 is globally visible
//     before t12_amc_notify_audren_idle() / t22_notify_audren_idle().
//   - On real Espresso PPC32, lwsync releases prior work and sync orders the store
//     before subsequent waiter-flag reads inside the idle notifier.
static __attribute__((noinline)) uint32_t audio_xchg32_seqcst(volatile uint32_t *ptr, uint32_t val) {
#ifdef __WIIU__
    uint32_t old;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   stwcx. %3, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   sync"
        : "=&r"(old), "+m"(*ptr)
        : "b"(ptr), "r"(val)
        : "cr0", "memory"
    );
    return old;
#else
    uint32_t old = __atomic_exchange_n(ptr, val, __ATOMIC_SEQ_CST);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    return old;
#endif
}

// ============================================================================
// 1b. Streaming 48 kHz Stereo s16be Movie PCM Mixer (32 KiB static ring, 0 MEM2 heap)
// ============================================================================
#define MOVIE_PCM_BUF_CAP 32768u

typedef struct {
    FILE    *fp;
    uint64_t base_off;
    uint64_t stream_size;
    uint64_t stream_pos;
    uint64_t played_samples;
    uint64_t start_ns;
    uint64_t last_mix_ns;
    size_t   buf_len;
    size_t   buf_pos;
    bool     active;
    bool     file_eof;
    uint8_t  buf[MOVIE_PCM_BUF_CAP];
} MoviePcmStream;

static MoviePcmStream     g_movie_pcm;
static WiiuMutex         *g_movie_pcm_lock;
static volatile uint32_t  g_movie_pcm_active_flag;

static inline int16_t movie_pcm_ld_be16(const uint8_t *p) {
    return (int16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static void movie_pcm_ensure_lock(void) {
    if (!g_movie_pcm_lock) g_movie_pcm_lock = wiiu_mutex_create();
}

static void movie_pcm_refill_locked(void) {
    if (!g_movie_pcm.fp || g_movie_pcm.file_eof) return;
    size_t rem = g_movie_pcm.buf_len - g_movie_pcm.buf_pos;
    if (rem > 0u && g_movie_pcm.buf_pos > 0u) {
        memmove(g_movie_pcm.buf, g_movie_pcm.buf + g_movie_pcm.buf_pos, rem);
    }
    g_movie_pcm.buf_len = rem;
    g_movie_pcm.buf_pos = 0u;

    size_t space = MOVIE_PCM_BUF_CAP - g_movie_pcm.buf_len;
    if (space < 4u) return;
    if (g_movie_pcm.stream_pos >= g_movie_pcm.stream_size) {
        g_movie_pcm.file_eof = true;
        return;
    }
    uint64_t left = g_movie_pcm.stream_size - g_movie_pcm.stream_pos;
    size_t want = (left < (uint64_t)space) ? (size_t)left : space;
    want &= ~(size_t)3u;
    if (want == 0u) {
        g_movie_pcm.file_eof = true;
        return;
    }
    size_t got = fread(g_movie_pcm.buf + g_movie_pcm.buf_len, 1u, want, g_movie_pcm.fp);
    g_movie_pcm.buf_len += got;
    g_movie_pcm.stream_pos += (uint64_t)got;
    if (got < want || g_movie_pcm.stream_pos >= g_movie_pcm.stream_size) {
        g_movie_pcm.file_eof = true;
    }
}

bool audio_movie_pcm_start(const char *path, uint64_t base_off, uint64_t byte_size) {
    if (!path || !path[0] || byte_size < 4ull) return false;
    uint64_t aligned_sz = byte_size & ~3ull;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    setvbuf(fp, NULL, _IONBF, 0);
    if (fseeko(fp, (off_t)base_off, SEEK_SET) != 0) {
        fclose(fp);
        return false;
    }

    movie_pcm_ensure_lock();
    wiiu_mutex_lock(g_movie_pcm_lock);
    if (g_movie_pcm.fp) {
        fclose(g_movie_pcm.fp);
        g_movie_pcm.fp = NULL;
    }
    g_movie_pcm.fp             = fp;
    g_movie_pcm.base_off       = base_off;
    g_movie_pcm.stream_size    = aligned_sz;
    g_movie_pcm.stream_pos     = 0ull;
    g_movie_pcm.played_samples = 0ull;
    g_movie_pcm.start_ns       = wiiu_time_ns();
    g_movie_pcm.last_mix_ns    = 0ull;
    g_movie_pcm.buf_len        = 0u;
    g_movie_pcm.buf_pos        = 0u;
    g_movie_pcm.file_eof       = false;
    g_movie_pcm.active         = true;
    // Prefill 32 KiB (~170 ms) outside the audio thread so the first frames have zero I/O stall
    movie_pcm_refill_locked();
    __atomic_store_n(&g_movie_pcm_active_flag, 1u, __ATOMIC_RELEASE);
    wiiu_mutex_unlock(g_movie_pcm_lock);

    LOG("[audio] movie PCM streaming started (%llu bytes, %.2fs @ 48kHz stereo s16be, 32 KiB ring)\n",
        (unsigned long long)aligned_sz, (double)(aligned_sz >> 2) / 48000.0);
    return true;
}

static void audio_movie_pcm_stop_locked(bool *out_was_active, uint64_t *out_played) {
    bool was_active = g_movie_pcm.active;
    uint64_t played = g_movie_pcm.played_samples;
    __atomic_store_n(&g_movie_pcm_active_flag, 0u, __ATOMIC_RELEASE);
    g_movie_pcm.active      = false;
    g_movie_pcm.file_eof    = true;
    g_movie_pcm.buf_len     = 0u;
    g_movie_pcm.buf_pos     = 0u;
    g_movie_pcm.stream_size = 0ull;
    g_movie_pcm.stream_pos  = 0ull;
    if (g_movie_pcm.fp) {
        fclose(g_movie_pcm.fp);
        g_movie_pcm.fp = NULL;
    }
    if (out_was_active) *out_was_active = was_active;
    if (out_played) *out_played = played;
}

void audio_movie_pcm_stop(void) {
    if (!g_movie_pcm_lock) {
        __atomic_store_n(&g_movie_pcm_active_flag, 0u, __ATOMIC_RELEASE);
        return;
    }
    bool was_active = false;
    uint64_t played = 0ull;
    wiiu_mutex_lock(g_movie_pcm_lock);
    audio_movie_pcm_stop_locked(&was_active, &played);
    wiiu_mutex_unlock(g_movie_pcm_lock);
    if (was_active) {
        LOG("[audio] movie PCM streaming stopped (played=%llu samples / %.2fs)\n",
            (unsigned long long)played, (double)played / 48000.0);
    }
}

bool audio_movie_pcm_is_active(void) {
    return __atomic_load_n(&g_movie_pcm_active_flag, __ATOMIC_ACQUIRE) != 0u;
}

bool audio_movie_pcm_get_clock_us(uint64_t *out_us) {
    if (__builtin_expect(__atomic_load_n(&g_movie_pcm_active_flag, __ATOMIC_ACQUIRE) == 0u, 1)) {
        return false;
    }
    if (!g_movie_pcm_lock) return false;
    wiiu_mutex_lock(g_movie_pcm_lock);
    if (!g_movie_pcm.active) {
        wiiu_mutex_unlock(g_movie_pcm_lock);
        return false;
    }
    uint64_t now_ns = wiiu_time_ns();
    uint64_t played = g_movie_pcm.played_samples;
    uint64_t last_ns = g_movie_pcm.last_mix_ns;
    uint64_t start_ns = g_movie_pcm.start_ns;
    wiiu_mutex_unlock(g_movie_pcm_lock);

    // If audio renderer is paused/stopped for >100 ms, report unavailable so video falls back to wiiu_time_ns()
    if (played == 0ull) {
        if (now_ns > start_ns && (now_ns - start_ns) > 100000000ull) return false;
    } else {
        if (now_ns > last_ns && (now_ns - last_ns) > 100000000ull) return false;
    }
    if (out_us) *out_us = (played * 1000000ull) / 48000ull;
    return true;
}

static void audio_movie_pcm_mix_stereo(int16_t *out_l, int16_t *out_r, uint32_t N) {
    if (!g_movie_pcm_lock || N == 0u) return;
    wiiu_mutex_lock(g_movie_pcm_lock);
    if (!g_movie_pcm.active) {
        wiiu_mutex_unlock(g_movie_pcm_lock);
        return;
    }
    uint32_t done = 0u;
    while (done < N) {
        size_t avail_bytes = g_movie_pcm.buf_len - g_movie_pcm.buf_pos;
        uint32_t avail_frames = (uint32_t)(avail_bytes >> 2);
        if (avail_frames == 0u) {
            if (g_movie_pcm.file_eof) break;
            movie_pcm_refill_locked();
            avail_bytes = g_movie_pcm.buf_len - g_movie_pcm.buf_pos;
            avail_frames = (uint32_t)(avail_bytes >> 2);
            if (avail_frames == 0u) break;
        }
        uint32_t rem = N - done;
        uint32_t take = (rem < avail_frames) ? rem : avail_frames;
        const uint8_t *p = g_movie_pcm.buf + g_movie_pcm.buf_pos;
        for (uint32_t i = 0u; i < take; i++, p += 4) {
            int32_t l = (int32_t)out_l[done + i] + (int32_t)movie_pcm_ld_be16(p);
            int32_t r = (int32_t)out_r[done + i] + (int32_t)movie_pcm_ld_be16(p + 2);
            if (l > 32767) l = 32767;
            else if (l < -32768) l = -32768;
            if (r > 32767) r = 32767;
            else if (r < -32768) r = -32768;
            out_l[done + i] = (int16_t)l;
            out_r[done + i] = (int16_t)r;
        }
        g_movie_pcm.buf_pos += (size_t)take * 4u;
        done += take;
    }
    if (done > 0u) {
        g_movie_pcm.played_samples += (uint64_t)done;
        g_movie_pcm.last_mix_ns = wiiu_time_ns();
    }
    if (g_movie_pcm.file_eof && (g_movie_pcm.buf_len - g_movie_pcm.buf_pos) < 4u) {
        __atomic_store_n(&g_movie_pcm_active_flag, 0u, __ATOMIC_RELEASE);
        g_movie_pcm.active = false;
        if (g_movie_pcm.fp) {
            fclose(g_movie_pcm.fp);
            g_movie_pcm.fp = NULL;
        }
    }
    wiiu_mutex_unlock(g_movie_pcm_lock);
}

static void *ax_alloc_safe_buffer(uint32_t bytes) {
    uint32_t alloc_sz = (bytes + 63u) & ~31u;
#ifdef __WIIU__
    void *held[8] = {0};
    int nheld = 0;
    void *res = NULL;
    for (int attempt = 0; attempt < 8; attempt++) {
        void *p = memalign(32, alloc_sz);
        if (!p) break;
        uint32_t phys = OSEffectiveToPhysical((uint32_t)(uintptr_t)p);
        uint32_t s = phys ? phys : (uint32_t)(uintptr_t)p;
        uint32_t e = s + alloc_sz - 1u;
        if ((s >> 29) == (e >> 29)) {
            res = p;
            break;
        }
        held[nheld++] = p;
    }
    for (int i = 0; i < nheld; i++) free(held[i]);
    if (res) {
        memset(res, 0, alloc_sz);
        DCFlushRange(res, alloc_sz);
    }
    return res;
#else
    void *p = calloc(1, alloc_sz);
    return p;
#endif
}

static void ax_ensure_init(void) {
    if (!g_ax_lock) g_ax_lock = wiiu_mutex_create();
    wiiu_mutex_lock(g_ax_lock);
    if (!g_ax_inited) {
        g_ax_inited = true;
#ifdef __WIIU__
        if (!AXIsInit()) {
            AXInitParams params;
            memset(&params, 0, sizeof params);
            params.renderer = AX_INIT_RENDERER_48KHZ;
            params.pipeline = AX_INIT_PIPELINE_SINGLE;
            AXInitWithParams(&params);
        }
        LOG("[audio] sndcore2 AX 48 kHz initialized on Core %d (TV + DRC GamePad stereo)\n",
            (int)OSGetCoreId());
#else
        LOG("[audio] sndcore2 AX 48 kHz initialized (TV + DRC GamePad stereo)\n");
#endif
    }
    wiiu_mutex_unlock(g_ax_lock);
}

static void ax_stream_close(AxStereoStream *st) {
    if (!st) return;
#ifdef __WIIU__
    if (st->voice_l) { AXSetVoiceState(st->voice_l, AX_VOICE_STATE_STOPPED); AXFreeVoice(st->voice_l); st->voice_l = NULL; }
    if (st->voice_r) { AXSetVoiceState(st->voice_r, AX_VOICE_STATE_STOPPED); AXFreeVoice(st->voice_r); st->voice_r = NULL; }
#endif
    free(st->ring_l); st->ring_l = NULL;
    free(st->ring_r); st->ring_r = NULL;
    st->started = false;
}

static bool ax_stream_open(AxStereoStream *st, uint32_t sample_rate) {
    ax_ensure_init();
    memset(st, 0, sizeof *st);
    st->ring_l = (int16_t *)ax_alloc_safe_buffer(AX_RING_SAMPLES * sizeof(int16_t));
    st->ring_r = (int16_t *)ax_alloc_safe_buffer(AX_RING_SAMPLES * sizeof(int16_t));
    if (!st->ring_l || !st->ring_r) {
        ax_stream_close(st);
        return false;
    }
    st->write_pos = 1440u; // ~30 ms lead ahead of playback cursor

#ifdef __WIIU__
    st->voice_l = AXAcquireVoice(16u, NULL, NULL);
    st->voice_r = AXAcquireVoice(16u, NULL, NULL);
    if (!st->voice_l || !st->voice_r) {
        ax_stream_close(st);
        return false;
    }

    float ratio = (sample_rate > 0 ? (float)sample_rate : 48000.0f) / 48000.0f;
    AXVoice *vs[2] = {st->voice_l, st->voice_r};
    int16_t *bs[2] = {st->ring_l, st->ring_r};

    // Configure both voices STOPPED first, then start L+R back-to-back for lock-step stereo phase
    for (int ch = 0; ch < 2; ch++) {
        AXVoice *v = vs[ch];
        AXVoiceBegin(v);
        AXSetVoiceType(v, AX_VOICE_TYPE_UNKNOWN);

        AXVoiceVeData ve = {AX_FULL_VOL, 0};
        AXSetVoiceVe(v, &ve);

        AXVoiceDeviceMixData mix[6];
        memset(mix, 0, sizeof mix);
        mix[ch].bus[0].volume = AX_FULL_VOL;
        AXSetVoiceDeviceMix(v, AX_DEVICE_TYPE_TV,  0, mix);
        AXSetVoiceDeviceMix(v, AX_DEVICE_TYPE_DRC, 0, mix);

        AXVoiceSrc src;
        memset(&src, 0, sizeof src);
        src.ratio = (uint32_t)(ratio * 65536.0f + 0.5f);
        AXSetVoiceSrc(v, &src);
        if (sample_rate != 48000u) {
            AXSetVoiceSrcType(v, AX_VOICE_SRC_TYPE_LINEAR);
            AXSetVoiceSrcRatio(v, ratio);
        } else {
            AXSetVoiceSrcType(v, AX_VOICE_SRC_TYPE_NONE);
            AXSetVoiceSrcRatio(v, 1.0f);
        }

        AXVoiceOffsets off;
        memset(&off, 0, sizeof off);
        off.dataType       = AX_VOICE_FORMAT_LPCM16;
        off.loopingEnabled = AX_VOICE_LOOP_ENABLED;
        off.loopOffset     = 0;
        off.endOffset      = AX_RING_SAMPLES - 1u;
        off.currentOffset  = 0;
        off.data           = bs[ch];
        AXSetVoiceOffsets(v, &off);

        AXSetVoiceState(v, AX_VOICE_STATE_STOPPED);
        AXVoiceEnd(v);
    }
    AXUserBegin();
    AXVoiceBegin(st->voice_l);
    AXSetVoiceState(st->voice_l, AX_VOICE_STATE_PLAYING);
    AXVoiceEnd(st->voice_l);
    AXVoiceBegin(st->voice_r);
    AXSetVoiceState(st->voice_r, AX_VOICE_STATE_PLAYING);
    AXVoiceEnd(st->voice_r);
    AXUserEnd();
#else
    (void)sample_rate;
#endif
    st->started = true;
    return true;
}

static void ax_ring_zero_range(AxStereoStream *st, uint32_t start, uint32_t count) {
    if (!st->ring_l || !st->ring_r || count == 0) return;
    uint32_t pos = start & AX_RING_MASK;
    uint32_t first = AX_RING_SAMPLES - pos;
    if (first > count) first = count;
    memset(st->ring_l + pos, 0, first * sizeof(int16_t));
    memset(st->ring_r + pos, 0, first * sizeof(int16_t));
#ifdef __WIIU__
    DCFlushRange(st->ring_l + pos, first * sizeof(int16_t));
    DCFlushRange(st->ring_r + pos, first * sizeof(int16_t));
#endif
    if (count > first) {
        uint32_t rem = count - first;
        memset(st->ring_l, 0, rem * sizeof(int16_t));
        memset(st->ring_r, 0, rem * sizeof(int16_t));
#ifdef __WIIU__
        DCFlushRange(st->ring_l, rem * sizeof(int16_t));
        DCFlushRange(st->ring_r, rem * sizeof(int16_t));
#endif
    }
}

static void ax_ring_fadeout_and_zero(AxStereoStream *st, uint32_t start, uint32_t fade_n, uint32_t total_n) {
    if (!st->ring_l || !st->ring_r || total_n == 0u) return;
    if (fade_n > total_n) fade_n = total_n;
    uint32_t fstart = start & AX_RING_MASK;
    if (fade_n == AX_UNDERRUN_RAMP_SAMPLES) {
        for (uint32_t i = 0u; i < fade_n; i++) {
            uint32_t idx = (fstart + i) & AX_RING_MASK;
            int32_t scale = (int32_t)(AX_UNDERRUN_RAMP_SAMPLES - i);
            st->ring_l[idx] = (int16_t)(((int32_t)st->ring_l[idx] * scale) >> 6);
            st->ring_r[idx] = (int16_t)(((int32_t)st->ring_r[idx] * scale) >> 6);
        }
#ifdef __WIIU__
        uint32_t first = AX_RING_SAMPLES - fstart;
        if (first > fade_n) first = fade_n;
        DCFlushRange(st->ring_l + fstart, first * sizeof(int16_t));
        DCFlushRange(st->ring_r + fstart, first * sizeof(int16_t));
        if (fade_n > first) {
            uint32_t rem = fade_n - first;
            DCFlushRange(st->ring_l, rem * sizeof(int16_t));
            DCFlushRange(st->ring_r, rem * sizeof(int16_t));
        }
#endif
        if (total_n > fade_n) {
            ax_ring_zero_range(st, start + fade_n, total_n - fade_n);
        }
    } else {
        ax_ring_zero_range(st, start, total_n);
    }
}

static void ax_stream_push_planar(AxStereoStream *st, const int16_t *l, const int16_t *r, uint32_t n) {
    if (!st->started || !st->ring_l || !st->ring_r || n == 0) return;
    uint32_t pos = st->write_pos;
    if (__builtin_expect(st->fade_in_rem > 0u, 0)) {
        uint32_t fade_take = (n < st->fade_in_rem) ? n : st->fade_in_rem;
        uint32_t fstart = pos;
        uint32_t step = AX_UNDERRUN_RAMP_SAMPLES - st->fade_in_rem;
        for (uint32_t i = 0u; i < fade_take; i++, step++) {
            uint32_t idx = (fstart + i) & AX_RING_MASK;
            st->ring_l[idx] = (int16_t)(((int32_t)l[i] * (int32_t)step) >> 6);
            st->ring_r[idx] = (int16_t)(((int32_t)r[i] * (int32_t)step) >> 6);
        }
#ifdef __WIIU__
        uint32_t ffirst = AX_RING_SAMPLES - fstart;
        if (ffirst > fade_take) ffirst = fade_take;
        DCFlushRange(st->ring_l + fstart, ffirst * sizeof(int16_t));
        DCFlushRange(st->ring_r + fstart, ffirst * sizeof(int16_t));
        if (fade_take > ffirst) {
            uint32_t frem = fade_take - ffirst;
            DCFlushRange(st->ring_l, frem * sizeof(int16_t));
            DCFlushRange(st->ring_r, frem * sizeof(int16_t));
        }
#endif
        st->fade_in_rem -= fade_take;
        pos = (pos + fade_take) & AX_RING_MASK;
        l += fade_take;
        r += fade_take;
        n -= fade_take;
        if (n == 0u) {
            st->write_pos = pos;
            return;
        }
    }
    uint32_t first = AX_RING_SAMPLES - pos;
    if (first > n) first = n;
    memcpy(st->ring_l + pos, l, first * sizeof(int16_t));
    memcpy(st->ring_r + pos, r, first * sizeof(int16_t));
#ifdef __WIIU__
    DCFlushRange(st->ring_l + pos, first * sizeof(int16_t));
    DCFlushRange(st->ring_r + pos, first * sizeof(int16_t));
#endif
    if (n > first) {
        uint32_t rem = n - first;
        memcpy(st->ring_l, l + first, rem * sizeof(int16_t));
        memcpy(st->ring_r, r + first, rem * sizeof(int16_t));
#ifdef __WIIU__
        DCFlushRange(st->ring_l, rem * sizeof(int16_t));
        DCFlushRange(st->ring_r, rem * sizeof(int16_t));
#endif
    }
    st->write_pos = (pos + n) & AX_RING_MASK;
}

static uint32_t ax_stream_queued_samples_cur(AxStereoStream *st, uint32_t *out_cur) {
#ifdef __WIIU__
    if (st->started && st->voice_l) {
        AXVoiceOffsets off;
        AXGetVoiceOffsets(st->voice_l, &off);
        uint32_t cur = off.currentOffset & AX_RING_MASK;
        if (out_cur) *out_cur = cur;
        uint32_t q = (st->write_pos - cur) & AX_RING_MASK;
        // Detect underrun wrap-around (DSP cursor overtook write_pos): apply 64-sample linear
        // fade-out + zero [cur..cur+240] and arm a 64-sample fade-in ramp instead of hard-zero pop.
        if (q > (AX_RING_SAMPLES * 3u) / 4u) {
            ax_ring_fadeout_and_zero(st, cur, AX_UNDERRUN_RAMP_SAMPLES, 240u);
            st->write_pos = (cur + 240u) & AX_RING_MASK;
            st->fade_in_rem = AX_UNDERRUN_RAMP_SAMPLES;
            return 0;
        }
        return q;
    }
#endif
    if (out_cur) *out_cur = 0u;
    (void)st;
    return 0;
}

static uint32_t ax_stream_queued_samples(AxStereoStream *st) {
    return ax_stream_queued_samples_cur(st, NULL);
}

// ============================================================================
// 2. audren:u Audio Renderer (PCM16 + 4-bit Nintendo DSP-ADPCM + Splitters)
// ============================================================================
typedef struct {
    uint64_t addr, size, ctx;
    uint32_t start, end, loop_start, loop_end;
    int32_t  loop_count;
    uint8_t  loop, eos, sent;
} WaveBuf;

typedef struct {
    uint8_t  valid[WB_COUNT];
    uint32_t wb_index, consumed;
    uint64_t played;
    int32_t  offset, loop_count;
    float    fraction;
    int16_t  hist[HIST_LEN];
    int16_t  pred_scale, h0, h1;
    uint64_t ima_addr;
    uint32_t ima_pos;
    int32_t  ima_pred;
    int16_t  ima_step;
    uint8_t  ima_valid;
    uint64_t ima_loop_addr;
    uint32_t ima_loop_pos;
    int32_t  ima_loop_pred;
    int16_t  ima_loop_step;
    uint8_t  ima_loop_valid;
    uint8_t  tail_samples;
    uint8_t  tail_bq_frames;
    float    bq[2][2];
} ChanState;

typedef struct {
    float    mix[MIXBUF_MAX];
    float    prev[MIXBUF_MAX];
    uint32_t mix_mask;
    uint32_t prev_mask;
    uint8_t  used;
    uint8_t  raw_valid;
    uint8_t  masks_valid;
} ChanRes;

typedef struct {
    uint8_t  in_use, is_new, play_state;
    uint8_t  fmt, chans, drop;
    uint32_t rate, wb_count, flush;
    float    pitch, volume, prev_volume;
    int32_t  mix_id;
    uint32_t splitter_id;
    uint32_t chan_ids[6];
    uint64_t ds_addr;
    uint64_t cached_ds_addr;
    int16_t  adpcm_coefs[16];
    uint8_t  has_adpcm_coefs;
    uint16_t behaviour;
    uint8_t  bq_on[2], bq_reset[2];
    float    bq[2][5];
    WaveBuf  wb[WB_COUNT];
} Voice;

typedef struct {
    uint8_t  used;
    uint8_t  raw_valid;
    uint8_t  raw_bufs;
    uint8_t  masks_valid;
    float    volume;
    uint32_t bufs;
    int32_t  dest;
    uint32_t dest_splitter;
    float    vol[MIXBUF_MAX * MIXBUF_MAX];
    uint32_t row_mask[MIXBUF_MAX];
    float   *buf;
    uint32_t active_mask;
    int32_t  depth;
    uint8_t  fx_count;
    uint8_t  fx_idxs[MAX_EFFECTS];
} Mix;

typedef struct {
    int32_t  mix;
    float    vol[MIXBUF_MAX];
    float    prev[MIXBUF_MAX];
    uint32_t vol_mask;
    uint32_t prev_mask;
    uint8_t  used;
    uint8_t  raw_valid;
    uint8_t  masks_valid;
} SplitDest;

typedef struct {
    uint32_t ndest;
    int32_t  dest[SPLIT_DESTS_MAX];
} Splitter;

typedef struct {
    uint8_t  type;
    uint8_t  enabled;
    uint8_t  raw_valid;
    int32_t  mix_id;
    uint32_t order;
    uint32_t ch;
    uint8_t  in[MIXBUF_MAX];
    uint8_t  out[MIXBUF_MAX];
    uint64_t send_info;
    uint64_t return_info;
    float    bm_vol[MIXBUF_MAX];
    float    bq_b[3];
    float    bq_a[2];
    float    bq_s[6][2];
} Effect;

struct AudioRenderer {
    uint32_t       sample_rate, sample_count, mix_buffers, submixes;
    float          inv_N;
    uint32_t       inv_N_for;
    uint32_t       voices, sinks, effects, perf_frames;
    uint32_t       splitters, split_dests, revision;
    Splitter      *split;
    SplitDest     *sdest;
    Effect         fx[MAX_EFFECTS];
    uint32_t       nfx;
    float         *fx_tmp;
    uint64_t       elapsed_frames;
    uint32_t       event_handle;
    uint32_t       state; // 0 started, 1 stopped
    WiiuMutex     *lock;
    volatile uint32_t update_waiting;
    uint8_t        topo_dirty;
    uint8_t        prev_sync_tracked;
    uint8_t        aux_fx_count;
    uint8_t        aux_fx_idxs[MAX_EFFECTS];
    // Compact dirty bitmasks for SplitDest (up to 2048 -> 64 words; 384 dests touches only 12 words = 48 B)
    // and ChanRes (up to 256 -> 8 words = 32 B) prev-volume sync.
    uint32_t       sdest_dirty_words[2];
    uint32_t       sdest_dirty[64];
    uint32_t       chres_dirty[8];
    // Raw guest-LE dirty caches (allocated once per renderer; ~72-90 KiB MEM2)
    uint8_t       *raw_mix;    // nmix * 0x900 B (vol matrix)
    uint8_t       *raw_chres;  // voices * 0x60 B (mix[24])
    uint8_t       *raw_sdest;  // split_dests * 0x60 B (vol[24])
    uint8_t       *raw_fx;     // raw_fx_cap * 0xC0 B
    uint32_t       raw_fx_cap;
    Voice         *voice;
    ChanRes       *chres;
    ChanState     *chst;
    Mix           *mix;
    uint32_t       nmix;
    int32_t        max_mix_depth;
    uint8_t        sink_used, sink_inputs, sink_input[6];
    AxStereoStream    ax;
    WiiuThread       *thread;
    int               active_slot;
    volatile bool     quit;
    volatile uint32_t exited;
    // Scratch buffers moved off Core 2 worker thread stack (0 stack overhead!)
    int16_t        out_l[1024];
    int16_t        out_r[1024];
    int16_t        dec_tmp[HIST_LEN + 2048];
    float          dec_smp[1024] __attribute__((aligned(16)));
    float          dec_f32[HIST_LEN + 2048] __attribute__((aligned(16)));
    float          dec_frac[1026] __attribute__((aligned(16)));
    // 10s (2,000-frame) stale-voice watchdog snapshot (off Core 2 worker stack!)
    uint64_t       wd_prev_played[256];
    uint8_t        wd_prev_active[256];
    uint8_t        wd_armed;
};

// Atomic inc/dec for r->update_waiting with strict rA == 0 on lwarx/stwcx. (Cemu 2.6 JIT invariant)
static inline void audren_waiting_inc(volatile uint32_t *p) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "1: lwarx  %0, 0, %2\n\t"
        "   addi   %0, %0, 1\n\t"
        "   stwcx. %0, 0, %2\n\t"
        "   bne-   1b\n\t"
        "   isync"
        : "=&b"(tmp), "+m"(*p)
        : "b"(p)
        : "cc", "memory"
    );
#else
    __atomic_add_fetch(p, 1u, __ATOMIC_SEQ_CST);
#endif
}

static inline void audren_waiting_dec(volatile uint32_t *p) {
#ifdef __WIIU__
    uint32_t tmp;
    __asm__ __volatile__(
        "lwsync\n\t"
        "1: lwarx  %0, 0, %2\n\t"
        "   addi   %0, %0, -1\n\t"
        "   stwcx. %0, 0, %2\n\t"
        "   bne-   1b"
        : "=&b"(tmp), "+m"(*p)
        : "b"(p)
        : "cc", "memory"
    );
#else
    __atomic_sub_fetch(p, 1u, __ATOMIC_SEQ_CST);
#endif
}

static float *audio_alloc_f32_aligned(size_t count) {
    size_t bytes = count * sizeof(float);
    if (bytes == 0u) bytes = 16u;
#ifdef __WIIU__
    float *p = (float *)memalign(16, (bytes + 15u) & ~(size_t)15u);
    if (p) memset(p, 0, bytes);
    return p;
#else
    return (float *)calloc(count ? count : 1u, sizeof(float));
#endif
}

static float clampf_val(float v, float lo, float hi) {
    return v < lo ? lo : v > hi ? hi : v;
}

// 4-bit Nintendo DSP-ADPCM block decoder: 32-bit offset math + shift-based scale + 14-sample unrolling.
// Mathematically identical to ((NIB) * (2048 << exp) + c0 * h0 + c1 * h1 + 1024) >> 11 because
// (NIB) * (2048 << exp) == ((NIB) << exp) * 2048 is an exact multiple of 2^11; replacing mullw
// with a 1-cycle slw eliminates 1/3 of all non-pipelined PPC750CL multiplies per sample.
#define ADPCM_DECODE_NIBBLE(NIB) do { \
    int32_t _v = (int32_t)((uint32_t)(int32_t)(NIB) << exp) + ((c0 * h0 + c1 * h1 + 1024) >> 11); \
    if (_v > 32767) _v = 32767; \
    else if (_v < -32768) _v = -32768; \
    h1 = h0; \
    h0 = (int)_v; \
    *dst++ = (int16_t)_v; \
} while (0)

static int decode_adpcm_samples(const uint8_t *data, uint64_t size, uint32_t start_sample,
                                int want, const int16_t coefs[16], ChanState *cs, int16_t *out) {
    if (want <= 0) return want;
    uint32_t sz32  = (size > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)size;
    uint32_t frame = start_sample / 14u;
    uint32_t fpos  = start_sample - frame * 14u; // 0..13
    if (frame > 0x1FFFFFFFu || frame * 8u >= sz32) {
        memset(out, 0, (size_t)want * sizeof(int16_t));
        return want;
    }
    uint32_t byte_off = frame * 8u;
    int h0 = (int)cs->h0;
    int h1 = (int)cs->h1;
    int rem = want;
    int16_t *dst = out;

    // 1. Partial leading frame (fpos != 0)
    if (fpos != 0u) {
        uint8_t ps = data[byte_off];
        uint32_t exp = ps & 15u;
        int ci = (ps >> 4) & 7;
        int c0 = (int)coefs[ci * 2];
        int c1 = (int)coefs[ci * 2 + 1];
        int head = (int)(14u - fpos);
        if (head > rem) head = rem;
        for (int i = 0; i < head; i++, fpos++) {
            uint32_t bo = byte_off + 1u + (fpos >> 1);
            if (bo >= sz32) {
                *dst++ = 0;
            } else {
                uint8_t b = data[bo];
                int nib = (fpos & 1u) ? ((int8_t)(b << 4) >> 4) : ((int8_t)b >> 4);
                ADPCM_DECODE_NIBBLE(nib);
            }
        }
        rem -= head;
        byte_off += 8u;
    }

    // 2. Full 14-sample frames (zero per-sample bounds checks, 7-byte unrolled loop)
    while (rem >= 14 && byte_off + 8u <= sz32) {
        const uint8_t *fp = data + byte_off;
        uint8_t ps = fp[0];
        uint32_t exp = ps & 15u;
        int ci = (ps >> 4) & 7;
        int c0 = (int)coefs[ci * 2];
        int c1 = (int)coefs[ci * 2 + 1];

        uint8_t b1 = fp[1];
        ADPCM_DECODE_NIBBLE((int8_t)b1 >> 4);
        ADPCM_DECODE_NIBBLE((int8_t)(b1 << 4) >> 4);
        uint8_t b2 = fp[2];
        ADPCM_DECODE_NIBBLE((int8_t)b2 >> 4);
        ADPCM_DECODE_NIBBLE((int8_t)(b2 << 4) >> 4);
        uint8_t b3 = fp[3];
        ADPCM_DECODE_NIBBLE((int8_t)b3 >> 4);
        ADPCM_DECODE_NIBBLE((int8_t)(b3 << 4) >> 4);
        uint8_t b4 = fp[4];
        ADPCM_DECODE_NIBBLE((int8_t)b4 >> 4);
        ADPCM_DECODE_NIBBLE((int8_t)(b4 << 4) >> 4);
        uint8_t b5 = fp[5];
        ADPCM_DECODE_NIBBLE((int8_t)b5 >> 4);
        ADPCM_DECODE_NIBBLE((int8_t)(b5 << 4) >> 4);
        uint8_t b6 = fp[6];
        ADPCM_DECODE_NIBBLE((int8_t)b6 >> 4);
        ADPCM_DECODE_NIBBLE((int8_t)(b6 << 4) >> 4);
        uint8_t b7 = fp[7];
        ADPCM_DECODE_NIBBLE((int8_t)b7 >> 4);
        ADPCM_DECODE_NIBBLE((int8_t)(b7 << 4) >> 4);

        byte_off += 8u;
        rem -= 14;
    }

    // 3. Trailing partial frame or past-EOF zero-fill
    while (rem > 0) {
        if (byte_off >= sz32) {
            memset(dst, 0, (size_t)rem * sizeof(int16_t));
            break;
        }
        uint8_t ps = data[byte_off];
        uint32_t exp = ps & 15u;
        int ci = (ps >> 4) & 7;
        int c0 = (int)coefs[ci * 2];
        int c1 = (int)coefs[ci * 2 + 1];
        int tail = rem < 14 ? rem : 14;
        for (uint32_t fp_i = 0; fp_i < (uint32_t)tail; fp_i++) {
            uint32_t bo = byte_off + 1u + (fp_i >> 1);
            if (bo >= sz32) {
                *dst++ = 0;
            } else {
                uint8_t b = data[bo];
                int nib = (fp_i & 1u) ? ((int8_t)(b << 4) >> 4) : ((int8_t)b >> 4);
                ADPCM_DECODE_NIBBLE(nib);
            }
        }
        rem -= tail;
        byte_off += 8u;
    }

    cs->h0 = (int16_t)h0;
    cs->h1 = (int16_t)h1;
    return want;
}
#undef ADPCM_DECODE_NIBBLE

// 4-bit IMA-ADPCM streaming decoder (sentinel: v->fmt==6, coefs[0]==0x7F01, coefs[1]==-0x7F01).
// Payload layout at wb->addr:
//   [0..1] int16_t init_sample (LE), [2] uint8_t init_step_idx, [3] uint8_t flags,
//   [4..7] uint32_t n24 (LE), [8..] (n24 / 2) bytes of packed nibbles (low nibble first).
#define AUDIO_IMA_SENTINEL_C0 ((int16_t)0x7F01)
#define AUDIO_IMA_SENTINEL_C1 ((int16_t)(-0x7F01))

static const int16_t k_aud_ima_step_table[89] = {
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

static const int8_t k_aud_ima_index_table[16] = {
    -1, -1, -1, -1, 2, 4, 6, 8,
    -1, -1, -1, -1, 2, 4, 6, 8
};

static inline int16_t aud_ima_step_decode(uint8_t nibble, int32_t *predictor, int32_t *step_idx) {
    int32_t step = (int32_t)k_aud_ima_step_table[*step_idx];
    int32_t diff = step >> 3;
    if (nibble & 1u) diff += step >> 2;
    if (nibble & 2u) diff += step >> 1;
    if (nibble & 4u) diff += step;
    int32_t pred = *predictor;
    if (nibble & 8u) pred -= diff;
    else             pred += diff;
    if (pred > 32767)       pred = 32767;
    else if (pred < -32768) pred = -32768;
    *predictor = pred;
    int32_t idx = *step_idx + (int32_t)k_aud_ima_index_table[nibble & 0x0Fu];
    if (idx < 0)       idx = 0;
    else if (idx > 88) idx = 88;
    *step_idx = idx;
    return (int16_t)pred;
}

static int decode_ima_adpcm_samples(const uint8_t *data, const WaveBuf *wb,
                                    uint32_t start_sample, int want, ChanState *cs, int16_t *out) {
    if (want <= 0) return want;
    uint64_t wb_addr = wb->addr;
    uint64_t size    = wb->size;
    if (size < 8ull) {
        memset(out, 0, (size_t)want * sizeof(int16_t));
        cs->ima_valid = 0u;
        return want;
    }

    int16_t  init_sample = (int16_t)le_ld16(data + 0u);
    uint8_t  init_step   = data[2];
    if (init_step > 88u) init_step = 88u;
    uint32_t n24 = le_ld32(data + 4u);

    // Clamp n24 safely against the wavebuffer byte size
    uint64_t avail_bytes = size - 8ull;
    uint64_t max_samples = 1ull + avail_bytes * 2ull;
    if ((uint64_t)n24 > max_samples) {
        n24 = (max_samples > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)max_samples;
    }
    if (n24 == 0u || start_sample >= n24) {
        memset(out, 0, (size_t)want * sizeof(int16_t));
        cs->ima_valid = 0u;
        return want;
    }

    const uint8_t *nibs = data + 8u;
    uint32_t target_loop_pos = wb->loop_start ? wb->loop_start : (wb->loop ? wb->start : 0u);
    int32_t  pred;
    int32_t  step_idx;
    uint32_t pos;

    if (start_sample == 0u) {
        pred     = (int32_t)init_sample;
        step_idx = (int32_t)init_step;
        pos      = 0u;
    } else if (cs->ima_valid && cs->ima_addr == wb_addr && cs->ima_pos == start_sample) {
        // O(1) sequential continuation from previous audio frame
        pred     = cs->ima_pred;
        step_idx = (int32_t)cs->ima_step;
        pos      = start_sample;
    } else if (cs->ima_loop_valid && cs->ima_loop_addr == wb_addr && cs->ima_loop_pos == start_sample) {
        // O(1) cached loop-point continuation (eliminates multi-ms fast-forward stall on loop wrap!)
        pred     = cs->ima_loop_pred;
        step_idx = (int32_t)cs->ima_loop_step;
        pos      = start_sample;
    } else {
        // Check wb->ctx for precomputed Mode B IMA loop context sentinel (0x494C, pred, step)
        bool loaded_ctx = false;
        if (target_loop_pos > 0u && start_sample == target_loop_pos &&
            audio_guest_range_ok(wb->ctx, 6ull)) {
            const uint8_t *ctxp = (const uint8_t *)g_cptr(wb->ctx);
            if (le_ld16(ctxp + 0u) == 0x494Cu) {
                uint16_t lstep = le_ld16(ctxp + 4u);
                if (lstep <= 88u) {
                    pred     = (int32_t)(int16_t)le_ld16(ctxp + 2u);
                    step_idx = (int32_t)lstep;
                    pos      = start_sample;
                    cs->ima_loop_addr  = wb_addr;
                    cs->ima_loop_pos   = start_sample;
                    cs->ima_loop_pred  = pred;
                    cs->ima_loop_step  = (int16_t)step_idx;
                    cs->ima_loop_valid = 1u;
                    loaded_ctx = true;
                }
            }
        }
        if (!loaded_ctx) {
            // Seek or loop wrap without context: fast-forward from cached pos or 0
            if (cs->ima_valid && cs->ima_addr == wb_addr && cs->ima_pos > 0u && cs->ima_pos < start_sample) {
                pred     = cs->ima_pred;
                step_idx = (int32_t)cs->ima_step;
                pos      = cs->ima_pos;
            } else {
                pred     = (int32_t)init_sample;
                step_idx = (int32_t)init_step;
                pos      = 1u;
            }
            while (pos < start_sample) {
                if (target_loop_pos > 0u && pos == target_loop_pos) {
                    cs->ima_loop_addr  = wb_addr;
                    cs->ima_loop_pos   = pos;
                    cs->ima_loop_pred  = pred;
                    cs->ima_loop_step  = (int16_t)step_idx;
                    cs->ima_loop_valid = 1u;
                }
                uint32_t ni = pos - 1u;
                uint8_t  b  = nibs[ni >> 1];
                uint8_t  nib = (ni & 1u) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0x0Fu);
                (void)aud_ima_step_decode(nib, &pred, &step_idx);
                pos++;
            }
            if (target_loop_pos > 0u && pos == target_loop_pos) {
                cs->ima_loop_addr  = wb_addr;
                cs->ima_loop_pos   = pos;
                cs->ima_loop_pred  = pred;
                cs->ima_loop_step  = (int16_t)step_idx;
                cs->ima_loop_valid = 1u;
            }
        }
    }

    int rem = want;
    int16_t *dst = out;

    if (pos == 0u && rem > 0) {
        *dst++ = (int16_t)pred;
        pos = 1u;
        rem--;
    }

    uint32_t avail = (pos < n24) ? (n24 - pos) : 0u;
    uint32_t take  = ((uint32_t)rem < avail) ? (uint32_t)rem : avail;

    // Zero-overhead check: only enter loop-point capture path on the single forward-pass frame
    // that crosses target_loop_pos (when not yet cached).
    bool need_loop_cap = (target_loop_pos > 0u &&
                          !(cs->ima_loop_valid && cs->ima_loop_addr == wb_addr && cs->ima_loop_pos == target_loop_pos) &&
                          target_loop_pos >= pos && target_loop_pos <= pos + take);
    if (__builtin_expect(need_loop_cap, 0)) {
        while (take > 0u) {
            if (pos == target_loop_pos) {
                cs->ima_loop_addr  = wb_addr;
                cs->ima_loop_pos   = pos;
                cs->ima_loop_pred  = pred;
                cs->ima_loop_step  = (int16_t)step_idx;
                cs->ima_loop_valid = 1u;
            }
            uint32_t ni = pos - 1u;
            uint8_t  b  = nibs[ni >> 1];
            uint8_t  nib = (ni & 1u) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0x0Fu);
            *dst++ = aud_ima_step_decode(nib, &pred, &step_idx);
            pos++;
            take--;
            rem--;
        }
        if (pos == target_loop_pos) {
            cs->ima_loop_addr  = wb_addr;
            cs->ima_loop_pos   = pos;
            cs->ima_loop_pred  = pred;
            cs->ima_loop_step  = (int16_t)step_idx;
            cs->ima_loop_valid = 1u;
        }
    } else {
        if (take > 0u && ((pos - 1u) & 1u) != 0u) {
            uint32_t ni  = pos - 1u;
            uint8_t  nib = (uint8_t)(nibs[ni >> 1] >> 4);
            *dst++ = aud_ima_step_decode(nib, &pred, &step_idx);
            pos++;
            take--;
            rem--;
        }

        const uint8_t *bp = nibs + ((pos - 1u) >> 1);
        while (take >= 2u) {
            uint8_t b = *bp++;
            *dst++ = aud_ima_step_decode((uint8_t)(b & 0x0Fu), &pred, &step_idx);
            *dst++ = aud_ima_step_decode((uint8_t)(b >> 4), &pred, &step_idx);
            pos  += 2u;
            take -= 2u;
            rem  -= 2;
        }

        if (take == 1u) {
            uint8_t b = *bp;
            *dst++ = aud_ima_step_decode((uint8_t)(b & 0x0Fu), &pred, &step_idx);
            pos++;
            rem--;
        }
    }

    if (rem > 0) {
        memset(dst, 0, (size_t)rem * sizeof(int16_t));
    }

    cs->ima_addr  = wb_addr;
    cs->ima_pos   = pos;
    cs->ima_pred  = pred;
    cs->ima_step  = (int16_t)step_idx;
    cs->ima_valid = 1u;
    return want;
}

static void wb_mark_end(ChanState *cs, const WaveBuf *wb, uint32_t *idx) {
    cs->valid[*idx] = 0;
    *idx = (*idx + 1u) % WB_COUNT;
    cs->loop_count = 0;
    cs->consumed++;
    cs->ima_valid = 0u;
    cs->ima_loop_valid = 0u;
    if (wb->eos) cs->played = 0;
}

static int decode_voice_samples(Voice *v, int ch, ChanState *cs, int16_t *out, int need) {
    int y = 0;
    uint32_t idx = cs->wb_index;
    bool is_ima = (v->fmt == 6 && v->has_adpcm_coefs &&
                   v->adpcm_coefs[0] == AUDIO_IMA_SENTINEL_C0 &&
                   v->adpcm_coefs[1] == AUDIO_IMA_SENTINEL_C1);

    while (y < need) {
        if (!cs->valid[idx]) break;
        WaveBuf *wb = &v->wb[idx];
        uint32_t start = wb->start, end = wb->end;
        if (cs->loop_count > 0 && wb->loop_start && wb->loop_end && wb->loop_start <= wb->loop_end) {
            start = wb->loop_start;
            end = wb->loop_end;
        }
        if (!is_ima && cs->offset == 0 && v->fmt == 6) {
            if (cs->loop_count == 0 && start == 0u && (wb->loop || cs->consumed == 0u)) {
                // Initial start at sample 0: GC-ADPCM always begins with zero history
                // (never apply loop_ctx from wb->ctx at sample 0!).
                cs->pred_scale = 0;
                cs->h0         = 0;
                cs->h1         = 0;
            } else if (cs->loop_count > 0 && start == 0u) {
                // Loop wrap back to sample 0: reset history cleanly.
                cs->pred_scale = 0;
                cs->h0         = 0;
                cs->h1         = 0;
            } else if (audio_guest_range_ok(wb->ctx, 6ull)) {
                // Reload ADPCM context on loop wrap (loop_count > 0 && loop_start > 0),
                // non-zero start offset, or continuation streaming block.
                const uint8_t *ctxp = (const uint8_t *)g_cptr(wb->ctx);
                cs->pred_scale = (int16_t)le_ld16(ctxp + 0);
                cs->h0         = (int16_t)le_ld16(ctxp + 2);
                cs->h1         = (int16_t)le_ld16(ctxp + 4);
            }
        }
        int total = (int)end - (int)start;
        int avail = total - cs->offset;
        if (avail < 0) avail = 0;
        int want = (need - y < avail) ? (need - y) : avail;
        int n = 0;
        if (wb->size != 0ull && audio_guest_range_ok(wb->addr, wb->size)) {
            const uint8_t *data = (const uint8_t *)g_cptr(wb->addr);
            if (v->fmt == 2) { // PCM16 LE interleaved
                uint64_t nsamp = wb->size / (2u * (uint64_t)v->chans);
                for (; n < want; n++) {
                    uint64_t s = (uint64_t)start + (uint64_t)cs->offset + (uint64_t)n;
                    if (s >= nsamp) break;
                    out[y + n] = (int16_t)le_ld16(data + (s * v->chans + (uint64_t)ch) * 2u);
                }
            } else if (v->fmt == 6 && v->has_adpcm_coefs) {
                if (is_ima) {
                    n = decode_ima_adpcm_samples(data, wb, start + (uint32_t)cs->offset, want, cs, out + y);
                } else { // 4-bit DSP-ADPCM (cached BE coefs)
                    n = decode_adpcm_samples(data, wb->size, start + (uint32_t)cs->offset, want, v->adpcm_coefs, cs, out + y);
                }
            } else if (v->fmt == 3) { // PCM float32 LE interleaved
                uint64_t nsamp = wb->size / (4u * (uint64_t)v->chans);
                for (; n < want; n++) {
                    uint64_t s = (uint64_t)start + (uint64_t)cs->offset + (uint64_t)n;
                    if (s >= nsamp) break;
                    float fv = le_ldf32(data + (s * v->chans + (uint64_t)ch) * 4u);
                    out[y + n] = (int16_t)clampf_val(fv * 32767.0f, -32768.0f, 32767.0f);
                }
            }
        }
        y += n;
        cs->offset += n;
        cs->played += (uint64_t)n;
        if (cs->offset >= total || n == 0) {
            cs->offset = 0;
            if (wb->loop) {
                cs->loop_count++;
                if (wb->loop_count >= 0 && (n == 0 || cs->loop_count > wb->loop_count)) {
                    wb_mark_end(cs, wb, &idx);
                }
                if (n == 0) break;
                if (v->behaviour & 1u) cs->played = 0;
            } else {
                wb_mark_end(cs, wb, &idx);
            }
        }
    }
    cs->wb_index = idx;
    return y;
}

static int advance_voice_pcm_silent(Voice *v, int ch, ChanState *cs, int16_t *tmp, int need) {
    int y = 0;
    uint32_t idx = cs->wb_index;
    int hist_start = (need > HIST_LEN) ? (need - HIST_LEN) : 0;
    memcpy(tmp, cs->hist, sizeof cs->hist);
    if (need > hist_start) {
        memset(tmp + HIST_LEN + hist_start, 0, (size_t)(need - hist_start) * sizeof(int16_t));
    }

    while (y < need) {
        if (!cs->valid[idx]) break;
        WaveBuf *wb = &v->wb[idx];
        uint32_t start = wb->start, end = wb->end;
        if (cs->loop_count > 0 && wb->loop_start && wb->loop_end && wb->loop_start <= wb->loop_end) {
            start = wb->loop_start;
            end = wb->loop_end;
        }
        int total = (int)end - (int)start;
        int avail = total - cs->offset;
        if (avail < 0) avail = 0;
        int want = (need - y < avail) ? (need - y) : avail;
        int n = 0;
        if (wb->size != 0ull && audio_guest_range_ok(wb->addr, wb->size)) {
            const uint8_t *data = (const uint8_t *)g_cptr(wb->addr);
            uint64_t bps = (v->fmt == 2) ? 2ull : 4ull;
            uint64_t nsamp = wb->size / (bps * (uint64_t)v->chans);
            uint64_t cur_s = (uint64_t)start + (uint64_t)cs->offset;
            if (cur_s < nsamp && want > 0) {
                uint64_t rem_s = nsamp - cur_s;
                n = ((uint64_t)want < rem_s) ? want : (int)rem_s;
                int lo = (hist_start > y) ? (hist_start - y) : 0;
                if (lo < n) {
                    if (v->fmt == 2) {
                        for (int k = lo; k < n; k++) {
                            uint64_t s = cur_s + (uint64_t)k;
                            tmp[HIST_LEN + y + k] = (int16_t)le_ld16(data + (s * v->chans + (uint64_t)ch) * 2u);
                        }
                    } else { // fmt == 3
                        for (int k = lo; k < n; k++) {
                            uint64_t s = cur_s + (uint64_t)k;
                            float fv = le_ldf32(data + (s * v->chans + (uint64_t)ch) * 4u);
                            tmp[HIST_LEN + y + k] = (int16_t)clampf_val(fv * 32767.0f, -32768.0f, 32767.0f);
                        }
                    }
                }
            }
        }
        y += n;
        cs->offset += n;
        cs->played += (uint64_t)n;
        if (cs->offset >= total || n == 0) {
            cs->offset = 0;
            if (wb->loop) {
                cs->loop_count++;
                if (wb->loop_count >= 0 && (n == 0 || cs->loop_count > wb->loop_count)) {
                    wb_mark_end(cs, wb, &idx);
                }
                if (n == 0) break;
                if (v->behaviour & 1u) cs->played = 0;
            } else {
                wb_mark_end(cs, wb, &idx);
            }
        }
    }
    cs->wb_index = idx;
    memcpy(cs->hist, tmp + need, sizeof cs->hist);
    return y;
}

static inline uint32_t audren_calc_vec_mask(const float *v) {
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i < MIXBUF_MAX; i++) {
        if (v[i] != 0.0f) mask |= (1u << i);
    }
    return mask;
}

static inline void audren_sdest_mark_dirty(AudioRenderer *r, uint32_t id) {
    if (id < 2048u) {
        uint32_t w = id >> 5;
        r->sdest_dirty[w] |= (1u << (id & 31u));
        r->sdest_dirty_words[w >> 5] |= (1u << (w & 31u));
    }
}

static inline void audren_sdest_clear_dirty(AudioRenderer *r, uint32_t id) {
    if (id < 2048u) {
        uint32_t w = id >> 5;
        uint32_t v = r->sdest_dirty[w] & ~(1u << (id & 31u));
        r->sdest_dirty[w] = v;
        if (v == 0u) r->sdest_dirty_words[w >> 5] &= ~(1u << (w & 31u));
    }
}

static inline void audren_chres_mark_dirty(AudioRenderer *r, uint32_t id) {
    if (id < 256u) {
        r->chres_dirty[id >> 5] |= (1u << (id & 31u));
    }
}

static inline bool audren_chres_is_dirty(const AudioRenderer *r, uint32_t id) {
    return (id < 256u) ? ((r->chres_dirty[id >> 5] & (1u << (id & 31u))) != 0u) : true;
}

static inline void audren_chres_clear_dirty(AudioRenderer *r, uint32_t id) {
    if (id < 256u) {
        r->chres_dirty[id >> 5] &= ~(1u << (id & 31u));
    }
}

static inline void chanres_ensure_masks(AudioRenderer *r, ChanRes *cr) {
    if (__builtin_expect(!cr->masks_valid, 0)) {
        cr->mix_mask    = audren_calc_vec_mask(cr->mix);
        cr->prev_mask   = audren_calc_vec_mask(cr->prev);
        cr->masks_valid = 1u;
        if (r && r->chres && cr >= r->chres) {
            uint32_t id = (uint32_t)(cr - r->chres);
            if (id < r->voices) audren_chres_mark_dirty(r, id);
        }
    }
}

static inline void sdest_ensure_masks(AudioRenderer *r, SplitDest *sd) {
    if (__builtin_expect(!sd->masks_valid, 0)) {
        sd->vol_mask    = audren_calc_vec_mask(sd->vol);
        sd->prev_mask   = audren_calc_vec_mask(sd->prev);
        sd->masks_valid = 1u;
        if (r && r->sdest && sd >= r->sdest) {
            uint32_t id = (uint32_t)(sd - r->sdest);
            if (id < r->split_dests) audren_sdest_mark_dirty(r, id);
        }
    }
}

static inline bool voice_has_tail(const AudioRenderer *r, const Voice *v, int nch) {
    for (int c = 0; c < nch; c++) {
        const ChanState *cs = &r->chst[v->chan_ids[c] % r->voices];
        if (cs->tail_samples > 0u) return true;
        if (cs->tail_bq_frames < 16u) {
            for (int fi = 0; fi < 2; fi++) {
                if (v->bq_on[fi] && !v->bq_reset[fi] &&
                    (fabsf(cs->bq[fi][0]) > 0.25f || fabsf(cs->bq[fi][1]) > 0.25f)) {
                    return true;
                }
            }
        }
    }
    return false;
}

static int voice_prepare(AudioRenderer *r, Voice *v) {
    int nch = v->chans > 6 ? 6 : v->chans;
    if (nch <= 0) return 0;
    if (v->is_new) {
        for (int c = 0; c < nch; c++) memset(&r->chst[v->chan_ids[c] % r->voices], 0, sizeof(ChanState));
        v->prev_volume = v->volume;
        v->is_new = 0;
    }
    if (v->flush) {
        uint32_t wi = 0;
        for (uint32_t i = 0; i < v->flush; i++) {
            for (int c = 0; c < nch; c++) {
                ChanState *cs = &r->chst[v->chan_ids[c] % r->voices];
                if (i == 0) wi = cs->wb_index;
                cs->valid[(wi + i) % WB_COUNT] = 0;
                cs->wb_index = (cs->wb_index + 1u) % WB_COUNT;
                cs->consumed++;
                cs->ima_valid = 0u;
                cs->ima_loop_valid = 0u;
                cs->tail_samples = 0u;
                cs->tail_bq_frames = 0u;
            }
            v->wb[(wi + i) % WB_COUNT].sent = 1;
        }
        v->flush = 0;
    }
    if (v->play_state == 0) {
        for (int i = 0; i < WB_COUNT; i++) {
            if (v->wb[i].sent) continue;
            for (int c = 0; c < nch; c++) r->chst[v->chan_ids[c] % r->voices].valid[i] = 1;
            v->wb[i].sent = 1;
        }
        ChanState *p = &r->chst[v->chan_ids[0] % r->voices];
        for (int i = 0; i < WB_COUNT; i++) if (p->valid[i]) return 1;
        // Drain final resampler history (cs->hist[1..3]) and per-voice biquad tail smoothly to zero!
        return voice_has_tail(r, v, nch) ? 1 : 0;
    }
    if (v->play_state == 2) {
        for (int i = 0; i < WB_COUNT; i++) {
            v->wb[i].sent = 1;
            for (int c = 0; c < nch; c++) {
                ChanState *cs = &r->chst[v->chan_ids[c] % r->voices];
                if (cs->valid[i]) { cs->wb_index = (cs->wb_index + 1u) % WB_COUNT; cs->consumed++; }
                cs->valid[i] = 0;
            }
        }
        for (int c = 0; c < nch; c++) {
            ChanState *cs = &r->chst[v->chan_ids[c] % r->voices];
            cs->offset = 0; cs->played = 0; cs->fraction = 0; cs->loop_count = 0;
            memset(cs->hist, 0, sizeof cs->hist);
            memset(cs->bq, 0, sizeof cs->bq);
            cs->pred_scale = cs->h0 = cs->h1 = 0;
            cs->ima_addr = 0; cs->ima_pos = 0; cs->ima_pred = 0; cs->ima_step = 0; cs->ima_valid = 0;
            cs->ima_loop_addr = 0; cs->ima_loop_pos = 0; cs->ima_loop_pred = 0; cs->ima_loop_step = 0; cs->ima_loop_valid = 0;
            cs->tail_samples = 0; cs->tail_bq_frames = 0;
        }
        v->play_state = 1;
    }
    return 0;
}

static Mix *find_mix(AudioRenderer *r, int32_t id) {
    return (id >= 0 && (uint32_t)id < r->nmix && r->mix[id].used) ? &r->mix[id] : NULL;
}

static SplitDest *split_dest(AudioRenderer *r, uint32_t split, uint32_t k, bool *more) {
    *more = false;
    if (split >= r->splitters || k >= r->split[split].ndest) return NULL;
    *more = true;
    uint32_t id = (uint32_t)r->split[split].dest[k];
    if (id >= r->split_dests) return NULL;
    SplitDest *d = &r->sdest[id];
    return (d->used && d->mix != 0x7FFFFFFF) ? d : NULL;
}

// PPC750CL Paired Singles accelerated float32 mix kernels (first-write store + accumulate + fused stereo L+R).
static void mix_store_const(float *dst, const float *src, uint32_t N, float g) {
    uint32_t i = 0u;
#if defined(__WIIU__) && defined(ESPRESSO)
    if ((((uintptr_t)dst | (uintptr_t)src) & 7u) == 0u && N >= 8u) {
        uint32_t octs = N >> 3;
        float *d = dst;
        const float *s = src;
        double t0, t1, t2, t3;
        __asm__ volatile(
            "mtctr    %[cnt]\n\t"
            "1:\n\t"
            "psq_l    %[t0],  0(%[s]), 0, 0\n\t"
            "psq_l    %[t1],  8(%[s]), 0, 0\n\t"
            "psq_l    %[t2], 16(%[s]), 0, 0\n\t"
            "psq_l    %[t3], 24(%[s]), 0, 0\n\t"
            "ps_muls0 %[t0], %[t0], %[gain]\n\t"
            "ps_muls0 %[t1], %[t1], %[gain]\n\t"
            "ps_muls0 %[t2], %[t2], %[gain]\n\t"
            "ps_muls0 %[t3], %[t3], %[gain]\n\t"
            "psq_st   %[t0],  0(%[d]), 0, 0\n\t"
            "psq_st   %[t1],  8(%[d]), 0, 0\n\t"
            "psq_st   %[t2], 16(%[d]), 0, 0\n\t"
            "psq_st   %[t3], 24(%[d]), 0, 0\n\t"
            "addi     %[s], %[s], 32\n\t"
            "addi     %[d], %[d], 32\n\t"
            "bdnz     1b\n\t"
            : [s] "+b"(s), [d] "+b"(d),
              [t0] "=&f"(t0), [t1] "=&f"(t1), [t2] "=&f"(t2), [t3] "=&f"(t3)
            : [cnt] "r"(octs), [gain] "f"(g)
            : "ctr", "memory"
        );
        i = octs << 3;
    }
#endif
    for (; i < N; i++) dst[i] = src[i] * g;
}

static void mix_acc_const(float *dst, const float *src, uint32_t N, float g) {
    uint32_t i = 0u;
#ifdef __WIIU__
    if ((((uintptr_t)dst | (uintptr_t)src) & 7u) == 0u && N >= 4u) {
        uint32_t quads = N >> 2;
        float *d = dst;
        const float *s = src;
        double t0, t1, t2, t3;
        __asm__ volatile(
            "mtctr     %[cnt]\n\t"
            "1:\n\t"
            "psq_l     %[t0], 0(%[s]), 0, 0\n\t"
            "psq_l     %[t1], 8(%[s]), 0, 0\n\t"
            "psq_l     %[t2], 0(%[d]), 0, 0\n\t"
            "psq_l     %[t3], 8(%[d]), 0, 0\n\t"
            "ps_madds0 %[t2], %[t0], %[gain], %[t2]\n\t"
            "ps_madds0 %[t3], %[t1], %[gain], %[t3]\n\t"
            "psq_st    %[t2], 0(%[d]), 0, 0\n\t"
            "psq_st    %[t3], 8(%[d]), 0, 0\n\t"
            "addi      %[s], %[s], 16\n\t"
            "addi      %[d], %[d], 16\n\t"
            "bdnz      1b\n\t"
            : [s] "+b"(s), [d] "+b"(d),
              [t0] "=&f"(t0), [t1] "=&f"(t1), [t2] "=&f"(t2), [t3] "=&f"(t3)
            : [cnt] "r"(quads), [gain] "f"(g)
            : "ctr", "memory"
        );
        i = quads << 2;
    }
#endif
    for (; i < N; i++) dst[i] += src[i] * g;
}

static void mix_store_ramp(float *dst, const float *src, uint32_t N, float g0, float dg) {
    uint32_t i = 0u;
#if defined(__WIIU__) && defined(ESPRESSO)
    if ((((uintptr_t)dst | (uintptr_t)src) & 7u) == 0u && N >= 2u) {
        uint32_t pairs = N >> 1;
        float __attribute__((aligned(8))) gv_arr[2]   = { g0, g0 + dg };
        float __attribute__((aligned(8))) step_arr[2] = { dg + dg, dg + dg };
        float *d = dst;
        const float *s = src;
        double vg, vstep, vs;
        __asm__ volatile(
            "psq_l  %[vg], 0(%[gp]), 0, 0\n\t"
            "psq_l  %[vstep], 0(%[sp]), 0, 0\n\t"
            "mtctr  %[cnt]\n\t"
            "1:\n\t"
            "psq_l  %[vs], 0(%[s]), 0, 0\n\t"
            "ps_mul %[vs], %[vs], %[vg]\n\t"
            "ps_add %[vg], %[vg], %[vstep]\n\t"
            "psq_st %[vs], 0(%[d]), 0, 0\n\t"
            "addi   %[s], %[s], 8\n\t"
            "addi   %[d], %[d], 8\n\t"
            "bdnz   1b\n\t"
            : [s] "+b"(s), [d] "+b"(d),
              [vg] "=&f"(vg), [vstep] "=&f"(vstep), [vs] "=&f"(vs)
            : [cnt] "r"(pairs), [gp] "b"(gv_arr), [sp] "b"(step_arr),
              "m"(gv_arr), "m"(step_arr)
            : "ctr", "memory"
        );
        i = pairs << 1;
    }
#endif
    if (i < N) {
        float g = (i == 0u) ? g0 : (g0 + dg * (float)i);
        for (; i < N; i++, g += dg) dst[i] = src[i] * g;
    }
}

static void mix_acc_ramp(float *dst, const float *src, uint32_t N, float g0, float dg) {
    uint32_t i = 0u;
#ifdef __WIIU__
    if ((((uintptr_t)dst | (uintptr_t)src) & 7u) == 0u && N >= 2u) {
        uint32_t pairs = N >> 1;
        float __attribute__((aligned(8))) gv_arr[2]   = { g0, g0 + dg };
        float __attribute__((aligned(8))) step_arr[2] = { dg + dg, dg + dg };
        float *d = dst;
        const float *s = src;
        double vg, vstep, vs, vd;
        __asm__ volatile(
            "psq_l   %[vg], 0(%[gp]), 0, 0\n\t"
            "psq_l   %[vstep], 0(%[sp]), 0, 0\n\t"
            "mtctr   %[cnt]\n\t"
            "1:\n\t"
            "psq_l   %[vs], 0(%[s]), 0, 0\n\t"
            "psq_l   %[vd], 0(%[d]), 0, 0\n\t"
            "ps_madd %[vd], %[vs], %[vg], %[vd]\n\t"
            "ps_add  %[vg], %[vg], %[vstep]\n\t"
            "psq_st  %[vd], 0(%[d]), 0, 0\n\t"
            "addi    %[s], %[s], 8\n\t"
            "addi    %[d], %[d], 8\n\t"
            "bdnz    1b\n\t"
            : [s] "+b"(s), [d] "+b"(d),
              [vg] "=&f"(vg), [vstep] "=&f"(vstep), [vs] "=&f"(vs), [vd] "=&f"(vd)
            : [cnt] "r"(pairs), [gp] "b"(gv_arr), [sp] "b"(step_arr),
              "m"(gv_arr), "m"(step_arr)
            : "ctr", "memory"
        );
        i = pairs << 1;
    }
#endif
    if (i < N) {
        float g = (i == 0u) ? g0 : (g0 + dg * (float)i);
        for (; i < N; i++, g += dg) dst[i] += src[i] * g;
    }
}

// Fused stereo (2-destination) kernels: single read pass over `src`!
static void mix_store_const_pair(float *dst0, float *dst1, const float *src,
                                 uint32_t N, float g0, float g1) {
    uint32_t i = 0u;
#if defined(__WIIU__) && defined(ESPRESSO)
    if ((((uintptr_t)dst0 | (uintptr_t)dst1 | (uintptr_t)src) & 7u) == 0u && N >= 4u) {
        uint32_t quads = N >> 2;
        float *d0 = dst0, *d1 = dst1;
        const float *s = src;
        double s0, s1, o0a, o0b, o1a, o1b;
        __asm__ volatile(
            "mtctr    %[cnt]\n\t"
            "1:\n\t"
            "psq_l    %[s0],  0(%[s]), 0, 0\n\t"
            "psq_l    %[s1],  8(%[s]), 0, 0\n\t"
            "ps_muls0 %[o0a], %[s0], %[g0]\n\t"
            "ps_muls0 %[o0b], %[s1], %[g0]\n\t"
            "ps_muls0 %[o1a], %[s0], %[g1]\n\t"
            "ps_muls0 %[o1b], %[s1], %[g1]\n\t"
            "psq_st   %[o0a], 0(%[d0]), 0, 0\n\t"
            "psq_st   %[o0b], 8(%[d0]), 0, 0\n\t"
            "psq_st   %[o1a], 0(%[d1]), 0, 0\n\t"
            "psq_st   %[o1b], 8(%[d1]), 0, 0\n\t"
            "addi     %[s],  %[s],  16\n\t"
            "addi     %[d0], %[d0], 16\n\t"
            "addi     %[d1], %[d1], 16\n\t"
            "bdnz     1b\n\t"
            : [s] "+b"(s), [d0] "+b"(d0), [d1] "+b"(d1),
              [s0] "=&f"(s0), [s1] "=&f"(s1),
              [o0a] "=&f"(o0a), [o0b] "=&f"(o0b), [o1a] "=&f"(o1a), [o1b] "=&f"(o1b)
            : [cnt] "r"(quads), [g0] "f"(g0), [g1] "f"(g1)
            : "ctr", "memory"
        );
        i = quads << 2;
    }
#endif
    for (; i < N; i++) {
        float x = src[i];
        dst0[i] = x * g0;
        dst1[i] = x * g1;
    }
}

static void mix_acc_const_pair(float *dst0, float *dst1, const float *src,
                               uint32_t N, float g0, float g1) {
    uint32_t i = 0u;
#if defined(__WIIU__) && defined(ESPRESSO)
    if ((((uintptr_t)dst0 | (uintptr_t)dst1 | (uintptr_t)src) & 7u) == 0u && N >= 4u) {
        uint32_t quads = N >> 2;
        float *d0 = dst0, *d1 = dst1;
        const float *s = src;
        double s0, s1, d0a, d0b, d1a, d1b;
        __asm__ volatile(
            "mtctr     %[cnt]\n\t"
            "1:\n\t"
            "psq_l     %[s0],  0(%[s]),  0, 0\n\t"
            "psq_l     %[s1],  8(%[s]),  0, 0\n\t"
            "psq_l     %[d0a], 0(%[d0]), 0, 0\n\t"
            "psq_l     %[d0b], 8(%[d0]), 0, 0\n\t"
            "psq_l     %[d1a], 0(%[d1]), 0, 0\n\t"
            "psq_l     %[d1b], 8(%[d1]), 0, 0\n\t"
            "ps_madds0 %[d0a], %[s0], %[g0], %[d0a]\n\t"
            "ps_madds0 %[d0b], %[s1], %[g0], %[d0b]\n\t"
            "ps_madds0 %[d1a], %[s0], %[g1], %[d1a]\n\t"
            "ps_madds0 %[d1b], %[s1], %[g1], %[d1b]\n\t"
            "psq_st    %[d0a], 0(%[d0]), 0, 0\n\t"
            "psq_st    %[d0b], 8(%[d0]), 0, 0\n\t"
            "psq_st    %[d1a], 0(%[d1]), 0, 0\n\t"
            "psq_st    %[d1b], 8(%[d1]), 0, 0\n\t"
            "addi      %[s],  %[s],  16\n\t"
            "addi      %[d0], %[d0], 16\n\t"
            "addi      %[d1], %[d1], 16\n\t"
            "bdnz      1b\n\t"
            : [s] "+b"(s), [d0] "+b"(d0), [d1] "+b"(d1),
              [s0] "=&f"(s0), [s1] "=&f"(s1),
              [d0a] "=&f"(d0a), [d0b] "=&f"(d0b), [d1a] "=&f"(d1a), [d1b] "=&f"(d1b)
            : [cnt] "r"(quads), [g0] "f"(g0), [g1] "f"(g1)
            : "ctr", "memory"
        );
        i = quads << 2;
    }
#endif
    for (; i < N; i++) {
        float x = src[i];
        dst0[i] += x * g0;
        dst1[i] += x * g1;
    }
}

static void mix_store_ramp_pair(float *dst0, float *dst1, const float *src, uint32_t N,
                                float a0, float dg0, float a1, float dg1) {
    uint32_t i = 0u;
#if defined(__WIIU__) && defined(ESPRESSO)
    if ((((uintptr_t)dst0 | (uintptr_t)dst1 | (uintptr_t)src) & 7u) == 0u && N >= 2u) {
        uint32_t pairs = N >> 1;
        float __attribute__((aligned(8))) gv_arr[8] = {
            a0, a0 + dg0,
            dg0 + dg0, dg0 + dg0,
            a1, a1 + dg1,
            dg1 + dg1, dg1 + dg1
        };
        float *d0 = dst0, *d1 = dst1;
        const float *s = src;
        double vg0, vs0, vg1, vs1, vx, vo0, vo1;
        __asm__ volatile(
            "psq_l  %[vg0],  0(%[gp]), 0, 0\n\t"
            "psq_l  %[vs0],  8(%[gp]), 0, 0\n\t"
            "psq_l  %[vg1], 16(%[gp]), 0, 0\n\t"
            "psq_l  %[vs1], 24(%[gp]), 0, 0\n\t"
            "mtctr  %[cnt]\n\t"
            "1:\n\t"
            "psq_l  %[vx],  0(%[s]),  0, 0\n\t"
            "ps_mul %[vo0], %[vx], %[vg0]\n\t"
            "ps_mul %[vo1], %[vx], %[vg1]\n\t"
            "ps_add %[vg0], %[vg0], %[vs0]\n\t"
            "ps_add %[vg1], %[vg1], %[vs1]\n\t"
            "psq_st %[vo0], 0(%[d0]), 0, 0\n\t"
            "psq_st %[vo1], 0(%[d1]), 0, 0\n\t"
            "addi   %[s],  %[s],  8\n\t"
            "addi   %[d0], %[d0], 8\n\t"
            "addi   %[d1], %[d1], 8\n\t"
            "bdnz   1b\n\t"
            : [s] "+b"(s), [d0] "+b"(d0), [d1] "+b"(d1),
              [vg0] "=&f"(vg0), [vs0] "=&f"(vs0), [vg1] "=&f"(vg1), [vs1] "=&f"(vs1),
              [vx] "=&f"(vx), [vo0] "=&f"(vo0), [vo1] "=&f"(vo1)
            : [cnt] "r"(pairs), [gp] "b"(gv_arr), "m"(gv_arr)
            : "ctr", "memory"
        );
        i = pairs << 1;
    }
#endif
    if (i < N) {
        float ga = (i == 0u) ? a0 : (a0 + dg0 * (float)i);
        float gb = (i == 0u) ? a1 : (a1 + dg1 * (float)i);
        for (; i < N; i++, ga += dg0, gb += dg1) {
            float x = src[i];
            dst0[i] = x * ga;
            dst1[i] = x * gb;
        }
    }
}

static void mix_acc_ramp_pair(float *dst0, float *dst1, const float *src, uint32_t N,
                              float a0, float dg0, float a1, float dg1) {
    uint32_t i = 0u;
#if defined(__WIIU__) && defined(ESPRESSO)
    if ((((uintptr_t)dst0 | (uintptr_t)dst1 | (uintptr_t)src) & 7u) == 0u && N >= 2u) {
        uint32_t pairs = N >> 1;
        float __attribute__((aligned(8))) gv_arr[8] = {
            a0, a0 + dg0,
            dg0 + dg0, dg0 + dg0,
            a1, a1 + dg1,
            dg1 + dg1, dg1 + dg1
        };
        float *d0 = dst0, *d1 = dst1;
        const float *s = src;
        double vg0, vs0, vg1, vs1, vx, vo0, vo1;
        __asm__ volatile(
            "psq_l   %[vg0],  0(%[gp]), 0, 0\n\t"
            "psq_l   %[vs0],  8(%[gp]), 0, 0\n\t"
            "psq_l   %[vg1], 16(%[gp]), 0, 0\n\t"
            "psq_l   %[vs1], 24(%[gp]), 0, 0\n\t"
            "mtctr   %[cnt]\n\t"
            "1:\n\t"
            "psq_l   %[vx],  0(%[s]),  0, 0\n\t"
            "psq_l   %[vo0], 0(%[d0]), 0, 0\n\t"
            "psq_l   %[vo1], 0(%[d1]), 0, 0\n\t"
            "ps_madd %[vo0], %[vx], %[vg0], %[vo0]\n\t"
            "ps_madd %[vo1], %[vx], %[vg1], %[vo1]\n\t"
            "ps_add  %[vg0], %[vg0], %[vs0]\n\t"
            "ps_add  %[vg1], %[vg1], %[vs1]\n\t"
            "psq_st  %[vo0], 0(%[d0]), 0, 0\n\t"
            "psq_st  %[vo1], 0(%[d1]), 0, 0\n\t"
            "addi    %[s],  %[s],  8\n\t"
            "addi    %[d0], %[d0], 8\n\t"
            "addi    %[d1], %[d1], 8\n\t"
            "bdnz    1b\n\t"
            : [s] "+b"(s), [d0] "+b"(d0), [d1] "+b"(d1),
              [vg0] "=&f"(vg0), [vs0] "=&f"(vs0), [vg1] "=&f"(vg1), [vs1] "=&f"(vs1),
              [vx] "=&f"(vx), [vo0] "=&f"(vo0), [vo1] "=&f"(vo1)
            : [cnt] "r"(pairs), [gp] "b"(gv_arr), "m"(gv_arr)
            : "ctr", "memory"
        );
        i = pairs << 1;
    }
#endif
    if (i < N) {
        float ga = (i == 0u) ? a0 : (a0 + dg0 * (float)i);
        float gb = (i == 0u) ? a1 : (a1 + dg1 * (float)i);
        for (; i < N; i++, ga += dg0, gb += dg1) {
            float x = src[i];
            dst0[i] += x * ga;
            dst1[i] += x * gb;
        }
    }
}

static inline float *mix_buf_for_write(Mix *m, uint32_t b, uint32_t N) {
    float *p = m->buf + b * N;
    uint32_t bit = 1u << b;
    if (!(m->active_mask & bit)) {
        memset(p, 0, (size_t)N * sizeof(float));
        m->active_mask |= bit;
    }
    return p;
}

static inline void mix_one_buf(Mix *t, uint32_t b, const float *smp, uint32_t N,
                               float inv_n, float a, float z) {
    float *o = t->buf + b * N;
    uint32_t bit = 1u << b;
    if (!(t->active_mask & bit)) {
        if (a == z) {
            mix_store_const(o, smp, N, a);
        } else {
            mix_store_ramp(o, smp, N, a, (z - a) * inv_n);
        }
        t->active_mask |= bit;
    } else {
        if (a == z) {
            mix_acc_const(o, smp, N, a);
        } else {
            mix_acc_ramp(o, smp, N, a, (z - a) * inv_n);
        }
    }
}

static void mix_into_masked(Mix *t, const float *smp, uint32_t N, float inv_n,
                            const float *g0, const float *g1,
                            uint32_t mask0, uint32_t mask1, float v0, float v1) {
    if (!t->buf || N == 0u) return;
    uint32_t active = ((v0 != 0.0f) ? mask0 : 0u) | ((v1 != 0.0f) ? mask1 : 0u);
    uint32_t lim = t->bufs < MIXBUF_MAX ? t->bufs : MIXBUF_MAX;
    if (lim < 32u) active &= (1u << lim) - 1u;
    if (active == 0u) return;
    while (active) {
        uint32_t b0 = (uint32_t)__builtin_ctz(active);
        active &= active - 1u;
        float a0 = v0 * g0[b0];
        float z0 = v1 * g1[b0];
        if (a0 == 0.0f && z0 == 0.0f) continue;

        uint32_t b1 = 0u;
        float a1 = 0.0f, z1 = 0.0f;
        bool has_pair = false;
        while (active) {
            uint32_t cand = (uint32_t)__builtin_ctz(active);
            active &= active - 1u;
            float ca = v0 * g0[cand];
            float cz = v1 * g1[cand];
            if (ca != 0.0f || cz != 0.0f) {
                b1 = cand;
                a1 = ca;
                z1 = cz;
                has_pair = true;
                break;
            }
        }
        if (has_pair) {
            uint32_t bit0 = 1u << b0;
            uint32_t bit1 = 1u << b1;
            bool act0 = (t->active_mask & bit0) != 0u;
            bool act1 = (t->active_mask & bit1) != 0u;
            if (act0 == act1) {
                float *o0 = t->buf + b0 * N;
                float *o1 = t->buf + b1 * N;
                if (a0 == z0 && a1 == z1) {
                    if (!act0) {
                        mix_store_const_pair(o0, o1, smp, N, a0, a1);
                        t->active_mask |= bit0 | bit1;
                    } else {
                        mix_acc_const_pair(o0, o1, smp, N, a0, a1);
                    }
                } else {
                    float dg0 = (a0 == z0) ? 0.0f : ((z0 - a0) * inv_n);
                    float dg1 = (a1 == z1) ? 0.0f : ((z1 - a1) * inv_n);
                    if (!act0) {
                        mix_store_ramp_pair(o0, o1, smp, N, a0, dg0, a1, dg1);
                        t->active_mask |= bit0 | bit1;
                    } else {
                        mix_acc_ramp_pair(o0, o1, smp, N, a0, dg0, a1, dg1);
                    }
                }
            } else {
                mix_one_buf(t, b0, smp, N, inv_n, a0, z0);
                mix_one_buf(t, b1, smp, N, inv_n, a1, z1);
            }
        } else {
            mix_one_buf(t, b0, smp, N, inv_n, a0, z0);
        }
    }
}

static void mix_const_masked_bufs(Mix *t, const float *src, uint32_t N,
                                  const float *vols, uint32_t vmask, float scale) {
    while (vmask) {
        uint32_t j0 = (uint32_t)__builtin_ctz(vmask);
        vmask &= vmask - 1u;
        float g0 = scale * vols[j0];
        if (g0 == 0.0f) continue;

        uint32_t j1 = 0u;
        float g1 = 0.0f;
        bool has_pair = false;
        while (vmask) {
            uint32_t cand = (uint32_t)__builtin_ctz(vmask);
            vmask &= vmask - 1u;
            float cg = scale * vols[cand];
            if (cg != 0.0f) {
                j1 = cand;
                g1 = cg;
                has_pair = true;
                break;
            }
        }
        if (has_pair) {
            uint32_t bit0 = 1u << j0;
            uint32_t bit1 = 1u << j1;
            bool act0 = (t->active_mask & bit0) != 0u;
            bool act1 = (t->active_mask & bit1) != 0u;
            float *d0 = t->buf + j0 * N;
            float *d1 = t->buf + j1 * N;
            if (!act0 && !act1) {
                mix_store_const_pair(d0, d1, src, N, g0, g1);
                t->active_mask |= bit0 | bit1;
            } else if (act0 && act1) {
                mix_acc_const_pair(d0, d1, src, N, g0, g1);
            } else {
                if (!act0) { mix_store_const(d0, src, N, g0); t->active_mask |= bit0; }
                else       { mix_acc_const(d0, src, N, g0); }
                if (!act1) { mix_store_const(d1, src, N, g1); t->active_mask |= bit1; }
                else       { mix_acc_const(d1, src, N, g1); }
            }
        } else {
            uint32_t bit0 = 1u << j0;
            float *d0 = t->buf + j0 * N;
            if (!(t->active_mask & bit0)) {
                mix_store_const(d0, src, N, g0);
                t->active_mask |= bit0;
            } else {
                mix_acc_const(d0, src, N, g0);
            }
        }
    }
}

static inline bool voice_chan_has_nonzero_gain(AudioRenderer *r, const Voice *v,
                                               int c, int nch, Mix *dst, ChanRes *cr) {
    if (v->prev_volume == 0.0f && v->volume == 0.0f) return false;
    if (dst) {
        if (!dst->buf || dst->bufs == 0u) return false;
        chanres_ensure_masks(r, cr);
        uint32_t active = ((v->prev_volume != 0.0f) ? cr->prev_mask : 0u) |
                          ((v->volume != 0.0f) ? cr->mix_mask : 0u);
        uint32_t lim = dst->bufs < MIXBUF_MAX ? dst->bufs : MIXBUF_MAX;
        if (lim < 32u) active &= (1u << lim) - 1u;
        return active != 0u;
    }
    if (v->splitter_id != 0xFFFFFFFFu) {
        bool more = true;
        for (uint32_t k = (uint32_t)c; more; k += (uint32_t)nch) {
            SplitDest *sd = split_dest(r, v->splitter_id, k, &more);
            if (!sd) continue;
            sdest_ensure_masks(r, sd);
            uint32_t active = ((v->prev_volume != 0.0f) ? sd->prev_mask : 0u) |
                              ((v->volume != 0.0f) ? sd->vol_mask : 0u);
            if (active == 0u) continue;
            Mix *t = find_mix(r, sd->mix);
            if (!t || !t->buf || t->bufs == 0u) continue;
            uint32_t lim = t->bufs < MIXBUF_MAX ? t->bufs : MIXBUF_MAX;
            if (lim < 32u) active &= (1u << lim) - 1u;
            if (active != 0u) return true;
        }
    }
    return false;
}

static int mix_depth(AudioRenderer *r, uint32_t m, int guard) {
    if (m == 0 || guard > 16) return 0;
    Mix *s = &r->mix[m];
    int d = 0;
    if (find_mix(r, s->dest)) d = 1 + mix_depth(r, (uint32_t)s->dest, guard + 1);
    bool more = true;
    for (uint32_t k = 0; more; k++) {
        SplitDest *sd = split_dest(r, s->dest_splitter, k, &more);
        if (sd && find_mix(r, sd->mix) && sd->mix != (int32_t)m) {
            int x = 1 + mix_depth(r, (uint32_t)sd->mix, guard + 1);
            if (x > d) d = x;
        }
    }
    return d ? d : 1;
}

static inline bool mix_has_biquad_tail(const AudioRenderer *r, const Mix *ms) {
    for (uint32_t k = 0; k < ms->fx_count; k++) {
        const Effect *fx = &r->fx[ms->fx_idxs[k]];
        if (fx->type == 6u && fx->enabled) {
            uint32_t ch = fx->ch > 6u ? 6u : fx->ch;
            for (uint32_t c = 0; c < ch; c++) {
                if (fx->bq_s[c][0] != 0.0f || fx->bq_s[c][1] != 0.0f) return true;
            }
        }
    }
    return false;
}

static void effect_copy_bypass(AudioRenderer *r, const Effect *fx, Mix *ms, uint32_t N) {
    uint32_t ch = fx->ch;
    if (ch == 0u || ch > MIXBUF_MAX) return;
    bool any_diff = false;
    for (uint32_t c = 0; c < ch; c++) {
        if (fx->in[c] < ms->bufs && fx->out[c] < ms->bufs && fx->in[c] != fx->out[c]) {
            any_diff = true;
            break;
        }
    }
    if (!any_diff || !r->fx_tmp) return;
    uint32_t in_mask = ms->active_mask;
    for (uint32_t c = 0; c < ch; c++) {
        uint8_t ib = fx->in[c], ob = fx->out[c];
        if (ib < ms->bufs && ob < ms->bufs && (in_mask & (1u << ib))) {
            memcpy(r->fx_tmp + c * N, ms->buf + (uint32_t)ib * N, N * sizeof(float));
        }
    }
    for (uint32_t c = 0; c < ch; c++) {
        uint8_t ib = fx->in[c], ob = fx->out[c];
        if (ib < ms->bufs && ob < ms->bufs) {
            if (in_mask & (1u << ib)) {
                memcpy(ms->buf + (uint32_t)ob * N, r->fx_tmp + c * N, N * sizeof(float));
                ms->active_mask |= (1u << ob);
            } else {
                ms->active_mask &= ~(1u << ob);
            }
        }
    }
}

#ifdef __WIIU__
typedef uint32_t __attribute__((may_alias)) aud_u32a;
typedef int32_t  __attribute__((may_alias)) aud_i32a;

// 0-ULP bit-exact Paired-Singles stereo biquad (identical coefficients across 2 channels).
// Uses separate ps_muls0 + ps_add (NO FMA) to match -ffp-contract=off scalar evaluation bit-for-bit.
static void audren_biquad_stereo_ps(
    float *dst0, float *dst1, const float *src0, const float *src1, uint32_t N,
    float b0, float b1, float b2, float a1, float a2,
    float *ps0_0, float *ps1_0, float *ps0_1, float *ps1_1) {
    uint32_t i = 0u;
    float s0_0 = *ps0_0, s1_0 = *ps1_0;
    float s0_1 = *ps0_1, s1_1 = *ps1_1;
    if ((((uintptr_t)src0 | (uintptr_t)src1 | (uintptr_t)dst0 | (uintptr_t)dst1) & 7u) == 0u &&
        N >= 2u) {
        uint32_t pairs = N >> 1;
        float __attribute__((aligned(8))) st[4] = { s0_0, s0_1, s1_0, s1_1 };
        const float *p_s0 = src0, *p_s1 = src1;
        float *p_d0 = dst0, *p_d1 = dst1;
        double vs0, vs1, xl, xr, x1, y0, y1;
        __asm__ volatile(
            "psq_l      %[vs0], 0(%[st]), 0, 0\n\t"
            "psq_l      %[vs1], 8(%[st]), 0, 0\n\t"
            "mtctr      %[cnt]\n\t"
            "1:\n\t"
            "psq_l      %[xl], 0(%[s0]), 0, 0\n\t"
            "psq_l      %[xr], 0(%[s1]), 0, 0\n\t"
            "ps_merge11 %[x1], %[xl], %[xr]\n\t"
            "ps_merge00 %[xl], %[xl], %[xr]\n\t"
            "ps_muls0   %[xr], %[xl], %[vb0]\n\t"
            "ps_add     %[y0], %[xr], %[vs0]\n\t"
            "ps_muls0   %[xr], %[xl], %[vb1]\n\t"
            "ps_muls0   %[y1], %[y0], %[va1]\n\t"
            "ps_add     %[xr], %[xr], %[y1]\n\t"
            "ps_add     %[vs0], %[xr], %[vs1]\n\t"
            "ps_muls0   %[xl], %[xl], %[vb2]\n\t"
            "ps_muls0   %[xr], %[y0], %[va2]\n\t"
            "ps_add     %[vs1], %[xl], %[xr]\n\t"
            "ps_muls0   %[xl], %[x1], %[vb0]\n\t"
            "ps_add     %[y1], %[xl], %[vs0]\n\t"
            "ps_muls0   %[xl], %[x1], %[vb1]\n\t"
            "ps_muls0   %[xr], %[y1], %[va1]\n\t"
            "ps_add     %[xl], %[xl], %[xr]\n\t"
            "ps_add     %[vs0], %[xl], %[vs1]\n\t"
            "ps_muls0   %[xl], %[x1], %[vb2]\n\t"
            "ps_muls0   %[xr], %[y1], %[va2]\n\t"
            "ps_add     %[vs1], %[xl], %[xr]\n\t"
            "ps_merge00 %[xl], %[y0], %[y1]\n\t"
            "ps_merge11 %[xr], %[y0], %[y1]\n\t"
            "psq_st     %[xl], 0(%[d0]), 0, 0\n\t"
            "psq_st     %[xr], 0(%[d1]), 0, 0\n\t"
            "addi       %[s0], %[s0], 8\n\t"
            "addi       %[s1], %[s1], 8\n\t"
            "addi       %[d0], %[d0], 8\n\t"
            "addi       %[d1], %[d1], 8\n\t"
            "bdnz       1b\n\t"
            "psq_st     %[vs0], 0(%[st]), 0, 0\n\t"
            "psq_st     %[vs1], 8(%[st]), 0, 0\n\t"
            : [s0] "+b"(p_s0), [s1] "+b"(p_s1), [d0] "+b"(p_d0), [d1] "+b"(p_d1),
              [vs0] "=&f"(vs0), [vs1] "=&f"(vs1), [xl] "=&f"(xl), [xr] "=&f"(xr),
              [x1] "=&f"(x1), [y0] "=&f"(y0), [y1] "=&f"(y1),
              "+m"(st)
            : [cnt] "r"(pairs), [st] "b"(st),
              [vb0] "f"(b0), [vb1] "f"(b1), [vb2] "f"(b2), [va1] "f"(a1), [va2] "f"(a2)
            : "ctr", "memory"
        );
        s0_0 = st[0]; s0_1 = st[1];
        s1_0 = st[2]; s1_1 = st[3];
        i = pairs << 1;
    }
    for (; i < N; i++) {
        float x0 = src0[i];
        float y0 = x0 * b0 + s0_0;
        s0_0 = x0 * b1 + y0 * a1 + s1_0;
        s1_0 = x0 * b2 + y0 * a2;
        dst0[i] = y0;

        float x1 = src1[i];
        float y1 = x1 * b0 + s0_1;
        s0_1 = x1 * b1 + y1 * a1 + s1_1;
        s1_1 = x1 * b2 + y1 * a2;
        dst1[i] = y1;
    }
    *ps0_0 = s0_0; *ps1_0 = s1_0;
    *ps0_1 = s0_1; *ps1_1 = s1_1;
}

// 0-ULP bit-exact Paired-Singles pipelined 2-stage cascaded mono biquad (PS0=stage 0, PS1=stage 1).
// Runs both cascaded filters in one memory pass using separate ps_mul + ps_add (NO FMA).
static void audren_biquad_cascade2_ps(
    float *smp, uint32_t N,
    float b0_0, float b1_0, float b2_0, float a1_0, float a2_0,
    float b0_1, float b1_1, float b2_1, float a1_1, float a2_1,
    float *ps0_0, float *ps1_0, float *ps0_1, float *ps1_1) {
    if (N == 0u) return;
    float s0_0 = *ps0_0, s1_0 = *ps1_0;
    float s0_1 = *ps0_1, s1_1 = *ps1_1;

    // Prologue: sample 0 through stage 0
    float in0 = smp[0];
    float y0 = in0 * b0_0 + s0_0;
    s0_0 = in0 * b1_0 + y0 * a1_0 + s1_0;
    s1_0 = in0 * b2_0 + y0 * a2_0;

    if (N > 1u) {
        float __attribute__((aligned(8))) st[16] = {
            b0_0, b0_1,
            b1_0, b1_1,
            b2_0, b2_1,
            a1_0, a1_1,
            a2_0, a2_1,
            s0_0, s0_1,
            s1_0, s1_1,
            y0,   0.0f
        };
        float *p = smp + 1u;
        uint32_t cnt = N - 1u;
        double vb0, vb1, vb2, va1, va2, vs0, vs1, vy, vx, t0, t1;
        __asm__ volatile(
            "psq_l      %[vb0], 0(%[st]), 0, 0\n\t"
            "psq_l      %[vb1], 8(%[st]), 0, 0\n\t"
            "psq_l      %[vb2], 16(%[st]), 0, 0\n\t"
            "psq_l      %[va1], 24(%[st]), 0, 0\n\t"
            "psq_l      %[va2], 32(%[st]), 0, 0\n\t"
            "psq_l      %[vs0], 40(%[st]), 0, 0\n\t"
            "psq_l      %[vs1], 48(%[st]), 0, 0\n\t"
            "psq_l      %[vy],  56(%[st]), 0, 0\n\t"
            "mtctr      %[cnt]\n\t"
            "1:\n\t"
            "psq_l      %[t0], 0(%[p]), 1, 0\n\t"
            "ps_merge00 %[vx], %[t0], %[vy]\n\t"
            "ps_mul     %[t0], %[vx], %[vb0]\n\t"
            "ps_add     %[vy], %[t0], %[vs0]\n\t"
            "ps_mul     %[t0], %[vx], %[vb1]\n\t"
            "ps_mul     %[t1], %[vy], %[va1]\n\t"
            "ps_add     %[t0], %[t0], %[t1]\n\t"
            "ps_add     %[vs0], %[t0], %[vs1]\n\t"
            "ps_mul     %[t0], %[vx], %[vb2]\n\t"
            "ps_mul     %[t1], %[vy], %[va2]\n\t"
            "ps_add     %[vs1], %[t0], %[t1]\n\t"
            "ps_merge11 %[t0], %[vy], %[vy]\n\t"
            "psq_st     %[t0], -4(%[p]), 1, 0\n\t"
            "addi       %[p], %[p], 4\n\t"
            "bdnz       1b\n\t"
            "psq_st     %[vs0], 40(%[st]), 0, 0\n\t"
            "psq_st     %[vs1], 48(%[st]), 0, 0\n\t"
            "psq_st     %[vy],  56(%[st]), 0, 0\n\t"
            : [p] "+b"(p),
              [vb0] "=&f"(vb0), [vb1] "=&f"(vb1), [vb2] "=&f"(vb2),
              [va1] "=&f"(va1), [va2] "=&f"(va2),
              [vs0] "=&f"(vs0), [vs1] "=&f"(vs1),
              [vy] "=&f"(vy), [vx] "=&f"(vx), [t0] "=&f"(t0), [t1] "=&f"(t1),
              "+m"(st)
            : [cnt] "r"(cnt), [st] "b"(st)
            : "ctr", "memory"
        );
        s0_0 = st[10]; s0_1 = st[11];
        s1_0 = st[12]; s1_1 = st[13];
        y0   = st[14];
    }

    // Epilogue: sample N-1 through stage 1
    float o1 = y0 * b0_1 + s0_1;
    s0_1 = y0 * b1_1 + o1 * a1_1 + s1_1;
    s1_1 = y0 * b2_1 + o1 * a2_1;
    smp[N - 1u] = o1;

    *ps0_0 = s0_0; *ps1_0 = s1_0;
    *ps0_1 = s0_1; *ps1_1 = s1_1;
}

// 0-ULP bit-exact int16_t -> float conversion using batched IEEE-754 bias + Paired-Singles ps_sub.
// Touches ZERO GQR registers (100% identical on real Wii U and Cemu) and eliminates PPC750CL stw->lfd stalls.
static void audren_s16_to_f32_ps(float *dst, const int16_t *src, uint32_t N) {
    if (N == 0u) return;
    static const float __attribute__((aligned(8))) k_bias[2] = { 12615680.0f, 12615680.0f };
    aud_u32a *du = (aud_u32a *)dst;
    uint32_t i = 0u;
    for (; i + 4u <= N; i += 4u) {
        uint32_t a0 = (uint32_t)(uint16_t)src[i + 0u];
        uint32_t a1 = (uint32_t)(uint16_t)src[i + 1u];
        uint32_t a2 = (uint32_t)(uint16_t)src[i + 2u];
        uint32_t a3 = (uint32_t)(uint16_t)src[i + 3u];
        du[i + 0u] = 0x4B400000u | (a0 ^ 0x8000u);
        du[i + 1u] = 0x4B400000u | (a1 ^ 0x8000u);
        du[i + 2u] = 0x4B400000u | (a2 ^ 0x8000u);
        du[i + 3u] = 0x4B400000u | (a3 ^ 0x8000u);
    }
    for (; i < N; i++) {
        du[i] = 0x4B400000u | ((uint32_t)(uint16_t)src[i] ^ 0x8000u);
    }

    float *p = dst;
    if ((((uintptr_t)dst) & 7u) != 0u || N < 2u) {
        double vb, v0;
        __asm__ volatile(
            "psq_l  %[vb], 0(%[bp]), 1, 0\n\t"
            "mtctr  %[cnt]\n\t"
            "1:\n\t"
            "psq_l  %[v0], 0(%[p]), 1, 0\n\t"
            "ps_sub %[v0], %[v0], %[vb]\n\t"
            "psq_st %[v0], 0(%[p]), 1, 0\n\t"
            "addi   %[p], %[p], 4\n\t"
            "bdnz   1b\n\t"
            : [p] "+b"(p), [vb] "=&f"(vb), [v0] "=&f"(v0)
            : [cnt] "r"(N), [bp] "b"(k_bias), "m"(k_bias)
            : "ctr", "memory"
        );
        return;
    }

    uint32_t n_even = N & ~1u;
    uint32_t octs = n_even >> 3;
    if (octs > 0u) {
        double vb, v0, v1, v2, v3;
        __asm__ volatile(
            "psq_l  %[vb], 0(%[bp]), 0, 0\n\t"
            "mtctr  %[cnt]\n\t"
            "1:\n\t"
            "psq_l  %[v0], 0(%[p]), 0, 0\n\t"
            "psq_l  %[v1], 8(%[p]), 0, 0\n\t"
            "psq_l  %[v2], 16(%[p]), 0, 0\n\t"
            "psq_l  %[v3], 24(%[p]), 0, 0\n\t"
            "ps_sub %[v0], %[v0], %[vb]\n\t"
            "ps_sub %[v1], %[v1], %[vb]\n\t"
            "ps_sub %[v2], %[v2], %[vb]\n\t"
            "ps_sub %[v3], %[v3], %[vb]\n\t"
            "psq_st %[v0], 0(%[p]), 0, 0\n\t"
            "psq_st %[v1], 8(%[p]), 0, 0\n\t"
            "psq_st %[v2], 16(%[p]), 0, 0\n\t"
            "psq_st %[v3], 24(%[p]), 0, 0\n\t"
            "addi   %[p], %[p], 32\n\t"
            "bdnz   1b\n\t"
            : [p] "+b"(p), [vb] "=&f"(vb), [v0] "=&f"(v0), [v1] "=&f"(v1),
              [v2] "=&f"(v2), [v3] "=&f"(v3)
            : [cnt] "r"(octs), [bp] "b"(k_bias), "m"(k_bias)
            : "ctr", "memory"
        );
    }
    uint32_t rem_pairs = (n_even & 6u) >> 1;
    if (rem_pairs > 0u) {
        double vb, v0;
        __asm__ volatile(
            "psq_l  %[vb], 0(%[bp]), 0, 0\n\t"
            "mtctr  %[cnt]\n\t"
            "1:\n\t"
            "psq_l  %[v0], 0(%[p]), 0, 0\n\t"
            "ps_sub %[v0], %[v0], %[vb]\n\t"
            "psq_st %[v0], 0(%[p]), 0, 0\n\t"
            "addi   %[p], %[p], 8\n\t"
            "bdnz   1b\n\t"
            : [p] "+b"(p), [vb] "=&f"(vb), [v0] "=&f"(v0)
            : [cnt] "r"(rem_pairs), [bp] "b"(k_bias), "m"(k_bias)
            : "ctr", "memory"
        );
    }
    if (n_even < N) {
        double vb, v0;
        __asm__ volatile(
            "psq_l  %[vb], 0(%[bp]), 1, 0\n\t"
            "psq_l  %[v0], 0(%[p]), 1, 0\n\t"
            "ps_sub %[v0], %[v0], %[vb]\n\t"
            "psq_st %[v0], 0(%[p]), 1, 0\n\t"
            : [vb] "=&f"(vb), [v0] "=&f"(v0)
            : [p] "b"(p), [bp] "b"(k_bias), "m"(k_bias)
            : "memory"
        );
    }
}

#if defined(ESPRESSO)
// 0-ULP bit-exact Q16 fraction (0..65535) -> [0.0f, 65535/65536] via IEEE-754 exponent 2^7=128.0f
// (mantissa bit 0 has weight 2^(7-23) = 2^-16 = 1/65536, avoiding xoris/stw/lfd and fmuls).
static inline float audren_u16_frac_to_f32(uint32_t frac16) {
    union { uint32_t u; float f; } u;
    u.u = 0x43000000u | (frac16 & 0xFFFFu);
    return u.f - 128.0f;
}

// 0-ULP bit-exact Paired-Singles 16.16 linear resampler for PPC750CL (Espresso):
//   - Pre-converts tmp[1..n_src] via stall-free audren_s16_to_f32_ps into 16B-aligned fsrc.
//   - Pass 1 batches 0x43000000 | (p16 & 0xFFFF) into 16B-aligned frac_buf (0 LSU store-to-load stalls!).
//   - Pass 2 computes 4 samples/iter (2 PS pairs) via psq_lx + ps_merge + ps_sub + ps_madd (0-ULP exact
//     because y1, y2-y1, and frac are exact float32s and ps_madd performs single-rounded FMA!).
//   - Returns exact final phase fraction (end16 & 0xFFFF) / 65536.0f stall-free from frac_buf[N].
static float audren_resample_linear_ps(
    float *smp, const int16_t *tmp, float *fsrc, float *frac_buf,
    uint32_t N, uint32_t pos16, uint32_t step16, uint32_t end16, int k_max) {
    if (N == 0u) return audren_u16_frac_to_f32(end16);
    uint32_t max_k = (pos16 + step16 * (N - 1u)) >> 16;
    bool no_clamp = (max_k <= (uint32_t)k_max);
    uint32_t n_src = (no_clamp ? max_k : (uint32_t)k_max) + 2u;

    audren_s16_to_f32_ps(fsrc, tmp + 1, n_src);

    // Pass 1 (integer): batch IEEE-754 biased Q16 fractions into L1D-hot frac_buf[0..N]
    aud_u32a *fu = (aud_u32a *)frac_buf;
    uint32_t p = pos16;
    uint32_t i = 0u;
    for (; i + 4u <= N; i += 4u) {
        fu[i + 0u] = 0x43000000u | (p & 0xFFFFu); p += step16;
        fu[i + 1u] = 0x43000000u | (p & 0xFFFFu); p += step16;
        fu[i + 2u] = 0x43000000u | (p & 0xFFFFu); p += step16;
        fu[i + 3u] = 0x43000000u | (p & 0xFFFFu); p += step16;
    }
    for (; i < N; i++, p += step16) {
        fu[i] = 0x43000000u | (p & 0xFFFFu);
    }
    fu[N] = 0x43000000u | (end16 & 0xFFFFu);

    // Pass 2 (Paired-Singles FPU): zero live ps1 outside asm, zero xoris/stw/lfd!
    if (no_clamp && (((uintptr_t)smp) & 7u) == 0u) {
        static const float __attribute__((aligned(8))) k_128[2] = { 128.0f, 128.0f };
        uint32_t p16 = pos16;
        const float *fp = frac_buf;
        float *out = smp;
        uint32_t quads = N >> 2;
        if (quads > 0u) {
            uint32_t o0, o1;
            double v128, ya0, yb0, vf0, vy10, vy20, ya1, yb1, vf1, vy11, vy21;
            __asm__ volatile(
                "psq_l      %[v128], 0(%[c128]), 0, 0\n\t"
                "mtctr      %[cnt]\n\t"
                "1:\n\t"
                "rlwinm     %[o0], %[p16], 18, 14, 29\n\t"
                "add        %[p16], %[p16], %[step]\n\t"
                "psq_lx     %[ya0], %[fsrc], %[o0], 0, 0\n\t"
                "rlwinm     %[o1], %[p16], 18, 14, 29\n\t"
                "add        %[p16], %[p16], %[step]\n\t"
                "psq_lx     %[yb0], %[fsrc], %[o1], 0, 0\n\t"
                "psq_l      %[vf0], 0(%[fp]), 0, 0\n\t"
                "rlwinm     %[o0], %[p16], 18, 14, 29\n\t"
                "add        %[p16], %[p16], %[step]\n\t"
                "psq_lx     %[ya1], %[fsrc], %[o0], 0, 0\n\t"
                "rlwinm     %[o1], %[p16], 18, 14, 29\n\t"
                "add        %[p16], %[p16], %[step]\n\t"
                "psq_lx     %[yb1], %[fsrc], %[o1], 0, 0\n\t"
                "psq_l      %[vf1], 8(%[fp]), 0, 0\n\t"
                "ps_merge00 %[vy10], %[ya0],  %[yb0]\n\t"
                "ps_merge11 %[vy20], %[ya0],  %[yb0]\n\t"
                "ps_merge00 %[vy11], %[ya1],  %[yb1]\n\t"
                "ps_merge11 %[vy21], %[ya1],  %[yb1]\n\t"
                "ps_sub     %[vf0],  %[vf0],  %[v128]\n\t"
                "ps_sub     %[vf1],  %[vf1],  %[v128]\n\t"
                "ps_sub     %[vy20], %[vy20], %[vy10]\n\t"
                "ps_sub     %[vy21], %[vy21], %[vy11]\n\t"
                "addi       %[fp],   %[fp],   16\n\t"
                "ps_madd    %[vf0],  %[vf0],  %[vy20], %[vy10]\n\t"
                "ps_madd    %[vf1],  %[vf1],  %[vy21], %[vy11]\n\t"
                "psq_st     %[vf0],  0(%[out]), 0, 0\n\t"
                "psq_st     %[vf1],  8(%[out]), 0, 0\n\t"
                "addi       %[out],  %[out],  16\n\t"
                "bdnz       1b\n\t"
                : [p16] "+r"(p16), [fp] "+b"(fp), [out] "+b"(out),
                  [o0] "=&r"(o0), [o1] "=&r"(o1),
                  [v128] "=&f"(v128),
                  [ya0] "=&f"(ya0), [yb0] "=&f"(yb0), [vf0] "=&f"(vf0),
                  [vy10] "=&f"(vy10), [vy20] "=&f"(vy20),
                  [ya1] "=&f"(ya1), [yb1] "=&f"(yb1), [vf1] "=&f"(vf1),
                  [vy11] "=&f"(vy11), [vy21] "=&f"(vy21)
                : [cnt] "r"(quads), [step] "r"(step16), [fsrc] "b"(fsrc),
                  [c128] "b"(k_128), "m"(k_128)
                : "ctr", "memory"
            );
        }
        if ((N & 2u) != 0u) {
            uint32_t o0, o1;
            double v128, ya0, yb0, vf0, vy10, vy20;
            __asm__ volatile(
                "psq_l      %[v128], 0(%[c128]), 0, 0\n\t"
                "rlwinm     %[o0], %[p16], 18, 14, 29\n\t"
                "add        %[p16], %[p16], %[step]\n\t"
                "psq_lx     %[ya0], %[fsrc], %[o0], 0, 0\n\t"
                "rlwinm     %[o1], %[p16], 18, 14, 29\n\t"
                "add        %[p16], %[p16], %[step]\n\t"
                "psq_lx     %[yb0], %[fsrc], %[o1], 0, 0\n\t"
                "psq_l      %[vf0], 0(%[fp]), 0, 0\n\t"
                "ps_merge00 %[vy10], %[ya0],  %[yb0]\n\t"
                "ps_merge11 %[vy20], %[ya0],  %[yb0]\n\t"
                "ps_sub     %[vf0],  %[vf0],  %[v128]\n\t"
                "ps_sub     %[vy20], %[vy20], %[vy10]\n\t"
                "ps_madd    %[vf0],  %[vf0],  %[vy20], %[vy10]\n\t"
                "psq_st     %[vf0],  0(%[out]), 0, 0\n\t"
                "addi       %[fp],   %[fp],   8\n\t"
                "addi       %[out],  %[out],  8\n\t"
                : [p16] "+r"(p16), [fp] "+b"(fp), [out] "+b"(out),
                  [o0] "=&r"(o0), [o1] "=&r"(o1),
                  [v128] "=&f"(v128),
                  [ya0] "=&f"(ya0), [yb0] "=&f"(yb0), [vf0] "=&f"(vf0),
                  [vy10] "=&f"(vy10), [vy20] "=&f"(vy20)
                : [step] "r"(step16), [fsrc] "b"(fsrc),
                  [c128] "b"(k_128), "m"(k_128)
                : "memory"
            );
        }
        if ((N & 1u) != 0u) {
            uint32_t k = p16 >> 16;
            float f = *fp - 128.0f;
            float y1 = fsrc[k];
            float diff = fsrc[k + 1u] - y1;
            *out = y1 + f * diff;
        }
    } else {
        uint32_t p16 = pos16;
        for (uint32_t j = 0u; j < N; j++, p16 += step16) {
            int k = (int)(p16 >> 16);
            if (k > k_max) k = k_max;
            float f = frac_buf[j] - 128.0f;
            float y1 = fsrc[k];
            float diff = fsrc[k + 1] - y1;
            smp[j] = y1 + f * diff;
        }
    }
    return frac_buf[N] - 128.0f;
}
#endif

// Single-pass stereo float->int16_t scale + branchless ps_sel clamp + exact peak tracking.
// Uses caller's scratch staging buffer (stage_l/stage_r, each >= N int32s) with stfiwx so
// integer compaction reads completely stall-free after the FPU pass finishes.
static int32_t audren_clamp_stereo_ps(
    int16_t *out_l, int16_t *out_r,
    const float *p0, const float *p1, uint32_t N, float vol,
    aud_i32a *stage_l, aud_i32a *stage_r) {
    uint32_t i = 0u;
    int32_t peak = 0;
    if ((((uintptr_t)p0 | (uintptr_t)p1) & 7u) == 0u && N >= 2u) {
        uint32_t pairs = N >> 1;
        uint32_t n_even = pairs << 1;
        float __attribute__((aligned(8))) cst[6] = {
            -32768.0f, -32768.0f,
             32767.0f,  32767.0f,
                 0.0f,      0.0f
        };
        const float *s0 = p0, *s1 = p1;
        aud_i32a *dl = stage_l, *dr = stage_r;
        uint32_t c4 = 4u;
        double vlo, vhi, vpeak, vl, vr, t0, t1, f0, f1;
        __asm__ volatile(
            "psq_l      %[vlo], 0(%[cst]), 0, 0\n\t"
            "psq_l      %[vhi], 8(%[cst]), 0, 0\n\t"
            "psq_l      %[vpeak], 16(%[cst]), 0, 0\n\t"
            "mtctr      %[cnt]\n\t"
            "1:\n\t"
            "psq_l      %[vl], 0(%[s0]), 0, 0\n\t"
            "psq_l      %[vr], 0(%[s1]), 0, 0\n\t"
            "ps_muls0   %[vl], %[vl], %[vol]\n\t"
            "ps_muls0   %[vr], %[vr], %[vol]\n\t"
            "ps_sub     %[t0], %[vl], %[vlo]\n\t"
            "ps_sel     %[vl], %[t0], %[vl], %[vlo]\n\t"
            "ps_sub     %[t0], %[vhi], %[vl]\n\t"
            "ps_sel     %[vl], %[t0], %[vl], %[vhi]\n\t"
            "ps_sub     %[t1], %[vr], %[vlo]\n\t"
            "ps_sel     %[vr], %[t1], %[vr], %[vlo]\n\t"
            "ps_sub     %[t1], %[vhi], %[vr]\n\t"
            "ps_sel     %[vr], %[t1], %[vr], %[vhi]\n\t"
            "ps_abs     %[t0], %[vl]\n\t"
            "ps_abs     %[t1], %[vr]\n\t"
            "ps_sub     %[f0], %[t0], %[vpeak]\n\t"
            "ps_sel     %[vpeak], %[f0], %[t0], %[vpeak]\n\t"
            "ps_sub     %[f1], %[t1], %[vpeak]\n\t"
            "ps_sel     %[vpeak], %[f1], %[t1], %[vpeak]\n\t"
            "ps_merge11 %[t0], %[vl], %[vl]\n\t"
            "ps_merge11 %[t1], %[vr], %[vr]\n\t"
            "fctiwz     %[f0], %[vl]\n\t"
            "fctiwz     %[f1], %[t0]\n\t"
            "stfiwx     %[f0], 0, %[dl]\n\t"
            "stfiwx     %[f1], %[dl], %[c4]\n\t"
            "fctiwz     %[f0], %[vr]\n\t"
            "fctiwz     %[f1], %[t1]\n\t"
            "stfiwx     %[f0], 0, %[dr]\n\t"
            "stfiwx     %[f1], %[dr], %[c4]\n\t"
            "addi       %[s0], %[s0], 8\n\t"
            "addi       %[s1], %[s1], 8\n\t"
            "addi       %[dl], %[dl], 8\n\t"
            "addi       %[dr], %[dr], 8\n\t"
            "bdnz       1b\n\t"
            "psq_st     %[vpeak], 16(%[cst]), 0, 0\n\t"
            : [s0] "+b"(s0), [s1] "+b"(s1), [dl] "+b"(dl), [dr] "+b"(dr),
              [vlo] "=&f"(vlo), [vhi] "=&f"(vhi), [vpeak] "=&f"(vpeak),
              [vl] "=&f"(vl), [vr] "=&f"(vr), [t0] "=&f"(t0), [t1] "=&f"(t1),
              [f0] "=&f"(f0), [f1] "=&f"(f1),
              "+m"(cst)
            : [cnt] "r"(pairs), [cst] "b"(cst), [vol] "f"(vol), [c4] "r"(c4)
            : "ctr", "memory"
        );
        float fp = cst[4] > cst[5] ? cst[4] : cst[5];
        peak = (int32_t)fp;
        uint32_t j = 0u;
        for (; j + 4u <= n_even; j += 4u) {
            out_l[j + 0u] = (int16_t)stage_l[j + 0u];
            out_l[j + 1u] = (int16_t)stage_l[j + 1u];
            out_l[j + 2u] = (int16_t)stage_l[j + 2u];
            out_l[j + 3u] = (int16_t)stage_l[j + 3u];
            out_r[j + 0u] = (int16_t)stage_r[j + 0u];
            out_r[j + 1u] = (int16_t)stage_r[j + 1u];
            out_r[j + 2u] = (int16_t)stage_r[j + 2u];
            out_r[j + 3u] = (int16_t)stage_r[j + 3u];
        }
        for (; j < n_even; j++) {
            out_l[j] = (int16_t)stage_l[j];
            out_r[j] = (int16_t)stage_r[j];
        }
        i = n_even;
    }
    for (; i < N; i++) {
        int16_t sl = (int16_t)clampf_val(p0[i] * vol, -32768.0f, 32767.0f);
        int16_t sr = (int16_t)clampf_val(p1[i] * vol, -32768.0f, 32767.0f);
        out_l[i] = sl;
        out_r[i] = sr;
        int32_t al = sl < 0 ? -(int32_t)sl : (int32_t)sl;
        int32_t ar = sr < 0 ? -(int32_t)sr : (int32_t)sr;
        if (al > peak) peak = al;
        if (ar > peak) peak = ar;
    }
    return peak;
}
#endif

static void apply_effects(AudioRenderer *r, Mix *ms) {
    if (!ms || !ms->buf || ms->bufs == 0u || ms->fx_count == 0u) return;
    uint32_t N = r->sample_count > 1024u ? 1024u : r->sample_count;
    if (N == 0u) return;

    for (uint32_t k = 0; k < ms->fx_count; k++) {
        Effect *fx = &r->fx[ms->fx_idxs[k]];
        if (fx->type == 2u) { // Aux: zero send/return info headers and bypass in->out
            if (audio_guest_range_ok(fx->send_info, 0x50ull)) {
                g_st32(fx->send_info + 0x40ull, 0u);
                g_st32(fx->send_info + 0x44ull, 0u);
                g_st32(fx->send_info + 0x4Cull, 0u);
            }
            if (audio_guest_range_ok(fx->return_info, 0x50ull)) {
                g_st32(fx->return_info + 0x40ull, 0u);
                g_st32(fx->return_info + 0x44ull, 0u);
                g_st32(fx->return_info + 0x4Cull, 0u);
            }
            effect_copy_bypass(r, fx, ms, N);
        } else if (fx->type == 3u || fx->type == 4u || fx->type == 5u) { // Delay, Reverb, I3dl2Reverb
            effect_copy_bypass(r, fx, ms, N);
        } else if (fx->type == 6u) { // BiquadFilter
            if (!fx->enabled) {
                effect_copy_bypass(r, fx, ms, N);
            } else if (fx->ch > 0u) {
                uint32_t ch = fx->ch > 6u ? 6u : fx->ch;
                float b0 = fx->bq_b[0], b1 = fx->bq_b[1], b2 = fx->bq_b[2];
                float a1 = fx->bq_a[0], a2 = fx->bq_a[1];
                bool is_identity = (b0 == 1.0f && b1 == 0.0f && b2 == 0.0f && a1 == 0.0f && a2 == 0.0f);
                if (is_identity) {
                    bool all_zero_state = true;
                    for (uint32_t c = 0; c < ch; c++) {
                        if (fx->bq_s[c][0] != 0.0f || fx->bq_s[c][1] != 0.0f) {
                            all_zero_state = false;
                            break;
                        }
                    }
                    if (all_zero_state) {
                        effect_copy_bypass(r, fx, ms, N);
                        continue;
                    }
                }
                uint32_t in_mask = ms->active_mask;
                bool need_tmp = false;
                uint32_t seen = 0u;
                for (uint32_t c = 0; c < ch; c++) {
                    uint8_t ib = fx->in[c], ob = fx->out[c];
                    if (ib >= ms->bufs || ob >= ms->bufs) continue;
                    if (ib != ob || (seen & (1u << ib))) {
                        need_tmp = true;
                        break;
                    }
                    seen |= (1u << ib);
                }
                if (need_tmp) {
                    if (!r->fx_tmp) continue;
                    for (uint32_t c = 0; c < ch; c++) {
                        uint8_t ib = fx->in[c], ob = fx->out[c];
                        if (ib < ms->bufs && ob < ms->bufs && (in_mask & (1u << ib))) {
                            memcpy(r->fx_tmp + c * N, ms->buf + (uint32_t)ib * N, N * sizeof(float));
                        }
                    }
                }
                for (uint32_t c = 0; c < ch; c++) {
                    uint8_t ib = fx->in[c], ob = fx->out[c];
                    if (ib >= ms->bufs || ob >= ms->bufs) continue;
                    bool in_active = (in_mask & (1u << ib)) != 0u;
                    float s0 = fx->bq_s[c][0];
                    float s1 = fx->bq_s[c][1];
                    if (!in_active && s0 == 0.0f && s1 == 0.0f) {
                        ms->active_mask &= ~(1u << ob);
                        continue;
                    }
                    float *dst = ms->buf + (uint32_t)ob * N;
                    if (is_identity && s0 == 0.0f && s1 == 0.0f) {
                        if (need_tmp) {
                            memcpy(dst, r->fx_tmp + c * N, N * sizeof(float));
                        } else if (ib != ob) {
                            memcpy(dst, ms->buf + (uint32_t)ib * N, N * sizeof(float));
                        }
                        ms->active_mask |= (1u << ob);
                        continue;
                    }
#ifdef __WIIU__
                    if (in_active && c + 1u < ch) {
                        uint8_t ib1 = fx->in[c + 1u], ob1 = fx->out[c + 1u];
                        if (ib1 < ms->bufs && ob1 < ms->bufs && ob1 != ob &&
                            (in_mask & (1u << ib1)) != 0u) {
                            float s0_1 = fx->bq_s[c + 1u][0];
                            float s1_1 = fx->bq_s[c + 1u][1];
                            if (!(is_identity && s0_1 == 0.0f && s1_1 == 0.0f)) {
                                const float *src0 = need_tmp ? (r->fx_tmp + c * N) : (ms->buf + (uint32_t)ib * N);
                                const float *src1 = need_tmp ? (r->fx_tmp + (c + 1u) * N) : (ms->buf + (uint32_t)ib1 * N);
                                float *dst1 = ms->buf + (uint32_t)ob1 * N;
                                audren_biquad_stereo_ps(dst, dst1, src0, src1, N,
                                                        b0, b1, b2, a1, a2,
                                                        &s0, &s1, &s0_1, &s1_1);
                                if (!isfinite(s0) || !isfinite(s1)) {
                                    s0 = 0.0f; s1 = 0.0f;
                                    for (uint32_t i = 0; i < N; i++) {
                                        if (!isfinite(dst[i])) dst[i] = need_tmp ? src0[i] : 0.0f;
                                    }
                                } else {
                                    if (fabsf(s0) < 1e-20f) s0 = 0.0f;
                                    if (fabsf(s1) < 1e-20f) s1 = 0.0f;
                                }
                                if (!isfinite(s0_1) || !isfinite(s1_1)) {
                                    s0_1 = 0.0f; s1_1 = 0.0f;
                                    for (uint32_t i = 0; i < N; i++) {
                                        if (!isfinite(dst1[i])) dst1[i] = need_tmp ? src1[i] : 0.0f;
                                    }
                                } else {
                                    if (fabsf(s0_1) < 1e-20f) s0_1 = 0.0f;
                                    if (fabsf(s1_1) < 1e-20f) s1_1 = 0.0f;
                                }
                                ms->active_mask |= (1u << ob) | (1u << ob1);
                                fx->bq_s[c][0] = s0;
                                fx->bq_s[c][1] = s1;
                                fx->bq_s[c + 1u][0] = s0_1;
                                fx->bq_s[c + 1u][1] = s1_1;
                                c++;
                                continue;
                            }
                        }
                    }
#endif
                    if (!in_active) {
                        for (uint32_t i = 0; i < N; i++) {
                            float y = s0;
                            s0 = y * a1 + s1;
                            s1 = y * a2;
                            dst[i] = y;
                        }
                        if (!isfinite(s0) || !isfinite(s1)) {
                            s0 = 0.0f;
                            s1 = 0.0f;
                            memset(dst, 0, (size_t)N * sizeof(float));
                        } else {
                            if (fabsf(s0) < 1e-20f) s0 = 0.0f;
                            if (fabsf(s1) < 1e-20f) s1 = 0.0f;
                        }
                    } else {
                        const float *src = need_tmp ? (r->fx_tmp + c * N) : (ms->buf + (uint32_t)ib * N);
                        for (uint32_t i = 0; i < N; i++) {
                            float x = src[i];
                            float y = x * b0 + s0;
                            s0 = x * b1 + y * a1 + s1;
                            s1 = x * b2 + y * a2;
                            dst[i] = y;
                        }
                        if (!isfinite(s0) || !isfinite(s1)) {
                            s0 = 0.0f;
                            s1 = 0.0f;
                            for (uint32_t i = 0; i < N; i++) {
                                if (!isfinite(dst[i])) dst[i] = need_tmp ? src[i] : 0.0f;
                            }
                        } else {
                            if (fabsf(s0) < 1e-20f) s0 = 0.0f;
                            if (fabsf(s1) < 1e-20f) s1 = 0.0f;
                        }
                    }
                    ms->active_mask |= (1u << ob);
                    fx->bq_s[c][0] = s0;
                    fx->bq_s[c][1] = s1;
                }
            }
        } else if (fx->type == 1u) { // BufferMixer
            if (fx->enabled && fx->ch > 0u && ms->active_mask != 0u) {
                uint32_t ch = fx->ch > MIXBUF_MAX ? MIXBUF_MAX : fx->ch;
                uint32_t in_mask = ms->active_mask;
                bool any_work = false;
                bool need_tmp = false;
                uint32_t out_written = 0u;
                for (uint32_t c = 0; c < ch; c++) {
                    uint8_t ib = fx->in[c], ob = fx->out[c];
                    if (fx->bm_vol[c] == 0.0f || ib >= ms->bufs || ob >= ms->bufs) continue;
                    if (!(in_mask & (1u << ib))) continue;
                    any_work = true;
                    if (out_written & (1u << ib)) need_tmp = true;
                    out_written |= (1u << ob);
                }
                if (!any_work) continue;
                if (need_tmp) {
                    if (!r->fx_tmp) continue;
                    for (uint32_t c = 0; c < ch; c++) {
                        uint8_t ib = fx->in[c], ob = fx->out[c];
                        if (fx->bm_vol[c] != 0.0f && ib < ms->bufs && ob < ms->bufs && (in_mask & (1u << ib))) {
                            memcpy(r->fx_tmp + c * N, ms->buf + (uint32_t)ib * N, N * sizeof(float));
                        }
                    }
                }
                for (uint32_t c = 0; c < ch; c++) {
                    float vol = fx->bm_vol[c];
                    uint8_t ib = fx->in[c], ob = fx->out[c];
                    if (vol == 0.0f || ib >= ms->bufs || ob >= ms->bufs) continue;
                    if (!(in_mask & (1u << ib))) continue;
                    const float *src = need_tmp ? (r->fx_tmp + c * N) : (ms->buf + (uint32_t)ib * N);
                    float *dst = ms->buf + (uint32_t)ob * N;
                    uint32_t bit = 1u << ob;
                    if (!(ms->active_mask & bit)) {
                        mix_store_const(dst, src, N, vol);
                        ms->active_mask |= bit;
                    } else {
                        mix_acc_const(dst, src, N, vol);
                    }
                }
            }
        }
    }
}

// Helper: decode + resample + update cs->hist for one voice channel into `smp`.
// Returns true if channel is active and needs biquad + mix_into_masked, false if silent/zero-tail skipped.
static bool audren_voice_decode_chan(
    AudioRenderer *r, Voice *v, int c, int nch, Mix *dst,
    ChanState *cs, ChanRes *cr, int16_t *tmp, float *smp,
    uint32_t N, float ratio, int *out_need, int *out_got) {
    uint32_t step16 = (uint32_t)(ratio * 65536.0f + 0.5f);
    if (step16 == 0u) step16 = 1u;
    uint32_t pos16 = (uint32_t)(cs->fraction * 65536.0f + 0.5f);
    if (pos16 >= 65536u) pos16 = 65535u;
    uint32_t end16 = pos16 + step16 * N;
    int need = (int)(end16 >> 16);
    if (need > 2048) need = 2048;

    // Lossless silent-channel fast path: when BOTH previous & current effective mix gains
    // across all reachable destinations are strictly 0.0f, advance PCM/ADPCM stream state
    // bit-identically while skipping resample, 2x biquad, and mix_into!
    if (!voice_chan_has_nonzero_gain(r, v, c, nch, dst, cr)) {
        int got;
        if (v->fmt == 2 || v->fmt == 3) {
            got = advance_voice_pcm_silent(v, c, cs, tmp, need);
        } else if (!cs->valid[cs->wb_index]) {
            got = 0;
            int hist_start = (need > HIST_LEN) ? (need - HIST_LEN) : 0;
            memcpy(tmp, cs->hist, sizeof cs->hist);
            if (need > hist_start) {
                memset(tmp + HIST_LEN + hist_start, 0, (size_t)(need - hist_start) * sizeof(int16_t));
            }
            memcpy(cs->hist, tmp + need, sizeof cs->hist);
        } else {
            memcpy(tmp, cs->hist, sizeof cs->hist);
            got = decode_voice_samples(v, c, cs, tmp + HIST_LEN, need);
            if (got < need) memset(tmp + HIST_LEN + got, 0, (size_t)(need - got) * 2u);
            memcpy(cs->hist, tmp + need, sizeof cs->hist);
        }
        if (step16 == 65536u && pos16 == 0u && need >= (int)N) {
            cs->fraction = 0.0f;
        } else {
#if defined(__WIIU__) && defined(ESPRESSO)
            cs->fraction = audren_u16_frac_to_f32(end16);
#else
            cs->fraction = (float)(end16 & 0xFFFFu) * (1.0f / 65536.0f);
#endif
        }
        // Zero-safe biquad settle: both prev and cur gains are 0.0f so any future unmute
        // ramps smoothly from 0.0f at i=0 with zero stale biquad transient.
        memset(cs->bq, 0, sizeof cs->bq);
        if (got > 0) {
            cs->tail_samples = (cs->hist[1] != 0 || cs->hist[2] != 0 || cs->hist[3] != 0) ? HIST_LEN : 0u;
            cs->tail_bq_frames = 0u;
        } else {
            if (cs->hist[1] == 0 && cs->hist[2] == 0 && cs->hist[3] == 0) {
                cs->tail_samples = 0u;
            } else if (cs->tail_samples > (uint8_t)need) {
                cs->tail_samples = (uint8_t)(cs->tail_samples - (uint8_t)need);
            } else {
                cs->tail_samples = 0u;
            }
            if (cs->tail_bq_frames < 255u) cs->tail_bq_frames++;
        }
        return false;
    }

    memcpy(tmp, cs->hist, sizeof cs->hist);
    int got = decode_voice_samples(v, c, cs, tmp + HIST_LEN, need);
    if (got < need) memset(tmp + HIST_LEN + got, 0, (size_t)(need - got) * 2u);

    // Fast zero-tail skip when no samples were decoded, resampler history is zero, and biquad state is zero
    if (got == 0 && cs->hist[1] == 0 && cs->hist[2] == 0 && cs->hist[3] == 0) {
        bool bq_has_tail = false;
        for (int fi = 0; fi < 2; fi++) {
            if (v->bq_on[fi]) {
                if (v->bq_reset[fi]) {
                    cs->bq[fi][0] = 0.0f;
                    cs->bq[fi][1] = 0.0f;
                } else if (cs->bq[fi][0] != 0.0f || cs->bq[fi][1] != 0.0f) {
                    bq_has_tail = true;
                }
            }
        }
        if (!bq_has_tail) {
            if (step16 == 65536u && pos16 == 0u && need >= (int)N) {
                cs->fraction = 0.0f;
            } else {
#if defined(__WIIU__) && defined(ESPRESSO)
                cs->fraction = audren_u16_frac_to_f32(end16);
#else
                cs->fraction = (float)(end16 & 0xFFFFu) * (1.0f / 65536.0f);
#endif
            }
            memset(cs->hist, 0, sizeof cs->hist);
            cs->tail_samples = 0u;
            if (cs->tail_bq_frames < 255u) cs->tail_bq_frames++;
            if (cs->tail_bq_frames >= 16u) memset(cs->bq, 0, sizeof cs->bq);
            return false;
        }
    }

    // Fast 1:1 copy path when ratio == 1.0 (no resampling), else 16.16 fixed-point linear interpolation
    // (Paired-Singles 4-wide FMA on Espresso; exact int32 scalar fallback on host).
    if (step16 == 65536u && pos16 == 0u && need >= (int)N) {
#ifdef __WIIU__
        audren_s16_to_f32_ps(smp, tmp + 1, N);
#else
        for (uint32_t i = 0; i < N; i++) {
            smp[i] = (float)tmp[i + 1];
        }
#endif
        cs->fraction = 0.0f;
    } else {
        int k_max = need + HIST_LEN - 3;
#if defined(__WIIU__) && defined(ESPRESSO)
        cs->fraction = audren_resample_linear_ps(smp, tmp, r->dec_f32, r->dec_frac,
                                                 N, pos16, step16, end16, k_max);
#else
        const float inv65536 = 1.0f / 65536.0f;
        uint32_t p16 = pos16;
        for (uint32_t i = 0; i < N; i++, p16 += step16) {
            int k = (int)(p16 >> 16);
            if (k > k_max) k = k_max;
            int32_t y1 = (int32_t)tmp[k + 1];
            int32_t y2 = (int32_t)tmp[k + 2];
            int32_t frac = (int32_t)(p16 & 0xFFFFu);
            // Convex combination fits strictly in int32_t [-2^31, +2^31-1]: 1 int->float vs 4!
            int32_t interp = y1 * (65536 - frac) + y2 * frac;
            smp[i] = (float)interp * inv65536;
        }
        cs->fraction = (float)(end16 & 0xFFFFu) * inv65536;
#endif
    }
    memcpy(cs->hist, tmp + need, sizeof cs->hist);
    *out_need = need;
    *out_got = got;
    return true;
}

static void audren_voice_apply_biquads_mono(const Voice *v, ChanState *cs, float *smp, uint32_t N) {
#ifdef __WIIU__
    if (v->bq_on[0] && v->bq_on[1] && N > 0u) {
        const float *k0 = v->bq[0], *k1 = v->bq[1];
        float b0_0 = k0[0], b1_0 = k0[1], b2_0 = k0[2], a1_0 = k0[3], a2_0 = k0[4];
        float b0_1 = k1[0], b1_1 = k1[1], b2_1 = k1[2], a1_1 = k1[3], a2_1 = k1[4];
        float s0_0 = v->bq_reset[0] ? 0.0f : cs->bq[0][0];
        float s1_0 = v->bq_reset[0] ? 0.0f : cs->bq[0][1];
        float s0_1 = v->bq_reset[1] ? 0.0f : cs->bq[1][0];
        float s1_1 = v->bq_reset[1] ? 0.0f : cs->bq[1][1];
        if (!isfinite(s0_0) || !isfinite(s1_0)) { s0_0 = 0.0f; s1_0 = 0.0f; }
        if (!isfinite(s0_1) || !isfinite(s1_1)) { s0_1 = 0.0f; s1_1 = 0.0f; }
        bool fin0 = isfinite(b0_0) && isfinite(b1_0) && isfinite(b2_0) && isfinite(a1_0) && isfinite(a2_0);
        bool fin1 = isfinite(b0_1) && isfinite(b1_1) && isfinite(b2_1) && isfinite(a1_1) && isfinite(a2_1);
        bool id0 = (b0_0 == 1.0f && b1_0 == 0.0f && b2_0 == 0.0f && a1_0 == 0.0f && a2_0 == 0.0f && s0_0 == 0.0f && s1_0 == 0.0f);
        bool id1 = (b0_1 == 1.0f && b1_1 == 0.0f && b2_1 == 0.0f && a1_1 == 0.0f && a2_1 == 0.0f && s0_1 == 0.0f && s1_1 == 0.0f);
        if (fin0 && fin1 && !id0 && !id1) {
            audren_biquad_cascade2_ps(smp, N,
                                      b0_0, b1_0, b2_0, a1_0, a2_0,
                                      b0_1, b1_1, b2_1, a1_1, a2_1,
                                      &s0_0, &s1_0, &s0_1, &s1_1);
            bool bad0 = !isfinite(s0_0) || !isfinite(s1_0);
            bool bad1 = !isfinite(s0_1) || !isfinite(s1_1) || !isfinite(smp[N - 1u]);
            if (bad0) {
                s0_0 = 0.0f; s1_0 = 0.0f;
            } else {
                if (fabsf(s0_0) < 1e-20f) s0_0 = 0.0f;
                if (fabsf(s1_0) < 1e-20f) s1_0 = 0.0f;
            }
            if (bad0 || bad1) {
                if (bad1) { s0_1 = 0.0f; s1_1 = 0.0f; }
                for (uint32_t i = 0; i < N; i++) {
                    if (!isfinite(smp[i])) smp[i] = 0.0f;
                }
            } else {
                if (fabsf(s0_1) < 1e-20f) s0_1 = 0.0f;
                if (fabsf(s1_1) < 1e-20f) s1_1 = 0.0f;
            }
            cs->bq[0][0] = s0_0; cs->bq[0][1] = s1_0;
            cs->bq[1][0] = s0_1; cs->bq[1][1] = s1_1;
            return;
        }
    }
#endif
    for (int fi = 0; fi < 2; fi++) {
        if (!v->bq_on[fi]) continue;
        float *st = cs->bq[fi];
        const float *k = v->bq[fi];
        float s0 = v->bq_reset[fi] ? 0.0f : st[0];
        float s1 = v->bq_reset[fi] ? 0.0f : st[1];
        if (!isfinite(s0) || !isfinite(s1)) {
            s0 = 0.0f;
            s1 = 0.0f;
        }
        float b0 = k[0], b1 = k[1], b2 = k[2], a1 = k[3], a2 = k[4];
        if (!isfinite(b0) || !isfinite(b1) || !isfinite(b2) || !isfinite(a1) || !isfinite(a2)) {
            st[0] = 0.0f;
            st[1] = 0.0f;
            continue;
        }
        // Pure identity biquad with settled zero state is a bit-exact no-op!
        if (b0 == 1.0f && b1 == 0.0f && b2 == 0.0f && a1 == 0.0f && a2 == 0.0f &&
            s0 == 0.0f && s1 == 0.0f) {
            st[0] = 0.0f;
            st[1] = 0.0f;
            continue;
        }
        for (uint32_t i = 0; i < N; i++) {
            float in = smp[i];
            float o = in * b0 + s0;
            s0 = in * b1 + o * a1 + s1;
            s1 = in * b2 + o * a2;
            smp[i] = o;
        }
        if (!isfinite(s0) || !isfinite(s1) || (N > 0u && !isfinite(smp[N - 1u]))) {
            s0 = 0.0f;
            s1 = 0.0f;
            for (uint32_t i = 0; i < N; i++) {
                if (!isfinite(smp[i])) smp[i] = 0.0f;
            }
        } else {
            if (fabsf(s0) < 1e-20f) s0 = 0.0f;
            if (fabsf(s1) < 1e-20f) s1 = 0.0f;
        }
        st[0] = s0;
        st[1] = s1;
    }
}

static void audren_voice_finish_chan(
    AudioRenderer *r, const Voice *v, int c, int nch, Mix *dst,
    ChanState *cs, ChanRes *cr, const float *smp, uint32_t N, int need, int got) {
    if (got > 0) {
        cs->tail_samples = (cs->hist[1] != 0 || cs->hist[2] != 0 || cs->hist[3] != 0) ? HIST_LEN : 0u;
        cs->tail_bq_frames = 0u;
    } else {
        if (cs->hist[1] == 0 && cs->hist[2] == 0 && cs->hist[3] == 0) {
            cs->tail_samples = 0u;
        } else if (cs->tail_samples > (uint8_t)need) {
            cs->tail_samples = (uint8_t)(cs->tail_samples - (uint8_t)need);
        } else {
            cs->tail_samples = 0u;
        }
        if (cs->tail_bq_frames < 255u) cs->tail_bq_frames++;
        if (cs->tail_bq_frames >= 16u) {
            memset(cs->bq, 0, sizeof cs->bq);
        } else if (cs->tail_samples == 0u) {
            for (int fi = 0; fi < 2; fi++) {
                if (fabsf(cs->bq[fi][0]) <= 0.25f && fabsf(cs->bq[fi][1]) <= 0.25f) {
                    cs->bq[fi][0] = 0.0f;
                    cs->bq[fi][1] = 0.0f;
                }
            }
        }
    }

    if (dst) {
        chanres_ensure_masks(r, cr);
        mix_into_masked(dst, smp, N, r->inv_N, cr->prev, cr->mix,
                        cr->prev_mask, cr->mix_mask, v->prev_volume, v->volume);
    } else if (v->splitter_id != 0xFFFFFFFFu) {
        bool more = true;
        for (uint32_t k = (uint32_t)c; more; k += (uint32_t)nch) {
            SplitDest *sd = split_dest(r, v->splitter_id, k, &more);
            if (!sd) continue;
            sdest_ensure_masks(r, sd);
            if (sd->prev_mask == 0u && sd->vol_mask == 0u) continue;
            Mix *t = find_mix(r, sd->mix);
            if (t) {
                mix_into_masked(t, smp, N, r->inv_N, sd->prev, sd->vol,
                                sd->prev_mask, sd->vol_mask, v->prev_volume, v->volume);
            }
        }
    }
}

static void render_audren_frame_ex(AudioRenderer *r, int16_t *out_l, int16_t *out_r, int32_t *out_peak) {
    uint32_t N = r->sample_count > 1024 ? 1024 : r->sample_count;
    if (__builtin_expect(r->inv_N_for != N, 0)) {
        r->inv_N     = N ? (1.0f / (float)N) : 0.0f;
        r->inv_N_for = N;
    }
    // Lazy-zero mix buffers on first write via active_mask (eliminates ~78 MB/s unconditional memset on Core 2 L2!)
    for (uint32_t m = 0; m < r->nmix; m++) {
        r->mix[m].active_mask = 0u;
    }

    int16_t *tmp = r->dec_tmp;
    float   *smp = r->dec_smp;

    for (uint32_t vi = 0; vi < r->voices; vi++) {
        Voice *v = &r->voice[vi];
        if (!v->in_use) continue;
        if (!voice_prepare(r, v) || v->wb_count == 0 || v->drop) continue;
        Mix *dst = find_mix(r, v->mix_id);
        if (v->fmt == 2) {
            static uint32_t s_pcm16_diag = 0u;
            if (s_pcm16_diag < 6u) {
                s_pcm16_diag++;
                LOG("[audio] pcm16 voice #%u rate=%u pitch=%.3f ch=%d wbc=%d\n",
                    (unsigned)s_pcm16_diag, (unsigned)v->rate, v->pitch, v->chans, v->wb_count);
            }
        }
        float ratio = (float)v->rate / (float)r->sample_rate * v->pitch;
        if (!(ratio > 0.0f) || ratio > 8.0f) ratio = 1.0f;
        int nch = v->chans > 6 ? 6 : v->chans;

#ifdef __WIIU__
        if (nch == 2 && N <= 512u && (v->bq_on[0] || v->bq_on[1])) {
            uint32_t rid0 = v->chan_ids[0] % r->voices;
            uint32_t rid1 = v->chan_ids[1] % r->voices;
            if (rid0 != rid1) {
                ChanState *cs0 = &r->chst[rid0], *cs1 = &r->chst[rid1];
                ChanRes   *cr0 = &r->chres[rid0], *cr1 = &r->chres[rid1];
                float *smp0 = smp;
                float *smp1 = smp + 512u;
                int need0 = 0, got0 = 0, need1 = 0, got1 = 0;
                bool act0 = audren_voice_decode_chan(r, v, 0, 2, dst, cs0, cr0, tmp, smp0, N, ratio, &need0, &got0);
                bool act1 = audren_voice_decode_chan(r, v, 1, 2, dst, cs1, cr1, tmp, smp1, N, ratio, &need1, &got1);
                if (act0 && act1) {
                    for (int fi = 0; fi < 2; fi++) {
                        if (!v->bq_on[fi]) continue;
                        const float *k = v->bq[fi];
                        float b0 = k[0], b1 = k[1], b2 = k[2], a1 = k[3], a2 = k[4];
                        if (!isfinite(b0) || !isfinite(b1) || !isfinite(b2) || !isfinite(a1) || !isfinite(a2)) {
                            cs0->bq[fi][0] = cs0->bq[fi][1] = 0.0f;
                            cs1->bq[fi][0] = cs1->bq[fi][1] = 0.0f;
                            continue;
                        }
                        float s0_0 = v->bq_reset[fi] ? 0.0f : cs0->bq[fi][0];
                        float s1_0 = v->bq_reset[fi] ? 0.0f : cs0->bq[fi][1];
                        float s0_1 = v->bq_reset[fi] ? 0.0f : cs1->bq[fi][0];
                        float s1_1 = v->bq_reset[fi] ? 0.0f : cs1->bq[fi][1];
                        if (!isfinite(s0_0) || !isfinite(s1_0)) { s0_0 = 0.0f; s1_0 = 0.0f; }
                        if (!isfinite(s0_1) || !isfinite(s1_1)) { s0_1 = 0.0f; s1_1 = 0.0f; }
                        if (b0 == 1.0f && b1 == 0.0f && b2 == 0.0f && a1 == 0.0f && a2 == 0.0f &&
                            s0_0 == 0.0f && s1_0 == 0.0f && s0_1 == 0.0f && s1_1 == 0.0f) {
                            cs0->bq[fi][0] = cs0->bq[fi][1] = 0.0f;
                            cs1->bq[fi][0] = cs1->bq[fi][1] = 0.0f;
                            continue;
                        }
                        audren_biquad_stereo_ps(smp0, smp1, smp0, smp1, N,
                                                b0, b1, b2, a1, a2,
                                                &s0_0, &s1_0, &s0_1, &s1_1);
                        if (!isfinite(s0_0) || !isfinite(s1_0) || (N > 0u && !isfinite(smp0[N - 1u]))) {
                            s0_0 = 0.0f; s1_0 = 0.0f;
                            for (uint32_t i = 0; i < N; i++) {
                                if (!isfinite(smp0[i])) smp0[i] = 0.0f;
                            }
                        } else {
                            if (fabsf(s0_0) < 1e-20f) s0_0 = 0.0f;
                            if (fabsf(s1_0) < 1e-20f) s1_0 = 0.0f;
                        }
                        if (!isfinite(s0_1) || !isfinite(s1_1) || (N > 0u && !isfinite(smp1[N - 1u]))) {
                            s0_1 = 0.0f; s1_1 = 0.0f;
                            for (uint32_t i = 0; i < N; i++) {
                                if (!isfinite(smp1[i])) smp1[i] = 0.0f;
                            }
                        } else {
                            if (fabsf(s0_1) < 1e-20f) s0_1 = 0.0f;
                            if (fabsf(s1_1) < 1e-20f) s1_1 = 0.0f;
                        }
                        cs0->bq[fi][0] = s0_0; cs0->bq[fi][1] = s1_0;
                        cs1->bq[fi][0] = s0_1; cs1->bq[fi][1] = s1_1;
                    }
                    audren_voice_finish_chan(r, v, 0, 2, dst, cs0, cr0, smp0, N, need0, got0);
                    audren_voice_finish_chan(r, v, 1, 2, dst, cs1, cr1, smp1, N, need1, got1);
                } else {
                    if (act0) {
                        audren_voice_apply_biquads_mono(v, cs0, smp0, N);
                        audren_voice_finish_chan(r, v, 0, 2, dst, cs0, cr0, smp0, N, need0, got0);
                    }
                    if (act1) {
                        audren_voice_apply_biquads_mono(v, cs1, smp1, N);
                        audren_voice_finish_chan(r, v, 1, 2, dst, cs1, cr1, smp1, N, need1, got1);
                    }
                }
                goto voice_chans_done;
            }
        }
#endif
        for (int c = 0; c < nch; c++) {
            uint32_t rid = v->chan_ids[c] % r->voices;
            ChanState *cs = &r->chst[rid];
            ChanRes *cr = &r->chres[rid];
            int need = 0, got = 0;
            if (!audren_voice_decode_chan(r, v, c, nch, dst, cs, cr, tmp, smp, N, ratio, &need, &got)) {
                continue;
            }
            audren_voice_apply_biquads_mono(v, cs, smp, N);
            audren_voice_finish_chan(r, v, c, nch, dst, cs, cr, smp, N, need, got);
        }
#ifdef __WIIU__
voice_chans_done:
#endif
        for (int c = 0; c < nch; c++) {
            uint32_t rid = v->chan_ids[c] % r->voices;
            if (__builtin_expect(audren_chres_is_dirty(r, rid) ||
                                 (!r->prev_sync_tracked && !r->chres[rid].masks_valid), 0)) {
                ChanRes *cr = &r->chres[rid];
                if (__builtin_expect(!cr->masks_valid, 0)) {
                    cr->mix_mask    = audren_calc_vec_mask(cr->mix);
                    cr->prev_mask   = audren_calc_vec_mask(cr->prev);
                    cr->masks_valid = 1u;
                }
                if (cr->prev_mask != 0u || cr->mix_mask != 0u) {
                    memcpy(cr->prev, cr->mix, sizeof cr->prev);
                    cr->prev_mask = cr->mix_mask;
                }
                audren_chres_clear_dirty(r, rid);
            }
        }
        v->bq_reset[0] = v->bq_reset[1] = 0;
        v->prev_volume = v->volume;
    }

    // Submixes (deepest first using precomputed depth; skip completely silent mixes!)
    for (int32_t d = r->max_mix_depth; d >= 1; d--) {
        for (uint32_t m = 1; m < r->nmix; m++) {
            Mix *s = &r->mix[m];
            if (!s->used || s->depth != d) continue;
            if (s->active_mask == 0u && !mix_has_biquad_tail(r, s)) continue;
            if (s->fx_count > 0u) apply_effects(r, s);
            if (s->active_mask == 0u || !s->buf || s->bufs == 0u || s->volume == 0.0f) continue;
            Mix *t = find_mix(r, s->dest);
            if (!t) {
                bool more = true;
                for (uint32_t k = 0; more; k++) {
                    SplitDest *sd = split_dest(r, s->dest_splitter, k, &more);
                    if (!sd) continue;
                    sdest_ensure_masks(r, sd);
                    if (sd->vol_mask == 0u) continue;
                    Mix *dm = find_mix(r, sd->mix);
                    if (!dm || dm == s || !dm->buf) continue;
                    uint32_t src_b = k % s->bufs;
                    if (!(s->active_mask & (1u << src_b))) continue;
                    uint32_t lim = dm->bufs < MIXBUF_MAX ? dm->bufs : MIXBUF_MAX;
                    uint32_t vmask = sd->vol_mask & ((lim < 32u) ? ((1u << lim) - 1u) : ~0u);
                    if (vmask == 0u) continue;
                    const float *src = s->buf + src_b * N;
                    mix_const_masked_bufs(dm, src, N, sd->vol, vmask, s->volume);
                }
                continue;
            }
            if (t == s || !t->buf) continue;
            if (__builtin_expect(!s->masks_valid, 0)) {
                for (uint32_t i = 0; i < s->bufs && i < MIXBUF_MAX; i++) {
                    s->row_mask[i] = audren_calc_vec_mask(s->vol + i * MIXBUF_MAX);
                }
                s->masks_valid = 1u;
            }
            uint32_t s_lim = s->bufs < MIXBUF_MAX ? s->bufs : MIXBUF_MAX;
            uint32_t t_lim = t->bufs < MIXBUF_MAX ? t->bufs : MIXBUF_MAX;
            uint32_t t_lim_mask = (t_lim < 32u) ? ((1u << t_lim) - 1u) : ~0u;
            uint32_t s_active = s->active_mask & ((s_lim < 32u) ? ((1u << s_lim) - 1u) : ~0u);
            while (s_active) {
                uint32_t i = (uint32_t)__builtin_ctz(s_active);
                s_active &= s_active - 1u;
                uint32_t jmask = s->row_mask[i] & t_lim_mask;
                if (jmask == 0u) continue;
                const float *src_i = s->buf + i * N;
                const float *vrow = s->vol + i * MIXBUF_MAX;
                mix_const_masked_bufs(t, src_i, N, vrow, jmask, s->volume);
            }
        }
    }
    // Sync prev_vol ONLY for SplitDests marked dirty since last render tick (48 B bitmask vs 80 KiB scan!).
    if (__builtin_expect(r->prev_sync_tracked != 0u, 1)) {
        for (uint32_t hi = 0u; hi < 2u; hi++) {
            uint32_t wmask = r->sdest_dirty_words[hi];
            if (wmask == 0u) continue;
            r->sdest_dirty_words[hi] = 0u;
            while (wmask) {
                uint32_t wb = (uint32_t)__builtin_ctz(wmask);
                wmask &= wmask - 1u;
                uint32_t w = (hi << 5) | wb;
                uint32_t bmask = r->sdest_dirty[w];
                r->sdest_dirty[w] = 0u;
                while (bmask) {
                    uint32_t bit = (uint32_t)__builtin_ctz(bmask);
                    bmask &= bmask - 1u;
                    uint32_t id = (w << 5) | bit;
                    if (id >= r->split_dests) continue;
                    SplitDest *sd = &r->sdest[id];
                    if (!sd->used) continue;
                    if (__builtin_expect(!sd->masks_valid, 0)) {
                        sd->vol_mask    = audren_calc_vec_mask(sd->vol);
                        sd->prev_mask   = audren_calc_vec_mask(sd->prev);
                        sd->masks_valid = 1u;
                    }
                    if (sd->prev_mask != 0u || sd->vol_mask != 0u) {
                        memcpy(sd->prev, sd->vol, sizeof sd->prev);
                        sd->prev_mask = sd->vol_mask;
                    }
                }
            }
        }
        for (uint32_t i = 2048u; i < r->split_dests; i++) {
            SplitDest *sd = &r->sdest[i];
            if (!sd->used) continue;
            if (__builtin_expect(!sd->masks_valid, 0)) {
                sd->vol_mask    = audren_calc_vec_mask(sd->vol);
                sd->prev_mask   = audren_calc_vec_mask(sd->prev);
                sd->masks_valid = 1u;
            }
            if (sd->prev_mask != 0u || sd->vol_mask != 0u) {
                memcpy(sd->prev, sd->vol, sizeof sd->prev);
                sd->prev_mask = sd->vol_mask;
            }
        }
    } else {
        for (uint32_t i = 0; i < r->split_dests; i++) {
            SplitDest *sd = &r->sdest[i];
            if (!sd->used) continue;
            if (__builtin_expect(!sd->masks_valid, 0)) {
                sd->vol_mask    = audren_calc_vec_mask(sd->vol);
                sd->prev_mask   = audren_calc_vec_mask(sd->prev);
                sd->masks_valid = 1u;
            }
            if (sd->prev_mask != 0u || sd->vol_mask != 0u) {
                memcpy(sd->prev, sd->vol, sizeof sd->prev);
                sd->prev_mask = sd->vol_mask;
            }
        }
        r->sdest_dirty_words[0] = 0u;
        r->sdest_dirty_words[1] = 0u;
        memset(r->sdest_dirty, 0, sizeof r->sdest_dirty);
    }

    // Final mix -> Stereo planar native int16_t (TV + GamePad) + single-pass peak tracking
    int32_t frame_peak = 0;
    Mix *f = find_mix(r, 0);
    if (f && f->fx_count > 0u && (f->active_mask != 0u || mix_has_biquad_tail(r, f))) {
        apply_effects(r, f);
    }
    if (!f || !f->buf || !r->sink_used || f->active_mask == 0u || f->volume == 0.0f) {
        memset(out_l, 0, (size_t)N * sizeof(int16_t));
        memset(out_r, 0, (size_t)N * sizeof(int16_t));
    } else {
        const float vol = f->volume;
        const float *chp[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
        int n_in = r->sink_inputs < 6 ? r->sink_inputs : 6;
        for (int c = 0; c < n_in; c++) {
            uint8_t bi = r->sink_input[c];
            if (bi < f->bufs && (f->active_mask & (1u << bi))) {
                chp[c] = f->buf + (uint32_t)bi * N;
            }
        }
        const float *p0 = chp[0];
        const float *p1 = chp[1];
        if (n_in < 6 || (!chp[2] && !chp[3] && !chp[4] && !chp[5])) {
            if (p0 && p1) {
#ifdef __WIIU__
                if (N <= 512u) {
                    frame_peak = audren_clamp_stereo_ps(
                        out_l, out_r, p0, p1, N, vol,
                        (aud_i32a *)r->dec_smp, (aud_i32a *)(r->dec_smp + 512u));
                } else
#endif
                {
                    for (uint32_t i = 0; i < N; i++) {
                        int16_t sl = (int16_t)clampf_val(p0[i] * vol, -32768.0f, 32767.0f);
                        int16_t sr = (int16_t)clampf_val(p1[i] * vol, -32768.0f, 32767.0f);
                        out_l[i] = sl;
                        out_r[i] = sr;
                        if (out_peak) {
                            int32_t al = sl < 0 ? -(int32_t)sl : (int32_t)sl;
                            int32_t ar = sr < 0 ? -(int32_t)sr : (int32_t)sr;
                            if (al > frame_peak) frame_peak = al;
                            if (ar > frame_peak) frame_peak = ar;
                        }
                    }
                }
            } else {
                if (p0) {
                    for (uint32_t i = 0; i < N; i++) {
                        int16_t sl = (int16_t)clampf_val(p0[i] * vol, -32768.0f, 32767.0f);
                        out_l[i] = sl;
                        if (out_peak) {
                            int32_t al = sl < 0 ? -(int32_t)sl : (int32_t)sl;
                            if (al > frame_peak) frame_peak = al;
                        }
                    }
                } else {
                    memset(out_l, 0, (size_t)N * sizeof(int16_t));
                }
                if (p1) {
                    for (uint32_t i = 0; i < N; i++) {
                        int16_t sr = (int16_t)clampf_val(p1[i] * vol, -32768.0f, 32767.0f);
                        out_r[i] = sr;
                        if (out_peak) {
                            int32_t ar = sr < 0 ? -(int32_t)sr : (int32_t)sr;
                            if (ar > frame_peak) frame_peak = ar;
                        }
                    }
                } else {
                    memset(out_r, 0, (size_t)N * sizeof(int16_t));
                }
            }
        } else {
            const float *p2 = chp[2], *p3 = chp[3], *p4 = chp[4], *p5 = chp[5];
            const float w2 = 0.707f * vol, w3 = 0.251f * vol, w45 = 0.707f * vol;
            for (uint32_t i = 0; i < N; i++) {
                float L = p0 ? (p0[i] * vol) : 0.0f;
                float R = p1 ? (p1[i] * vol) : 0.0f;
                if (p2) { float c2 = p2[i] * w2; L += c2; R += c2; }
                if (p3) { float c3 = p3[i] * w3; L += c3; R += c3; }
                if (p4) L += p4[i] * w45;
                if (p5) R += p5[i] * w45;
                int16_t sl = (int16_t)clampf_val(L, -32768.0f, 32767.0f);
                int16_t sr = (int16_t)clampf_val(R, -32768.0f, 32767.0f);
                out_l[i] = sl;
                out_r[i] = sr;
                if (out_peak) {
                    int32_t al = sl < 0 ? -(int32_t)sl : (int32_t)sl;
                    int32_t ar = sr < 0 ? -(int32_t)sr : (int32_t)sr;
                    if (al > frame_peak) frame_peak = al;
                    if (ar > frame_peak) frame_peak = ar;
                }
            }
        }
    }

    // Mix streaming 48 kHz stereo s16be movie PCM into the primary AX renderer when active
    if (__builtin_expect(__atomic_load_n(&g_movie_pcm_active_flag, __ATOMIC_ACQUIRE) != 0u, 0) &&
        r->sample_rate == 48000u) {
        bool is_primary = false;
        for (int ri = 0; ri < 4; ri++) {
            AudioRenderer *cand = __atomic_load_n(&g_active_renderers[ri], __ATOMIC_ACQUIRE);
            if (cand) {
                is_primary = (cand == r);
                break;
            }
        }
        if (is_primary) {
            audio_movie_pcm_mix_stereo(out_l, out_r, N);
            if (out_peak) {
                for (uint32_t i = 0; i < N; i++) {
                    int32_t al = out_l[i] < 0 ? -(int32_t)out_l[i] : (int32_t)out_l[i];
                    int32_t ar = out_r[i] < 0 ? -(int32_t)out_r[i] : (int32_t)out_r[i];
                    if (al > frame_peak) frame_peak = al;
                    if (ar > frame_peak) frame_peak = ar;
                }
            }
        }
    }
    if (out_peak) *out_peak = frame_peak;
}

static void render_audren_frame(AudioRenderer *r, int16_t *out_l, int16_t *out_r) {
    render_audren_frame_ex(r, out_l, out_r, NULL);
}

static void audren_worker_main(void *arg) {
    AudioRenderer *r = (AudioRenderer *)arg;
    // Always open sndcore2 AX on Core 2 (WIIU_CORE_IO): initializing AX on Core 0/1 freezes DSP DMA on real Wii U!
    ax_stream_open(&r->ax, r->sample_rate);
    int16_t *out_l = r->out_l;
    int16_t *out_r = r->out_r;
    uint32_t N = r->sample_count > 1024 ? 1024 : (r->sample_count ? r->sample_count : 240);
    uint32_t target_q = (N * 6u > AX_RING_SAMPLES / 2u) ? (AX_RING_SAMPLES / 2u) : (N * 6u);
    uint64_t period_ns = (uint64_t)N * 1000000000ull / (r->sample_rate ? r->sample_rate : 48000u);
    uint64_t next_ns = wiiu_time_ns();
    uint32_t last_cur = 0u;
    uint64_t last_cur_ns = next_ns;
    uint32_t ax_cur_delta = 0u;
    int32_t  peak_10s = 0;
    uint32_t win_frames = 0u;
    uint32_t win_running_frames = 0u;
    bool     logged_nonzero = false;

    while (!__atomic_load_n(&r->quit, __ATOMIC_ACQUIRE)) {
        // Pace against AX ring buffer lead (capped at AX_RING_SAMPLES/2) on Wii U,
        // falling back to monotonic period_ns if AX DSP cursor stops moving for > 20 ms
        // so r->event_handle NEVER stalls!
        bool use_monotonic = !r->ax.started;
        if (r->ax.started) {
            uint32_t cur = 0u;
            uint32_t q = ax_stream_queued_samples_cur(&r->ax, &cur);
            uint64_t now = wiiu_time_ns();
            if (cur != last_cur) {
                ax_cur_delta += (cur - last_cur) & AX_RING_MASK;
                last_cur = cur;
                last_cur_ns = now;
            }
            if (now - last_cur_ns > 20000000ull) {
                use_monotonic = true;
            } else if (q >= target_q) {
                uint64_t sr = r->sample_rate ? (uint64_t)r->sample_rate : 48000ull;
                uint64_t sleep_ns = ((uint64_t)(q - target_q + 240u) * 1000000000ull) / sr;
                if (sleep_ns < 2000000ull) sleep_ns = 2000000ull;
                else if (sleep_ns > 6000000ull) sleep_ns = 6000000ull;
                wiiu_sleep_ns(sleep_ns);
                continue;
            }
        }
        if (use_monotonic) {
            next_ns += period_ns;
            uint64_t now = wiiu_time_ns();
            if (next_ns > now) wiiu_sleep_ns(next_ns - now);
            else if (now - next_ns > period_ns * 4) next_ns = now;
        } else {
            next_ns = wiiu_time_ns();
        }
        if (__atomic_load_n(&r->quit, __ATOMIC_ACQUIRE)) break;

        uint32_t active_voices = 0u, active_sdests = 0u, active_effects = 0u, stale_voices = 0u;
        bool need_stats = false;

        wiiu_mutex_lock(r->lock);
        if (!r->wd_armed && r->voices > 0u) {
            uint32_t nv = r->voices < 256u ? r->voices : 256u;
            for (uint32_t i = 0; i < nv; i++) {
                const Voice *v = &r->voice[i];
                if (v->in_use && v->play_state == 0) {
                    const ChanState *cs0 = &r->chst[v->chan_ids[0] % r->voices];
                    r->wd_prev_active[i] = 1u;
                    r->wd_prev_played[i] = cs0->played;
                } else {
                    r->wd_prev_active[i] = 0u;
                    r->wd_prev_played[i] = 0ull;
                }
            }
            r->wd_armed = 1u;
        }
        if (__atomic_load_n(&r->state, __ATOMIC_ACQUIRE) == 0u) {
            int32_t frame_peak = 0;
            __atomic_store_n(&g_audren_active, 1u, __ATOMIC_RELEASE);
            render_audren_frame_ex(r, out_l, out_r, &frame_peak);
            __atomic_store_n(&g_audren_last_end_tb32, wiiu_tb32(), __ATOMIC_RELEASE);
            (void)audio_xchg32_seqcst(&g_audren_active, 0u);
            {
                // Wave M1a: Wake Core 2 immediately if it parked waiting for audren to go idle
                // (mirrors gx2_device.c's t12_amc_notify_gx2_idle(), eliminating 50 ms sleep trap).
                extern void t12_amc_notify_audren_idle(void) __attribute__((weak));
                if (t12_amc_notify_audren_idle) t12_amc_notify_audren_idle();
            }
            r->elapsed_frames++;
            win_running_frames++;
            if (frame_peak > peak_10s) peak_10s = frame_peak;
        } else {
            memset(out_l, 0, N * sizeof(int16_t));
            memset(out_r, 0, N * sizeof(int16_t));
        }
        win_frames++;
        bool first_audio   = (!logged_nonzero && peak_10s > 0);
        bool report_window = (win_frames >= 2000u);
        if (first_audio || report_window) {
            need_stats = true;
            uint32_t nv = r->voices < 256u ? r->voices : 256u;
            for (uint32_t i = 0; i < r->voices; i++) {
                const Voice *v = &r->voice[i];
                if (v->in_use) active_voices++;
                if (report_window && i < nv) {
                    bool cur_playing = (v->in_use && v->play_state == 0);
                    uint64_t cur_played = 0ull;
                    if (cur_playing) {
                        const ChanState *cs0 = &r->chst[v->chan_ids[0] % r->voices];
                        cur_played = cs0->played;
                        bool is_looping = false;
                        for (int w = 0; w < WB_COUNT; w++) {
                            if (v->wb[w].loop && (cs0->valid[w] || !v->wb[w].sent || v->wb[w].addr != 0ull)) {
                                is_looping = true;
                                break;
                            }
                        }
                        if (win_running_frames > 0u && r->wd_prev_active[i] &&
                            !is_looping && cur_played == r->wd_prev_played[i]) {
                            stale_voices++;
                        }
                    }
                    r->wd_prev_active[i] = cur_playing ? 1u : 0u;
                    r->wd_prev_played[i] = cur_played;
                }
            }
            for (uint32_t i = 0; i < r->split_dests; i++) {
                if (r->sdest[i].used && r->sdest[i].mix != 0x7FFFFFFF) active_sdests++;
            }
            uint32_t nfx = r->nfx < MAX_EFFECTS ? r->nfx : MAX_EFFECTS;
            for (uint32_t i = 0; i < nfx; i++) {
                if (r->fx[i].type != 0u) active_effects++;
            }
        }
        wiiu_mutex_unlock(r->lock);

        if (need_stats) {
            if (first_audio) logged_nonzero = true;
            LOG("[audio] audren peak=%d voices=%u split_dests=%u effects=%u stale=%u ax_cur_delta=%u\n",
                (int)peak_10s, (unsigned)active_voices, (unsigned)active_sdests,
                (unsigned)active_effects, (unsigned)stale_voices, (unsigned)ax_cur_delta);
            static bool s_dumped_zero = false;
            if (!s_dumped_zero && active_voices >= 1u && peak_10s == 0) {
                s_dumped_zero = true;
                wiiu_mutex_lock(r->lock);
                LOG("[audio-diag] state=%u sink_used=%u sink_in=%u [%u,%u,%u,%u,%u,%u] mix0_used=%u mix0_bufs=%u mix0_vol=%.2f\n",
                    __atomic_load_n(&r->state, __ATOMIC_ACQUIRE), r->sink_used, r->sink_inputs,
                    r->sink_input[0], r->sink_input[1], r->sink_input[2],
                    r->sink_input[3], r->sink_input[4], r->sink_input[5],
                    r->nmix ? r->mix[0].used : 0u, r->nmix ? r->mix[0].bufs : 0u,
                    r->nmix ? r->mix[0].volume : 0.0f);
                int shown = 0;
                for (uint32_t i = 0; i < r->voices && shown < 4; i++) {
                    Voice *v = &r->voice[i];
                    if (!v->in_use) continue;
                    LOG("[audio-diag] v%u ps=%u fmt=%u rate=%u ch=%u vol=%.2f mix=%d split=0x%x wbc=%u wb0=%llx[%u..%u] drop=%u\n",
                        i, v->play_state, v->fmt, v->rate, v->chans, v->volume,
                        v->mix_id, v->splitter_id, v->wb_count,
                        (unsigned long long)v->wb[0].addr, v->wb[0].start, v->wb[0].end, v->drop);
                    shown++;
                }
                wiiu_mutex_unlock(r->lock);
            }
            if (report_window) {
                ax_cur_delta = 0u;
                peak_10s = 0;
                win_frames = 0u;
                win_running_frames = 0u;
            }
        }

        if (__atomic_load_n(&r->quit, __ATOMIC_ACQUIRE)) break;
        ax_stream_push_planar(&r->ax, out_l, out_r, N);
        if (r->event_handle) hle_event_signal(r->event_handle);
        if (r->update_waiting != 0u) {
            wiiu_thread_yield();
        }
    }
    (void)audio_xchg32_seqcst(&g_audren_active, 0u);
    ax_stream_close(&r->ax);
    __atomic_store_n(&r->exited, 1u, __ATOMIC_RELEASE);
}

static void update_voice_be(AudioRenderer *r, Voice *v, const uint8_t *p, uint8_t *out) {
    uint8_t is_new = p[8];
    if (is_new) {
        memset(v, 0, sizeof *v);
        v->play_state = 1;
        v->mix_id = -1;
        v->splitter_id = 0xFFFFFFFFu;
        for (int i = 0; i < WB_COUNT; i++) v->wb[i].sent = 1;
        v->is_new = 1;
    }
    v->in_use = 1;
    uint8_t ps = p[10];
    if (ps == 0) v->play_state = 0;
    else if (ps == 1) { if (v->play_state != 1) v->play_state = 2; }
    else if (ps == 2) v->play_state = 3;

    v->fmt         = p[11];
    v->rate        = le_ld32(p + 12);
    uint32_t ch    = le_ld32(p + 24);
    v->chans       = ch > 6 ? 6 : (uint8_t)ch;
    v->pitch       = le_ldf32(p + 28);
    v->volume      = le_ldf32(p + 32);
    v->wb_count    = le_ld32(p + 60);
    v->ds_addr     = le_ld64(p + 72);
    if (v->fmt == 6 && audio_guest_range_ok(v->ds_addr, 32ull)) {
        if (!v->has_adpcm_coefs || v->cached_ds_addr != v->ds_addr) {
            const uint8_t *cp = (const uint8_t *)g_cptr(v->ds_addr);
            for (int i = 0; i < 16; i++) v->adpcm_coefs[i] = (int16_t)le_ld16(cp + i * 2);
            v->cached_ds_addr = v->ds_addr;
            v->has_adpcm_coefs = 1;
        }
    } else {
        v->has_adpcm_coefs = 0;
        v->cached_ds_addr = 0;
    }
    v->mix_id      = (int32_t)le_ld32(p + 88);
    v->splitter_id = le_ld32(p + 92);
    for (int i = 0; i < 6; i++) v->chan_ids[i] = le_ld32(p + 320 + i * 4);
    v->flush      += p[345];
    v->behaviour   = le_ld16(p + 348);
    if (p[344]) v->drop = 0;

    const float inv16384 = 1.0f / 16384.0f;
    for (int f = 0; f < 2; f++) {
        const uint8_t *b = p + 36 + f * 12;
        if (b[0]) {
            if (!v->bq_on[f]) v->bq_reset[f] = 1;
            v->bq_on[f] = b[0];
            for (int k = 0; k < 5; k++) {
                int16_t coef = (int16_t)le_ld16(b + 2 + k * 2);
                v->bq[f][k] = (float)coef * inv16384;
            }
        } else {
            v->bq_on[f] = 0;
        }
    }

    ChanState *cs0 = &r->chst[v->chan_ids[0] % r->voices];
    if (is_new) {
        for (int c = 0; c < v->chans; c++) {
            memset(r->chst[v->chan_ids[c] % r->voices].valid, 0, WB_COUNT);
        }
    }
    for (int i = 0; i < WB_COUNT; i++) {
        const uint8_t *w = p + 96 + i * 0x38;
        WaveBuf *wb = &v->wb[i];
        if (!cs0->valid[i] && wb->sent) wb->addr = 0;
        if (!w[26]) {
            wb->addr       = le_ld64(w + 0);
            wb->size       = le_ld64(w + 8);
            wb->start      = le_ld32(w + 16);
            wb->end        = le_ld32(w + 20);
            wb->loop       = w[24];
            wb->eos        = w[25];
            wb->loop_count = (int32_t)le_ld32(w + 28);
            wb->ctx        = le_ld64(w + 32);
            wb->loop_start = le_ld32(w + 48);
            wb->loop_end   = le_ld32(w + 52);
            if (((r->revision >> 24) & 0xFFu) - '0' < 8u) {
                wb->loop_count = -1;
                wb->loop_start = wb->loop_end = 0;
            }
            wb->sent = 0;
        }
    }

    if (is_new || v->is_new) {
        memset(out, 0, 0x10);
    } else {
        le_st64(out + 0, cs0->played);
        le_st32(out + 8, cs0->consumed);
        out[12] = v->drop;
        out[13] = 0u;
        out[14] = 0u;
        out[15] = 0u;
    }
}

static void update_splitters_be(AudioRenderer *r, const uint8_t *p) {
    uint32_t nsplit = le_ld32(p + 4);
    uint32_t ndest  = le_ld32(p + 8);
    const uint8_t *q = p + 0x20;
    static int s_sp_diag = 0;
    for (uint32_t i = 0; i < nsplit; i++) {
        uint32_t magic = le_ld32(q);
        if (magic != 0x49444E53u) { // "SNDI"
            if (s_sp_diag < 4) {
                s_sp_diag++;
                LOG("[audio-diag] SNDI mismatch at i=%u/%u got=0x%08x\n", i, nsplit, magic);
            }
            break;
        }
        uint32_t id = le_ld32(q + 4);
        uint32_t n  = le_ld32(q + 12);
        if (n > 4096u) break;
        if (id < r->splitters) {
            Splitter *sp = &r->split[id];
            uint32_t new_ndest = n < SPLIT_DESTS_MAX ? n : SPLIT_DESTS_MAX;
            if (sp->ndest != new_ndest) {
                sp->ndest = new_ndest;
                r->topo_dirty = 1u;
            }
            for (uint32_t k = 0; k < new_ndest; k++) {
                int32_t d = (int32_t)le_ld32(q + 16 + k * 4);
                if (sp->dest[k] != d) {
                    sp->dest[k] = d;
                    r->topo_dirty = 1u;
                }
            }
        }
        // ACNH v1.0.0 SplitterInfo::GetInParameterSize(n) = 0x1C + n*4 (even when n == 0!)
        q += 0x1Cu + n * 4u;
    }
    for (uint32_t i = 0; i < ndest; i++, q += 0x70) {
        uint32_t magic = le_ld32(q);
        if (magic != 0x44444E53u) { // "SNDD"
            if (s_sp_diag < 4) {
                s_sp_diag++;
                LOG("[audio-diag] SNDD mismatch at i=%u/%u got=0x%08x (off=0x%zx)\n",
                    i, ndest, magic, (size_t)(q - p));
            }
            break;
        }
        uint32_t id = le_ld32(q + 4);
        if (id >= r->split_dests) continue;
        SplitDest *d = &r->sdest[id];
        uint8_t used = q[0x6C];
        if (!used) {
            if (d->used) {
                d->used = 0;
                d->raw_valid = 0;
                d->vol_mask = 0u;
                d->prev_mask = 0u;
                d->masks_valid = 0u;
                r->topo_dirty = 1u;
                audren_sdest_clear_dirty(r, id);
            }
            continue;
        }
        int32_t new_mix = (int32_t)le_ld32(q + 0x68);
        uint8_t *raw_dst = r->raw_sdest ? (r->raw_sdest + (size_t)id * 0x60u) : NULL;
        if (!d->used) {
            if (raw_dst) {
                memcpy(raw_dst, q + 8, 0x60u);
                d->raw_valid = 1u;
            }
            d->mix = new_mix;
            uint32_t vmask = 0u;
            for (int k = 0; k < MIXBUF_MAX; k++) {
                float v = le_ldf32(q + 8 + k * 4);
                d->vol[k] = v;
                if (v != 0.0f) vmask |= (1u << k);
            }
            memcpy(d->prev, d->vol, sizeof d->prev);
            d->vol_mask    = vmask;
            d->prev_mask   = vmask;
            d->masks_valid = 1u;
            d->used = used;
            r->topo_dirty = 1u;
            audren_sdest_clear_dirty(r, id);
        } else {
            if (d->mix != new_mix) {
                d->mix = new_mix;
                r->topo_dirty = 1u;
            }
            d->used = used;
            if (!raw_dst || !d->raw_valid || memcmp(raw_dst, q + 8, 0x60u) != 0) {
                if (raw_dst) {
                    memcpy(raw_dst, q + 8, 0x60u);
                    d->raw_valid = 1u;
                }
                uint32_t vmask = 0u;
                for (int k = 0; k < MIXBUF_MAX; k++) {
                    float v = le_ldf32(q + 8 + k * 4);
                    d->vol[k] = v;
                    if (v != 0.0f) vmask |= (1u << k);
                }
                if (!d->masks_valid) {
                    d->prev_mask   = audren_calc_vec_mask(d->prev);
                    d->masks_valid = 1u;
                }
                d->vol_mask = vmask;
                audren_sdest_mark_dirty(r, id);
            }
        }
    }
    r->prev_sync_tracked = 1u;
}

static void update_mix_be(AudioRenderer *r, const uint8_t *p, int id) {
    if (id < 0 || (uint32_t)id >= r->nmix) return;
    Mix *m = &r->mix[id];
    uint8_t used = p[12];
    if (!used) {
        if (m->used) {
            m->used = 0;
            m->raw_valid = 0;
            m->raw_bufs = 0;
            m->masks_valid = 0;
            r->topo_dirty = 1u;
        }
        return;
    }
    uint8_t old_used = m->used;
    int32_t old_dest = m->dest;
    uint32_t old_split = m->dest_splitter;

    uint32_t bufs = le_ld32(p + 8);
    if (bufs > MIXBUF_MAX) bufs = MIXBUF_MAX;
    int32_t dest = (int32_t)le_ld32(p + 0x924);
    uint32_t dest_splitter = le_ld32(p + 0x928);

    m->used          = used;
    m->volume        = le_ldf32(p + 0);
    m->bufs          = bufs;
    m->dest          = dest;
    m->dest_splitter = dest_splitter;
    if (!old_used || dest != old_dest || dest_splitter != old_split) {
        r->topo_dirty = 1u;
    }

    if (id != 0 && dest >= 0 && (uint32_t)dest < r->nmix && bufs > 0u) {
        size_t vol_bytes = (size_t)bufs * (MIXBUF_MAX * 4u);
        uint8_t *raw_dst = r->raw_mix ? (r->raw_mix + (size_t)id * 0x900u) : NULL;
        if (!raw_dst || !m->raw_valid || m->raw_bufs < bufs || memcmp(raw_dst, p + 0x24, vol_bytes) != 0) {
            if (raw_dst) {
                memcpy(raw_dst, p + 0x24, vol_bytes);
                m->raw_valid = 1u;
                m->raw_bufs  = (uint8_t)bufs;
            }
            for (uint32_t row = 0; row < bufs; row++) {
                float *dst_row = m->vol + row * MIXBUF_MAX;
                const uint8_t *src_row = p + 0x24 + row * MIXBUF_MAX * 4u;
                uint32_t rmask = 0u;
                for (int col = 0; col < MIXBUF_MAX; col++) {
                    float v = le_ldf32(src_row + col * 4);
                    dst_row[col] = v;
                    if (v != 0.0f) rmask |= (1u << col);
                }
                m->row_mask[row] = rmask;
            }
            m->masks_valid = 1u;
        }
    }
    if (!m->buf) m->buf = audio_alloc_f32_aligned((size_t)MIXBUF_MAX * r->sample_count);
}

static void audren_request_update(AudioRenderer *r, HleIpcReq *req) {
    HleIpcBuf *in = ipc_in_buf(req, 0);
    HleIpcBuf *out = ipc_out_buf(req, 0);
    if (!in || !out || !in->addr || !out->addr || in->size < 0x40 || out->size < 0x40) return;

    const uint8_t *ip = (const uint8_t *)g_cptr(in->addr);
    uint8_t *op = (uint8_t *)g_ptr(out->addr);
    uint32_t rev         = le_ld32(ip + 0);
    uint32_t behavior_sz = le_ld32(ip + 4);
    uint32_t pools_sz    = le_ld32(ip + 8);
    uint32_t voices_sz   = le_ld32(ip + 12);
    uint32_t chans_sz    = le_ld32(ip + 16);
    uint32_t effects_sz  = le_ld32(ip + 20);
    uint32_t mixes_sz    = le_ld32(ip + 24);
    uint32_t sinks_sz    = le_ld32(ip + 28);
    uint32_t perf_sz     = le_ld32(ip + 32);
    uint32_t total_in    = le_ld32(ip + 60);

    uint32_t npools   = pools_sz / 0x20u;
    uint32_t nvoices  = voices_sz / 0x170u;
    uint32_t neffects = effects_sz / 0xC0u;
    uint32_t nchans   = chans_sz / 0x70u;
    uint32_t nsinks   = sinks_sz / 0x140u;
    if (nvoices > r->voices) nvoices = r->voices;
    if (nchans > r->voices) nchans = r->voices;

    // Targeted zeroing of output header + memory pools before taking r->lock
    memset(op, 0, 0x40u);
    le_st32(op + 0, rev);
    uint32_t o = 0x40u;

    const uint8_t *pin = ip + 0x40u + behavior_sz;
    le_st32(op + 8, npools * 0x10u);
    for (uint32_t i = 0; i < npools && o + 0x10u <= out->size; i++, o += 0x10u) {
        uint32_t st = le_ld32(pin + i * 0x20u + 0x10u);
        le_st32(op + o, st == 4u ? 5u : (st == 2u ? 3u : st));
        le_st32(op + o + 4u, 0u);
        le_st64(op + o + 8u, 0ull);
    }

    audren_waiting_inc(&r->update_waiting);
    wiiu_mutex_lock(r->lock);
    audren_waiting_dec(&r->update_waiting);

    // Channel resources (raw-LE dirty tracking skips unchanged 24-float rows)
    const uint8_t *cin = pin + pools_sz;
    for (uint32_t i = 0; i < nchans; i++) {
        const uint8_t *c = cin + i * 0x70u;
        uint32_t id = le_ld32(c);
        if (id >= r->voices) continue;
        ChanRes *cr = &r->chres[id];
        uint8_t used = c[0x64];
        cr->used = used;
        if (used) {
            uint8_t *raw_dst = r->raw_chres ? (r->raw_chres + (size_t)id * 0x60u) : NULL;
            if (!raw_dst || !cr->raw_valid || memcmp(raw_dst, c + 4, 0x60u) != 0) {
                if (raw_dst) {
                    memcpy(raw_dst, c + 4, 0x60u);
                    cr->raw_valid = 1u;
                }
                uint32_t mmask = 0u;
                for (int k = 0; k < MIXBUF_MAX; k++) {
                    float v = le_ldf32(c + 4 + k * 4);
                    cr->mix[k] = v;
                    if (v != 0.0f) mmask |= (1u << k);
                }
                if (!cr->masks_valid) {
                    cr->prev_mask   = audren_calc_vec_mask(cr->prev);
                    cr->masks_valid = 1u;
                }
                cr->mix_mask = mmask;
                audren_chres_mark_dirty(r, id);
            }
        }
    }

    // Voices
    const uint8_t *vin = cin + chans_sz;
    uint32_t v_start = o;
    for (uint32_t i = 0; i < r->voices; i++) r->voice[i].in_use = 0;
    for (uint32_t i = 0; i < nvoices && o + 0x10u <= out->size; i++, o += 0x10u) {
        const uint8_t *v = vin + i * 0x170u;
        if (v[9]) {
            update_voice_be(r, &r->voice[i], v, op + o);
        } else {
            le_st64(op + o + 0u, 0ull);
            le_st64(op + o + 8u, 0ull);
        }
    }
    le_st32(op + 12, o - v_start);

    // Effects (raw-LE dirty tracking skips static EffectInParameter records)
    const uint8_t *ein = vin + voices_sz;
    uint32_t e_start = o;
    uint32_t parsed_fx = 0u;
    const float inv16384 = 1.0f / 16384.0f;
    for (uint32_t i = 0; i < neffects && o + 0x10u <= out->size; i++, o += 0x10u) {
        const uint8_t *e = ein + i * 0xC0u;
        le_st64(op + o + 0u, 0ull);
        le_st64(op + o + 8u, 0ull);
        op[o] = e[2] ? 3u : 4u;
        if (i >= MAX_EFFECTS) continue;
        parsed_fx = i + 1u;
        Effect *fx = &r->fx[i];
        uint8_t type   = e[0];
        uint8_t is_new = e[1];
        if (type == 0u && is_new == 0u && fx->type == 0u) continue;
        uint8_t *raw_dst = (r->raw_fx && i < r->raw_fx_cap) ? (r->raw_fx + (size_t)i * 0xC0u) : NULL;
        if (!is_new && raw_dst && fx->raw_valid && memcmp(raw_dst, e, 0xC0u) == 0) {
            continue;
        }
        uint8_t  old_type   = fx->type;
        int32_t  old_mix_id = fx->mix_id;
        uint32_t old_order  = fx->order;
        uint8_t  en         = e[2];
        if (is_new || fx->type != type) {
            memset(fx, 0, sizeof *fx);
        }
        if (raw_dst) {
            memcpy(raw_dst, e, 0xC0u);
            fx->raw_valid = 1u;
        }
        fx->type    = type;
        fx->enabled = en;
        fx->mix_id  = (int32_t)le_ld32(e + 4);
        fx->order   = le_ld32(e + 0x18);
        if (fx->type != old_type || fx->mix_id != old_mix_id || fx->order != old_order) {
            r->topo_dirty = 1u;
        }
        const uint8_t *d = e + 0x20;
        if (type == 1u) { // BufferMixer
            memcpy(fx->in,  d + 0x00, 24);
            memcpy(fx->out, d + 0x18, 24);
            for (int c = 0; c < 24; c++) fx->bm_vol[c] = le_ldf32(d + 0x30 + c * 4);
            uint32_t ch = le_ld32(d + 0x90);
            fx->ch = ch > 24u ? 24u : ch;
        } else if (type == 2u) { // Aux
            memcpy(fx->in,  d + 0x00, 24);
            memcpy(fx->out, d + 0x18, 24);
            uint32_t ch = le_ld32(d + 0x30);
            fx->ch          = ch > 24u ? 24u : ch;
            fx->send_info   = le_ld64(d + 0x40);
            fx->return_info = le_ld64(d + 0x50);
        } else if (type == 3u || type == 4u || type == 5u) { // Delay, Reverb, I3dl2Reverb
            memcpy(fx->in,  d + 0x00, 6);
            memcpy(fx->out, d + 0x06, 6);
            uint32_t ch = le_ld16(d + 0x0E);
            fx->ch = ch > 6u ? 6u : ch;
        } else if (type == 6u) { // BiquadFilter
            memcpy(fx->in,  d + 0x00, 6);
            memcpy(fx->out, d + 0x06, 6);
            if (en) {
                for (int k = 0; k < 3; k++) fx->bq_b[k] = (float)(int16_t)le_ld16(d + 0x0C + k * 2) * inv16384;
                for (int k = 0; k < 2; k++) fx->bq_a[k] = (float)(int16_t)le_ld16(d + 0x12 + k * 2) * inv16384;
            }
            uint32_t ch = d[0x16];
            fx->ch = ch > 6u ? 6u : ch;
            if (is_new) memset(fx->bq_s, 0, sizeof fx->bq_s);
        } else {
            fx->ch = 0u;
        }
    }
    if (r->nfx != parsed_fx) {
        r->nfx = parsed_fx;
        r->topo_dirty = 1u;
    }
    le_st32(op + 20, o - e_start);

    // Splitters
    const uint8_t *min = ein + effects_sz;
    static int s_hdr_diag = 0;
    if (r->splitters && le_ld32(min) == 0x48444E53u) { // "SNDH"
        update_splitters_be(r, min);
    } else if (s_hdr_diag < 2 && r->splitters) {
        s_hdr_diag++;
        LOG("[audio-diag] at ein+effects_sz: magic=0x%08x (want SNDH) splitters=%u dests=%u effects_sz=%u mixes_sz=%u\n",
            le_ld32(min), r->splitters, r->split_dests, effects_sz, mixes_sz);
    }

    // Mixes & Sinks
    if (total_in <= in->size && total_in >= perf_sz + sinks_sz + mixes_sz) {
        const uint8_t *sin = ip + total_in - perf_sz - sinks_sz;
        min = sin - mixes_sz;
        if ((((r->revision >> 24) & 0xFFu) - '0') >= 7u && le_ld32(min) == 0xCAFEBABEu) {
            uint32_t n = le_ld32(min + 4);
            for (uint32_t i = 0; i < n; i++) {
                const uint8_t *m = min + 0x20u + i * 0x930u;
                update_mix_be(r, m, (int32_t)le_ld32(m + 16));
            }
        } else {
            for (uint32_t i = 0; i < mixes_sz / 0x930u; i++) {
                update_mix_be(r, min + i * 0x930u, (int)i);
            }
        }
        uint32_t sink_out_bytes = nsinks * 0x20u;
        le_st32(op + 28, sink_out_bytes);
        if (o < out->size && sink_out_bytes > 0u) {
            uint32_t avail = (uint32_t)(out->size - o);
            memset(op + o, 0, sink_out_bytes < avail ? sink_out_bytes : avail);
        }
        for (uint32_t i = 0; i < nsinks; i++, o += 0x20u) {
            const uint8_t *s = sin + i * 0x140u;
            if (s[0] == 1) {
                r->sink_used = s[1];
                uint32_t n = le_ld32(s + 0x120u);
                r->sink_inputs = n > 6 ? 6 : (uint8_t)n;
                memcpy(r->sink_input, s + 0x124u, 6);
            }
        }
    }

    // Recompute mix_depth, per-mix sorted effect indices, and Aux list ONLY when topology changed
    if (r->topo_dirty != 0u) {
        int32_t maxd = 0;
        for (uint32_t m = 0; m < r->nmix; m++) {
            r->mix[m].fx_count = 0u;
            if (m == 0u || !r->mix[m].used) {
                r->mix[m].depth = 0;
            } else {
                int32_t d = (int32_t)mix_depth(r, m, 0);
                r->mix[m].depth = d;
                if (d > maxd) maxd = d;
            }
        }
        r->max_mix_depth = maxd;
        r->aux_fx_count = 0u;
        uint32_t nfx = r->nfx < MAX_EFFECTS ? r->nfx : MAX_EFFECTS;
        for (uint32_t i = 0; i < nfx; i++) {
            Effect *fx = &r->fx[i];
            if (fx->type == 0u) continue;
            if (fx->type == 2u && r->aux_fx_count < MAX_EFFECTS) {
                r->aux_fx_idxs[r->aux_fx_count++] = (uint8_t)i;
            }
            if (fx->mix_id >= 0 && (uint32_t)fx->mix_id < r->nmix) {
                Mix *ms = &r->mix[fx->mix_id];
                if (ms->fx_count < MAX_EFFECTS) {
                    ms->fx_idxs[ms->fx_count++] = (uint8_t)i;
                }
            }
        }
        for (uint32_t m = 0; m < r->nmix; m++) {
            Mix *ms = &r->mix[m];
            for (uint32_t i = 1; i < ms->fx_count; i++) {
                uint8_t key = ms->fx_idxs[i];
                uint32_t key_ord = r->fx[key].order;
                int32_t j = (int32_t)i - 1;
                while (j >= 0 && r->fx[ms->fx_idxs[j]].order > key_ord) {
                    ms->fx_idxs[j + 1] = ms->fx_idxs[j];
                    j--;
                }
                ms->fx_idxs[j + 1] = key;
            }
        }
        r->topo_dirty = 0u;
    }

    // Keep Aux send/return headers zeroed even when mix is silent and topology is unchanged
    for (uint32_t k = 0; k < r->aux_fx_count; k++) {
        Effect *fx = &r->fx[r->aux_fx_idxs[k]];
        if (audio_guest_range_ok(fx->send_info, 0x50ull)) {
            g_st32(fx->send_info + 0x40ull, 0u);
            g_st32(fx->send_info + 0x44ull, 0u);
            g_st32(fx->send_info + 0x4Cull, 0u);
        }
        if (audio_guest_range_ok(fx->return_info, 0x50ull)) {
            g_st32(fx->return_info + 0x40ull, 0u);
            g_st32(fx->return_info + 0x44ull, 0u);
            g_st32(fx->return_info + 0x4Cull, 0u);
        }
    }

    uint64_t elapsed = r->elapsed_frames;
    wiiu_mutex_unlock(r->lock);

    uint32_t perf_out = perf_sz ? 0x10u : 0u;
    uint32_t tail_zero = perf_out + 0xB0u;
    if (o < out->size) {
        uint32_t avail = (uint32_t)(out->size - o);
        memset(op + o, 0, tail_zero < avail ? tail_zero : avail);
    }
    le_st32(op + 32, perf_out);
    o += perf_out;
    le_st32(op + 4, 0xB0u); // behavior/error info
    o += 0xB0u;
    if ((((r->revision >> 24) & 0xFFu) - '0') >= 5u) {
        le_st32(op + 40, 0x10u);
        if (o + 0x10u <= out->size) {
            le_st64(op + o, elapsed);
            le_st64(op + o + 8u, 0ull);
        }
        o += 0x10u;
    }
    le_st32(op + 60, o);
}

typedef struct AudioOut AudioOut;
static AudioOut *g_active_audouts[4];

static void audren_close(HleService *s) {
    AudioRenderer *r = (AudioRenderer *)s->state;
    if (!r) return;
    s->state = NULL;
    int slot = r->active_slot;
    bool owned = (slot < 0);
    if (slot >= 0 && slot < 4) {
        if (g_active_audio_lock) wiiu_mutex_lock(g_active_audio_lock);
        owned = AUDIO_CAS_PTR(&g_active_renderers[slot], r, NULL);
        if (g_active_audio_lock) wiiu_mutex_unlock(g_active_audio_lock);
    }
    if (!owned) {
        // audio_wiiu_shutdown_bounded() already claimed this renderer for teardown;
        // do NOT join or free concurrently (zero double-join / UAF!).
        return;
    }
    __atomic_store_n(&r->quit, true, __ATOMIC_RELEASE);
    if (r->thread) { wiiu_thread_join(r->thread); r->thread = NULL; }
    ax_stream_close(&r->ax);
    for (uint32_t m = 0; m < r->nmix; m++) free(r->mix[m].buf);
    free(r->voice); free(r->chres); free(r->chst); free(r->mix);
    free(r->split); free(r->sdest); free(r->fx_tmp);
    free(r->raw_mix); free(r->raw_chres); free(r->raw_sdest); free(r->raw_fx);
    if (r->lock) wiiu_mutex_destroy(r->lock);
    free(r);
}

static void audio_renderer_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    AudioRenderer *r = s ? (AudioRenderer *)s->state : NULL;
    if (!r) {
        resp->result = MAKE_RESULT(153, 2);
        return;
    }
    switch (req->cmd) {
    case 0: ipc_out_u32(resp, 0, r->sample_rate); break;
    case 1: ipc_out_u32(resp, 0, r->sample_count); break;
    case 2: ipc_out_u32(resp, 0, r->mix_buffers); break;
    case 3: ipc_out_u32(resp, 0, __atomic_load_n(&r->state, __ATOMIC_ACQUIRE)); break;
    case 4: case 10: audren_request_update(r, req); break;
    case 5: __atomic_store_n(&r->state, 0u, __ATOMIC_RELEASE); break;
    case 6: __atomic_store_n(&r->state, 1u, __ATOMIC_RELEASE); break;
    case 7: resp->copy_handles[resp->ncopy++] = r->event_handle; break;
    case 8: break;
    case 9: ipc_out_u32(resp, 0, 100u); break;
    default: break;
    }
}

static uint32_t g_auddev_evs[3];

static void audio_device_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: case 6: {
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 0x100) {
            g_zero(b->addr, 0x100);
            g_write(b->addr, "AudioTvOutput", 14);
        }
        ipc_out_u32(resp, 0, 1u);
        break;
    }
    case 3: case 10: {
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 14) g_write(b->addr, "AudioTvOutput", 14);
        break;
    }
    case 4: case 11: case 12: {
        int idx = (req->cmd == 4) ? 0 : (req->cmd == 11 ? 1 : 2);
        if (!g_auddev_evs[idx]) g_auddev_evs[idx] = hle_event_create(false);
        resp->copy_handles[resp->ncopy++] = g_auddev_evs[idx];
        break;
    }
    case 5: ipc_out_u32(resp, 0, 2u); break;
    case 8: ipc_out_f32(resp, 0, 1.0f); break;
    default: break;
    }
}

static void audren_u_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: { // OpenAudioRenderer
#ifdef __WIIU__
        AudioRenderer *r = (AudioRenderer *)memalign(16, (sizeof *r + 15u) & ~(size_t)15u);
        if (r) memset(r, 0, sizeof *r);
#else
        AudioRenderer *r = (AudioRenderer *)calloc(1, sizeof *r);
#endif
        if (!r) {
            LOG("[audren] OOM allocating AudioRenderer\n");
            resp->result = MAKE_RESULT(153, 4);
            break;
        }
        r->sample_rate  = ipc_in_u32(req, 0);  if (!r->sample_rate) r->sample_rate = 48000u;
        r->sample_count = ipc_in_u32(req, 4);  if (!r->sample_count) r->sample_count = 240u;
        {
            uint32_t eff_n = r->sample_count > 1024u ? 1024u : r->sample_count;
            r->inv_N       = eff_n ? (1.0f / (float)eff_n) : 0.0f;
            r->inv_N_for   = eff_n;
        }
        r->prev_sync_tracked = 1u;
        r->mix_buffers  = ipc_in_u32(req, 8);
        r->submixes     = ipc_in_u32(req, 12);
        r->voices       = ipc_in_u32(req, 16); if (r->voices == 0 || r->voices > 256u) r->voices = 128u;
        r->sinks        = ipc_in_u32(req, 20);
        r->effects      = ipc_in_u32(req, 24);
        r->perf_frames  = ipc_in_u32(req, 28);
        r->splitters    = ipc_in_u32(req, 36); if (r->splitters > 512u) r->splitters = 512u;
        r->split_dests  = ipc_in_u32(req, 40); if (r->split_dests > 2048u) r->split_dests = 2048u;
        r->revision     = ipc_in_u32(req, 48);
        r->state        = 1;
        r->nmix         = r->submixes + 1u;
        r->lock         = wiiu_mutex_create();
        r->voice        = (Voice *)calloc(r->voices, sizeof(Voice));
        r->chres        = (ChanRes *)calloc(r->voices, sizeof(ChanRes));
        r->chst         = (ChanState *)calloc(r->voices, sizeof(ChanState));
        r->mix          = (Mix *)calloc(r->nmix, sizeof(Mix));
        r->split        = (Splitter *)calloc(r->splitters ? r->splitters : 1u, sizeof(Splitter));
        r->sdest        = (SplitDest *)calloc(r->split_dests ? r->split_dests : 1u, sizeof(SplitDest));
        r->topo_dirty   = 1u;
        r->raw_mix      = (uint8_t *)calloc(r->nmix, 0x900u);
        r->raw_chres    = (uint8_t *)calloc(r->voices, 0x60u);
        r->raw_sdest    = (uint8_t *)calloc(r->split_dests ? r->split_dests : 1u, 0x60u);
        r->raw_fx_cap   = (r->effects > 0u && r->effects < MAX_EFFECTS) ? r->effects : MAX_EFFECTS;
        r->raw_fx       = (uint8_t *)calloc(r->raw_fx_cap, 0xC0u);
        uint32_t fx_n   = r->sample_count > 1024u ? 1024u : r->sample_count;
        r->fx_tmp       = audio_alloc_f32_aligned((size_t)MIXBUF_MAX * fx_n);
        if (!r->lock || !r->voice || !r->chres || !r->chst || !r->mix ||
            !r->split || !r->sdest || !r->raw_mix || !r->raw_chres ||
            !r->raw_sdest || !r->raw_fx || !r->fx_tmp) {
            LOG("[audren] OOM allocating AudioRenderer buffers (voices=%u nmix=%u sdest=%u)\n",
                r->voices, r->nmix, r->split_dests);
            free(r->voice); free(r->chres); free(r->chst); free(r->mix);
            free(r->split); free(r->sdest); free(r->fx_tmp);
            free(r->raw_mix); free(r->raw_chres); free(r->raw_sdest); free(r->raw_fx);
            if (r->lock) wiiu_mutex_destroy(r->lock);
            free(r);
            resp->result = MAKE_RESULT(153, 4);
            break;
        }
        for (uint32_t i = 0; i < r->split_dests; i++) r->sdest[i].mix = 0x7FFFFFFF;

        HleService *svc = hle_service_new("IAudioRenderer", audio_renderer_handler, r);
        if (!svc) {
            LOG("[audren] OOM allocating IAudioRenderer service object\n");
            free(r->voice); free(r->chres); free(r->chst); free(r->mix);
            free(r->split); free(r->sdest); free(r->fx_tmp);
            free(r->raw_mix); free(r->raw_chres); free(r->raw_sdest); free(r->raw_fx);
            if (r->lock) wiiu_mutex_destroy(r->lock);
            free(r);
            resp->result = MAKE_RESULT(153, 4);
            break;
        }
        r->event_handle = hle_event_create(false);
        // ax_stream_open() runs inside audren_worker_main() on Core 2 (WIIU_CORE_IO)
        // Prio 8 (strictly above AcnhGx2Owner=10) eliminates cross-core PI inversions & ax_cur_delta drift.
        __atomic_store_n(&r->exited, 0u, __ATOMIC_RELAXED);
        r->active_slot = -1;
        r->thread = wiiu_thread_create("ACNHAudrenC2", audren_worker_main, r, 32768, 8, WIIU_CORE_IO);
        for (int i = 0; i < 4; i++) {
            if (AUDIO_CAS_PTR(&g_active_renderers[i], NULL, r)) {
                r->active_slot = i;
                break;
            }
        }

        LOG("[audren] opened %u Hz, %u smp/frame, %u voices, %u mixes, %u splitters (%u dests), %u fx, rev=0x%08x (Core 2 AX)\n",
            r->sample_rate, r->sample_count, r->voices, r->nmix, r->splitters, r->split_dests, r->effects, r->revision);
        svc->on_close = audren_close;
        hle_ipc_return_object(resp, svc);
        break;
    }
    case 1: { // GetWorkBufferSize
        uint64_t samples = ipc_in_u32(req, 4);
        uint64_t mbufs   = ipc_in_u32(req, 8);
        uint64_t voices  = ipc_in_u32(req, 16);
        uint64_t effects = ipc_in_u32(req, 24);
        uint64_t size = 0x10000ull + voices * 0x1000ull + (mbufs + 6ull) * samples * 8ull + effects * 0x4000ull;
        ipc_out_u64(resp, 0, (size + 0xFFFull) & ~0xFFFull);
        break;
    }
    case 2: case 4:
        hle_ipc_return_object(resp, hle_service_new("IAudioDevice", audio_device_handler, NULL));
        break;
    default:
        break;
    }
}

// ============================================================================
// 3. audout:u (Direct PCM16 output backed by Wii U AX voices on Core 2)
// ============================================================================
struct AudioOut {
    uint32_t       rate, channels, state;
    uint64_t       tags[32], sizes[32], datas[32];
    int            queued, released_n;
    uint64_t       released[32];
    uint32_t       ev_handle;
    uint64_t       played;
    WiiuMutex     *lock;
    WiiuCond      *cv;
    AxStereoStream    ax;
    WiiuThread       *thread;
    int               active_slot;
    volatile bool     quit;
    volatile uint32_t exited;
};

static void audout_worker_main(void *arg) {
    AudioOut *a = (AudioOut *)arg;
    // Always open sndcore2 AX on Core 2 (WIIU_CORE_IO)
    ax_stream_open(&a->ax, a->rate);
    int16_t lbuf[1024], rbuf[1024];
    int16_t zbuf[240];
    memset(zbuf, 0, sizeof zbuf);
    uint32_t ch = a->channels ? a->channels : 2u;
    // AX ring starts zeroed; only drain silence after non-zero audio has been pushed.
    uint32_t silence_rem = 0u;
    uint32_t last_cur = 0u;
    uint64_t last_cur_ns = wiiu_time_ns();

    while (!__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE)) {
        wiiu_mutex_lock(a->lock);
        uint64_t sz = 0, tag = 0, data_ga = 0;
        bool woke_from_wait = false;
        while (!__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE) &&
               (__atomic_load_n(&a->state, __ATOMIC_ACQUIRE) != 0u || a->queued == 0)) {
            if (!a->ax.started || silence_rem == 0u) {
                wiiu_cond_wait(a->cv, a->lock);
                woke_from_wait = true;
                continue;
            }
            // Ring still has tail audio: break out to feed silence until the 4096-sample ring is clean
            break;
        }
        if (__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE)) {
            wiiu_mutex_unlock(a->lock);
            break;
        }
        if (__atomic_load_n(&a->state, __ATOMIC_ACQUIRE) == 0u && a->queued > 0) {
            sz = a->sizes[0];
            tag = a->tags[0];
            data_ga = a->datas[0];
        }
        wiiu_mutex_unlock(a->lock);

        if (woke_from_wait && a->ax.started) {
            (void)ax_stream_queued_samples_cur(&a->ax, &last_cur);
            last_cur_ns = wiiu_time_ns();
        }

        if (!sz) {
            // Drain silence through the looping AX ring so stale audio never replays, then sleep on condvar
            if (a->ax.started && silence_rem > 0u) {
                uint32_t cur = 0u;
                uint32_t q = ax_stream_queued_samples_cur(&a->ax, &cur);
                uint64_t now = wiiu_time_ns();
                if (cur != last_cur) {
                    last_cur = cur;
                    last_cur_ns = now;
                }
                if (now - last_cur_ns > 20000000ull) {
                    silence_rem = 0u;
                } else if (q < 1440u) {
                    ax_stream_push_planar(&a->ax, zbuf, zbuf, 240u);
                    silence_rem = (silence_rem > 240u) ? (silence_rem - 240u) : 0u;
                }
                if (__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE)) break;
                wiiu_mutex_lock(a->lock);
                if (!__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE) &&
                    (__atomic_load_n(&a->state, __ATOMIC_ACQUIRE) != 0u || a->queued == 0) && silence_rem > 0u) {
                    wiiu_cond_timedwait_ns(a->cv, a->lock, 5000000ull);
                }
                wiiu_mutex_unlock(a->lock);
            }
            continue;
        }
        uint64_t total_frames = sz / (2u * ch);
        uint64_t done = 0;
        const uint8_t *src = audio_guest_range_ok(data_ga, sz) ? (const uint8_t *)g_cptr(data_ga) : NULL;

        while (done < total_frames && !__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE)) {
            uint32_t chunk = (uint32_t)((total_frames - done) > 1024u ? 1024u : (total_frames - done));
            if (src) {
                for (uint32_t i = 0; i < chunk; i++) {
                    const uint8_t *p = src + (done + i) * ch * 2u;
                    lbuf[i] = (int16_t)le_ld16(p);
                    rbuf[i] = (ch >= 2) ? (int16_t)le_ld16(p + 2) : lbuf[i];
                }
            } else {
                memset(lbuf, 0, chunk * sizeof(int16_t));
                memset(rbuf, 0, chunk * sizeof(int16_t));
            }
            if (a->ax.started) {
                // 20 ms AX DSP-freeze watchdog (matching audren_worker_main) so audout_worker_main
                // falls back to monotonic pacing instead of spinning forever if AX cursor freezes.
                bool dsp_frozen = false;
                uint32_t cur = 0u;
                uint32_t q = ax_stream_queued_samples_cur(&a->ax, &cur);
                uint64_t now = wiiu_time_ns();
                if (cur != last_cur) {
                    last_cur = cur;
                    last_cur_ns = now;
                }
                while (q > (AX_RING_SAMPLES / 2u) && !__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE)) {
                    if (now - last_cur_ns > 20000000ull) {
                        dsp_frozen = true;
                        break;
                    }
                    wiiu_sleep_ns(2000000ull);
                    q = ax_stream_queued_samples_cur(&a->ax, &cur);
                    now = wiiu_time_ns();
                    if (cur != last_cur) {
                        last_cur = cur;
                        last_cur_ns = now;
                    }
                }
                if (__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE)) break;
                if (dsp_frozen) {
                    wiiu_sleep_ns((uint64_t)chunk * 1000000000ull / (a->rate ? a->rate : 48000u));
                } else {
                    ax_stream_push_planar(&a->ax, lbuf, rbuf, chunk);
                    silence_rem = AX_RING_SAMPLES;
                }
            } else {
                wiiu_sleep_ns((uint64_t)chunk * 1000000000ull / (a->rate ? a->rate : 48000u));
            }
            done += chunk;
        }

        if (__atomic_load_n(&a->quit, __ATOMIC_ACQUIRE)) break;
        wiiu_mutex_lock(a->lock);
        if (a->queued > 0 && a->tags[0] == tag) {
            if (a->released_n < 32) a->released[a->released_n++] = tag;
            memmove(a->tags,  a->tags  + 1, (size_t)(a->queued - 1) * 8u);
            memmove(a->sizes, a->sizes + 1, (size_t)(a->queued - 1) * 8u);
            memmove(a->datas, a->datas + 1, (size_t)(a->queued - 1) * 8u);
            a->queued--;
            a->played += total_frames;
        }
        wiiu_mutex_unlock(a->lock);
        if (a->ev_handle) hle_event_signal(a->ev_handle);
    }
    // Close & silence AX voices on Core 2 (the exact core that initialized AX), matching audren_worker_main.
    ax_stream_close(&a->ax);
    __atomic_store_n(&a->exited, 1u, __ATOMIC_RELEASE);
}

static void audout_close(HleService *s) {
    AudioOut *a = (AudioOut *)s->state;
    if (!a) return;
    s->state = NULL;
    int slot = a->active_slot;
    bool owned = (slot < 0);
    if (slot >= 0 && slot < 4) {
        if (g_active_audio_lock) wiiu_mutex_lock(g_active_audio_lock);
        owned = AUDIO_CAS_PTR(&g_active_audouts[slot], a, NULL);
        if (g_active_audio_lock) wiiu_mutex_unlock(g_active_audio_lock);
    }
    if (!owned) {
        // audio_wiiu_shutdown_bounded() already claimed this audout for teardown;
        // do NOT join or free concurrently (zero double-join / UAF!).
        return;
    }
    if (a->lock) wiiu_mutex_lock(a->lock);
    __atomic_store_n(&a->quit, true, __ATOMIC_RELEASE);
    if (a->cv) wiiu_cond_broadcast(a->cv);
    if (a->lock) wiiu_mutex_unlock(a->lock);
    if (a->thread) { wiiu_thread_join(a->thread); a->thread = NULL; }
    ax_stream_close(&a->ax);
    if (a->cv) wiiu_cond_destroy(a->cv);
    if (a->lock) wiiu_mutex_destroy(a->lock);
    free(a);
}

static void audio_out_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    AudioOut *a = s ? (AudioOut *)s->state : NULL;
    if (!a) {
        resp->result = MAKE_RESULT(153, 2);
        return;
    }
    switch (req->cmd) {
    case 0: ipc_out_u32(resp, 0, __atomic_load_n(&a->state, __ATOMIC_ACQUIRE)); break;
    case 1:
        wiiu_mutex_lock(a->lock);
        __atomic_store_n(&a->state, 0u, __ATOMIC_RELEASE);
        wiiu_cond_signal(a->cv);
        wiiu_mutex_unlock(a->lock);
        break;
    case 2:
        wiiu_mutex_lock(a->lock);
        __atomic_store_n(&a->state, 1u, __ATOMIC_RELEASE);
        wiiu_cond_signal(a->cv);
        wiiu_mutex_unlock(a->lock);
        break;
    case 3: case 7: { // AppendAudioOutBuffer(tag) <- {next, samples, capacity, size, offset}
        HleIpcBuf *b = ipc_in_buf(req, 0);
        uint64_t tag = ipc_in_u64(req, 0);
        uint64_t samples = 0, size = 4096, offset = 0;
        if (b && b->addr && b->size >= 0x28) {
            samples = g_ld64(b->addr + 8);
            size    = g_ld64(b->addr + 24);
            offset  = g_ld64(b->addr + 32);
        }
        wiiu_mutex_lock(a->lock);
        if (a->queued < 32) {
            a->tags[a->queued]  = tag;
            a->sizes[a->queued] = size ? size : 4096u;
            a->datas[a->queued] = size ? (samples + offset) : 0;
            a->queued++;
            wiiu_cond_signal(a->cv);
        }
        wiiu_mutex_unlock(a->lock);
        break;
    }
    case 4: resp->copy_handles[resp->ncopy++] = a->ev_handle; break;
    case 5: case 8: { // GetReleasedAudioOutBuffers
        HleIpcBuf *b = ipc_out_buf(req, 0);
        wiiu_mutex_lock(a->lock);
        int n = a->released_n;
        int max_n = b ? (int)(b->size / 8u) : 0;
        if (n > max_n) n = max_n;
        if (b && b->addr && b->size) g_zero(b->addr, (size_t)b->size);
        for (int i = 0; b && b->addr && i < n; i++) g_st64(b->addr + (uint64_t)i * 8u, a->released[i]);
        memmove(a->released, a->released + n, (size_t)(a->released_n - n) * 8u);
        a->released_n -= n;
        wiiu_mutex_unlock(a->lock);
        ipc_out_u32(resp, 0, (uint32_t)n);
        break;
    }
    case 6:  ipc_out_u8(resp, 0, 0u); break;
    case 9:  ipc_out_u32(resp, 0, (uint32_t)a->queued); break;
    case 10: ipc_out_u64(resp, 0, a->played); break;
    case 11: ipc_out_u8(resp, 0, 1u); break;
    case 12: break;
    case 13: ipc_out_f32(resp, 0, 1.0f); break;
    default: break;
    }
}

static void audout_u_handler(HleService *s, HleIpcReq *req, HleIpcResp *resp) {
    (void)s;
    switch (req->cmd) {
    case 0: case 2: { // ListAudioOuts
        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 0x100) {
            g_zero(b->addr, 0x100);
            g_write(b->addr, "DeviceOut", 10);
        }
        ipc_out_u32(resp, 0, 1u);
        break;
    }
    case 1: case 3: { // OpenAudioOut
        AudioOut *a = (AudioOut *)calloc(1, sizeof *a);
        if (!a) {
            LOG("[audout] OOM allocating AudioOut\n");
            resp->result = MAKE_RESULT(153, 4);
            break;
        }
        a->rate = ipc_in_u32(req, 0);
        if (!a->rate) a->rate = 48000u;
        a->channels = ipc_in_u16(req, 4);
        if (a->channels != 1 && a->channels != 2 && a->channels != 6) a->channels = 2u;
        a->state = 1;
        a->lock = wiiu_mutex_create();
        a->cv = wiiu_cond_create();
        if (!a->lock || !a->cv) {
            LOG("[audout] OOM allocating AudioOut sync primitives\n");
            if (a->cv) wiiu_cond_destroy(a->cv);
            if (a->lock) wiiu_mutex_destroy(a->lock);
            free(a);
            resp->result = MAKE_RESULT(153, 4);
            break;
        }
        HleService *svc = hle_service_new("IAudioOut", audio_out_handler, a);
        if (!svc) {
            LOG("[audout] OOM allocating IAudioOut service object\n");
            wiiu_cond_destroy(a->cv);
            wiiu_mutex_destroy(a->lock);
            free(a);
            resp->result = MAKE_RESULT(153, 4);
            break;
        }
        a->ev_handle = hle_event_create(false);
        // ax_stream_open() runs inside audout_worker_main() on Core 2 (WIIU_CORE_IO)
        // Prio 9 (strictly above AcnhGx2Owner=10, below ACNHAudrenC2=8).
        __atomic_store_n(&a->exited, 0u, __ATOMIC_RELAXED);
        a->active_slot = -1;
        a->thread = wiiu_thread_create("ACNHAudoutC2", audout_worker_main, a, 32768, 9, WIIU_CORE_IO);
        for (int i = 0; i < 4; i++) {
            if (AUDIO_CAS_PTR(&g_active_audouts[i], NULL, a)) {
                a->active_slot = i;
                break;
            }
        }

        HleIpcBuf *b = ipc_out_buf(req, 0);
        if (b && b->addr && b->size >= 10) g_write(b->addr, "DeviceOut", 10);
        ipc_out_u32(resp, 0, a->rate);
        ipc_out_u32(resp, 4, a->channels);
        ipc_out_u32(resp, 8, 2u); // PCM16
        ipc_out_u32(resp, 12, 1u); // stopped
        svc->on_close = audout_close;
        hle_ipc_return_object(resp, svc);
        break;
    }
    default:
        break;
    }
}

static void audio_wiiu_wake_audout_nonblocking(AudioOut *ao) {
    if (!ao || !ao->cv) return;
    if (ao->lock) {
        // NEVER block on ao->lock during exit: an unwound guest thread could have held it.
        if (wiiu_mutex_trylock(ao->lock)) {
            wiiu_cond_broadcast(ao->cv);
            wiiu_mutex_unlock(ao->lock);
        }
    } else {
        wiiu_cond_broadcast(ao->cv);
    }
}

void audio_wiiu_signal_stop(void) {
    // Immediately silence movie PCM without blocking if g_movie_pcm_lock is contended.
    __atomic_store_n(&g_movie_pcm_active_flag, 0u, __ATOMIC_RELEASE);
    if (g_movie_pcm_lock && wiiu_mutex_trylock(g_movie_pcm_lock)) {
        bool was_active = false;
        uint64_t played = 0ull;
        audio_movie_pcm_stop_locked(&was_active, &played);
        wiiu_mutex_unlock(g_movie_pcm_lock);
        if (was_active) {
            LOG("[audio] movie PCM streaming stopped on exit (played=%llu samples / %.2fs)\n",
                (unsigned long long)played, (double)played / 48000.0);
        }
    }

    bool locked = (g_active_audio_lock != NULL) ? wiiu_mutex_trylock(g_active_audio_lock) : true;
    if (locked) {
        for (int i = 0; i < 4; i++) {
            AudioRenderer *r = __atomic_load_n(&g_active_renderers[i], __ATOMIC_ACQUIRE);
            if (r) {
                __atomic_store_n(&r->quit, true, __ATOMIC_RELEASE);
            }
            AudioOut *ao = __atomic_load_n(&g_active_audouts[i], __ATOMIC_ACQUIRE);
            if (ao) {
                __atomic_store_n(&ao->quit, true, __ATOMIC_RELEASE);
                audio_wiiu_wake_audout_nonblocking(ao);
            }
        }
        if (g_active_audio_lock) wiiu_mutex_unlock(g_active_audio_lock);
    }
}

void audio_wiiu_shutdown_bounded(uint64_t timeout_ns) {
    // Immediately silence movie PCM without blocking if g_movie_pcm_lock is contended.
    __atomic_store_n(&g_movie_pcm_active_flag, 0u, __ATOMIC_RELEASE);
    if (g_movie_pcm_lock && wiiu_mutex_trylock(g_movie_pcm_lock)) {
        bool was_active = false;
        uint64_t played = 0ull;
        audio_movie_pcm_stop_locked(&was_active, &played);
        wiiu_mutex_unlock(g_movie_pcm_lock);
        if (was_active) {
            LOG("[audio] movie PCM streaming stopped on exit (played=%llu samples / %.2fs)\n",
                (unsigned long long)played, (double)played / 48000.0);
        }
    }

    // Atomically claim every active slot via exchange(NULL) so neither audren_close() nor
    // audout_close() can race on joining/freeing the same AudioRenderer / AudioOut!
    AudioRenderer *claimed_r[4];
    AudioOut      *claimed_ao[4];
    for (int i = 0; i < 4; i++) {
        claimed_r[i] = AUDIO_XCHG_PTR(&g_active_renderers[i], NULL);
        if (claimed_r[i]) {
            __atomic_store_n(&claimed_r[i]->quit, true, __ATOMIC_RELEASE);
        }
        claimed_ao[i] = AUDIO_XCHG_PTR(&g_active_audouts[i], NULL);
        if (claimed_ao[i]) {
            __atomic_store_n(&claimed_ao[i]->quit, true, __ATOMIC_RELEASE);
            audio_wiiu_wake_audout_nonblocking(claimed_ao[i]);
        }
    }

    uint64_t start_ns = wiiu_time_ns();
    for (;;) {
        bool any_pending = false;
        for (int i = 0; i < 4; i++) {
            AudioRenderer *r = claimed_r[i];
            if (r && r->thread && __atomic_load_n(&r->exited, __ATOMIC_ACQUIRE) == 0u) {
                any_pending = true;
            }
            AudioOut *ao = claimed_ao[i];
            if (ao && ao->thread && __atomic_load_n(&ao->exited, __ATOMIC_ACQUIRE) == 0u) {
                any_pending = true;
                // Retry non-blocking wake in case audout_worker_main momentarily held ao->lock
                // right before entering wiiu_cond_wait() when audio_wiiu_signal_stop() ran.
                audio_wiiu_wake_audout_nonblocking(ao);
            }
        }
        if (!any_pending) break;

        uint64_t now_ns = wiiu_time_ns();
        uint64_t elapsed_ns = (now_ns >= start_ns) ? (now_ns - start_ns) : 0ull;
        if (timeout_ns == 0ull || elapsed_ns >= timeout_ns) {
            break;
        }
        uint64_t rem_ns = timeout_ns - elapsed_ns;
        wiiu_sleep_ns(rem_ns < 2000000ull ? rem_ns : 2000000ull);
    }

    // Join ONLY workers that actually exited before the deadline; never block on stuck threads.
    for (int i = 0; i < 4; i++) {
        AudioRenderer *r = claimed_r[i];
        if (r) {
            if (r->thread) {
                if (__atomic_load_n(&r->exited, __ATOMIC_ACQUIRE) != 0u) {
                    wiiu_thread_join(r->thread);
                    r->thread = NULL;
                } else {
                    LOG("[audio] shutdown timeout: skipping join on ACNHAudrenC2[%d]\n", i);
                }
            }
#ifndef __WIIU__
            if (!r->thread) {
                ax_stream_close(&r->ax);
            }
#endif
        }

        AudioOut *ao = claimed_ao[i];
        if (ao) {
            if (ao->thread) {
                if (__atomic_load_n(&ao->exited, __ATOMIC_ACQUIRE) != 0u) {
                    wiiu_thread_join(ao->thread);
                    ao->thread = NULL;
                } else {
                    LOG("[audio] shutdown timeout: skipping join on ACNHAudoutC2[%d]\n", i);
                }
            }
#ifndef __WIIU__
            if (!ao->thread) {
                ax_stream_close(&ao->ax);
            }
#endif
        }
    }

    // Best-effort non-blocking close of movie PCM handle if it was busy during signal_stop.
    if (g_movie_pcm_lock && wiiu_mutex_trylock(g_movie_pcm_lock)) {
        audio_movie_pcm_stop_locked(NULL, NULL);
        wiiu_mutex_unlock(g_movie_pcm_lock);
    }

#ifndef __WIIU__
    if (g_ax_lock && wiiu_mutex_trylock(g_ax_lock)) {
        g_ax_inited = false;
        wiiu_mutex_unlock(g_ax_lock);
    }
#endif
    // On __WIIU__: intentionally do NOT call AXQuit() on Core 1!
    // AXInitWithParams() runs on Core 2; cross-core AXQuit() after foreground release
    // hangs inside sndcore2.rpl. Both Core 2 workers already closed their AX voices via
    // ax_stream_close() on Core 2, and _Exit(0) cleanly resets DSP (matching Minecraft Wii U).
}

void audio_wiiu_shutdown(void) {
    audio_wiiu_shutdown_bounded(200000000ull);
}

void svc_audio_register(void) {
    if (!g_ax_lock) g_ax_lock = wiiu_mutex_create();
    if (!g_active_audio_lock) g_active_audio_lock = wiiu_mutex_create();
    movie_pcm_ensure_lock();
    hle_register_ipc_service("audren:u", audren_u_handler);
    hle_register_ipc_service("audout:u", audout_u_handler);
}
