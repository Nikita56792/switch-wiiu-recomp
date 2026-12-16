// Audio service helpers exposed to movie_wiiu.c for streaming 48 kHz stereo s16be PCM
// directly into audio_wiiu.c's AX stereo mixer with drift-free sample-clock A/V sync.
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Start streaming 48 kHz interleaved stereo signed 16-bit big-endian PCM from `path`
// at byte offset `base_off` for `byte_size` bytes using a static 32 KiB rolling buffer.
bool audio_movie_pcm_start(const char *path, uint64_t base_off, uint64_t byte_size);

// Stop streaming immediately and close the backing file handle.
void audio_movie_pcm_stop(void);

// Returns true if the movie PCM stream is active and has not reached EOF.
bool audio_movie_pcm_is_active(void);

// Returns true and writes played audio time in microseconds (played_samples * 1000000 / 48000)
// when movie PCM is actively playing and the 48 kHz AX renderer is advancing; returns false if
// no PCM is active or audio playback is paused/stalled (caller should fall back to wiiu_time_ns).
bool audio_movie_pcm_get_clock_us(uint64_t *out_us);

#ifdef __cplusplus
}
#endif
